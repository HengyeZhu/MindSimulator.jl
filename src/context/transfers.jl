# Event transport and recording transfers.

function allocate_event_transport!(state::SimulationState, target_count::Int, target_offsets, target_sources)
    groups = [state.model.groups; state.model.input_groups]
    schedule = EventSchedule(state, groups, target_count)
    state.model.events = schedule
    transport = EventTransport(
        0, unsafe_wrap(Array, state.context.outbox.values), unsafe_wrap(Array, state.context.outbox.ready),
        unsafe_wrap(Array, state.context.outbox.head), CUDACore.CuEvent(CUDACore.EVENT_DISABLE_TIMING),
        falses(target_count), Union{Nothing, HostReceiver}[nothing for _ in groups], false,
        CuArray{ScheduledEvent}(undef, 0), nothing, CUDACore.CuEvent(CUDACore.EVENT_DISABLE_TIMING),
    )
    state.context.resources[:event_transport] = transport
    state.context.resources[:event_groups] = Tuple(groups)
    host_sources = state.context.resources[:host_source_rows]::IdDict{InitialValues, BitVector}
    for (index, group) in enumerate(groups)
        rows = get(host_sources, group.layout.data, nothing)
        rows === nothing && continue
        for (row, target) in enumerate(group.layout.targets)
            rows[row] && (transport.host_targets[target] = true)
        end
        device = group.context.inputs
        host_outbox = HostEventOutbox(schedule.requests, zeros(Int64, length(device.outbox.sequences)))
        empty_values, empty_matrix = Float64[], zeros(Float64, 0, 0)
        context = DeviceContext(
            empty_values, empty_values, empty_values, empty_values,
            group.layout.nodes, group.layout.targets, group.layout.logical_ids,
            unsafe_wrap(Array, device.rng_counters), unsafe_wrap(Array, device.rng_keys),
            unsafe_wrap(Array, device.rng_words), host_outbox, empty_matrix, empty_matrix,
            group.layout.ion_rows, (), target_offsets, target_sources, Int32[0],
            device.shared === nothing ? nothing : Vector{Float64}(undef, length(device.shared)), nothing, Val(false),
            device.t, device.dt, device.secondorder, device.celsius, device.v_init,
            nothing, device.voltage_probe, device.seed, Int64(0),
        )
        receiver = HostReceiver(group.mechanism.receive!, unsafe_wrap(Array, group.data), context)
        transport.host_receivers[index] = receiver
        precompile(receive_host_event!, (typeof(receiver), Int32, ScheduledEvent))
    end
    plan = state.layout.micro
    initialization = connection_initialization_order(plan, groups, schedule)
    dispatch_needed = schedule.ordered || initialization !== nothing
    state.context.resources[:event_target_groups], state.context.resources[:event_target_rows] =
        dispatch_needed ? (CuArray(schedule.target_groups), CuArray(schedule.target_rows)) : (nothing, nothing)
    arrays = dispatch_needed ? Tuple(group.data for group in groups) : ()
    contexts = dispatch_needed ? Tuple(group.context.inputs for group in groups) : ()
    state.context.resources[:event_payload] = if schedule.ordered
        arguments = (
            Tuple(group.mechanism.receive! for group in groups), arrays, contexts,
            state.context.resources[:event_target_groups],
            state.context.resources[:event_target_rows],
            state.model.weights,
        )
        CuArray([CUDACore.cudaconvert(arguments)])
    else
        nothing
    end
    state.context.resources[:connection_initialization] = if initialization === nothing
        nothing
    else
        device_offsets, device_edges = CuArray(initialization.offsets), CuArray(initialization.edges)
        edge_targets = CuArray(Int32.(plan.edge_targets))
        arguments = (
            Tuple(group.mechanism.event_initialize! for group in groups),
            arrays,
            contexts,
            device_offsets,
            device_edges,
            edge_targets,
            state.context.resources[:event_target_groups],
            state.context.resources[:event_target_rows],
            state.model.weights,
        )
        # The device descriptor borrows these index arrays.
        (;
            count = length(initialization.offsets) - 1,
            payload = CuArray([CUDACore.cudaconvert(arguments)]),
            offsets = device_offsets,
            edges = device_edges,
            targets = edge_targets,
        )
    end
    return nothing
end

# Clear both words of each Int64 counter on the owning stream.
function clear_event_counts!(counts)
    isempty(counts) && return nothing
    GC.@preserve counts CUDACore.memset(
        convert(CUDACore.CuPtr{UInt32}, pointer(counts)),
        UInt32(0),
        2 * length(counts),
    )
    return nothing
end

@inline function feedback_acquire(address::Core.LLVMPtr{Int64, CUDACore.AS.Global})
    return Base.llvmcall(
        """
        %value = load atomic i64, ptr addrspace(1) %0 syncscope("system") acquire, align 8
        ret i64 %value
        """,
        Int64,
        Tuple{Core.LLVMPtr{Int64, CUDACore.AS.Global}},
        address,
    )
end

@inline function feedback_release!(address::Core.LLVMPtr{Int64, CUDACore.AS.Global}, value::Int64)
    Base.llvmcall(
        """
        store atomic i64 %1, ptr addrspace(1) %0 syncscope("system") release, align 8
        ret void
        """,
        Cvoid,
        Tuple{Core.LLVMPtr{Int64, CUDACore.AS.Global}, Int64},
        address,
        value,
    )
    return nothing
end

@inline function emit_event!(outbox, event::ScheduledEvent)
    mask = CUDACore.active_mask()
    lane = CUDACore.laneid()
    leader = Int32(trailing_zeros(mask)) + Int32(1)
    rank = count_ones(mask & ((UInt32(1) << (lane - Int32(1))) - UInt32(1)))
    base = lane == leader ?
           CUDACore.atomic_add!(pointer(outbox.tail, 1), Int64(count_ones(mask))) : Int64(0)
    ticket = CUDACore.shfl_sync(mask, base, leader) + Int64(rank)
    capacity = length(outbox.values)
    slot = mod(ticket, capacity) + 1
    published = false
    # Publish ready lanes before waiting again, even when a warp exceeds the ring.
    while !CUDACore.vote_all_sync(mask, published)
        head = lane == leader ? feedback_acquire(pointer(outbox.head, 1)) : Int64(0)
        head = CUDACore.shfl_sync(mask, head, leader)
        if head < 0
            CUDACore.exit()
            return nothing
        end
        if !published && ticket - head < capacity
            @inbounds outbox.values[slot] = event
            feedback_release!(pointer(outbox.ready, slot), ticket + 1)
            published = true
        end
        CUDACore.sync_warp(mask)
    end
    return nothing
end

"""Drain published slots while their producer runs; acknowledge only copied records."""
function collect_feedback!(producer::F, state::SimulationState, stream::CUDACore.CuStream = CUDACore.stream()) where {F}
    schedule = state.model.events
    transport = state.context.resources[:event_transport]
    values, ready, acknowledged = transport.values, transport.ready, transport.acknowledged
    head = transport.head
    capacity = length(values)
    # CUDA finalizers can wait on a producer that needs this task to drain the ring.
    GC.@preserve state producer begin
        GC.enable_finalizers(false)
        try
            producer()
            CUDACore.record(transport.completed, stream)
            completed = false
            while true
                slot = mod(head, capacity) + 1
                while unsafe_load(pointer(ready), slot, :acquire) == head + 1
                    @inbounds push!(schedule.requests, values[slot])
                    head += 1
                    unsafe_store!(pointer(acknowledged), head, :release)
                    slot = mod(head, capacity) + 1
                end
                completed && break
                completed = CUDACore.isdone(transport.completed)
            end
            # Event queries do not check CUDA.jl's device-exception mailbox.
            CUDACore.check_exceptions()
            transport.head = head
            stream == CUDACore.stream() && (transport.host_reads_pending = false)
        catch
            # Unblock ring writers before re-enabling finalizers. run joins the context on failure.
            unsafe_store!(pointer(acknowledged), Int64(-1), :release)
            rethrow()
        finally
            GC.enable_finalizers(true)
        end
    end
    return nothing
end

"""Reuse pinned transfer memory, growing geometrically only when a batch exceeds it."""
function upload_events!(transport::EventTransport, schedule::EventSchedule, pending)
    count = length(pending)
    if count > length(transport.events)
        capacity = max(count, 2 * length(transport.events), INITIAL_EVENT_CAPACITY)
        if transport.staging !== nothing
            CUDACore.synchronize(CUDACore.stream(); blocking = true)
            transport.host_reads_pending = false
            CUDACore.unsafe_free!(transport.events)
            CUDACore.unsafe_free!(transport.staging.owner)
            transport.staging = nothing
        end
        transport.staging = PinnedBuffer{ScheduledEvent}(capacity)
        transport.events = CuArray{ScheduledEvent}(undef, capacity)
    else
        # Reusing the host buffer requires only the preceding H2D copy to finish.
        CUDACore.synchronize(transport.transferred; blocking = true)
    end
    staging = transport.staging.values
    if !schedule.ordered
        # Upload physical receiver rows. The CPU queue keeps logical target IDs.
        @inbounds for index in 1:count
            event = pending[index]
            staging[index] = ScheduledEvent(
                event.time,
                event.flag,
                event.edge,
                event.order,
                schedule.target_rows[event.target],
            )
        end
    else
        copyto!(staging, 1, pending, 1, count)
    end
    copyto!(transport.events, 1, staging, 1, count)
    CUDACore.record(transport.transferred)
    return nothing
end

"""Make the pinned spike staging buffer writable and ensure its device storage fits."""
function spike_staging!(storage::SpikeTransfer, count::Int, transport::EventTransport)
    if count > length(storage.events)
        capacity = max(count, 2 * length(storage.events), 16)
        if storage.staging !== nothing
            # The preceding window may still be reading the old times on the primary stream.
            CUDACore.synchronize(CUDACore.stream(); blocking = true)
            transport.host_reads_pending = false
            CUDACore.unsafe_free!(storage.events)
            CUDACore.unsafe_free!(storage.staging.owner)
            storage.staging = nothing
        end
        storage.events = CuArray{IndexedSpike}(undef, capacity)
        storage.staging = PinnedBuffer{IndexedSpike}(capacity)
        times = CuArray{Float64}(undef, capacity)
        previous = storage.buffer
        storage.buffer = SpikeBuffer(times, previous.offsets)
        CUDACore.unsafe_free!(previous.times)
    else
        CUDACore.synchronize(storage.transferred; blocking = true)
    end
    return storage.staging.values
end

"""Upload the indexed spikes and build device offsets for the output kernels."""
function upload_macro_spikes!(storage::SpikeTransfer, count::Int)
    clear_event_counts!(storage.buffer.offsets)
    count == 0 && return nothing
    copyto!(storage.events, 1, storage.staging.values, 1, count)
    CUDACore.record(storage.transferred)
    launch_kernel!(index_spikes_kernel!, count, storage.buffer.offsets, storage.events, count)
    accumulate!(+, storage.buffer.offsets, storage.buffer.offsets)
    launch_kernel!(pack_spikes_kernel!, count, storage.buffer.times, storage.events, storage.buffer.offsets, count)
    return nothing
end

function prepare_host_receive!(transport::EventTransport)
    if transport.host_reads_pending
        CUDACore.synchronize(CUDACore.stream(); blocking = true)
        transport.host_reads_pending = false
    end
    return nothing
end

# Recording buffers, device gathers and asynchronous transfers.

"""Map recorded variables to device addresses and allocate transfers for the active scales."""
function recording_context(state, variables, macro_selections, micro_schedule, macro_schedule)
    descriptor_type = typeof(CUDACore.cudaconvert(state.model.voltage))
    banks = (descriptor_type[], descriptor_type[])
    indices = (IdDict{Any, Int32}(), IdDict{Any, Int32}())
    bank_ids, offsets = (Int32[], Int32[]), (Int64[], Int64[])
    host_sources = [false, false]
    columns = zeros(Int, length(variables))
    positions = Dict{VariableRef, Int}()
    for (index, variable) in enumerate(variables)
        domain = macro_selections[index] ? 2 : 1
        columns[index] = get!(positions, variable) do
            if variable.kind == :mechanism
                target = state.model.groups[variable.group].layout.targets[variable.row]
                host_sources[domain] |= target != 0 && state.context.resources[:event_transport].host_targets[target]
            end
            data = reference_storage(state, variable)
            bank = get!(indices[domain], data) do
                push!(banks[domain], CUDACore.cudaconvert(data isa MechanismData ? data.values : vec(data)))
                Int32(length(banks[domain]))
            end
            push!(bank_ids[domain], bank)
            push!(offsets[domain], reference_offset(data, variable))
            length(offsets[domain])
        end
    end
    width = sum(length, offsets)
    # Two FP64 device chunks together use at most 16 MiB, mirrored in pinned host memory.
    capacity = min(4096, (16 * 1024 * 1024) ÷ (16 * max(1, width)))
    capacity > 0 || throw(ArgumentError("too many simultaneously recorded variables"))
    transfer = width == 0 ? nothing : CUDACore.CuStream(; flags = CUDACore.STREAM_NON_BLOCKING)
    gathers = ntuple(2) do domain
        isempty(offsets[domain]) && return nothing
        (; banks = CuArray(banks[domain]), bank_ids = CuArray(bank_ids[domain]),
            offsets = CuArray(offsets[domain]), host_sources = host_sources[domain])
    end
    buffers = map(offsets, (micro_schedule, macro_schedule)) do selected, schedule
        recording_buffer(length(selected), length(schedule.times), capacity, transfer)
    end
    return RecordingContext(buffers..., gathers), columns
end

function DeviceTransfer(::Type{T}, dimensions::Tuple, stream::CUDACore.CuStream) where {T}
    device = CuArray{T}(undef, dimensions)
    return DeviceTransfer(device, PinnedBuffer{T}(length(device)),
        CUDACore.CuEvent(CUDACore.EVENT_DISABLE_TIMING), CUDACore.CuEvent(CUDACore.EVENT_DISABLE_TIMING), stream)
end

function download_transfer!(buffer::DeviceTransfer, count::Int)
    GC.@preserve buffer begin
        source = pointer(buffer.device)
        CUDACore.record(buffer.ready)
        CUDACore.wait(buffer.ready, buffer.stream)
        unsafe_copyto!(pointer(buffer.host.values), source, count; stream = buffer.stream, async = true)
    end
    CUDACore.record(buffer.transferred, buffer.stream)
    return nothing
end

function recording_buffer(width, total, limit, stream)
    capacity = width == 0 ? 1 : clamp(total, 1, limit)
    slots = width == 0 ? 0 : min(2, cld(total, capacity))
    chunks = ntuple(slots) do slot
        columns = min(capacity, total - (slot - 1) * capacity)
        DeviceTransfer(Float64, (width, columns), stream)
    end
    return RecordingBuffer(
        chunks,
        [Vector{Float64}(undef, total) for _ in 1:width],
        fill((0, 0), length(chunks)),
        capacity,
        width,
        total,
    )
end

function flush_recording_buffer!(buffer::RecordingBuffer, slot::Int)
    first, count = buffer.pending[slot]
    count == 0 && return nothing
    chunk = buffer.chunks[slot]
    CUDACore.synchronize(chunk.transferred; blocking = true)
    for row in 1:buffer.width
        values = buffer.values[row]
        @inbounds for sample in 1:count
            values[first + sample - 1] = chunk.host.values[(sample - 1) * buffer.width + row]
        end
    end
    buffer.pending[slot] = (0, 0)
    return nothing
end

function flush_recording_buffer!(buffer::RecordingBuffer)
    for slot in eachindex(buffer.chunks)
        flush_recording_buffer!(buffer, slot)
    end
    return nothing
end

function record_sample!(buffer::RecordingBuffer, gather, sample::Int, transport::EventTransport)
    slot = ((sample - 1) ÷ buffer.capacity) % 2 + 1
    column = (sample - 1) % buffer.capacity + 1
    column == 1 && flush_recording_buffer!(buffer, slot)
    chunk = buffer.chunks[slot]
    launch_owned_kernel!(record_values_kernel!, buffer.width, chunk.device, gather, column)
    gather.host_sources && (transport.host_reads_pending = true)
    if column == buffer.capacity || sample == buffer.samples
        download_transfer!(chunk, buffer.width * column)
        buffer.pending[slot] = (sample - column + 1, column)
    end
    return nothing
end

function record_values_kernel!(output, gather, sample)
    # Flattened variable offsets can exceed Int32.
    index = Int64(blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    index > length(gather.offsets) && return nothing
    @inbounds output[index, sample] = gather.banks[gather.bank_ids[index]][gather.offsets[index]]
    return nothing
end

"""Release owned transfer buffers after result collection or a successful abort-time join."""
function release_transfer_buffers!(state::SimulationState, recording::Recording)
    for buffer in (recording.context.micro_records, recording.context.macro_records), chunk in buffer.chunks
        CUDACore.unsafe_free!(chunk.device)
        CUDACore.unsafe_free!(chunk.host.owner)
    end
    for transport in (state.context.resources[:event_transport], state.context.resources[:macro_spikes])
        if transport !== nothing && transport.staging !== nothing
            CUDACore.unsafe_free!(transport.staging.owner)
            transport.staging = nothing
        end
    end
    return nothing
end
