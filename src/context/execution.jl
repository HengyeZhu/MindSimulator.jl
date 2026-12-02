# Single-GPU allocation, graph capture and kernel submission.

const INITIAL_EVENT_CAPACITY = 64

"""Upload the model's layout and allocate its sole device state."""
function allocate_simulation(plan::ModelLayout, aliases)
    CUDACore.functional(true) ||
        throw(ArgumentError("MIND runtime requires a functional NVIDIA CUDA device"))
    multiprocessors = CUDACore.attribute(CUDACore.device(), CUDACore.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
    micro_plan, macro_plan = plan.micro, plan.macro_model
    node_count = micro_plan === nothing ? 0 : length(micro_plan.voltage)
    point_count = micro_plan === nothing ? 0 : length(micro_plan.point_row)
    input_count = sum(input -> size(input.data, 1), plan.inputs; init = 0)
    target_count = point_count + input_count
    output_sources = unique!(Int32[source for output in plan.outputs for source in output.sources])
    output_source_count = maximum(output_sources; init = 0)
    region_count = macro_plan === nothing ? 0 : length(macro_plan.region_group)
    exposure_count = macro_plan === nothing ? 0 : length(macro_plan.exposures)
    target_snapshot =
        macro_plan !== nothing &&
        any(edge -> any(==(Int32(2)), view(edge.group.exposure_reads, 3, :)), macro_plan.edges)
    voltage = micro_plan === nothing ? CUDACore.zeros(Float64, 0) : CuArray(micro_plan.voltage)
    micro_clock = micro_plan === nothing ? nothing : CUDACore.fill(Int64(-1), 1)
    macro_clock = macro_plan === nothing ? nothing : CUDACore.zeros(Int64, 1)
    times = phase_times(plan.configuration, micro_clock, macro_clock)
    # Cable geometry stores capacitance divided by the voltage step.
    geometry = allocate_geometry(micro_plan === nothing ? nothing : micro_plan.geometry, times.voltage_dt)
    # Publication tickets delimit valid slots; payload storage needs no initial fill.
    publishers = micro_plan === nothing ? 0 : length(micro_plan.detectors)
    spike_routes = false
    groups = micro_plan === nothing ? () : micro_plan.groups
    for group in Iterators.flatten((groups, plan.inputs))
        effects = values(group.mechanism.ir.blocks)
        emits = any(block -> block.effects.emits_spikes, effects)
        (emits || any(block -> block.effects.schedules_events, effects)) || continue
        event_rows = count(!iszero, group.targets)
        publishers += event_rows
        spike_routes |= emits && event_rows != 0
    end
    event_capacity = max(INITIAL_EVENT_CAPACITY, publishers)
    outbox = EventOutbox(
        CuArray{ScheduledEvent, 1, CUDACore.HostMemory}(undef, event_capacity),
        CUDACore.zeros(Int64, 1),
        CUDACore.zeros(Int64, 0),
        CuArray{Int64, 1, CUDACore.HostMemory}(zeros(Int64, event_capacity)),
        CuArray{Int64, 1, CUDACore.HostMemory}(Int64[0]),
    )
    macro_spikes = if !isempty(output_sources)
        counts = fill(Int64(-1), output_source_count)
        counts[output_sources] .= 0
        MacroSpikes(IndexedSpike[], counts)
    end
    macro_storage = macro_spikes === nothing ? nothing : SpikeTransfer(output_source_count)
    target_offsets, target_sources = spike_routes ?
        target_source_index(micro_plan.source_targets, target_count) : (Int64[], Int32[])
    weights = micro_plan === nothing ? CUDACore.zeros(Float64, 0, 1) :
        CuArray{Float64}(undef, size(micro_plan.edge_weights))
    micro_plan === nothing || copy_initial_values!(weights, micro_plan.edge_weights)
    model_state = ModelState(
        MechanismState[], MechanismState[], MechanismState[], MechanismState[], MechanismState[],
        voltage, copy(voltage),
        geometry.area,
        geometry.diameter,
        geometry.axial,
        geometry.parent,
        micro_plan === nothing ? CUDACore.zeros(Float64, 0, 0) : CuArray(micro_plan.ion_data),
        macro_spikes,
        weights,
        CUDACore.fill(false, 0),
        CuArray(target_offsets),
        CuArray(target_sources),
        CUDACore.zeros(Float64, region_count, exposure_count),
        CUDACore.zeros(Float64, region_count, exposure_count),
        target_snapshot ? CUDACore.zeros(Float64, region_count, exposure_count) : CUDACore.zeros(Float64, 0, 0),
        macro_plan === nothing ? CUDACore.zeros(Float64, 0, 0, 1) : CuArray(macro_plan.history),
        [CuArray(group.values) for group in plan.globals], aliases,
        nothing, 0, 0, nothing,
    )
    buffers = (geometry.capacitive_diagonal, CuArray{Float64}(undef, node_count),
        CuArray{Float64}(undef, node_count), outbox, CUDACore.zeros(Int32, 1))
    resources = Dict{Symbol, Any}()
    state = SimulationState(plan, model_state, CUDAContext(buffers..., resources))
    resources[:macro_spikes] = macro_storage
    bank_lookup = prepare_alias_storage!(state)
    resources[:storage_identity] = IdDict(
        group.data => (kind, index) for kind in MECHANISM_REFERENCE_KINDS for
        (index, group) in enumerate(reference_groups(state.layout, kind))
    )
    if micro_plan !== nothing && !isempty(micro_plan.detectors)
        bank_indices, bank_layouts = bank_lookup
        detectors = shared_detectors(micro_plan.detectors, aliases)
        detector_banks = Int32[bank_indices[(v.kind, v.group)] for v in detectors.variables]
        detector_offsets = Int64[reference_offset(bank_layouts[bank], v)
            for (bank, v) in zip(detector_banks, detectors.variables)]
        state.model.source_above = CUDACore.fill(false, length(detectors.variables))
        resources[:detectors] = (;
            banks = CuArray(Core.LLVMPtr{Float64, CUDACore.AS.Global}[
                pointer(CUDACore.cudaconvert(bank)) for bank in resources[:alias_banks]]),
            bank_ids = CuArray(detector_banks),
            indices = CuArray(detector_offsets),
            thresholds = CuArray(detectors.thresholds),
            offsets = CuArray(detectors.offsets),
            sources = CuArray(detectors.sources),
        )
    end
    if micro_plan !== nothing
        resources[:micro_times] = times.micro
        resources[:micro_program] = Ref{Union{Nothing, CUDACore.CuGraphExec}}(nothing)
        append!(
            state.model.groups,
            (allocate_group(group, state, plan.configuration.dt_micro, multiprocessors) for group in micro_plan.groups),
        )
        resources[:ion_valences] = CuArray(micro_plan.ion_valences)
        resources[:ion_nodes] =
            plan.configuration.secondorder == 2 ? CuArray(micro_plan.ion_nodes) : CUDACore.zeros(Int32, 0)
        resources[:ion_species] = CuArray(micro_plan.ion_species)
        resources[:ion_styles] = CuArray(micro_plan.ion_styles)
        resources[:ion_initial_concentrations] = CuArray(micro_plan.ion_initial_concentrations)
        resources[:axial_diagonal] = geometry.axial_diagonal
        cable = micro_plan.cable
        resources[:cable] = (;
            warp_offsets = CuArray(cable.warp_offsets),
            round_offsets = CuArray(cable.round_offsets),
            lane_rounds = CuArray(cable.lane_rounds),
            threads = kernel_threads(32 * (length(cable.warp_offsets) - 1), multiprocessors),
        )
        resources[:ordered_micro_groups] = sort(
            state.model.groups;
            by = group -> mechanism_order(group.mechanism),
            alg = MergeSort,
        )
    end
    if macro_plan !== nothing
        resources[:macro_times] = times.regional
        append!(
            state.model.region_groups,
            (allocate_group(group, state, plan.configuration.dt_macro, multiprocessors) for group in macro_plan.groups),
        )
        append!(
            state.model.edge_groups,
            (allocate_group(edge.group, state, plan.configuration.dt_macro, multiprocessors) for edge in macro_plan.edges),
        )
        resources[:edge_sources] = [CuArray(edge.sources) for edge in macro_plan.edges]
        resources[:edge_targets] = [CuArray(edge.targets) for edge in macro_plan.edges]
        resources[:edge_weights] = [CuArray(edge.weights) for edge in macro_plan.edges]
        resources[:edge_delay_steps] = [CuArray(edge.delay_steps) for edge in macro_plan.edges]
    end
    append!(
        state.model.output_groups,
        (allocate_group(output.group, state, plan.configuration.dt_macro, multiprocessors) for output in plan.outputs),
    )
    append!(
        state.model.input_groups,
        (allocate_group(input, state, plan.configuration.dt_macro, multiprocessors) for input in plan.inputs),
    )
    resources[:output_unique_sources] = CuArray(output_sources)
    resources[:output_events] = [
        isempty(output.sources) ? nothing : (;
            offsets = CuArray(output.source_offsets), sources = CuArray(output.sources),
            cursors = CuArray{Int64}(undef, length(output.sources)),
            times = CuArray{Float64}(undef, length(output.sources)),
            winners = CuArray{Int64}(undef, 2 * length(output.sources)),
        ) for output in plan.outputs
    ]
    prepare_macro_publication!(state)
    allocate_event_transport!(state, target_count, target_offsets, target_sources)
    prepare_phase_schedules!(state, multiprocessors, 4)
    # Device groups retain their arrays and alias descriptors. Drop upload-only maps.
    delete!(resources, :mechanism_storage)
    delete!(resources, :host_source_rows)
    delete!(resources, :group_aliases)
    delete!(resources, :storage_identity)
    return SimulationState(plan, model_state, CUDAContext(buffers..., (; resources...)))
end

function prepare_alias_storage!(state::SimulationState)
    aliases = state.model.aliases
    # Isolated event sources execute the same compiled MOD on the host queue.
    # Their mapped state remains visible to ordinary device recordings.
    host_sources = IdDict{InitialValues, BitVector}()
    referenced = Set((target.kind, target.group) for target in values(aliases))
    micro = state.layout.micro
    if micro !== nothing
        incoming = nothing
        for (index, group) in enumerate(micro.groups)
            ir = group.mechanism.ir
            ir.kind == :artificial && ir.role == :micro && haskey(ir.blocks, :net_receive) || continue
            (haskey(ir.blocks, :breakpoint) || !isempty(ir.ions) || has_pointers(ir) ||
                has_shared_writes(ir) || (:mechanism, index) in referenced) && continue
            global_index = findfirst(plan -> plan.mechanism.ir.source_digest == ir.source_digest, state.layout.globals)
            global_index !== nothing && (:global, global_index) in referenced && continue
            if incoming === nothing
                incoming = falses(length(micro.point_group))
                for target in micro.edge_targets
                    incoming[target] = true
                end
            end
            rows = falses(length(group.targets))
            for (row, target) in enumerate(group.targets)
                rows[row] = target != 0 && !incoming[target]
            end
            any(rows) && (host_sources[group.data] = rows)
        end
    end
    state.context.resources[:host_source_rows] = host_sources
    storage = IdDict{InitialValues, Union{CuMatrix{Float64}, MechanismData}}()
    global_storage = Dict(plan.mechanism.ir.source_digest => shared for
        (plan, shared) in zip(state.layout.globals, state.model.globals))
    empty_globals = CuArray{Float64}(undef, 0)
    for kind in MECHANISM_REFERENCE_KINDS, group in reference_groups(state.layout, kind)
        data = if haskey(host_sources, group.data)
            values = CuArray{Float64, 2, CUDACore.HostMemory}(undef, size(group.data))
            copy_initial_values!(values, group.data)
            values
        else
            allocate_mechanism_data(group,
                get(global_storage, group.mechanism.ir.source_digest, empty_globals))
        end
        storage[group.data] = data
    end
    state.context.resources[:mechanism_storage] = storage
    isempty(aliases) && (micro === nothing || isempty(micro.detectors)) && return nothing

    banks = CuVector{Float64}[state.model.voltage, vec(state.model.ions), vec(state.model.exposures), vec(state.model.weights)]
    bank_layouts = Union{Int, MechanismData}[length(state.model.voltage), size(state.model.ions, 1), size(state.model.exposures, 1), size(state.model.weights, 1)]
    indices = Dict((:voltage, 0) => 1, (:ion, 0) => 2, (:exposure, 0) => 3, (:weight, 0) => 4)
    for (index, global_values) in enumerate(state.model.globals)
        push!(banks, global_values)
        push!(bank_layouts, length(global_values))
        indices[(:global, index)] = length(banks)
    end
    for kind in MECHANISM_REFERENCE_KINDS,
        (index, group) in enumerate(reference_groups(state.layout, kind))
        data = storage[group.data]
        push!(banks, data isa MechanismData ? data.values : vec(data))
        push!(bank_layouts, data isa MechanismData ? data : size(data, 1))
        indices[(kind, index)] = length(banks)
    end
    state.context.resources[:alias_banks] = banks # Own every backing allocation for the device descriptors.
    isempty(aliases) && return indices, bank_layouts
    descriptors = CuArray(CUDACore.cudaconvert.(banks))
    group_aliases = IdDict{InitialValues, Any}()
    for kind in MECHANISM_REFERENCE_KINDS,
        (index, group) in enumerate(reference_groups(state.layout, kind))

        has_pointers(group.mechanism.ir) || continue
        ids = zeros(Int32, size(group.data))
        offsets = zeros(Int64, size(group.data))
        for field in group.mechanism.ir.fields
            field.scope == :pointer || continue
            for column in fieldcolumns(field), row in axes(group.data, 1)
                source = VariableRef(kind, index, row, column)
                target = aliases[source]
                bank = indices[(target.kind, target.group)]
                ids[row, column] = bank
                offsets[row, column] = reference_offset(bank_layouts[bank], target)
            end
        end
        group_aliases[group.data] = DeviceAliases(descriptors, CuArray(ids), CuArray(offsets))
    end
    state.context.resources[:group_aliases] = group_aliases
    return indices, bank_layouts
end

function allocate_group(plan::MechanismLayout, state::SimulationState, dt::Float64, multiprocessors::Integer)
    count = size(plan.data, 1)
    ir = plan.mechanism.ir
    streams = has_random_effects(ir) ? length(ir.randoms) : 0
    publishes = any(block -> publishes_events(block.effects),
        values(ir.blocks))
    nodes = CuArray(plan.nodes)
    targets = publishes ? CuArray(plan.targets) : CuArray{Int32}(undef, 0)
    owners = ir.role == :micro ? CuArray{Int32}(undef, 0) : CuArray(plan.owners)
    logical_ids = streams == 0 ? CuArray{UInt64}(undef, 0) : CuArray(plan.logical_ids)
    memory = haskey(state.context.resources[:host_source_rows], plan.data) ? CUDACore.HostMemory : CUDACore.DeviceMemory
    counters = CuArray{UInt64, 2, memory}(undef, count, streams)
    keys = CuArray{UInt64, 2, memory}(undef, count, 3 * streams)
    words = CuArray{UInt32, 2, memory}(undef, count, 4 * streams)
    shared_index = findfirst(
        group -> group.mechanism.ir.source_digest == ir.source_digest,
        state.layout.globals,
    )
    shared = shared_index === nothing ? nothing : state.model.globals[shared_index]
    bindings = mechanism_phase_bindings(plan)
    outbox = state.context.outbox
    if publishes && any(!iszero, plan.targets)
        outbox = EventOutbox(outbox.values, outbox.tail, CUDACore.zeros(Int64, count), outbox.ready, outbox.head)
    end
    context = DeviceContext(
        state.model.voltage,
        state.model.initial_voltage,
        state.model.area,
        state.model.diameter,
        nodes,
        targets,
        logical_ids,
        counters,
        keys,
        words,
        outbox,
        state.model.weights,
        state.model.ions,
        CuArray(plan.ion_rows),
        bindings.ion_events,
        state.model.target_offsets,
        state.model.target_sources,
        state.context.errors,
        shared,
        has_pointers(ir) ? state.context.resources[:group_aliases][plan.data] : nothing,
        Val(serial_group_instances(state, plan)),
        0.0,
        Val(dt),
        Val(state.layout.configuration.secondorder),
        Val(state.layout.configuration.celsius),
        -65.0,
        ir.role == :macro2micro ? state.context.resources[:macro_times].start : nothing,
        NaN,
        state.layout.seed,
        Int64(0),
    )
    phases = (;
        threads = kernel_threads(count, multiprocessors),
        current_fields = Val(bindings.current_fields),
        electrode_fields = Val(bindings.electrode_fields),
        context = bindings.compact ? NumericalContext(context) : context,
        current = bindings.current,
        advance = bindings.advance,
        deferred_projection = bindings.deferred_projection,
        concentration_rows = CuArray(bindings.concentration_rows),
    )
    return MechanismState(
        plan,
        state.context.resources[:mechanism_storage][plan.data],
        CuArray(plan.initial_overrides),
        owners,
        Val(Tuple(Tuple(column) for column in eachcol(plan.ion_reads))),
        Val(Tuple(Tuple(column) for column in eachcol(plan.ion_writes))),
        Val(Tuple(Tuple(column) for column in eachcol(plan.exposure_reads))),
        Val(Tuple(Tuple(column) for column in eachcol(plan.exposure_writes))),
        MechanismContext(context, phases),
        plan.mechanism,
    )
end

"""Prepare unique reset locations and output contribution indices before time stepping."""
function prepare_macro_publication!(state)
    plan = state.layout.macro_model
    plan === nothing && return nothing
    masks = coupling_reset_masks(plan)
    state.context.resources[:coupling_reset_masks] = CuArray(masks)
    state.context.resources[:edge_publication] = [
        group.context.phases.deferred_projection ? map(CuArray, projection_publication(edge, plan, masks)) : nothing for
        (group, edge) in zip(state.model.edge_groups, plan.edges)
    ]
    # The device descriptors borrow arrays owned by SimulationState.
    descriptor_type = typeof(CUDACore.cudaconvert(state.model.voltage))
    banks = descriptor_type[]
    contributions = Dict{Int64, Vector{Tuple{Int32, Int64}}}()
    owners = length(plan.region_group)
    for (group_index, output) in enumerate(state.layout.outputs)
        group = output.group
        data = state.model.output_groups[group_index].data
        push!(banks, CUDACore.cudaconvert(data isa MechanismData ? data.values : vec(data)))
        own_bank = length(banks)
        global_bank = 0
        if data isa MechanismData && any(iszero, mechanism_columns(data))
            push!(banks, CUDACore.cudaconvert(data.globals))
            global_bank = length(banks)
        end
        for row in axes(group.data, 1), index in axes(group.exposure_writes, 2)
            field = group.exposure_writes[1, index]
            exposure = group.exposure_writes[2, index]
            destination = group.owners[row] + (exposure - 1) * owners
            bank = data isa MechanismData && mechanism_columns(data)[field] == 0 ? global_bank : own_bank
            value_offset = reference_offset(data,
                VariableRef(:output, group_index, row, Int(field)))
            push!(
                get!(Vector{Tuple{Int32, Int64}}, contributions, destination),
                (Int32(bank), value_offset),
            )
        end
    end
    state.context.resources[:output_publication] = nothing
    isempty(contributions) && return nothing
    bank_ids, value_offsets, offsets = Int32[], Int64[], Int64[1]
    # Empty CSR rows retain the macro-owned exposure.
    for destination in 1:length(state.model.exposures)
        for (bank, offset) in get(contributions, destination, ())
            push!(bank_ids, bank)
            push!(value_offsets, offset)
        end
        push!(offsets, length(bank_ids) + 1)
    end
    state.context.resources[:output_publication] = OutputPublication(
        CuArray(banks),
        CuArray(bank_ids),
        CuArray(value_offsets),
        CuArray(offsets),
    )
    return nothing
end

function density_operations(groups, phase, multiprocessors)
    # Each CTA processes contiguous rows of one mechanism.
    count = sum(group -> size(group.data, 1), groups)
    threads = kernel_threads(count, multiprocessors)
    offsets = Int32[1]
    for group in groups
        push!(offsets, last(offsets) + cld(size(group.data, 1), threads))
    end
    operations = Tuple(
        DensityOperation(
            phase == :current ? group.mechanism.current! : group.mechanism.advance!,
            group.data,
            group.context.phases.context,
            group.ion_reads,
            group.ion_writes,
            group.context.phases.current_fields,
            group.context.phases.electrode_fields,
        ) for group in groups
    )
    return (;
        operations,
        block_offsets = CuArray(offsets),
        blocks = Int(last(offsets) - 1),
        threads,
    )
end

function prepare_phase_contexts!(state, schedules, stream_count::Int)
    pool = CUDACore.CuStream[]
    for (name, schedule) in schedules
        state.context.resources[name] = prepare_phase(schedule, pool, stream_count)
    end
    return nothing
end

function prepare_phase(schedule::PhaseSchedule, stream_pool, limit::Int)
    jobs, predecessors, levels = schedule.jobs, schedule.predecessors, schedule.levels
    counters = zeros(Int, maximum(levels; init = 0))
    for level in levels
        counters[level] += 1
    end
    width = maximum(counters; init = 1)
    stream_count = min(limit, width)
    stream_count == 1 && return schedule
    while length(stream_pool) < stream_count
        push!(stream_pool, CUDACore.CuStream(; flags = CUDACore.STREAM_NON_BLOCKING))
    end
    streams = stream_pool[1:stream_count]
    indices, tails = ones(Int, length(jobs)), zeros(Int, stream_count)
    fill!(counters, 0)
    for index in eachindex(jobs)
        level = levels[index]
        indices[index] = mod(counters[level], stream_count) + 1
        counters[level] += 1
        tails[indices[index]] = index
    end
    filter!(!iszero, tails)
    # Record events only for dependencies between streams and for the final join.
    completed = Union{Nothing, CUDACore.CuEvent}[nothing for _ in jobs]
    for tail in tails
        completed[tail] = CUDACore.CuEvent(CUDACore.EVENT_DISABLE_TIMING)
    end
    for next in eachindex(jobs), previous in predecessors[next]
        indices[previous] == indices[next] && continue
        completed[previous] === nothing && (completed[previous] = CUDACore.CuEvent(CUDACore.EVENT_DISABLE_TIMING))
    end
    return PhaseContext(schedule, indices, streams, CUDACore.CuEvent(CUDACore.EVENT_DISABLE_TIMING), completed, tails)
end

# Graph capture and kernel submission.

"""Compile a numerical stage without advancing state, then capture and replay it."""
function execute_micro_graph!(state::SimulationState)
    stream = CUDACore.stream()
    storage = state.context.resources[:micro_program]
    if storage[] === nothing
        CUDACore.synchronize(stream; blocking = true)
        advance_membrane!(state, prepare_kernel!)
        storage[] = CUDACore.capture(() -> advance_membrane!(state, launch_owned_kernel!)) |> CUDACore.instantiate
    end
    CUDACore.launch(storage[], stream)
    return nothing
end

function prepare_kernel!(
    function_::F,
    count::Integer,
    arguments::Vararg{Any, N};
    stream::Union{Nothing, CUDACore.CuStream} = nothing,
    threads::Int = 128,
) where {F, N}
    count == 0 && return nothing
    call = CUDACore.KernelCall(function_, arguments...)
    kernel = CUDACore.kernel_compile(call; always_inline = true)
    # Resolve lazy device code before a producer can wait for the host.
    CUDACore.registers(kernel)
    return nothing
end

# Vararg length specializes the kernel launch on its full argument tuple.
kernel_threads(count::Integer, multiprocessors::Integer) =
    min(count, count >= 128 * multiprocessors ? 128 : count >= 64 * multiprocessors ? 64 : 32)

function launch_kernel!(
    function_::F,
    count::Integer,
    arguments::Vararg{Any, N};
    stream::Union{Nothing, CUDACore.CuStream} = nothing,
    threads::Int = 128,
    feedback = nothing,
) where {F, N}
    count == 0 && return nothing
    active_stream = stream === nothing ? CUDACore.stream() : stream
    call = CUDACore.KernelCall(function_, arguments...)
    kernel = CUDACore.kernel_compile(call; always_inline = true)
    block_size = min(count, threads)
    config = (; threads = block_size, blocks = cld(count, block_size), stream = active_stream)
    if feedback === nothing
        CUDACore.kernel_launch(kernel, call; config...)
    else
        collect_feedback!(feedback, active_stream) do
            CUDACore.kernel_launch(kernel, call; config...)
        end
    end
    return nothing
end

"""Launch with storage already owned and ordered by the simulation.

The phase DAG joins its streams; event delivery and recording use the primary
stream. State owns persistent arrays, and each run owns its recording buffers.
Passing device descriptors avoids repeated per-array ownership checks at launch.
Operations outside this ownership use CUDA.jl's managed launches.
"""
function launch_owned_kernel!(
    function_::F,
    count::Integer,
    arguments::Vararg{Any, N};
    options...,
) where {F, N}
    count == 0 && return nothing
    GC.@preserve arguments begin
        device_arguments = CUDACore.cudaconvert(arguments)
        launch_kernel!(function_, count, device_arguments...; options...)
    end
    return nothing
end

function execute_phase!(state, schedule::PhaseSchedule, phase::Val, time, launch::F = launch_owned_kernel!) where {F}
    primary = CUDACore.stream()
    for job in schedule.jobs
        launch_phase_job!(state, job, phase, time, primary, launch)
    end
    return nothing
end

function execute_phase!(state, context::PhaseContext, phase::Val, time, launch::F = launch_owned_kernel!) where {F}
    launch === prepare_kernel! && return execute_phase!(state, context.schedule, phase, time, launch)
    primary = CUDACore.stream()
    # Workers wait on the primary stream and conflicting jobs. The primary stream joins all tails.
    CUDACore.record(context.ready, primary)
    for stream in context.streams
        CUDACore.wait(context.ready, stream)
    end
    for (index, job) in enumerate(context.schedule.jobs)
        slot = context.stream_indices[index]
        stream = context.streams[slot]
        for predecessor in context.schedule.predecessors[index]
            context.stream_indices[predecessor] == slot && continue
            CUDACore.wait(context.completed[predecessor], stream)
        end
        launch_phase_job!(state, job, phase, time, stream, launch)
        completed = context.completed[index]
        completed === nothing || CUDACore.record(completed, stream)
    end
    for tail in context.tails
        CUDACore.wait(context.completed[tail], primary)
    end
    return nothing
end

"""Invalidate a failed operation and release any producers waiting for the host."""
function abort_simulation!(state::SimulationState)
    unsafe_store!(pointer(state.context.resources[:event_transport].acknowledged), Int64(-1), :release)
    # A failed phase may have submitted work before joining its worker streams.
    CUDACore.device_synchronize(; blocking = true)
    return nothing
end
