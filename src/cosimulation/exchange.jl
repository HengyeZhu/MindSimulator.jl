# Macro-window input, micro output and regional exposure publication.

"""Upload one exchange interval with stable source slots and GPU prefix offsets."""
function prepare_macro_spikes!(state::SimulationState, stop_time::Float64)
    history = state.model.macro_spikes
    history === nothing && return nothing
    storage = state.context.resources[:macro_spikes]
    count = length(history.pending)
    if count > 0
        staging = spike_staging!(storage, count, state.context.resources[:event_transport])
        # The last spike from each source carries its count.
        @inbounds for index in eachindex(history.pending)
            spike = history.pending[index]
            last_for_source = spike.slot == history.source_counts[spike.source]
            staging[index] = IndexedSpike(spike.time, spike.source, last_for_source, spike.slot)
            last_for_source && (history.source_counts[spike.source] = 0)
        end
    end
    upload_macro_spikes!(storage, count)
    # Retain future emissions for the next interval, with fresh source positions.
    retained = 0
    for spike in history.pending
        spike.time >= stop_time || continue
        slot = history.source_counts[spike.source] + 1
        retained += 1
        history.pending[retained] = IndexedSpike(spike.time, spike.source, slot)
        history.source_counts[spike.source] = slot
    end
    resize!(history.pending, retained)
    return nothing
end

function trigger_micro_inputs!(state::SimulationState, launch::F) where {F}
    for group in state.model.input_groups
        trigger_micro_input!(group, state, launch)
    end
    return nothing
end

function trigger_micro_input!(group::MechanismState, state, launch::F) where {F}
    count = size(group.data, 1)
    launch(
        input_trigger_kernel!,
        group.context.inputs.serial isa Val{true} ? min(1, count) : count,
        group.mechanism.receive!,
        group.data,
        group.context.inputs,
        group.owners,
        state.context.resources[:macro_times].start,
        state.model.exposures,
        state.model.input_exposures,
        state.context.resources[:coupling_reset_masks],
        group.exposure_reads,
    )
    return nothing
end

function advance_micro_output!(
    group::MechanismState, state, index, start_time, stop_time,
)
    events = state.context.resources[:output_events][index]
    if events === nothing
        return advance_mechanism!(group, state, (start_time, stop_time), launch_owned_kernel!)
    end
    count = size(group.data, 1)
    count == 0 && return nothing
    blocks = group.context.inputs.serial isa Val{true} ? 1 : count
    launch_owned_kernel!(
        output_transform_kernel!,
        128 * blocks,
        group.mechanism.receive!,
        group.mechanism.advance!,
        group.data,
        group.context.inputs,
        events,
        state.context.resources[:macro_spikes].buffer,
        start_time,
        stop_time;
        threads = 128,
    )
    return nothing
end

# Projection and cross-scale exchange kernels.

function index_spikes_kernel!(offsets, events, count)
    index = Int64(blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    index > count && return nothing
    @inbounds begin
        spike = events[index]
        spike.last_for_source && (offsets[spike.source + 1] = spike.slot)
    end
    return nothing
end

function pack_spikes_kernel!(times, events, offsets, count)
    index = Int64(blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    index > count && return nothing
    @inbounds begin
        spike = events[index]
        times[offsets[spike.source] + spike.slot] = spike.time
    end
    return nothing
end

# Source times in contiguous CSR storage prepared at the exchange boundary.

@inline spike_count(spikes::SpikeBuffer, source) =
    @inbounds spikes.offsets[source + 1] - spikes.offsets[source]

@inline spike_time(spikes::SpikeBuffer, source, slot) =
    @inbounds spikes.times[spikes.offsets[source] + slot]

@inline function store_spike!(spikes::SpikeBuffer, source, slot, time)
    @inbounds spikes.times[spikes.offsets[source] + slot] = time
    return nothing
end

"""Order each consumed source once, including future net_event times emitted out of order."""
function sort_spikes_kernel!(spikes, sources)
    index = Int64(blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    index > length(sources) && return nothing
    source = @inbounds sources[index]
    count = spike_count(spikes, source)
    count < 2 && return nothing

    ordered = true
    previous = spike_time(spikes, source, 1)
    for index in 2:count
        time = spike_time(spikes, source, index)
        if time < previous
            ordered = false
            break
        end
        previous = time
    end
    ordered && return nothing

    # Each source has one writer. Heap sort orders its spikes in place.
    for root in (count ÷ 2):-1:1
        sift_spike_heap!(spikes, source, root, count)
    end
    for last in count:-1:2
        maximum = spike_time(spikes, source, 1)
        store_spike!(spikes, source, 1, spike_time(spikes, source, last))
        store_spike!(spikes, source, last, maximum)
        sift_spike_heap!(spikes, source, 1, last - 1)
    end
    return nothing
end

function output_transform_kernel!(
    receive!::F,
    advance!::G,
    data,
    context,
    events,
    spikes,
    start,
    stop,
) where {F, G}
    start_time, stop_time = phase_time(start), phase_time(stop)
    lane = threadIdx().x
    # Build a tournament once per window, then update only the consumed source's
    # path. Source selection costs O(S + E log S), without rescanning S sources
    # for each of E spikes. MOD integration remains ordered within each row.
    @inbounds for row in block_instances(size(data, 1), context.serial)
        first, last = events.offsets[row], events.offsets[row + 1] - 1
        count = last - first + 1
        base = 2 * (first - 1)

        # Each leaf caches its source's next spike in this half-open window.
        for index in (first + lane - 1):blockDim().x:last
            source = events.sources[index]
            spike_total = spike_count(spikes, source)
            cursor = Int64(1)
            while cursor <= spike_total && spike_time(spikes, source, cursor) < start_time
                cursor += 1
            end
            time = cursor <= spike_total ? spike_time(spikes, source, cursor) : Inf
            events.cursors[index] = cursor
            events.times[index] = time < stop_time ? time : Inf
            events.winners[base + count + index - first] = index
        end
        sync_threads()

        # Build internal levels from leaves to root; ties keep logical source order.
        level = Int64(1)
        while level < count
            level <<= 1
        end
        level >>= 1
        while level > 0
            for node in (level + lane - 1):blockDim().x:min(2 * level - 1, count - 1)
                left, right = events.winners[base + 2 * node], events.winners[base + 2 * node + 1]
                a, b = events.times[left], events.times[right]
                events.winners[base + node] = a < b || (a == b && left < right) ? left : right
            end
            sync_threads()
            level >>= 1
        end

        if lane == 1
            current_time = start_time
            while count > 0
                selected = events.winners[base + 1]
                next_time = events.times[selected]
                next_time == Inf && break
                if next_time > current_time
                    advance!(
                        data,
                        row,
                        context_at(context; t = current_time, dt = next_time - current_time),
                        0.0,
                        0.0,
                    )
                end
                receive!(data, row, context_at(context; t = next_time, edge = Int64(0)), 1.0, 0.0)
                source = events.sources[selected]
                spike_total = spike_count(spikes, source)
                cursor = events.cursors[selected] + 1
                time = cursor <= spike_total ? spike_time(spikes, source, cursor) : Inf
                events.cursors[selected] = cursor
                events.times[selected] = time < stop_time ? time : Inf
                node = (count + selected - first) ÷ 2
                while node > 0
                    left, right = events.winners[base + 2 * node], events.winners[base + 2 * node + 1]
                    a, b = events.times[left], events.times[right]
                    events.winners[base + node] = a < b || (a == b && left < right) ? left : right
                    node ÷= 2
                end
                current_time = next_time
            end
            # Integrate the remaining interval, including an empty source set.
            advance!(
                data,
                row,
                context_at(context; t = current_time, dt = stop_time - current_time),
                0.0,
                0.0,
            )
        end
        sync_threads()
    end
    return nothing
end

function input_trigger_kernel!(
    receive!::F,
    data,
    context,
    owners,
    time,
    exposures,
    inputs,
    masks,
    ::Val{Reads},
) where {F, Reads}
    start_time = phase_time(time)
    context = context_at(context; t = start_time)
    for row in instance_indices(size(data, 1), context.serial)
        @inbounds for (field, exposure) in Reads
            offset = owners[row] + (exposure - 1) * size(exposures, 1)
            data[row, field] = masks[offset] & REGION_OWNS_EXPOSURE != 0 ? exposures[offset] : inputs[offset]
        end
        receive!(data, row, context, 1.0, 0.0)
    end
    return nothing
end

"""Publish owned outputs in stable order and optionally commit the same boundary to history."""
function publish_outputs_kernel!(exposures, publication, history = nothing, time = Int64(0))
    step = phase_step(time)
    row = Int64(blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    row > length(exposures) && return nothing
    @inbounds begin
        value = exposures[row]
        if publication !== nothing
            first, stop = publication.offsets[row], publication.offsets[row + 1]
            if first < stop
                value = 0.0
                for index in first:(stop - 1)
                    bank = publication.bank_ids[index]
                    value += publication.banks[bank][publication.value_offsets[index]]
                end
                exposures[row] = value
            end
        end
        if history !== nothing
            slot = mod(step, size(history, 3))
            history[row + slot * length(exposures)] = value
        end
    end
    return nothing
end

@inline function sift_spike_heap!(spikes::SpikeBuffer, source, root, last)
    value = spike_time(spikes, source, root)
    while 2 * root <= last
        child = 2 * root
        next = spike_time(spikes, source, child)
        if child < last
            right = spike_time(spikes, source, child + 1)
            if next < right
                child += 1
                next = right
            end
        end
        value < next || break
        store_spike!(spikes, source, root, next)
        root = child
    end
    store_spike!(spikes, source, root, value)
    return nothing
end
