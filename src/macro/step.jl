# ROI, projection and transform execution.

function macro_coupling!(state::SimulationState)
    # One launch prepares every target field; disjoint owners may share a ROI.
    clock = (state.context.resources[:macro_times].start.step, state.model.step_macro)
    history_slot = mod(state.model.step_macro, size(state.model.history, 3))
    launch_owned_kernel!(
        prepare_coupling_kernel!,
        max(length(state.model.exposures), 1),
        state.model.exposures,
        state.model.input_exposures,
        state.model.exposure_snapshot,
        state.model.history,
        state.context.resources[:coupling_reset_masks],
        history_slot,
        !isempty(state.model.input_groups),
        clock,
    )
    isempty(state.model.edge_groups) && return nothing
    execute_phase!(
        state,
        state.context.resources[:edge_phase],
        Val(:edge),
        (; time = macro_time(state), history_slot),
    )
    return nothing
end

function advance_region!(group::MechanismState, state, time, stream, launch::F) where {F}
    count = size(group.data, 1)
    launch(
        advance_region_kernel!,
        group.context.inputs.serial isa Val{true} ? min(1, count) : count,
        group.mechanism.advance!,
        group.data,
        group.context.phases.context,
        time,
        group.owners,
        state.model.exposures,
        group.exposure_reads,
        group.exposure_writes;
        stream,
        threads = group.context.phases.threads,
    )
    return nothing
end

function advance_macro_edges!(
    group::MechanismState, state, index, arguments, stream, launch::F,
) where {F}
    count = size(group.data, 1)
    launch(
        macro_edge_kernel!,
        group.context.inputs.serial isa Val{true} ? min(1, count) : count,
        group.mechanism.advance!,
        group.data,
        context_at(group.context.phases.context; t = arguments.time),
        state.context.resources[:edge_sources][index],
        state.context.resources[:edge_targets][index],
        state.context.resources[:edge_weights][index],
        state.context.resources[:edge_delay_steps][index],
        state.model.history,
        state.model.exposure_snapshot,
        state.model.exposures,
        state.model.input_exposures,
        state.context.resources[:coupling_reset_masks],
        group.exposure_reads,
        group.exposure_writes,
        arguments.history_slot,
        Val(group.context.phases.deferred_projection);
        stream,
        threads = group.context.phases.threads,
    )
    if group.context.phases.deferred_projection && count != 0
        publication = state.context.resources[:edge_publication][index]
        launch(
            publish_projection_kernel!,
            32 * length(publication.destinations),
            state.model.exposures,
            state.model.input_exposures,
            group.data,
            publication;
            stream,
        )
    end
    return nothing
end

function launch_phase_job!(state, job::PhaseJob, ::Val{:region}, time, stream, launch::F) where {F}
    return advance_region!(state.model.region_groups[job.index], state, time, stream, launch)
end
function launch_phase_job!(state, job::PhaseJob, ::Val{:edge}, arguments, stream, launch::F) where {F}
    index = job.index
    return advance_macro_edges!(state.model.edge_groups[index], state, index, arguments, stream, launch)
end

# ROI execution and exposure transfers.

function read_exposures_kernel!(data, owners, exposures, ::Val{Bindings}, serial) where {Bindings}
    for row in instance_indices(size(data, 1), serial)
        owner = owners[row]
        @inbounds for (field, exposure) in Bindings
            data[row, field] = exposures[owner, exposure]
        end
    end
    return nothing
end

function write_exposures_kernel!(data, owners, exposures, ::Val{Bindings}) where {Bindings}
    row = Int64(blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    row > size(data, 1) && return nothing
    owner = owners[row]
    @inbounds for (field, exposure) in Bindings
        exposures[owner, exposure] = data[row, field]
    end
    return nothing
end

"""Fuse one ROI's exposure exchange and equation evaluation when rows are independent."""
function advance_region_kernel!(
    advance!::F,
    data,
    context,
    time,
    owners,
    exposures,
    ::Val{Reads},
    ::Val{Writes},
) where {F, Reads, Writes}
    context = context_at(context; t = phase_time(time))
    for row in instance_indices(size(data, 1), context.serial)
        owner = owners[row]
        @inbounds for (field, exposure) in Reads
            data[row, field] = exposures[owner, exposure]
        end
        advance!(data, row, context, 0.0, 0.0)
        @inbounds for (field, exposure) in Writes
            exposures[owner, exposure] = data[row, field]
        end
    end
    return nothing
end

function initialize_history_kernel!(history, exposures)
    index = Int64(blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    index > length(exposures) && return nothing
    initial = exposures[index]
    for slot in axes(history, 3)
        address = index + (slot - 1) * length(exposures)
        isnan(history[address]) && (history[address] = initial)
    end
    exposures[index] = history[index]
    return nothing
end

"""Snapshot the boundary and reset owned coupling fields in one device pass."""
function prepare_coupling_kernel!(
    exposures,
    inputs,
    snapshot,
    history,
    masks,
    history_slot,
    copy_inputs,
    clock,
)
    # A flattened ROI/field bank can exceed the range of either individual index.
    row = Int64(blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    row == 1 && (@inbounds clock[1][1] = clock[2])
    row > length(exposures) && return nothing
    @inbounds begin
        mask = masks[row]
        isempty(snapshot) || (snapshot[row] = exposures[row])
        mask & COUPLES_TO_REGION != 0 && (exposures[row] = 0.0)
        if mask & COUPLES_TO_MICRO != 0
            inputs[row] = 0.0
        elseif copy_inputs && mask & REGION_OWNS_EXPOSURE == 0
            inputs[row] = history[row + history_slot * length(exposures)]
        end
    end
    return nothing
end

function macro_edge_kernel!(
    function_::F,
    data,
    context,
    sources,
    targets,
    weights,
    delay_steps,
    history,
    snapshot,
    exposures,
    inputs,
    masks,
    ::Val{Reads},
    ::Val{Writes},
    history_slot::Int64,
    ::Val{Deferred},
) where {F, Reads, Writes, Deferred}
    for row in instance_indices(size(data, 1), context.serial)
        # A field may read one endpoint and publish the result to another.
        @inbounds for (field, _, _) in Writes
            data[row, field] = 0.0
        end
        @inbounds for (field, exposure, direction) in Reads
            if direction == 1
                # The history ring spans the maximum delay, so the index wraps at most once.
                slot = history_slot - delay_steps[row]
                slot < 0 && (slot += size(history, 3))
                slot += 1
                data[row, field] = history[sources[row], exposure, slot]
            else
                owner = targets[row]
                index = owner + (exposure - 1) * size(exposures, 1)
                data[row, field] = masks[index] & REGION_OWNS_EXPOSURE != 0 ?
                    snapshot[owner, exposure] : history[owner, exposure, history_slot + 1]
            end
        end
        function_(data, row, context, weights[row], 0.0)
        if !Deferred
            @inbounds for (field, exposure, direction) in Writes
                owner = direction == 1 ? sources[row] : targets[row]
                offset = owner + (exposure - 1) * size(exposures, 1)
                destination = masks[offset] & REGION_OWNS_EXPOSURE != 0 ? exposures : inputs
                CUDACore.atomic_add!(pointer(destination, offset), data[row, field])
            end
        end
    end
    return nothing
end

"""Cooperatively reduce each projection destination in FP64, then publish once."""
function publish_projection_kernel!(
    exposures,
    inputs,
    data,
    publication,
)
    thread = Int64(blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x - Int32(1)
    row = thread ÷ Int32(32) + Int32(1)
    lane = CUDACore.laneid()
    row > length(publication.destinations) && return nothing
    @inbounds begin
        destination = publication.destinations[row]
        is_macro = destination <= length(exposures)
        value = 0.0
        for index in (publication.offsets[row] + lane - 1):32:(publication.offsets[row + 1] - 1)
            value += data[publication.value_offsets[index]]
        end
        for shift in (16, 8, 4, 2, 1)
            value += CUDACore.shfl_down_sync(CUDACore.FULL_MASK, value, shift)
        end
        buffer = is_macro ? exposures : inputs
        offset = is_macro ? destination : destination - length(exposures)
        lane == 1 && CUDACore.atomic_add!(pointer(buffer, offset), value)
    end
    return nothing
end
