# prepare_model! -> allocate_run -> initialize!
# ROI coupling -> micro input -> micro steps -> micro output -> REGION -> history.

"""Run the declared model once, from time zero to `stop_time` (ms).

Declare all records before calling. A mixed model exchanges micro and macro
signals at each macro step throughout this call.
"""
function run(stop_time::Real; records = (),
    dt_micro = 0.025, dt_macro = 0.1, secondorder::Integer = 0,
    record_dt = nothing)
    Threads.atomic_cas!(running, false, true) &&
        throw(ArgumentError("a mind.run call is already active"))
    try
        model = something(declarations[].macro_model, declarations[].micro)
        model.runtime.started && throw(ArgumentError("mind.run can only be called once per model"))
        stop = Float64(stop_time)
        isfinite(stop) && stop >= 0 || throw(ArgumentError("stop time must be finite and nonnegative"))
        layout, aliases = prepare_model!(model; dt_micro, dt_macro, secondorder)
        cfg = layout.configuration
        macro_mode = layout.macro_model !== nothing
        dt = macro_mode ? cfg.dt_macro : cfg.dt_micro
        steps = round(Int, stop / dt)
        abs(stop - steps * dt) <= 64.0 * eps(max(stop, dt)) ||
            throw(ArgumentError("stop time must be an integer number of simulation steps"))
        macro_steps = macro_mode ? steps : 0
        micro_steps = layout.micro === nothing ? 0 :
            macro_mode ? Base.checked_mul(steps, cfg.micro_steps_per_macro) : steps
        state, recording = allocate_run(layout, aliases, records, record_dt, micro_steps, macro_steps)
        return run_simulation!(state, recording, declarations[], micro_steps, macro_steps)
    finally
        running[] = false
    end
end

"""Validate the recording declarations before allocating the device state and transfer buffers."""
function allocate_run(layout::ModelLayout, aliases, records, record_dt, micro_steps, macro_steps)
    variables = VariableRef[]
    requests = Record[]
    spike_requests = Record[]
    spike_rows = Int[]
    macro_selections = BitVector()
    for request in records
        declared = resolve_reference(layout, request.selection)
        variable = get(aliases, declared, declared)
        if variable.kind == :spike
            push!(spike_requests, request)
            push!(spike_rows, variable.row)
            continue
        end
        push!(macro_selections, variable.kind in (:region, :edge, :output, :input, :exposure) ||
            (variable.kind == :global && layout.globals[variable.group].mechanism.ir.role != :micro))
        push!(variables, variable)
        push!(requests, request)
    end
    allunique(r -> r.name, Iterators.flatten((requests, spike_requests))) ||
        throw(ArgumentError("recording names must be unique"))
    cfg = layout.configuration
    interval = record_dt === nothing ? nothing : Float64(record_dt)
    micro_every = interval === nothing || layout.micro === nothing ? 1 :
        integer_ratio(interval, cfg.dt_micro, "record_dt")
    macro_every = interval === nothing || !(any(macro_selections) || layout.micro === nothing) ? 1 :
        integer_ratio(interval, cfg.dt_macro, "record_dt")
    micro_schedule = RecordingSchedule(SampleTimes(0:micro_every:micro_steps, cfg.dt_micro, 1), 1)
    dt, stride = macro_clock_grid(cfg)
    macro_schedule = RecordingSchedule(SampleTimes(0:macro_every:macro_steps, dt, stride), 1)
    state = allocate_simulation(layout, aliases)
    context, columns = recording_context(state, variables, macro_selections, micro_schedule, macro_schedule)
    recorded_sources = if layout.micro === nothing || isempty(spike_rows)
        1:0
    elseif 0 in spike_rows
        eachindex(layout.micro.fanout)
    else
        Set(spike_rows)
    end
    return state, Recording(requests, spike_requests, spike_rows, Float64[], Int32[],
        recorded_sources, clock_time(micro_steps, cfg.dt_micro), macro_selections, columns, micro_schedule, macro_schedule,
        context)
end

"""Record the initial boundary, integrate the full grid, and return host-owned results."""
function run_simulation!(state::SimulationState, recording::Recording, model::ModelDeclaration, micro_steps::Int, macro_steps::Int)
    return CUDACore.context!(CUDACore.context(state.model.voltage)) do
        previous_stack = nothing
        completed = false
        GC.@preserve state recording try
            if any(group.mechanism.ir.recursive for kind in MECHANISM_REFERENCE_KINDS for
                   group in reference_groups(state.layout, kind))
                limit = CUDACore.limit(CUDACore.LIMIT_STACK_SIZE)
                if limit < 65536
                    CUDACore.limit!(CUDACore.LIMIT_STACK_SIZE, 65536)
                    previous_stack = limit
                end
            end
            state.model.recording = recording
            state.layout.owner.started = true
            initialize!(state)
            if state.layout.macro_model === nothing
                record_micro!(recording, state)
                for _ in 1:micro_steps
                    advance_micro!(state)
                end
            else
                record_macro!(recording, state)
                for _ in 1:macro_steps
                    advance_macro!(state)
                end
            end
            validate_device_state!(state)
            result = collect_result(recording, model)
            completed = true
            return result
        finally
            state.model.recording = nothing
            try
                completed || abort_simulation!(state)
                release_transfer_buffers!(state, recording)
            finally
                if previous_stack !== nothing && CUDACore.limit(CUDACore.LIMIT_STACK_SIZE) == 65536
                    CUDACore.limit!(CUDACore.LIMIT_STACK_SIZE, previous_stack)
                end
            end
        end
    end
end

"""Execute INITIAL blocks and establish the first simulation boundary."""
function initialize!(state::SimulationState)
    CUDACore.synchronize(CUDACore.stream(); blocking = true)
    # Seed every stream before running any MOD INITIAL block.
    micro_groups = state.layout.micro === nothing ? state.model.groups : state.context.resources[:ordered_micro_groups]
    all_groups = (
        micro_groups,
        state.model.region_groups,
        state.model.edge_groups,
        state.model.output_groups,
        state.model.input_groups,
    )
    stream_id = UInt32(0)
    for groups in all_groups
        for group in groups
            if !isempty(group.context.inputs.rng_counters)
                launch_kernel!(
                    initialize_random_kernel!,
                    size(group.data, 1),
                    group.context.inputs,
                    stream_id,
                )
                stream_id = Base.checked_add(stream_id, UInt32(size(group.context.inputs.rng_counters, 2)))
            end
        end
    end
    if state.layout.micro !== nothing
        launch_kernel!(
            initialize_ions_kernel!,
            size(state.model.ions, 1),
            state.model.ions,
            state.context.resources[:ion_styles],
            state.context.resources[:ion_species],
            state.context.resources[:ion_initial_concentrations],
        )
        launch_kernel!(
            prepare_currents_kernel!,
            max(length(state.model.voltage), size(state.model.ions, 1)),
            state.model.ions,
            state.context.resources[:ion_valences],
            state.context.resources[:ion_species],
            state.context.resources[:ion_styles],
            state.layout.configuration.celsius,
            state.context.rhs,
            state.context.diagonal,
            Val(true),
        )
    end
    for groups in all_groups
        for (index, group) in enumerate(groups)
            weights = groups === state.model.edge_groups ? state.context.resources[:edge_weights][index] : nothing
            initialize_group!(group, state; weights)
            if !isempty(group.context.phases.concentration_rows)
                launch_kernel!(
                    initialize_concentration_reversals_kernel!,
                    length(group.context.phases.concentration_rows),
                    state.model.ions,
                    group.context.phases.concentration_rows,
                    state.context.resources[:ion_species],
                    state.context.resources[:ion_styles],
                    state.context.resources[:ion_valences],
                    state.layout.configuration.celsius,
                )
            end
        end
    end
    initialization = state.context.resources[:connection_initialization]
    if initialization !== nothing
        launch_kernel!(
            initialize_connections_kernel!,
            initialization.count,
            initialization.payload;
            feedback = state,
        )
        flush_spikes!(state; ordered = true)
    end
    if state.layout.micro !== nothing
        receivers = state.context.resources[:event_transport].host_receivers
        if any(receiver -> receiver !== nothing, receivers)
            CUDACore.synchronize(CUDACore.stream(); blocking = true)
            for (index, receiver) in enumerate(receivers)
                receiver === nothing && continue
                context = state.context.resources[:event_groups][index].context.inputs
                copyto!(receiver.context.outbox.sequences, context.outbox.sequences)
                shared = context.shared
                shared === nothing || copyto!(receiver.context.shared, shared)
            end
        end
        # Deliver INITIAL events before the first current evaluation and threshold check.
        deliver_events!(state, 0.0)
        micro_currents!(state, 0.0, launch_owned_kernel!)
    end
    for group in state.model.region_groups
        launch_kernel!(
            write_exposures_kernel!,
            size(group.data, 1),
            group.data,
            group.owners,
            state.model.exposures,
            group.exposure_writes,
        )
    end
    # Transform INITIAL state remains private until the first exchange step.
    if state.layout.macro_model !== nothing
        launch_kernel!(
            initialize_history_kernel!,
            length(state.model.exposures),
            state.model.history,
            state.model.exposures,
        )
        macro_coupling!(state)
        for group in state.model.region_groups
            launch_kernel!(
                read_exposures_kernel!,
                group.context.inputs.serial isa Val{true} ? min(1, size(group.data, 1)) : size(group.data, 1),
                group.data,
                group.owners,
                state.model.exposures,
                group.exposure_reads,
                group.context.inputs.serial,
            )
        end
    end
    validate_device_state!(state)
    return nothing
end

function initialize_group!(group::MechanismState, state::SimulationState; weights = nothing)
    count = size(group.data, 1)
    initial = get(group.mechanism.ir.blocks, :initial, nothing)
    feedback = initial !== nothing && publishes_events(initial.effects)
    launch_kernel!(
        initialize_mechanism_kernel!,
        group.context.inputs.serial isa Val{true} ? min(1, count) : count,
        group.mechanism.initialize!,
        group.data,
        group.context.inputs,
        state.model.ions,
        group.ion_reads,
        group.ion_writes,
        group.initial_overrides,
        weights;
        feedback = feedback ? state : nothing,
    )
    feedback && flush_spikes!(state)
    return nothing
end

function initialize_mechanism_kernel!(
    function_::F,
    data,
    context,
    ions,
    reads,
    writes,
    overrides,
    weights,
) where {F}
    for row in instance_indices(size(data, 1), context.serial)
        load_ions!(row, data, context.ion_rows, ions, reads)
        function_(data, row, context, weights === nothing ? 0.0 : weights[row], 0.0)
        if !isempty(overrides)
            for field in axes(data, 2)
                value = overrides[row, field]
                isnan(value) || (data[row, field] = value)
            end
        end
        store_ions!(row, data, context.ion_rows, ions, writes)
    end
    return nothing
end


"""Advance coupling, micro dynamics, ROI equations and history by one macro step."""
function advance_macro!(state::SimulationState)
    stop_time = macro_time(state, state.model.step_macro + 1)

    # Initialization evaluates t=0 coupling. Later steps read the last committed ROI boundary.
    state.model.step_macro > 0 && macro_coupling!(state)
    if state.layout.micro !== nothing
        if !isempty(state.model.input_groups)
            # Compile all input kernels before any producer can fill the feedback ring.
            state.model.step_macro == 0 && trigger_micro_inputs!(state, prepare_kernel!)
            collect_feedback!(state) do
                trigger_micro_inputs!(state, launch_owned_kernel!)
            end
            flush_spikes!(state, macro_time(state))
        end
        # Sample the shared boundary after the REGION updates and alias writes.
        count = state.layout.configuration.micro_steps_per_macro
        for index in 1:count
            advance_micro!(state; record_sample = index != count)
        end
    end

    prepare_macro_spikes!(state, stop_time)
    complete_macro!(state)
    state.model.step_macro += 1
    record_macro!(state.model.recording, state)
    return nothing
end

"""Integrate micro outputs, advance ROI equations and publish one complete boundary."""
function complete_macro!(state::SimulationState)
    times = state.context.resources[:macro_times]
    if !isempty(state.model.output_groups)
        if state.model.macro_spikes !== nothing
            sources = state.context.resources[:output_unique_sources]
            launch_owned_kernel!(sort_spikes_kernel!, length(sources), state.context.resources[:macro_spikes].buffer, sources)
        end
        for (index, group) in enumerate(state.model.output_groups)
            advance_micro_output!(group, state, index, times.start, times.stop)
        end
        publication = state.context.resources[:output_publication]
        if publication !== nothing
            launch_owned_kernel!(
                publish_outputs_kernel!,
                length(state.model.exposures),
                state.model.exposures,
                publication,
            )
        end
    end

    # Local micro observations are published before any dependent REGION.
    # REGIONs use this interval's frozen inputs. Commit once after all writers.
    execute_phase!(state, state.context.resources[:region_phase], Val(:region), times.start)
    launch_owned_kernel!(
        publish_outputs_kernel!,
        length(state.model.exposures),
        state.model.exposures,
        nothing,
        state.model.history,
        times.stop,
    )
    return nothing
end

function record_values!(buffer, gather, schedule, step, state)
    buffer.width == 0 && return nothing
    if schedule.next <= length(schedule.times) && schedule.times.steps[schedule.next] == step
        record_sample!(buffer, gather, schedule.next, state.context.resources[:event_transport])
        schedule.next += 1
    end
    return nothing
end

function record_micro!(recording::Recording, state::SimulationState)
    record_values!(recording.context.micro_records, recording.context.gathers[1],
        recording.micro_schedule, state.model.step_micro, state)
    return nothing
end

function record_macro!(recording::Recording, state::SimulationState)
    record_micro!(recording, state)
    record_values!(recording.context.macro_records, recording.context.gathers[2],
        recording.macro_schedule, state.model.step_macro, state)
    return nothing
end

function finite_state_kernel!(values, errors)
    index = Int64(blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    index > length(values) && return nothing
    if !isfinite(values[index])
        # Preserve an earlier solver or queue failure as the primary cause.
        CUDACore.atomic_cas!(pointer(errors, 1), Int32(0), Int32(8))
    end
    return nothing
end

function validate_device_state!(state::SimulationState)
    for values in (state.model.voltage, state.model.ions, state.model.exposures, state.model.weights)
        launch_kernel!(finite_state_kernel!, length(values), values, state.context.errors)
    end
    for values in state.model.globals
        launch_kernel!(finite_state_kernel!, length(values), values, state.context.errors)
    end
    for groups in (
        state.model.groups,
        state.model.region_groups,
        state.model.edge_groups,
        state.model.output_groups,
        state.model.input_groups,
    )
        for group in groups
            values = group.data isa MechanismData ? group.data.values : group.data
            launch_kernel!(finite_state_kernel!, length(values), values, state.context.errors)
        end
    end
    CUDACore.synchronize()
    state.context.resources[:event_transport].host_reads_pending = false
    code = only(Array(state.context.errors))
    code == 0 && return nothing
    messages = Dict(
        5 => "invalid self-event delay or target",
        6 => "singular or non-finite cable system",
        8 => "non-finite numerical state",
    )
    throw(ErrorException(get(messages, Int(code), "CUDA runtime error $code")))
end
