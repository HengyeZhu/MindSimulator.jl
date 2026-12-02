# CPU event priority queue and batched mechanism execution.

function EventSchedule(state::SimulationState, groups, count::Int)
    plan = state.layout.micro
    target_groups, target_rows = zeros(Int32, count), zeros(Int32, count)
    feedback = falses(length(groups))
    receives = falses(length(groups))
    for (index, group) in enumerate(groups)
        block = get(group.mechanism.ir.blocks, :net_receive, nothing)
        block === nothing && continue
        receives[index] = true
        feedback[index] = publishes_events(block.effects)
        index <= length(state.model.groups) && continue
        for (row, target) in enumerate(group.layout.targets)
            target == 0 && continue
            target_groups[target], target_rows[target] = index, row
        end
    end
    if plan !== nothing
        for (point, group) in enumerate(plan.point_group)
            group > 0 && receives[group] || continue
            target_groups[point] = group
            target_rows[point] = plan.point_row[point]
        end
    end

    # Preserve one chronological queue. Only independent receivers may be
    # grouped for device execution; a feedback event ends the current batch.
    ordered = any(groups) do group
        (serial_instances(group.mechanism.ir) || group.context.inputs.serial isa Val{true} ||
            any(last, group.context.inputs.ion_events)) &&
            haskey(group.mechanism.ir.blocks, :net_receive)
    end
    # Restore logical producer order while preserving each producer's net_send/net_event sequence.
    target_ranks = IndexColumn(count)
    rank = 0
    micro_groups = plan === nothing ? state.model.groups : state.context.resources[:ordered_micro_groups]
    for group in Iterators.flatten((micro_groups, state.model.input_groups))
        any(
            block -> publishes_events(block.effects),
            values(group.mechanism.ir.blocks),
        ) || continue
        for (row, target) in enumerate(group.layout.targets)
            target == 0 && continue
            target_ranks[target] = rank + Int(group.layout.logical_ids[row]) + 1
        end
        rank += Int(maximum(group.layout.logical_ids; init = 0)) + 1
    end
    source_ranks =
        plan === nothing ? Int[] :
        Int[
            target == 0 ? rank + source : target_ranks[target] for
            (source, target) in enumerate(plan.source_targets)
        ]

    capacity = length(state.context.outbox.values)
    return EventSchedule(
        ScheduledEvent[], target_groups, target_rows, target_ranks, source_ranks,
        feedback, ordered, 0, 1,
        sizehint!(ScheduledEvent[], capacity), ScheduledEvent[], ScheduledEvent[],
    )
end

"""Pack connection INITIAL in declaration order; independent targets can initialize in parallel."""
function connection_initialization_order(plan, groups, schedule)
    plan === nothing && return nothing
    initialized_groups = BitSet(findall(group -> has_event_initializer(group.mechanism.ir), groups))
    isempty(initialized_groups) && return nothing
    edges = Int64[
        edge for edge in eachindex(plan.edge_targets) if
        schedule.target_groups[plan.edge_targets[edge]] in initialized_groups
    ]
    offsets = Int64[1]
    ordered = any(initialized_groups) do index
        ir = groups[index].mechanism.ir
        effects = ir.blocks[:net_receive].effects
        has_shared_writes(ir) ||
            has_pointers(ir) ||
            publishes_events(effects)
    end
    if !ordered
        sort!(edges; by = edge -> plan.edge_targets[edge], alg = MergeSort)
        for index in 2:length(edges)
            plan.edge_targets[edges[index]] != plan.edge_targets[edges[index - 1]] &&
                push!(offsets, index)
        end
    end
    isempty(edges) || push!(offsets, length(edges) + 1)
    return (; edges, offsets)
end

function target_source_index(targets::AbstractVector{<:Integer}, count::Int)
    offsets = ones(Int64, count + 1)
    for target in targets
        target != 0 && (offsets[target + 1] += 1)
    end
    for index in 2:length(offsets)
        offsets[index] += offsets[index - 1] - 1
    end
    sources = adjacency_indices!(offsets, targets)
    return offsets, sources
end

"""Schedule collected GPU feedback and source fanout on the CPU."""
function flush_spikes!(state::SimulationState, emitted_at::Float64 = 0.0; ordered::Bool = false)
    schedule = state.model.events
    requests = schedule.requests
    isempty(requests) && return nothing
    if !ordered && length(requests) > 1
        sort!(
            requests;
            by = event -> (
                event.target > 0 ? schedule.target_ranks[event.target] :
                schedule.source_ranks[-event.target],
                event.order,
            ),
            alg = MergeSort,
        )
    end
    @inbounds for event in requests
        if event.target > 0
            enqueue_event!(schedule, event)
        else
            isfinite(event.time) && event.time >= emitted_at ||
                throw(ArgumentError("net_event time $(event.time) must be finite and at or after $emitted_at ms"))
            route_spike!(schedule, state.layout.micro, -Int(event.target), event.time)
        end
    end
    publish_spikes!(state.model.recording, state.model.macro_spikes, requests)
    empty!(requests)
    return nothing
end

"""Publish source emissions to recordings and the next cross-scale exchange."""
function publish_spikes!(recording::Recording, history, events)
    for event in events
        event.target < 0 || continue
        source = -event.target
        if source in recording.recorded_sources && 0.0 <= event.time <= recording.spike_stop
            push!(recording.spike_times, event.time)
            push!(recording.spike_sources, source)
        end
        if history !== nothing && source <= length(history.source_counts)
            slot = history.source_counts[source] + 1
            slot == 0 && continue
            push!(history.pending, IndexedSpike(event.time, source, slot))
            history.source_counts[source] = slot
        end
    end
    return nothing
end

"""Deliver due events with the same scalar priorities and compiled NET_RECEIVE semantics."""
function deliver_events!(state::SimulationState, cutoff::Float64)
    schedule = state.model.events
    transport = state.context.resources[:event_transport]
    pending = schedule.pending
    heap = schedule.heap
    enqueue_inputs!(schedule, state.layout.micro.pattern_inputs, cutoff)
    while !isempty(heap) && first(heap).time <= cutoff
        empty!(pending)
        # Fanout may enqueue a receiver ahead of the next source, even at the same time.
        if first(heap).target < 0
            while !isempty(heap) && first(heap).time <= cutoff && first(heap).target < 0
                event = pop_event!(heap)
                push!(pending, event)
                route_spike!(schedule, state.layout.micro, -Int(event.target), event.time)
            end
            publish_spikes!(state.model.recording, state.model.macro_spikes, pending)
            continue
        end

        event = first(heap)
        group = schedule.target_groups[event.target]
        receiver = transport.host_targets[event.target] ? transport.host_receivers[group] : nothing
        if receiver !== nothing
            event = pop_event!(heap)
            # Detector and INITIAL reads already join; recordings may still be pending.
            prepare_host_receive!(transport)
            receive_host_event!(receiver, schedule.target_rows[event.target], event)
            flush_spikes!(state, event.time; ordered = true)
            continue
        end

        # An effectful receiver runs alone so its new events participate in the next queue decision.
        feedback = false
        while !isempty(heap) && first(heap).time <= cutoff && first(heap).target > 0
            event = first(heap)
            group = schedule.target_groups[event.target]
            transport.host_targets[event.target] && break
            needs_feedback = schedule.feedback[group]
            needs_feedback && !isempty(pending) && break
            push!(pending, pop_event!(heap))
            feedback = needs_feedback
            feedback && break
        end

        if !schedule.ordered && !feedback
            append!(schedule.deferred, pending)
            continue
        end
        if schedule.ordered
            upload_events!(transport, schedule, pending)
            launch_kernel!(
                receive_ordered_kernel!,
                1,
                state.context.resources[:event_payload],
                transport.events,
                length(pending);
                feedback = feedback ? state : nothing,
            )
        else
            group = schedule.target_groups[first(pending).target]
            upload_events!(transport, schedule, pending)
            receive_events!(state.context.resources[:event_groups][group], state, 1, length(pending), true)
        end

        if feedback
            flush_spikes!(state, event.time; ordered = true)
        end
    end
    deliver_event_batch!(state, schedule.deferred)
    return nothing
end

"""Group independent receivers while preserving every target's chronological event order."""
function deliver_event_batch!(state::SimulationState, pending::Vector{ScheduledEvent})
    isempty(pending) && return nothing
    schedule = state.model.events
    transport = state.context.resources[:event_transport]
    sort!(pending; by = event -> (schedule.target_groups[event.target], schedule.target_rows[event.target]), alg = MergeSort)
    upload_events!(transport, schedule, pending)
    first = 1
    group = schedule.target_groups[pending[1].target]
    for index in 2:(length(pending) + 1)
        next = index <= length(pending) ? schedule.target_groups[pending[index].target] : 0
        next == group && continue
        receive_events!(state.context.resources[:event_groups][group], state, first, index - first, false)
        first, group = index, next
    end
    empty!(pending)
    return nothing
end

@inline function schedule_self!(context, row, delay::Float64, flag::Float64)
    if delay < 0.0 || !isfinite(delay) || context.targets[row] == 0
        mechanism_error!(context, Int32(5))
        return 0.0
    end
    target = context.targets[row]
    sequence = context.outbox.sequences[row] + 1
    context.outbox.sequences[row] = sequence
    emit_event!(
        context.outbox,
        ScheduledEvent(context.t + delay, flag, context.edge, sequence, Int32(target)),
    )
    return 0.0
end

function initialize_connections_kernel!(payload)
    functions, arrays, contexts, offsets, edges, targets, groups, rows, weights =
        @inbounds payload[1]
    batch = Int64(blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    batch >= length(offsets) && return nothing
    for index in offsets[batch]:(offsets[batch + 1] - 1)
        edge = edges[index]
        target = targets[edge]
        dispatch_event!(
            functions,
            arrays,
            contexts,
            groups[target],
            rows[target],
            0.0,
            edge,
            weights[edge, 1],
            0.0,
        )
    end
    return nothing
end

@inline function emit_spike!(context, row, time::Float64)
    target = context.targets[row]
    target == 0 && return 0.0
    sequence = context.outbox.sequences[row] + 1
    context.outbox.sequences[row] = sequence
    for offset in context.target_offsets[target]:(context.target_offsets[target + 1] - 1)
        source = context.target_sources[offset]
        # Publish here to preserve MOD order between net_event and net_send.
        emit_event!(
            context.outbox,
            ScheduledEvent(time, 0.0, context.edge, sequence, -Int32(source)),
        )
    end
    return 0.0
end

"""Execute a CPU-ordered batch: one worker per target, preserving its event order."""
function receive_batch_kernel!(function_::F, data, context, events, first, count) where {F}
    @inbounds for index in instance_indices(count, context.serial)
        slot = first + index - 1
        row = events[slot].target
        # Only the first event of each contiguous target run owns its receiver.
        # It consumes that run in CPU priority order, across block boundaries.
        index > 1 && events[slot - 1].target == row && continue
        while slot < first + count
            event = events[slot]
            event.target == row || break
            weight = event.edge == 0 ? 0.0 : context.weights[event.edge, 1]
            function_(
                data,
                row,
                context_at(context; t = event.time, edge = event.edge),
                weight,
                event.flag,
            )
            slot += 1
        end
    end
    return nothing
end

@inline function dispatch_event!(
    functions::Tuple,
    arrays::Tuple,
    contexts::Tuple,
    group,
    row,
    time,
    edge,
    weight,
    flag,
)
    if group == 1
        first(functions)(
            first(arrays),
            row,
            context_at(first(contexts); t = time, edge),
            weight,
            flag,
        )
    else
        dispatch_event!(
            Base.tail(functions),
            Base.tail(arrays),
            Base.tail(contexts),
            group - 1,
            row,
            time,
            edge,
            weight,
            flag,
        )
    end
    return nothing
end

@inline dispatch_event!(::Tuple{}, ::Tuple{}, ::Tuple{}, args...) = nothing

"""Preserve chronological shared effects; CPU feedback ends each causally closed batch."""
function receive_ordered_kernel!(payload, events, count)
    functions, arrays, contexts, groups, rows, weights = @inbounds payload[1]
    @inbounds for index in 1:count
        event = events[index]
        weight = event.edge == 0 ? 0.0 : weights[event.edge, 1]
        dispatch_event!(
            functions,
            arrays,
            contexts,
            groups[event.target],
            rows[event.target],
            event.time,
            event.edge,
            weight,
            event.flag,
        )
    end
    return nothing
end

# Concrete generated-mechanism boundary for a selected receive batch.
function receive_events!(group::MechanismState, state, first, count, feedback::Bool)
    transport = state.context.resources[:event_transport]
    launch_owned_kernel!(
        receive_batch_kernel!,
        count,
        group.mechanism.receive!,
        group.data,
        group.context.inputs,
        transport.events,
        first,
        count;
        feedback = feedback ? state : nothing,
    )
    return nothing
end

# Event ordering, source fanout and mechanism reception.

@inline function event_before(a::ScheduledEvent, b::ScheduledEvent)
    return a.time < b.time ||
           (a.time == b.time && (a.order < b.order || (a.order == b.order && a.target < b.target)))
end

function push_event!(heap::Vector{ScheduledEvent}, event::ScheduledEvent)
    push!(heap, event)
    child = length(heap)
    @inbounds while child > 1
        parent = child >> 1
        event_before(event, heap[parent]) || break
        heap[child] = heap[parent]
        child = parent
    end
    @inbounds heap[child] = event
    return nothing
end

function pop_event!(heap::Vector{ScheduledEvent})
    event = first(heap)
    replacement = pop!(heap)
    count = length(heap)
    count == 0 && return event
    parent = 1
    @inbounds while 2 * parent <= count
        child = 2 * parent
        child < count && event_before(heap[child + 1], heap[child]) && (child += 1)
        event_before(heap[child], replacement) || break
        heap[parent] = heap[child]
        parent = child
    end
    @inbounds heap[parent] = replacement
    return event
end

"""Admit only due input groups; their reserved orders precede dynamically enqueued events."""
function enqueue_inputs!(schedule::EventSchedule, inputs::InputSchedule, cutoff::Float64)
    while schedule.next_input_group <= length(inputs.groups)
        group = inputs.groups[schedule.next_input_group]
        group.time <= cutoff || break
        for (i, source) in enumerate(IndexSequence(inputs.arena, group.indices))
            order = i - group.indices.count  # Dynamic orders start at one.
            push_event!(schedule.heap, ScheduledEvent(group.time, 0.0, 0, order, -source))
        end
        schedule.next_input_group += 1
    end
    return nothing
end

function enqueue_event!(schedule::EventSchedule, event::ScheduledEvent)
    event.target > 0 && schedule.target_groups[event.target] == 0 && return nothing
    schedule.next_order += 1
    push_event!(
        schedule.heap,
        ScheduledEvent(event.time, event.flag, event.edge, schedule.next_order, event.target),
    )
    return nothing
end

function route_spike!(schedule::EventSchedule, plan::MicroLayout, source::Int, time::Float64)
    @inbounds for edge in plan.fanout[source]
        enqueue_event!(
            schedule,
            ScheduledEvent(time + plan.edge_delays[edge], 0.0, edge, edge, plan.edge_targets[edge]),
        )
    end
    return nothing
end

@inline function emit_event!(outbox::HostEventOutbox, event::ScheduledEvent)
    push!(outbox.values, event)
    return nothing
end

# Specialize the generated MOD call after selecting a receiver from the queue.
function receive_host_event!(receiver::HostReceiver, row::Integer, event::ScheduledEvent)
    receiver.function_(receiver.data, row, context_at(receiver.context; t = event.time, edge = event.edge), 0.0, event.flag)
    return nothing
end
