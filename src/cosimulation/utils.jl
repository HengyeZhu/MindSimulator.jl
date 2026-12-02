# Simulation state, clocks and logical phase dependencies.

"""A target event (positive target ID) or source emission (negative source ID)."""
struct ScheduledEvent
    time::Float64
    flag::Float64
    edge::Int64
    order::Int64
    target::Int32
end

"""Logical event ordering, fanout and pending deliveries."""
mutable struct EventSchedule
    heap::Vector{ScheduledEvent}
    target_groups::Vector{Int32}
    target_rows::Vector{Int32}
    target_ranks::IndexColumn
    source_ranks::Vector{Int}
    feedback::BitVector
    ordered::Bool
    next_order::Int64
    next_input_group::Int
    requests::Vector{ScheduledEvent}
    pending::Vector{ScheduledEvent}
    deferred::Vector{ScheduledEvent}
end

struct IndexedSpike
    time::Float64
    source::Int32
    last_for_source::Bool
    slot::Int64
end

IndexedSpike(time::Float64, source::Int32, slot::Int64) = IndexedSpike(time, source, false, slot)

"""Source emissions awaiting their next cross-scale exchange."""
mutable struct MacroSpikes
    pending::Vector{IndexedSpike}
    source_counts::Vector{Int64}  # -1 for sources without a MICRO2MACRO consumer
end

"""Model data for a group of MOD instances and its execution binding.

Data columns follow the mechanism IR; shared GLOBAL fields live in the context.
"""
struct MechanismState{D, H, I, R, W, E, O, X, T}
    layout::MechanismLayout
    data::D
    initial_overrides::H
    owners::I
    ion_reads::R
    ion_writes::W
    exposure_reads::E
    exposure_writes::O
    context::X
    mechanism::T
end

"""Physical state and logical event progress, independent of execution resources."""
mutable struct ModelState{V, I, L, B, M, H, S, G}
    groups::Vector{MechanismState}
    region_groups::Vector{MechanismState}
    edge_groups::Vector{MechanismState}
    output_groups::Vector{MechanismState}
    input_groups::Vector{MechanismState}
    voltage::V
    initial_voltage::V
    area::V
    diameter::V
    axial::V
    parent::I
    ions::M
    macro_spikes::S
    weights::M
    source_above::B
    target_offsets::L
    target_sources::I
    exposures::M
    input_exposures::M
    exposure_snapshot::M
    history::H
    globals::G
    aliases::Dict{VariableRef, VariableRef}
    events::Union{Nothing, EventSchedule}
    step_micro::Int64
    step_macro::Int64
    recording::Union{Nothing, Recording}
end

"""Bind a prepared layout, model state and its hardware execution owner."""
struct SimulationState{M, H}
    layout::ModelLayout
    model::M
    context::H
end

struct HostEventOutbox
    values::Vector{ScheduledEvent}
    sequences::Vector{Int64}
end

struct HostReceiver{F, C}
    function_::F
    data::Matrix{Float64}
    context::C
end

# Micro and macro clocks use the same tick order on the host and the GPU.

# A replayed numerical phase reads its current step from device storage. The
# offset preserves the midpoint/current and endpoint/state evaluation times.
struct PhaseTime{S, DT, Shift, Offset, Stride}
    step::S
    dt::DT
    step_offset::Shift
    offset::Offset
    stride::Stride
end
Adapt.@adapt_structure PhaseTime

PhaseTime(step, dt::Float64, offset::Float64 = 0.0; step_offset::Int = 0, stride::Int = 1) =
    PhaseTime(step, Val(dt), Val(step_offset), Val(offset), Val(stride))

@inline clock_time(step::Integer, dt::Float64, stride::Integer = 1) = (step * stride) * dt

function macro_clock_grid(config::RuntimeConfiguration)
    stride = config.micro_steps_per_macro
    return stride == 0 ? (config.dt_macro, 1) : (config.dt_micro, stride)
end

function phase_times(config::RuntimeConfiguration, micro_step, macro_step)
    dt = config.dt_micro
    voltage_dt = config.secondorder == 0 ? dt : 0.5 * dt
    micro = if micro_step !== nothing
        (; current = PhaseTime(micro_step, dt, 0.5 * dt), advance = PhaseTime(micro_step, dt; step_offset = 1))
    end
    regional = if macro_step !== nothing
        base_dt, stride = macro_clock_grid(config)
        (; start = PhaseTime(macro_step, base_dt; stride), stop = PhaseTime(macro_step, base_dt; step_offset = 1, stride))
    end
    return (; micro, regional, voltage_dt)
end

micro_time(state::SimulationState) =
    clock_time(state.model.step_micro, state.layout.configuration.dt_micro)

function macro_time(state::SimulationState, step::Integer = state.model.step_macro)
    dt, stride = macro_clock_grid(state.layout.configuration)
    return clock_time(step, dt, stride)
end

@inline phase_time(time::Float64) = time
@inline phase_step(step::Integer) = step
@inline phase_step(time::PhaseTime) = @inbounds time.step[1] + input_value(time.step_offset)
@inline function phase_time(time::PhaseTime)
    # Match the host clock's two FP64 roundings at MOD time comparisons.
    ticks = phase_step(time) * input_value(time.stride)
    time_value = CUDACore.mul_rn(Float64(ticks), input_value(time.dt))
    return CUDACore.add_rn(time_value, input_value(time.offset))
end

function reference_storage(state::SimulationState, selection::VariableRef)
    selection.kind == :voltage && return state.model.voltage
    selection.kind == :weight && return state.model.weights
    selection.kind == :ion && return state.model.ions
    selection.kind == :exposure && return state.model.exposures
    selection.kind == :global && return state.model.globals[selection.group]
    groups =
        selection.kind == :mechanism ? state.model.groups :
        selection.kind == :region ? state.model.region_groups :
        selection.kind == :edge ? state.model.edge_groups :
        selection.kind == :output ? state.model.output_groups : state.model.input_groups
    return groups[selection.group].data
end

# Algorithm dependencies are expressed in logical storage coordinates.
const ResourceKey = Tuple{Symbol, Int, Int}
const ResourceAccess = Dict{ResourceKey, BitSet}

mutable struct PhaseAccess
    reads::ResourceAccess
    writes::ResourceAccess
    adds::ResourceAccess
    barrier::Bool
end
PhaseAccess() = PhaseAccess(ResourceAccess(), ResourceAccess(), ResourceAccess(), false)

struct PhaseJob
    density::Bool
    index::Int
end

struct PhaseSchedule
    jobs::Vector{PhaseJob}
    predecessors::Vector{Vector{Int}}
    levels::Vector{Int}
end

# Resolve numerical phases and stream dependencies.

"""Resolve numerical dependencies, then bind the resulting phases to execution resources."""
function prepare_phase_schedules!(state, multiprocessors::Integer, stream_count::Int)
    schedules = Dict{Symbol, PhaseSchedule}()
    if state.layout.micro !== nothing
        # Fuse small independent density operations within a phase.
        fuse_density =
            length(state.model.voltage) <= 512 * multiprocessors &&
            count(group -> group.mechanism.ir.kind == :density, state.model.groups) > 1
        for phase in (:current, :advance)
            groups = state.context.resources[:ordered_micro_groups]
            batches, separate, jobs, accesses =
                micro_phase_operations(state, groups, phase, fuse_density, multiprocessors)
            state.context.resources[Symbol(:density_, phase)] = batches
            state.context.resources[Symbol(:separate_, phase)] = separate
            schedules[Symbol(phase, :_phase)] = PhaseSchedule(jobs, accesses)
        end
    end
    for (phase, groups) in ((:region, state.model.region_groups), (:edge, state.model.edge_groups))
        jobs, accesses = PhaseJob[], PhaseAccess[]
        for (index, group) in enumerate(groups)
            access = mechanism_access!(PhaseAccess(), state, group, phase, axes(group.data, 1))
            kind, group_index = state.context.resources[:storage_identity][group.layout.data]::Tuple{Symbol, Int}
            rows = BitSet(axes(group.data, 1))
            for binding in axes(group.layout.exposure_reads, 2)
                field = Int(group.layout.exposure_reads[1, binding])
                exposure = Int(group.layout.exposure_reads[2, binding])
                add_field_access!(access.writes, state, group, kind, group_index, field, rows)
                # Edge reads use a frozen snapshot/history. REGION reads use
                # live storage and must wait for any preceding alias writer.
                phase == :region &&
                    add_access!(access.reads, (:exposure, 0, exposure), group.layout.owners)
            end
            for binding in axes(group.layout.exposure_writes, 2)
                field = Int(group.layout.exposure_writes[1, binding])
                exposure = Int(group.layout.exposure_writes[2, binding])
                add_field_access!(access.reads, state, group, kind, group_index, field, rows)
                if phase == :region
                    add_access!(access.writes, (:exposure, 0, exposure), group.layout.owners)
                else
                    add_field_access!(access.writes, state, group, kind, group_index, field, rows)
                    edge = state.layout.macro_model.edges[index]
                    owners =
                        group.layout.exposure_writes[3, binding] == 1 ? edge.sources : edge.targets
                    # Micro-owned coupling is accumulated in the separate input bank.
                    # Only live REGION destinations alias a POINTER to an exposure.
                    live = Iterators.filter(owner -> region_owns_exposure(state.layout.macro_model, owner, exposure), owners)
                    add_access!(access.adds, (:exposure, 0, exposure), live)
                end
            end
            push!(jobs, PhaseJob(false, index))
            push!(accesses, access)
        end
        schedules[Symbol(phase, :_phase)] = PhaseSchedule(jobs, accesses)
    end
    prepare_phase_contexts!(state, schedules, stream_count)
    return nothing
end

# Preserve model write/read order while allowing independent jobs to overlap.
function PhaseSchedule(jobs, accesses)
    predecessors = [Int[] for _ in jobs]
    levels = ones(Int, length(jobs))
    for next in eachindex(jobs), previous in 1:(next - 1)
        if phase_dependency(accesses[previous], accesses[next])
            push!(predecessors[next], previous)
            levels[next] = max(levels[next], levels[previous] + 1)
        end
    end
    return PhaseSchedule(jobs, predecessors, levels)
end

function mechanism_access!(access, state, group, phase, rows)
    ir = group.mechanism.ir
    block = get(ir.blocks, :breakpoint, nothing)
    block === nothing && return access
    effects = block.effects
    access.barrier |= publishes_events(effects)
    executed = executed_accesses(block, ir, phase)
    kind, index = state.context.resources[:storage_identity][group.layout.data]::Tuple{Symbol, Int}
    global_index = findfirst(
        candidate -> candidate.mechanism.ir.source_digest == ir.source_digest,
        state.layout.globals,
    )
    row_set = BitSet(rows)
    nodes = BitSet(node for row in rows for node in (group.layout.nodes[row],) if node != 0)
    for field in ir.fields, column in fieldcolumns(field)
        read = field.name in executed.reads
        write = field.name in executed.writes
        read || write || continue
        if field.scope == :pointer
            for row in rows
                source = VariableRef(kind, index, row, column)
                target = state.model.aliases[source]
                read && add_reference_access!(access.reads, target)
                write && add_reference_access!(access.writes, target)
            end
        elseif field.scope == :global
            key = (:global, something(global_index), column)
            read && add_access!(access.reads, key, (1,))
            write && add_access!(access.writes, key, (1,))
        else
            key = (kind, index, column)
            read && add_access!(access.reads, key, row_set)
            write && add_access!(access.writes, key, row_set)
        end
    end
    # A later receive may observe the voltage snapshot saved by this phase.
    # Managed aliases must see this implicit write in the same storage DAG.
    if has_private_receive_voltage(ir)
        add_access!(access.reads, (:voltage, 0, 0), nodes)
        add_access!(access.writes, (kind, index, fieldindex(ir, :v)), row_set)
    end
    # Execution inputs and ion transfers address storage outside the mechanism.
    for (name, input) in ir.inputs
        input == VoltageInput &&
            name in executed.reads &&
            add_access!(access.reads, (:voltage, 0, 0), nodes)
    end
    ion_rows = [
        BitSet(
            group.layout.ion_rows[row, slot] for row in rows if group.layout.ion_rows[row, slot] != 0
        ) for slot in axes(group.layout.ion_rows, 2)
    ]
    for binding in axes(group.layout.ion_reads, 2)
        field = group.layout.ion_reads[1, binding]
        ion = group.layout.ion_reads[2, binding]
        slot = group.layout.ion_reads[3, binding]
        add_access!(access.reads, (:ion, 0, Int(ion)), ion_rows[slot])
        add_field_access!(access.writes, state, group, kind, index, Int(field), row_set)
    end
    if phase == :current
        # The current wrapper reads NODEV for both voltage probes, even when
        # the MOD body does not explicitly name its voltage input.
        add_access!(access.reads, (:voltage, 0, 0), nodes)
        sums = access.adds
        for field in (
            input_value(group.context.phases.current_fields)...,
            input_value(group.context.phases.electrode_fields)...,
        )
            add_field_access!(access.reads, state, group, kind, index, Int(field), row_set)
        end
        add_access!(sums, (:rhs, 0, 0), nodes)
        add_access!(sums, (:diagonal, 0, 0), nodes)
        for binding in axes(group.layout.ion_writes, 2)
            column = Int(group.layout.ion_writes[2, binding])
            slot = group.layout.ion_writes[3, binding]
            field = Int(group.layout.ion_writes[1, binding])
            add_field_access!(access.reads, state, group, kind, index, field, row_set)
            if column == 4
                add_access!(sums, (:ion, 0, column), ion_rows[slot])
                add_access!(sums, (:ion, 0, column + 1), ion_rows[slot])
            else
                add_access!(access.writes, (:ion, 0, column), ion_rows[slot])
            end
        end
    else
        for binding in axes(group.layout.ion_writes, 2)
            column = Int(group.layout.ion_writes[2, binding])
            slot = group.layout.ion_writes[3, binding]
            column == 4 && continue
            field = Int(group.layout.ion_writes[1, binding])
            add_field_access!(access.reads, state, group, kind, index, field, row_set)
            add_access!(access.writes, (:ion, 0, column), ion_rows[slot])
        end
    end
    return access
end

"""Keep shared writers and cross-row aliases ordered; allow independent rows to use GPU lanes."""
function serial_group_instances(state, plan::MechanismLayout)
    ir = plan.mechanism.ir
    (has_shared_writes(ir) || has_voltage_writeback(ir)) && return true
    # Serialize rows on the same node when a mechanism reads the accumulated ion current
    # or writes a concentration or reversal potential.
    ion_reads = Set((column, slot) for (_, column, slot) in eachcol(plan.ion_reads))
    if any(
        (column != 4 || (column, slot) in ion_reads) for
        (_, column, slot) in eachcol(plan.ion_writes)
    )
        occupied = BitSet()
        for node in plan.nodes
            node == 0 && continue
            node in occupied && return true
            push!(occupied, node)
        end
    end
    has_pointers(ir) || return false
    kind, index = state.context.resources[:storage_identity][plan.data]::Tuple{Symbol, Int}
    readers, writers = Dict{VariableRef, Int}(), Dict{VariableRef, Int}()
    # A POINTER may alias another row's ordinary voltage, ion or ROI access.
    read_names = Set{Symbol}()
    foreach(block -> union!(read_names, block.effects.reads), values(ir.blocks))
    reads_voltage =
        has_membrane_current(ir) || has_private_receive_voltage(ir) || has_event_initializer(ir) ||
        any(binding -> last(binding) == VoltageInput && first(binding) in read_names, ir.inputs)
    global_group = findfirst(
        group -> group.mechanism.ir.source_digest == ir.source_digest,
        state.layout.globals,
    )
    for row in axes(plan.data, 1)
        node = plan.nodes[row]
        if node != 0
            reads_voltage &&
                remember_row_access!(readers, VariableRef(:voltage, 0, node, 0), row)
            for (access, bindings) in ((readers, plan.ion_reads), (writers, plan.ion_writes))
                for (_, column, slot) in eachcol(bindings)
                    ion_row = plan.ion_rows[row, slot]
                    remember_row_access!(
                        access,
                        VariableRef(:ion, 0, ion_row, column),
                        row,
                    )
                    # Ionic current evaluation also accumulates di/dv. A
                    # POINTER in another row can observe or overwrite it.
                    if access === writers && column == 4
                        remember_row_access!(
                            writers,
                            VariableRef(:ion, 0, ion_row, 5),
                            row,
                        )
                    end
                end
            end
        end
        for field in ir.fields, column in fieldcolumns(field)
            field.scope == :global && field.name in read_names || continue
            remember_row_access!(
                readers,
                VariableRef(:global, something(global_group), 0, column),
                row,
            )
        end
        if ir.role == :region
            for (access, bindings) in
                ((readers, plan.exposure_reads), (writers, plan.exposure_writes))
                for column in view(bindings, 2, :)
                    remember_row_access!(
                        access,
                        VariableRef(:exposure, 0, plan.owners[row], column),
                        row,
                    )
                end
            end
        elseif ir.role == :macro2micro
            # The trigger reads REGION-owned fields from the live exposure bank.
            # Micro-owned inputs come from the exchange buffer, outside POINTER reach.
            owner = plan.owners[row]
            for column in view(plan.exposure_reads, 2, :)
                region_owns_exposure(state.layout.macro_model, owner, column) || continue
                remember_row_access!(readers, VariableRef(:exposure, 0, owner, column), row)
            end
        elseif ir.role == :macro2macro
            edge = state.layout.macro_model.edges[index]
            # READ bindings use frozen history/snapshots; only macro-owned
            # writes touch the live exposure bank addressable by POINTER.
            for binding in axes(plan.exposure_writes, 2)
                column, direction =
                    plan.exposure_writes[2, binding], plan.exposure_writes[3, binding]
                owner = direction == 1 ? edge.sources[row] : edge.targets[row]
                region_owns_exposure(state.layout.macro_model, owner, column) || continue
                remember_row_access!(
                    writers,
                    VariableRef(:exposure, 0, owner, column),
                    row,
                )
            end
        end
    end
    for field in ir.fields
        field.scope == :pointer || continue
        read = any(block -> field.name in block.effects.reads, values(ir.blocks))
        write = any(block -> field.name in block.effects.writes, values(ir.blocks))
        read || write || continue
        for column in fieldcolumns(field), row in axes(plan.data, 1)
            source = VariableRef(kind, index, row, column)
            target = state.model.aliases[source]
            if target.kind == kind && target.group == index
                target.row != row && return true
                continue
            end
            if write
                get(readers, target, row) != row && return true
                get(writers, target, row) != row && return true
                writers[target] = row
            end
            if read
                get(writers, target, row) != row && return true
                # -1 represents multiple independent readers. A later writer
                # then conflicts regardless of which reader was encountered last.
                readers[target] = get(readers, target, row) == row ? row : -1
            end
        end
    end
    return false
end

# Shared ion and POINTER dependencies separate otherwise fusible density operations.
function micro_phase_operations(state, groups, phase, fuse, multiprocessors)
    batches, separate, jobs, accesses = NamedTuple[], MechanismState[], PhaseJob[], PhaseAccess[]
    pending = MechanismState[]
    pending_access = PhaseAccess()
    for group in groups
        getproperty(group.context.phases, phase) || continue
        size(group.data, 1) == 0 && continue
        ir = group.mechanism.ir
        effects = ir.blocks[:breakpoint].effects
        access = mechanism_access!(PhaseAccess(), state, group, phase, axes(group.data, 1))
        eligible =
            fuse &&
            ir.kind == :density &&
            !serial_instances(ir) &&
            !publishes_events(effects)
        if !eligible || phase_dependency(pending_access, access)
            pending_access = flush_density!(
                pending, pending_access, batches, separate, jobs, accesses, phase, multiprocessors,
            )
        end
        if eligible
            push!(pending, group)
            for (destination, source) in (
                    (pending_access.reads, access.reads),
                    (pending_access.writes, access.writes),
                    (pending_access.adds, access.adds),
                ),
                (key, rows) in source

                add_access!(destination, key, rows)
            end
        else
            push!(separate, group)
            push!(jobs, PhaseJob(false, length(separate)))
            push!(accesses, access)
        end
    end
    flush_density!(pending, pending_access, batches, separate, jobs, accesses, phase, multiprocessors)
    return batches, separate, jobs, accesses
end

function flush_density!(pending, access, batches, separate, jobs, accesses, phase, multiprocessors)
    isempty(pending) && return access
    if length(pending) == 1
        push!(separate, only(pending))
        push!(jobs, PhaseJob(false, length(separate)))
    else
        push!(batches, density_operations(pending, phase, multiprocessors))
        push!(jobs, PhaseJob(true, length(batches)))
    end
    push!(accesses, access)
    empty!(pending)
    return PhaseAccess()
end

# Storage collection and phase dependence.

function add_access!(access::ResourceAccess, key::ResourceKey, rows)
    isempty(rows) && return nothing
    union!(get!(BitSet, access, key), rows)
    return nothing
end

function remember_row_access!(access, reference, row)
    access[reference] = get(access, reference, row) == row ? row : -1
    return nothing
end

function add_reference_access!(access, reference::VariableRef)
    key = (reference.kind, reference.group, reference.field)
    add_access!(access, key, (reference.kind == :global ? 1 : reference.row,))
end

"""Implicit transfers use the same GLOBAL identity as generated MOD accesses."""
function add_field_access!(access, state, group, kind, index, field, rows)
    if fieldinfo(group.mechanism.ir, field).scope == :global
        shared = global_index(state.layout, group.mechanism)
        add_access!(access, (:global, shared, field), (1,))
    else
        add_access!(access, (kind, index, field), rows)
    end
    return nothing
end

function overlapping_access(left::ResourceAccess, right::ResourceAccess)
    for (key, rows) in left
        other = get(right, key, nothing)
        other !== nothing && !isdisjoint(rows, other) && return true
    end
    return false
end

function phase_dependency(first::PhaseAccess, second::PhaseAccess)
    (first.barrier || second.barrier) && return true
    return overlapping_access(first.writes, second.reads) ||
           overlapping_access(first.writes, second.writes) ||
           overlapping_access(first.writes, second.adds) ||
           overlapping_access(first.reads, second.writes) ||
           overlapping_access(first.reads, second.adds) ||
           overlapping_access(first.adds, second.reads) ||
           overlapping_access(first.adds, second.writes)
end

# Resolve declared selections against the prepared model layout.

function resolve_reference(layout::ModelLayout, selection::VariableSelection)
    owns_layout(selection.model, layout) ||
        throw(ArgumentError("variable selection belongs to another model"))
    return selection.function_(layout, selection.arguments...; selection.keywords...)
end

function region_variable(layout::ModelLayout, target::ROI, field; index::Int = 1)
    index == 1 || throw(BoundsError())
    owner = target.index
    plan = layout.macro_model
    column = findfirst(==(field), plan.exposures)
    if column === nothing || !(region_owns_exposure(plan, owner, column) ||
                               field in get(target.model.micro_exposures, owner, ()))
        throw(ArgumentError("ROI $(target.label) does not expose $field"))
    end
    return VariableRef(:exposure, 0, owner, column)
end

spike_variable(::ModelLayout) = VariableRef(:spike, 0, 0, 0)
function spike_variable(layout::ModelLayout, source::SpikeSource)
    row = source.model isa MicroModel ? source.index : layout.micro.fanout.micro_sources + source.index
    return VariableRef(:spike, 0, row, 0)
end

# Resolve mechanism groups, compartment locations and GLOBAL storage.

function reference_group(layout::ModelLayout, kind::Symbol, index::Integer)
    kind == :mechanism && return layout.micro.groups[index]
    kind == :region && return layout.macro_model.groups[index]
    kind == :edge && return layout.macro_model.edges[index].group
    kind == :output && return layout.outputs[index].group
    kind == :input && return layout.inputs[index]
    throw(ArgumentError("$kind does not select a mechanism group"))
end

function global_index(layout::ModelLayout, mechanism)
    compiled = mechanism isa CompiledMechanism ? mechanism : nothing
    name = compiled === nothing ? Symbol(mechanism) : nothing
    matches, index = 0, 0
    for (candidate, group) in enumerate(layout.globals)
        matched =
            compiled === nothing ? group.mechanism.ir.name == name :
            group.mechanism.ir.source_digest == compiled.ir.source_digest
        matched || continue
        matches += 1
        index = candidate
    end
    matches == 1 || throw(ArgumentError("expected exactly one matching GLOBAL mechanism"))
    return index
end

function reference_groups(layout::ModelLayout, kind::Symbol)
    kind == :mechanism && return layout.micro === nothing ? () : layout.micro.groups
    kind == :region &&
        return layout.macro_model === nothing ? () : layout.macro_model.groups
    kind == :edge && return layout.macro_model === nothing ? () :
           (edge.group for edge in layout.macro_model.edges)
    kind == :output && return (output.group for output in layout.outputs)
    kind == :input && return layout.inputs
    throw(ArgumentError("$kind does not select a mechanism group"))
end

"""Resolve a named field in any compiled mechanism group, including MIND transforms."""
function mechanism_variable(
    layout::ModelLayout,
    kind::Symbol,
    group_index::Integer,
    row::Integer,
    field;
    index::Integer = 1,
)
    group = reference_group(layout, kind, group_index)
    1 <= row <= size(group.data, 1) || throw(ArgumentError("invalid mechanism row"))
    info = fieldinfo(group.mechanism.ir, Symbol(field))
    1 <= index <= fieldwidth(info) || throw(BoundsError(fieldcolumns(info), index))
    for (name, input) in group.mechanism.ir.inputs
        name == info.name || continue
        if input == VoltageInput
            node = group.nodes[row]
            node > 0 || throw(ArgumentError("this mechanism has no cable voltage location"))
            return VariableRef(:voltage, 0, node, 0)
        end
        throw(ArgumentError("$name is an execution input, not persistent mechanism storage"))
    end
    if info.scope == :global
        return VariableRef(:global, global_index(layout, group.mechanism),
            0, info.offset + index - 1)
    end
    return VariableRef(kind, group_index, row, info.offset + index - 1)
end

function voltage_variable(layout::ModelLayout, cell::Cell; section = :soma, x = 0.5)
    micro = layout.micro
    node = location_node(micro.locations[cell.index], Symbol(section), Float64(x))
    return VariableRef(:voltage, 0, node, 0)
end

function mechanism_variable(layout::ModelLayout, point::PointProcess, field; index::Integer = 1)
    micro = layout.micro
    group, row = micro.point_group[point.index], micro.point_row[point.index]
    return mechanism_variable(layout, :mechanism, group, row, field; index)
end

function mechanism_variable(
    layout::ModelLayout,
    cell::Cell,
    mechanism,
    field;
    section = :soma,
    x = 0.5,
    index::Integer = 1,
)
    micro = layout.micro
    node = range_node(micro.locations[cell.index], section, x)
    group_index, row = 0, 0
    for (candidate, group) in enumerate(micro.groups)
        ir = group.mechanism.ir
        ir.kind == :density && (
            mechanism isa CompiledMechanism ? ir.source_digest == mechanism.ir.source_digest :
            ir.name == Symbol(mechanism)
        ) || continue
        # Independent density rows follow sorted cable-node order. Stateful
        # serial groups retain logical order and require a linear location search.
        position = if serial_instances(ir)
            findfirst(==(node), group.nodes)
        else
            found = searchsortedfirst(group.nodes, node)
            found <= length(group.nodes) && group.nodes[found] == node ? found : nothing
        end
        position === nothing && continue
        group_index == 0 ||
            throw(ArgumentError("location must contain exactly one matching density mechanism"))
        group_index, row = candidate, position
    end
    group_index != 0 ||
        throw(ArgumentError("location must contain exactly one matching density mechanism"))
    return mechanism_variable(layout, :mechanism, group_index, row, field; index)
end

"""Select a shared MOD field, independent of any particular mechanism instance."""
function global_variable(layout::ModelLayout, mechanism, field; index::Integer = 1)
    group = global_index(layout, mechanism)
    info = fieldinfo(layout.globals[group].mechanism.ir, Symbol(field))
    info.scope == :global || throw(ArgumentError("$field is not a shared GLOBAL"))
    1 <= index <= fieldwidth(info) || throw(BoundsError(fieldcolumns(info), index))
    return VariableRef(:global, group, 0, info.offset + index - 1)
end

"""Select an ion concentration, reversal or current, such as `:cai`, `:eca` or `:ica`."""
function ion_variable(layout::ModelLayout, cell::Cell, field; section = :soma, x = 0.5)
    micro = layout.micro
    slot = ion_field_slot(micro.ion_names, Symbol(field))
    slot === nothing && throw(ArgumentError("unknown ion field $field"))
    species, column = slot
    node = range_node(micro.locations[cell.index], section, x)
    row = get(micro.ion_locations, (node, species), 0)
    row != 0 || throw(ArgumentError("ion $species is not present at this location"))
    return VariableRef(:ion, 0, row, column)
end

"""Resolve the weight component of this exact incoming edge."""
function connection_weight(layout::ModelLayout, connection::SynapticConnection; index::Int = 1)
    target = layout.micro.edge_targets[connection.index]
    arity = connection.model.points[target].definition.arity
    1 <= index <= arity || throw(BoundsError(1:arity, index))
    return VariableRef(:weight, 0, connection.index, index)
end

"""Map a stable declaration to its packed mechanism row without changing RNG identities."""
function rule_variable(layout::ModelLayout, rule::RegionalRule{Role}, field; index::Int = 1) where {Role}
    declaration = rule.index
    if Role === :region
        group = layout.macro_model.region_group[declaration]
        row = searchsortedfirst(layout.macro_model.groups[group].owners, declaration)
        return mechanism_variable(layout, :region, group, row, field; index)
    elseif Role === :edge
        group, row = layout.macro_model.projection_rows[declaration]
        group != 0 || throw(ArgumentError("a projection with zero connectome weight has no mechanism state"))
        return mechanism_variable(layout, :edge, group, row, field; index)
    end
    identity = UInt64(Role === :input ? declaration - 1 : declaration)
    for (group_index, group) in enumerate(reference_groups(layout, Role))
        row = searchsortedfirst(group.logical_ids, identity)
        row <= length(group.logical_ids) && group.logical_ids[row] == identity || continue
        return mechanism_variable(layout, Role, group_index, row, field; index)
    end
    throw(BoundsError(reference_groups(layout, Role), declaration))
end
