struct MicroOutputLayout
    group::MechanismLayout
    source_offsets::Vector{Int64}
    sources::Vector{Int32}
end

struct GlobalValues
    mechanism::CompiledMechanism
    values::Vector{Float64}
end

"""Validated physical timesteps and integrator settings owned by the model layout."""
struct RuntimeConfiguration
    dt_micro::Float64
    dt_macro::Float64
    micro_steps_per_macro::Int
    celsius::Float64
    secondorder::Int
end

"""The model's packed CPU layout and initial values for its device state."""
struct ModelLayout
    owner::ModelRuntime
    micro::Union{Nothing, MicroLayout}
    macro_model::Union{Nothing, MacroLayout}
    outputs::Vector{MicroOutputLayout}
    inputs::Vector{MechanismLayout}
    globals::Vector{GlobalValues}
    configuration::RuntimeConfiguration
    seed::UInt32
end


owns_layout(runtime::ModelRuntime, layout::ModelLayout) = layout.owner === runtime

owns_layout(model::MicroModel, layout::ModelLayout) = layout.micro !== nothing && model.runtime === layout.owner
owns_layout(model::MacroModel, layout::ModelLayout) = layout.macro_model !== nothing && model.runtime === layout.owner

"""Resolve declarations and pack them into the execution layout."""
function prepare_model!(model::Union{MicroModel, MacroModel}; dt_micro, dt_macro, secondorder::Integer)
    macro_model = model isa MacroModel ? model : nothing
    micro = model isa MicroModel ? model : model.micro
    if macro_model !== nothing && isempty(micro.cells) && isempty(micro.points) && isempty(micro.sources) &&
       isempty(macro_model.micro_exposures) && isempty(macro_model.inputs)
        micro = nothing
    end
    input_bindings = macro_model === nothing ? MicroInputBinding[] : macro_model.inputs

    micro_dt, macro_dt = Float64(dt_micro), Float64(dt_macro)
    isfinite(micro_dt) && micro_dt > 0.0 ||
        throw(ArgumentError("dt_micro must be positive and finite"))
    isfinite(macro_dt) && macro_dt > 0.0 ||
        throw(ArgumentError("dt_macro must be positive and finite"))
    secondorder in 0:2 || throw(ArgumentError("secondorder must be 0, 1 or 2"))
    micro_steps_per_macro = micro !== nothing && macro_model !== nothing ?
        integer_ratio(macro_dt, micro_dt, "dt_macro") : 0
    micro_steps_per_macro == 0 || (macro_dt = micro_steps_per_macro * micro_dt)

    micro_plan = micro === nothing ? nothing : pack_micro(micro, input_bindings)
    outputs, inputs = MicroOutputLayout[], MechanismLayout[]
    macro_plan = nothing
    if macro_model !== nothing
        available, names = roi_exposures(macro_model)
        macro_plan = pack_macro(macro_model, macro_dt, available, names)
        if micro_plan !== nothing
            outputs, inputs = pack_transforms(macro_model, available, names)
        end
    end
    globals = pack_globals(micro_plan, macro_plan, outputs, inputs)
    layout = ModelLayout(
        model.runtime,
        micro_plan,
        macro_plan,
        outputs,
        inputs,
        globals,
        RuntimeConfiguration(micro_dt, macro_dt, micro_steps_per_macro, model.runtime.celsius, Int(secondorder)),
        model.runtime.seed,
    )
    if micro_plan !== nothing
        for detector in micro.detectors
            reference = resolve_reference(layout, detector.variable)
            push!(micro_plan.detectors, SourceDetector(detector.source, reference, detector.threshold_setting))
        end
    end
    return layout, link_aliases(layout, model.runtime.bindings)
end

"""Group spike sources by physical variable and apply the last explicit threshold to each group."""
function shared_detectors(definitions, aliases)
    indices = Dict{VariableRef, Int}()
    variables = VariableRef[]
    sources_by_variable = Vector{Int32}[]
    settings = Tuple{Int, Float64}[]
    for definition in definitions
        variable = get(aliases, definition.variable, definition.variable)
        index = get!(indices, variable) do
            push!(variables, variable)
            push!(sources_by_variable, Int32[])
            push!(settings, definition.threshold_setting)
            length(variables)
        end
        settings[index] = max(settings[index], definition.threshold_setting)
        push!(sources_by_variable[index], definition.source)
    end
    offsets = Int32[1]
    sources = Int32[]
    for group in sources_by_variable
        append!(sources, group)
        push!(offsets, length(sources) + 1)
    end
    return (; variables, thresholds = last.(settings), offsets, sources)
end

"""Resolve the current, state and event bindings of a packed mechanism group."""
function mechanism_phase_bindings(plan::MechanismLayout)
    ir = plan.mechanism.ir
    # NET_RECEIVE reads the concentrations it uses and writes back ion STATE fields.
    event_block = get(ir.blocks, :net_receive, nothing)
    event_names = if event_block === nothing
        Set{Symbol}()
    else
        access = executed_accesses(
            event_block, ir, :event_initialize; body = event_block.body,
            callees = false,
        )
        union(access.reads, access.writes)
    end
    ion_events = Tuple(
        (Int32(field), Int32(column), Int32(slot), fieldinfo(ir, field).category == :state) for
        (field, column, slot) in eachcol(plan.ion_reads) if
        column in (2, 3) && fieldinfo(ir, field).name in event_names
    )
    currents = copy(ir.currents)
    for ion in ir.ions
        name = Symbol(:i, ion.name)
        name in ion.writes && push!(currents, name)
    end
    current_fields = Tuple(Int32(fieldindex(ir, name)) for name in unique!(currents))
    electrode_fields = Tuple(Int32(fieldindex(ir, name)) for name in ir.electrode_currents)
    breakpoint = get(ir.blocks, :breakpoint, nothing)
    effects = breakpoint === nothing ? nothing : breakpoint.effects
    compact = effects === nothing || !(effects.random || publishes_events(effects))
    concentration_slots = unique!(Int[slot for (_, column, slot) in eachcol(plan.ion_writes) if column in (2, 3)])
    has_current = !isempty(current_fields) || !isempty(electrode_fields)
    return (;
        ion_events, current_fields, electrode_fields, compact,
        current = breakpoint !== nothing &&
                  ir.kind != :artificial &&
                  has_current,
        advance = breakpoint !== nothing && (
            ir.role != :micro || !has_current || contains_solve(breakpoint.body)
        ),
        deferred_projection = !has_pointers(ir) && all(field -> fieldinfo(ir, field).scope != :global,
            view(plan.exposure_writes, 1, :)),
        concentration_rows = sort!(unique!(eltype(plan.ion_rows)[
            row for slot in concentration_slots
            for row in view(plan.ion_rows, :, slot) if row != 0
        ])),
    )
end


"""Resolve one set of shared MOD values per mechanism in the model layout."""
function pack_globals(micro, macro_model, outputs, inputs)
    micro_groups = micro === nothing ? () : micro.groups
    regions = macro_model === nothing ? () : macro_model.groups
    edges = macro_model === nothing ? () : macro_model.edges
    groups = (micro_groups, regions, (edge.group for edge in edges),
        (output.group for output in outputs), inputs)
    plans = GlobalValues[]
    indices = Dict{String, Int}()
    for group in Iterators.flatten(groups)
        ir = group.mechanism.ir
        fields = Iterators.filter(field -> field.scope == :global, ir.fields)
        isempty(fields) && continue
        index = get(indices, ir.source_digest, 0)
        values = index == 0 ? defaults(ir) : plans[index].values
        for field in fields, column in fieldcolumns(field)
            all(isnan, view(group.initial_overrides, :, column)) || throw(
                ArgumentError(
                    "GLOBAL $(ir.name).$(field.name) cannot have per-instance initial_state overrides",
                ),
            )
            value = isempty(group.data) ? field.default : group.data[1, column]
            data = group.data.columns[column]
            blocks = data isa ParameterColumn ? Iterators.partition(data, 8192) : data.blocks
            for (block_index, block) in enumerate(blocks)
                count = min(8192, size(group.data, 1) - (block_index - 1) * 8192)
                same = block isa UniformValues ? block.value == value : all(==(value), view(block, 1:count))
                same || throw(
                    ArgumentError(
                        "GLOBAL $(ir.name).$(field.name) needs one shared value; declare RANGE for per-instance values",
                    ),
                )
            end
            if index == 0
                values[column] = value
            else
                values[column] == value || throw(
                    ArgumentError(
                        "GLOBAL $(ir.name).$(field.name) differs between mechanism groups",
                    ),
                )
            end
        end
        if index == 0
            push!(plans, GlobalValues(group.mechanism, values))
            indices[ir.source_digest] = length(plans)
        end
    end
    return plans
end


"""Fill stable source indices from row offsets, consuming row ends as cursors."""
function adjacency_indices!(offsets, targets::AbstractVector{<:Integer})
    indices = Vector{Int32}(undef, offsets[end] - 1)
    for source in reverse(eachindex(targets))
        target = targets[source]
        target == 0 && continue
        offsets[target + 1] -= 1
        indices[offsets[target + 1]] = source
    end
    for index in 1:(length(offsets) - 1)
        offsets[index] = offsets[index + 1]
    end
    offsets[end] = length(indices) + 1
    return indices
end

function integer_ratio(numerator::Float64, denominator::Float64, name::AbstractString)
    ratio = numerator / denominator
    isfinite(ratio) && ratio > 0.0 ||
        throw(ArgumentError("$name must be positive and at least one base step"))
    rounded = round(Int, ratio)
    rounded >= 1 || throw(ArgumentError("$name must be at least one base step"))
    isapprox(ratio, rounded; rtol = 0.0, atol = 64.0 * eps(ratio)) ||
        throw(ArgumentError("$name must be an integer multiple of the base step"))
    return rounded
end

# Pack cross-scale transforms.

function pack_transforms(model::MacroModel, available, names)
    output_groups = MechanismRows[]
    output_offsets, output_sources = Vector{Int64}[], Vector{Int32}[]
    for (index, binding) in enumerate(model.outputs)
        validate_exposure_bindings(binding.mechanism, available, binding.roi, binding.roi)
        # Contiguous batches preserve cross-transform effects and alias order.
        if isempty(output_groups) ||
           last(output_groups).mechanism.ir.source_digest != binding.mechanism.ir.source_digest ||
           isempty(last(output_sources)) != isempty(binding.sources)
            push!(output_groups, MechanismRows(binding.mechanism))
            push!(output_offsets, Int64[1])
            push!(output_sources, Int32[])
        end
        group = last(output_groups)
        add_mechanism_row!(
            group;
            owner = binding.roi,
            logical_id = UInt64(index),
            params = binding.parameters,
            initial_state = binding.initial_state,
        )
        sources = last(output_sources)
        # Sort each source set once for deterministic source/reduction order.
        append!(sources, sort!(collect(binding.sources)))
        push!(last(output_offsets), length(sources) + 1)
    end
    outputs = [
        MicroOutputLayout(
            finish_group(group; exposures = names),
            output_offsets[index],
            output_sources[index],
        ) for (index, group) in enumerate(output_groups)
    ]
    # Pack contiguous inputs while retaining their logical instance IDs.
    point_count = length(model.micro.points)
    input_groups = MechanismRows[]
    for (index, binding) in enumerate(model.inputs)
        validate_exposure_bindings(binding.mechanism, available, binding.roi, binding.roi)
        if isempty(input_groups) ||
           last(input_groups).mechanism.ir.source_digest != binding.mechanism.ir.source_digest
            push!(input_groups, MechanismRows(binding.mechanism))
        end
        group = last(input_groups)
        add_mechanism_row!(
            group;
            owner = binding.roi,
            target = point_count + index,
            logical_id = UInt64(index - 1),
            params = binding.parameters,
            initial_state = binding.initial_state,
        )
    end
    inputs = [finish_group(group; exposures = names) for group in input_groups]
    return outputs, inputs
end

function validate_exposure_bindings(mechanism, available, source, target)
    for binding in mechanism.ir.bindings
        owner = binding.direction in (:read_source, :write_source) ? source : target
        binding.exposure in available[owner] || throw(
            ArgumentError(
                "ROI $owner does not expose $(binding.exposure) required by $(mechanism.ir.name)",
            ),
        )
    end
    return nothing
end

# Link managed model-variable aliases.

const MECHANISM_REFERENCE_KINDS = (:mechanism, :region, :edge, :output, :input)

function reference_field(layout::ModelLayout, ref::VariableRef)
    ir =
        ref.kind == :global ? layout.globals[ref.group].mechanism.ir :
        ref.kind in MECHANISM_REFERENCE_KINDS ?
        reference_group(layout, ref.kind, ref.group).mechanism.ir : return nothing
    return fieldinfo(ir, ref.field)
end

"""Link every declared POINTER. No GPU allocations or raw addresses enter this pass."""
function link_aliases(layout::ModelLayout, bindings)
    targets = Dict{VariableRef, VariableRef}()
    callback_values = Dict{Any, Any}()
    for (declaration, input) in bindings
        source = resolve_reference(layout, declaration)
        target = resolve_reference(layout, pointer_target(declaration, input, callback_values))
        haskey(targets, source) && throw(ArgumentError("duplicate POINTER binding"))
        targets[source] = target
    end
    path = VariableRef[]
    for kind in MECHANISM_REFERENCE_KINDS, (index, group) in enumerate(reference_groups(layout, kind))
        ir = group.mechanism.ir
        for field in ir.fields
            field.scope == :pointer || continue
            write = any(block -> field.name in block.effects.writes, values(ir.blocks))
            for column in fieldcolumns(field), row in axes(group.data, 1)
                source = VariableRef(kind, index, row, column)
                haskey(targets, source) || throw(
                    ModError(
                        field.location,
                        "unbound POINTER $(field.name), $kind group $index row $row",
                    ),
                )
                empty!(path)
                target = source
                while haskey(targets, target)
                    # More hops than binding keys necessarily repeat an alias.
                    length(path) < length(targets) ||
                        throw(ArgumentError("cyclic POINTER binding"))
                    push!(path, target)
                    target = targets[target]
                end
                target_field = reference_field(layout, target)
                target_field !== nothing &&
                    target_field.scope == :pointer &&
                    throw(ArgumentError("POINTER chain ends at an unbound alias"))
                if write
                    target_field !== nothing && target_field.category == :constant &&
                        throw(ArgumentError("CONSTANT fields cannot be changed"))
                end
                # Collapse the whole path, including aliases declared later.
                for alias in path
                    targets[alias] = target
                end
            end
        end
    end
    return targets
end

function pointer_target(source, target, callback_values)
    value = target
    if target isa Function
        key = (source.function_, source.model, source.arguments,
            Base.structdiff(source.keywords, (index = 0,)), target)
        value = get!(callback_values, key) do
            owner = first(source.arguments)
            location = nothing
            if owner isa Cell || owner isa PointProcess && owner.model.points[owner.index].cell != 0
                model = owner.model
                cell_index, section, x = if owner isa Cell
                    (owner.index, source.keywords.section, source.keywords.x)
                else
                    point = model.points[owner.index]
                    (point.cell, point.definition.section, point.definition.x)
                end
                cell = model.cells[cell_index]
                location = cell_location(cell, model.populations[cell.population], section, x)
            end
            target(location)
        end
    end
    value isa AbstractVector && (value = value[source.keywords.index])
    value isa VariableSelection || throw(ArgumentError("a POINTER target must be a declared variable"))
    return value
end
