# CPU declarations owned by the public MIND API.

mutable struct ModelDeclaration
    micro::MicroModel
    macro_model::Union{Nothing, MacroModel}
end

const declarations = Ref{ModelDeclaration}()
const running = Threads.Atomic{Bool}(false)

function require_declaration()
    !running[] && !declarations[].micro.runtime.started ||
        throw(ArgumentError("finish model and recording declarations before mind.run"))
    return nothing
end

"""Set the model's root seed, temperature (°C) or global finitialize ion concentrations (mM).

The default seed is 1 and temperature is 6.3 °C. Set the seed before creating
cells. Placement and MOD mechanisms use separate Philox streams.
For example, `mind.configure(celsius=34, ions=(ca=(internal=7e-4, external=1.8),))`
sets the global values used when ion style requests concentration initialization.
Read-only concentrations retain their segment values. Supply local concentrations
and reversal potentials in the mechanism insertion parameters, e.g. `params=(cai=3e-4,)`.
"""
function configure(; seed::Integer = declarations[].micro.runtime.seed,
    celsius::Real = declarations[].micro.runtime.celsius, ions = (;))
    require_declaration()
    micro = declarations[].micro
    runtime = micro.runtime
    root = UInt32(seed)
    root == runtime.seed || isempty(micro.cells) ||
        throw(ArgumentError("set the model seed before creating populations"))
    temperature = Float64(celsius)
    isfinite(temperature) && temperature > -273.15 || throw(ArgumentError("invalid temperature"))
    species = copy(runtime.ions)
    for (name, changes) in pairs(ions)
        key = Symbol(name)
        prior = get(species, key, nothing)
        defaults = prior === nothing ? (;) : (; prior.valence, prior.internal, prior.external)
        setting = IonSpecies(; defaults..., changes...)
        if prior !== nothing && prior.valence !== nothing && setting.valence != prior.valence
            throw(ArgumentError("cannot change registered valence for ion $key"))
        end
        species[key] = setting
    end
    runtime.ions = species
    runtime.seed, runtime.celsius = root, temperature
    return nothing
end

# Connect neuron locations and ROIs through their declared mechanisms.

"""
    mind.connect(source, target; weight=1.0, delay=0.0)

Deliver events to the target's NET_RECEIVE block. Each connection owns its
delay (ms) and weights. Connections can share both sources and targets.
"""
function connect(source::Union{PointProcess, SpikeSource}, target::PointProcess; weight = 1.0, delay = 0.0)
    require_declaration()
    model = target.model
    owner = source.model isa MicroModel ? source.model : source.model.micro
    owner === model === declarations[].micro ||
        throw(ArgumentError("source and target must belong to the current model"))
    arity = model.points[target.index].definition.arity
    arity >= 0 || throw(ArgumentError("target has no NET_RECEIVE block"))
    source_index = event_source_index(source)
    source.model isa MacroModel && (source_index = -source_index)
    values = weight isa Real ? Float64(weight) : vec(collect(Float64, weight))
    latency = Float64(delay)
    (values isa Float64 ? isfinite(values) : all(isfinite, values)) &&
        isfinite(latency) && latency >= 0.0 || throw(ArgumentError("invalid connection weight or delay"))
    (values isa Float64 ? 1 : length(values)) <= arity ||
        throw(DimensionMismatch("too many NET_RECEIVE weights"))

    key, endpoint = Int32(source_index), Int32(target.index)
    connections = model.connections
    primary = values isa Float64 ? values : isempty(values) ? 0.0 : first(values)
    push!(connections.targets, endpoint)
    push!(connections.weights, primary)
    push!(connections.delays, latency)
    index = length(connections)
    indices = get(connections.sources, key, IndexList{Int64}())
    connections.sources[key] = append_index!(connections.arena, indices, Int64(index))
    if values isa AbstractVector && length(values) > 1
        model.connection_weights[index] = values
    end
    model.weight_columns = max(model.weight_columns, arity)
    return SynapticConnection(model, index)
end

"""
    roi.connect(; source, mechanism, params=(;), initial_state=(;))

An ROI source uses a MACRO2MACRO projection with connectome weight and delay.
Micro event sources or named field references use a MICRO2MACRO rule.
"""
function connect_models!(target::ROI;
    source::Union{ROI, PointProcess, SpikeSource{MicroModel}, AbstractVector, NamedTuple},
    mechanism, params = NamedTuple(), initial_state = NamedTuple())
    require_declaration()
    if !(source isa ROI)
        return connect_micro_macro!(source, target, mechanism, params, initial_state)
    end
    model = target.model
    source.model === model || throw(ArgumentError("ROIs belong to different models"))
    compiled = resolve_mechanism(mechanism)
    compiled.ir.role == :macro2macro || throw(ArgumentError("expected MIND MACRO2MACRO mechanism"))
    parameters = parameter_values(params, compiled.ir)
    state = parameter_values(initial_state, compiled.ir; state = true)
    push!(model.projections, MacroProjection(source.index, target.index, compiled, parameters, state))
    rule = RegionalRule{:edge}(model, length(model.projections))
    if model.connectivity.weights[target.index, source.index] != 0.0 && has_pointers(compiled.ir)
        capture_pointers!(rule, compiled, parameters)
    end
    return rule
end

# Micro event sources, recurrent connections and micro-to-macro outputs.

function add_micro_source!(model::MicroModel)
    push!(model.sources, 0)
    return SpikeSource(model, length(model.sources))
end

function register_source(::Union{Nothing, CellSection} = nothing; threshold = nothing)
    missing_inputs = isnothing(threshold) ? "field and threshold" : "field"
    throw(ArgumentError("missing detector $missing_inputs. Use register_source(site[:v]; threshold=0.0) for membrane voltage"))
end

"""Register upward crossings of a scalar field at the given threshold.

Select site[:v] for membrane voltage (mV) or a field such as synapse[:g] for
conductance. Registering the same field again updates its shared threshold.
"""
function register_source(source::VariableSelection; threshold::Real)
    require_declaration()
    model = declarations[].micro
    source.model === model || throw(ArgumentError("spike source belongs to another model"))
    target = first(source.arguments)
    element = get(source.keywords, :index, 1)
    if target isa Cell
        cell, section, x, point = target.index, source.keywords.section, source.keywords.x, 0
        mechanism = source.function_ === mechanism_variable ? source.arguments[2] : nothing
        field = source.function_ === voltage_variable ? :v : last(source.arguments)
    elseif target isa PointProcess
        cell, section, x, point = 0, :none, 0.0, target.index
        mechanism = model.points[point].definition.mechanism
        field = last(source.arguments)
    else
        throw(ArgumentError("a threshold detector requires a cell or point-process variable"))
    end
    cutoff = Float64(threshold)
    isfinite(cutoff) || throw(ArgumentError("spike threshold must be finite"))
    # Voltage and RANGE references use the same compartment mapping as recordings.
    key = nothing
    kind = mechanism === nothing ? (field == :v ? :voltage : :ion) : :mechanism
    exact_voltage = mechanism === nothing || point != 0
    owner, name, coordinate = cell, section, x
    key_field, key_element = field, element
    digest = mechanism === nothing ? "" : mechanism.ir.source_digest
    if mechanism !== nothing
        info = fieldinfo(mechanism.ir, field)
        1 <= element <= fieldwidth(info) || throw(BoundsError(fieldcolumns(info), element))
        if any(
            binding -> first(binding) == field && last(binding) == VoltageInput,
            mechanism.ir.inputs,
        )
            kind, digest, key_field, key_element = :voltage, "", :v, 1
            if point != 0
                instance = model.points[point]
                owner, name, coordinate = instance.cell, instance.definition.section, instance.definition.x
            end
        elseif info.scope == :global
            key = (:global, 0, 0, digest, field, element)
        elseif point != 0
            key = (:point, point, 0, digest, field, element)
        end
    end
    if key === nothing
        layout = model.populations[model.cells[owner].population].morphology.layout
        node = kind == :voltage && exact_voltage ? location_node(layout, name, coordinate) :
            range_node(layout.section_nodes, name, coordinate)
        key = (kind, owner, Int(node), digest, key_field, key_element)
    end
    model.threshold_order += 1
    setting = (model.threshold_order, cutoff)
    detector = get(model.variable_detectors, key, nothing)
    if detector === nothing
        handle = add_micro_source!(model)
        detector = SpikeDetectorDefinition(handle.index, source, setting)
        push!(model.detectors, detector)
        model.variable_detectors[key] = detector
    else
        detector.threshold_setting = setting
    end
    return SpikeSource(model, detector.source)
end

event_source_index(source::SpikeSource) = source.index

function event_source_index(point::PointProcess)
    source = point.model.points.sources[point.index]
    source != 0 && return Int(source)
    name = point.model.points[point.index].definition.mechanism.ir.name
    throw(ArgumentError("$name does not emit events from NET_RECEIVE. For threshold detection, select a field and give its threshold."))
end

"""Create a reusable external event stimulus with explicit emission times in ms."""
function stimulus(; times::AbstractVector)
    require_declaration()
    values = times isa AbstractVector{Float64} ? times : collect(Float64, times)
    all(t -> isfinite(t) && t >= 0.0, values) || throw(ArgumentError("invalid spike time"))
    model = declarations[].micro
    source = add_micro_source!(model)
    append_inputs!(model.pattern_inputs, values, Int32(source.index))
    return source
end

"""Create a location-independent ARTIFICIAL_CELL. Its NET_RECEIVE block can receive events.
Pass the object as a source if the mechanism emits events with net_event.
"""
function stimulus(mechanism::Union{Symbol, AbstractString, CompiledMechanism}; parameters...)
    require_declaration()
    model = declarations[].micro
    return create_pointprocess!(model, resolve_mechanism(mechanism), 0, :none, 0.0, (; parameters...))
end

"""Bind registered events or named continuous micro fields to a MICRO2MACRO mechanism.

Sources with the same ROI, mechanism, parameters and initial state share one
transform state. A vector binds unique event sources. For continuous-only readout, supply
a named tuple mapping MOD POINTER names to field references, e.g. `source=(vm=site[:v],)`.
"""
function connect_micro_macro!(source, region::ROI, mechanism, params, initial_state)
    model = region.model
    owned = get(model.micro_exposures, region.index, nothing)
    owned === nothing &&
        throw(ArgumentError("attach the micro model to its ROI before cross-scale binding"))
    compiled = resolve_mechanism(mechanism)
    compiled.ir.role == :micro2macro || throw(ArgumentError("expected MICRO2MACRO mechanism"))
    all(binding -> binding.exposure in owned, compiled.ir.bindings) ||
        throw(ArgumentError("MICRO2MACRO can write only the exposures owned by its local micro population"))
    parameters = parameter_values(params, compiled.ir)
    state = parameter_values(initial_state, compiled.ir; state = true)
    indices = if source isa NamedTuple
        isempty(source) && throw(ArgumentError("continuous input needs a named MOD POINTER binding"))
        for (name, input) in pairs(source)
            field = fieldinfo(compiled.ir, name)
            field.scope === :pointer || throw(ArgumentError("$name must be a MOD POINTER"))
            references = input isa AbstractVector ? input : (input,)
            all(ref -> ref isa VariableSelection && ref.model === model.micro, references) ||
                throw(ArgumentError("$name must refer to micro fields"))
            haskey(parameters, name) && throw(ArgumentError("duplicate binding for $name"))
            parameters[name] = captured_parameter(input, field)
        end
        Set{Int}()
    else
        sources = source isa AbstractVector ? source : (source,)
        isempty(sources) && throw(ArgumentError("empty event source list"))
        ids = Set{Int}()
        for item in sources
            item isa Union{PointProcess, SpikeSource{MicroModel}} && item.model === model.micro ||
                throw(ArgumentError("MICRO2MACRO requires event sources from the attached micro model"))
            push!(ids, event_source_index(item))
        end
        ids
    end
    for (index, output) in enumerate(model.outputs)
        if output.roi == region.index && isempty(output.sources) == (source isa NamedTuple) &&
           output.mechanism.ir.source_digest == compiled.ir.source_digest &&
           output.parameters == parameters &&
           output.initial_state == state
            union!(output.sources, indices)
            return RegionalRule{:output}(model, index)
        end
    end
    push!(
        model.outputs,
        MicroOutputBinding(region.index, compiled, indices, parameters, state),
    )
    rule = RegionalRule{:output}(model, length(model.outputs))
    has_pointers(compiled.ir) && capture_pointers!(rule, compiled, parameters)
    return rule
end

"""Register one stateful MACRO2MICRO rule; reuse it at each receiving cell location."""
function register_source(region::ROI; mechanism, params = NamedTuple(), initial_state = NamedTuple())
    require_declaration()
    model = region.model
    model === declarations[].macro_model || throw(ArgumentError("ROI belongs to another model"))
    compiled = resolve_mechanism(mechanism)
    compiled.ir.role == :macro2micro || throw(ArgumentError("expected MACRO2MICRO mechanism"))
    push!(
        model.inputs,
        MicroInputBinding(
            region.index,
            compiled,
            parameter_values(params, compiled.ir),
            parameter_values(initial_state, compiled.ir; state = true),
        ),
    )
    rule = RegionalRule{:input}(model, length(model.inputs))
    has_pointers(compiled.ir) && capture_pointers!(rule, compiled, last(model.inputs).parameters)
    return SpikeSource(model, rule.index)
end

"""Select voltage or an ion variable at this neuron location."""
function select_variable(site::CellSection, field::Symbol; index::Integer = 1)
    index == 1 || throw(BoundsError(1:1, index))
    resolver = field == :v ? voltage_variable : ion_variable
    arguments = field == :v ? (site.cell,) : (site.cell, field)
    return VariableSelection(resolver, site.cell.model, arguments, (; section = site.name, x = site.x))
end

"""Select a density mechanism field at this compartment."""
function select_variable(site::CellSection, mechanism, field::Symbol; index::Integer = 1)
    compiled = resolve_mechanism(mechanism)
    compiled.ir.kind == :density || throw(ArgumentError("select point-process fields on the inserted point process"))
    return VariableSelection(mechanism_variable, site.cell.model, (site.cell, compiled, field),
        (; section = site.name, x = site.x, index = Int(index)))
end

function select_variable(point::PointProcess, field::Symbol; index::Integer = 1)
    return VariableSelection(mechanism_variable, point.model, (point, field), (; index = Int(index)))
end

function select_variable(source::SpikeSource{MacroModel}, field::Symbol; index::Integer = 1)
    return select_variable(RegionalRule{:input}(source.model, source.index), field; index)
end

function select_variable(connection::SynapticConnection, field::Symbol; index::Integer = 1)
    field === :weight || throw(ArgumentError("a synaptic connection exposes its NET_RECEIVE weights"))
    return VariableSelection(connection_weight, connection.model, (connection,), (; index = Int(index)))
end

function select_variable(target::ROI, field::Symbol; index::Integer = 1)
    return VariableSelection(region_variable, target.model, (target, field), (; index = Int(index)))
end

function select_variable(rule::RegionalRule, field::Symbol; index::Integer = 1)
    return VariableSelection(rule_variable, rule.model, (rule, field), (; index = Int(index)))
end

"""Select a shared MOD GLOBAL by its mechanism name."""
function select_variable(runtime::ModelRuntime, mechanism, field::Symbol; index::Integer = 1)
    return VariableSelection(global_variable, runtime, (mechanism, field), (; index = Int(index)))
end

# Indexing names a field without allocating a recording buffer. Array elements are one-based.
const FieldOwner = Union{CellSection, PointProcess, SpikeSource, SynapticConnection, RegionalRule, ROI}
Base.getindex(owner::FieldOwner, field::Union{Symbol, AbstractString}, index::Integer = 1) =
    select_variable(owner, Symbol(field); index)
Base.getindex(site::CellSection, mechanism::Union{Symbol, AbstractString, CompiledMechanism},
    field::Union{Symbol, AbstractString}, index::Integer = 1) =
    select_variable(site, mechanism, Symbol(field); index)

"""Capture POINTER wiring with the mechanism's creation parameters."""
function capture_pointers!(owner, mechanism::CompiledMechanism, parameters)
    model = owner isa CellSection ? owner.cell.model : owner.model
    for (name, value) in (parameters isa AbstractVector ? parameters : pairs(parameters))
        field_index = get(mechanism.ir.fieldmap, Symbol(name), 0)
        field_index == 0 && continue
        field = mechanism.ir.fields[field_index]
        field.scope == :pointer || continue
        for index in 1:fieldwidth(field)
            selection = owner isa CellSection ? select_variable(owner, mechanism, field.name; index) :
                select_variable(owner, field.name; index)
            push!(model.runtime.bindings, selection => value)
        end
    end
    return nothing
end

# Object methods bind an owner without storing functions in model instances.

struct BoundMethod{F, T}
    function_::F
    owner::T
end

@inline (method::BoundMethod)(args...; kwargs...) = method.function_(method.owner, args...; kwargs...)
Base.Docs.getdoc(method::BoundMethod) = Base.Docs.doc(method.function_)

object_properties(::Type{Cell}) = (;
    gid = nothing, position = nothing, xnorm = nothing, ynorm = nothing, znorm = nothing,
    section = select_section, section_group = select_section_group,
    place = place_cell!, insert = insert_mechanism!,
    distance = model_distance,
)
object_properties(::Type{CellSection}) = (;
    name = nothing, x = nothing, insert = insert_mechanism!,
    coordinates = model_coordinates, distance = model_distance,
    record = select_record,
)
object_properties(::Type{SectionGroup}) = (; names = nothing, insert = insert_mechanism!)
object_properties(::Type{<:Union{PointProcess, SpikeSource, SynapticConnection, RegionalRule}}) = (; record = select_record)
object_properties(::Type{ROI}) = (;
    label = nothing, use_macro = attach_macro!, use_micro = attach_micro!,
    connect = connect_models!,
    record = select_record,
)
object_properties(::Type{Morphology}) = (;
    path_distance = cable_distance, segment_diameter = location_diameter,
)

const ModelObject = Union{
    Cell, CellSection, SectionGroup, PointProcess, SpikeSource, SynapticConnection, ROI, RegionalRule,
    Morphology,
}

@inline function Base.getproperty(object::ModelObject, name::Symbol)
    if object isa Cell && name === :position
        return getfield(object, :model).cells[getfield(object, :index)].position
    elseif object isa Cell && name in (:xnorm, :ynorm, :znorm)
        model = getfield(object, :model)
        axis = name === :xnorm ? 1 : name === :ynorm ? 2 : 3
        cell = model.cells[getfield(object, :index)]
        return normalized_coordinate(model.populations[cell.population].bounds, cell.position, axis)
    elseif object isa ROI && name === :label
        return getfield(object, :model).connectivity.labels[getfield(object, :index)]
    end
    method = get(object_properties(typeof(object)), name, nothing)
    return method === nothing ? getfield(object, name) : BoundMethod(method, object)
end

function Base.propertynames(object::ModelObject, private::Bool = false)
    names = keys(object_properties(typeof(object)))
    return private ? Tuple(unique((names..., fieldnames(typeof(object))...))) : names
end
