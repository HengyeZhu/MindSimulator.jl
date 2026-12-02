# Ion species and styles.

"""Species-major ion rows indexed by presence bits within each 64-node block."""
struct IonLocations
    blocks::Dict{Tuple{Int32, Symbol}, Tuple{Int, UInt64}}
    count::Int
end

IonLocations() = IonLocations(Dict{Tuple{Int32, Symbol}, Tuple{Int, UInt64}}(), 0)
Base.length(locations::IonLocations) = locations.count

# Mechanism parameter binding.

"""Shared insertion structure; binding values name the instance parameter columns."""
mutable struct DensityDefinition
    index::Int
    mechanism::CompiledMechanism
    sections::Vector{Symbol}
    parameters::InstanceParameters
    bindings::Tuple
end

struct DensityBinding
    definition::DensityDefinition
    row::Int
end

"""Column storage for density declarations shared by a model's cell lists."""
struct DensityStore
    definitions::Vector{DensityDefinition}
    definition_ids::IndexColumn
    rows::IndexColumn
    arena::IndexArena
end

DensityStore() = DensityStore(DensityDefinition[], IndexColumn(), IndexColumn(), IndexArena())

mutable struct DensityBindings
    store::DensityStore
    indices::IndexList{Int64}
end

DensityBindings(store::DensityStore) = DensityBindings(store, IndexList{Int64}())

const SpatialBounds = NTuple{3, NTuple{2, Float64}}

struct PopulationSpace
    bounds::SpatialBounds
    shape::Symbol
end

mutable struct SpikeDetectorDefinition
    const source::Int
    const variable::VariableSelection
    threshold_setting::Tuple{Int, Float64}  # Explicit declaration order and value.
end

# Population morphology and cell instances.

struct PopulationGeometry
    morphology::Morphology
    bounds::Union{Nothing, SpatialBounds}
end

struct CellInstance
    population::Int
    gid::Int64
    position::NTuple{3, Float64}
    rotation::NTuple{4, Float64}
    anchor::NTuple{3, Float64}
    voltage::Float64
    section_voltages::Vector{Pair{Symbol, Float64}}
    bindings::DensityBindings
    density_sections::Dict{Symbol, BitSet}
end

mutable struct PointDefinition
    index::Int32
    mechanism::CompiledMechanism
    section::Symbol
    x::Float64
    arity::Int
    emits_events::Bool
    parameters::InstanceParameters
end

struct PointRef{S}
    owner::S
    index::Int
end

mutable struct PointStore <: AbstractVector{PointRef}
    definitions::Vector{PointDefinition}
    definition_ids::IndexColumn
    cells::IndexColumn
    rows::IndexColumn
    sources::IndexColumn
end

PointStore() = PointStore(PointDefinition[], IndexColumn(), IndexColumn(), IndexColumn(), IndexColumn())

mutable struct MicroModel
    runtime::ModelRuntime
    populations::Vector{PopulationGeometry}
    cells::Vector{CellInstance}
    density_definitions::Dict{Tuple{Int, Tuple, Any}, DensityDefinition}
    density_store::DensityStore
    points::PointStore
    point_definitions::Dict{Tuple{Int, Symbol, Float64, Any}, PointDefinition}
    pattern_inputs::InputSchedule
    sources::IndexColumn
    detectors::Vector{SpikeDetectorDefinition}
    threshold_order::Int
    variable_detectors::Dict{Tuple{Symbol, Int, Int, String, Symbol, Int}, SpikeDetectorDefinition}
    connections::ConnectionStore
    connection_weights::Dict{Int, Vector{Float64}}
    weight_columns::Int
end

"""A cell handle returned by population[index], with its own biophysics and shared morphology.

Create cells with mind.add_population, using count=1 for a single-cell model.
"""
struct Cell
    model::MicroModel
    index::Int
    gid::Int64
end

"""One point-process instance in its owning CPU model."""
struct PointProcess
    model::MicroModel
    index::Int
end

"""A registered spike source shared by all of its outgoing connections."""
struct SpikeSource{M}
    model::M
    index::Int
end

"""One synaptic connection with its own NET_RECEIVE weights and delay."""
struct SynapticConnection
    model::MicroModel
    index::Int
end

"""A section and normalized location on one cell, independent of its GPU layout."""
struct CellSection
    cell::Cell
    name::Symbol
    x::Float64
end

"""An ordered selection of sections belonging to one cell."""
struct SectionGroup <: AbstractVector{CellSection}
    cell::Cell
    names::Vector{Symbol}
end

Base.size(group::SectionGroup) = size(group.names)
Base.IndexStyle(::Type{SectionGroup}) = IndexLinear()
Base.getindex(group::SectionGroup, index::Int) = CellSection(group.cell, group.names[index], 0.5)
function MicroModel()
    return MicroModel(
        ModelRuntime(),
        PopulationGeometry[],
        CellInstance[],
        Dict{Tuple{Int, Tuple, Any}, DensityDefinition}(),
        DensityStore(),
        PointStore(),
        Dict{Tuple{Int, Symbol, Float64, Any}, PointDefinition}(),
        InputSchedule(),
        IndexColumn(),
        SpikeDetectorDefinition[], 0,
        Dict{Tuple{Symbol, Int, Int, String, Symbol, Int}, SpikeDetectorDefinition}(),
        ConnectionStore(),
        Dict{Int, Vector{Float64}}(), 1,
    )
end

"""A fixed range of cells in its owning model; population membership does not grow."""
struct Population <: AbstractVector{Cell}
    model::MicroModel
    indices::UnitRange{Int}
end

Base.size(population::Population) = (length(population.indices),)
Base.IndexStyle(::Type{Population}) = IndexLinear()
function Base.getindex(population::Population, index::Int)
    row = population.indices[index]
    return Cell(population.model, row, population.model.cells[row].gid)
end

"""Describe a region in μm for uniform placement in a cuboid, y-axis cylinder or ellipsoid."""
function space(; x = (0, 100), y = (0, 100), z = (0, 100), shape::Symbol = :cuboid)
    bounds = SpatialBounds((x, y, z))
    all(bounds) do (lo, hi)
        isfinite(lo) && isfinite(hi - lo) && lo <= hi
    end || throw(ArgumentError("space axes require finite, ordered bounds"))
    shape in (:cuboid, :cylinder, :ellipsoid) || throw(ArgumentError("unknown space shape"))
    return PopulationSpace(bounds, shape)
end

"""Create `count` cells sharing a morphology, optionally placed in a `space`.

Each cell keeps its own position and biophysics. With no space the morphology
keeps its original coordinates. `voltage` sets the initial membrane potential
in mV and may be a scalar, a section mapping with an `all` entry, or an index
callback. Access cells through the returned population.
"""
function add_population(morphology::Morphology, count::Integer;
    space::Union{Nothing, PopulationSpace} = nothing, voltage = -65.0)
    require_declaration()
    micro = declarations[].micro
    count = Int(count)
    count >= 0 || throw(ArgumentError("population size must be nonnegative"))
    first_cell = length(micro.cells) + 1
    count == 0 && return Population(micro, first_cell:(first_cell - 1))
    last_cell = Base.checked_add(length(micro.cells), count)
    morphology = Morphology(morphology.sections, morphology.coordinates, morphology.layout)
    population_index = length(micro.populations) + 1
    sizehint!(micro.cells, last_cell; shrink = false)

    try
        for index in 1:count
            gid = Int64(first_cell + index - 2)
            value = voltage isa Function ? voltage(index) : voltage
            position = space === nothing ? (0.0, 0.0, 0.0) : population_position(space, gid, micro.runtime.seed)
            initial_voltage = Float64(value isa Real ? value : value[:all])::Float64
            isfinite(initial_voltage) || throw(ArgumentError("non-finite initial voltage"))
            section_voltages = Pair{Symbol, Float64}[]
            if !(value isa Real)
                for (selector, voltage_value) in pairs(value)
                    selector == :all && continue
                    isfinite(voltage_value) || throw(ArgumentError("non-finite initial voltage"))
                    for name in selected_sections(morphology, selector)
                        push!(section_voltages, name => Float64(voltage_value))
                    end
                end
            end
            push!(
                micro.cells,
                CellInstance(
                    population_index,
                    gid,
                    position,
                    (1.0, 0.0, 0.0, 0.0),
                    (0.0, 0.0, 0.0),
                    initial_voltage,
                    section_voltages,
                    DensityBindings(micro.density_store),
                    Dict{Symbol, BitSet}(),
                ),
            )
        end
    catch
        resize!(micro.cells, first_cell - 1)
        rethrow()
    end
    push!(micro.populations, PopulationGeometry(morphology, space === nothing ? nothing : space.bounds))

    return Population(micro, first_cell:last_cell)
end

"""Set a cell's absolute placement before running. Omitted components keep their current values.

`position` is the world coordinate (μm) of `anchor=(section, x)`. Use `anchor=nothing`
for the morphology origin. `rotation=(rx, ry, rz)` applies angles in radians about
the fixed x, y and z axes, in that order.
"""
function place_cell!(cell::Cell; position = nothing, rotation = nothing, anchor = missing)
    require_declaration()
    model = cell.model
    prior = model.cells[cell.index]
    location = position === nothing ? prior.position : NTuple{3, Float64}(position)
    all(isfinite, location) || throw(ArgumentError("cell position requires finite coordinates"))
    orientation = rotation === nothing ? prior.rotation : cell_rotation(rotation)
    origin = if ismissing(anchor)
        prior.anchor
    elseif anchor === nothing
        (0.0, 0.0, 0.0)
    else
        section, x = anchor
        at = Float64(x)
        0.0 <= at <= 1.0 || throw(ArgumentError("morphology anchor must lie within its section"))
        geometry = model.populations[prior.population].morphology.coordinates
        morphology_position(geometry, Symbol(section), at)
    end
    model.cells[cell.index] = CellInstance(prior.population, prior.gid, location, orientation,
        origin, prior.voltage, prior.section_voltages, prior.bindings, prior.density_sections)
    return cell
end

"""Select one cell's section group by label, preserving morphology order.

The group is a view of the cell for inserting mechanisms with their parameters.
Integer indexing returns a location at the midpoint of the selected section.
"""
function select_section_group(cell::Cell, label)
    name = Symbol(label)
    model = cell.model
    morphology = model.populations[model.cells[cell.index].population].morphology
    names = [section.name for section in morphology if name == :all || section.label == name]
    isempty(names) && throw(ArgumentError("unknown section group $name"))
    return SectionGroup(cell, names)
end

"""Select a section and a normalized location for point mechanisms and observations."""
function select_section(cell::Cell, name, x::Real = 0.5)
    selected = Symbol(name)
    model = cell.model
    geometry = model.populations[model.cells[cell.index].population].morphology.coordinates
    haskey(geometry.sections, selected) ||
        throw(ArgumentError("unknown section $selected"))
    0.0 <= x <= 1.0 || throw(ArgumentError("section location must be in [0, 1]"))
    return CellSection(cell, selected, Float64(x))
end

"""Network coordinates in μm for a placed morphology origin or selected neuron location.

Section coordinates interpolate the captured pt3d geometry by arc length, including
reversed attachments. Cell placement never modifies the shared morphology.
"""
model_coordinates(cell::Cell) = cell.position

function model_coordinates(section::CellSection)
    model = section.cell.model
    cell = model.cells[section.cell.index]
    return spatial_position(model.populations[cell.population].morphology.coordinates, section.name, section.x, cell)
end

"""Euclidean distance in μm between neuron locations or placed morphology origins."""
function model_distance(first::Union{Cell, CellSection},
    second::Union{Cell, CellSection})
    a, b = model_coordinates(first), model_coordinates(second)
    return hypot(a[1] - b[1], a[2] - b[2], a[3] - b[3])
end

"""Insert a mechanism on the receiving cell, section group, or section location.

Density mechanisms cover all selected sections and retain previously inserted parameters.
Inserting a point mechanism returns that point process at the selected position.
Use the same `params` for MOD parameters and the concentrations or reversal potentials of
its USEION species. These shared values are set before initialization. For multiple inserts
assigning the same compartment field, the last explicit assignment wins.
Parameter callbacks receive gid, position, coordinates, xnorm/ynorm/znorm, section, x,
diameter and area. Coordinates use μm.
"""
function insert_mechanism!(target::Union{Cell, SectionGroup, CellSection}, mechanism; params = NamedTuple())
    require_declaration()
    cell = target isa Cell ? target : target.cell
    model = cell.model
    compiled = resolve_mechanism(mechanism)
    if target isa CellSection && compiled.ir.kind != :density
        return create_pointprocess!(model, compiled, cell.index, target.name, target.x, params)::PointProcess
    end
    compiled.ir.role == :micro && compiled.ir.kind == :density ||
        throw(ArgumentError("cell and section group insertion requires a distributed micro mechanism"))
    instance = model.cells[cell.index]
    morphology = model.populations[instance.population].morphology
    selected = if target isa Cell
        selected_sections(morphology, :all)
    elseif target isa SectionGroup
        unique(target.names)
    else
        [target.name]
    end
    indices = morphology.coordinates.sections
    inserted = get!(BitSet, instance.density_sections, compiled.ir.name)
    filter!(name -> indices[name] ∉ inserted, selected)
    if !isempty(selected)
        signature = parameter_signature(params)
        definition = get!(model.density_definitions, (compiled.registration, Tuple(selected), signature)) do
            stored = InstanceParameters(signature, compiled.ir)
            created = DensityDefinition(length(model.density_store.definitions) + 1,
                compiled, selected, stored, bind_parameters(stored.fields))
            push!(model.density_store.definitions, created)
            created
        end
        row = append_parameters!(definition.parameters, params, length(model.density_store.rows) + length(model.points))
        push!(instance.bindings, DensityBinding(definition, row))
        for name in selected
            push!(inserted, indices[name])
        end
        if has_pointers(compiled.ir)
            for name in selected
                section = morphology[indices[name]]
                for segment in 1:section.nseg
                    capture_pointers!(CellSection(cell, name, (segment - 0.5) / section.nseg), compiled,
                        InstanceParameterRow(definition.parameters, row))
                end
            end
        end
    end
    return target
end

function create_pointprocess!(
    model::MicroModel,
    compiled::CompiledMechanism,
    cell::Int,
    section::Symbol,
    x::Float64,
    parameters,
)
    compiled.ir.role == :micro || throw(ArgumentError("expected a micro mechanism"))
    if cell == 0
        compiled.ir.kind == :artificial || throw(ArgumentError("insert a POINT_PROCESS at a cell location"))
    elseif compiled.ir.kind != :point
        throw(ArgumentError("create an ARTIFICIAL_CELL with mind.stimulus"))
    end
    if compiled.ir.kind == :point && !isempty(compiled.ir.ions) && (x == 0.0 || x == 1.0)
        throw(ArgumentError("a point process using ions requires a location inside its section"))
    end
    # Share field structure; each instance appends its own values in declaration order.
    signature = parameter_signature(parameters)
    definition = get!(model.point_definitions, (compiled.registration, section, x, signature)) do
        stored = InstanceParameters(signature, compiled.ir)
        receive = get(compiled.ir.blocks, :net_receive, nothing)
        arity = receive === nothing ? -1 : length(receive.arguments)
        emits_events = receive !== nothing && receive.effects.emits_spikes
        created = PointDefinition(Int32(length(model.points.definitions) + 1),
            compiled, section, x, arity, emits_events, stored)
        push!(model.points.definitions, created)
        created
    end
    columns = definition.parameters
    row = append_parameters!(columns, parameters, length(model.density_store.rows) + length(model.points))
    push!(model.points.definition_ids, definition.index)
    push!(model.points.cells, cell)
    push!(model.points.rows, row)
    point = PointProcess(model, length(model.points))
    if definition.emits_events
        push!(model.sources, point.index)
    end
    push!(model.points.sources, definition.emits_events ? length(model.sources) : 0)
    if has_pointers(compiled.ir)
        capture_pointers!(point, compiled, InstanceParameterRow(columns, row))
    end
    return point
end

Base.size(points::PointStore) = size(points.definition_ids)
Base.IndexStyle(::Type{PointStore}) = IndexLinear()
Base.@propagate_inbounds function Base.getindex(points::PointStore, index::Int)
    @boundscheck checkbounds(points, index)
    return PointRef(points, index)
end

@inline function Base.getproperty(point::PointRef{PointStore}, name::Symbol)
    owner, index = getfield(point, :owner), getfield(point, :index)
    @inbounds begin
        name === :definition && return owner.definitions[owner.definition_ids[index]]
        name === :cell && return owner.cells[index]
        name === :row && return owner.rows[index]
    end
    return getfield(point, name)
end

Base.show(io::IO, cell::Cell) = print(io, "Cell(gid=", cell.gid, ")")
Base.show(io::IO, section::CellSection) =
    print(io, "CellSection(gid=", section.cell.gid, ", name=", repr(section.name), ", x=", section.x, ")")
Base.show(io::IO, group::SectionGroup) =
    print(io, "SectionGroup(gid=", group.cell.gid, ", sections=", group.names, ")")
Base.show(io::IO, point::PointProcess) = print(
    io,
    "PointProcess(",
    point.model.points[point.index].definition.mechanism.ir.name,
    ", index=",
    point.index,
    ")",
)
