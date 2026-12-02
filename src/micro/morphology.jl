# Section geometry and morphology queries.

"""A morphology sample in micrometres; all geometry remains Float64."""
struct Point3D
    x::Float64
    y::Float64
    z::Float64
    diameter::Float64
    function Point3D(x::Real, y::Real, z::Real, diameter::Real)
        values = Float64.((x, y, z, diameter))
        all(isfinite, values) || throw(ArgumentError("non-finite morphology coordinate"))
        values[4] >= 0.0 || throw(ArgumentError("sample diameter must be nonnegative"))
        return new(values...)
    end
end

struct Section
    name::Symbol
    label::Symbol
    parent::Union{Nothing, Symbol}
    parent_x::Float64
    child_x::Float64
    nseg::Int
    length::Float64
    diameter::Float64
    points::Vector{Point3D}
    axial_resistivity::Float64
    capacitance::Float64
end

"""Create a section; attach its `child_x` end (0 or 1) at the parent's `parent_x`.

Length and diameter are in μm, Ra in Ω·cm. As in NEURON, pt3d samples run from
the attached end; segment locations and parameter callbacks retain logical x.
"""
function Section(
    name;
    label = :dend,
    parent = nothing,
    parent_x = 1.0,
    child_x = 0.0,
    nseg = 1,
    length = 100.0,
    diameter = 1.0,
    points = Point3D[],
    Ra = 100.0,
    cm = 1.0,
)
    geometry = collect(points)
    if Base.length(geometry) >= 2
        # Only the total is needed here; discretization computes the arc table.
        length = 0.0
        for index in 2:Base.length(geometry)
            left, right = geometry[index - 1], geometry[index]
            length += sqrt((right.x - left.x)^2 + (right.y - left.y)^2 + (right.z - left.z)^2)
        end
        diameter = geometry[1].diameter
    end
    nseg isa Integer && nseg > 0 || throw(ArgumentError("nseg must be a positive integer"))
    0.0 <= parent_x <= 1.0 || throw(ArgumentError("parent_x must be in [0, 1]"))
    child_x in (0, 1) || throw(ArgumentError("child_x must be 0 or 1"))
    all(isfinite, (length, diameter, Ra, cm, parent_x)) ||
        throw(ArgumentError("non-finite section parameter"))
    length > 0 && (diameter > 0 || (!isempty(geometry) && diameter == 0)) && Ra > 0 && cm >= 0 ||
        throw(ArgumentError("invalid section geometry or biophysics"))
    return Section(
        Symbol(name),
        Symbol(label),
        parent === nothing ? nothing : Symbol(parent),
        Float64(parent_x),
        Float64(child_x),
        Int(nseg),
        Float64(length),
        Float64(diameter),
        geometry,
        Float64(Ra),
        Float64(cm),
    )
end

"""Shared morphology coordinates, independent of each cell's network position."""
struct MorphologyCoordinates
    sections::Dict{Symbol, Int}
    points::Vector{Vector{Point3D}}
    arcs::Vector{Vector{Float64}}
    offsets::Vector{NTuple{3, Float64}}
    reversed::BitVector
end

function MorphologyCoordinates(sections::Vector{Section}, names, order)
    points = Vector{Vector{Point3D}}(undef, length(sections))
    arcs = Vector{Vector{Float64}}(undef, length(sections))
    offsets = fill((0.0, 0.0, 0.0), length(sections))
    reversed = BitVector(section.child_x == 1.0 for section in sections)
    for index in order
        section = sections[index]
        points[index], arcs[index] = section_geometry(section)
        if length(section.points) < 2 && section.parent !== nothing
            parent = names[section.parent]
            attached = interpolate_position(points[parent], arcs[parent], reversed[parent], section.parent_x)
            offsets[index] = attached .+ offsets[parent]
        end
    end
    return MorphologyCoordinates(names, points, arcs, offsets, reversed)
end

struct MorphologyLayout
    parent::Vector{Int32}
    area::Vector{Float64}
    diameter::Vector{Float64}
    axial_conductance::Vector{Float64}
    capacitance::Vector{Float64}
    section_nodes::Dict{Symbol, Vector{Int32}}
    section_starts::Dict{Symbol, Int32} # Logical x=0; x=1 is section_nodes[name][end].
    edge_length::Vector{Float64}
end

"""Section nodes placed in a cell's physical cable order."""
struct MappedNodes <: AbstractVector{Int32}
    nodes::Vector{Int32}
    permutation::Vector{Int32}
    offset::Int
    count::Int
    lane::Int
end

"""One cell's placement over shared morphology section maps."""
struct CellLocations <: AbstractDict{Symbol, MappedNodes}
    nodes::Dict{Symbol, Vector{Int32}}
    starts::Dict{Symbol, Int32}
    permutation::Vector{Int32}
    offset::Int
    count::Int
    lane::Int
end

"""Active morphology templates and the shared physical node permutation."""
struct CableGeometry
    layouts::Vector{MorphologyLayout}
    diagonals::Vector{Vector{Float64}}
    templates::Vector{Int32}
    offsets::Vector{Int32}
    counts::Vector{Int32}
    order::Vector{Int32}
    permutation::Vector{Int32}
end

"""Owned section geometry and its shared cable discretization."""
mutable struct Morphology <: AbstractVector{Section}
    sections::Vector{Section}
    coordinates::MorphologyCoordinates
    layout::MorphologyLayout
end

function Morphology(sections::AbstractVector{Section})
    captured = collect(sections)
    coordinates, layout = discretize(captured)
    return Morphology(captured, coordinates, layout)
end

Base.size(morphology::Morphology) = size(getfield(morphology, :sections))
Base.IndexStyle(::Type{Morphology}) = IndexLinear()
Base.getindex(morphology::Morphology, index::Int) = getfield(morphology, :sections)[index]

"""Cable-path distance in μm between two `(section, x)` compartment locations.

Locations use the same compartment/end-point mapping as the simulator. Points
in disconnected trees have infinite distance.
"""
function cable_distance(morphology::Morphology, first::Tuple, second::Tuple)
    layout = getfield(morphology, :layout)
    left, right = location_node(layout, first...), location_node(layout, second...)
    # Discretization numbers every parent before its children. Ascend the
    # larger index until the paths meet, without constructing an ancestor map.
    distance = 0.0
    while left != right
        if left > right
            distance += layout.edge_length[left]
            left = layout.parent[left]
        else
            distance += layout.edge_length[right]
            right = layout.parent[right]
        end
    end
    return left == 0 ? Inf : distance
end

"""Mean diameter in μm of the segment containing `x`, including endpoint queries."""
function location_diameter(morphology::Morphology, section, x::Real)
    layout = getfield(morphology, :layout)
    return layout.diameter[range_node(layout.section_nodes, section, x)]
end

"""Remove selected sections from the morphology. Retained children of a removed section become roots."""
function delete_sections!(morphology::Morphology; sections)
    require_declaration()
    removed = Set(selected_sections(morphology, sections))
    retained = Section[]
    for section in morphology
        section.name in removed && continue
        if section.parent in removed
            section = Section(section.name, section.label, nothing, section.parent_x,
                section.child_x, section.nseg, section.length, section.diameter, section.points,
                section.axial_resistivity, section.capacitance)
        end
        push!(retained, section)
    end
    coordinates, layout = discretize(retained)
    morphology.sections = retained
    morphology.coordinates = coordinates
    morphology.layout = layout
    return morphology
end

function selected_sections(morphology::Morphology, selectors)
    names =
        selectors isa Symbol || selectors isa AbstractString ? (Symbol(selectors),) :
        selectors isa AbstractVector{Symbol} ? selectors : Symbol.(selectors)
    selected = if :all in names
        [section.name for section in morphology]
    elseif length(names) == 1
        name = first(names)
        haskey(morphology.coordinates.sections, name) ? [name] :
            [section.name for section in morphology if section.label == name]
    else
        # Explicit section names take precedence over labels.
        explicit = Set(names)
        labels = copy(explicit)
        for section in morphology
            delete!(labels, section.name)
        end
        [
            section.name for
            section in morphology if section.name in explicit || section.label in labels
        ]
    end
    isempty(selected) && throw(ArgumentError("section selection is empty"))
    return selected
end

# Compartment discretization.

"""Discretize reusable section templates on the CPU, including zero-capacitance endpoints."""
function discretize(sections::Vector{Section})
    names = Dict(section.name => index for (index, section) in enumerate(sections))
    order = section_order(sections, names)
    geometry = MorphologyCoordinates(sections, names, order)
    parent = Int32[]
    area = Float64[]
    diameter = Float64[]
    axial = Float64[]
    capacitance = Float64[]
    nodes = Dict{Symbol, Vector{Int32}}()
    starts = Dict{Symbol, Int32}()
    edge_length = Float64[]
    layout =
        MorphologyLayout(parent, area, diameter, axial, capacitance, nodes, starts, edge_length)
    for index in order
        section = sections[index]
        points, arcs = geometry.points[index], geometry.arcs[index]
        if section.parent === nothing
            connection = append_morphology_node!(layout, Int32(0), 100.0, 0.0, 0.0, 0.0)
        else
            connection = location_node(layout, section.parent, section.parent_x)
        end
        # pt3d runs from the attached end, as in NEURON. Keep the solver's
        # parent-first order while storing public compartment locations by x.
        section_nodes = Vector{Int32}(undef, section.nseg + 1)
        previous = connection
        previous_right_resistance = 0.0
        step = arcs[end] / section.nseg
        cursor = (1, arcs[1], points[1].diameter)
        reversed = section.child_x == 1.0
        for ordinal in 1:section.nseg
            middle = (ordinal - 0.5) * step
            right = ordinal * step
            left_area, left_resistance, left_diameter_integral, cursor =
                integrate_geometry(points, arcs, middle, section.axial_resistivity, cursor)
            right_area, right_resistance, right_diameter_integral, cursor =
                integrate_geometry(points, arcs, right, section.axial_resistivity, cursor)
            node_area = left_area + right_area
            segment = reversed ? section.nseg + 1 - ordinal : ordinal
            node = append_morphology_node!(
                layout,
                previous,
                node_area,
                (left_diameter_integral + right_diameter_integral) / step,
                1.0 / (previous_right_resistance + left_resistance),
                section.capacitance * node_area * 1.0e-5,
                ordinal == 1 ? 0.5 * step : step,
            )
            section_nodes[segment] = node
            previous = node
            previous_right_resistance = right_resistance
        end
        endpoint = append_morphology_node!(layout, previous, 100.0, 0.0, 1.0 / previous_right_resistance, 0.0, 0.5 * step)
        starts[section.name] = reversed ? endpoint : connection
        section_nodes[end] = reversed ? connection : endpoint
        nodes[section.name] = section_nodes
    end
    return geometry, layout
end

# Geometry integration.

function arc_lengths(points::Vector{Point3D})
    arcs = zeros(Float64, length(points))
    for index in 2:length(points)
        left, right = points[index - 1], points[index]
        arcs[index] =
            arcs[index - 1] +
            sqrt((right.x - left.x)^2 + (right.y - left.y)^2 + (right.z - left.z)^2)
    end
    return arcs
end

function section_geometry(section::Section)
    if length(section.points) < 2
        points = [
            Point3D(0.0, 0.0, 0.0, section.diameter),
            Point3D(section.length, 0.0, 0.0, section.diameter),
        ]
    else
        points = section.points
    end
    arcs = arc_lengths(points)
    arcs[end] > 0.0 || throw(ArgumentError("section $(section.name) has zero arc length"))
    return points, arcs
end

function interpolate_position(points, arcs, reversed::Bool, x::Float64)
    arc = (reversed ? 1.0 - x : x) * last(arcs)
    index = searchsortedlast(arcs, arc)
    if index == length(points)
        point = points[index]
        return (point.x, point.y, point.z)
    end
    left, right = points[index], points[index + 1]
    fraction = (arc - arcs[index]) / (arcs[index + 1] - arcs[index])
    return (left.x + fraction * (right.x - left.x),
        left.y + fraction * (right.y - left.y), left.z + fraction * (right.z - left.z))
end

function morphology_position(geometry::MorphologyCoordinates, section::Symbol, x::Float64)
    index = geometry.sections[section]
    point = interpolate_position(geometry.points[index], geometry.arcs[index], geometry.reversed[index], x)
    return point .+ geometry.offsets[index]
end

function integrate_geometry(points, arcs, boundary::Float64, Ra::Float64, cursor)
    area = 0.0
    resistance = 0.0
    diameter_integral = 0.0
    index, previous_arc, previous_diameter = cursor
    # Carry the arc cursor across half-compartments to include diameter jumps at segment boundaries.
    while true
        next = index + 1
        at_boundary = arcs[next] > boundary || next == length(points)
        if at_boundary
            span = arcs[next] - arcs[index]
            fraction = abs(span) < 1.0e-10 ? 1.0 : (boundary - arcs[index]) / span
            arc = boundary
            diameter = (1.0 - fraction) * points[index].diameter + fraction * points[next].diameter
        else
            arc, diameter = arcs[next], points[next].diameter
        end
        delta = arc - previous_arc
        diameter_integral += (previous_diameter + diameter) * delta
        distance = max(delta, 1.0e-15)
        conductance = previous_diameter * diameter / distance
        resistance += 1.0 / (conductance == 0.0 ? 1.0e-15 : conductance)
        area +=
            (previous_diameter + diameter) *
            sqrt(distance^2 + 0.25 * (diameter - previous_diameter)^2)
        previous_arc, previous_diameter = arc, diameter
        at_boundary && break
        index = next
    end
    return 0.5 * pi * area,
    0.04 * Ra / pi * resistance,
    0.5 * diameter_integral,
    (index, previous_arc, previous_diameter)
end

# Topology and locations.

Base.size(nodes::MappedNodes) = size(nodes.nodes)
Base.IndexStyle(::Type{MappedNodes}) = IndexLinear()
Base.@propagate_inbounds function Base.getindex(nodes::MappedNodes, row::Int)
    @boundscheck checkbounds(nodes, row)
    @inbounds return nodes.permutation[nodes.offset + (Int(nodes.nodes[row]) - 1) * nodes.count + nodes.lane]
end

Base.length(locations::CellLocations) = length(locations.nodes)
Base.keys(locations::CellLocations) = keys(locations.nodes)
Base.haskey(locations::CellLocations, name) = haskey(locations.nodes, name)
function Base.getindex(locations::CellLocations, name::Symbol)
    return MappedNodes(locations.nodes[name], locations.permutation,
        locations.offset, locations.count, locations.lane)
end
function Base.get(locations::CellLocations, name, default)
    nodes = get(locations.nodes, name, nothing)
    nodes === nothing && return default
    return MappedNodes(nodes, locations.permutation, locations.offset, locations.count, locations.lane)
end
function Base.iterate(locations::CellLocations, state...)
    next = iterate(keys(locations.nodes), state...)
    next === nothing && return nothing
    name, cursor = next
    return name => locations[name], cursor
end

@inline packed_node(locations::CellLocations, node) =
    locations.permutation[locations.offset + (Int(node) - 1) * locations.count + locations.lane]

function location_node(locations::CellLocations, section, x::Real)
    return packed_node(locations, location_node(locations.nodes, locations.starts, section, x))
end

"""Map a RANGE field to its compartment, including the nearest end compartment."""
function range_node(sections, section, x::Real)
    name = Symbol(section)
    haskey(sections, name) || throw(ArgumentError("unknown section $name"))
    0.0 <= x <= 1.0 || throw(ArgumentError("section location must be in [0, 1]"))
    nodes = sections[name]
    count = length(nodes) - 1
    return nodes[min(floor(Int, x * count) + 1, count)]
end

function section_order(sections::Vector{Section}, names)
    length(names) == length(sections) || throw(ArgumentError("duplicate section name"))
    marks = zeros(UInt8, length(sections))
    order = Int[]
    sizehint!(order, length(sections))
    pending = Int[]
    # Resolve each parent chain iteratively, preserving the input-order DFS.
    for start in eachindex(sections)
        index = start
        while marks[index] != 2
            marks[index] == 1 && throw(ArgumentError("morphology contains a cycle"))
            marks[index] = 1
            push!(pending, index)
            parent = sections[index].parent
            parent === nothing && break
            index = get(names, parent, 0)
            index != 0 || throw(ArgumentError("unknown parent section $parent"))
        end
        while !isempty(pending)
            index = pop!(pending)
            marks[index] = 2
            push!(order, index)
        end
    end
    return order
end

function location_node(layout::MorphologyLayout, section, x::Real)
    return location_node(layout.section_nodes, layout.section_starts, section, x)
end

function location_node(sections, starts, section, x::Real)
    name = Symbol(section)
    haskey(sections, name) || throw(ArgumentError("unknown section $name"))
    0.0 <= x <= 1.0 || throw(ArgumentError("section location must be in [0, 1]"))
    x == 0.0 && return starts[name]
    nodes = sections[name]
    x == 1.0 && return nodes[end]
    index = min(floor(Int, x * (length(nodes) - 1)) + 1, length(nodes) - 1)
    return nodes[index]
end

function append_morphology_node!(
    layout::MorphologyLayout,
    parent_node,
    node_area,
    node_diameter,
    conductance,
    node_capacitance,
    span = 0.0,
)
    length(layout.parent) < typemax(Int32) || throw(ArgumentError("template exceeds Int32 node range"))
    push!(layout.parent, parent_node)
    push!(layout.area, node_area)
    push!(layout.diameter, node_diameter)
    push!(layout.axial_conductance, conductance)
    push!(layout.capacitance, node_capacitance)
    push!(layout.edge_length, span)
    return Int32(length(layout.parent))
end
