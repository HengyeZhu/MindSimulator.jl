# Ion style encoding and physical formulas.

ion_fields(name::Symbol) = (Symbol(:e, name), Symbol(name, :i), Symbol(name, :o),
    Symbol(:i, name), Symbol(:di, name, :_dv_))

function ion_field_slot(names, field::Symbol)
    for ion in names
        column = findfirst(==(field), ion_fields(ion))
        column === nothing || return (ion, column)
    end
    return nothing
end

@inline function include_ion_node!(blocks, node::Int32, species::Symbol)
    key = ((node - Int32(1)) >> 6, species)
    first, mask = get(blocks, key, (0, UInt64(0)))
    bit = UInt64(1) << ((node - Int32(1)) & Int32(63))
    blocks[key] = (first, mask | bit)
    return mask & bit != 0
end

@inline function Base.get(locations::IonLocations, key::Tuple{Integer, Symbol}, default)
    node, species = key
    first, mask = get(locations.blocks, (Int32((node - 1) >> 6), species), (0, UInt64(0)))
    bit = UInt64(1) << ((node - 1) & 63)
    mask & bit == 0 && return default
    return first + count_ones(mask & (bit - UInt64(1)))
end

Base.haskey(locations::IonLocations, key) = get(locations, key, 0) != 0

function Base.getindex(locations::IonLocations, key)
    row = get(locations, key, 0)
    row == 0 && throw(KeyError(key))
    return row
end

ion_style_bits(concentration, reversal, einit, eadvance, cinit) =
    UInt8(concentration + 4cinit + 8reversal + 32einit + 64eadvance)

function promote_ion_style(style::UInt8, concentration::Integer, reversal::Integer)
    concentration = max(Int(style & 0x03), concentration)
    reversal = max(Int((style >> 3) & 0x03), reversal)
    concentration > 0 && reversal < 2 && (reversal = 2)
    return ion_style_bits(
        concentration,
        reversal,
        concentration > 0 && reversal == 2,
        concentration == 3 && reversal == 2,
        concentration == 3,
    )
end

# Ion allocation precedes finitialize. These segment values do not follow changes to ci0/co0.
const ION_ALLOCATION = (
    na = (internal = 10.0, external = 140.0, reversal = 50.0, valence = 1.0),
    k  = (internal = 54.4, external = 2.5, reversal = -77.0, valence = 1.0),
    ca = (internal = 5e-5, external = 2.0, reversal = 132.4579341637009, valence = 2.0),
)
default_ions() = Dict(name => IonSpecies(; ion.valence, ion.internal, ion.external)
    for (name, ion) in pairs(ION_ALLOCATION))

@inline function nernst_potential(internal::Real, external::Real, valence::Real, celsius::Real)
    valence == 0.0 && return 0.0
    internal <= 0.0 && return 1.0e6
    external <= 0.0 && return -1.0e6
    return (1000.0 * MOLAR_GAS_CONSTANT * (celsius + 273.15) / FARADAY_CONSTANT) / valence *
           log(external / internal)
end

@inline function ghk_current(
    voltage::Real,
    internal::Real,
    external::Real,
    valence::Real,
    celsius::Real,
)
    thermal_voltage = 1000.0 * MOLAR_GAS_CONSTANT * (celsius + 273.15) / FARADAY_CONSTANT
    scaled_voltage = valence * voltage / thermal_voltage
    # Preserve NEURON's small-argument branch and units (mV, mM).
    negated = -scaled_voltage
    inside = abs(negated) < 1.0e-4 ?
        1.0 - negated / 2.0 : negated / (exp(negated) - 1.0)
    outside = abs(scaled_voltage) < 1.0e-4 ?
        1.0 - scaled_voltage / 2.0 : scaled_voltage / (exp(scaled_voltage) - 1.0)
    return 0.001 *
           valence *
           FARADAY_CONSTANT *
           (internal * inside - external * outside)
end

Base.length(bindings::DensityBindings) = bindings.indices.count
Base.eltype(::Type{DensityBindings}) = DensityBinding

@inline function Base.iterate(bindings::DensityBindings,
    position = (bindings.indices.count, Int64(0), 0, Int64(0)))
    store = bindings.store
    next = iterate(IndexSequence(store.arena, bindings.indices), position)
    next === nothing && return nothing
    index, following = next
    @inbounds binding = DensityBinding(store.definitions[store.definition_ids[index]], store.rows[index])
    return binding, following
end

function Base.push!(bindings::DensityBindings, binding::DensityBinding)
    store = bindings.store
    push!(store.definition_ids, binding.definition.index)
    push!(store.rows, binding.row)
    bindings.indices = append_index!(store.arena, bindings.indices, Int64(length(store.rows)))
    return bindings
end

function bind_instance_parameters(binding::DensityBinding)
    definition = binding.definition
    return map(definition.bindings) do entry
        value = definition.parameters.columns[entry.value][binding.row]
        ParameterValue(entry.field, value)
    end
end

# Population bounds, sampling and rigid cell placement.

"""Draw a cell position from the placement Philox stream, keyed by the full cell ID."""
function population_position(space::PopulationSpace, gid::Int64, seed::UInt32)
    identity = reinterpret(UInt64, gid)
    words = random_words(UInt32(0), UInt32(0), identity % UInt32, (identity >> 32) % UInt32,
        seed, UInt32(1))
    x, y, z = ntuple(axis -> (Float64(words[axis]) + 1.0) * (1.0 / 4294967297.0), 3)
    if space.shape == :cylinder
        radius = sqrt(x)
        sine, cosine = sincos(2pi * z)
        x, z = (1.0 + radius * cosine) / 2.0, (1.0 + radius * sine) / 2.0
    elseif space.shape == :ellipsoid
        radius = cbrt(x)
        sine, cosine = sincos(2pi * y)
        height = 2.0 * z - 1.0
        radial = radius * sqrt(1.0 - height * height)
        x, y, z = (1.0 + radial * cosine) / 2.0, (1.0 + radial * sine) / 2.0,
            (1.0 + radius * height) / 2.0
    end
    return map(space.bounds, (x, y, z)) do (lower, upper), coordinate
        lower + coordinate * (upper - lower)
    end
end

"""Encode rotations about x, then y, then z as one unit quaternion."""
function cell_rotation(rotation)
    angles = NTuple{3, Float64}(rotation)
    all(isfinite, angles) || throw(ArgumentError("rotation angles must be finite"))
    all(iszero, angles) && return (1.0, 0.0, 0.0, 0.0)
    sx, cx = sincos(angles[1] / 2.0)
    sy, cy = sincos(angles[2] / 2.0)
    sz, cz = sincos(angles[3] / 2.0)
    return (cx * cy * cz + sx * sy * sz, sx * cy * cz - cx * sy * sz,
        cx * sy * cz + sx * cy * sz, cx * cy * sz - sx * sy * cz)
end

function spatial_position(geometry::MorphologyCoordinates, section::Symbol, x::Float64, cell::CellInstance)
    dx, dy, dz = morphology_position(geometry, section, x) .- cell.anchor
    position = cell.position
    cell.rotation == (1.0, 0.0, 0.0, 0.0) && return position .+ (dx, dy, dz)
    w, qx, qy, qz = cell.rotation
    tx, ty, tz = 2.0 * (qy * dz - qz * dy), 2.0 * (qz * dx - qx * dz), 2.0 * (qx * dy - qy * dx)
    return (position[1] + dx + w * tx + qy * tz - qz * ty,
        position[2] + dy + w * ty + qz * tx - qx * tz,
        position[3] + dz + w * tz + qx * ty - qy * tx)
end

# Mechanism parameter evaluation in logical instance order.

@inline function normalized_coordinate(bounds, position, axis)
    bounds === nothing && return nothing
    lo, hi = bounds[axis]
    return lo == hi ? 0.0 : (position[axis] - lo) / (hi - lo)
end

function cell_location(cell::CellInstance, population::PopulationGeometry, section::Symbol, x::Float64,
    node = range_node(population.morphology.layout.section_nodes, section, x))
    morphology = population.morphology
    coordinates = spatial_position(morphology.coordinates, section, x, cell)
    xnorm, ynorm, znorm = ntuple(axis -> normalized_coordinate(population.bounds, cell.position, axis), 3)
    return (; gid = cell.gid, position = cell.position, coordinates, xnorm, ynorm, znorm, section, x,
        diameter = morphology.layout.diameter[node], area = morphology.layout.area[node])
end

function point_location(model::MicroModel, point::PointRef)
    point.cell == 0 && return nothing
    definition = point.definition
    definition.parameters.callbacks || return nothing
    cell = model.cells[point.cell]
    return cell_location(cell, model.populations[cell.population], definition.section, definition.x)
end

"""Move aligned locations in place, consuming the destination-to-source permutation."""
function reorder_locations!(nodes, targets, order::Vector{Int})
    @inbounds for first in eachindex(order)
        source = order[first]
        source == first && continue
        node, target = nodes[first], targets[first]
        row = first
        while source != first
            nodes[row] = nodes[source]
            targets isa ConstantIndices || (targets[row] = targets[source])
            order[row] = row
            row = source
            source = order[row]
        end
        nodes[row] = node
        targets isa ConstantIndices || (targets[row] = target)
        order[row] = row
    end
    return nothing
end

"""Reference already resolved scalar parameters without copying their physical columns."""
function reference_point_parameters!(groups, group_indices, points::PointStore)
    mappings = [Dict{Int, Dict{Int, ValueColumn{Float64}}}() for _ in groups]
    unresolved = [BitSet() for _ in groups]
    for definition in points.definitions
        ir = definition.mechanism.ir
        group = get(group_indices, ir.source_digest, 0)
        group == 0 && continue
        for (field, values) in zip(definition.parameters.fields, definition.parameters.columns)
            field isa IRField && field.category == :parameter && field.scope == :instance && field.extent == 0 || continue
            offset = field.offset
            if values isa ValueColumn{Float64}
                offset in unresolved[group] && continue
                sources = get!(Dict{Int, ValueColumn{Float64}}, mappings[group], offset)
                sources[Int(definition.index)] = values
            else
                push!(unresolved[group], offset)
                delete!(mappings[group], offset)
            end
        end
    end
    for (index, group) in enumerate(groups), (column, sources) in mappings[index]
        last_index = maximum(keys(sources))
        references = if cld(last_index, 2) <= length(sources)
            # Pointer entries fit within the dictionary's key/value storage.
            dense = Union{Nothing, ValueColumn{Float64}}[nothing for _ in 1:last_index]
            for (definition, values) in sources
                dense[definition] = values
            end
            dense
        else
            sources
        end
        group.values.columns[column] = ParameterColumn(points.definition_ids, points.rows,
            group.targets, references, group.defaults[column])
    end
    return nothing
end

# Density and point groups are packed separately; retain user insertion order for shared values.
@inline function assign_local_ion!(assignments, field::IonField, value, location, node, order)
    v = value isa Function ? local_ion_value(field, value(location)) : value::Float64
    key = (node, field.species, field.column)
    if order >= first(get(assignments, key, (-1, 0.0)))
        assignments[key] = (order, v)
    end
    return nothing
end

function apply_point_parameters!(
    values::InitialValues,
    physical_row::Int,
    parameters::InstanceParameterRow, ion_assignments, node;
    location = nothing,
)
    row = view(values, physical_row, :)
    stored = parameters.parameters
    for (parameter, field) in enumerate(stored.fields)
        column = stored.columns[parameter]
        if field isa IonField
            value = column[parameters.row]
            assign_local_ion!(ion_assignments, field, value, location, node, stored.ion_order[parameters.row])
            continue
        end
        field.scope == :pointer && continue
        name, offset, extent = field.name, field.offset, field.extent
        if column isa ValueColumn{Float64}
            value = column[parameters.row]
            if values.columns[offset] isa ParameterColumn
                # The packed row already reads this declaration directly.
                isfinite(value) || throw(ArgumentError("non-finite value for $name"))
            else
                assign_parameter!(row, offset, extent, name, value)
            end
            continue
        end
        value = column[parameters.row]
        actual = value isa Function ? value(location) : value
        # Resolve the scalar type before crossing the assignment barrier.
        # An Any-valued call would heap-box the row view for every parameter.
        if extent == 0
            scalar = actual isa Float64 ? actual : Float64(actual)::Float64
            assign_parameter!(row, offset, 0, name, scalar)
        else
            assign_parameter!(row, offset, extent, name, actual)
        end
    end
    return nothing
end

function fill_density_binding!(
    values::InitialValues,
    physical_rows::Union{UnitRange{Int}, Vector{Int}},
    offset::Int,
    parameters::Tuple,
    cell::CellInstance,
    population::PopulationGeometry,
    sections,
    ion_assignments, order, node_map::CellLocations,
)
    located = any(binding -> binding.value isa Function, parameters)
    for section in sections
        local_nodes = population.morphology.layout.section_nodes[section]
        segments = length(local_nodes) - 1
        for segment in 1:segments
            location = located ? cell_location(cell, population, section,
                (segment - 0.5) / segments, local_nodes[segment]) : nothing
            row = view(values, physical_rows[offset + segment], :)
            map(parameters) do binding
                field, value = binding.field, binding.value
                if field isa IonField
                    assign_local_ion!(ion_assignments, field, value, location, packed_node(node_map, local_nodes[segment]), order)
                else
                    actual = value isa Function ? value(location) : value
                    assign_parameter!(row, field.offset, field.extent, field.name, actual)
                end
                return nothing
            end
        end
        offset += segments
    end
    return offset
end

function mechanism_order(mechanism::CompiledMechanism)
    ir = mechanism.ir
    writer = any(ion -> Symbol(ion.name, :i) in ion.writes || Symbol(ion.name, :o) in ion.writes, ir.ions)
    # NEURON inserts each new concentration writer immediately after the ions.
    return writer ? (0, -mechanism.registration) :
           (ir.kind == :artificial ? 2 : 1, mechanism.registration)
end

"""Share the primary weight column and initialize NET_RECEIVE auxiliary weights."""
function initial_connection_weights(model, groups, point_group)
    connections = model.connections
    connection_count = length(connections)
    columns = ValueColumn{Float64}[connections.weights]
    for _ in 2:model.weight_columns
        push!(columns, ValueColumn{Float64}(connection_count, 0.0))
    end
    # NET_RECEIVE INITIAL owns supplied auxiliary values; other columns stay zero.
    if !isempty(model.connection_weights)
        connection_initializers = [has_event_initializer(group.mechanism.ir) for group in groups]
        for (edge, weights) in model.connection_weights
            group = point_group[connections.targets[edge]]
            group > 0 && connection_initializers[group] || continue
            for field in 2:length(weights)
                columns[field][edge] = weights[field]
            end
        end
    end
    return ConnectionWeights(columns)
end

# DHS warp scheduling and node permutation.

"""Lay out DHS rounds in shared warps across morphology templates."""
function dhs_permutation(layouts, morphology_cells, max_lanes::Int, total::Int)
    original_nodes, warp_offsets, round_offsets = Int32[], Int32[1], Int32[1]
    lane_rounds = Int32[]
    sizehint!(original_nodes, total)
    schedules = NamedTuple{
        (:offset, :cells, :nodes, :lanes, :rounds, :sizes, :tree_hash),
        Tuple{Int, Int, Int, Int, Vector{Vector{Int32}}, Vector{Int32}, UInt64},
    }[]
    offset = 0
    for (layout, cells) in zip(layouts, morphology_cells)
        cell_count = length(cells)
        cell_count == 0 && continue
        rounds, lanes, tree_hash = dhs_rounds(layout.parent, max_lanes)
        sizes = zeros(Int32, lanes)
        for round in rounds, lane in eachindex(round)
            sizes[lane] += Int32(1)
        end
        push!(
            schedules,
            (;
                offset,
                cells = cell_count,
                nodes = length(layout.parent),
                lanes,
                rounds,
                sizes,
                tree_hash,
            ),
        )
        offset += length(layout.parent) * cell_count
    end
    # Match NEURON-G's size/topology grouping, including equal-size templates.
    # A template boundary does not force a partially empty warp.
    sort!(schedules; by = schedule -> (schedule.nodes, schedule.tree_hash), alg = MergeSort)

    # Ready counts cannot increase: removing k leaves exposes at most k parents.
    # Sorting by the last active round keeps live lanes contiguous.
    pending = Tuple{Int, Int}[]
    sizehint!(pending, 32)
    used_lanes = 0
    for (index, schedule) in enumerate(schedules), cell in 1:schedule.cells
        if used_lanes + schedule.lanes > 32
            pack_dhs_warp!(pending, schedules, original_nodes, warp_offsets, round_offsets, lane_rounds)
            used_lanes = 0
        end
        push!(pending, (index, cell))
        used_lanes += schedule.lanes
    end
    pack_dhs_warp!(pending, schedules, original_nodes, warp_offsets, round_offsets, lane_rounds)
    return original_nodes, warp_offsets, round_offsets, lane_rounds
end

# DHS ready-node heap.

# Dendritic Hierarchical Scheduling (Zhang et al., Nature Communications, 2023).
# A ready node has no unfinished children. Each round selects the deepest ready
# nodes, up to its lane budget. Negative BFS ranks break ties in NEURON-G order.
# Complete cells stay within one CUDA warp.

function push_dhs_candidate!(heap::Vector{Tuple{Int32, Int32}}, item)
    push!(heap, item)
    child = length(heap)
    while child > 1
        parent = child >> 1
        heap[parent] >= item && break
        heap[child] = heap[parent]
        child = parent
    end
    heap[child] = item
    return nothing
end

function pop_dhs_candidate!(heap::Vector{Tuple{Int32, Int32}})
    result, last = first(heap), pop!(heap)
    isempty(heap) && return result
    parent = 1
    while 2 * parent <= length(heap)
        child = 2 * parent
        child < length(heap) && heap[child + 1] > heap[child] && (child += 1)
        heap[child] <= last && break
        heap[parent] = heap[child]
        parent = child
    end
    heap[parent] = last
    return result
end

function dhs_rounds(parent::Vector{Int32}, max_lanes::Int)
    # NEURON-G tree_analysis orders children for the solver only; section indices retain import order.
    depth, remaining = zeros(Int32, length(parent)), zeros(Int32, length(parent))
    roots = Int32[]
    for node in eachindex(parent)
        ancestor = parent[node]
        0 <= ancestor < node || throw(ArgumentError("DHS expects a topologically ordered forest"))
        if ancestor == 0
            push!(roots, Int32(node))
        else
            depth[node] = depth[ancestor] + Int32(1)
            remaining[ancestor] += Int32(1)
        end
    end
    offsets = cumsum([Int32(1); remaining])
    children = adjacency_indices!(offsets, parent)
    sizes, hashes = ones(Int32, length(parent)), zeros(UInt64, length(parent))
    for node in reverse(eachindex(parent))
        descendants = view(children, offsets[node]:(offsets[node + 1] - 1))
        sort!(descendants; by = node -> (sizes[node], hashes[node], node))
        hash = UInt64(length(descendants))
        for child in descendants
            hash ⊻= hashes[child] + UInt64(0x9e3779b9) + (hash << 6) + (hash >> 2)
            sizes[node] += sizes[child]
        end
        hashes[node] = hash
    end
    sort!(roots; by = node -> (sizes[node], hashes[node], node))
    tree_hash = length(roots) == 1 ? hashes[only(roots)] : UInt64(length(roots))
    if length(roots) > 1
        for root in roots
            tree_hash ⊻= hashes[root] + UInt64(0x9e3779b9) + (tree_hash << 6) + (tree_hash >> 2)
        end
    end
    breadth_first = copy(roots)
    sizehint!(breadth_first, length(parent))
    cursor = 1
    while cursor <= length(breadth_first)
        node = breadth_first[cursor]
        append!(breadth_first, view(children, offsets[node]:(offsets[node + 1] - 1)))
        cursor += 1
    end

    # Small trees use one lane and reverse BFS elimination. Split trees
    # choose deepest ready nodes, breaking ties by increasing BFS rank.
    split = count(iszero, remaining) >= max_lanes
    lanes = split ? max_lanes : 1
    if !split
        rounds = [Int32[node] for node in Iterators.reverse(breadth_first)]
        return (; rounds, lanes, tree_hash)
    end
    rank = invperm(breadth_first)
    heap = Tuple{Int32, Int32}[]
    for node in eachindex(parent)
        remaining[node] == 0 && push_dhs_candidate!(heap, (depth[node], -rank[node]))
    end
    rounds = Vector{Int32}[]
    while !isempty(heap)
        selected =
            Int32[breadth_first[-pop_dhs_candidate!(heap)[2]] for _ in 1:min(lanes, length(heap))]
        push!(rounds, selected)
        # Newly ready parents belong to the next round, never this round.
        for node in selected
            ancestor = parent[node]
            ancestor == 0 && continue
            remaining[ancestor] -= Int32(1)
            remaining[ancestor] == 0 &&
                push_dhs_candidate!(heap, (depth[ancestor], -rank[ancestor]))
        end
    end
    return (; rounds, lanes, tree_hash)
end

function pack_dhs_warp!(pending, schedules, original_nodes, warp_offsets, round_offsets, lane_rounds)
    isempty(pending) && return nothing
    branches = Tuple{Int, Int, Int}[]
    sizes = Int32[]
    for (index, cell) in pending
        for lane in 1:schedules[index].lanes
            push!(branches, (index, cell, lane))
            push!(sizes, schedules[index].sizes[lane])
        end
    end
    # NEURON-G breaks equal-size ties in reverse original lane order.
    order = sortperm(eachindex(branches); by = lane -> (sizes[lane], lane), rev = true)
    append!(lane_rounds, (sizes[lane] for lane in order))
    append!(lane_rounds, Iterators.repeated(Int32(0), 32 - length(order)))
    round_count = maximum(sizes)
    for round in 1:round_count
        for branch in order
            round > sizes[branch] && break
            index, cell, lane = branches[branch]
            pattern = schedules[index]
            node = pattern.rounds[round][lane]
            push!(original_nodes, Int32(pattern.offset + (node - 1) * pattern.cells + cell))
        end
        push!(round_offsets, Int32(length(original_nodes) + 1))
    end
    push!(warp_offsets, Int32(length(round_offsets)))
    empty!(pending)
    return nothing
end
