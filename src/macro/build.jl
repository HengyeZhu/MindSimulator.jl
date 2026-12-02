struct MacroEdgeLayout
    group::MechanismLayout
    sources::Vector{Int32}
    targets::Vector{Int32}
    weights::Vector{Float64}
    delay_steps::Vector{Int64}
end

struct MacroLayout
    exposures::Vector{Symbol}
    groups::Vector{MechanismLayout}
    edges::Vector{MacroEdgeLayout}
    history::Array{Float64, 3}
    projection_rows::Vector{Tuple{Int, Int}}
    region_group::Vector{Int32}
end

# Pack regions, projections and histories.

"""Pack ROI ownership, delayed projections and initial history on one host thread."""
function pack_macro(model::MacroModel, dt::Float64, available, names)
    count = length(model.regions)
    region_counts = Dict{String, Int}()
    for index in 1:count
        definition = model.regions[index]
        if definition === nothing
            haskey(model.micro_exposures, index) ||
                throw(ArgumentError("ROI $(model.connectivity.labels[index]) has no owner"))
        else
            digest = definition.mechanism.ir.source_digest
            region_counts[digest] = get(region_counts, digest, 0) + 1
        end
    end
    groups = MechanismRows[]
    indices = Dict{String, Int}()
    region_group = zeros(Int32, count)
    for (owner, definition) in enumerate(model.regions)
        definition === nothing && continue
        index = mechanism_group!(groups, indices, region_counts, definition.mechanism)
        region_group[owner] = index
        add_mechanism_row!(
            groups[index];
            owner,
            logical_id = UInt64(owner),
            params = definition.parameters,
        )
    end
    edge_groups = MechanismRows[]
    empty!(indices)
    sources, targets = Vector{Int32}[], Vector{Int32}[]
    weights = Vector{Float64}[]
    delay_steps = Vector{Int64}[]
    projection_counts = Dict{String, Int}()
    for projection in model.projections
        iszero(model.connectivity.weights[projection.target, projection.source]) && continue
        digest = projection.mechanism.ir.source_digest
        projection_counts[digest] = get(projection_counts, digest, 0) + 1
    end
    projection_rows = fill((0, 0), length(model.projections))
    capacity = Base.checked_add(round(Int, maximum(model.connectivity.delays) / dt), 1)
    for (declaration, projection) in enumerate(model.projections)
        weight = model.connectivity.weights[projection.target, projection.source]
        weight == 0.0 && continue
        validate_exposure_bindings(
            projection.mechanism,
            available,
            projection.source,
            projection.target,
        )
        delay = model.connectivity.delays[projection.target, projection.source]
        steps = round(Int64, delay / dt, RoundNearest)
        index = get!(indices, projection.mechanism.ir.source_digest) do
            rows = projection_counts[projection.mechanism.ir.source_digest]
            push!(edge_groups, MechanismRows(projection.mechanism; capacity = rows))
            push!(sources, sizehint!(Int32[], rows))
            push!(targets, sizehint!(Int32[], rows))
            push!(weights, sizehint!(Float64[], rows))
            push!(delay_steps, sizehint!(Int64[], rows))
            length(edge_groups)
        end
        row = add_mechanism_row!(
            edge_groups[index];
            owner = projection.target,
            logical_id = UInt64(length(weights[index]) + 1),
            params = projection.parameters,
            initial_state = projection.initial_state,
        )
        projection_rows[declaration] = (index, row)
        # MOD fields use physical delays in ms and zero-based ROI IDs.
        row_values = mechanism_row(edge_groups[index], row)
        for (field, input) in projection.mechanism.ir.construction_inputs
            value = if input == ConnectionWeight
                weight
            elseif input == ConnectionDelay
                delay
            elseif input == SourceROI
                Float64(projection.source - 1)
            else
                Float64(projection.target - 1)
            end
            row_values[field] = value
        end
        push!(sources[index], projection.source)
        push!(targets[index], projection.target)
        push!(weights[index], weight)
        push!(delay_steps[index], steps)
    end
    edges = [
        MacroEdgeLayout(
            finish_group(group; exposures = names),
            sources[index],
            targets[index],
            weights[index],
            delay_steps[index],
        ) for (index, group) in enumerate(edge_groups)
    ]
    # Slot one is time zero. Older samples wrap backwards from the end of the ring.
    history = fill(NaN, count, length(names), capacity)
    # TVB advances the history cursor for every supplied frame, including discarded frames.
    phase = mod(max(0, model.history_length - 1), capacity)
    for series in model.initial_histories
        owner, name, samples = series.owner, series.name, series.samples
        supplied = min(length(samples), capacity)
        first_sample = length(samples) - supplied + 1
        if series.private_offset != 0
            # Private states never enter the delayed coupling ring.
            group = groups[region_group[owner]]
            row = searchsortedfirst(group.owners, owner)
            values = get!(group.overrides, row) do
                fill(NaN, length(group.defaults))
            end
            values[series.private_offset] = isempty(samples) ?
                history_sample(model.runtime.seed, owner, length(names) + series.private_offset, 0, series.limits) :
                samples[first_sample + phase]
            continue
        end
        column = findfirst(==(name), names)::Int
        for slot in 0:(supplied - 1)
            history[owner, column, mod(slot - phase, capacity) + 1] = samples[first_sample + slot]
        end
        if series.limits !== nothing
            for age in supplied:(capacity - 1)
                history[owner, column, mod(-age, capacity) + 1] =
                    history_sample(model.runtime.seed, owner, column, age, series.limits)
            end
        end
    end
    plans = [finish_group(group; exposures = names) for group in groups]
    return MacroLayout(
        names,
        plans,
        edges,
        history,
        projection_rows,
        region_group,
    )
end

# A separate Philox key domain keeps model history independent of placement and MOD draws.
@inline function history_sample(seed::UInt32, owner, field, age, limits)
    lo, hi = limits
    lo == hi && return lo
    a, b, _, _ = random_words(age % UInt32, (age >> 32) % UInt32, UInt32(owner), UInt32(field), seed, UInt32(2))
    u = Float64((UInt64(a) << 21) | (UInt64(b) >> 11)) * 0x1p-53
    return (1.0 - u) * lo + u * hi
end

@inline function region_owns_exposure(plan::MacroLayout, owner, column)
    group = plan.region_group[owner]
    return group != 0 && plan.exposures[column] in plan.groups[group].mechanism.ir.exposures
end

function roi_exposures(model::MacroModel)
    available = [Set{Symbol}() for _ in model.regions]
    names = Symbol[]
    for (index, region) in enumerate(model.regions)
        region === nothing && continue
        for name in region.mechanism.ir.exposures
            push!(available[index], name)
            name in names || push!(names, name)
        end
    end
    for index in sort!(collect(keys(model.micro_exposures)))
        for name in model.micro_exposures[index]
            push!(available[index], name)
            name in names || push!(names, name)
        end
    end
    return available, names
end

# ROI ownership and projection destinations.
const COUPLES_TO_REGION = UInt8(0x01)
const COUPLES_TO_MICRO = UInt8(0x02)
const REGION_OWNS_EXPOSURE = UInt8(0x04)

function coupling_reset_masks(plan::MacroLayout)
    owners = length(plan.region_group)
    masks = zeros(UInt8, owners * length(plan.exposures))
    for group in plan.groups, column in view(group.exposure_writes, 2, :), owner in group.owners
        masks[owner + (column - 1) * owners] = REGION_OWNS_EXPOSURE
    end
    for edge in plan.edges, row in eachindex(edge.targets), binding in axes(edge.group.exposure_writes, 2)
        column = edge.group.exposure_writes[2, binding]
        direction = edge.group.exposure_writes[3, binding]
        owner = direction == 1 ? edge.sources[row] : edge.targets[row]
        index = owner + (column - 1) * owners
        masks[index] |= masks[index] & REGION_OWNS_EXPOSURE != 0 ? COUPLES_TO_REGION : COUPLES_TO_MICRO
    end
    return masks
end

function projection_publication(edge::MacroEdgeLayout, plan::MacroLayout, masks)
    contributions = Dict{Int64, Vector{Int64}}()
    owners = length(plan.region_group)
    stride = owners * length(plan.exposures)
    count = size(edge.group.data, 1)
    for row in 1:count, binding in axes(edge.group.exposure_writes, 2)
        field = edge.group.exposure_writes[1, binding]
        exposure = edge.group.exposure_writes[2, binding]
        direction = edge.group.exposure_writes[3, binding]
        owner = direction == 1 ? edge.sources[row] : edge.targets[row]
        destination = owner + (exposure - 1) * owners
        masks[destination] & REGION_OWNS_EXPOSURE == 0 && (destination += stride)
        push!(get!(Vector{Int64}, contributions, destination), row + (field - 1) * count)
    end
    destinations = sort!(collect(keys(contributions)))
    values, offsets = Int64[], Int64[1]
    for destination in destinations
        append!(values, contributions[destination])
        push!(offsets, length(values) + 1)
    end
    return (; value_offsets = values, destinations, offsets)
end
