# Connectome data.

"""Directed connectome matrices use [target, source] indexing and millisecond delays."""
struct Connectivity
    labels::Vector{String}
    weights::Matrix{Float64}
    delays::Matrix{Float64}
end

"""Declare ROI connection weights and millisecond delays from matrices or a CSV file.

Matrices use [target, source] indexing. Files use MIND_Sim's labelled
matrix,weights / matrix,delays_ms CSV format. Select the declared ROIs with mind.roi.
"""
function load_connectivity(labels, weights::AbstractMatrix, delays::AbstractMatrix)
    require_declaration()
    declarations[].macro_model === nothing || throw(ArgumentError("connectivity is already declared"))
    names = [String(label) for label in labels]
    count = length(names)
    count > 0 && all(!isempty, names) && allunique(names) ||
        throw(ArgumentError("ROI labels must be nonempty and unique"))
    size(weights) == size(delays) == (count, count) ||
        throw(DimensionMismatch("connectivity matrices must match ROI labels"))
    all(isfinite, weights) && all(isfinite, delays) && all(>=(0.0), delays) ||
        throw(ArgumentError("connectivity must be finite with nonnegative delays"))
    micro = declarations[].micro
    declarations[].macro_model = MacroModel(
        micro.runtime,
        Connectivity(names, Matrix{Float64}(weights), Matrix{Float64}(delays)),
        Union{Nothing, RegionDefinition}[nothing for _ in names],
        Dict{Int, Vector{Symbol}}(),
        MacroProjection[],
        RegionalHistory[], 0,
        micro,
        MicroOutputBinding[],
        MicroInputBinding[],
    )
    return nothing
end

# ROI ownership and projections.

struct RegionDefinition
    mechanism::CompiledMechanism
    parameters::Dict{Symbol, Any}
end

struct MicroOutputBinding
    roi::Int
    mechanism::CompiledMechanism
    sources::Set{Int64}
    parameters::Dict{Symbol, Any}
    initial_state::Union{Nothing, Dict{Symbol, Any}}
end

struct MicroInputBinding
    roi::Int
    mechanism::CompiledMechanism
    parameters::Dict{Symbol, Any}
    initial_state::Union{Nothing, Dict{Symbol, Any}}
end

struct MacroProjection
    source::Int
    target::Int
    mechanism::CompiledMechanism
    parameters::Dict{Symbol, Any}
    initial_state::Union{Nothing, Dict{Symbol, Any}}
end

struct RegionalHistory
    owner::Int
    name::Symbol
    private_offset::Int
    samples::Vector{Float64}
    limits::Union{Nothing, NTuple{2, Float64}}
end

mutable struct MacroModel
    runtime::ModelRuntime
    const connectivity::Connectivity
    regions::Vector{Union{Nothing, RegionDefinition}}
    micro_exposures::Dict{Int, Vector{Symbol}}
    projections::Vector{MacroProjection}
    initial_histories::Vector{RegionalHistory}
    history_length::Int
    const micro::MicroModel
    outputs::Vector{MicroOutputBinding}
    inputs::Vector{MicroInputBinding}
end

struct ROI
    model::MacroModel
    index::Int
end

"""A regional mechanism or coupling rule bound to one declaration."""
struct RegionalRule{Role}
    model::MacroModel
    index::Int
end

Base.show(io::IO, rule::RegionalRule{Role}) where {Role} = print(io, Role, "[", rule.index, "]")

function roi(label)
    model = declarations[].macro_model
    model === nothing && throw(ArgumentError("load connectivity before selecting an ROI"))
    index = label isa Integer ? Int(label) : findfirst(==(String(label)), model.connectivity.labels)
    index !== nothing && 1 <= index <= length(model.regions) ||
        throw(ArgumentError("unknown ROI $label"))
    return ROI(model, index)
end

"""Attach a REGION mechanism. Rows of history and state_variable_range follow MOD STATE
declaration order (array elements in index order). History columns are macro steps, oldest
to newest. Range columns are lower and upper bounds. One history column sets the initial state.
"""
function attach_macro!(region::ROI, mechanism; params = NamedTuple(),
    history = nothing, state_variable_range = nothing)
    require_declaration()
    compiled = resolve_mechanism(mechanism)
    compiled.ir.role == :region || throw(ArgumentError("expected a MIND REGION mechanism"))
    region.model.regions[region.index] === nothing || throw(ArgumentError("ROI already has a REGION owner"))
    micro_fields = get(region.model.micro_exposures, region.index, Symbol[])
    isdisjoint(micro_fields, compiled.ir.exposures) ||
        throw(ArgumentError("micro and REGION exposures must have disjoint owners"))
    values = parameter_values(params, compiled.ir)
    owner = RegionDefinition(compiled, values)
    capture_history!(region, history, state_variable_range, compiled.ir.exposures, compiled.ir)
    region.model.regions[region.index] = owner
    rule = RegionalRule{:region}(region.model, region.index)
    has_pointers(compiled.ir) && capture_pointers!(rule, compiled, values)
    return rule
end

"""Use the declared micro populations to supply this ROI's exposures.

ROI exposures define its macro-facing variables. Cells and point processes retain
their identities. Rows of history and state_variable_range follow the exposure order.
"""
function attach_micro!(region::ROI; exposures, history = nothing, state_variable_range = nothing)
    require_declaration()
    model = region.model
    !haskey(model.micro_exposures, region.index) || throw(ArgumentError("ROI already has a micro owner"))
    fields = unique(Symbol.(exposures))
    retained = model.regions[region.index]
    retained === nothing || isdisjoint(fields, retained.mechanism.ir.exposures) ||
        throw(ArgumentError("micro and REGION exposures must have disjoint owners"))
    capture_history!(region, history, state_variable_range, fields, nothing)
    model.micro_exposures[region.index] = fields
    return region
end

# ROI exposure ownership and binding validation.

Base.show(io::IO, region::ROI) =
    print(io, "ROI(", repr(region.model.connectivity.labels[region.index]), ")")

function capture_history!(region::ROI, history::Union{Nothing, AbstractMatrix},
    ranges::Union{Nothing, AbstractMatrix}, exposures, ir)
    history === nothing && ranges === nothing && return nothing
    rows = if ir === nothing
        [(name, 0) for name in exposures]
    else
        [(field.name, field.name in exposures ? 0 : offset)
            for field in ir.fields if field.category === :state for offset in fieldcolumns(field)]
    end
    count = region.model.history_length
    if history !== nothing
        size(history, 1) == length(rows) && size(history, 2) > 0 ||
            throw(DimensionMismatch("history needs one row per state and at least one time column"))
        count == 0 || count == size(history, 2) ||
            throw(DimensionMismatch("explicit histories must share one time axis"))
        count = size(history, 2)
    end
    ranges === nothing || size(ranges) == (length(rows), 2) ||
        throw(DimensionMismatch("state_variable_range needs one row per state and two bounds columns"))
    declared = RegionalHistory[]
    for (i, (name, offset)) in enumerate(rows)
        samples = history === nothing ? Float64[] : collect(Float64, view(history, i, :))
        all(isfinite, samples) || throw(ArgumentError("invalid history for $name"))
        limits = if ranges !== nothing
            lo, hi = Float64(ranges[i, 1]), Float64(ranges[i, 2])
            isfinite(lo) && isfinite(hi) && lo <= hi || throw(ArgumentError("invalid history range for $name"))
            (lo, hi)
        end
        push!(declared, RegionalHistory(region.index, name, offset, samples, limits))
    end
    append!(region.model.initial_histories, declared)
    region.model.history_length = count
    return nothing
end
