# Shared storage for model declarations, mechanism fields and packed references.

"""Time/index pairs viewed in place for chronological ordering."""
struct TimedIndices{V, T <: AbstractVector{V}, S} <: AbstractVector{Tuple{V, Int32}}
    times::T
    indices::S
end

Base.size(values::TimedIndices) = size(values.times)
Base.IndexStyle(::Type{<:TimedIndices}) = IndexLinear()
Base.@propagate_inbounds function Base.getindex(values::TimedIndices, index::Int)
    @boundscheck checkbounds(values, index)
    @inbounds return values.times[index], values.indices[index]
end
Base.@propagate_inbounds function Base.setindex!(values::TimedIndices, value, index::Int)
    @boundscheck checkbounds(values, index)
    @inbounds values.times[index], values.indices[index] = value
    return values
end

"""Construction storage that grows without moving existing blocks."""
mutable struct ChunkedVector{T} <: AbstractVector{T}
    blocks::Vector{Vector{T}}
    count::Int
    shift::Int
end

function ChunkedVector{T}() where {T}
    capacity = prevpow(2, max(1, 65536 ÷ Base.elsize(Vector{T})))
    return ChunkedVector{T}(Vector{T}[], 0, trailing_zeros(capacity))
end

Base.size(values::ChunkedVector) = (values.count,)
Base.IndexStyle(::Type{<:ChunkedVector}) = IndexLinear()

Base.@propagate_inbounds function Base.getindex(values::ChunkedVector, index::Int)
    @boundscheck checkbounds(values, index)
    block = ((index - 1) >> values.shift) + 1
    position = ((index - 1) & ((1 << values.shift) - 1)) + 1
    return @inbounds values.blocks[block][position]
end

Base.@propagate_inbounds function Base.setindex!(values::ChunkedVector, value, index::Int)
    @boundscheck checkbounds(values, index)
    block = ((index - 1) >> values.shift) + 1
    position = ((index - 1) & ((1 << values.shift) - 1)) + 1
    @inbounds values.blocks[block][position] = value
    return values
end

function Base.push!(values::ChunkedVector{T}, value) where {T}
    converted = convert(T, value)
    capacity = 1 << values.shift
    position = values.count & (capacity - 1)
    if position == 0
        push!(values.blocks, Vector{T}(undef, capacity))
    elseif position == length(values.blocks[end])
        resize!(values.blocks[end], capacity)
    end
    @inbounds values.blocks[end][position + 1] = converted
    values.count += 1
    return values
end

struct UniformValues{T}
    value::T
end

"""Independent entries; uniform blocks retain one value or object reference."""
mutable struct ValueColumn{T} <: AbstractVector{T}
    blocks::Vector{Union{UniformValues{T}, Vector{T}}}
    count::Int
end

ValueColumn{T}() where {T} = ValueColumn{T}(Union{UniformValues{T}, Vector{T}}[], 0)
ValueColumn{T}(count::Int, value) where {T} = ValueColumn{T}(
    Union{UniformValues{T}, Vector{T}}[UniformValues{T}(value) for _ in 1:cld(count, 8192)], count)
Base.size(values::ValueColumn) = (values.count,)
Base.IndexStyle(::Type{<:ValueColumn}) = IndexLinear()

Base.@propagate_inbounds function Base.getindex(values::ValueColumn, index::Int)
    @boundscheck checkbounds(values, index)
    block = @inbounds values.blocks[((index - 1) >> 13) + 1]
    return block isa UniformValues ? block.value : @inbounds block[((index - 1) & 8191) + 1]
end

Base.@propagate_inbounds function Base.setindex!(values::ValueColumn{T}, value, index::Int) where {T}
    @boundscheck checkbounds(values, index)
    selected = ((index - 1) >> 13) + 1
    block = @inbounds values.blocks[selected]
    actual = convert(T, value)
    if block isa UniformValues
        block.value === actual && return values
        live = min(8192, values.count - (selected - 1) * 8192)
        expanded = fill!(Vector{T}(undef, max(4, nextpow(2, live))), block.value)
        @inbounds values.blocks[selected] = expanded
        block = expanded
    end
    position = ((index - 1) & 8191) + 1
    if position > length(block)
        expanded = Vector{T}(undef, min(8192, max(position, 2length(block))))
        copyto!(expanded, 1, block, 1, length(block))
        @inbounds values.blocks[selected] = expanded
        block = expanded
    end
    @inbounds block[position] = actual
    return values
end

function Base.push!(values::ValueColumn{T}, value) where {T}
    actual = convert(T, value)
    values.count & 8191 == 0 && push!(values.blocks, UniformValues{T}(actual))
    values.count += 1
    @inbounds values[values.count] = actual
    return values
end

"""Fill complete blocks without expanding their repeated entries."""
function Base.fill!(selected::SubArray{T, 1, P, I}, value) where {
    T, P <: ValueColumn{T}, I <: Tuple{AbstractUnitRange},
}
    indices = only(parentindices(selected))
    isempty(indices) && return selected
    values = parent(selected)
    actual = convert(T, value)
    first_block = ((first(indices) - 1) >> 13) + 1
    last_block = ((last(indices) - 1) >> 13) + 1
    for block in first_block:last_block
        offset = (block - 1) << 13
        start = max(1, first(indices) - offset)
        stop = min(8192, last(indices) - offset)
        if start == 1 && stop == min(8192, length(values) - offset)
            values.blocks[block] = UniformValues{T}(actual)
        else
            for index in start:stop
                @inbounds values[offset + index] = actual
            end
        end
    end
    return selected
end

mutable struct SequentialIndices
    first::Int
    stride::Int
    last::Int
    count::Int
    present::Vector{UInt64}
    prefixes::Vector{UInt16}
end

mutable struct RepeatedIndices
    ends::Vector{UInt16}
    values::Vector{Int}
    last::Int
    count::Int
    present::Vector{UInt64}
    prefixes::Vector{UInt16}
end

"""Exact integer offsets within a block; full-width blocks use a zero base."""
struct DenseIndices{T <: Signed}
    base::Int
    values::Vector{T}
end

Base.@propagate_inbounds Base.getindex(values::DenseIndices, index::Int) =
    values.base + Int(values.values[index])

@inline function Base.getindex(values::Union{SequentialIndices, RepeatedIndices}, index::Int)
    word = ((index - 1) >> 6) + 1
    bit = UInt64(1) << ((index - 1) & 63)
    present = @inbounds values.present[word]
    present & bit == 0 && return 0
    rank = Int(@inbounds values.prefixes[word]) + count_ones(present & (bit - 1))
    return values isa SequentialIndices ? values.first + rank * values.stride :
        @inbounds values.values[searchsortedfirst(values.ends, rank + 1)]
end

"""Integer metadata retains zeros and regular runs, expanding irregular blocks exactly."""
mutable struct IndexColumn <: AbstractVector{Int}
    blocks::Vector{Union{Nothing, SequentialIndices, RepeatedIndices, DenseIndices{Int16}, DenseIndices{Int32}, DenseIndices{Int64}}}
    count::Int
    shift::Int
end

function IndexColumn(count::Int = 0)
    capacity = 65536 ÷ sizeof(Int64)
    blocks = Vector{Union{Nothing, SequentialIndices, RepeatedIndices, DenseIndices{Int16}, DenseIndices{Int32}, DenseIndices{Int64}}}(undef, cld(count, capacity))
    return IndexColumn(fill!(blocks, nothing), count, trailing_zeros(capacity))
end
Base.size(values::IndexColumn) = (values.count,)
Base.IndexStyle(::Type{IndexColumn}) = IndexLinear()

Base.@propagate_inbounds function Base.getindex(values::IndexColumn, index::Int)
    @boundscheck checkbounds(values, index)
    block = @inbounds values.blocks[((index - 1) >> values.shift) + 1]
    block === nothing && return 0
    position = ((index - 1) & ((1 << values.shift) - 1)) + 1
    if block isa DenseIndices{Int16}
        return @inbounds block.base + Int(block.values[position])
    elseif block isa DenseIndices{Int32}
        return @inbounds block.base + Int(block.values[position])
    elseif block isa DenseIndices{Int64}
        return @inbounds block.values[position]
    end
    return @inbounds block[position]
end

Base.@propagate_inbounds function Base.setindex!(values::IndexColumn, value::Integer, index::Int)
    @boundscheck checkbounds(values, index)
    value = Int(value)
    selected = ((index - 1) >> values.shift) + 1
    position = ((index - 1) & ((1 << values.shift) - 1)) + 1
    block = @inbounds values.blocks[selected]
    block === nothing && value == 0 && return values
    if block isa DenseIndices{Int64}
        @inbounds block.values[position] = value
    elseif block isa DenseIndices{Int16}
        delta, overflow = Base.Checked.sub_with_overflow(value, block.base)
        if !overflow && typemin(Int16) <= delta <= typemax(Int16)
            @inbounds block.values[position] = delta
        else
            grow_index_block!(values, selected, position, value, block)
        end
    elseif block isa DenseIndices{Int32}
        delta, overflow = Base.Checked.sub_with_overflow(value, block.base)
        if !overflow && typemin(Int32) <= delta <= typemax(Int32)
            @inbounds block.values[position] = delta
        else
            grow_index_block!(values, selected, position, value, block)
        end
    elseif block isa RepeatedIndices
        previous = block[position]
        previous == value && return values
        # Bound run storage against dense blocks, including vector growth slack.
        budget = ((1 << values.shift) * sizeof(Int16) - sizeof(block.present) - sizeof(block.prefixes)) ÷
            (2 * (sizeof(Int) + sizeof(UInt16)))
        if previous == 0 && value != 0 && position > block.last &&
           (value == block.values[end] || length(block.values) < budget)
            if value == block.values[end]
                block.ends[end] = block.count + 1
            else
                push!(block.values, Int(value))
                push!(block.ends, UInt16(block.count + 1))
            end
            word = ((position - 1) >> 6) + 1
            if word > ((block.last - 1) >> 6) + 1
                @inbounds block.prefixes[word] = block.count
            end
            @inbounds block.present[word] |= UInt64(1) << ((position - 1) & 63)
            block.last, block.count = position, block.count + 1
        else
            grow_index_block!(values, selected, position, value, block)
        end
    elseif block isa SequentialIndices
        previous = block[position]
        previous == value && return values
        fits = previous == 0 && value != 0 && position > block.last
        stride = block.stride
        if fits
            if block.count == 1
                stride, overflow = Base.Checked.sub_with_overflow(Int(value), block.first)
                fits = !overflow
            else
                delta, overflow = Base.Checked.mul_with_overflow(stride, block.count)
                expected, overflow_sum = Base.Checked.add_with_overflow(block.first, delta)
                fits = !(overflow || overflow_sum) && value == expected
            end
        end
        if fits
            word = ((position - 1) >> 6) + 1
            if word > ((block.last - 1) >> 6) + 1
                @inbounds block.prefixes[word] = block.count
            end
            @inbounds block.present[word] |= UInt64(1) << ((position - 1) & 63)
            block.stride = stride
            block.last, block.count = position, block.count + 1
        else
            grow_index_block!(values, selected, position, value, block)
        end
    else
        grow_index_block!(values, selected, position, value, block)
    end
    return values
end

@noinline function grow_index_block!(values::IndexColumn, selected, position, value, block)
    capacity = 1 << values.shift
    if block === nothing
        present, prefixes = zeros(UInt64, capacity >> 6), zeros(UInt16, capacity >> 6)
        present[((position - 1) >> 6) + 1] = UInt64(1) << ((position - 1) & 63)
        @inbounds values.blocks[selected] = SequentialIndices(value, 1, position, 1, present, prefixes)
        return nothing
    end
    if block isa SequentialIndices && block.stride == 0 && block.count > 1 &&
       value != 0 && position > block.last
        word = ((position - 1) >> 6) + 1
        if word > ((block.last - 1) >> 6) + 1
            @inbounds block.prefixes[word] = block.count
        end
        @inbounds block.present[word] |= UInt64(1) << ((position - 1) & 63)
        @inbounds values.blocks[selected] = RepeatedIndices(
            UInt16[block.count, block.count + 1], Int[block.first, value],
            position, block.count + 1, block.present, block.prefixes)
        return nothing
    end
    live = min(capacity, values.count - (selected - 1) * capacity)
    low = high = value
    for index in 1:live
        index == position && continue
        existing = @inbounds block[index]
        low, high = min(low, existing), max(high, existing)
    end
    span = Int128(high) - Int128(low)
    T = span <= Int128(typemax(Int16)) - typemin(Int16) ? Int16 :
        span <= Int128(typemax(Int32)) - typemin(Int32) ? Int32 : Int64
    base = T === Int64 ? 0 : Int((Int128(low) + Int128(high) + 1) >> 1)
    data = zeros(T, capacity)
    for index in 1:live
        existing = index == position ? value : (@inbounds block[index])
        @inbounds data[index] = Int128(existing) - base
    end
    @inbounds values.blocks[selected] = DenseIndices(base, data)
    return nothing
end

function Base.push!(values::IndexColumn, value::Integer)
    actual = Int(value)
    values.count & ((1 << values.shift) - 1) == 0 && push!(values.blocks, nothing)
    values.count += 1
    @inbounds values[values.count] = actual
    return values
end

"""Read-only view of declared scalar point parameters in physical row order."""
struct ParameterColumn <: AbstractVector{Float64}
    definitions::IndexColumn
    rows::IndexColumn
    targets::Vector{Int32}
    sources::Union{Dict{Int, ValueColumn{Float64}}, Vector{Union{Nothing, ValueColumn{Float64}}}}
    default::Float64
end

Base.size(values::ParameterColumn) = size(values.targets)
Base.IndexStyle(::Type{ParameterColumn}) = IndexLinear()

Base.@propagate_inbounds function Base.getindex(values::ParameterColumn, index::Int)
    @boundscheck checkbounds(values, index)
    target = @inbounds values.targets[index]
    source = get(values.sources, @inbounds(values.definitions[target]), nothing)
    return source === nothing ? values.default : @inbounds source[values.rows[target]]
end

"""Resolved initial columns with exact values and immutable declaration references."""
mutable struct InitialValues <: AbstractMatrix{Float64}
    columns::Vector{Union{ValueColumn{Float64}, ParameterColumn}}
    count::Int
end

InitialValues(defaults::Vector{Float64}, count::Int = 0) =
    InitialValues([ValueColumn{Float64}(count, value) for value in defaults], count)

Base.size(values::InitialValues) = (values.count, length(values.columns))
Base.@propagate_inbounds function Base.getindex(values::InitialValues, row::Int, column::Int)
    @boundscheck checkbounds(values, row, column)
    return @inbounds values.columns[column][row]
end
Base.@propagate_inbounds function Base.setindex!(values::InitialValues, value, row::Int, column::Int)
    @boundscheck checkbounds(values, row, column)
    @inbounds values.columns[column][row] = value
    return value
end

"""Append-only byte blocks for exact integer sequences."""
struct IndexArena
    bytes::ChunkedVector{UInt8}
    links::ChunkedVector{Int64}
    used::ChunkedVector{UInt8}
end

IndexArena() = IndexArena(ChunkedVector{UInt8}(), ChunkedVector{Int64}(), ChunkedVector{UInt8}())

struct IndexList{T <: Signed}
    first::Int64
    last::Int64
    count::Int64
    initial::T
    previous::T
end

IndexList{T}() where {T} = IndexList{T}(0, 0, 0, zero(T), zero(T))

"""Append an integer using modular deltas, retaining its complete bit pattern."""
@inline function append_index!(arena::IndexArena, list::IndexList{T}, value::T) where {T}
    list.count == 0 && return IndexList{T}(0, 0, 1, value, value)
    U = unsigned(T)
    difference = (value % U) - (list.previous % U)
    width = max(1, cld(8sizeof(T) - leading_zeros(difference), 7))
    first, last = list.first, list.last
    used = last == 0 ? 0 : Int(@inbounds arena.used[last])
    if last == 0 || used + width > 128
        node = Int64(length(arena.links) + 1)
        push!(arena.links, 0)
        push!(arena.used, 0)
        capacity = 1 << arena.bytes.shift
        if arena.bytes.count & (capacity - 1) == 0
            push!(arena.bytes.blocks, zeros(UInt8, capacity))
        elseif (arena.bytes.count & (capacity - 1)) + 128 > length(arena.bytes.blocks[end])
            block = arena.bytes.blocks[end]
            previous = length(block)
            resize!(block, capacity)
            fill!(view(block, (previous + 1):capacity), 0)
        end
        arena.bytes.count = Base.checked_add(arena.bytes.count, 128)
        if last == 0
            first = node
        else
            @inbounds arena.links[last] = node
        end
        last, used = node, 0
    end
    offset = (last - 1) * 128 + used
    for byte in 1:width
        encoded = (difference & U(0x7f)) % UInt8
        byte < width && (encoded |= 0x80)
        @inbounds arena.bytes[offset + byte] = encoded
        difference >>= 7
    end
    @inbounds arena.used[last] = used + width
    return IndexList{T}(first, last, Base.checked_add(list.count, 1), list.initial, value)
end

struct IndexSequence{T <: Signed}
    arena::IndexArena
    list::IndexList{T}
end

Base.length(sequence::IndexSequence) = sequence.list.count
Base.eltype(::Type{IndexSequence{T}}) where {T} = T

@inline function Base.iterate(sequence::IndexSequence{T},
    state = (sequence.list.count, Int64(0), 0, zero(T))) where {T}
    remaining, node, position, previous = state
    remaining == 0 && return nothing
    list, arena = sequence.list, sequence.arena
    position == 0 && return list.initial, (remaining - 1, list.first, 1, list.initial)
    U = unsigned(T)
    offset, difference, shift = (node - 1) * 128, zero(U), 0
    while true
        byte = @inbounds arena.bytes[offset + position]
        position += 1
        difference |= U(byte & 0x7f) << shift
        byte < 0x80 && break
        shift += 7
    end
    value = reinterpret(T, (previous % U) + difference)
    if position > @inbounds arena.used[node]
        node = @inbounds arena.links[node]
        position = 1
    end
    return value, (remaining - 1, node, position, value)
end

struct InputGroup
    time::Float64
    indices::IndexList{Int32}
end

"""Exact input times shared by their events, with encoded source indices."""
mutable struct InputSchedule
    groups::ChunkedVector{InputGroup}
    indices::Dict{Float64, Int64}
    arena::IndexArena
end

InputSchedule() = InputSchedule(ChunkedVector{InputGroup}(), Dict{Float64, Int64}(), IndexArena())

"""Append supplied events with complete FP64 time keys and grow only required storage."""
function append_inputs!(inputs::InputSchedule, times, source::Int32)
    isempty(times) && return nothing
    if isempty(inputs.indices) && !isempty(inputs.groups)
        for (index, group) in enumerate(inputs.groups)
            inputs.indices[group.time] = index
        end
    end
    for supplied in times
        time = iszero(supplied) ? 0.0 : supplied
        index = get(inputs.indices, time, Int64(0))
        if index == 0
            indices = append_index!(inputs.arena, IndexList{Int32}(), source)
            push!(inputs.groups, InputGroup(time, indices))
            inputs.indices[time] = length(inputs.groups)
        else
            group = @inbounds inputs.groups[index]
            indices = append_index!(inputs.arena, group.indices, source)
            @inbounds inputs.groups[index] = InputGroup(time, indices)
        end
    end
    return nothing
end

function prepare_inputs!(inputs::InputSchedule)
    # Preparing a schedule releases its time index; appending events rebuilds it.
    isempty(inputs.indices) && return nothing
    # New pattern sources append in declaration order, including repeated occurrences at one time.
    sort!(inputs.groups; by = group -> group.time, alg = QuickSort)
    inputs.indices = Dict{Float64, Int64}()
    for column in (inputs.groups, inputs.arena.bytes, inputs.arena.links, inputs.arena.used)
        isempty(column) && continue
        used = ((length(column) - 1) & ((1 << column.shift) - 1)) + 1
        resize!(column.blocks[end], used)
    end
    return nothing
end

struct ConstantIndices <: AbstractVector{Int32}
    value::Int32
    count::Int
end

Base.size(values::ConstantIndices) = (values.count,)
Base.IndexStyle(::Type{ConstantIndices}) = IndexLinear()
Base.@propagate_inbounds function Base.getindex(values::ConstantIndices, row::Int)
    @boundscheck checkbounds(values, row)
    return values.value
end

"""Micro identities reuse the logical node map and declared point targets."""
struct MechanismIdentifiers{L <: AbstractVector{<:Integer}, T <: AbstractVector{Int32}} <: AbstractVector{UInt64}
    logical_nodes::L
    nodes::Vector{Int32}
    targets::T
    offset::UInt64
end

Base.size(identifiers::MechanismIdentifiers) = size(identifiers.nodes)
Base.IndexStyle(::Type{<:MechanismIdentifiers}) = IndexLinear()
Base.@propagate_inbounds function Base.getindex(identifiers::MechanismIdentifiers, row::Int)
    @boundscheck checkbounds(identifiers, row)
    target = @inbounds identifiers.targets[row]
    target != 0 && return identifiers.offset + UInt64(target)
    return @inbounds UInt64(identifiers.logical_nodes[identifiers.nodes[row]])
end

struct ConnectionDefinition
    target::Int32
    weight::Float64
    delay::Float64
end

"""One source adjacency and independent edge fields in declaration order."""
struct ConnectionStore <: AbstractVector{ConnectionDefinition}
    sources::Dict{Int32, IndexList{Int64}}
    arena::IndexArena
    targets::IndexColumn
    weights::ValueColumn{Float64}
    delays::ValueColumn{Float64}
end

ConnectionStore() = ConnectionStore(Dict{Int32, IndexList{Int64}}(), IndexArena(),
    IndexColumn(), ValueColumn{Float64}(), ValueColumn{Float64}())

"""Source views preserve edge order and resolve macro inputs after micro source registration."""
struct SourceFanout <: AbstractVector{IndexSequence{Int64}}
    sources::Dict{Int32, IndexList{Int64}}
    arena::IndexArena
    micro_sources::Int
    count::Int
end

"""Independent initial weight columns, with the declared primary column shared by the layout."""
struct ConnectionWeights <: AbstractMatrix{Float64}
    columns::Vector{ValueColumn{Float64}}
end

Base.size(connections::ConnectionStore) = size(connections.targets)
Base.IndexStyle(::Type{ConnectionStore}) = IndexLinear()
Base.@propagate_inbounds function Base.getindex(connections::ConnectionStore, index::Int)
    @boundscheck checkbounds(connections, index)
    @inbounds return ConnectionDefinition(connections.targets[index],
        connections.weights[index], connections.delays[index])
end

Base.size(fanout::SourceFanout) = (fanout.count,)
Base.IndexStyle(::Type{SourceFanout}) = IndexLinear()
Base.@propagate_inbounds function Base.getindex(fanout::SourceFanout, source::Int)
    @boundscheck checkbounds(fanout, source)
    key = source <= fanout.micro_sources ? source : fanout.micro_sources - source
    return IndexSequence(fanout.arena, get(fanout.sources, key, IndexList{Int64}()))
end

Base.size(weights::ConnectionWeights) = (length(first(weights.columns)), length(weights.columns))
Base.@propagate_inbounds function Base.getindex(weights::ConnectionWeights, row::Int, column::Int)
    @boundscheck checkbounds(weights, row, column)
    return @inbounds weights.columns[column][row]
end
Base.@propagate_inbounds function Base.setindex!(weights::ConnectionWeights, value, row::Int, column::Int)
    @boundscheck checkbounds(weights, row, column)
    @inbounds weights.columns[column][row] = value
    return weights
end

"""A variable selection resolved after its owning model is prepared."""
struct VariableSelection{F, M, A, K}
    function_::F
    model::M
    arguments::A
    keywords::K
end

Base.propertynames(ref::VariableSelection, private::Bool = false) =
    private ? fieldnames(typeof(ref)) : ()

"""Global finitialize concentrations (mM) and registered charge of an ion."""
struct IonSpecies
    valence::Union{Nothing, Float64}
    internal::Float64
    external::Float64
    function IonSpecies(; valence = nothing, internal = 1.0, external = 1.0)
        charge = valence === nothing ? nothing : Float64(valence)
        ci, co = Float64(internal), Float64(external)
        charge === nothing || isfinite(charge) || throw(ArgumentError("ion valence must be finite"))
        isfinite(ci) && ci >= 0 && isfinite(co) && co >= 0 ||
            throw(ArgumentError("ion concentrations must be finite and nonnegative"))
        return new(charge, ci, co)
    end
end

"""Declaration settings shared by micro and macro, including their Philox root seed."""
mutable struct ModelRuntime
    started::Bool
    bindings::Vector{Pair{Any, Any}}
    seed::UInt32
    celsius::Float64
    ions::Dict{Symbol, IonSpecies}
end

ModelRuntime() = ModelRuntime(false, Pair{Any, Any}[], UInt32(1), 6.3, default_ions())

# Mechanism parameters shared by every model role.

"""An insertion parameter addressing shared compartment storage instead of a MOD instance field."""
struct IonField
    name::Symbol
    species::Symbol
    column::Int
end

struct ParameterValue{F, T}
    field::F
    value::T
end

"""Declared parameter columns with independent entries for each instance."""
struct InstanceParameters
    fields::Vector{Union{IRField, IonField}}
    columns::Vector{Union{ValueColumn{Float64}, ValueColumn{Any}}}
    callbacks::Bool
    ion_order::Union{Nothing, Vector{Int}}
end

struct InstanceParameterRow <: AbstractVector{Pair{Symbol}}
    parameters::InstanceParameters
    row::Int
end

Base.size(row::InstanceParameterRow) = (length(row.parameters.fields),)
Base.IndexStyle(::Type{InstanceParameterRow}) = IndexLinear()
@inline Base.getindex(row::InstanceParameterRow, index::Int) =
    row.parameters.fields[index].name => row.parameters.columns[index][row.row]

parameter_signature(parameters) = Tuple(
    (Symbol(name), value isa Real ? 0 : value isa Function ? 1 : 2)
    for (name, value) in pairs(parameters))

function InstanceParameters(signature, ir::MechanismIR)
    fields = Union{IRField, IonField}[]
    for (name, _) in signature
        slot = ion_field_slot((ion.name for ion in ir.ions), name)
        if slot !== nothing && (!haskey(ir.fieldmap, name) ||
                any(ion -> name in ion.reads || name in ion.writes, ir.ions))
            species, column = slot
            ir.kind !== :artificial && column <= 3 ||
                throw(ArgumentError("$name is not a settable compartment concentration or reversal potential"))
            push!(fields, IonField(name, species, column))
        else
            push!(fields, checked_parameter_field(ir, name))
        end
    end
    callbacks = any(field -> last(field) == 1, signature)
    return InstanceParameters(fields,
        Union{ValueColumn{Float64}, ValueColumn{Any}}[
            kind == 0 ? ValueColumn{Float64}() : ValueColumn{Any}() for (_, kind) in signature],
        callbacks, any(f -> f isa IonField, fields) ? Int[] : nothing)
end

function local_ion_value(field::IonField, value::Real)
    v = Float64(value)
    isfinite(v) && (field.column == 1 || v >= 0) || throw(ArgumentError("invalid value for $(field.name)"))
    return v
end

function captured_parameter(value, field::IonField)
    value isa Function && return value
    value isa Real || throw(ArgumentError("$(field.name) expects a scalar or location callback"))
    return local_ion_value(field, value)
end

# Capture caller-owned arrays at declaration; scalar parameters use the simulation precision.
function captured_parameter(value, field)
    value isa Real && return Float64(value)
    value isa AbstractArray || return value
    if field.scope === :pointer
        value isa AbstractVector && length(value) == fieldwidth(field) ||
            throw(DimensionMismatch("$(field.name) expects $(fieldwidth(field)) field references"))
    end
    return copy(value)
end

function append_parameters!(stored::InstanceParameters, parameters, order::Int)
    supplied = values(parameters)
    captured = if supplied isa Tuple
        ntuple(i -> captured_parameter(supplied[i], stored.fields[i]), Val(length(supplied)))
    else
        map(captured_parameter, supplied, stored.fields)
    end
    stored.ion_order === nothing || push!(stored.ion_order, order)
    for (column, value) in zip(stored.columns, captured)
        push!(column, value)
    end
    return isempty(stored.columns) ? 0 : length(first(stored.columns))
end

function apply_parameters!(row, ir::MechanismIR, parameters; location = nothing)
    # Resolve names and evaluate callbacks in declaration order.
    for (name, value) in pairs(parameters)
        field = checked_parameter_field(ir, name)
        field.scope == :pointer && continue
        actual = value isa Function ? value(location) : value
        assign_parameter!(row, field.offset, field.extent, name, actual)
    end
    return row
end

function parameter_values(values, ir::MechanismIR; state::Bool = false)
    state && isempty(values) && return nothing
    result = Dict{Symbol, Any}()
    for (key, value) in pairs(values)
        name = Symbol(key)
        field = checked_parameter_field(ir, name)
        if state
            field.category === :state || throw(ArgumentError("initial_state expects a MOD STATE field: $name"))
        else
            field.category === :parameter || field.scope === :pointer ||
                throw(ArgumentError("params expects a MOD PARAMETER or POINTER: $name"))
        end
        result[name] = captured_parameter(value, field)
    end
    return result
end

# Parameter access rules shared by immediate and reusable bindings.

@inline function assign_parameter!(row, offset, extent, name, value)
    if extent == 0
        converted = value isa Float64 ? value : Float64(value)::Float64
        isfinite(converted) || throw(ArgumentError("non-finite value for $name"))
        row[offset] = converted
    else
        length(value) == extent || throw(DimensionMismatch("array parameter $name"))
        for (index, element) in enumerate(value)
            converted = element isa Float64 ? element : Float64(element)::Float64
            isfinite(converted) || throw(ArgumentError("non-finite value for $name"))
            row[offset + index - 1] = converted
        end
    end
    return nothing
end

@inline function checked_parameter_field(ir::MechanismIR, name::Symbol)
    index = get(ir.fieldmap, name, 0)
    index != 0 || throw(ArgumentError("$(ir.name) has no field $name"))
    field = ir.fields[index]
    field.category == :constant && throw(ArgumentError("CONSTANT $name cannot be overridden"))
    any(binding -> first(binding) == name, ir.inputs) && throw(
        ArgumentError(
            "$name is supplied by the simulation context; specify it when creating or building the model",
        ),
    )
    any(binding -> first(binding) == field.offset, ir.construction_inputs) && throw(
        ArgumentError(
            "$name is supplied by the connection builder; configure connectivity instead",
        ),
    )
    if any(ion -> name in ion.reads || name in ion.writes, ir.ions)
        throw(ArgumentError("$name belongs to the shared ion"))
    end
    return field
end

function bind_parameters(fields)
    return Tuple(ParameterValue(field, column) for (column, field) in enumerate(fields)
        if field isa IonField || field.scope !== :pointer)
end

struct MechanismLayout
    mechanism::CompiledMechanism
    data::InitialValues
    # Zero rows indicate that INITIAL has no explicit per-instance override.
    initial_overrides::Matrix{Float64}
    nodes::Vector{Int32}
    targets::Union{Vector{Int32}, ConstantIndices}
    owners::Union{Vector{Int32}, ConstantIndices}
    logical_ids::Union{Vector{UInt64}, MechanismIdentifiers}
    ion_rows::Union{Matrix{Int32}, Matrix{Int64}}
    ion_reads::Matrix{Int32}
    ion_writes::Matrix{Int32}
    exposure_reads::Matrix{Int32}
    exposure_writes::Matrix{Int32}
end

# Mechanism rows and initial column storage.

"""Logical callback order mapped to final physical rows; only explicit INITIAL overrides need rows."""
mutable struct MechanismRows
    mechanism::CompiledMechanism
    defaults::Vector{Float64}
    values::InitialValues
    overrides::Dict{Int, Vector{Float64}}
    nodes::Vector{Int32}
    targets::Union{Vector{Int32}, ConstantIndices}
    owners::Union{Vector{Int32}, ConstantIndices}
    logical_ids::Union{Vector{UInt64}, MechanismIdentifiers}
    physical_rows::Union{UnitRange{Int}, Vector{Int}}
end

function MechanismRows(mechanism; capacity::Int = 0)
    initial = defaults(mechanism.ir)
    return MechanismRows(
        mechanism,
        initial,
        InitialValues(initial),
        Dict{Int, Vector{Float64}}(),
        sizehint!(Int32[], capacity),
        mechanism.ir.kind == :density ? Int32[] : sizehint!(Int32[], capacity),
        mechanism.ir.role == :micro ? Int32[] : sizehint!(Int32[], capacity),
        mechanism.ir.role == :micro ? UInt64[] : sizehint!(UInt64[], capacity),
        Int[],
    )
end

function mechanism_group!(groups, group_indices, row_counts, mechanism)
    return get!(group_indices, mechanism.ir.source_digest) do
        capacity = row_counts[mechanism.ir.source_digest]
        push!(groups, MechanismRows(mechanism; capacity))
        length(groups)
    end
end

function add_mechanism_row!(
    group::MechanismRows;
    node = 0,
    target = 0,
    owner = 0,
    logical_id = 0,
    params = NamedTuple(),
    initial_state = nothing,
)
    # Append defaults first; parameter callbacks then run once for this logical row.
    row = length(group.nodes) + 1
    for (column, value) in zip(group.values.columns, group.defaults)
        push!(column, value)
    end
    group.values.count = row
    apply_parameters!(mechanism_row(group, row), group.mechanism.ir, params)
    if initial_state !== nothing
        overrides = fill(NaN, length(group.defaults))
        apply_parameters!(overrides, group.mechanism.ir, initial_state)
        group.overrides[row] = overrides
    end
    push!(group.nodes, Int32(node))
    push!(group.targets, Int32(target))
    push!(group.owners, Int32(owner))
    push!(group.logical_ids, UInt64(logical_id))
    return row
end

function finish_group(
    group::MechanismRows;
    ion_locations = IonLocations(),
    exposures = Symbol[],
)
    width = length(group.defaults)
    count = length(group.nodes)
    # Most density groups have no explicit INITIAL override. Retain the field
    # dimension for GLOBAL validation without materializing an unused matrix.
    overrides = fill(NaN, isempty(group.overrides) ? 0 : count, width)
    for (original, values) in group.overrides
        row = isempty(group.physical_rows) ? original : group.physical_rows[original]
        copyto!(view(overrides, row, :), values)
    end
    ion_reads, ion_writes = Vector{Int32}[], Vector{Int32}[]
    row_type = length(ion_locations) <= typemax(Int32) ? Int32 : Int64
    ion_rows = zeros(row_type, count, length(group.mechanism.ir.ions))
    for (slot, ion) in enumerate(group.mechanism.ir.ions)
        for (row, node) in enumerate(group.nodes)
            node != 0 && (ion_rows[row, slot] = ion_locations[(node, ion.name)])
        end
        # NMODL loads written concentrations even without an explicit READ.
        reads = unique!(
            [
                ion.reads;
                filter(name -> name in (Symbol(ion.name, :i), Symbol(ion.name, :o)), ion.writes);
            ],
        )
        for (names, destination) in ((reads, ion_reads), (ion.writes, ion_writes))
            for name in names
                suffix = findfirst(==(name), Base.front(ion_fields(ion.name)))
                suffix === nothing && throw(ArgumentError("unknown ion field $name"))
                push!(destination, Int32[fieldindex(group.mechanism.ir, name), suffix, slot])
            end
        end
    end
    reads, writes = Vector{Int32}[], Vector{Int32}[]
    for binding in group.mechanism.ir.bindings
        offset = findfirst(==(binding.exposure), exposures)
        direction = binding.direction in (:read_source, :write_source) ? 1 : 2
        destination = binding.direction in (:read_source, :read_target) ? reads : writes
        push!(destination, Int32[fieldindex(group.mechanism.ir, binding.variable), offset, direction])
    end
    for name in group.mechanism.ir.exposures
        offset = findfirst(==(name), exposures)
        entry = Int32[fieldindex(group.mechanism.ir, name), offset, 2]
        push!(writes, entry)
        push!(reads, entry)
    end
    unique!(reads)
    unique!(writes)
    allunique(first, reads) ||
        throw(ArgumentError("$(group.mechanism.ir.name) reads different ROI inputs into the same MOD field; use distinct AS names"))
    return MechanismLayout(
        group.mechanism,
        group.values,
        overrides,
        group.nodes,
        group.targets,
        group.owners,
        group.logical_ids,
        ion_rows,
        isempty(ion_reads) ? zeros(Int32, 3, 0) : reduce(hcat, ion_reads),
        isempty(ion_writes) ? zeros(Int32, 3, 0) : reduce(hcat, ion_writes),
        isempty(reads) ? zeros(Int32, 3, 0) : reduce(hcat, reads),
        isempty(writes) ? zeros(Int32, 3, 0) : reduce(hcat, writes),
    )
end

function mechanism_row(group::MechanismRows, row::Integer)
    physical = isempty(group.physical_rows) ? row : group.physical_rows[row]
    return view(group.values, physical, :)
end

"""A scalar location within one packed layout."""
struct VariableRef
    kind::Symbol
    group::Int
    row::Int
    field::Int
end
