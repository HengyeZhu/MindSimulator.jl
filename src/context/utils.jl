# Device-side views, launch contexts and host/device storage.

struct SpikeBuffer{F, I}
    times::F
    offsets::I
end
Adapt.@adapt_structure SpikeBuffer

"""Owned device descriptors and CSR contributors for publishing micro outputs."""
struct OutputPublication{B, I, L}
    banks::B
    bank_ids::I
    value_offsets::L
    offsets::L
end
Adapt.@adapt_structure OutputPublication

"""Logical mechanism fields backed by instance columns or the shared GLOBAL bank."""
struct MechanismData{Columns, V, G} <: AbstractMatrix{Float64}
    values::V
    globals::G
    count::Int
end

MechanismData{Columns}(values::V, globals::G, count::Int) where {Columns, V, G} =
    MechanismData{Columns, V, G}(values, globals, count)

mechanism_columns(::MechanismData{Columns}) where {Columns} = Columns

function Adapt.adapt_structure(to, data::MechanismData{Columns}) where {Columns}
    return MechanismData{Columns}(Adapt.adapt(to, data.values), Adapt.adapt(to, data.globals), data.count)
end

"""Only device-callable fields of a density mechanism's numerical phase."""
struct DensityOperation{F, D, C, R, W, T, U}
    function_::F
    data::D
    context::C
    ion_reads::R
    ion_writes::W
    current_fields::T
    electrode_fields::U
end
Adapt.@adapt_structure DensityOperation

# Input tags bind compiled MOD semantics to device storage.

struct DeviceContext{V, I, U, Q, W, O, E, R, B, G, P, X, T, J, DT, Order, Celsius, Window}
    voltage::V
    initial_voltage::V
    area::V
    diameter::V
    nodes::I
    targets::I
    logical_ids::U
    rng_counters::R
    rng_keys::R
    rng_words::B
    outbox::Q
    weights::W
    ions::W
    ion_rows::J
    ion_events::T
    target_offsets::O
    target_sources::I
    errors::E
    shared::G
    references::X
    serial::P
    t::Float64
    dt::DT
    secondorder::Order
    celsius::Celsius
    v_init::Float64
    window::Window
    voltage_probe::Float64
    seed::UInt32
    edge::Int64
end
Adapt.@adapt_structure DeviceContext

"""Numerical-phase inputs for MOD blocks without event or random effects."""
struct NumericalContext{V, I, G, P, X, J, DT, Order, Celsius, Window}
    voltage::V
    initial_voltage::V
    area::V
    diameter::V
    nodes::I
    ion_rows::J
    shared::G
    references::X
    serial::P
    t::Float64
    dt::DT
    secondorder::Order
    celsius::Celsius
    v_init::Float64
    window::Window
    voltage_probe::Float64
end
Adapt.@adapt_structure NumericalContext

@inline function NumericalContext(context::Union{DeviceContext, NumericalContext};
    t = context.t, dt = context.dt, voltage_probe = context.voltage_probe)
    return NumericalContext(
        context.voltage,
        context.initial_voltage,
        context.area,
        context.diameter,
        context.nodes,
        context.ion_rows,
        context.shared,
        context.references,
        context.serial,
        t,
        dt,
        context.secondorder,
        context.celsius,
        context.v_init,
        context.window,
        voltage_probe,
    )
end

@inline context_at(context::NumericalContext; kwargs...) = NumericalContext(context; kwargs...)

const KernelContext = Union{DeviceContext, NumericalContext}

@inline function context_at(
    context::DeviceContext;
    t = context.t,
    dt = context.dt,
    edge = context.edge,
    voltage_probe = context.voltage_probe,
)
    return DeviceContext(
        context.voltage,
        context.initial_voltage,
        context.area,
        context.diameter,
        context.nodes,
        context.targets,
        context.logical_ids,
        context.rng_counters,
        context.rng_keys,
        context.rng_words,
        context.outbox,
        context.weights,
        context.ions,
        context.ion_rows,
        context.ion_events,
        context.target_offsets,
        context.target_sources,
        context.errors,
        context.shared,
        context.references,
        context.serial,
        t,
        dt,
        context.secondorder,
        context.celsius,
        context.v_init,
        context.window,
        voltage_probe,
        context.seed,
        edge,
    )
end

@inline context_value(context::KernelContext, ::Val{TimeInput}, row) = context.t
@inline context_value(context::KernelContext, ::Val{StepInput}, row) = input_value(context.dt)
@inline context_value(context::KernelContext, ::Val{TemperatureInput}, row) =
    input_value(context.celsius)
@inline function context_value(context::KernelContext, ::Val{InitialVoltageInput}, row)
    node = @inbounds context.nodes[row]
    return @inbounds node == 0 ? context.v_init : context.initial_voltage[node]
end
@inline context_value(context::KernelContext, ::Val{WindowStartInput}, row) =
    phase_time(context.window)
@inline function context_value(context::KernelContext, ::Val{WindowStopInput}, row)
    window = context.window
    ticks = (phase_step(window) + 1) * input_value(window.stride)
    return CUDACore.mul_rn(Float64(ticks), input_value(window.dt))
end
@inline function context_value(context::KernelContext, ::Val{VoltageInput}, row)
    node = @inbounds context.nodes[row]
    return @inbounds node == 0 ? context.v_init :
                     isnan(context.voltage_probe) ? context.voltage[node] : context.voltage_probe
end
@inline function context_value(context::KernelContext, ::Val{AreaInput}, row)
    node = @inbounds context.nodes[row]
    return @inbounds node == 0 ? 100.0 : context.area[node]
end
@inline function context_value(context::KernelContext, ::Val{DiameterInput}, row)
    node = @inbounds context.nodes[row]
    return @inbounds node == 0 ? 0.0 : context.diameter[node]
end

@inline function mechanism_error!(context, code::Int32)
    context.outbox isa HostEventOutbox &&
        throw(ArgumentError("net_send requires a finite nonnegative delay and a target"))
    CUDACore.atomic_max!(pointer(context.errors, 1), code)
    return nothing
end

@inline function event_weight(context, first_weight::Float64, index::Integer)
    context.edge == 0 && return index == 1 ? first_weight : 0.0
    return context.weights[context.edge, index]
end

@inline function set_event_weight!(context, index::Integer, value::Float64)
    context.edge != 0 && (context.weights[context.edge, index] = value)
    return nothing
end

struct InstanceIndices{Serial}
    first::Int64
    last::Int64
end

# A parallel worker has at most one instance. Express that in the iterator,
# so lowering cannot retain a dynamic range loop around every mechanism body.
@inline Base.iterate(indices::InstanceIndices{false}) =
    indices.first <= indices.last ? (indices.first, nothing) : nothing
@inline Base.iterate(::InstanceIndices{false}, ::Nothing) = nothing
@inline Base.iterate(indices::InstanceIndices{true}, index::Int64 = indices.first) =
    index <= indices.last ? (index, index + 1) : nothing

@inline function instance_indices(count, ::Val{Serial}) where {Serial}
    index = Int64(blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    return Serial ? InstanceIndices{true}(1, index == 1 ? count : 0) :
           InstanceIndices{false}(index, count)
end

@inline block_instances(count, ::Val{Serial}) where {Serial} =
    Serial ? InstanceIndices{true}(1, blockIdx().x == 1 ? count : 0) :
    InstanceIndices{false}(blockIdx().x, count)

# Managed numerical aliases.

struct DeviceAliases{B, I, O}
    banks::B
    bank_ids::I
    offsets::O
end

Adapt.@adapt_structure DeviceAliases

"""A live scalar or array view into mechanism or GLOBAL storage."""
struct DirectField{D}
    data::D
    row::Int
    offset::Int
end

DirectField(data, row::Integer, offset::Integer) =
    DirectField{typeof(data)}(data, Int(row), Int(offset))

@inline Base.getindex(field::DirectField, index::Integer) =
    field.row == 0 ? field.data[field.offset + index - 1] :
    field.data[field.row, field.offset + index - 1]

@inline function Base.setindex!(field::DirectField, value, index::Integer)
    if field.row == 0
        field.data[field.offset + index - 1] = value
    else
        field.data[field.row, field.offset + index - 1] = value
    end
    return value
end

struct AliasField{A}
    aliases::A
    row::Int
    offset::Int
end

AliasField(aliases, row::Integer, offset::Integer) =
    AliasField{typeof(aliases)}(aliases, Int(row), Int(offset))

@inline function Base.getindex(field::AliasField, index::Integer)
    column = field.offset + index - 1
    bank = field.aliases.bank_ids[field.row, column]
    offset = field.aliases.offsets[field.row, column]
    # POINTER names the live target. NEURON's current probe changes its local
    # v argument, not NODEV or another mechanism's pointer target.
    return field.aliases.banks[bank][offset]
end

@inline function Base.setindex!(field::AliasField, value, index::Integer)
    column = field.offset + index - 1
    bank = field.aliases.bank_ids[field.row, column]
    offset = field.aliases.offsets[field.row, column]
    field.aliases.banks[bank][offset] = value
    return value
end

# Fixed model settings participate in GPU compilation without per-instance
# storage. Event subintervals still supply ordinary FP64 timesteps.
@inline input_value(::Val{Value}) where {Value} = Value
@inline input_value(value) = value

reference_offset(data, selection::VariableRef) = reference_offset(size(data, 1), selection)

function reference_offset(data::MechanismData{Columns}, selection::VariableRef) where {Columns}
    column = Columns[selection.field]
    column == 0 && return selection.field
    return (Int64(column) - 1) * data.count + selection.row
end

function reference_offset(rows::Integer, selection::VariableRef)
    selection.kind == :global && return selection.field
    selection.kind == :voltage && return selection.row
    return selection.row + (selection.field - 1) * rows
end

Base.size(data::MechanismData{Columns}) where {Columns} = (data.count, length(Columns))

@inline function Base.getindex(data::MechanismData{Columns}, row::Integer, column::Integer) where {Columns}
    @boundscheck checkbounds(data, row, column)
    position = Columns[column]
    position == 0 && return @inbounds data.globals[column]
    return @inbounds data.values[(Int64(position) - 1) * data.count + row]
end

@inline function Base.setindex!(data::MechanismData{Columns}, value, row::Integer, column::Integer) where {Columns}
    @boundscheck checkbounds(data, row, column)
    position = Columns[column]
    if position == 0
        @inbounds data.globals[column] = value
        return value
    end
    @inbounds data.values[(Int64(position) - 1) * data.count + row] = value
    return value
end

# Device buffers, transfer ownership and execution contexts.

"""GPU-reserved slots published to the host and reused after host acknowledgement."""
struct EventOutbox{D, C, H}
    values::D
    tail::C
    sequences::C
    ready::H
    head::H
end
Adapt.@adapt_structure EventOutbox

"""CUDA-owned pinned host storage with a borrowed Julia vector for CPU loops."""
struct PinnedBuffer{T}
    owner::CuArray{T, 1, CUDACore.HostMemory}
    values::Vector{T}
end

function PinnedBuffer{T}(count::Int) where {T}
    owner = CuArray{T, 1, CUDACore.HostMemory}(undef, count)
    return PinnedBuffer(owner, unsafe_wrap(Array, owner))
end

"""CUDA publication tickets, mapped host access and reusable delivery transfers."""
mutable struct EventTransport{D}
    head::Int64
    values::Vector{ScheduledEvent}
    ready::Vector{Int64}
    acknowledged::Vector{Int64}
    completed::CUDACore.CuEvent
    host_targets::BitVector
    host_receivers::Vector{Union{Nothing, HostReceiver}}
    host_reads_pending::Bool
    events::D
    staging::Union{Nothing, PinnedBuffer{ScheduledEvent}}
    transferred::CUDACore.CuEvent
end

"""CUDA buffers for one cross-scale spike exchange."""
mutable struct SpikeTransfer{E, B}
    staging::Union{Nothing, PinnedBuffer{IndexedSpike}}
    transferred::CUDACore.CuEvent
    events::E
    buffer::B
end

function SpikeTransfer(sources::Int)
    offsets = CUDACore.zeros(Int64, sources + 1)
    buffer = SpikeBuffer(CuArray{Float64}(undef, 0), offsets)
    return SpikeTransfer(nothing, CUDACore.CuEvent(CUDACore.EVENT_DISABLE_TIMING),
        CuArray{IndexedSpike}(undef, 0), buffer)
end

struct MechanismContext{C, K}
    inputs::C
    phases::K
end

"""Owned device storage and a reusable pinned host transfer region."""
struct DeviceTransfer{T, D}
    device::D
    host::PinnedBuffer{T}
    ready::CUDACore.CuEvent
    transferred::CUDACore.CuEvent
    stream::CUDACore.CuStream
end

"""Two transfer chunks and host-owned observations."""
struct RecordingBuffer{B}
    chunks::B
    values::Vector{Vector{Float64}}
    pending::Vector{Tuple{Int, Int}}
    capacity::Int
    width::Int
    samples::Int
end

struct RecordingContext{M, H, G}
    micro_records::M
    macro_records::H
    gathers::G
end

"""CUDA solver scratch, event transport and owned execution resources."""
# Keep the specialized resource table behind one heap reference in host launch calls.
mutable struct CUDAContext{V, I, Q, W}
    capacitive_diagonal::V
    diagonal::V
    rhs::V
    outbox::Q
    errors::I
    resources::W
end

# CUDA realization and retention of an algorithm's phase schedule.
struct PhaseContext
    schedule::PhaseSchedule
    stream_indices::Vector{Int}
    streams::Vector{CUDACore.CuStream}
    ready::CUDACore.CuEvent
    completed::Vector{Union{Nothing, CUDACore.CuEvent}}
    tails::Vector{Int}
end

# Device transfers, storage addressing and execution ownership.

CUDACore.CuArray(values::ConstantIndices) = CUDACore.fill(values.value, length(values))

"""Upload template vectors through one bounded staging buffer."""
function upload_geometry_vectors(vectors::Vector{Vector{T}}) where {T}
    count = sum(length, vectors; init = 0)
    device = CuArray{T}(undef, count)
    buffer = Vector{T}(undef, min(count, 131072))
    destination, used = 1, 0
    for values in vectors
        first = 1
        while first <= length(values)
            copied = min(length(values) - first + 1, length(buffer) - used)
            copyto!(buffer, used + 1, values, first, copied)
            first += copied
            used += copied
            if used == length(buffer)
                copyto!(device, destination, buffer, 1, used)
                destination += used
                used = 0
            end
        end
    end
    used == 0 || copyto!(device, destination, buffer, 1, used)
    return device
end

"""Expand shared cable geometry directly into its final device arrays."""
function allocate_geometry(geometry::Union{Nothing, CableGeometry}, voltage_dt::Float64)
    count = geometry === nothing ? 0 : length(geometry.order)
    output = (;
        parent = CuArray{Int32}(undef, count),
        area = CuArray{Float64}(undef, count),
        diameter = CuArray{Float64}(undef, count),
        axial = CuArray{Float64}(undef, count),
        axial_diagonal = CuArray{Float64}(undef, count),
        capacitive_diagonal = CuArray{Float64}(undef, count),
    )
    count == 0 && return output
    offsets = Int32[]
    first = 0
    for layout in geometry.layouts
        push!(offsets, Int32(first))
        first += length(layout.parent)
    end
    input = (;
        order = CuArray(geometry.order),
        permutation = CuArray(geometry.permutation),
        offsets = CuArray(geometry.offsets),
        counts = CuArray(geometry.counts),
        template_offsets = CuArray(offsets[geometry.templates]),
        parent = upload_geometry_vectors([layout.parent for layout in geometry.layouts]),
        area = upload_geometry_vectors([layout.area for layout in geometry.layouts]),
        diameter = upload_geometry_vectors([layout.diameter for layout in geometry.layouts]),
        axial = upload_geometry_vectors([layout.axial_conductance for layout in geometry.layouts]),
        diagonal = upload_geometry_vectors(geometry.diagonals),
        capacitance = upload_geometry_vectors([layout.capacitance for layout in geometry.layouts]),
    )
    call = CUDACore.KernelCall(expand_geometry_kernel!, output, input, voltage_dt)
    kernel = CUDACore.kernel_compile(call; always_inline = true)
    configuration = CUDACore.launch_configuration(kernel.fun)
    threads = min(count, configuration.threads)
    CUDACore.kernel_launch(kernel, call; threads, blocks = cld(count, threads))
    # These descriptors have one consumer and are not retained by a runtime graph.
    CUDACore.synchronize(CUDACore.stream(); blocking = true)
    foreach(CUDACore.unsafe_free!, values(input))
    return output
end

"""Materialize device indices without a second full CPU array."""
function CUDACore.CuArray(values::MechanismIdentifiers)
    T = eltype(values)
    device = CuArray{T}(undef, length(values))
    buffer = Vector{T}(undef, min(length(values), 32768))
    first = 1
    while first <= length(values)
        count = min(length(buffer), length(values) - first + 1)
        for offset in 1:count
            @inbounds buffer[offset] = values[first + offset - 1]
        end
        copyto!(device, first, buffer, 1, count)
        first += count
    end
    return device
end

"""Upload exact value columns through bounded staging storage."""
function copy_initial_values!(target, source::Union{ConnectionWeights, InitialValues, ValueColumn})
    buffer = Vector{eltype(source)}(undef, min(length(source), 131072))
    first, used = 1, 0
    columns = source isa ValueColumn ? (source,) : source.columns
    for column in columns
        remaining = length(column)
        previous_definition = 0
        parameter_source = nothing
        blocks = column isa ParameterColumn ? Iterators.partition(column, 8192) : column.blocks
        for block in blocks
            count = min(8192, remaining)
            offset = 1
            while offset <= count
                copied = min(count - offset + 1, length(buffer) - used)
                if block isa UniformValues
                    fill!(view(buffer, (used + 1):(used + copied)), block.value)
                elseif column isa ParameterColumn
                    first_row = length(column) - remaining + offset
                    @inbounds for index in 1:copied
                        point = column.targets[first_row + index - 1]
                        definition = column.definitions[point]
                        if definition != previous_definition
                            parameter_source = get(column.sources, definition, nothing)
                            previous_definition = definition
                        end
                        buffer[used + index] = parameter_source === nothing ? column.default :
                            parameter_source[column.rows[point]]
                    end
                else
                    copyto!(buffer, used + 1, block, offset, copied)
                end
                used += copied
                offset += copied
                if used == length(buffer)
                    # Pageable host copies stage their source before returning.
                    copyto!(target, first, buffer, 1, used)
                    first += used
                    used = 0
                end
            end
            remaining -= count
        end
    end
    used == 0 || copyto!(target, first, buffer, 1, used)
    return nothing
end

function CUDACore.CuArray(source::Union{InitialValues, ValueColumn})
    target = CuArray{eltype(source)}(undef, size(source))
    copy_initial_values!(target, source)
    return target
end

"""Upload instance columns once; GLOBAL fields refer to their shared device bank."""
function allocate_mechanism_data(plan::MechanismLayout, globals)
    values = plan.data
    count, columns = size(values)
    global_fields = falses(columns)
    for field in plan.mechanism.ir.fields
        field.scope == :global && (global_fields[fieldcolumns(field)] .= true)
    end
    any(global_fields) || return CuArray(values)

    instance_columns = findall(!, global_fields)
    layout = zeros(Int, columns)
    for (packed, column) in enumerate(instance_columns)
        layout[column] = packed
    end
    storage = CuArray{Float64}(undef, Base.checked_mul(Int64(count), length(instance_columns)))
    copy_initial_values!(storage, InitialValues(values.columns[instance_columns], count))
    return MechanismData{Tuple(layout)}(storage, globals, count)
end

# Immutable descriptor pointers use the scalar cached-load API.
@inline function cached_pointer(pointer::Core.LLVMPtr{T, CUDACore.AS.Global}, index::Integer) where {T <: Core.LLVMPtr}
    words = reinterpret(Core.LLVMPtr{UInt64, CUDACore.AS.Global}, pointer)
    return reinterpret(T, CUDACore.unsafe_cached_load(words, index, Val(8)))
end
