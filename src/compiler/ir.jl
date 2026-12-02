# Source syntax and locations.

"""Location in a MOD source, retained through lowering for diagnostics."""
struct SourceLocation
    file::String
    line::Int
    column::Int
end

struct ModError <: Exception
    location::SourceLocation
    message::String
end

function Base.showerror(io::IO, error::ModError)
    loc = error.location
    print(io, loc.file, ':', loc.line, ':', loc.column, ": ", error.message)
end

struct Token
    kind::Symbol
    text::String
    location::SourceLocation
end

"""Physical dimensions and scale used only by the compiler's unit analysis."""
struct ModUnit
    dimensions::NTuple{5, Int}
    scale::Float64
    literal::Bool
    wildcard::Bool
end

ModUnit(; scale = 1.0, literal = false, wildcard = false) =
    ModUnit((0, 0, 0, 0, 0), Float64(scale), literal, wildcard)

abstract type ModExpression end

struct NumberExpression <: ModExpression
    value::Float64
    units::Union{Nothing, String}
    unit_factor::Float64
    integer::Bool
    location::SourceLocation
end

NumberExpression(value::Float64, location::SourceLocation) =
    NumberExpression(value, nothing, 1.0, false, location)
NumberExpression(value::Float64, units, unit_factor::Float64, location::SourceLocation) =
    NumberExpression(value, units, unit_factor, false, location)

struct NameExpression <: ModExpression
    name::Symbol
    location::SourceLocation
end

"""A parenthesized DEFINE keeps its unit factor unless a lexical binding shadows it."""
struct GroupedDefine <: ModExpression
    name::Symbol
    value::Float64
    location::SourceLocation
end

struct OperationExpression <: ModExpression
    operation::Symbol
    arguments::Vector{ModExpression}
    location::SourceLocation
end

abstract type ModStatement end

struct Assignment <: ModStatement
    target::ModExpression
    value::ModExpression
    derivative::Bool
    location::SourceLocation
end

struct CallStatement <: ModStatement
    expression::ModExpression
    location::SourceLocation
end

struct Conditional <: ModStatement
    condition::ModExpression
    consequent::Vector{ModStatement}
    alternative::Vector{ModStatement}
    location::SourceLocation
end

struct WhileStatement <: ModStatement
    condition::ModExpression
    body::Vector{ModStatement}
    location::SourceLocation
end

struct LocalDeclaration <: ModStatement
    names::Vector{Symbol}
    extents::Vector{Int}
    location::SourceLocation
end

struct SolveStatement <: ModStatement
    block::Symbol
    method::Symbol
    location::SourceLocation
end

struct EventInitialStatement <: ModStatement
    body::Vector{ModStatement}
    location::SourceLocation
end

struct Declaration
    name::Symbol
    extent::Int
    storage::Symbol
    default::Union{Nothing, ModExpression}
    units::String
    bounds::Union{Nothing, Tuple{Float64, Float64}}
    location::SourceLocation
end

struct IonDeclaration
    name::Symbol
    reads::Vector{Symbol}
    writes::Vector{Symbol}
    valence::Union{Nothing, Float64}
    location::SourceLocation
end

struct ExposureBinding
    direction::Symbol
    exposure::Symbol
    variable::Symbol
    location::SourceLocation
end

struct ModBlock
    kind::Symbol
    name::Symbol
    arguments::Vector{Symbol}
    argument_units::Vector{String}
    units::String
    body::Vector{ModStatement}
    location::SourceLocation
end

mutable struct ModAST
    name::Symbol
    implicit_name::Bool
    kind::Symbol
    role::Symbol
    declarations::Vector{Declaration}
    ranges::Vector{Symbol}
    globals::Vector{Symbol}
    pointers::Vector{Symbol}
    currents::Vector{Symbol}
    electrode_currents::Vector{Symbol}
    randoms::Vector{Symbol}
    ions::Vector{IonDeclaration}
    exposures::Vector{Symbol}
    bindings::Vector{ExposureBinding}
    blocks::Vector{ModBlock}
    definitions::Dict{Symbol, Float64}
    unit_definitions::Dict{String, ModUnit}
    unit_checks::IdDict{Union{ModStatement, Declaration}, Bool}
    unit_contracts::Bool
    threadsafe::Bool
    source::String
    filename::String
    sources::Dict{String, String}
end

function ModAST(source::String, filename::String, sources::Dict{String, String})
    return ModAST(
        filename == "<string>" ? :anonymous : Symbol(first(splitext(basename(filename)))),
        true,
        :density,
        :micro,
        Declaration[],
        Symbol[],
        Symbol[],
        Symbol[],
        Symbol[],
        Symbol[],
        Symbol[],
        IonDeclaration[],
        Symbol[],
        ExposureBinding[],
        ModBlock[],
        Dict{Symbol, Float64}(),
        Dict{String, ModUnit}(),
        IdDict{Union{ModStatement, Declaration}, Bool}(),
        true,
        false,
        source,
        filename,
        sources,
    )
end

# Resolved fields, equations and execution effects.

@enum ValueType::UInt8 Real64 Boolean RealArray RandomStream

"""Language-defined inputs, resolved before GPU code generation.

User field spellings have no runtime meaning. These tags bind only the reserved
inputs for a mechanism's language role; REGION fields named v or weight remain
ordinary declared fields.
"""
@enum ExecutionInput::UInt8 begin
    TimeInput
    StepInput
    TemperatureInput
    VoltageInput
    DiameterInput
    AreaInput
    InitialVoltageInput
    EventFlagInput
    EdgeWeightInput
    WindowStartInput
    WindowStopInput
end

"""MIND inputs supplied once by the CPU connection builder."""
@enum ConstructionInput::UInt8 ConnectionWeight ConnectionDelay SourceROI TargetROI

"""Resolved storage field; extent zero denotes a scalar, otherwise a MOD array."""
struct IRField
    name::Symbol
    offset::Int
    extent::Int
    category::Symbol
    scope::Symbol
    units::String
    default::Float64
    bounds::Union{Nothing, Tuple{Float64, Float64}}
    location::SourceLocation
end

"""Transitive storage, random and event effects of a MOD block."""
struct BlockEffects
    reads::Set{Symbol}
    writes::Set{Symbol}
    random::Bool
    schedules_events::Bool
    emits_spikes::Bool
end

publishes_events(effects::BlockEffects) = effects.schedules_events || effects.emits_spikes

struct IRBlock
    kind::Symbol
    name::Symbol
    arguments::Vector{Symbol}
    argument_units::Vector{String}
    units::String
    body::Vector{ModStatement}
    effects::BlockEffects
    location::SourceLocation
end

"""A lexical LOCAL binding with its original source spelling."""
struct LocalBinding
    name::Symbol
    source_name::Symbol
    scope::Int
    extent::Int
    location::SourceLocation
end

"""Typed and name-resolved MOD representation, independent of the CUDA storage layout."""
# Shared descriptor identity and fixed bindings; AST/IR payloads remain inspectable.
mutable struct MechanismIR
    const name::Symbol
    const kind::Symbol
    const role::Symbol
    const threadsafe::Bool
    const inputs::Vector{Pair{Symbol, ExecutionInput}}
    const construction_inputs::Vector{Pair{Int, ConstructionInput}}
    const fields::Vector{IRField}
    const fieldmap::Dict{Symbol, Int}
    const blocks::Dict{Symbol, IRBlock}
    const recursive::Bool
    const locals::Dict{Symbol, Vector{LocalBinding}}
    const expression_types::IdDict{ModExpression, ValueType}
    const currents::Vector{Symbol}
    const electrode_currents::Vector{Symbol}
    const ions::Vector{IonDeclaration}
    const randoms::Vector{Symbol}
    const exposures::Vector{Symbol}
    const bindings::Vector{ExposureBinding}
    const definitions::Dict{Symbol, Float64}
    const source_digest::String
    const source::String
    const filename::String
    const sources::Dict{String, String}
end

function has_shared_writes(ir::MechanismIR)
    for field in ir.fields
        field.scope == :global || continue
        any(block -> field.name in block.effects.writes, values(ir.blocks)) && return true
        field.name in ir.exposures && return true
        any(binding -> binding.variable == field.name, ir.bindings) && return true
        any(ion -> field.name in ion.reads ||
            (field.name in ion.writes && field.name in (Symbol(ion.name, :i), Symbol(ion.name, :o))),
            ir.ions) && return true
    end
    return false
end

has_pointers(ir::MechanismIR) = any(field -> field.scope == :pointer, ir.fields)

function has_random_effects(ir::MechanismIR)
    for name in (:initial, :breakpoint, :net_receive)
        block = get(ir.blocks, name, nothing)
        block !== nothing && block.effects.random && return true
    end
    return false
end

function has_event_initializer(ir::MechanismIR)
    block = get(ir.blocks, :net_receive, nothing)
    return block !== nothing && !isempty(hoisted_statements(block.body, EventInitialStatement))
end

function has_voltage_writeback(ir::MechanismIR)
    block = get(ir.blocks, :net_receive, nothing)
    block === nothing && return false
    # Native token scanning precedes extraction of NET_RECEIVE INITIAL, so
    # references inside that initializer also request receive-time copy-in/out.
    accesses = executed_accesses(
        block, ir, :event_initialize; body = block.body,
        callees = false,
    )
    return any(
        binding ->
            last(binding) == VoltageInput &&
            (first(binding) in accesses.reads || first(binding) in accesses.writes),
        ir.inputs,
    )
end

function has_private_receive_voltage(ir::MechanismIR)
    block = get(ir.blocks, :net_receive, nothing)
    block === nothing && return false
    return !has_voltage_writeback(ir) && any(
        binding ->
            last(binding) == VoltageInput &&
            (first(binding) in block.effects.reads || first(binding) in block.effects.writes),
        ir.inputs,
    )
end
serial_instances(ir::MechanismIR) =
    has_shared_writes(ir) || has_pointers(ir) || has_voltage_writeback(ir)

function source_digest(ast::ModAST)
    content = if length(ast.sources) == 1
        only(values(ast.sources))
    else
        # INCLUDE identity follows the source tree, independent of its installation directory.
        directory = dirname(ast.filename)
        paths = sort!(collect(keys(ast.sources)); by = path -> relpath(path, directory))
        join(string(relpath(path, directory), '\0', ast.sources[path], '\0') for path in paths)
    end
    digest = bytes2hex(sha256(content))
    return ast.implicit_name ? bytes2hex(sha256(string(ast.name, '\0', digest))) : digest
end

fieldwidth(field::IRField) = max(1, field.extent)
fieldcolumns(field::IRField) = field.offset:(field.offset + fieldwidth(field) - 1)
fieldcount(ir::MechanismIR) = sum(fieldwidth, ir.fields; init = 0)
fieldinfo(ir::MechanismIR, name::Symbol) = ir.fields[ir.fieldmap[name]]
function fieldinfo(ir::MechanismIR, offset::Integer)
    for field in ir.fields
        offset in fieldcolumns(field) && return field
    end
    throw(BoundsError(ir.fields, offset))
end
fieldindex(ir::MechanismIR, name::Symbol) = fieldinfo(ir, name).offset

defaults(ir::MechanismIR) = [field.default for field in ir.fields for _ in fieldcolumns(field)]

mutable struct CompiledMechanism{I, C, S, E, N}
    const ir::MechanismIR
    const registration::Int
    const initialize!::I
    const current!::C
    const advance!::S
    const receive!::E
    const event_initialize!::N
end

"""A generated execution phase and its concrete MOD function call graph."""
struct GeneratedPhase{F, C}
    function_::F
    calls::C
end

@inline (phase::GeneratedPhase)(data, row, context, weight, flag) =
    @inline phase.function_(phase.calls, data, row, context, weight, flag)
