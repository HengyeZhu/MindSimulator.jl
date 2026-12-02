# Units for electrophysiology. Dimensions are (length, mass, time, charge,
# temperature); scales use metres, kilograms, seconds, coulombs and kelvins.
# The SI defining constants are exact (BIPM, SI Brochure, 9th edition).
const ELEMENTARY_CHARGE = 1.602176634e-19
const BOLTZMANN_CONSTANT = 1.380649e-23
const AVOGADRO_CONSTANT = 6.02214076e23
const FARADAY_CONSTANT = ELEMENTARY_CHARGE * AVOGADRO_CONSTANT
const MOLAR_GAS_CONSTANT = BOLTZMANN_CONSTANT * AVOGADRO_CONSTANT

Base.:*(a::ModUnit, b::ModUnit) = ModUnit(
    a.dimensions .+ b.dimensions, a.scale * b.scale, a.literal && b.literal, a.wildcard || b.wildcard,
)
Base.:^(unit::ModUnit, n::Integer) =
    ModUnit(unit.dimensions .* n, unit.scale^Float64(n), unit.literal, unit.wildcard)
Base.inv(unit::ModUnit) = ModUnit(map(-, unit.dimensions), inv(unit.scale), unit.literal, unit.wildcard)
Base.:/(a::ModUnit, b::ModUnit) = a * inv(b)

const MOD_STANDARD_UNITS = let
    units = Dict{String, ModUnit}()
    function define(names, unit::ModUnit, scale = 1.0)
        value = ModUnit(unit.dimensions, unit.scale * scale, false, false)
        for name in split(names)
            units[name] = value
        end
        return value
    end

    metre = define("m meter metre", ModUnit((1, 0, 0, 0, 0), 1.0, false, false))
    kg = define("kg kilogram", ModUnit((0, 1, 0, 0, 0), 1.0, false, false))
    second = define("s sec second", ModUnit((0, 0, 1, 0, 0), 1.0, false, false))
    coulomb = define("C coul coulomb", ModUnit((0, 0, 0, 1, 0), 1.0, false, false))
    kelvin = define("K kelvin degK degC", ModUnit((0, 0, 0, 0, 1), 1.0, false, false))

    amp = define("A amp ampere", coulomb / second)
    newton = define("N newton", kg * metre / second^2)
    joule = define("J joule", newton * metre)
    volt = define("V volt", joule / coulomb)
    ohm = define("ohm", volt / amp)
    define("S siemens mho", amp / volt)
    define("F farad", coulomb / volt)
    define("W watt", joule / second)
    define("Pa pascal", newton / metre^2)
    define("Hz hz hertz", second^(-1))

    define("micron", metre, 1e-6)
    define("angstrom", metre, 1e-10)
    define("liter litre L l", metre^3, 1e-3)
    define("gram g", kg, 1e-3)
    define("min minute", second, 60.0)
    define("hr hour", second, 3600.0)
    define("megohm", ohm, 1e6)
    define("eV electronvolt", joule, ELEMENTARY_CHARGE)

    # MOD treats amount in mol as unity; mole denotes Avogadro's conversion factor.
    define("molar M", metre^(-3), 1000.0)
    define("mol rad radian", ModUnit())
    define("mole avogadro", ModUnit(), AVOGADRO_CONSTANT)
    define("e", coulomb, ELEMENTARY_CHARGE)
    define("faraday", coulomb, FARADAY_CONSTANT)
    define("k boltzmann", joule / kelvin, BOLTZMANN_CONSTANT)
    define("R gasconstant", joule / kelvin, MOLAR_GAS_CONSTANT)
    define("degree", ModUnit(), pi / 180)
    define("% percent", ModUnit(), 0.01)
    define("pi", ModUnit(), Float64(pi))
    units
end

# Long forms also serve as scale factors, e.g. milli/liter.
const MOD_UNIT_PREFIXES = (
    ("quetta", "Q", 1e30), ("ronna", "R", 1e27), ("yotta", "Y", 1e24),
    ("zetta", "Z", 1e21), ("exa", "E", 1e18), ("peta", "P", 1e15),
    ("tera", "T", 1e12), ("giga", "G", 1e9), ("mega", "M", 1e6),
    ("kilo", "k", 1e3), ("hecto", "h", 1e2), ("deca", "da", 1e1),
    ("deci", "d", 1e-1), ("centi", "c", 1e-2), ("milli", "m", 1e-3),
    ("micro", "u", 1e-6), ("nano", "n", 1e-9), ("pico", "p", 1e-12),
    ("femto", "f", 1e-15), ("atto", "a", 1e-18), ("zepto", "z", 1e-21),
    ("yocto", "y", 1e-24), ("ronto", "r", 1e-27), ("quecto", "q", 1e-30),
)

function compatible_units(a::ModUnit, b::ModUnit, location; enabled = true)
    b.literal && return a
    a.literal && return b
    if enabled && !(a.wildcard || b.wildcard)
        a.dimensions == b.dimensions || throw(
            ModError(
                location,
                "inconsistent physical dimensions: $(a.dimensions) and $(b.dimensions)",
            ),
        )
        abs(b.scale / a.scale - 1.0) <= 1e-5 || throw(
            ModError(location, "missing explicit unit conversion factor $(b.scale / a.scale)"),
        )
    end
    return a
end

function mod_unit(ast::Union{ModAST, Nothing}, text::AbstractString, location)
    text = strip(text)
    isempty(text) && return ModUnit()
    ast !== nothing && haskey(ast.unit_definitions, text) && return ast.unit_definitions[text]
    tokens = [
        replace(
            m.match,
            r"^((?:\d+(?:\.\d*)?|\.\d+))([+-]\d+)$" => s"\1e\2",
            r"(?<=[0-9.])[dD](?=[+-]?\d+$)" => "e",
        ) for
        m in eachmatch(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+|[+-]\d+)?|[A-Za-z_]+[0-9]*|[^\s]", text)
    ]
    position = Ref(1)
    unit = unit_product(ast, tokens, position, location)
    position[] > length(tokens) || throw(ModError(location, "unexpected token in unit expression"))
    return unit
end

function named_unit(ast, name, location)
    name == "m9" && return ModUnit(wildcard = true)
    lookup(key) = ast === nothing ? get(MOD_STANDARD_UNITS, key, nothing) :
        get(ast.unit_definitions, key, get(MOD_STANDARD_UNITS, key, nothing))
    unit = lookup(name)
    unit === nothing || return unit
    power = match(r"^([A-Za-z_]+)([0-9]+)$", name)
    power === nothing ||
        return named_unit(ast, String(power[1]), location)^unit_number(Int, power[2], location)
    for (word, symbol, scale) in MOD_UNIT_PREFIXES
        name == word && return ModUnit(; scale)
        for prefix in (word, symbol)
            startswith(name, prefix) || continue
            suffix = SubString(name, ncodeunits(prefix) + 1)
            base = lookup(suffix)
            base === nothing || return ModUnit(; scale) * base
        end
    end
    endswith(name, "s") && length(name) > 1 && return named_unit(ast, chop(name), location)
    throw(ModError(location, "unknown unit $name"))
end

function unit_number(::Type{T}, token, location) where {T <: Real}
    value = tryparse(T, token)
    value === nothing && throw(ModError(location, "expected a numeric unit factor or exponent, found $(repr(token))"))
    return value
end

function unit_product(ast, tokens, position, location)
    value = ModUnit()
    denominator = false
    leading = true
    while position[] <= length(tokens)
        token = tokens[position[]]
        token == ")" && break
        position[] += 1
        if token == "/"
            denominator = true
            leading = false
            continue
        elseif token in ("*", "-")
            continue
        elseif token == "("
            factor = unit_product(ast, tokens, position, location)
            position[] <= length(tokens) && tokens[position[]] == ")" ||
                throw(ModError(location, "unterminated unit expression"))
            position[] += 1
        else
            number = tryparse(Float64, token)
            factor = number === nothing ? named_unit(ast, String(token), location) : ModUnit(scale = number)
            if number !== nothing && position[] <= length(tokens) && tokens[position[]] == "|"
                position[] += 1
                divisor = unit_number(Float64, get(tokens, position[], ""), location)
                iszero(divisor) && throw(ModError(location, "zero denominator in unit factor"))
                factor = ModUnit(scale = number / divisor)
                position[] += 1
            end
            # nrnunits reads a numeric scale only before the named unit product.
            number !== nothing && (!leading || factor.scale == 0.0) && (factor = ModUnit())
        end
        leading = false
        if position[] <= length(tokens) && tokens[position[]] == "^"
            position[] += 1
            token = get(tokens, position[], "")
            sign = token == "-" ? -1 : 1
            token in ("-", "+") && (position[] += 1)
            factor = factor^(sign * unit_number(Int, get(tokens, position[], ""), location))
            position[] += 1
        end
        value = denominator ? value / factor : value * factor
    end
    return value
end

function mod_expression_unit(expression, variables, enabled, context)
    (; ast, signatures, dimensionless, millisecond) = context
    if expression isa NumberExpression
        expression.units === nothing && return ModUnit(literal = true)
        unit = mod_unit(ast, expression.units, expression.location)
        return ModUnit(
            unit.dimensions,
            unit.scale * expression.unit_factor,
            false,
            unit.wildcard,
        )
    elseif expression isa NameExpression
        haskey(variables, expression.name) ||
            throw(ModError(expression.location, "undeclared variable $(expression.name)"))
        return variables[expression.name]
    elseif expression isa GroupedDefine
        unit = variables[expression.name]
        return unit.literal ? ModUnit(scale = inv(expression.value)) : unit
    end
    op, arguments, loc = expression.operation, expression.arguments, expression.location
    values = [mod_expression_unit(argument, variables, enabled, context) for argument in arguments]
    if haskey(signatures, op)
        argument_units, output = signatures[op]
        length(argument_units) == length(values) ||
            throw(ModError(loc, "argument count mismatch calling $op"))
        for (expected, value) in zip(argument_units, values)
            compatible_units(expected, value, loc; enabled)
        end
        return output
    elseif op == Symbol("[]")
        compatible_units(dimensionless, values[2], loc; enabled)
        return values[1]
    elseif op in (Symbol("unary+"), Symbol("unary-"))
        return only(values)
    elseif op == :step && length(values) == 3
        compatible_units(values[1], values[2], loc; enabled)
        return values[3]
    elseif op in (Symbol("unary!"), Symbol("&&"), Symbol("||"), :step, :heaviside)
        return dimensionless
    elseif op in (:+, :-, :min, :max, :%)
        return reduce((left, right) -> compatible_units(left, right, loc; enabled), values)
    elseif op in (:<, :>, :<=, :>=, :(==), :(!=))
        compatible_units(values..., loc; enabled)
        return dimensionless
    elseif op == :*
        return values[1] * values[2]
    elseif op == :/
        return values[1] / values[2]
    elseif op == :^
        compatible_units(dimensionless, values[2], loc; enabled)
        exponent = arguments[2]
        if exponent isa NumberExpression && exponent.integer && exponent.units === nothing
            return values[1]^Int(exponent.value)
        end
        compatible_units(dimensionless, values[1], loc; enabled)
        return dimensionless
    elseif op in (:net_send, :net_event, :at_time)
        compatible_units(millisecond, first(values), loc; enabled)
        return dimensionless
    elseif op in (:nernst, :nrn_nernst, :ghk, :nrn_ghk)
        expected =
            op in (:nernst, :nrn_nernst) ? ("milli/liter", "milli/liter", "") :
            ("millivolt", "milli/liter", "milli/liter", "")
        length(expected) == length(values) ||
            throw(ModError(loc, "argument count mismatch calling $op"))
        for (units, value) in zip(expected, values)
            compatible_units(mod_unit(nothing, units, loc), value, loc; enabled)
        end
        return mod_unit(nothing, op in (:nernst, :nrn_nernst) ? "millivolt" : "millicoulomb/cm3", loc)
    elseif op in (:random_uniform, :random_normal, :random_negexp)
        compatible_units(dimensionless, first(values), loc; enabled)
        if op in (:random_uniform, :random_normal) && length(values) == 3
            return compatible_units(values[end - 1], values[end], loc; enabled)
        elseif op == :random_negexp && length(values) == 2
            return last(values)
        end
        return dimensionless
    end
    op in MOD_INTRINSICS || throw(ModError(loc, "unknown function $op"))
    foreach(value -> compatible_units(dimensionless, value, loc; enabled), values)
    return dimensionless
end

function check_unit_statements!(body, variables, local_names, context)
    (; ast, dimensionless, millisecond) = context
    shadowed = Dict{Symbol, Union{Nothing, ModUnit}}()
    local_names = copy(local_names)
    for statement in body
        statement isa LocalDeclaration || continue
        for name in statement.names
            shadowed[name] = get(variables, name, nothing)
            variables[name] = dimensionless
            push!(local_names, name)
        end
    end
    for statement in body
        enabled = get(ast.unit_checks, statement, true)
        if statement isa Assignment
            value = mod_expression_unit(statement.value, variables, enabled, context)
            name = base_name(statement.target)
            if name in local_names && !statement.derivative
                if statement.target isa OperationExpression
                    index_unit =
                        mod_expression_unit(statement.target.arguments[2], variables, enabled, context)
                    compatible_units(dimensionless, index_unit, statement.location; enabled)
                end
                variables[name] = ModUnit(value.dimensions, value.scale, false, value.wildcard)
            else
                target = mod_expression_unit(statement.target, variables, enabled, context)
                statement.derivative &&
                    (target = target / millisecond)
                compatible_units(target, value, statement.location; enabled)
            end
        elseif statement isa CallStatement
            mod_expression_unit(statement.expression, variables, enabled, context)
        elseif statement isa Conditional
            mod_expression_unit(statement.condition, variables, enabled, context)
            check_unit_statements!(statement.consequent, variables, local_names, context)
            check_unit_statements!(statement.alternative, variables, local_names, context)
        elseif statement isa WhileStatement
            mod_expression_unit(statement.condition, variables, enabled, context)
            check_unit_statements!(statement.body, variables, local_names, context)
        elseif statement isa EventInitialStatement
            check_unit_statements!(statement.body, variables, local_names, context)
        end
    end
    for (name, previous) in shadowed
        previous === nothing ? delete!(variables, name) : (variables[name] = previous)
    end
    return nothing
end

# Unit declarations.

"""Check retained MOD equations, including scale factors and callable signatures.

`load_mod` accepts `check_units=true`. No implicit numerical conversions are
inserted, and UNITSOFF/UNITSON retain their lexical source meaning.
"""
function validate_mod_units(ast::ModAST)
    location = SourceLocation(ast.filename, 1, 1)
    dimensionless = ModUnit()
    millisecond = mod_unit(nothing, "ms", location)
    environment = Dict{Symbol, ModUnit}()
    for declaration in ast.declarations
        unit = mod_unit(ast, declaration.units, declaration.location)
        if ast.role == :macro2macro && declaration.name == :delay
            isempty(declaration.units) ||
                compatible_units(millisecond, unit, declaration.location; enabled = ast.unit_contracts)
            unit = millisecond
        end
        environment[declaration.name] = unit
    end
    inputs = Dict(
        TimeInput => "ms",
        StepInput => "ms",
        TemperatureInput => "degC",
        VoltageInput => "millivolt",
        InitialVoltageInput => "millivolt",
        DiameterInput => "micron",
        AreaInput => "micron2",
        EventFlagInput => "",
        EdgeWeightInput => "",
        WindowStartInput => "ms",
        WindowStopInput => "ms",
    )
    for (name, input) in execution_bindings(ast.role, ast.kind)
        unit = mod_unit(nothing, inputs[input], location)
        if haskey(environment, name)
            compatible_units(environment[name], unit, location; enabled = ast.unit_contracts)
        else
            environment[name] = unit
        end
    end
    if ast.role == :micro
        current = ast.kind == :density ? "milliamp/cm2" : "nanoamp"
        contracts = Pair{Symbol, String}[
            name => current for name in union(ast.currents, ast.electrode_currents)
        ]
        for ion in ast.ions, name in union(ion.reads, ion.writes)
            unit =
                name == Symbol(:i, ion.name) ? current :
                name == Symbol(:e, ion.name) ? "millivolt" : "milli/liter"
            push!(contracts, name => unit)
        end
        for (name, units) in contracts
            haskey(environment, name) || throw(ModError(location, "undeclared variable $name"))
            compatible_units(
                environment[name],
                mod_unit(nothing, units, location),
                location;
                enabled = ast.unit_contracts,
            )
        end
    end
    for name in keys(ast.definitions)
        environment[name] = ModUnit(literal = true)
    end
    for name in ast.randoms
        environment[name] = dimensionless
    end
    signatures = Dict(
        block.name => (
            [mod_unit(ast, units, block.location) for units in block.argument_units],
            mod_unit(ast, block.units, block.location),
        ) for block in ast.blocks if block.kind in (:function, :procedure)
    )

    context = (; ast, signatures, dimensionless, millisecond)
    for declaration in ast.declarations
        declaration.default === nothing && continue
        enabled = get(ast.unit_checks, declaration, true)
        value = mod_expression_unit(declaration.default, environment, enabled, context)
        compatible_units(environment[declaration.name], value, declaration.location; enabled)
    end
    for block in ast.blocks
        variables = copy(environment)
        for (name, units) in zip(block.arguments, block.argument_units)
            variables[name] = mod_unit(ast, units, block.location)
        end
        block.kind == :function && (variables[block.name] = signatures[block.name][2])
        local_names = Set(block.arguments)
        union!(local_names, (decl.name for decl in ast.declarations if decl.storage == :local))
        check_unit_statements!(block.body, variables, local_names, context)
    end
    return true
end
