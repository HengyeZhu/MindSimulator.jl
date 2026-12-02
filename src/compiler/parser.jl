# Tokenization.

"""Tokenize MOD syntax while preserving source locations."""
function tokenize_mod(source::AbstractString; filename::AbstractString = "<string>")
    text = String(source)
    tokens = Token[]
    index = firstindex(text)
    line = 1
    column = 1
    block_comment = false
    while index <= lastindex(text)
        character = text[index]
        location = SourceLocation(String(filename), line, column)
        if character == '\n'
            # Newlines carry locations, not statement boundaries, in NMODL.
            line += 1
            column = 1
            index = nextind(text, index)
            continue
        elseif isspace(character)
            column += 1
            index = nextind(text, index)
            continue
        elseif character in (':', '?') && !block_comment
            while index <= lastindex(text) && text[index] != '\n'
                index = nextind(text, index)
                column += 1
            end
            continue
        end
        if isletter(character) || character == '_'
            start = index
            while index <= lastindex(text) &&
                  (isletter(text[index]) || isdigit(text[index]) || text[index] == '_')
                index = nextind(text, index)
                column += 1
            end
            word = text[start:prevind(text, index)]
            if word == "TITLE" && !block_comment
                while index <= lastindex(text) && text[index] != '\n'
                    index = nextind(text, index)
                    column += 1
                end
            elseif word == "COMMENT"
                block_comment = true
            elseif word == "ENDCOMMENT"
                block_comment = false
            elseif !block_comment
                word in ("IF", "ELSE", "WHILE", "INT") && (word = lowercase(word))
                push!(tokens, Token(:identifier, word, location))
            end
            continue
        end
        if block_comment
            index = nextind(text, index)
            column += 1
            continue
        end
        if isdigit(character) ||
           (character == '.' && index < lastindex(text) && isdigit(text[nextind(text, index)]))
            matched = match(r"^(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?", SubString(text, index))
            word = matched.match
            push!(tokens, Token(:number, word, location))
            index = nextind(text, index, length(word))
            column += length(word)
            continue
        elseif character == '"'
            start = nextind(text, index)
            index = start
            while index <= lastindex(text) && text[index] != '"'
                text[index] == '\n' && throw(ModError(location, "unterminated string"))
                index = nextind(text, index)
            end
            index > lastindex(text) && throw(ModError(location, "unterminated string"))
            word = text[start:prevind(text, index)]
            push!(tokens, Token(:string, word, location))
            index = nextind(text, index)
            column += length(word) + 2
            continue
        end
        rest = SubString(text, index)
        operator = nothing
        for candidate in ("<=", ">=", "==", "!=", "&&", "||")
            if startswith(rest, candidate)
                operator = candidate
                break
            end
        end
        if operator === nothing
            character in (
                '{',
                '}',
                '(',
                ')',
                '[',
                ']',
                ',',
                ';',
                '+',
                '-',
                '*',
                '/',
                '^',
                '=',
                '<',
                '>',
                '!',
                '\'',
                '%',
                '|',
                '$',
            ) || throw(ModError(location, "unexpected character $(repr(character))"))
            operator = string(character)
        end
        push!(tokens, Token(:operator, operator, location))
        index = nextind(text, index, length(operator))
        column += length(operator)
    end
    block_comment &&
        throw(ModError(SourceLocation(String(filename), line, column), "unterminated COMMENT"))
    push!(tokens, Token(:eof, "", SourceLocation(String(filename), line, column)))
    return tokens
end

function read_mod_tokens(filename::String, ancestors::Set{String}, sources)
    filename in ancestors && throw(ArgumentError("cyclic MOD INCLUDE: $filename"))
    source = get!(sources, filename) do
        read(filename, String)
    end
    tokens = tokenize_mod(source; filename)
    index = findfirst(token -> token.kind == :identifier && token.text == "INCLUDE", tokens)
    index === nothing && return tokens
    expanded = tokens[1:(index - 1)]
    push!(ancestors, filename)
    try
        while index <= length(tokens)
            token = tokens[index]
            if token.kind == :identifier && token.text == "INCLUDE"
                path = tokens[index + 1]
                path.kind == :string || throw(ModError(path.location, "INCLUDE requires a quoted path"))
                included = normpath(joinpath(dirname(filename), path.text))
                (haskey(sources, included) || isfile(included)) ||
                    throw(ModError(path.location, "included file does not exist: $(path.text)"))
                included_tokens = read_mod_tokens(included, ancestors, sources)
                append!(expanded, view(included_tokens, 1:(length(included_tokens) - 1)))
                index += 2
            else
                push!(expanded, token)
                index += 1
            end
        end
    finally
        delete!(ancestors, filename)
    end
    return expanded
end

# MOD and MIND grammar.

mutable struct ModParser
    tokens::Vector{Token}
    position::Int
    ast::ModAST
    units_on::Bool
end

function parse_mod(
    source::AbstractString;
    filename::AbstractString = "<string>",
    sources = Dict(String(filename) => String(source)),
)
    ast = ModAST(String(source), String(filename), sources)
    tokens = read_mod_tokens(String(filename), Set{String}(), sources)
    parser = ModParser(tokens, 1, ast, true)
    separators!(parser)
    while current(parser).kind != :eof
        token = take!(parser)
        kind = Symbol(token.text)
        if kind == :NEURON
            ast.unit_contracts = parser.units_on
            neuron_block!(parser)
        elseif kind == :MIND
            mind_block!(parser)
        elseif kind in (:PARAMETER, :ASSIGNED, :STATE, :CONSTANT)
            declarations!(parser, Symbol(lowercase(token.text)))
        elseif kind == :LOCAL
            parser.position -= 1
            declaration = statement!(parser)
            for (name, extent) in zip(declaration.names, declaration.extents)
                push!(
                    ast.declarations,
                    Declaration(name, extent, :local, nothing, "", nothing, declaration.location),
                )
            end
        elseif kind == :UNITS
            unit_block!(parser)
        elseif kind == :DEFINE
            name = identifier!(parser)
            ast.definitions[name] = constant_value(expression!(parser), ast.definitions)
        elseif kind in (:INITIAL, :BREAKPOINT, :DERIVATIVE, :PROCEDURE, :FUNCTION, :NET_RECEIVE)
            name =
                kind in (:INITIAL, :BREAKPOINT, :NET_RECEIVE) ? Symbol(lowercase(token.text)) :
                identifier!(parser)
            arguments = Symbol[]
            argument_units = String[]
            if kind in (:FUNCTION, :PROCEDURE, :NET_RECEIVE)
                expect!(parser, "(")
                if !accept!(parser, ")")
                    while true
                        location = current(parser).location
                        argument = identifier!(parser)
                        argument in arguments && throw(ModError(location, "duplicate argument $argument"))
                        push!(arguments, argument)
                        push!(argument_units, at(parser, "(") ? parentheses_text!(parser) : "")
                        accept!(parser, ",") || break
                    end
                    expect!(parser, ")")
                end
            end
            units = kind in (:FUNCTION, :PROCEDURE) && at(parser, "(") ? parentheses_text!(parser) : ""
            separators!(parser)
            push!(
                ast.blocks,
                ModBlock(
                    Symbol(lowercase(token.text)),
                    name,
                    arguments,
                    argument_units,
                    units,
                    statement_body!(parser),
                    token.location,
                ),
            )
        elseif kind in (:UNITSOFF, :UNITSON)
            parser.units_on = kind == :UNITSON
        elseif kind == :INDEPENDENT
            expect!(parser, "{")
            expect!(parser, "t")
            # INDEPENDENT describes the time coordinate. run sets the simulation grid.
            for keyword in ("FROM", "TO")
                expect!(parser, keyword)
                accept!(parser, "-")
                number = take!(parser)
                number.kind == :number || throw(ModError(number.location, "expected a numeric time bound"))
            end
            expect!(parser, "WITH")
            count = take!(parser)
            count.kind == :number && all(isdigit, count.text) ||
                throw(ModError(count.location, "expected an integer after WITH"))
            if at(parser, "(")
                units = mod_unit(ast, parentheses_text!(parser), token.location)
                compatible_units(mod_unit(nothing, "ms", token.location), units, token.location)
            end
            expect!(parser, "}")
        else
            throw(ModError(token.location, "unexpected top-level token $(token.text)"))
        end
        separators!(parser)
    end
    return ast
end

current(parser::ModParser) = parser.tokens[parser.position]
at(parser::ModParser, text::AbstractString) = current(parser).text == text

function take!(parser::ModParser)
    token = current(parser)
    parser.position += token.kind != :eof
    return token
end

function accept!(parser::ModParser, text::AbstractString)
    at(parser, text) || return false
    take!(parser)
    return true
end

function expect!(parser::ModParser, text::AbstractString)
    at(parser, text) || throw(
        ModError(
            current(parser).location,
            "expected $(repr(text)), found $(repr(current(parser).text))",
        ),
    )
    return take!(parser)
end

function identifier!(parser::ModParser)
    token = take!(parser)
    token.kind == :identifier || throw(ModError(token.location, "expected identifier"))
    return Symbol(token.text)
end

function separators!(parser::ModParser)
    while at(parser, ";")
        take!(parser)
    end
    return nothing
end

const MOD_PRECEDENCE = Dict(
    "||" => 1,
    "&&" => 2,
    "==" => 3,
    "!=" => 3,
    "<" => 4,
    ">" => 4,
    "<=" => 4,
    ">=" => 4,
    "+" => 5,
    "-" => 5,
    "*" => 6,
    "/" => 6,
    "%" => 6,
    "^" => 8,
)

function expression!(
    parser::ModParser,
    minimum::Int = 0;
    stop::Tuple = (),
    literal_units::Bool = true,
)
    token = take!(parser)
    if token.kind == :number
        value = parse(Float64, replace(token.text, 'D' => 'e', 'd' => 'e'))
        # NMODL allows dimensional literals such as 5(ms) and 0.062(/mV).
        # Units annotate the literal; they do not multiply it by a variable.
        units = literal_units && at(parser, "(") ? parentheses_text!(parser) : nothing
        left = NumberExpression(value, units, 1.0, all(isdigit, token.text), token.location)
    elseif token.kind == :identifier
        left = NameExpression(Symbol(token.text), token.location)
        if accept!(parser, "(")
            arguments = ModExpression[]
            separators!(parser)
            if !at(parser, ")")
                while true
                    push!(arguments, expression!(parser))
                    separators!(parser)
                    accept!(parser, ",") || break
                    separators!(parser)
                end
            end
            expect!(parser, ")")
            left = OperationExpression(Symbol(token.text), arguments, token.location)
        end
        if accept!(parser, "[")
            index = expression!(parser)
            expect!(parser, "]")
            left = OperationExpression(Symbol("[]"), ModExpression[left, index], token.location)
        end
    elseif token.text == "("
        separators!(parser)
        left = expression!(parser)
        separators!(parser)
        expect!(parser, ")")
        # A parenthesized bare constant denotes an explicit conversion factor
        # to modlunit. Its numerical value is unchanged by unit analysis.
        if left isa NumberExpression && left.units === nothing
            left = NumberExpression(left.value, "", inv(left.value), token.location)
        elseif left isa NameExpression && haskey(parser.ast.definitions, left.name)
            left = GroupedDefine(left.name, parser.ast.definitions[left.name], token.location)
        end
    elseif token.text in ("+", "-", "!")
        left = OperationExpression(
            Symbol("unary", token.text),
            ModExpression[expression!(parser, 7; stop, literal_units)],
            token.location,
        )
    else
        throw(ModError(token.location, "expected expression, found $(repr(token.text))"))
    end
    while true
        operator = current(parser).text
        operator in stop && break
        precedence = get(MOD_PRECEDENCE, operator, -1)
        precedence < minimum && break
        take!(parser)
        separators!(parser)
        right = expression!(parser, precedence + (operator == "^" ? 0 : 1); stop, literal_units)
        left = OperationExpression(Symbol(operator), ModExpression[left, right], token.location)
    end
    return left
end

function constant_value(expression::ModExpression, definitions::Dict{Symbol, Float64})::Float64
    expression isa Union{NumberExpression, GroupedDefine} && return expression.value
    if expression isa NameExpression
        haskey(definitions, expression.name) || throw(
            ModError(expression.location, "$(expression.name) is not a compile-time constant"),
        )
        return definitions[expression.name]
    end
    values = [constant_value(argument, definitions) for argument in expression.arguments]
    operation = expression.operation
    operation == Symbol("unary-") && return -only(values)
    operation == Symbol("unary+") && return only(values)
    function_ =
        operation == :+ ? (+) :
        operation == :- ? (-) :
        operation == :* ? (*) :
        operation == :/ ? (/) :
        operation == :^ ? (^) :
        operation == :exp ? exp :
        operation == :log ? log :
        operation == :sqrt ? sqrt : operation in (:abs, :fabs) ? abs : nothing
    function_ !== nothing ||
        throw(ModError(expression.location, "invalid constant operation $operation"))
    return Float64(function_(values...))
end

function parentheses_text!(parser::ModParser)
    previous = expect!(parser, "(")
    text = IOBuffer()
    depth = 1
    while depth > 0
        token = take!(parser)
        token.kind == :eof && throw(ModError(token.location, "unterminated parentheses"))
        token.text == "(" && (depth += 1)
        token.text == ")" && (depth -= 1)
        if depth > 0
            adjacent = token.location.file == previous.location.file &&
                token.location.line == previous.location.line &&
                token.location.column == previous.location.column + length(previous.text)
            adjacent || print(text, ' ')
            print(text, token.text)
        end
        previous = token
    end
    return String(strip(String(Base.take!(text))))
end

function declarations!(parser::ModParser, storage::Symbol)
    expect!(parser, "{")
    separators!(parser)
    while !accept!(parser, "}")
        location = current(parser).location
        name = identifier!(parser)
        extent = array_extent!(parser)
        default =
            accept!(parser, "=") ? expression!(parser; stop = ("<",), literal_units = false) :
            nothing
        units = at(parser, "(") ? parentheses_text!(parser) : ""
        bounds = nothing
        if accept!(parser, "<")
            lower = constant_value(expression!(parser; stop = (">",)), parser.ast.definitions)
            expect!(parser, ",")
            upper = constant_value(expression!(parser; stop = (">",)), parser.ast.definitions)
            expect!(parser, ">")
            bounds = (lower, upper)
        elseif accept!(parser, "FROM")
            lower = constant_value(expression!(parser), parser.ast.definitions)
            expect!(parser, "TO")
            upper = constant_value(expression!(parser), parser.ast.definitions)
            bounds = (lower, upper)
        end
        declaration = Declaration(name, extent, storage, default, units, bounds, location)
        push!(parser.ast.declarations, declaration)
        parser.ast.unit_checks[declaration] = parser.units_on
        accept!(parser, ",")
        separators!(parser)
    end
end

const NEURON_KEYWORDS = Set((
    "SUFFIX",
    "POINT_PROCESS",
    "ARTIFICIAL_CELL",
    "RANGE",
    "GLOBAL",
    "USEION",
    "NONSPECIFIC_CURRENT",
    "ELECTRODE_CURRENT",
    "THREADSAFE",
    "RANDOM",
    "POINTER",
))

const ION_KEYWORDS = union(NEURON_KEYWORDS, ("READ", "WRITE", "VALENCE"))

function neuron_names!(parser::ModParser, names)
    while true
        token = current(parser)
        token.text in ION_KEYWORDS && throw(ModError(token.location, "expected a variable name"))
        push!(names, identifier!(parser))
        accept!(parser, ",") || return
    end
end

function neuron_block!(parser::ModParser)
    expect!(parser, "{")
    separators!(parser)
    while !accept!(parser, "}")
        token = take!(parser)
        keyword = token.text
        if keyword in ("SUFFIX", "POINT_PROCESS", "ARTIFICIAL_CELL")
            name = identifier!(parser)
            if keyword != "SUFFIX" || name != :nothing
                parser.ast.name = name
                parser.ast.implicit_name = false
            end
            parser.ast.kind =
                keyword == "SUFFIX" ? :density : keyword == "POINT_PROCESS" ? :point : :artificial
        elseif keyword in ("RANGE", "GLOBAL", "NONSPECIFIC_CURRENT", "ELECTRODE_CURRENT", "RANDOM")
            field =
                keyword == "RANGE" ? :ranges :
                keyword == "GLOBAL" ? :globals :
                keyword == "NONSPECIFIC_CURRENT" ? :currents :
                keyword == "ELECTRODE_CURRENT" ? :electrode_currents : :randoms
            neuron_names!(parser, getfield(parser.ast, field))
        elseif keyword == "THREADSAFE"
            parser.ast.threadsafe = true
        elseif keyword == "USEION"
            name = identifier!(parser)
            reads = Symbol[]
            writes = Symbol[]
            valence = nothing
            while current(parser).text in ("READ", "WRITE", "VALENCE")
                access = take!(parser).text
                if access == "VALENCE"
                    valence = constant_value(expression!(parser), parser.ast.definitions)
                else
                    neuron_names!(parser, access == "READ" ? reads : writes)
                end
            end
            push!(parser.ast.ions, IonDeclaration(name, reads, writes, valence, token.location))
        elseif keyword == "POINTER"
            neuron_names!(parser, parser.ast.pointers)
        else
            throw(ModError(token.location, "unknown NEURON declaration $keyword"))
        end
        separators!(parser)
    end
end

const MIND_KEYWORDS = ("ROLE", "EXPOSURE", "READ_SOURCE", "READ_TARGET", "WRITE_SOURCE", "WRITE_TARGET")

function mind_block!(parser::ModParser)
    expect!(parser, "{")
    separators!(parser)
    while !accept!(parser, "}")
        token = take!(parser)
        if token.text == "ROLE"
            parser.ast.role == :micro || throw(ModError(token.location, "duplicate MIND ROLE declaration"))
            role = lowercase(String(identifier!(parser)))
            role in ("region", "macro2macro", "macro2micro", "micro2macro") ||
                throw(ModError(token.location, "unknown MIND role $role"))
            parser.ast.role = Symbol(role)
        elseif token.text == "EXPOSURE"
            while current(parser).kind == :identifier && current(parser).text ∉ MIND_KEYWORDS
                push!(parser.ast.exposures, identifier!(parser))
                accept!(parser, ",")
            end
        elseif token.text in ("READ_SOURCE", "READ_TARGET", "WRITE_SOURCE", "WRITE_TARGET")
            previous = length(parser.ast.bindings)
            while current(parser).kind == :identifier && current(parser).text ∉ MIND_KEYWORDS
                exposure = identifier!(parser)
                variable = accept!(parser, "AS") ? identifier!(parser) : exposure
                push!(
                    parser.ast.bindings,
                    ExposureBinding(
                        Symbol(lowercase(token.text)),
                        exposure,
                        variable,
                        token.location,
                    ),
                )
                accept!(parser, ",")
            end
            length(parser.ast.bindings) > previous ||
                throw(ModError(token.location, "$(token.text) requires an exposure name"))
        else
            throw(ModError(token.location, "unknown MIND declaration $(token.text)"))
        end
        separators!(parser)
    end
end

function statement_body!(parser::ModParser)
    expect!(parser, "{")
    body = ModStatement[]
    separators!(parser)
    while !accept!(parser, "}")
        current(parser).kind == :eof &&
            throw(ModError(current(parser).location, "unterminated block"))
        enabled = parser.units_on
        statement = statement!(parser)
        if statement !== nothing
            push!(body, statement)
            parser.ast.unit_checks[statement] = enabled
        end
        separators!(parser)
    end
    return body
end

function statement!(parser::ModParser)
    token = current(parser)
    if accept!(parser, "LOCAL")
        names = Symbol[identifier!(parser)]
        extents = Int[array_extent!(parser)]
        while accept!(parser, ",")
            push!(names, identifier!(parser))
            push!(extents, array_extent!(parser))
        end
        return LocalDeclaration(names, extents, token.location)
    elseif accept!(parser, "if")
        expect!(parser, "(")
        condition = expression!(parser)
        expect!(parser, ")")
        separators!(parser)
        consequent = statement_body!(parser)
        separators!(parser)
        alternative = ModStatement[]
        if accept!(parser, "else")
            separators!(parser)
            if at(parser, "if")
                enabled = parser.units_on
                statement = statement!(parser)
                parser.ast.unit_checks[statement] = enabled
                push!(alternative, statement)
            else
                alternative = statement_body!(parser)
            end
        end
        return Conditional(condition, consequent, alternative, token.location)
    elseif accept!(parser, "while")
        expect!(parser, "(")
        condition = expression!(parser)
        expect!(parser, ")")
        separators!(parser)
        return WhileStatement(condition, statement_body!(parser), token.location)
    elseif accept!(parser, "SOLVE")
        block = identifier!(parser)
        method = accept!(parser, "METHOD") ? identifier!(parser) : :none
        return SolveStatement(block, method, token.location)
    elseif accept!(parser, "INITIAL")
        return EventInitialStatement(statement_body!(parser), token.location)
    elseif accept!(parser, "UNITSOFF") || accept!(parser, "UNITSON")
        parser.units_on = token.text == "UNITSON"
        return nothing
    end
    left = expression!(parser)
    derivative = accept!(parser, "'")
    if derivative && accept!(parser, "[")
        index = expression!(parser)
        expect!(parser, "]")
        left = OperationExpression(Symbol("[]"), ModExpression[left, index], token.location)
    end
    if accept!(parser, "=")
        right = expression!(parser)
        return Assignment(left, right, derivative, token.location)
    end
    derivative && throw(ModError(token.location, "derivative requires an assignment"))
    left isa OperationExpression && left.operation ∉ MOD_OPERATORS ||
        throw(ModError(token.location, "expected assignment or function call"))
    return CallStatement(left, token.location)
end

function unit_block!(parser::ModParser)
    expect!(parser, "{")
    separators!(parser)
    while !accept!(parser, "}")
        if at(parser, "(")
            location = current(parser).location
            name = parentheses_text!(parser)
            expect!(parser, "=")
            definition = parentheses_text!(parser)
            haskey(parser.ast.unit_definitions, name) &&
                throw(ModError(location, "unit $name is already defined"))
            unit = mod_unit(parser.ast, definition, location)
            standard = get(MOD_STANDARD_UNITS, name, nothing)
            if standard !== nothing
                !unit.wildcard && unit.dimensions == standard.dimensions &&
                    isapprox(unit.scale, standard.scale; rtol = 8eps(Float64), atol = 0) ||
                    throw(ModError(location, "conflicting definition of standard unit $name"))
                unit = standard
            end
            parser.ast.unit_definitions[name] = unit
        else
            token = current(parser)
            name = identifier!(parser)
            expect!(parser, "=")
            if at(parser, "(")
                source_units = parentheses_text!(parser)
                conversion = accept!(parser, "-")
                conversion && expect!(parser, ">")
                units = parentheses_text!(parser)
                source = mod_unit(parser.ast, source_units, token.location)
                target = mod_unit(parser.ast, units, token.location)
                source.dimensions == target.dimensions ||
                    throw(ModError(token.location, "unit conversion requires matching physical dimensions"))
                factor = source.scale / target.scale
                # The explicit multiplier carries the reciprocal unit scale.
                conversion && (units = string(inv(factor)))
                value = NumberExpression(factor, token.location)
            else
                value = expression!(parser; literal_units = false)
                units = at(parser, "(") ? parentheses_text!(parser) : ""
            end
            declaration = Declaration(name, 0, :constant, value, units, nothing, token.location)
            push!(parser.ast.declarations, declaration)
            parser.ast.unit_checks[declaration] = parser.units_on
        end
        separators!(parser)
    end
end

function array_extent!(parser::ModParser)
    accept!(parser, "[") || return 0
    expression = expression!(parser)
    expect!(parser, "]")
    value = constant_value(expression, parser.ast.definitions)
    isinteger(value) && 0 < value <= typemax(Int) ||
        throw(ModError(expression.location, "array extent must be a positive integer constant"))
    return Int(value)
end
