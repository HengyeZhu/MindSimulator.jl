# Symbol resolution.

function execution_bindings(role::Symbol, kind::Symbol)
    common = (:t => TimeInput, :dt => StepInput, :celsius => TemperatureInput, :flag => EventFlagInput)
    role == :micro &&
        kind != :artificial &&
        return (
            common...,
            :v => VoltageInput,
            :diam => DiameterInput,
            :area => AreaInput,
            :v_init => InitialVoltageInput,
        )
    role == :macro2macro && return (common..., :weight => EdgeWeightInput)
    role == :macro2micro &&
        return (common..., :start_time => WindowStartInput, :stop_time => WindowStopInput)
    return common
end

construction_bindings(role::Symbol) =
    role == :macro2macro ?
    (
        :weight => ConnectionWeight,
        :delay => ConnectionDelay,
        :source_roi => SourceROI,
        :target_roi => TargetROI,
    ) : ()

const MOD_INTRINSICS = Set((
    :exp,
    :expm1,
    :log,
    :log1p,
    :log10,
    :sqrt,
    :sin,
    :cos,
    :tan,
    :sinh,
    :cosh,
    :tanh,
    :asin,
    :acos,
    :atan,
    :atan2,
    :abs,
    :fabs,
    :floor,
    :ceil,
    :min,
    :max,
    :pow,
    :fmod,
    :int,
    :erf,
    :erfc,
    :step,
    :heaviside,
    :random_uniform,
    :random_normal,
    :random_negexp,
    :random_setseq,
    :random_setids,
    :net_send,
    :net_event,
    :at_time,
    :nernst,
    :ghk,
    :nrn_ghk,
    :nrn_nernst,
))

const MOD_OPERATORS = Set(
    Symbol.((
        "+",
        "-",
        "*",
        "/",
        "^",
        "%",
        "<",
        ">",
        "<=",
        ">=",
        "==",
        "!=",
        "&&",
        "||",
        "unary+",
        "unary-",
        "unary!",
        "[]",
    )),
)

function analyze_mod(ast::ModAST)
    if ast.role in (:micro, :region)
        isempty(ast.bindings) ||
            throw(ModError(first(ast.bindings).location, "$(ast.role) does not define endpoint bindings"))
    elseif ast.role in (:micro2macro, :macro2micro)
        direction = ast.role == :micro2macro ? :write_target : :read_source
        for binding in ast.bindings
            binding.direction == direction ||
                throw(ModError(binding.location, "$(ast.role) requires $direction bindings"))
        end
    end
    ast.role == :region || isempty(ast.exposures) ||
        throw(ModError(SourceLocation(ast.filename, 1, 1), "EXPOSURE requires MIND ROLE REGION"))
    fields, fieldmap, definitions = declared_fields(ast)
    randoms = Set(ast.randoms)
    length(randoms) == length(ast.randoms) ||
        throw(ModError(SourceLocation(ast.filename, 1, 1), "duplicate RANDOM declaration"))
    inputs = Set(first.(execution_bindings(ast.role, ast.kind)))
    for name in randoms
        if haskey(fieldmap, name) || haskey(definitions, name) || name in inputs
            throw(ModError(
                SourceLocation(ast.filename, 1, 1),
                "RANDOM $name conflicts with a numeric declaration or simulator input",
            ))
        end
    end
    symbols = union(
        Set(keys(fieldmap)),
        inputs,
        Set(keys(definitions)),
        randoms,
    )
    source_blocks = Dict{Symbol, ModBlock}()
    for block in ast.blocks
        haskey(source_blocks, block.name) && throw(ModError(block.location, "duplicate block $(block.name)"))
        source_blocks[block.name] = block
    end
    functions = Set(block.name for block in ast.blocks if block.kind in (:function, :procedure))
    states = Set(field.name for field in fields if field.category == :state)
    types = IdDict{ModExpression, ValueType}()
    blocks = Dict{Symbol, IRBlock}()
    local_bindings = Dict{Symbol, Vector{LocalBinding}}()
    block_calls = Dict{Symbol, Set{Symbol}}()
    for source_block in ast.blocks
        block, bindings = resolve_block_locals(source_block)
        local_bindings[block.name] = bindings
        temporary = union(Set(block.arguments), (binding.name for binding in bindings))
        block.kind == :function && push!(temporary, block.name)
        locals = union(symbols, temporary)
        reads, writes, calls = Set{Symbol}(), Set{Symbol}(), Set{Symbol}()
        arrays = Dict(field.name => (field.name, field.extent)
            for field in fields if field.extent > 0 && field.name ∉ temporary)
        for binding in bindings
            binding.extent > 0 && (arrays[binding.name] = (binding.source_name, binding.extent))
        end
        scope = (; types, symbols = locals, functions, arrays, randoms = setdiff(randoms, temporary),
            blocks = source_blocks, kind = block.kind, states, definitions, temporary)
        inspect_statements!(block.body, scope, reads, writes, calls)
        # Remove lexical names before adding intrinsic time and temperature inputs.
        setdiff!(reads, temporary)
        setdiff!(writes, temporary)
        if :at_time in calls && :at_time ∉ functions
            union!(reads, (:t, :dt))
        end
        any(name -> name in calls && name ∉ functions, (:nernst, :ghk, :nrn_nernst, :nrn_ghk)) &&
            push!(reads, :celsius)
        block.kind == :derivative && push!(reads, :dt)
        # Callees retain global accesses shadowed in the caller.
        random = any(
            name -> name in calls && name ∉ functions,
            (
                :random_uniform,
                :random_normal,
                :random_negexp,
                :random_setseq,
                :random_setids,
            ),
        )
        effects = BlockEffects(
            reads,
            writes,
            random,
            :net_send in calls && :net_send ∉ functions,
            :net_event in calls && :net_event ∉ functions,
        )
        blocks[block.name] = IRBlock(
            block.kind,
            block.name,
            block.arguments,
            block.argument_units,
            block.units,
            block.body,
            effects,
            block.location,
        )
        block_calls[block.name] = calls
    end
    resolve_effects!(blocks, block_calls)
    writes = Set{Symbol}()
    for block in values(blocks)
        union!(writes, block.effects.writes)
    end
    for (index, field) in enumerate(fields)
        if field.scope == :global && ast.threadsafe && field.name in writes
            # Writable THREADSAFE globals start at zero and are shared by instances on one simulation thread.
            fields[index] = IRField(
                field.name,
                field.offset,
                field.extent,
                field.category,
                :global,
                field.units,
                0.0,
                field.bounds,
                field.location,
            )
        end
    end
    for name in union(ast.ranges, ast.globals)
        name in symbols ||
            throw(ModError(SourceLocation(ast.filename, 1, 1), "undeclared public variable $name"))
    end
    for name in union(ast.currents, ast.electrode_currents, ast.exposures, ast.pointers)
        haskey(fieldmap, name) ||
            throw(ModError(SourceLocation(ast.filename, 1, 1), "no declared storage field for $name"))
    end
    for binding in ast.bindings
        haskey(fieldmap, binding.variable) ||
            throw(ModError(binding.location, "no declared storage field for bound variable $(binding.variable)"))
    end
    for ion in ast.ions
        for name in union(ion.reads, ion.writes)
            haskey(fieldmap, name) || throw(ModError(ion.location, "no declared storage field for ion variable $name"))
        end
    end
    ir = MechanismIR(
        ast.name,
        ast.kind,
        ast.role,
        ast.threadsafe,
        collect(execution_bindings(ast.role, ast.kind)),
        Pair{Int, ConstructionInput}[
            fields[fieldmap[name]].offset => input for
            (name, input) in construction_bindings(ast.role) if haskey(fieldmap, name)
        ],
        fields,
        fieldmap,
        blocks,
        recursive_call_graph(block_calls, functions),
        local_bindings,
        types,
        ast.currents,
        ast.electrode_currents,
        ast.ions,
        ast.randoms,
        ast.exposures,
        ast.bindings,
        definitions,
        source_digest(ast),
        ast.source,
        ast.filename,
        ast.sources,
    )
    # Procedure-only reads of v in NET_RECEIVE use the mechanism's saved voltage.
    if has_private_receive_voltage(ir) && !haskey(fieldmap, :v)
        push!(
            fields,
            IRField(
                :v,
                fieldcount(ir) + 1,
                0,
                :assigned,
                :instance,
                "mV",
                0.0,
                nothing,
                blocks[:net_receive].location,
            ),
        )
        fieldmap[:v] = length(fields)
    end
    check_event_blocks(ir)
    return ir
end

function check_event_blocks(ir::MechanismIR)
    if ir.role !== :micro
        ir.role === :macro2micro && return nothing
        for block in values(ir.blocks)
            if block.kind === :net_receive && ir.role !== :micro2macro
                throw(ModError(block.location, "$(ir.name): MIND $(uppercase(String(ir.role))) does not receive events"))
            end
            if block.kind in (:initial, :breakpoint, :net_receive) && publishes_events(block.effects)
                throw(ModError(block.location, "$(ir.name): MIND $(uppercase(String(ir.role))) cannot call net_send or net_event"))
            end
        end
        return nothing
    end
    for block in values(ir.blocks)
        if block.kind === :net_receive
            ir.kind === :density && throw(ModError(block.location, "NET_RECEIVE requires a POINT_PROCESS or ARTIFICIAL_CELL"))
        elseif block.effects.emits_spikes
            throw(ModError(block.location,
                "$(ir.name): $(uppercase(String(block.kind))) block $(block.name) reaches net_event. Call net_event inside NET_RECEIVE."))
        end
        if block.effects.schedules_events
            haskey(ir.blocks, :net_receive) ||
                throw(ModError(block.location, "$(ir.name): net_send requires a NET_RECEIVE block"))
            block.kind in (:initial, :net_receive) ||
                throw(ModError(block.location, "$(ir.name): net_send is only valid in INITIAL or NET_RECEIVE"))
        end
    end
    return nothing
end

function declared_fields(ast::ModAST)
    fields = IRField[]
    fieldmap = Dict{Symbol, Int}()
    offset = 1
    definitions = copy(ast.definitions)
    declarations = copy(ast.declarations)
    language_inputs =
        (first.(execution_bindings(ast.role, ast.kind))..., first.(construction_bindings(ast.role))...)
    names = Set(declaration.name for declaration in declarations)
    event_initializer = findfirst(
        block ->
            block.kind == :net_receive &&
            !isempty(hoisted_statements(block.body, EventInitialStatement)),
        ast.blocks,
    )
    if event_initializer !== nothing
        # NET_RECEIVE INITIAL reuses the mechanism's private voltage copy from
        # INITIAL, including across multiple incoming connections.
        for (name, input) in execution_bindings(ast.role, ast.kind)
            input == VoltageInput && name ∉ names || continue
            push!(
                declarations,
                Declaration(
                    name,
                    0,
                    :assigned,
                    nothing,
                    "",
                    nothing,
                    ast.blocks[event_initializer].location,
                ),
            )
        end
    end
    # Context values are read from the execution environment; all other names
    # need an explicit declaration, including ion variables and MIND bindings.
    for declaration in declarations
        haskey(fieldmap, declaration.name) &&
            throw(ModError(declaration.location, "duplicate declaration of $(declaration.name)"))
        value =
            declaration.default === nothing ? 0.0 : constant_value(declaration.default, definitions)
        isfinite(value) || throw(ModError(declaration.location, "non-finite default value"))
        declaration.storage == :constant && (definitions[declaration.name] = value)
        name = declaration.name
        language_input = name in language_inputs
        if language_input
            declaration.storage in (:parameter, :assigned) || throw(
                ModError(
                    declaration.location,
                    "language input $name cannot be declared as $(declaration.storage)",
                ),
            )
        end
        is_ion = any(ion -> name in ion.reads || name in ion.writes, ast.ions)
        is_bound = name in ast.exposures || any(binding -> binding.variable == name, ast.bindings)
        instance_context =
            language_input ||
            is_ion ||
            is_bound ||
            name in ast.currents ||
            name in ast.electrode_currents
        instance_context && declaration.extent > 0 &&
            throw(ModError(declaration.location, "simulator binding $name requires a scalar field"))
        if name in ast.pointers
            declaration.storage == :assigned &&
            !instance_context &&
            name ∉ ast.ranges &&
            name ∉ ast.globals || throw(
                ModError(
                    declaration.location,
                    "POINTER $name requires an unbound ASSIGNED declaration",
                ),
            )
        end
        name in ast.globals &&
            declaration.storage == :state &&
            throw(ModError(declaration.location, "STATE $name must have instance storage"))
        name in ast.globals &&
            (name in ast.ranges || instance_context) &&
            throw(ModError(declaration.location, "GLOBAL $name conflicts with instance storage"))
        # Top-level LOCAL storage is shared within the simulation thread.
        scope =
            name in ast.pointers ? :pointer :
            declaration.storage == :local ||
            name in ast.globals ||
            (declaration.storage == :parameter && name ∉ ast.ranges && !instance_context) ?
            :global : :instance
        push!(
            fields,
            IRField(
                declaration.name,
                offset,
                declaration.extent,
                declaration.storage,
                scope,
                declaration.units,
                value,
                declaration.bounds,
                declaration.location,
            ),
        )
        fieldmap[declaration.name] = length(fields)
        offset += max(1, declaration.extent)
    end
    return fields, fieldmap, definitions
end

function base_name(expression::ModExpression)
    expression isa NameExpression && return expression.name
    expression isa OperationExpression &&
        expression.operation == Symbol("[]") &&
        return base_name(first(expression.arguments))
    throw(ModError(expression.location, "assignment target must be a variable"))
end

function contains_solve(body::Vector{ModStatement})
    for statement in body
        statement isa SolveStatement && return true
        if statement isa Conditional
            (contains_solve(statement.consequent) || contains_solve(statement.alternative)) &&
                return true
        elseif statement isa WhileStatement
            contains_solve(statement.body) && return true
        end
    end
    return false
end

"""NMODL subscripts cast operands before integer arithmetic."""
function mod_index(operand, expression::ModExpression)
    if expression isa OperationExpression
        operation = expression.operation
        if operation in (:+, :-, :*, :/, Symbol("unary+"), Symbol("unary-"))
            operator =
                operation == :/ ? :div :
                operation == Symbol("unary+") ? :+ : operation == Symbol("unary-") ? :- : operation
            values = [mod_index(operand, argument) for argument in expression.arguments]
            any(isnothing, values) && return nothing
            if all(value -> value isa Int, values)
                try
                    return getfield(Base, operator)(values...)
                catch err
                    err isa DivideError || rethrow()
                    throw(ModError(expression.location, "invalid integer division in array index"))
                end
            end
            return Expr(:call, operator, values...)
        end
    end
    value = operand(expression)
    value === nothing && return nothing
    if value isa Float64
        typemin(Int) <= value <= typemax(Int) ||
            throw(ModError(expression.location, "array index cannot be represented as an integer"))
        return trunc(Int, value)
    end
    return :(Int(trunc($value)))
end

function mod_array_index(operand, subscript, name, extent)
    index = mod_index(operand, subscript)
    if index isa Int
        0 <= index < extent || throw(ModError(subscript.location, "$name index $index outside 0:$(extent - 1)"))
        return index
    end
    return index === nothing ? nothing : :(checked_mod_index($index, $extent))
end

function equation_states(body::Vector{ModStatement}, states = Symbol[])
    for statement in body
        if statement isa Assignment && statement.derivative
            name = base_name(statement.target)
            name in states || push!(states, name)
        elseif statement isa Conditional
            equation_states(statement.consequent, states)
            equation_states(statement.alternative, states)
        elseif statement isa WhileStatement
            equation_states(statement.body, states)
        end
    end
    return states
end

function resolve_block_locals(block::ModBlock)
    bindings = LocalBinding[]
    scope_count = Ref(0)
    names = Dict(arg => arg for arg in block.arguments)
    block.kind == :function && (names[block.name] = block.name)
    body = resolve_local_statements(block.body, names, bindings, scope_count)
    return ModBlock(
        block.kind,
        block.name,
        block.arguments,
        block.argument_units,
        block.units,
        body,
        block.location,
    ),
    bindings
end

function resolve_local_expression(value::ModExpression, names)
    if value isa NameExpression
        return NameExpression(get(names, value.name, value.name), value.location)
    elseif value isa GroupedDefine
        haskey(names, value.name) && return NameExpression(names[value.name], value.location)
        return NumberExpression(value.value, "", inv(value.value), value.location)
    elseif value isa OperationExpression
        return OperationExpression(
            value.operation,
            ModExpression[resolve_local_expression(argument, names) for argument in value.arguments],
            value.location,
        )
    end
    return value
end

function resolve_local_statements(body, outer, bindings, scope_count)
    scope_count[] += 1
    scope = scope_count[]
    names = copy(outer)
    # LOCAL belongs to its complete lexical block, including uses before
    # the declaration. Distinct scopes never share a generated binding.
    for statement in body
        statement isa LocalDeclaration || continue
        for (name, extent) in zip(statement.names, statement.extents)
            resolved = Symbol(name, "#local", scope)
            get(names, name, nothing) == resolved &&
                throw(ModError(statement.location, "duplicate LOCAL $name in this scope"))
            names[name] = resolved
            push!(bindings, LocalBinding(resolved, name, scope, extent, statement.location))
        end
    end
    result = ModStatement[]
    for statement in body
        location = statement.location
        if statement isa Assignment
            push!(
                result,
                Assignment(
                    resolve_local_expression(statement.target, names),
                    resolve_local_expression(statement.value, names),
                    statement.derivative,
                    location,
                ),
            )
        elseif statement isa CallStatement
            push!(result, CallStatement(resolve_local_expression(statement.expression, names), location))
        elseif statement isa Conditional
            push!(
                result,
                Conditional(
                    resolve_local_expression(statement.condition, names),
                    resolve_local_statements(statement.consequent, names, bindings, scope_count),
                    resolve_local_statements(statement.alternative, names, bindings, scope_count),
                    location,
                ),
            )
        elseif statement isa WhileStatement
            push!(
                result,
                WhileStatement(
                    resolve_local_expression(statement.condition, names),
                    resolve_local_statements(statement.body, names, bindings, scope_count),
                    location,
                ),
            )
        elseif statement isa EventInitialStatement
            push!(
                result,
                EventInitialStatement(
                    resolve_local_statements(statement.body, names, bindings, scope_count),
                    location,
                ),
            )
        elseif statement isa LocalDeclaration
            push!(
                result,
                LocalDeclaration(
                    [names[name] for name in statement.names],
                    statement.extents,
                    location,
                ),
            )
        else
            push!(result, statement)
        end
    end
    return result
end

# Types, scopes and transitive effects.

function inspect_expression!(expression::ModExpression, scope, reads, calls; destination = false)
    (; symbols, functions, arrays, randoms) = scope
    if expression isa NumberExpression
        result = Real64
    elseif expression isa NameExpression
        destination || push!(reads, expression.name)
        expression.name in symbols ||
            throw(ModError(expression.location, "undeclared variable $(expression.name)"))
        result =
            expression.name in randoms ? RandomStream :
            haskey(arrays, expression.name) ? RealArray : Real64
    else
        operation = expression.operation
        destination || push!(calls, operation)
        operation in MOD_OPERATORS ||
            operation in MOD_INTRINSICS ||
            operation in functions ||
            throw(ModError(expression.location, "unknown function $operation"))
        count = length(expression.arguments)
        if operation in functions
            count == length(scope.blocks[operation].arguments) ||
                throw(ModError(expression.location, "argument count mismatch calling $operation"))
        elseif operation in MOD_INTRINSICS
            counts =
                operation in (:random_uniform, :random_normal) ? (1, 3) :
                operation == :random_negexp ? (1, 2) :
                operation == :random_setids ? (3, 4) :
                operation in (:nernst, :nrn_nernst, :step) ? (3,) :
                operation in (:ghk, :nrn_ghk) ? (4,) :
                operation in (:atan2, :pow, :fmod, :net_send, :random_setseq) ? (2,) :
                (1,)
            (operation in (:min, :max) ? count > 0 : count in counts) ||
                throw(ModError(expression.location, "argument count mismatch calling $operation"))
        end
        argument_types = [
            inspect_expression!(argument, scope, reads, calls; destination = destination && i == 1)
            for (i, argument) in enumerate(expression.arguments)
        ]
        if operation ∉ functions && operation in (
            :random_uniform, :random_negexp, :random_normal, :random_setseq, :random_setids,
        )
            first(argument_types) == RandomStream ||
                throw(ModError(expression.location, "$operation requires a declared RANDOM variable"))
            all(type -> type in (Real64, Boolean), @view(argument_types[2:end])) ||
                throw(ModError(expression.location, "$operation requires scalar numeric arguments"))
        elseif RandomStream in argument_types
            throw(ModError(expression.location, "RANDOM variables are only valid as stream arguments"))
        elseif operation == Symbol("[]")
            argument_types[1] == RealArray && argument_types[2] != RealArray || throw(
                ModError(
                    expression.location,
                    "array indexing requires an array and a scalar index",
                ),
            )
            name, extent = arrays[base_name(expression)]
            mod_array_index(expression.arguments[2], name, extent) do operand
                operand isa NumberExpression && return operand.value
                if operand isa NameExpression && operand.name ∉ scope.temporary
                    return get(scope.definitions, operand.name, nothing)
                end
                return nothing
            end
        elseif RealArray in argument_types
            throw(
                ModError(
                    expression.location,
                    "MOD arithmetic and calls require scalar array elements",
                ),
            )
        end
        result =
            operation in (:<, :>, :<=, :>=, :(==), :(!=), Symbol("&&"), Symbol("||"), Symbol("unary!")) ?
            Boolean : Real64
    end
    scope.types[expression] = result
    return result
end

function inspect_statements!(body, scope, reads, writes, calls)
    for statement in body
        if statement isa Assignment
            name = base_name(statement.target)
            haskey(scope.definitions, name) && name ∉ scope.temporary &&
                throw(ModError(statement.location, "compile-time constant $name cannot be assigned"))
            if statement.derivative
                scope.kind == :derivative ||
                    throw(ModError(statement.location, "derivative assignment outside DERIVATIVE"))
                name in scope.states ||
                    throw(ModError(statement.location, "derivative of non-STATE variable $name"))
            end
            inspect_expression!(statement.target, scope, reads, calls; destination = true) in (Real64, Boolean) ||
                throw(ModError(statement.location, "assignment requires a scalar array element"))
            push!(writes, name)
            expression = statement.value
        elseif statement isa CallStatement
            expression = statement.expression
        elseif statement isa Conditional
            inspect_statements!(statement.consequent, scope, reads, writes, calls)
            inspect_statements!(statement.alternative, scope, reads, writes, calls)
            expression = statement.condition
        elseif statement isa WhileStatement
            inspect_statements!(statement.body, scope, reads, writes, calls)
            expression = statement.condition
        elseif statement isa EventInitialStatement
            scope.kind == :net_receive || throw(ModError(statement.location, "nested INITIAL requires NET_RECEIVE"))
            inspect_statements!(statement.body, scope, reads, writes, calls)
            continue
        elseif statement isa SolveStatement
            push!(calls, statement.block)
            equation = get(scope.blocks, statement.block, nothing)
            equation === nothing && throw(ModError(statement.location, "unknown SOLVE block $(statement.block)"))
            if statement.method in (:none, :after_cvode)
                equation.kind == :procedure ||
                    throw(ModError(statement.location, "SOLVE $(statement.method) requires a PROCEDURE"))
                isempty(equation.arguments) ||
                    throw(ModError(statement.location, "SOLVE requires a procedure without arguments"))
            elseif statement.method in (:euler, :cnexp)
                equation.kind == :derivative ||
                    throw(ModError(statement.location, "$(statement.method) requires a DERIVATIVE block"))
            else
                throw(ModError(statement.location, "unknown integration method $(statement.method)"))
            end
            continue
        else
            continue
        end
        inspect_expression!(expression, scope, reads, calls) in (Real64, Boolean) ||
            throw(ModError(expression.location, "statement requires a scalar array element"))
    end
    return nothing
end

function resolve_effects!(blocks, calls)
    # Monotone closure handles recursive and mutually recursive call graphs.
    # Each block owns its sets; entry counts detect newly propagated names.
    changed = true
    while changed
        changed = false
        for name in keys(blocks)
            block = blocks[name]
            own = block.effects
            reads, writes = own.reads, own.writes
            read_count, write_count = length(reads), length(writes)
            random, schedules, emits = own.random, own.schedules_events, own.emits_spikes
            for call in calls[name]
                # Direct recursion already has this block's own effects.
                call == name && continue
                haskey(blocks, call) || continue
                nested = blocks[call].effects
                union!(reads, nested.reads)
                union!(writes, nested.writes)
                random |= nested.random
                schedules |= nested.schedules_events
                emits |= nested.emits_spikes
            end
            different =
                length(reads) != read_count ||
                length(writes) != write_count ||
                random != own.random ||
                schedules != own.schedules_events ||
                emits != own.emits_spikes
            different || continue
            effects = BlockEffects(reads, writes, random, schedules, emits)
            blocks[name] = IRBlock(
                block.kind,
                block.name,
                block.arguments,
                block.argument_units,
                block.units,
                block.body,
                effects,
                block.location,
            )
            changed = true
        end
    end
    return nothing
end

function recursive_call_graph(calls, functions)
    active, complete = Set{Symbol}(), Set{Symbol}()
    return any(name -> visit_call_graph!(name, calls, functions, active, complete), functions)
end

function visit_call_graph!(name, calls, functions, active, complete)
    name in active && return true
    name in complete && return false
    push!(active, name)
    for target in calls[name]
        target in functions && visit_call_graph!(target, calls, functions, active, complete) && return true
    end
    delete!(active, name)
    push!(complete, name)
    return false
end

"""Fields read or changed by the statements executed in one generated phase.

This liveness pass leaves the source IR intact. In particular, a current probe
does not write the states and rate temporaries of a skipped SOLVE block.
"""
function executed_accesses(
    block,
    ir::MechanismIR,
    phase::Symbol;
    body = phase_statements(block, ir, phase),
    callees::Bool = true,
)
    reads, writes = Set{Symbol}(), Set{Symbol}()
    if block !== nothing
        temporary = union(Set(block.arguments), (binding.name for binding in ir.locals[block.name]))
        statement_accesses!(body, ir, phase, temporary, callees, reads, writes)
    end
    return (; reads, writes)
end

function hoisted_statements(
    body::Vector{ModStatement},
    ::Type{T},
    statements = ModStatement[],
) where {T <: ModStatement}
    # Extract nested SOLVE and NET_RECEIVE INITIAL blocks in lexical order, without descending into callees.
    for statement in body
        if statement isa T
            push!(statements, statement)
        elseif statement isa Conditional
            hoisted_statements(statement.consequent, T, statements)
            hoisted_statements(statement.alternative, T, statements)
        elseif statement isa WhileStatement
            hoisted_statements(statement.body, T, statements)
        end
    end
    return statements
end

has_membrane_current(ir::MechanismIR) =
    !isempty(ir.currents) ||
    !isempty(ir.electrode_currents) ||
    any(ion -> Symbol(:i, ion.name) in ion.writes, ir.ions)

# Keep BREAKPOINT's remaining control flow after SOLVE has moved to nrn_state.
function breakpoint_remainder(body::Vector{ModStatement})
    statements = ModStatement[]
    for statement in body
        statement isa SolveStatement && continue
        if statement isa Conditional
            statement = Conditional(
                statement.condition,
                breakpoint_remainder(statement.consequent),
                breakpoint_remainder(statement.alternative),
                statement.location,
            )
        elseif statement isa WhileStatement
            statement = WhileStatement(
                statement.condition,
                breakpoint_remainder(statement.body),
                statement.location,
            )
        end
        push!(statements, statement)
    end
    return statements
end

"""Select the statements emitted for a phase, shared by lowering and storage scheduling."""
function phase_statements(block, ir::MechanismIR, phase::Symbol)
    block === nothing && return ModStatement[]
    phase == :event_initialize && return hoisted_statements(block.body, EventInitialStatement)
    if phase == :advance && ir.role == :micro
        equations = hoisted_statements(block.body, SolveStatement)
        return has_membrane_current(ir) ? equations : [equations; breakpoint_remainder(block.body)]
    end
    return block.body
end

function contains_euler(body::Vector{ModStatement})
    for statement in body
        statement isa SolveStatement && statement.method == :euler && return true
        if statement isa Conditional
            (contains_euler(statement.consequent) || contains_euler(statement.alternative)) &&
                return true
        elseif statement isa WhileStatement || statement isa EventInitialStatement
            contains_euler(statement.body) && return true
        end
    end
    return false
end

# Executed effects.

function expression_accesses!(expression, ir, temporary, callees, reads, writes)
    if expression isa NameExpression
        expression.name in temporary || push!(reads, expression.name)
        return
    end
    expression isa OperationExpression || return
    if haskey(ir.blocks, expression.operation)
        # Callee effects include transitive and recursive calls.
        if callees
            union!(reads, ir.blocks[expression.operation].effects.reads)
            union!(writes, ir.blocks[expression.operation].effects.writes)
        end
    elseif expression.operation == :at_time
        union!(reads, (:t, :dt))
    elseif expression.operation in (:nernst, :ghk, :nrn_nernst, :nrn_ghk)
        push!(reads, :celsius)
    end
    for argument in expression.arguments
        expression_accesses!(argument, ir, temporary, callees, reads, writes)
    end
end

function statement_accesses!(statements, ir, phase, temporary, callees, reads, writes)
    for statement in statements
        if statement isa Assignment
            name = base_name(statement.target)
            name in temporary || push!(writes, name)
            statement.target isa OperationExpression &&
                expression_accesses!(statement.target.arguments[2], ir, temporary, callees, reads, writes)
            expression_accesses!(statement.value, ir, temporary, callees, reads, writes)
        elseif statement isa CallStatement
            expression_accesses!(statement.expression, ir, temporary, callees, reads, writes)
        elseif statement isa Conditional
            expression_accesses!(statement.condition, ir, temporary, callees, reads, writes)
            statement_accesses!(statement.consequent, ir, phase, temporary, callees, reads, writes)
            statement_accesses!(statement.alternative, ir, phase, temporary, callees, reads, writes)
        elseif statement isa WhileStatement
            expression_accesses!(statement.condition, ir, temporary, callees, reads, writes)
            statement_accesses!(statement.body, ir, phase, temporary, callees, reads, writes)
        elseif statement isa SolveStatement
            if phase != :current && callees
                union!(reads, ir.blocks[statement.block].effects.reads)
                union!(writes, ir.blocks[statement.block].effects.writes)
            end
        elseif statement isa EventInitialStatement && phase == :event_initialize
            statement_accesses!(statement.body, ir, phase, temporary, callees, reads, writes)
        end
    end
end
