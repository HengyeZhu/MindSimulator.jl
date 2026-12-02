# Compile resolved IR into specialized execution phases.

struct CodegenContext{C}
    ir::MechanismIR
    locals::Vector{LocalBinding}
    variables::Dict{Symbol, Any}
    euler_rates::Union{Nothing, Dict{Symbol, Symbol}}
    phase::Symbol
    globals::Dict{Symbol, Any}
    call_graph::C
end

"""Lower each execution phase once. Optionally emit the same expressions as Julia source."""
function compile_mod_code(ir::MechanismIR, directory = nothing)
    names = sort!([name for (name, block) in ir.blocks if block.kind in (:function, :procedure)])
    micro_euler = ir.role == :micro && any(block -> contains_euler(block.body), values(ir.blocks))
    graph = Dict(name => (; index, fields = callable_fields(ir, ir.blocks[name], micro_euler))
        for (index, name) in enumerate(names))
    functions = [strip_codegen_locations!(callable_expression(ir, name, graph)) for name in names]
    phases = map((:initialize, :current, :advance, :receive, :event_initialize)) do phase
        strip_codegen_locations!(phase_expression(ir, phase, graph, micro_euler))
    end
    directory === nothing || write_mod_code(ir, directory, functions, phases)
    compile(body) = drop_expr(RuntimeGeneratedFunction(@__MODULE__, @__MODULE__, body))
    calls = Tuple(compile(body) for body in functions)
    compiled = map(body -> GeneratedPhase(compile(body), calls), phases)
    return registration -> CompiledMechanism(ir, registration, compiled...)
end

# Macro calls require a source slot, but generated phases do not need the compiler's path.
function strip_codegen_locations!(expression::Expr)
    if expression.head == :macrocall
        expression.args[2] = LineNumberNode(0)
    elseif expression.head in (:block, :quote)
        filter!(value -> !(value isa LineNumberNode), expression.args)
    end
    for argument in expression.args
        argument isa Expr && strip_codegen_locations!(argument)
    end
    return expression
end

# Expression and statement generation.

function julia_expression(expression::ModExpression, context::CodegenContext)
    if expression isa NumberExpression
        return expression.value
    elseif expression isa NameExpression
        haskey(context.variables, expression.name) && return context.variables[expression.name]
        haskey(context.ir.definitions, expression.name) &&
            return context.ir.definitions[expression.name]
        expression.name in context.ir.randoms &&
            return findfirst(==(expression.name), context.ir.randoms)
        throw(ModError(expression.location, "unresolved variable $(expression.name)"))
    end
    operation = expression.operation
    arguments = expression.arguments
    if haskey(context.ir.blocks, operation) &&
       context.ir.blocks[operation].kind in (:function, :procedure)
        return mod_call(operation, arguments, context)
    end
    if operation == Symbol("[]")
        array = julia_expression(arguments[1], context)
        index = element_index(expression, context)
        return :($array[$index + 1])
    end
    values = [julia_expression(argument, context) for argument in arguments]
    if operation in (:+, :-, :*, :/, :^, :pow, Symbol("unary-"), Symbol("unary+")) &&
       all(value -> value isa Float64, values)
        arithmetic =
            operation == :pow ? :^ :
            operation == Symbol("unary-") ? :- : operation == Symbol("unary+") ? :+ : operation
        # Evaluate non-real powers only if their branch executes.
        if arithmetic != :^ || values[1] >= 0.0 || isinteger(values[2])
            return Float64(getfield(Base, arithmetic)(values...))
        end
    end
    if operation == Symbol("unary-")
        return Expr(:call, :-, only(values))
    elseif operation == Symbol("unary+")
        return only(values)
    elseif operation == Symbol("unary!")
        return :(ifelse(iszero($(only(values))), 1.0, 0.0))
    elseif operation in (Symbol("&&"), Symbol("||"))
        condition = Expr(operation, :(!iszero($(values[1]))), :(!iszero($(values[2]))))
        return :(ifelse($condition, 1.0, 0.0))
    elseif operation in (:<, :>, :<=, :>=, :(==), :(!=))
        # MOD logical expressions have numeric results.
        return :(ifelse($(Expr(:call, operation, values...)), 1.0, 0.0))
    elseif operation == :exp
        return :(mod_exp($(only(values))))
    elseif operation == :net_send
        return :(schedule_self!(_context, _instance, $(values[1]), $(values[2])))
    elseif operation == :net_event
        return :(emit_spike!(_context, _instance, $(values[1])))
    elseif operation == :random_uniform
        stream = values[1]
        uniform = :(uniform_random!(_context, _instance, $stream))
        if length(values) == 3
            lower, upper = gensym(:lower), gensym(:upper)
            # Evaluate each MOD argument once before drawing.
            return quote
                $lower = $(values[2])
                $upper = $(values[3])
                $lower + $uniform * ($upper - $lower)
            end
        end
        return uniform
    elseif operation == :random_negexp
        stream = values[1]
        scale = length(values) == 2 ? values[2] : 1.0
        value = gensym(:scale)
        return quote
            $value = $scale
            -log(uniform_random!(_context, _instance, $stream)) * $value
        end
    elseif operation == :random_normal
        stream = values[1]
        average = length(values) == 3 ? values[2] : 0.0
        deviation = length(values) == 3 ? values[3] : 1.0
        return :($average + $deviation * normal_random!(_context, _instance, $stream))
    elseif operation == :random_setseq
        return :(set_random_sequence!(_context, _instance, $(values[1]), $(values[2])))
    elseif operation == :random_setids
        return :(set_random_ids!(_context, _instance, $(values...)))
    elseif operation == :at_time
        # Native intrinsics read simulator inputs, independently of MOD arguments
        # or locals named t, dt or celsius.
        time = :(_context.t)
        dt = :(input_value(_context.dt))
        event = gensym(:event_time)
        return quote
            $event = $(only(values)) - 1.0e-11
            ifelse($event <= $time && $event > $time - $dt, 1.0, 0.0)
        end
    elseif operation in (:nernst, :ghk, :nrn_nernst, :nrn_ghk)
        function_ = operation in (:nernst, :nrn_nernst) ? :nernst_potential : :ghk_current
        temperature = :(input_value(_context.celsius))
        return Expr(:call, function_, values..., temperature)
    elseif operation == :step
        return :(ifelse($(values[1]) >= $(values[2]), $(values[3]), 0.0))
    elseif operation == :heaviside
        return :(ifelse($(values[1]) >= 0.0, 1.0, 0.0))
    elseif operation == :int
        return :(trunc($(values[1])))
    end
    operation =
        operation == :fabs ? :abs :
        operation == :pow ? :^ : operation == :atan2 ? :atan : operation == :fmod ? :rem : operation
    # Preserve integer powers in the generated expression; values remain FP64.
    if operation == :^ && length(arguments) == 2 && arguments[2] isa NumberExpression
        power = arguments[2].value
        isinteger(power) && abs(power) <= 64 && (values[2] = Int(power))
    end
    return Expr(:call, operation, values...)
end

function element_index(access::OperationExpression, context::CodegenContext)
    array, subscript = access.arguments
    name = base_name(array)
    slot = get(context.ir.fieldmap, name, 0)
    extent = slot == 0 ? only(b.extent for b in context.locals if b.name == name) : context.ir.fields[slot].extent
    return mod_array_index(subscript, name, extent) do operand
        julia_expression(operand, context)
    end
end

# Field arrays may share a storage bank with the next MOD variable.
@inline function checked_mod_index(index::Int, extent::Int)
    0 <= index < extent || throw(BoundsError())
    return index
end

function local_initializers!(body::Vector{Any}, variables, declarations)
    for declaration in declarations
        name = declaration.name
        symbol = gensym(name)
        variables[name] = symbol
        value =
            declaration.extent == 0 ? 0.0 :
            :(MVector{$(declaration.extent), Float64}(ntuple(_ -> 0.0, Val($(declaration.extent)))))
        push!(body, :($symbol = $value))
    end
end

"""Call a MOD function with concrete live fields and return its scalar updates.

Array views and POINTER aliases retain identity. Ordinary scalar fields travel
in a concrete tuple, which Julia can keep in registers after inlining. Recursive
calls use the same interface and the native device call stack.
"""
function mod_call(name::Symbol, arguments::Vector{ModExpression}, context::CodegenContext)
    body, values = Any[], Any[]
    # Evaluate argument effects before taking the callee's live field snapshot.
    for argument in arguments
        value = gensym(:argument)
        push!(body, :($value = $(julia_expression(argument, context))))
        push!(values, value)
    end
    callee = context.call_graph[name]
    fields = callee.fields
    frame = Expr(:tuple)
    for name in fields.names
        value = context.globals[name]
        if name in fields.aliases && value isa Expr && value.head == :ref
            value = value.args[1]
        end
        push!(frame.args, value)
    end
    result, updated = gensym(:result), gensym(:fields)
    execution =
        isempty(fields.context) ? nothing :
        Expr(
            :tuple,
            Expr(
                :parameters,
                (
                    Expr(:kw, name, Expr(:., :_context, QuoteNode(name))) for name in fields.context
                )...,
            ),
        )
    call = Expr(
        :call,
        Expr(:ref, :_calls, callee.index),
        :_calls,
        frame,
        :_instance,
        execution,
        values...,
    )
    # Acyclic call graphs can address the generated body for inlining. Keep
    # recursive graphs on the callable interface that preserves native frames.
    if !context.ir.recursive
        pushfirst!(call.args, GlobalRef(RuntimeGeneratedFunctions, :generated_callfunc))
    end
    push!(body, :(($result, $updated) = @inline $call))
    for (index, name) in enumerate(fields.updates)
        variable = context.globals[name]
        # A caller using immediate storage may call a function with no alias
        # access. Commit that function's scalar results before its next statement.
        push!(body, :($variable = $updated[$index]))
    end
    push!(body, result)
    return Expr(:block, body...)
end

function callable_fields(ir::MechanismIR, block::IRBlock, micro_euler::Bool)
    # Effects already include transitive calls. Preserve declaration order and
    # written fields' entry values for conditional writes and recursive calls.
    effects = block.effects
    direct = any(
        field -> field.scope == :pointer &&
            (field.name in effects.reads || field.name in effects.writes),
        ir.fields,
    )
    names, updates = Symbol[], Symbol[]
    aliases = Set{Symbol}()
    for name in unique([getfield.(ir.fields, :name); first.(ir.inputs)])
        name in effects.reads || name in effects.writes || continue
        field = haskey(ir.fieldmap, name) ? fieldinfo(ir, name) : nothing
        # Scalar constants resolve through ir.definitions without a frame slot.
        field !== nothing && field.category == :constant && field.extent == 0 && continue
        push!(names, name)
        field !== nothing && field.extent > 0 && continue
        if direct &&
           field !== nothing &&
           all(
               binding ->
                   first(binding) != name || last(binding) ∉ (EventFlagInput, EdgeWeightInput),
               ir.inputs,
           )
            push!(aliases, name)
        elseif name in effects.writes
            push!(updates, name)
        end
    end
    # Only intrinsics need the execution context; ordinary fields and aliases are in the call frame.
    context = Symbol[]
    for (name, input) in ir.inputs
        name in effects.reads || continue
        input == TimeInput && push!(context, :t)
        input == StepInput && push!(context, :dt)
        input == TemperatureInput && push!(context, :celsius)
    end
    effects.random && append!(context, (:rng_counters, :rng_keys, :rng_words, :seed))
    if micro_euler && :dt in effects.reads
        push!(context, :secondorder)
    end
    effects.schedules_events && append!(context, (:targets, :outbox, :errors, :t, :edge))
    effects.emits_spikes && append!(
        context,
        (
            :targets,
            :target_offsets,
            :target_sources,
            :outbox,
            :edge,
        ),
    )
    unique!(context)
    return (; names, aliases, updates, context)
end

function callable_expression(ir::MechanismIR, name::Symbol, call_graph)
    block = ir.blocks[name]
    fields = call_graph[name].fields
    variables = Dict{Symbol, Any}()
    body = Any[Expr(:meta, :inline)]
    for (index, name) in enumerate(fields.names)
        symbol = gensym(name)
        push!(body, :($symbol = _values[$index]))
        variables[name] = name in fields.aliases ? :($symbol[1]) : symbol
    end
    globals = copy(variables)
    parameters = Symbol[]
    for argument in block.arguments
        variable = gensym(argument)
        push!(parameters, variable)
        variables[argument] = variable
    end
    local_initializers!(body, variables, ir.locals[block.name])
    result = block.kind == :function ? gensym(block.name) : 0.0
    if block.kind == :function
        variables[block.name] = result
        push!(body, :($result = 0.0))
    end
    context = CodegenContext(ir, ir.locals[block.name], variables, nothing, :call, globals, call_graph)
    append!(body, julia_statements(block.body, context))
    updated = Expr(:tuple, (globals[name] for name in fields.updates)...)
    # A concrete return contract also terminates recursive GPU type inference.
    result_type = :(Tuple{Float64, NTuple{$(length(fields.updates)), Float64}})
    push!(body, :(return (Float64($result), $updated)::$result_type))
    signature = Expr(
        :tuple,
        :_calls,
        :_values,
        :_instance,
        :_context,
        (Expr(:(::), parameter, :Float64) for parameter in parameters)...,
    )
    expression = Expr(:function, signature, Expr(:block, body...))
    return expression
end

function julia_statements(statements::Vector{ModStatement}, context::CodegenContext)
    body = Any[]
    for statement in statements
        if statement isa Assignment
            if statement.derivative && context.euler_rates === nothing
                append!(body, cnexp_statement(statement, context))
                continue
            end
            target =
                statement.derivative ? context.euler_rates[base_name(statement.target)] :
                julia_expression(statement.target, context)
            if statement.derivative && statement.target isa OperationExpression
                index = element_index(statement.target, context)
                target = :($target[$index + 1])
            end
            push!(body, Expr(:(=), target, julia_expression(statement.value, context)))
        elseif statement isa CallStatement
            push!(body, julia_expression(statement.expression, context))
        elseif statement isa Conditional
            condition = julia_expression(statement.condition, context)
            consequent = Expr(:block, julia_statements(statement.consequent, context)...)
            alternative = Expr(:block, julia_statements(statement.alternative, context)...)
            push!(body, Expr(:if, :(!iszero($condition)), consequent, alternative))
        elseif statement isa WhileStatement
            condition = julia_expression(statement.condition, context)
            nested = Expr(:block, julia_statements(statement.body, context)...)
            push!(body, Expr(:while, :(!iszero($condition)), nested))
        elseif statement isa SolveStatement
            context.phase != :current && append!(body, emit_solve(statement, context))
        elseif statement isa EventInitialStatement
            context.phase == :event_initialize &&
                append!(body, julia_statements(statement.body, context))
        elseif statement isa LocalDeclaration
            nothing
        else
            throw(
                ModError(statement.location, "statement has not been lowered for code generation"),
            )
        end
    end
    return body
end

function phase_expression(ir::MechanismIR, phase::Symbol, call_graph, micro_euler::Bool)
    name =
        phase == :initialize ? :initial :
        phase in (:receive, :event_initialize) ? :net_receive : :breakpoint
    block = get(ir.blocks, name, nothing)
    statements = phase_statements(block, ir, phase)
    accesses = executed_accesses(block, ir, phase; body = statements)
    writes = accesses.writes
    direct = any(
        field ->
            field.scope == :pointer && (field.name in accesses.reads || field.name in writes),
        ir.fields,
    )
    variables = Dict{Symbol, Any}()
    body = Any[Expr(:meta, :inline)]
    if phase == :advance && micro_euler && block !== nothing && contains_solve(block.body)
        push!(body, :(
            if input_value(_context.secondorder) != 0
                _context = context_at(_context; dt = 0.5 * input_value(_context.dt))
            end
        ))
    end
    voltage_copy = has_event_initializer(ir) && phase in (:initialize, :event_initialize)
    private_voltage = has_private_receive_voltage(ir)
    write_voltage = phase == :receive && has_voltage_writeback(ir)
    needed = union(accesses.reads, writes)
    if voltage_copy || private_voltage || write_voltage
        for (name, input) in ir.inputs
            input == VoltageInput && push!(needed, name)
        end
    end
    phase == :receive && push!(body, :(receive_ions!(_data, _instance, _context, Val(false))))
    for field in ir.fields
        field.name in needed || continue
        field.category == :constant && field.extent == 0 && continue
        symbol = gensym(field.name)
        variables[field.name] = symbol
        if direct || field.extent > 0 || field.scope == :pointer
            storage =
                field.scope == :pointer ?
                :(AliasField(_context.references, _instance, $(field.offset))) :
                field.scope == :global ? :(DirectField(_context.shared, 0, $(field.offset))) :
                :(DirectField(_data, _instance, $(field.offset)))
            push!(body, :($symbol = $storage))
            variables[field.name] = field.extent == 0 ? :($symbol[1]) : symbol
        else
            value =
                field.scope == :global ? :(_context.shared[$(field.offset)]) :
                :(_data[_instance, $(field.offset)])
            push!(body, :($symbol = @inbounds $value))
        end
    end
    for (name, input) in ir.inputs
        name in needed || continue
        if input == EventFlagInput
            variables[name] = :_flag
        elseif input == EdgeWeightInput
            variables[name] = :_weight
        else
            input == VoltageInput &&
                (
                    voltage_copy && phase == :event_initialize ||
                    private_voltage && phase == :receive
                ) &&
                continue
            symbol = get!(variables, name, gensym(name))
            push!(body, :($symbol = context_value(_context, Val($input), _instance)))
        end
    end
    globals = copy(variables)
    if block !== nothing
        local_initializers!(body, variables, ir.locals[block.name])
        arguments = block.arguments
        for (index, argument) in enumerate(arguments)
            variable = gensym(argument)
            variables[argument] = variable
            push!(body, :($variable = event_weight(_context, _weight, $index)))
        end
        context = CodegenContext(ir, ir.locals[block.name], variables, nothing, phase, globals, call_graph)
        append!(body, julia_statements(statements, context))
        for (index, argument) in enumerate(arguments)
            push!(body, :(set_event_weight!(_context, $index, $(variables[argument]))))
        end
    end
    # NET_RECEIVE writes back even read-only voltage references, overriding intervening POINTER writes.
    if write_voltage
        for (name, input) in ir.inputs
            input == VoltageInput || continue
            push!(body, :(@inbounds _context.voltage[_context.nodes[_instance]] = $(globals[name])))
        end
    end
    for field in ir.fields
        (direct || field.extent > 0 || field.scope == :pointer) && continue
        saved_voltage =
            (voltage_copy || private_voltage) && (field.name => VoltageInput) in ir.inputs
        field.name in writes || saved_voltage || continue
        any(binding -> first(binding) == field.name, ir.inputs) && !saved_voltage && continue
        symbol = globals[field.name]
        destination =
            field.scope == :global ? :(_context.shared[$(field.offset)]) :
            :(_data[_instance, $(field.offset)])
        push!(body, :(@inbounds $destination = $symbol))
    end
    phase == :receive && push!(body, :(receive_ions!(_data, _instance, _context, Val(true))))
    push!(body, :(return nothing))
    expression = Expr(
        :function,
        Expr(:tuple, :_calls, :_data, :_instance, :_context, :_weight, :_flag),
        Expr(:block, body...),
    )
    return expression
end

# Compile Julia's binary64 exponential range reduction directly into device code.
@inline mod_exp(value::Real) = Base.Math.exp_impl(Float64(value), Val(:ℯ))

"""Stable exponential Euler factor, including the zero-rate limit."""
@inline function exponential_factor(value::Float64)
    if abs(value) < 1.0e-7
        return 1.0 + value * (0.5 + value * (1.0 / 6.0 + value / 24.0))
    end
    return expm1(value) / value
end

# Native scalar cnexp coefficients.

"""One RHS value and its coefficient in the equation's own state.

Names assigned before this equation and function returns are frozen inputs,
matching CoreNEURON's default NeuronSolveVisitor/DiffeqDriver.
"""
struct AffineRate
    value::Float64
    coefficient::Float64
end

AffineRate(value::Real) = AffineRate(value, 0.0)
Base.:+(a::AffineRate, b::AffineRate) = AffineRate(a.value + b.value, a.coefficient + b.coefficient)
Base.:-(a::AffineRate, b::AffineRate) = AffineRate(a.value - b.value, a.coefficient - b.coefficient)
Base.:+(a::AffineRate) = a
Base.:-(a::AffineRate) = AffineRate(-a.value, -a.coefficient)
Base.:*(a::AffineRate, b::AffineRate) =
    AffineRate(a.value * b.value, a.coefficient * b.value + a.value * b.coefficient)
Base.:/(a::AffineRate, b::AffineRate) =
    AffineRate(a.value / b.value, (a.coefficient - a.value / b.value * b.coefficient) / b.value)

function cnexp_degree(expression::ModExpression, state::ModExpression)
    expression isa NumberExpression && return 0
    expression isa NameExpression && return Int(expression.name == base_name(state))
    if expression.operation == Symbol("[]")
        base_name(expression) == base_name(state) || return 0
        first_index, second_index = expression.arguments[2], state.arguments[2]
        # Constant distinct array elements are independent. Dynamic indices may
        # name the same element and are resolved when evaluating the coefficient.
        return first_index isa NumberExpression && second_index isa NumberExpression ?
               Int(trunc(first_index.value) == trunc(second_index.value)) : 1
    end
    name, arguments = expression.operation, expression.arguments
    degrees = map(argument -> cnexp_degree(argument, state), arguments)
    # The native solver freezes calls, but cannot solve a call whose explicit
    # arguments contain this equation's state. Precomputed names remain inputs.
    name in (:+, :-, :*, :/, Symbol("unary+"), Symbol("unary-")) ||
        return any(!iszero, degrees) ? 2 : 0
    name in (:+, :-, Symbol("unary+"), Symbol("unary-")) && return maximum(degrees; init = 0)
    name == :* && return min(2, sum(degrees))
    return degrees[2] == 0 ? degrees[1] : 2
end

function cnexp_rate(expression::ModExpression, state::Symbol, target_index, context::CodegenContext)
    if expression isa NameExpression
        value = julia_expression(expression, context)
        return :(AffineRate($value, $(Float64(expression.name == state))))
    elseif expression isa OperationExpression && expression.operation == Symbol("[]")
        base_name(expression) == state ||
            return :(AffineRate($(julia_expression(expression, context))))
        index = element_index(expression, context)
        array = julia_expression(expression.arguments[1], context)
        element = gensym(:element)
        return quote
            $element = $index
            AffineRate($array[$element + 1], Float64($element == $target_index))
        end
    elseif expression isa OperationExpression &&
           expression.operation in (:+, :-, :*, :/, Symbol("unary+"), Symbol("unary-"))
        name = expression.operation
        operator = name == Symbol("unary+") ? :+ : name == Symbol("unary-") ? :- : name
        return Expr(
            :call,
            operator,
            (cnexp_rate(argument, state, target_index, context) for argument in expression.arguments)...,
        )
    end
    return :(AffineRate($(julia_expression(expression, context))))
end

function cnexp_statement(statement::Assignment, context::CodegenContext)
    name = base_name(statement.target)
    cnexp_degree(statement.value, statement.target) <= 1 ||
        throw(ModError(statement.location, "cnexp requires an equation affine in its own state"))
    # Evaluate a dynamic target index before changing any of its inputs.
    prefix = Any[]
    target = statement.target
    state = context.variables[name]
    target_index = nothing
    if target isa OperationExpression
        target_index = element_index(target, context)
        if target_index isa Expr
            element = gensym(:element)
            push!(prefix, :($element = $target_index))
            target_index = element
        end
        state = :($state[$target_index + 1])
    end
    dt = context.variables[:dt]
    # The direct cnexp update is valid for scalar relaxation and decay with side-effect-free operands.
    expression = statement.value
    if expression isa OperationExpression && expression.operation == :/
        numerator, tau = expression.arguments
        if target isa NameExpression &&
           numerator isa OperationExpression &&
           (tau isa NumberExpression || tau isa NameExpression && tau.name != name)
            equilibrium = nothing
            if numerator.operation == :- &&
               numerator.arguments[2] isa NameExpression &&
               numerator.arguments[2].name == name
                value = numerator.arguments[1]
                if value isa NumberExpression || value isa NameExpression && value.name != name
                    equilibrium = julia_expression(value, context)
                end
            elseif numerator.operation == Symbol("unary-") &&
                   only(numerator.arguments) isa NameExpression &&
                   only(numerator.arguments).name == name
                equilibrium = 0.0
            end
            if equilibrium !== nothing
                scale = julia_expression(tau, context)
                return Any[:(
                    $state =
                        $state + (1.0 - mod_exp($dt * (-1.0 / $scale))) * ($equilibrium - $state)
                )]
            end
        end
    end
    original, rate = gensym(:state_value), gensym(:affine_rate)
    append!(
        prefix,
        Any[
            :($original = $state),
            :($rate = $(cnexp_rate(statement.value, name, target_index, context))),
            :($state = $original + $dt * exponential_factor($rate.coefficient * $dt) * $rate.value),
        ],
    )
    return prefix
end

# Euler and exponential integration.

function emit_solve(solve::SolveStatement, context::CodegenContext)
    block = context.ir.blocks[solve.block]
    block.kind == :procedure && return Any[mod_call(block.name, ModExpression[], context)]
    # A SOLVE gets its own lexical locals, while referring to the caller's live
    # mechanism fields. POINTER reads/writes retain their immediate identity.
    rates = solve.method == :euler ? Dict{Symbol, Symbol}() : nothing
    nested = CodegenContext(
        context.ir,
        context.ir.locals[block.name],
        copy(context.globals),
        rates,
        context.phase,
        context.globals,
        context.call_graph,
    )
    body = Any[]
    local_initializers!(body, nested.variables, context.ir.locals[block.name])
    if solve.method == :euler
        states = equation_states(block.body)
        for name in states
            rate = gensym(Symbol(:derivative_, name))
            rates[name] = rate
            extent = fieldinfo(context.ir, name).extent
            value = extent == 0 ? 0.0 : :(MVector{$extent, Float64}(ntuple(_ -> 0.0, Val($extent))))
            push!(body, :($rate = $value))
        end
    end
    append!(body, julia_statements(block.body, nested))
    if solve.method == :euler
        # Second-order Euler uses two half-step additions and exposes half-step dt throughout nrn_state.
        updates = Any[]
        for name in states
            state, rate = nested.variables[name], rates[name]
            dt = nested.variables[:dt]
            extent = fieldinfo(context.ir, name).extent
            if extent == 0
                push!(updates, :($state = $state + $dt * $rate))
            else
                push!(updates, :(
                    for index in 1:($extent)
                        $state[index] = $state[index] + $dt * $rate[index]
                    end
                ))
            end
        end
        append!(body, updates)
        if context.ir.role == :micro
            push!(
                body,
                Expr(:if, :(input_value(_context.secondorder) != 0), Expr(:block, updates...)),
            )
        end
    end
    return body
end
