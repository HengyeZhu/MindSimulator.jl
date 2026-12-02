# Load MOD source or generated Julia mechanisms.

const LOADED_MODS = Dict{Symbol, CompiledMechanism}()
const MOD_REGISTRATION = Ref(0)

"""Load a MOD file or directory, or load previously generated Julia mechanisms directly.

For `mod/Foo.mod`, the default pair is `mod/generated/Foo.jl` and
`mod/generated/Foo.ir`. Relative paths use the current working directory.
Use `load_mod(joinpath(@__DIR__, "mod"))` for MODs beside an experiment script.
Set `output` to choose a different directory. Built-in mechanisms are registered
at package load without writing a generated pair. Their mechanism names are reserved.
Loading a MOD reuses an existing pair. After editing the MOD or an INCLUDE,
remove the pair and load the source again. A generated `.jl` can also be
loaded directly with its matching `.ir` beside it.
"""
function load_mod(path::AbstractString; output = nothing, check_units::Bool = false)
    require_declaration()
    filename = joinpath(splitpath(abspath(path))...)
    batch = isdir(filename)
    source_directory = batch ? filename : dirname(filename)
    directory = output === nothing ? joinpath(source_directory, "generated") : abspath(output)
    inputs = if batch
        files = filter!(isfile, readdir(filename; join = true))
        extension = any(endswith(".mod"), files) ? ".mod" : ".jl"
        filter!(endswith(extension), files)
    elseif isfile(filename)
        [filename]
    else
        throw(ArgumentError("mechanism path does not exist: $filename"))
    end
    compiled = CompiledMechanism[]
    reused = 0
    staging = nothing
    try
        for (index, input) in enumerate(inputs)
            registration = MOD_REGISTRATION[] + index
            from_mod = endswith(input, ".mod")
            artifact = from_mod ? joinpath(directory, first(splitext(basename(input))) * ".jl") : input
            mechanism = if from_mod && !(isfile(artifact) && isfile(first(splitext(artifact)) * ".ir"))
                ir = read_mod_ir(input; check_units)
                check_user_mod_name(ir.name)
                if staging === nothing
                    mkpath(directory)
                    staging = mktempdir(directory)
                end
                compile_mod_code(ir, staging)(registration)
            else
                reused += from_mod
                factory = Base.include(@__MODULE__, artifact)
                cached = Base.invokelatest(factory, registration)::CompiledMechanism
                check_user_mod_name(cached.ir.name)
                check_event_blocks(cached.ir)
                if check_units
                    ir = cached.ir
                    validate_mod_units(parse_mod(ir.source; filename = ir.filename, sources = copy(ir.sources)))
                end
                cached
            end
            push!(compiled, mechanism)
        end
        if staging !== nothing
            # Sorted basenames publish each IR before its generated Julia entry.
            for path in readdir(staging; join = true)
                Base.Filesystem.rename(path, joinpath(directory, basename(path)))
            end
        end
        foreach(register_mod!, compiled)
        reused > 0 && @info "Reused generated MOD artifacts; remove the pairs to rebuild" directory mechanisms = reused
    finally
        staging === nothing || rm(staging; recursive = true)
    end
    return batch ? nothing : only(compiled)
end

function read_mod_ir(filename; check_units = false)
    ast = parse_mod(read(filename, String); filename)
    ir = analyze_mod(ast)
    check_units && validate_mod_units(ast)
    return ir
end

function check_user_mod_name(name::Symbol)
    name in BUILTIN_MOD_NAMES && throw(ArgumentError("mechanism name $name is reserved by a built-in"))
    return nothing
end

function register_mod!(mechanism::CompiledMechanism)
    LOADED_MODS[mechanism.ir.name] = mechanism
    MOD_REGISTRATION[] = mechanism.registration
    return mechanism
end

"""Resolve a loaded MOD/builtin name or retain an already compiled mechanism."""
resolve_mechanism(mechanism::CompiledMechanism) = mechanism
function resolve_mechanism(name::Union{Symbol, AbstractString})
    return LOADED_MODS[Symbol(name)]
end

function write_mod_code(ir, directory, functions, phases)
    stem = first(splitext(basename(ir.filename)))
    metadata = stem * ".ir"
    open(joinpath(directory, metadata), "w") do io
        serialize(io, ir)
    end
    open(joinpath(directory, stem * ".jl"), "w") do io
        code_io = IOContext(io, :module => @__MODULE__)
        println(io, "# Generated Julia execution phases for ", ir.name, ".")
        println(io, "let ir = open(deserialize, joinpath(@__DIR__, ", repr(metadata), "))")
        println(io, "    function (registration)")
        println(io, "        calls = (")
        for body in functions
            print(io, "            drop_expr(RuntimeGeneratedFunction(@__MODULE__, @__MODULE__, ")
            show(code_io, body)
            println(io, ")),")
        end
        println(io, "        )")
        println(io, "        CompiledMechanism(ir, registration,")
        for body in phases
            print(io, "            GeneratedPhase(drop_expr(RuntimeGeneratedFunction(@__MODULE__, @__MODULE__, ")
            show(code_io, body)
            println(io, ")), calls),")
        end
        println(io, "        )\n    end\nend")
    end
end

# Connectome input.

function load_connectivity(path::AbstractString)
    rows = open(path) do io
        filter!(row -> any(!isempty, row), [csv_fields(line) for line in eachline(io)])
    end
    labels, weights = connectivity_matrix(rows, "weights", path)
    delay_labels, delays = connectivity_matrix(rows, "delays_ms", path)
    labels == delay_labels || throw(ArgumentError("weight and delay labels differ"))
    return load_connectivity(labels, weights, delays)
end

function connectivity_matrix(rows, name, path)
    marker = findfirst(row -> length(row) >= 2 && row[1] == "matrix" && row[2] == name, rows)
    marker === nothing && throw(ArgumentError("missing matrix,$name in $path"))
    marker < length(rows) || throw(ArgumentError("empty matrix,$name"))
    labels = rows[marker + 1][2:end]
    count = length(labels)
    marker + count + 1 <= length(rows) || throw(ArgumentError("incomplete matrix,$name"))
    values = Matrix{Float64}(undef, count, count)
    for index in 1:count
        row = rows[marker + index + 1]
        length(row) == count + 1 && row[1] == labels[index] ||
            throw(ArgumentError("matrix,$name labels or dimensions differ"))
        for column in 1:count
            values[index, column] = parse(Float64, row[column + 1])
        end
    end
    return labels, values
end

function csv_fields(line::AbstractString)
    # Unquoted matrix rows use delimiter scanning; quoted labels need escape handling.
    if !occursin('"', line)
        return String[strip(field) for field in split(line, ','; keepempty = true)]
    end
    result = String[]
    buffer = IOBuffer()
    quoted = false
    index = firstindex(line)
    stop = lastindex(line)
    while index <= stop
        character = line[index]
        next = nextind(line, index)
        if character == '"'
            if quoted && next <= stop && line[next] == '"'
                print(buffer, '"')
                next = nextind(line, next)
            else
                quoted = !quoted
            end
        elseif character == ',' && !quoted
            push!(result, strip(String(Base.take!(buffer))))
        else
            print(buffer, character)
        end
        index = next
    end
    quoted && throw(ArgumentError("unterminated quoted CSV field"))
    push!(result, strip(String(Base.take!(buffer))))
    return result
end

# Morphology import.

"""Read SWC into CPU sections by depth-first traversal of its parent topology.

Same-type unary chains form sections; soma and proximal attachments retain
NEURON's geometry conventions. IDs may have gaps and appear in any order, and
disconnected roots remain separate trees. Root and sibling order follows sample IDs.
Geometry remains Float64.
"""
function load_swc(path::AbstractString; nseg::Integer = 1, Ra::Real = 100.0, cm::Real = 1.0)
    # Read FP64 geometry, then resolve external IDs once into dense indices.
    indices = Dict{Int, Int}()
    kinds, parents = Int[], Int[]
    samples = Point3D[]
    previous_id, ids_sorted = typemin(Int), true
    for (line_number, line) in enumerate(eachline(path))
        content = strip(first(split(line, '#'; limit = 2)))
        isempty(content) && continue
        values = split(content)
        length(values) >= 7 ||
            throw(ArgumentError("$path:$line_number: expected seven SWC columns"))
        id, kind = parse(Int, values[1]), parse(Int, values[2])
        haskey(indices, id) && throw(ArgumentError("duplicate SWC sample $id"))
        point = Point3D(
            parse(Float64, values[3]),
            parse(Float64, values[4]),
            parse(Float64, values[5]),
            2.0 * parse(Float64, values[6]),
        )
        push!(samples, point)
        push!(kinds, kind)
        push!(parents, parse(Int, values[7]))
        indices[id] = length(samples)
        ids_sorted &= id >= previous_id
        previous_id = id
    end
    isempty(samples) && throw(ArgumentError("empty SWC morphology"))
    children = [Int[] for _ in samples]
    roots = Int[]
    # The first same-type child can continue a proximal cable. Build adjacency
    # in ID order so row permutations preserve that choice and section names.
    rows = ids_sorted ? eachindex(samples) : (indices[id] for id in sort!(collect(keys(indices))))
    for index in rows
        parent = parents[index]
        if parent < 0
            parents[index] = 0
            push!(roots, index)
        else
            haskey(indices, parent) || throw(ArgumentError("SWC has missing parent $parent"))
            parents[index] = indices[parent]
            push!(children[parents[index]], index)
        end
    end
    # Count somas per root for the three-point convention, reusing the DFS stack.
    root_soma_counts = zeros(Int, length(roots))
    pending = Int[]
    visited = 0
    for (root_index, root) in enumerate(roots)
        push!(pending, root)
        while !isempty(pending)
            index = pop!(pending)
            visited += 1
            root_soma_counts[root_index] += kinds[index] == 1
            append!(pending, Iterators.reverse(children[index]))
        end
    end
    visited == length(samples) || throw(ArgumentError("SWC contains an unrooted cycle"))

    # Keep the original same-type unary chains. Soma cables continue past
    # neurite attachments; a root/proximal bifurcation uses one continuing cable.
    soma_children = [count(child -> kinds[child] == 1, branch) for branch in children]
    continuation = zeros(Int, length(samples))
    proximal = falses(length(samples))
    for index in eachindex(samples)
        branch = children[index]
        kind = kinds[index]
        candidate = 0
        if kind == 1
            if soma_children[index] == 1 || (parents[index] == 0 && soma_children[index] > 1)
                candidate = branch[findfirst(child -> kinds[child] == 1, branch)]
            end
        elseif length(branch) == 1 && kinds[only(branch)] == kind
            candidate = only(branch)
        elseif parents[index] == 0 || kinds[parents[index]] == 1
            position = findfirst(child -> kinds[child] == kind, branch)
            if position !== nothing
                candidate = branch[position]
                for child in branch
                    child != candidate && (proximal[child] = true)
                end
            end
        end
        continuation[index] = candidate
    end
    # NeuroMorpho's three-point soma represents one sphere, not three cables.
    absorbed = falses(length(samples))
    for (root_index, root) in enumerate(roots)
        kinds[root] == 1 && root_soma_counts[root_index] == 3 && soma_children[root] == 2 ||
            continue
        ends = filter(child -> kinds[child] == 1, children[root])
        center = samples[root]
        all(
            child -> isempty(children[child]) && samples[child].diameter == center.diameter,
            ends,
        ) || continue
        span = sum(
            sqrt(
                (samples[child].x - center.x)^2 +
                (samples[child].y - center.y)^2 +
                (samples[child].z - center.z)^2,
            ) for child in ends
        )
        abs(span / center.diameter - 1.0) < 0.01 || continue
        continuation[root] = 0
        absorbed[ends] .= true
    end

    # Form sections and resolve soma/proximal attachments before removing any
    # degenerate sections. Copied parent points retain diameter discontinuities.
    section_of = zeros(Int, length(samples))
    heads, tails, section_parents = Int[], Int[], Int[]
    connections = Float64[]
    geometry = Vector{Point3D}[]
    append!(pending, Iterators.reverse(roots))
    while !isempty(pending)
        head = pop!(pending)
        index = head
        kind, parent_index = kinds[head], parents[head]
        points, branches = Point3D[], Int[]
        while true
            push!(points, samples[index])
            section_of[index] = length(heads) + 1
            for child in children[index]
                child != continuation[index] && !absorbed[child] && push!(branches, child)
            end
            continuation[index] == 0 && break
            index = continuation[index]
        end
        parent = parent_index == 0 ? 0 : section_of[parent_index]
        parent_x = 1.0
        if parent != 0
            soma = kinds[heads[parent]] == 1
            wire_first = false
            if section_parents[parent] == 0 && soma && kind != 1 && length(geometry[parent]) == 1
                parent_x = 0.5
                wire_first = length(points) > 1
            elseif section_parents[parent] == 0 && parent_index == heads[parent]
                parent_x = 0.0
                wire_first = kind != 1 && soma_children[parent_index] > 1
            elseif soma
                if parent_index != tails[parent]
                    parent_x = 0.5
                    wire_first = kind != 1 && length(points) > 1
                elseif soma_children[parent_index] > 1
                    wire_first = kind != 1 && length(points) > 1
                end
            end
            proximal[head] && (parent_x = 0.0)
            if !wire_first
                previous = samples[parent_index]
                if soma && kind != 1
                    previous = Point3D(previous.x, previous.y, previous.z, points[1].diameter)
                end
                pushfirst!(points, previous)
            end
        end
        push!(heads, head)
        push!(tails, index)
        push!(section_parents, parent)
        push!(connections, parent_x)
        push!(geometry, points)
        append!(pending, Iterators.reverse(branches))
    end

    # Remove zero-length one/two-point child sections and reconnect children
    # through their original attachment, as Import3d does before instantiation.
    sections = Section[]
    names = Vector{Symbol}(undef, length(heads))
    removed = falses(length(heads))
    labels = Dict(1 => :soma, 2 => :axon, 3 => :dend, 4 => :apic)
    label_counts = Dict{Symbol, Int}()
    for index in eachindex(heads)
        points = geometry[index]
        parent = section_parents[index]
        if parent != 0 && removed[parent]
            connections[index] = connections[parent]
            parent = section_parents[parent]
            section_parents[index] = parent
        end
        if parent != 0 && length(points) <= 2
            first_point, last_point = points[1], points[end]
            if (first_point.x, first_point.y, first_point.z) ==
               (last_point.x, last_point.y, last_point.z)
                removed[index] = true
                continue
            end
        end
        if length(points) == 1
            point = only(points)
            half = 0.5 * point.diameter
            points = [
                Point3D(point.x - half, point.y, point.z, point.diameter),
                point,
                Point3D(point.x + half, point.y, point.z, point.diameter),
            ]
        end
        kind = kinds[heads[index]]
        label = get(labels, kind, Symbol(string(kind)))
        ordinal = get(label_counts, label, 0)
        name = haskey(labels, kind) ? Symbol(label, :_, ordinal) : Symbol(:sec_, kind, :_, ordinal)
        label_counts[label] = ordinal + 1
        names[index] = name
        push!(
            sections,
            Section(
                name;
                label,
                parent = parent == 0 ? nothing : names[parent],
                parent_x = connections[index],
                points,
                nseg,
                Ra,
                cm,
            ),
        )
    end
    return Morphology(sections)
end

"""Load Neurolucida ASCII morphology; retain branch boundaries and section labels."""
function load_asc(path::AbstractString; nseg::Integer = 1, Ra::Real = 100.0, cm::Real = 1.0)
    roots = parse_asc(read(path, String), path)
    trees = [(asc_tree_label(root), asc_branches(root.items)) for root in roots]
    contours = [
        branch.points for (label, branches) in trees if label == :soma for
        branch in branches if !isempty(branch.points)
    ]
    length(contours) <= 1 || throw(ArgumentError("ASC supports one CellBody contour"))
    sections = Section[]
    parent = nothing
    if !isempty(contours)
        soma_points = asc_soma_points(only(contours))
        if length(soma_points) >= 2
            parent = :soma_0
            push!(sections, Section(parent; label = :soma, points = soma_points, nseg, Ra, cm))
        end
    end
    counters = Dict(:axon => 0, :dend => 0, :apic => 0)
    properties = (; nseg, Ra, cm)
    for (label, branches) in trees
        haskey(counters, label) || continue
        for branch in branches
            append_asc_branch!(sections, counters, branch, label, parent, nothing,
                parent === nothing ? 1.0 : 0.5, properties)
        end
    end
    return Morphology(sections)
end

# Neurolucida parsing and contours.

struct AscList
    items::Vector{Union{Float64, String, AscList}}
end

struct AscBranch
    points::Vector{Point3D}
    children::Vector{AscBranch}
end

function parse_asc(source::String, filename::AbstractString)
    pattern = r";[^\n]*|\"[^\"]*\"|[()|<>,]|[^\s()|<>,;]+"
    tokens = String[]
    lines = Int[]
    line = 1
    previous = firstindex(source)
    for matched in eachmatch(pattern, source)
        line += count(==('\n'), SubString(source, previous, prevind(source, matched.offset)))
        previous = matched.offset
        token = String(matched.match)
        startswith(token, ';') && continue
        push!(tokens, token)
        push!(lines, line)
    end
    position = Ref(1)
    roots = AscList[]
    while position[] <= length(tokens)
        if tokens[position[]] == "("
            push!(roots, parse_asc_expression!(tokens, lines, position, filename))
        else
            position[] += 1
        end
    end
    return roots
end

function parse_asc_expression!(tokens, lines, position, filename)
    items = Union{Float64, String, AscList}[]
    start = position[]
    position[] += 1
    while position[] <= length(tokens)
        token = tokens[position[]]
        if token == ")"
            position[] += 1
            return AscList(items)
        elseif token == "("
            push!(items, parse_asc_expression!(tokens, lines, position, filename))
        elseif token == "<"
            while position[] <= length(tokens) && tokens[position[]] != ">"
                position[] += 1
            end
            position[] += 1
        else
            number = tryparse(Float64, token)
            if number !== nothing
                isfinite(number) || throw(
                    ArgumentError("$filename:$(lines[position[]]): non-finite ASC coordinate"),
                )
                push!(items, number)
            elseif startswith(token, '"')
                push!(
                    items,
                    token[nextind(token, firstindex(token)):prevind(token, lastindex(token))],
                )
            elseif token != ","
                push!(items, token)
            end
            position[] += 1
        end
    end
    throw(ArgumentError("$filename:$(lines[start]): unclosed ASC expression"))
end

function asc_label(value)
    value isa String || return :unknown
    normalized = replace(uppercase(value), r"\s+" => "")
    return normalized == "CELLBODY" ? :soma :
           normalized == "AXON" ? :axon :
           normalized == "DENDRITE" ? :dend : normalized == "APICAL" ? :apic : :unknown
end

function asc_tree_label(root::AscList)
    label = :unknown
    for item in root.items
        candidate = asc_label(item)
        if item isa AscList && !isempty(item.items)
            candidate = asc_label(first(item.items))
        end
        candidate != :unknown && (label = candidate)
    end
    return label
end

function asc_branches(items)
    branches = [AscBranch(Point3D[], AscBranch[])]
    for item in items
        if item == "|"
            push!(branches, AscBranch(Point3D[], AscBranch[]))
        elseif item isa AscList && !isempty(item.items)
            if first(item.items) isa Float64
                length(item.items) >= 3 && all(x -> x isa Float64, view(item.items, 1:3)) ||
                    throw(ArgumentError("ASC point requires three coordinates"))
                diameter =
                    length(item.items) >= 4 && item.items[4] isa Float64 ? abs(item.items[4]) : 1.0
                diameter <= 1e-6 && (diameter = 1.0)
                push!(
                    last(branches).points,
                    Point3D(item.items[1], item.items[2], item.items[3], diameter),
                )
            elseif first(item.items) isa AscList
                append!(last(branches).children, asc_branches(item.items))
            end
        end
    end
    return filter(branch -> !isempty(branch.points) || !isempty(branch.children), branches)
end

function interpolate_samples(x, y, points)
    return map(points) do point
        point <= first(x) && return first(y)
        point >= last(x) && return last(y)
        right = searchsortedfirst(x, point)
        left = right - 1
        fraction = (point - x[left]) / (x[right] - x[left])
        y[left] + fraction * (y[right] - y[left])
    end
end

"""Match MIND_Sim's contour-centroid soma construction, with FP64 input samples."""
function asc_soma_points(contour::Vector{Point3D})
    length(contour) >= 3 || return Point3D[]
    arcs = arc_lengths(contour)
    last(arcs) > 1e-12 || return Point3D[]
    sampled_arcs = range(0.0, last(arcs); length = 101)
    sampled = hcat(
        [
            interpolate_samples(arcs, getfield.(contour, field), sampled_arcs) for
            field in (:x, :y, :z)
        ]...,
    )
    center = vec(sum(sampled; dims = 1)) ./ size(sampled, 1)
    centered = sampled .- transpose(center)
    axes = eigen(Symmetric(transpose(centered) * centered))
    major = axes.vectors[:, 3]
    major[argmax(abs.(major))] < 0.0 && (major .*= -1.0)
    minor = axes.vectors[:, 2]
    minor[3] = 0.0
    if norm(minor) < 1e-6
        minor = [-major[2], major[1], 0.0]
        norm(minor) < 1e-12 && (minor = [1.0, 0.0, 0.0])
    end
    minor ./= norm(minor)
    longitudinal, radial = centered * major, centered * minor
    shift = 1 - argmax(longitudinal)
    longitudinal, radial = circshift(longitudinal, shift), circshift(radial, shift)
    split = argmin(longitudinal)
    1 < split < length(longitudinal) || return Point3D[]
    x1, y1 = monotone_contour(reverse(longitudinal[1:(split - 1)]), reverse(radial[1:(split - 1)]))
    x2, y2 = monotone_contour(longitudinal[split:end], radial[split:end])
    min(length(x1), length(x2)) >= 2 || return Point3D[]
    merged = sort!([x1; x2])
    merged[end - 1] > merged[2] || return Point3D[]
    coordinates = range(merged[2], merged[end - 1]; length = 21)
    diameters =
        abs.(interpolate_samples(x1, y1, coordinates) .- interpolate_samples(x2, y2, coordinates))
    diameters[1] = 0.5 * (diameters[1] + diameters[2])
    diameters[end] = 0.5 * (diameters[end] + diameters[end - 1])
    return [
        Point3D((center .+ major .* coordinate)..., diameter > 1e-6 ? diameter : 1.0) for
        (coordinate, diameter) in zip(coordinates, diameters)
    ]
end

function monotone_contour(x, y)
    keep = [1]
    for index in 2:length(x)
        x[index] > x[last(keep)] && push!(keep, index)
    end
    return x[keep], y[keep]
end

function append_asc_branch!(sections, counters, branch, label, parent, terminal, parent_x, properties)
    (; nseg, Ra, cm) = properties
    points = copy(branch.points)
    current_terminal = isempty(points) ? terminal : last(points)
    if terminal !== nothing && !isempty(points)
        first_point = first(points)
        if (terminal.x, terminal.y, terminal.z) != (first_point.x, first_point.y, first_point.z)
            pushfirst!(
                points,
                Point3D(terminal.x, terminal.y, terminal.z, first_point.diameter),
            )
        end
    end
    if !isempty(points)
        if length(points) == 1
            point = only(points)
            points = [
                Point3D(point.x - 0.5 * point.diameter, point.y, point.z, point.diameter),
                point,
                Point3D(point.x + 0.5 * point.diameter, point.y, point.z, point.diameter),
            ]
        end
        name = Symbol(label, :_, counters[label])
        counters[label] += 1
        push!(sections, Section(name; label, parent, parent_x, points, nseg, Ra, cm))
        parent, parent_x = name, 1.0
    end
    for child in branch.children
        append_asc_branch!(sections, counters, child, label, parent, current_terminal, parent_x, properties)
    end
end

# Recording declarations and results.

# Shared by a result and its submitted requests; holds neither model nor samples.
mutable struct RecordingIdentity end

"""A sampling request. After mind.run, result[request] contains the times and values."""
mutable struct Record
    const selection::VariableSelection
    const name::String
    result_identity::Union{Nothing, RecordingIdentity}
end

Base.propertynames(::Record, private::Bool = false) = private ? fieldnames(Record) : (:name,)

"""Record a MOD GLOBAL or all registered spike sources in the declared simulation."""
function record(field::Union{Symbol, AbstractString}; name = nothing)
    return select_record(declarations[].micro.runtime, field; name)
end

function record(mechanism::Union{Symbol, AbstractString, CompiledMechanism}, field::Union{Symbol, AbstractString}; name = nothing, index::Integer = 1)
    return select_record(declarations[].micro.runtime, mechanism, field; name, index)
end

"""Record a field with `object.record(:field)` or emitted events with `source.record()`.

Pass the request to `mind.run`. Read `result[request].times` and `result[request].values`.
Index the owner (for example `point[:g]`) to bind a POINTER or watch a threshold.
"""
function select_record(target, names...; name = nothing, kwargs...)
    require_declaration()
    fields = map(field -> field isa AbstractString ? Symbol(field) : field, names)
    selection = if isempty(fields) && target isa Union{SpikeSource, PointProcess}
        isempty(kwargs) || throw(ArgumentError("event records accept only the name keyword"))
        source = target isa PointProcess ? SpikeSource(target.model, event_source_index(target)) : target
        VariableSelection(spike_variable, source.model, (source,), NamedTuple())
    elseif target isa ModelRuntime && fields == (:spike,)
        VariableSelection(spike_variable, target, (), NamedTuple())
    else
        select_variable(target, fields...; kwargs...)
    end
    label = name === nothing ? "" : String(name)
    return Record(selection, isempty(label) ? variable_name(selection) : label, nothing)
end

function variable_name(selection::VariableSelection)
    arguments, keywords = selection.arguments, selection.keywords
    resolver = selection.function_
    index = get(keywords, :index, 1)
    suffix = index == 1 ? "" : "[$index]"
    if resolver === spike_variable
        isempty(arguments) && return "spikes"
        source = only(arguments)
        domain = source.model isa MicroModel ? "micro" : "macro"
        return "$domain.source[$(source.index)].spikes"
    elseif resolver === global_variable
        mechanism, field = arguments
        name = mechanism isa CompiledMechanism ? mechanism.ir.name : Symbol(mechanism)
        return "$name.$field$suffix"
    end
    target = first(arguments)
    if target isa SynapticConnection
        return "connection[$(target.index)].weight$suffix"
    elseif target isa Cell
        field = resolver == voltage_variable ? :v : last(arguments)
        mechanism = resolver == mechanism_variable ? arguments[2] : nothing
        label = mechanism === nothing ? string(field) :
            "$(mechanism isa CompiledMechanism ? mechanism.ir.name : mechanism).$field"
        return "$(target.gid).$(keywords.section)($(keywords.x)).$label$suffix"
    elseif target isa PointProcess
        return "$(target.model.points[target.index].definition.mechanism.ir.name)[$(target.index)].$(last(arguments))$suffix"
    elseif target isa ROI
        return "$(target.label).$(last(arguments))$suffix"
    elseif target isa RegionalRule
        return "$(target).$(last(arguments))$suffix"
    end
end

"""Regular sample times in milliseconds, evaluated on the simulation clock."""
struct SampleTimes <: AbstractVector{Float64}
    steps::StepRange{Int, Int}
    dt::Float64
    stride::Int
end

Base.size(times::SampleTimes) = size(times.steps)
Base.IndexStyle(::Type{SampleTimes}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(times::SampleTimes, i::Int) =
    clock_time(times.steps[i], times.dt, times.stride)

mutable struct RecordingSchedule
    const times::SampleTimes
    next::Int
end

"""Requested observations, sample grids and collected source emissions."""
struct Recording{H, S}
    requests::Vector{Record}
    spike_requests::Vector{Record}
    spike_rows::Vector{Int}
    spike_times::Vector{Float64}
    spike_sources::Vector{Int32}
    recorded_sources::S
    spike_stop::Float64
    macro_selections::BitVector
    columns::Vector{Int}
    micro_schedule::RecordingSchedule
    macro_schedule::RecordingSchedule
    context::H
end

Base.show(io::IO, variable::VariableSelection) = print(io, "Variable(", variable_name(variable), ")")

Base.show(io::IO, connection::SynapticConnection) = print(io, "Connection(", connection.index, ")")
Base.show(io::IO, source::SpikeSource) = print(io, source.model isa MicroModel ? "Micro" : "Macro",
    "Source(", source.index, ")")

"""Expose registered source handles while keeping spike trains in compact integer storage."""
struct SpikeSources <: AbstractVector{Union{SpikeSource, PointProcess}}
    model::Union{Nothing, ModelDeclaration}
    rows::Vector{Int32}
    function SpikeSources(model::ModelDeclaration, rows::Vector{Int32})
        new(isempty(rows) ? nothing : model, rows)
    end
end

Base.size(sources::SpikeSources) = size(sources.rows)
Base.IndexStyle(::Type{SpikeSources}) = IndexLinear()
Base.@propagate_inbounds function Base.getindex(sources::SpikeSources, i::Int)
    row = sources.rows[i]
    model = sources.model::ModelDeclaration
    count = length(model.micro.sources)
    if row <= count
        point = model.micro.sources[row]
        return point == 0 ? SpikeSource(model.micro, Int(row)) : PointProcess(model.micro, Int(point))
    end
    return SpikeSource(model.macro_model::MacroModel, Int(row) - count)
end

const RecordedTrace = NamedTuple{(:times, :values), Tuple{SampleTimes, Vector{Float64}}}
const RecordedEvents = NamedTuple{(:times, :values), Tuple{Vector{Float64}, SpikeSources}}

"""Use result[request] or result[name] for any recording. The result contains
`times` in milliseconds and `values` (samples or the sources of spike events).
"""
struct SimulationResult
    records::Dict{String, Union{RecordedTrace, RecordedEvents}}
    identity::RecordingIdentity
end

Base.getindex(result::SimulationResult, name::AbstractString) = result.records[name]
function Base.getindex(result::SimulationResult, request::Record)
    request.result_identity === result.identity || throw(KeyError(request.name))
    return result[request.name]
end

function collect_result(recording::Recording, model::ModelDeclaration)
    flush_recording_buffer!(recording.context.micro_records)
    flush_recording_buffer!(recording.context.macro_records)
    values = (recording.context.micro_records.values, recording.context.macro_records.values)
    times = (recording.micro_schedule.times, recording.macro_schedule.times)
    records = Dict{String, Union{RecordedTrace, RecordedEvents}}()
    transferred = map(rows -> falses(length(rows)), values)
    for (index, request) in enumerate(recording.requests)
        name = request.name
        row = recording.columns[index]
        domain = recording.macro_selections[index] ? 2 : 1
        trace = values[domain][row]
        records[name] = (times = times[domain], values = transferred[domain][row] ? copy(trace) : trace)
        transferred[domain][row] = true
    end
    if !isempty(recording.spike_requests)
        spike_times, indices = recording.spike_times, recording.spike_sources
        selected = Dict(row => Int[] for row in recording.spike_rows if row != 0)
        sort!(TimedIndices(spike_times, indices); alg = MergeSort)
        if !isempty(selected)
            for (position, source) in pairs(indices)
                positions = get(selected, Int(source), nothing)
                positions === nothing || push!(positions, position)
            end
        end
        all_spikes_available = true
        for (request, source) in zip(recording.spike_requests, recording.spike_rows)
            if source == 0 && all_spikes_available
                records[request.name] = (times = spike_times, values = SpikeSources(model, indices))
                all_spikes_available = false
            else
                positions = source == 0 ? (:) : selected[source]
                records[request.name] = (times = spike_times[positions], values = SpikeSources(model, indices[positions]))
            end
        end
    end
    identity = RecordingIdentity()
    for request in Iterators.flatten((recording.requests, recording.spike_requests))
        request.result_identity = identity
    end
    return SimulationResult(records, identity)
end
