"""DHS rounds packed by warp, with each lane's active-round count cached."""
struct DHSSchedule
    warp_offsets::Vector{Int32}
    round_offsets::Vector{Int32}
    lane_rounds::Vector{Int32}
end

struct SourceDetector
    source::Int
    variable::VariableRef
    threshold_setting::Tuple{Int, Float64}
end

struct MicroLayout
    geometry::CableGeometry
    voltage::Vector{Float64}
    cable::DHSSchedule
    locations::Vector{CellLocations}
    groups::Vector{MechanismLayout}
    point_group::IndexColumn
    point_row::IndexColumn
    detectors::Vector{SourceDetector}
    source_targets::IndexColumn
    fanout::SourceFanout
    edge_targets::IndexColumn
    edge_delays::ValueColumn{Float64}
    edge_weights::ConnectionWeights
    ion_names::Vector{Symbol}
    ion_locations::IonLocations
    ion_nodes::Vector{Int32}
    ion_species::ValueColumn{Int32}
    ion_data::InitialValues
    ion_valences::Vector{Float64}
    ion_styles::Vector{UInt8}
    ion_initial_concentrations::Matrix{Float64}
    pattern_inputs::InputSchedule
end

# Pack cells, mechanisms and connections.

"""Pack morphology and mechanism storage in DHS warp/round/lane order."""
function pack_micro(model::MicroModel, inputs::Vector{MicroInputBinding})
    layouts = [population.morphology.layout for population in model.populations]
    morphology_cells = [Int[] for _ in layouts]
    for (index, cell) in enumerate(model.cells)
        push!(morphology_cells[cell.population], index)
    end
    total = 0
    for index in eachindex(layouts)
        nodes = Base.checked_mul(length(layouts[index].parent), length(morphology_cells[index]))
        total = Base.checked_add(total, nodes)
    end
    total < typemax(Int32) || throw(ArgumentError("packed node count exceeds Int32 range"))
    node_order, warp_offsets, round_offsets, lane_rounds =
        dhs_permutation(layouts, morphology_cells, 16, total)
    permutation = invperm(node_order)
    logical_nodes, logical_total = node_order, UInt64(total)

    # Cells share cable geometry and own their initial voltages.
    voltage = Vector{Float64}(undef, total)
    locations = Vector{CellLocations}(undef, length(model.cells))
    active_layouts, diagonals = MorphologyLayout[], Vector{Float64}[]
    templates, offsets, counts = Int32[], Int32[], Int32[]
    template_indices = IdDict{MorphologyLayout, Int32}()
    offset = 0
    for morphology_index in eachindex(layouts)
        layout = layouts[morphology_index]
        cells = morphology_cells[morphology_index]
        count = length(cells)
        count == 0 && continue
        push!(offsets, Int32(offset))
        push!(counts, Int32(count))
        template = get(template_indices, layout, Int32(0))
        if template == 0
            push!(active_layouts, layout)
            diagonal = zeros(Float64, length(layout.parent))
            for node in eachindex(layout.parent)
                ancestor = layout.parent[node]
                ancestor == 0 && continue
                diagonal[node] += layout.axial_conductance[node]
                diagonal[ancestor] += layout.axial_conductance[node]
            end
            push!(diagonals, diagonal)
            template = Int32(length(active_layouts))
            template_indices[layout] = template
        end
        push!(templates, template)
        for (lane, cell_index) in enumerate(cells)
            locations[cell_index] = CellLocations(layout.section_nodes, layout.section_starts,
                permutation, offset, count, lane)
            for node in eachindex(layout.parent)
                index = permutation[offset + (node - 1) * count + lane]
                voltage[index] = model.cells[cell_index].voltage
            end
            # Assign section endpoints in declaration order, including reversed sections.
            for (section, value) in model.cells[cell_index].section_voltages
                voltage[locations[cell_index][section]] .= value
                voltage[location_node(locations[cell_index], section, 0.0)] = value
            end
        end
        offset += length(layout.parent) * count
    end
    geometry = CableGeometry(active_layouts, diagonals, templates, offsets, counts, node_order, permutation)
    groups = MechanismRows[]
    group_indices = Dict{String, Int}()
    row_counts = Dict{String, Int}()
    for cell in model.cells
        layout = layouts[cell.population]
        for binding in cell.bindings
            definition = binding.definition
            nodes = sum(length(layout.section_nodes[section]) - 1 for section in definition.sections)
            digest = definition.mechanism.ir.source_digest
            row_counts[digest] = get(row_counts, digest, 0) + nodes
        end
    end
    for point in model.points
        definition = point.definition
        ir = definition.mechanism.ir
        ir.kind == :artificial && isempty(ir.fields) && isempty(ir.blocks) &&
            isempty(definition.parameters.fields) && continue
        digest = ir.source_digest
        row_counts[digest] = get(row_counts, digest, 0) + 1
    end
    for (cell_index, cell) in enumerate(model.cells)
        for binding in cell.bindings
            definition = binding.definition
            group = groups[mechanism_group!(groups, group_indices, row_counts, definition.mechanism)]
            for section in definition.sections
                nodes = locations[cell_index][section]
                for segment in 1:(length(nodes) - 1)
                    push!(group.nodes, nodes[segment])
                end
            end
        end
    end
    point_count = length(model.points)
    point_group, point_row = IndexColumn(point_count), IndexColumn(point_count)
    for (index, point) in enumerate(model.points)
        definition = point.definition
        ir = definition.mechanism.ir
        if ir.kind == :artificial && isempty(ir.fields) && isempty(ir.blocks) &&
           isempty(definition.parameters.fields)
            point_group[index], point_row[index] = 0, 0
            continue
        end
        group_index = mechanism_group!(groups, group_indices, row_counts, point.definition.mechanism)
        group = groups[group_index]
        node =
            point.definition.mechanism.ir.kind == :artificial ? Int32(0) :
            location_node(locations[point.cell], point.definition.section, point.definition.x)
        push!(group.nodes, node)
        push!(group.targets, Int32(index))
        point_group[index], point_row[index] = group_index, length(group.nodes)
    end
    # Stable cable ordering preserves ties and logical RNG identities.
    for group in groups
        ordered = serial_instances(group.mechanism.ir) || group.mechanism.ir.kind == :artificial
        count = length(group.nodes)
        group.mechanism.ir.kind == :density && (group.targets = ConstantIndices(Int32(0), count))
        group.owners = ConstantIndices(Int32(0), count)
        identities = MechanismIdentifiers(logical_nodes, group.nodes, group.targets, logical_total)
        sort_keys = ordered ? identities : group.nodes
        if issorted(sort_keys)
            group.physical_rows = 1:count
        else
            order = sortperm(sort_keys)
            group.physical_rows = invperm(order)
            reorder_locations!(group.nodes, group.targets, order)
        end
        group.logical_ids = identities
        group.values = InitialValues(group.defaults, count)
    end
    # Evaluate callbacks once in cell, binding, section and segment order.
    cursors = zeros(Int, length(groups))
    ion_assignments = Dict{Tuple{Int32, Symbol, Int}, Tuple{Int, Float64}}()
    for (cell_index, cell) in enumerate(model.cells)
        for binding in cell.bindings
            definition = binding.definition
            index = group_indices[definition.mechanism.ir.source_digest]
            group = groups[index]
            parameters = bind_instance_parameters(binding)
            orders = definition.parameters.ion_order
            cursors[index] = fill_density_binding!(
                group.values,
                group.physical_rows,
                cursors[index],
                parameters,
                cell,
                model.populations[cell.population],
                definition.sections,
                ion_assignments, orders === nothing ? 0 : orders[binding.row], locations[cell_index],
            )
        end
    end
    reference_point_parameters!(groups, group_indices, model.points)
    point_ions = Set{Tuple{Int, Symbol, Symbol}}()
    for (index, point) in enumerate(model.points)
        group_index = point_group[index]
        group_index == 0 && continue
        group = groups[group_index]
        if group.mechanism.ir.kind == :point
            for ion in group.mechanism.ir.ions
                push!(point_ions, (point.cell, point.definition.section, ion.name))
            end
        end
        logical_row = point_row[index]
        physical_row = group.physical_rows[logical_row]
        apply_point_parameters!(
            group.values,
            physical_row,
            InstanceParameterRow(point.definition.parameters, point.row), ion_assignments, group.nodes[physical_row];
            location = point_location(model, point),
        )
        point_row[index] = physical_row
    end
    for group in groups
        isempty(group.overrides) && (group.physical_rows = 1:0)
    end
    prepare_inputs!(model.pattern_inputs)
    source_count = length(model.sources)
    total_sources = Base.checked_add(source_count, length(inputs))
    source_targets = model.sources
    if !isempty(inputs)
        source_targets = IndexColumn()
        append!(source_targets, model.sources)
        for index in eachindex(inputs)
            push!(source_targets, point_count + index)
        end
    end
    connections = model.connections
    fanout = SourceFanout(connections.sources, connections.arena, source_count, total_sources)
    edge_weights = initial_connection_weights(model, groups, point_group)
    ion_defaults = copy(model.runtime.ions)
    ion_declarations = [ion for group in groups for ion in group.mechanism.ir.ions]
    needed_ions = Set(ion.name for ion in ion_declarations)
    # A loaded MOD may supply VALENCE even when another mechanism is the only
    # user of that species in this model, matching NEURON's ion registration.
    used_mechanisms = Set(group.mechanism.ir.source_digest for group in groups)
    for compiled in values(LOADED_MODS)
        compiled.ir.source_digest in used_mechanisms && continue
        for ion in compiled.ir.ions
            ion.name in needed_ions && push!(ion_declarations, ion)
        end
    end
    for declaration in ion_declarations
        declaration.valence === nothing && continue
        prior = get(ion_defaults, declaration.name, nothing)
        if prior === nothing
            ion_defaults[declaration.name] = IonSpecies(valence = declaration.valence)
        elseif prior.valence === nothing
            ion_defaults[declaration.name] = IonSpecies(; valence = declaration.valence, prior.internal, prior.external)
        elseif prior.valence != declaration.valence
            throw(ArgumentError("inconsistent valence for ion $(declaration.name)"))
        end
    end
    for name in needed_ions
        haskey(ion_defaults, name) && ion_defaults[name].valence !== nothing ||
            throw(ArgumentError("USEION $name needs a registered valence"))
    end
    ion_names = sort!(collect(needed_ions))
    # Allocate required (compartment, species) pairs. Species-major rows follow
    # cable order for coalesced channel reads and current accumulation.
    ion_blocks = Dict{Tuple{Int32, Symbol}, Tuple{Int, UInt64}}()
    for group in groups, ion in group.mechanism.ir.ions, node in group.nodes
        node != 0 && include_ion_node!(ion_blocks, node, ion.name)
    end
    # NEURON need_memb installs a point process's required ion throughout its
    # section, so later density insertion shares the same ion instances.
    for (cell, section, name) in point_ions
        nodes = locations[cell][section]
        for node in view(nodes, 1:(length(nodes) - 1))
            include_ion_node!(ion_blocks, node, name)
        end
    end
    blocks = sort!(collect(keys(ion_blocks)); by = block -> (last(block), first(block)))
    ion_count = sum(block -> count_ones(last(block)), values(ion_blocks); init = 0)
    ion_locations = IonLocations(ion_blocks, ion_count)
    ion_nodes = Vector{Int32}(undef, ion_count)
    ion_species = ValueColumn{Int32}(ion_count, Int32(0))
    ion_data = InitialValues(zeros(Float64, 5), ion_count)
    ion_styles = Vector{UInt8}(undef, ion_count)
    valences = Float64[ion_defaults[name].valence for name in ion_names]
    initial_concentrations = zeros(Float64, 2, length(ion_names))
    row, cursor = 1, 1
    for (index, name) in enumerate(ion_names)
        ion = ion_defaults[name]
        initial_concentrations[1, index] = ion.internal
        initial_concentrations[2, index] = ion.external
        local_defaults = get(ION_ALLOCATION, name, (internal = 1.0, external = 1.0, reversal = 0.0))
        first_row = row
        while cursor <= length(blocks) && blocks[cursor][2] == name
            block = blocks[cursor][1]
            _, mask = ion_blocks[(block, name)]
            ion_blocks[(block, name)] = (row, mask)
            while mask != 0
                bit = trailing_zeros(mask)
                ion_nodes[row] = Int32(64Int(block) + bit + 1)
                ion_styles[row] = 0
                row += 1
                mask &= mask - UInt64(1)
            end
            cursor += 1
        end
        fill!(view(ion_species, first_row:(row - 1)), Int32(index))
        fill!(view(ion_data.columns[1], first_row:(row - 1)), local_defaults.reversal)
        fill!(view(ion_data.columns[2], first_row:(row - 1)), local_defaults.internal)
        fill!(view(ion_data.columns[3], first_row:(row - 1)), local_defaults.external)
    end
    for ((node, name, column), (_, value)) in ion_assignments
        row = ion_locations[(node, name)]
        ion_data[row, column] = value
    end
    plans = [finish_group(group; ion_locations) for group in groups]
    concentration_owners = Dict{Tuple{Int32, Symbol}, Tuple{Int, UInt64}}()
    for group in plans
        ir = group.mechanism.ir
        for (slot, ion) in enumerate(ir.ions)
            concentrations = (Symbol(ion.name, :i), Symbol(ion.name, :o))
            read_concentration = any(name -> name in ion.reads, concentrations)
            written = filter(name -> name in ion.writes, concentrations)
            concentration_style = !isempty(written) ? 3 : read_concentration ? 1 : 0
            reversal = Symbol(:e, ion.name)
            reversal_style = reversal in ion.writes ? 3 : reversal in ion.reads ? 1 : 0
            for (instance, node) in enumerate(group.nodes)
                node == 0 && continue
                row = group.ion_rows[instance, slot]
                ion_styles[row] =
                    promote_ion_style(ion_styles[row], concentration_style, reversal_style)
                for name in written
                    if include_ion_node!(concentration_owners, node, name)
                        @warn "multiple mechanisms write the same ion concentration" ion = name node = node maxlog = 1
                    end
                end
            end
        end
    end
    cable = DHSSchedule(warp_offsets, round_offsets, lane_rounds)
    return MicroLayout(
        geometry,
        voltage,
        cable,
        locations,
        plans,
        point_group,
        point_row,
        SourceDetector[],
        source_targets,
        fanout,
        connections.targets,
        connections.delays,
        edge_weights,
        ion_names,
        ion_locations,
        ion_nodes,
        ion_species,
        ion_data,
        valences,
        ion_styles,
        initial_concentrations,
        model.pattern_inputs,
    )
end
