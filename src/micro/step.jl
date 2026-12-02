# Micro time step.

"""Advance events, membrane voltage, mechanism state and recordings by one micro step."""
function advance_micro!(state::SimulationState; record_sample::Bool = true)
    # Deliver events through the midpoint before evaluating membrane currents.
    time = micro_time(state)
    dt = state.layout.configuration.dt_micro
    detect_spikes!(state, time)
    flush_spikes!(state)
    deliver_events!(state, time + 0.5 * dt)
    execute_micro_graph!(state)
    # The next threshold check follows any writes at the macro boundary.
    state.model.step_micro += 1
    record_sample && record_micro!(state.model.recording, state)
    # NEURON records first, then delivers the second half-step through the
    # completed boundary. Such receives must precede the next threshold check.
    deliver_events!(state, micro_time(state))
    return nothing
end

"""Evaluate currents, solve the cable equation and advance state in one GPU graph."""
function advance_membrane!(state::SimulationState, launch::F) where {F}
    times = state.context.resources[:micro_times]
    micro_currents!(state, times.current, launch)
    solve_membrane!(state, launch)
    execute_phase!(state, state.context.resources[:advance_phase], Val(:advance), times.advance, launch)
    return nothing
end

"""Assemble and solve the cable system, including second-order ion corrections."""
function solve_membrane!(state::SimulationState, launch::F) where {F}
    secondorder = state.layout.configuration.secondorder
    launch(
        assemble_cable_kernel!,
        length(state.model.voltage),
        state.context.diagonal,
        state.context.rhs,
        state.model.voltage,
        state.context.capacitive_diagonal,
        state.model.parent,
        state.model.axial,
        state.context.resources[:axial_diagonal],
    )

    cable = state.context.resources[:cable]
    warps = length(cable.warp_offsets) - 1
    if warps > 0
        threads = cable.threads
        launch(
            solve_dhs_kernel!,
            32 * warps,
            state.context.diagonal,
            state.context.rhs,
            state.model.parent,
            state.model.axial,
            cable.warp_offsets,
            cable.round_offsets,
            cable.lane_rounds,
            state.context.errors;
            threads,
        )
    end
    launch(
        update_voltage_kernel!,
        max(length(state.model.voltage), secondorder == 2 ? size(state.model.ions, 1) : 0),
        state.model.voltage,
        state.context.rhs,
        state.model.ions,
        state.context.resources[:ion_nodes],
        Val(secondorder),
    )
    return nothing
end

# Micro currents, event delivery and stream execution.

function micro_currents!(state::SimulationState, time, launch::F) where {F}
    clock = time isa PhaseTime ? time.step : nothing
    launch(
        prepare_currents_kernel!,
        max(length(state.model.voltage), size(state.model.ions, 1), clock === nothing ? 0 : 1),
        state.model.ions,
        state.context.resources[:ion_valences],
        state.context.resources[:ion_species],
        state.context.resources[:ion_styles],
        Val(state.layout.configuration.celsius),
        state.context.rhs,
        state.context.diagonal,
        Val(false),
        clock,
    )
    execute_phase!(state, state.context.resources[:current_phase], Val(:current), time, launch)
    return nothing
end

# GPU stages for micro dynamics and cross-scale execution.

function mechanism_currents!(
    group::MechanismState,
    state::SimulationState,
    time,
    launch::F;
    stream = CUDACore.stream(),
) where {F}
    ir = group.mechanism.ir
    count = size(group.data, 1)
    launch(
        mechanism_current_kernel!,
        group.context.inputs.serial isa Val{true} ? min(1, count) : count,
        group.mechanism.current!,
        group.data,
        group.context.phases.context,
        time,
        state.context.rhs,
        state.context.diagonal,
        group.context.phases.current_fields,
        group.context.phases.electrode_fields,
        group.ion_reads,
        group.ion_writes,
        state.model.ions,
        Val(ir.kind == :density);
        stream,
        threads = group.context.phases.threads,
    )
    return nothing
end

function advance_mechanism!(
    group::MechanismState,
    state::SimulationState,
    time,
    launch::F;
    stream = CUDACore.stream(),
) where {F}
    count = size(group.data, 1)
    launch(
        advance_mechanism_kernel!,
        group.context.inputs.serial isa Val{true} ? min(1, count) : count,
        group.mechanism.advance!,
        group.data,
        group.context.phases.context,
        time,
        state.model.ions,
        group.ion_reads,
        group.ion_writes;
        stream,
        threads = group.context.phases.threads,
    )
    return nothing
end

function launch_phase_job!(state, job::PhaseJob, ::Val{:current}, time, stream, launch::F) where {F}
    if job.density
        density = state.context.resources[:density_current][job.index]
        launch(
            density_kernel!,
            density.blocks * density.threads,
            density.operations,
            density.block_offsets,
            state.model.ions,
            time,
            (; rhs = state.context.rhs, diagonal = state.context.diagonal);
            stream,
            threads = density.threads,
        )
    else
        mechanism_currents!(state.context.resources[:separate_current][job.index], state, time, launch; stream)
    end
    return nothing
end

function launch_phase_job!(state, job::PhaseJob, ::Val{:advance}, time, stream, launch::F) where {F}
    if job.density
        density = state.context.resources[:density_advance][job.index]
        launch(
            density_kernel!,
            density.blocks * density.threads,
            density.operations,
            density.block_offsets,
            state.model.ions,
            time,
            nothing;
            stream,
            threads = density.threads,
        )
    else
        advance_mechanism!(state.context.resources[:separate_advance][job.index], state, time, launch; stream)
    end
    return nothing
end

function detect_spikes!(state, time)
    count = length(state.model.source_above)
    count == 0 && return nothing
    launch_owned_kernel!(
        detect_spikes_kernel!,
        count,
        state.context.resources[:detectors],
        state.model.source_above,
        state.context.outbox,
        time + 1.0e-10;
        feedback = state,
    )
    return nothing
end

function detect_spikes_kernel!(detectors, above, outbox, time)
    detector = Int64(blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    detector > length(above) && return nothing
    @inbounds begin
        bank_id = CUDACore.unsafe_cached_load(pointer(detectors.bank_ids), detector, Val(4))
        index = CUDACore.unsafe_cached_load(pointer(detectors.indices), detector, Val(8))
        threshold = CUDACore.unsafe_cached_load(pointer(detectors.thresholds), detector, Val(8))
        bank = cached_pointer(pointer(detectors.banks), bank_id)
        current = unsafe_load(bank, index, Val(8)) > threshold
        if current && !above[detector]
            first = CUDACore.unsafe_cached_load(pointer(detectors.offsets), detector, Val(4))
            last = CUDACore.unsafe_cached_load(pointer(detectors.offsets), detector + 1, Val(4))
            for index in first:(last - 1)
                source = CUDACore.unsafe_cached_load(pointer(detectors.sources), index, Val(4))
                emit_event!(outbox, ScheduledEvent(time, 0.0, 0, 0, -Int32(source)))
            end
        end
        above[detector] = current
    end
    return nothing
end

# Generated mechanism and ion kernels.

"""Accumulate FP64 sums with CUDA atomicAdd's device-scope relaxed ordering.

Numerical consumers wait at warp barriers or stream joins. These sums do not
publish unrelated data; event publication uses system-scope ordering.
"""
@inline function atomic_sum!(address::Core.LLVMPtr{Float64, CUDACore.AS.Global}, value::Float64)
    Base.llvmcall(
        """
        %previous = atomicrmw fadd ptr addrspace(1) %0, double %1 syncscope("device") monotonic
        ret void
        """,
        Cvoid,
        Tuple{Core.LLVMPtr{Float64, CUDACore.AS.Global}, Float64},
        address,
        value,
    )
    return nothing
end

@inline function receive_ions!(data, row, context, ::Val{Publish}) where {Publish}
    node = context.nodes[row]
    node == 0 && return nothing
    for (field, column, slot, state) in context.ion_events
        ion_row = context.ion_rows[row, slot]
        if Publish
            state && (context.ions[ion_row, column] = data[row, field])
        else
            data[row, field] = context.ions[ion_row, column]
        end
    end
    return nothing
end

@inline function load_ions!(row, data, rows, ions, ::Val{Bindings}) where {Bindings}
    @inbounds for (field, column, slot) in Bindings
        ion_row = rows[row, slot]
        ion_row != 0 && (data[row, field] = ions[ion_row, column])
    end
    return nothing
end

@inline function store_ions!(row, data, rows, ions, ::Val{Bindings}) where {Bindings}
    @inbounds for (field, column, slot) in Bindings
        ion_row = rows[row, slot]
        if ion_row != 0 && column != 4
            ions[ion_row, column] = data[row, field]
        end
    end
    return nothing
end

function mechanism_current_kernel!(
    function_::F,
    data,
    context,
    time,
    rhs,
    diagonal,
    current_fields,
    electrode_fields,
    ion_reads,
    ion_writes,
    ions,
    density::Val{Density},
) where {F, Density}
    context = context_at(context; t = phase_time(time))
    for row in instance_indices(size(data, 1), context.serial)
        mechanism_current_instance!(
            function_,
            row,
            data,
            context,
            rhs,
            diagonal,
            current_fields,
            electrode_fields,
            ion_reads,
            ion_writes,
            ions,
            density,
        )
    end
    return nothing
end

@inline function mechanism_current_instance!(
    function_::F,
    row,
    data,
    context,
    rhs,
    diagonal,
    ::Val{CurrentFields},
    ::Val{ElectrodeFields},
    ::Val{Reads},
    ::Val{Writes},
    ions,
    ::Val{Density},
) where {F, CurrentFields, ElectrodeFields, Reads, Writes, Density}
    node = @inbounds context.nodes[row]
    node == 0 && return nothing
    @inbounds for (field, column, slot) in Reads
        data[row, field] = ions[context.ion_rows[row, slot], column]
    end
    voltage = @inbounds context.voltage[node]
    function_(data, row, context_at(context; voltage_probe = voltage + 0.001), 0.0, 0.0)
    shifted_ions =
        ntuple(index -> @inbounds(data[row, CurrentFields[index]]), Val(length(CurrentFields)))
    shifted = 0.0
    @inbounds for field in CurrentFields
        shifted += data[row, field]
    end
    @inbounds for field in ElectrodeFields
        shifted += data[row, field]
    end
    function_(data, row, context_at(context; voltage_probe = voltage), 0.0, 0.0)
    value = 0.0
    @inbounds for field in CurrentFields
        value += data[row, field]
    end
    @inbounds for field in ElectrodeFields
        value += data[row, field]
    end
    scale = Density ? (@inbounds context.area[node]) * 0.01 : 1.0
    # NEURON marks the complete mechanism as an electrode current, including
    # other currents it declares. Ion accumulation below retains its own sign.
    isempty(ElectrodeFields) || (scale = -scale)
    atomic_sum!(pointer(rhs, node), -scale * value)
    atomic_sum!(pointer(diagonal, node), scale * (shifted - value) / 0.001)
    @inbounds for (field, column, slot) in Writes
        ion_row = context.ion_rows[row, slot]
        if column == 4
            ion_scale = Density ? 1.0 : 100.0 / context.area[node]
            linear = ion_row + (column - 1) * size(ions, 1)
            value = ion_scale * data[row, field]
            atomic_sum!(pointer(ions, linear), value)
            for component in eachindex(CurrentFields)
                CurrentFields[component] == field || continue
                derivative = ion_scale * (shifted_ions[component] - data[row, field]) / 0.001
                offset = ion_row + column * size(ions, 1)
                atomic_sum!(pointer(ions, offset), derivative)
            end
        else
            ions[ion_row, column] = data[row, field]
        end
    end
    return nothing
end

@inline function advance_mechanism_row!(function_::F, row, data, context, ions, reads, writes) where {F}
    load_ions!(row, data, context.ion_rows, ions, reads)
    function_(data, row, context, 0.0, 0.0)
    store_ions!(row, data, context.ion_rows, ions, writes)
    return nothing
end

function advance_mechanism_kernel!(function_::F, data, context, time, ions, reads, writes) where {F}
    context = if time isa Tuple
        start = phase_time(first(time))
        context_at(context; t = start, dt = phase_time(last(time)) - start)
    else
        context_at(context; t = phase_time(time))
    end
    for row in instance_indices(size(data, 1), context.serial)
        advance_mechanism_row!(function_, row, data, context, ions, reads, writes)
    end
    return nothing
end

"""Assign a thread block to one density operation. Only the current phase takes a cable system."""
@generated function density_kernel!(operations::T, block_offsets, ions, time, system::S) where {T <: Tuple, S}
    body = Expr(:block)
    for index in eachindex(T.parameters)
        push!(body.args, quote
            if blockIdx().x < block_offsets[$(index + 1)]
                operation = operations[$index]
                row = Int64(blockIdx().x - block_offsets[$index]) * blockDim().x + threadIdx().x
                row > size(operation.data, 1) && return nothing
                context = context_at(operation.context; t = t)
                if $(S === Nothing)
                    advance_mechanism_row!(operation.function_, row, operation.data, context,
                        ions, operation.ion_reads, operation.ion_writes)
                else
                    mechanism_current_instance!(operation.function_, row, operation.data, context,
                        system.rhs, system.diagonal, operation.current_fields, operation.electrode_fields,
                        operation.ion_reads, operation.ion_writes, ions, Val(true))
                end
                return nothing
            end
        end)
    end
    return quote
        t = phase_time(time)
        @inbounds $body
        return nothing
    end
end

"""Clear membrane sums and prepare contiguous ion instances before channel currents."""
function prepare_currents_kernel!(
    ions,
    valences,
    species_ids,
    styles,
    celsius,
    rhs,
    diagonal,
    ::Val{Initial} = Val(false),
    clock = nothing,
) where {Initial}
    row = Int64(blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    mask = Initial ? 0x20 : 0x40
    @inbounds begin
        # Later kernels read the clock after this preparation pass completes.
        clock !== nothing && row == 1 && (clock[1] += 1)
        if row <= length(rhs)
            rhs[row] = 0.0
            diagonal[row] = 0.0
        end
        if row <= size(ions, 1)
            ions[row, 4] = 0.0
            ions[row, 5] = 0.0
            if styles[row] & mask != 0x00
                species = species_ids[row]
                ions[row, 1] = nernst_potential(
                    ions[row, 2],
                    ions[row, 3],
                    valences[species],
                    input_value(celsius),
                )
            end
        end
    end
    return nothing
end

# Warp-scheduled DHS cable solve.

function expand_geometry_kernel!(output, input, voltage_dt::Float64)
    row = Int64(blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    row > length(input.order) && return nothing
    @inbounds begin
        original = Int64(input.order[row])
        low, high = 1, length(input.offsets)
        while low < high
            middle = low + ((high - low + 1) >> 1)
            if input.offsets[middle] < original
                low = middle
            else
                high = middle - 1
            end
        end
        offset, count = Int64(input.offsets[low]), Int64(input.counts[low])
        node, lane = divrem(original - offset - 1, count)
        source = Int64(input.template_offsets[low]) + node + 1
        parent = input.parent[source]
        output.parent[row] = parent == 0 ? Int32(0) :
            input.permutation[offset + (Int64(parent) - 1) * count + lane + 1]
        output.area[row] = input.area[source]
        output.diameter[row] = input.diameter[source]
        output.axial[row] = input.axial[source]
        output.axial_diagonal[row] = input.diagonal[source]
        output.capacitive_diagonal[row] = CUDACore.div_rn(input.capacitance[source], voltage_dt)
    end
    return nothing
end

function assemble_cable_kernel!(
    diagonal,
    rhs,
    voltage,
    capacitive_diagonal,
    parent,
    axial,
    axial_diagonal,
)
    node = Int64(blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    node > length(voltage) && return nothing
    @inbounds begin
        # Mechanisms already accumulated -I and dI/dV into the system.
        # Each diagonal has one writer; shared axial RHS additions stay atomic.
        diagonal[node] = capacitive_diagonal[node] + diagonal[node] + axial_diagonal[node]
        ancestor = parent[node]
        if ancestor != 0
            current = axial[node] * (voltage[ancestor] - voltage[node])
            atomic_sum!(pointer(rhs, node), current)
            atomic_sum!(pointer(rhs, ancestor), -current)
        end
    end
    return nothing
end

"""Apply the solved voltage increment and NEURON's optional ion-current correction."""
function update_voltage_kernel!(
    voltage,
    increments,
    ions,
    ion_nodes,
    ::Val{SecondOrder},
) where {SecondOrder}
    index = Int64(blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    @inbounds begin
        # Ion rows are species-major. Their correction and the voltage update
        # independently consume the same solved increments in this single pass.
        if SecondOrder == 2 && index <= size(ions, 1)
            ions[index, 4] += ions[index, 5] * increments[ion_nodes[index]]
        end
        if index <= length(voltage)
            delta = increments[index]
            voltage[index] += SecondOrder == 0 ? delta : 2.0 * delta
        end
    end
    return nothing
end

"""Warp-local DHS elimination/back substitution over coalesced numerical storage.

Each child atomically eliminates into its parent, following NEURON-G. Active
round limits and numerical operands are cached in lane-local values, with four
rounds explicitly unrolled. Warp barriers preserve dependencies on NVIDIA GPUs
with independent thread scheduling, including lanes that finish early.
"""
function solve_dhs_kernel!(
    diagonal,
    rhs,
    parent,
    axial,
    warp_offsets,
    round_offsets,
    lane_rounds,
    errors,
)
    # Topology and axial coefficients remain read-only throughout the solve.
    parent, axial = Base.Experimental.Const(parent), Base.Experimental.Const(axial)
    warp_offsets = Base.Experimental.Const(warp_offsets)
    round_offsets = Base.Experimental.Const(round_offsets)
    lane_rounds = Base.Experimental.Const(lane_rounds)
    warp =
        Int64(blockIdx().x - Int32(1)) * (blockDim().x ÷ Int32(32)) +
        (threadIdx().x - Int32(1)) ÷ Int32(32) +
        Int32(1)
    warp >= length(warp_offsets) && return nothing
    lane = CUDACore.laneid() - Int32(1)
    @inbounds begin
        first_round = warp_offsets[warp]
        last_round = warp_offsets[warp + Int32(1)] - Int32(1)
        active_last =
            first_round + lane_rounds[(warp - Int32(1)) * Int32(32) + lane + Int32(1)] - Int32(1)
        round = first_round
        while round <= last_round
            Base.Cartesian.@nexprs 4 iteration -> begin
                if round <= last_round
                    if round <= active_last
                        node = round_offsets[round] + lane
                        ancestor = parent[node]
                        coupling, pivot, value = axial[node], diagonal[node], rhs[node]
                        if iszero(pivot) || !isfinite(pivot)
                            CUDACore.atomic_max!(pointer(errors, 1), Int32(6))
                        end
                        if ancestor != 0
                            factor = coupling / pivot
                            atomic_sum!(pointer(diagonal, ancestor), -factor * coupling)
                            atomic_sum!(pointer(rhs, ancestor), factor * value)
                        end
                    end
                    CUDACore.sync_warp()
                    round += Int32(1)
                end
            end
        end
        round = last_round
        while round >= first_round
            Base.Cartesian.@nexprs 4 iteration -> begin
                if round >= first_round
                    if round <= active_last
                        node = round_offsets[round] + lane
                        ancestor = parent[node]
                        coupling, pivot, value = axial[node], diagonal[node], rhs[node]
                        ancestor != 0 && (value += coupling * rhs[ancestor])
                        rhs[node] = value / pivot
                    end
                    CUDACore.sync_warp()
                    round -= Int32(1)
                end
            end
        end
    end
    return nothing
end

# State initialization kernels.

function initialize_ions_kernel!(ions, styles, species_ids, initial_concentrations)
    row = Int64(blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    row > size(ions, 1) && return nothing
    if styles[row] & 0x04 != 0x00
        species = species_ids[row]
        ions[row, 2] = initial_concentrations[1, species]
        ions[row, 3] = initial_concentrations[2, species]
    end
    return nothing
end

function initialize_concentration_reversals_kernel!(
    ions,
    rows,
    species_ids,
    styles,
    valences,
    celsius,
)
    instance = Int64(blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    instance > length(rows) && return nothing
    row = rows[instance]
    if styles[row] & 0x20 != 0x00
        ions[row, 1] =
            nernst_potential(ions[row, 2], ions[row, 3], valences[species_ids[row]], celsius)
    end
    return nothing
end
