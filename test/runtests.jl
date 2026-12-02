using MindSimulator
using Test

@testset "MindSimulator tests" begin
    # Seed and MOD mechanisms
    mind.configure(seed=5729)
    mktempdir() do output
        mind.load_mod(joinpath(@__DIR__, "mod"); output, check_units=true)
    end

    # S2 cells with one dendrite
    s2_morphology = mind.Morphology([
        mind.Section(:soma; label=:soma, length=20.0, diameter=20.0, Ra=110.0),
        mind.Section(:dend; parent=:soma, length=75.0, diameter=3.0, nseg=3, Ra=110.0),
    ])
    s2_exc_cells = mind.add_population(s2_morphology, 36)
    s2_inh_cells = mind.add_population(s2_morphology, 12)

    # PPC cells with dendrites at opposite ends of the soma
    ppc_morphology = mind.Morphology([
        mind.Section(:soma; label=:soma, length=18.0, diameter=18.0, Ra=110.0),
        mind.Section(:dend; parent=:soma, length=55.0, diameter=2.5, nseg=3, Ra=110.0),
        mind.Section(:basal; parent=:soma, parent_x=0.0, length=35.0, diameter=2.0, Ra=110.0),
    ])
    ppc_inh_cells = mind.add_population(ppc_morphology, 16)

    # PM cells with a bifurcating dendrite
    pm_morphology = mind.Morphology([
        mind.Section(:soma; label=:soma, length=21.0, diameter=21.0, Ra=110.0),
        mind.Section(:dend; parent=:soma, length=55.0, diameter=3.0, nseg=3, Ra=110.0),
        mind.Section(:branch_a; parent=:dend, length=35.0, diameter=1.8, Ra=110.0),
        mind.Section(:branch_b; parent=:dend, length=45.0, diameter=1.6, Ra=110.0),
    ])
    pm_exc_cells = mind.add_population(pm_morphology, 24)
    pm_inh_cells = mind.add_population(pm_morphology, 8)

    # Somatic HH channels and passive dendrites
    for cells in (s2_exc_cells, s2_inh_cells, ppc_inh_cells, pm_exc_cells, pm_inh_cells)
        for cell in cells
            cell.section(:soma).insert(:hh)
            cell.section_group(:dend).insert(:pas; params=(e=-65.0, g=0.0001))
        end
    end

    # Detect upward soma voltage crossings at 0 mV.
    s2_exc_sources = map(s2_exc_cells) do cell
        mind.register_source(cell.section(:soma)[:v]; threshold=0.0)
    end
    s2_inh_sources = map(s2_inh_cells) do cell
        mind.register_source(cell.section(:soma)[:v]; threshold=0.0)
    end
    ppc_inh_sources = map(ppc_inh_cells) do cell
        mind.register_source(cell.section(:soma)[:v]; threshold=0.0)
    end
    pm_exc_sources = map(pm_exc_cells) do cell
        mind.register_source(cell.section(:soma)[:v]; threshold=0.0)
    end
    pm_inh_sources = map(pm_inh_cells) do cell
        mind.register_source(cell.section(:soma)[:v]; threshold=0.0)
    end

    # Connectome rows are targets, columns are sources, and delays are in ms.
    weights = [
        0    0    0    0    0
        8.0  0    0    0    0
        0    0.9  0    0    0.12
        0    0    0.7  0    0
        0    0    0    1.0  0
    ]
    delays = [
        0    0    0    0    0
        3.5  0    0    0    0
        0    5.0  0    0    8.0
        0    0    4.0  0    0
        0    0    0    5.5  0
    ]
    mind.load_connectivity(("S1", "S2", "PPC", "PM", "M1"), weights, delays)

    # S1 and M1 use macro models, S2 and PM use micro models, and PPC uses both.
    s1 = mind.roi("S1")
    s1_model = s1.use_macro(:JansenRit)

    s2 = mind.roi("S2")
    s2.use_micro(exposures=[:local_hz])

    ppc = mind.roi("PPC")
    ppc.use_micro(exposures=[:local_hz])
    ppc_model = ppc.use_macro(:ParietalExcitation; params=(inhibitory_hz=ppc[:local_hz],))

    pm = mind.roi("PM")
    pm.use_micro(exposures=[:local_hz])

    m1 = mind.roi("M1")
    motor = m1.use_macro(:WilsonCowan)

    # Register eight independent S1 drives. Each connects to 6 S2 cells.
    s1_shared = map(1:8) do _
        mind.register_source(s1; mechanism=:RateDrive, params=(gain=8.0, tonic=0.5))
    end

    post = 0
    for (cells, shared_weight, private_weight) in (
        (s2_exc_cells, 0.001305, 0.0029), (s2_inh_cells, 0.001575, 0.0035),
    )
        for cell in cells
            post += 1
            exc_synapse = cell.section(:dend).insert(:Exp2Syn; params=(e=0.0, tau1=0.35, tau2=2.5))
            inh_synapse = cell.section(:soma).insert(:Exp2Syn; params=(e=-78.0, tau1=0.6, tau2=5.0))

            # Local excitatory ring -> dendrite
            mind.connect(s2_exc_sources[mod1(post - 1, length(s2_exc_sources))], exc_synapse; weight=0.00045, delay=0.75)
            mind.connect(s2_exc_sources[mod1(post - 5, length(s2_exc_sources))], exc_synapse; weight=0.00055, delay=1.0)
            mind.connect(s2_exc_sources[mod1(post - 11, length(s2_exc_sources))], exc_synapse; weight=0.00065, delay=1.25)
            mind.connect(s2_exc_sources[mod1(post - 17, length(s2_exc_sources))], exc_synapse; weight=0.00055, delay=1.5)

            # Local inhibitory ring -> soma
            mind.connect(s2_inh_sources[mod1(post - 1, length(s2_inh_sources))], inh_synapse; weight=0.0011, delay=1.0)
            mind.connect(s2_inh_sources[mod1(post - 3, length(s2_inh_sources))], inh_synapse; weight=0.0014, delay=1.5)

            # MACRO2MICRO S1 -> S2: choose a shared source in round-robin order.
            mind.connect(s1_shared[mod1(post, length(s1_shared))], exc_synapse; weight=shared_weight, delay=4.0)
            # Connect a private S1 source to the same synapse.
            mind.connect(
                mind.register_source(s1; mechanism=:RateDrive, params=(gain=8.0, tonic=0.5)),
                exc_synapse; weight=private_weight, delay=3.5)
        end
    end

    # Register eight independent PPC drives. Each connects to 2 PPC cells.
    ppc_shared = map(1:8) do _
        mind.register_source(ppc; mechanism=:RateDrive, params=(gain=0.9, tonic=0.8))
    end

    for (post, cell) in pairs(ppc_inh_cells)
        exc_synapse = cell.section(:dend).insert(:Exp2Syn; params=(e=0.0, tau1=0.35, tau2=2.5))
        inh_synapse = cell.section(:soma).insert(:Exp2Syn; params=(e=-78.0, tau1=0.6, tau2=5.0))

        # Local inhibitory ring -> soma
        mind.connect(ppc_inh_sources[mod1(post - 1, length(ppc_inh_sources))], inh_synapse; weight=0.0011, delay=1.0)
        mind.connect(ppc_inh_sources[mod1(post - 3, length(ppc_inh_sources))], inh_synapse; weight=0.0014, delay=1.5)

        # MACRO2MICRO PPC -> PPC: choose a shared source in round-robin order.
        mind.connect(ppc_shared[mod1(post, length(ppc_shared))], exc_synapse; weight=0.001575, delay=1.5)
        # Connect a private PPC source to the same synapse.
        mind.connect(
            mind.register_source(ppc; mechanism=:RateDrive, params=(gain=0.9, tonic=0.8)),
            exc_synapse; weight=0.0035, delay=1.0)
    end

    # Register eight independent PPC drives. Each connects to 4 PM cells.
    premotor_shared = map(1:8) do _
        mind.register_source(ppc; mechanism=:RateDrive, params=(gain=0.7, tonic=0.8))
    end

    post = 0
    for (cells, shared_weight, private_weight) in (
        (pm_exc_cells, 0.001305, 0.0029), (pm_inh_cells, 0.001575, 0.0035),
    )
        for cell in cells
            post += 1
            exc_synapse = cell.section(:dend).insert(:Exp2Syn; params=(e=0.0, tau1=0.35, tau2=2.5))
            inh_synapse = cell.section(:soma).insert(:Exp2Syn; params=(e=-78.0, tau1=0.6, tau2=5.0))

            # Local excitatory ring -> dendrite
            mind.connect(pm_exc_sources[mod1(post - 1, length(pm_exc_sources))], exc_synapse; weight=0.00045, delay=0.75)
            mind.connect(pm_exc_sources[mod1(post - 5, length(pm_exc_sources))], exc_synapse; weight=0.00055, delay=1.0)
            mind.connect(pm_exc_sources[mod1(post - 11, length(pm_exc_sources))], exc_synapse; weight=0.00065, delay=1.25)
            mind.connect(pm_exc_sources[mod1(post - 17, length(pm_exc_sources))], exc_synapse; weight=0.00055, delay=1.5)

            # Local inhibitory ring -> soma
            mind.connect(pm_inh_sources[mod1(post - 1, length(pm_inh_sources))], inh_synapse; weight=0.0011, delay=1.0)
            mind.connect(pm_inh_sources[mod1(post - 3, length(pm_inh_sources))], inh_synapse; weight=0.0014, delay=1.5)

            # MACRO2MICRO PPC -> PM: choose a shared source in round-robin order.
            mind.connect(premotor_shared[mod1(post, length(premotor_shared))], exc_synapse; weight=shared_weight, delay=4.5)
            # Connect a private PPC source to the same synapse.
            mind.connect(
                mind.register_source(ppc; mechanism=:RateDrive, params=(gain=0.7, tonic=0.8)),
                exc_synapse; weight=private_weight, delay=4.0)
        end
    end

    # MICRO2MACRO rates from excitatory S2 and PM cells and inhibitory PPC cells.
    s2.connect(source=s2_exc_sources, mechanism=:SpikeRate, params=(cells=length(s2_exc_sources),))
    ppc.connect(source=ppc_inh_sources, mechanism=:SpikeRate, params=(cells=length(ppc_inh_sources),))
    pm.connect(source=pm_exc_sources, mechanism=:SpikeRate, params=(cells=length(pm_exc_sources),))

    # MACRO2MACRO weighted, delayed local_hz -> afferent
    # S2 -> PPC
    ppc.connect(source=s2, mechanism=:Projection)
    # M1 -> PPC
    ppc.connect(source=m1, mechanism=:Projection)
    # PM -> M1
    m1.connect(source=pm, mechanism=:Projection)

    # Record regional activity, cell spikes and soma voltage
    s1_psp = s1_model.record(:psp)
    ppc_e = ppc_model.record(:exc)
    m1_e = motor.record(:exc)
    m1_i = motor.record(:inh)
    s2_events = [source.record() for source in s2_exc_sources]
    ppc_events = [source.record() for source in ppc_inh_sources]
    pm_events = [source.record() for source in pm_exc_sources]
    soma_voltage = s2_exc_cells[1].section(:soma).record(:v)

    # Coupled simulation and sampling
    records = [s1_psp; ppc_e; m1_e; m1_i; s2_events; ppc_events; pm_events; soma_voltage]
    result = mind.run(600.0; records, dt_micro=0.025, dt_macro=0.5, record_dt=0.5)
    times = result[s1_psp].times
    @test times == 0.0:0.5:600.0

    # ROI reference windows in ms, including the start and excluding the end.
    windows = ((70, 115), (120, 260), (350, 490), (515, 600))
    samples = [searchsortedfirst(times, lo):(searchsortedfirst(times, hi) - 1) for (lo, hi) in windows]

    @testset "S1" begin
        for (window, span) in zip(samples, (0.122712173918, 9.4986769012, 10.0887872128, 3.85212424751))
            psp_min, psp_max = extrema(@view result[s1_psp].values[window])
            @test psp_max - psp_min ≈ span atol=1e-10
        end
    end

    @testset "S2" begin
        spikes = [t for rec in s2_events for t in result[rec].times]
        for ((lo, hi), nspikes) in zip(windows, (14, 111, 116, 5))
            @test count(t -> lo <= t < hi, spikes) == nspikes
        end
        for (window, peak) in zip(samples, (-61.7393473552, 34.027725217, 34.1139212846, 31.1079609237))
            @test maximum(@view result[soma_voltage].values[window]) ≈ peak atol=1e-10
        end
    end

    @testset "PPC" begin
        for (window, excitation) in zip(samples, (0.0959098429109, 0.250348947189, 0.249490849989, 0.074303680561))
            @test sum(@view result[ppc_e].values[window]) / length(window) ≈ excitation atol=1e-12
        end
        spikes = [t for rec in ppc_events for t in result[rec].times]
        for ((lo, hi), nspikes) in zip(windows, (15, 53, 63, 18))
            @test count(t -> lo <= t < hi, spikes) == nspikes
        end
    end

    @testset "PM" begin
        spikes = [t for rec in pm_events for t in result[rec].times]
        for ((lo, hi), nspikes) in zip(windows, (9, 62, 58, 15))
            @test count(t -> lo <= t < hi, spikes) == nspikes
        end
    end

    @testset "M1" begin
        for (window, excitation) in zip(samples, (0.035074158422, 0.06258839992, 0.057782412848, 0.0766549693975))
            @test sum(@view result[m1_e].values[window]) / length(window) ≈ excitation atol=1e-12
        end
        for (window, inhibition) in zip(samples, (0.0986516710426, 0.110142902339, 0.107184099013, 0.127049885491))
            @test sum(@view result[m1_i].values[window]) / length(window) ≈ inhibition atol=1e-12
        end
    end
end
