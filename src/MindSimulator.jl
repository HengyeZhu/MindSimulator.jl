module MindSimulator

export mind

module mind

using Adapt
using CUDACore
using LinearAlgebra
using RuntimeGeneratedFunctions
using SHA
using Serialization: serialize, deserialize
using StaticArrays: MVector
import SpecialFunctions: erf, erfc

RuntimeGeneratedFunctions.init(@__MODULE__)

include("compiler/ir.jl")
include("compiler/parser.jl")
include("compiler/analysis.jl")
include("compiler/units.jl")
include("compiler/codegen.jl")

include("random.jl")
include("utils.jl")
include("micro/morphology.jl")
include("micro/model.jl")
include("macro/model.jl")
include("micro/build.jl")
include("micro/utils.jl")
include("macro/build.jl")

include("cosimulation/network.jl")
include("io.jl")
include("cosimulation/build.jl")
include("cosimulation/utils.jl")

include("context/utils.jl")
include("context/execution.jl")
include("context/transfers.jl")

include("micro/step.jl")
include("macro/step.jl")
include("cosimulation/events.jl")
include("cosimulation/exchange.jl")
include("cosimulation/run.jl")

public load_mod, Point3D, Section, Morphology
public load_swc, load_asc, delete_sections!, add_population
public configure, space, load_connectivity, roi, register_source, stimulus, connect, record, run

const BUILTIN_MOD_NAMES = let directory = joinpath(@__DIR__, "compiler", "mod")
    Base.include_dependency(directory)
    for filename in readdir(directory; join = true)
        endswith(filename, ".mod") || continue
        ir = read_mod_ir(filename)
        foreach(Base.include_dependency, keys(ir.sources))
        register_mod!(Base.invokelatest(compile_mod_code(ir), MOD_REGISTRATION[] + 1))
    end
    Tuple(keys(LOADED_MODS))
end

function __init__()
    declarations[] = ModelDeclaration(MicroModel(), nothing)
end

# Precompile construction and packing only when building a Julia code image.
if Base.generating_output()
    precompile(append_inputs!, (InputSchedule, Vector{Float64}, Int32))
    precompile(Core.kwcall, (NamedTuple{(:times,), Tuple{Vector{Float64}}}, typeof(stimulus)))
    precompile(Core.kwcall, (NamedTuple{(:weight, :delay), Tuple{Float64, Float64}},
        typeof(connect), SpikeSource{MicroModel}, PointProcess))
    for mechanism in values(LOADED_MODS)
        names = Tuple(field.name for field in mechanism.ir.fields if
            field.category == :parameter && field.scope == :instance)
        parameters = NamedTuple{names, NTuple{length(names), Float64}}
        precompile(Core.kwcall, (NamedTuple{(:params,), Tuple{parameters}},
            BoundMethod{typeof(insert_mechanism!), CellSection}, typeof(mechanism)))
    end
    precompile(add_population, (Morphology, Int))
    precompile(pack_micro, (MicroModel, Vector{MicroInputBinding}))
    for model in (MicroModel, MacroModel)
        precompile(Core.kwcall, (NamedTuple{(:dt_micro, :dt_macro, :secondorder),
            Tuple{Float64, Float64, Int}},
            typeof(prepare_model!), model))
    end
end

end # module mind

end # module MindSimulator
