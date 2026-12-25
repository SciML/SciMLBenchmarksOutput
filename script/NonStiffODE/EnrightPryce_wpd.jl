
using OrdinaryDiffEq, ParameterizedFunctions, ODEInterface,
      ODEInterfaceDiffEq, LSODA, Sundials, DiffEqDevTools,
      StaticArrays, OrdinaryDiffEqSIMDRK
using SciMLLogging
using Plots
gr()

# Load the problems from the Enright-Pryce suite
include(joinpath(@__DIR__, "enright_pryce.jl"))

abstols = 1.0 ./ 10.0 .^ (6:13)
reltols = 1.0 ./ 10.0 .^ (3:10)

function run_ep(prob, title; include_simd = true)
    test_sol = solve(prob, Vern9(), abstol = 1 / 10^14, reltol = 1 / 10^14)
    profile = NonstiffODE(
        coverage = :recommended,
        outputs = (:endpoint,),
        external = :none,
        include_static = false,
        include_simd = include_simd,
        include_sdc = false,
        include_tuning = false,
        abstols = abstols,
        reltols = reltols,
        numruns = 100,
        maxiters = 10000,
    )
    report = autobenchmark(
        prob, profile;
        reference = test_sol,
        env = @__MODULE__,
        best_ranking = :pareto,
        problem_name = title,
        verbose = SciMLLogging.None(),
    )
    display(plot(autoplot(report)["family_explicit_rk"]; title = title))
    return nothing
end


run_ep(NA_PROBLEMS[1], "NA1")


run_ep(NA_PROBLEMS[2], "NA2")


run_ep(NA_PROBLEMS[4], "NA4")


run_ep(NA_PROBLEMS[5], "NA5")


run_ep(NB_PROBLEMS[1], "NB1")


run_ep(NB_PROBLEMS[2], "NB2")


run_ep(NB_PROBLEMS[3], "NB3")


run_ep(NB_PROBLEMS[5], "NB5")


run_ep(NC_PROBLEMS[1], "NC1")


run_ep(NC_PROBLEMS[2], "NC2")


run_ep(NC_PROBLEMS[3], "NC3")


run_ep(NC_PROBLEMS[4], "NC4")


run_ep(ND_PROBLEMS[1], "ND1"; include_simd = false)


run_ep(ND_PROBLEMS[2], "ND2"; include_simd = false)


run_ep(ND_PROBLEMS[3], "ND3"; include_simd = false)


run_ep(ND_PROBLEMS[4], "ND4"; include_simd = false)


run_ep(ND_PROBLEMS[5], "ND5"; include_simd = false)


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])

