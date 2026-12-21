
using BenchmarkTools, Catalyst, JumpProcesses, Plots, ReactionNetworkImporters, StableRNGs


model_path = joinpath(@__DIR__, "..", "Bio", "Models", "fceri_gamma2.net")
fceri = complete(loadrxnetwork(BNGNetwork(), model_path))
u0 = Catalyst.get_u0_map(fceri)
p = Catalyst.get_parameter_map(fceri)


algs = (NRM(), DirectCR(), RSSACR())
alg_names = [string(nameof(typeof(alg))) for alg in algs]
times = map(algs) do alg
    jprob = JumpProblem(
        fceri, u0, (0.0, 150.0), p;
        aggregator = alg, save_positions = (false, false), u0_eltype = Int
    )
    trial = @benchmark solve(
        $jprob, SSAStepper(); rng, save_start = false
    ) setup = (rng = StableRNG(53124)) evals = 1 samples = 3 seconds = 3600
    return median(trial).time / 1.0e9
end
bar(alg_names, collect(times); xlabel = "Algorithm", ylabel = "Median runtime (s)", legend = false)


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])

