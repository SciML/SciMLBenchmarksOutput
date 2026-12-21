
using BenchmarkTools, Catalyst, JumpProcesses, Plots, ReactionNetworkImporters, StableRNGs


bcr_file = joinpath(pkgdir(ReactionNetworkImporters), "data", "bcr", "bcr.net")
bcr = complete(loadrxnetwork(BNGNetwork(), bcr_file))
name_to_var = Dict(name => var for (var, name) in ReactionNetworkImporters.get_varstonames(bcr))
seed_species = Symbol.(
    (
        "BCR(Y188_Y199~0,Y196_Y207~0)",
        "Lyn(SH2,SH3,Y397~0,Y508~0,unique)",
        "Fyn(SH2,SH3,Y420~0,Y531~0,unique)",
        "PAG(PRS1,PRS2,Y163_Y181~0,Y317~0,Y387_Y417~0)",
        "Csk(SH2)",
        "Syk(Y525_Y526~0,tSH2)",
    )
)
u0 = Dict(spec => 0 for spec in species(bcr))
for name in seed_species
    u0[getproperty(bcr, name_to_var[name])] = 300_000
end
p = Catalyst.get_parameter_map(bcr)


algs = (NRM(), DirectCR(), RSSACR())
alg_names = [string(nameof(typeof(alg))) for alg in algs]
times = map(algs) do alg
    jprob = JumpProblem(
        bcr, u0, (0.0, 1.0), p;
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

