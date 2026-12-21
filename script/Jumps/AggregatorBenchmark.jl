
using BenchmarkTools, JumpProcesses, Plots, Random, StableRNGs


function conversion_jumps(nspecies, rng)
    labels = randperm(rng, nspecies)
    sources = repeat(labels; inner = 5)
    targets = vec([labels[mod1(i + offset, nspecies)] for offset in 1:5, i in 1:nspecies])
    reactants = [[source => 1] for source in sources]
    changes = [[source => -1, target => 1] for (source, target) in zip(sources, targets)]
    return MassActionJump(ones(length(sources)), reactants, changes)
end

function event_limit(nevents)
    count = Ref(0)
    condition(u, t, integrator) = (count[] += 1) == nevents
    return DiscreteCallback(condition, terminate!; save_positions = (false, false))
end


function benchmark_aggregators(channel_counts, algs, nevents)
    alg_names = [string(nameof(typeof(alg))) for alg in algs]
    times = Matrix{Float64}(undef, length(channel_counts), length(algs))
    for (i, nchannels) in enumerate(channel_counts)
        nspecies = nchannels ÷ 5
        jumps = conversion_jumps(nspecies, StableRNG(53124))
        dprob = DiscreteProblem(fill(10, nspecies), (0.0, Inf))
        for (j, alg) in enumerate(algs)
            println("Benchmarking ", alg_names[j], " with ", nchannels, " channels")
            jprob = JumpProblem(dprob, alg, jumps; save_positions = (false, false))
            trial = @benchmark solve(
                $jprob, SSAStepper(); callback, rng, save_start = false
            ) setup = (callback = event_limit($nevents); rng = StableRNG(53124)) evals = 1 samples = 3 seconds = 3600
            times[i, j] = median(trial).time / 1.0e9
        end
    end
    return plot(
        channel_counts, times; marker = :hex, label = permutedims(alg_names),
        xlabel = "Number of reaction channels", ylabel = "Median runtime (s)",
        legend = :topleft
    )
end

algs = (NRM(), DirectCR(), RSSACR())
channel_counts = [1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 500000, 1000000]
benchmark_aggregators(channel_counts, algs, 1_000_000)


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])

