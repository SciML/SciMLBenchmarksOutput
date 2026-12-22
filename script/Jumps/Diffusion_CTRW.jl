using Catalyst, JumpProcesses, JumpProblemLibrary, Plots, Statistics, DataFrames


N = 256
h = 1 / N
tf = 0.01
methods = (
    Direct(), FRM(), SortingDirect(), NRM(), DirectCR(),
    RSSA(), RSSACR(), Coevolve(), RDirect(),
)
shortlabels = [string(leg)[15:(end - 2)] for leg in methods]
jprob = JumpProblemLibrary.prob_jump_diffnetwork
rn = jprob.network(N)
u0 = jprob.u0(rn, N)
rates = [:K => 1 / (h * h)]
ploth = plot(reuse = false)
for (i, method) in enumerate(methods)
    println("Benchmarking method: ", method)
    jump_prob = JumpProblem(
        rn, u0, (0.0, tf), rates; aggregator = method, save_positions = (false, false)
    )
    sol = solve(jump_prob, SSAStepper(); saveat = tf / 1000.0)
    plot!(ploth, sol.t, sol[Int(N // 2), :], label = shortlabels[i])
end
plot!(ploth, title = "Population at middle lattice site", xlabel = "time")


function run_benchmark!(t, jump_prob, stepper)
    sol = solve(jump_prob, stepper)
    return @inbounds for i in 1:length(t)
        t[i] = @elapsed (sol = solve(jump_prob, stepper))
    end
end


nsims = 50
benchmarks = Vector{Vector{Float64}}()
for method in methods
    jump_prob = JumpProblem(
        rn, u0, (0.0, tf), rates; aggregator = method, save_positions = (false, false)
    )
    stepper = SSAStepper()
    t = Vector{Float64}(undef, nsims)
    run_benchmark!(t, jump_prob, stepper)
    push!(benchmarks, t)
end


medtimes = Vector{Float64}(undef, length(methods))
stdtimes = Vector{Float64}(undef, length(methods))
avgtimes = Vector{Float64}(undef, length(methods))
for i in 1:length(methods)
    medtimes[i] = median(benchmarks[i])
    avgtimes[i] = mean(benchmarks[i])
    stdtimes[i] = std(benchmarks[i])
end

df = DataFrame(
    names = shortlabels, medtimes = medtimes, relmedtimes = (medtimes / medtimes[1]),
    avgtimes = avgtimes, std = stdtimes, cv = stdtimes ./ avgtimes
)


sa = [string(round(mt, digits = 4), "s") for mt in df.medtimes]
bar(df.names, df.relmedtimes, legend = :false)
scatter!(df.names, 0.05 .+ df.relmedtimes, markeralpha = 0, series_annotations = sa)
ylabel!("median relative to Direct")
title!("256 Site 1D Diffusion CTRW")


using StableRNGs

exact_var_mid = 9.922077282
exact_mean_site = 10.0
total_mass = 10 * N
mid = Int(N // 2)
ensemble_size = 512
ensemble_seeds = rand(StableRNG(1981), 1:typemax(Int32), ensemble_size)
epsilons = (0.02, 0.05, 0.1, 0.2, 0.4)


# Run one seeded trajectory per entry of `seeds` and collect the final state and
# runtime of each. Every thread solves its own deepcopy of the problem so the
# per-solve seeded RNGs are never shared between trajectories.
function final_occupancy_ensemble(jprob, alg, seeds)
    jprobs = [deepcopy(jprob) for _ in 1:Threads.maxthreadid()]
    solve(jprobs[1], alg; seed = first(seeds), saveat = tf)  # warm up for timing
    finals = Vector{Vector{Int}}(undef, length(seeds))
    times = Vector{Float64}(undef, length(seeds))
    Threads.@threads for i in eachindex(seeds)
        times[i] = @elapsed sol = solve(
            jprobs[Threads.threadid()], alg; seed = seeds[i], saveat = tf
        )
        finals[i] = sol.u[end]
    end
    return finals, times
end

function midpoint_variance_summary(finals, times)
    mids = Float64[f[mid] for f in finals]
    v = var(mids)
    fourthmoment = mean((mids .- mean(mids)) .^ 4)
    # leading term of Var(sample variance) for M i.i.d. samples
    se = sqrt(max(fourthmoment - v^2, 0.0) / length(mids))
    bias = v - exact_var_mid
    meanprofile = sum(finals) ./ length(finals)
    return (;
        variance = v, se, bias,
        unresolved = abs(bias) <= 2 * se,
        mean_mid = mean(mids),
        max_mean_dev = maximum(abs.(meanprofile .- exact_mean_site)),
        min_occupancy = minimum(minimum.(finals)),
        mass_conserved = all(==(total_mass), sum.(finals)),
        medtime = median(times),
    )
end


weakrows = NamedTuple[]
println("Weak-error ensemble control: Direct() + SSAStepper()")
direct_finals, direct_times = final_occupancy_ensemble(
    JumpProblem(
        rn, u0, (0.0, tf), rates; aggregator = Direct(),
        save_positions = (false, false)
    ),
    SSAStepper(), ensemble_seeds
)
push!(
    weakrows, (;
        method = "Direct (exact control)",
        midpoint_variance_summary(direct_finals, direct_times)...,
    )
)
GC.gc()

leap_jprob = JumpProblem(rn, u0, (0.0, tf), rates; aggregator = PureLeaping())
for eps in epsilons
    println("Weak-error ensemble: SimpleAdaptiveTauLeaping epsilon = ", eps)
    leap_finals, leap_times = final_occupancy_ensemble(
        leap_jprob, SimpleAdaptiveTauLeaping(epsilon = eps), ensemble_seeds
    )
    push!(
        weakrows, (;
            method = "SimpleAdaptiveTauLeaping ε = $eps",
            midpoint_variance_summary(leap_finals, leap_times)...,
        )
    )
    GC.gc()
end

weakdf = DataFrame(
    method = [r.method for r in weakrows],
    var_mid = [r.variance for r in weakrows],
    se_var = [r.se for r in weakrows],
    bias = [r.bias for r in weakrows],
    unresolved = [r.unresolved for r in weakrows],
    mean_mid = [r.mean_mid for r in weakrows],
    max_mean_dev = [r.max_mean_dev for r in weakrows],
    min_occupancy = [r.min_occupancy for r in weakrows],
    mass_conserved = [r.mass_conserved for r in weakrows],
    medtime = [r.medtime for r in weakrows]
)
show(stdout, MIME"text/plain"(), weakdf; allcols = true, truncate = 0)


eps_markers = (:circle, :rect, :diamond, :utriangle, :star5)
eps_colors = (:royalblue, :darkorange, :forestgreen, :purple, :crimson)

wpfig = plot(
    xlabel = "median wall time per trajectory (s, $(Threads.nthreads()) workers)",
    ylabel = "|Var(X_mid(tf)) - $(exact_var_mid)|",
    title = "Adaptive tau-leaping weak error vs runtime",
    xscale = :log10, yscale = :log10, legend = :outertopright,
    left_margin = 5 * Plots.mm, bottom_margin = 5 * Plots.mm, size = (780, 440)
)
vline!(
    wpfig, [weakdf.medtime[1]]; label = "Direct (exact) median runtime",
    linestyle = :dash, color = :black
)
hline!(
    wpfig, [2 * weakdf.se_var[1]]; label = "2 x control sampling s.e.",
    linestyle = :dot, color = :gray
)
for (i, eps) in enumerate(epsilons)
    row = weakdf[i + 1, :]
    c = eps_colors[i]
    status = row.unresolved ? "unresolved" : "resolved"
    scatter!(
        wpfig, [row.medtime], [abs(row.bias)];
        label = "ε = $(eps) ($(status))",
        markershape = eps_markers[i],
        markersize = 7,
        markercolor = row.unresolved ? :white : c,
        markerstrokecolor = c,
        markerstrokewidth = 2
    )
end
wpfig


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])
