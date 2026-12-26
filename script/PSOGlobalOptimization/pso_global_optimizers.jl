
using Random; Random.seed!(42)
using BlackBoxOptimizationBenchmarking, CairoMakie, Optimization, Memoize, Statistics
using StaticArrays, LinearAlgebra, ForwardDiff, KernelAbstractions, CUDA
using OptimizationBBO, OptimizationOptimJL, OptimizationEvolutionary, OptimizationNLopt
using OptimizationMetaheuristics, OptimizationSciPy
using OptimizationOptimJL: Optim          # NelderMead and SAMIN live here
using ParallelParticleSwarms
CairoMakie.activate!()

import BlackBoxOptimizationBenchmarking: Chain, BenchmarkSetup, BenchmarkResults,
    BBOBFunction, FunctionCallsCounter, solve_problem, pinit, compute_CI
const BBOB = BlackBoxOptimizationBenchmarking
const SciMLBase = Optimization.SciMLBase

const PSOKernel = ParallelParticleSwarms.ParallelPSOKernel
const SyncPSOKernel = ParallelParticleSwarms.ParallelSyncPSOKernel
const SerialPSO = ParallelParticleSwarms.SerialPSO
const HybridPSO = ParallelParticleSwarms.HybridPSO
const BACKEND = CUDABackend()

const DIMENSIONS = (3, 5, 10)
const NTRIALS = 10
const Δf = 1.0e-6
const NUM_PARTICLES = 50_000    # every GPU swarm, HybridPSO's included
const SERIAL_PARTICLES = 512       # CPU swarm
const RUN_LENGTH = round.(Int, 10 .^ LinRange(1, 4, 15))   # budget experiment
const TIME_BUDGET = 6.0         # time-to-success: seconds per (function, trial), restarts included
const MAX_TTS_ITERS = 100_000   # time-to-success: iterations per restart
const TTS_CHUNK = 20        # GPU: read back the best cost every this many iterations
const HYBRID_LOCAL_AT = 2000       # time-to-success: HybridPSO's swarm iterations per run, before L-BFGS
const LOCAL_MAXITERS = 100      # L-BFGS iterations per particle
# f4, f7, f10 crash the GPU kernels and are excluded.
suite(D) = filter(f -> nameof(f.f) ∉ (:f4, :f7, :f10), BBOB.bbob_suite(Val(D)))
const SUITES = (suite(3), suite(5), suite(10))
const TEST_FUNCTIONS = first(SUITES)   # names/order for the heatmap; rates pool all three D


chain(t; isboxed = false) =
    Chain(BenchmarkSetup(t; isboxed), BenchmarkSetup(Optim.NelderMead(); isboxed = false), 0.9)

setup = Dict(
    "NelderMead" => () -> BenchmarkSetup(Optim.NelderMead()),
    "NLopt.GN_CRS2_LM()" => () -> chain(NLopt.GN_CRS2_LM(), isboxed = true),
    "NLopt.GN_DIRECT()" => () -> chain(NLopt.GN_DIRECT(), isboxed = true),
    "NLopt.GN_ESCH()" => () -> chain(NLopt.GN_ESCH(), isboxed = true),
    "OptimizationEvolutionary.GA()" => () -> chain(OptimizationEvolutionary.GA(), isboxed = true),
    "OptimizationEvolutionary.DE()" => () -> chain(OptimizationEvolutionary.DE(), isboxed = true),
    "OptimizationEvolutionary.ES()" => () -> chain(OptimizationEvolutionary.ES(), isboxed = true),
    "Optim.SAMIN" => () -> chain(Optim.SAMIN(verbosity = 0), isboxed = true),
    "BBO_adaptive_de_rand_1_bin" => () -> chain(BBO_adaptive_de_rand_1_bin(), isboxed = true),
    "BBO_de_rand_2_bin" => () -> chain(BBO_de_rand_2_bin(), isboxed = true),
    "OptimizationMetaheuristics.ECA" => () -> chain(OptimizationMetaheuristics.ECA(), isboxed = true),
    "OptimizationMetaheuristics.DE" => () -> chain(OptimizationMetaheuristics.DE(), isboxed = true),
    "ScipyDifferentialEvolution" => () -> chain(ScipyDifferentialEvolution(), isboxed = true),
    "SerialPSO" => () -> SerialPSO(SERIAL_PARTICLES),
    "PSOKernel" => () -> PSOKernel(NUM_PARTICLES; backend = BACKEND, global_update = true),
    "SyncPSOKernel" => () -> SyncPSOKernel(NUM_PARTICLES; backend = BACKEND),
    "HybridPSO_LBFGS" => () -> HybridPSO(
        pso = SyncPSOKernel(NUM_PARTICLES; backend = BACKEND, competitive = true, refine = true);
        backend = BACKEND
    ),
)

const LABELS = collect(keys(setup))
const PSO_KEYS = Set(["SerialPSO", "PSOKernel", "SyncPSOKernel", "HybridPSO_LBFGS"])
particles_of(algo) = algo == "SerialPSO" ? SERIAL_PARTICLES : NUM_PARTICLES


_value(x::Real) = x
_value(x::ForwardDiff.Dual) = ForwardDiff.value(x)
_to_f64(x) = Float64(_value(x))

function pso_objective(f::BBOBFunction, x)
    any(xi -> !isfinite(_value(xi)) || abs(_value(xi)) > 15, x) && return zero(first(x)) + 1.0e10
    return f(x)
end

# `obj` is any x -> objective callable. u0 only fixes type and dimension; the swarm is
# sampled from the box.
function pso_problem(obj, ::Val{D}) where {D}
    optf = OptimizationFunction{false}((x, p) -> obj(x), Optimization.AutoEnzyme())
    lb = SVector{D, Float64}(ntuple(_ -> -5.5, Val(D)))     # same box as the baselines
    ub = SVector{D, Float64}(ntuple(_ -> 5.5, Val(D)))
    return OptimizationProblem{false}(optf, SVector{D, Float64}(pinit(D)), nothing; lb, ub)
end
pso_problem(obj, f::BBOBFunction{F, N}) where {F, N} = pso_problem(obj, Val(N))

pso_solve(opt, prob, budget) = opt isa HybridPSO ?
    solve(prob, opt; maxiters = budget, local_maxiters = LOCAL_MAXITERS, abstol = 1.0e-8, reltol = 1.0e-8) :
    solve(prob, opt; maxiters = budget)

const MINUTES = Dict{Tuple{String, Symbol}, Float64}()   # (optimizer, experiment) => minutes


function run_one(algo, f::BBOBFunction, budget::Int)
    if algo in PSO_KEYS
        sol = pso_solve(setup[algo](), pso_problem(x -> pso_objective(f, x), f), budget)
        u = sol.u isa AbstractVector ? sol.u : sol.u[]
        return _to_f64(sol.objective), u, budget * particles_of(algo)
    else
        counted = FunctionCallsCounter(f)
        sol = solve_problem(setup[algo](), counted, length(f.x_opt), budget)
        return sol.objective, sol.u, counted.count
    end
end

function benchmark(algo)
    Nf = length(TEST_FUNCTIONS)
    Nd = length(SUITES)
    success = zeros(Nf, length(RUN_LENGTH)); dist = zeros(Nf, length(RUN_LENGTH))
    calls = zeros(Nf, length(RUN_LENGTH))
    for funcs in SUITES, (fi, f) in enumerate(funcs)
        run_one(algo, f, 10)                               # warm-up per (function, D): compile, discard
        for (ri, rl) in enumerate(RUN_LENGTH), _ in 1:NTRIALS
            fval, u, n = run_one(algo, f, rl)
            success[fi, ri] += fval < f.f_opt + Δf
            dist[fi, ri] += norm(u .- f.x_opt)
            calls[fi, ri] += n
        end
    end
    success ./= NTRIALS * Nd
    dist ./= NTRIALS * Nd
    calls ./= NTRIALS * Nd
    sr = vec(mean(success, dims = 1))
    Neff = NTRIALS * Nf * Nd
    qlow, qhigh = compute_CI(sr, Neff, 0.25)
    return BenchmarkResults(;
        run_length = collect(RUN_LENGTH),
        success_count = round.(Int, sr .* Neff),
        success_rate = sr,
        success_rate_qlow = qlow,
        success_rate_qhigh = qhigh,
        distance_to_minimizer = vec(mean(dist, dims = 1)),
        minimum = fill(NaN, length(RUN_LENGTH)),
        runtime = 0.0,
        Neffective = Neff,
        callcount = vec(mean(calls, dims = 1)),
        success_rate_per_function = success[:, end],
    )
end

@memoize run_bench(algo) = (
    t = @elapsed(r = benchmark(algo)); MINUTES[(algo, :sweep)] = t / 60;
    @info algo sweep_minutes = round(t / 60; digits = 1); r
)

results = Dict{String, BenchmarkResults}()
for algo in LABELS
    algo in PSO_KEYS && (results[algo] = run_bench(algo))
end   # GPU first
for algo in LABELS
    algo in PSO_KEYS || (results[algo] = run_bench(algo))
end
[results[l] for l in LABELS]


struct Stop <: Exception end

# Seconds on a monotonic, nanosecond clock. `time()` can tick in ~15 ms steps on Windows,
# which would record a fast hit at exactly 0 s.
clock() = time_ns() / 1.0e9

# Wrap an objective so the first evaluation below `target` records the elapsed time and ends
# the run; the run also ends once `TIME_BUDGET` has passed (clock read every 100 evaluations).
# `stopped` records that the wrapper itself ended the run.
function tracked(obj, target, t0)
    hit, n, stopped = Ref(Inf), Ref(0), Ref(false)
    function g(x)
        v = obj(x)
        v < target && (hit[] = clock() - t0; stopped[] = true; throw(Stop()))
        (n[] += 1) % 100 == 0 && clock() - t0 > TIME_BUDGET && (stopped[] = true; throw(Stop()))
        return v
    end
    return g, hit, stopped
end

# Run `solve()` until `tracked` stops it. Only that stop is swallowed; any other error is
# rethrown. The check is on `stopped`, not on the exception type, because SciPy hands the
# exception back wrapped as a Python error.
function until_stopped(solve, hit, stopped)
    try solve() catch
        stopped[] || rethrow()
    end
    return hit[]
end

# Advance a PSO cache in chunks until `TIME_BUDGET`; return the time of the first chunk whose
# best cost is below `target`, or Inf. (solve! resets the inertia weight each call; harmless
# with the default wdamp = 1.)
function chunked!(cache, target, t0, maxiters = MAX_TTS_ITERS)
    for _ in 1:cld(maxiters, TTS_CHUNK)
        clock() - t0 > TIME_BUDGET && break
        sol = SciMLBase.solve!(cache; maxiters = TTS_CHUNK)
        if cache.alg isa SyncPSOKernel                       # sync kernel does not store gbest back
            obj = _to_f64(sol.objective)
            cache.gbest = ParallelParticleSwarms.SPSOGBest(sol.u, obj)
        end
        _to_f64(sol.objective) < target && return clock() - t0
    end
    return Inf
end

# HybridPSO, timed trials only: start times of each trial's L-BFGS phases, and in-budget hits by phase.
const HYBRID_LOCAL_START = Vector{Float64}[]
const HYBRID_HIT_TIMES = Dict(:swarm => Float64[], :lbfgs => Float64[])
hybrid_hit(phase, t) = (t <= TIME_BUDGET && push!(HYBRID_HIT_TIMES[phase], t); t)

# One run from a fresh random start; return its first-hit time measured from `t0`, or Inf.
function timed_run(algo, f::BBOBFunction, target, t0, iters = MAX_TTS_ITERS)
    opt = setup[algo]()
    if !(algo in PSO_KEYS)
        g, hit, stopped = tracked(f, target, t0)
        return until_stopped(() -> solve_problem(opt, g, length(f.x_opt), iters), hit, stopped)
    elseif opt isa SerialPSO
        g, hit, stopped = tracked(x -> pso_objective(f, x), target, t0)
        return until_stopped(() -> pso_solve(opt, pso_problem(g, f), iters), hit, stopped)
    elseif opt isa HybridPSO
        cache = SciMLBase.init(pso_problem(x -> pso_objective(f, x), f), opt)
        t = chunked!(cache.pso_cache, target, t0, HYBRID_LOCAL_AT)   # PSO phase
        isfinite(t) && return hybrid_hit(:swarm, t)
        clock() - t0 > TIME_BUDGET && return Inf                     # no time left for L-BFGS
        isfinite(t0) && push!(last(HYBRID_LOCAL_START), clock() - t0)   # not the warm-up
        sol = SciMLBase.solve!(cache; maxiters = 0, local_maxiters = LOCAL_MAXITERS, abstol = 1.0e-8, reltol = 1.0e-8)
        return _to_f64(sol.objective) < target ? hybrid_hit(:lbfgs, clock() - t0) : Inf
    else
        cache = SciMLBase.init(pso_problem(x -> pso_objective(f, x), f), opt)
        return chunked!(cache, target, t0, iters)
    end
end

# Restart until the target is hit or `TIME_BUDGET` seconds have passed.
function time_to_success_one(algo, f::BBOBFunction)
    target, t0 = f.f_opt + Δf, clock()
    algo == "HybridPSO_LBFGS" && push!(HYBRID_LOCAL_START, Float64[])
    while clock() - t0 < TIME_BUDGET
        t = timed_run(algo, f, target, t0)
        isfinite(t) && return t <= TIME_BUDGET ? t : Inf
    end
    return Inf
end

function time_to_success(algo)
    times = Float64[]
    for funcs in SUITES, f in funcs
        timed_run(algo, f, -Inf, Inf, 100)                # warm-up per (function, D): compile every phase, never stops early
        for _ in 1:NTRIALS
            push!(times, time_to_success_one(algo, f))
        end
    end
    return times
end

@memoize run_tts(algo) = (
    t = @elapsed(r = time_to_success(algo)); MINUTES[(algo, :tts)] = t / 60;
    @info algo tts_minutes = round(t / 60; digits = 1); r
)

tts = Dict{String, Vector{Float64}}()
for algo in LABELS
    algo in PSO_KEYS && (tts[algo] = run_tts(algo))
end
for algo in LABELS
    algo in PSO_KEYS || (tts[algo] = run_tts(algo))
end


using Printf
for l in sort(collect(keys(tts)))
    v = filter(isfinite, tts[l])
    @printf "%-28s final success = %.3f   solved = %3d/%d   median TTS = %s   minutes: sweep %.1f, TTS %.1f\n" l results[l].success_rate[end] length(v) length(tts[l]) (isempty(v) ? "never" : @sprintf("%.3f s", median(v))) MINUTES[(l, :sweep)] MINUTES[(l, :tts)]
end
first_lbfgs = [first(v) for v in HYBRID_LOCAL_START if !isempty(v)]
@printf "HybridPSO_LBFGS: solved by the swarm %d, by L-BFGS %d; L-BFGS phases run %d in %d trials, first one starts at %.3f s (median), %.3f s (latest)\n" length(HYBRID_HIT_TIMES[:swarm]) length(HYBRID_HIT_TIMES[:lbfgs]) sum(length, HYBRID_LOCAL_START; init = 0) length(HYBRID_LOCAL_START) (isempty(first_lbfgs) ? NaN : median(first_lbfgs)) maximum(first_lbfgs; init = -Inf)


set_theme!(
    fontsize = 16,
    Axis = (topspinevisible = false, rightspinevisible = false, xgridvisible = false, ygridcolor = (:black, 0.08)),
    Legend = (framevisible = false,),
)
# Every optimizer keeps one colour and line style in every plot; HybridPSO_LBFGS is thick and black.
const HIGHLIGHT = "HybridPSO_LBFGS"
const PALETTE = Makie.to_colormap(:tab20)[[1:2:20; 2:2:20]]
const LINESTYLES = [:solid, :dash, :dashdot]
const STYLE = Dict(l => (PALETTE[mod1(i, end)], LINESTYLES[mod1(i, end)]) for (i, l) in enumerate(sort(LABELS)))
STYLE[HIGHLIGHT] = (Makie.to_color(:black), :solid)
color(l) = first(STYLE[l])

# xs, ys: Dict label => vector. Every optimizer is in the legend, ordered by its final value.
function plot_curves(xs, ys; xlabel, ylabel, xlims = (nothing, nothing), ylims = (0, 1), best_is_high = true)
    order = sort(collect(keys(ys)); by = l -> ys[l][end], rev = best_is_high)
    fig = Figure(size = (1100, 520))
    ax = Axis(fig[1, 1]; xscale = log10, xlabel, ylabel, limits = (xlims..., ylims...))
    h = Dict(l => lines!(ax, xs[l], ys[l]; color = STYLE[l][1], linestyle = STYLE[l][2],
        linewidth = l == HIGHLIGHT ? 4 : 2) for l in reverse(order))       # best drawn last, on top
    Legend(fig[1, 2], [h[l] for l in order], order; framevisible = false)
    return fig
end


plot_curves(
    Dict(l => Float64.(RUN_LENGTH) for l in LABELS),
    Dict(l => results[l].success_rate for l in LABELS);
    xlabel = "Iterations", ylabel = "Success rate", xlims = (1, maximum(RUN_LENGTH))
)


evals_labels = filter(!=("HybridPSO_LBFGS"), LABELS)
plot_curves(
    Dict(l => results[l].callcount for l in evals_labels),
    Dict(l => results[l].success_rate for l in evals_labels);
    xlabel = "Function evaluations", ylabel = "Success rate", xlims = (1, 1.0e9)
)


finite = filter(isfinite, reduce(vcat, values(tts); init = Float64[]))
tmin = isempty(finite) ? 1.0e-3 : max(minimum(finite), 1.0e-6) / 2  # log axis needs tmin > 0
thresholds = 10 .^ range(log10(tmin), log10(TIME_BUDGET), length = 50)
cdf(times) = [count(<=(T), times) / length(times) for T in thresholds]

plot_curves(
    Dict(l => thresholds for l in LABELS),
    Dict(l => cdf(tts[l]) for l in LABELS);
    xlabel = "Wall time (s)", ylabel = "Success rate"
)


M = reduce(hcat, results[l].success_rate_per_function for l in LABELS)  # functions × optimizers
order = sortperm(vec(mean(M, dims = 1)))
fig = Figure(size = (1150, 600))
ax = Axis(
    fig[1, 1]; xticks = (1:length(TEST_FUNCTIONS), string.(TEST_FUNCTIONS)),
    yticks = (1:length(LABELS), LABELS[order]), xticklabelrotation = π / 4
)
hm = heatmap!(ax, M[:, order]; colormap = :Blues, colorrange = (0, 1))
text!(
    ax, [(i, j) for i in axes(M, 1) for j in axes(M, 2)];
    text = [@sprintf("%.1f", M[i, order[j]]) for i in axes(M, 1) for j in axes(M, 2)],
    color = [M[i, order[j]] > 0.6 ? :white : :black for i in axes(M, 1) for j in axes(M, 2)],
    align = (:center, :center), fontsize = 11
)
Colorbar(fig[1, 2], hm; label = "Success rate")
fig


plot_curves(
    Dict(l => Float64.(RUN_LENGTH) for l in LABELS),
    Dict(l => results[l].distance_to_minimizer for l in LABELS);
    xlabel = "Iterations", ylabel = "Mean distance to minimizer",
    xlims = (1, maximum(RUN_LENGTH)), ylims = (0, 5), best_is_high = false
)


med(l) = (v = filter(isfinite, tts[l]); isempty(v) ? NaN : median(v))
rt = Dict(l => med(l) / med("NelderMead") for l in LABELS)
order = sort(filter(l -> isfinite(rt[l]), LABELS); by = l -> rt[l])
fig = Figure(size = (900, 560))
ax = Axis(
    fig[1, 1]; xscale = log10, xlabel = "Median time to success relative to Nelder-Mead",
    yticks = (1:length(order), order), yreversed = true, xgridvisible = true, ygridvisible = false,
    xautolimitmargin = (0, 0.12)
)
barplot!(
    ax, 1:length(order), [rt[l] for l in order]; direction = :x, fillto = 0.1,
    color = [color(l) for l in order], bar_labels = :y, label_formatter = x -> @sprintf("%.3g×", x)
)
fig


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])

