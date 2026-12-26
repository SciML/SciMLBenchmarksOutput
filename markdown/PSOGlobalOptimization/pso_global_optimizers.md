---
author: "Utkarsh, Chris Rackauckas"
title: "PSO Global Optimizer Benchmarks"
---


This benchmark compares the PSO variants from
[ParallelParticleSwarms.jl](https://github.com/SciML/ParallelParticleSwarms.jl) against
established global optimizers on the
[BlackBoxOptimizationBenchmarking.jl](https://github.com/jonathanBieler/BlackBoxOptimizationBenchmarking.jl)
(BBOB) suite through the [Optimization.jl](https://github.com/SciML/Optimization.jl) interface.
It uses the reference
[Black-Box Global Optimizer Benchmarks](https://docs.sciml.ai/SciMLBenchmarksOutput/stable/Optimization/GlobalOptimization/)
protocol and its first-hit wall-clock measurement. Differences: three BBOB functions that
crash the GPU kernels are excluded; this is a reduced configuration (10 trials and
15 budgets from 10 to 10,000, versus the reference's 40 trials and 30 budgets to 100,000);
and in the time-to-success experiment every optimizer gets the same wall-clock budget, with
restarts, rather than the same iteration count.

## How it works

Every BBOB function has a known minimum `f_opt`. A run **succeeds** if it finds a point with
objective below `f_opt + 1e-6`. Two experiments are run:

1. **Budget experiment.** Each optimizer is run from scratch at 15 iteration budgets (10 to
   10,000), 10 times per budget, on every function. Each run records success, distance to the
   true minimizer, and number of objective evaluations. This feeds the iteration, evaluations,
   heatmap and distance plots. Success rates are pooled over dimensions 3, 5 and 10.
2. **Time-to-success experiment.** Every optimizer gets 6 s per (function, trial), restarting
   from a fresh random start after each failed run (up to 100,000 iterations per run;
   `HybridPSO`: 2,000 swarm iterations, then L-BFGS). We record when it first hits the target
   and plot the fraction of runs solved by each time.

Everything is evaluated in `Float64`: BBOB's `f_opt` is of order 100 and `eps(100f0) ≈ 8e-6`
is larger than the `1e-6` target, so a `Float32` objective could never register success.
Results are pooled over dimensions 3, 5 and 10.

## Setup

```julia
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
```

```
17-element Vector{BlackBoxOptimizationBenchmarking.BBOBFunction}:
 F1  Sphere
 F2  Ellipsoidal
 F3  Rastrigin
 F5  Linear Slope
 F6  Attractive Sector
 F8  Rosenbrock
 F9  Rosenbrock Rotated
 F11 Discus
 F12 Bent Cigar
 F13 Sharp Ridge
 F14 Different Powers
 F15 Rastrigin 2
 F16 Weierstrass
 F17 Schaffers F7
 F18 Schaffers F7 Ill-Cond
 F19 Griewank-Rosenbrock
 F20 Schwefel
```





## Optimizers

Baselines are chained: 90% of the budget to the global method, 10% to a Nelder-Mead polish.
`setup` maps each label to a constructor, and every run (warm-ups included) builds a fresh
optimizer: Metaheuristics' `DE` and `ECA` keep their population between solves, so a reused
instance carries a 3-dimensional population into the 5- and 10-dimensional problems.

The baselines use library defaults. `HybridPSO` runs its swarm, then up to `LOCAL_MAXITERS`
L-BFGS iterations from the personal bests. All GPU swarms use `NUM_PARTICLES`.

```julia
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
```

```
particles_of (generic function with 1 method)
```





## PSO plumbing

PSO needs `SVector` inputs and a penalty for points outside the box. `HybridPSO`'s L-BFGS
phase differentiates it with Enzyme.

```julia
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
```

```
Dict{Tuple{String, Symbol}, Float64}()
```





## Experiment 1: success rate vs. budget

`run_one(algo, f, budget)` returns `(objective, minimizer, evaluations)`. One loop over
(dimension, function, budget, trial); success, distance and evaluations are then averaged
across dimensions 3, 5 and 10.

```julia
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
```

```
17-element Vector{BlackBoxOptimizationBenchmarking.BenchmarkResults}:
 BenchmarkResults :
Run length : [10, 16, 27, 44, 72, 118, 193, 316, 518, 848, 1389, 2276, 3728
, 6105, 10000]
Success rate : [0.00196078, 0.00196078, 0.00196078, 0.0, 0.0117647, 0.01176
47, 0.0156863, 0.0333333, 0.045098, 0.0666667, 0.14902, 0.217647, 0.27451, 
0.335294, 0.384314]
 BenchmarkResults :
Run length : [10, 16, 27, 44, 72, 118, 193, 316, 518, 848, 1389, 2276, 3728
, 6105, 10000]
Success rate : [0.00588235, 0.0117647, 0.0254902, 0.0352941, 0.054902, 0.09
41176, 0.192157, 0.252941, 0.307843, 0.362745, 0.398039, 0.437255, 0.472549
, 0.5, 0.513725]
 BenchmarkResults :
Run length : [10, 16, 27, 44, 72, 118, 193, 316, 518, 848, 1389, 2276, 3728
, 6105, 10000]
Success rate : [0.00196078, 0.00196078, 0.00588235, 0.00196078, 0.0117647, 
0.0215686, 0.0196078, 0.0372549, 0.0607843, 0.105882, 0.217647, 0.288235, 0
.360784, 0.411765, 0.47451]
 BenchmarkResults :
Run length : [10, 16, 27, 44, 72, 118, 193, 316, 518, 848, 1389, 2276, 3728
, 6105, 10000]
Success rate : [0.0, 0.0, 0.00588235, 0.00588235, 0.0137255, 0.0137255, 0.0
235294, 0.0352941, 0.0588235, 0.105882, 0.229412, 0.305882, 0.396078, 0.447
059, 0.545098]
 BenchmarkResults :
Run length : [10, 16, 27, 44, 72, 118, 193, 316, 518, 848, 1389, 2276, 3728
, 6105, 10000]
Success rate : [0.0, 0.0196078, 0.0196078, 0.0196078, 0.0392157, 0.0392157,
 0.0588235, 0.0588235, 0.0784314, 0.137255, 0.215686, 0.333333, 0.411765, 0
.411765, 0.54902]
 BenchmarkResults :
Run length : [10, 16, 27, 44, 72, 118, 193, 316, 518, 848, 1389, 2276, 3728
, 6105, 10000]
Success rate : [0.0, 0.00392157, 0.00392157, 0.00196078, 0.0137255, 0.01176
47, 0.027451, 0.0333333, 0.0588235, 0.0627451, 0.186275, 0.237255, 0.347059
, 0.390196, 0.441176]
 BenchmarkResults :
Run length : [10, 16, 27, 44, 72, 118, 193, 316, 518, 848, 1389, 2276, 3728
, 6105, 10000]
Success rate : [0.0333333, 0.0392157, 0.045098, 0.0588235, 0.0764706, 0.111
765, 0.201961, 0.307843, 0.462745, 0.501961, 0.578431, 0.586275, 0.598039, 
0.613725, 0.643137]
 BenchmarkResults :
Run length : [10, 16, 27, 44, 72, 118, 193, 316, 518, 848, 1389, 2276, 3728
, 6105, 10000]
Success rate : [0.0, 0.0, 0.0, 0.00196078, 0.00784314, 0.0137255, 0.0137255
, 0.0333333, 0.0411765, 0.0607843, 0.117647, 0.2, 0.27451, 0.327451, 0.3647
06]
 BenchmarkResults :
Run length : [10, 16, 27, 44, 72, 118, 193, 316, 518, 848, 1389, 2276, 3728
, 6105, 10000]
Success rate : [0.0588235, 0.0607843, 0.0960784, 0.2, 0.37451, 0.511765, 0.
590196, 0.605882, 0.611765, 0.643137, 0.656863, 0.672549, 0.662745, 0.68235
3, 0.713725]
 BenchmarkResults :
Run length : [10, 16, 27, 44, 72, 118, 193, 316, 518, 848, 1389, 2276, 3728
, 6105, 10000]
Success rate : [0.315686, 0.301961, 0.319608, 0.311765, 0.329412, 0.335294,
 0.337255, 0.343137, 0.321569, 0.384314, 0.431373, 0.456863, 0.480392, 0.51
7647, 0.531373]
 BenchmarkResults :
Run length : [10, 16, 27, 44, 72, 118, 193, 316, 518, 848, 1389, 2276, 3728
, 6105, 10000]
Success rate : [0.0588235, 0.0607843, 0.0941176, 0.2, 0.382353, 0.517647, 0
.586275, 0.592157, 0.609804, 0.65098, 0.664706, 0.662745, 0.67451, 0.690196
, 0.690196]
 BenchmarkResults :
Run length : [10, 16, 27, 44, 72, 118, 193, 316, 518, 848, 1389, 2276, 3728
, 6105, 10000]
Success rate : [0.0588235, 0.0588235, 0.0588235, 0.0784314, 0.147059, 0.292
157, 0.386275, 0.419608, 0.437255, 0.445098, 0.476471, 0.515686, 0.529412, 
0.552941, 0.556863]
 BenchmarkResults :
Run length : [10, 16, 27, 44, 72, 118, 193, 316, 518, 848, 1389, 2276, 3728
, 6105, 10000]
Success rate : [0.0372549, 0.0392157, 0.054902, 0.0588235, 0.0803922, 0.158
824, 0.190196, 0.221569, 0.245098, 0.290196, 0.337255, 0.370588, 0.409804, 
0.456863, 0.460784]
 BenchmarkResults :
Run length : [10, 16, 27, 44, 72, 118, 193, 316, 518, 848, 1389, 2276, 3728
, 6105, 10000]
Success rate : [0.721569, 0.72549, 0.727451, 0.741176, 0.772549, 0.77451, 0
.843137, 0.882353, 0.901961, 0.943137, 0.947059, 0.958824, 0.964706, 0.9607
84, 0.962745]
 BenchmarkResults :
Run length : [10, 16, 27, 44, 72, 118, 193, 316, 518, 848, 1389, 2276, 3728
, 6105, 10000]
Success rate : [0.0235294, 0.0333333, 0.0392157, 0.0627451, 0.178431, 0.333
333, 0.454902, 0.615686, 0.678431, 0.721569, 0.75098, 0.75098, 0.754902, 0.
739216, 0.739216]
 BenchmarkResults :
Run length : [10, 16, 27, 44, 72, 118, 193, 316, 518, 848, 1389, 2276, 3728
, 6105, 10000]
Success rate : [0.0, 0.0, 0.00196078, 0.00196078, 0.0196078, 0.0215686, 0.0
352941, 0.0392157, 0.0627451, 0.17451, 0.247059, 0.339216, 0.411765, 0.5019
61, 0.582353]
 BenchmarkResults :
Run length : [10, 16, 27, 44, 72, 118, 193, 316, 518, 848, 1389, 2276, 3728
, 6105, 10000]
Success rate : [0.00196078, 0.00588235, 0.00980392, 0.0156863, 0.0254902, 0
.0352941, 0.0372549, 0.0411765, 0.072549, 0.117647, 0.22549, 0.268627, 0.34
902, 0.405882, 0.454902]
```





## Experiment 2: wall-clock time to success

Each optimizer gets `TIME_BUDGET` seconds per (dimension, function, trial), restarting after
each failed run of `MAX_TTS_ITERS` iterations; a hit after the budget counts as a failure. CPU
optimizers are timed by wrapping the objective to record the first evaluation below the target,
as in the reference benchmark; the wrapper also ends the run at that hit or once the budget
has passed. A GPU kernel can't read the clock, so GPU swarms advance in
chunks of `TTS_CHUNK` iterations, with the best cost checked in between; `HybridPSO` runs
`HYBRID_LOCAL_AT` swarm iterations this way, then its L-BFGS phase from the personal bests;
if that misses the target, the whole hybrid restarts with a new swarm. The benchmark records
when each L-BFGS phase starts and which phase reached the target. Only the wrapper's own
stop is treated as the end of a run; any other solver error fails the benchmark.
`NLopt.GN_DIRECT()` ignores the starting point, so restarts can't help it. The clock starts
before the optimizer's setup and covers every restart. One untimed warm-up per (optimizer,
function, dimension) keeps compilation out of the times.

```julia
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
```


```julia
using Printf
for l in sort(collect(keys(tts)))
    v = filter(isfinite, tts[l])
    @printf "%-28s final success = %.3f   solved = %3d/%d   median TTS = %s   minutes: sweep %.1f, TTS %.1f\n" l results[l].success_rate[end] length(v) length(tts[l]) (isempty(v) ? "never" : @sprintf("%.3f s", median(v))) MINUTES[(l, :sweep)] MINUTES[(l, :tts)]
end
first_lbfgs = [first(v) for v in HYBRID_LOCAL_START if !isempty(v)]
@printf "HybridPSO_LBFGS: solved by the swarm %d, by L-BFGS %d; L-BFGS phases run %d in %d trials, first one starts at %.3f s (median), %.3f s (latest)\n" length(HYBRID_HIT_TIMES[:swarm]) length(HYBRID_HIT_TIMES[:lbfgs]) sum(length, HYBRID_LOCAL_START; init = 0) length(HYBRID_LOCAL_START) (isempty(first_lbfgs) ? NaN : median(first_lbfgs)) maximum(first_lbfgs; init = -Inf)
```

```
BBO_adaptive_de_rand_1_bin   final success = 0.545   solved = 481/510   med
ian TTS = 0.009 s   minutes: sweep 0.5, TTS 4.0
BBO_de_rand_2_bin            final success = 0.475   solved = 425/510   med
ian TTS = 0.012 s   minutes: sweep 0.4, TTS 9.5
HybridPSO_LBFGS              final success = 0.963   solved = 472/510   med
ian TTS = 0.289 s   minutes: sweep 960.1, TTS 18.1
NLopt.GN_CRS2_LM()           final success = 0.582   solved = 473/510   med
ian TTS = 0.006 s   minutes: sweep 0.2, TTS 5.6
NLopt.GN_DIRECT()            final success = 0.549   solved = 320/510   med
ian TTS = 0.067 s   minutes: sweep 0.4, TTS 19.9
NLopt.GN_ESCH()              final success = 0.441   solved = 388/510   med
ian TTS = 0.056 s   minutes: sweep 0.2, TTS 14.0
NelderMead                   final success = 0.514   solved = 398/510   med
ian TTS = 0.000 s   minutes: sweep 0.0, TTS 12.7
Optim.SAMIN                  final success = 0.455   solved = 429/510   med
ian TTS = 0.079 s   minutes: sweep 0.5, TTS 14.5
OptimizationEvolutionary.DE() final success = 0.461   solved = 431/510   me
dian TTS = 0.003 s   minutes: sweep 0.7, TTS 9.6
OptimizationEvolutionary.ES() final success = 0.365   solved = 394/510   me
dian TTS = 0.000 s   minutes: sweep 0.4, TTS 13.4
OptimizationEvolutionary.GA() final success = 0.384   solved = 409/510   me
dian TTS = 0.001 s   minutes: sweep 0.8, TTS 12.4
OptimizationMetaheuristics.DE final success = 0.643   solved = 438/510   me
dian TTS = 0.008 s   minutes: sweep 2.0, TTS 9.0
OptimizationMetaheuristics.ECA final success = 0.739   solved = 474/510   m
edian TTS = 0.007 s   minutes: sweep 2.7, TTS 5.7
PSOKernel                    final success = 0.714   solved = 362/510   med
ian TTS = 0.031 s   minutes: sweep 164.4, TTS 17.9
ScipyDifferentialEvolution   final success = 0.531   solved = 390/510   med
ian TTS = 0.075 s   minutes: sweep 33.6, TTS 15.8
SerialPSO                    final success = 0.557   solved = 316/510   med
ian TTS = 0.010 s   minutes: sweep 21.0, TTS 21.4
SyncPSOKernel                final success = 0.690   solved = 358/510   med
ian TTS = 0.047 s   minutes: sweep 206.0, TTS 17.6
HybridPSO_LBFGS: solved by the swarm 464, by L-BFGS 8; L-BFGS phases run 20
 in 510 trials, first one starts at 3.664 s (median), 4.473 s (latest)
```





## Plots

```julia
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
```

```
plot_curves (generic function with 1 method)
```





### Success rate vs. iterations

Higher and further left is better. One PSO iteration moves every particle (50,000 evaluations
for the GPU swarms); one Nelder-Mead step is a few evaluations, so this view favours parallel methods.
`HybridPSO_LBFGS` also runs up to `LOCAL_MAXITERS` L-BFGS iterations after its swarm at every
budget, which this axis does not count. Use the wall-clock plot for a like-for-like comparison.

```julia
plot_curves(
    Dict(l => Float64.(RUN_LENGTH) for l in LABELS),
    Dict(l => results[l].success_rate for l in LABELS);
    xlabel = "Iterations", ylabel = "Success rate", xlims = (1, maximum(RUN_LENGTH))
)
```

![](figures/pso_global_optimizers_8_1.png)



### Success rate vs. function evaluations

Same y-axis, x is the number of objective calls: the fair measure of work done.
`HybridPSO_LBFGS` is omitted here because its L-BFGS phase runs on the GPU, where its
evaluations cannot be counted; its swarm-only count would understate the work.

```julia
evals_labels = filter(!=("HybridPSO_LBFGS"), LABELS)
plot_curves(
    Dict(l => results[l].callcount for l in evals_labels),
    Dict(l => results[l].success_rate for l in evals_labels);
    xlabel = "Function evaluations", ylabel = "Success rate", xlims = (1, 1.0e9)
)
```

![](figures/pso_global_optimizers_9_1.png)



### Success rate vs. wall-clock time

For a time T (x), the fraction of (function, trial) runs that had already reached the
target by T seconds (y). Every optimizer ran, with restarts, for the full `TIME_BUDGET` on
every problem it did not solve, so the axis ends at the budget and the right edge is a
like-for-like comparison. This is where the GPU gets credit for cheap evaluations.
`HybridPSO_LBFGS` is the thick black line.

```julia
finite = filter(isfinite, reduce(vcat, values(tts); init = Float64[]))
tmin = isempty(finite) ? 1.0e-3 : max(minimum(finite), 1.0e-6) / 2  # log axis needs tmin > 0
thresholds = 10 .^ range(log10(tmin), log10(TIME_BUDGET), length = 50)
cdf(times) = [count(<=(T), times) / length(times) for T in thresholds]

plot_curves(
    Dict(l => thresholds for l in LABELS),
    Dict(l => cdf(tts[l]) for l in LABELS);
    xlabel = "Wall time (s)", ylabel = "Success rate"
)
```

![](figures/pso_global_optimizers_10_1.png)



### Success rate per function

One row per optimizer (worst at the bottom), one column per function, at the largest budget,
pooled over dimensions 3, 5 and 10.

```julia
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
```

![](figures/pso_global_optimizers_11_1.png)



### Distance to minimizer vs. iterations

Lower is better. Shows "close but not converged" cases that the pass/fail plots hide.

```julia
plot_curves(
    Dict(l => Float64.(RUN_LENGTH) for l in LABELS),
    Dict(l => results[l].distance_to_minimizer for l in LABELS);
    xlabel = "Iterations", ylabel = "Mean distance to minimizer",
    xlims = (1, maximum(RUN_LENGTH)), ylims = (0, 5), best_is_high = false
)
```

![](figures/pso_global_optimizers_12_1.png)



### Relative runtime

Median time to success, relative to Nelder-Mead, log scale. Uses only successful runs, so it
reads as "when this optimizer solves a problem, how long does it take"; read it together
with the wall-clock plot, which shows how often it solves one at all.

```julia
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
```

![](figures/pso_global_optimizers_13_1.png)


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/PSOGlobalOptimization","pso_global_optimizers.jmd")
```

Computer Information:

```
Julia Version 1.12.7
Commit 6d172b025e4 (2026-08-15 08:05 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 10 × AMD Ryzen 5 9600X 6-Core Processor
  WORD_SIZE: 64
  LLVM: libLLVM-18.1.7 (ORCJIT, znver5)
  GC: Built with stock GC
Threads: 10 default, 1 interactive, 10 GC (on 10 virtual cores)
Environment:
  JULIA_NUM_THREADS = auto
  JULIA_PYTHONCALL_EXE = /home/fleet/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/PSOGlobalOptimization/.CondaPkg/.pixi/envs/default/bin/python

```

Package Information:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/PSOGlobalOptimization/Project.toml`
  [4552ee2b] BlackBoxOptimizationBenchmarking v2.1.0
⌃ [052768ef] CUDA v6.2.2
  [13f3f980] CairoMakie v0.15.17
⌃ [f6369f11] ForwardDiff v1.5.0
⌅ [63c18a36] KernelAbstractions v0.9.48
  [c03570c3] Memoize v0.4.4
⌃ [7f7a1694] Optimization v5.9.1
⌃ [3e6eede4] OptimizationBBO v0.4.13
⌃ [cb963754] OptimizationEvolutionary v0.4.16
⌃ [3aafef2f] OptimizationMetaheuristics v0.3.14
⌃ [4e6fcdb7] OptimizationNLopt v0.3.20
⌃ [36348300] OptimizationOptimJL v0.4.23
⌃ [cce07bd8] OptimizationSciPy v0.4.12
  [ab63da0c] ParallelParticleSwarms v1.6.5 `https://github.com/AdityaPandeyCN/ParallelParticleSwarms.jl#c4b5cba`
⌃ [31c91b34] SciMLBenchmarks v0.2.1
⌃ [90137ffa] StaticArrays v1.9.25
  [44d3d7a6] Weave v0.10.12
Info Packages marked with ⌃ and ⌅ have new versions available. Those with ⌃ may be upgradable, but those with ⌅ are restricted by compatibility constraints from upgrading. To see why use `status --outdated`
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/PSOGlobalOptimization/Manifest.toml`
⌃ [47edcb42] ADTypes v1.24.0
  [14f7f29c] AMD v0.5.4
  [621f4979] AbstractFFTs v1.5.0
  [1520ce14] AbstractTrees v0.4.5
  [7d9f7c33] Accessors v0.1.46
⌃ [79e6a3ab] Adapt v4.8.0
  [4f381ef7] AdaptiveArrayPools v0.3.12
  [35492f91] AdaptivePredicates v1.2.0
  [66dad0bd] AliasTables v1.1.3
  [27a7e980] Animations v0.4.2
⌃ [4fba245c] ArrayInterface v7.30.2
⌃ [a9b6321e] Atomix v1.2.1
  [67c07d97] Automa v1.2.0
  [13072b0f] AxisAlgorithms v1.1.0
  [39de3d68] AxisArrays v0.4.8
  [ab4f0b2a] BFloat16s v0.6.5
  [18cc8868] BaseDirs v1.4.0
⌃ [a134a8b2] BlackBoxOptim v0.6.12
  [4552ee2b] BlackBoxOptimizationBenchmarking v2.1.0
⌃ [70df07ce] BracketingNonlinearSolve v1.12.8
⌅ [fa961155] CEnum v0.5.0
  [96374032] CRlibm v1.2.0
⌃ [052768ef] CUDA v6.2.2
⌅ [bd0ed864] CUDACore v6.2.2
⌅ [9ec180c6] CUDATools v6.2.2
  [1af6417a] CUDA_Runtime_Discovery v2.1.2
⌅ [9e67e8f6] CUPTI v6.2.2
  [159f3aea] Cairo v1.1.1
  [13f3f980] CairoMakie v0.15.17
⌃ [d360d2e6] ChainRulesCore v1.26.8
  [6b39b394] CodecZstd v0.8.7
  [a2cac450] ColorBrewer v0.4.2
  [35d6a980] ColorSchemes v3.32.0
  [3da002f7] ColorTypes v0.12.5
  [c3611d14] ColorVectorSpace v0.11.3
  [5ae59095] Colors v0.13.4
  [861a8166] Combinatorics v1.1.0
  [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
  [34da2185] Compat v4.18.1
  [a33af91c] CompositionsBase v0.1.2
  [95dc2771] ComputePipeline v0.1.9
⌃ [2569d6c7] ConcreteStructs v0.2.8
⌃ [992eb4ea] CondaPkg v0.2.33
  [88cd18e8] ConsoleProgressMonitor v0.1.2
  [187b0558] ConstructionBase v1.6.1
  [d38c429a] Contour v0.6.3
  [b7a15901] CoreMath v0.1.0
  [a8cc5b0e] Crayons v4.2.0
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [927a84f5] DelaunayTriangulation v1.7.0
  [8bb1440f] DelimitedFiles v1.9.1
⌃ [2b5f629d] DiffEqBase v7.21.6
⌃ [071ae1c0] DiffEqGPU v3.21.6
  [163ba53b] DiffResults v1.1.0
⌃ [b552c78f] DiffRules v1.18.0
  [a0c0ee7d] DifferentiationInterface v0.7.22
  [b4f34e82] Distances v0.10.12
⌃ [31c24e10] Distributions v0.25.135
⌅ [ffbed154] DocStringExtensions v0.9.5
  [4e289a0a] EnumX v1.0.7
⌃ [7da242da] Enzyme v0.13.220
⌃ [f151be2c] EnzymeCore v0.8.28
⌃ [86b6b26d] Evolutionary v0.12.3
⌃ [429591f6] ExactPredicates v2.2.9
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [b86e33f2] FFTA v0.3.3
⌅ [7034ab61] FastBroadcast v1.5.1
  [9aa1b823] FastClosures v0.3.2
  [9ea80cae] FastInterpolations v0.4.20
⌃ [a4df4552] FastPower v1.5.1
  [5789e2e9] FileIO v1.20.0
  [8fc22ac5] FilePaths v0.9.0
⌃ [48062228] FilePathsBase v0.9.24
  [1a297f60] FillArrays v1.19.0
⌃ [64ca27bc] FindFirstFunctions v3.4.1
⌃ [6a86dc24] FiniteDiff v2.33.0
⌅ [53c48c17] FixedPointNumbers v0.8.6
  [1fa38f19] Format v1.3.7
⌃ [f6369f11] ForwardDiff v1.5.0
  [b38be410] FreeType v4.1.1
  [663a7486] FreeTypeAbstraction v0.10.8
  [069b7b12] FunctionWrappers v1.1.3
⌃ [77dc65aa] FunctionWrappersWrappers v1.13.0
⌅ [0c68f7d7] GPUArrays v11.5.16
⌅ [46192b85] GPUArraysCore v0.2.1
⌅ [61eb1bfa] GPUCompiler v1.23.0
⌃ [096a3bc2] GPUToolbox v3.6.0
⌃ [a0844989] Gamma v1.2.1
  [5c1252a2] GeometryBasics v0.5.13
  [a2bd30eb] Graphics v1.1.3
  [3955a311] GridLayoutBase v0.11.3
  [076d061b] HashArrayMappedTries v0.2.0
  [5880b2e8] HelpPlots v1.1.1
⌅ [eafb193a] Highlights v0.5.3
  [34004b35] HypergeometricFunctions v0.3.31
  [2803e5a7] ImageAxes v0.6.12
  [c817782e] ImageBase v0.1.7
  [a09fc81d] ImageCore v0.10.5
  [82e4d734] ImageIO v0.6.10
  [bc367c6b] ImageMetadata v0.9.10
  [9b13fd28] IndirectArrays v1.0.0
  [d25df0c9] Inflate v0.1.5
  [842dd82b] InlineStrings v2.0.1
  [18e54dd8] IntegerMathUtils v0.1.4
  [a98d9a8b] Interpolations v0.16.3
⌃ [d1acc4aa] IntervalArithmetic v1.0.14
  [8197267c] IntervalSets v0.7.15
  [3587e190] InverseFunctions v0.1.18
  [41ab1584] InvertedIndices v1.3.1
  [92d709cd] IrrationalConstants v0.2.7
  [f1662d9f] Isoband v0.1.1
  [c8e1da08] IterTools v1.11.0
  [82899510] IteratorInterfaceExtensions v1.0.0
  [692b3bcd] JLLWrappers v1.8.0
⌅ [358108f5] JMcDM v0.7.24
⌅ [682c06a0] JSON v0.21.4
  [0f8b85d8] JSON3 v1.14.4
  [b835a17e] JpegTurbo v0.1.6
⌅ [63c18a36] KernelAbstractions v0.9.48
  [5ab0869b] KernelDensity v0.6.13
⌃ [ba0b0d4f] Krylov v0.10.12
⌃ [2faa5264] LHLFactorization v2.2.2
⌅ [929cbde3] LLVM v9.13.2
  [8b046642] LLVMLoopInfo v1.0.0
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [73f95e8e] LatticeRules v0.0.2
  [21706172] LazyJLLWrappers v1.2.7
  [8cdb02fc] LazyModules v0.3.1
  [1d6d02ad] LeftChildRightSiblingTrees v0.3.0
⌃ [87fe0de2] LineSearch v0.1.20
  [d3d80556] LineSearches v7.8.2
⌃ [7ed4a6bd] LinearSolve v5.18.3
  [2ab3a3ac] LogExpFunctions v1.0.6
⌃ [e6f89c97] LoggingExtras v1.2.0
⌃ [1914dd2f] MacroTools v0.5.16
  [ee78f7c6] Makie v0.24.17
  [dbb5928d] MappedArrays v0.4.3
  [0a4f8689] MathTeXEngine v0.6.9
⌃ [bb5d69b7] MaybeInplace v0.1.8
  [c03570c3] Memoize v0.4.4
  [bcdb8e00] Metaheuristics v3.6.1
⌃ [0b3b1443] MicroMamba v0.1.15
  [e1d29d7a] Missings v1.2.1
  [e94cdb99] MosaicViews v0.3.4
⌃ [46d2c3a1] MuladdMacro v0.2.7
  [ffc61752] Mustache v1.1.0
  [d41bc354] NLSolversBase v8.0.1
⌃ [76087f3c] NLopt v1.2.1
⌅ [611af6d1] NVML v6.2.2
  [5da4648a] NVTX v1.0.3
⌃ [77ba4419] NaNMath v1.1.5
  [f09324ee] Netpbm v1.1.1
⌃ [be0214bd] NonlinearSolveBase v2.55.1
⌅ [d8793406] ObjectFile v0.5.1
⌃ [510215fc] Observables v0.5.5
  [6fe1bfb0] OffsetArrays v1.18.0
  [52e1d378] OpenEXR v0.3.3
  [429524aa] Optim v2.3.2
⌃ [7f7a1694] Optimization v5.9.1
⌃ [3e6eede4] OptimizationBBO v0.4.13
⌃ [bca83a33] OptimizationBase v5.10.1
⌃ [cb963754] OptimizationEvolutionary v0.4.16
⌃ [3aafef2f] OptimizationMetaheuristics v0.3.14
⌃ [4e6fcdb7] OptimizationNLopt v0.3.20
⌃ [36348300] OptimizationOptimJL v0.4.23
⌃ [cce07bd8] OptimizationSciPy v0.4.12
  [bac558e1] OrderedCollections v2.0.3
  [90014a1f] PDMats v0.11.41
  [f57f5aa1] PNGFiles v0.4.5
  [19eb6ba3] Packing v0.5.1
  [5432bcbf] PaddedViews v0.5.12
  [ab63da0c] ParallelParticleSwarms v1.6.5 `https://github.com/AdityaPandeyCN/ParallelParticleSwarms.jl#c4b5cba`
  [d96e819e] Parameters v0.13.1
⌅ [69de0a69] Parsers v2.8.11
  [fa939f87] Pidfile v1.3.0
⌃ [eebad327] PkgVersion v0.3.3
  [995b91a9] PlotUtils v1.5.1
  [647866c9] PolygonOps v0.1.2
  [2dfb63ee] PooledArrays v1.4.3
  [85a6dd25] PositiveFactorizations v0.2.4
⌃ [d236fae5] PreallocationTools v1.7.1
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [27ebfcd6] Primes v0.5.7
  [33c8b6b6] ProgressLogging v0.1.6
  [92933f4c] ProgressMeter v1.13.0
  [43287f4e] PtrArrays v1.4.0
⌃ [0c0d3e7f] PureKLU v1.6.0
⌃ [6099a3de] PythonCall v0.9.36
  [4b34888f] QOI v1.0.3
  [1fd47b50] QuadGK v2.11.3
⌅ [8a4e6c94] QuasiMonteCarlo v0.4.4
  [74087812] Random123 v1.7.1
  [e6cf234a] RandomNumbers v1.6.0
  [b3c3ace0] RangeArrays v0.3.2
  [c84ed2f1] Ratios v0.4.5
⌃ [a3311ec8] ReactantCore v0.1.27
  [3cdcf5f2] RecipesBase v1.4.0
⌃ [731186ca] RecursiveArrayTools v4.5.6
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
⌃ [9fe22ead] RespecializeParams v1.3.0
  [79098fc4] Rmath v0.9.0
⌃ [f2b01f46] Roots v3.0.15
⌃ [5eaf0fd0] RoundingEmulator v0.2.1
⌃ [7e49a35a] RuntimeGeneratedFunctions v0.5.27
⌃ [fdea26ae] SIMD v3.8.2
⌃ [0bca4576] SciMLBase v3.58.0
⌃ [31c91b34] SciMLBenchmarks v0.2.1
⌃ [19f34311] SciMLJacobianOperators v0.1.20
⌃ [a6db7da4] SciMLLogging v2.1.0
⌃ [c0aeaf25] SciMLOperators v1.30.4
⌃ [431bcebd] SciMLPublic v1.3.0
⌃ [53ae85a6] SciMLStructures v1.10.6
  [7e506255] ScopedValues v1.6.2
  [6c6a2e73] Scratch v1.3.0
  [eb7571c6] SearchSpaces v0.2.1
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
⌃ [65257c39] ShaderAbstractions v0.5.1
  [73760f76] SignedDistanceFields v0.4.1
⌃ [05bca326] SimpleDiffEq v1.18.0
⌃ [727e6d20] SimpleNonlinearSolve v2.14.6
⌃ [510db2f7] SimpleOptimization v2.0.2
  [699a6c99] SimpleTraits v0.9.6
⌃ [45858cf5] Sixel v0.1.6
  [66db9d55] SnoopPrecompile v1.0.3
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
⌃ [a57abbd0] SparseColumnPivotedQR v2.1.8
  [9f842d2f] SparseConnectivityTracer v1.2.5
⌃ [0a514795] SparseMatrixColorings v0.4.29
  [276daf66] SpecialFunctions v2.9.2
  [cae243ae] StackViews v0.1.2
⌃ [90137ffa] StaticArrays v1.9.25
  [1e83bf80] StaticArraysCore v1.4.5
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
  [2913bbd2] StatsBase v0.34.14
  [4c63d2b9] StatsFuns v2.3.1
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
⌃ [09ab397b] StructArrays v0.7.4
  [53d494c1] StructIO v0.3.1
  [856f2bd8] StructTypes v1.11.1
⌃ [2efcf032] SymbolicIndexingInterface v0.3.56
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [62fd8b95] TensorCore v0.1.1
  [5d786b92] TerminalLoggers v0.1.8
  [731e570b] TiffImages v0.11.10
  [a759f4b9] TimerOutputs v1.2.3
  [e689c965] Tracy v0.1.6
  [3bb67fe8] TranscodingStreams v0.11.3
  [981d1d27] TriplotBase v0.1.0
  [781d530d] TruncatedStacktraces v1.4.0
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
  [1986cc42] Unitful v1.29.0
⌅ [013be700] UnsafeAtomics v0.3.2
  [e17b2a0c] UnsafePointers v1.0.0
  [44d3d7a6] Weave v0.10.12
  [e3aaa7dc] WebP v0.1.3
  [efce3f68] WoodburyMatrices v1.1.0
  [ddb6d928] YAML v0.4.18
  [700de1a5] ZygoteRules v0.2.8
⌅ [182d3088] cuBLAS v6.2.2
⌅ [533571aa] cuFFT v6.2.2
⌅ [20fd9a0b] cuRAND v6.2.2
⌅ [887afef0] cuSOLVER v6.2.2
⌅ [b26da814] cuSPARSE v6.2.2
⌃ [6e34b625] Bzip2_jll v1.0.9+0
  [4e9b3aee] CRlibm_jll v1.0.3+0
⌅ [d1e2174e] CUDA_Compiler_jll v0.4.4+1
⌅ [4ee394cb] CUDA_Driver_jll v13.3.1+0
⌅ [76a88914] CUDA_Runtime_jll v0.23.0+1
  [83423d85] Cairo_jll v1.18.8+1
  [a38c48d9] CoreMath_jll v0.1.0+0
⌅ [5ae413db] EarCut_jll v2.2.4+0
⌅ [7cc45869] Enzyme_jll v0.0.310+0
⌃ [2e619515] Expat_jll v2.10.0+0
⌃ [b22a6f82] FFMPEG_jll v9.0.2+0
  [a3f928ae] Fontconfig_jll v2.18.4+0
⌅ [d7e528f0] FreeType2_jll v2.14.3+1
  [559328eb] FriBidi_jll v1.0.19+0
⌅ [b0724c58] GettextRuntime_jll v0.22.4+0
  [59f7168a] Giflib_jll v6.1.3+0
⌃ [7746bdde] Glib_jll v2.90.1+0
  [3b182d85] Graphite2_jll v1.3.16+0
⌃ [2e76f6c2] HarfBuzz_jll v100.15001.0+0
  [905a6f67] Imath_jll v3.2.2+0
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
⌃ [aacddb02] JpegTurbo_jll v3.2.1+0
⌃ [9c1d0b0a] JuliaNVTXCallbacks_jll v0.2.1+0
⌃ [c1c5ebd0] LAME_jll v3.100.3+0
⌃ [88015f11] LERC_jll v4.3.0+0
⌅ [dad2f222] LLVMExtra_jll v0.0.47+0
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
  [ad6e5548] LibTracyClient_jll v0.13.1+0
⌅ [e9f186c6] Libffi_jll v3.4.7+0
⌃ [7e76a0d4] Libglvnd_jll v1.7.1+1
⌃ [94ce4f54] Libiconv_jll v1.18.1
  [4b2f31a3] Libmount_jll v2.42.4+0
  [89763e89] Libtiff_jll v4.7.3+0
  [38a345b3] Libuuid_jll v2.42.4+0
  [856f044c] MKL_jll v2025.2.0+0
  [079eb43e] NLopt_jll v2.11.0+0
⌅ [ef6e0fe3] NVPTX_LLVM_Backend_jll v22.1.7+1
  [e98f9f5b] NVTX_jll v3.2.2+0
  [e7412a2a] Ogg_jll v1.3.6+0
  [6cdc7f73] OpenBLASConsistentFPCSR_jll v0.3.34+0
⌃ [18a262bb] OpenEXR_jll v3.5.4+0
⌅ [95196869] OpenJPH_jll v0.32.0+0
  [efe28fd5] OpenSpecFun_jll v0.5.6+0
  [91d4177d] Opus_jll v1.6.1+0
⌃ [36c8627f] Pango_jll v1.58.2+0
  [30392449] Pixman_jll v0.46.4+0
  [f50d1b31] Rmath_jll v0.5.2+0
⌃ [ffd25f8a] XZ_jll v5.8.4+0
⌃ [4f6342f7] Xorg_libX11_jll v1.8.14+0
  [0c0b7dd1] Xorg_libXau_jll v1.0.13+0
  [a3789734] Xorg_libXdmcp_jll v1.1.6+0
  [1082639a] Xorg_libXext_jll v1.3.8+0
  [d091e8ba] Xorg_libXfixes_jll v6.0.2+0
  [ea2f1a96] Xorg_libXrender_jll v0.9.13+0
⌃ [a65dc6b1] Xorg_libpciaccess_jll v0.19.0+0
  [c7cfdc94] Xorg_libxcb_jll v1.17.1+0
  [c5fb5394] Xorg_xtrans_jll v1.6.0+0
⌃ [3161d3a3] Zstd_jll v1.5.7+2
  [1e29f10c] demumble_jll v1.3.0+0
  [9a68df92] isoband_jll v0.2.4+0
  [a4ae2306] libaom_jll v3.15.3+0
  [0ac62f75] libass_jll v0.17.5+0
⌃ [46979653] libdeflate_jll v1.26.0+1
  [8e53e030] libdrm_jll v2.4.134+0
⌅ [f638f0a6] libfdk_aac_jll v2.0.4+0
  [b53b4c65] libpng_jll v1.6.59+1
  [075b6546] libsixel_jll v1.80.702+0
  [9a156e7d] libva_jll v2.24.1+0
  [f27f6e37] libvorbis_jll v1.3.8+0
  [c5f90fcd] libwebp_jll v1.6.1+0
  [f8abcde7] micromamba_jll v2.3.1+0
  [1317d2d5] oneTBB_jll v2023.1.0+0
⌃ [4d7b5844] pixi_jll v0.76.2+0
⌅ [1270edf5] x264_jll v10164.0.1+0
⌅ [dfaa095f] x265_jll v4.1.0+0
  [0dad84c5] ArgTools v1.1.2
  [56f22d72] Artifacts v1.11.0
  [2a0f44e3] Base64 v1.11.0
  [8bf52ea8] CRC32c v1.11.0
  [ade2ca70] Dates v1.11.0
  [8ba89e20] Distributed v1.11.0
  [f43a241f] Downloads v1.7.0
  [7b1f6079] FileWatching v1.11.0
  [9fa8497b] Future v1.11.0
  [b77e0a4c] InteractiveUtils v1.11.0
  [ac6e5ff7] JuliaSyntaxHighlighting v1.12.0
  [4af54fe1] LazyArtifacts v1.11.0
  [b27032c2] LibCURL v0.6.4
  [76f85450] LibGit2 v1.11.0
  [8f399da3] Libdl v1.11.0
  [37e2e46d] LinearAlgebra v1.12.0
  [56ddb016] Logging v1.11.0
  [d6f4376e] Markdown v1.11.0
  [a63ad114] Mmap v1.11.0
  [ca575930] NetworkOptions v1.3.0
  [44cfe95a] Pkg v1.12.1
  [de0858da] Printf v1.11.0
  [3fa0cd96] REPL v1.11.0
  [9a3f8284] Random v1.11.0
  [ea8e919c] SHA v0.7.0
  [9e88b42a] Serialization v1.11.0
  [1a1011a3] SharedArrays v1.11.0
  [6462fe0b] Sockets v1.11.0
  [2f01184e] SparseArrays v1.12.0
  [f489334b] StyledStrings v1.11.0
  [4607b0f0] SuiteSparse
  [fa267f1f] TOML v1.0.3
  [a4e569a6] Tar v1.10.0
  [8dfed614] Test v1.11.0
  [cf7118a7] UUIDs v1.11.0
  [4ec0a83e] Unicode v1.11.0
  [e66e0078] CompilerSupportLibraries_jll v1.3.1+2
  [deac9b47] LibCURL_jll v8.15.0+0
  [e37daf67] LibGit2_jll v1.9.0+0
  [29816b5a] LibSSH2_jll v1.11.3+1
  [14a3606d] MozillaCACerts_jll v2025.11.4
  [4536629a] OpenBLAS_jll v0.3.29+0
  [05823500] OpenLibm_jll v0.8.7+0
  [458c3c95] OpenSSL_jll v3.5.6+0
  [efcefdf7] PCRE2_jll v10.44.0+1
  [bea87d4a] SuiteSparse_jll v7.8.3+2
  [83775a58] Zlib_jll v1.3.1+2
  [8e850b90] libblastrampoline_jll v5.15.0+0
  [8e850ede] nghttp2_jll v1.64.0+1
  [3f19e933] p7zip_jll v17.7.0+0
Info Packages marked with ⌃ and ⌅ have new versions available. Those with ⌃ may be upgradable, but those with ⌅ are restricted by compatibility constraints from upgrading. To see why use `status --outdated -m`
```

