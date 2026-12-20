---
author: "Prashant Andoriya"
title: "CUTEst Unconstrained Optimization.jl Benchmarks"
---


# CUTEst Unconstrained Optimization.jl Benchmarks

This benchmark runs unconstrained problems from the
[CUTEst](https://github.com/JuliaSmoothOptimizers/CUTEst.jl) test set through the
Optimization.jl interface using `OptimizationNLPModels`. The problem class is selected with
`CUTEst.select_sif_problems(contype = "unc")`, i.e. problems with no constraints and no
variable bounds.

All four CUTEst pages in this folder (`CUTEst_unconstrained`, `CUTEst_bounded`,
`CUTEst_unbounded`, `CUTEst_quadratic`) share the harness in `cutest_benchmark_utils.jl`,
which defines the selection constants, the solver constructors, the run loop, and the
summary and plotting helpers. The prose below describes the harness as it stands on this
page; refinements to the solver sets, solution-quality metrics, performance profiles,
problem selection, and timing methodology are tracked in
[SciMLBenchmarks#1857](https://github.com/SciML/SciMLBenchmarks.jl/issues/1857).

This page supersedes the former `CUTEst_safe_solvers.jmd`, which was removed in
[#1594](https://github.com/SciML/SciMLBenchmarks.jl/pull/1594). That page ran the same
`contype = "unc"` problem set with a three-solver subset (`LBFGS`, `ConjugateGradient`,
`NelderMead`) of the solvers used here and a copy of the run loop, so it duplicated this
page with less coverage and was dropped when the pages were consolidated onto the shared
harness.

## Setup

Solvers are grouped by class. Local convergence-based methods (quasi-Newton `LBFGS`,
`BFGS`, NLopt `LD_LBFGS`; `ConjugateGradient`; `Newton` and `NewtonTrustRegion` using the
NLPModels Hessian; derivative-free `NelderMead` and NLopt `LN_BOBYQA`) report success
through their return code. The global heuristics `SimulatedAnnealing` and `ParticleSwarm`
run until `maxiters` and the Optimisers.jl rule `Adam` takes exactly `maxiters` gradient
steps; neither signals convergence, so they are summarized separately with completion
rate and time only and are excluded from the success-rate plot. Every solve on this page
is capped at `unconstrained_timeout_seconds`, which is tighter than the shared default so
that the larger solver set keeps a bounded worst-case runtime.

```julia
ENV["GKSwstype"] = "100"

using CUTEst
using DataFrames
using Plots
using StatsPlots
using StatsBase: countmap
using Statistics
using Printf

include(joinpath(isdefined(Main, :WEAVE_ARGS) ? WEAVE_ARGS[:folder] : @__DIR__,
    "cutest_benchmark_utils.jl"))
```

```
plot_work_precision (generic function with 1 method)
```





## Problem selection

`select_safe_problems` sorts candidate names, filters the measured skip map and size limits,
then selects up to `max_problems` across the 1–10, 11–100, and 101–`max_var` variable
buckets. It samples each name-sorted bucket evenly, redistributing quotas when a bucket has
fewer candidates. Size strata come from CUTEst's public selection filters. The selected
and eligible counts are printed per bucket. This page sets `max_con = 0` because its
problems are unconstrained.

```julia
println("MAX_PROBLEMS_PER_CATEGORY = ", MAX_PROBLEMS_PER_CATEGORY)
println("MAX_NVAR = ", MAX_NVAR)
println("SOLVE_MAXITERS = ", SOLVE_MAXITERS)
println("SOLVE_TIMEOUT_SECONDS = ", SOLVE_TIMEOUT_SECONDS)
println("KNOWN_BAD_PROBLEMS = ", join(sort(collect(keys(KNOWN_BAD_PROBLEMS))), ", "))

unconstrained_candidates = collect(
    CUTEst.select_sif_problems(contype = "unc", max_var = MAX_NVAR, max_con = 0),
)
unconstrained_problems = select_safe_problems(
    unconstrained_candidates;
    max_var = MAX_NVAR,
    max_con = 0,
)

println("Selected unconstrained problems: ", length(unconstrained_problems))
println(join(unconstrained_problems, ", "))

_, unconstrained_size_buckets = classification_buckets(
    MAX_NVAR, 0, NVAR_BUCKET_EDGES,
)
selected_size_buckets = zeros(Int, length(NVAR_BUCKET_EDGES) + 1)
for name in unconstrained_problems
    bucket = get(unconstrained_size_buckets, uppercase(name), 0)
    @assert bucket > 0 "selected problem $name is absent from CUTEst variable-count filters"
    selected_size_buckets[bucket] += 1
end
@assert all(>(0), selected_size_buckets) "unconstrained selection must cover every variable-size bucket"
@assert select_safe_problems(reverse(unconstrained_candidates); max_var = MAX_NVAR, max_con = 0) ==
    unconstrained_problems "selection must not depend on CUTEst candidate order"
```

```
MAX_PROBLEMS_PER_CATEGORY = 50
MAX_NVAR = 1000
SOLVE_MAXITERS = 1000
SOLVE_TIMEOUT_SECONDS = 90.0
KNOWN_BAD_PROBLEMS = 
Selected 50 of 198 eligible problems (selected/eligible per bucket): 1-10 v
ars: 17/134, 11-100 vars: 17/40, 101-1000 vars: 16/24
Selected unconstrained problems: 50
AKIVA, BRKMCC, CHWIRUT2LS, DENSCHNB, ECKERLE4LS, GAUSS2LS, HATFLDD, HILBERT
A, JUDGE, LSC1LS, MGH17LS, PALMER1C, PALMER8C, RECIPELS, SNAIL, VESUVIALS, 
ZANGWIL2, BA-L1LS, CHNROSNB, DIAMON3DLS, DMN15103LS, DMN37142LS, ERRINROS, 
HYDC20LS, LRCOVTYPE, LUKSAN11LS, LUKSAN14LS, LUKSAN16LS, LUKSAN22LS, METHAN
B8LS, PARKCH, SENSORS, TOINTQOR, WATSON, 10FOLDTRLS, ARGLINB, ARGLINC, BROW
NAL, COATING, EXTROSNB, FLETCHCR, INTEQNELS, KSSLS, LRW1A, LRW8A, MNISTS5LS
, OSCIPATH, PENALTY2, PENALTY3, VARDIM
Selected 50 of 198 eligible problems (selected/eligible per bucket): 1-10 v
ars: 17/134, 11-100 vars: 17/40, 101-1000 vars: 16/24
```





## Solvers

`UNCONSTRAINED_SOLVERS` lists eleven algorithms spanning Optim.jl
(`LBFGS`, `BFGS`, `ConjugateGradient`, `Newton`, `NewtonTrustRegion`, `NelderMead`,
`SimulatedAnnealing`, `ParticleSwarm`), NLopt (`LD_LBFGS`, `LN_BOBYQA`), and Optimisers.jl
(`Adam`). Each is constructed with its default options. Gradients (and Hessians for the
Newton class) come from the NLPModels interface, so derivative-based methods use CUTEst's
analytic derivatives rather than finite differences. `Adam` is the exception: the
Optimisers path needs an `fg` closure, which `build_problem` supplies from
`NLPModels.objgrad!` for that class only. Every solve is called with
`maxiters = SOLVE_MAXITERS` and `maxtime = unconstrained_timeout_seconds` (both timing
runs of a pair share that cap). Budget-limited solvers are summarized separately from
local convergence-based ones; see the Setup section.

## Run

Each (problem, solver) pair is solved twice by `run_single_solve` after a per-solver
warm-up: the first run measures wall-clock time including any remaining compilation
(`first_solve_secs`, `compile_secs`), and the second run on a fresh
`OptimizationProblem` is the primary `secs` metric. If the first run already hits
`MaxTime` (or otherwise exceeds the page `maxtime`), the second run is skipped so a
timed-out pair costs one cap, not two. A row also records `solver_class`, the return
code as reported by Optimization.jl, and a `status` of `OK` when `solve` returned,
`FAILED` when it threw, or `LOAD_FAILED` when the CUTEst problem could not be
constructed. `solver_reported_secs` is `sol.stats.time` when the backend provides it.
`run_benchmarks` errors if a category is degenerate (too few completed rows or a solver
with zero completions), so a broken environment fails the build instead of producing an
empty page.

```julia
# Worst case: 50 problems x 11 solvers x 30 s = 16,500 s, below the 22,500 s bound the
# previous 5-solver / 90 s configuration had.
unconstrained_timeout_seconds = 30.0

unc_results = run_benchmarks(
    "unconstrained",
    unconstrained_problems,
    UNCONSTRAINED_SOLVERS;
    maxtime = unconstrained_timeout_seconds,
)

display(unc_results)
```

```
Hard timeout: 120.0s per solve (worker process)
      From worker 2:	[ Info: Using local problem directory: /home/fleet/.ju
lia/artifacts/447005f21c5764d18f6ace9915318fb802f6c548/optrove-sif-0b335a4b
1a3c
      From worker 2:	[ Info: Call set_mastsif() if you want to use the full
 SIF collection.
Benchmark worker 2 ready (startup 16.4s)

Warming up solvers (JIT), results are not benchmarked:
  LBFGS              ROSENBR                  OK Success first 2.457s compi
le 2.456s clean 0.000s (total 5.019s)
  BFGS               ROSENBR                  OK Success first 1.036s compi
le 1.035s clean 0.000s (total 1.504s)
  NLopt_LD_LBFGS     ROSENBR                  OK Success first 0.513s compi
le 0.508s clean 0.000s (total 1.003s)
  ConjugateGradient  ROSENBR                  OK Success first 1.020s compi
le 1.019s clean 0.000s (total 1.504s)
  Newton             ROSENBR                  OK Success first 1.949s compi
le 1.948s clean 0.000s (total 2.504s)
  NewtonTrustRegion  ROSENBR                  OK Success first 1.340s compi
le 1.339s clean 0.000s (total 2.004s)
  NelderMead         ROSENBR                  OK Success first 1.310s compi
le 1.309s clean 0.000s (total 1.502s)
  NLopt_LN_BOBYQA    ROSENBR                  OK Success first 0.001s compi
le 0.000s clean 0.001s (total 0.503s)
  SimulatedAnnealing ROSENBR                  OK MaxIters first 0.453s comp
ile 0.451s clean 0.002s (total 1.002s)
  ParticleSwarm      ROSENBR                  OK MaxIters first 1.078s comp
ile 1.074s clean 0.004s (total 1.503s)
  Adam               ROSENBR                  OK Default first 2.182s compi
le 2.179s clean 0.003s (total 2.504s)

Running unconstrained benchmarks
Problems: 50
Solvers: LBFGS, BFGS, NLopt_LD_LBFGS, ConjugateGradient, Newton, NewtonTrus
tRegion, NelderMead, NLopt_LN_BOBYQA, SimulatedAnnealing, ParticleSwarm, Ad
am
Per-solve time cap: 30.0 s
  LBFGS              AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.256s)
  BFGS               AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.253s)
  NLopt_LD_LBFGS     AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.260s)
  ConjugateGradient  AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.260s)
  Newton             AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.253s)
  NewtonTrustRegion  AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.260s)
  NelderMead         AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.259s)
  NLopt_LN_BOBYQA    AKIVA                    OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.261s)
  SimulatedAnnealing AKIVA                    OK MaxIters 0.003s (first 0.0
03s, compile 0.000s, decode 0.259s)
  ParticleSwarm      AKIVA                    OK MaxIters 0.006s (first 0.0
06s, compile 0.000s, decode 0.254s)
  Adam               AKIVA                    OK Default 0.005s (first 0.00
5s, compile 0.000s, decode 0.262s)
  LBFGS              BRKMCC                   OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.156s)
  BFGS               BRKMCC                   OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.161s)
  NLopt_LD_LBFGS     BRKMCC                   OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.161s)
  ConjugateGradient  BRKMCC                   OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.162s)
  Newton             BRKMCC                   OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.161s)
  NewtonTrustRegion  BRKMCC                   OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.166s)
  NelderMead         BRKMCC                   OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.161s)
  NLopt_LN_BOBYQA    BRKMCC                   OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.162s)
  SimulatedAnnealing BRKMCC                   OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.156s)
  ParticleSwarm      BRKMCC                   OK MaxIters 0.004s (first 0.0
04s, compile 0.000s, decode 0.164s)
  Adam               BRKMCC                   OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.161s)
  LBFGS              CHWIRUT2LS               OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.170s)
  BFGS               CHWIRUT2LS               OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.170s)
  NLopt_LD_LBFGS     CHWIRUT2LS                    From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.050s, compile 0.049s, decode 0.170s)
  ConjugateGradient  CHWIRUT2LS               OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.169s)
  Newton             CHWIRUT2LS               OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.170s)
  NewtonTrustRegion  CHWIRUT2LS               OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.169s)
  NelderMead         CHWIRUT2LS               OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.171s)
  NLopt_LN_BOBYQA    CHWIRUT2LS               OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.163s)
  SimulatedAnnealing CHWIRUT2LS               OK MaxIters 0.003s (first 0.0
03s, compile 0.000s, decode 0.185s)
  ParticleSwarm      CHWIRUT2LS               OK MaxIters 0.006s (first 0.0
07s, compile 0.000s, decode 0.165s)
  Adam               CHWIRUT2LS               OK Default 0.006s (first 0.00
5s, compile 0.000s, decode 0.164s)
  LBFGS              DENSCHNB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.160s)
  BFGS               DENSCHNB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.160s)
  NLopt_LD_LBFGS     DENSCHNB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.160s)
  ConjugateGradient  DENSCHNB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.164s)
  Newton             DENSCHNB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.161s)
  NewtonTrustRegion  DENSCHNB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.161s)
  NelderMead         DENSCHNB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.160s)
  NLopt_LN_BOBYQA    DENSCHNB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.160s)
  SimulatedAnnealing DENSCHNB                 OK MaxIters 0.021s (first 0.0
02s, compile 0.000s, decode 0.156s)
  ParticleSwarm      DENSCHNB                 OK MaxIters 0.004s (first 0.0
04s, compile 0.000s, decode 0.162s)
  Adam               DENSCHNB                 OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.162s)
  LBFGS              ECKERLE4LS               OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.175s)
  BFGS               ECKERLE4LS               OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.176s)
  NLopt_LD_LBFGS     ECKERLE4LS               OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.175s)
  ConjugateGradient  ECKERLE4LS               OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.175s)
  Newton             ECKERLE4LS               OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.169s)
  NewtonTrustRegion  ECKERLE4LS               OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.167s)
  NelderMead         ECKERLE4LS               OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.175s)
  NLopt_LN_BOBYQA    ECKERLE4LS               OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.170s)
  SimulatedAnnealing ECKERLE4LS               OK MaxIters 0.003s (first 0.0
03s, compile 0.000s, decode 0.175s)
  ParticleSwarm      ECKERLE4LS               OK MaxIters 0.006s (first 0.0
06s, compile 0.000s, decode 0.173s)
  Adam               ECKERLE4LS               OK Default 0.004s (first 0.00
4s, compile 0.000s, decode 0.175s)
  LBFGS              GAUSS2LS                 OK Success 0.033s (first 0.03
3s, compile 0.000s, decode 0.184s)
  BFGS               GAUSS2LS                 OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.184s)
  NLopt_LD_LBFGS     GAUSS2LS                      From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.001s (first 0.001s, compile 0.000s, decode 0.187s)
  ConjugateGradient  GAUSS2LS                 OK MaxIters 0.045s (first 0.0
46s, compile 0.000s, decode 0.184s)
  Newton             GAUSS2LS                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.177s)
  NewtonTrustRegion  GAUSS2LS                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.184s)
  NelderMead         GAUSS2LS                 OK Success 0.008s (first 0.00
8s, compile 0.000s, decode 0.184s)
  NLopt_LN_BOBYQA    GAUSS2LS                 OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.184s)
  SimulatedAnnealing GAUSS2LS                 OK MaxIters 0.017s (first 0.0
17s, compile 0.000s, decode 0.184s)
  ParticleSwarm      GAUSS2LS                 OK MaxIters 0.085s (first 0.0
84s, compile 0.000s, decode 0.185s)
  Adam               GAUSS2LS                 OK Default 0.029s (first 0.02
9s, compile 0.000s, decode 0.184s)
  LBFGS              HATFLDD                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.168s)
  BFGS               HATFLDD                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.170s)
  NLopt_LD_LBFGS     HATFLDD                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.164s)
  ConjugateGradient  HATFLDD                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.168s)
  Newton             HATFLDD                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.168s)
  NewtonTrustRegion  HATFLDD                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.174s)
  NelderMead         HATFLDD                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.171s)
  NLopt_LN_BOBYQA    HATFLDD                  OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.177s)
  SimulatedAnnealing HATFLDD                  OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.183s)
  ParticleSwarm      HATFLDD                  OK MaxIters 0.005s (first 0.0
05s, compile 0.000s, decode 0.182s)
  Adam               HATFLDD                  OK Default 0.003s (first 0.00
4s, compile 0.000s, decode 0.173s)
  LBFGS              HILBERTA                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.156s)
  BFGS               HILBERTA                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.156s)
  NLopt_LD_LBFGS     HILBERTA                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.178s)
  ConjugateGradient  HILBERTA                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.156s)
  Newton             HILBERTA                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.160s)
  NewtonTrustRegion  HILBERTA                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.177s)
  NelderMead         HILBERTA                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.174s)
  NLopt_LN_BOBYQA    HILBERTA                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.169s)
  SimulatedAnnealing HILBERTA                 OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.154s)
  ParticleSwarm      HILBERTA                 OK MaxIters 0.004s (first 0.0
04s, compile 0.000s, decode 0.170s)
  Adam               HILBERTA                 OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.171s)
  LBFGS              JUDGE                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.175s)
  BFGS               JUDGE                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.161s)
  NLopt_LD_LBFGS     JUDGE                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.184s)
  ConjugateGradient  JUDGE                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.158s)
  Newton             JUDGE                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.165s)
  NewtonTrustRegion  JUDGE                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.161s)
  NelderMead         JUDGE                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.158s)
  NLopt_LN_BOBYQA    JUDGE                    OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.155s)
  SimulatedAnnealing JUDGE                    OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.159s)
  ParticleSwarm      JUDGE                    OK MaxIters 0.004s (first 0.0
04s, compile 0.000s, decode 0.161s)
  Adam               JUDGE                    OK Default 0.004s (first 0.02
3s, compile 0.000s, decode 0.158s)
  LBFGS              LSC1LS                   OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.163s)
  BFGS               LSC1LS                   OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.166s)
  NLopt_LD_LBFGS     LSC1LS                   OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.169s)
  ConjugateGradient  LSC1LS                   OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.168s)
  Newton             LSC1LS                   OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.166s)
  NewtonTrustRegion  LSC1LS                   OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.188s)
  NelderMead         LSC1LS                   OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.163s)
  NLopt_LN_BOBYQA    LSC1LS                   OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.165s)
  SimulatedAnnealing LSC1LS                   OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.167s)
  ParticleSwarm      LSC1LS                   OK MaxIters 0.003s (first 0.0
04s, compile 0.000s, decode 0.166s)
  Adam               LSC1LS                   OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.198s)
  LBFGS              MGH17LS                  OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.192s)
  BFGS               MGH17LS                  OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.166s)
  NLopt_LD_LBFGS     MGH17LS                       From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.001s (first 0.001s, compile 0.000s, decode 0.166s)
  ConjugateGradient  MGH17LS                  OK MaxIters 0.009s (first 0.0
09s, compile 0.000s, decode 0.192s)
  Newton             MGH17LS                  OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.168s)
  NewtonTrustRegion  MGH17LS                  OK Success 0.007s (first 0.00
8s, compile 0.000s, decode 0.168s)
  NelderMead         MGH17LS                  OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.167s)
  NLopt_LN_BOBYQA    MGH17LS                  OK MaxIters 0.004s (first 0.0
04s, compile 0.000s, decode 0.170s)
  SimulatedAnnealing MGH17LS                  OK MaxIters 0.003s (first 0.0
03s, compile 0.000s, decode 0.168s)
  ParticleSwarm      MGH17LS                  OK MaxIters 0.009s (first 0.0
09s, compile 0.000s, decode 0.188s)
  Adam               MGH17LS                  OK Default 0.005s (first 0.00
5s, compile 0.000s, decode 0.165s)
  LBFGS              PALMER1C                 OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.149s)
  BFGS               PALMER1C                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.144s)
  NLopt_LD_LBFGS     PALMER1C                      From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.143s)
  ConjugateGradient  PALMER1C                 OK MaxIters 0.005s (first 0.0
05s, compile 0.000s, decode 0.144s)
  Newton             PALMER1C                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.146s)
  NewtonTrustRegion  PALMER1C                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.142s)
  NelderMead         PALMER1C                 OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.143s)
  NLopt_LN_BOBYQA    PALMER1C                 OK MaxIters 0.005s (first 0.0
05s, compile 0.000s, decode 0.140s)
  SimulatedAnnealing PALMER1C                 OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.145s)
  ParticleSwarm      PALMER1C                 OK MaxIters 0.008s (first 0.0
08s, compile 0.000s, decode 0.145s)
  Adam               PALMER1C                 OK Default 0.004s (first 0.00
4s, compile 0.000s, decode 0.146s)
  LBFGS              PALMER8C                 OK Success 0.001s (first 0.00
2s, compile 0.000s, decode 0.142s)
  BFGS               PALMER8C                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.144s)
  NLopt_LD_LBFGS     PALMER8C                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.144s)
  ConjugateGradient  PALMER8C                 OK MaxIters 0.003s (first 0.0
04s, compile 0.000s, decode 0.143s)
  Newton             PALMER8C                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.144s)
  NewtonTrustRegion  PALMER8C                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.138s)
  NelderMead         PALMER8C                 OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.143s)
  NLopt_LN_BOBYQA    PALMER8C                 OK MaxIters 0.005s (first 0.0
05s, compile 0.000s, decode 0.145s)
  SimulatedAnnealing PALMER8C                 OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.144s)
  ParticleSwarm      PALMER8C                 OK MaxIters 0.006s (first 0.0
13s, compile 0.000s, decode 0.144s)
  Adam               PALMER8C                 OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.143s)
  LBFGS              RECIPELS                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.169s)
  BFGS               RECIPELS                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.163s)
  NLopt_LD_LBFGS     RECIPELS                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.169s)
  ConjugateGradient  RECIPELS                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.169s)
  Newton             RECIPELS                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.169s)
  NewtonTrustRegion  RECIPELS                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.169s)
  NelderMead         RECIPELS                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.168s)
  NLopt_LN_BOBYQA    RECIPELS                 OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.169s)
  SimulatedAnnealing RECIPELS                 OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.171s)
  ParticleSwarm      RECIPELS                 OK MaxIters 0.003s (first 0.0
03s, compile 0.000s, decode 0.170s)
  Adam               RECIPELS                 OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.171s)
  LBFGS              SNAIL                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.203s)
  BFGS               SNAIL                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.182s)
  NLopt_LD_LBFGS     SNAIL                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.180s)
  ConjugateGradient  SNAIL                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.182s)
  Newton             SNAIL                    OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.175s)
  NewtonTrustRegion  SNAIL                    OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.180s)
  NelderMead         SNAIL                    OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.180s)
  NLopt_LN_BOBYQA    SNAIL                    OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.185s)
  SimulatedAnnealing SNAIL                    OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.177s)
  ParticleSwarm      SNAIL                    OK MaxIters 0.004s (first 0.0
04s, compile 0.000s, decode 0.204s)
  Adam               SNAIL                    OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.182s)
  LBFGS              VESUVIALS                OK MaxIters 0.128s (first 0.1
34s, compile 0.000s, decode 0.217s)
  BFGS               VESUVIALS                OK Failure 0.019s (first 0.05
3s, compile 0.032s, decode 0.204s)
  NLopt_LD_LBFGS     VESUVIALS                     From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.001s (first 0.001s, compile 0.000s, decode 0.213s)
  ConjugateGradient  VESUVIALS                OK MaxIters 0.145s (first 0.1
48s, compile 0.000s, decode 0.210s)
  Newton             VESUVIALS                OK MaxIters 0.824s (first 0.8
15s, compile 0.000s, decode 0.211s)
  NewtonTrustRegion  VESUVIALS                OK MaxIters 0.385s (first 0.3
93s, compile 0.000s, decode 0.234s)
  NelderMead         VESUVIALS                OK MaxIters 0.051s (first 0.0
51s, compile 0.000s, decode 0.236s)
  NLopt_LN_BOBYQA    VESUVIALS                OK MaxIters 0.029s (first 0.0
29s, compile 0.000s, decode 0.209s)
  SimulatedAnnealing VESUVIALS                OK MaxIters 0.049s (first 0.0
49s, compile 0.000s, decode 0.212s)
  ParticleSwarm      VESUVIALS                OK MaxIters 0.232s (first 0.2
46s, compile 0.000s, decode 0.212s)
  Adam               VESUVIALS                OK Default 0.075s (first 0.07
9s, compile 0.000s, decode 0.208s)
  LBFGS              ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.158s)
  BFGS               ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.155s)
  NLopt_LD_LBFGS     ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.157s)
  ConjugateGradient  ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.150s)
  Newton             ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.157s)
  NewtonTrustRegion  ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.156s)
  NelderMead         ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.156s)
  NLopt_LN_BOBYQA    ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.151s)
  SimulatedAnnealing ZANGWIL2                 OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.156s)
  ParticleSwarm      ZANGWIL2                 OK MaxIters 0.003s (first 0.0
03s, compile 0.000s, decode 0.152s)
  Adam               ZANGWIL2                 OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.157s)
  LBFGS              BA-L1LS                  OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.591s)
  BFGS               BA-L1LS                  OK Success 0.004s (first 0.02
0s, compile 0.000s, decode 0.594s)
  NLopt_LD_LBFGS     BA-L1LS                  OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.592s)
  ConjugateGradient  BA-L1LS                  OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.594s)
  Newton             BA-L1LS                  OK MaxIters 0.452s (first 0.4
52s, compile 0.000s, decode 0.601s)
  NewtonTrustRegion  BA-L1LS                  OK MaxIters 0.312s (first 0.3
20s, compile 0.000s, decode 0.607s)
  NelderMead         BA-L1LS                  OK MaxIters 0.008s (first 0.0
08s, compile 0.000s, decode 0.601s)
  NLopt_LN_BOBYQA    BA-L1LS                  OK MaxIters 0.149s (first 0.1
49s, compile 0.000s, decode 0.594s)
  SimulatedAnnealing BA-L1LS                  OK MaxIters 0.009s (first 0.0
09s, compile 0.000s, decode 0.595s)
  ParticleSwarm      BA-L1LS                  OK MaxIters 0.240s (first 0.2
44s, compile 0.000s, decode 0.594s)
  Adam               BA-L1LS                  OK Default 0.010s (first 0.01
1s, compile 0.000s, decode 0.597s)
  LBFGS              CHNROSNB                 OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.165s)
  BFGS               CHNROSNB                 OK Success 0.006s (first 0.00
2s, compile 0.000s, decode 0.163s)
  NLopt_LD_LBFGS     CHNROSNB                 OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.166s)
  ConjugateGradient  CHNROSNB                 OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.164s)
  Newton             CHNROSNB                 OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.163s)
  NewtonTrustRegion  CHNROSNB                 OK Success 0.020s (first 0.02
2s, compile 0.000s, decode 0.164s)
  NelderMead         CHNROSNB                 OK MaxIters 0.004s (first 0.0
04s, compile 0.000s, decode 0.164s)
  NLopt_LN_BOBYQA    CHNROSNB                 OK MaxIters 0.119s (first 0.1
23s, compile 0.000s, decode 0.166s)
  SimulatedAnnealing CHNROSNB                 OK MaxIters 0.003s (first 0.0
03s, compile 0.000s, decode 0.155s)
  ParticleSwarm      CHNROSNB                 OK MaxIters 0.067s (first 0.0
69s, compile 0.000s, decode 0.162s)
  Adam               CHNROSNB                 OK Default 0.005s (first 0.00
6s, compile 0.000s, decode 0.162s)
  LBFGS              DIAMON3DLS               OK MaxIters 7.096s (first 7.1
26s, compile 0.000s, decode 15.063s)
  BFGS               DIAMON3DLS               OK MaxIters 6.484s (first 6.6
98s, compile 0.000s, decode 15.490s)
  NLopt_LD_LBFGS     DIAMON3DLS               OK MaxIters 3.708s (first 3.6
97s, compile 0.000s, decode 15.338s)
  ConjugateGradient  DIAMON3DLS               OK MaxIters 6.454s (first 6.4
70s, compile 0.000s, decode 15.351s)
  Newton             DIAMON3DLS               OK Failure 30.382s (first 30.
382s, compile 0.000s, decode 14.968s)
  NewtonTrustRegion  DIAMON3DLS               OK Failure 30.384s (first 30.
384s, compile 0.000s, decode 15.273s)
  NelderMead         DIAMON3DLS               OK MaxIters 3.393s (first 3.4
16s, compile 0.000s, decode 15.823s)
  NLopt_LN_BOBYQA    DIAMON3DLS               OK MaxIters 0.829s (first 0.8
47s, compile 0.000s, decode 15.033s)
  SimulatedAnnealing DIAMON3DLS               OK MaxIters 0.934s (first 0.9
36s, compile 0.000s, decode 15.027s)
  ParticleSwarm      DIAMON3DLS               OK Failure 30.051s (first 30.
051s, compile 0.000s, decode 15.582s)
  Adam               DIAMON3DLS               OK Default 3.204s (first 3.16
5s, compile 0.000s, decode 15.567s)
  LBFGS              DMN15103LS               OK MaxIters 7.204s (first 7.4
24s, compile 0.000s, decode 14.957s)
  BFGS               DMN15103LS               OK MaxIters 6.419s (first 6.4
34s, compile 0.000s, decode 15.523s)
  NLopt_LD_LBFGS     DMN15103LS               OK MaxIters 3.685s (first 3.7
12s, compile 0.000s, decode 15.446s)
  ConjugateGradient  DMN15103LS               OK MaxIters 6.381s (first 6.3
80s, compile 0.000s, decode 15.143s)
  Newton             DMN15103LS               OK Failure 30.437s (first 30.
437s, compile 0.000s, decode 15.533s)
  NewtonTrustRegion  DMN15103LS               OK Failure 30.290s (first 30.
290s, compile 0.000s, decode 15.493s)
  NelderMead         DMN15103LS               OK MaxIters 3.526s (first 3.4
15s, compile 0.000s, decode 15.410s)
  NLopt_LN_BOBYQA    DMN15103LS               OK MaxIters 0.825s (first 0.8
35s, compile 0.000s, decode 15.243s)
  SimulatedAnnealing DMN15103LS               OK MaxIters 0.967s (first 0.9
52s, compile 0.000s, decode 15.164s)
  ParticleSwarm      DMN15103LS               OK Failure 30.086s (first 30.
086s, compile 0.000s, decode 15.019s)
  Adam               DMN15103LS               OK Default 3.307s (first 3.34
5s, compile 0.000s, decode 15.121s)
  LBFGS              DMN37142LS               OK MaxIters 4.876s (first 4.6
81s, compile 0.000s, decode 10.460s)
  BFGS               DMN37142LS               OK MaxIters 5.107s (first 5.0
70s, compile 0.000s, decode 10.446s)
  NLopt_LD_LBFGS     DMN37142LS               OK MaxIters 2.951s (first 2.9
50s, compile 0.000s, decode 10.257s)
  ConjugateGradient  DMN37142LS               OK MaxIters 4.923s (first 4.8
01s, compile 0.000s, decode 10.211s)
  Newton             DMN37142LS               OK Failure 30.176s (first 30.
176s, compile 0.000s, decode 10.350s)
  NewtonTrustRegion  DMN37142LS               OK Failure 30.172s (first 30.
172s, compile 0.000s, decode 10.153s)
  NelderMead         DMN37142LS               OK MaxIters 0.879s (first 0.8
63s, compile 0.000s, decode 10.586s)
  NLopt_LN_BOBYQA    DMN37142LS               OK Success 0.563s (first 0.57
1s, compile 0.000s, decode 10.733s)
  SimulatedAnnealing DMN37142LS               OK MaxIters 0.939s (first 0.9
49s, compile 0.000s, decode 10.474s)
  ParticleSwarm      DMN37142LS               OK Failure 30.058s (first 30.
058s, compile 0.000s, decode 10.163s)
  Adam               DMN37142LS               OK Default 2.409s (first 2.41
1s, compile 0.000s, decode 10.228s)
  LBFGS              ERRINROS                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.164s)
  BFGS               ERRINROS                 OK Success 0.006s (first 0.00
3s, compile 0.000s, decode 0.161s)
  NLopt_LD_LBFGS     ERRINROS                      From worker 2:	 [rerun s
kipped: first run ended with Failure] [rerun skipped: first run ended with 
Failure] [rerun skipped: first run ended with Failure] [rerun skipped: firs
t run ended with Failure] [rerun skipped: first run ended with Failure] [re
run skipped: first run ended with Failure] [rerun skipped: first run ended 
with Failure] [rerun skipped: first run ended with Failure] [rerun skipped:
 first run ended with Failure]┌ Warning: Verbosity toggle: convergence_fail
ure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.162s)
  ConjugateGradient  ERRINROS                 OK MaxIters 0.006s (first 0.0
06s, compile 0.000s, decode 0.177s)
  Newton             ERRINROS                 OK Success 0.001s (first 0.00
2s, compile 0.000s, decode 0.183s)
  NewtonTrustRegion  ERRINROS                 OK Success 0.017s (first 0.01
4s, compile 0.000s, decode 0.160s)
  NelderMead         ERRINROS                 OK MaxIters 0.004s (first 0.0
04s, compile 0.000s, decode 0.161s)
  NLopt_LN_BOBYQA    ERRINROS                 OK MaxIters 0.114s (first 0.1
17s, compile 0.000s, decode 0.161s)
  SimulatedAnnealing ERRINROS                 OK MaxIters 0.003s (first 0.0
03s, compile 0.000s, decode 0.158s)
  ParticleSwarm      ERRINROS                 OK MaxIters 0.068s (first 0.0
69s, compile 0.000s, decode 0.158s)
  Adam               ERRINROS                 OK Default 0.006s (first 0.00
5s, compile 0.000s, decode 0.159s)
  LBFGS              HYDC20LS                 OK MaxIters 0.024s (first 0.0
24s, compile 0.000s, decode 0.244s)
  BFGS               HYDC20LS                 OK MaxIters 0.047s (first 0.0
50s, compile 0.000s, decode 0.245s)
  NLopt_LD_LBFGS     HYDC20LS                 OK MaxIters 0.177s (first 0.1
82s, compile 0.000s, decode 0.217s)
  ConjugateGradient  HYDC20LS                 OK MaxIters 0.028s (first 0.0
29s, compile 0.000s, decode 0.222s)
  Newton             HYDC20LS                 OK Success 0.230s (first 0.23
2s, compile 0.000s, decode 0.221s)
  NewtonTrustRegion  HYDC20LS                 OK MaxIters 1.262s (first 1.5
52s, compile 0.000s, decode 0.222s)
  NelderMead         HYDC20LS                 OK MaxIters 0.013s (first 0.0
13s, compile 0.000s, decode 0.225s)
  NLopt_LN_BOBYQA    HYDC20LS                 OK MaxIters 0.414s (first 0.4
24s, compile 0.000s, decode 0.221s)
  SimulatedAnnealing HYDC20LS                 OK MaxIters 0.012s (first 0.0
12s, compile 0.000s, decode 0.226s)
  ParticleSwarm      HYDC20LS                 OK MaxIters 0.661s (first 0.6
89s, compile 0.000s, decode 0.221s)
  Adam               HYDC20LS                 OK Default 0.019s (first 0.01
9s, compile 0.000s, decode 0.222s)
  LBFGS              LRCOVTYPE                OK Failure 30.079s (first 30.
079s, compile 0.000s, decode 17.789s)
  BFGS               LRCOVTYPE                OK Success 10.468s (first 10.
510s, compile 0.000s, decode 17.836s)
  NLopt_LD_LBFGS     LRCOVTYPE                OK Success 17.482s (first 17.
492s, compile 0.000s, decode 17.754s)
  ConjugateGradient  LRCOVTYPE                OK Failure 30.137s (first 30.
137s, compile 0.000s, decode 17.766s)
  Newton             LRCOVTYPE                OK Success 14.795s (first 14.
906s, compile 0.000s, decode 17.952s)
  NewtonTrustRegion  LRCOVTYPE                OK Failure 30.758s (first 30.
758s, compile 0.000s, decode 17.887s)
  NelderMead         LRCOVTYPE                OK MaxIters 24.205s (first 24
.113s, compile 0.000s, decode 17.735s)
  NLopt_LN_BOBYQA    LRCOVTYPE                OK MaxIters 15.816s (first 15
.785s, compile 0.000s, decode 17.827s)
  SimulatedAnnealing LRCOVTYPE                OK Failure 30.040s (first 30.
040s, compile 0.000s, decode 17.807s)
  ParticleSwarm      LRCOVTYPE                OK Failure 31.650s (first 31.
650s, compile 0.000s, decode 17.825s)
  Adam               LRCOVTYPE                OK Default 40.148s (first 40.
148s, compile 0.000s, decode 18.515s)
  LBFGS              LUKSAN11LS               OK MaxIters 0.011s (first 0.0
11s, compile 0.000s, decode 0.167s)
  BFGS               LUKSAN11LS               OK MaxIters 0.029s (first 0.0
31s, compile 0.000s, decode 0.164s)
  NLopt_LD_LBFGS     LUKSAN11LS               OK MaxIters 0.150s (first 0.1
59s, compile 0.000s, decode 0.164s)
  ConjugateGradient  LUKSAN11LS               OK MaxIters 0.009s (first 0.0
12s, compile 0.000s, decode 0.156s)
  Newton             LUKSAN11LS               OK Success 0.038s (first 0.03
9s, compile 0.000s, decode 0.158s)
  NewtonTrustRegion  LUKSAN11LS               OK Success 0.279s (first 0.27
5s, compile 0.000s, decode 0.164s)
  NelderMead         LUKSAN11LS               OK MaxIters 0.007s (first 0.0
07s, compile 0.000s, decode 0.189s)
  NLopt_LN_BOBYQA    LUKSAN11LS               OK MaxIters 0.412s (first 0.4
22s, compile 0.000s, decode 0.163s)
  SimulatedAnnealing LUKSAN11LS               OK MaxIters 0.007s (first 0.0
04s, compile 0.000s, decode 0.158s)
  ParticleSwarm      LUKSAN11LS               OK MaxIters 0.267s (first 0.2
91s, compile 0.000s, decode 0.165s)
  Adam               LUKSAN11LS               OK Default 0.007s (first 0.01
1s, compile 0.000s, decode 0.185s)
  LBFGS              LUKSAN14LS               OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.154s)
  BFGS               LUKSAN14LS               OK Success 0.006s (first 0.00
8s, compile 0.000s, decode 0.162s)
  NLopt_LD_LBFGS     LUKSAN14LS               OK Success 0.004s (first 0.00
4s, compile 0.000s, decode 0.155s)
  ConjugateGradient  LUKSAN14LS               OK Success 0.002s (first 0.00
3s, compile 0.000s, decode 0.160s)
  Newton             LUKSAN14LS               OK Success 0.001s (first 0.00
2s, compile 0.000s, decode 0.161s)
  NewtonTrustRegion  LUKSAN14LS               OK Success 0.018s (first 0.01
8s, compile 0.000s, decode 0.163s)
  NelderMead         LUKSAN14LS               OK MaxIters 0.007s (first 0.0
07s, compile 0.000s, decode 0.163s)
  NLopt_LN_BOBYQA    LUKSAN14LS               OK MaxIters 0.390s (first 0.3
98s, compile 0.000s, decode 0.165s)
  SimulatedAnnealing LUKSAN14LS               OK MaxIters 0.004s (first 0.0
07s, compile 0.000s, decode 0.155s)
  ParticleSwarm      LUKSAN14LS               OK MaxIters 0.281s (first 0.2
60s, compile 0.000s, decode 0.159s)
  Adam               LUKSAN14LS               OK Default 0.011s (first 0.00
8s, compile 0.000s, decode 0.156s)
  LBFGS              LUKSAN16LS               OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.177s)
  BFGS               LUKSAN16LS               OK Success 0.019s (first 0.01
6s, compile 0.000s, decode 0.174s)
  NLopt_LD_LBFGS     LUKSAN16LS               OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.173s)
  ConjugateGradient  LUKSAN16LS               OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.178s)
  Newton             LUKSAN16LS               OK Success 0.002s (first 0.00
3s, compile 0.000s, decode 0.176s)
  NewtonTrustRegion  LUKSAN16LS               OK Success 0.050s (first 0.05
1s, compile 0.000s, decode 0.184s)
  NelderMead         LUKSAN16LS               OK MaxIters 0.014s (first 0.0
15s, compile 0.000s, decode 0.170s)
  NLopt_LN_BOBYQA    LUKSAN16LS               OK MaxIters 0.397s (first 0.4
04s, compile 0.000s, decode 0.176s)
  SimulatedAnnealing LUKSAN16LS               OK MaxIters 0.014s (first 0.0
14s, compile 0.000s, decode 0.170s)
  ParticleSwarm      LUKSAN16LS               OK MaxIters 0.792s (first 0.7
91s, compile 0.000s, decode 0.172s)
  Adam               LUKSAN16LS               OK Default 0.031s (first 0.02
8s, compile 0.000s, decode 0.174s)
  LBFGS              LUKSAN22LS               OK Success 0.008s (first 0.00
8s, compile 0.000s, decode 0.177s)
  BFGS               LUKSAN22LS               OK Success 0.009s (first 0.01
0s, compile 0.000s, decode 0.179s)
  NLopt_LD_LBFGS     LUKSAN22LS               OK Success 0.005s (first 0.00
5s, compile 0.000s, decode 0.178s)
  ConjugateGradient  LUKSAN22LS               OK MaxIters 0.022s (first 0.0
19s, compile 0.000s, decode 0.178s)
  Newton             LUKSAN22LS               OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.178s)
  NewtonTrustRegion  LUKSAN22LS               OK Success 0.034s (first 0.03
5s, compile 0.000s, decode 0.177s)
  NelderMead         LUKSAN22LS               OK MaxIters 0.011s (first 0.0
09s, compile 0.000s, decode 0.203s)
  NLopt_LN_BOBYQA    LUKSAN22LS               OK MaxIters 0.393s (first 0.4
00s, compile 0.000s, decode 0.180s)
  SimulatedAnnealing LUKSAN22LS               OK MaxIters 0.007s (first 0.0
07s, compile 0.000s, decode 0.176s)
  ParticleSwarm      LUKSAN22LS               OK MaxIters 0.419s (first 0.4
24s, compile 0.000s, decode 0.178s)
  Adam               LUKSAN22LS               OK Default 0.014s (first 0.01
7s, compile 0.000s, decode 0.177s)
  LBFGS              METHANB8LS               OK MaxIters 0.010s (first 0.0
10s, compile 0.000s, decode 0.215s)
  BFGS               METHANB8LS               OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.218s)
  NLopt_LD_LBFGS     METHANB8LS               OK MaxIters 0.016s (first 0.0
16s, compile 0.000s, decode 0.214s)
  ConjugateGradient  METHANB8LS               OK MaxIters 0.010s (first 0.0
10s, compile 0.000s, decode 0.213s)
  Newton             METHANB8LS               OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.215s)
  NewtonTrustRegion  METHANB8LS               OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.217s)
  NelderMead         METHANB8LS               OK MaxIters 0.005s (first 0.0
05s, compile 0.000s, decode 0.216s)
  NLopt_LN_BOBYQA    METHANB8LS               OK MaxIters 0.052s (first 0.0
53s, compile 0.000s, decode 0.215s)
  SimulatedAnnealing METHANB8LS               OK MaxIters 0.004s (first 0.0
04s, compile 0.000s, decode 0.214s)
  ParticleSwarm      METHANB8LS               OK MaxIters 0.065s (first 0.0
69s, compile 0.000s, decode 0.217s)
  Adam               METHANB8LS               OK Default 0.008s (first 0.00
8s, compile 0.000s, decode 0.214s)
  LBFGS              PARKCH                   OK MaxIters 5.484s (first 5.5
06s, compile 0.000s, decode 1.519s)
  BFGS               PARKCH                   OK Success 0.403s (first 0.40
3s, compile 0.000s, decode 1.520s)
  NLopt_LD_LBFGS     PARKCH                   OK Success 0.008s (first 0.00
8s, compile 0.000s, decode 1.508s)
  ConjugateGradient  PARKCH                   OK MaxIters 5.922s (first 5.8
56s, compile 0.000s, decode 1.583s)
  Newton             PARKCH                   OK Success 4.280s (first 4.33
7s, compile 0.000s, decode 1.606s)
  NewtonTrustRegion  PARKCH                   OK Success 4.898s (first 4.83
4s, compile 0.000s, decode 1.521s)
  NelderMead         PARKCH                   OK MaxIters 0.208s (first 0.2
11s, compile 0.000s, decode 1.522s)
  NLopt_LN_BOBYQA    PARKCH                   OK MaxIters 0.161s (first 0.1
66s, compile 0.000s, decode 1.573s)
  SimulatedAnnealing PARKCH                   OK MaxIters 0.275s (first 0.2
83s, compile 0.000s, decode 1.530s)
  ParticleSwarm      PARKCH                   OK MaxIters 2.566s (first 2.5
68s, compile 0.000s, decode 1.527s)
  Adam               PARKCH                   OK Default 4.572s (first 4.59
3s, compile 0.000s, decode 1.514s)
  LBFGS              SENSORS                  OK Success 0.051s (first 0.05
2s, compile 0.000s, decode 0.286s)
  BFGS               SENSORS                  OK Success 0.408s (first 0.40
9s, compile 0.000s, decode 0.280s)
  NLopt_LD_LBFGS     SENSORS                  OK Success 0.039s (first 0.03
9s, compile 0.000s, decode 0.283s)
  ConjugateGradient  SENSORS                  OK Success 0.062s (first 0.06
2s, compile 0.000s, decode 0.275s)
  Newton             SENSORS                  OK Success 0.226s (first 0.22
8s, compile 0.000s, decode 0.298s)
  NewtonTrustRegion  SENSORS                  OK Success 0.088s (first 0.08
9s, compile 0.000s, decode 0.325s)
  NelderMead         SENSORS                  OK MaxIters 0.269s (first 0.2
75s, compile 0.000s, decode 0.286s)
  NLopt_LN_BOBYQA    SENSORS                  OK MaxIters 0.656s (first 0.6
59s, compile 0.000s, decode 0.284s)
  SimulatedAnnealing SENSORS                  OK MaxIters 0.843s (first 0.8
57s, compile 0.000s, decode 0.286s)
  ParticleSwarm      SENSORS                  OK Failure 30.039s (first 30.
039s, compile 0.000s, decode 0.278s)
  Adam               SENSORS                  OK Default 0.742s (first 0.75
0s, compile 0.000s, decode 0.312s)
  LBFGS              TOINTQOR                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.143s)
  BFGS               TOINTQOR                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.139s)
  NLopt_LD_LBFGS     TOINTQOR                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.165s)
  ConjugateGradient  TOINTQOR                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.143s)
  Newton             TOINTQOR                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.142s)
  NewtonTrustRegion  TOINTQOR                 OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.138s)
  NelderMead         TOINTQOR                 OK MaxIters 0.003s (first 0.0
04s, compile 0.000s, decode 0.143s)
  NLopt_LN_BOBYQA    TOINTQOR                 OK MaxIters 0.121s (first 0.1
23s, compile 0.000s, decode 0.144s)
  SimulatedAnnealing TOINTQOR                 OK MaxIters 0.002s (first 0.0
03s, compile 0.000s, decode 0.143s)
  ParticleSwarm      TOINTQOR                 OK MaxIters 0.059s (first 0.0
63s, compile 0.000s, decode 0.136s)
  Adam               TOINTQOR                 OK Default 0.004s (first 0.00
7s, compile 0.000s, decode 0.144s)
  LBFGS              WATSON                   OK Success 0.006s (first 0.00
6s, compile 0.000s, decode 0.231s)
  BFGS               WATSON                   OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.229s)
  NLopt_LD_LBFGS     WATSON                   OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.227s)
  ConjugateGradient  WATSON                   OK MaxIters 0.007s (first 0.0
07s, compile 0.000s, decode 0.233s)
  Newton             WATSON                   OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.228s)
  NewtonTrustRegion  WATSON                   OK Success 0.013s (first 0.01
3s, compile 0.000s, decode 0.254s)
  NelderMead         WATSON                   OK MaxIters 0.003s (first 0.0
03s, compile 0.000s, decode 0.231s)
  NLopt_LN_BOBYQA    WATSON                   OK MaxIters 0.010s (first 0.0
10s, compile 0.000s, decode 0.255s)
  SimulatedAnnealing WATSON                   OK MaxIters 0.003s (first 0.0
03s, compile 0.000s, decode 0.232s)
  ParticleSwarm      WATSON                   OK MaxIters 0.015s (first 0.0
20s, compile 0.000s, decode 0.231s)
  Adam               WATSON                   OK Default 0.006s (first 0.00
6s, compile 0.000s, decode 0.232s)
  LBFGS              10FOLDTRLS               OK Failure 0.286s (first 0.30
8s, compile 0.030s, decode 0.986s)
  BFGS               10FOLDTRLS               OK Failure 0.406s (first 0.34
5s, compile 0.000s, decode 0.958s)
  NLopt_LD_LBFGS     10FOLDTRLS                    From worker 2:	 [rerun s
kipped: first run ended with Failure] [rerun skipped: first run ended with 
Failure] [rerun skipped: first run ended with Failure] [rerun skipped: firs
t run ended with Failure] [rerun skipped: first run ended with Failure] [re
run skipped: first run ended with Default] [rerun skipped: first run ended 
with Failure]┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.015s (first 0.019s, compile 0.000s, decode 0.948s)
  ConjugateGradient  10FOLDTRLS               OK Failure 0.124s (first 0.13
9s, compile 0.007s, decode 0.959s)
  Newton             10FOLDTRLS               OK Failure 0.423s (first 0.43
8s, compile 0.006s, decode 0.953s)
  NewtonTrustRegion  10FOLDTRLS               OK Failure 30.286s (first 30.
286s, compile 0.000s, decode 0.984s)
  NelderMead         10FOLDTRLS               OK MaxIters 1.382s (first 1.4
22s, compile 0.000s, decode 0.940s)
  NLopt_LN_BOBYQA    10FOLDTRLS               OK MaxIters 0.522s (first 0.5
22s, compile 0.000s, decode 0.950s)
  SimulatedAnnealing 10FOLDTRLS               OK MaxIters 0.754s (first 0.7
73s, compile 0.000s, decode 0.954s)
  ParticleSwarm      10FOLDTRLS               OK Failure 30.871s (first 30.
871s, compile 0.000s, decode 0.962s)
  Adam               10FOLDTRLS               OK Default 0.797s (first 0.79
0s, compile 0.000s, decode 0.952s)
  LBFGS              ARGLINB                  OK Failure 0.018s (first 0.01
9s, compile 0.000s, decode 0.392s)
  BFGS               ARGLINB                  OK MaxIters 0.393s (first 0.3
94s, compile 0.000s, decode 0.397s)
  NLopt_LD_LBFGS     ARGLINB                       From worker 2:	 [rerun s
kipped: first run ended with Failure] [rerun skipped: first run ended with 
Failure]┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.003s (first 0.004s, compile 0.000s, decode 0.388s)
  ConjugateGradient  ARGLINB                  OK Success 0.024s (first 0.02
5s, compile 0.000s, decode 0.395s)
  Newton             ARGLINB                  OK Failure 30.160s (first 30.
160s, compile 0.000s, decode 0.391s)
  NewtonTrustRegion  ARGLINB                  OK Failure 30.157s (first 30.
157s, compile 0.000s, decode 0.398s)
  NelderMead         ARGLINB                  OK MaxIters 0.160s (first 0.1
63s, compile 0.000s, decode 0.408s)
  NLopt_LN_BOBYQA    ARGLINB                  OK MaxIters 1.227s (first 1.2
44s, compile 0.000s, decode 0.414s)
  SimulatedAnnealing ARGLINB                  OK MaxIters 0.140s (first 0.1
42s, compile 0.000s, decode 0.386s)
  ParticleSwarm      ARGLINB                  OK MaxIters 15.633s (first 15
.791s, compile 0.000s, decode 0.414s)
  Adam               ARGLINB                  OK Default 0.168s (first 0.17
2s, compile 0.000s, decode 0.432s)
  LBFGS              ARGLINC                  OK MaxIters 0.369s (first 0.3
83s, compile 0.000s, decode 0.386s)
  BFGS               ARGLINC                  OK MaxIters 0.370s (first 0.3
74s, compile 0.000s, decode 0.386s)
  NLopt_LD_LBFGS     ARGLINC                       From worker 2:	 [rerun s
kipped: first run ended with Failure] [rerun skipped: first run ended with 
Failure]┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.003s (first 0.003s, compile 0.000s, decode 0.389s)
  ConjugateGradient  ARGLINC                  OK Failure 0.022s (first 0.02
3s, compile 0.000s, decode 0.375s)
  Newton             ARGLINC                  OK Failure 30.133s (first 30.
133s, compile 0.000s, decode 0.392s)
  NewtonTrustRegion  ARGLINC                  OK Failure 30.123s (first 30.
123s, compile 0.000s, decode 0.387s)
  NelderMead         ARGLINC                  OK MaxIters 0.157s (first 0.1
59s, compile 0.000s, decode 0.387s)
  NLopt_LN_BOBYQA    ARGLINC                  OK MaxIters 1.208s (first 1.2
13s, compile 0.000s, decode 0.388s)
  SimulatedAnnealing ARGLINC                  OK MaxIters 0.146s (first 0.1
43s, compile 0.000s, decode 0.406s)
  ParticleSwarm      ARGLINC                  OK MaxIters 15.274s (first 15
.904s, compile 0.000s, decode 0.390s)
  Adam               ARGLINC                  OK Default 0.172s (first 0.17
8s, compile 0.000s, decode 0.388s)
  LBFGS              BROWNAL                  OK Success 0.008s (first 0.00
8s, compile 0.000s, decode 0.318s)
  BFGS               BROWNAL                  OK Success 0.008s (first 0.01
1s, compile 0.000s, decode 0.315s)
  NLopt_LD_LBFGS     BROWNAL                       From worker 2:	 [rerun s
kipped: first run ended with Failure] [rerun skipped: first run ended with 
Failure]┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.002s (first 0.002s, compile 0.000s, decode 0.313s)
  ConjugateGradient  BROWNAL                  OK Success 0.155s (first 0.15
5s, compile 0.000s, decode 0.346s)
  Newton             BROWNAL                  OK Success 0.592s (first 0.73
9s, compile 0.000s, decode 0.318s)
  NewtonTrustRegion  BROWNAL                  OK Success 0.254s (first 0.27
1s, compile 0.000s, decode 0.321s)
  NelderMead         BROWNAL                  OK MaxIters 0.057s (first 0.0
60s, compile 0.000s, decode 0.337s)
  NLopt_LN_BOBYQA    BROWNAL                  OK MaxIters 1.202s (first 1.2
20s, compile 0.000s, decode 0.312s)
  SimulatedAnnealing BROWNAL                  OK MaxIters 0.075s (first 0.0
75s, compile 0.000s, decode 0.337s)
  ParticleSwarm      BROWNAL                  OK MaxIters 8.538s (first 8.1
90s, compile 0.000s, decode 0.317s)
  Adam               BROWNAL                  OK Default 0.089s (first 0.09
2s, compile 0.000s, decode 0.325s)
  LBFGS              COATING                  OK MaxIters 0.023s (first 0.0
20s, compile 0.000s, decode 0.172s)
  BFGS               COATING                  OK Success 0.043s (first 0.04
4s, compile 0.000s, decode 0.172s)
  NLopt_LD_LBFGS     COATING                  OK Success 0.037s (first 0.03
7s, compile 0.000s, decode 0.174s)
  ConjugateGradient  COATING                  OK MaxIters 0.020s (first 0.0
21s, compile 0.000s, decode 0.179s)
  Newton             COATING                  OK MaxIters 0.437s (first 0.3
23s, compile 0.000s, decode 0.178s)
  NewtonTrustRegion  COATING                  OK MaxIters 2.780s (first 3.0
85s, compile 0.000s, decode 0.172s)
  NelderMead         COATING                  OK MaxIters 0.012s (first 0.0
12s, compile 0.000s, decode 0.197s)
  NLopt_LN_BOBYQA    COATING                  OK MaxIters 0.695s (first 0.7
06s, compile 0.000s, decode 0.193s)
  SimulatedAnnealing COATING                  OK MaxIters 0.011s (first 0.0
08s, compile 0.000s, decode 0.172s)
  ParticleSwarm      COATING                  OK MaxIters 0.771s (first 0.5
68s, compile 0.000s, decode 0.173s)
  Adam               COATING                  OK Default 0.015s (first 0.01
5s, compile 0.000s, decode 0.176s)
  LBFGS              EXTROSNB                 OK MaxIters 0.065s (first 0.0
69s, compile 0.000s, decode 0.193s)
  BFGS               EXTROSNB                 OK MaxIters 1.254s (first 1.6
45s, compile 0.000s, decode 0.168s)
  NLopt_LD_LBFGS     EXTROSNB                 OK Success 0.008s (first 0.00
7s, compile 0.000s, decode 0.172s)
  ConjugateGradient  EXTROSNB                 OK MaxIters 0.052s (first 0.0
50s, compile 0.000s, decode 0.172s)
  Newton             EXTROSNB                 OK MaxIters 12.372s (first 11
.582s, compile 0.000s, decode 0.172s)
  NewtonTrustRegion  EXTROSNB                 OK Failure 30.099s (first 30.
099s, compile 0.000s, decode 0.199s)
  NelderMead         EXTROSNB                 OK MaxIters 0.280s (first 0.3
35s, compile 0.000s, decode 0.222s)
  NLopt_LN_BOBYQA    EXTROSNB                 OK MaxIters 0.059s (first 0.0
58s, compile 0.000s, decode 0.173s)
  SimulatedAnnealing EXTROSNB                 OK MaxIters 0.027s (first 0.0
22s, compile 0.000s, decode 0.171s)
  ParticleSwarm      EXTROSNB                 OK MaxIters 23.938s (first 27
.020s, compile 0.000s, decode 0.172s)
  Adam               EXTROSNB                 OK Default 0.039s (first 0.04
2s, compile 0.000s, decode 0.173s)
  LBFGS              FLETCHCR                 OK MaxIters 0.074s (first 0.0
73s, compile 0.000s, decode 0.176s)
  BFGS               FLETCHCR                 OK MaxIters 1.301s (first 1.5
60s, compile 0.000s, decode 0.176s)
  NLopt_LD_LBFGS     FLETCHCR                 OK Success 0.010s (first 0.01
0s, compile 0.000s, decode 0.177s)
  ConjugateGradient  FLETCHCR                 OK MaxIters 0.073s (first 0.0
73s, compile 0.000s, decode 0.177s)
  Newton             FLETCHCR                 OK MaxIters 11.639s (first 11
.257s, compile 0.000s, decode 0.201s)
  NewtonTrustRegion  FLETCHCR                 OK Failure 30.045s (first 30.
045s, compile 0.000s, decode 0.180s)
  NelderMead         FLETCHCR                 OK MaxIters 0.314s (first 0.3
59s, compile 0.000s, decode 0.207s)
  NLopt_LN_BOBYQA    FLETCHCR                 OK MaxIters 0.064s (first 0.0
62s, compile 0.000s, decode 0.174s)
  SimulatedAnnealing FLETCHCR                 OK MaxIters 0.028s (first 0.0
26s, compile 0.000s, decode 0.176s)
  ParticleSwarm      FLETCHCR                 OK MaxIters 27.141s (first 28
.048s, compile 0.000s, decode 0.175s)
  Adam               FLETCHCR                 OK Default 0.052s (first 0.05
3s, compile 0.000s, decode 0.219s)
  LBFGS              INTEQNELS                OK Success 0.015s (first 0.01
9s, compile 0.000s, decode 1.879s)
  BFGS               INTEQNELS                OK Success 0.036s (first 0.03
8s, compile 0.000s, decode 1.923s)
  NLopt_LD_LBFGS     INTEQNELS                OK Success 0.015s (first 0.01
6s, compile 0.000s, decode 1.904s)
  ConjugateGradient  INTEQNELS                OK Success 0.016s (first 0.01
7s, compile 0.000s, decode 1.905s)
  Newton             INTEQNELS                OK Success 2.514s (first 2.74
9s, compile 0.000s, decode 1.911s)
  NewtonTrustRegion  INTEQNELS                OK Success 3.187s (first 3.73
0s, compile 0.000s, decode 2.089s)
  NelderMead         INTEQNELS                OK MaxIters 0.475s (first 0.4
98s, compile 0.000s, decode 1.918s)
  NLopt_LN_BOBYQA    INTEQNELS                OK MaxIters 0.238s (first 0.2
35s, compile 0.000s, decode 1.867s)
  SimulatedAnnealing INTEQNELS                OK MaxIters 0.455s (first 0.4
58s, compile 0.000s, decode 1.892s)
  ParticleSwarm      INTEQNELS                OK Failure 30.146s (first 30.
146s, compile 0.000s, decode 1.927s)
  Adam               INTEQNELS                OK Default 1.583s (first 1.59
5s, compile 0.000s, decode 1.915s)
  LBFGS              KSSLS                    OK Success 0.113s (first 0.11
4s, compile 0.000s, decode 26.449s)
  BFGS               KSSLS                    OK Success 14.372s (first 15.
260s, compile 0.000s, decode 26.109s)
  NLopt_LD_LBFGS     KSSLS                         From worker 2:	 [rerun s
kipped: first run ended with Failure] [rerun skipped: first run ended with 
Failure] [rerun skipped: first run ended with Failure]┌ Warning: Verbosity 
toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.095s (first 0.102s, compile 0.000s, decode 22.826s)
  ConjugateGradient  KSSLS                    OK Success 0.190s (first 0.19
2s, compile 0.000s, decode 24.824s)
  Newton             KSSLS                    OK Failure 73.045s (first 73.
045s, compile 0.000s, decode 24.308s)
  NewtonTrustRegion  KSSLS                    OK Failure 74.407s (first 74.
407s, compile 0.000s, decode 25.536s)
  NelderMead         KSSLS                    OK MaxIters 2.875s (first 2.8
17s, compile 0.000s, decode 26.564s)
  NLopt_LN_BOBYQA    KSSLS                    OK MaxIters 1.145s (first 1.1
37s, compile 0.000s, decode 24.191s)
  SimulatedAnnealing KSSLS                    OK MaxIters 1.615s (first 1.6
21s, compile 0.000s, decode 25.081s)
  ParticleSwarm      KSSLS                    OK Failure 31.695s (first 31.
695s, compile 0.000s, decode 24.803s)
  Adam               KSSLS                    OK Default 6.187s (first 6.24
1s, compile 0.000s, decode 24.437s)
  LBFGS              LRW1A                    OK Success 0.016s (first 0.01
6s, compile 0.000s, decode 0.218s)
  BFGS               LRW1A                    OK Success 0.049s (first 0.05
2s, compile 0.000s, decode 0.223s)
  NLopt_LD_LBFGS     LRW1A                    OK Success 0.014s (first 0.01
5s, compile 0.000s, decode 0.243s)
  ConjugateGradient  LRW1A                    OK Success 0.011s (first 0.01
3s, compile 0.000s, decode 0.241s)
  Newton             LRW1A                    OK Success 0.442s (first 0.34
9s, compile 0.000s, decode 0.222s)
  NewtonTrustRegion  LRW1A                    OK Success 0.212s (first 0.21
9s, compile 0.000s, decode 0.229s)
  NelderMead         LRW1A                    OK MaxIters 0.143s (first 0.1
47s, compile 0.000s, decode 0.224s)
  NLopt_LN_BOBYQA    LRW1A                    OK MaxIters 1.833s (first 1.8
42s, compile 0.000s, decode 0.224s)
  SimulatedAnnealing LRW1A                    OK MaxIters 0.156s (first 0.1
47s, compile 0.000s, decode 0.223s)
  ParticleSwarm      LRW1A                    OK MaxIters 28.900s (first 27
.195s, compile 0.000s, decode 0.225s)
  Adam               LRW1A                    OK Default 0.197s (first 0.19
8s, compile 0.000s, decode 0.256s)
  LBFGS              LRW8A                    OK MaxIters 5.145s (first 5.2
01s, compile 0.000s, decode 1.531s)
  BFGS               LRW8A                    OK MaxIters 4.878s (first 4.8
82s, compile 0.000s, decode 1.507s)
  NLopt_LD_LBFGS     LRW8A                    OK MaxIters 5.049s (first 5.0
02s, compile 0.000s, decode 1.520s)
  ConjugateGradient  LRW8A                    OK MaxIters 6.597s (first 7.1
26s, compile 0.000s, decode 1.620s)
  Newton             LRW8A                    OK Failure 30.154s (first 30.
154s, compile 0.000s, decode 1.540s)
  NewtonTrustRegion  LRW8A                    OK Success 7.646s (first 8.02
4s, compile 0.000s, decode 1.516s)
  NelderMead         LRW8A                    OK MaxIters 2.462s (first 2.4
64s, compile 0.000s, decode 1.511s)
  NLopt_LN_BOBYQA    LRW8A                    OK MaxIters 3.507s (first 3.5
12s, compile 0.000s, decode 1.509s)
  SimulatedAnnealing LRW8A                    OK MaxIters 3.225s (first 3.2
47s, compile 0.000s, decode 1.499s)
  ParticleSwarm      LRW8A                    OK Failure 30.546s (first 30.
546s, compile 0.000s, decode 1.496s)
  Adam               LRW8A                    OK Default 3.924s (first 3.97
7s, compile 0.000s, decode 1.508s)
  LBFGS              MNISTS5LS                OK Success 0.072s (first 0.13
3s, compile 0.000s, decode 27.668s)
  BFGS               MNISTS5LS                OK Success 0.076s (first 0.14
6s, compile 0.000s, decode 27.911s)
  NLopt_LD_LBFGS     MNISTS5LS                OK Success 0.072s (first 0.14
5s, compile 0.000s, decode 27.524s)
  ConjugateGradient  MNISTS5LS                OK Success 0.086s (first 0.15
9s, compile 0.000s, decode 27.724s)
  Newton             MNISTS5LS                OK Failure 45.103s (first 45.
103s, compile 0.000s, decode 27.606s)
  NewtonTrustRegion  MNISTS5LS                OK Failure 43.697s (first 43.
697s, compile 0.000s, decode 27.434s)
  NelderMead         MNISTS5LS                OK MaxIters 20.925s (first 20
.725s, compile 0.000s, decode 27.469s)
  NLopt_LN_BOBYQA    MNISTS5LS                OK MaxIters 12.049s (first 11
.931s, compile 0.000s, decode 27.637s)
  SimulatedAnnealing MNISTS5LS                OK MaxIters 20.806s (first 20
.777s, compile 0.000s, decode 27.517s)
  ParticleSwarm      MNISTS5LS                OK Failure 39.419s (first 39.
419s, compile 0.000s, decode 27.533s)
  Adam               MNISTS5LS                OK Default 28.795s (first 29.
062s, compile 0.000s, decode 27.432s)
  LBFGS              OSCIPATH                 OK Success 0.001s (first 0.00
3s, compile 0.000s, decode 0.163s)
  BFGS               OSCIPATH                 OK Success 0.021s (first 0.02
1s, compile 0.000s, decode 0.166s)
  NLopt_LD_LBFGS     OSCIPATH                 OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.165s)
  ConjugateGradient  OSCIPATH                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.166s)
  Newton             OSCIPATH                 OK Success 0.006s (first 0.00
7s, compile 0.000s, decode 0.167s)
  NewtonTrustRegion  OSCIPATH                 OK Success 0.061s (first 0.05
4s, compile 0.000s, decode 0.192s)
  NelderMead         OSCIPATH                 OK MaxIters 0.062s (first 0.0
72s, compile 0.000s, decode 0.191s)
  NLopt_LN_BOBYQA    OSCIPATH                 OK MaxIters 0.008s (first 0.0
09s, compile 0.000s, decode 0.167s)
  SimulatedAnnealing OSCIPATH                 OK MaxIters 0.013s (first 0.0
10s, compile 0.000s, decode 0.189s)
  ParticleSwarm      OSCIPATH                 OK MaxIters 5.370s (first 5.6
65s, compile 0.000s, decode 0.167s)
  Adam               OSCIPATH                 OK Default 0.026s (first 0.02
0s, compile 0.000s, decode 0.169s)
  LBFGS              PENALTY2                 OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.168s)
  BFGS               PENALTY2                 OK Success 0.081s (first 0.08
2s, compile 0.000s, decode 0.165s)
  NLopt_LD_LBFGS     PENALTY2                      From worker 2:	 [rerun s
kipped: first run ended with Failure] [rerun skipped: first run ended with 
Failure] [rerun skipped: first run ended with Failure] [rerun skipped: firs
t run ended with Failure] [rerun skipped: first run ended with Failure] [re
run skipped: first run ended with Failure] [rerun skipped: first run ended 
with Failure] [rerun skipped: first run ended with Failure]┌ Warning: Verbo
sity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.001s, compile 0.000s, decode 0.169s)
  ConjugateGradient  PENALTY2                 OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.175s)
  Newton             PENALTY2                 OK Success 0.013s (first 0.01
8s, compile 0.000s, decode 0.168s)
  NewtonTrustRegion  PENALTY2                 OK Success 0.186s (first 0.18
1s, compile 0.000s, decode 0.163s)
  NelderMead         PENALTY2                 OK MaxIters 0.022s (first 0.0
23s, compile 0.000s, decode 0.196s)
  NLopt_LN_BOBYQA    PENALTY2                 OK MaxIters 1.208s (first 1.2
00s, compile 0.000s, decode 0.171s)
  SimulatedAnnealing PENALTY2                 OK MaxIters 0.014s (first 0.0
15s, compile 0.000s, decode 0.172s)
  ParticleSwarm      PENALTY2                 OK MaxIters 1.633s (first 2.0
37s, compile 0.000s, decode 0.168s)
  Adam               PENALTY2                 OK Default 0.025s (first 0.02
3s, compile 0.000s, decode 0.215s)
  LBFGS              PENALTY3                 OK Failure 30.067s (first 30.
067s, compile 0.000s, decode 1.898s)
  BFGS               PENALTY3                 OK Success 2.101s (first 2.09
2s, compile 0.000s, decode 1.867s)
  NLopt_LD_LBFGS     PENALTY3                      From worker 2:	 [rerun s
kipped: first run ended with Failure]┌ Warning: Verbosity toggle: convergen
ce_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.020s (first 0.020s, compile 0.000s, decode 1.908s)
  ConjugateGradient  PENALTY3                 OK Failure 0.422s (first 0.42
1s, compile 0.000s, decode 1.893s)
  Newton             PENALTY3                 OK Success 0.777s (first 0.77
9s, compile 0.000s, decode 1.885s)
  NewtonTrustRegion  PENALTY3                 OK Success 1.642s (first 1.87
7s, compile 0.000s, decode 1.917s)
  NelderMead         PENALTY3                 OK MaxIters 0.414s (first 0.4
35s, compile 0.000s, decode 1.918s)
  NLopt_LN_BOBYQA    PENALTY3                 OK MaxIters 1.534s (first 1.5
30s, compile 0.000s, decode 1.909s)
  SimulatedAnnealing PENALTY3                 OK MaxIters 0.535s (first 0.5
35s, compile 0.000s, decode 1.887s)
  ParticleSwarm      PENALTY3                 OK Failure 30.064s (first 30.
064s, compile 0.000s, decode 1.877s)
  Adam               PENALTY3                 OK Default 1.325s (first 1.33
2s, compile 0.000s, decode 1.913s)
  LBFGS              VARDIM                   OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.149s)
  BFGS               VARDIM                   OK Success 0.004s (first 0.00
8s, compile 0.000s, decode 0.151s)
  NLopt_LD_LBFGS     VARDIM                        From worker 2:	 [rerun s
kipped: first run ended with Failure]┌ Warning: Verbosity toggle: convergen
ce_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.152s)
  ConjugateGradient  VARDIM                   OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.150s)
  Newton             VARDIM                   OK Failure 0.010s (first 0.01
0s, compile 0.000s, decode 0.150s)
  NewtonTrustRegion  VARDIM                   OK Success 0.081s (first 0.08
0s, compile 0.000s, decode 0.170s)
  NelderMead         VARDIM                   OK MaxIters 0.014s (first 0.0
14s, compile 0.000s, decode 0.150s)
  NLopt_LN_BOBYQA    VARDIM                   OK MaxIters 1.179s (first 1.1
72s, compile 0.000s, decode 0.172s)
  SimulatedAnnealing VARDIM                   OK MaxIters 0.005s (first 0.0
09s, compile 0.000s, decode 0.150s)
  ParticleSwarm      VARDIM                   OK MaxIters 0.692s (first 0.9
70s, compile 0.000s, decode 0.151s)
  Adam               VARDIM                   OK Default 0.008s (first 0.01
0s, compile 0.000s, decode 0.150s)
  unconstrained: 550/550 attempted rows completed (100.0%); status: OK=550
550×19 DataFrame
 Row │ category       problem  solver              solver_class            
    ⋯
     │ String         String   String              String                  
    ⋯
─────┼─────────────────────────────────────────────────────────────────────
─────
   1 │ unconstrained  AKIVA    LBFGS               quasi-Newton            
    ⋯
   2 │ unconstrained  AKIVA    BFGS                quasi-Newton
   3 │ unconstrained  AKIVA    NLopt_LD_LBFGS      quasi-Newton
   4 │ unconstrained  AKIVA    ConjugateGradient   conjugate gradient
   5 │ unconstrained  AKIVA    Newton              Newton                  
    ⋯
   6 │ unconstrained  AKIVA    NewtonTrustRegion   Newton
   7 │ unconstrained  AKIVA    NelderMead          derivative-free
   8 │ unconstrained  AKIVA    NLopt_LN_BOBYQA     derivative-free
  ⋮  │       ⋮           ⋮             ⋮                       ⋮           
    ⋱
 544 │ unconstrained  VARDIM   Newton              Newton                  
    ⋯
 545 │ unconstrained  VARDIM   NewtonTrustRegion   Newton
 546 │ unconstrained  VARDIM   NelderMead          derivative-free
 547 │ unconstrained  VARDIM   NLopt_LN_BOBYQA     derivative-free
 548 │ unconstrained  VARDIM   SimulatedAnnealing  global heuristic        
    ⋯
 549 │ unconstrained  VARDIM   ParticleSwarm       global heuristic
 550 │ unconstrained  VARDIM   Adam                first-order (fixed budge
t)
                                                 15 columns and 535 rows om
itted
```





## Summary

`summarize_results` groups rows by solver class and solver. `completion_rate` is the
share of runs with `status == "OK"`, i.e. the solver returned at all. `success_rate` is
the share of runs whose return code is in `SUCCESS_RETCODES` (`Success`, `Terminated`,
`FirstOrderOptimal`) and is reported only for local convergence-based solvers. Runs that
stopped at `MaxIters` or `MaxTime` count as completed but not successful. `median_secs`
is the median of the clean-run wall-clock time over all rows for that solver, including
unsuccessful ones; `median_compile_secs` / `total_compile_secs` summarize the rows with a
recorded first-solve compilation time, which excludes rows lost to a hard timeout or a
worker failure. No solution-quality metric (objective value, gradient norm) is recorded
yet; see #1857.

```julia
unc_summary = summarize_results(unc_results)

plot_solve_times(unc_results, "CUTEst unconstrained Optimization.jl solve time")
plot_success_rates(unc_summary, "CUTEst unconstrained Optimization.jl success rate")
plot_compile_times(unc_results, "CUTEst unconstrained Optimization.jl compile time")
plot_performance_profile(unc_results,
    "CUTEst unconstrained Optimization.jl performance profile")
plot_work_precision(unc_results, "CUTEst unconstrained Optimization.jl work-precision";
    metric = :grad_norm)
```

```
Return code distribution:
  Success: 224
  MaxIters: 219
  Failure: 57
  Default: 50

Summary (local convergence-based solvers; success = return code in FirstOrd
erOptimal/Success/Terminated):
8×14 DataFrame
 Row │ category       solver_class        solver             completed_runs
  s ⋯
     │ String         String              String             Int64         
  I ⋯
─────┼─────────────────────────────────────────────────────────────────────
─────
   1 │ unconstrained  Newton              Newton                         50
    ⋯
   2 │ unconstrained  Newton              NewtonTrustRegion              50
   3 │ unconstrained  conjugate gradient  ConjugateGradient              50
   4 │ unconstrained  derivative-free     NLopt_LN_BOBYQA                50
   5 │ unconstrained  derivative-free     NelderMead                     50
    ⋯
   6 │ unconstrained  quasi-Newton        BFGS                           50
   7 │ unconstrained  quasi-Newton        LBFGS                          50
   8 │ unconstrained  quasi-Newton        NLopt_LD_LBFGS                 50
                                                              10 columns om
itted

Summary (budget-limited solvers; these run until maxiters and do not report
 convergence through the return code, so only completion and time are shown
):
3×10 DataFrame
 Row │ category       solver_class                solver              compl
ete ⋯
     │ String         String                      String              Int64
    ⋯
─────┼─────────────────────────────────────────────────────────────────────
─────
   1 │ unconstrained  first-order (fixed budget)  Adam                     
    ⋯
   2 │ unconstrained  global heuristic            ParticleSwarm
   3 │ unconstrained  global heuristic            SimulatedAnnealing
                                                               7 columns om
itted
```


![](figures/CUTEst_unconstrained_4_1.png)
![](figures/CUTEst_unconstrained_4_2.png)
![](figures/CUTEst_unconstrained_4_3.png)
![](figures/CUTEst_unconstrained_4_4.png)
![](figures/CUTEst_unconstrained_4_5.png)


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/OptimizationCUTEst","CUTEst_unconstrained.jmd")
```

Computer Information:

```
Julia Version 1.12.7
Commit 6d172b025e4 (2026-08-15 08:05 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 10 × Intel(R) Core(TM) i7-8700 CPU @ 3.20GHz
  WORD_SIZE: 64
  LLVM: libLLVM-18.1.7 (ORCJIT, skylake)
  GC: Built with stock GC
Threads: 10 default, 1 interactive, 10 GC (on 10 virtual cores)
Environment:
  JULIA_NUM_THREADS = auto

```

Package Information:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/Project.toml`
⌃ [1b53aba6] CUTEst v1.3.7
⌃ [a93c6f00] DataFrames v1.8.2
⌃ [b6b21f68] Ipopt v1.16.0
⌅ [2621e9c9] MadNLP v0.10.1
⌃ [b8f27783] MathOptInterface v1.53.0
  [a4795742] NLPModels v0.21.12
⌃ [7f7a1694] Optimization v5.9.1
⌃ [fd9f6733] OptimizationMOI v1.4.1
⌃ [5d9c809f] OptimizationMadNLP v2.3.1
⌃ [064b21be] OptimizationNLPModels v1.6.0
⌃ [4e6fcdb7] OptimizationNLopt v0.3.18
⌃ [36348300] OptimizationOptimJL v0.4.21
⌃ [42dfb2eb] OptimizationOptimisers v0.3.24
⌃ [91a5bcdd] Plots v1.41.7
⌃ [31c91b34] SciMLBenchmarks v0.2.1
  [10745b16] Statistics v1.11.5
⌃ [2913bbd2] StatsBase v0.34.13
  [f3b207a7] StatsPlots v0.15.8
  [8ba89e20] Distributed v1.11.0
  [37e2e46d] LinearAlgebra v1.12.0
  [56ddb016] Logging v1.11.0
  [de0858da] Printf v1.11.0
Info Packages marked with ⌃ and ⌅ have new versions available. Those with ⌃ may be upgradable, but those with ⌅ are restricted by compatibility constraints from upgrading. To see why use `status --outdated`
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/Manifest.toml`
⌃ [47edcb42] ADTypes v1.24.0
  [14f7f29c] AMD v0.5.4
  [621f4979] AbstractFFTs v1.5.0
  [6e696c72] AbstractPlutoDingetjes v1.4.1
  [1520ce14] AbstractTrees v0.4.5
⌃ [7d9f7c33] Accessors v0.1.45
⌃ [79e6a3ab] Adapt v4.7.0
  [66dad0bd] AliasTables v1.1.3
  [ec485272] ArnoldiMethod v0.4.0
  [7d9fca2a] Arpack v0.5.4
⌃ [4fba245c] ArrayInterface v7.30.1
⌃ [4c555306] ArrayLayouts v1.12.2
  [13072b0f] AxisAlgorithms v1.1.0
⌃ [aae01518] BandedMatrices v1.12.0
  [e2ed5e7c] Bijections v0.2.2
  [b2a6c25c] BinaryHeaps v1.1.0
⌃ [caf10ac8] BipartiteGraphs v0.1.14
⌃ [8e7c35d0] BlockArrays v1.10.0
⌃ [70df07ce] BracketingNonlinearSolve v1.12.7
⌅ [fa961155] CEnum v0.5.0
⌃ [1b53aba6] CUTEst v1.3.7
⌃ [d360d2e6] ChainRulesCore v1.26.1
⌃ [aaaa29a8] Clustering v0.15.8
  [523fee87] CodecBzip2 v0.8.5
  [944b1d66] CodecZlib v0.7.9
⌃ [35d6a980] ColorSchemes v3.31.0
⌃ [3da002f7] ColorTypes v0.12.1
⌃ [c3611d14] ColorVectorSpace v0.11.0
⌃ [5ae59095] Colors v0.13.1
⌅ [861a8166] Combinatorics v1.0.2
  [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
  [f70d9fcc] CommonWorldInvalidations v1.2.2
  [34da2185] Compat v4.18.1
  [b152e2b5] CompositeTypes v0.1.4
  [a33af91c] CompositionsBase v0.1.2
⌃ [2569d6c7] ConcreteStructs v0.2.8
  [88cd18e8] ConsoleProgressMonitor v0.1.2
⌃ [187b0558] ConstructionBase v1.6.0
  [d38c429a] Contour v0.6.3
  [a8cc5b0e] Crayons v4.2.0
  [9a962f9c] DataAPI v1.16.0
⌃ [a93c6f00] DataFrames v1.8.2
⌃ [864edb3b] DataStructures v0.19.6
  [e2d170a0] DataValueInterfaces v1.0.0
  [8bb1440f] DelimitedFiles v1.9.1
⌃ [2b5f629d] DiffEqBase v7.21.1
⌃ [459566f4] DiffEqCallbacks v4.19.4
  [163ba53b] DiffResults v1.1.0
⌃ [b552c78f] DiffRules v1.16.0
⌃ [a0c0ee7d] DifferentiationInterface v0.7.21
  [b4f34e82] Distances v0.10.12
⌃ [31c24e10] Distributions v0.25.131
⌅ [ffbed154] DocStringExtensions v0.9.5
⌃ [5b8099bc] DomainSets v0.8.1
⌅ [7c1d4256] DynamicPolynomials v0.6.8
  [4e289a0a] EnumX v1.0.7
⌃ [f151be2c] EnzymeCore v0.8.21
  [e2ba6199] ExprTools v0.1.11
⌃ [55351af7] ExproniconLite v0.10.14
⌃ [c87230d0] FFMPEG v0.4.5
⌃ [b86e33f2] FFTA v0.3.1
⌃ [7034ab61] FastBroadcast v1.4.0
  [9aa1b823] FastClosures v0.3.2
⌃ [a4df4552] FastPower v1.5.0
⌃ [1a297f60] FillArrays v1.17.0
⌃ [64ca27bc] FindFirstFunctions v3.2.1
  [6a86dc24] FiniteDiff v2.33.0
⌅ [53c48c17] FixedPointNumbers v0.8.6
  [1fa38f19] Format v1.3.7
⌃ [f6369f11] ForwardDiff v1.4.6
  [a85aefff] FunctionMaps v0.1.2
  [069b7b12] FunctionWrappers v1.1.3
⌃ [77dc65aa] FunctionWrappersWrappers v1.13.0
⌃ [d9f16b24] Functors v0.5.3
⌃ [46192b85] GPUArraysCore v0.2.0
⌃ [28b8d3ca] GR v0.73.27
⌃ [a0844989] Gamma v1.2.0
  [86223c79] Graphs v1.15.0
⌅ [eafb193a] Highlights v0.5.3
⌃ [34004b35] HypergeometricFunctions v0.3.30
⌃ [3263718b] ImplicitDiscreteSolve v2.3.0
  [d25df0c9] Inflate v0.1.5
⌅ [842dd82b] InlineStrings v1.4.6
  [18e54dd8] IntegerMathUtils v0.1.4
  [a98d9a8b] Interpolations v0.16.3
⌃ [8197267c] IntervalSets v0.7.14
⌃ [3587e190] InverseFunctions v0.1.17
  [41ab1584] InvertedIndices v1.3.1
⌃ [b6b21f68] Ipopt v1.16.0
⌃ [92d709cd] IrrationalConstants v0.2.6
  [82899510] IteratorInterfaceExtensions v1.0.0
  [1019f520] JLFzf v0.1.11
  [692b3bcd] JLLWrappers v1.8.0
⌅ [682c06a0] JSON v0.21.4
  [ae98c720] Jieko v0.2.1
⌅ [ccbc3e58] JumpProcesses v9.32.3
⌃ [5ab0869b] KernelDensity v0.6.12
⌃ [ba0b0d4f] Krylov v0.10.10
  [40e66cde] LDLFactorizations v0.10.2
⌃ [2faa5264] LHLFactorization v2.2.2
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.12
  [1d6d02ad] LeftChildRightSiblingTrees v0.3.0
⌃ [87fe0de2] LineSearch v0.1.18
⌃ [d3d80556] LineSearches v7.8.1
⌃ [5c8ed15e] LinearOperators v2.14.2
⌃ [7ed4a6bd] LinearSolve v5.17.3
⌃ [2ab3a3ac] LogExpFunctions v1.0.1
⌃ [e6f89c97] LoggingExtras v1.2.0
⌃ [1914dd2f] MacroTools v0.5.16
⌅ [2621e9c9] MadNLP v0.10.1
⌃ [b8f27783] MathOptInterface v1.53.0
  [bb5d69b7] MaybeInplace v0.1.8
  [442fdcdd] Measures v0.3.3
⌃ [e1d29d7a] Missings v1.2.0
⌃ [7771a370] ModelingToolkitBase v1.70.0
⌅ [2e0e35c7] Moshi v0.3.9
⌃ [46d2c3a1] MuladdMacro v0.2.7
⌅ [102ac46a] MultivariatePolynomials v0.5.19
  [6f286f6a] MultivariateStats v0.10.5
⌃ [ffc61752] Mustache v1.0.21
⌃ [d8a4904e] MutableArithmetics v1.8.0
  [a4795742] NLPModels v0.21.12
  [d41bc354] NLSolversBase v8.0.1
⌃ [76087f3c] NLopt v1.2.1
⌃ [77ba4419] NaNMath v1.1.4
⌅ [b8a86587] NearestNeighbors v0.4.29
⌃ [be0214bd] NonlinearSolveBase v2.48.0
⌃ [5959db7a] NonlinearSolveFirstOrder v2.6.1
⌃ [510215fc] Observables v0.5.5
⌃ [6fe1bfb0] OffsetArrays v1.17.0
⌃ [429524aa] Optim v2.3.1
⌃ [3bd65402] Optimisers v0.4.9
⌃ [7f7a1694] Optimization v5.9.1
⌃ [bca83a33] OptimizationBase v5.6.1
⌃ [fd9f6733] OptimizationMOI v1.4.1
⌃ [5d9c809f] OptimizationMadNLP v2.3.1
⌃ [064b21be] OptimizationNLPModels v1.6.0
⌃ [4e6fcdb7] OptimizationNLopt v0.3.18
⌃ [36348300] OptimizationOptimJL v0.4.21
⌃ [42dfb2eb] OptimizationOptimisers v0.3.24
⌃ [bac558e1] OrderedCollections v2.0.1
⌃ [bbf590c4] OrdinaryDiffEqCore v4.17.2
  [90014a1f] PDMats v0.11.41
⌅ [69de0a69] Parsers v2.8.8
  [ccf2f8ad] PlotThemes v3.3.0
⌃ [995b91a9] PlotUtils v1.4.4
⌃ [91a5bcdd] Plots v1.41.7
⌃ [e409e4f3] PoissonRandom v0.4.13
  [2dfb63ee] PooledArrays v1.4.3
  [85a6dd25] PositiveFactorizations v0.2.4
⌃ [d236fae5] PreallocationTools v1.7.1
⌃ [aea7be01] PrecompileTools v1.3.4
⌃ [21216c6a] Preferences v1.6.0
⌃ [08abe8d2] PrettyTables v3.4.8
  [27ebfcd6] Primes v0.5.7
  [33c8b6b6] ProgressLogging v0.1.6
⌃ [92933f4c] ProgressMeter v1.11.0
  [43287f4e] PtrArrays v1.4.0
⌃ [0c0d3e7f] PureKLU v1.5.0
  [1fd47b50] QuadGK v2.11.3
⌅ [be4d8f0f] Quadmath v0.5.13
  [c84ed2f1] Ratios v0.4.5
  [988b38a3] ReadOnlyArrays v0.2.0
  [795d4caa] ReadOnlyDicts v1.0.1
⌃ [3cdcf5f2] RecipesBase v1.3.4
  [01d81517] RecipesPipeline v0.6.12
⌃ [731186ca] RecursiveArrayTools v4.5.1
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
⌃ [9fe22ead] RespecializeParams v1.3.0
  [79098fc4] Rmath v0.9.0
⌃ [f2b01f46] Roots v3.0.8
⌃ [7e49a35a] RuntimeGeneratedFunctions v0.5.26
⌃ [9dfe8606] SCCNonlinearSolve v1.15.3
⌃ [0bca4576] SciMLBase v3.54.0
⌃ [31c91b34] SciMLBenchmarks v0.2.1
⌃ [19f34311] SciMLJacobianOperators v0.1.19
⌃ [a6db7da4] SciMLLogging v2.1.0
⌃ [c0aeaf25] SciMLOperators v1.30.0
⌃ [431bcebd] SciMLPublic v1.3.0
⌃ [53ae85a6] SciMLStructures v1.10.5
  [6c6a2e73] Scratch v1.3.0
⌃ [91c51154] SentinelArrays v1.4.10
⌃ [efcf1570] Setfield v1.1.2
  [992d4aef] Showoff v1.1.1
⌃ [727e6d20] SimpleNonlinearSolve v2.14.5
  [699a6c99] SimpleTraits v0.9.6
⌃ [ff4d7338] SolverCore v0.3.10
  [a2af1166] SortingAlgorithms v1.2.3
⌃ [a57abbd0] SparseColumnPivotedQR v2.1.8
⌃ [9f842d2f] SparseConnectivityTracer v1.2.3
⌃ [0a514795] SparseMatrixColorings v0.4.28
⌃ [276daf66] SpecialFunctions v2.9.0
⌃ [860ef19b] StableRNGs v1.0.4
⌅ [0c0c59c1] StarAlgebras v0.3.0
⌃ [90137ffa] StaticArrays v1.9.20
⌃ [1e83bf80] StaticArraysCore v1.4.4
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
⌃ [2913bbd2] StatsBase v0.34.13
⌃ [4c63d2b9] StatsFuns v2.2.1
  [f3b207a7] StatsPlots v0.15.8
  [69024149] StringEncodings v0.3.7
⌅ [892a3eda] StringManipulation v0.5.0
⌃ [2efcf032] SymbolicIndexingInterface v0.3.55
⌃ [19f23fe9] SymbolicLimits v1.2.1
⌃ [d1185830] SymbolicUtils v4.46.6
⌃ [0c5d862f] Symbolics v7.39.2
⌃ [ab02a1b2] TableOperations v1.2.0
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [62fd8b95] TensorCore v0.1.1
⌃ [8ea1fca8] TermInterface v2.0.0
  [5d786b92] TerminalLoggers v0.1.8
⌅ [a759f4b9] TimerOutputs v0.5.29
  [3bb67fe8] TranscodingStreams v0.11.3
  [781d530d] TruncatedStacktraces v1.4.0
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
  [41fe7b60] Unzip v0.2.0
⌃ [d30d5f5c] WeakCacheSets v0.1.0
  [44d3d7a6] Weave v0.10.12
  [cc8bc4a8] Widgets v0.6.8
  [efce3f68] WoodburyMatrices v1.1.0
⌃ [ddb6d928] YAML v0.4.16
  [ae81ac8f] ASL_jll v0.1.5+0
⌅ [68821587] Arpack_jll v3.5.2+0
⌃ [6e34b625] Bzip2_jll v1.0.9+0
⌃ [bb5f6f25] CUTEst_jll v2.7.0+0
⌃ [83423d85] Cairo_jll v1.18.7+0
  [ee1fde0b] Dbus_jll v1.16.2+0
  [2702e6a9] EpollShim_jll v0.0.20230411+1
⌃ [2e619515] Expat_jll v2.8.4+0
⌅ [b22a6f82] FFMPEG_jll v8.1.2+0
⌃ [a3f928ae] Fontconfig_jll v2.17.1+0
⌃ [d7e528f0] FreeType2_jll v2.14.3+1
⌃ [559328eb] FriBidi_jll v1.0.17+0
  [0656b61e] GLFW_jll v3.5.1+0
⌅ [d2c73de3] GR_jll v0.73.27+0
⌅ [b0724c58] GettextRuntime_jll v0.22.4+0
⌅ [61579ee1] Ghostscript_jll v9.55.1+0
⌃ [7746bdde] Glib_jll v2.88.3+0
  [3b182d85] Graphite2_jll v1.3.16+0
⌃ [2e76f6c2] HarfBuzz_jll v100.14004.0+0
⌃ [e33a78d0] Hwloc_jll v2.14.0+0
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
⌅ [9cc047cb] Ipopt_jll v300.1400.1902+0
⌃ [aacddb02] JpegTurbo_jll v3.2.0+1
⌃ [c1c5ebd0] LAME_jll v3.100.3+0
⌃ [88015f11] LERC_jll v4.2.0+0
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
⌅ [e9f186c6] Libffi_jll v3.4.7+0
⌃ [7e76a0d4] Libglvnd_jll v1.7.1+1
⌃ [94ce4f54] Libiconv_jll v1.18.0+0
⌃ [4b2f31a3] Libmount_jll v2.42.0+0
  [89763e89] Libtiff_jll v4.7.3+0
⌃ [38a345b3] Libuuid_jll v2.42.0+0
⌃ [d00139f3] METIS_jll v5.1.4+0
  [856f044c] MKL_jll v2025.2.0+0
⌃ [d7ed1dd3] MUMPS_seq_jll v500.900.100+0
  [079eb43e] NLopt_jll v2.11.0+0
  [e7412a2a] Ogg_jll v1.3.6+0
⌃ [656ef2d0] OpenBLAS32_jll v0.3.34+0
  [efe28fd5] OpenSpecFun_jll v0.5.6+0
  [91d4177d] Opus_jll v1.6.1+0
⌃ [36c8627f] Pango_jll v1.58.2+0
  [30392449] Pixman_jll v0.46.4+0
  [c0090381] Qt6Base_jll v6.10.2+2
  [629bc702] Qt6Declarative_jll v6.10.2+2
  [ce943373] Qt6ShaderTools_jll v6.10.2+1
  [6de9746b] Qt6Svg_jll v6.10.2+0
  [e99dba38] Qt6Wayland_jll v6.10.2+1
  [f50d1b31] Rmath_jll v0.5.2+0
⌃ [54dcf436] SIFDecode_jll v3.1.1+0
  [319450e9] SPRAL_jll v2025.9.18+1
  [a44049a8] Vulkan_Loader_jll v1.3.243+0
  [a2964d1f] Wayland_jll v1.24.0+0
⌅ [02c8fc9c] XML2_jll v2.13.9+0
⌃ [ffd25f8a] XZ_jll v5.8.4+0
  [f67eecfb] Xorg_libICE_jll v1.1.2+0
  [c834827a] Xorg_libSM_jll v1.2.6+0
⌃ [4f6342f7] Xorg_libX11_jll v1.8.13+0
  [0c0b7dd1] Xorg_libXau_jll v1.0.13+0
⌃ [935fb764] Xorg_libXcursor_jll v1.2.4+0
  [a3789734] Xorg_libXdmcp_jll v1.1.6+0
  [1082639a] Xorg_libXext_jll v1.3.8+0
  [d091e8ba] Xorg_libXfixes_jll v6.0.2+0
⌃ [a51aa0fd] Xorg_libXi_jll v1.8.4+0
  [d1454406] Xorg_libXinerama_jll v1.1.7+0
  [ec84b674] Xorg_libXrandr_jll v1.5.6+0
⌃ [ea2f1a96] Xorg_libXrender_jll v0.9.12+0
⌃ [a65dc6b1] Xorg_libpciaccess_jll v0.19.0+0
  [c7cfdc94] Xorg_libxcb_jll v1.17.1+0
  [cc61e674] Xorg_libxkbfile_jll v1.2.0+0
  [e920d4aa] Xorg_xcb_util_cursor_jll v0.1.6+0
  [12413925] Xorg_xcb_util_image_jll v0.4.1+0
  [2def613f] Xorg_xcb_util_jll v0.4.1+0
  [975044d2] Xorg_xcb_util_keysyms_jll v0.4.1+0
  [0d47668e] Xorg_xcb_util_renderutil_jll v0.3.10+0
  [c22f9ab0] Xorg_xcb_util_wm_jll v0.4.2+0
⌃ [35661453] Xorg_xkbcomp_jll v1.4.7+0
⌃ [33bec58e] Xorg_xkeyboard_config_jll v2.47.0+2
  [c5fb5394] Xorg_xtrans_jll v1.6.0+0
⌃ [3161d3a3] Zstd_jll v1.5.7+1
  [35ca27e7] eudev_jll v3.2.14+0
⌅ [214eeab7] fzf_jll v0.61.1+0
⌃ [a4ae2306] libaom_jll v3.14.1+0
  [0ac62f75] libass_jll v0.17.5+0
  [1183f4f0] libdecor_jll v0.2.2+0
  [8e53e030] libdrm_jll v2.4.134+0
  [2db6ffa8] libevdev_jll v1.13.4+0
⌅ [f638f0a6] libfdk_aac_jll v2.0.4+0
⌃ [36db933b] libinput_jll v1.28.1+0
⌃ [b53b4c65] libpng_jll v1.6.58+0
⌃ [9a156e7d] libva_jll v2.23.0+0
  [f27f6e37] libvorbis_jll v1.3.8+0
  [009596ad] mtdev_jll v1.1.7+0
⌃ [1317d2d5] oneTBB_jll v2022.3.0+0
⌅ [1270edf5] x264_jll v10164.0.1+0
⌅ [dfaa095f] x265_jll v4.1.0+0
  [d8fb68d0] xkbcommon_jll v1.13.0+0
  [0dad84c5] ArgTools v1.1.2
  [56f22d72] Artifacts v1.11.0
  [2a0f44e3] Base64 v1.11.0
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
  [e66e0078] CompilerSupportLibraries_jll v1.3.0+1
  [deac9b47] LibCURL_jll v8.15.0+0
  [e37daf67] LibGit2_jll v1.9.0+0
  [29816b5a] LibSSH2_jll v1.11.3+1
  [14a3606d] MozillaCACerts_jll v2025.11.4
  [4536629a] OpenBLAS_jll v0.3.29+0
  [05823500] OpenLibm_jll v0.8.7+0
  [458c3c95] OpenSSL_jll v3.5.4+0
  [efcefdf7] PCRE2_jll v10.44.0+1
  [bea87d4a] SuiteSparse_jll v7.8.3+2
  [83775a58] Zlib_jll v1.3.1+2
  [8e850b90] libblastrampoline_jll v5.15.0+0
  [8e850ede] nghttp2_jll v1.64.0+1
  [3f19e933] p7zip_jll v17.7.0+0
Info Packages marked with ⌃ and ⌅ have new versions available. Those with ⌃ may be upgradable, but those with ⌅ are restricted by compatibility constraints from upgrading. To see why use `status --outdated -m`
```

