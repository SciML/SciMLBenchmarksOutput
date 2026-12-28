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

All five CUTEst pages in this folder (`CUTEst_unconstrained`, `CUTEst_box_bounded`,
`CUTEst_bounded`, `CUTEst_unbounded`, `CUTEst_quadratic`) share the harness in
`cutest_benchmark_utils.jl`, which discovers applicable solvers via
`SciMLBenchmarkTools.default_catalog()` / `benchmark_plan(..., LocalOptimization(...))`
and provides the guarded `Distributed` worker runner, warm-up, stratified problem
selection, solution-quality verification, Dolan–Moré performance profiles, and
work-precision plots.

This page supersedes the former `CUTEst_safe_solvers.jmd`, which was removed in
[#1594](https://github.com/SciML/SciMLBenchmarks.jl/pull/1594).

## Setup

Solvers are discovered from the `SciMLBenchmarkTools` catalog and grouped by class.
Local convergence-based methods (quasi-Newton, conjugate gradient, Newton, derivative-free,
interior point, sequential quadratic, augmented Lagrangian, and polyalgorithmic solvers)
report convergence through their return code. Global heuristics and fixed-budget
Optimisers.jl rules run until `maxiters` without signaling convergence, so they are
summarized separately with completion rate and time only and are excluded from the
success-rate plot. Every solve on this page is capped at `unconstrained_timeout_seconds`.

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
then selects up to `MAX_PROBLEMS_PER_CATEGORY` across the 1–10, 11–100, and 101–`MAX_NVAR`
variable buckets. It samples each name-sorted bucket evenly, redistributing quotas when a
bucket has fewer candidates. Size strata come from CUTEst's public selection filters. The
selected and eligible counts are printed per bucket. This page sets `max_con = 0` because its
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
MAX_PROBLEMS_PER_CATEGORY = 30
MAX_NVAR = 1000
SOLVE_MAXITERS = 1000
SOLVE_TIMEOUT_SECONDS = 60.0
KNOWN_BAD_PROBLEMS = 
Selected 30 of 198 eligible problems (selected/eligible per bucket): 1-10 v
ars: 10/134, 11-100 vars: 10/40, 101-1000 vars: 10/24
Selected unconstrained problems: 30
AKIVA, CERI651ELS, DEVGLA1, GAUSSIAN, HILBERTB, LOGHAIRY, NELSONLS, POWERSU
M, STRATEC, ZANGWIL2, BA-L1LS, DIAMON2DLS, DMN15333LS, ERRINRSM, LRCOVTYPE,
 LUKSAN14LS, LUKSAN21LS, METHANL8LS, TOINTGOR, WATSON, 10FOLDTRLS, ARGLINC,
 BROWNAL, EXTROSNB, GENROSE, LRA9A, LRW8A, OSCIPATH, PENALTY2, VARDIM
Selected 30 of 198 eligible problems (selected/eligible per bucket): 1-10 v
ars: 10/134, 11-100 vars: 10/40, 101-1000 vars: 10/24
```





## Solvers

Applicable solvers are discovered from `SciMLBenchmarkTools.default_catalog()` via
`discover_solvers(WARMUP_UNCONSTRAINED_PROBLEM; coverage = :recommended, include_derivative_free = true, include_global = true, include_stochastic = true, include_fixed_budget = true)`.
Gradients (and Hessians for the Newton class) come from the NLPModels interface, so
derivative-based methods use CUTEst's analytic derivatives rather than finite differences.
Optimisers.jl rules (`first-order (fixed budget)`) need an `fg` closure, which
`build_problem` supplies from `NLPModels.objgrad!`. `Ipopt` and `MadNLP` are configured
with limited-memory Hessians (`hessian_approximation = "limited-memory"` and
`MadNLP.CompactLBFGS`). Global NLopt methods requiring finite bounds are
excluded by `solver_category_skip_reason`. Budget-limited solvers are summarized
separately from local convergence-based ones.

```julia
unconstrained_solvers = discover_solvers(
    WARMUP_UNCONSTRAINED_PROBLEM;
    coverage = :recommended,
    include_derivative_free = true,
    include_global = true,
    include_stochastic = true,
    include_fixed_budget = true,
)
```

```
[harness skip] NLopt GN_CRS2_LM: global NLopt solver requires finite box 
bounds
  [harness skip] NLopt GN_DIRECT: global NLopt solver requires finite box b
ounds
Catalog discovery on ROSENBR (coverage=recommended):
  Local convergence-based (14): Ipopt, MadNLP, NLopt LD_LBFGS, BFGS, LBFGS,
 NelderMead, PolyOpt, LBFGSB, NLopt AUGLAG (LD_LBFGS), NLopt LD_SLSQP, NLop
t LN_BOBYQA, ConjugateGradient, Newton, NewtonTrustRegion
  Budget-limited / global (5): Adam, ParticleSwarm, SimulatedAnnealing, Ada
mW, RMSProp
  Excluded by SciMLBenchmarkTools (2):
    - IPNewton: algorithm requires box bounds or nonlinear constraints
    - SAMIN: algorithm requires finite box bounds (lb/ub)
19-element Vector{String}:
 "Ipopt"
 "MadNLP"
 "NLopt LD_LBFGS"
 "BFGS"
 "LBFGS"
 "NelderMead"
 "Adam"
 "PolyOpt"
 "LBFGSB"
 "NLopt AUGLAG (LD_LBFGS)"
 "NLopt LD_SLSQP"
 "NLopt LN_BOBYQA"
 "ConjugateGradient"
 "Newton"
 "NewtonTrustRegion"
 "ParticleSwarm"
 "SimulatedAnnealing"
 "AdamW"
 "RMSProp"
```





## Run

Each (problem, solver) pair is solved twice by `run_single_solve` inside a guarded
`Distributed` worker process after a per-solver warm-up: the first run measures
wall-clock time including any remaining compilation (`first_solve_secs`, `compile_secs`),
and the second run on a fresh `OptimizationProblem` is the primary `secs` metric. If the
first run already hits `MaxTime` (or otherwise exceeds the page `maxtime`), the second run
is skipped so a timed-out pair costs one cap, not two. A row also records `solver_class`,
the return code as reported by Optimization.jl, `status`, `solver_reported_secs`, and
solution-quality measurements (`objective`, `grad_norm`, `cons_viol`). `run_benchmarks`
errors if a category is degenerate (too few completed rows or a solver with zero
completions).

```julia
# Worst case: 30 problems x 21 solvers x 20 s = 12,600 s.
unconstrained_timeout_seconds = 20.0

unc_results = run_benchmarks(
    "unconstrained",
    unconstrained_problems,
    unconstrained_solvers;
    maxtime = unconstrained_timeout_seconds,
)

display(unc_results)
```

```
Hard timeout: 100.0s per solve (worker process)
      From worker 2:	[ Info: Using local problem directory: /home/fleet/.ju
lia/artifacts/447005f21c5764d18f6ace9915318fb802f6c548/optrove-sif-0b335a4b
1a3c
      From worker 2:	[ Info: Call set_mastsif() if you want to use the full
 SIF collection.
Benchmark worker 2 ready (startup 15.7s)

Warming up solvers (JIT), results are not benchmarked:
  Ipopt              ROSENBR                  OK Success first 3.841s compi
le 3.825s clean 0.009s (total 6.015s)
  MadNLP             ROSENBR                  OK Success first 7.042s compi
le 7.036s clean 0.005s (total 7.508s)
  NLopt LD_LBFGS     ROSENBR                  OK Success first 0.241s compi
le 0.239s clean 0.000s (total 0.502s)
  BFGS               ROSENBR                  OK Success first 1.276s compi
le 1.275s clean 0.000s (total 1.502s)
  LBFGS              ROSENBR                  OK Success first 0.731s compi
le 0.731s clean 0.000s (total 1.001s)
  NelderMead         ROSENBR                  OK Success first 0.564s compi
le 0.564s clean 0.000s (total 1.002s)
  Adam               ROSENBR                  OK Default first 0.879s compi
le 0.877s clean 0.002s (total 1.503s)
  PolyOpt            ROSENBR                  OK Success first 4.393s compi
le 4.390s clean 0.002s (total 5.010s)
  LBFGSB             ROSENBR                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success first 0.516s compile 0.515s clean 0.000s (total 1.002s)
  NLopt AUGLAG (LD_LBFGS) HS35                          From worker 2:	CUTE
st solve skipped for HS35 with NLopt AUGLAG (LD_LBFGS): constraint bounds a
re not of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passe
s to NLopt
 SKIPPED SKIPPED first 0.000s compile 0.000s clean 0.000s (total 0.502s)
  NLopt LD_SLSQP     HS35                          From worker 2:	CUTEst so
lve skipped for HS35 with NLopt LD_SLSQP: constraint bounds are not of the 
cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED first 0.000s compile 0.000s clean 0.000s (total 0.501s)
  NLopt LN_BOBYQA    ROSENBR                  OK Success first 0.000s compi
le 0.000s clean 0.000s (total 0.502s)
  ConjugateGradient  ROSENBR                  OK Success first 0.597s compi
le 0.596s clean 0.000s (total 1.002s)
  Newton             ROSENBR                  OK Success first 1.220s compi
le 1.220s clean 0.000s (total 1.503s)
  NewtonTrustRegion  ROSENBR                  OK Success first 0.910s compi
le 0.905s clean 0.000s (total 1.502s)
  ParticleSwarm      ROSENBR                  OK MaxIters first 0.654s comp
ile 0.653s clean 0.001s (total 1.002s)
  SimulatedAnnealing ROSENBR                  OK MaxIters first 0.237s comp
ile 0.236s clean 0.000s (total 0.501s)
  AdamW              ROSENBR                  OK Default first 0.483s compi
le 0.481s clean 0.002s (total 1.003s)
  RMSProp            ROSENBR                  OK Default first 0.441s compi
le 0.439s clean 0.002s (total 1.003s)

Running unconstrained benchmarks
Problems: 30
Solvers: Ipopt, MadNLP, NLopt LD_LBFGS, BFGS, LBFGS, NelderMead, Adam, Poly
Opt, LBFGSB, NLopt AUGLAG (LD_LBFGS), NLopt LD_SLSQP, NLopt LN_BOBYQA, Conj
ugateGradient, Newton, NewtonTrustRegion, ParticleSwarm, SimulatedAnnealing
, AdamW, RMSProp
Per-solve time cap: 20.0 s
  Ipopt              AKIVA                    OK Success 0.004s (first 0.00
5s, compile 0.000s, decode 0.164s)
  MadNLP             AKIVA                    OK Success 0.002s (first 0.00
3s, compile 0.000s, decode 0.171s)
  NLopt LD_LBFGS     AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.184s)
  BFGS               AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.165s)
  LBFGS              AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.162s)
  NelderMead         AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.187s)
  Adam               AKIVA                    OK Default 0.019s (first 0.00
3s, compile 0.000s, decode 0.168s)
  PolyOpt            AKIVA                    OK Success 0.003s (first 0.00
4s, compile 0.000s, decode 0.171s)
  LBFGSB             AKIVA                         From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.163s)
  NLopt AUGLAG (LD_LBFGS) AKIVA                    OK Success 0.000s (first
 0.068s, compile 0.067s, decode 0.164s)
  NLopt LD_SLSQP     AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.176s)
  NLopt LN_BOBYQA    AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.203s)
  ConjugateGradient  AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.183s)
  Newton             AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.182s)
  NewtonTrustRegion  AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.186s)
  ParticleSwarm      AKIVA                    OK MaxIters 0.003s (first 0.0
03s, compile 0.000s, decode 0.180s)
  SimulatedAnnealing AKIVA                    OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.185s)
  AdamW              AKIVA                    OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.185s)
  RMSProp            AKIVA                    OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.184s)
  Ipopt              CERI651ELS               OK Success 0.028s (first 0.03
2s, compile 0.000s, decode 0.158s)
  MadNLP             CERI651ELS               OK Infeasible 0.035s (first 0
.036s, compile 0.000s, decode 0.149s)
  NLopt LD_LBFGS     CERI651ELS               OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.145s)
  BFGS               CERI651ELS               OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.151s)
  LBFGS              CERI651ELS               OK MaxIters 0.007s (first 0.0
07s, compile 0.000s, decode 0.141s)
  NelderMead         CERI651ELS               OK Failure 0.000s (first 0.00
0s, compile 0.000s, decode 0.144s)
  Adam               CERI651ELS               OK Default 0.006s (first 0.00
6s, compile 0.000s, decode 0.157s)
  PolyOpt            CERI651ELS               OK Success 0.011s (first 0.01
8s, compile 0.007s, decode 0.142s)
  LBFGSB             CERI651ELS                    From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.148s)
  NLopt AUGLAG (LD_LBFGS) CERI651ELS               OK MaxIters 0.005s (firs
t 0.006s, compile 0.000s, decode 0.180s)
  NLopt LD_SLSQP     CERI651ELS               OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.145s)
  NLopt LN_BOBYQA    CERI651ELS               OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.190s)
  ConjugateGradient  CERI651ELS               OK MaxIters 0.013s (first 0.0
13s, compile 0.000s, decode 0.176s)
  Newton             CERI651ELS               OK Success 0.010s (first 0.01
0s, compile 0.000s, decode 0.136s)
  NewtonTrustRegion  CERI651ELS               OK MaxIters 0.022s (first 0.0
23s, compile 0.000s, decode 0.138s)
  ParticleSwarm      CERI651ELS               OK MaxIters 0.011s (first 0.0
11s, compile 0.000s, decode 0.137s)
  SimulatedAnnealing CERI651ELS               OK MaxIters 0.002s (first 0.0
03s, compile 0.000s, decode 0.141s)
  AdamW              CERI651ELS               OK Default 0.006s (first 0.00
6s, compile 0.000s, decode 0.136s)
  RMSProp            CERI651ELS               OK Default 0.006s (first 0.00
6s, compile 0.000s, decode 0.141s)
  Ipopt              DEVGLA1                  OK Success 0.012s (first 0.01
2s, compile 0.000s, decode 0.123s)
  MadNLP             DEVGLA1                  OK Success 0.013s (first 0.02
4s, compile 0.000s, decode 0.117s)
  NLopt LD_LBFGS     DEVGLA1                       From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.011s, compile 0.010s, decode 0.114s)
  BFGS               DEVGLA1                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.119s)
  LBFGS              DEVGLA1                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.118s)
  NelderMead         DEVGLA1                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.121s)
  Adam               DEVGLA1                  OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.125s)
  PolyOpt            DEVGLA1                  OK Success 0.004s (first 0.00
4s, compile 0.000s, decode 0.130s)
  LBFGSB             DEVGLA1                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.128s)
  NLopt AUGLAG (LD_LBFGS) DEVGLA1                       From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.129s)
  NLopt LD_SLSQP     DEVGLA1                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.116s)
  NLopt LN_BOBYQA    DEVGLA1                  OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.115s)
  ConjugateGradient  DEVGLA1                  OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.118s)
  Newton             DEVGLA1                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.115s)
  NewtonTrustRegion  DEVGLA1                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.117s)
  ParticleSwarm      DEVGLA1                  OK MaxIters 0.004s (first 0.0
04s, compile 0.000s, decode 0.131s)
  SimulatedAnnealing DEVGLA1                  OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.129s)
  AdamW              DEVGLA1                  OK Default 0.004s (first 0.00
4s, compile 0.000s, decode 0.128s)
  RMSProp            DEVGLA1                  OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.128s)
  Ipopt              GAUSSIAN                 OK Success 0.001s (first 0.00
2s, compile 0.000s, decode 0.125s)
  MadNLP             GAUSSIAN                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.125s)
  NLopt LD_LBFGS     GAUSSIAN                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.125s)
  BFGS               GAUSSIAN                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.126s)
  LBFGS              GAUSSIAN                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.122s)
  NelderMead         GAUSSIAN                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.124s)
  Adam               GAUSSIAN                 OK Default 0.002s (first 0.00
2s, compile 0.000s, decode 0.129s)
  PolyOpt            GAUSSIAN                 OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.114s)
  LBFGSB             GAUSSIAN                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.113s)
  NLopt AUGLAG (LD_LBFGS) GAUSSIAN                 OK Success 0.000s (first
 0.000s, compile 0.000s, decode 0.114s)
  NLopt LD_SLSQP     GAUSSIAN                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.112s)
  NLopt LN_BOBYQA    GAUSSIAN                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.111s)
  ConjugateGradient  GAUSSIAN                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.124s)
  Newton             GAUSSIAN                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.126s)
  NewtonTrustRegion  GAUSSIAN                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.124s)
  ParticleSwarm      GAUSSIAN                 OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.126s)
  SimulatedAnnealing GAUSSIAN                 OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.128s)
  AdamW              GAUSSIAN                 OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.124s)
  RMSProp            GAUSSIAN                 OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.126s)
  Ipopt              HILBERTB                 OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.117s)
  MadNLP             HILBERTB                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.115s)
  NLopt LD_LBFGS     HILBERTB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.115s)
  BFGS               HILBERTB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.115s)
  LBFGS              HILBERTB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.117s)
  NelderMead         HILBERTB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.114s)
  Adam               HILBERTB                 OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.116s)
  PolyOpt            HILBERTB                 OK Success 0.016s (first 0.00
4s, compile 0.000s, decode 0.124s)
  LBFGSB             HILBERTB                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.116s)
  NLopt AUGLAG (LD_LBFGS) HILBERTB                 OK Success 0.000s (first
 0.000s, compile 0.000s, decode 0.116s)
  NLopt LD_SLSQP     HILBERTB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.115s)
  NLopt LN_BOBYQA    HILBERTB                 OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.115s)
  ConjugateGradient  HILBERTB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.114s)
  Newton             HILBERTB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.115s)
  NewtonTrustRegion  HILBERTB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.114s)
  ParticleSwarm      HILBERTB                 OK MaxIters 0.004s (first 0.0
04s, compile 0.000s, decode 0.115s)
  SimulatedAnnealing HILBERTB                 OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.113s)
  AdamW              HILBERTB                 OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.116s)
  RMSProp            HILBERTB                 OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.114s)
  Ipopt              LOGHAIRY                 OK Success 0.040s (first 0.04
1s, compile 0.000s, decode 0.134s)
  MadNLP             LOGHAIRY                 OK Success 0.027s (first 0.02
8s, compile 0.000s, decode 0.135s)
  NLopt LD_LBFGS     LOGHAIRY                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.135s)
  BFGS               LOGHAIRY                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.133s)
  LBFGS              LOGHAIRY                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.133s)
  NelderMead         LOGHAIRY                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.133s)
  Adam               LOGHAIRY                 OK Default 0.002s (first 0.00
2s, compile 0.000s, decode 0.134s)
  PolyOpt            LOGHAIRY                 OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.132s)
  LBFGSB             LOGHAIRY                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.132s)
  NLopt AUGLAG (LD_LBFGS) LOGHAIRY                 OK Success 0.000s (first
 0.000s, compile 0.000s, decode 0.121s)
  NLopt LD_SLSQP     LOGHAIRY                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.120s)
  NLopt LN_BOBYQA    LOGHAIRY                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.126s)
  ConjugateGradient  LOGHAIRY                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.134s)
  Newton             LOGHAIRY                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.131s)
  NewtonTrustRegion  LOGHAIRY                 OK MaxIters 0.003s (first 0.0
03s, compile 0.000s, decode 0.132s)
  ParticleSwarm      LOGHAIRY                 OK MaxIters 0.001s (first 0.0
02s, compile 0.000s, decode 0.133s)
  SimulatedAnnealing LOGHAIRY                 OK MaxIters 0.000s (first 0.0
00s, compile 0.000s, decode 0.121s)
  AdamW              LOGHAIRY                 OK Default 0.002s (first 0.00
2s, compile 0.000s, decode 0.120s)
  RMSProp            LOGHAIRY                 OK Default 0.002s (first 0.00
2s, compile 0.000s, decode 0.122s)
  Ipopt              NELSONLS                 OK Infeasible 0.027s (first 0
.031s, compile 0.000s, decode 0.125s)
  MadNLP             NELSONLS                 OK Infeasible 0.265s (first 0
.276s, compile 0.000s, decode 0.125s)
  NLopt LD_LBFGS     NELSONLS                      From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.111s)
  BFGS               NELSONLS                 OK MaxIters 0.010s (first 0.0
10s, compile 0.000s, decode 0.111s)
  LBFGS              NELSONLS                 OK MaxIters 0.007s (first 0.0
08s, compile 0.000s, decode 0.118s)
  NelderMead         NELSONLS                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.125s)
  Adam               NELSONLS                 OK Default 0.005s (first 0.00
5s, compile 0.000s, decode 0.124s)
  PolyOpt            NELSONLS                 OK Success 0.006s (first 0.00
6s, compile 0.000s, decode 0.125s)
  LBFGSB             NELSONLS                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.128s)
  NLopt AUGLAG (LD_LBFGS) NELSONLS                      From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.124s)
  NLopt LD_SLSQP     NELSONLS                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.123s)
  NLopt LN_BOBYQA    NELSONLS                 OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.123s)
  ConjugateGradient  NELSONLS                 OK Failure 0.000s (first 0.00
7s, compile 0.007s, decode 0.111s)
  Newton             NELSONLS                 OK MaxIters 0.017s (first 0.0
17s, compile 0.000s, decode 0.110s)
  NewtonTrustRegion  NELSONLS                 OK Success 0.005s (first 0.00
6s, compile 0.000s, decode 0.125s)
  ParticleSwarm      NELSONLS                 OK MaxIters 0.004s (first 0.0
05s, compile 0.000s, decode 0.122s)
  SimulatedAnnealing NELSONLS                 OK MaxIters 0.003s (first 0.0
02s, compile 0.000s, decode 0.126s)
  AdamW              NELSONLS                 OK Default 0.005s (first 0.01
1s, compile 0.000s, decode 0.124s)
  RMSProp            NELSONLS                 OK Default 0.005s (first 0.00
6s, compile 0.000s, decode 0.126s)
  Ipopt              POWERSUM                 OK Success 0.002s (first 0.00
3s, compile 0.000s, decode 0.115s)
  MadNLP             POWERSUM                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.109s)
  NLopt LD_LBFGS     POWERSUM                      From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.109s)
  BFGS               POWERSUM                 OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.121s)
  LBFGS              POWERSUM                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.120s)
  NelderMead         POWERSUM                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.119s)
  Adam               POWERSUM                 OK Default 0.002s (first 0.00
3s, compile 0.000s, decode 0.120s)
  PolyOpt            POWERSUM                 OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.125s)
  LBFGSB             POWERSUM                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.122s)
  NLopt AUGLAG (LD_LBFGS) POWERSUM                      From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.125s)
  NLopt LD_SLSQP     POWERSUM                 OK MaxIters 0.001s (first 0.0
02s, compile 0.000s, decode 0.120s)
  NLopt LN_BOBYQA    POWERSUM                 OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.122s)
  ConjugateGradient  POWERSUM                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.120s)
  Newton             POWERSUM                 OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.122s)
  NewtonTrustRegion  POWERSUM                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.122s)
  ParticleSwarm      POWERSUM                 OK MaxIters 0.002s (first 0.0
03s, compile 0.000s, decode 0.124s)
  SimulatedAnnealing POWERSUM                 OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.124s)
  AdamW              POWERSUM                 OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.123s)
  RMSProp            POWERSUM                 OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.122s)
  Ipopt              STRATEC                  OK MaxIters 6.841s (first 6.8
31s, compile 0.000s, decode 0.552s)
  MadNLP             STRATEC                  OK Infeasible 0.110s (first 0
.111s, compile 0.000s, decode 0.530s)
  NLopt LD_LBFGS     STRATEC                       From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.029s (first 0.029s, compile 0.000s, decode 0.529s)
  BFGS               STRATEC                  OK Failure 20.083s (first 20.
083s, compile 0.000s, decode 0.527s)
  LBFGS              STRATEC                  OK MaxIters 2.682s (first 2.6
84s, compile 0.000s, decode 0.536s)
  NelderMead         STRATEC                  OK MaxIters 0.132s (first 0.1
30s, compile 0.000s, decode 0.526s)
  Adam               STRATEC                  OK Default 2.161s (first 2.16
1s, compile 0.000s, decode 0.526s)
  PolyOpt            STRATEC                  OK Success 2.410s (first 2.41
1s, compile 0.000s, decode 0.527s)
  LBFGSB             STRATEC                       From worker 2:	 [rerun s
kipped: first run ended with Failure]┌ Info: Verbosity toggle: unsupported_
kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 2.415s (first 2.400s, compile 0.000s, decode 0.528s)
  NLopt AUGLAG (LD_LBFGS) STRATEC                       From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.028s (first 0.029s, compile 0.000s, decode 0.528s)
  NLopt LD_SLSQP     STRATEC                  OK Success 1.135s (first 1.13
2s, compile 0.000s, decode 0.529s)
  NLopt LN_BOBYQA    STRATEC                  OK Success 0.083s (first 0.08
3s, compile 0.000s, decode 0.530s)
  ConjugateGradient  STRATEC                  OK MaxIters 2.728s (first 2.7
32s, compile 0.000s, decode 0.534s)
  Newton             STRATEC                  OK Success 1.307s (first 1.30
8s, compile 0.000s, decode 0.530s)
  NewtonTrustRegion  STRATEC                  OK Success 1.705s (first 1.66
9s, compile 0.000s, decode 0.529s)
  ParticleSwarm      STRATEC                  OK MaxIters 1.091s (first 1.0
93s, compile 0.000s, decode 0.528s)
  SimulatedAnnealing STRATEC                  OK MaxIters 0.176s (first 0.1
80s, compile 0.000s, decode 0.544s)
  AdamW              STRATEC                  OK Default 2.166s (first 2.18
3s, compile 0.000s, decode 0.532s)
  RMSProp            STRATEC                  OK Default 2.150s (first 2.15
6s, compile 0.000s, decode 0.530s)
  Ipopt              ZANGWIL2                 OK Success 0.001s (first 0.00
2s, compile 0.000s, decode 0.110s)
  MadNLP             ZANGWIL2                 OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.102s)
  NLopt LD_LBFGS     ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.114s)
  BFGS               ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.113s)
  LBFGS              ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.114s)
  NelderMead         ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.114s)
  Adam               ZANGWIL2                 OK Default 0.002s (first 0.00
2s, compile 0.000s, decode 0.114s)
  PolyOpt            ZANGWIL2                 OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.114s)
  LBFGSB             ZANGWIL2                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.113s)
  NLopt AUGLAG (LD_LBFGS) ZANGWIL2                 OK Success 0.000s (first
 0.000s, compile 0.000s, decode 0.114s)
  NLopt LD_SLSQP     ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.107s)
  NLopt LN_BOBYQA    ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.102s)
  ConjugateGradient  ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.120s)
  Newton             ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.114s)
  NewtonTrustRegion  ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.114s)
  ParticleSwarm      ZANGWIL2                 OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.115s)
  SimulatedAnnealing ZANGWIL2                 OK MaxIters 0.000s (first 0.0
00s, compile 0.000s, decode 0.114s)
  AdamW              ZANGWIL2                 OK Default 0.002s (first 0.00
2s, compile 0.000s, decode 0.115s)
  RMSProp            ZANGWIL2                 OK Default 0.002s (first 0.00
2s, compile 0.000s, decode 0.119s)
  Ipopt              BA-L1LS                  OK Success 0.007s (first 0.00
8s, compile 0.000s, decode 0.346s)
  MadNLP             BA-L1LS                  OK Success 0.005s (first 0.00
5s, compile 0.000s, decode 0.338s)
  NLopt LD_LBFGS     BA-L1LS                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.338s)
  BFGS               BA-L1LS                  OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.337s)
  LBFGS              BA-L1LS                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.339s)
  NelderMead         BA-L1LS                  OK MaxIters 0.004s (first 0.0
04s, compile 0.000s, decode 0.336s)
  Adam               BA-L1LS                  OK Default 0.006s (first 0.00
6s, compile 0.000s, decode 0.339s)
  PolyOpt            BA-L1LS                  OK Success 0.008s (first 0.01
4s, compile 0.000s, decode 0.336s)
  LBFGSB             BA-L1LS                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.336s)
  NLopt AUGLAG (LD_LBFGS) BA-L1LS                  OK Success 0.000s (first
 0.000s, compile 0.000s, decode 0.337s)
  NLopt LD_SLSQP     BA-L1LS                  OK Success 0.009s (first 0.00
9s, compile 0.000s, decode 0.338s)
  NLopt LN_BOBYQA    BA-L1LS                  OK MaxIters 0.068s (first 0.0
69s, compile 0.000s, decode 0.341s)
  ConjugateGradient  BA-L1LS                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.339s)
  Newton             BA-L1LS                  OK Failure 0.156s (first 0.15
9s, compile 0.006s, decode 0.339s)
  NewtonTrustRegion  BA-L1LS                  OK MaxIters 0.167s (first 0.1
71s, compile 0.000s, decode 0.342s)
  ParticleSwarm      BA-L1LS                  OK MaxIters 0.127s (first 0.1
25s, compile 0.000s, decode 0.338s)
  SimulatedAnnealing BA-L1LS                  OK MaxIters 0.004s (first 0.0
04s, compile 0.000s, decode 0.338s)
  AdamW              BA-L1LS                  OK Default 0.006s (first 0.00
6s, compile 0.000s, decode 0.340s)
  RMSProp            BA-L1LS                  OK Default 0.006s (first 0.00
6s, compile 0.000s, decode 0.340s)
  Ipopt              DIAMON2DLS               OK Success 0.227s (first 0.23
1s, compile 0.000s, decode 0.971s)
  MadNLP             DIAMON2DLS               OK MaxIters 4.004s (first 3.9
85s, compile 0.000s, decode 0.968s)
  NLopt LD_LBFGS     DIAMON2DLS               OK Success 0.011s (first 0.01
3s, compile 0.000s, decode 0.968s)
  BFGS               DIAMON2DLS               OK MaxIters 1.971s (first 1.9
75s, compile 0.000s, decode 0.986s)
  LBFGS              DIAMON2DLS               OK MaxIters 1.885s (first 1.8
91s, compile 0.000s, decode 0.971s)
  NelderMead         DIAMON2DLS               OK MaxIters 0.300s (first 0.3
02s, compile 0.000s, decode 0.971s)
  Adam               DIAMON2DLS               OK Default 1.001s (first 1.00
3s, compile 0.000s, decode 0.981s)
  PolyOpt            DIAMON2DLS               OK MaxIters 2.694s (first 2.6
71s, compile 0.000s, decode 0.984s)
  LBFGSB             DIAMON2DLS                    From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK MaxIters 1.328s (first 1.332s, compile 0.000s, decode 0.965s)
  NLopt AUGLAG (LD_LBFGS) DIAMON2DLS               OK Success 0.505s (first
 0.508s, compile 0.000s, decode 0.977s)
  NLopt LD_SLSQP     DIAMON2DLS               OK Success 0.194s (first 0.19
8s, compile 0.000s, decode 0.970s)
  NLopt LN_BOBYQA    DIAMON2DLS               OK Success 0.034s (first 0.03
4s, compile 0.000s, decode 0.966s)
  ConjugateGradient  DIAMON2DLS               OK MaxIters 1.913s (first 1.9
14s, compile 0.000s, decode 0.966s)
  Newton             DIAMON2DLS               OK Failure 20.078s (first 20.
078s, compile 0.000s, decode 0.970s)
  NewtonTrustRegion  DIAMON2DLS               OK Failure 20.086s (first 20.
086s, compile 0.000s, decode 0.967s)
  ParticleSwarm      DIAMON2DLS               OK MaxIters 13.430s (first 13
.815s, compile 0.000s, decode 0.967s)
  SimulatedAnnealing DIAMON2DLS               OK MaxIters 0.400s (first 0.4
01s, compile 0.000s, decode 0.974s)
  AdamW              DIAMON2DLS               OK Default 1.000s (first 1.01
6s, compile 0.000s, decode 0.970s)
  RMSProp            DIAMON2DLS               OK Default 1.001s (first 1.01
3s, compile 0.000s, decode 0.966s)
  Ipopt              DMN15333LS               OK MaxIters 3.647s (first 3.6
53s, compile 0.000s, decode 1.047s)
  MadNLP             DMN15333LS               OK MaxIters 4.610s (first 4.6
17s, compile 0.000s, decode 1.034s)
  NLopt LD_LBFGS     DMN15333LS               OK Success 0.356s (first 0.35
9s, compile 0.000s, decode 1.029s)
  BFGS               DMN15333LS               OK MaxIters 2.622s (first 2.6
71s, compile 0.000s, decode 1.037s)
  LBFGS              DMN15333LS               OK MaxIters 2.256s (first 2.2
57s, compile 0.000s, decode 1.028s)
  NelderMead         DMN15333LS               OK MaxIters 2.999s (first 3.0
09s, compile 0.000s, decode 1.034s)
  Adam               DMN15333LS               OK Default 1.370s (first 1.37
9s, compile 0.000s, decode 1.032s)
  PolyOpt            DMN15333LS               OK MaxIters 3.406s (first 3.4
04s, compile 0.000s, decode 1.031s)
  LBFGSB             DMN15333LS                    From worker 2:	 [rerun s
kipped: first run ended with Failure] [rerun skipped: first run ended with 
Failure]┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK MaxIters 1.755s (first 1.761s, compile 0.000s, decode 1.034s)
  NLopt AUGLAG (LD_LBFGS) DMN15333LS                    From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 1.075s (first 1.080s, compile 0.000s, decode 1.056s)
  NLopt LD_SLSQP     DMN15333LS               OK Success 0.877s (first 0.85
9s, compile 0.000s, decode 1.032s)
  NLopt LN_BOBYQA    DMN15333LS               OK Success 0.057s (first 0.05
8s, compile 0.000s, decode 1.028s)
  ConjugateGradient  DMN15333LS               OK MaxIters 2.382s (first 2.3
82s, compile 0.000s, decode 1.035s)
  Newton             DMN15333LS               OK Failure 20.192s (first 20.
192s, compile 0.000s, decode 1.033s)
  NewtonTrustRegion  DMN15333LS               OK Failure 20.162s (first 20.
162s, compile 0.000s, decode 1.031s)
  ParticleSwarm      DMN15333LS               OK Failure 20.033s (first 20.
033s, compile 0.000s, decode 1.035s)
  SimulatedAnnealing DMN15333LS               OK MaxIters 0.408s (first 0.4
12s, compile 0.000s, decode 1.033s)
  AdamW              DMN15333LS               OK Default 1.390s (first 1.39
3s, compile 0.000s, decode 1.026s)
  RMSProp            DMN15333LS               OK Default 1.369s (first 1.42
5s, compile 0.000s, decode 1.030s)
  Ipopt              ERRINRSM                 OK Success 0.223s (first 0.22
6s, compile 0.000s, decode 0.110s)
  MadNLP             ERRINRSM                 OK Success 0.273s (first 0.26
8s, compile 0.000s, decode 0.108s)
  NLopt LD_LBFGS     ERRINRSM                      From worker 2:	 [rerun s
kipped: first run ended with Failure] [rerun skipped: first run ended with 
Failure] [rerun skipped: first run ended with Failure]┌ Warning: Verbosity 
toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.108s)
  BFGS               ERRINRSM                 OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.117s)
  LBFGS              ERRINRSM                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.123s)
  NelderMead         ERRINRSM                 OK MaxIters 0.001s (first 0.0
02s, compile 0.000s, decode 0.120s)
  Adam               ERRINRSM                 OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.116s)
  PolyOpt            ERRINRSM                 OK Success 0.005s (first 0.00
5s, compile 0.000s, decode 0.118s)
  LBFGSB             ERRINRSM                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.002s (first 0.002s, compile 0.000s, decode 0.118s)
  NLopt AUGLAG (LD_LBFGS) ERRINRSM                      From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.121s)
  NLopt LD_SLSQP     ERRINRSM                 OK Success 0.027s (first 0.02
9s, compile 0.000s, decode 0.137s)
  NLopt LN_BOBYQA    ERRINRSM                 OK MaxIters 0.055s (first 0.0
58s, compile 0.000s, decode 0.120s)
  ConjugateGradient  ERRINRSM                 OK MaxIters 0.003s (first 0.0
03s, compile 0.000s, decode 0.105s)
  Newton             ERRINRSM                 OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.117s)
  NewtonTrustRegion  ERRINRSM                 OK Success 0.016s (first 0.02
1s, compile 0.000s, decode 0.120s)
  ParticleSwarm      ERRINRSM                 OK MaxIters 0.031s (first 0.0
35s, compile 0.000s, decode 0.119s)
  SimulatedAnnealing ERRINRSM                 OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.119s)
  AdamW              ERRINRSM                 OK Default 0.004s (first 0.00
4s, compile 0.000s, decode 0.118s)
  RMSProp            ERRINRSM                 OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.120s)
  Ipopt              LRCOVTYPE                OK MaxTime 20.061s (first 20.
061s, compile 0.000s, decode 9.633s)
  MadNLP             LRCOVTYPE                OK MaxTime 20.147s (first 20.
147s, compile 0.000s, decode 9.486s)
  NLopt LD_LBFGS     LRCOVTYPE                OK Success 5.105s (first 5.15
9s, compile 0.000s, decode 9.551s)
  BFGS               LRCOVTYPE                OK Success 4.680s (first 4.73
8s, compile 0.000s, decode 9.525s)
  LBFGS              LRCOVTYPE                OK Failure 20.096s (first 20.
096s, compile 0.000s, decode 9.441s)
  NelderMead         LRCOVTYPE                OK MaxIters 14.752s (first 15
.060s, compile 0.000s, decode 9.576s)
  Adam               LRCOVTYPE                OK Default 22.816s (first 22.
816s, compile 0.000s, decode 9.467s)
  PolyOpt            LRCOVTYPE                OK Success 25.564s (first 25.
564s, compile 0.000s, decode 9.387s)
  LBFGSB             LRCOVTYPE                     From worker 2:	 [rerun s
kipped: first run ended with MaxTime] [rerun skipped: first run ended with 
MaxTime] [rerun skipped: first run ended with Failure] [rerun skipped: firs
t run ended with Default] [rerun skipped: first run ended with Success]┌ In
fo: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK MaxIters 23.050s (first 23.050s, compile 0.000s, decode 9.434s)
  NLopt AUGLAG (LD_LBFGS) LRCOVTYPE                OK Success 7.558s (first
 7.634s, compile 0.000s, decode 9.399s)
  NLopt LD_SLSQP     LRCOVTYPE                OK Success 3.761s (first 3.80
6s, compile 0.000s, decode 9.464s)
  NLopt LN_BOBYQA    LRCOVTYPE                OK MaxIters 8.647s (first 8.6
43s, compile 0.000s, decode 9.434s)
  ConjugateGradient  LRCOVTYPE                OK Failure 20.075s (first 20.
075s, compile 0.000s, decode 9.500s)
  Newton             LRCOVTYPE                OK Success 9.866s (first 9.98
7s, compile 0.000s, decode 9.401s)
  NewtonTrustRegion  LRCOVTYPE                OK Failure 20.451s (first 20.
451s, compile 0.000s, decode 9.379s)
  ParticleSwarm      LRCOVTYPE                OK Failure 20.823s (first 20.
823s, compile 0.000s, decode 9.461s)
  SimulatedAnnealing LRCOVTYPE                OK Failure 20.027s (first 20.
027s, compile 0.000s, decode 9.458s)
  AdamW              LRCOVTYPE                OK Default 22.972s (first 22.
972s, compile 0.000s, decode 9.501s)
  RMSProp            LRCOVTYPE                OK Default 23.576s (first 23.
576s, compile 0.000s, decode 9.401s)
  Ipopt              LUKSAN14LS               OK Success 0.071s (first 0.07
1s, compile 0.000s, decode 0.112s)
  MadNLP             LUKSAN14LS               OK Success 0.216s (first 0.21
8s, compile 0.000s, decode 0.109s)
  NLopt LD_LBFGS     LUKSAN14LS               OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.111s)
  BFGS               LUKSAN14LS               OK Success 0.001s (first 0.00
2s, compile 0.000s, decode 0.108s)
  LBFGS              LUKSAN14LS               OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.107s)
  NelderMead         LUKSAN14LS               OK MaxIters 0.003s (first 0.0
03s, compile 0.000s, decode 0.119s)
  Adam               LUKSAN14LS               OK Default 0.010s (first 0.00
5s, compile 0.000s, decode 0.120s)
  PolyOpt            LUKSAN14LS               OK Success 0.006s (first 0.00
6s, compile 0.000s, decode 0.108s)
  LBFGSB             LUKSAN14LS                    From worker 2:	 [rerun s
kipped: first run ended with MaxIters] [rerun skipped: first run ended with
 Failure] [rerun skipped: first run ended with Failure] [rerun skipped: fir
st run ended with Failure] [rerun skipped: first run ended with Failure] [r
erun skipped: first run ended with Default] [rerun skipped: first run ended
 with Default]┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.110s)
  NLopt AUGLAG (LD_LBFGS) LUKSAN14LS               OK Success 0.002s (first
 0.002s, compile 0.000s, decode 0.117s)
  NLopt LD_SLSQP     LUKSAN14LS               OK Success 0.086s (first 0.09
0s, compile 0.000s, decode 0.136s)
  NLopt LN_BOBYQA    LUKSAN14LS               OK MaxIters 0.182s (first 0.1
82s, compile 0.000s, decode 0.108s)
  ConjugateGradient  LUKSAN14LS               OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.106s)
  Newton             LUKSAN14LS               OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.109s)
  NewtonTrustRegion  LUKSAN14LS               OK Success 0.013s (first 0.00
9s, compile 0.000s, decode 0.112s)
  ParticleSwarm      LUKSAN14LS               OK MaxIters 0.099s (first 0.1
02s, compile 0.000s, decode 0.106s)
  SimulatedAnnealing LUKSAN14LS               OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.107s)
  AdamW              LUKSAN14LS               OK Default 0.004s (first 0.00
5s, compile 0.000s, decode 0.109s)
  RMSProp            LUKSAN14LS               OK Default 0.009s (first 0.00
5s, compile 0.000s, decode 0.118s)
  Ipopt              LUKSAN21LS               OK MaxIters 0.531s (first 0.5
36s, compile 0.000s, decode 0.129s)
  MadNLP             LUKSAN21LS               OK Success 1.036s (first 1.03
9s, compile 0.000s, decode 0.112s)
  NLopt LD_LBFGS     LUKSAN21LS               OK Success 0.005s (first 0.00
6s, compile 0.000s, decode 0.109s)
  BFGS               LUKSAN21LS               OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.110s)
  LBFGS              LUKSAN21LS               OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.110s)
  NelderMead         LUKSAN21LS               OK MaxIters 0.003s (first 0.0
03s, compile 0.000s, decode 0.107s)
  Adam               LUKSAN21LS               OK Default 0.005s (first 0.00
5s, compile 0.000s, decode 0.121s)
  PolyOpt            LUKSAN21LS               OK Success 0.006s (first 0.01
2s, compile 0.000s, decode 0.125s)
  LBFGSB             LUKSAN21LS                    From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.006s (first 0.006s, compile 0.000s, decode 0.109s)
  NLopt AUGLAG (LD_LBFGS) LUKSAN21LS               OK Success 0.005s (first
 0.006s, compile 0.000s, decode 0.109s)
  NLopt LD_SLSQP     LUKSAN21LS               OK Success 0.093s (first 0.09
3s, compile 0.000s, decode 0.108s)
  NLopt LN_BOBYQA    LUKSAN21LS               OK MaxIters 0.225s (first 0.2
26s, compile 0.000s, decode 0.110s)
  ConjugateGradient  LUKSAN21LS               OK MaxIters 0.003s (first 0.0
03s, compile 0.000s, decode 0.108s)
  Newton             LUKSAN21LS               OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.120s)
  NewtonTrustRegion  LUKSAN21LS               OK Success 0.011s (first 0.01
7s, compile 0.000s, decode 0.122s)
  ParticleSwarm      LUKSAN21LS               OK MaxIters 0.094s (first 0.1
01s, compile 0.000s, decode 0.110s)
  SimulatedAnnealing LUKSAN21LS               OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.113s)
  AdamW              LUKSAN21LS               OK Default 0.004s (first 0.00
4s, compile 0.000s, decode 0.108s)
  RMSProp            LUKSAN21LS               OK Default 0.004s (first 0.00
8s, compile 0.000s, decode 0.111s)
  Ipopt              METHANL8LS               OK MaxIters 0.338s (first 0.3
40s, compile 0.000s, decode 0.142s)
  MadNLP             METHANL8LS               OK MaxIters 0.616s (first 0.6
20s, compile 0.000s, decode 0.134s)
  NLopt LD_LBFGS     METHANL8LS               OK MaxIters 0.008s (first 0.0
09s, compile 0.000s, decode 0.136s)
  BFGS               METHANL8LS               OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.137s)
  LBFGS              METHANL8LS               OK MaxIters 0.004s (first 0.0
04s, compile 0.000s, decode 0.140s)
  NelderMead         METHANL8LS               OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.152s)
  Adam               METHANL8LS               OK Default 0.009s (first 0.00
4s, compile 0.000s, decode 0.152s)
  PolyOpt            METHANL8LS               OK Success 0.007s (first 0.00
7s, compile 0.000s, decode 0.151s)
  LBFGSB             METHANL8LS                    From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK MaxIters 0.010s (first 0.010s, compile 0.000s, decode 0.150s)
  NLopt AUGLAG (LD_LBFGS) METHANL8LS               OK MaxIters 0.009s (firs
t 0.010s, compile 0.000s, decode 0.151s)
  NLopt LD_SLSQP     METHANL8LS               OK Success 0.009s (first 0.00
9s, compile 0.000s, decode 0.152s)
  NLopt LN_BOBYQA    METHANL8LS               OK MaxIters 0.023s (first 0.0
23s, compile 0.000s, decode 0.144s)
  ConjugateGradient  METHANL8LS               OK MaxIters 0.004s (first 0.0
04s, compile 0.000s, decode 0.135s)
  Newton             METHANL8LS               OK Success 0.005s (first 0.00
6s, compile 0.000s, decode 0.151s)
  NewtonTrustRegion  METHANL8LS               OK Success 0.007s (first 0.00
8s, compile 0.000s, decode 0.155s)
  ParticleSwarm      METHANL8LS               OK MaxIters 0.029s (first 0.0
31s, compile 0.000s, decode 0.137s)
  SimulatedAnnealing METHANL8LS               OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.135s)
  AdamW              METHANL8LS               OK Default 0.004s (first 0.00
4s, compile 0.000s, decode 0.139s)
  RMSProp            METHANL8LS               OK Default 0.004s (first 0.00
4s, compile 0.000s, decode 0.140s)
  Ipopt              TOINTGOR                 OK Success 0.052s (first 0.05
9s, compile 0.000s, decode 0.120s)
  MadNLP             TOINTGOR                 OK Success 0.085s (first 0.08
8s, compile 0.000s, decode 0.113s)
  NLopt LD_LBFGS     TOINTGOR                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.102s)
  BFGS               TOINTGOR                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.115s)
  LBFGS              TOINTGOR                 OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.114s)
  NelderMead         TOINTGOR                 OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.116s)
  Adam               TOINTGOR                 OK Default 0.004s (first 0.00
9s, compile 0.000s, decode 0.124s)
  PolyOpt            TOINTGOR                 OK Success 0.005s (first 0.00
5s, compile 0.000s, decode 0.112s)
  LBFGSB             TOINTGOR                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.112s)
  NLopt AUGLAG (LD_LBFGS) TOINTGOR                 OK Success 0.001s (first
 0.001s, compile 0.000s, decode 0.112s)
  NLopt LD_SLSQP     TOINTGOR                 OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.114s)
  NLopt LN_BOBYQA    TOINTGOR                 OK MaxIters 0.060s (first 0.0
66s, compile 0.000s, decode 0.121s)
  ConjugateGradient  TOINTGOR                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.102s)
  Newton             TOINTGOR                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.112s)
  NewtonTrustRegion  TOINTGOR                 OK Success 0.030s (first 0.03
3s, compile 0.000s, decode 0.111s)
  ParticleSwarm      TOINTGOR                 OK MaxIters 0.040s (first 0.0
42s, compile 0.000s, decode 0.114s)
  SimulatedAnnealing TOINTGOR                 OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.112s)
  AdamW              TOINTGOR                 OK Default 0.004s (first 0.00
4s, compile 0.000s, decode 0.113s)
  RMSProp            TOINTGOR                 OK Default 0.004s (first 0.00
4s, compile 0.000s, decode 0.111s)
  Ipopt              WATSON                   OK Success 0.272s (first 0.28
0s, compile 0.000s, decode 0.166s)
  MadNLP             WATSON                   OK MaxIters 0.439s (first 0.4
44s, compile 0.000s, decode 0.144s)
  NLopt LD_LBFGS     WATSON                   OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.144s)
  BFGS               WATSON                   OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.156s)
  LBFGS              WATSON                   OK Success 0.001s (first 0.00
2s, compile 0.000s, decode 0.160s)
  NelderMead         WATSON                   OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.161s)
  Adam               WATSON                   OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.162s)
  PolyOpt            WATSON                   OK Success 0.004s (first 0.00
4s, compile 0.000s, decode 0.163s)
  LBFGSB             WATSON                        From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.001s, compile 0.000s, decode 0.146s)
  NLopt AUGLAG (LD_LBFGS) WATSON                   OK Success 0.001s (first
 0.001s, compile 0.000s, decode 0.144s)
  NLopt LD_SLSQP     WATSON                   OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.150s)
  NLopt LN_BOBYQA    WATSON                   OK MaxIters 0.005s (first 0.0
05s, compile 0.000s, decode 0.157s)
  ConjugateGradient  WATSON                   OK MaxIters 0.003s (first 0.0
03s, compile 0.000s, decode 0.161s)
  Newton             WATSON                   OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.166s)
  NewtonTrustRegion  WATSON                   OK MaxIters 0.030s (first 0.0
33s, compile 0.000s, decode 0.160s)
  ParticleSwarm      WATSON                   OK MaxIters 0.007s (first 0.0
07s, compile 0.000s, decode 0.145s)
  SimulatedAnnealing WATSON                   OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.144s)
  AdamW              WATSON                   OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.144s)
  RMSProp            WATSON                   OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.154s)
  Ipopt              10FOLDTRLS               OK MaxIters 3.043s (first 3.0
41s, compile 0.000s, decode 0.507s)
  MadNLP             10FOLDTRLS               OK Success 0.049s (first 0.05
2s, compile 0.000s, decode 0.499s)
  NLopt LD_LBFGS     10FOLDTRLS                    From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.006s (first 0.009s, compile 0.000s, decode 0.488s)
  BFGS               10FOLDTRLS               OK Failure 0.118s (first 0.11
5s, compile 0.000s, decode 0.493s)
  LBFGS              10FOLDTRLS               OK Failure 0.161s (first 0.12
0s, compile 0.006s, decode 0.507s)
  NelderMead         10FOLDTRLS               OK MaxIters 0.459s (first 0.5
78s, compile 0.000s, decode 0.495s)
  Adam               10FOLDTRLS               OK Default 0.350s (first 0.35
2s, compile 0.000s, decode 0.496s)
  PolyOpt            10FOLDTRLS               OK MaxIters 2.105s (first 2.0
00s, compile 0.000s, decode 0.497s)
  LBFGSB             10FOLDTRLS                    From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Unstable 0.102s (first 0.102s, compile 0.000s, decode 0.490s)
  NLopt AUGLAG (LD_LBFGS) 10FOLDTRLS                    From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.006s (first 0.007s, compile 0.000s, decode 0.489s)
  NLopt LD_SLSQP     10FOLDTRLS               OK MaxIters 1.683s (first 1.6
81s, compile 0.000s, decode 0.489s)
  NLopt LN_BOBYQA    10FOLDTRLS               OK MaxIters 0.208s (first 0.2
08s, compile 0.000s, decode 0.497s)
  ConjugateGradient  10FOLDTRLS               OK Failure 0.053s (first 0.05
4s, compile 0.000s, decode 0.493s)
  Newton             10FOLDTRLS               OK Failure 0.019s (first 0.02
4s, compile 0.000s, decode 0.514s)
  NewtonTrustRegion  10FOLDTRLS               OK Failure 20.042s (first 20.
042s, compile 0.000s, decode 0.490s)
  ParticleSwarm      10FOLDTRLS               OK Failure 20.309s (first 20.
309s, compile 0.000s, decode 0.494s)
  SimulatedAnnealing 10FOLDTRLS               OK MaxIters 0.296s (first 0.2
96s, compile 0.000s, decode 0.489s)
  AdamW              10FOLDTRLS               OK Default 0.350s (first 0.35
2s, compile 0.000s, decode 0.493s)
  RMSProp            10FOLDTRLS               OK Default 0.348s (first 0.35
1s, compile 0.000s, decode 0.493s)
  Ipopt              ARGLINC                  OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.226s)
  MadNLP             ARGLINC                  OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.217s)
  NLopt LD_LBFGS     ARGLINC                       From worker 2:	 [rerun s
kipped: first run ended with Failure] [rerun skipped: first run ended with 
Failure]┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.001s (first 0.002s, compile 0.000s, decode 0.213s)
  BFGS               ARGLINC                  OK MaxIters 0.156s (first 0.1
56s, compile 0.000s, decode 0.238s)
  LBFGS              ARGLINC                  OK MaxIters 0.177s (first 0.1
82s, compile 0.000s, decode 0.233s)
  NelderMead         ARGLINC                  OK MaxIters 0.062s (first 0.0
62s, compile 0.000s, decode 0.219s)
  Adam               ARGLINC                  OK Default 0.090s (first 0.09
0s, compile 0.000s, decode 0.213s)
  PolyOpt            ARGLINC                  OK Success 0.117s (first 0.11
5s, compile 0.000s, decode 0.214s)
  LBFGSB             ARGLINC                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.213s)
  NLopt AUGLAG (LD_LBFGS) ARGLINC                       From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.001s (first 0.002s, compile 0.000s, decode 0.213s)
  NLopt LD_SLSQP     ARGLINC                  OK Success 0.017s (first 0.01
7s, compile 0.000s, decode 0.213s)
  NLopt LN_BOBYQA    ARGLINC                  OK MaxIters 0.607s (first 0.5
98s, compile 0.000s, decode 0.213s)
  ConjugateGradient  ARGLINC                  OK Failure 0.010s (first 0.01
1s, compile 0.000s, decode 0.211s)
  Newton             ARGLINC                  OK Failure 20.062s (first 20.
062s, compile 0.000s, decode 0.213s)
  NewtonTrustRegion  ARGLINC                  OK Failure 20.083s (first 20.
083s, compile 0.000s, decode 0.216s)
  ParticleSwarm      ARGLINC                  OK MaxIters 6.105s (first 5.7
52s, compile 0.000s, decode 0.214s)
  SimulatedAnnealing ARGLINC                  OK MaxIters 0.061s (first 0.0
79s, compile 0.000s, decode 0.311s)
  AdamW              ARGLINC                  OK Default 0.095s (first 0.09
2s, compile 0.000s, decode 0.220s)
  RMSProp            ARGLINC                  OK Default 0.134s (first 0.09
1s, compile 0.000s, decode 0.215s)
  Ipopt              BROWNAL                  OK Success 0.007s (first 0.00
8s, compile 0.000s, decode 0.190s)
  MadNLP             BROWNAL                  OK Success 0.005s (first 0.00
5s, compile 0.000s, decode 0.238s)
  NLopt LD_LBFGS     BROWNAL                       From worker 2:	 [rerun s
kipped: first run ended with Failure] [rerun skipped: first run ended with 
Failure]┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.001s (first 0.001s, compile 0.000s, decode 0.192s)
  BFGS               BROWNAL                  OK Success 0.003s (first 0.00
4s, compile 0.000s, decode 0.187s)
  LBFGS              BROWNAL                  OK Success 0.005s (first 0.00
6s, compile 0.000s, decode 0.209s)
  NelderMead         BROWNAL                  OK MaxIters 0.022s (first 0.0
26s, compile 0.000s, decode 0.204s)
  Adam               BROWNAL                  OK Default 0.046s (first 0.04
6s, compile 0.000s, decode 0.193s)
  PolyOpt            BROWNAL                  OK Success 0.063s (first 0.05
9s, compile 0.000s, decode 0.196s)
  LBFGSB             BROWNAL                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.188s)
  NLopt AUGLAG (LD_LBFGS) BROWNAL                       From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.001s (first 0.001s, compile 0.000s, decode 0.189s)
  NLopt LD_SLSQP     BROWNAL                  OK Success 0.274s (first 0.27
0s, compile 0.000s, decode 0.187s)
  NLopt LN_BOBYQA    BROWNAL                  OK MaxIters 0.606s (first 0.6
05s, compile 0.000s, decode 0.188s)
  ConjugateGradient  BROWNAL                  OK MaxIters 0.107s (first 0.1
08s, compile 0.000s, decode 0.193s)
  Newton             BROWNAL                  OK Success 0.424s (first 0.38
8s, compile 0.000s, decode 0.194s)
  NewtonTrustRegion  BROWNAL                  OK Success 0.125s (first 0.13
5s, compile 0.000s, decode 0.186s)
  ParticleSwarm      BROWNAL                  OK MaxIters 2.810s (first 2.8
76s, compile 0.000s, decode 0.189s)
  SimulatedAnnealing BROWNAL                  OK MaxIters 0.025s (first 0.0
25s, compile 0.000s, decode 0.188s)
  AdamW              BROWNAL                  OK Default 0.046s (first 0.04
6s, compile 0.000s, decode 0.187s)
  RMSProp            BROWNAL                  OK Default 0.045s (first 0.04
9s, compile 0.000s, decode 0.187s)
  Ipopt              EXTROSNB                 OK Success 0.312s (first 0.31
0s, compile 0.000s, decode 0.111s)
  MadNLP             EXTROSNB                 OK Success 0.284s (first 0.18
3s, compile 0.000s, decode 0.114s)
  NLopt LD_LBFGS     EXTROSNB                 OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.131s)
  BFGS               EXTROSNB                 OK MaxIters 0.265s (first 0.2
93s, compile 0.000s, decode 0.216s)
  LBFGS              EXTROSNB                 OK MaxIters 0.042s (first 0.0
46s, compile 0.000s, decode 0.166s)
  NelderMead         EXTROSNB                 OK MaxIters 0.128s (first 0.1
36s, compile 0.000s, decode 0.113s)
  Adam               EXTROSNB                 OK Default 0.089s (first 0.03
3s, compile 0.000s, decode 0.154s)
  PolyOpt            EXTROSNB                 OK MaxIters 0.237s (first 0.3
44s, compile 0.000s, decode 0.113s)
  LBFGSB             EXTROSNB                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.031s (first 0.030s, compile 0.000s, decode 0.146s)
  NLopt AUGLAG (LD_LBFGS) EXTROSNB                 OK Success 0.005s (first
 0.005s, compile 0.000s, decode 0.149s)
  NLopt LD_SLSQP     EXTROSNB                 OK MaxTime 20.402s (first 20.
402s, compile 0.000s, decode 0.114s)
  NLopt LN_BOBYQA    EXTROSNB                 OK MaxIters 0.011s (first 0.0
11s, compile 0.000s, decode 0.118s)
  ConjugateGradient  EXTROSNB                 OK MaxIters 0.023s (first 0.0
23s, compile 0.000s, decode 0.118s)
  Newton             EXTROSNB                 OK MaxIters 5.146s (first 5.0
84s, compile 0.000s, decode 0.116s)
  NewtonTrustRegion  EXTROSNB                 OK Failure 20.043s (first 20.
043s, compile 0.000s, decode 0.118s)
  ParticleSwarm      EXTROSNB                 OK MaxIters 14.752s (first 15
.033s, compile 0.000s, decode 0.117s)
  SimulatedAnnealing EXTROSNB                 OK MaxIters 0.008s (first 0.0
08s, compile 0.000s, decode 0.114s)
  AdamW              EXTROSNB                 OK Default 0.024s (first 0.02
4s, compile 0.000s, decode 0.113s)
  RMSProp            EXTROSNB                 OK Default 0.022s (first 0.01
9s, compile 0.000s, decode 0.119s)
  Ipopt              GENROSE                  OK MaxIters 1.734s (first 1.7
43s, compile 0.000s, decode 0.127s)
  MadNLP             GENROSE                  OK MaxIters 4.174s (first 4.2
18s, compile 0.000s, decode 0.116s)
  NLopt LD_LBFGS     GENROSE                  OK MaxIters 0.349s (first 0.3
50s, compile 0.000s, decode 0.112s)
  BFGS               GENROSE                  OK MaxIters 0.083s (first 0.0
79s, compile 0.000s, decode 0.111s)
  LBFGS              GENROSE                  OK MaxIters 0.017s (first 0.0
17s, compile 0.000s, decode 0.110s)
  NelderMead         GENROSE                  OK MaxIters 0.036s (first 0.0
34s, compile 0.000s, decode 0.111s)
  Adam               GENROSE                  OK Default 0.019s (first 0.01
5s, compile 0.000s, decode 0.124s)
  PolyOpt            GENROSE                  OK Success 0.076s (first 0.08
1s, compile 0.000s, decode 0.124s)
  LBFGSB             GENROSE                       From worker 2:	 [rerun s
kipped: first run ended with MaxTime] [rerun skipped: first run ended with 
Failure]┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK MaxIters 0.033s (first 0.033s, compile 0.000s, decode 0.111s)
  NLopt AUGLAG (LD_LBFGS) GENROSE                  OK MaxIters 0.351s (firs
t 0.353s, compile 0.000s, decode 0.117s)
  NLopt LD_SLSQP     GENROSE                  OK MaxIters 13.460s (first 13
.470s, compile 0.000s, decode 0.114s)
  NLopt LN_BOBYQA    GENROSE                  OK MaxIters 0.004s (first 0.0
06s, compile 0.000s, decode 0.112s)
  ConjugateGradient  GENROSE                  OK MaxIters 0.016s (first 0.0
16s, compile 0.000s, decode 0.119s)
  Newton             GENROSE                  OK Success 0.532s (first 0.53
9s, compile 0.000s, decode 0.126s)
  NewtonTrustRegion  GENROSE                  OK Success 9.318s (first 9.64
0s, compile 0.000s, decode 0.112s)
  ParticleSwarm      GENROSE                  OK MaxIters 3.137s (first 3.1
18s, compile 0.000s, decode 0.115s)
  SimulatedAnnealing GENROSE                  OK MaxIters 0.005s (first 0.0
05s, compile 0.000s, decode 0.113s)
  AdamW              GENROSE                  OK Default 0.019s (first 0.01
5s, compile 0.000s, decode 0.112s)
  RMSProp            GENROSE                  OK Default 0.018s (first 0.01
3s, compile 0.000s, decode 0.116s)
  Ipopt              LRA9A                    OK Success 0.177s (first 0.18
1s, compile 0.000s, decode 0.635s)
  MadNLP             LRA9A                    OK Success 0.268s (first 0.27
0s, compile 0.000s, decode 0.592s)
  NLopt LD_LBFGS     LRA9A                    OK Success 0.062s (first 0.06
4s, compile 0.000s, decode 0.591s)
  BFGS               LRA9A                    OK Success 0.251s (first 0.25
2s, compile 0.000s, decode 0.592s)
  LBFGS              LRA9A                    OK Success 0.118s (first 0.11
9s, compile 0.000s, decode 0.589s)
  NelderMead         LRA9A                    OK MaxIters 0.628s (first 0.6
30s, compile 0.000s, decode 0.592s)
  Adam               LRA9A                    OK Default 1.015s (first 1.01
8s, compile 0.000s, decode 0.591s)
  PolyOpt            LRA9A                    OK Success 1.488s (first 1.51
4s, compile 0.000s, decode 0.592s)
  LBFGSB             LRA9A                         From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.086s (first 0.089s, compile 0.000s, decode 0.595s)
  NLopt AUGLAG (LD_LBFGS) LRA9A                    OK Success 0.072s (first
 0.073s, compile 0.000s, decode 0.592s)
  NLopt LD_SLSQP     LRA9A                    OK Success 0.261s (first 0.26
3s, compile 0.000s, decode 0.590s)
  NLopt LN_BOBYQA    LRA9A                    OK MaxIters 0.758s (first 0.7
63s, compile 0.000s, decode 0.598s)
  ConjugateGradient  LRA9A                    OK Success 0.220s (first 0.22
2s, compile 0.000s, decode 0.590s)
  Newton             LRA9A                    OK Success 0.951s (first 0.96
6s, compile 0.000s, decode 0.591s)
  NewtonTrustRegion  LRA9A                    OK Success 0.161s (first 0.16
3s, compile 0.000s, decode 0.590s)
  ParticleSwarm      LRA9A                    OK Failure 20.047s (first 20.
047s, compile 0.000s, decode 0.587s)
  SimulatedAnnealing LRA9A                    OK MaxIters 1.060s (first 1.0
49s, compile 0.000s, decode 0.592s)
  AdamW              LRA9A                    OK Default 1.004s (first 1.01
5s, compile 0.000s, decode 0.592s)
  RMSProp            LRA9A                    OK Default 1.012s (first 1.01
3s, compile 0.000s, decode 0.592s)
  Ipopt              LRW8A                    OK MaxIters 7.082s (first 7.0
16s, compile 0.000s, decode 0.800s)
  MadNLP             LRW8A                    OK Success 5.971s (first 6.73
0s, compile 0.000s, decode 1.111s)
  NLopt LD_LBFGS     LRW8A                    OK Success 0.118s (first 0.12
0s, compile 0.000s, decode 0.796s)
  BFGS               LRW8A                    OK Success 0.405s (first 0.40
8s, compile 0.000s, decode 0.801s)
  LBFGS              LRW8A                    OK Success 0.175s (first 0.17
6s, compile 0.000s, decode 0.805s)
  NelderMead         LRW8A                    OK MaxIters 1.365s (first 1.3
93s, compile 0.000s, decode 0.813s)
  Adam               LRW8A                    OK Default 2.360s (first 2.67
7s, compile 0.000s, decode 1.213s)
  PolyOpt            LRW8A                    OK Success 2.853s (first 2.85
1s, compile 0.000s, decode 0.794s)
  LBFGSB             LRW8A                         From worker 2:	 [rerun s
kipped: first run ended with Failure]┌ Info: Verbosity toggle: unsupported_
kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.139s (first 0.139s, compile 0.000s, decode 0.800s)
  NLopt AUGLAG (LD_LBFGS) LRW8A                    OK Success 0.144s (first
 0.151s, compile 0.000s, decode 0.792s)
  NLopt LD_SLSQP     LRW8A                    OK Success 1.615s (first 1.62
4s, compile 0.000s, decode 0.789s)
  NLopt LN_BOBYQA    LRW8A                    OK MaxIters 1.803s (first 1.8
21s, compile 0.000s, decode 0.789s)
  ConjugateGradient  LRW8A                    OK Success 0.151s (first 0.15
8s, compile 0.000s, decode 0.840s)
  Newton             LRW8A                    OK Success 3.346s (first 3.47
7s, compile 0.000s, decode 0.943s)
  NewtonTrustRegion  LRW8A                    OK Success 0.700s (first 0.84
7s, compile 0.000s, decode 0.826s)
  ParticleSwarm      LRW8A                    OK Failure 20.438s (first 20.
438s, compile 0.000s, decode 0.814s)
  SimulatedAnnealing LRW8A                    OK MaxIters 1.895s (first 1.9
00s, compile 0.000s, decode 0.804s)
  AdamW              LRW8A                    OK Default 2.141s (first 2.13
6s, compile 0.000s, decode 0.805s)
  RMSProp            LRW8A                    OK Default 2.133s (first 2.12
8s, compile 0.000s, decode 0.807s)
  Ipopt              OSCIPATH                 OK Success 0.019s (first 0.01
5s, compile 0.000s, decode 0.116s)
  MadNLP             OSCIPATH                 OK Success 0.071s (first 0.07
2s, compile 0.000s, decode 0.114s)
  NLopt LD_LBFGS     OSCIPATH                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.114s)
  BFGS               OSCIPATH                 OK Success 0.004s (first 0.00
6s, compile 0.000s, decode 0.114s)
  LBFGS              OSCIPATH                 OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.112s)
  NelderMead         OSCIPATH                 OK MaxIters 0.031s (first 0.0
35s, compile 0.000s, decode 0.112s)
  Adam               OSCIPATH                 OK Default 0.011s (first 0.01
5s, compile 0.000s, decode 0.113s)
  PolyOpt            OSCIPATH                 OK Success 0.018s (first 0.02
0s, compile 0.000s, decode 0.111s)
  LBFGSB             OSCIPATH                      From worker 2:	 [rerun s
kipped: first run ended with Failure]┌ Info: Verbosity toggle: unsupported_
kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.113s)
  NLopt AUGLAG (LD_LBFGS) OSCIPATH                 OK Success 0.000s (first
 0.000s, compile 0.000s, decode 0.112s)
  NLopt LD_SLSQP     OSCIPATH                 OK Success 0.245s (first 0.24
5s, compile 0.000s, decode 0.115s)
  NLopt LN_BOBYQA    OSCIPATH                 OK MaxIters 0.004s (first 0.0
05s, compile 0.000s, decode 0.112s)
  ConjugateGradient  OSCIPATH                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.111s)
  Newton             OSCIPATH                 OK Success 0.002s (first 0.00
5s, compile 0.000s, decode 0.124s)
  NewtonTrustRegion  OSCIPATH                 OK Success 0.040s (first 0.04
0s, compile 0.000s, decode 0.121s)
  ParticleSwarm      OSCIPATH                 OK MaxIters 2.894s (first 2.9
62s, compile 0.000s, decode 0.115s)
  SimulatedAnnealing OSCIPATH                 OK MaxIters 0.004s (first 0.0
04s, compile 0.000s, decode 0.115s)
  AdamW              OSCIPATH                 OK Default 0.012s (first 0.01
2s, compile 0.000s, decode 0.110s)
  RMSProp            OSCIPATH                 OK Default 0.010s (first 0.01
6s, compile 0.000s, decode 0.110s)
  Ipopt              PENALTY2                 OK Success 0.104s (first 0.10
7s, compile 0.000s, decode 0.131s)
  MadNLP             PENALTY2                 OK Infeasible 0.260s (first 0
.253s, compile 0.000s, decode 0.113s)
  NLopt LD_LBFGS     PENALTY2                      From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.001s, compile 0.000s, decode 0.113s)
  BFGS               PENALTY2                 OK Success 0.036s (first 0.03
6s, compile 0.000s, decode 0.117s)
  LBFGS              PENALTY2                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.120s)
  NelderMead         PENALTY2                 OK MaxIters 0.010s (first 0.0
11s, compile 0.000s, decode 0.126s)
  Adam               PENALTY2                 OK Default 0.013s (first 0.01
4s, compile 0.000s, decode 0.127s)
  PolyOpt            PENALTY2                 OK Success 0.018s (first 0.02
2s, compile 0.000s, decode 0.125s)
  LBFGSB             PENALTY2                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.126s)
  NLopt AUGLAG (LD_LBFGS) PENALTY2                      From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.001s, compile 0.000s, decode 0.115s)
  NLopt LD_SLSQP     PENALTY2                 OK Success 0.008s (first 0.00
8s, compile 0.000s, decode 0.113s)
  NLopt LN_BOBYQA    PENALTY2                 OK Success 0.006s (first 0.00
7s, compile 0.000s, decode 0.114s)
  ConjugateGradient  PENALTY2                 OK Success 0.002s (first 0.00
3s, compile 0.000s, decode 0.125s)
  Newton             PENALTY2                 OK Success 0.006s (first 0.00
9s, compile 0.000s, decode 0.126s)
  NewtonTrustRegion  PENALTY2                 OK Success 0.077s (first 0.22
0s, compile 0.000s, decode 0.128s)
  ParticleSwarm      PENALTY2                 OK MaxIters 0.768s (first 0.7
68s, compile 0.000s, decode 0.112s)
  SimulatedAnnealing PENALTY2                 OK MaxIters 0.006s (first 0.0
06s, compile 0.000s, decode 0.113s)
  AdamW              PENALTY2                 OK Default 0.015s (first 0.01
2s, compile 0.000s, decode 0.114s)
  RMSProp            PENALTY2                 OK Default 0.011s (first 0.01
1s, compile 0.000s, decode 0.115s)
  Ipopt              VARDIM                   OK Success 0.023s (first 0.02
5s, compile 0.000s, decode 0.113s)
  MadNLP             VARDIM                   OK Success 0.013s (first 0.01
4s, compile 0.000s, decode 0.112s)
  NLopt LD_LBFGS     VARDIM                        From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.111s)
  BFGS               VARDIM                   OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.111s)
  LBFGS              VARDIM                   OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.111s)
  NelderMead         VARDIM                   OK MaxIters 0.007s (first 0.0
11s, compile 0.000s, decode 0.112s)
  Adam               VARDIM                   OK Default 0.005s (first 0.00
6s, compile 0.000s, decode 0.111s)
  PolyOpt            VARDIM                   OK MaxIters 0.018s (first 0.0
23s, compile 0.000s, decode 0.112s)
  LBFGSB             VARDIM                        From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.110s)
  NLopt AUGLAG (LD_LBFGS) VARDIM                        From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.099s)
  NLopt LD_SLSQP     VARDIM                   OK Success 0.020s (first 0.02
0s, compile 0.000s, decode 0.098s)
  NLopt LN_BOBYQA    VARDIM                   OK MaxIters 0.593s (first 0.5
90s, compile 0.000s, decode 0.104s)
  ConjugateGradient  VARDIM                   OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.098s)
  Newton             VARDIM                   OK Failure 0.005s (first 0.00
9s, compile 0.000s, decode 0.100s)
  NewtonTrustRegion  VARDIM                   OK Success 0.033s (first 0.03
5s, compile 0.000s, decode 0.111s)
  ParticleSwarm      VARDIM                   OK MaxIters 0.331s (first 0.3
35s, compile 0.000s, decode 0.102s)
  SimulatedAnnealing VARDIM                   OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.100s)
  AdamW              VARDIM                   OK Default 0.005s (first 0.00
9s, compile 0.000s, decode 0.099s)
  RMSProp            VARDIM                   OK Default 0.005s (first 0.00
5s, compile 0.000s, decode 0.111s)
  unconstrained: 570/570 attempted rows completed (100.0%); status: OK=570
570×19 DataFrame
 Row │ category       problem  solver              solver_class            
    ⋯
     │ String         String   String              String                  
    ⋯
─────┼─────────────────────────────────────────────────────────────────────
─────
   1 │ unconstrained  AKIVA    Ipopt               interior point          
    ⋯
   2 │ unconstrained  AKIVA    MadNLP              interior point
   3 │ unconstrained  AKIVA    NLopt LD_LBFGS      quasi-Newton
   4 │ unconstrained  AKIVA    BFGS                quasi-Newton
   5 │ unconstrained  AKIVA    LBFGS               quasi-Newton            
    ⋯
   6 │ unconstrained  AKIVA    NelderMead          derivative-free
   7 │ unconstrained  AKIVA    Adam                first-order (fixed budge
t)
   8 │ unconstrained  AKIVA    PolyOpt             polyalgorithm
  ⋮  │       ⋮           ⋮             ⋮                       ⋮           
    ⋱
 564 │ unconstrained  VARDIM   ConjugateGradient   conjugate gradient      
    ⋯
 565 │ unconstrained  VARDIM   Newton              Newton
 566 │ unconstrained  VARDIM   NewtonTrustRegion   Newton
 567 │ unconstrained  VARDIM   ParticleSwarm       global heuristic
 568 │ unconstrained  VARDIM   SimulatedAnnealing  global heuristic        
    ⋯
 569 │ unconstrained  VARDIM   AdamW               first-order (fixed budge
t)
 570 │ unconstrained  VARDIM   RMSProp             first-order (fixed budge
t)
                                                 15 columns and 555 rows om
itted
```





## Summary

`summarize_results` groups rows by category, solver class, and solver. `completion_rate`
is the share of runs with `status == "OK"`, `success_rate` is the share of runs whose
return code is in `SUCCESS_RETCODES` (`Success`, `Terminated`, `FirstOrderOptimal`), and
`verified_success_rate` additionally verifies solution quality: constraint/bound violation
at most `FEAS_TOL` (`1e-6`), and either projected gradient norm at most `OPT_TOL` (`1e-5`)
or relative objective gap at most `GAP_TOL` (`1e-6`) from the best feasible objective found
for that problem. Success rates are reported only for local convergence-based solvers.
Runs that stopped at `MaxIters` or `MaxTime` count as completed but not successful.
`median_secs` is the median attempted-run wall-clock time; `median_compile_secs` and
`total_compile_secs` summarize rows with recorded first-solve compilation timings. The
Dolan–Moré performance profile compares solve times among verified successes.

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
  Success: 266
  MaxIters: 157
  Default: 90
  Failure: 48
  Infeasible: 5
  MaxTime: 3
  Unstable: 1

Summary (local convergence-based solvers; success = return code in FirstOrd
erOptimal/Success/Terminated):
14×14 DataFrame
 Row │ category       solver_class          solver                   comple
ted ⋯
     │ String         String                String                   Int64 
    ⋯
─────┼─────────────────────────────────────────────────────────────────────
─────
   1 │ unconstrained  Newton                Newton                         
    ⋯
   2 │ unconstrained  Newton                NewtonTrustRegion
   3 │ unconstrained  augmented Lagrangian  NLopt AUGLAG (LD_LBFGS)
   4 │ unconstrained  conjugate gradient    ConjugateGradient
   5 │ unconstrained  derivative-free       NLopt LN_BOBYQA                
    ⋯
   6 │ unconstrained  derivative-free       NelderMead
   7 │ unconstrained  interior point        Ipopt
   8 │ unconstrained  interior point        MadNLP
   9 │ unconstrained  polyalgorithm         PolyOpt                        
    ⋯
  10 │ unconstrained  quasi-Newton          BFGS
  11 │ unconstrained  quasi-Newton          LBFGS
  12 │ unconstrained  quasi-Newton          LBFGSB
  13 │ unconstrained  quasi-Newton          NLopt LD_LBFGS                 
    ⋯
  14 │ unconstrained  sequential quadratic  NLopt LD_SLSQP
                                                              11 columns om
itted

Summary (budget-limited solvers; these run until maxiters and do not report
 convergence through the return code, so only completion and time are shown
):
5×10 DataFrame
 Row │ category       solver_class                solver              compl
ete ⋯
     │ String         String                      String              Int64
    ⋯
─────┼─────────────────────────────────────────────────────────────────────
─────
   1 │ unconstrained  first-order (fixed budget)  Adam                     
    ⋯
   2 │ unconstrained  first-order (fixed budget)  AdamW
   3 │ unconstrained  first-order (fixed budget)  RMSProp
   4 │ unconstrained  global heuristic            ParticleSwarm
   5 │ unconstrained  global heuristic            SimulatedAnnealing       
    ⋯
                                                               7 columns om
itted
```


![](figures/CUTEst_unconstrained_5_1.png)
![](figures/CUTEst_unconstrained_5_2.png)
![](figures/CUTEst_unconstrained_5_3.png)
![](figures/CUTEst_unconstrained_5_4.png)
![](figures/CUTEst_unconstrained_5_5.png)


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
  CPU: 10 × AMD Ryzen 5 9600X 6-Core Processor
  WORD_SIZE: 64
  LLVM: libLLVM-18.1.7 (ORCJIT, znver5)
  GC: Built with stock GC
Threads: 10 default, 1 interactive, 10 GC (on 10 virtual cores)
Environment:
  JULIA_NUM_THREADS = auto

```

Package Information:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/Project.toml`
⌃ [1b53aba6] CUTEst v1.3.7
  [a93c6f00] DataFrames v1.8.3
⌃ [b6b21f68] Ipopt v1.17.0
⌅ [2621e9c9] MadNLP v0.10.3
⌃ [b8f27783] MathOptInterface v1.55.0
  [a4795742] NLPModels v0.21.12
  [7f7a1694] Optimization v5.9.3
  [43fad042] OptimizationIpopt v1.5.1
  [22f7324a] OptimizationLBFGSB v1.6.2
  [fd9f6733] OptimizationMOI v1.6.4
  [5d9c809f] OptimizationMadNLP v2.4.1
  [064b21be] OptimizationNLPModels v1.6.2
  [4e6fcdb7] OptimizationNLopt v0.3.23
  [36348300] OptimizationOptimJL v0.4.27
  [42dfb2eb] OptimizationOptimisers v0.3.29
  [500b13db] OptimizationPolyalgorithms v0.3.14
  [91a5bcdd] Plots v1.41.11
⌃ [b3e5b1b7] SciMLBenchmarkTools v1.1.0
⌃ [31c91b34] SciMLBenchmarks v0.2.3
  [10745b16] Statistics v1.11.5
  [2913bbd2] StatsBase v0.34.14
  [f3b207a7] StatsPlots v0.15.8
  [8ba89e20] Distributed v1.11.0
  [37e2e46d] LinearAlgebra v1.12.0
  [56ddb016] Logging v1.11.0
  [de0858da] Printf v1.11.0
  [9e88b42a] Serialization v1.11.0
Info Packages marked with ⌃ and ⌅ have new versions available. Those with ⌃ may be upgradable, but those with ⌅ are restricted by compatibility constraints from upgrading. To see why use `status --outdated`
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/Manifest.toml`
  [47edcb42] ADTypes v1.25.1
  [14f7f29c] AMD v0.5.4
  [621f4979] AbstractFFTs v1.5.0
  [6e696c72] AbstractPlutoDingetjes v1.4.1
  [1520ce14] AbstractTrees v0.4.5
  [7d9f7c33] Accessors v0.1.46
  [79e6a3ab] Adapt v4.8.1
  [66dad0bd] AliasTables v1.1.3
  [ec485272] ArnoldiMethod v0.4.0
  [7d9fca2a] Arpack v0.5.4
  [4fba245c] ArrayInterface v7.31.0
  [4c555306] ArrayLayouts v1.16.2
  [13072b0f] AxisAlgorithms v1.1.0
  [aae01518] BandedMatrices v1.15.0
  [e2ed5e7c] Bijections v0.2.2
  [b2a6c25c] BinaryHeaps v1.1.0
⌃ [caf10ac8] BipartiteGraphs v0.1.16
  [8e7c35d0] BlockArrays v1.11.0
  [70df07ce] BracketingNonlinearSolve v1.17.0
⌅ [fa961155] CEnum v0.5.0
⌃ [1b53aba6] CUTEst v1.3.7
  [d360d2e6] ChainRulesCore v1.27.1
  [aaaa29a8] Clustering v0.15.9
  [523fee87] CodecBzip2 v0.8.5
  [944b1d66] CodecZlib v0.7.9
  [35d6a980] ColorSchemes v3.32.0
  [3da002f7] ColorTypes v0.12.5
  [c3611d14] ColorVectorSpace v0.11.3
  [5ae59095] Colors v0.13.4
⌅ [861a8166] Combinatorics v1.0.2
⌃ [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
⌃ [f70d9fcc] CommonWorldInvalidations v1.2.3
  [34da2185] Compat v4.18.1
  [b152e2b5] CompositeTypes v0.1.4
  [a33af91c] CompositionsBase v0.1.2
⌃ [2569d6c7] ConcreteStructs v0.2.10
  [88cd18e8] ConsoleProgressMonitor v0.1.2
  [187b0558] ConstructionBase v1.6.1
  [d38c429a] Contour v0.6.3
  [a8cc5b0e] Crayons v4.2.0
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [8bb1440f] DelimitedFiles v1.9.1
⌃ [2b5f629d] DiffEqBase v7.23.3
⌃ [459566f4] DiffEqCallbacks v4.20.1
  [163ba53b] DiffResults v1.1.0
  [b552c78f] DiffRules v1.18.1
  [a0c0ee7d] DifferentiationInterface v0.7.22
  [b4f34e82] Distances v0.10.12
⌃ [31c24e10] Distributions v0.25.136
⌅ [ffbed154] DocStringExtensions v0.9.5
  [5b8099bc] DomainSets v0.8.3
  [7c1d4256] DynamicPolynomials v0.7.1
  [4e289a0a] EnumX v1.0.7
  [f151be2c] EnzymeCore v0.8.31
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [55351af7] ExproniconLite v0.10.16
  [c87230d0] FFMPEG v0.4.6
  [b86e33f2] FFTA v0.3.3
⌃ [7034ab61] FastBroadcast v2.0.0
  [9aa1b823] FastClosures v0.3.2
  [a4df4552] FastPower v1.5.3
  [1a297f60] FillArrays v1.19.0
  [64ca27bc] FindFirstFunctions v3.4.2
  [6a86dc24] FiniteDiff v2.33.1
⌃ [53c48c17] FixedPointNumbers v0.8.6
  [1fa38f19] Format v1.3.7
  [f6369f11] ForwardDiff v1.5.1
  [a85aefff] FunctionMaps v0.1.2
  [069b7b12] FunctionWrappers v1.1.3
  [77dc65aa] FunctionWrappersWrappers v1.13.1
  [d9f16b24] Functors v0.5.5
  [46192b85] GPUArraysCore v0.2.2
  [28b8d3ca] GR v0.73.30
  [a0844989] Gamma v1.2.2
  [86223c79] Graphs v1.15.0
  [076d061b] HashArrayMappedTries v0.2.0
⌅ [eafb193a] Highlights v0.5.3
  [34004b35] HypergeometricFunctions v0.3.31
  [3263718b] ImplicitDiscreteSolve v2.3.1
  [d25df0c9] Inflate v0.1.5
  [842dd82b] InlineStrings v2.0.1
  [18e54dd8] IntegerMathUtils v0.1.4
  [a98d9a8b] Interpolations v0.16.3
  [8197267c] IntervalSets v0.7.15
  [3587e190] InverseFunctions v0.1.18
  [41ab1584] InvertedIndices v1.3.1
⌃ [b6b21f68] Ipopt v1.17.0
  [92d709cd] IrrationalConstants v0.2.7
  [82899510] IteratorInterfaceExtensions v1.0.0
  [1019f520] JLFzf v0.1.11
  [692b3bcd] JLLWrappers v1.8.0
⌅ [682c06a0] JSON v0.21.4
  [ae98c720] Jieko v0.2.1
  [ccbc3e58] JumpProcesses v10.3.0
  [5ab0869b] KernelDensity v0.6.13
  [ba0b0d4f] Krylov v0.10.14
  [5be7bae1] LBFGSB v0.4.1
  [40e66cde] LDLFactorizations v0.10.2
  [2faa5264] LHLFactorization v2.6.0
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.18
  [21706172] LazyJLLWrappers v1.2.7
  [1d6d02ad] LeftChildRightSiblingTrees v0.3.0
⌃ [87fe0de2] LineSearch v0.1.25
  [d3d80556] LineSearches v7.8.2
  [5c8ed15e] LinearOperators v2.14.4
⌃ [7ed4a6bd] LinearSolve v5.26.1
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [1914dd2f] MacroTools v0.5.17
⌅ [2621e9c9] MadNLP v0.10.3
  [a3da1e36] MatchMaker v1.3.3
⌃ [b8f27783] MathOptInterface v1.55.0
  [bb5d69b7] MaybeInplace v0.1.9
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
⌃ [7771a370] ModelingToolkitBase v1.86.1
  [2e0e35c7] Moshi v0.3.13
⌃ [46d2c3a1] MuladdMacro v0.2.8
  [102ac46a] MultivariatePolynomials v0.6.7
  [6f286f6a] MultivariateStats v0.10.5
  [ffc61752] Mustache v1.1.0
  [d8a4904e] MutableArithmetics v1.9.5
  [a4795742] NLPModels v0.21.12
  [d41bc354] NLSolversBase v8.0.1
⌃ [76087f3c] NLopt v1.2.1
  [77ba4419] NaNMath v1.2.0
  [b8a86587] NearestNeighbors v1.1.0
⌃ [be0214bd] NonlinearSolveBase v2.59.1
  [5959db7a] NonlinearSolveFirstOrder v2.11.4
  [510215fc] Observables v0.5.7
  [6fe1bfb0] OffsetArrays v1.18.0
  [429524aa] Optim v2.3.2
  [3bd65402] Optimisers v0.4.14
  [7f7a1694] Optimization v5.9.3
  [bca83a33] OptimizationBase v5.11.2
  [43fad042] OptimizationIpopt v1.5.1
  [22f7324a] OptimizationLBFGSB v1.6.2
  [fd9f6733] OptimizationMOI v1.6.4
  [5d9c809f] OptimizationMadNLP v2.4.1
  [064b21be] OptimizationNLPModels v1.6.2
  [4e6fcdb7] OptimizationNLopt v0.3.23
  [36348300] OptimizationOptimJL v0.4.27
  [42dfb2eb] OptimizationOptimisers v0.3.29
  [500b13db] OptimizationPolyalgorithms v0.3.14
  [bac558e1] OrderedCollections v2.0.3
  [bbf590c4] OrdinaryDiffEqCore v4.23.5
  [90014a1f] PDMats v0.11.41
⌅ [69de0a69] Parsers v2.8.11
  [ccf2f8ad] PlotThemes v3.3.0
⌅ [995b91a9] PlotUtils v1.5.1
  [91a5bcdd] Plots v1.41.11
  [e409e4f3] PoissonRandom v0.4.16
  [2dfb63ee] PooledArrays v1.4.3
  [85a6dd25] PositiveFactorizations v0.2.4
⌃ [d236fae5] PreallocationTools v1.7.3
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [27ebfcd6] Primes v0.5.7
  [33c8b6b6] ProgressLogging v0.1.6
  [92933f4c] ProgressMeter v1.13.0
  [43287f4e] PtrArrays v1.4.0
  [0c0d3e7f] PureKLU v1.8.0
  [1fd47b50] QuadGK v2.11.3
⌅ [be4d8f0f] Quadmath v0.5.13
  [c84ed2f1] Ratios v0.4.5
⌃ [a3311ec8] ReactantCore v0.1.28
  [988b38a3] ReadOnlyArrays v0.2.0
  [795d4caa] ReadOnlyDicts v1.0.1
  [3cdcf5f2] RecipesBase v1.4.0
  [01d81517] RecipesPipeline v0.6.12
⌃ [731186ca] RecursiveArrayTools v4.8.0
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
  [9fe22ead] RespecializeParams v1.3.1
  [79098fc4] Rmath v0.9.0
  [f2b01f46] Roots v3.0.18
⌃ [7e49a35a] RuntimeGeneratedFunctions v0.5.28
⌃ [9dfe8606] SCCNonlinearSolve v1.17.2
⌃ [0bca4576] SciMLBase v3.63.7
⌃ [b3e5b1b7] SciMLBenchmarkTools v1.1.0
⌃ [31c91b34] SciMLBenchmarks v0.2.3
  [19f34311] SciMLJacobianOperators v0.1.21
⌃ [a6db7da4] SciMLLogging v2.1.1
⌃ [c0aeaf25] SciMLOperators v1.31.1
  [431bcebd] SciMLPublic v1.3.1
  [53ae85a6] SciMLStructures v1.10.7
  [7e506255] ScopedValues v1.6.2
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [992d4aef] Showoff v1.1.1
⌃ [727e6d20] SimpleNonlinearSolve v2.15.2
  [699a6c99] SimpleTraits v0.9.6
  [ed01d8cd] Sobol v1.5.0
  [ff4d7338] SolverCore v0.3.11
  [a2af1166] SortingAlgorithms v1.2.3
  [a57abbd0] SparseColumnPivotedQR v2.2.1
  [9f842d2f] SparseConnectivityTracer v1.2.5
  [0a514795] SparseMatrixColorings v0.4.30
  [276daf66] SpecialFunctions v2.9.2
  [d9f839d0] SpecializedDeepcopy v0.3.1
  [0c0c59c1] StarAlgebras v0.4.7
⌃ [90137ffa] StaticArrays v1.9.26
  [1e83bf80] StaticArraysCore v1.4.5
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
  [2913bbd2] StatsBase v0.34.14
  [4c63d2b9] StatsFuns v2.3.1
  [f3b207a7] StatsPlots v0.15.8
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
  [09ab397b] StructArrays v0.7.5
⌃ [2efcf032] SymbolicIndexingInterface v0.3.59
  [19f23fe9] SymbolicLimits v1.3.6
⌃ [d1185830] SymbolicUtils v4.58.4
⌃ [0c5d862f] Symbolics v7.55.2
  [ab02a1b2] TableOperations v1.3.0
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [62fd8b95] TensorCore v0.1.1
  [8ea1fca8] TermInterface v2.0.1
  [5d786b92] TerminalLoggers v0.1.8
  [a759f4b9] TimerOutputs v1.2.3
  [3bb67fe8] TranscodingStreams v0.11.3
  [781d530d] TruncatedStacktraces v1.4.0
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
  [41fe7b60] Unzip v0.2.0
  [d30d5f5c] WeakCacheSets v0.1.1
  [44d3d7a6] Weave v0.10.12
  [cc8bc4a8] Widgets v0.6.8
  [efce3f68] WoodburyMatrices v1.1.0
  [ddb6d928] YAML v0.4.18
  [ae81ac8f] ASL_jll v0.1.5+0
⌅ [68821587] Arpack_jll v3.5.2+0
  [6e34b625] Bzip2_jll v1.0.11
  [bb5f6f25] CUTEst_jll v2.7.2+0
  [83423d85] Cairo_jll v1.18.8+1
  [ee1fde0b] Dbus_jll v1.16.2+0
  [2702e6a9] EpollShim_jll v0.0.20230411+1
  [2e619515] Expat_jll v2.11.0+0
  [b22a6f82] FFMPEG_jll v9.1.0+0
⌃ [a3f928ae] Fontconfig_jll v2.18.4+0
  [d7e528f0] FreeType2_jll v2.15.0+0
  [559328eb] FriBidi_jll v1.0.19+0
  [0656b61e] GLFW_jll v3.5.1+0
  [d2c73de3] GR_jll v0.73.30+0
⌅ [b0724c58] GettextRuntime_jll v0.22.4+0
  [61579ee1] Ghostscript_jll v10.8.0+0
  [7746bdde] Glib_jll v2.90.3+0
  [3b182d85] Graphite2_jll v1.3.16+0
  [2e76f6c2] HarfBuzz_jll v100.15002.0+0
  [e33a78d0] Hwloc_jll v2.16.0+0
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
⌅ [9cc047cb] Ipopt_jll v300.1400.2000+1
  [aacddb02] JpegTurbo_jll v3.2.2
  [c1c5ebd0] LAME_jll v4.1.0
  [88015f11] LERC_jll v4.3.1
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
  [81d17ec3] L_BFGS_B_jll v3.0.1+0
⌅ [e9f186c6] Libffi_jll v3.4.7+0
  [7e76a0d4] Libglvnd_jll v1.7.2+0
  [94ce4f54] Libiconv_jll v1.18.2
  [4b2f31a3] Libmount_jll v2.42.4+0
  [89763e89] Libtiff_jll v4.7.3+0
  [38a345b3] Libuuid_jll v2.42.4+0
  [d00139f3] METIS_jll v5.1.4+1
  [856f044c] MKL_jll v2025.2.0+0
  [d7ed1dd3] MUMPS_seq_jll v500.900.200+1
  [079eb43e] NLopt_jll v2.11.0+0
  [e7412a2a] Ogg_jll v1.3.6+0
  [656ef2d0] OpenBLAS32_jll v0.3.34+2
  [efe28fd5] OpenSpecFun_jll v0.5.6+0
  [91d4177d] Opus_jll v1.6.1+0
  [36c8627f] Pango_jll v1.58.3+0
  [30392449] Pixman_jll v0.46.4+0
  [c0090381] Qt6Base_jll v6.10.2+2
  [629bc702] Qt6Declarative_jll v6.10.2+2
  [ce943373] Qt6ShaderTools_jll v6.10.2+1
  [6de9746b] Qt6Svg_jll v6.10.2+0
  [e99dba38] Qt6Wayland_jll v6.10.2+1
  [f50d1b31] Rmath_jll v0.5.2+0
  [54dcf436] SIFDecode_jll v3.1.2+0
  [319450e9] SPRAL_jll v2025.9.18+1
  [a44049a8] Vulkan_Loader_jll v1.3.243+0
  [a2964d1f] Wayland_jll v1.24.0+0
  [02c8fc9c] XML2_jll v2.15.7
  [ffd25f8a] XZ_jll v5.8.5+0
  [f67eecfb] Xorg_libICE_jll v1.1.2+0
  [c834827a] Xorg_libSM_jll v1.2.6+0
  [4f6342f7] Xorg_libX11_jll v1.8.14+1
  [0c0b7dd1] Xorg_libXau_jll v1.0.13+0
  [935fb764] Xorg_libXcursor_jll v1.2.4+1
  [a3789734] Xorg_libXdmcp_jll v1.1.6+0
  [1082639a] Xorg_libXext_jll v1.3.8+0
  [d091e8ba] Xorg_libXfixes_jll v6.0.2+0
  [a51aa0fd] Xorg_libXi_jll v1.8.5+0
  [d1454406] Xorg_libXinerama_jll v1.1.7+0
  [ec84b674] Xorg_libXrandr_jll v1.5.6+0
  [ea2f1a96] Xorg_libXrender_jll v0.9.13+0
  [a65dc6b1] Xorg_libpciaccess_jll v0.19.1+0
  [c7cfdc94] Xorg_libxcb_jll v1.17.1+0
  [cc61e674] Xorg_libxkbfile_jll v1.2.0+0
  [e920d4aa] Xorg_xcb_util_cursor_jll v0.1.6+0
  [12413925] Xorg_xcb_util_image_jll v0.4.1+0
  [2def613f] Xorg_xcb_util_jll v0.4.1+0
  [975044d2] Xorg_xcb_util_keysyms_jll v0.4.1+0
  [0d47668e] Xorg_xcb_util_renderutil_jll v0.3.10+0
  [c22f9ab0] Xorg_xcb_util_wm_jll v0.4.2+0
  [35661453] Xorg_xkbcomp_jll v1.5.0+0
  [33bec58e] Xorg_xkeyboard_config_jll v2.48.0+0
  [c5fb5394] Xorg_xtrans_jll v1.6.0+0
  [3161d3a3] Zstd_jll v1.6.0+1
  [35ca27e7] eudev_jll v3.2.14+0
⌅ [214eeab7] fzf_jll v0.61.1+0
  [a4ae2306] libaom_jll v3.15.3+0
  [0ac62f75] libass_jll v0.17.5+0
  [1183f4f0] libdecor_jll v0.2.2+0
  [8e53e030] libdrm_jll v2.4.134+0
  [2db6ffa8] libevdev_jll v1.13.4+0
  [f638f0a6] libfdk_aac_jll v3.0.0+0
  [36db933b] libinput_jll v1.30.4+0
  [b53b4c65] libpng_jll v1.6.59+1
  [9a156e7d] libva_jll v2.24.1+0
  [f27f6e37] libvorbis_jll v1.3.8+0
  [3205ef68] mpg123_jll v1.34.0
  [009596ad] mtdev_jll v1.1.7+0
  [1317d2d5] oneTBB_jll v2023.1.0+0
  [1270edf5] x264_jll v10165.0.0+0
  [dfaa095f] x265_jll v4.2.0+0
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

