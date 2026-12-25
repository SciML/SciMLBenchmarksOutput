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
Benchmark worker 2 ready (startup 19.7s)

Warming up solvers (JIT), results are not benchmarked:
  Ipopt              ROSENBR                  OK Success first 4.640s compi
le 4.599s clean 0.012s (total 7.019s)
  MadNLP             ROSENBR                  OK Success first 8.483s compi
le 8.476s clean 0.005s (total 9.012s)
  NLopt LD_LBFGS     ROSENBR                  OK Success first 0.300s compi
le 0.297s clean 0.000s (total 0.502s)
  BFGS               ROSENBR                  OK Success first 1.353s compi
le 1.353s clean 0.000s (total 1.502s)
  LBFGS              ROSENBR                  OK Success first 1.053s compi
le 1.052s clean 0.000s (total 1.503s)
  NelderMead         ROSENBR                  OK Success first 0.707s compi
le 0.706s clean 0.000s (total 1.003s)
  Adam               ROSENBR                  OK Default first 1.113s compi
le 1.111s clean 0.002s (total 1.503s)
  PolyOpt            ROSENBR                  OK Success first 5.770s compi
le 5.767s clean 0.002s (total 6.010s)
  LBFGSB             ROSENBR                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success first 0.659s compile 0.658s clean 0.000s (total 1.003s)
  NLopt AUGLAG (LD_LBFGS) HS35                          From worker 2:	CUTE
st solve skipped for HS35 with NLopt AUGLAG (LD_LBFGS): constraint bounds a
re not of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passe
s to NLopt
 SKIPPED SKIPPED first 0.000s compile 0.000s clean 0.000s (total 0.502s)
  NLopt LD_SLSQP     HS35                          From worker 2:	CUTEst so
lve skipped for HS35 with NLopt LD_SLSQP: constraint bounds are not of the 
cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED first 0.000s compile 0.000s clean 0.000s (total 0.502s)
  NLopt LN_BOBYQA    ROSENBR                  OK Success first 0.000s compi
le 0.000s clean 0.000s (total 0.501s)
  ConjugateGradient  ROSENBR                  OK Success first 0.711s compi
le 0.711s clean 0.000s (total 1.002s)
  Newton             ROSENBR                  OK Success first 1.326s compi
le 1.326s clean 0.000s (total 1.503s)
  NewtonTrustRegion  ROSENBR                  OK Success first 0.880s compi
le 0.880s clean 0.000s (total 1.002s)
  ParticleSwarm      ROSENBR                  OK MaxIters first 0.735s comp
ile 0.733s clean 0.003s (total 1.001s)
  SimulatedAnnealing ROSENBR                  OK MaxIters first 0.292s comp
ile 0.292s clean 0.000s (total 0.502s)
  AdamW              ROSENBR                  OK Default first 0.642s compi
le 0.639s clean 0.002s (total 1.001s)
  RMSProp            ROSENBR                  OK Default first 0.588s compi
le 0.586s clean 0.002s (total 1.003s)

Running unconstrained benchmarks
Problems: 30
Solvers: Ipopt, MadNLP, NLopt LD_LBFGS, BFGS, LBFGS, NelderMead, Adam, Poly
Opt, LBFGSB, NLopt AUGLAG (LD_LBFGS), NLopt LD_SLSQP, NLopt LN_BOBYQA, Conj
ugateGradient, Newton, NewtonTrustRegion, ParticleSwarm, SimulatedAnnealing
, AdamW, RMSProp
Per-solve time cap: 20.0 s
  Ipopt              AKIVA                    OK Success 0.006s (first 0.00
8s, compile 0.000s, decode 0.164s)
  MadNLP             AKIVA                    OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.164s)
  NLopt LD_LBFGS     AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.164s)
  BFGS               AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.164s)
  LBFGS              AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.165s)
  NelderMead         AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.164s)
  Adam               AKIVA                    OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.162s)
  PolyOpt            AKIVA                    OK Success 0.004s (first 0.00
4s, compile 0.000s, decode 0.163s)
  LBFGSB             AKIVA                         From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.164s)
  NLopt AUGLAG (LD_LBFGS) AKIVA                    OK Success 0.000s (first
 0.085s, compile 0.085s, decode 0.164s)
  NLopt LD_SLSQP     AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.164s)
  NLopt LN_BOBYQA    AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.163s)
  ConjugateGradient  AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.166s)
  Newton             AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.181s)
  NewtonTrustRegion  AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.166s)
  ParticleSwarm      AKIVA                    OK MaxIters 0.003s (first 0.0
03s, compile 0.000s, decode 0.164s)
  SimulatedAnnealing AKIVA                    OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.181s)
  AdamW              AKIVA                    OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.169s)
  RMSProp            AKIVA                    OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.164s)
  Ipopt              CERI651ELS               OK Success 0.051s (first 0.05
4s, compile 0.000s, decode 0.134s)
  MadNLP             CERI651ELS               OK Infeasible 0.013s (first 0
.013s, compile 0.000s, decode 0.136s)
  NLopt LD_LBFGS     CERI651ELS               OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.134s)
  BFGS               CERI651ELS               OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.133s)
  LBFGS              CERI651ELS               OK Success 0.007s (first 0.00
8s, compile 0.000s, decode 0.140s)
  NelderMead         CERI651ELS               OK Failure 0.000s (first 0.00
0s, compile 0.000s, decode 0.143s)
  Adam               CERI651ELS               OK Default 0.038s (first 0.00
7s, compile 0.000s, decode 0.134s)
  PolyOpt            CERI651ELS               OK Success 0.012s (first 0.01
9s, compile 0.007s, decode 0.134s)
  LBFGSB             CERI651ELS                    From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.001s, compile 0.000s, decode 0.136s)
  NLopt AUGLAG (LD_LBFGS) CERI651ELS               OK MaxIters 0.007s (firs
t 0.007s, compile 0.000s, decode 0.134s)
  NLopt LD_SLSQP     CERI651ELS               OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.134s)
  NLopt LN_BOBYQA    CERI651ELS               OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.134s)
  ConjugateGradient  CERI651ELS               OK MaxIters 0.017s (first 0.0
17s, compile 0.000s, decode 0.133s)
  Newton             CERI651ELS               OK Success 0.010s (first 0.01
0s, compile 0.000s, decode 0.133s)
  NewtonTrustRegion  CERI651ELS               OK MaxIters 0.026s (first 0.0
26s, compile 0.000s, decode 0.134s)
  ParticleSwarm      CERI651ELS               OK MaxIters 0.013s (first 0.0
14s, compile 0.000s, decode 0.133s)
  SimulatedAnnealing CERI651ELS               OK MaxIters 0.004s (first 0.0
04s, compile 0.000s, decode 0.134s)
  AdamW              CERI651ELS               OK Default 0.007s (first 0.00
7s, compile 0.000s, decode 0.134s)
  RMSProp            CERI651ELS               OK Default 0.007s (first 0.00
7s, compile 0.000s, decode 0.135s)
  Ipopt              DEVGLA1                  OK Success 0.015s (first 0.01
6s, compile 0.000s, decode 0.108s)
  MadNLP             DEVGLA1                  OK Success 0.016s (first 0.01
6s, compile 0.000s, decode 0.108s)
  NLopt LD_LBFGS     DEVGLA1                       From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.011s, compile 0.011s, decode 0.109s)
  BFGS               DEVGLA1                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.114s)
  LBFGS              DEVGLA1                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.108s)
  NelderMead         DEVGLA1                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.121s)
  Adam               DEVGLA1                  OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.108s)
  PolyOpt            DEVGLA1                  OK Success 0.006s (first 0.00
4s, compile 0.000s, decode 0.109s)
  LBFGSB             DEVGLA1                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.108s)
  NLopt AUGLAG (LD_LBFGS) DEVGLA1                       From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.109s)
  NLopt LD_SLSQP     DEVGLA1                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.108s)
  NLopt LN_BOBYQA    DEVGLA1                  OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.108s)
  ConjugateGradient  DEVGLA1                  OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.121s)
  Newton             DEVGLA1                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.115s)
  NewtonTrustRegion  DEVGLA1                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.108s)
  ParticleSwarm      DEVGLA1                  OK MaxIters 0.004s (first 0.0
04s, compile 0.000s, decode 0.108s)
  SimulatedAnnealing DEVGLA1                  OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.108s)
  AdamW              DEVGLA1                  OK Default 0.004s (first 0.00
4s, compile 0.000s, decode 0.119s)
  RMSProp            DEVGLA1                  OK Default 0.003s (first 0.00
4s, compile 0.000s, decode 0.108s)
  Ipopt              GAUSSIAN                 OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.104s)
  MadNLP             GAUSSIAN                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.106s)
  NLopt LD_LBFGS     GAUSSIAN                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.103s)
  BFGS               GAUSSIAN                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.105s)
  LBFGS              GAUSSIAN                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.105s)
  NelderMead         GAUSSIAN                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.104s)
  Adam               GAUSSIAN                 OK Default 0.002s (first 0.00
2s, compile 0.000s, decode 0.104s)
  PolyOpt            GAUSSIAN                 OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.104s)
  LBFGSB             GAUSSIAN                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.110s)
  NLopt AUGLAG (LD_LBFGS) GAUSSIAN                 OK Success 0.000s (first
 0.000s, compile 0.000s, decode 0.106s)
  NLopt LD_SLSQP     GAUSSIAN                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.105s)
  NLopt LN_BOBYQA    GAUSSIAN                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.105s)
  ConjugateGradient  GAUSSIAN                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.122s)
  Newton             GAUSSIAN                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.111s)
  NewtonTrustRegion  GAUSSIAN                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.105s)
  ParticleSwarm      GAUSSIAN                 OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.105s)
  SimulatedAnnealing GAUSSIAN                 OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.105s)
  AdamW              GAUSSIAN                 OK Default 0.002s (first 0.00
3s, compile 0.000s, decode 0.104s)
  RMSProp            GAUSSIAN                 OK Default 0.002s (first 0.00
2s, compile 0.000s, decode 0.105s)
  Ipopt              HILBERTB                 OK Success 0.002s (first 0.00
3s, compile 0.000s, decode 0.093s)
  MadNLP             HILBERTB                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.094s)
  NLopt LD_LBFGS     HILBERTB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.095s)
  BFGS               HILBERTB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.095s)
  LBFGS              HILBERTB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.101s)
  NelderMead         HILBERTB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.095s)
  Adam               HILBERTB                 OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.095s)
  PolyOpt            HILBERTB                 OK Success 0.027s (first 0.00
3s, compile 0.000s, decode 0.094s)
  LBFGSB             HILBERTB                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.095s)
  NLopt AUGLAG (LD_LBFGS) HILBERTB                 OK Success 0.000s (first
 0.000s, compile 0.000s, decode 0.095s)
  NLopt LD_SLSQP     HILBERTB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.094s)
  NLopt LN_BOBYQA    HILBERTB                 OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.095s)
  ConjugateGradient  HILBERTB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.094s)
  Newton             HILBERTB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.097s)
  NewtonTrustRegion  HILBERTB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.106s)
  ParticleSwarm      HILBERTB                 OK MaxIters 0.005s (first 0.0
05s, compile 0.000s, decode 0.094s)
  SimulatedAnnealing HILBERTB                 OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.095s)
  AdamW              HILBERTB                 OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.096s)
  RMSProp            HILBERTB                 OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.103s)
  Ipopt              LOGHAIRY                 OK Success 0.029s (first 0.03
1s, compile 0.000s, decode 0.119s)
  MadNLP             LOGHAIRY                 OK Success 0.035s (first 0.03
6s, compile 0.000s, decode 0.113s)
  NLopt LD_LBFGS     LOGHAIRY                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.113s)
  BFGS               LOGHAIRY                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.115s)
  LBFGS              LOGHAIRY                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.114s)
  NelderMead         LOGHAIRY                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.114s)
  Adam               LOGHAIRY                 OK Default 0.002s (first 0.00
2s, compile 0.000s, decode 0.114s)
  PolyOpt            LOGHAIRY                 OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.114s)
  LBFGSB             LOGHAIRY                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.114s)
  NLopt AUGLAG (LD_LBFGS) LOGHAIRY                 OK Success 0.000s (first
 0.000s, compile 0.000s, decode 0.114s)
  NLopt LD_SLSQP     LOGHAIRY                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.113s)
  NLopt LN_BOBYQA    LOGHAIRY                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.114s)
  ConjugateGradient  LOGHAIRY                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.114s)
  Newton             LOGHAIRY                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.115s)
  NewtonTrustRegion  LOGHAIRY                 OK MaxIters 0.003s (first 0.0
03s, compile 0.000s, decode 0.113s)
  ParticleSwarm      LOGHAIRY                 OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.114s)
  SimulatedAnnealing LOGHAIRY                 OK MaxIters 0.000s (first 0.0
00s, compile 0.000s, decode 0.114s)
  AdamW              LOGHAIRY                 OK Default 0.002s (first 0.00
2s, compile 0.000s, decode 0.113s)
  RMSProp            LOGHAIRY                 OK Default 0.002s (first 0.00
2s, compile 0.000s, decode 0.116s)
  Ipopt              NELSONLS                 OK Success 0.167s (first 0.17
8s, compile 0.000s, decode 0.105s)
  MadNLP             NELSONLS                 OK Infeasible 0.277s (first 0
.320s, compile 0.000s, decode 0.119s)
  NLopt LD_LBFGS     NELSONLS                      From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.105s)
  BFGS               NELSONLS                 OK Success 0.002s (first 0.00
3s, compile 0.000s, decode 0.105s)
  LBFGS              NELSONLS                 OK MaxIters 0.012s (first 0.0
14s, compile 0.000s, decode 0.106s)
  NelderMead         NELSONLS                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.109s)
  Adam               NELSONLS                 OK Default 0.005s (first 0.00
5s, compile 0.000s, decode 0.106s)
  PolyOpt            NELSONLS                 OK Success 0.007s (first 0.00
7s, compile 0.000s, decode 0.106s)
  LBFGSB             NELSONLS                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.108s)
  NLopt AUGLAG (LD_LBFGS) NELSONLS                      From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.103s)
  NLopt LD_SLSQP     NELSONLS                 OK Success 0.001s (first 0.00
2s, compile 0.000s, decode 0.103s)
  NLopt LN_BOBYQA    NELSONLS                 OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.108s)
  ConjugateGradient  NELSONLS                 OK Failure 0.001s (first 0.00
7s, compile 0.006s, decode 0.104s)
  Newton             NELSONLS                 OK MaxIters 0.021s (first 0.0
21s, compile 0.000s, decode 0.104s)
  NewtonTrustRegion  NELSONLS                 OK Success 0.006s (first 0.00
6s, compile 0.000s, decode 0.104s)
  ParticleSwarm      NELSONLS                 OK MaxIters 0.006s (first 0.0
08s, compile 0.000s, decode 0.110s)
  SimulatedAnnealing NELSONLS                 OK MaxIters 0.003s (first 0.0
04s, compile 0.000s, decode 0.104s)
  AdamW              NELSONLS                 OK Default 0.005s (first 0.00
5s, compile 0.000s, decode 0.105s)
  RMSProp            NELSONLS                 OK Default 0.005s (first 0.00
5s, compile 0.000s, decode 0.109s)
  Ipopt              POWERSUM                 OK Success 0.002s (first 0.00
3s, compile 0.000s, decode 0.104s)
  MadNLP             POWERSUM                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.101s)
  NLopt LD_LBFGS     POWERSUM                      From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.101s)
  BFGS               POWERSUM                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.101s)
  LBFGS              POWERSUM                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.104s)
  NelderMead         POWERSUM                 OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.102s)
  Adam               POWERSUM                 OK Default 0.003s (first 0.00
2s, compile 0.000s, decode 0.115s)
  PolyOpt            POWERSUM                 OK Success 0.003s (first 0.00
4s, compile 0.000s, decode 0.107s)
  LBFGSB             POWERSUM                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.108s)
  NLopt AUGLAG (LD_LBFGS) POWERSUM                      From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.101s)
  NLopt LD_SLSQP     POWERSUM                 OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.100s)
  NLopt LN_BOBYQA    POWERSUM                 OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.099s)
  ConjugateGradient  POWERSUM                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.100s)
  Newton             POWERSUM                 OK Success 0.004s (first 0.00
3s, compile 0.000s, decode 0.101s)
  NewtonTrustRegion  POWERSUM                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.101s)
  ParticleSwarm      POWERSUM                 OK MaxIters 0.003s (first 0.0
03s, compile 0.000s, decode 0.102s)
  SimulatedAnnealing POWERSUM                 OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.101s)
  AdamW              POWERSUM                 OK Default 0.002s (first 0.00
2s, compile 0.000s, decode 0.103s)
  RMSProp            POWERSUM                 OK Default 0.011s (first 0.00
2s, compile 0.000s, decode 0.102s)
  Ipopt              STRATEC                  OK MaxIters 8.699s (first 8.6
18s, compile 0.000s, decode 0.599s)
  MadNLP             STRATEC                  OK Infeasible 0.148s (first 0
.144s, compile 0.000s, decode 0.603s)
  NLopt LD_LBFGS     STRATEC                       From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.033s (first 0.033s, compile 0.000s, decode 0.609s)
  BFGS               STRATEC                  OK Failure 20.067s (first 20.
067s, compile 0.000s, decode 0.599s)
  LBFGS              STRATEC                  OK Failure 20.103s (first 20.
103s, compile 0.000s, decode 0.645s)
  NelderMead         STRATEC                  OK MaxIters 0.181s (first 0.1
70s, compile 0.000s, decode 0.735s)
  Adam               STRATEC                  OK Default 3.989s (first 3.48
4s, compile 0.000s, decode 1.015s)
  PolyOpt            STRATEC                  OK Success 3.072s (first 3.10
2s, compile 0.000s, decode 0.680s)
  LBFGSB             STRATEC                       From worker 2:	 [rerun s
kipped: first run ended with Failure] [rerun skipped: first run ended with 
Failure]┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 4.730s (first 4.521s, compile 0.000s, decode 0.897s)
  NLopt AUGLAG (LD_LBFGS) STRATEC                       From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.050s (first 0.060s, compile 0.000s, decode 0.862s)
  NLopt LD_SLSQP     STRATEC                  OK Success 1.793s (first 1.72
7s, compile 0.000s, decode 1.062s)
  NLopt LN_BOBYQA    STRATEC                  OK Success 0.166s (first 0.19
2s, compile 0.000s, decode 0.955s)
  ConjugateGradient  STRATEC                  OK MaxIters 3.281s (first 3.3
80s, compile 0.000s, decode 0.693s)
  Newton             STRATEC                  OK Success 1.458s (first 1.45
6s, compile 0.000s, decode 0.606s)
  NewtonTrustRegion  STRATEC                  OK Success 1.919s (first 1.92
0s, compile 0.000s, decode 0.607s)
  ParticleSwarm      STRATEC                  OK MaxIters 1.263s (first 1.2
71s, compile 0.000s, decode 0.609s)
  SimulatedAnnealing STRATEC                  OK MaxIters 0.206s (first 0.2
06s, compile 0.000s, decode 0.633s)
  AdamW              STRATEC                  OK Default 2.543s (first 2.53
4s, compile 0.000s, decode 0.609s)
  RMSProp            STRATEC                  OK Default 2.513s (first 2.52
5s, compile 0.000s, decode 0.607s)
  Ipopt              ZANGWIL2                 OK Success 0.001s (first 0.00
2s, compile 0.000s, decode 0.096s)
  MadNLP             ZANGWIL2                 OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.095s)
  NLopt LD_LBFGS     ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.107s)
  BFGS               ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.095s)
  LBFGS              ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.097s)
  NelderMead         ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.106s)
  Adam               ZANGWIL2                 OK Default 0.002s (first 0.00
2s, compile 0.000s, decode 0.105s)
  PolyOpt            ZANGWIL2                 OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.096s)
  LBFGSB             ZANGWIL2                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.095s)
  NLopt AUGLAG (LD_LBFGS) ZANGWIL2                 OK Success 0.000s (first
 0.000s, compile 0.000s, decode 0.095s)
  NLopt LD_SLSQP     ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.095s)
  NLopt LN_BOBYQA    ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.096s)
  ConjugateGradient  ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.093s)
  Newton             ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.097s)
  NewtonTrustRegion  ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.095s)
  ParticleSwarm      ZANGWIL2                 OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.095s)
  SimulatedAnnealing ZANGWIL2                 OK MaxIters 0.000s (first 0.0
00s, compile 0.000s, decode 0.094s)
  AdamW              ZANGWIL2                 OK Default 0.002s (first 0.00
2s, compile 0.000s, decode 0.096s)
  RMSProp            ZANGWIL2                 OK Default 0.014s (first 0.00
2s, compile 0.000s, decode 0.095s)
  Ipopt              BA-L1LS                  OK Success 0.009s (first 0.00
9s, compile 0.000s, decode 0.388s)
  MadNLP             BA-L1LS                  OK Success 0.005s (first 0.00
6s, compile 0.000s, decode 0.385s)
  NLopt LD_LBFGS     BA-L1LS                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.431s)
  BFGS               BA-L1LS                  OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.390s)
  LBFGS              BA-L1LS                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.390s)
  NelderMead         BA-L1LS                  OK MaxIters 0.004s (first 0.0
04s, compile 0.000s, decode 0.387s)
  Adam               BA-L1LS                  OK Default 0.006s (first 0.00
6s, compile 0.000s, decode 0.389s)
  PolyOpt            BA-L1LS                  OK Success 0.009s (first 0.00
8s, compile 0.000s, decode 0.387s)
  LBFGSB             BA-L1LS                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.392s)
  NLopt AUGLAG (LD_LBFGS) BA-L1LS                  OK Success 0.000s (first
 0.000s, compile 0.000s, decode 0.398s)
  NLopt LD_SLSQP     BA-L1LS                  OK Success 0.011s (first 0.01
1s, compile 0.000s, decode 0.386s)
  NLopt LN_BOBYQA    BA-L1LS                  OK MaxIters 0.084s (first 0.0
87s, compile 0.000s, decode 0.381s)
  ConjugateGradient  BA-L1LS                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.392s)
  Newton             BA-L1LS                  OK MaxIters 0.220s (first 0.2
15s, compile 0.000s, decode 0.385s)
  NewtonTrustRegion  BA-L1LS                  OK MaxIters 0.219s (first 0.2
21s, compile 0.000s, decode 0.391s)
  ParticleSwarm      BA-L1LS                  OK MaxIters 0.132s (first 0.1
33s, compile 0.000s, decode 0.385s)
  SimulatedAnnealing BA-L1LS                  OK MaxIters 0.004s (first 0.0
05s, compile 0.000s, decode 0.386s)
  AdamW              BA-L1LS                  OK Default 0.006s (first 0.00
7s, compile 0.000s, decode 0.387s)
  RMSProp            BA-L1LS                  OK Default 0.006s (first 0.00
7s, compile 0.000s, decode 0.385s)
  Ipopt              DIAMON2DLS               OK Success 0.342s (first 0.32
3s, compile 0.000s, decode 1.271s)
  MadNLP             DIAMON2DLS               OK MaxIters 5.349s (first 5.2
15s, compile 0.000s, decode 1.251s)
  NLopt LD_LBFGS     DIAMON2DLS               OK Success 0.014s (first 0.01
5s, compile 0.000s, decode 1.268s)
  BFGS               DIAMON2DLS               OK MaxIters 2.837s (first 2.9
13s, compile 0.000s, decode 1.256s)
  LBFGS              DIAMON2DLS               OK MaxIters 2.636s (first 2.6
05s, compile 0.000s, decode 1.265s)
  NelderMead         DIAMON2DLS               OK MaxIters 0.377s (first 0.4
13s, compile 0.000s, decode 1.267s)
  Adam               DIAMON2DLS               OK Default 1.416s (first 1.40
1s, compile 0.000s, decode 1.293s)
  PolyOpt            DIAMON2DLS               OK MaxIters 3.898s (first 3.8
18s, compile 0.000s, decode 1.261s)
  LBFGSB             DIAMON2DLS                    From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK MaxIters 1.810s (first 1.823s, compile 0.000s, decode 1.300s)
  NLopt AUGLAG (LD_LBFGS) DIAMON2DLS               OK Success 0.706s (first
 0.693s, compile 0.000s, decode 1.263s)
  NLopt LD_SLSQP     DIAMON2DLS               OK Success 0.257s (first 0.26
7s, compile 0.000s, decode 1.257s)
  NLopt LN_BOBYQA    DIAMON2DLS               OK Success 0.047s (first 0.03
9s, compile 0.000s, decode 1.258s)
  ConjugateGradient  DIAMON2DLS               OK MaxIters 2.651s (first 2.6
92s, compile 0.000s, decode 1.295s)
  Newton             DIAMON2DLS               OK Failure 20.093s (first 20.
093s, compile 0.000s, decode 1.300s)
  NewtonTrustRegion  DIAMON2DLS               OK Failure 20.094s (first 20.
094s, compile 0.000s, decode 1.271s)
  ParticleSwarm      DIAMON2DLS               OK MaxIters 15.974s (first 15
.664s, compile 0.000s, decode 1.351s)
  SimulatedAnnealing DIAMON2DLS               OK MaxIters 0.475s (first 0.4
53s, compile 0.000s, decode 1.253s)
  AdamW              DIAMON2DLS               OK Default 1.561s (first 1.65
1s, compile 0.000s, decode 1.254s)
  RMSProp            DIAMON2DLS               OK Default 2.036s (first 2.31
4s, compile 0.000s, decode 1.351s)
  Ipopt              DMN15333LS               OK MaxIters 5.255s (first 5.3
47s, compile 0.000s, decode 1.399s)
  MadNLP             DMN15333LS               OK MaxIters 6.081s (first 6.1
12s, compile 0.000s, decode 1.355s)
  NLopt LD_LBFGS     DMN15333LS               OK Success 0.485s (first 0.48
6s, compile 0.000s, decode 1.328s)
  BFGS               DMN15333LS               OK MaxIters 3.840s (first 3.7
54s, compile 0.000s, decode 1.340s)
  LBFGS              DMN15333LS               OK MaxIters 3.177s (first 3.1
90s, compile 0.000s, decode 1.328s)
  NelderMead         DMN15333LS               OK MaxIters 3.801s (first 3.7
38s, compile 0.000s, decode 1.386s)
  Adam               DMN15333LS               OK Default 1.898s (first 1.89
2s, compile 0.000s, decode 1.325s)
  PolyOpt            DMN15333LS               OK MaxIters 4.702s (first 4.7
44s, compile 0.000s, decode 1.318s)
  LBFGSB             DMN15333LS                    From worker 2:	 [rerun s
kipped: first run ended with Failure] [rerun skipped: first run ended with 
Failure]┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK MaxIters 2.415s (first 2.408s, compile 0.000s, decode 1.348s)
  NLopt AUGLAG (LD_LBFGS) DMN15333LS                    From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 1.517s (first 1.504s, compile 0.000s, decode 1.329s)
  NLopt LD_SLSQP     DMN15333LS               OK Success 1.160s (first 1.16
4s, compile 0.000s, decode 1.339s)
  NLopt LN_BOBYQA    DMN15333LS               OK Success 0.068s (first 0.07
9s, compile 0.000s, decode 1.455s)
  ConjugateGradient  DMN15333LS               OK MaxIters 3.454s (first 3.4
12s, compile 0.000s, decode 1.327s)
  Newton             DMN15333LS               OK Failure 20.268s (first 20.
268s, compile 0.000s, decode 1.329s)
  NewtonTrustRegion  DMN15333LS               OK Failure 20.227s (first 20.
227s, compile 0.000s, decode 1.326s)
  ParticleSwarm      DMN15333LS               OK Failure 20.036s (first 20.
036s, compile 0.000s, decode 1.323s)
  SimulatedAnnealing DMN15333LS               OK MaxIters 0.493s (first 0.4
88s, compile 0.000s, decode 1.331s)
  AdamW              DMN15333LS               OK Default 1.970s (first 1.90
5s, compile 0.000s, decode 1.386s)
  RMSProp            DMN15333LS               OK Default 2.010s (first 2.01
8s, compile 0.000s, decode 1.324s)
  Ipopt              ERRINRSM                 OK Success 0.250s (first 0.25
8s, compile 0.000s, decode 0.107s)
  MadNLP             ERRINRSM                 OK Success 0.316s (first 0.30
6s, compile 0.000s, decode 0.101s)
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
2s, compile 0.000s, decode 0.101s)
  LBFGS              ERRINRSM                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.101s)
  NelderMead         ERRINRSM                 OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.101s)
  Adam               ERRINRSM                 OK Default 0.003s (first 0.00
4s, compile 0.000s, decode 0.099s)
  PolyOpt            ERRINRSM                 OK Success 0.005s (first 0.00
5s, compile 0.000s, decode 0.100s)
  LBFGSB             ERRINRSM                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.002s (first 0.002s, compile 0.000s, decode 0.100s)
  NLopt AUGLAG (LD_LBFGS) ERRINRSM                      From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.099s)
  NLopt LD_SLSQP     ERRINRSM                 OK Success 0.033s (first 0.03
2s, compile 0.000s, decode 0.101s)
  NLopt LN_BOBYQA    ERRINRSM                 OK MaxIters 0.068s (first 0.0
70s, compile 0.000s, decode 0.101s)
  ConjugateGradient  ERRINRSM                 OK MaxIters 0.003s (first 0.0
04s, compile 0.000s, decode 0.103s)
  Newton             ERRINRSM                 OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.109s)
  NewtonTrustRegion  ERRINRSM                 OK Success 0.023s (first 0.01
8s, compile 0.000s, decode 0.100s)
  ParticleSwarm      ERRINRSM                 OK MaxIters 0.040s (first 0.0
38s, compile 0.000s, decode 0.099s)
  SimulatedAnnealing ERRINRSM                 OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.100s)
  AdamW              ERRINRSM                 OK Default 0.004s (first 0.00
5s, compile 0.000s, decode 0.108s)
  RMSProp            ERRINRSM                 OK Default 0.003s (first 0.00
4s, compile 0.000s, decode 0.100s)
  Ipopt              LRCOVTYPE                OK MaxTime 20.055s (first 20.
055s, compile 0.000s, decode 12.248s)
  MadNLP             LRCOVTYPE                OK MaxTime 20.122s (first 20.
122s, compile 0.000s, decode 12.358s)
  NLopt LD_LBFGS     LRCOVTYPE                OK Success 7.445s (first 7.61
5s, compile 0.000s, decode 12.300s)
  BFGS               LRCOVTYPE                OK Success 7.246s (first 7.29
2s, compile 0.000s, decode 12.454s)
  LBFGS              LRCOVTYPE                OK Failure 20.063s (first 20.
063s, compile 0.000s, decode 12.227s)
  NelderMead         LRCOVTYPE                OK Failure 20.541s (first 20.
541s, compile 0.000s, decode 15.780s)
  Adam               LRCOVTYPE                OK Default 25.598s (first 25.
598s, compile 0.000s, decode 12.334s)
  PolyOpt            LRCOVTYPE                OK Success 37.924s (first 37.
924s, compile 0.000s, decode 12.331s)
  LBFGSB             LRCOVTYPE                     From worker 2:	 [rerun s
kipped: first run ended with MaxTime] [rerun skipped: first run ended with 
MaxTime] [rerun skipped: first run ended with Failure] [rerun skipped: firs
t run ended with Failure] [rerun skipped: first run ended with Default] [re
run skipped: first run ended with Success]┌ Info: Verbosity toggle: unsuppo
rted_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK MaxIters 35.462s (first 35.462s, compile 0.000s, decode 12.407s)
  NLopt AUGLAG (LD_LBFGS) LRCOVTYPE                OK Success 11.279s (firs
t 11.474s, compile 0.000s, decode 12.291s)
  NLopt LD_SLSQP     LRCOVTYPE                OK Success 5.922s (first 5.98
7s, compile 0.000s, decode 12.363s)
  NLopt LN_BOBYQA    LRCOVTYPE                OK MaxIters 12.445s (first 12
.212s, compile 0.000s, decode 12.250s)
  ConjugateGradient  LRCOVTYPE                OK Failure 20.078s (first 20.
078s, compile 0.000s, decode 12.262s)
  Newton             LRCOVTYPE                OK Success 9.351s (first 9.41
7s, compile 0.000s, decode 14.045s)
  NewtonTrustRegion  LRCOVTYPE                OK Failure 20.409s (first 20.
409s, compile 0.000s, decode 12.362s)
  ParticleSwarm      LRCOVTYPE                OK Failure 20.709s (first 20.
709s, compile 0.000s, decode 12.204s)
  SimulatedAnnealing LRCOVTYPE                OK Failure 20.010s (first 20.
010s, compile 0.000s, decode 12.215s)
  AdamW              LRCOVTYPE                OK Default 24.075s (first 24.
075s, compile 0.000s, decode 12.383s)
  RMSProp            LRCOVTYPE                OK Default 24.141s (first 24.
141s, compile 0.000s, decode 12.301s)
  Ipopt              LUKSAN14LS               OK Success 0.096s (first 0.11
4s, compile 0.000s, decode 0.106s)
  MadNLP             LUKSAN14LS               OK Success 0.244s (first 0.25
6s, compile 0.000s, decode 0.101s)
  NLopt LD_LBFGS     LUKSAN14LS               OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.100s)
  BFGS               LUKSAN14LS               OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.101s)
  LBFGS              LUKSAN14LS               OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.102s)
  NelderMead         LUKSAN14LS               OK MaxIters 0.004s (first 0.0
04s, compile 0.000s, decode 0.101s)
  Adam               LUKSAN14LS               OK Default 0.006s (first 0.01
1s, compile 0.000s, decode 0.100s)
  PolyOpt            LUKSAN14LS               OK Success 0.007s (first 0.00
7s, compile 0.000s, decode 0.102s)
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
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.099s)
  NLopt AUGLAG (LD_LBFGS) LUKSAN14LS               OK Success 0.002s (first
 0.002s, compile 0.000s, decode 0.101s)
  NLopt LD_SLSQP     LUKSAN14LS               OK Success 0.108s (first 0.10
6s, compile 0.000s, decode 0.101s)
  NLopt LN_BOBYQA    LUKSAN14LS               OK MaxIters 0.224s (first 0.2
26s, compile 0.000s, decode 0.104s)
  ConjugateGradient  LUKSAN14LS               OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.100s)
  Newton             LUKSAN14LS               OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.099s)
  NewtonTrustRegion  LUKSAN14LS               OK Success 0.016s (first 0.01
1s, compile 0.000s, decode 0.101s)
  ParticleSwarm      LUKSAN14LS               OK MaxIters 0.138s (first 0.1
47s, compile 0.000s, decode 0.101s)
  SimulatedAnnealing LUKSAN14LS               OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.101s)
  AdamW              LUKSAN14LS               OK Default 0.005s (first 0.01
1s, compile 0.000s, decode 0.108s)
  RMSProp            LUKSAN14LS               OK Default 0.006s (first 0.00
6s, compile 0.000s, decode 0.109s)
  Ipopt              LUKSAN21LS               OK MaxIters 0.670s (first 0.6
83s, compile 0.000s, decode 0.101s)
  MadNLP             LUKSAN21LS               OK Success 1.185s (first 1.19
3s, compile 0.000s, decode 0.107s)
  NLopt LD_LBFGS     LUKSAN21LS               OK Success 0.006s (first 0.00
7s, compile 0.000s, decode 0.102s)
  BFGS               LUKSAN21LS               OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.103s)
  LBFGS              LUKSAN21LS               OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.103s)
  NelderMead         LUKSAN21LS               OK MaxIters 0.004s (first 0.0
04s, compile 0.000s, decode 0.101s)
  Adam               LUKSAN21LS               OK Default 0.005s (first 0.00
5s, compile 0.000s, decode 0.101s)
  PolyOpt            LUKSAN21LS               OK Success 0.012s (first 0.00
7s, compile 0.000s, decode 0.101s)
  LBFGSB             LUKSAN21LS                    From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.007s (first 0.006s, compile 0.000s, decode 0.102s)
  NLopt AUGLAG (LD_LBFGS) LUKSAN21LS               OK Success 0.007s (first
 0.007s, compile 0.000s, decode 0.101s)
  NLopt LD_SLSQP     LUKSAN21LS               OK Success 0.119s (first 0.11
3s, compile 0.000s, decode 0.102s)
  NLopt LN_BOBYQA    LUKSAN21LS               OK MaxIters 0.281s (first 0.2
87s, compile 0.000s, decode 0.106s)
  ConjugateGradient  LUKSAN21LS               OK MaxIters 0.004s (first 0.0
04s, compile 0.000s, decode 0.101s)
  Newton             LUKSAN21LS               OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.102s)
  NewtonTrustRegion  LUKSAN21LS               OK Success 0.019s (first 0.01
5s, compile 0.000s, decode 0.104s)
  ParticleSwarm      LUKSAN21LS               OK MaxIters 0.134s (first 0.1
31s, compile 0.000s, decode 0.102s)
  SimulatedAnnealing LUKSAN21LS               OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.100s)
  AdamW              LUKSAN21LS               OK Default 0.005s (first 0.00
5s, compile 0.000s, decode 0.106s)
  RMSProp            LUKSAN21LS               OK Default 0.004s (first 0.00
4s, compile 0.000s, decode 0.101s)
  Ipopt              METHANL8LS               OK MaxIters 0.466s (first 0.4
64s, compile 0.000s, decode 0.136s)
  MadNLP             METHANL8LS               OK MaxIters 0.719s (first 0.7
37s, compile 0.000s, decode 0.142s)
  NLopt LD_LBFGS     METHANL8LS               OK MaxIters 0.010s (first 0.0
10s, compile 0.000s, decode 0.138s)
  BFGS               METHANL8LS               OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.136s)
  LBFGS              METHANL8LS               OK MaxIters 0.004s (first 0.0
05s, compile 0.000s, decode 0.136s)
  NelderMead         METHANL8LS               OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.135s)
  Adam               METHANL8LS               OK Default 0.004s (first 0.00
4s, compile 0.000s, decode 0.137s)
  PolyOpt            METHANL8LS               OK Success 0.007s (first 0.00
7s, compile 0.000s, decode 0.165s)
  LBFGSB             METHANL8LS                    From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK MaxIters 0.009s (first 0.009s, compile 0.000s, decode 0.142s)
  NLopt AUGLAG (LD_LBFGS) METHANL8LS               OK MaxIters 0.010s (firs
t 0.010s, compile 0.000s, decode 0.136s)
  NLopt LD_SLSQP     METHANL8LS               OK Success 0.010s (first 0.01
0s, compile 0.000s, decode 0.136s)
  NLopt LN_BOBYQA    METHANL8LS               OK MaxIters 0.029s (first 0.0
30s, compile 0.000s, decode 0.135s)
  ConjugateGradient  METHANL8LS               OK MaxIters 0.005s (first 0.0
06s, compile 0.000s, decode 0.140s)
  Newton             METHANL8LS               OK Success 0.005s (first 0.00
5s, compile 0.000s, decode 0.134s)
  NewtonTrustRegion  METHANL8LS               OK Success 0.017s (first 0.01
0s, compile 0.000s, decode 0.137s)
  ParticleSwarm      METHANL8LS               OK MaxIters 0.034s (first 0.0
31s, compile 0.000s, decode 0.136s)
  SimulatedAnnealing METHANL8LS               OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.136s)
  AdamW              METHANL8LS               OK Default 0.004s (first 0.00
4s, compile 0.000s, decode 0.135s)
  RMSProp            METHANL8LS               OK Default 0.004s (first 0.00
4s, compile 0.000s, decode 0.136s)
  Ipopt              TOINTGOR                 OK Success 0.071s (first 0.07
3s, compile 0.000s, decode 0.093s)
  MadNLP             TOINTGOR                 OK Success 0.109s (first 0.11
2s, compile 0.000s, decode 0.096s)
  NLopt LD_LBFGS     TOINTGOR                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.093s)
  BFGS               TOINTGOR                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.103s)
  LBFGS              TOINTGOR                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.093s)
  NelderMead         TOINTGOR                 OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.095s)
  Adam               TOINTGOR                 OK Default 0.003s (first 0.00
4s, compile 0.000s, decode 0.094s)
  PolyOpt            TOINTGOR                 OK Success 0.005s (first 0.01
2s, compile 0.000s, decode 0.101s)
  LBFGSB             TOINTGOR                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.094s)
  NLopt AUGLAG (LD_LBFGS) TOINTGOR                 OK Success 0.001s (first
 0.001s, compile 0.000s, decode 0.094s)
  NLopt LD_SLSQP     TOINTGOR                 OK Success 0.004s (first 0.00
4s, compile 0.000s, decode 0.094s)
  NLopt LN_BOBYQA    TOINTGOR                 OK MaxIters 0.074s (first 0.0
76s, compile 0.000s, decode 0.094s)
  ConjugateGradient  TOINTGOR                 OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.093s)
  Newton             TOINTGOR                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.094s)
  NewtonTrustRegion  TOINTGOR                 OK Success 0.033s (first 0.03
0s, compile 0.000s, decode 0.105s)
  ParticleSwarm      TOINTGOR                 OK MaxIters 0.055s (first 0.0
58s, compile 0.000s, decode 0.122s)
  SimulatedAnnealing TOINTGOR                 OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.098s)
  AdamW              TOINTGOR                 OK Default 0.004s (first 0.00
4s, compile 0.000s, decode 0.094s)
  RMSProp            TOINTGOR                 OK Default 0.003s (first 0.00
4s, compile 0.000s, decode 0.094s)
  Ipopt              WATSON                   OK Success 0.413s (first 0.40
2s, compile 0.000s, decode 0.150s)
  MadNLP             WATSON                   OK MaxIters 0.523s (first 0.5
30s, compile 0.000s, decode 0.158s)
  NLopt LD_LBFGS     WATSON                   OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.149s)
  BFGS               WATSON                   OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.147s)
  LBFGS              WATSON                   OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.147s)
  NelderMead         WATSON                   OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.182s)
  Adam               WATSON                   OK Default 0.003s (first 0.00
4s, compile 0.000s, decode 0.174s)
  PolyOpt            WATSON                   OK Success 0.006s (first 0.00
6s, compile 0.000s, decode 0.148s)
  LBFGSB             WATSON                        From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.146s)
  NLopt AUGLAG (LD_LBFGS) WATSON                   OK Success 0.001s (first
 0.001s, compile 0.000s, decode 0.155s)
  NLopt LD_SLSQP     WATSON                   OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.150s)
  NLopt LN_BOBYQA    WATSON                   OK MaxIters 0.007s (first 0.0
07s, compile 0.000s, decode 0.149s)
  ConjugateGradient  WATSON                   OK MaxIters 0.004s (first 0.0
04s, compile 0.000s, decode 0.148s)
  Newton             WATSON                   OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.167s)
  NewtonTrustRegion  WATSON                   OK Success 0.014s (first 0.01
4s, compile 0.000s, decode 0.309s)
  ParticleSwarm      WATSON                   OK MaxIters 0.016s (first 0.0
27s, compile 0.000s, decode 0.280s)
  SimulatedAnnealing WATSON                   OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.277s)
  AdamW              WATSON                   OK Default 0.007s (first 0.00
7s, compile 0.000s, decode 0.309s)
  RMSProp            WATSON                   OK Default 0.011s (first 0.00
7s, compile 0.000s, decode 0.260s)
  Ipopt              10FOLDTRLS               OK Failure 5.050s (first 5.38
5s, compile 0.000s, decode 0.826s)
  MadNLP             10FOLDTRLS               OK Success 0.138s (first 0.05
9s, compile 0.000s, decode 0.628s)
  NLopt LD_LBFGS     10FOLDTRLS                    From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.010s (first 0.011s, compile 0.000s, decode 0.633s)
  BFGS               10FOLDTRLS               OK Failure 0.157s (first 0.34
2s, compile 0.000s, decode 0.621s)
  LBFGS              10FOLDTRLS               OK Failure 0.135s (first 0.14
1s, compile 0.006s, decode 0.625s)
  NelderMead         10FOLDTRLS               OK MaxIters 0.718s (first 0.7
46s, compile 0.000s, decode 0.667s)
  Adam               10FOLDTRLS               OK Default 0.452s (first 0.46
1s, compile 0.000s, decode 0.632s)
  PolyOpt            10FOLDTRLS               OK MaxIters 2.932s (first 2.8
28s, compile 0.000s, decode 0.625s)
  LBFGSB             10FOLDTRLS                    From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Unstable 0.120s (first 0.126s, compile 0.000s, decode 0.633s)
  NLopt AUGLAG (LD_LBFGS) 10FOLDTRLS                    From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.008s (first 0.009s, compile 0.000s, decode 0.627s)
  NLopt LD_SLSQP     10FOLDTRLS               OK MaxIters 2.286s (first 2.1
80s, compile 0.000s, decode 0.761s)
  NLopt LN_BOBYQA    10FOLDTRLS               OK MaxIters 0.244s (first 0.2
49s, compile 0.000s, decode 0.657s)
  ConjugateGradient  10FOLDTRLS               OK Failure 0.064s (first 0.06
7s, compile 0.000s, decode 0.625s)
  Newton             10FOLDTRLS               OK Failure 0.227s (first 0.16
7s, compile 0.006s, decode 0.635s)
  NewtonTrustRegion  10FOLDTRLS               OK Failure 20.117s (first 20.
117s, compile 0.000s, decode 0.625s)
  ParticleSwarm      10FOLDTRLS               OK Failure 20.309s (first 20.
309s, compile 0.000s, decode 0.626s)
  SimulatedAnnealing 10FOLDTRLS               OK MaxIters 0.335s (first 0.3
40s, compile 0.000s, decode 0.633s)
  AdamW              10FOLDTRLS               OK Default 0.464s (first 0.49
7s, compile 0.000s, decode 0.647s)
  RMSProp            10FOLDTRLS               OK Default 0.460s (first 0.46
0s, compile 0.000s, decode 0.630s)
  Ipopt              ARGLINC                  OK Success 0.003s (first 0.00
4s, compile 0.000s, decode 0.239s)
  MadNLP             ARGLINC                  OK Success 0.002s (first 0.00
3s, compile 0.000s, decode 0.240s)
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
 OK Failure 0.002s (first 0.002s, compile 0.000s, decode 0.238s)
  BFGS               ARGLINC                  OK MaxIters 0.180s (first 0.1
83s, compile 0.000s, decode 0.240s)
  LBFGS              ARGLINC                  OK MaxIters 0.217s (first 0.2
14s, compile 0.000s, decode 0.238s)
  NelderMead         ARGLINC                  OK MaxIters 0.077s (first 0.0
71s, compile 0.000s, decode 0.238s)
  Adam               ARGLINC                  OK Default 0.142s (first 0.14
1s, compile 0.000s, decode 0.270s)
  PolyOpt            ARGLINC                  OK Success 0.135s (first 0.13
5s, compile 0.000s, decode 0.241s)
  LBFGSB             ARGLINC                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.240s)
  NLopt AUGLAG (LD_LBFGS) ARGLINC                       From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.002s (first 0.002s, compile 0.000s, decode 0.238s)
  NLopt LD_SLSQP     ARGLINC                  OK Success 0.022s (first 0.02
1s, compile 0.000s, decode 0.238s)
  NLopt LN_BOBYQA    ARGLINC                  OK MaxIters 0.718s (first 0.7
30s, compile 0.000s, decode 0.243s)
  ConjugateGradient  ARGLINC                  OK Failure 0.012s (first 0.01
2s, compile 0.000s, decode 0.238s)
  Newton             ARGLINC                  OK Failure 20.061s (first 20.
061s, compile 0.000s, decode 0.243s)
  NewtonTrustRegion  ARGLINC                  OK Failure 20.093s (first 20.
093s, compile 0.000s, decode 0.240s)
  ParticleSwarm      ARGLINC                  OK MaxIters 6.669s (first 6.6
38s, compile 0.000s, decode 0.241s)
  SimulatedAnnealing ARGLINC                  OK MaxIters 0.060s (first 0.0
61s, compile 0.000s, decode 0.272s)
  AdamW              ARGLINC                  OK Default 0.120s (first 0.14
0s, compile 0.000s, decode 0.253s)
  RMSProp            ARGLINC                  OK Default 0.118s (first 0.11
4s, compile 0.000s, decode 0.238s)
  Ipopt              BROWNAL                  OK Success 0.009s (first 0.01
1s, compile 0.000s, decode 0.223s)
  MadNLP             BROWNAL                  OK Success 0.005s (first 0.00
6s, compile 0.000s, decode 0.201s)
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
 OK Failure 0.001s (first 0.001s, compile 0.000s, decode 0.200s)
  BFGS               BROWNAL                  OK Success 0.004s (first 0.00
4s, compile 0.000s, decode 0.201s)
  LBFGS              BROWNAL                  OK Success 0.005s (first 0.00
4s, compile 0.000s, decode 0.201s)
  NelderMead         BROWNAL                  OK MaxIters 0.027s (first 0.0
26s, compile 0.000s, decode 0.201s)
  Adam               BROWNAL                  OK Default 0.061s (first 0.05
7s, compile 0.000s, decode 0.204s)
  PolyOpt            BROWNAL                  OK Success 0.068s (first 0.07
5s, compile 0.000s, decode 0.203s)
  LBFGSB             BROWNAL                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.219s)
  NLopt AUGLAG (LD_LBFGS) BROWNAL                       From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.001s (first 0.001s, compile 0.000s, decode 0.202s)
  NLopt LD_SLSQP     BROWNAL                  OK Success 0.325s (first 0.32
8s, compile 0.000s, decode 0.200s)
  NLopt LN_BOBYQA    BROWNAL                  OK MaxIters 0.726s (first 0.7
39s, compile 0.000s, decode 0.208s)
  ConjugateGradient  BROWNAL                  OK Success 0.082s (first 0.08
1s, compile 0.000s, decode 0.206s)
  Newton             BROWNAL                  OK Success 0.298s (first 0.36
0s, compile 0.000s, decode 0.205s)
  NewtonTrustRegion  BROWNAL                  OK Success 0.126s (first 0.13
6s, compile 0.000s, decode 0.200s)
  ParticleSwarm      BROWNAL                  OK MaxIters 3.552s (first 3.5
10s, compile 0.000s, decode 0.200s)
  SimulatedAnnealing BROWNAL                  OK MaxIters 0.038s (first 0.0
37s, compile 0.000s, decode 0.225s)
  AdamW              BROWNAL                  OK Default 0.057s (first 0.05
7s, compile 0.000s, decode 0.213s)
  RMSProp            BROWNAL                  OK Default 0.056s (first 0.05
6s, compile 0.000s, decode 0.202s)
  Ipopt              EXTROSNB                 OK Success 0.365s (first 0.36
4s, compile 0.000s, decode 0.108s)
  MadNLP             EXTROSNB                 OK Success 0.169s (first 0.17
0s, compile 0.000s, decode 0.108s)
  NLopt LD_LBFGS     EXTROSNB                 OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.109s)
  BFGS               EXTROSNB                 OK MaxIters 0.678s (first 0.5
81s, compile 0.000s, decode 0.107s)
  LBFGS              EXTROSNB                 OK MaxIters 0.038s (first 0.0
39s, compile 0.000s, decode 0.108s)
  NelderMead         EXTROSNB                 OK MaxIters 0.170s (first 0.2
12s, compile 0.000s, decode 0.109s)
  Adam               EXTROSNB                 OK Default 0.030s (first 0.02
5s, compile 0.000s, decode 0.111s)
  PolyOpt            EXTROSNB                 OK MaxIters 0.536s (first 0.5
38s, compile 0.000s, decode 0.106s)
  LBFGSB             EXTROSNB                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.035s (first 0.035s, compile 0.000s, decode 0.114s)
  NLopt AUGLAG (LD_LBFGS) EXTROSNB                 OK Success 0.004s (first
 0.005s, compile 0.000s, decode 0.110s)
  NLopt LD_SLSQP     EXTROSNB                 OK MaxTime 20.802s (first 20.
802s, compile 0.000s, decode 0.106s)
  NLopt LN_BOBYQA    EXTROSNB                 OK MaxIters 0.020s (first 0.0
18s, compile 0.000s, decode 0.121s)
  ConjugateGradient  EXTROSNB                 OK MaxIters 0.032s (first 0.0
36s, compile 0.000s, decode 0.108s)
  Newton             EXTROSNB                 OK MaxIters 10.591s (first 10
.407s, compile 0.000s, decode 0.116s)
  NewtonTrustRegion  EXTROSNB                 OK Failure 20.101s (first 20.
101s, compile 0.000s, decode 0.112s)
  ParticleSwarm      EXTROSNB                 OK Failure 20.013s (first 20.
013s, compile 0.000s, decode 0.115s)
  SimulatedAnnealing EXTROSNB                 OK MaxIters 0.010s (first 0.0
15s, compile 0.000s, decode 0.117s)
  AdamW              EXTROSNB                 OK Default 0.029s (first 0.03
0s, compile 0.000s, decode 0.108s)
  RMSProp            EXTROSNB                 OK Default 0.025s (first 0.02
7s, compile 0.000s, decode 0.106s)
  Ipopt              GENROSE                  OK MaxIters 2.035s (first 2.0
23s, compile 0.000s, decode 0.104s)
  MadNLP             GENROSE                  OK MaxIters 4.800s (first 4.8
59s, compile 0.000s, decode 0.107s)
  NLopt LD_LBFGS     GENROSE                  OK MaxIters 0.424s (first 0.4
27s, compile 0.000s, decode 0.106s)
  BFGS               GENROSE                  OK MaxIters 0.147s (first 0.1
52s, compile 0.000s, decode 0.106s)
  LBFGS              GENROSE                  OK MaxIters 0.026s (first 0.0
28s, compile 0.000s, decode 0.114s)
  NelderMead         GENROSE                  OK MaxIters 0.047s (first 0.0
53s, compile 0.000s, decode 0.105s)
  Adam               GENROSE                  OK Default 0.022s (first 0.02
2s, compile 0.000s, decode 0.105s)
  PolyOpt            GENROSE                  OK Success 0.130s (first 0.13
3s, compile 0.000s, decode 0.106s)
  LBFGSB             GENROSE                       From worker 2:	 [rerun s
kipped: first run ended with MaxTime] [rerun skipped: first run ended with 
Failure] [rerun skipped: first run ended with Failure]┌ Info: Verbosity tog
gle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK MaxIters 0.042s (first 0.042s, compile 0.000s, decode 0.106s)
  NLopt AUGLAG (LD_LBFGS) GENROSE                  OK MaxIters 0.422s (firs
t 0.420s, compile 0.000s, decode 0.104s)
  NLopt LD_SLSQP     GENROSE                  OK MaxIters 15.776s (first 15
.713s, compile 0.000s, decode 0.111s)
  NLopt LN_BOBYQA    GENROSE                  OK MaxIters 0.008s (first 0.0
07s, compile 0.000s, decode 0.107s)
  ConjugateGradient  GENROSE                  OK MaxIters 0.027s (first 0.0
21s, compile 0.000s, decode 0.106s)
  Newton             GENROSE                  OK Success 0.957s (first 0.96
2s, compile 0.000s, decode 0.107s)
  NewtonTrustRegion  GENROSE                  OK Failure 20.006s (first 19.
925s, compile 0.000s, decode 0.109s)
  ParticleSwarm      GENROSE                  OK MaxIters 5.665s (first 6.5
61s, compile 0.000s, decode 0.116s)
  SimulatedAnnealing GENROSE                  OK MaxIters 0.007s (first 0.0
07s, compile 0.000s, decode 0.112s)
  AdamW              GENROSE                  OK Default 0.026s (first 0.02
4s, compile 0.000s, decode 0.113s)
  RMSProp            GENROSE                  OK Default 0.039s (first 0.03
1s, compile 0.000s, decode 0.243s)
  Ipopt              LRA9A                    OK Success 0.394s (first 0.32
3s, compile 0.000s, decode 1.322s)
  MadNLP             LRA9A                    OK Success 0.546s (first 0.58
2s, compile 0.000s, decode 1.140s)
  NLopt LD_LBFGS     LRA9A                    OK Success 0.141s (first 0.14
1s, compile 0.000s, decode 1.129s)
  BFGS               LRA9A                    OK Success 0.478s (first 0.56
8s, compile 0.000s, decode 1.399s)
  LBFGS              LRA9A                    OK Success 0.215s (first 0.27
8s, compile 0.000s, decode 1.153s)
  NelderMead         LRA9A                    OK MaxIters 1.250s (first 1.0
32s, compile 0.000s, decode 1.188s)
  Adam               LRA9A                    OK Default 1.518s (first 1.88
6s, compile 0.000s, decode 1.292s)
  PolyOpt            LRA9A                    OK Success 1.964s (first 1.98
9s, compile 0.000s, decode 0.751s)
  LBFGSB             LRA9A                         From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.102s (first 0.107s, compile 0.000s, decode 0.740s)
  NLopt AUGLAG (LD_LBFGS) LRA9A                    OK Success 0.096s (first
 0.094s, compile 0.000s, decode 0.757s)
  NLopt LD_SLSQP     LRA9A                    OK Success 0.326s (first 0.32
7s, compile 0.000s, decode 0.804s)
  NLopt LN_BOBYQA    LRA9A                    OK MaxIters 0.977s (first 0.9
81s, compile 0.000s, decode 0.768s)
  ConjugateGradient  LRA9A                    OK Success 0.285s (first 0.29
1s, compile 0.000s, decode 0.827s)
  Newton             LRA9A                    OK Success 1.126s (first 1.08
2s, compile 0.000s, decode 0.743s)
  NewtonTrustRegion  LRA9A                    OK Success 0.174s (first 0.18
4s, compile 0.000s, decode 0.748s)
  ParticleSwarm      LRA9A                    OK Failure 20.137s (first 20.
137s, compile 0.000s, decode 0.746s)
  SimulatedAnnealing LRA9A                    OK MaxIters 1.311s (first 1.2
57s, compile 0.000s, decode 0.750s)
  AdamW              LRA9A                    OK Default 1.354s (first 1.40
1s, compile 0.000s, decode 0.797s)
  RMSProp            LRA9A                    OK Default 1.327s (first 1.31
1s, compile 0.000s, decode 0.786s)
  Ipopt              LRW8A                    OK MaxIters 9.073s (first 9.1
35s, compile 0.000s, decode 1.003s)
  MadNLP             LRW8A                    OK Success 7.515s (first 7.57
0s, compile 0.000s, decode 1.014s)
  NLopt LD_LBFGS     LRW8A                    OK Success 0.146s (first 0.15
7s, compile 0.000s, decode 1.006s)
  BFGS               LRW8A                    OK Success 0.513s (first 0.51
2s, compile 0.000s, decode 1.010s)
  LBFGS              LRW8A                    OK Success 0.214s (first 0.22
0s, compile 0.000s, decode 1.005s)
  NelderMead         LRW8A                    OK MaxIters 1.806s (first 1.7
72s, compile 0.000s, decode 1.019s)
  Adam               LRW8A                    OK Default 2.769s (first 2.78
9s, compile 0.000s, decode 1.073s)
  PolyOpt            LRW8A                    OK Success 3.644s (first 3.66
9s, compile 0.000s, decode 1.011s)
  LBFGSB             LRW8A                         From worker 2:	 [rerun s
kipped: first run ended with Failure]┌ Info: Verbosity toggle: unsupported_
kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.173s (first 0.178s, compile 0.000s, decode 1.035s)
  NLopt AUGLAG (LD_LBFGS) LRW8A                    OK Success 0.197s (first
 0.195s, compile 0.000s, decode 1.012s)
  NLopt LD_SLSQP     LRW8A                    OK Success 2.055s (first 1.98
6s, compile 0.000s, decode 1.013s)
  NLopt LN_BOBYQA    LRW8A                    OK MaxIters 2.191s (first 2.1
93s, compile 0.000s, decode 1.008s)
  ConjugateGradient  LRW8A                    OK Success 0.197s (first 0.19
3s, compile 0.000s, decode 1.017s)
  Newton             LRW8A                    OK Success 3.960s (first 3.97
7s, compile 0.000s, decode 1.040s)
  NewtonTrustRegion  LRW8A                    OK Success 0.707s (first 0.72
9s, compile 0.000s, decode 1.072s)
  ParticleSwarm      LRW8A                    OK Failure 20.354s (first 20.
354s, compile 0.000s, decode 1.034s)
  SimulatedAnnealing LRW8A                    OK MaxIters 2.285s (first 2.2
75s, compile 0.000s, decode 1.035s)
  AdamW              LRW8A                    OK Default 2.764s (first 2.77
9s, compile 0.000s, decode 1.016s)
  RMSProp            LRW8A                    OK Default 2.889s (first 2.78
0s, compile 0.000s, decode 1.014s)
  Ipopt              OSCIPATH                 OK Success 0.016s (first 0.02
0s, compile 0.000s, decode 0.113s)
  MadNLP             OSCIPATH                 OK Success 0.082s (first 0.08
8s, compile 0.000s, decode 0.104s)
  NLopt LD_LBFGS     OSCIPATH                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.105s)
  BFGS               OSCIPATH                 OK Success 0.008s (first 0.00
5s, compile 0.000s, decode 0.104s)
  LBFGS              OSCIPATH                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.109s)
  NelderMead         OSCIPATH                 OK MaxIters 0.051s (first 0.0
49s, compile 0.000s, decode 0.103s)
  Adam               OSCIPATH                 OK Default 0.018s (first 0.01
4s, compile 0.000s, decode 0.104s)
  PolyOpt            OSCIPATH                 OK Success 0.019s (first 0.02
4s, compile 0.000s, decode 0.102s)
  LBFGSB             OSCIPATH                      From worker 2:	 [rerun s
kipped: first run ended with Failure]┌ Info: Verbosity toggle: unsupported_
kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.104s)
  NLopt AUGLAG (LD_LBFGS) OSCIPATH                 OK Success 0.000s (first
 0.001s, compile 0.000s, decode 0.104s)
  NLopt LD_SLSQP     OSCIPATH                 OK Success 0.288s (first 0.28
3s, compile 0.000s, decode 0.105s)
  NLopt LN_BOBYQA    OSCIPATH                 OK MaxIters 0.005s (first 0.0
06s, compile 0.000s, decode 0.105s)
  ConjugateGradient  OSCIPATH                 OK Success 0.005s (first 0.00
1s, compile 0.000s, decode 0.104s)
  Newton             OSCIPATH                 OK Success 0.004s (first 0.00
4s, compile 0.000s, decode 0.106s)
  NewtonTrustRegion  OSCIPATH                 OK Success 0.053s (first 0.05
2s, compile 0.000s, decode 0.103s)
  ParticleSwarm      OSCIPATH                 OK MaxIters 4.666s (first 4.9
15s, compile 0.000s, decode 0.103s)
  SimulatedAnnealing OSCIPATH                 OK MaxIters 0.005s (first 0.0
05s, compile 0.000s, decode 0.104s)
  AdamW              OSCIPATH                 OK Default 0.014s (first 0.01
8s, compile 0.000s, decode 0.103s)
  RMSProp            OSCIPATH                 OK Default 0.019s (first 0.01
3s, compile 0.000s, decode 0.103s)
  Ipopt              PENALTY2                 OK Success 0.117s (first 0.12
0s, compile 0.000s, decode 0.110s)
  MadNLP             PENALTY2                 OK Infeasible 0.257s (first 0
.260s, compile 0.000s, decode 0.105s)
  NLopt LD_LBFGS     PENALTY2                      From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.001s, compile 0.000s, decode 0.106s)
  BFGS               PENALTY2                 OK Success 0.043s (first 0.04
1s, compile 0.000s, decode 0.113s)
  LBFGS              PENALTY2                 OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.106s)
  NelderMead         PENALTY2                 OK MaxIters 0.012s (first 0.0
12s, compile 0.000s, decode 0.107s)
  Adam               PENALTY2                 OK Default 0.013s (first 0.01
8s, compile 0.000s, decode 0.105s)
  PolyOpt            PENALTY2                 OK Success 0.017s (first 0.01
9s, compile 0.000s, decode 0.111s)
  LBFGSB             PENALTY2                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.105s)
  NLopt AUGLAG (LD_LBFGS) PENALTY2                      From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.001s, compile 0.000s, decode 0.106s)
  NLopt LD_SLSQP     PENALTY2                 OK Success 0.012s (first 0.01
1s, compile 0.000s, decode 0.117s)
  NLopt LN_BOBYQA    PENALTY2                 OK Success 0.008s (first 0.00
8s, compile 0.000s, decode 0.116s)
  ConjugateGradient  PENALTY2                 OK Success 0.001s (first 0.00
2s, compile 0.000s, decode 0.106s)
  Newton             PENALTY2                 OK Success 0.007s (first 0.00
6s, compile 0.000s, decode 0.108s)
  NewtonTrustRegion  PENALTY2                 OK Success 0.114s (first 0.11
4s, compile 0.000s, decode 0.105s)
  ParticleSwarm      PENALTY2                 OK MaxIters 1.026s (first 1.0
41s, compile 0.000s, decode 0.114s)
  SimulatedAnnealing PENALTY2                 OK MaxIters 0.007s (first 0.0
07s, compile 0.000s, decode 0.106s)
  AdamW              PENALTY2                 OK Default 0.017s (first 0.01
3s, compile 0.000s, decode 0.106s)
  RMSProp            PENALTY2                 OK Default 0.013s (first 0.01
3s, compile 0.000s, decode 0.106s)
  Ipopt              VARDIM                   OK Success 0.026s (first 0.02
7s, compile 0.000s, decode 0.099s)
  MadNLP             VARDIM                   OK Success 0.014s (first 0.01
4s, compile 0.000s, decode 0.091s)
  NLopt LD_LBFGS     VARDIM                        From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.091s)
  BFGS               VARDIM                   OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.092s)
  LBFGS              VARDIM                   OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.091s)
  NelderMead         VARDIM                   OK MaxIters 0.012s (first 0.0
07s, compile 0.000s, decode 0.090s)
  Adam               VARDIM                   OK Default 0.005s (first 0.00
5s, compile 0.000s, decode 0.092s)
  PolyOpt            VARDIM                   OK MaxIters 0.023s (first 0.0
20s, compile 0.000s, decode 0.091s)
  LBFGSB             VARDIM                        From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.090s)
  NLopt AUGLAG (LD_LBFGS) VARDIM                        From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.001s, compile 0.000s, decode 0.092s)
  NLopt LD_SLSQP     VARDIM                   OK Success 0.024s (first 0.02
4s, compile 0.000s, decode 0.092s)
  NLopt LN_BOBYQA    VARDIM                   OK MaxIters 0.705s (first 0.7
13s, compile 0.000s, decode 0.090s)
  ConjugateGradient  VARDIM                   OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.091s)
  Newton             VARDIM                   OK Failure 0.008s (first 0.00
5s, compile 0.000s, decode 0.091s)
  NewtonTrustRegion  VARDIM                   OK Success 0.054s (first 0.05
1s, compile 0.000s, decode 0.092s)
  ParticleSwarm      VARDIM                   OK MaxIters 0.501s (first 0.5
07s, compile 0.000s, decode 0.091s)
  SimulatedAnnealing VARDIM                   OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.091s)
  AdamW              VARDIM                   OK Default 0.006s (first 0.00
5s, compile 0.000s, decode 0.091s)
  RMSProp            VARDIM                   OK Default 0.005s (first 0.00
5s, compile 0.000s, decode 0.091s)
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
  Success: 271
  MaxIters: 149
  Default: 90
  Failure: 52
  Infeasible: 4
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
  CPU: 10 × 12th Gen Intel(R) Core(TM) i5-12600
  WORD_SIZE: 64
  LLVM: libLLVM-18.1.7 (ORCJIT, alderlake)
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
⌃ [7f7a1694] Optimization v5.9.2
  [43fad042] OptimizationIpopt v1.5.1
⌃ [22f7324a] OptimizationLBFGSB v1.6.1
  [fd9f6733] OptimizationMOI v1.6.4
  [5d9c809f] OptimizationMadNLP v2.4.1
  [064b21be] OptimizationNLPModels v1.6.2
  [4e6fcdb7] OptimizationNLopt v0.3.23
  [36348300] OptimizationOptimJL v0.4.27
  [42dfb2eb] OptimizationOptimisers v0.3.29
  [500b13db] OptimizationPolyalgorithms v0.3.14
  [91a5bcdd] Plots v1.41.11
  [b3e5b1b7] SciMLBenchmarkTools v1.0.0 `https://github.com/SciML/SciMLBenchmarkTools.jl#41c45c7`
  [31c91b34] SciMLBenchmarks v0.2.3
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
  [caf10ac8] BipartiteGraphs v0.1.16
  [8e7c35d0] BlockArrays v1.11.0
⌃ [70df07ce] BracketingNonlinearSolve v1.16.0
⌅ [fa961155] CEnum v0.5.0
⌃ [1b53aba6] CUTEst v1.3.7
⌃ [d360d2e6] ChainRulesCore v1.27.0
  [aaaa29a8] Clustering v0.15.9
  [523fee87] CodecBzip2 v0.8.5
  [944b1d66] CodecZlib v0.7.9
  [35d6a980] ColorSchemes v3.32.0
  [3da002f7] ColorTypes v0.12.5
  [c3611d14] ColorVectorSpace v0.11.3
  [5ae59095] Colors v0.13.4
⌅ [861a8166] Combinatorics v1.0.2
  [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
  [f70d9fcc] CommonWorldInvalidations v1.2.3
  [34da2185] Compat v4.18.1
  [b152e2b5] CompositeTypes v0.1.4
  [a33af91c] CompositionsBase v0.1.2
  [2569d6c7] ConcreteStructs v0.2.10
  [88cd18e8] ConsoleProgressMonitor v0.1.2
  [187b0558] ConstructionBase v1.6.1
  [d38c429a] Contour v0.6.3
  [a8cc5b0e] Crayons v4.2.0
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [8bb1440f] DelimitedFiles v1.9.1
  [2b5f629d] DiffEqBase v7.23.3
  [459566f4] DiffEqCallbacks v4.20.1
  [163ba53b] DiffResults v1.1.0
  [b552c78f] DiffRules v1.18.1
  [a0c0ee7d] DifferentiationInterface v0.7.22
  [b4f34e82] Distances v0.10.12
  [31c24e10] Distributions v0.25.136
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
  [7034ab61] FastBroadcast v2.0.0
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
⌃ [87fe0de2] LineSearch v0.1.22
  [d3d80556] LineSearches v7.8.2
  [5c8ed15e] LinearOperators v2.14.4
⌃ [7ed4a6bd] LinearSolve v5.26.0
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [1914dd2f] MacroTools v0.5.17
⌅ [2621e9c9] MadNLP v0.10.3
  [a3da1e36] MatchMaker v1.3.3
⌃ [b8f27783] MathOptInterface v1.55.0
  [bb5d69b7] MaybeInplace v0.1.9
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
  [7771a370] ModelingToolkitBase v1.86.0
  [2e0e35c7] Moshi v0.3.13
  [46d2c3a1] MuladdMacro v0.2.8
  [102ac46a] MultivariatePolynomials v0.6.7
  [6f286f6a] MultivariateStats v0.10.5
  [ffc61752] Mustache v1.1.0
  [d8a4904e] MutableArithmetics v1.9.5
  [a4795742] NLPModels v0.21.12
  [d41bc354] NLSolversBase v8.0.1
⌃ [76087f3c] NLopt v1.2.1
  [77ba4419] NaNMath v1.2.0
  [b8a86587] NearestNeighbors v1.1.0
⌃ [be0214bd] NonlinearSolveBase v2.59.0
  [5959db7a] NonlinearSolveFirstOrder v2.11.3
  [510215fc] Observables v0.5.7
  [6fe1bfb0] OffsetArrays v1.18.0
  [429524aa] Optim v2.3.2
  [3bd65402] Optimisers v0.4.14
⌃ [7f7a1694] Optimization v5.9.2
⌃ [bca83a33] OptimizationBase v5.11.1
  [43fad042] OptimizationIpopt v1.5.1
⌃ [22f7324a] OptimizationLBFGSB v1.6.1
  [fd9f6733] OptimizationMOI v1.6.4
  [5d9c809f] OptimizationMadNLP v2.4.1
  [064b21be] OptimizationNLPModels v1.6.2
  [4e6fcdb7] OptimizationNLopt v0.3.23
  [36348300] OptimizationOptimJL v0.4.27
  [42dfb2eb] OptimizationOptimisers v0.3.29
  [500b13db] OptimizationPolyalgorithms v0.3.14
  [bac558e1] OrderedCollections v2.0.3
  [bbf590c4] OrdinaryDiffEqCore v4.23.4
  [90014a1f] PDMats v0.11.41
⌅ [69de0a69] Parsers v2.8.11
  [ccf2f8ad] PlotThemes v3.3.0
  [995b91a9] PlotUtils v1.5.1
  [91a5bcdd] Plots v1.41.11
  [e409e4f3] PoissonRandom v0.4.16
  [2dfb63ee] PooledArrays v1.4.3
  [85a6dd25] PositiveFactorizations v0.2.4
  [d236fae5] PreallocationTools v1.7.3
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
  [a3311ec8] ReactantCore v0.1.28
  [988b38a3] ReadOnlyArrays v0.2.0
  [795d4caa] ReadOnlyDicts v1.0.1
  [3cdcf5f2] RecipesBase v1.4.0
  [01d81517] RecipesPipeline v0.6.12
  [731186ca] RecursiveArrayTools v4.8.0
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
  [9fe22ead] RespecializeParams v1.3.1
  [79098fc4] Rmath v0.9.0
  [f2b01f46] Roots v3.0.18
  [7e49a35a] RuntimeGeneratedFunctions v0.5.28
  [9dfe8606] SCCNonlinearSolve v1.17.2
⌃ [0bca4576] SciMLBase v3.63.5
  [b3e5b1b7] SciMLBenchmarkTools v1.0.0 `https://github.com/SciML/SciMLBenchmarkTools.jl#41c45c7`
  [31c91b34] SciMLBenchmarks v0.2.3
  [19f34311] SciMLJacobianOperators v0.1.21
  [a6db7da4] SciMLLogging v2.1.1
  [c0aeaf25] SciMLOperators v1.31.0
  [431bcebd] SciMLPublic v1.3.1
  [53ae85a6] SciMLStructures v1.10.7
  [7e506255] ScopedValues v1.6.2
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [992d4aef] Showoff v1.1.1
  [727e6d20] SimpleNonlinearSolve v2.15.2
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
  [90137ffa] StaticArrays v1.9.26
  [1e83bf80] StaticArraysCore v1.4.5
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
  [2913bbd2] StatsBase v0.34.14
  [4c63d2b9] StatsFuns v2.3.1
  [f3b207a7] StatsPlots v0.15.8
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
  [09ab397b] StructArrays v0.7.5
  [2efcf032] SymbolicIndexingInterface v0.3.59
  [19f23fe9] SymbolicLimits v1.3.6
⌃ [d1185830] SymbolicUtils v4.58.2
⌃ [0c5d862f] Symbolics v7.55.0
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
  [a3f928ae] Fontconfig_jll v2.18.4+0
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

