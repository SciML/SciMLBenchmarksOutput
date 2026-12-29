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
Benchmark worker 2 ready (startup 15.5s)

Warming up solvers (JIT), results are not benchmarked:
  Ipopt              ROSENBR                  OK Success first 3.882s compi
le 3.865s clean 0.009s (total 6.015s)
  MadNLP             ROSENBR                  OK Success first 7.037s compi
le 7.031s clean 0.005s (total 7.510s)
  NLopt LD_LBFGS     ROSENBR                  OK Success first 0.246s compi
le 0.244s clean 0.000s (total 0.501s)
  BFGS               ROSENBR                  OK Success first 1.269s compi
le 1.269s clean 0.000s (total 1.503s)
  LBFGS              ROSENBR                  OK Success first 0.701s compi
le 0.700s clean 0.000s (total 1.003s)
  NelderMead         ROSENBR                  OK Success first 0.570s compi
le 0.569s clean 0.000s (total 1.002s)
  Adam               ROSENBR                  OK Default first 0.892s compi
le 0.890s clean 0.002s (total 1.503s)
  PolyOpt            ROSENBR                  OK Success first 4.414s compi
le 4.412s clean 0.003s (total 5.007s)
  LBFGSB             ROSENBR                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success first 0.520s compile 0.519s clean 0.000s (total 1.001s)
  NLopt AUGLAG (LD_LBFGS) HS35                          From worker 2:	CUTE
st solve skipped for HS35 with NLopt AUGLAG (LD_LBFGS): constraint bounds a
re not of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passe
s to NLopt
 SKIPPED SKIPPED first 0.000s compile 0.000s clean 0.000s (total 0.502s)
  NLopt LD_SLSQP     HS35                          From worker 2:	CUTEst so
lve skipped for HS35 with NLopt LD_SLSQP: constraint bounds are not of the 
cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED first 0.000s compile 0.000s clean 0.000s (total 0.501s)
  NLopt LN_BOBYQA    ROSENBR                  OK Success first 0.001s compi
le 0.000s clean 0.000s (total 0.502s)
  ConjugateGradient  ROSENBR                  OK Success first 0.548s compi
le 0.547s clean 0.000s (total 1.002s)
  Newton             ROSENBR                  OK Success first 1.114s compi
le 1.114s clean 0.000s (total 1.504s)
  NewtonTrustRegion  ROSENBR                  OK Success first 0.790s compi
le 0.790s clean 0.000s (total 1.002s)
  ParticleSwarm      ROSENBR                  OK MaxIters first 0.610s comp
ile 0.608s clean 0.001s (total 1.002s)
  SimulatedAnnealing ROSENBR                  OK MaxIters first 0.213s comp
ile 0.213s clean 0.000s (total 0.502s)
  AdamW              ROSENBR                  OK Default first 0.468s compi
le 0.466s clean 0.002s (total 1.002s)
  RMSProp            ROSENBR                  OK Default first 0.465s compi
le 0.462s clean 0.002s (total 1.002s)

Running unconstrained benchmarks
Problems: 30
Solvers: Ipopt, MadNLP, NLopt LD_LBFGS, BFGS, LBFGS, NelderMead, Adam, Poly
Opt, LBFGSB, NLopt AUGLAG (LD_LBFGS), NLopt LD_SLSQP, NLopt LN_BOBYQA, Conj
ugateGradient, Newton, NewtonTrustRegion, ParticleSwarm, SimulatedAnnealing
, AdamW, RMSProp
Per-solve time cap: 20.0 s
  Ipopt              AKIVA                    OK Success 0.004s (first 0.00
5s, compile 0.000s, decode 0.167s)
  MadNLP             AKIVA                    OK Success 0.002s (first 0.00
3s, compile 0.000s, decode 0.172s)
  NLopt LD_LBFGS     AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.181s)
  BFGS               AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.181s)
  LBFGS              AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.183s)
  NelderMead         AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.183s)
  Adam               AKIVA                    OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.184s)
  PolyOpt            AKIVA                    OK Success 0.004s (first 0.00
4s, compile 0.000s, decode 0.182s)
  LBFGSB             AKIVA                         From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.184s)
  NLopt AUGLAG (LD_LBFGS) AKIVA                    OK Success 0.000s (first
 0.075s, compile 0.075s, decode 0.183s)
  NLopt LD_SLSQP     AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.185s)
  NLopt LN_BOBYQA    AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.179s)
  ConjugateGradient  AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.185s)
  Newton             AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.182s)
  NewtonTrustRegion  AKIVA                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.176s)
  ParticleSwarm      AKIVA                    OK MaxIters 0.003s (first 0.0
03s, compile 0.000s, decode 0.184s)
  SimulatedAnnealing AKIVA                    OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.185s)
  AdamW              AKIVA                    OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.185s)
  RMSProp            AKIVA                    OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.184s)
  Ipopt              CERI651ELS               OK Success 0.029s (first 0.03
3s, compile 0.000s, decode 0.176s)
  MadNLP             CERI651ELS               OK Infeasible 0.035s (first 0
.036s, compile 0.000s, decode 0.135s)
  NLopt LD_LBFGS     CERI651ELS               OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.135s)
  BFGS               CERI651ELS               OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.140s)
  LBFGS              CERI651ELS               OK MaxIters 0.007s (first 0.0
08s, compile 0.000s, decode 0.151s)
  NelderMead         CERI651ELS               OK Failure 0.000s (first 0.00
0s, compile 0.000s, decode 0.152s)
  Adam               CERI651ELS               OK Default 0.006s (first 0.00
7s, compile 0.000s, decode 0.156s)
  PolyOpt            CERI651ELS               OK Success 0.012s (first 0.01
9s, compile 0.007s, decode 0.150s)
  LBFGSB             CERI651ELS                    From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.138s)
  NLopt AUGLAG (LD_LBFGS) CERI651ELS               OK MaxIters 0.005s (firs
t 0.005s, compile 0.000s, decode 0.134s)
  NLopt LD_SLSQP     CERI651ELS               OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.136s)
  NLopt LN_BOBYQA    CERI651ELS               OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.151s)
  ConjugateGradient  CERI651ELS               OK MaxIters 0.014s (first 0.0
15s, compile 0.000s, decode 0.157s)
  Newton             CERI651ELS               OK Success 0.011s (first 0.01
2s, compile 0.000s, decode 0.151s)
  NewtonTrustRegion  CERI651ELS               OK MaxIters 0.022s (first 0.0
36s, compile 0.000s, decode 0.150s)
  ParticleSwarm      CERI651ELS               OK MaxIters 0.011s (first 0.0
11s, compile 0.000s, decode 0.152s)
  SimulatedAnnealing CERI651ELS               OK MaxIters 0.003s (first 0.0
03s, compile 0.000s, decode 0.153s)
  AdamW              CERI651ELS               OK Default 0.007s (first 0.00
7s, compile 0.000s, decode 0.150s)
  RMSProp            CERI651ELS               OK Default 0.006s (first 0.00
7s, compile 0.000s, decode 0.152s)
  Ipopt              DEVGLA1                  OK Success 0.013s (first 0.01
4s, compile 0.000s, decode 0.129s)
  MadNLP             DEVGLA1                  OK Success 0.015s (first 0.01
6s, compile 0.000s, decode 0.129s)
  NLopt LD_LBFGS     DEVGLA1                       From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.012s, compile 0.011s, decode 0.157s)
  BFGS               DEVGLA1                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.134s)
  LBFGS              DEVGLA1                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.130s)
  NelderMead         DEVGLA1                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.135s)
  Adam               DEVGLA1                  OK Default 0.003s (first 0.00
4s, compile 0.000s, decode 0.138s)
  PolyOpt            DEVGLA1                  OK Success 0.004s (first 0.00
4s, compile 0.000s, decode 0.155s)
  LBFGSB             DEVGLA1                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.117s)
  NLopt AUGLAG (LD_LBFGS) DEVGLA1                       From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.132s)
  NLopt LD_SLSQP     DEVGLA1                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.130s)
  NLopt LN_BOBYQA    DEVGLA1                  OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.128s)
  ConjugateGradient  DEVGLA1                  OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.130s)
  Newton             DEVGLA1                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.133s)
  NewtonTrustRegion  DEVGLA1                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.137s)
  ParticleSwarm      DEVGLA1                  OK MaxIters 0.003s (first 0.0
03s, compile 0.000s, decode 0.116s)
  SimulatedAnnealing DEVGLA1                  OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.116s)
  AdamW              DEVGLA1                  OK Default 0.003s (first 0.00
4s, compile 0.000s, decode 0.129s)
  RMSProp            DEVGLA1                  OK Default 0.003s (first 0.00
4s, compile 0.000s, decode 0.129s)
  Ipopt              GAUSSIAN                 OK Success 0.001s (first 0.00
2s, compile 0.000s, decode 0.129s)
  MadNLP             GAUSSIAN                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.126s)
  NLopt LD_LBFGS     GAUSSIAN                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.125s)
  BFGS               GAUSSIAN                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.126s)
  LBFGS              GAUSSIAN                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.131s)
  NelderMead         GAUSSIAN                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.128s)
  Adam               GAUSSIAN                 OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.125s)
  PolyOpt            GAUSSIAN                 OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.125s)
  LBFGSB             GAUSSIAN                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.127s)
  NLopt AUGLAG (LD_LBFGS) GAUSSIAN                 OK Success 0.000s (first
 0.000s, compile 0.000s, decode 0.126s)
  NLopt LD_SLSQP     GAUSSIAN                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.125s)
  NLopt LN_BOBYQA    GAUSSIAN                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.124s)
  ConjugateGradient  GAUSSIAN                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.127s)
  Newton             GAUSSIAN                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.125s)
  NewtonTrustRegion  GAUSSIAN                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.124s)
  ParticleSwarm      GAUSSIAN                 OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.126s)
  SimulatedAnnealing GAUSSIAN                 OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.126s)
  AdamW              GAUSSIAN                 OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.125s)
  RMSProp            GAUSSIAN                 OK Default 0.016s (first 0.00
3s, compile 0.000s, decode 0.125s)
  Ipopt              HILBERTB                 OK Success 0.002s (first 0.00
3s, compile 0.000s, decode 0.116s)
  MadNLP             HILBERTB                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.105s)
  NLopt LD_LBFGS     HILBERTB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.104s)
  BFGS               HILBERTB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.118s)
  LBFGS              HILBERTB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.115s)
  NelderMead         HILBERTB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.108s)
  Adam               HILBERTB                 OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.104s)
  PolyOpt            HILBERTB                 OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.116s)
  LBFGSB             HILBERTB                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.119s)
  NLopt AUGLAG (LD_LBFGS) HILBERTB                 OK Success 0.000s (first
 0.000s, compile 0.000s, decode 0.115s)
  NLopt LD_SLSQP     HILBERTB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.115s)
  NLopt LN_BOBYQA    HILBERTB                 OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.116s)
  ConjugateGradient  HILBERTB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.116s)
  Newton             HILBERTB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.118s)
  NewtonTrustRegion  HILBERTB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.115s)
  ParticleSwarm      HILBERTB                 OK MaxIters 0.004s (first 0.0
04s, compile 0.000s, decode 0.117s)
  SimulatedAnnealing HILBERTB                 OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.116s)
  AdamW              HILBERTB                 OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.118s)
  RMSProp            HILBERTB                 OK Default 0.002s (first 0.00
3s, compile 0.000s, decode 0.105s)
  Ipopt              LOGHAIRY                 OK Success 0.035s (first 0.03
6s, compile 0.000s, decode 0.125s)
  MadNLP             LOGHAIRY                 OK Success 0.024s (first 0.02
4s, compile 0.000s, decode 0.129s)
  NLopt LD_LBFGS     LOGHAIRY                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.134s)
  BFGS               LOGHAIRY                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.133s)
  LBFGS              LOGHAIRY                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.134s)
  NelderMead         LOGHAIRY                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.137s)
  Adam               LOGHAIRY                 OK Default 0.002s (first 0.00
2s, compile 0.000s, decode 0.126s)
  PolyOpt            LOGHAIRY                 OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.122s)
  LBFGSB             LOGHAIRY                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.121s)
  NLopt AUGLAG (LD_LBFGS) LOGHAIRY                 OK Success 0.000s (first
 0.000s, compile 0.000s, decode 0.136s)
  NLopt LD_SLSQP     LOGHAIRY                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.134s)
  NLopt LN_BOBYQA    LOGHAIRY                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.120s)
  ConjugateGradient  LOGHAIRY                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.121s)
  Newton             LOGHAIRY                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.136s)
  NewtonTrustRegion  LOGHAIRY                 OK MaxIters 0.003s (first 0.0
03s, compile 0.000s, decode 0.135s)
  ParticleSwarm      LOGHAIRY                 OK MaxIters 0.001s (first 0.0
02s, compile 0.000s, decode 0.132s)
  SimulatedAnnealing LOGHAIRY                 OK MaxIters 0.000s (first 0.0
00s, compile 0.000s, decode 0.140s)
  AdamW              LOGHAIRY                 OK Default 0.002s (first 0.00
3s, compile 0.000s, decode 0.141s)
  RMSProp            LOGHAIRY                 OK Default 0.002s (first 0.00
9s, compile 0.000s, decode 0.125s)
  Ipopt              NELSONLS                 OK Infeasible 0.025s (first 0
.026s, compile 0.000s, decode 0.114s)
  MadNLP             NELSONLS                 OK Infeasible 0.264s (first 0
.269s, compile 0.000s, decode 0.125s)
  NLopt LD_LBFGS     NELSONLS                      From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.114s)
  BFGS               NELSONLS                 OK MaxIters 0.010s (first 0.0
10s, compile 0.000s, decode 0.114s)
  LBFGS              NELSONLS                 OK MaxIters 0.007s (first 0.0
07s, compile 0.000s, decode 0.112s)
  NelderMead         NELSONLS                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.112s)
  Adam               NELSONLS                 OK Default 0.005s (first 0.00
5s, compile 0.000s, decode 0.130s)
  PolyOpt            NELSONLS                 OK Success 0.006s (first 0.00
6s, compile 0.000s, decode 0.116s)
  LBFGSB             NELSONLS                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.113s)
  NLopt AUGLAG (LD_LBFGS) NELSONLS                      From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.122s)
  NLopt LD_SLSQP     NELSONLS                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.125s)
  NLopt LN_BOBYQA    NELSONLS                 OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.127s)
  ConjugateGradient  NELSONLS                 OK Failure 0.000s (first 0.00
8s, compile 0.007s, decode 0.125s)
  Newton             NELSONLS                 OK MaxIters 0.019s (first 0.0
19s, compile 0.000s, decode 0.127s)
  NewtonTrustRegion  NELSONLS                 OK Success 0.005s (first 0.00
6s, compile 0.000s, decode 0.126s)
  ParticleSwarm      NELSONLS                 OK MaxIters 0.005s (first 0.0
05s, compile 0.000s, decode 0.126s)
  SimulatedAnnealing NELSONLS                 OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.128s)
  AdamW              NELSONLS                 OK Default 0.004s (first 0.00
5s, compile 0.000s, decode 0.114s)
  RMSProp            NELSONLS                 OK Default 0.004s (first 0.00
5s, compile 0.000s, decode 0.115s)
  Ipopt              POWERSUM                 OK Success 0.002s (first 0.00
3s, compile 0.000s, decode 0.115s)
  MadNLP             POWERSUM                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.111s)
  NLopt LD_LBFGS     POWERSUM                      From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.111s)
  BFGS               POWERSUM                 OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.122s)
  LBFGS              POWERSUM                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.123s)
  NelderMead         POWERSUM                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.123s)
  Adam               POWERSUM                 OK Default 0.002s (first 0.00
3s, compile 0.000s, decode 0.112s)
  PolyOpt            POWERSUM                 OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.111s)
  LBFGSB             POWERSUM                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.109s)
  NLopt AUGLAG (LD_LBFGS) POWERSUM                      From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.122s)
  NLopt LD_SLSQP     POWERSUM                 OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.114s)
  NLopt LN_BOBYQA    POWERSUM                 OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.108s)
  ConjugateGradient  POWERSUM                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.120s)
  Newton             POWERSUM                 OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.121s)
  NewtonTrustRegion  POWERSUM                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.112s)
  ParticleSwarm      POWERSUM                 OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.111s)
  SimulatedAnnealing POWERSUM                 OK MaxIters 0.000s (first 0.0
01s, compile 0.000s, decode 0.109s)
  AdamW              POWERSUM                 OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.127s)
  RMSProp            POWERSUM                 OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.121s)
  Ipopt              STRATEC                  OK MaxIters 6.888s (first 6.8
75s, compile 0.000s, decode 0.545s)
  MadNLP             STRATEC                  OK Infeasible 0.111s (first 0
.119s, compile 0.000s, decode 0.532s)
  NLopt LD_LBFGS     STRATEC                       From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.029s (first 0.029s, compile 0.000s, decode 0.533s)
  BFGS               STRATEC                  OK Failure 20.099s (first 20.
099s, compile 0.000s, decode 0.528s)
  LBFGS              STRATEC                  OK MaxIters 2.694s (first 2.7
01s, compile 0.000s, decode 0.533s)
  NelderMead         STRATEC                  OK MaxIters 0.129s (first 0.1
30s, compile 0.000s, decode 0.533s)
  Adam               STRATEC                  OK Default 2.174s (first 2.17
5s, compile 0.000s, decode 0.527s)
  PolyOpt            STRATEC                  OK Success 2.407s (first 2.41
9s, compile 0.000s, decode 0.531s)
  LBFGSB             STRATEC                       From worker 2:	 [rerun s
kipped: first run ended with Failure]┌ Info: Verbosity toggle: unsupported_
kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 2.408s (first 2.416s, compile 0.000s, decode 0.529s)
  NLopt AUGLAG (LD_LBFGS) STRATEC                       From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.029s (first 0.029s, compile 0.000s, decode 0.534s)
  NLopt LD_SLSQP     STRATEC                  OK Success 1.114s (first 1.17
7s, compile 0.000s, decode 0.528s)
  NLopt LN_BOBYQA    STRATEC                  OK Success 0.084s (first 0.08
4s, compile 0.000s, decode 0.548s)
  ConjugateGradient  STRATEC                  OK MaxIters 2.715s (first 2.7
17s, compile 0.000s, decode 0.529s)
  Newton             STRATEC                  OK Success 1.313s (first 1.31
4s, compile 0.000s, decode 0.531s)
  NewtonTrustRegion  STRATEC                  OK Success 1.679s (first 1.68
5s, compile 0.000s, decode 0.532s)
  ParticleSwarm      STRATEC                  OK MaxIters 1.096s (first 1.0
87s, compile 0.000s, decode 0.536s)
  SimulatedAnnealing STRATEC                  OK MaxIters 0.176s (first 0.1
78s, compile 0.000s, decode 0.530s)
  AdamW              STRATEC                  OK Default 2.180s (first 2.18
2s, compile 0.000s, decode 0.527s)
  RMSProp            STRATEC                  OK Default 2.164s (first 2.16
6s, compile 0.000s, decode 0.531s)
  Ipopt              ZANGWIL2                 OK Success 0.001s (first 0.00
2s, compile 0.000s, decode 0.106s)
  MadNLP             ZANGWIL2                 OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.103s)
  NLopt LD_LBFGS     ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.112s)
  BFGS               ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.104s)
  LBFGS              ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.103s)
  NelderMead         ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.105s)
  Adam               ZANGWIL2                 OK Default 0.002s (first 0.00
2s, compile 0.000s, decode 0.113s)
  PolyOpt            ZANGWIL2                 OK Success 0.002s (first 0.00
3s, compile 0.000s, decode 0.114s)
  LBFGSB             ZANGWIL2                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.115s)
  NLopt AUGLAG (LD_LBFGS) ZANGWIL2                 OK Success 0.000s (first
 0.000s, compile 0.000s, decode 0.114s)
  NLopt LD_SLSQP     ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.107s)
  NLopt LN_BOBYQA    ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.102s)
  ConjugateGradient  ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.113s)
  Newton             ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.109s)
  NewtonTrustRegion  ZANGWIL2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.116s)
  ParticleSwarm      ZANGWIL2                 OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.127s)
  SimulatedAnnealing ZANGWIL2                 OK MaxIters 0.000s (first 0.0
00s, compile 0.000s, decode 0.113s)
  AdamW              ZANGWIL2                 OK Default 0.002s (first 0.00
2s, compile 0.000s, decode 0.115s)
  RMSProp            ZANGWIL2                 OK Default 0.009s (first 0.00
2s, compile 0.000s, decode 0.120s)
  Ipopt              BA-L1LS                  OK Success 0.007s (first 0.00
8s, compile 0.000s, decode 0.358s)
  MadNLP             BA-L1LS                  OK Success 0.005s (first 0.00
5s, compile 0.000s, decode 0.347s)
  NLopt LD_LBFGS     BA-L1LS                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.350s)
  BFGS               BA-L1LS                  OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.352s)
  LBFGS              BA-L1LS                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.339s)
  NelderMead         BA-L1LS                  OK MaxIters 0.004s (first 0.0
04s, compile 0.000s, decode 0.337s)
  Adam               BA-L1LS                  OK Default 0.006s (first 0.00
6s, compile 0.000s, decode 0.339s)
  PolyOpt            BA-L1LS                  OK Success 0.008s (first 0.00
8s, compile 0.000s, decode 0.337s)
  LBFGSB             BA-L1LS                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.336s)
  NLopt AUGLAG (LD_LBFGS) BA-L1LS                  OK Success 0.000s (first
 0.000s, compile 0.000s, decode 0.340s)
  NLopt LD_SLSQP     BA-L1LS                  OK Success 0.009s (first 0.00
9s, compile 0.000s, decode 0.341s)
  NLopt LN_BOBYQA    BA-L1LS                  OK MaxIters 0.069s (first 0.0
69s, compile 0.000s, decode 0.357s)
  ConjugateGradient  BA-L1LS                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.339s)
  Newton             BA-L1LS                  OK Failure 0.159s (first 0.15
9s, compile 0.006s, decode 0.340s)
  NewtonTrustRegion  BA-L1LS                  OK MaxIters 0.166s (first 0.1
72s, compile 0.000s, decode 0.340s)
  ParticleSwarm      BA-L1LS                  OK MaxIters 0.161s (first 0.1
64s, compile 0.000s, decode 0.340s)
  SimulatedAnnealing BA-L1LS                  OK MaxIters 0.004s (first 0.0
04s, compile 0.000s, decode 0.342s)
  AdamW              BA-L1LS                  OK Default 0.006s (first 0.00
6s, compile 0.000s, decode 0.341s)
  RMSProp            BA-L1LS                  OK Default 0.006s (first 0.00
6s, compile 0.000s, decode 0.341s)
  Ipopt              DIAMON2DLS               OK Success 0.246s (first 0.25
1s, compile 0.000s, decode 0.966s)
  MadNLP             DIAMON2DLS               OK MaxIters 4.449s (first 4.1
91s, compile 0.000s, decode 0.956s)
  NLopt LD_LBFGS     DIAMON2DLS               OK Success 0.011s (first 0.01
3s, compile 0.000s, decode 1.043s)
  BFGS               DIAMON2DLS               OK MaxIters 1.998s (first 2.0
90s, compile 0.000s, decode 1.035s)
  LBFGS              DIAMON2DLS               OK MaxIters 1.903s (first 1.9
10s, compile 0.000s, decode 0.961s)
  NelderMead         DIAMON2DLS               OK MaxIters 0.298s (first 0.2
97s, compile 0.000s, decode 0.958s)
  Adam               DIAMON2DLS               OK Default 1.009s (first 1.01
2s, compile 0.000s, decode 0.964s)
  PolyOpt            DIAMON2DLS               OK MaxIters 2.698s (first 2.6
99s, compile 0.000s, decode 0.962s)
  LBFGSB             DIAMON2DLS                    From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK MaxIters 1.341s (first 1.345s, compile 0.000s, decode 0.962s)
  NLopt AUGLAG (LD_LBFGS) DIAMON2DLS               OK Success 0.526s (first
 0.512s, compile 0.000s, decode 0.969s)
  NLopt LD_SLSQP     DIAMON2DLS               OK Success 0.195s (first 0.19
6s, compile 0.000s, decode 0.959s)
  NLopt LN_BOBYQA    DIAMON2DLS               OK Success 0.034s (first 0.03
4s, compile 0.000s, decode 0.968s)
  ConjugateGradient  DIAMON2DLS               OK MaxIters 1.979s (first 2.3
77s, compile 0.000s, decode 0.965s)
  Newton             DIAMON2DLS               OK Failure 20.125s (first 20.
125s, compile 0.000s, decode 1.101s)
  NewtonTrustRegion  DIAMON2DLS               OK Failure 20.102s (first 20.
102s, compile 0.000s, decode 0.970s)
  ParticleSwarm      DIAMON2DLS               OK MaxIters 13.418s (first 13
.416s, compile 0.000s, decode 0.962s)
  SimulatedAnnealing DIAMON2DLS               OK MaxIters 0.393s (first 0.3
96s, compile 0.000s, decode 0.959s)
  AdamW              DIAMON2DLS               OK Default 1.011s (first 1.01
9s, compile 0.000s, decode 0.963s)
  RMSProp            DIAMON2DLS               OK Default 1.016s (first 1.02
0s, compile 0.000s, decode 0.957s)
  Ipopt              DMN15333LS               OK MaxIters 3.965s (first 4.0
43s, compile 0.000s, decode 1.022s)
  MadNLP             DMN15333LS               OK MaxIters 5.083s (first 4.9
71s, compile 0.000s, decode 1.031s)
  NLopt LD_LBFGS     DMN15333LS               OK Success 0.364s (first 0.36
8s, compile 0.000s, decode 1.028s)
  BFGS               DMN15333LS               OK MaxIters 2.684s (first 2.6
90s, compile 0.000s, decode 1.031s)
  LBFGS              DMN15333LS               OK MaxIters 2.329s (first 2.3
06s, compile 0.000s, decode 1.027s)
  NelderMead         DMN15333LS               OK MaxIters 3.000s (first 3.0
22s, compile 0.000s, decode 1.039s)
  Adam               DMN15333LS               OK Default 1.400s (first 1.40
3s, compile 0.000s, decode 1.035s)
  PolyOpt            DMN15333LS               OK MaxIters 3.497s (first 3.5
10s, compile 0.000s, decode 1.027s)
  LBFGSB             DMN15333LS                    From worker 2:	 [rerun s
kipped: first run ended with Failure] [rerun skipped: first run ended with 
Failure]┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK MaxIters 1.867s (first 1.799s, compile 0.000s, decode 1.031s)
  NLopt AUGLAG (LD_LBFGS) DMN15333LS                    From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 1.102s (first 1.158s, compile 0.000s, decode 1.030s)
  NLopt LD_SLSQP     DMN15333LS               OK Success 0.872s (first 0.87
2s, compile 0.000s, decode 1.027s)
  NLopt LN_BOBYQA    DMN15333LS               OK Success 0.058s (first 0.05
8s, compile 0.000s, decode 1.036s)
  ConjugateGradient  DMN15333LS               OK MaxIters 2.439s (first 2.4
38s, compile 0.000s, decode 1.037s)
  Newton             DMN15333LS               OK Failure 20.254s (first 20.
254s, compile 0.000s, decode 1.035s)
  NewtonTrustRegion  DMN15333LS               OK Failure 20.214s (first 20.
214s, compile 0.000s, decode 1.033s)
  ParticleSwarm      DMN15333LS               OK Failure 20.034s (first 20.
034s, compile 0.000s, decode 1.028s)
  SimulatedAnnealing DMN15333LS               OK MaxIters 0.408s (first 0.4
08s, compile 0.000s, decode 1.032s)
  AdamW              DMN15333LS               OK Default 1.382s (first 1.39
3s, compile 0.000s, decode 1.029s)
  RMSProp            DMN15333LS               OK Default 1.383s (first 1.38
8s, compile 0.000s, decode 1.027s)
  Ipopt              ERRINRSM                 OK Success 0.225s (first 0.22
7s, compile 0.000s, decode 0.114s)
  MadNLP             ERRINRSM                 OK Success 0.275s (first 0.27
3s, compile 0.000s, decode 0.111s)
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
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.107s)
  BFGS               ERRINRSM                 OK Success 0.001s (first 0.00
2s, compile 0.000s, decode 0.119s)
  LBFGS              ERRINRSM                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.119s)
  NelderMead         ERRINRSM                 OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.119s)
  Adam               ERRINRSM                 OK Default 0.004s (first 0.00
4s, compile 0.000s, decode 0.121s)
  PolyOpt            ERRINRSM                 OK Success 0.005s (first 0.00
5s, compile 0.000s, decode 0.119s)
  LBFGSB             ERRINRSM                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.002s (first 0.002s, compile 0.000s, decode 0.122s)
  NLopt AUGLAG (LD_LBFGS) ERRINRSM                      From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.122s)
  NLopt LD_SLSQP     ERRINRSM                 OK Success 0.027s (first 0.02
9s, compile 0.000s, decode 0.121s)
  NLopt LN_BOBYQA    ERRINRSM                 OK MaxIters 0.056s (first 0.0
59s, compile 0.000s, decode 0.121s)
  ConjugateGradient  ERRINRSM                 OK MaxIters 0.003s (first 0.0
03s, compile 0.000s, decode 0.110s)
  Newton             ERRINRSM                 OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.119s)
  NewtonTrustRegion  ERRINRSM                 OK Success 0.018s (first 0.02
1s, compile 0.000s, decode 0.143s)
  ParticleSwarm      ERRINRSM                 OK MaxIters 0.032s (first 0.0
34s, compile 0.000s, decode 0.126s)
  SimulatedAnnealing ERRINRSM                 OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.120s)
  AdamW              ERRINRSM                 OK Default 0.004s (first 0.00
4s, compile 0.000s, decode 0.120s)
  RMSProp            ERRINRSM                 OK Default 0.003s (first 0.00
4s, compile 0.000s, decode 0.119s)
  Ipopt              LRCOVTYPE                OK MaxTime 20.033s (first 20.
033s, compile 0.000s, decode 9.535s)
  MadNLP             LRCOVTYPE                OK MaxTime 20.109s (first 20.
109s, compile 0.000s, decode 9.656s)
  NLopt LD_LBFGS     LRCOVTYPE                OK Success 5.260s (first 5.38
6s, compile 0.000s, decode 11.396s)
  BFGS               LRCOVTYPE                OK Success 4.777s (first 4.82
9s, compile 0.000s, decode 11.587s)
  LBFGS              LRCOVTYPE                OK Failure 20.064s (first 20.
064s, compile 0.000s, decode 9.494s)
  NelderMead         LRCOVTYPE                OK MaxIters 14.633s (first 14
.666s, compile 0.000s, decode 9.526s)
  Adam               LRCOVTYPE                OK Default 23.054s (first 23.
054s, compile 0.000s, decode 9.501s)
  PolyOpt            LRCOVTYPE                OK Success 25.778s (first 25.
778s, compile 0.000s, decode 9.440s)
  LBFGSB             LRCOVTYPE                     From worker 2:	 [rerun s
kipped: first run ended with MaxTime] [rerun skipped: first run ended with 
MaxTime] [rerun skipped: first run ended with Failure] [rerun skipped: firs
t run ended with Default] [rerun skipped: first run ended with Success]┌ In
fo: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK MaxIters 23.040s (first 23.040s, compile 0.000s, decode 9.548s)
  NLopt AUGLAG (LD_LBFGS) LRCOVTYPE                OK Success 7.605s (first
 7.673s, compile 0.000s, decode 9.467s)
  NLopt LD_SLSQP     LRCOVTYPE                OK Success 3.776s (first 3.83
9s, compile 0.000s, decode 9.515s)
  NLopt LN_BOBYQA    LRCOVTYPE                OK MaxIters 8.617s (first 8.6
15s, compile 0.000s, decode 9.997s)
  ConjugateGradient  LRCOVTYPE                OK Failure 20.104s (first 20.
104s, compile 0.000s, decode 9.550s)
  Newton             LRCOVTYPE                OK Success 9.810s (first 9.95
1s, compile 0.000s, decode 9.437s)
  NewtonTrustRegion  LRCOVTYPE                OK Success 20.007s (first 20.
007s, compile 0.000s, decode 9.411s)
  ParticleSwarm      LRCOVTYPE                OK Failure 21.089s (first 21.
089s, compile 0.000s, decode 9.365s)
  SimulatedAnnealing LRCOVTYPE                OK Failure 20.031s (first 20.
031s, compile 0.000s, decode 9.405s)
  AdamW              LRCOVTYPE                OK Default 22.110s (first 22.
110s, compile 0.000s, decode 9.703s)
  RMSProp            LRCOVTYPE                OK Default 23.621s (first 23.
621s, compile 0.000s, decode 9.440s)
  Ipopt              LUKSAN14LS               OK Success 0.072s (first 0.07
3s, compile 0.000s, decode 0.112s)
  MadNLP             LUKSAN14LS               OK Success 0.220s (first 0.22
2s, compile 0.000s, decode 0.108s)
  NLopt LD_LBFGS     LUKSAN14LS               OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.113s)
  BFGS               LUKSAN14LS               OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.125s)
  LBFGS              LUKSAN14LS               OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.120s)
  NelderMead         LUKSAN14LS               OK MaxIters 0.003s (first 0.0
03s, compile 0.000s, decode 0.111s)
  Adam               LUKSAN14LS               OK Default 0.009s (first 0.00
5s, compile 0.000s, decode 0.112s)
  PolyOpt            LUKSAN14LS               OK Success 0.006s (first 0.00
6s, compile 0.000s, decode 0.118s)
  LBFGSB             LUKSAN14LS                    From worker 2:	 [rerun s
kipped: first run ended with MaxIters] [rerun skipped: first run ended with
 Failure] [rerun skipped: first run ended with Success] [rerun skipped: fir
st run ended with Failure] [rerun skipped: first run ended with Failure] [r
erun skipped: first run ended with Default] [rerun skipped: first run ended
 with Default]┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.121s)
  NLopt AUGLAG (LD_LBFGS) LUKSAN14LS               OK Success 0.002s (first
 0.002s, compile 0.000s, decode 0.120s)
  NLopt LD_SLSQP     LUKSAN14LS               OK Success 0.087s (first 0.09
2s, compile 0.000s, decode 0.123s)
  NLopt LN_BOBYQA    LUKSAN14LS               OK MaxIters 0.182s (first 0.1
82s, compile 0.000s, decode 0.108s)
  ConjugateGradient  LUKSAN14LS               OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.109s)
  Newton             LUKSAN14LS               OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.114s)
  NewtonTrustRegion  LUKSAN14LS               OK Success 0.014s (first 0.01
0s, compile 0.000s, decode 0.121s)
  ParticleSwarm      LUKSAN14LS               OK MaxIters 0.107s (first 0.1
16s, compile 0.000s, decode 0.121s)
  SimulatedAnnealing LUKSAN14LS               OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.111s)
  AdamW              LUKSAN14LS               OK Default 0.005s (first 0.00
5s, compile 0.000s, decode 0.108s)
  RMSProp            LUKSAN14LS               OK Default 0.009s (first 0.00
4s, compile 0.000s, decode 0.110s)
  Ipopt              LUKSAN21LS               OK MaxIters 0.537s (first 0.5
42s, compile 0.000s, decode 0.127s)
  MadNLP             LUKSAN21LS               OK Success 1.049s (first 1.05
7s, compile 0.000s, decode 0.112s)
  NLopt LD_LBFGS     LUKSAN21LS               OK Success 0.005s (first 0.00
6s, compile 0.000s, decode 0.111s)
  BFGS               LUKSAN21LS               OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.110s)
  LBFGS              LUKSAN21LS               OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.123s)
  NelderMead         LUKSAN21LS               OK MaxIters 0.004s (first 0.0
04s, compile 0.000s, decode 0.122s)
  Adam               LUKSAN21LS               OK Default 0.005s (first 0.00
5s, compile 0.000s, decode 0.121s)
  PolyOpt            LUKSAN21LS               OK Success 0.006s (first 0.01
1s, compile 0.000s, decode 0.123s)
  LBFGSB             LUKSAN21LS                    From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.006s (first 0.007s, compile 0.000s, decode 0.123s)
  NLopt AUGLAG (LD_LBFGS) LUKSAN21LS               OK Success 0.006s (first
 0.006s, compile 0.000s, decode 0.123s)
  NLopt LD_SLSQP     LUKSAN21LS               OK Success 0.094s (first 0.09
9s, compile 0.000s, decode 0.123s)
  NLopt LN_BOBYQA    LUKSAN21LS               OK MaxIters 0.227s (first 0.2
28s, compile 0.000s, decode 0.111s)
  ConjugateGradient  LUKSAN21LS               OK MaxIters 0.003s (first 0.0
03s, compile 0.000s, decode 0.110s)
  Newton             LUKSAN21LS               OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.113s)
  NewtonTrustRegion  LUKSAN21LS               OK Success 0.011s (first 0.01
6s, compile 0.000s, decode 0.111s)
  ParticleSwarm      LUKSAN21LS               OK MaxIters 0.094s (first 0.1
01s, compile 0.000s, decode 0.124s)
  SimulatedAnnealing LUKSAN21LS               OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.110s)
  AdamW              LUKSAN21LS               OK Default 0.005s (first 0.00
5s, compile 0.000s, decode 0.122s)
  RMSProp            LUKSAN21LS               OK Default 0.004s (first 0.00
5s, compile 0.000s, decode 0.121s)
  Ipopt              METHANL8LS               OK MaxIters 0.345s (first 0.3
53s, compile 0.000s, decode 0.158s)
  MadNLP             METHANL8LS               OK MaxIters 0.627s (first 0.6
36s, compile 0.000s, decode 0.138s)
  NLopt LD_LBFGS     METHANL8LS               OK MaxIters 0.009s (first 0.0
09s, compile 0.000s, decode 0.139s)
  BFGS               METHANL8LS               OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.137s)
  LBFGS              METHANL8LS               OK MaxIters 0.004s (first 0.0
04s, compile 0.000s, decode 0.144s)
  NelderMead         METHANL8LS               OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.152s)
  Adam               METHANL8LS               OK Default 0.005s (first 0.00
5s, compile 0.000s, decode 0.154s)
  PolyOpt            METHANL8LS               OK Success 0.006s (first 0.00
7s, compile 0.000s, decode 0.141s)
  LBFGSB             METHANL8LS                    From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK MaxIters 0.009s (first 0.009s, compile 0.000s, decode 0.138s)
  NLopt AUGLAG (LD_LBFGS) METHANL8LS               OK MaxIters 0.009s (firs
t 0.009s, compile 0.000s, decode 0.136s)
  NLopt LD_SLSQP     METHANL8LS               OK Success 0.008s (first 0.00
8s, compile 0.000s, decode 0.138s)
  NLopt LN_BOBYQA    METHANL8LS               OK MaxIters 0.023s (first 0.0
23s, compile 0.000s, decode 0.141s)
  ConjugateGradient  METHANL8LS               OK MaxIters 0.004s (first 0.0
05s, compile 0.000s, decode 0.138s)
  Newton             METHANL8LS               OK Success 0.005s (first 0.01
0s, compile 0.000s, decode 0.135s)
  NewtonTrustRegion  METHANL8LS               OK Success 0.008s (first 0.00
7s, compile 0.000s, decode 0.143s)
  ParticleSwarm      METHANL8LS               OK MaxIters 0.030s (first 0.0
30s, compile 0.000s, decode 0.140s)
  SimulatedAnnealing METHANL8LS               OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.136s)
  AdamW              METHANL8LS               OK Default 0.004s (first 0.00
4s, compile 0.000s, decode 0.137s)
  RMSProp            METHANL8LS               OK Default 0.004s (first 0.00
4s, compile 0.000s, decode 0.153s)
  Ipopt              TOINTGOR                 OK Success 0.053s (first 0.06
1s, compile 0.000s, decode 0.115s)
  MadNLP             TOINTGOR                 OK Success 0.086s (first 0.08
8s, compile 0.000s, decode 0.114s)
  NLopt LD_LBFGS     TOINTGOR                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.102s)
  BFGS               TOINTGOR                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.115s)
  LBFGS              TOINTGOR                 OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.115s)
  NelderMead         TOINTGOR                 OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.113s)
  Adam               TOINTGOR                 OK Default 0.003s (first 0.00
4s, compile 0.000s, decode 0.106s)
  PolyOpt            TOINTGOR                 OK Success 0.005s (first 0.01
0s, compile 0.000s, decode 0.102s)
  LBFGSB             TOINTGOR                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.126s)
  NLopt AUGLAG (LD_LBFGS) TOINTGOR                 OK Success 0.001s (first
 0.001s, compile 0.000s, decode 0.127s)
  NLopt LD_SLSQP     TOINTGOR                 OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.103s)
  NLopt LN_BOBYQA    TOINTGOR                 OK MaxIters 0.061s (first 0.0
61s, compile 0.000s, decode 0.110s)
  ConjugateGradient  TOINTGOR                 OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.103s)
  Newton             TOINTGOR                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.107s)
  NewtonTrustRegion  TOINTGOR                 OK Success 0.027s (first 0.03
0s, compile 0.000s, decode 0.104s)
  ParticleSwarm      TOINTGOR                 OK MaxIters 0.040s (first 0.0
39s, compile 0.000s, decode 0.103s)
  SimulatedAnnealing TOINTGOR                 OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.108s)
  AdamW              TOINTGOR                 OK Default 0.004s (first 0.00
4s, compile 0.000s, decode 0.103s)
  RMSProp            TOINTGOR                 OK Default 0.003s (first 0.00
3s, compile 0.000s, decode 0.102s)
  Ipopt              WATSON                   OK Success 0.274s (first 0.29
2s, compile 0.000s, decode 0.157s)
  MadNLP             WATSON                   OK MaxIters 0.444s (first 0.4
68s, compile 0.000s, decode 0.157s)
  NLopt LD_LBFGS     WATSON                   OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.148s)
  BFGS               WATSON                   OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.152s)
  LBFGS              WATSON                   OK Success 0.001s (first 0.00
2s, compile 0.000s, decode 0.162s)
  NelderMead         WATSON                   OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.162s)
  Adam               WATSON                   OK Default 0.004s (first 0.00
4s, compile 0.000s, decode 0.163s)
  PolyOpt            WATSON                   OK Success 0.004s (first 0.00
5s, compile 0.000s, decode 0.163s)
  LBFGSB             WATSON                        From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.162s)
  NLopt AUGLAG (LD_LBFGS) WATSON                   OK Success 0.001s (first
 0.001s, compile 0.000s, decode 0.164s)
  NLopt LD_SLSQP     WATSON                   OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.164s)
  NLopt LN_BOBYQA    WATSON                   OK MaxIters 0.006s (first 0.0
06s, compile 0.000s, decode 0.164s)
  ConjugateGradient  WATSON                   OK MaxIters 0.003s (first 0.0
03s, compile 0.000s, decode 0.165s)
  Newton             WATSON                   OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.159s)
  NewtonTrustRegion  WATSON                   OK MaxIters 0.031s (first 0.0
33s, compile 0.000s, decode 0.164s)
  ParticleSwarm      WATSON                   OK MaxIters 0.006s (first 0.0
07s, compile 0.000s, decode 0.156s)
  SimulatedAnnealing WATSON                   OK MaxIters 0.001s (first 0.0
01s, compile 0.000s, decode 0.158s)
  AdamW              WATSON                   OK Default 0.004s (first 0.00
4s, compile 0.000s, decode 0.161s)
  RMSProp            WATSON                   OK Default 0.003s (first 0.00
4s, compile 0.000s, decode 0.164s)
  Ipopt              10FOLDTRLS               OK MaxIters 3.044s (first 3.0
33s, compile 0.000s, decode 0.503s)
  MadNLP             10FOLDTRLS               OK Success 0.056s (first 0.05
9s, compile 0.000s, decode 0.495s)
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
  BFGS               10FOLDTRLS               OK Failure 0.177s (first 0.11
9s, compile 0.000s, decode 0.489s)
  LBFGS              10FOLDTRLS               OK Failure 0.115s (first 0.21
7s, compile 0.006s, decode 0.492s)
  NelderMead         10FOLDTRLS               OK MaxIters 0.463s (first 0.4
83s, compile 0.000s, decode 0.494s)
  Adam               10FOLDTRLS               OK Default 0.357s (first 0.36
2s, compile 0.000s, decode 0.489s)
  PolyOpt            10FOLDTRLS               OK MaxIters 2.034s (first 2.1
67s, compile 0.000s, decode 0.499s)
  LBFGSB             10FOLDTRLS                    From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Unstable 0.103s (first 0.104s, compile 0.000s, decode 0.490s)
  NLopt AUGLAG (LD_LBFGS) 10FOLDTRLS                    From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.006s (first 0.007s, compile 0.000s, decode 0.493s)
  NLopt LD_SLSQP     10FOLDTRLS               OK MaxIters 1.698s (first 1.6
95s, compile 0.000s, decode 0.490s)
  NLopt LN_BOBYQA    10FOLDTRLS               OK MaxIters 0.218s (first 0.2
22s, compile 0.000s, decode 0.544s)
  ConjugateGradient  10FOLDTRLS               OK Failure 0.061s (first 0.05
5s, compile 0.000s, decode 0.574s)
  Newton             10FOLDTRLS               OK Failure 0.164s (first 0.02
3s, compile 0.000s, decode 0.545s)
  NewtonTrustRegion  10FOLDTRLS               OK Failure 20.066s (first 20.
066s, compile 0.000s, decode 0.516s)
  ParticleSwarm      10FOLDTRLS               OK Failure 20.297s (first 20.
297s, compile 0.000s, decode 0.496s)
  SimulatedAnnealing 10FOLDTRLS               OK MaxIters 0.297s (first 0.2
98s, compile 0.000s, decode 0.501s)
  AdamW              10FOLDTRLS               OK Default 0.354s (first 0.36
2s, compile 0.000s, decode 0.492s)
  RMSProp            10FOLDTRLS               OK Default 0.349s (first 0.35
0s, compile 0.000s, decode 0.501s)
  Ipopt              ARGLINC                  OK Success 0.003s (first 0.00
4s, compile 0.000s, decode 0.215s)
  MadNLP             ARGLINC                  OK Success 0.002s (first 0.00
3s, compile 0.000s, decode 0.215s)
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
 OK Failure 0.001s (first 0.002s, compile 0.000s, decode 0.215s)
  BFGS               ARGLINC                  OK MaxIters 0.157s (first 0.1
58s, compile 0.000s, decode 0.216s)
  LBFGS              ARGLINC                  OK MaxIters 0.177s (first 0.1
76s, compile 0.000s, decode 0.213s)
  NelderMead         ARGLINC                  OK MaxIters 0.063s (first 0.0
63s, compile 0.000s, decode 0.214s)
  Adam               ARGLINC                  OK Default 0.089s (first 0.09
4s, compile 0.000s, decode 0.213s)
  PolyOpt            ARGLINC                  OK Success 0.116s (first 0.11
3s, compile 0.000s, decode 0.212s)
  LBFGSB             ARGLINC                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.219s)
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
7s, compile 0.000s, decode 0.212s)
  NLopt LN_BOBYQA    ARGLINC                  OK MaxIters 0.607s (first 0.6
05s, compile 0.000s, decode 0.238s)
  ConjugateGradient  ARGLINC                  OK Failure 0.010s (first 0.01
1s, compile 0.000s, decode 0.216s)
  Newton             ARGLINC                  OK Failure 20.072s (first 20.
072s, compile 0.000s, decode 0.234s)
  NewtonTrustRegion  ARGLINC                  OK Failure 20.075s (first 20.
075s, compile 0.000s, decode 0.214s)
  ParticleSwarm      ARGLINC                  OK MaxIters 5.717s (first 5.7
37s, compile 0.000s, decode 0.216s)
  SimulatedAnnealing ARGLINC                  OK MaxIters 0.054s (first 0.0
54s, compile 0.000s, decode 0.216s)
  AdamW              ARGLINC                  OK Default 0.091s (first 0.09
1s, compile 0.000s, decode 0.217s)
  RMSProp            ARGLINC                  OK Default 0.090s (first 0.09
4s, compile 0.000s, decode 0.216s)
  Ipopt              BROWNAL                  OK Success 0.007s (first 0.00
8s, compile 0.000s, decode 0.187s)
  MadNLP             BROWNAL                  OK Success 0.004s (first 0.00
5s, compile 0.000s, decode 0.188s)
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
 OK Failure 0.001s (first 0.001s, compile 0.000s, decode 0.191s)
  BFGS               BROWNAL                  OK Success 0.003s (first 0.00
4s, compile 0.000s, decode 0.193s)
  LBFGS              BROWNAL                  OK Success 0.003s (first 0.00
4s, compile 0.000s, decode 0.213s)
  NelderMead         BROWNAL                  OK MaxIters 0.022s (first 0.0
22s, compile 0.000s, decode 0.213s)
  Adam               BROWNAL                  OK Default 0.045s (first 0.05
0s, compile 0.000s, decode 0.188s)
  PolyOpt            BROWNAL                  OK Success 0.063s (first 0.06
0s, compile 0.000s, decode 0.188s)
  LBFGSB             BROWNAL                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.187s)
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
  NLopt LD_SLSQP     BROWNAL                  OK Success 0.271s (first 0.27
3s, compile 0.000s, decode 0.192s)
  NLopt LN_BOBYQA    BROWNAL                  OK MaxIters 0.608s (first 0.6
04s, compile 0.000s, decode 0.188s)
  ConjugateGradient  BROWNAL                  OK MaxIters 0.104s (first 0.1
05s, compile 0.000s, decode 0.191s)
  Newton             BROWNAL                  OK Success 0.330s (first 0.34
0s, compile 0.000s, decode 0.189s)
  NewtonTrustRegion  BROWNAL                  OK Success 0.128s (first 0.13
8s, compile 0.000s, decode 0.194s)
  ParticleSwarm      BROWNAL                  OK MaxIters 2.975s (first 2.9
81s, compile 0.000s, decode 0.188s)
  SimulatedAnnealing BROWNAL                  OK MaxIters 0.033s (first 0.0
35s, compile 0.000s, decode 0.203s)
  AdamW              BROWNAL                  OK Default 0.045s (first 0.05
0s, compile 0.000s, decode 0.191s)
  RMSProp            BROWNAL                  OK Default 0.046s (first 0.04
6s, compile 0.000s, decode 0.189s)
  Ipopt              EXTROSNB                 OK Success 0.310s (first 0.31
5s, compile 0.000s, decode 0.115s)
  MadNLP             EXTROSNB                 OK Success 0.152s (first 0.15
3s, compile 0.000s, decode 0.113s)
  NLopt LD_LBFGS     EXTROSNB                 OK Success 0.002s (first 0.00
3s, compile 0.000s, decode 0.114s)
  BFGS               EXTROSNB                 OK MaxIters 0.341s (first 0.2
87s, compile 0.000s, decode 0.118s)
  LBFGS              EXTROSNB                 OK MaxIters 0.030s (first 0.0
28s, compile 0.000s, decode 0.111s)
  NelderMead         EXTROSNB                 OK MaxIters 0.090s (first 0.1
02s, compile 0.000s, decode 0.112s)
  Adam               EXTROSNB                 OK Default 0.026s (first 0.02
1s, compile 0.000s, decode 0.112s)
  PolyOpt            EXTROSNB                 OK MaxIters 0.255s (first 0.2
59s, compile 0.000s, decode 0.116s)
  LBFGSB             EXTROSNB                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.028s (first 0.028s, compile 0.000s, decode 0.116s)
  NLopt AUGLAG (LD_LBFGS) EXTROSNB                 OK Success 0.004s (first
 0.004s, compile 0.000s, decode 0.117s)
  NLopt LD_SLSQP     EXTROSNB                 OK MaxTime 20.369s (first 20.
369s, compile 0.000s, decode 0.119s)
  NLopt LN_BOBYQA    EXTROSNB                 OK MaxIters 0.009s (first 0.0
11s, compile 0.000s, decode 0.119s)
  ConjugateGradient  EXTROSNB                 OK MaxIters 0.022s (first 0.0
23s, compile 0.000s, decode 0.114s)
  Newton             EXTROSNB                 OK MaxIters 4.926s (first 4.9
03s, compile 0.000s, decode 0.113s)
  NewtonTrustRegion  EXTROSNB                 OK Failure 20.049s (first 20.
049s, compile 0.000s, decode 0.114s)
  ParticleSwarm      EXTROSNB                 OK MaxIters 14.639s (first 14
.701s, compile 0.000s, decode 0.123s)
  SimulatedAnnealing EXTROSNB                 OK MaxIters 0.010s (first 0.0
08s, compile 0.000s, decode 0.115s)
  AdamW              EXTROSNB                 OK Default 0.063s (first 0.02
2s, compile 0.000s, decode 0.116s)
  RMSProp            EXTROSNB                 OK Default 0.019s (first 0.11
2s, compile 0.000s, decode 0.114s)
  Ipopt              GENROSE                  OK MaxIters 1.791s (first 1.7
79s, compile 0.000s, decode 0.120s)
  MadNLP             GENROSE                  OK MaxIters 4.209s (first 4.1
99s, compile 0.000s, decode 0.114s)
  NLopt LD_LBFGS     GENROSE                  OK MaxIters 0.353s (first 0.3
54s, compile 0.000s, decode 0.115s)
  BFGS               GENROSE                  OK MaxIters 0.083s (first 0.0
86s, compile 0.000s, decode 0.112s)
  LBFGS              GENROSE                  OK MaxIters 0.016s (first 0.0
16s, compile 0.000s, decode 0.110s)
  NelderMead         GENROSE                  OK MaxIters 0.030s (first 0.0
30s, compile 0.000s, decode 0.112s)
  Adam               GENROSE                  OK Default 0.015s (first 0.02
1s, compile 0.000s, decode 0.121s)
  PolyOpt            GENROSE                  OK Success 0.075s (first 0.08
3s, compile 0.000s, decode 0.115s)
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
t 0.354s, compile 0.000s, decode 0.109s)
  NLopt LD_SLSQP     GENROSE                  OK MaxIters 13.425s (first 13
.447s, compile 0.000s, decode 0.138s)
  NLopt LN_BOBYQA    GENROSE                  OK MaxIters 0.004s (first 0.0
05s, compile 0.000s, decode 0.115s)
  ConjugateGradient  GENROSE                  OK MaxIters 0.015s (first 0.0
16s, compile 0.000s, decode 0.110s)
  Newton             GENROSE                  OK Success 0.552s (first 0.53
8s, compile 0.000s, decode 0.110s)
  NewtonTrustRegion  GENROSE                  OK Success 9.301s (first 9.72
6s, compile 0.000s, decode 0.113s)
  ParticleSwarm      GENROSE                  OK MaxIters 3.173s (first 3.1
57s, compile 0.000s, decode 0.115s)
  SimulatedAnnealing GENROSE                  OK MaxIters 0.005s (first 0.0
05s, compile 0.000s, decode 0.114s)
  AdamW              GENROSE                  OK Default 0.015s (first 0.01
8s, compile 0.000s, decode 0.111s)
  RMSProp            GENROSE                  OK Default 0.013s (first 0.01
8s, compile 0.000s, decode 0.118s)
  Ipopt              LRA9A                    OK Success 0.183s (first 0.18
5s, compile 0.000s, decode 0.609s)
  MadNLP             LRA9A                    OK Success 0.272s (first 0.27
4s, compile 0.000s, decode 0.620s)
  NLopt LD_LBFGS     LRA9A                    OK Success 0.062s (first 0.06
3s, compile 0.000s, decode 0.597s)
  BFGS               LRA9A                    OK Success 0.250s (first 0.25
1s, compile 0.000s, decode 0.590s)
  LBFGS              LRA9A                    OK Success 0.116s (first 0.11
7s, compile 0.000s, decode 0.603s)
  NelderMead         LRA9A                    OK MaxIters 0.631s (first 0.6
31s, compile 0.000s, decode 0.620s)
  Adam               LRA9A                    OK Default 1.006s (first 1.01
7s, compile 0.000s, decode 0.591s)
  PolyOpt            LRA9A                    OK Success 1.496s (first 1.50
1s, compile 0.000s, decode 0.594s)
  LBFGSB             LRA9A                         From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.087s (first 0.088s, compile 0.000s, decode 0.606s)
  NLopt AUGLAG (LD_LBFGS) LRA9A                    OK Success 0.075s (first
 0.074s, compile 0.000s, decode 0.624s)
  NLopt LD_SLSQP     LRA9A                    OK Success 0.273s (first 0.27
2s, compile 0.000s, decode 0.631s)
  NLopt LN_BOBYQA    LRA9A                    OK MaxIters 0.792s (first 0.7
92s, compile 0.000s, decode 0.652s)
  ConjugateGradient  LRA9A                    OK Success 0.220s (first 0.22
5s, compile 0.000s, decode 0.631s)
  Newton             LRA9A                    OK Success 1.086s (first 1.18
9s, compile 0.000s, decode 0.619s)
  NewtonTrustRegion  LRA9A                    OK Success 0.181s (first 0.18
1s, compile 0.000s, decode 0.618s)
  ParticleSwarm      LRA9A                    OK Failure 20.087s (first 20.
087s, compile 0.000s, decode 0.879s)
  SimulatedAnnealing LRA9A                    OK MaxIters 1.104s (first 1.1
22s, compile 0.000s, decode 0.645s)
  AdamW              LRA9A                    OK Default 1.504s (first 1.64
7s, compile 0.000s, decode 1.025s)
  RMSProp            LRA9A                    OK Default 1.037s (first 1.32
8s, compile 0.000s, decode 0.621s)
  Ipopt              LRW8A                    OK MaxIters 7.312s (first 7.3
07s, compile 0.000s, decode 0.806s)
  MadNLP             LRW8A                    OK Success 5.984s (first 5.99
9s, compile 0.000s, decode 0.803s)
  NLopt LD_LBFGS     LRW8A                    OK Success 0.117s (first 0.11
9s, compile 0.000s, decode 0.796s)
  BFGS               LRW8A                    OK Success 0.397s (first 0.39
9s, compile 0.000s, decode 0.794s)
  LBFGS              LRW8A                    OK Success 0.170s (first 0.17
3s, compile 0.000s, decode 0.800s)
  NelderMead         LRW8A                    OK MaxIters 1.367s (first 1.3
73s, compile 0.000s, decode 0.805s)
  Adam               LRW8A                    OK Default 2.122s (first 2.17
0s, compile 0.000s, decode 0.799s)
  PolyOpt            LRW8A                    OK Success 2.838s (first 2.92
4s, compile 0.000s, decode 0.801s)
  LBFGSB             LRW8A                         From worker 2:	 [rerun s
kipped: first run ended with Failure]┌ Info: Verbosity toggle: unsupported_
kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.138s (first 0.139s, compile 0.000s, decode 0.795s)
  NLopt AUGLAG (LD_LBFGS) LRW8A                    OK Success 0.144s (first
 0.147s, compile 0.000s, decode 0.796s)
  NLopt LD_SLSQP     LRW8A                    OK Success 1.619s (first 1.62
1s, compile 0.000s, decode 0.799s)
  NLopt LN_BOBYQA    LRW8A                    OK MaxIters 1.722s (first 1.7
23s, compile 0.000s, decode 0.799s)
  ConjugateGradient  LRW8A                    OK Success 0.145s (first 0.14
7s, compile 0.000s, decode 0.793s)
  Newton             LRW8A                    OK Success 3.197s (first 3.24
7s, compile 0.000s, decode 0.796s)
  NewtonTrustRegion  LRW8A                    OK Success 0.690s (first 0.70
6s, compile 0.000s, decode 0.805s)
  ParticleSwarm      LRW8A                    OK Failure 20.355s (first 20.
355s, compile 0.000s, decode 0.793s)
  SimulatedAnnealing LRW8A                    OK MaxIters 1.883s (first 1.8
84s, compile 0.000s, decode 0.799s)
  AdamW              LRW8A                    OK Default 2.108s (first 2.12
2s, compile 0.000s, decode 0.799s)
  RMSProp            LRW8A                    OK Default 2.118s (first 2.11
3s, compile 0.000s, decode 0.799s)
  Ipopt              OSCIPATH                 OK Success 0.014s (first 0.01
5s, compile 0.000s, decode 0.114s)
  MadNLP             OSCIPATH                 OK Success 0.071s (first 0.07
6s, compile 0.000s, decode 0.112s)
  NLopt LD_LBFGS     OSCIPATH                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.113s)
  BFGS               OSCIPATH                 OK Success 0.006s (first 0.00
3s, compile 0.000s, decode 0.123s)
  LBFGS              OSCIPATH                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.125s)
  NelderMead         OSCIPATH                 OK MaxIters 0.035s (first 0.0
34s, compile 0.000s, decode 0.118s)
  Adam               OSCIPATH                 OK Default 0.016s (first 0.01
3s, compile 0.000s, decode 0.126s)
  PolyOpt            OSCIPATH                 OK Success 0.020s (first 0.02
1s, compile 0.000s, decode 0.125s)
  LBFGSB             OSCIPATH                      From worker 2:	 [rerun s
kipped: first run ended with Failure]┌ Info: Verbosity toggle: unsupported_
kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.126s)
  NLopt AUGLAG (LD_LBFGS) OSCIPATH                 OK Success 0.000s (first
 0.000s, compile 0.000s, decode 0.123s)
  NLopt LD_SLSQP     OSCIPATH                 OK Success 0.242s (first 0.25
0s, compile 0.000s, decode 0.124s)
  NLopt LN_BOBYQA    OSCIPATH                 OK MaxIters 0.004s (first 0.0
05s, compile 0.000s, decode 0.113s)
  ConjugateGradient  OSCIPATH                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.126s)
  Newton             OSCIPATH                 OK Success 0.005s (first 0.00
2s, compile 0.000s, decode 0.124s)
  NewtonTrustRegion  OSCIPATH                 OK Success 0.040s (first 0.03
7s, compile 0.000s, decode 0.124s)
  ParticleSwarm      OSCIPATH                 OK MaxIters 2.855s (first 3.0
09s, compile 0.000s, decode 0.124s)
  SimulatedAnnealing OSCIPATH                 OK MaxIters 0.004s (first 0.0
04s, compile 0.000s, decode 0.115s)
  AdamW              OSCIPATH                 OK Default 0.012s (first 0.01
2s, compile 0.000s, decode 0.113s)
  RMSProp            OSCIPATH                 OK Default 0.010s (first 0.01
5s, compile 0.000s, decode 0.113s)
  Ipopt              PENALTY2                 OK Success 0.107s (first 0.11
1s, compile 0.000s, decode 0.130s)
  MadNLP             PENALTY2                 OK Infeasible 0.259s (first 0
.255s, compile 0.000s, decode 0.117s)
  NLopt LD_LBFGS     PENALTY2                      From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.001s, compile 0.000s, decode 0.115s)
  BFGS               PENALTY2                 OK Success 0.036s (first 0.03
6s, compile 0.000s, decode 0.117s)
  LBFGS              PENALTY2                 OK Success 0.001s (first 0.00
2s, compile 0.000s, decode 0.116s)
  NelderMead         PENALTY2                 OK MaxIters 0.009s (first 0.0
09s, compile 0.000s, decode 0.117s)
  Adam               PENALTY2                 OK Default 0.012s (first 0.01
2s, compile 0.000s, decode 0.116s)
  PolyOpt            PENALTY2                 OK Success 0.015s (first 0.02
0s, compile 0.000s, decode 0.125s)
  LBFGSB             PENALTY2                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.127s)
  NLopt AUGLAG (LD_LBFGS) PENALTY2                      From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.001s, compile 0.000s, decode 0.127s)
  NLopt LD_SLSQP     PENALTY2                 OK Success 0.009s (first 0.00
9s, compile 0.000s, decode 0.129s)
  NLopt LN_BOBYQA    PENALTY2                 OK Success 0.007s (first 0.00
7s, compile 0.000s, decode 0.125s)
  ConjugateGradient  PENALTY2                 OK Success 0.002s (first 0.00
3s, compile 0.000s, decode 0.117s)
  Newton             PENALTY2                 OK Success 0.005s (first 0.00
9s, compile 0.000s, decode 0.115s)
  NewtonTrustRegion  PENALTY2                 OK Success 0.081s (first 0.08
3s, compile 0.000s, decode 0.114s)
  ParticleSwarm      PENALTY2                 OK MaxIters 0.770s (first 0.7
68s, compile 0.000s, decode 0.113s)
  SimulatedAnnealing PENALTY2                 OK MaxIters 0.006s (first 0.0
06s, compile 0.000s, decode 0.115s)
  AdamW              PENALTY2                 OK Default 0.012s (first 0.01
2s, compile 0.000s, decode 0.114s)
  RMSProp            PENALTY2                 OK Default 0.011s (first 0.01
6s, compile 0.000s, decode 0.127s)
  Ipopt              VARDIM                   OK Success 0.023s (first 0.02
6s, compile 0.000s, decode 0.117s)
  MadNLP             VARDIM                   OK Success 0.014s (first 0.01
4s, compile 0.000s, decode 0.113s)
  NLopt LD_LBFGS     VARDIM                        From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.001s, compile 0.000s, decode 0.113s)
  BFGS               VARDIM                   OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.112s)
  LBFGS              VARDIM                   OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.113s)
  NelderMead         VARDIM                   OK MaxIters 0.007s (first 0.0
06s, compile 0.000s, decode 0.113s)
  Adam               VARDIM                   OK Default 0.005s (first 0.01
0s, compile 0.000s, decode 0.113s)
  PolyOpt            VARDIM                   OK MaxIters 0.023s (first 0.0
19s, compile 0.000s, decode 0.114s)
  LBFGSB             VARDIM                        From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.103s)
  NLopt AUGLAG (LD_LBFGS) VARDIM                        From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.104s)
  NLopt LD_SLSQP     VARDIM                   OK Success 0.021s (first 0.02
0s, compile 0.000s, decode 0.101s)
  NLopt LN_BOBYQA    VARDIM                   OK MaxIters 0.597s (first 0.5
99s, compile 0.000s, decode 0.101s)
  ConjugateGradient  VARDIM                   OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.102s)
  Newton             VARDIM                   OK Failure 0.008s (first 0.00
5s, compile 0.000s, decode 0.101s)
  NewtonTrustRegion  VARDIM                   OK Success 0.034s (first 0.03
7s, compile 0.000s, decode 0.102s)
  ParticleSwarm      VARDIM                   OK MaxIters 0.336s (first 0.3
40s, compile 0.000s, decode 0.103s)
  SimulatedAnnealing VARDIM                   OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.101s)
  AdamW              VARDIM                   OK Default 0.005s (first 0.00
5s, compile 0.000s, decode 0.101s)
  RMSProp            VARDIM                   OK Default 0.005s (first 0.00
9s, compile 0.000s, decode 0.112s)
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
  Success: 267
  MaxIters: 157
  Default: 90
  Failure: 47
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
⌃ [3da002f7] ColorTypes v0.12.5
  [c3611d14] ColorVectorSpace v0.11.3
⌃ [5ae59095] Colors v0.13.4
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
⌃ [64ca27bc] FindFirstFunctions v3.4.2
  [6a86dc24] FiniteDiff v2.33.1
⌃ [53c48c17] FixedPointNumbers v0.8.6
  [1fa38f19] Format v1.3.7
  [f6369f11] ForwardDiff v1.5.1
  [a85aefff] FunctionMaps v0.1.2
  [069b7b12] FunctionWrappers v1.1.3
  [77dc65aa] FunctionWrappersWrappers v1.13.1
  [d9f16b24] Functors v0.5.5
  [46192b85] GPUArraysCore v0.2.2
⌃ [28b8d3ca] GR v0.73.30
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
⌃ [21706172] LazyJLLWrappers v1.2.7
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
⌃ [5959db7a] NonlinearSolveFirstOrder v2.11.4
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
⌅ [d2c73de3] GR_jll v0.73.30+0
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

