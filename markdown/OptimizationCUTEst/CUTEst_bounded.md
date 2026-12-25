---
author: "Prashant Andoriya"
title: "CUTEst Bounded Constrained Optimization.jl Benchmarks"
---


# CUTEst Bounded Constrained Optimization.jl Benchmarks

This benchmark runs constrained problems from the
[CUTEst](https://github.com/JuliaSmoothOptimizers/CUTEst.jl) test set through the
Optimization.jl interface using `OptimizationNLPModels`. Two candidate pools are used:

  - equality constrained: `CUTEst.select_sif_problems(min_con = 1, only_equ_con = true)`
  - inequality constrained: `CUTEst.select_sif_problems(min_con = 1, only_ineq_con = true)`

`min_con = 1` requires at least one general (linear or nonlinear) constraint,
`only_equ_con` keeps problems whose constraints are all equalities, and `only_ineq_con` keeps
problems with no equality constraints. The bounded page includes every problem with at least
one variable bound, including problems that also have free variables. The companion
`CUTEst_unbounded` page contains problems whose variables are all free, and
`CUTEst_box_bounded` covers variable bounds without general constraints.

All five CUTEst pages in this folder share the harness in `cutest_benchmark_utils.jl`,
which discovers applicable local solvers via `SciMLBenchmarkTools.default_catalog()` /
`benchmark_plan(..., LocalOptimization(...))` and provides the guarded `Distributed`
worker runner, warm-up, stratified problem selection, solution-quality verification,
Dolan–Moré performance profiles, and work-precision plots.

## Setup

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
selected and eligible counts are printed per bucket.

```julia
println("MAX_PROBLEMS_PER_CATEGORY = ", MAX_PROBLEMS_PER_CATEGORY)
println("MAX_NVAR = ", MAX_NVAR)
println("MAX_NCON = ", MAX_NCON)
println("SOLVE_MAXITERS = ", SOLVE_MAXITERS)
println("SOLVE_TIMEOUT_SECONDS = ", SOLVE_TIMEOUT_SECONDS)
println("KNOWN_BAD_PROBLEMS = ", join(sort(collect(keys(KNOWN_BAD_PROBLEMS))), ", "))

all_equality_candidates = collect(CUTEst.select_sif_problems(min_con = 1,
    only_equ_con = true, max_var = MAX_NVAR, max_con = MAX_NCON))
bounded_equality_candidates = collect(CUTEst.select_sif_problems(min_con = 1,
    only_equ_con = true, max_var = MAX_NVAR, max_con = MAX_NCON,
    custom_filter = p -> p["variables"]["free"] < p["variables"]["number"]))
free_equality_candidates = collect(CUTEst.select_sif_problems(min_con = 1,
    only_equ_con = true, only_free_var = true, max_var = MAX_NVAR, max_con = MAX_NCON))
assert_bounded_pool_coverage(all_equality_candidates, bounded_equality_candidates,
    free_equality_candidates, "Equality")

all_inequality_candidates = collect(CUTEst.select_sif_problems(min_con = 1,
    only_ineq_con = true, max_var = MAX_NVAR, max_con = MAX_NCON))
bounded_inequality_candidates = collect(CUTEst.select_sif_problems(min_con = 1,
    only_ineq_con = true, max_var = MAX_NVAR, max_con = MAX_NCON,
    custom_filter = p -> p["variables"]["free"] < p["variables"]["number"]))
free_inequality_candidates = collect(CUTEst.select_sif_problems(min_con = 1,
    only_ineq_con = true, only_free_var = true, max_var = MAX_NVAR, max_con = MAX_NCON))
assert_bounded_pool_coverage(all_inequality_candidates, bounded_inequality_candidates,
    free_inequality_candidates, "Inequality")

bounded_equality_problems = select_safe_problems(bounded_equality_candidates)
bounded_inequality_problems = select_safe_problems(bounded_inequality_candidates)

println("Selected bounded equality-constrained problems: ", length(bounded_equality_problems))
println(join(bounded_equality_problems, ", "))
println("Selected bounded inequality-constrained problems: ", length(bounded_inequality_problems))
println(join(bounded_inequality_problems, ", "))
```

```
MAX_PROBLEMS_PER_CATEGORY = 30
MAX_NVAR = 1000
MAX_NCON = 1000
SOLVE_MAXITERS = 1000
SOLVE_TIMEOUT_SECONDS = 60.0
KNOWN_BAD_PROBLEMS = 
Equality eligible candidates: all=350, bounded=156, free=194
Inequality eligible candidates: all=166, bounded=103, free=63
Selected 30 of 156 eligible problems (selected/eligible per bucket): 1-10 v
ars: 10/74, 11-100 vars: 10/44, 101-1000 vars: 10/38
Selected 30 of 103 eligible problems (selected/eligible per bucket): 1-10 v
ars: 11/83, 11-100 vars: 8/8, 101-1000 vars: 11/12
Selected bounded equality-constrained problems: 30
AIRCRFTA, HS107, HS54, HS81, LEVYMONE8, PALMER1NE, PALMER3NE, PALMER6ANE, P
FIT3, WEEDSNE, AVION2, DALLASS, DEGENLPB, DUAL4, HIMMELBJ, LEVYMONE, NYSTRO
M5, PORTFL2, ROBOT, WATER, ALJAZZAF, DALLASM, EIGMAXA, EIGMINB, INTEGREQ, R
EADING6, STEENBRB, STEENBRF, YORKNET, ZAMB2-9
Selected bounded inequality-constrained problems: 30
AVGASA, EQC, HS102, HS17, HS30, HS37, HS67, HS86, MATRIX2, SIMPLLPA, ZY2, A
IRPORT, DEMBO7, HIMMELBI, HS116, HS117, HS118, KISSING2, OPTPRLOC, CLEUVEN7
, HYDROELM, HYDROELS, LEUVEN7, PRIMAL1, PRIMAL2, PRIMALC1, PRIMALC2, PRIMAL
C5, PRIMALC8, SINROSNB
```





## Solvers

Constrained local solvers are discovered from `SciMLBenchmarkTools.default_catalog()` via
`discover_solvers(WARMUP_CONSTRAINED_PROBLEM; coverage = :recommended, include_derivative_free = true)`.
Because `OptimizationNLPModels` supplies objective gradient/Hessian and constraint
values/Jacobian (not constraint Hessians) `Ipopt` (`OptimizationIpopt.IpoptOptimizer`) uses
`hessian_approximation = "limited-memory"` and `MadNLP`
(`OptimizationMadNLP.MadNLPOptimizer`) uses `MadNLP.CompactLBFGS`.
`NLopt LD_SLSQP` and `NLopt AUGLAG (LD_LBFGS)` are retained with per-problem applicability
guards: `nlopt_constraint_form_ok` skips problems whose bounds are not `cons(x) <= 0` or
`cons(x) == 0` (since `OptimizationNLopt` ignores `lcons`/`ucons`), and SLSQP skips
problems with more equality constraints than variables. `LBFGSB` and `IPNewton`
are skipped during discovery on `ncon > 0` (see
`solver_category_skip_reason` in `cutest_benchmark_utils.jl`).

```julia
constrained_solvers = discover_solvers(
    WARMUP_CONSTRAINED_PROBLEM;
    coverage = :recommended,
    include_derivative_free = true,
)
```

```
[harness skip] LBFGSB: LBFGSB supports box bounds only and ignores genera
l constraints
  [harness skip] IPNewton: requires constraint Hessians (cons_h) not suppli
ed by OptimizationNLPModels
Catalog discovery on HS35 (coverage=recommended):
  Local convergence-based (4): Ipopt, MadNLP, NLopt AUGLAG (LD_LBFGS), NLop
t LD_SLSQP
  Excluded by SciMLBenchmarkTools (17):
    - NLopt LD_LBFGS: algorithm does not support nonlinear constraints
    - BFGS: algorithm does not support nonlinear constraints
    - LBFGS: algorithm does not support nonlinear constraints
    - NelderMead: algorithm does not support nonlinear constraints
    - Adam: stochastic solvers disabled on LocalOptimization profile
    - PolyOpt: algorithm does not support box bounds (lb/ub)
    - NLopt GN_CRS2_LM: global optimization solvers disabled on LocalOptimi
zation profile
    - NLopt GN_DIRECT: global optimization solvers disabled on LocalOptimiz
ation profile
    - NLopt LN_BOBYQA: algorithm does not support nonlinear constraints
    - ConjugateGradient: algorithm does not support nonlinear constraints
    - Newton: algorithm does not support nonlinear constraints
    - NewtonTrustRegion: algorithm does not support nonlinear constraints
    - ParticleSwarm: global optimization solvers disabled on LocalOptimizat
ion profile
    - SAMIN: global optimization solvers disabled on LocalOptimization prof
ile
    - SimulatedAnnealing: global optimization solvers disabled on LocalOpti
mization profile
    - AdamW: stochastic solvers disabled on LocalOptimization profile
    - RMSProp: stochastic solvers disabled on LocalOptimization profile
4-element Vector{String}:
 "Ipopt"
 "MadNLP"
 "NLopt AUGLAG (LD_LBFGS)"
 "NLopt LD_SLSQP"
```





## Run

Each (problem, solver) pair is solved in a guarded `Distributed` worker process after a
per-solver warm-up: the first solve measures wall-clock time including any remaining
compilation (`first_solve_secs`, `compile_secs`), and the second solve on a fresh
`OptimizationProblem` is the primary `secs` metric (skipped if the first run hit `MaxTime`
or exceeded `maxtime`). Rows record `solver_class`, return code, `status` (`OK`, `FAILED`,
`LOAD_FAILED`, `SKIPPED`, or `TIMEOUT`), `solver_reported_secs`, and solution-quality
measurements (`objective`, `grad_norm`, `cons_viol`). `run_benchmarks` errors if a category
is degenerate.

```julia
bounded_results = vcat(
    run_benchmarks("bounded equality constrained", bounded_equality_problems,
        constrained_solvers),
    run_benchmarks("bounded inequality constrained", bounded_inequality_problems,
        constrained_solvers),
)

display(bounded_results)
```

```
Hard timeout: 180.0s per solve (worker process)
      From worker 2:	[ Info: Using local problem directory: /home/fleet/.ju
lia/artifacts/447005f21c5764d18f6ace9915318fb802f6c548/optrove-sif-0b335a4b
1a3c
      From worker 2:	[ Info: Call set_mastsif() if you want to use the full
 SIF collection.
Benchmark worker 2 ready (startup 20.8s)

Warming up solvers (JIT), results are not benchmarked:
  Ipopt              ROSENBR                  OK Success first 5.221s compi
le 5.195s clean 0.016s (total 8.018s)
  MadNLP             ROSENBR                  OK Success first 10.285s comp
ile 10.275s clean 0.008s (total 10.514s)
  NLopt AUGLAG (LD_LBFGS) HS35                          From worker 2:	CUTE
st solve skipped for HS35 with NLopt AUGLAG (LD_LBFGS): constraint bounds a
re not of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passe
s to NLopt
 SKIPPED SKIPPED first 0.000s compile 0.000s clean 0.000s (total 0.502s)
  NLopt LD_SLSQP     HS35                          From worker 2:	CUTEst so
lve skipped for HS35 with NLopt LD_SLSQP: constraint bounds are not of the 
cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED first 0.000s compile 0.000s clean 0.000s (total 0.502s)

Running bounded equality constrained benchmarks
Problems: 30
Solvers: Ipopt, MadNLP, NLopt AUGLAG (LD_LBFGS), NLopt LD_SLSQP
Per-solve time cap: 60.0 s
  Ipopt              AIRCRFTA                 OK Success 0.002s (first 0.95
7s, compile 0.952s, decode 0.123s)
  MadNLP             AIRCRFTA                 OK Success 0.001s (first 8.63
2s, compile 8.630s, decode 0.118s)
  NLopt AUGLAG (LD_LBFGS) AIRCRFTA                 OK Success 0.000s (first
 1.739s, compile 1.729s, decode 0.118s)
  NLopt LD_SLSQP     AIRCRFTA                 OK Success 0.000s (first 0.16
1s, compile 0.160s, decode 0.119s)
  Ipopt              HS107                    OK Success 0.007s (first 0.00
8s, compile 0.000s, decode 0.144s)
  MadNLP             HS107                    OK Success 0.002s (first 4.87
1s, compile 4.867s, decode 0.144s)
  NLopt AUGLAG (LD_LBFGS) HS107                         From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.044s, compile 0.043s, decode 0.148s)
  NLopt LD_SLSQP     HS107                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.153s)
  Ipopt              HS54                     OK Success 0.045s (first 0.04
6s, compile 0.000s, decode 0.134s)
  MadNLP             HS54                     OK Infeasible 0.049s (first 0
.050s, compile 0.000s, decode 0.132s)
  NLopt AUGLAG (LD_LBFGS) HS54                          From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.001s (first 0.001s, compile 0.000s, decode 0.134s)
  NLopt LD_SLSQP     HS54                     OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.132s)
  Ipopt              HS81                     OK Success 0.003s (first 0.00
4s, compile 0.000s, decode 0.147s)
  MadNLP             HS81                     OK Success 0.001s (first 0.00
2s, compile 0.000s, decode 0.144s)
  NLopt AUGLAG (LD_LBFGS) HS81                     OK Success 0.001s (first
 0.002s, compile 0.000s, decode 0.144s)
  NLopt LD_SLSQP     HS81                     OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.142s)
  Ipopt              LEVYMONE8                OK Failure 0.001s (first 0.00
2s, compile 0.000s, decode 0.129s)
  MadNLP             LEVYMONE8                OK Infeasible 0.000s (first 0
.002s, compile 0.000s, decode 0.130s)
  NLopt AUGLAG (LD_LBFGS) LEVYMONE8                     From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.001s, compile 0.000s, decode 0.129s)
  NLopt LD_SLSQP     LEVYMONE8                     From worker 2:	CUTEst so
lve skipped for LEVYMONE8 with NLopt LD_SLSQP: SLSQP supports at most nvar 
equality constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.128s)
  Ipopt              PALMER1NE                OK Failure 0.001s (first 0.00
1s, compile 0.000s, decode 0.126s)
  MadNLP             PALMER1NE                OK Infeasible 0.000s (first 0
.000s, compile 0.000s, decode 0.127s)
  NLopt AUGLAG (LD_LBFGS) PALMER1NE                     From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.001s (first 0.002s, compile 0.000s, decode 0.127s)
  NLopt LD_SLSQP     PALMER1NE                     From worker 2:	CUTEst so
lve skipped for PALMER1NE with NLopt LD_SLSQP: SLSQP supports at most nvar 
equality constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.124s)
  Ipopt              PALMER3NE                OK Failure 0.001s (first 0.00
1s, compile 0.000s, decode 0.126s)
  MadNLP             PALMER3NE                OK Infeasible 0.000s (first 0
.000s, compile 0.000s, decode 0.124s)
  NLopt AUGLAG (LD_LBFGS) PALMER3NE                     From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.001s (first 0.001s, compile 0.000s, decode 0.125s)
  NLopt LD_SLSQP     PALMER3NE                     From worker 2:	CUTEst so
lve skipped for PALMER3NE with NLopt LD_SLSQP: SLSQP supports at most nvar 
equality constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.124s)
  Ipopt              PALMER6ANE               OK Failure 0.001s (first 0.00
1s, compile 0.000s, decode 0.121s)
  MadNLP             PALMER6ANE               OK Infeasible 0.000s (first 0
.000s, compile 0.000s, decode 0.122s)
  NLopt AUGLAG (LD_LBFGS) PALMER6ANE                    From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.003s (first 0.004s, compile 0.000s, decode 0.122s)
  NLopt LD_SLSQP     PALMER6ANE                    From worker 2:	CUTEst so
lve skipped for PALMER6ANE with NLopt LD_SLSQP: SLSQP supports at most nvar
 equality constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.121s)
  Ipopt              PFIT3                    OK Infeasible 0.045s (first 0
.047s, compile 0.000s, decode 0.161s)
  MadNLP             PFIT3                    OK MaxIters 0.146s (first 0.2
49s, compile 0.025s, decode 0.161s)
  NLopt AUGLAG (LD_LBFGS) PFIT3                    OK MaxIters 0.005s (firs
t 0.006s, compile 0.000s, decode 0.159s)
  NLopt LD_SLSQP     PFIT3                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.158s)
  Ipopt              WEEDSNE                  OK Failure 0.001s (first 0.00
1s, compile 0.000s, decode 0.127s)
  MadNLP             WEEDSNE                  OK Infeasible 0.000s (first 0
.000s, compile 0.000s, decode 0.127s)
  NLopt AUGLAG (LD_LBFGS) WEEDSNE                       From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.001s (first 0.001s, compile 0.000s, decode 0.129s)
  NLopt LD_SLSQP     WEEDSNE                       From worker 2:	CUTEst so
lve skipped for WEEDSNE with NLopt LD_SLSQP: SLSQP supports at most nvar eq
uality constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.127s)
  Ipopt              AVION2                   OK MaxIters 0.669s (first 0.6
62s, compile 0.000s, decode 0.195s)
  MadNLP             AVION2                   OK MaxIters 0.376s (first 0.4
83s, compile 0.000s, decode 0.197s)
  NLopt AUGLAG (LD_LBFGS) AVION2                   OK MaxIters 0.008s (firs
t 0.009s, compile 0.000s, decode 0.199s)
  NLopt LD_SLSQP     AVION2                   OK Success 0.004s (first 0.00
4s, compile 0.000s, decode 0.203s)
  Ipopt              DALLASS                  OK Success 0.040s (first 0.04
2s, compile 0.000s, decode 0.132s)
  MadNLP             DALLASS                  OK Success 0.018s (first 0.01
9s, compile 0.000s, decode 0.130s)
  NLopt AUGLAG (LD_LBFGS) DALLASS                  OK Success 0.018s (first
 0.027s, compile 0.000s, decode 0.131s)
  NLopt LD_SLSQP     DALLASS                  OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.134s)
  Ipopt              DEGENLPB                 OK Success 0.005s (first 0.00
6s, compile 0.000s, decode 0.107s)
  MadNLP             DEGENLPB                 OK Success 0.003s (first 0.00
4s, compile 0.000s, decode 0.105s)
  NLopt AUGLAG (LD_LBFGS) DEGENLPB                      From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.009s (first 0.002s, compile 0.000s, decode 0.104s)
  NLopt LD_SLSQP     DEGENLPB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.106s)
  Ipopt              DUAL4                    OK Success 0.059s (first 0.05
9s, compile 0.000s, decode 0.135s)
  MadNLP             DUAL4                    OK Success 0.026s (first 0.02
7s, compile 0.000s, decode 0.134s)
  NLopt AUGLAG (LD_LBFGS) DUAL4                         From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.001s (first 0.001s, compile 0.000s, decode 0.136s)
  NLopt LD_SLSQP     DUAL4                    OK Success 0.060s (first 0.06
0s, compile 0.000s, decode 0.134s)
  Ipopt              HIMMELBJ                 OK MaxIters 0.618s (first 0.6
16s, compile 0.000s, decode 0.168s)
  MadNLP             HIMMELBJ                 OK MaxIters 0.136s (first 0.1
32s, compile 0.000s, decode 0.167s)
  NLopt AUGLAG (LD_LBFGS) HIMMELBJ                      From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.168s)
  NLopt LD_SLSQP     HIMMELBJ                      From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.167s)
  Ipopt              LEVYMONE                 OK Failure 0.002s (first 0.00
3s, compile 0.000s, decode 0.132s)
  MadNLP             LEVYMONE                 OK Infeasible 0.001s (first 0
.002s, compile 0.000s, decode 0.131s)
  NLopt AUGLAG (LD_LBFGS) LEVYMONE                      From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.007s (first 0.013s, compile 0.000s, decode 0.130s)
  NLopt LD_SLSQP     LEVYMONE                      From worker 2:	CUTEst so
lve skipped for LEVYMONE with NLopt LD_SLSQP: SLSQP supports at most nvar e
quality constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.130s)
  Ipopt              NYSTROM5                 OK Failure 0.001s (first 0.00
1s, compile 0.000s, decode 0.189s)
  MadNLP             NYSTROM5                 OK Infeasible 0.000s (first 0
.001s, compile 0.000s, decode 0.186s)
  NLopt AUGLAG (LD_LBFGS) NYSTROM5                 OK Success 0.010s (first
 0.006s, compile 0.000s, decode 0.189s)
  NLopt LD_SLSQP     NYSTROM5                      From worker 2:	CUTEst so
lve skipped for NYSTROM5 with NLopt LD_SLSQP: SLSQP supports at most nvar e
quality constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.191s)
  Ipopt              PORTFL2                  OK Success 0.008s (first 0.00
9s, compile 0.000s, decode 0.118s)
  MadNLP             PORTFL2                  OK Success 0.005s (first 0.00
5s, compile 0.000s, decode 0.114s)
  NLopt AUGLAG (LD_LBFGS) PORTFL2                  OK Success 0.000s (first
 0.001s, compile 0.000s, decode 0.116s)
  NLopt LD_SLSQP     PORTFL2                  OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.115s)
  Ipopt              ROBOT                    OK Success 0.007s (first 0.00
8s, compile 0.000s, decode 0.127s)
  MadNLP             ROBOT                    OK Success 0.024s (first 0.04
9s, compile 0.025s, decode 0.127s)
  NLopt AUGLAG (LD_LBFGS) ROBOT                    OK Success 0.001s (first
 0.001s, compile 0.000s, decode 0.138s)
  NLopt LD_SLSQP     ROBOT                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.131s)
  Ipopt              WATER                    OK Success 0.020s (first 0.02
0s, compile 0.000s, decode 0.116s)
  MadNLP             WATER                    OK Success 0.014s (first 0.01
4s, compile 0.000s, decode 0.114s)
  NLopt AUGLAG (LD_LBFGS) WATER                    OK Success 0.004s (first
 0.004s, compile 0.000s, decode 0.116s)
  NLopt LD_SLSQP     WATER                    OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.113s)
  Ipopt              ALJAZZAF                 OK Success 0.638s (first 0.64
5s, compile 0.000s, decode 0.138s)
  MadNLP             ALJAZZAF                 OK Success 0.717s (first 0.55
5s, compile 0.000s, decode 0.134s)
  NLopt AUGLAG (LD_LBFGS) ALJAZZAF                      From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.001s (first 0.001s, compile 0.000s, decode 0.133s)
  NLopt LD_SLSQP     ALJAZZAF                 OK MaxTime 61.227s (first 61.
227s, compile 0.000s, decode 0.131s)
  Ipopt              DALLASM                  OK Success 1.660s (first 1.69
6s, compile 0.000s, decode 0.140s)
  MadNLP             DALLASM                  OK Success 0.097s (first 0.09
8s, compile 0.000s, decode 0.133s)
  NLopt AUGLAG (LD_LBFGS) DALLASM                  OK MaxIters 0.171s (firs
t 0.187s, compile 0.000s, decode 0.132s)
  NLopt LD_SLSQP     DALLASM                  OK Success 0.652s (first 0.65
4s, compile 0.000s, decode 0.132s)
  Ipopt              EIGMAXA                  OK Success 0.018s (first 0.01
9s, compile 0.000s, decode 0.147s)
  MadNLP             EIGMAXA                  OK Success 0.036s (first 0.03
6s, compile 0.000s, decode 0.145s)
  NLopt AUGLAG (LD_LBFGS) EIGMAXA                  OK Success 0.013s (first
 0.019s, compile 0.000s, decode 0.144s)
  NLopt LD_SLSQP     EIGMAXA                  OK Success 0.004s (first 0.00
4s, compile 0.000s, decode 0.145s)
  Ipopt              EIGMINB                  OK Success 0.011s (first 0.01
2s, compile 0.000s, decode 0.146s)
  MadNLP             EIGMINB                  OK Success 0.011s (first 0.01
8s, compile 0.000s, decode 0.145s)
  NLopt AUGLAG (LD_LBFGS) EIGMINB                  OK Success 0.013s (first
 0.016s, compile 0.000s, decode 0.145s)
  NLopt LD_SLSQP     EIGMINB                  OK Success 0.019s (first 0.01
7s, compile 0.000s, decode 0.146s)
  Ipopt              INTEGREQ                 OK Success 0.207s (first 0.21
9s, compile 0.000s, decode 0.478s)
  MadNLP             INTEGREQ                 OK Success 0.435s (first 0.43
5s, compile 0.000s, decode 0.473s)
  NLopt AUGLAG (LD_LBFGS) INTEGREQ                 OK Success 0.367s (first
 0.359s, compile 0.000s, decode 0.473s)
  NLopt LD_SLSQP     INTEGREQ                 OK Success 0.568s (first 0.57
0s, compile 0.000s, decode 0.483s)
  Ipopt              READING6                 OK Success 0.088s (first 0.09
0s, compile 0.000s, decode 0.137s)
  MadNLP             READING6                 OK Success 0.234s (first 0.41
5s, compile 0.000s, decode 0.136s)
  NLopt AUGLAG (LD_LBFGS) READING6                 OK MaxIters 0.048s (firs
t 0.049s, compile 0.000s, decode 0.134s)
  NLopt LD_SLSQP     READING6                 OK Success 0.411s (first 0.40
9s, compile 0.000s, decode 0.133s)
  Ipopt              STEENBRB                 OK MaxIters 11.274s (first 11
.315s, compile 0.000s, decode 0.141s)
  MadNLP             STEENBRB                 OK Success 0.609s (first 0.61
2s, compile 0.000s, decode 0.143s)
  NLopt AUGLAG (LD_LBFGS) STEENBRB                 OK MaxIters 0.190s (firs
t 0.189s, compile 0.000s, decode 0.137s)
  NLopt LD_SLSQP     STEENBRB                      From worker 2:	 [rerun s
kipped: first run ended with MaxTime]┌ Warning: Verbosity toggle: convergen
ce_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 8.304s (first 8.318s, compile 0.000s, decode 0.138s)
  Ipopt              STEENBRF                 OK MaxIters 11.614s (first 11
.695s, compile 0.000s, decode 0.150s)
  MadNLP             STEENBRF                 OK Infeasible 2.748s (first 2
.921s, compile 0.000s, decode 0.144s)
  NLopt AUGLAG (LD_LBFGS) STEENBRF                 OK MaxIters 0.190s (firs
t 0.185s, compile 0.000s, decode 0.140s)
  NLopt LD_SLSQP     STEENBRF                 OK Success 5.271s (first 5.29
0s, compile 0.000s, decode 0.139s)
  Ipopt              YORKNET                  OK Success 1.103s (first 1.09
1s, compile 0.000s, decode 0.151s)
  MadNLP             YORKNET                  OK Infeasible 5.452s (first 5
.450s, compile 0.000s, decode 0.150s)
  NLopt AUGLAG (LD_LBFGS) YORKNET                       From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.006s (first 0.000s, compile 0.000s, decode 0.157s)
  NLopt LD_SLSQP     YORKNET                       From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.149s)
  Ipopt              ZAMB2-9                  OK Success 0.090s (first 0.09
2s, compile 0.000s, decode 0.144s)
  MadNLP             ZAMB2-9                  OK Success 0.089s (first 0.08
9s, compile 0.000s, decode 0.141s)
  NLopt AUGLAG (LD_LBFGS) ZAMB2-9                       From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.139s)
  NLopt LD_SLSQP     ZAMB2-9                       From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.137s)
  bounded equality constrained: 113/113 attempted rows completed (100.0%); 
7 skipped; status: OK=113, SKIPPED=7
Hard timeout: 180.0s per solve (worker process)

Warming up solvers (JIT), results are not benchmarked:
  Ipopt              ROSENBR                  OK Success first 0.016s compi
le 0.000s clean 0.016s (total 0.502s)
  MadNLP             ROSENBR                  OK Success first 0.008s compi
le 0.000s clean 0.008s (total 0.501s)
  NLopt AUGLAG (LD_LBFGS) HS35                          From worker 2:	CUTE
st solve skipped for HS35 with NLopt AUGLAG (LD_LBFGS): constraint bounds a
re not of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passe
s to NLopt
 SKIPPED SKIPPED first 0.000s compile 0.000s clean 0.000s (total 0.501s)
  NLopt LD_SLSQP     HS35                          From worker 2:	CUTEst so
lve skipped for HS35 with NLopt LD_SLSQP: constraint bounds are not of the 
cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED first 0.000s compile 0.000s clean 0.000s (total 0.502s)

Running bounded inequality constrained benchmarks
Problems: 30
Solvers: Ipopt, MadNLP, NLopt AUGLAG (LD_LBFGS), NLopt LD_SLSQP
Per-solve time cap: 60.0 s
  Ipopt              AVGASA                   OK Success 0.006s (first 0.00
6s, compile 0.000s, decode 0.122s)
  MadNLP             AVGASA                   OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.121s)
  NLopt AUGLAG (LD_LBFGS) AVGASA                        From worker 2:	CUTE
st solve skipped for AVGASA with NLopt AUGLAG (LD_LBFGS): constraint bounds
 are not of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt pas
ses to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.119s)
  NLopt LD_SLSQP     AVGASA                        From worker 2:	CUTEst so
lve skipped for AVGASA with NLopt LD_SLSQP: constraint bounds are not of th
e cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.121s)
  Ipopt              EQC                      OK MaxIters 0.202s (first 0.2
03s, compile 0.000s, decode 0.149s)
  MadNLP             EQC                      OK Infeasible 0.001s (first 0
.002s, compile 0.000s, decode 0.148s)
  NLopt AUGLAG (LD_LBFGS) EQC                           From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.035s, compile 0.035s, decode 0.148s)
  NLopt LD_SLSQP     EQC                           From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.147s)
  Ipopt              HS102                    OK Success 0.034s (first 0.03
4s, compile 0.000s, decode 0.176s)
  MadNLP             HS102                    OK Success 0.016s (first 0.01
7s, compile 0.000s, decode 0.175s)
  NLopt AUGLAG (LD_LBFGS) HS102                         From worker 2:	CUTE
st solve skipped for HS102 with NLopt AUGLAG (LD_LBFGS): constraint bounds 
are not of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt pass
es to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.175s)
  NLopt LD_SLSQP     HS102                         From worker 2:	CUTEst so
lve skipped for HS102 with NLopt LD_SLSQP: constraint bounds are not of the
 cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.175s)
  Ipopt              HS17                     OK Success 0.007s (first 0.00
8s, compile 0.000s, decode 0.127s)
  MadNLP             HS17                     OK Success 0.004s (first 0.00
5s, compile 0.000s, decode 0.127s)
  NLopt AUGLAG (LD_LBFGS) HS17                          From worker 2:	CUTE
st solve skipped for HS17 with NLopt AUGLAG (LD_LBFGS): constraint bounds a
re not of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passe
s to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.127s)
  NLopt LD_SLSQP     HS17                          From worker 2:	CUTEst so
lve skipped for HS17 with NLopt LD_SLSQP: constraint bounds are not of the 
cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.124s)
  Ipopt              HS30                     OK Success 0.003s (first 0.00
4s, compile 0.000s, decode 0.117s)
  MadNLP             HS30                     OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.118s)
  NLopt AUGLAG (LD_LBFGS) HS30                          From worker 2:	CUTE
st solve skipped for HS30 with NLopt AUGLAG (LD_LBFGS): constraint bounds a
re not of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passe
s to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.119s)
  NLopt LD_SLSQP     HS30                          From worker 2:	CUTEst so
lve skipped for HS30 with NLopt LD_SLSQP: constraint bounds are not of the 
cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.117s)
  Ipopt              HS37                     OK Success 0.003s (first 0.00
4s, compile 0.000s, decode 0.123s)
  MadNLP             HS37                     OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.122s)
  NLopt AUGLAG (LD_LBFGS) HS37                          From worker 2:	CUTE
st solve skipped for HS37 with NLopt AUGLAG (LD_LBFGS): constraint bounds a
re not of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passe
s to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.122s)
  NLopt LD_SLSQP     HS37                          From worker 2:	CUTEst so
lve skipped for HS37 with NLopt LD_SLSQP: constraint bounds are not of the 
cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.121s)
  Ipopt              HS67                     OK Success 0.006s (first 0.00
7s, compile 0.000s, decode 0.250s)
  MadNLP             HS67                     OK Success 0.003s (first 0.00
4s, compile 0.000s, decode 0.245s)
  NLopt AUGLAG (LD_LBFGS) HS67                          From worker 2:	CUTE
st solve skipped for HS67 with NLopt AUGLAG (LD_LBFGS): constraint bounds a
re not of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passe
s to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.247s)
  NLopt LD_SLSQP     HS67                          From worker 2:	CUTEst so
lve skipped for HS67 with NLopt LD_SLSQP: constraint bounds are not of the 
cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.245s)
  Ipopt              HS86                     OK Success 0.006s (first 0.00
7s, compile 0.000s, decode 0.122s)
  MadNLP             HS86                     OK Success 0.003s (first 0.00
4s, compile 0.000s, decode 0.120s)
  NLopt AUGLAG (LD_LBFGS) HS86                          From worker 2:	CUTE
st solve skipped for HS86 with NLopt AUGLAG (LD_LBFGS): constraint bounds a
re not of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passe
s to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.124s)
  NLopt LD_SLSQP     HS86                          From worker 2:	CUTEst so
lve skipped for HS86 with NLopt LD_SLSQP: constraint bounds are not of the 
cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.122s)
  Ipopt              MATRIX2                  OK Success 0.011s (first 0.01
2s, compile 0.000s, decode 0.127s)
  MadNLP             MATRIX2                  OK Success 0.006s (first 0.00
7s, compile 0.000s, decode 0.125s)
  NLopt AUGLAG (LD_LBFGS) MATRIX2                       From worker 2:	CUTE
st solve skipped for MATRIX2 with NLopt AUGLAG (LD_LBFGS): constraint bound
s are not of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt pa
sses to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.130s)
  NLopt LD_SLSQP     MATRIX2                       From worker 2:	CUTEst so
lve skipped for MATRIX2 with NLopt LD_SLSQP: constraint bounds are not of t
he cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.126s)
  Ipopt              SIMPLLPA                 OK Success 0.003s (first 0.00
4s, compile 0.000s, decode 0.105s)
  MadNLP             SIMPLLPA                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.104s)
  NLopt AUGLAG (LD_LBFGS) SIMPLLPA                      From worker 2:	CUTE
st solve skipped for SIMPLLPA with NLopt AUGLAG (LD_LBFGS): constraint boun
ds are not of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt p
asses to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.104s)
  NLopt LD_SLSQP     SIMPLLPA                      From worker 2:	CUTEst so
lve skipped for SIMPLLPA with NLopt LD_SLSQP: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.103s)
  Ipopt              ZY2                      OK Success 0.002s (first 0.00
3s, compile 0.000s, decode 0.121s)
  MadNLP             ZY2                      OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.122s)
  NLopt AUGLAG (LD_LBFGS) ZY2                           From worker 2:	CUTE
st solve skipped for ZY2 with NLopt AUGLAG (LD_LBFGS): constraint bounds ar
e not of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes
 to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.120s)
  NLopt LD_SLSQP     ZY2                           From worker 2:	CUTEst so
lve skipped for ZY2 with NLopt LD_SLSQP: constraint bounds are not of the c
ons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.120s)
  Ipopt              AIRPORT                  OK Success 0.047s (first 0.04
7s, compile 0.000s, decode 0.137s)
  MadNLP             AIRPORT                  OK Success 0.038s (first 0.03
8s, compile 0.000s, decode 0.139s)
  NLopt AUGLAG (LD_LBFGS) AIRPORT                  OK Success 0.045s (first
 0.530s, compile 0.299s, decode 0.140s)
  NLopt LD_SLSQP     AIRPORT                  OK Success 0.206s (first 0.20
2s, compile 0.000s, decode 0.138s)
  Ipopt              DEMBO7                   OK Success 0.023s (first 0.02
3s, compile 0.000s, decode 0.154s)
  MadNLP             DEMBO7                   OK Success 0.016s (first 0.01
7s, compile 0.000s, decode 0.149s)
  NLopt AUGLAG (LD_LBFGS) DEMBO7                        From worker 2:	CUTE
st solve skipped for DEMBO7 with NLopt AUGLAG (LD_LBFGS): constraint bounds
 are not of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt pas
ses to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.151s)
  NLopt LD_SLSQP     DEMBO7                        From worker 2:	CUTEst so
lve skipped for DEMBO7 with NLopt LD_SLSQP: constraint bounds are not of th
e cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.151s)
  Ipopt              HIMMELBI                 OK Success 0.059s (first 0.05
9s, compile 0.000s, decode 0.141s)
  MadNLP             HIMMELBI                 OK Success 0.035s (first 0.03
5s, compile 0.000s, decode 0.137s)
  NLopt AUGLAG (LD_LBFGS) HIMMELBI                      From worker 2:	CUTE
st solve skipped for HIMMELBI with NLopt AUGLAG (LD_LBFGS): constraint boun
ds are not of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt p
asses to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.136s)
  NLopt LD_SLSQP     HIMMELBI                      From worker 2:	CUTEst so
lve skipped for HIMMELBI with NLopt LD_SLSQP: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.137s)
  Ipopt              HS116                    OK Success 0.012s (first 0.01
3s, compile 0.000s, decode 0.124s)
  MadNLP             HS116                    OK Success 0.007s (first 0.00
8s, compile 0.000s, decode 0.121s)
  NLopt AUGLAG (LD_LBFGS) HS116                         From worker 2:	CUTE
st solve skipped for HS116 with NLopt AUGLAG (LD_LBFGS): constraint bounds 
are not of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt pass
es to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.121s)
  NLopt LD_SLSQP     HS116                         From worker 2:	CUTEst so
lve skipped for HS116 with NLopt LD_SLSQP: constraint bounds are not of the
 cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.120s)
  Ipopt              HS117                    OK Success 0.016s (first 0.01
6s, compile 0.000s, decode 0.126s)
  MadNLP             HS117                    OK Success 0.008s (first 0.00
9s, compile 0.000s, decode 0.126s)
  NLopt AUGLAG (LD_LBFGS) HS117                         From worker 2:	CUTE
st solve skipped for HS117 with NLopt AUGLAG (LD_LBFGS): constraint bounds 
are not of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt pass
es to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.124s)
  NLopt LD_SLSQP     HS117                         From worker 2:	CUTEst so
lve skipped for HS117 with NLopt LD_SLSQP: constraint bounds are not of the
 cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.123s)
  Ipopt              HS118                    OK Success 0.006s (first 0.00
7s, compile 0.000s, decode 0.117s)
  MadNLP             HS118                    OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.118s)
  NLopt AUGLAG (LD_LBFGS) HS118                         From worker 2:	CUTE
st solve skipped for HS118 with NLopt AUGLAG (LD_LBFGS): constraint bounds 
are not of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt pass
es to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.118s)
  NLopt LD_SLSQP     HS118                         From worker 2:	CUTEst so
lve skipped for HS118 with NLopt LD_SLSQP: constraint bounds are not of the
 cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.117s)
  Ipopt              KISSING2                 OK Success 1.237s (first 1.24
0s, compile 0.000s, decode 0.144s)
  MadNLP             KISSING2                 OK Success 0.624s (first 0.61
8s, compile 0.000s, decode 0.151s)
  NLopt AUGLAG (LD_LBFGS) KISSING2                      From worker 2:	CUTE
st solve skipped for KISSING2 with NLopt AUGLAG (LD_LBFGS): constraint boun
ds are not of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt p
asses to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.147s)
  NLopt LD_SLSQP     KISSING2                      From worker 2:	CUTEst so
lve skipped for KISSING2 with NLopt LD_SLSQP: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.145s)
  Ipopt              OPTPRLOC                 OK Success 0.008s (first 0.00
9s, compile 0.000s, decode 0.122s)
  MadNLP             OPTPRLOC                 OK Success 0.005s (first 0.00
6s, compile 0.000s, decode 0.121s)
  NLopt AUGLAG (LD_LBFGS) OPTPRLOC                      From worker 2:	CUTE
st solve skipped for OPTPRLOC with NLopt AUGLAG (LD_LBFGS): constraint boun
ds are not of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt p
asses to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.122s)
  NLopt LD_SLSQP     OPTPRLOC                      From worker 2:	CUTEst so
lve skipped for OPTPRLOC with NLopt LD_SLSQP: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.121s)
  Ipopt              CLEUVEN7                 OK MaxTime 60.067s (first 60.
067s, compile 0.000s, decode 0.202s)
  MadNLP             CLEUVEN7                 OK Success 24.439s (first 24.
758s, compile 0.000s, decode 0.190s)
  NLopt AUGLAG (LD_LBFGS) CLEUVEN7                      From worker 2:	 [re
run skipped: first run ended with MaxTime]┌ Warning: Verbosity toggle: conv
ergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.004s, compile 0.000s, decode 0.189s)
  NLopt LD_SLSQP     CLEUVEN7                      From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.001s, compile 0.000s, decode 0.194s)
  Ipopt              HYDROELM                 OK Success 9.105s (first 9.07
1s, compile 0.000s, decode 0.160s)
  MadNLP             HYDROELM                 OK MaxIters 24.683s (first 24
.737s, compile 0.000s, decode 0.156s)
  NLopt AUGLAG (LD_LBFGS) HYDROELM                      From worker 2:	CUTE
st solve skipped for HYDROELM with NLopt AUGLAG (LD_LBFGS): constraint boun
ds are not of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt p
asses to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.155s)
  NLopt LD_SLSQP     HYDROELM                      From worker 2:	CUTEst so
lve skipped for HYDROELM with NLopt LD_SLSQP: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.154s)
  Ipopt              HYDROELS                 OK Success 0.495s (first 0.50
5s, compile 0.000s, decode 0.152s)
  MadNLP             HYDROELS                 OK MaxIters 2.045s (first 1.8
89s, compile 0.000s, decode 0.150s)
  NLopt AUGLAG (LD_LBFGS) HYDROELS                      From worker 2:	CUTE
st solve skipped for HYDROELS with NLopt AUGLAG (LD_LBFGS): constraint boun
ds are not of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt p
asses to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.150s)
  NLopt LD_SLSQP     HYDROELS                      From worker 2:	CUTEst so
lve skipped for HYDROELS with NLopt LD_SLSQP: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.150s)
  Ipopt              LEUVEN7                  OK MaxTime 60.425s (first 60.
425s, compile 0.000s, decode 0.206s)
  MadNLP             LEUVEN7                  OK Success 23.941s (first 24.
196s, compile 0.000s, decode 0.211s)
  NLopt AUGLAG (LD_LBFGS) LEUVEN7                       From worker 2:	 [re
run skipped: first run ended with MaxTime]┌ Warning: Verbosity toggle: conv
ergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.001s, compile 0.000s, decode 0.207s)
  NLopt LD_SLSQP     LEUVEN7                       From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.007s (first 0.001s, compile 0.000s, decode 0.205s)
  Ipopt              PRIMAL1                  OK Success 0.072s (first 0.07
4s, compile 0.000s, decode 0.129s)
  MadNLP             PRIMAL1                  OK Success 0.071s (first 0.08
1s, compile 0.000s, decode 0.127s)
  NLopt AUGLAG (LD_LBFGS) PRIMAL1                  OK Success 0.103s (first
 0.109s, compile 0.000s, decode 0.127s)
  NLopt LD_SLSQP     PRIMAL1                  OK Success 0.253s (first 0.25
5s, compile 0.000s, decode 0.124s)
  Ipopt              PRIMAL2                  OK Success 0.281s (first 0.27
3s, compile 0.000s, decode 0.131s)
  MadNLP             PRIMAL2                  OK Success 0.312s (first 0.14
2s, compile 0.000s, decode 0.129s)
  NLopt AUGLAG (LD_LBFGS) PRIMAL2                  OK Success 0.151s (first
 0.157s, compile 0.000s, decode 0.130s)
  NLopt LD_SLSQP     PRIMAL2                  OK Success 1.428s (first 1.41
2s, compile 0.000s, decode 0.133s)
  Ipopt              PRIMALC1                 OK Success 0.156s (first 0.15
9s, compile 0.000s, decode 0.126s)
  MadNLP             PRIMALC1                 OK Infeasible 0.208s (first 0
.210s, compile 0.000s, decode 0.126s)
  NLopt AUGLAG (LD_LBFGS) PRIMALC1                 OK Success 0.017s (first
 0.019s, compile 0.000s, decode 0.125s)
  NLopt LD_SLSQP     PRIMALC1                 OK Success 0.206s (first 0.20
3s, compile 0.000s, decode 0.126s)
  Ipopt              PRIMALC2                 OK Success 0.034s (first 0.03
5s, compile 0.000s, decode 0.125s)
  MadNLP             PRIMALC2                 OK Success 0.010s (first 0.01
8s, compile 0.000s, decode 0.124s)
  NLopt AUGLAG (LD_LBFGS) PRIMALC2                 OK Success 0.019s (first
 0.022s, compile 0.000s, decode 0.125s)
  NLopt LD_SLSQP     PRIMALC2                 OK Success 0.227s (first 0.23
0s, compile 0.000s, decode 0.124s)
  Ipopt              PRIMALC5                 OK Success 0.064s (first 0.06
4s, compile 0.000s, decode 0.127s)
  MadNLP             PRIMALC5                 OK Success 0.020s (first 0.02
7s, compile 0.000s, decode 0.120s)
  NLopt AUGLAG (LD_LBFGS) PRIMALC5                 OK Success 0.024s (first
 0.027s, compile 0.000s, decode 0.124s)
  NLopt LD_SLSQP     PRIMALC5                 OK Success 0.450s (first 0.45
1s, compile 0.000s, decode 0.132s)
  Ipopt              PRIMALC8                 OK Success 0.581s (first 0.58
3s, compile 0.000s, decode 0.126s)
  MadNLP             PRIMALC8                 OK Infeasible 0.579s (first 0
.588s, compile 0.000s, decode 0.124s)
  NLopt AUGLAG (LD_LBFGS) PRIMALC8                 OK MaxIters 0.098s (firs
t 0.102s, compile 0.000s, decode 0.125s)
  NLopt LD_SLSQP     PRIMALC8                 OK Success 4.145s (first 4.14
7s, compile 0.000s, decode 0.126s)
  Ipopt              SINROSNB                 OK Success 15.584s (first 15.
474s, compile 0.000s, decode 0.146s)
  MadNLP             SINROSNB                 OK MaxTime 60.231s (first 60.
231s, compile 0.000s, decode 0.142s)
  NLopt AUGLAG (LD_LBFGS) SINROSNB                      From worker 2:	 [re
run skipped: first run ended with MaxTime]CUTEst solve skipped for SINROSNB
 with NLopt AUGLAG (LD_LBFGS): constraint bounds are not of the cons(x) <= 
0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.141s)
  NLopt LD_SLSQP     SINROSNB                      From worker 2:	CUTEst so
lve skipped for SINROSNB with NLopt LD_SLSQP: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.141s)
  bounded inequality constrained: 80/80 attempted rows completed (100.0%); 
40 skipped; status: OK=80, SKIPPED=40
240×19 DataFrame
 Row │ category                        problem   solver                   s
olv ⋯
     │ String                          String    String                   S
tri ⋯
─────┼─────────────────────────────────────────────────────────────────────
─────
   1 │ bounded equality constrained    AIRCRFTA  Ipopt                    i
nte ⋯
   2 │ bounded equality constrained    AIRCRFTA  MadNLP                   i
nte
   3 │ bounded equality constrained    AIRCRFTA  NLopt AUGLAG (LD_LBFGS)  a
ugm
   4 │ bounded equality constrained    AIRCRFTA  NLopt LD_SLSQP           s
equ
   5 │ bounded equality constrained    HS107     Ipopt                    i
nte ⋯
   6 │ bounded equality constrained    HS107     MadNLP                   i
nte
   7 │ bounded equality constrained    HS107     NLopt AUGLAG (LD_LBFGS)  a
ugm
   8 │ bounded equality constrained    HS107     NLopt LD_SLSQP           s
equ
  ⋮  │               ⋮                    ⋮                 ⋮              
    ⋱
 234 │ bounded inequality constrained  PRIMALC8  MadNLP                   i
nte ⋯
 235 │ bounded inequality constrained  PRIMALC8  NLopt AUGLAG (LD_LBFGS)  a
ugm
 236 │ bounded inequality constrained  PRIMALC8  NLopt LD_SLSQP           s
equ
 237 │ bounded inequality constrained  SINROSNB  Ipopt                    i
nte
 238 │ bounded inequality constrained  SINROSNB  MadNLP                   i
nte ⋯
 239 │ bounded inequality constrained  SINROSNB  NLopt AUGLAG (LD_LBFGS)  a
ugm
 240 │ bounded inequality constrained  SINROSNB  NLopt LD_SLSQP           s
equ
                                                 16 columns and 225 rows om
itted
```





## Summary

`summarize_results` groups rows by category, solver class, and solver. `completion_rate`
is the share of runs with `status == "OK"`, `success_rate` is the share of runs whose
return code is in `SUCCESS_RETCODES` (`Success`, `Terminated`, `FirstOrderOptimal`), and
`verified_success_rate` additionally verifies solution quality: constraint and bound
violation at most `FEAS_TOL` (`1e-6`), and either projected gradient norm at most `OPT_TOL`
(`1e-5`) or relative objective gap at most `GAP_TOL` (`1e-6`) from the best feasible
objective found for that problem. `median_secs` is the median attempted-run time;
`median_compile_secs` and `total_compile_secs` cover rows with recorded first-solve
compilation timings. The Dolan–Moré performance profile compares solve times among
verified successes.

```julia
bounded_summary = summarize_results(bounded_results)

plot_solve_times(bounded_results, "CUTEst bounded constrained Optimization.jl solve time")
plot_success_rates(bounded_summary, "CUTEst bounded constrained Optimization.jl success rate")
plot_compile_times(bounded_results, "CUTEst bounded constrained Optimization.jl compile time")
plot_performance_profile(bounded_results,
    "CUTEst bounded constrained Optimization.jl performance profile")
plot_work_precision(bounded_results,
    "CUTEst bounded constrained Optimization.jl work-precision")
```

```
Return code distribution:
  Success: 127
  SKIPPED: 47
  Failure: 31
  MaxIters: 17
  Infeasible: 14
  MaxTime: 4

Summary (local convergence-based solvers; success = return code in FirstOrd
erOptimal/Success/Terminated):
8×14 DataFrame
 Row │ category                        solver_class          solver        
    ⋯
     │ String                          String                String        
    ⋯
─────┼─────────────────────────────────────────────────────────────────────
─────
   1 │ bounded equality constrained    augmented Lagrangian  NLopt AUGLAG (
LD_ ⋯
   2 │ bounded equality constrained    interior point        Ipopt
   3 │ bounded equality constrained    interior point        MadNLP
   4 │ bounded equality constrained    sequential quadratic  NLopt LD_SLSQP
   5 │ bounded inequality constrained  augmented Lagrangian  NLopt AUGLAG (
LD_ ⋯
   6 │ bounded inequality constrained  interior point        Ipopt
   7 │ bounded inequality constrained  interior point        MadNLP
   8 │ bounded inequality constrained  sequential quadratic  NLopt LD_SLSQP
                                                              12 columns om
itted
```


![](figures/CUTEst_bounded_5_1.png)
![](figures/CUTEst_bounded_5_2.png)
![](figures/CUTEst_bounded_5_3.png)
![](figures/CUTEst_bounded_5_4.png)
![](figures/CUTEst_bounded_5_5.png)


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/OptimizationCUTEst","CUTEst_bounded.jmd")
```

Computer Information:

```
Julia Version 1.12.7
Commit 6d172b025e4 (2026-08-15 08:05 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 28 × AMD Ryzen 9 5950X 16-Core Processor
  WORD_SIZE: 64
  LLVM: libLLVM-18.1.7 (ORCJIT, znver3)
  GC: Built with stock GC
Threads: 28 default, 1 interactive, 28 GC (on 28 virtual cores)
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
  [b3e5b1b7] SciMLBenchmarkTools v1.1.0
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
⌃ [7771a370] ModelingToolkitBase v1.86.0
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
⌃ [bbf590c4] OrdinaryDiffEqCore v4.23.4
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
  [b3e5b1b7] SciMLBenchmarkTools v1.1.0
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

