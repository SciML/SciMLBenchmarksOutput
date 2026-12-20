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
`CUTEst_unbounded` page contains problems whose variables are all free. These categories are
disjoint and cover the eligible equality and inequality pools.

All four CUTEst pages in this folder share the harness in `cutest_benchmark_utils.jl`,
which defines the selection constants, the solver constructors, the run loop, and the
summary and plotting helpers. The prose below describes the harness as it stands;
refinements to the solver sets, solution-quality metrics, performance profiles, problem
selection, and timing methodology are tracked in #1857.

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
MAX_PROBLEMS_PER_CATEGORY = 50
MAX_NVAR = 1000
MAX_NCON = 1000
SOLVE_MAXITERS = 1000
SOLVE_TIMEOUT_SECONDS = 90.0
KNOWN_BAD_PROBLEMS = 
Equality eligible candidates: all=350, bounded=156, free=194
Inequality eligible candidates: all=166, bounded=103, free=63
Selected 50 of 156 eligible problems (selected/eligible per bucket): 1-10 v
ars: 17/74, 11-100 vars: 17/44, 101-1000 vars: 16/38
Selected 50 of 103 eligible problems (selected/eligible per bucket): 1-10 v
ars: 30/83, 11-100 vars: 8/8, 101-1000 vars: 12/12
Selected bounded equality-constrained problems: 50
AIRCRFTA, HATFLDANE, HS111, HS41, HS60, HS80, KOEBHELBNE, LEVYMONE8, ODFITS
, PALMER1NE, PALMER3ANE, PALMER4ANE, PALMER5BNE, PALMER7ANE, PFIT2, SUPERSI
M, WEEDSNE, AVION2, CONCON, DALLASS, DECONVNE, DNIEPER, DUAL2, GOULDQP1, HI
MMELBJ, HS119, LEVYMONE, MCONCON, NYSTROM5C, PORTFL1, PORTFL4, ROBOT, SPANH
YD, WATER, ALJAZZAF, CHAIN, DIXCHLNV, DUAL3, EIGMAXC, EIGMINB, HIE1372D, KT
MODEL, QR3DBD, SMBANK, STEENBRB, STEENBRD, STEENBRG, TARGUS, ZAMB2-11, ZAMB
2-9
Selected bounded inequality-constrained problems: 50
AVGASA, BURKEHAN, CRESC4, EQC, HIMMELP3, HIMMELP6, HS103, HS106, HS15, HS17
, HS20, HS23, HS31, HS35, HS36, HS44, HS59, HS66, HS72, HS83, HS86, HS95, H
S98, LSQFIT, QC, S365, SIMPLLPA, STANCMIN, ZECEVIC2, ZY2, AIRPORT, DEMBO7, 
HIMMELBI, HS116, HS117, HS118, KISSING2, OPTPRLOC, CLEUVEN7, HYDROELM, HYDR
OELS, LEUVEN7, PRIMAL1, PRIMAL2, PRIMAL3, PRIMALC1, PRIMALC2, PRIMALC5, PRI
MALC8, SINROSNB
```





## Solvers

`CONSTRAINED_SOLVERS` currently contains only `Ipopt`, run through `OptimizationMOI`.
It is the only optimizer wired into the harness that accepts general equality and
inequality constraints via Optimization.jl; the Optim.jl algorithms on the unconstrained
page do not. Ipopt is configured with `max_iter = SOLVE_MAXITERS`,
`max_wall_time = SOLVE_TIMEOUT_SECONDS`, `tol = 1.0e-6`, `print_level = 0`, and
`hessian_approximation = "limited-memory"`. The limited-memory setting is used because
`OptimizationNLPModels` supplies the objective gradient and Hessian and the constraint
values and Jacobian from the CUTEst model, but not the constraint Hessians needed for an
exact Hessian of the Lagrangian. The same
iteration and time limits are also passed to `solve` as `maxiters` and `maxtime`. Adding
further constrained backends and an exact-Hessian Ipopt variant is item 1 of #1857.

## Run

Each (problem, solver) pair is solved once by `run_single_solve`. A row records the return
code as reported by Optimization.jl and a `status` of `OK` when `solve` returned,
`FAILED` when it threw, or `LOAD_FAILED` when the CUTEst problem could not be
constructed. The reported time is `sol.stats.time` when the solver provides a finite,
non-negative value, and otherwise the wall-clock time measured around problem construction
and `solve` together. `run_benchmarks` errors if a category yields no `OK` rows, so a
broken environment fails the build instead of producing an empty page.

```julia
bounded_results = vcat(
    run_benchmarks("bounded equality constrained", bounded_equality_problems,
        CONSTRAINED_SOLVERS),
    run_benchmarks("bounded inequality constrained", bounded_inequality_problems,
        CONSTRAINED_SOLVERS),
)

display(bounded_results)
```

```
Hard timeout: 240.0s per solve (worker process)
      From worker 2:	[ Info: Using local problem directory: /home/fleet/.ju
lia/artifacts/447005f21c5764d18f6ace9915318fb802f6c548/optrove-sif-0b335a4b
1a3c
      From worker 2:	[ Info: Call set_mastsif() if you want to use the full
 SIF collection.
Benchmark worker 2 ready (startup 9.5s)

Warming up solvers (JIT), results are not benchmarked:
  Ipopt              HS35                          From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	
      From worker 2:	******************************************************
************************
      From worker 2:	This program contains Ipopt, a library for large-scale
 nonlinear optimization.
      From worker 2:	 Ipopt is released as open source code under the Eclip
se Public License (EPL).
      From worker 2:	         For more information visit https://github.com
/coin-or/Ipopt
      From worker 2:	******************************************************
************************
      From worker 2:	
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success first 6.345s compile 6.335s clean 0.004s (total 8.020s)
  MadNLP             HS35                     OK Success first 6.417s compi
le 6.335s clean 0.079s (total 7.010s)
  NLopt-SLSQP        HS35                          From worker 2:	CUTEst so
lve skipped for HS35 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED first 0.000s compile 0.000s clean 0.000s (total 0.502s)
  NLopt-AUGLAG-LBFGS HS35                          From worker 2:	CUTEst so
lve skipped for HS35 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED first 0.000s compile 0.000s clean 0.000s (total 0.501s)

Running bounded equality constrained benchmarks
Problems: 50
Solvers: Ipopt, MadNLP, NLopt-SLSQP, NLopt-AUGLAG-LBFGS
Per-solve time cap: 90.0 s
  Ipopt              AIRCRFTA                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.002s (first 0.003s, compile 0.000s, decode 0.105s)
  MadNLP             AIRCRFTA                 OK Success 0.001s (first 3.70
5s, compile 3.703s, decode 0.104s)
  NLopt-SLSQP        AIRCRFTA                 OK Success 0.000s (first 0.89
9s, compile 0.890s, decode 0.112s)
  NLopt-AUGLAG-LBFGS AIRCRFTA                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK Success 0.000s (first 0.113s, compile 0.112s, decode 0.109s)
  Ipopt              HATFLDANE                     From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.002s (first 0.003s, compile 0.000s, decode 0.127s)
  MadNLP             HATFLDANE                OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.112s)
  NLopt-SLSQP        HATFLDANE                OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.101s)
  NLopt-AUGLAG-LBFGS HATFLDANE                     From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK Success 0.000s (first 0.001s, compile 0.000s, decode 0.100s)
  Ipopt              HS111                         From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.010s (first 0.011s, compile 0.000s, decode 0.155s)
  MadNLP             HS111                    OK MaxIters 0.019s (first 0.0
20s, compile 0.000s, decode 0.141s)
  NLopt-SLSQP        HS111                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.134s)
  NLopt-AUGLAG-LBFGS HS111                         From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK Success 0.002s (first 0.002s, compile 0.000s, decode 0.132s)
  Ipopt              HS41                          From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.003s (first 0.004s, compile 0.000s, decode 0.114s)
  MadNLP             HS41                     OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.119s)
  NLopt-SLSQP        HS41                          From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.004s, compile 0.004s, decode 0.106s)
  NLopt-AUGLAG-LBFGS HS41                          From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.103s)
  Ipopt              HS60                          From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.003s (first 0.004s, compile 0.000s, decode 0.122s)
  MadNLP             HS60                     OK Success 0.067s (first 0.01
9s, compile 0.000s, decode 0.132s)
  NLopt-SLSQP        HS60                     OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.123s)
  NLopt-AUGLAG-LBFGS HS60                          From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK Success 0.000s (first 0.001s, compile 0.000s, decode 0.123s)
  Ipopt              HS80                          From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.002s (first 0.004s, compile 0.000s, decode 0.128s)
  MadNLP             HS80                     OK Success 0.005s (first 0.02
6s, compile 0.021s, decode 0.129s)
  NLopt-SLSQP        HS80                     OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.129s)
  NLopt-AUGLAG-LBFGS HS80                          From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.127s)
  Ipopt              KOEBHELBNE                    From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Failure 0.001s (first 0.002s, compile 0.000s, decode 0.111s)
  MadNLP             KOEBHELBNE               OK Infeasible 0.000s (first 0
.001s, compile 0.000s, decode 0.126s)
  NLopt-SLSQP        KOEBHELBNE                    From worker 2:	CUTEst so
lve skipped for KOEBHELBNE with NLopt-SLSQP: SLSQP supports at most nvar eq
uality constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.122s)
  NLopt-AUGLAG-LBFGS KOEBHELBNE                    From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.097s (first 0.007s, compile 0.000s, decode 0.120s)
  Ipopt              LEVYMONE8                     From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Failure 0.001s (first 0.002s, compile 0.000s, decode 0.112s)
  MadNLP             LEVYMONE8                OK Infeasible 0.000s (first 0
.001s, compile 0.000s, decode 0.123s)
  NLopt-SLSQP        LEVYMONE8                     From worker 2:	CUTEst so
lve skipped for LEVYMONE8 with NLopt-SLSQP: SLSQP supports at most nvar equ
ality constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.110s)
  NLopt-AUGLAG-LBFGS LEVYMONE8                     From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.001s, compile 0.000s, decode 0.120s)
  Ipopt              ODFITS                        From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.004s (first 0.005s, compile 0.000s, decode 0.120s)
  MadNLP             ODFITS                   OK Success 0.002s (first 0.00
3s, compile 0.000s, decode 0.106s)
  NLopt-SLSQP        ODFITS                   OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.110s)
  NLopt-AUGLAG-LBFGS ODFITS                        From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.126s)
  Ipopt              PALMER1NE                     From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Failure 0.001s (first 0.002s, compile 0.000s, decode 0.138s)
  MadNLP             PALMER1NE                OK Infeasible 0.000s (first 0
.001s, compile 0.000s, decode 0.106s)
  NLopt-SLSQP        PALMER1NE                     From worker 2:	CUTEst so
lve skipped for PALMER1NE with NLopt-SLSQP: SLSQP supports at most nvar equ
ality constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.106s)
  NLopt-AUGLAG-LBFGS PALMER1NE                     From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.001s (first 0.001s, compile 0.000s, decode 0.144s)
  Ipopt              PALMER3ANE                    From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Failure 0.001s (first 0.002s, compile 0.000s, decode 0.118s)
  MadNLP             PALMER3ANE               OK Infeasible 0.000s (first 0
.001s, compile 0.000s, decode 0.102s)
  NLopt-SLSQP        PALMER3ANE                    From worker 2:	CUTEst so
lve skipped for PALMER3ANE with NLopt-SLSQP: SLSQP supports at most nvar eq
uality constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.103s)
  NLopt-AUGLAG-LBFGS PALMER3ANE                    From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.002s (first 0.002s, compile 0.000s, decode 0.118s)
  Ipopt              PALMER4ANE                    From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Failure 0.001s (first 0.002s, compile 0.000s, decode 0.122s)
  MadNLP             PALMER4ANE               OK Infeasible 0.000s (first 0
.001s, compile 0.000s, decode 0.119s)
  NLopt-SLSQP        PALMER4ANE                    From worker 2:	CUTEst so
lve skipped for PALMER4ANE with NLopt-SLSQP: SLSQP supports at most nvar eq
uality constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.132s)
  NLopt-AUGLAG-LBFGS PALMER4ANE                    From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.002s (first 0.002s, compile 0.000s, decode 0.116s)
  Ipopt              PALMER5BNE                    From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Failure 0.001s (first 0.002s, compile 0.000s, decode 0.120s)
  MadNLP             PALMER5BNE               OK Infeasible 0.000s (first 0
.001s, compile 0.000s, decode 0.106s)
  NLopt-SLSQP        PALMER5BNE                    From worker 2:	CUTEst so
lve skipped for PALMER5BNE with NLopt-SLSQP: SLSQP supports at most nvar eq
uality constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.104s)
  NLopt-AUGLAG-LBFGS PALMER5BNE                    From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK MaxIters 0.004s (first 0.004s, compile 0.000s, decode 0.101s)
  Ipopt              PALMER7ANE                    From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Failure 0.001s (first 0.002s, compile 0.000s, decode 0.118s)
  MadNLP             PALMER7ANE               OK Infeasible 0.000s (first 0
.001s, compile 0.000s, decode 0.119s)
  NLopt-SLSQP        PALMER7ANE                    From worker 2:	CUTEst so
lve skipped for PALMER7ANE with NLopt-SLSQP: SLSQP supports at most nvar eq
uality constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.115s)
  NLopt-AUGLAG-LBFGS PALMER7ANE                    From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK MaxIters 0.004s (first 0.004s, compile 0.000s, decode 0.113s)
  Ipopt              PFIT2                         From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Infeasible 0.046s (first 0.047s, compile 0.000s, decode 0.135s)
  MadNLP             PFIT2                    OK MaxIters 0.017s (first 0.0
18s, compile 0.000s, decode 0.131s)
  NLopt-SLSQP        PFIT2                         From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.129s)
  NLopt-AUGLAG-LBFGS PFIT2                         From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK Success 0.003s (first 0.004s, compile 0.000s, decode 0.143s)
  Ipopt              SUPERSIM                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.001s (first 0.002s, compile 0.000s, decode 0.104s)
  MadNLP             SUPERSIM                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.100s)
  NLopt-SLSQP        SUPERSIM                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.098s)
  NLopt-AUGLAG-LBFGS SUPERSIM                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.001s, compile 0.000s, decode 0.103s)
  Ipopt              WEEDSNE                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Failure 0.001s (first 0.002s, compile 0.000s, decode 0.127s)
  MadNLP             WEEDSNE                  OK Infeasible 0.000s (first 0
.001s, compile 0.000s, decode 0.119s)
  NLopt-SLSQP        WEEDSNE                       From worker 2:	CUTEst so
lve skipped for WEEDSNE with NLopt-SLSQP: SLSQP supports at most nvar equal
ity constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.120s)
  NLopt-AUGLAG-LBFGS WEEDSNE                       From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.001s (first 0.001s, compile 0.000s, decode 0.119s)
  Ipopt              AVION2                        From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK MaxIters 0.321s (first 0.324s, compile 0.000s, decode 0.180s)
  MadNLP             AVION2                   OK MaxIters 0.152s (first 0.1
71s, compile 0.000s, decode 0.156s)
  NLopt-SLSQP        AVION2                   OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.157s)
  NLopt-AUGLAG-LBFGS AVION2                        From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK MaxIters 0.006s (first 0.010s, compile 0.000s, decode 0.155s)
  Ipopt              CONCON                        From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.002s (first 0.004s, compile 0.000s, decode 0.120s)
  MadNLP             CONCON                   OK Success 0.002s (first 0.00
3s, compile 0.000s, decode 0.120s)
  NLopt-SLSQP        CONCON                        From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.121s)
  NLopt-AUGLAG-LBFGS CONCON                        From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.119s)
  Ipopt              DALLASS                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.020s (first 0.020s, compile 0.000s, decode 0.129s)
  MadNLP             DALLASS                  OK Success 0.022s (first 0.02
5s, compile 0.000s, decode 0.122s)
  NLopt-SLSQP        DALLASS                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.108s)
  NLopt-AUGLAG-LBFGS DALLASS                       From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK Success 0.012s (first 0.019s, compile 0.000s, decode 0.121s)
  Ipopt              DECONVNE                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.005s (first 0.009s, compile 0.000s, decode 0.121s)
  MadNLP             DECONVNE                 OK Success 0.002s (first 0.02
2s, compile 0.019s, decode 0.111s)
  NLopt-SLSQP        DECONVNE                 OK MaxIters 0.025s (first 0.0
38s, compile 0.000s, decode 0.121s)
  NLopt-AUGLAG-LBFGS DECONVNE                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK MaxIters 0.024s (first 0.033s, compile 0.000s, decode 0.107s)
  Ipopt              DNIEPER                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.008s (first 0.010s, compile 0.000s, decode 0.119s)
  MadNLP             DNIEPER                  OK Infeasible 0.143s (first 0
.145s, compile 0.000s, decode 0.115s)
  NLopt-SLSQP        DNIEPER                  OK Success 0.001s (first 0.00
2s, compile 0.000s, decode 0.115s)
  NLopt-AUGLAG-LBFGS DNIEPER                       From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK Success 0.010s (first 0.012s, compile 0.000s, decode 0.119s)
  Ipopt              DUAL2                         From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.063s (first 0.067s, compile 0.000s, decode 0.137s)
  MadNLP             DUAL2                    OK Infeasible 0.173s (first 0
.174s, compile 0.000s, decode 0.120s)
  NLopt-SLSQP        DUAL2                    OK Success 0.070s (first 0.07
0s, compile 0.000s, decode 0.129s)
  NLopt-AUGLAG-LBFGS DUAL2                         From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK Success 0.012s (first 0.012s, compile 0.000s, decode 0.137s)
  Ipopt              GOULDQP1                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.006s (first 0.008s, compile 0.000s, decode 0.104s)
  MadNLP             GOULDQP1                 OK Success 0.009s (first 0.01
0s, compile 0.000s, decode 0.100s)
  NLopt-SLSQP        GOULDQP1                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.112s)
  NLopt-AUGLAG-LBFGS GOULDQP1                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK Success 0.008s (first 0.004s, compile 0.000s, decode 0.102s)
  Ipopt              HIMMELBJ                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK MaxIters 1.486s (first 1.375s, compile 0.000s, decode 0.139s)
  MadNLP             HIMMELBJ                 OK MaxIters 0.066s (first 0.0
68s, compile 0.000s, decode 0.139s)
  NLopt-SLSQP        HIMMELBJ                      From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.138s)
  NLopt-AUGLAG-LBFGS HIMMELBJ                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.137s)
  Ipopt              HS119                         From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.005s (first 0.006s, compile 0.000s, decode 0.106s)
  MadNLP             HS119                    OK Success 0.015s (first 0.01
6s, compile 0.000s, decode 0.118s)
  NLopt-SLSQP        HS119                         From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.119s)
  NLopt-AUGLAG-LBFGS HS119                         From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.121s)
  Ipopt              LEVYMONE                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Failure 0.006s (first 0.008s, compile 0.000s, decode 0.126s)
  MadNLP             LEVYMONE                 OK Infeasible 0.001s (first 0
.001s, compile 0.000s, decode 0.123s)
  NLopt-SLSQP        LEVYMONE                      From worker 2:	CUTEst so
lve skipped for LEVYMONE with NLopt-SLSQP: SLSQP supports at most nvar equa
lity constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.124s)
  NLopt-AUGLAG-LBFGS LEVYMONE                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.040s (first 0.010s, compile 0.000s, decode 0.130s)
  Ipopt              MCONCON                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.003s (first 0.004s, compile 0.000s, decode 0.123s)
  MadNLP             MCONCON                  OK Success 0.002s (first 0.00
3s, compile 0.000s, decode 0.120s)
  NLopt-SLSQP        MCONCON                       From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.119s)
  NLopt-AUGLAG-LBFGS MCONCON                       From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.120s)
  Ipopt              NYSTROM5C                     From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Failure 0.001s (first 0.002s, compile 0.000s, decode 0.171s)
  MadNLP             NYSTROM5C                OK Infeasible 0.000s (first 0
.001s, compile 0.000s, decode 0.168s)
  NLopt-SLSQP        NYSTROM5C                     From worker 2:	CUTEst so
lve skipped for NYSTROM5C with NLopt-SLSQP: SLSQP supports at most nvar equ
ality constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.148s)
  NLopt-AUGLAG-LBFGS NYSTROM5C                     From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK Success 0.086s (first 0.004s, compile 0.000s, decode 0.152s)
  Ipopt              PORTFL1                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.005s (first 0.006s, compile 0.000s, decode 0.103s)
  MadNLP             PORTFL1                  OK Success 0.028s (first 0.02
9s, compile 0.000s, decode 0.110s)
  NLopt-SLSQP        PORTFL1                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.109s)
  NLopt-AUGLAG-LBFGS PORTFL1                       From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK Success 0.000s (first 0.001s, compile 0.000s, decode 0.111s)
  Ipopt              PORTFL4                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.005s (first 0.006s, compile 0.000s, decode 0.109s)
  MadNLP             PORTFL4                  OK Success 0.015s (first 0.01
6s, compile 0.000s, decode 0.110s)
  NLopt-SLSQP        PORTFL4                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.110s)
  NLopt-AUGLAG-LBFGS PORTFL4                       From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK Success 0.000s (first 0.001s, compile 0.000s, decode 0.109s)
  Ipopt              ROBOT                         From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.008s (first 0.009s, compile 0.000s, decode 0.113s)
  MadNLP             ROBOT                    OK MaxIters 0.045s (first 0.0
46s, compile 0.000s, decode 0.108s)
  NLopt-SLSQP        ROBOT                    OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.114s)
  NLopt-AUGLAG-LBFGS ROBOT                         From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.123s)
  Ipopt              SPANHYD                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.017s (first 0.018s, compile 0.000s, decode 0.210s)
  MadNLP             SPANHYD                  OK Success 0.010s (first 0.01
0s, compile 0.000s, decode 0.206s)
  NLopt-SLSQP        SPANHYD                  OK Success 0.169s (first 0.16
9s, compile 0.000s, decode 0.204s)
  NLopt-AUGLAG-LBFGS SPANHYD                       From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK MaxIters 0.016s (first 0.021s, compile 0.000s, decode 0.213s)
  Ipopt              WATER                         From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.008s (first 0.009s, compile 0.000s, decode 0.100s)
  MadNLP             WATER                    OK Success 0.015s (first 0.01
5s, compile 0.000s, decode 0.108s)
  NLopt-SLSQP        WATER                    OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.105s)
  NLopt-AUGLAG-LBFGS WATER                         From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK Success 0.003s (first 0.003s, compile 0.000s, decode 0.097s)
  Ipopt              ALJAZZAF                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK MaxIters 1.196s (first 1.090s, compile 0.000s, decode 0.113s)
  MadNLP             ALJAZZAF                 OK MaxIters 0.448s (first 0.3
35s, compile 0.000s, decode 0.122s)
  NLopt-SLSQP        ALJAZZAF                 OK MaxTime 90.072s (first 90.
072s, compile 0.000s, decode 0.110s)
  NLopt-AUGLAG-LBFGS ALJAZZAF                      From worker 2:	 [rerun s
kipped: first run ended with MaxTime]┌ Warning: Verbosity toggle: missing_s
econd_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.001s (first 0.003s, compile 0.000s, decode 0.111s)
  Ipopt              CHAIN                         From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 4.884s (first 5.447s, compile 0.000s, decode 0.114s)
  MadNLP             CHAIN                    OK MaxIters 15.562s (first 15
.836s, compile 0.000s, decode 0.117s)
  NLopt-SLSQP        CHAIN                    OK Success 66.562s (first 67.
293s, compile 0.000s, decode 0.111s)
  NLopt-AUGLAG-LBFGS CHAIN                         From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK MaxIters 1.092s (first 1.090s, compile 0.000s, decode 0.111s)
  Ipopt              DIXCHLNV                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 4.390s (first 5.460s, compile 0.000s, decode 0.501s)
  MadNLP             DIXCHLNV                 OK Success 4.820s (first 4.93
5s, compile 0.000s, decode 0.499s)
  NLopt-SLSQP        DIXCHLNV                      From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 22.968s (first 22.772s, compile 0.000s, decode 0.497s)
  NLopt-AUGLAG-LBFGS DIXCHLNV                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.710s (first 1.004s, compile 0.000s, decode 0.517s)
  Ipopt              DUAL3                         From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.031s (first 0.033s, compile 0.000s, decode 0.127s)
  MadNLP             DUAL3                    OK Success 0.135s (first 0.14
0s, compile 0.000s, decode 0.123s)
  NLopt-SLSQP        DUAL3                    OK Success 0.149s (first 0.14
9s, compile 0.000s, decode 0.121s)
  NLopt-AUGLAG-LBFGS DUAL3                         From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.001s (first 0.001s, compile 0.000s, decode 0.123s)
  Ipopt              EIGMAXC                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.144s (first 0.080s, compile 0.000s, decode 0.166s)
  MadNLP             EIGMAXC                  OK Success 0.041s (first 0.04
2s, compile 0.000s, decode 0.170s)
  NLopt-SLSQP        EIGMAXC                  OK Success 0.058s (first 0.05
9s, compile 0.000s, decode 0.165s)
  NLopt-AUGLAG-LBFGS EIGMAXC                       From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK Success 0.098s (first 0.028s, compile 0.000s, decode 0.172s)
  Ipopt              EIGMINB                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.009s (first 0.012s, compile 0.000s, decode 0.123s)
  MadNLP             EIGMINB                  OK Success 0.014s (first 0.01
5s, compile 0.000s, decode 0.120s)
  NLopt-SLSQP        EIGMINB                  OK Success 0.010s (first 0.01
0s, compile 0.000s, decode 0.119s)
  NLopt-AUGLAG-LBFGS EIGMINB                       From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK Success 0.008s (first 0.009s, compile 0.000s, decode 0.118s)
  Ipopt              HIE1372D                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Failure 74.073s (first 82.135s, compile 0.000s, decode 0.109s)
  MadNLP             HIE1372D                 OK MaxIters 52.881s (first 53
.222s, compile 0.000s, decode 0.130s)
  NLopt-SLSQP        HIE1372D                      From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.105s)
  NLopt-AUGLAG-LBFGS HIE1372D                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.104s)
  Ipopt              KTMODEL                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK MaxIters 16.329s (first 19.720s, compile 0.000s, decode 0.161s)
  MadNLP             KTMODEL                  OK Infeasible 5.569s (first 5
.933s, compile 0.017s, decode 0.156s)
  NLopt-SLSQP        KTMODEL                       From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.123s)
  NLopt-AUGLAG-LBFGS KTMODEL                       From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.127s)
  Ipopt              QR3DBD                        From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Failure 0.097s (first 0.288s, compile 0.000s, decode 0.126s)
  MadNLP             QR3DBD                   OK Infeasible 0.009s (first 0
.101s, compile 0.000s, decode 0.127s)
  NLopt-SLSQP        QR3DBD                        From worker 2:	CUTEst so
lve skipped for QR3DBD with NLopt-SLSQP: SLSQP supports at most nvar equali
ty constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.137s)
  NLopt-AUGLAG-LBFGS QR3DBD                        From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK MaxIters 1.287s (first 1.397s, compile 0.000s, decode 0.142s)
  Ipopt              SMBANK                        From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK MaxIters 0.934s (first 0.942s, compile 0.000s, decode 0.106s)
  MadNLP             SMBANK                   OK Success 0.131s (first 0.13
3s, compile 0.000s, decode 0.102s)
  NLopt-SLSQP        SMBANK                   OK Success 0.008s (first 0.00
8s, compile 0.000s, decode 0.117s)
  NLopt-AUGLAG-LBFGS SMBANK                        From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK MaxIters 0.027s (first 0.033s, compile 0.000s, decode 0.125s)
  Ipopt              STEENBRB                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK MaxIters 8.440s (first 8.490s, compile 0.000s, decode 0.119s)
  MadNLP             STEENBRB                 OK Infeasible 1.027s (first 1
.092s, compile 0.000s, decode 0.118s)
  NLopt-SLSQP        STEENBRB                      From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 4.944s (first 4.834s, compile 0.000s, decode 0.115s)
  NLopt-AUGLAG-LBFGS STEENBRB                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK MaxIters 0.133s (first 0.144s, compile 0.000s, decode 0.122s)
  Ipopt              STEENBRD                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 4.891s (first 5.079s, compile 0.000s, decode 0.121s)
  MadNLP             STEENBRD                 OK Success 0.414s (first 0.37
0s, compile 0.000s, decode 0.117s)
  NLopt-SLSQP        STEENBRD                      From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.117s)
  NLopt-AUGLAG-LBFGS STEENBRD                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.116s)
  Ipopt              STEENBRG                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK MaxIters 9.029s (first 9.046s, compile 0.000s, decode 0.131s)
  MadNLP             STEENBRG                 OK MaxIters 3.014s (first 3.2
54s, compile 0.000s, decode 0.122s)
  NLopt-SLSQP        STEENBRG                 OK Success 5.467s (first 5.49
2s, compile 0.000s, decode 0.117s)
  NLopt-AUGLAG-LBFGS STEENBRG                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK MaxIters 0.154s (first 0.167s, compile 0.000s, decode 0.117s)
  Ipopt              TARGUS                        From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK MaxIters 1.098s (first 1.094s, compile 0.000s, decode 0.099s)
  MadNLP             TARGUS                   OK Success 0.200s (first 0.15
7s, compile 0.000s, decode 0.100s)
  NLopt-SLSQP        TARGUS                        From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.100s)
  NLopt-AUGLAG-LBFGS TARGUS                        From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.099s)
  Ipopt              ZAMB2-11                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.095s (first 0.096s, compile 0.000s, decode 0.119s)
  MadNLP             ZAMB2-11                 OK MaxIters 1.332s (first 1.4
56s, compile 0.000s, decode 0.137s)
  NLopt-SLSQP        ZAMB2-11                      From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.119s)
  NLopt-AUGLAG-LBFGS ZAMB2-11                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.119s)
  Ipopt              ZAMB2-9                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.081s (first 0.079s, compile 0.000s, decode 0.117s)
  MadNLP             ZAMB2-9                  OK MaxIters 0.426s (first 0.4
29s, compile 0.000s, decode 0.118s)
  NLopt-SLSQP        ZAMB2-9                       From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.119s)
  NLopt-AUGLAG-LBFGS ZAMB2-9                       From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.121s)
  bounded equality constrained: 189/189 attempted rows completed (100.0%); 
11 skipped; status: OK=189, SKIPPED=11
Hard timeout: 240.0s per solve (worker process)

Warming up solvers (JIT), results are not benchmarked:
  Ipopt              HS35                          From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success first 0.004s compile 0.000s clean 0.003s (total 0.502s)
  MadNLP             HS35                     OK Success first 0.074s compi
le 0.000s clean 0.076s (total 0.502s)
  NLopt-SLSQP        HS35                          From worker 2:	CUTEst so
lve skipped for HS35 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED first 0.000s compile 0.000s clean 0.000s (total 0.502s)
  NLopt-AUGLAG-LBFGS HS35                          From worker 2:	CUTEst so
lve skipped for HS35 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED first 0.000s compile 0.000s clean 0.000s (total 0.502s)

Running bounded inequality constrained benchmarks
Problems: 50
Solvers: Ipopt, MadNLP, NLopt-SLSQP, NLopt-AUGLAG-LBFGS
Per-solve time cap: 90.0 s
  Ipopt              AVGASA                        From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.004s (first 0.005s, compile 0.000s, decode 0.117s)
  MadNLP             AVGASA                   OK Infeasible 0.213s (first 0
.227s, compile 0.000s, decode 0.118s)
  NLopt-SLSQP        AVGASA                        From worker 2:	CUTEst so
lve skipped for AVGASA with NLopt-SLSQP: constraint bounds are not of the c
ons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.103s)
  NLopt-AUGLAG-LBFGS AVGASA                        From worker 2:	CUTEst so
lve skipped for AVGASA with NLopt-AUGLAG-LBFGS: constraint bounds are not o
f the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLo
pt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.115s)
  Ipopt              BURKEHAN                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Infeasible 0.003s (first 0.004s, compile 0.000s, decode 0.112s)
  MadNLP             BURKEHAN                 OK Infeasible 0.002s (first 0
.002s, compile 0.000s, decode 0.111s)
  NLopt-SLSQP        BURKEHAN                      From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.074s, compile 0.074s, decode 0.124s)
  NLopt-AUGLAG-LBFGS BURKEHAN                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.111s)
  Ipopt              CRESC4                        From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.021s (first 0.023s, compile 0.000s, decode 0.193s)
  MadNLP             CRESC4                   OK MaxIters 0.024s (first 0.0
24s, compile 0.000s, decode 0.171s)
  NLopt-SLSQP        CRESC4                        From worker 2:	CUTEst so
lve skipped for CRESC4 with NLopt-SLSQP: constraint bounds are not of the c
ons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.170s)
  NLopt-AUGLAG-LBFGS CRESC4                        From worker 2:	CUTEst so
lve skipped for CRESC4 with NLopt-AUGLAG-LBFGS: constraint bounds are not o
f the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLo
pt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.170s)
  Ipopt              EQC                           From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.003s (first 0.004s, compile 0.000s, decode 0.136s)
  MadNLP             EQC                      OK Infeasible 0.115s (first 0
.133s, compile 0.000s, decode 0.125s)
  NLopt-SLSQP        EQC                           From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.125s)
  NLopt-AUGLAG-LBFGS EQC                           From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.133s)
  Ipopt              HIMMELP3                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.003s (first 0.004s, compile 0.000s, decode 0.125s)
  MadNLP             HIMMELP3                 OK Success 0.001s (first 0.00
2s, compile 0.000s, decode 0.132s)
  NLopt-SLSQP        HIMMELP3                      From worker 2:	CUTEst so
lve skipped for HIMMELP3 with NLopt-SLSQP: constraint bounds are not of the
 cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.138s)
  NLopt-AUGLAG-LBFGS HIMMELP3                      From worker 2:	CUTEst so
lve skipped for HIMMELP3 with NLopt-AUGLAG-LBFGS: constraint bounds are not
 of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to N
Lopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.133s)
  Ipopt              HIMMELP6                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.003s (first 0.005s, compile 0.000s, decode 0.120s)
  MadNLP             HIMMELP6                 OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.119s)
  NLopt-SLSQP        HIMMELP6                      From worker 2:	CUTEst so
lve skipped for HIMMELP6 with NLopt-SLSQP: constraint bounds are not of the
 cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.120s)
  NLopt-AUGLAG-LBFGS HIMMELP6                      From worker 2:	CUTEst so
lve skipped for HIMMELP6 with NLopt-AUGLAG-LBFGS: constraint bounds are not
 of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to N
Lopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.141s)
  Ipopt              HS103                         From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.015s (first 0.016s, compile 0.000s, decode 0.156s)
  MadNLP             HS103                    OK MaxIters 0.098s (first 0.1
12s, compile 0.000s, decode 0.157s)
  NLopt-SLSQP        HS103                         From worker 2:	CUTEst so
lve skipped for HS103 with NLopt-SLSQP: constraint bounds are not of the co
ns(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.147s)
  NLopt-AUGLAG-LBFGS HS103                         From worker 2:	CUTEst so
lve skipped for HS103 with NLopt-AUGLAG-LBFGS: constraint bounds are not of
 the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLop
t
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.138s)
  Ipopt              HS106                         From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.007s (first 0.009s, compile 0.000s, decode 0.124s)
  MadNLP             HS106                    OK MaxIters 0.019s (first 0.0
21s, compile 0.000s, decode 0.113s)
  NLopt-SLSQP        HS106                         From worker 2:	CUTEst so
lve skipped for HS106 with NLopt-SLSQP: constraint bounds are not of the co
ns(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.101s)
  NLopt-AUGLAG-LBFGS HS106                         From worker 2:	CUTEst so
lve skipped for HS106 with NLopt-AUGLAG-LBFGS: constraint bounds are not of
 the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLop
t
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.104s)
  Ipopt              HS15                          From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.003s (first 0.004s, compile 0.000s, decode 0.111s)
  MadNLP             HS15                     OK Success 0.023s (first 0.03
2s, compile 0.000s, decode 0.119s)
  NLopt-SLSQP        HS15                          From worker 2:	CUTEst so
lve skipped for HS15 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.120s)
  NLopt-AUGLAG-LBFGS HS15                          From worker 2:	CUTEst so
lve skipped for HS15 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.119s)
  Ipopt              HS17                          From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.004s (first 0.005s, compile 0.000s, decode 0.121s)
  MadNLP             HS17                     OK Success 0.030s (first 0.03
0s, compile 0.000s, decode 0.115s)
  NLopt-SLSQP        HS17                          From worker 2:	CUTEst so
lve skipped for HS17 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.119s)
  NLopt-AUGLAG-LBFGS HS17                          From worker 2:	CUTEst so
lve skipped for HS17 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.116s)
  Ipopt              HS20                          From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.002s (first 0.003s, compile 0.000s, decode 0.121s)
  MadNLP             HS20                     OK Success 0.085s (first 0.10
0s, compile 0.000s, decode 0.119s)
  NLopt-SLSQP        HS20                          From worker 2:	CUTEst so
lve skipped for HS20 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.114s)
  NLopt-AUGLAG-LBFGS HS20                          From worker 2:	CUTEst so
lve skipped for HS20 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.118s)
  Ipopt              HS23                          From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.002s (first 0.004s, compile 0.000s, decode 0.140s)
  MadNLP             HS23                     OK MaxIters 0.092s (first 0.1
11s, compile 0.000s, decode 0.113s)
  NLopt-SLSQP        HS23                          From worker 2:	CUTEst so
lve skipped for HS23 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.110s)
  NLopt-AUGLAG-LBFGS HS23                          From worker 2:	CUTEst so
lve skipped for HS23 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.113s)
  Ipopt              HS31                          From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.004s (first 0.005s, compile 0.000s, decode 0.147s)
  MadNLP             HS31                     OK MaxIters 0.057s (first 0.0
65s, compile 0.000s, decode 0.113s)
  NLopt-SLSQP        HS31                          From worker 2:	CUTEst so
lve skipped for HS31 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.113s)
  NLopt-AUGLAG-LBFGS HS31                          From worker 2:	CUTEst so
lve skipped for HS31 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.112s)
  Ipopt              HS35                          From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.003s (first 0.005s, compile 0.000s, decode 0.114s)
  MadNLP             HS35                     OK Success 0.077s (first 0.08
9s, compile 0.000s, decode 0.112s)
  NLopt-SLSQP        HS35                          From worker 2:	CUTEst so
lve skipped for HS35 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.116s)
  NLopt-AUGLAG-LBFGS HS35                          From worker 2:	CUTEst so
lve skipped for HS35 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.115s)
  Ipopt              HS36                          From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.002s (first 0.004s, compile 0.000s, decode 0.118s)
  MadNLP             HS36                     OK Success 0.004s (first 0.00
4s, compile 0.000s, decode 0.115s)
  NLopt-SLSQP        HS36                          From worker 2:	CUTEst so
lve skipped for HS36 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.115s)
  NLopt-AUGLAG-LBFGS HS36                          From worker 2:	CUTEst so
lve skipped for HS36 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.116s)
  Ipopt              HS44                          From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.003s (first 0.005s, compile 0.000s, decode 0.116s)
  MadNLP             HS44                     OK MaxIters 0.273s (first 0.2
98s, compile 0.000s, decode 0.113s)
  NLopt-SLSQP        HS44                          From worker 2:	CUTEst so
lve skipped for HS44 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.103s)
  NLopt-AUGLAG-LBFGS HS44                          From worker 2:	CUTEst so
lve skipped for HS44 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.102s)
  Ipopt              HS59                          From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.003s (first 0.004s, compile 0.000s, decode 0.131s)
  MadNLP             HS59                     OK Success 0.002s (first 0.00
3s, compile 0.000s, decode 0.129s)
  NLopt-SLSQP        HS59                          From worker 2:	CUTEst so
lve skipped for HS59 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.128s)
  NLopt-AUGLAG-LBFGS HS59                          From worker 2:	CUTEst so
lve skipped for HS59 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.127s)
  Ipopt              HS66                          From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.003s (first 0.004s, compile 0.000s, decode 0.116s)
  MadNLP             HS66                     OK Success 0.010s (first 0.01
0s, compile 0.000s, decode 0.112s)
  NLopt-SLSQP        HS66                          From worker 2:	CUTEst so
lve skipped for HS66 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.115s)
  NLopt-AUGLAG-LBFGS HS66                          From worker 2:	CUTEst so
lve skipped for HS66 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.114s)
  Ipopt              HS72                          From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.004s (first 0.005s, compile 0.000s, decode 0.116s)
  MadNLP             HS72                     OK MaxIters 0.019s (first 0.0
19s, compile 0.000s, decode 0.113s)
  NLopt-SLSQP        HS72                          From worker 2:	CUTEst so
lve skipped for HS72 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.101s)
  NLopt-AUGLAG-LBFGS HS72                          From worker 2:	CUTEst so
lve skipped for HS72 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.101s)
  Ipopt              HS83                          From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.003s (first 0.004s, compile 0.000s, decode 0.119s)
  MadNLP             HS83                     OK MaxIters 0.027s (first 0.0
28s, compile 0.000s, decode 0.116s)
  NLopt-SLSQP        HS83                          From worker 2:	CUTEst so
lve skipped for HS83 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.115s)
  NLopt-AUGLAG-LBFGS HS83                          From worker 2:	CUTEst so
lve skipped for HS83 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.116s)
  Ipopt              HS86                          From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.004s (first 0.005s, compile 0.000s, decode 0.119s)
  MadNLP             HS86                     OK Infeasible 0.096s (first 0
.113s, compile 0.000s, decode 0.117s)
  NLopt-SLSQP        HS86                          From worker 2:	CUTEst so
lve skipped for HS86 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.102s)
  NLopt-AUGLAG-LBFGS HS86                          From worker 2:	CUTEst so
lve skipped for HS86 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.116s)
  Ipopt              HS95                          From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.003s (first 0.004s, compile 0.000s, decode 0.118s)
  MadNLP             HS95                     OK Success 0.183s (first 0.20
1s, compile 0.000s, decode 0.119s)
  NLopt-SLSQP        HS95                          From worker 2:	CUTEst so
lve skipped for HS95 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.116s)
  NLopt-AUGLAG-LBFGS HS95                          From worker 2:	CUTEst so
lve skipped for HS95 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.113s)
  Ipopt              HS98                          From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.004s (first 0.005s, compile 0.000s, decode 0.117s)
  MadNLP             HS98                     OK Success 0.018s (first 0.01
8s, compile 0.000s, decode 0.103s)
  NLopt-SLSQP        HS98                          From worker 2:	CUTEst so
lve skipped for HS98 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.102s)
  NLopt-AUGLAG-LBFGS HS98                          From worker 2:	CUTEst so
lve skipped for HS98 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.115s)
  Ipopt              LSQFIT                        From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.003s (first 0.004s, compile 0.000s, decode 0.108s)
  MadNLP             LSQFIT                   OK Success 0.045s (first 0.04
1s, compile 0.000s, decode 0.098s)
  NLopt-SLSQP        LSQFIT                   OK Success 0.000s (first 0.21
3s, compile 0.209s, decode 0.101s)
  NLopt-AUGLAG-LBFGS LSQFIT                        From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.095s)
  Ipopt              QC                            From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.003s (first 0.004s, compile 0.000s, decode 0.143s)
  MadNLP             QC                       OK MaxIters 0.315s (first 0.3
27s, compile 0.000s, decode 0.139s)
  NLopt-SLSQP        QC                            From worker 2:	CUTEst so
lve skipped for QC with NLopt-SLSQP: constraint bounds are not of the cons(
x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.125s)
  NLopt-AUGLAG-LBFGS QC                            From worker 2:	CUTEst so
lve skipped for QC with NLopt-AUGLAG-LBFGS: constraint bounds are not of th
e cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.138s)
  Ipopt              S365                          From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Failure 0.001s (first 0.002s, compile 0.000s, decode 0.128s)
  MadNLP             S365                     OK Failure 0.000s (first 0.00
1s, compile 0.000s, decode 0.125s)
  NLopt-SLSQP        S365                          From worker 2:	CUTEst so
lve skipped for S365 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.111s)
  NLopt-AUGLAG-LBFGS S365                          From worker 2:	CUTEst so
lve skipped for S365 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.118s)
  Ipopt              SIMPLLPA                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.002s (first 0.003s, compile 0.000s, decode 0.096s)
  MadNLP             SIMPLLPA                 OK Success 0.001s (first 0.00
2s, compile 0.000s, decode 0.105s)
  NLopt-SLSQP        SIMPLLPA                      From worker 2:	CUTEst so
lve skipped for SIMPLLPA with NLopt-SLSQP: constraint bounds are not of the
 cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.100s)
  NLopt-AUGLAG-LBFGS SIMPLLPA                      From worker 2:	CUTEst so
lve skipped for SIMPLLPA with NLopt-AUGLAG-LBFGS: constraint bounds are not
 of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to N
Lopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.090s)
  Ipopt              STANCMIN                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.003s (first 0.003s, compile 0.000s, decode 0.111s)
  MadNLP             STANCMIN                 OK MaxIters 0.018s (first 0.0
18s, compile 0.000s, decode 0.118s)
  NLopt-SLSQP        STANCMIN                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.121s)
  NLopt-AUGLAG-LBFGS STANCMIN                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.114s)
  Ipopt              ZECEVIC2                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.003s (first 0.004s, compile 0.000s, decode 0.117s)
  MadNLP             ZECEVIC2                 OK Success 0.004s (first 0.00
5s, compile 0.000s, decode 0.112s)
  NLopt-SLSQP        ZECEVIC2                      From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.112s)
  NLopt-AUGLAG-LBFGS ZECEVIC2                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.113s)
  Ipopt              ZY2                           From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.002s (first 0.003s, compile 0.000s, decode 0.120s)
  MadNLP             ZY2                      OK MaxIters 0.059s (first 0.0
54s, compile 0.000s, decode 0.115s)
  NLopt-SLSQP        ZY2                           From worker 2:	CUTEst so
lve skipped for ZY2 with NLopt-SLSQP: constraint bounds are not of the cons
(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.116s)
  NLopt-AUGLAG-LBFGS ZY2                           From worker 2:	CUTEst so
lve skipped for ZY2 with NLopt-AUGLAG-LBFGS: constraint bounds are not of t
he cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.117s)
  Ipopt              AIRPORT                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.028s (first 0.030s, compile 0.000s, decode 0.122s)
  MadNLP             AIRPORT                  OK MaxIters 0.402s (first 0.4
06s, compile 0.000s, decode 0.115s)
  NLopt-SLSQP        AIRPORT                  OK Success 0.121s (first 0.12
5s, compile 0.000s, decode 0.117s)
  NLopt-AUGLAG-LBFGS AIRPORT                       From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK Success 0.030s (first 0.035s, compile 0.000s, decode 0.116s)
  Ipopt              DEMBO7                        From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.012s (first 0.015s, compile 0.000s, decode 0.133s)
  MadNLP             DEMBO7                   OK MaxIters 0.071s (first 0.0
67s, compile 0.000s, decode 0.131s)
  NLopt-SLSQP        DEMBO7                        From worker 2:	CUTEst so
lve skipped for DEMBO7 with NLopt-SLSQP: constraint bounds are not of the c
ons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.126s)
  NLopt-AUGLAG-LBFGS DEMBO7                        From worker 2:	CUTEst so
lve skipped for DEMBO7 with NLopt-AUGLAG-LBFGS: constraint bounds are not o
f the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLo
pt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.124s)
  Ipopt              HIMMELBI                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.029s (first 0.033s, compile 0.000s, decode 0.124s)
  MadNLP             HIMMELBI                 OK MaxIters 0.115s (first 0.1
19s, compile 0.000s, decode 0.116s)
  NLopt-SLSQP        HIMMELBI                      From worker 2:	CUTEst so
lve skipped for HIMMELBI with NLopt-SLSQP: constraint bounds are not of the
 cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.127s)
  NLopt-AUGLAG-LBFGS HIMMELBI                      From worker 2:	CUTEst so
lve skipped for HIMMELBI with NLopt-AUGLAG-LBFGS: constraint bounds are not
 of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to N
Lopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.119s)
  Ipopt              HS116                         From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.008s (first 0.009s, compile 0.000s, decode 0.113s)
  MadNLP             HS116                    OK MaxIters 0.040s (first 0.0
47s, compile 0.000s, decode 0.115s)
  NLopt-SLSQP        HS116                         From worker 2:	CUTEst so
lve skipped for HS116 with NLopt-SLSQP: constraint bounds are not of the co
ns(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.117s)
  NLopt-AUGLAG-LBFGS HS116                         From worker 2:	CUTEst so
lve skipped for HS116 with NLopt-AUGLAG-LBFGS: constraint bounds are not of
 the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLop
t
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.116s)
  Ipopt              HS117                         From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.008s (first 0.010s, compile 0.000s, decode 0.111s)
  MadNLP             HS117                    OK Success 0.081s (first 0.07
8s, compile 0.000s, decode 0.106s)
  NLopt-SLSQP        HS117                         From worker 2:	CUTEst so
lve skipped for HS117 with NLopt-SLSQP: constraint bounds are not of the co
ns(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.107s)
  NLopt-AUGLAG-LBFGS HS117                         From worker 2:	CUTEst so
lve skipped for HS117 with NLopt-AUGLAG-LBFGS: constraint bounds are not of
 the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLop
t
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.123s)
  Ipopt              HS118                         From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.005s (first 0.006s, compile 0.000s, decode 0.115s)
  MadNLP             HS118                    OK Infeasible 0.120s (first 0
.125s, compile 0.000s, decode 0.113s)
  NLopt-SLSQP        HS118                         From worker 2:	CUTEst so
lve skipped for HS118 with NLopt-SLSQP: constraint bounds are not of the co
ns(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.100s)
  NLopt-AUGLAG-LBFGS HS118                         From worker 2:	CUTEst so
lve skipped for HS118 with NLopt-AUGLAG-LBFGS: constraint bounds are not of
 the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLop
t
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.102s)
  Ipopt              KISSING2                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.540s (first 0.664s, compile 0.000s, decode 0.136s)
  MadNLP             KISSING2                 OK MaxIters 6.487s (first 6.6
23s, compile 0.000s, decode 0.121s)
  NLopt-SLSQP        KISSING2                      From worker 2:	CUTEst so
lve skipped for KISSING2 with NLopt-SLSQP: constraint bounds are not of the
 cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.122s)
  NLopt-AUGLAG-LBFGS KISSING2                      From worker 2:	CUTEst so
lve skipped for KISSING2 with NLopt-AUGLAG-LBFGS: constraint bounds are not
 of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to N
Lopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.119s)
  Ipopt              OPTPRLOC                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.006s (first 0.007s, compile 0.000s, decode 0.119s)
  MadNLP             OPTPRLOC                 OK Success 0.055s (first 0.06
2s, compile 0.000s, decode 0.116s)
  NLopt-SLSQP        OPTPRLOC                      From worker 2:	CUTEst so
lve skipped for OPTPRLOC with NLopt-SLSQP: constraint bounds are not of the
 cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.115s)
  NLopt-AUGLAG-LBFGS OPTPRLOC                      From worker 2:	CUTEst so
lve skipped for OPTPRLOC with NLopt-AUGLAG-LBFGS: constraint bounds are not
 of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to N
Lopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.114s)
  Ipopt              CLEUVEN7                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 25.149s (first 25.322s, compile 0.000s, decode 0.173s)
  MadNLP             CLEUVEN7                 OK MaxIters 44.969s (first 44
.822s, compile 0.000s, decode 0.174s)
  NLopt-SLSQP        CLEUVEN7                      From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.151s)
  NLopt-AUGLAG-LBFGS CLEUVEN7                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.167s)
  Ipopt              HYDROELM                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 1.231s (first 1.018s, compile 0.000s, decode 0.134s)
  MadNLP             HYDROELM                 OK MaxIters 17.394s (first 17
.782s, compile 0.000s, decode 0.128s)
  NLopt-SLSQP        HYDROELM                      From worker 2:	CUTEst so
lve skipped for HYDROELM with NLopt-SLSQP: constraint bounds are not of the
 cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.127s)
  NLopt-AUGLAG-LBFGS HYDROELM                      From worker 2:	CUTEst so
lve skipped for HYDROELM with NLopt-AUGLAG-LBFGS: constraint bounds are not
 of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to N
Lopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.151s)
  Ipopt              HYDROELS                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.101s (first 0.070s, compile 0.000s, decode 0.172s)
  MadNLP             HYDROELS                 OK MaxIters 1.897s (first 2.1
26s, compile 0.000s, decode 0.123s)
  NLopt-SLSQP        HYDROELS                      From worker 2:	CUTEst so
lve skipped for HYDROELS with NLopt-SLSQP: constraint bounds are not of the
 cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.126s)
  NLopt-AUGLAG-LBFGS HYDROELS                      From worker 2:	CUTEst so
lve skipped for HYDROELS with NLopt-AUGLAG-LBFGS: constraint bounds are not
 of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to N
Lopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.125s)
  Ipopt              LEUVEN7                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 34.750s (first 34.687s, compile 0.000s, decode 0.168s)
  MadNLP             LEUVEN7                  OK MaxIters 59.849s (first 59
.861s, compile 0.000s, decode 0.168s)
  NLopt-SLSQP        LEUVEN7                       From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.166s)
  NLopt-AUGLAG-LBFGS LEUVEN7                       From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.183s)
  Ipopt              PRIMAL1                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.071s (first 0.043s, compile 0.000s, decode 0.110s)
  MadNLP             PRIMAL1                  OK Success 1.273s (first 1.48
4s, compile 0.000s, decode 0.116s)
  NLopt-SLSQP        PRIMAL1                  OK Success 0.145s (first 0.14
6s, compile 0.000s, decode 0.116s)
  NLopt-AUGLAG-LBFGS PRIMAL1                       From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK Success 0.070s (first 0.074s, compile 0.000s, decode 0.108s)
  Ipopt              PRIMAL2                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.120s (first 0.205s, compile 0.000s, decode 0.119s)
  MadNLP             PRIMAL2                  OK Success 2.758s (first 3.09
7s, compile 0.000s, decode 0.135s)
  NLopt-SLSQP        PRIMAL2                  OK Success 0.828s (first 0.82
9s, compile 0.000s, decode 0.108s)
  NLopt-AUGLAG-LBFGS PRIMAL2                       From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK Success 0.097s (first 0.100s, compile 0.000s, decode 0.114s)
  Ipopt              PRIMAL3                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.150s (first 0.234s, compile 0.000s, decode 0.124s)
  MadNLP             PRIMAL3                  OK MaxIters 26.739s (first 26
.397s, compile 0.000s, decode 0.130s)
  NLopt-SLSQP        PRIMAL3                  OK Success 1.252s (first 1.25
6s, compile 0.000s, decode 0.120s)
  NLopt-AUGLAG-LBFGS PRIMAL3                       From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK Success 0.242s (first 0.227s, compile 0.000s, decode 0.124s)
  Ipopt              PRIMALC1                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.107s (first 0.108s, compile 0.000s, decode 0.108s)
  MadNLP             PRIMALC1                 OK MaxIters 0.217s (first 0.3
34s, compile 0.000s, decode 0.104s)
  NLopt-SLSQP        PRIMALC1                 OK Success 0.113s (first 0.11
5s, compile 0.000s, decode 0.103s)
  NLopt-AUGLAG-LBFGS PRIMALC1                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK Success 0.012s (first 0.009s, compile 0.000s, decode 0.105s)
  Ipopt              PRIMALC2                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.027s (first 0.028s, compile 0.000s, decode 0.134s)
  MadNLP             PRIMALC2                 OK MaxIters 0.143s (first 0.1
48s, compile 0.000s, decode 0.119s)
  NLopt-SLSQP        PRIMALC2                 OK Success 0.129s (first 0.12
9s, compile 0.000s, decode 0.101s)
  NLopt-AUGLAG-LBFGS PRIMALC2                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK Success 0.013s (first 0.017s, compile 0.000s, decode 0.105s)
  Ipopt              PRIMALC5                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.050s (first 0.054s, compile 0.000s, decode 0.110s)
  MadNLP             PRIMALC5                 OK Infeasible 0.443s (first 0
.448s, compile 0.000s, decode 0.104s)
  NLopt-SLSQP        PRIMALC5                 OK Success 0.253s (first 0.25
4s, compile 0.000s, decode 0.101s)
  NLopt-AUGLAG-LBFGS PRIMALC5                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK Success 0.015s (first 0.017s, compile 0.000s, decode 0.102s)
  Ipopt              PRIMALC8                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 0.490s (first 0.611s, compile 0.000s, decode 0.110s)
  MadNLP             PRIMALC8                 OK MaxIters 0.441s (first 0.4
29s, compile 0.000s, decode 0.110s)
  NLopt-SLSQP        PRIMALC8                 OK Success 2.491s (first 2.49
4s, compile 0.000s, decode 0.106s)
  NLopt-AUGLAG-LBFGS PRIMALC8                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/TvAnm/src/cache.jl:116
 OK MaxIters 0.063s (first 0.066s, compile 0.000s, decode 0.107s)
  Ipopt              SINROSNB                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK Success 24.847s (first 27.861s, compile 0.000s, decode 0.119s)
  MadNLP             SINROSNB                 OK MaxIters 71.324s (first 75
.098s, compile 0.000s, decode 0.158s)
  NLopt-SLSQP        SINROSNB                      From worker 2:	CUTEst so
lve skipped for SINROSNB with NLopt-SLSQP: constraint bounds are not of the
 cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.121s)
  NLopt-AUGLAG-LBFGS SINROSNB                      From worker 2:	CUTEst so
lve skipped for SINROSNB with NLopt-AUGLAG-LBFGS: constraint bounds are not
 of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to N
Lopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.120s)
  bounded inequality constrained: 130/130 attempted rows completed (100.0%)
; 70 skipped; status: OK=130, SKIPPED=70
400×19 DataFrame
 Row │ category                        problem    solver              solve
r_c ⋯
     │ String                          String     String              Strin
g   ⋯
─────┼─────────────────────────────────────────────────────────────────────
─────
   1 │ bounded equality constrained    AIRCRFTA   Ipopt               inter
ior ⋯
   2 │ bounded equality constrained    AIRCRFTA   MadNLP              inter
ior
   3 │ bounded equality constrained    AIRCRFTA   NLopt-SLSQP         seque
nti
   4 │ bounded equality constrained    AIRCRFTA   NLopt-AUGLAG-LBFGS  augme
nte
   5 │ bounded equality constrained    HATFLDANE  Ipopt               inter
ior ⋯
   6 │ bounded equality constrained    HATFLDANE  MadNLP              inter
ior
   7 │ bounded equality constrained    HATFLDANE  NLopt-SLSQP         seque
nti
   8 │ bounded equality constrained    HATFLDANE  NLopt-AUGLAG-LBFGS  augme
nte
  ⋮  │               ⋮                     ⋮              ⋮                
    ⋱
 394 │ bounded inequality constrained  PRIMALC8   MadNLP              inter
ior ⋯
 395 │ bounded inequality constrained  PRIMALC8   NLopt-SLSQP         seque
nti
 396 │ bounded inequality constrained  PRIMALC8   NLopt-AUGLAG-LBFGS  augme
nte
 397 │ bounded inequality constrained  SINROSNB   Ipopt               inter
ior
 398 │ bounded inequality constrained  SINROSNB   MadNLP              inter
ior ⋯
 399 │ bounded inequality constrained  SINROSNB   NLopt-SLSQP         seque
nti
 400 │ bounded inequality constrained  SINROSNB   NLopt-AUGLAG-LBFGS  augme
nte
                                                 16 columns and 385 rows om
itted
```





## Summary

`summarize_results` groups rows by category and solver. `completion_rate` is the share of
runs with `status == "OK"`, i.e. the solver returned at all. `success_rate` is the share
of runs whose return code is in `SUCCESS_RETCODES` (`Success`, `Terminated`,
`FirstOrderOptimal`). Runs that stopped at `MaxIters` or `MaxTime` count as completed but
not successful. `median_secs` is the median of the per-run time described above over all
rows for that category and solver, including unsuccessful ones. No solution-quality
metric (objective value, KKT residual, constraint violation) is recorded yet; see #1857.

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
  Success: 179
  SKIPPED: 81
  Failure: 60
  MaxIters: 56
  Infeasible: 23
  MaxTime: 1

Summary (local convergence-based solvers; success = return code in FirstOrd
erOptimal/Success/Terminated):
8×14 DataFrame
 Row │ category                        solver_class          solver        
    ⋯
     │ String                          String                String        
    ⋯
─────┼─────────────────────────────────────────────────────────────────────
─────
   1 │ bounded equality constrained    augmented Lagrangian  NLopt-AUGLAG-L
BFG ⋯
   2 │ bounded equality constrained    interior point        Ipopt
   3 │ bounded equality constrained    interior point        MadNLP
   4 │ bounded equality constrained    sequential quadratic  NLopt-SLSQP
   5 │ bounded inequality constrained  augmented Lagrangian  NLopt-AUGLAG-L
BFG ⋯
   6 │ bounded inequality constrained  interior point        Ipopt
   7 │ bounded inequality constrained  interior point        MadNLP
   8 │ bounded inequality constrained  sequential quadratic  NLopt-SLSQP
                                                              12 columns om
itted
```


![](figures/CUTEst_bounded_4_1.png)
![](figures/CUTEst_bounded_4_2.png)
![](figures/CUTEst_bounded_4_3.png)
![](figures/CUTEst_bounded_4_4.png)
![](figures/CUTEst_bounded_4_5.png)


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

