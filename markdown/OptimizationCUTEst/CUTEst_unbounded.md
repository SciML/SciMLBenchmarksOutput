---
author: "Prashant Andoriya"
title: "CUTEst Unbounded Constrained Optimization.jl Benchmarks"
---


# CUTEst Unbounded Constrained Optimization.jl Benchmarks

This benchmark runs constrained problems with free variables from the
[CUTEst](https://github.com/JuliaSmoothOptimizers/CUTEst.jl) test set through the
Optimization.jl interface using `OptimizationNLPModels`. Two candidate pools are used:

  - equality constrained: `CUTEst.select_sif_problems(min_con = 1, only_equ_con = true, only_free_var = true)`
  - inequality constrained: `CUTEst.select_sif_problems(min_con = 1, only_ineq_con = true, only_free_var = true)`

`min_con = 1` requires at least one general (linear or nonlinear) constraint,
`only_equ_con` keeps problems whose constraints are all equalities, `only_ineq_con` keeps
problems with no equality constraints, and `only_free_var = true` keeps only problems in
which every variable is free (no lower or upper bounds). The companion `CUTEst_bounded`
page includes problems with at least one bounded variable, so the two pages have disjoint
variable-bound categories that cover their eligible equality and inequality pools.

All four CUTEst pages in this folder share the harness in `cutest_benchmark_utils.jl`,
which defines the selection constants, the solver constructors, the run loop, and the
summary and plotting helpers. The prose below describes the harness as it stands;
refinements to the solver sets, solution-quality metrics, performance profiles, problem
selection, and timing methodology are tracked in
[SciMLBenchmarks#1857](https://github.com/SciML/SciMLBenchmarks.jl/issues/1857).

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

unbounded_equality_problems = select_safe_problems(free_equality_candidates)
unbounded_inequality_problems = select_safe_problems(free_inequality_candidates)

println("Selected unbounded equality-constrained problems: ",
    length(unbounded_equality_problems))
println(join(unbounded_equality_problems, ", "))
println("Selected unbounded inequality-constrained problems: ",
    length(unbounded_inequality_problems))
println(join(unbounded_inequality_problems, ", "))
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
Selected 50 of 194 eligible problems (selected/eligible per bucket): 1-10 v
ars: 18/151, 11-100 vars: 17/28, 101-1000 vars: 15/15
Selected 50 of 63 eligible problems (selected/eligible per bucket): 1-10 va
rs: 39/52, 11-100 vars: 8/8, 101-1000 vars: 3/3
Selected unbounded equality-constrained problems: 50
ARGAUSS, BROWNDENE, BT6, CERI651D, DENSCHNBNE, EGGCRATENE, GAUSS2, HATFLDF,
 HIMMELBFNE, HS42, HS6, JENSMPNE, MARATOS, MISRA1C, PENLT2NE, RAT43, STRTCH
DVNE, ZANGWIL3, BA-L1, CHNRSBNE, CHNRSNBMNE, ERRINRSMNE, HYDCAR20, HYDCAR6,
 LUKSAN11, LUKSAN13, LUKSAN14, LUKSAN16, LUKSAN21, MANCINONE, METHANB8, MSS
1, OSBORNE2, QINGNE, WATSONNE, 10FOLDTR, ARGLALE, ARGLBLE, ARGLCLE, ARGTRIG
, ARWHDNE, BROWNALE, CHANDHEU, COATINGNE, ELEC, EXTROSNBNE, KSS, MSS2, SPIN
2, SPIN2OP
Selected unbounded inequality-constrained problems: 50
CB2, CB3, CHACONN2, CONGIGMZ, DEMYMALO, ELATTAR, EXPFITA, EXPFITB, GIGOMEZ1
, GIGOMEZ2, GIGOMEZ3, HS10, HS100, HS100MOD, HS113, HS12, HS22, HS29, HS43,
 HS88, HS90, HS91, KIWCRESC, MADSEN, MAKELA1, MIFFLIN1, MIFFLIN2, MINMAXBD,
 PENTAGON, POLAK1, POLAK4, POLAK6, PT, ROSENMMX, SNAKE, SPIRAL, TFI1, TFI3,
 WOMFLET, GOFFIN, HAIFAM, HAIFAS, LHAIFAM, MAKELA3, MAKELA4, POLAK2, POLAK3
, GMNCASE1, GMNCASE4, MADSSCHJ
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
unbounded_results = vcat(
    run_benchmarks("unbounded equality constrained", unbounded_equality_problems,
        CONSTRAINED_SOLVERS),
    run_benchmarks("unbounded inequality constrained", unbounded_inequality_problems,
        CONSTRAINED_SOLVERS),
)

display(unbounded_results)
```

```
Hard timeout: 240.0s per solve (worker process)
      From worker 2:	[ Info: Using local problem directory: /home/fleet/.ju
lia/artifacts/447005f21c5764d18f6ace9915318fb802f6c548/optrove-sif-0b335a4b
1a3c
      From worker 2:	[ Info: Call set_mastsif() if you want to use the full
 SIF collection.
Benchmark worker 2 ready (startup 17.2s)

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
 OK Success first 11.208s compile 11.188s clean 0.007s (total 14.030s)
  MadNLP             HS35                     OK Success first 10.701s comp
ile 10.652s clean 0.045s (total 11.015s)
  NLopt-SLSQP        HS35                          From worker 2:	CUTEst so
lve skipped for HS35 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED first 0.000s compile 0.000s clean 0.000s (total 0.502s)
  NLopt-AUGLAG-LBFGS HS35                          From worker 2:	CUTEst so
lve skipped for HS35 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED first 0.000s compile 0.000s clean 0.000s (total 0.502s)

Running unbounded equality constrained benchmarks
Problems: 50
Solvers: Ipopt, MadNLP, NLopt-SLSQP, NLopt-AUGLAG-LBFGS
Per-solve time cap: 90.0 s
  Ipopt              ARGAUSS                       From worker 2:	┌ Info: V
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
 OK Failure 0.002s (first 0.466s, compile 0.462s, decode 0.152s)
  MadNLP             ARGAUSS                  OK Infeasible 0.001s (first 7
.987s, compile 7.985s, decode 0.154s)
  NLopt-SLSQP        ARGAUSS                       From worker 2:	CUTEst so
lve skipped for ARGAUSS with NLopt-SLSQP: SLSQP supports at most nvar equal
ity constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.158s)
  NLopt-AUGLAG-LBFGS ARGAUSS                       From worker 2:	┌ Warning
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
 OK Failure 0.001s (first 1.354s, compile 1.335s, decode 0.159s)
  Ipopt              BROWNDENE                     From worker 2:	┌ Info: V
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
 OK Failure 0.002s (first 0.002s, compile 0.000s, decode 0.152s)
  MadNLP             BROWNDENE                OK Infeasible 0.000s (first 0
.001s, compile 0.000s, decode 0.152s)
  NLopt-SLSQP        BROWNDENE                     From worker 2:	CUTEst so
lve skipped for BROWNDENE with NLopt-SLSQP: SLSQP supports at most nvar equ
ality constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.154s)
  NLopt-AUGLAG-LBFGS BROWNDENE                     From worker 2:	┌ Warning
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
 OK Failure 0.001s (first 0.001s, compile 0.000s, decode 0.153s)
  Ipopt              BT6                           From worker 2:	┌ Info: V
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
 OK Success 0.010s (first 0.029s, compile 0.018s, decode 0.177s)
  MadNLP             BT6                      OK Success 0.014s (first 0.01
4s, compile 0.000s, decode 0.171s)
  NLopt-SLSQP        BT6                      OK Success 0.000s (first 0.16
9s, compile 0.169s, decode 0.177s)
  NLopt-AUGLAG-LBFGS BT6                           From worker 2:	┌ Warning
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
 OK Success 0.001s (first 0.002s, compile 0.000s, decode 0.176s)
  Ipopt              CERI651D                      From worker 2:	┌ Info: V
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
 OK Failure 0.002s (first 0.002s, compile 0.000s, decode 0.199s)
  MadNLP             CERI651D                 OK Infeasible 0.000s (first 0
.001s, compile 0.000s, decode 0.200s)
  NLopt-SLSQP        CERI651D                      From worker 2:	CUTEst so
lve skipped for CERI651D with NLopt-SLSQP: SLSQP supports at most nvar equa
lity constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.196s)
  NLopt-AUGLAG-LBFGS CERI651D                      From worker 2:	┌ Warning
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
 OK MaxIters 0.041s (first 0.022s, compile 0.000s, decode 0.203s)
  Ipopt              DENSCHNBNE                    From worker 2:	┌ Info: V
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
 OK Failure 0.002s (first 0.003s, compile 0.000s, decode 0.152s)
  MadNLP             DENSCHNBNE               OK Infeasible 0.000s (first 0
.001s, compile 0.000s, decode 0.152s)
  NLopt-SLSQP        DENSCHNBNE                    From worker 2:	CUTEst so
lve skipped for DENSCHNBNE with NLopt-SLSQP: SLSQP supports at most nvar eq
uality constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.152s)
  NLopt-AUGLAG-LBFGS DENSCHNBNE                    From worker 2:	┌ Warning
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
 OK Success 0.000s (first 0.001s, compile 0.000s, decode 0.151s)
  Ipopt              EGGCRATENE                    From worker 2:	┌ Info: V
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
 OK Failure 0.002s (first 0.002s, compile 0.000s, decode 0.150s)
  MadNLP             EGGCRATENE               OK Infeasible 0.000s (first 0
.001s, compile 0.000s, decode 0.151s)
  NLopt-SLSQP        EGGCRATENE                    From worker 2:	CUTEst so
lve skipped for EGGCRATENE with NLopt-SLSQP: SLSQP supports at most nvar eq
uality constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.145s)
  NLopt-AUGLAG-LBFGS EGGCRATENE                    From worker 2:	┌ Warning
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
 OK Failure 0.000s (first 0.001s, compile 0.000s, decode 0.151s)
  Ipopt              GAUSS2                        From worker 2:	┌ Info: V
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
 OK Failure 0.002s (first 0.003s, compile 0.000s, decode 0.201s)
  MadNLP             GAUSS2                   OK Infeasible 0.001s (first 0
.001s, compile 0.000s, decode 0.172s)
  NLopt-SLSQP        GAUSS2                        From worker 2:	CUTEst so
lve skipped for GAUSS2 with NLopt-SLSQP: SLSQP supports at most nvar equali
ty constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.175s)
  NLopt-AUGLAG-LBFGS GAUSS2                        From worker 2:	┌ Warning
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
 OK Failure 0.014s (first 0.040s, compile 0.000s, decode 0.176s)
  Ipopt              HATFLDF                       From worker 2:	┌ Info: V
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
 OK Infeasible 0.023s (first 0.032s, compile 0.000s, decode 0.155s)
  MadNLP             HATFLDF                  OK MaxIters 0.069s (first 0.0
99s, compile 0.029s, decode 0.155s)
  NLopt-SLSQP        HATFLDF                  OK MaxIters 0.002s (first 0.0
03s, compile 0.000s, decode 0.161s)
  NLopt-AUGLAG-LBFGS HATFLDF                       From worker 2:	┌ Warning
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
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.153s)
  Ipopt              HIMMELBFNE                    From worker 2:	┌ Info: V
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
 OK Failure 0.002s (first 0.002s, compile 0.000s, decode 0.163s)
  MadNLP             HIMMELBFNE               OK Infeasible 0.000s (first 0
.001s, compile 0.000s, decode 0.165s)
  NLopt-SLSQP        HIMMELBFNE                    From worker 2:	CUTEst so
lve skipped for HIMMELBFNE with NLopt-SLSQP: SLSQP supports at most nvar eq
uality constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.163s)
  NLopt-AUGLAG-LBFGS HIMMELBFNE                    From worker 2:	┌ Warning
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
 OK Failure 0.000s (first 0.001s, compile 0.000s, decode 0.165s)
  Ipopt              HS42                          From worker 2:	┌ Info: V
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
 OK Success 0.005s (first 0.006s, compile 0.000s, decode 0.151s)
  MadNLP             HS42                     OK Success 0.121s (first 0.10
2s, compile 0.000s, decode 0.152s)
  NLopt-SLSQP        HS42                     OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.151s)
  NLopt-AUGLAG-LBFGS HS42                          From worker 2:	┌ Warning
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
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.153s)
  Ipopt              HS6                           From worker 2:	┌ Info: V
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
 OK Success 0.005s (first 0.006s, compile 0.000s, decode 0.154s)
  MadNLP             HS6                      OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.159s)
  NLopt-SLSQP        HS6                      OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.153s)
  NLopt-AUGLAG-LBFGS HS6                           From worker 2:	┌ Warning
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
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.158s)
  Ipopt              JENSMPNE                      From worker 2:	┌ Info: V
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
 OK Failure 0.001s (first 0.002s, compile 0.000s, decode 0.146s)
  MadNLP             JENSMPNE                 OK Infeasible 0.000s (first 0
.001s, compile 0.000s, decode 0.153s)
  NLopt-SLSQP        JENSMPNE                      From worker 2:	CUTEst so
lve skipped for JENSMPNE with NLopt-SLSQP: SLSQP supports at most nvar equa
lity constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.155s)
  NLopt-AUGLAG-LBFGS JENSMPNE                      From worker 2:	┌ Warning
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
 OK Failure 0.001s (first 0.001s, compile 0.000s, decode 0.153s)
  Ipopt              MARATOS                       From worker 2:	┌ Info: V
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
 OK Success 0.002s (first 0.003s, compile 0.000s, decode 0.150s)
  MadNLP             MARATOS                  OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.150s)
  NLopt-SLSQP        MARATOS                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.152s)
  NLopt-AUGLAG-LBFGS MARATOS                       From worker 2:	┌ Warning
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
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.149s)
  Ipopt              MISRA1C                       From worker 2:	┌ Info: V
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
 OK Failure 0.001s (first 0.002s, compile 0.000s, decode 0.150s)
  MadNLP             MISRA1C                  OK Infeasible 0.000s (first 0
.001s, compile 0.000s, decode 0.156s)
  NLopt-SLSQP        MISRA1C                       From worker 2:	CUTEst so
lve skipped for MISRA1C with NLopt-SLSQP: SLSQP supports at most nvar equal
ity constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.154s)
  NLopt-AUGLAG-LBFGS MISRA1C                       From worker 2:	┌ Warning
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
 OK Failure 0.001s (first 0.002s, compile 0.000s, decode 0.157s)
  Ipopt              PENLT2NE                      From worker 2:	┌ Info: V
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
 OK Failure 0.001s (first 0.002s, compile 0.000s, decode 0.154s)
  MadNLP             PENLT2NE                 OK Infeasible 0.000s (first 0
.001s, compile 0.000s, decode 0.153s)
  NLopt-SLSQP        PENLT2NE                      From worker 2:	CUTEst so
lve skipped for PENLT2NE with NLopt-SLSQP: SLSQP supports at most nvar equa
lity constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.156s)
  NLopt-AUGLAG-LBFGS PENLT2NE                      From worker 2:	┌ Warning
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
 OK MaxIters 0.009s (first 0.009s, compile 0.000s, decode 0.155s)
  Ipopt              RAT43                         From worker 2:	┌ Info: V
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
 OK Failure 0.001s (first 0.002s, compile 0.000s, decode 0.170s)
  MadNLP             RAT43                    OK Infeasible 0.000s (first 0
.001s, compile 0.000s, decode 0.171s)
  NLopt-SLSQP        RAT43                         From worker 2:	CUTEst so
lve skipped for RAT43 with NLopt-SLSQP: SLSQP supports at most nvar equalit
y constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.166s)
  NLopt-AUGLAG-LBFGS RAT43                         From worker 2:	┌ Warning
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
 OK Failure 0.001s (first 0.001s, compile 0.000s, decode 0.172s)
  Ipopt              STRTCHDVNE                    From worker 2:	┌ Info: V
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
 OK Success 0.005s (first 0.006s, compile 0.000s, decode 0.163s)
  MadNLP             STRTCHDVNE               OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.170s)
  NLopt-SLSQP        STRTCHDVNE               OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.169s)
  NLopt-AUGLAG-LBFGS STRTCHDVNE                    From worker 2:	┌ Warning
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
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.171s)
  Ipopt              ZANGWIL3                      From worker 2:	┌ Info: V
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
 OK Success 0.002s (first 0.003s, compile 0.000s, decode 0.133s)
  MadNLP             ZANGWIL3                 OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.135s)
  NLopt-SLSQP        ZANGWIL3                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.134s)
  NLopt-AUGLAG-LBFGS ZANGWIL3                      From worker 2:	┌ Warning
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
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.133s)
  Ipopt              BA-L1                         From worker 2:	┌ Info: V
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
 OK Success 0.003s (first 0.004s, compile 0.000s, decode 0.576s)
  MadNLP             BA-L1                    OK Success 0.001s (first 0.00
2s, compile 0.000s, decode 0.583s)
  NLopt-SLSQP        BA-L1                    OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.678s)
  NLopt-AUGLAG-LBFGS BA-L1                         From worker 2:	┌ Warning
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
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.662s)
  Ipopt              CHNRSBNE                      From worker 2:	┌ Info: V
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
 OK Failure 0.003s (first 0.003s, compile 0.000s, decode 0.173s)
  MadNLP             CHNRSBNE                 OK Infeasible 0.001s (first 0
.001s, compile 0.000s, decode 0.152s)
  NLopt-SLSQP        CHNRSBNE                      From worker 2:	CUTEst so
lve skipped for CHNRSBNE with NLopt-SLSQP: SLSQP supports at most nvar equa
lity constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.156s)
  NLopt-AUGLAG-LBFGS CHNRSBNE                      From worker 2:	┌ Warning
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
 OK Success 0.010s (first 0.010s, compile 0.000s, decode 0.159s)
  Ipopt              CHNRSNBMNE                    From worker 2:	┌ Info: V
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
 OK Failure 0.002s (first 0.026s, compile 0.000s, decode 0.151s)
  MadNLP             CHNRSNBMNE               OK Infeasible 0.001s (first 0
.001s, compile 0.000s, decode 0.155s)
  NLopt-SLSQP        CHNRSNBMNE                    From worker 2:	CUTEst so
lve skipped for CHNRSNBMNE with NLopt-SLSQP: SLSQP supports at most nvar eq
uality constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.152s)
  NLopt-AUGLAG-LBFGS CHNRSNBMNE                    From worker 2:	┌ Warning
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
 OK Success 0.018s (first 0.012s, compile 0.000s, decode 0.157s)
  Ipopt              ERRINRSMNE                    From worker 2:	┌ Info: V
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
 OK Failure 0.002s (first 0.003s, compile 0.000s, decode 0.150s)
  MadNLP             ERRINRSMNE               OK Infeasible 0.001s (first 0
.001s, compile 0.000s, decode 0.155s)
  NLopt-SLSQP        ERRINRSMNE                    From worker 2:	CUTEst so
lve skipped for ERRINRSMNE with NLopt-SLSQP: SLSQP supports at most nvar eq
uality constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.151s)
  NLopt-AUGLAG-LBFGS ERRINRSMNE                    From worker 2:	┌ Warning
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
 OK Failure 0.016s (first 0.019s, compile 0.000s, decode 0.153s)
  Ipopt              HYDCAR20                      From worker 2:	┌ Info: V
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
 OK Success 0.014s (first 0.015s, compile 0.000s, decode 0.212s)
  MadNLP             HYDCAR20                 OK Success 0.013s (first 0.01
9s, compile 0.000s, decode 0.213s)
  NLopt-SLSQP        HYDCAR20                 OK Success 0.032s (first 0.03
2s, compile 0.000s, decode 0.213s)
  NLopt-AUGLAG-LBFGS HYDCAR20                      From worker 2:	┌ Warning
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
 OK MaxIters 0.140s (first 0.142s, compile 0.000s, decode 0.212s)
  Ipopt              HYDCAR6                       From worker 2:	┌ Info: V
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
 OK Success 0.003s (first 0.005s, compile 0.000s, decode 0.198s)
  MadNLP             HYDCAR6                  OK Success 0.001s (first 0.00
2s, compile 0.000s, decode 0.207s)
  NLopt-SLSQP        HYDCAR6                  OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.207s)
  NLopt-AUGLAG-LBFGS HYDCAR6                       From worker 2:	┌ Warning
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
 OK MaxIters 0.029s (first 0.031s, compile 0.000s, decode 0.209s)
  Ipopt              LUKSAN11                      From worker 2:	┌ Info: V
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
 OK Failure 0.010s (first 0.006s, compile 0.000s, decode 0.158s)
  MadNLP             LUKSAN11                 OK Infeasible 0.002s (first 0
.002s, compile 0.000s, decode 0.156s)
  NLopt-SLSQP        LUKSAN11                      From worker 2:	CUTEst so
lve skipped for LUKSAN11 with NLopt-SLSQP: SLSQP supports at most nvar equa
lity constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.157s)
  NLopt-AUGLAG-LBFGS LUKSAN11                      From worker 2:	┌ Warning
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
 OK MaxIters 0.230s (first 0.448s, compile 0.000s, decode 0.177s)
  Ipopt              LUKSAN13                      From worker 2:	┌ Info: V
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
 OK Failure 0.011s (first 0.009s, compile 0.000s, decode 0.163s)
  MadNLP             LUKSAN13                 OK Infeasible 0.002s (first 0
.002s, compile 0.000s, decode 0.164s)
  NLopt-SLSQP        LUKSAN13                      From worker 2:	CUTEst so
lve skipped for LUKSAN13 with NLopt-SLSQP: SLSQP supports at most nvar equa
lity constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.164s)
  NLopt-AUGLAG-LBFGS LUKSAN13                      From worker 2:	┌ Warning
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
 OK Failure 0.022s (first 0.025s, compile 0.000s, decode 0.164s)
  Ipopt              LUKSAN14                      From worker 2:	┌ Info: V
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
 OK Failure 0.010s (first 0.009s, compile 0.000s, decode 0.159s)
  MadNLP             LUKSAN14                 OK Infeasible 0.002s (first 0
.002s, compile 0.000s, decode 0.152s)
  NLopt-SLSQP        LUKSAN14                      From worker 2:	CUTEst so
lve skipped for LUKSAN14 with NLopt-SLSQP: SLSQP supports at most nvar equa
lity constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.160s)
  NLopt-AUGLAG-LBFGS LUKSAN14                      From worker 2:	┌ Warning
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
 OK Failure 0.028s (first 0.230s, compile 0.000s, decode 0.154s)
  Ipopt              LUKSAN16                      From worker 2:	┌ Info: V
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
 OK Failure 0.011s (first 0.007s, compile 0.000s, decode 0.191s)
  MadNLP             LUKSAN16                 OK Infeasible 0.003s (first 0
.003s, compile 0.000s, decode 0.168s)
  NLopt-SLSQP        LUKSAN16                      From worker 2:	CUTEst so
lve skipped for LUKSAN16 with NLopt-SLSQP: SLSQP supports at most nvar equa
lity constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.169s)
  NLopt-AUGLAG-LBFGS LUKSAN16                      From worker 2:	┌ Warning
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
 OK Failure 0.007s (first 0.016s, compile 0.000s, decode 0.190s)
  Ipopt              LUKSAN21                      From worker 2:	┌ Info: V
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
 OK Success 0.011s (first 0.012s, compile 0.000s, decode 0.154s)
  MadNLP             LUKSAN21                 OK Success 0.008s (first 0.00
9s, compile 0.000s, decode 0.153s)
  NLopt-SLSQP        LUKSAN21                 OK Success 0.012s (first 0.01
2s, compile 0.000s, decode 0.154s)
  NLopt-AUGLAG-LBFGS LUKSAN21                      From worker 2:	┌ Warning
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
 OK Success 0.045s (first 0.044s, compile 0.000s, decode 0.156s)
  Ipopt              MANCINONE                     From worker 2:	┌ Info: V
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
 OK Success 0.017s (first 0.021s, compile 0.000s, decode 0.276s)
  MadNLP             MANCINONE                OK Success 0.023s (first 0.01
7s, compile 0.000s, decode 0.267s)
  NLopt-SLSQP        MANCINONE                OK Success 0.015s (first 0.01
5s, compile 0.000s, decode 0.261s)
  NLopt-AUGLAG-LBFGS MANCINONE                     From worker 2:	┌ Warning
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
 OK Success 0.095s (first 0.020s, compile 0.000s, decode 0.270s)
  Ipopt              METHANB8                      From worker 2:	┌ Info: V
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
 OK Success 0.003s (first 0.004s, compile 0.000s, decode 0.231s)
  MadNLP             METHANB8                 OK Success 0.001s (first 0.00
2s, compile 0.000s, decode 0.205s)
  NLopt-SLSQP        METHANB8                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.202s)
  NLopt-AUGLAG-LBFGS METHANB8                      From worker 2:	┌ Warning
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
 OK MaxIters 0.023s (first 0.159s, compile 0.000s, decode 0.204s)
  Ipopt              MSS1                          From worker 2:	┌ Info: V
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
 OK MaxIters 1.320s (first 1.358s, compile 0.000s, decode 0.190s)
  MadNLP             MSS1                     OK Infeasible 0.020s (first 0
.021s, compile 0.000s, decode 0.164s)
  NLopt-SLSQP        MSS1                     OK Success 0.126s (first 0.13
0s, compile 0.000s, decode 0.164s)
  NLopt-AUGLAG-LBFGS MSS1                          From worker 2:	┌ Warning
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
 OK Failure 0.021s (first 0.012s, compile 0.000s, decode 0.178s)
  Ipopt              OSBORNE2                      From worker 2:	┌ Info: V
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
 OK Failure 0.002s (first 0.003s, compile 0.000s, decode 0.168s)
  MadNLP             OSBORNE2                 OK Infeasible 0.000s (first 0
.001s, compile 0.000s, decode 0.174s)
  NLopt-SLSQP        OSBORNE2                      From worker 2:	CUTEst so
lve skipped for OSBORNE2 with NLopt-SLSQP: SLSQP supports at most nvar equa
lity constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.168s)
  NLopt-AUGLAG-LBFGS OSBORNE2                      From worker 2:	┌ Warning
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
 OK Failure 0.009s (first 0.010s, compile 0.000s, decode 0.170s)
  Ipopt              QINGNE                        From worker 2:	┌ Info: V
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
 OK Success 0.011s (first 0.012s, compile 0.000s, decode 0.153s)
  MadNLP             QINGNE                   OK Success 0.009s (first 0.01
7s, compile 0.000s, decode 0.156s)
  NLopt-SLSQP        QINGNE                   OK Success 0.010s (first 0.01
0s, compile 0.000s, decode 0.153s)
  NLopt-AUGLAG-LBFGS QINGNE                        From worker 2:	┌ Warning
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
 OK Success 0.005s (first 0.005s, compile 0.000s, decode 0.153s)
  Ipopt              WATSONNE                      From worker 2:	┌ Info: V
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
 OK Failure 0.002s (first 0.003s, compile 0.000s, decode 0.225s)
  MadNLP             WATSONNE                 OK Infeasible 0.000s (first 0
.001s, compile 0.000s, decode 0.227s)
  NLopt-SLSQP        WATSONNE                      From worker 2:	CUTEst so
lve skipped for WATSONNE with NLopt-SLSQP: SLSQP supports at most nvar equa
lity constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.222s)
  NLopt-AUGLAG-LBFGS WATSONNE                      From worker 2:	┌ Warning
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
 OK Success 0.005s (first 0.005s, compile 0.000s, decode 0.228s)
  Ipopt              10FOLDTR                      From worker 2:	┌ Info: V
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
 OK Success 60.112s (first 66.324s, compile 0.000s, decode 0.977s)
  MadNLP             10FOLDTR                 OK Success 34.931s (first 36.
756s, compile 0.000s, decode 0.992s)
  NLopt-SLSQP        10FOLDTR                 OK MaxTime 100.961s (first 10
0.961s, compile 0.000s, decode 1.003s)
  NLopt-AUGLAG-LBFGS 10FOLDTR                      From worker 2:	 [rerun s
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
 OK Failure 0.530s (first 0.473s, compile 0.000s, decode 0.965s)
  Ipopt              ARGLALE                       From worker 2:	┌ Info: V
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
 OK Failure 0.158s (first 0.095s, compile 0.000s, decode 0.339s)
  MadNLP             ARGLALE                  OK Infeasible 0.009s (first 0
.009s, compile 0.000s, decode 0.269s)
  NLopt-SLSQP        ARGLALE                       From worker 2:	CUTEst so
lve skipped for ARGLALE with NLopt-SLSQP: SLSQP supports at most nvar equal
ity constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.286s)
  NLopt-AUGLAG-LBFGS ARGLALE                       From worker 2:	┌ Warning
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
 OK Failure 0.293s (first 0.050s, compile 0.000s, decode 0.277s)
  Ipopt              ARGLBLE                       From worker 2:	┌ Info: V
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
 OK Failure 0.086s (first 0.021s, compile 0.000s, decode 0.277s)
  MadNLP             ARGLBLE                  OK Infeasible 0.009s (first 0
.009s, compile 0.000s, decode 0.285s)
  NLopt-SLSQP        ARGLBLE                       From worker 2:	CUTEst so
lve skipped for ARGLBLE with NLopt-SLSQP: SLSQP supports at most nvar equal
ity constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.284s)
  NLopt-AUGLAG-LBFGS ARGLBLE                       From worker 2:	┌ Warning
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
 OK Failure 0.087s (first 0.154s, compile 0.000s, decode 0.277s)
  Ipopt              ARGLCLE                       From worker 2:	┌ Info: V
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
 OK Failure 0.085s (first 0.287s, compile 0.000s, decode 0.277s)
  MadNLP             ARGLCLE                  OK Infeasible 0.145s (first 0
.009s, compile 0.000s, decode 0.282s)
  NLopt-SLSQP        ARGLCLE                       From worker 2:	CUTEst so
lve skipped for ARGLCLE with NLopt-SLSQP: SLSQP supports at most nvar equal
ity constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.310s)
  NLopt-AUGLAG-LBFGS ARGLCLE                       From worker 2:	┌ Warning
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
 OK Failure 0.093s (first 0.019s, compile 0.000s, decode 0.282s)
  Ipopt              ARGTRIG                       From worker 2:	┌ Info: V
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
 OK Success 0.043s (first 0.175s, compile 0.000s, decode 0.236s)
  MadNLP             ARGTRIG                  OK Success 0.041s (first 0.04
8s, compile 0.000s, decode 0.265s)
  NLopt-SLSQP        ARGTRIG                  OK Success 0.056s (first 0.05
7s, compile 0.000s, decode 0.233s)
  NLopt-AUGLAG-LBFGS ARGTRIG                       From worker 2:	┌ Warning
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
 OK MaxIters 1.089s (first 1.796s, compile 0.000s, decode 0.252s)
  Ipopt              ARWHDNE                       From worker 2:	┌ Info: V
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
 OK Failure 1.470s (first 1.352s, compile 0.000s, decode 0.161s)
  MadNLP             ARWHDNE                  OK Infeasible 0.197s (first 0
.067s, compile 0.000s, decode 0.180s)
  NLopt-SLSQP        ARWHDNE                       From worker 2:	CUTEst so
lve skipped for ARWHDNE with NLopt-SLSQP: SLSQP supports at most nvar equal
ity constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.180s)
  NLopt-AUGLAG-LBFGS ARWHDNE                       From worker 2:	┌ Warning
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
 OK Failure 0.378s (first 0.116s, compile 0.000s, decode 0.169s)
  Ipopt              BROWNALE                      From worker 2:	┌ Info: V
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
 OK Success 0.067s (first 0.075s, compile 0.000s, decode 0.273s)
  MadNLP             BROWNALE                 OK Success 0.076s (first 0.07
1s, compile 0.000s, decode 0.268s)
  NLopt-SLSQP        BROWNALE                 OK Success 0.088s (first 0.07
7s, compile 0.000s, decode 0.260s)
  NLopt-AUGLAG-LBFGS BROWNALE                      From worker 2:	┌ Warning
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
 OK Success 0.069s (first 0.278s, compile 0.000s, decode 0.264s)
  Ipopt              CHANDHEU                      From worker 2:	┌ Info: V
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
 OK Success 1.610s (first 1.493s, compile 0.000s, decode 4.143s)
  MadNLP             CHANDHEU                 OK Infeasible 2.882s (first 2
.851s, compile 0.000s, decode 3.885s)
  NLopt-SLSQP        CHANDHEU                 OK Success 3.085s (first 3.13
8s, compile 0.000s, decode 3.810s)
  NLopt-AUGLAG-LBFGS CHANDHEU                      From worker 2:	┌ Warning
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
 OK Success 1.047s (first 1.270s, compile 0.000s, decode 3.756s)
  Ipopt              COATINGNE                     From worker 2:	┌ Info: V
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
 OK Failure 0.102s (first 0.014s, compile 0.000s, decode 0.164s)
  MadNLP             COATINGNE                OK Infeasible 0.004s (first 0
.004s, compile 0.000s, decode 0.167s)
  NLopt-SLSQP        COATINGNE                     From worker 2:	CUTEst so
lve skipped for COATINGNE with NLopt-SLSQP: SLSQP supports at most nvar equ
ality constraints
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.165s)
  NLopt-AUGLAG-LBFGS COATINGNE                     From worker 2:	┌ Warning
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
 OK MaxIters 0.165s (first 0.304s, compile 0.000s, decode 0.159s)
  Ipopt              ELEC                          From worker 2:	┌ Info: V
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
 OK Success 12.445s (first 13.311s, compile 0.000s, decode 0.462s)
  MadNLP             ELEC                     OK MaxIters 12.422s (first 12
.467s, compile 0.026s, decode 0.464s)
  NLopt-SLSQP        ELEC                     OK MaxIters 81.765s (first 82
.174s, compile 0.000s, decode 0.473s)
  NLopt-AUGLAG-LBFGS ELEC                          From worker 2:	┌ Warning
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
 OK MaxIters 1.585s (first 1.571s, compile 0.000s, decode 0.465s)
  Ipopt              EXTROSNBNE                    From worker 2:	┌ Info: V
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
 OK Success 61.488s (first 85.515s, compile 0.000s, decode 0.165s)
  MadNLP             EXTROSNBNE               OK MaxTime 90.059s (first 90.
059s, compile 0.000s, decode 0.194s)
  NLopt-SLSQP        EXTROSNBNE               OK MaxTime 91.109s (first 91.
109s, compile 0.000s, decode 0.189s)
  NLopt-AUGLAG-LBFGS EXTROSNBNE                    From worker 2:	 [rerun s
kipped: first run ended with MaxTime] [rerun skipped: first run ended with 
MaxTime]┌ Warning: Verbosity toggle: missing_second_order_ad 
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
 OK Success 3.707s (first 3.983s, compile 0.000s, decode 0.158s)
  Ipopt              KSS                           From worker 2:	┌ Info: V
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
 OK Success 8.806s (first 7.750s, compile 0.000s, decode 1.733s)
  MadNLP             KSS                      OK Success 9.318s (first 9.85
1s, compile 0.000s, decode 1.919s)
  NLopt-SLSQP        KSS                      OK MaxTime 110.620s (first 82
.734s, compile 0.000s, decode 1.743s)
  NLopt-AUGLAG-LBFGS KSS                           From worker 2:	┌ Warning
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
 OK Success 0.906s (first 1.095s, compile 0.000s, decode 1.756s)
  Ipopt              MSS2                          From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	│  common maxiters argument is currently not used by F
easibility
      From worker 2:	│ 
      From worker 2:	│ Subject to:
      From worker 2:	│ 
      From worker 2:	│ Nonlinear
      From worker 2:	└ . Set number of iterations via optimizer specific ke
yword arguments.
 OK MaxTime 91.027s (first 91.027s, compile 0.000s, decode 0.205s)
  MadNLP             MSS2                     OK Infeasible 20.081s (first 
19.465s, compile 0.000s, decode 0.181s)
  NLopt-SLSQP        MSS2                     OK MaxTime 92.477s (first 92.
477s, compile 0.000s, decode 0.178s)
  NLopt-AUGLAG-LBFGS MSS2                          From worker 2:	 [rerun s
kipped: first run ended with MaxTime] [rerun skipped: first run ended with 
MaxTime]┌ Warning: Verbosity toggle: missing_second_order_ad 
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
 OK Failure 0.368s (first 0.371s, compile 0.000s, decode 0.179s)
  Ipopt              SPIN2                         From worker 2:	┌ Info: V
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
 OK Success 0.015s (first 0.019s, compile 0.000s, decode 0.222s)
  MadNLP             SPIN2                    OK Success 0.010s (first 0.01
7s, compile 0.000s, decode 0.229s)
  NLopt-SLSQP        SPIN2                    OK Success 0.010s (first 0.01
0s, compile 0.000s, decode 0.199s)
  NLopt-AUGLAG-LBFGS SPIN2                         From worker 2:	┌ Warning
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
 OK Success 0.020s (first 0.018s, compile 0.000s, decode 0.231s)
  Ipopt              SPIN2OP                       From worker 2:	┌ Info: V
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
 OK Success 0.029s (first 0.025s, compile 0.000s, decode 0.239s)
  MadNLP             SPIN2OP                  OK Success 0.059s (first 0.06
3s, compile 0.000s, decode 0.225s)
  NLopt-SLSQP        SPIN2OP                  OK Success 0.217s (first 0.21
8s, compile 0.000s, decode 0.203s)
  NLopt-AUGLAG-LBFGS SPIN2OP                       From worker 2:	┌ Warning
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
 OK MaxIters 0.344s (first 0.350s, compile 0.000s, decode 0.230s)
  unbounded equality constrained: 175/175 attempted rows completed (100.0%)
; 25 skipped; status: OK=175, SKIPPED=25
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
 OK Success first 0.008s compile 0.000s clean 0.006s (total 0.501s)
  MadNLP             HS35                     OK Success first 0.057s compi
le 0.000s clean 0.056s (total 0.502s)
  NLopt-SLSQP        HS35                          From worker 2:	CUTEst so
lve skipped for HS35 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED first 0.000s compile 0.000s clean 0.000s (total 0.501s)
  NLopt-AUGLAG-LBFGS HS35                          From worker 2:	CUTEst so
lve skipped for HS35 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED first 0.000s compile 0.000s clean 0.000s (total 0.502s)

Running unbounded inequality constrained benchmarks
Problems: 50
Solvers: Ipopt, MadNLP, NLopt-SLSQP, NLopt-AUGLAG-LBFGS
Per-solve time cap: 90.0 s
  Ipopt              CB2                           From worker 2:	┌ Info: V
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
 OK Success 0.005s (first 0.006s, compile 0.000s, decode 0.159s)
  MadNLP             CB2                      OK MaxIters 0.052s (first 0.0
55s, compile 0.000s, decode 0.166s)
  NLopt-SLSQP        CB2                           From worker 2:	CUTEst so
lve skipped for CB2 with NLopt-SLSQP: constraint bounds are not of the cons
(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.184s)
  NLopt-AUGLAG-LBFGS CB2                           From worker 2:	CUTEst so
lve skipped for CB2 with NLopt-AUGLAG-LBFGS: constraint bounds are not of t
he cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.162s)
  Ipopt              CB3                           From worker 2:	┌ Info: V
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
 OK Success 0.005s (first 0.006s, compile 0.000s, decode 0.160s)
  MadNLP             CB3                      OK MaxIters 0.193s (first 0.1
98s, compile 0.000s, decode 0.187s)
  NLopt-SLSQP        CB3                           From worker 2:	CUTEst so
lve skipped for CB3 with NLopt-SLSQP: constraint bounds are not of the cons
(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.197s)
  NLopt-AUGLAG-LBFGS CB3                           From worker 2:	CUTEst so
lve skipped for CB3 with NLopt-AUGLAG-LBFGS: constraint bounds are not of t
he cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.161s)
  Ipopt              CHACONN2                      From worker 2:	┌ Info: V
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
 OK Success 0.005s (first 0.007s, compile 0.000s, decode 0.172s)
  MadNLP             CHACONN2                 OK Success 0.017s (first 0.01
7s, compile 0.000s, decode 0.180s)
  NLopt-SLSQP        CHACONN2                 OK Success 0.000s (first 0.28
5s, compile 0.280s, decode 0.161s)
  NLopt-AUGLAG-LBFGS CHACONN2                      From worker 2:	┌ Warning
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
 OK Failure 0.000s (first 0.001s, compile 0.000s, decode 0.155s)
  Ipopt              CONGIGMZ                      From worker 2:	┌ Info: V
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
 OK Success 0.010s (first 0.011s, compile 0.000s, decode 0.154s)
  MadNLP             CONGIGMZ                 OK Success 0.170s (first 0.15
5s, compile 0.000s, decode 0.148s)
  NLopt-SLSQP        CONGIGMZ                      From worker 2:	CUTEst so
lve skipped for CONGIGMZ with NLopt-SLSQP: constraint bounds are not of the
 cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.147s)
  NLopt-AUGLAG-LBFGS CONGIGMZ                      From worker 2:	CUTEst so
lve skipped for CONGIGMZ with NLopt-AUGLAG-LBFGS: constraint bounds are not
 of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to N
Lopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.171s)
  Ipopt              DEMYMALO                      From worker 2:	┌ Info: V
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
 OK Success 0.006s (first 0.007s, compile 0.000s, decode 0.148s)
  MadNLP             DEMYMALO                 OK MaxIters 0.202s (first 0.2
03s, compile 0.000s, decode 0.148s)
  NLopt-SLSQP        DEMYMALO                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.149s)
  NLopt-AUGLAG-LBFGS DEMYMALO                      From worker 2:	┌ Warning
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
 OK Success 0.000s (first 0.001s, compile 0.000s, decode 0.149s)
  Ipopt              ELATTAR                       From worker 2:	┌ Info: V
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
 OK Success 0.181s (first 0.187s, compile 0.000s, decode 0.169s)
  MadNLP             ELATTAR                  OK MaxIters 0.206s (first 0.2
23s, compile 0.000s, decode 0.169s)
  NLopt-SLSQP        ELATTAR                  OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.170s)
  NLopt-AUGLAG-LBFGS ELATTAR                       From worker 2:	┌ Warning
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
 OK Failure 0.016s (first 0.011s, compile 0.000s, decode 0.168s)
  Ipopt              EXPFITA                       From worker 2:	┌ Info: V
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
 OK Success 0.022s (first 0.025s, compile 0.000s, decode 0.174s)
  MadNLP             EXPFITA                  OK Success 0.030s (first 0.03
1s, compile 0.000s, decode 0.175s)
  NLopt-SLSQP        EXPFITA                       From worker 2:	CUTEst so
lve skipped for EXPFITA with NLopt-SLSQP: constraint bounds are not of the 
cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.172s)
  NLopt-AUGLAG-LBFGS EXPFITA                       From worker 2:	CUTEst so
lve skipped for EXPFITA with NLopt-AUGLAG-LBFGS: constraint bounds are not 
of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NL
opt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.175s)
  Ipopt              EXPFITB                       From worker 2:	┌ Info: V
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
 OK Success 0.038s (first 0.041s, compile 0.000s, decode 0.182s)
  MadNLP             EXPFITB                  OK Success 0.064s (first 0.06
7s, compile 0.000s, decode 0.194s)
  NLopt-SLSQP        EXPFITB                       From worker 2:	CUTEst so
lve skipped for EXPFITB with NLopt-SLSQP: constraint bounds are not of the 
cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.195s)
  NLopt-AUGLAG-LBFGS EXPFITB                       From worker 2:	CUTEst so
lve skipped for EXPFITB with NLopt-AUGLAG-LBFGS: constraint bounds are not 
of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NL
opt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.190s)
  Ipopt              GIGOMEZ1                      From worker 2:	┌ Info: V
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
 OK Success 0.006s (first 0.007s, compile 0.000s, decode 0.141s)
  MadNLP             GIGOMEZ1                 OK MaxIters 0.112s (first 0.1
21s, compile 0.000s, decode 0.144s)
  NLopt-SLSQP        GIGOMEZ1                      From worker 2:	CUTEst so
lve skipped for GIGOMEZ1 with NLopt-SLSQP: constraint bounds are not of the
 cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.147s)
  NLopt-AUGLAG-LBFGS GIGOMEZ1                      From worker 2:	CUTEst so
lve skipped for GIGOMEZ1 with NLopt-AUGLAG-LBFGS: constraint bounds are not
 of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to N
Lopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.154s)
  Ipopt              GIGOMEZ2                      From worker 2:	┌ Info: V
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
 OK Success 0.006s (first 0.007s, compile 0.000s, decode 0.157s)
  MadNLP             GIGOMEZ2                 OK Infeasible 0.048s (first 0
.048s, compile 0.000s, decode 0.169s)
  NLopt-SLSQP        GIGOMEZ2                      From worker 2:	CUTEst so
lve skipped for GIGOMEZ2 with NLopt-SLSQP: constraint bounds are not of the
 cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.161s)
  NLopt-AUGLAG-LBFGS GIGOMEZ2                      From worker 2:	CUTEst so
lve skipped for GIGOMEZ2 with NLopt-AUGLAG-LBFGS: constraint bounds are not
 of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to N
Lopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.163s)
  Ipopt              GIGOMEZ3                      From worker 2:	┌ Info: V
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
 OK Success 0.004s (first 0.005s, compile 0.000s, decode 0.162s)
  MadNLP             GIGOMEZ3                 OK MaxIters 0.235s (first 0.2
39s, compile 0.000s, decode 0.163s)
  NLopt-SLSQP        GIGOMEZ3                      From worker 2:	CUTEst so
lve skipped for GIGOMEZ3 with NLopt-SLSQP: constraint bounds are not of the
 cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.163s)
  NLopt-AUGLAG-LBFGS GIGOMEZ3                      From worker 2:	CUTEst so
lve skipped for GIGOMEZ3 with NLopt-AUGLAG-LBFGS: constraint bounds are not
 of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to N
Lopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.162s)
  Ipopt              HS10                          From worker 2:	┌ Info: V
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
 OK Success 0.007s (first 0.009s, compile 0.000s, decode 0.168s)
  MadNLP             HS10                     OK Success 0.583s (first 0.58
9s, compile 0.000s, decode 0.153s)
  NLopt-SLSQP        HS10                          From worker 2:	CUTEst so
lve skipped for HS10 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.155s)
  NLopt-AUGLAG-LBFGS HS10                          From worker 2:	CUTEst so
lve skipped for HS10 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.158s)
  Ipopt              HS100                         From worker 2:	┌ Info: V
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
 OK Success 0.012s (first 0.014s, compile 0.000s, decode 0.177s)
  MadNLP             HS100                    OK MaxIters 1.569s (first 1.6
07s, compile 0.000s, decode 0.173s)
  NLopt-SLSQP        HS100                         From worker 2:	CUTEst so
lve skipped for HS100 with NLopt-SLSQP: constraint bounds are not of the co
ns(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.198s)
  NLopt-AUGLAG-LBFGS HS100                         From worker 2:	CUTEst so
lve skipped for HS100 with NLopt-AUGLAG-LBFGS: constraint bounds are not of
 the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLop
t
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.175s)
  Ipopt              HS100MOD                      From worker 2:	┌ Info: V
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
 OK Success 0.014s (first 0.016s, compile 0.000s, decode 0.175s)
  MadNLP             HS100MOD                 OK MaxIters 0.905s (first 0.9
29s, compile 0.000s, decode 0.177s)
  NLopt-SLSQP        HS100MOD                      From worker 2:	CUTEst so
lve skipped for HS100MOD with NLopt-SLSQP: constraint bounds are not of the
 cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.179s)
  NLopt-AUGLAG-LBFGS HS100MOD                      From worker 2:	CUTEst so
lve skipped for HS100MOD with NLopt-AUGLAG-LBFGS: constraint bounds are not
 of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to N
Lopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.177s)
  Ipopt              HS113                         From worker 2:	┌ Info: V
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
 OK Success 0.009s (first 0.012s, compile 0.000s, decode 0.163s)
  MadNLP             HS113                    OK Success 0.242s (first 0.25
4s, compile 0.000s, decode 0.153s)
  NLopt-SLSQP        HS113                         From worker 2:	CUTEst so
lve skipped for HS113 with NLopt-SLSQP: constraint bounds are not of the co
ns(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.152s)
  NLopt-AUGLAG-LBFGS HS113                         From worker 2:	CUTEst so
lve skipped for HS113 with NLopt-AUGLAG-LBFGS: constraint bounds are not of
 the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLop
t
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.175s)
  Ipopt              HS12                          From worker 2:	┌ Info: V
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
 OK Success 0.005s (first 0.007s, compile 0.000s, decode 0.153s)
  MadNLP             HS12                     OK Success 0.025s (first 0.02
5s, compile 0.000s, decode 0.164s)
  NLopt-SLSQP        HS12                          From worker 2:	CUTEst so
lve skipped for HS12 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.153s)
  NLopt-AUGLAG-LBFGS HS12                          From worker 2:	CUTEst so
lve skipped for HS12 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.153s)
  Ipopt              HS22                          From worker 2:	┌ Info: V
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
 OK Success 0.004s (first 0.005s, compile 0.000s, decode 0.160s)
  MadNLP             HS22                     OK Success 0.281s (first 0.21
1s, compile 0.000s, decode 0.166s)
  NLopt-SLSQP        HS22                          From worker 2:	CUTEst so
lve skipped for HS22 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.152s)
  NLopt-AUGLAG-LBFGS HS22                          From worker 2:	CUTEst so
lve skipped for HS22 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.154s)
  Ipopt              HS29                          From worker 2:	┌ Info: V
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
 OK Success 0.007s (first 0.010s, compile 0.000s, decode 0.172s)
  MadNLP             HS29                     OK MaxIters 1.514s (first 2.0
44s, compile 0.000s, decode 0.159s)
  NLopt-SLSQP        HS29                          From worker 2:	CUTEst so
lve skipped for HS29 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.182s)
  NLopt-AUGLAG-LBFGS HS29                          From worker 2:	CUTEst so
lve skipped for HS29 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.158s)
  Ipopt              HS43                          From worker 2:	┌ Info: V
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
 OK Success 0.007s (first 0.009s, compile 0.000s, decode 0.157s)
  MadNLP             HS43                     OK Infeasible 0.199s (first 0
.210s, compile 0.000s, decode 0.148s)
  NLopt-SLSQP        HS43                          From worker 2:	CUTEst so
lve skipped for HS43 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.153s)
  NLopt-AUGLAG-LBFGS HS43                          From worker 2:	CUTEst so
lve skipped for HS43 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.146s)
  Ipopt              HS88                          From worker 2:	┌ Info: V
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
 OK Success 0.017s (first 0.018s, compile 0.000s, decode 0.255s)
  MadNLP             HS88                     OK MaxIters 0.129s (first 0.1
27s, compile 0.000s, decode 0.242s)
  NLopt-SLSQP        HS88                          From worker 2:	CUTEst so
lve skipped for HS88 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.239s)
  NLopt-AUGLAG-LBFGS HS88                          From worker 2:	CUTEst so
lve skipped for HS88 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.246s)
  Ipopt              HS90                          From worker 2:	┌ Info: V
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
 OK Success 0.020s (first 0.023s, compile 0.000s, decode 0.294s)
  MadNLP             HS90                     OK MaxIters 0.276s (first 0.2
82s, compile 0.000s, decode 0.301s)
  NLopt-SLSQP        HS90                          From worker 2:	CUTEst so
lve skipped for HS90 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.322s)
  NLopt-AUGLAG-LBFGS HS90                          From worker 2:	CUTEst so
lve skipped for HS90 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.299s)
  Ipopt              HS91                          From worker 2:	┌ Info: V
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
 OK Success 0.027s (first 0.028s, compile 0.000s, decode 0.319s)
  MadNLP             HS91                     OK MaxIters 0.220s (first 0.2
21s, compile 0.000s, decode 0.341s)
  NLopt-SLSQP        HS91                          From worker 2:	CUTEst so
lve skipped for HS91 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.316s)
  NLopt-AUGLAG-LBFGS HS91                          From worker 2:	CUTEst so
lve skipped for HS91 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.319s)
  Ipopt              KIWCRESC                      From worker 2:	┌ Info: V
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
 OK Success 0.005s (first 0.006s, compile 0.000s, decode 0.152s)
  MadNLP             KIWCRESC                 OK Success 0.035s (first 0.03
6s, compile 0.000s, decode 0.153s)
  NLopt-SLSQP        KIWCRESC                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.153s)
  NLopt-AUGLAG-LBFGS KIWCRESC                      From worker 2:	┌ Warning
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
 OK Failure 0.001s (first 0.002s, compile 0.000s, decode 0.148s)
  Ipopt              MADSEN                        From worker 2:	┌ Info: V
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
 OK Success 0.006s (first 0.007s, compile 0.000s, decode 0.186s)
  MadNLP             MADSEN                   OK Success 0.020s (first 0.02
0s, compile 0.000s, decode 0.156s)
  NLopt-SLSQP        MADSEN                        From worker 2:	CUTEst so
lve skipped for MADSEN with NLopt-SLSQP: constraint bounds are not of the c
ons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.160s)
  NLopt-AUGLAG-LBFGS MADSEN                        From worker 2:	CUTEst so
lve skipped for MADSEN with NLopt-AUGLAG-LBFGS: constraint bounds are not o
f the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLo
pt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.161s)
  Ipopt              MAKELA1                       From worker 2:	┌ Info: V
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
 OK Success 0.007s (first 0.008s, compile 0.000s, decode 0.146s)
  MadNLP             MAKELA1                  OK MaxIters 0.172s (first 0.1
89s, compile 0.000s, decode 0.151s)
  NLopt-SLSQP        MAKELA1                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.153s)
  NLopt-AUGLAG-LBFGS MAKELA1                       From worker 2:	┌ Warning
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
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.147s)
  Ipopt              MIFFLIN1                      From worker 2:	┌ Info: V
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
 OK Success 0.005s (first 0.007s, compile 0.000s, decode 0.152s)
  MadNLP             MIFFLIN1                 OK Success 0.009s (first 0.01
0s, compile 0.000s, decode 0.151s)
  NLopt-SLSQP        MIFFLIN1                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.150s)
  NLopt-AUGLAG-LBFGS MIFFLIN1                      From worker 2:	┌ Warning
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
 OK Success 0.000s (first 0.001s, compile 0.000s, decode 0.154s)
  Ipopt              MIFFLIN2                      From worker 2:	┌ Info: V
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
 OK Success 0.006s (first 0.007s, compile 0.000s, decode 0.149s)
  MadNLP             MIFFLIN2                 OK MaxIters 0.197s (first 0.2
17s, compile 0.000s, decode 0.151s)
  NLopt-SLSQP        MIFFLIN2                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.183s)
  NLopt-AUGLAG-LBFGS MIFFLIN2                      From worker 2:	┌ Warning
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
 OK Failure 0.000s (first 0.001s, compile 0.000s, decode 0.150s)
  Ipopt              MINMAXBD                      From worker 2:	┌ Info: V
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
 OK Success 0.021s (first 0.024s, compile 0.000s, decode 0.157s)
  MadNLP             MINMAXBD                 OK MaxIters 0.085s (first 0.0
76s, compile 0.000s, decode 0.160s)
  NLopt-SLSQP        MINMAXBD                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.160s)
  NLopt-AUGLAG-LBFGS MINMAXBD                      From worker 2:	┌ Warning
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
 OK Success 0.003s (first 0.003s, compile 0.000s, decode 0.151s)
  Ipopt              PENTAGON                      From worker 2:	┌ Info: V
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
 OK Success 0.018s (first 0.020s, compile 0.000s, decode 0.160s)
  MadNLP             PENTAGON                 OK Success 0.030s (first 0.03
0s, compile 0.000s, decode 0.156s)
  NLopt-SLSQP        PENTAGON                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.161s)
  NLopt-AUGLAG-LBFGS PENTAGON                      From worker 2:	┌ Warning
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
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.161s)
  Ipopt              POLAK1                        From worker 2:	┌ Info: V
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
 OK Success 0.006s (first 0.007s, compile 0.000s, decode 0.160s)
  MadNLP             POLAK1                   OK MaxIters 0.069s (first 0.0
72s, compile 0.000s, decode 0.161s)
  NLopt-SLSQP        POLAK1                   OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.160s)
  NLopt-AUGLAG-LBFGS POLAK1                        From worker 2:	┌ Warning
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
 OK Failure 0.000s (first 0.001s, compile 0.000s, decode 0.159s)
  Ipopt              POLAK4                        From worker 2:	┌ Info: V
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
 OK Success 0.004s (first 0.005s, compile 0.000s, decode 0.158s)
  MadNLP             POLAK4                   OK Infeasible 0.007s (first 0
.008s, compile 0.000s, decode 0.146s)
  NLopt-SLSQP        POLAK4                   OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.153s)
  NLopt-AUGLAG-LBFGS POLAK4                        From worker 2:	┌ Warning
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
 OK Failure 0.000s (first 0.001s, compile 0.000s, decode 0.154s)
  Ipopt              POLAK6                        From worker 2:	┌ Info: V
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
 OK MaxIters 0.575s (first 0.605s, compile 0.000s, decode 0.181s)
  MadNLP             POLAK6                   OK MaxIters 0.145s (first 0.1
34s, compile 0.000s, decode 0.183s)
  NLopt-SLSQP        POLAK6                   OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.173s)
  NLopt-AUGLAG-LBFGS POLAK6                        From worker 2:	┌ Warning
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
 OK Failure 0.000s (first 0.001s, compile 0.000s, decode 0.181s)
  Ipopt              PT                            From worker 2:	┌ Info: V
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
 OK Success 0.406s (first 0.420s, compile 0.000s, decode 0.141s)
  MadNLP             PT                       OK MaxIters 1.567s (first 1.5
72s, compile 0.000s, decode 0.132s)
  NLopt-SLSQP        PT                            From worker 2:	CUTEst so
lve skipped for PT with NLopt-SLSQP: constraint bounds are not of the cons(
x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.140s)
  NLopt-AUGLAG-LBFGS PT                            From worker 2:	CUTEst so
lve skipped for PT with NLopt-AUGLAG-LBFGS: constraint bounds are not of th
e cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.141s)
  Ipopt              ROSENMMX                      From worker 2:	┌ Info: V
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
 OK Success 0.020s (first 0.022s, compile 0.000s, decode 0.153s)
  MadNLP             ROSENMMX                 OK MaxIters 0.077s (first 0.0
80s, compile 0.000s, decode 0.152s)
  NLopt-SLSQP        ROSENMMX                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.150s)
  NLopt-AUGLAG-LBFGS ROSENMMX                      From worker 2:	┌ Warning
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
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.152s)
  Ipopt              SNAKE                         From worker 2:	┌ Info: V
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
 OK Success 0.004s (first 0.005s, compile 0.000s, decode 0.152s)
  MadNLP             SNAKE                    OK MaxIters 0.104s (first 0.1
07s, compile 0.000s, decode 0.151s)
  NLopt-SLSQP        SNAKE                         From worker 2:	CUTEst so
lve skipped for SNAKE with NLopt-SLSQP: constraint bounds are not of the co
ns(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.154s)
  NLopt-AUGLAG-LBFGS SNAKE                         From worker 2:	CUTEst so
lve skipped for SNAKE with NLopt-AUGLAG-LBFGS: constraint bounds are not of
 the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLop
t
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.153s)
  Ipopt              SPIRAL                        From worker 2:	┌ Info: V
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
 OK MaxIters 0.426s (first 0.446s, compile 0.000s, decode 0.184s)
  MadNLP             SPIRAL                   OK MaxIters 0.075s (first 0.0
66s, compile 0.000s, decode 0.190s)
  NLopt-SLSQP        SPIRAL                        From worker 2:	CUTEst so
lve skipped for SPIRAL with NLopt-SLSQP: constraint bounds are not of the c
ons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.186s)
  NLopt-AUGLAG-LBFGS SPIRAL                        From worker 2:	CUTEst so
lve skipped for SPIRAL with NLopt-AUGLAG-LBFGS: constraint bounds are not o
f the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLo
pt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.186s)
  Ipopt              TFI1                          From worker 2:	┌ Info: V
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
 OK Success 0.032s (first 0.034s, compile 0.000s, decode 0.162s)
  MadNLP             TFI1                     OK Success 0.372s (first 0.36
6s, compile 0.000s, decode 0.163s)
  NLopt-SLSQP        TFI1                     OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.186s)
  NLopt-AUGLAG-LBFGS TFI1                          From worker 2:	┌ Warning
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
 OK Success 0.003s (first 0.003s, compile 0.000s, decode 0.162s)
  Ipopt              TFI3                          From worker 2:	┌ Info: V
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
 OK Success 0.030s (first 0.031s, compile 0.000s, decode 0.154s)
  MadNLP             TFI3                     OK Infeasible 0.161s (first 0
.156s, compile 0.000s, decode 0.154s)
  NLopt-SLSQP        TFI3                     OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.152s)
  NLopt-AUGLAG-LBFGS TFI3                          From worker 2:	┌ Warning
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
 OK Success 0.005s (first 0.005s, compile 0.000s, decode 0.155s)
  Ipopt              WOMFLET                       From worker 2:	┌ Info: V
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
 OK Success 0.012s (first 0.014s, compile 0.000s, decode 0.157s)
  MadNLP             WOMFLET                  OK Success 0.020s (first 0.02
1s, compile 0.000s, decode 0.156s)
  NLopt-SLSQP        WOMFLET                       From worker 2:	CUTEst so
lve skipped for WOMFLET with NLopt-SLSQP: constraint bounds are not of the 
cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.155s)
  NLopt-AUGLAG-LBFGS WOMFLET                       From worker 2:	CUTEst so
lve skipped for WOMFLET with NLopt-AUGLAG-LBFGS: constraint bounds are not 
of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NL
opt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.155s)
  Ipopt              GOFFIN                        From worker 2:	┌ Info: V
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
 OK Success 0.009s (first 0.017s, compile 0.000s, decode 0.140s)
  MadNLP             GOFFIN                   OK MaxIters 0.434s (first 0.4
46s, compile 0.000s, decode 0.142s)
  NLopt-SLSQP        GOFFIN                   OK Success 0.014s (first 0.01
4s, compile 0.000s, decode 0.142s)
  NLopt-AUGLAG-LBFGS GOFFIN                        From worker 2:	┌ Warning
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
 OK Failure 0.016s (first 0.014s, compile 0.000s, decode 0.149s)
  Ipopt              HAIFAM                        From worker 2:	┌ Info: V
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
 OK Success 0.094s (first 0.093s, compile 0.000s, decode 0.161s)
  MadNLP             HAIFAM                   OK MaxIters 2.904s (first 3.0
96s, compile 0.000s, decode 0.163s)
  NLopt-SLSQP        HAIFAM                   OK Success 0.156s (first 0.16
7s, compile 0.000s, decode 0.167s)
  NLopt-AUGLAG-LBFGS HAIFAM                        From worker 2:	┌ Warning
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
 OK MaxIters 0.167s (first 0.173s, compile 0.000s, decode 0.160s)
  Ipopt              HAIFAS                        From worker 2:	┌ Info: V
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
 OK Success 0.006s (first 0.008s, compile 0.000s, decode 0.155s)
  MadNLP             HAIFAS                   OK Success 0.094s (first 0.10
6s, compile 0.000s, decode 0.156s)
  NLopt-SLSQP        HAIFAS                   OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.154s)
  NLopt-AUGLAG-LBFGS HAIFAS                        From worker 2:	┌ Warning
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
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.156s)
  Ipopt              LHAIFAM                       From worker 2:	┌ Info: V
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
 OK Failure 0.010s (first 0.005s, compile 0.000s, decode 0.175s)
  MadNLP             LHAIFAM                  OK Failure 0.004s (first 0.00
4s, compile 0.000s, decode 0.175s)
  NLopt-SLSQP        LHAIFAM                  OK MaxIters 0.005s (first 0.0
05s, compile 0.000s, decode 0.175s)
  NLopt-AUGLAG-LBFGS LHAIFAM                       From worker 2:	┌ Warning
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
 OK Failure 0.004s (first 0.012s, compile 0.000s, decode 0.176s)
  Ipopt              MAKELA3                       From worker 2:	┌ Info: V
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
 OK Success 0.008s (first 0.010s, compile 0.000s, decode 0.147s)
  MadNLP             MAKELA3                  OK MaxIters 0.108s (first 0.1
04s, compile 0.000s, decode 0.154s)
  NLopt-SLSQP        MAKELA3                  OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.153s)
  NLopt-AUGLAG-LBFGS MAKELA3                       From worker 2:	┌ Warning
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
 OK Failure 0.001s (first 0.001s, compile 0.000s, decode 0.155s)
  Ipopt              MAKELA4                       From worker 2:	┌ Info: V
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
 OK Success 0.005s (first 0.006s, compile 0.000s, decode 0.136s)
  MadNLP             MAKELA4                  OK Success 0.035s (first 0.03
5s, compile 0.000s, decode 0.136s)
  NLopt-SLSQP        MAKELA4                  OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.139s)
  NLopt-AUGLAG-LBFGS MAKELA4                       From worker 2:	┌ Warning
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
 OK Failure 0.001s (first 0.001s, compile 0.000s, decode 0.135s)
  Ipopt              POLAK2                        From worker 2:	┌ Info: V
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
 OK MaxIters 0.668s (first 0.673s, compile 0.000s, decode 0.207s)
  MadNLP             POLAK2                   OK MaxIters 0.117s (first 0.1
23s, compile 0.000s, decode 0.203s)
  NLopt-SLSQP        POLAK2                   OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.201s)
  NLopt-AUGLAG-LBFGS POLAK2                        From worker 2:	┌ Warning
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
 OK Failure 0.000s (first 0.001s, compile 0.000s, decode 0.206s)
  Ipopt              POLAK3                        From worker 2:	┌ Info: V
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
 OK MaxIters 0.608s (first 0.670s, compile 0.000s, decode 0.167s)
  MadNLP             POLAK3                   OK MaxIters 0.084s (first 0.0
78s, compile 0.000s, decode 0.153s)
  NLopt-SLSQP        POLAK3                   OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.162s)
  NLopt-AUGLAG-LBFGS POLAK3                        From worker 2:	┌ Warning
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
 OK Success 0.009s (first 0.010s, compile 0.000s, decode 0.182s)
  Ipopt              GMNCASE1                      From worker 2:	┌ Info: V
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
 OK Success 0.915s (first 1.131s, compile 0.000s, decode 0.246s)
  MadNLP             GMNCASE1                 OK MaxIters 25.629s (first 26
.746s, compile 0.000s, decode 0.247s)
  NLopt-SLSQP        GMNCASE1                 OK Success 0.363s (first 0.37
5s, compile 0.000s, decode 0.253s)
  NLopt-AUGLAG-LBFGS GMNCASE1                      From worker 2:	┌ Warning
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
 OK MaxIters 0.737s (first 0.989s, compile 0.000s, decode 0.238s)
  Ipopt              GMNCASE4                      From worker 2:	┌ Info: V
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
 OK Success 0.339s (first 0.138s, compile 0.000s, decode 0.265s)
  MadNLP             GMNCASE4                 OK Success 1.394s (first 1.26
2s, compile 0.000s, decode 0.269s)
  NLopt-SLSQP        GMNCASE4                 OK Success 0.096s (first 0.09
8s, compile 0.000s, decode 0.267s)
  NLopt-AUGLAG-LBFGS GMNCASE4                      From worker 2:	┌ Warning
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
 OK Success 0.861s (first 0.888s, compile 0.000s, decode 0.264s)
  Ipopt              MADSSCHJ                      From worker 2:	┌ Info: V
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
 OK Success 0.740s (first 0.867s, compile 0.000s, decode 0.277s)
  MadNLP             MADSSCHJ                 OK MaxIters 8.861s (first 8.8
68s, compile 0.000s, decode 0.277s)
  NLopt-SLSQP        MADSSCHJ                      From worker 2:	CUTEst so
lve skipped for MADSSCHJ with NLopt-SLSQP: constraint bounds are not of the
 cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.274s)
  NLopt-AUGLAG-LBFGS MADSSCHJ                      From worker 2:	CUTEst so
lve skipped for MADSSCHJ with NLopt-AUGLAG-LBFGS: constraint bounds are not
 of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to N
Lopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.275s)
  unbounded inequality constrained: 150/150 attempted rows completed (100.0
%); 50 skipped; status: OK=150, SKIPPED=50
400×19 DataFrame
 Row │ category                          problem    solver              sol
ver ⋯
     │ String                            String     String              Str
ing ⋯
─────┼─────────────────────────────────────────────────────────────────────
─────
   1 │ unbounded equality constrained    ARGAUSS    Ipopt               int
eri ⋯
   2 │ unbounded equality constrained    ARGAUSS    MadNLP              int
eri
   3 │ unbounded equality constrained    ARGAUSS    NLopt-SLSQP         seq
uen
   4 │ unbounded equality constrained    ARGAUSS    NLopt-AUGLAG-LBFGS  aug
men
   5 │ unbounded equality constrained    BROWNDENE  Ipopt               int
eri ⋯
   6 │ unbounded equality constrained    BROWNDENE  MadNLP              int
eri
   7 │ unbounded equality constrained    BROWNDENE  NLopt-SLSQP         seq
uen
   8 │ unbounded equality constrained    BROWNDENE  NLopt-AUGLAG-LBFGS  aug
men
  ⋮  │                ⋮                      ⋮              ⋮              
    ⋱
 394 │ unbounded inequality constrained  GMNCASE4   MadNLP              int
eri ⋯
 395 │ unbounded inequality constrained  GMNCASE4   NLopt-SLSQP         seq
uen
 396 │ unbounded inequality constrained  GMNCASE4   NLopt-AUGLAG-LBFGS  aug
men
 397 │ unbounded inequality constrained  MADSSCHJ   Ipopt               int
eri
 398 │ unbounded inequality constrained  MADSSCHJ   MadNLP              int
eri ⋯
 399 │ unbounded inequality constrained  MADSSCHJ   NLopt-SLSQP         seq
uen
 400 │ unbounded inequality constrained  MADSSCHJ   NLopt-AUGLAG-LBFGS  aug
men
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
unbounded_summary = summarize_results(unbounded_results)

plot_solve_times(unbounded_results, "CUTEst unbounded constrained Optimization.jl solve time")
plot_success_rates(unbounded_summary,
    "CUTEst unbounded constrained Optimization.jl success rate")
plot_compile_times(unbounded_results, "CUTEst unbounded constrained Optimization.jl compile time")
plot_performance_profile(unbounded_results,
    "CUTEst unbounded constrained Optimization.jl performance profile")
plot_work_precision(unbounded_results,
    "CUTEst unbounded constrained Optimization.jl work-precision")
```

```
Return code distribution:
  Success: 177
  SKIPPED: 75
  Failure: 59
  MaxIters: 50
  Infeasible: 33
  MaxTime: 6

Summary (local convergence-based solvers; success = return code in FirstOrd
erOptimal/Success/Terminated):
8×14 DataFrame
 Row │ category                          solver_class          solver      
    ⋯
     │ String                            String                String      
    ⋯
─────┼─────────────────────────────────────────────────────────────────────
─────
   1 │ unbounded equality constrained    augmented Lagrangian  NLopt-AUGLAG
-LB ⋯
   2 │ unbounded equality constrained    interior point        Ipopt
   3 │ unbounded equality constrained    interior point        MadNLP
   4 │ unbounded equality constrained    sequential quadratic  NLopt-SLSQP
   5 │ unbounded inequality constrained  augmented Lagrangian  NLopt-AUGLAG
-LB ⋯
   6 │ unbounded inequality constrained  interior point        Ipopt
   7 │ unbounded inequality constrained  interior point        MadNLP
   8 │ unbounded inequality constrained  sequential quadratic  NLopt-SLSQP
                                                              12 columns om
itted
```


![](figures/CUTEst_unbounded_4_1.png)
![](figures/CUTEst_unbounded_4_2.png)
![](figures/CUTEst_unbounded_4_3.png)
![](figures/CUTEst_unbounded_4_4.png)
![](figures/CUTEst_unbounded_4_5.png)


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/OptimizationCUTEst","CUTEst_unbounded.jmd")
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

