---
author: "Prashant Andoriya"
title: "CUTEst Quadratic Optimization.jl Benchmarks"
---


# CUTEst Quadratic Optimization.jl Benchmarks

This benchmark runs quadratic programs from the
[CUTEst](https://github.com/JuliaSmoothOptimizers/CUTEst.jl) test set through the
Optimization.jl interface using `OptimizationNLPModels`. The candidate pool is
`CUTEst.select_sif_problems(objtype = "quadratic", contype = "linear")`, i.e. problems
whose MASTSIF classification has a quadratic objective and linear constraints. No filter is
applied on variable bounds or on the equality/inequality mix of the constraints.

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
bucket has fewer candidates. Size strata come from CUTEst's public selection filters. The selected and eligible counts are printed per bucket.

```julia
println("MAX_PROBLEMS_PER_CATEGORY = ", MAX_PROBLEMS_PER_CATEGORY)
println("MAX_NVAR = ", MAX_NVAR)
println("MAX_NCON = ", MAX_NCON)
println("SOLVE_MAXITERS = ", SOLVE_MAXITERS)
println("SOLVE_TIMEOUT_SECONDS = ", SOLVE_TIMEOUT_SECONDS)
println("KNOWN_BAD_PROBLEMS = ", join(sort(collect(keys(KNOWN_BAD_PROBLEMS))), ", "))

quadratic_linear_problems = select_safe_problems(
    collect(CUTEst.select_sif_problems(objtype = "quadratic", contype = "linear",
        max_var = MAX_NVAR, max_con = MAX_NCON))
)

println("Selected quadratic problems with linear constraints: ",
    length(quadratic_linear_problems))
println(join(quadratic_linear_problems, ", "))
```

```
MAX_PROBLEMS_PER_CATEGORY = 50
MAX_NVAR = 1000
MAX_NCON = 1000
SOLVE_MAXITERS = 1000
SOLVE_TIMEOUT_SECONDS = 90.0
KNOWN_BAD_PROBLEMS = 
Selected 50 of 58 eligible problems (selected/eligible per bucket): 1-10 va
rs: 20/26, 11-100 vars: 10/10, 101-1000 vars: 20/22
Selected quadratic problems with linear constraints: 50
AVGASA, AVGASB, DEGENQP, DUALC1, DUALC2, DUALC8, GENHS28, HATFLDH, HS268, H
S35, HS35I, HS35MOD, HS44NEW, HS51, HS52, HS76, HS76I, PORTSNQP, TAME, ZECE
VIC2, CVXQP1, DUAL1, DUAL2, DUAL4, GOULDQP1, HS118, LOTSCHD, NASH, QPCBLEND
, QPNBLEND, CLEUVEN7, DUAL3, GMNCASE1, GMNCASE4, HIE1372D, PRIMAL1, PRIMAL2
, PRIMAL3, PRIMALC1, PRIMALC2, PRIMALC5, PRIMALC8, QPCBOEI1, QPCBOEI2, QPCS
TAIR, QPNBOEI2, QPNSTAIR, STATIC3, TABLE7, TARGUS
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
iteration and time limits are also passed to `solve` as `maxiters` and `maxtime`. Ipopt
treats these problems as general nonlinear programs; no QP-specific solver is used yet.
Adding further constrained backends and an exact-Hessian Ipopt variant is item 1 of #1857.

## Run

Each (problem, solver) pair is solved once by `run_single_solve`. A row records the return
code as reported by Optimization.jl and a `status` of `OK` when `solve` returned,
`FAILED` when it threw, or `LOAD_FAILED` when the CUTEst problem could not be
constructed. The reported time is `sol.stats.time` when the solver provides a finite,
non-negative value, and otherwise the wall-clock time measured around problem construction
and `solve` together. `run_benchmarks` errors if a category yields no `OK` rows, so a
broken environment fails the build instead of producing an empty page.

```julia
quadratic_results = run_benchmarks(
    "quadratic linear",
    quadratic_linear_problems,
    CONSTRAINED_SOLVERS,
)

display(quadratic_results)
```

```
Hard timeout: 240.0s per solve (worker process)
      From worker 2:	[ Info: Using local problem directory: /home/fleet/.ju
lia/artifacts/447005f21c5764d18f6ace9915318fb802f6c548/optrove-sif-0b335a4b
1a3c
      From worker 2:	[ Info: Call set_mastsif() if you want to use the full
 SIF collection.
Benchmark worker 2 ready (startup 12.6s)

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
 OK Success first 9.160s compile 9.148s clean 0.005s (total 11.519s)
  MadNLP             HS35                     OK Success first 9.766s compi
le 9.717s clean 0.032s (total 10.010s)
  NLopt-SLSQP        HS35                          From worker 2:	CUTEst so
lve skipped for HS35 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED first 0.000s compile 0.000s clean 0.000s (total 0.502s)
  NLopt-AUGLAG-LBFGS HS35                          From worker 2:	CUTEst so
lve skipped for HS35 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED first 0.000s compile 0.000s clean 0.000s (total 0.502s)

Running quadratic linear benchmarks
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
 OK Success 0.005s (first 0.008s, compile 0.000s, decode 0.123s)
  MadNLP             AVGASA                   OK Success 0.212s (first 0.23
5s, compile 0.000s, decode 0.123s)
  NLopt-SLSQP        AVGASA                        From worker 2:	CUTEst so
lve skipped for AVGASA with NLopt-SLSQP: constraint bounds are not of the c
ons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.122s)
  NLopt-AUGLAG-LBFGS AVGASA                        From worker 2:	CUTEst so
lve skipped for AVGASA with NLopt-AUGLAG-LBFGS: constraint bounds are not o
f the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLo
pt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.128s)
  Ipopt              AVGASB                        From worker 2:	┌ Info: V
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
 OK Success 0.006s (first 0.008s, compile 0.000s, decode 0.128s)
  MadNLP             AVGASB                   OK Success 0.178s (first 0.16
1s, compile 0.000s, decode 0.123s)
  NLopt-SLSQP        AVGASB                        From worker 2:	CUTEst so
lve skipped for AVGASB with NLopt-SLSQP: constraint bounds are not of the c
ons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.126s)
  NLopt-AUGLAG-LBFGS AVGASB                        From worker 2:	CUTEst so
lve skipped for AVGASB with NLopt-AUGLAG-LBFGS: constraint bounds are not o
f the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLo
pt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.123s)
  Ipopt              DEGENQP                       From worker 2:	┌ Info: V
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
 OK Success 0.012s (first 0.013s, compile 0.000s, decode 0.126s)
  MadNLP             DEGENQP                  OK MaxIters 5.084s (first 5.0
21s, compile 0.019s, decode 0.119s)
  NLopt-SLSQP        DEGENQP                       From worker 2:	CUTEst so
lve skipped for DEGENQP with NLopt-SLSQP: constraint bounds are not of the 
cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.128s)
  NLopt-AUGLAG-LBFGS DEGENQP                       From worker 2:	CUTEst so
lve skipped for DEGENQP with NLopt-AUGLAG-LBFGS: constraint bounds are not 
of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NL
opt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.122s)
  Ipopt              DUALC1                        From worker 2:	┌ Info: V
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
 OK Success 0.061s (first 0.063s, compile 0.000s, decode 0.127s)
  MadNLP             DUALC1                   OK MaxIters 0.874s (first 1.0
52s, compile 0.000s, decode 0.127s)
  NLopt-SLSQP        DUALC1                        From worker 2:	CUTEst so
lve skipped for DUALC1 with NLopt-SLSQP: constraint bounds are not of the c
ons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.132s)
  NLopt-AUGLAG-LBFGS DUALC1                        From worker 2:	CUTEst so
lve skipped for DUALC1 with NLopt-AUGLAG-LBFGS: constraint bounds are not o
f the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLo
pt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.129s)
  Ipopt              DUALC2                        From worker 2:	┌ Info: V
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
 OK Success 0.036s (first 0.038s, compile 0.000s, decode 0.126s)
  MadNLP             DUALC2                   OK Success 0.056s (first 0.06
2s, compile 0.000s, decode 0.127s)
  NLopt-SLSQP        DUALC2                        From worker 2:	CUTEst so
lve skipped for DUALC2 with NLopt-SLSQP: constraint bounds are not of the c
ons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.132s)
  NLopt-AUGLAG-LBFGS DUALC2                        From worker 2:	CUTEst so
lve skipped for DUALC2 with NLopt-AUGLAG-LBFGS: constraint bounds are not o
f the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLo
pt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.126s)
  Ipopt              DUALC8                        From worker 2:	┌ Info: V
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
 OK Success 0.076s (first 0.071s, compile 0.000s, decode 0.143s)
  MadNLP             DUALC8                   OK MaxIters 2.609s (first 2.6
45s, compile 0.024s, decode 0.131s)
  NLopt-SLSQP        DUALC8                        From worker 2:	CUTEst so
lve skipped for DUALC8 with NLopt-SLSQP: constraint bounds are not of the c
ons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.133s)
  NLopt-AUGLAG-LBFGS DUALC8                        From worker 2:	CUTEst so
lve skipped for DUALC8 with NLopt-AUGLAG-LBFGS: constraint bounds are not o
f the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLo
pt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.134s)
  Ipopt              GENHS28                       From worker 2:	┌ Info: V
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
 OK Success 0.005s (first 0.377s, compile 0.371s, decode 0.120s)
  MadNLP             GENHS28                  OK Success 0.002s (first 6.68
8s, compile 6.685s, decode 0.118s)
  NLopt-SLSQP        GENHS28                  OK Success 0.000s (first 1.21
2s, compile 1.200s, decode 0.129s)
  NLopt-AUGLAG-LBFGS GENHS28                       From worker 2:	┌ Warning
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
 OK Success 0.001s (first 0.139s, compile 0.138s, decode 0.119s)
  Ipopt              HATFLDH                       From worker 2:	┌ Info: V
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
 OK Success 0.006s (first 0.007s, compile 0.000s, decode 0.123s)
  MadNLP             HATFLDH                  OK Success 0.073s (first 0.10
2s, compile 0.004s, decode 0.126s)
  NLopt-SLSQP        HATFLDH                       From worker 2:	CUTEst so
lve skipped for HATFLDH with NLopt-SLSQP: constraint bounds are not of the 
cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.122s)
  NLopt-AUGLAG-LBFGS HATFLDH                       From worker 2:	CUTEst so
lve skipped for HATFLDH with NLopt-AUGLAG-LBFGS: constraint bounds are not 
of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NL
opt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.122s)
  Ipopt              HS268                         From worker 2:	┌ Info: V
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
 OK Success 0.041s (first 0.049s, compile 0.000s, decode 0.128s)
  MadNLP             HS268                    OK MaxIters 0.052s (first 0.0
53s, compile 0.000s, decode 0.129s)
  NLopt-SLSQP        HS268                         From worker 2:	CUTEst so
lve skipped for HS268 with NLopt-SLSQP: constraint bounds are not of the co
ns(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.120s)
  NLopt-AUGLAG-LBFGS HS268                         From worker 2:	CUTEst so
lve skipped for HS268 with NLopt-AUGLAG-LBFGS: constraint bounds are not of
 the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLop
t
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.122s)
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
 OK Success 0.004s (first 0.005s, compile 0.000s, decode 0.121s)
  MadNLP             HS35                     OK Success 0.033s (first 0.03
3s, compile 0.000s, decode 0.129s)
  NLopt-SLSQP        HS35                          From worker 2:	CUTEst so
lve skipped for HS35 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.131s)
  NLopt-AUGLAG-LBFGS HS35                          From worker 2:	CUTEst so
lve skipped for HS35 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.123s)
  Ipopt              HS35I                         From worker 2:	┌ Info: V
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
 OK Success 0.005s (first 0.006s, compile 0.000s, decode 0.121s)
  MadNLP             HS35I                    OK Success 0.011s (first 0.01
2s, compile 0.000s, decode 0.144s)
  NLopt-SLSQP        HS35I                         From worker 2:	CUTEst so
lve skipped for HS35I with NLopt-SLSQP: constraint bounds are not of the co
ns(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.143s)
  NLopt-AUGLAG-LBFGS HS35I                         From worker 2:	CUTEst so
lve skipped for HS35I with NLopt-AUGLAG-LBFGS: constraint bounds are not of
 the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLop
t
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.128s)
  Ipopt              HS35MOD                       From worker 2:	┌ Info: V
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
 OK Success 0.006s (first 0.008s, compile 0.000s, decode 0.123s)
  MadNLP             HS35MOD                  OK MaxIters 0.161s (first 5.5
53s, compile 5.392s, decode 0.130s)
  NLopt-SLSQP        HS35MOD                       From worker 2:	CUTEst so
lve skipped for HS35MOD with NLopt-SLSQP: constraint bounds are not of the 
cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.132s)
  NLopt-AUGLAG-LBFGS HS35MOD                       From worker 2:	CUTEst so
lve skipped for HS35MOD with NLopt-AUGLAG-LBFGS: constraint bounds are not 
of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NL
opt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.122s)
  Ipopt              HS44NEW                       From worker 2:	┌ Info: V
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
 OK Success 0.004s (first 0.006s, compile 0.000s, decode 0.121s)
  MadNLP             HS44NEW                  OK MaxIters 0.346s (first 0.3
45s, compile 0.000s, decode 0.120s)
  NLopt-SLSQP        HS44NEW                       From worker 2:	CUTEst so
lve skipped for HS44NEW with NLopt-SLSQP: constraint bounds are not of the 
cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.127s)
  NLopt-AUGLAG-LBFGS HS44NEW                       From worker 2:	CUTEst so
lve skipped for HS44NEW with NLopt-AUGLAG-LBFGS: constraint bounds are not 
of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NL
opt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.121s)
  Ipopt              HS51                          From worker 2:	┌ Info: V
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
 OK Success 0.003s (first 0.004s, compile 0.000s, decode 0.126s)
  MadNLP             HS51                     OK Success 0.001s (first 0.00
2s, compile 0.000s, decode 0.132s)
  NLopt-SLSQP        HS51                     OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.134s)
  NLopt-AUGLAG-LBFGS HS51                          From worker 2:	┌ Warning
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
 OK Failure 0.000s (first 0.004s, compile 0.004s, decode 0.126s)
  Ipopt              HS52                          From worker 2:	┌ Info: V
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
  MadNLP             HS52                     OK Success 0.010s (first 0.01
0s, compile 0.000s, decode 0.131s)
  NLopt-SLSQP        HS52                     OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.133s)
  NLopt-AUGLAG-LBFGS HS52                          From worker 2:	┌ Warning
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
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.128s)
  Ipopt              HS76                          From worker 2:	┌ Info: V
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
 OK Success 0.003s (first 0.004s, compile 0.000s, decode 0.120s)
  MadNLP             HS76                     OK Infeasible 0.084s (first 0
.084s, compile 0.000s, decode 0.128s)
  NLopt-SLSQP        HS76                          From worker 2:	CUTEst so
lve skipped for HS76 with NLopt-SLSQP: constraint bounds are not of the con
s(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.147s)
  NLopt-AUGLAG-LBFGS HS76                          From worker 2:	CUTEst so
lve skipped for HS76 with NLopt-AUGLAG-LBFGS: constraint bounds are not of 
the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.128s)
  Ipopt              HS76I                         From worker 2:	┌ Info: V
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
 OK Success 0.004s (first 0.006s, compile 0.000s, decode 0.121s)
  MadNLP             HS76I                    OK Success 0.116s (first 0.12
8s, compile 0.000s, decode 0.123s)
  NLopt-SLSQP        HS76I                         From worker 2:	CUTEst so
lve skipped for HS76I with NLopt-SLSQP: constraint bounds are not of the co
ns(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.125s)
  NLopt-AUGLAG-LBFGS HS76I                         From worker 2:	CUTEst so
lve skipped for HS76I with NLopt-AUGLAG-LBFGS: constraint bounds are not of
 the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLop
t
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.127s)
  Ipopt              PORTSNQP                      From worker 2:	┌ Info: V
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
 OK Success 0.005s (first 0.007s, compile 0.000s, decode 0.111s)
  MadNLP             PORTSNQP                 OK Success 0.010s (first 0.01
0s, compile 0.000s, decode 0.124s)
  NLopt-SLSQP        PORTSNQP                 OK Success 0.000s (first 0.96
0s, compile 0.951s, decode 0.118s)
  NLopt-AUGLAG-LBFGS PORTSNQP                      From worker 2:	┌ Warning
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
 OK MaxIters 0.003s (first 0.138s, compile 0.135s, decode 0.117s)
  Ipopt              TAME                          From worker 2:	┌ Info: V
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
 OK Success 0.002s (first 0.003s, compile 0.000s, decode 0.116s)
  MadNLP             TAME                     OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.114s)
  NLopt-SLSQP        TAME                     OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.115s)
  NLopt-AUGLAG-LBFGS TAME                          From worker 2:	┌ Warning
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
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.115s)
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
 OK Success 0.004s (first 0.006s, compile 0.000s, decode 0.144s)
  MadNLP             ZECEVIC2                 OK MaxIters 0.064s (first 0.0
64s, compile 0.000s, decode 0.128s)
  NLopt-SLSQP        ZECEVIC2                      From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.094s, compile 0.093s, decode 0.119s)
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
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.121s)
  Ipopt              CVXQP1                        From worker 2:	┌ Info: V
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
 OK Success 0.023s (first 0.024s, compile 0.000s, decode 0.122s)
  MadNLP             CVXQP1                   OK Success 0.113s (first 0.13
9s, compile 0.000s, decode 0.116s)
  NLopt-SLSQP        CVXQP1                   OK Success 0.037s (first 0.03
7s, compile 0.000s, decode 0.116s)
  NLopt-AUGLAG-LBFGS CVXQP1                        From worker 2:	┌ Warning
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
 OK MaxIters 0.036s (first 0.059s, compile 0.000s, decode 0.118s)
  Ipopt              DUAL1                         From worker 2:	┌ Info: V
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
 OK Success 0.263s (first 0.282s, compile 0.000s, decode 0.151s)
  MadNLP             DUAL1                    OK Success 0.390s (first 0.39
5s, compile 0.000s, decode 0.140s)
  NLopt-SLSQP        DUAL1                    OK Success 0.072s (first 0.07
2s, compile 0.000s, decode 0.144s)
  NLopt-AUGLAG-LBFGS DUAL1                         From worker 2:	┌ Warning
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
 OK Failure 0.033s (first 0.024s, compile 0.000s, decode 0.147s)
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
 OK Success 0.093s (first 0.099s, compile 0.000s, decode 0.144s)
  MadNLP             DUAL2                    OK Infeasible 0.229s (first 0
.229s, compile 0.000s, decode 0.146s)
  NLopt-SLSQP        DUAL2                    OK Success 0.122s (first 0.12
4s, compile 0.000s, decode 0.159s)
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
 OK Success 0.021s (first 0.021s, compile 0.000s, decode 0.145s)
  Ipopt              DUAL4                         From worker 2:	┌ Info: V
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
 OK Success 0.030s (first 0.039s, compile 0.000s, decode 0.138s)
  MadNLP             DUAL4                    OK Success 0.161s (first 0.15
5s, compile 0.000s, decode 0.145s)
  NLopt-SLSQP        DUAL4                    OK Success 0.060s (first 0.06
0s, compile 0.000s, decode 0.138s)
  NLopt-AUGLAG-LBFGS DUAL4                         From worker 2:	┌ Warning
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
 OK Success 0.010s (first 0.013s, compile 0.000s, decode 0.122s)
  MadNLP             GOULDQP1                 OK Success 0.019s (first 0.01
9s, compile 0.000s, decode 0.120s)
  NLopt-SLSQP        GOULDQP1                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.121s)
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
 OK Success 0.006s (first 0.006s, compile 0.000s, decode 0.117s)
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
 OK Success 0.006s (first 0.008s, compile 0.000s, decode 0.118s)
  MadNLP             HS118                    OK Infeasible 0.151s (first 0
.165s, compile 0.000s, decode 0.127s)
  NLopt-SLSQP        HS118                         From worker 2:	CUTEst so
lve skipped for HS118 with NLopt-SLSQP: constraint bounds are not of the co
ns(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.124s)
  NLopt-AUGLAG-LBFGS HS118                         From worker 2:	CUTEst so
lve skipped for HS118 with NLopt-AUGLAG-LBFGS: constraint bounds are not of
 the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLop
t
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.122s)
  Ipopt              LOTSCHD                       From worker 2:	┌ Info: V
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
 OK Success 0.006s (first 0.008s, compile 0.000s, decode 0.114s)
  MadNLP             LOTSCHD                  OK Success 0.010s (first 0.01
1s, compile 0.000s, decode 0.139s)
  NLopt-SLSQP        LOTSCHD                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.123s)
  NLopt-AUGLAG-LBFGS LOTSCHD                       From worker 2:	┌ Warning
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
 OK Success 0.004s (first 0.005s, compile 0.000s, decode 0.117s)
  Ipopt              NASH                          From worker 2:	┌ Info: V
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
 OK Infeasible 0.019s (first 0.021s, compile 0.000s, decode 0.120s)
  MadNLP             NASH                     OK MaxIters 0.187s (first 0.1
59s, compile 0.024s, decode 0.122s)
  NLopt-SLSQP        NASH                     OK Success 0.007s (first 0.00
7s, compile 0.000s, decode 0.124s)
  NLopt-AUGLAG-LBFGS NASH                          From worker 2:	┌ Warning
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
 OK Failure 0.006s (first 0.114s, compile 0.000s, decode 0.124s)
  Ipopt              QPCBLEND                      From worker 2:	┌ Info: V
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
 OK Success 0.033s (first 0.035s, compile 0.000s, decode 0.124s)
  MadNLP             QPCBLEND                 OK Success 0.268s (first 0.25
8s, compile 0.000s, decode 0.123s)
  NLopt-SLSQP        QPCBLEND                 OK Success 0.012s (first 0.32
1s, compile 0.296s, decode 0.130s)
  NLopt-AUGLAG-LBFGS QPCBLEND                      From worker 2:	┌ Warning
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
 OK MaxIters 0.063s (first 0.066s, compile 0.000s, decode 0.122s)
  Ipopt              QPNBLEND                      From worker 2:	┌ Info: V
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
 OK Success 0.053s (first 0.051s, compile 0.000s, decode 0.125s)
  MadNLP             QPNBLEND                 OK Success 0.158s (first 0.16
1s, compile 0.000s, decode 0.123s)
  NLopt-SLSQP        QPNBLEND                 OK Success 0.011s (first 0.01
1s, compile 0.000s, decode 0.122s)
  NLopt-AUGLAG-LBFGS QPNBLEND                      From worker 2:	┌ Warning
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
 OK MaxIters 0.057s (first 0.064s, compile 0.000s, decode 0.121s)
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
 OK Success 63.321s (first 67.553s, compile 0.000s, decode 0.196s)
  MadNLP             CLEUVEN7                 OK MaxTime 90.139s (first 90.
139s, compile 0.000s, decode 0.192s)
  NLopt-SLSQP        CLEUVEN7                      From worker 2:	 [rerun s
kipped: first run ended with MaxTime]┌ Warning: Verbosity toggle: convergen
ce_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.001s, compile 0.000s, decode 0.203s)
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
 OK Failure 0.000s (first 0.001s, compile 0.000s, decode 0.193s)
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
 OK Success 0.055s (first 0.065s, compile 0.000s, decode 0.149s)
  MadNLP             DUAL3                    OK Success 0.227s (first 0.23
7s, compile 0.000s, decode 0.146s)
  NLopt-SLSQP        DUAL3                    OK Success 0.252s (first 0.25
1s, compile 0.000s, decode 0.145s)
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
 OK Failure 0.001s (first 0.002s, compile 0.000s, decode 0.145s)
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
 OK Success 0.689s (first 0.672s, compile 0.000s, decode 0.188s)
  MadNLP             GMNCASE1                 OK MaxIters 19.359s (first 19
.616s, compile 0.000s, decode 0.190s)
  NLopt-SLSQP        GMNCASE1                 OK Success 0.251s (first 0.70
9s, compile 0.452s, decode 0.190s)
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
 OK MaxIters 0.692s (first 0.725s, compile 0.000s, decode 0.193s)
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
 OK Success 0.219s (first 0.178s, compile 0.000s, decode 0.221s)
  MadNLP             GMNCASE4                 OK Success 1.032s (first 1.01
2s, compile 0.000s, decode 0.215s)
  NLopt-SLSQP        GMNCASE4                 OK Success 0.066s (first 0.06
6s, compile 0.000s, decode 0.206s)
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
 OK Success 0.802s (first 0.826s, compile 0.000s, decode 0.207s)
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
 OK MaxTime 91.250s (first 91.250s, compile 0.000s, decode 0.122s)
  MadNLP             HIE1372D                 OK MaxIters 86.753s (first 83
.918s, compile 0.000s, decode 0.129s)
  NLopt-SLSQP        HIE1372D                      From worker 2:	 [rerun s
kipped: first run ended with MaxTime]┌ Warning: Verbosity toggle: convergen
ce_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.006s (first 0.001s, compile 0.000s, decode 0.122s)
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
 OK Failure 0.001s (first 0.001s, compile 0.000s, decode 0.120s)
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
 OK Success 0.061s (first 0.245s, compile 0.000s, decode 0.122s)
  MadNLP             PRIMAL1                  OK Success 2.388s (first 2.54
6s, compile 0.000s, decode 0.123s)
  NLopt-SLSQP        PRIMAL1                  OK Success 0.253s (first 0.25
4s, compile 0.000s, decode 0.124s)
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
 OK Success 0.100s (first 0.104s, compile 0.000s, decode 0.121s)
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
 OK Success 0.272s (first 0.360s, compile 0.000s, decode 0.127s)
  MadNLP             PRIMAL2                  OK Success 4.041s (first 4.25
4s, compile 0.000s, decode 0.129s)
  NLopt-SLSQP        PRIMAL2                  OK Success 1.389s (first 1.38
2s, compile 0.000s, decode 0.130s)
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
 OK Success 0.150s (first 0.148s, compile 0.000s, decode 0.129s)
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
 OK Success 0.442s (first 0.398s, compile 0.000s, decode 0.152s)
  MadNLP             PRIMAL3                  OK Success 4.396s (first 4.69
5s, compile 0.000s, decode 0.159s)
  NLopt-SLSQP        PRIMAL3                  OK Success 2.097s (first 2.10
1s, compile 0.000s, decode 0.143s)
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
 OK Success 0.372s (first 0.380s, compile 0.000s, decode 0.152s)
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
 OK Success 0.140s (first 0.138s, compile 0.000s, decode 0.125s)
  MadNLP             PRIMALC1                 OK MaxIters 0.498s (first 0.6
71s, compile 0.000s, decode 0.126s)
  NLopt-SLSQP        PRIMALC1                 OK Success 0.195s (first 0.19
8s, compile 0.000s, decode 0.118s)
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
 OK Success 0.014s (first 0.014s, compile 0.000s, decode 0.132s)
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
 OK Success 0.041s (first 0.051s, compile 0.000s, decode 0.127s)
  MadNLP             PRIMALC2                 OK MaxIters 0.231s (first 0.2
30s, compile 0.000s, decode 0.120s)
  NLopt-SLSQP        PRIMALC2                 OK Success 0.222s (first 0.22
3s, compile 0.000s, decode 0.121s)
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
 OK Success 0.020s (first 0.026s, compile 0.000s, decode 0.117s)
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
 OK Success 0.084s (first 0.090s, compile 0.000s, decode 0.131s)
  MadNLP             PRIMALC5                 OK MaxIters 0.418s (first 0.4
17s, compile 0.000s, decode 0.120s)
  NLopt-SLSQP        PRIMALC5                 OK Success 0.439s (first 0.43
8s, compile 0.000s, decode 0.118s)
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
 OK Success 0.024s (first 0.026s, compile 0.000s, decode 0.125s)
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
 OK Success 1.101s (first 1.077s, compile 0.000s, decode 0.128s)
  MadNLP             PRIMALC8                 OK Infeasible 0.504s (first 0
.483s, compile 0.000s, decode 0.125s)
  NLopt-SLSQP        PRIMALC8                 OK Success 4.127s (first 4.12
2s, compile 0.000s, decode 0.125s)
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
 OK MaxIters 0.102s (first 0.258s, compile 0.000s, decode 0.122s)
  Ipopt              QPCBOEI1                      From worker 2:	┌ Info: V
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
 OK Success 0.976s (first 1.065s, compile 0.000s, decode 0.131s)
  MadNLP             QPCBOEI1                 OK Infeasible 31.399s (first 
31.487s, compile 0.000s, decode 0.128s)
  NLopt-SLSQP        QPCBOEI1                      From worker 2:	CUTEst so
lve skipped for QPCBOEI1 with NLopt-SLSQP: constraint bounds are not of the
 cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.130s)
  NLopt-AUGLAG-LBFGS QPCBOEI1                      From worker 2:	CUTEst so
lve skipped for QPCBOEI1 with NLopt-AUGLAG-LBFGS: constraint bounds are not
 of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to N
Lopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.132s)
  Ipopt              QPCBOEI2                      From worker 2:	┌ Info: V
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
 OK Success 0.216s (first 0.228s, compile 0.000s, decode 0.122s)
  MadNLP             QPCBOEI2                 OK Success 0.347s (first 0.50
5s, compile 0.000s, decode 0.137s)
  NLopt-SLSQP        QPCBOEI2                      From worker 2:	CUTEst so
lve skipped for QPCBOEI2 with NLopt-SLSQP: constraint bounds are not of the
 cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.138s)
  NLopt-AUGLAG-LBFGS QPCBOEI2                      From worker 2:	CUTEst so
lve skipped for QPCBOEI2 with NLopt-AUGLAG-LBFGS: constraint bounds are not
 of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to N
Lopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.120s)
  Ipopt              QPCSTAIR                      From worker 2:	┌ Info: V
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
 OK Success 0.957s (first 0.966s, compile 0.000s, decode 0.132s)
  MadNLP             QPCSTAIR                 OK Infeasible 10.776s (first 
10.881s, compile 0.000s, decode 0.128s)
  NLopt-SLSQP        QPCSTAIR                      From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.125s)
  NLopt-AUGLAG-LBFGS QPCSTAIR                      From worker 2:	┌ Warning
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
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.135s)
  Ipopt              QPNBOEI2                      From worker 2:	┌ Info: V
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
 OK Success 0.304s (first 0.231s, compile 0.000s, decode 0.122s)
  MadNLP             QPNBOEI2                 OK MaxIters 2.293s (first 2.3
83s, compile 0.000s, decode 0.131s)
  NLopt-SLSQP        QPNBOEI2                      From worker 2:	CUTEst so
lve skipped for QPNBOEI2 with NLopt-SLSQP: constraint bounds are not of the
 cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.120s)
  NLopt-AUGLAG-LBFGS QPNBOEI2                      From worker 2:	CUTEst so
lve skipped for QPNBOEI2 with NLopt-AUGLAG-LBFGS: constraint bounds are not
 of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to N
Lopt
 SKIPPED SKIPPED 0.000s (first 0.000s, compile 0.000s, decode 0.116s)
  Ipopt              QPNSTAIR                      From worker 2:	┌ Info: V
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
 OK Success 1.318s (first 1.168s, compile 0.000s, decode 0.127s)
  MadNLP             QPNSTAIR                 OK Infeasible 16.735s (first 
16.847s, compile 0.000s, decode 0.127s)
  NLopt-SLSQP        QPNSTAIR                      From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.123s)
  NLopt-AUGLAG-LBFGS QPNSTAIR                      From worker 2:	┌ Warning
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
  Ipopt              STATIC3                       From worker 2:	┌ Info: V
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
 OK Failure 4.869s (first 5.023s, compile 0.000s, decode 0.126s)
  MadNLP             STATIC3                  OK MaxIters 3.133s (first 3.2
97s, compile 0.000s, decode 0.122s)
  NLopt-SLSQP        STATIC3                       From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 1.493s (first 1.495s, compile 0.000s, decode 0.125s)
  NLopt-AUGLAG-LBFGS STATIC3                       From worker 2:	┌ Warning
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
 OK MaxIters 0.155s (first 0.158s, compile 0.000s, decode 0.124s)
  Ipopt              TABLE7                        From worker 2:	┌ Info: V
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
 OK MaxIters 37.641s (first 37.371s, compile 0.000s, decode 0.128s)
  MadNLP             TABLE7                   OK MaxIters 27.154s (first 27
.576s, compile 0.000s, decode 0.135s)
  NLopt-SLSQP        TABLE7                        From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.129s)
  NLopt-AUGLAG-LBFGS TABLE7                        From worker 2:	┌ Warning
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
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.123s)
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
 OK MaxIters 1.821s (first 1.821s, compile 0.000s, decode 0.117s)
  MadNLP             TARGUS                   OK MaxIters 1.279s (first 1.4
42s, compile 0.000s, decode 0.131s)
  NLopt-SLSQP        TARGUS                        From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: INVALID_ARGS
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/vWKOv/src/OptimizationNLopt.jl:286
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.129s)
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
 OK Failure 0.000s (first 0.000s, compile 0.000s, decode 0.116s)
  quadratic linear: 164/164 attempted rows completed (100.0%); 36 skipped; 
status: OK=164, SKIPPED=36
200×19 DataFrame
 Row │ category          problem  solver              solver_class         
 n_ ⋯
     │ String            String   String              String               
 In ⋯
─────┼─────────────────────────────────────────────────────────────────────
─────
   1 │ quadratic linear  AVGASA   Ipopt               interior point       
    ⋯
   2 │ quadratic linear  AVGASA   MadNLP              interior point
   3 │ quadratic linear  AVGASA   NLopt-SLSQP         sequential quadratic
   4 │ quadratic linear  AVGASA   NLopt-AUGLAG-LBFGS  augmented Lagrangian
   5 │ quadratic linear  AVGASB   Ipopt               interior point       
    ⋯
   6 │ quadratic linear  AVGASB   MadNLP              interior point
   7 │ quadratic linear  AVGASB   NLopt-SLSQP         sequential quadratic
   8 │ quadratic linear  AVGASB   NLopt-AUGLAG-LBFGS  augmented Lagrangian
  ⋮  │        ⋮             ⋮             ⋮                    ⋮           
    ⋱
 194 │ quadratic linear  TABLE7   MadNLP              interior point       
    ⋯
 195 │ quadratic linear  TABLE7   NLopt-SLSQP         sequential quadratic
 196 │ quadratic linear  TABLE7   NLopt-AUGLAG-LBFGS  augmented Lagrangian
 197 │ quadratic linear  TARGUS   Ipopt               interior point
 198 │ quadratic linear  TARGUS   MadNLP              interior point       
    ⋯
 199 │ quadratic linear  TARGUS   NLopt-SLSQP         sequential quadratic
 200 │ quadratic linear  TARGUS   NLopt-AUGLAG-LBFGS  augmented Lagrangian
                                                 15 columns and 185 rows om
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
quadratic_summary = summarize_results(quadratic_results)

plot_solve_times(quadratic_results, "CUTEst quadratic Optimization.jl solve time")
plot_success_rates(quadratic_summary, "CUTEst quadratic Optimization.jl success rate")
plot_compile_times(quadratic_results, "CUTEst quadratic Optimization.jl compile time")
plot_performance_profile(quadratic_results,
    "CUTEst quadratic Optimization.jl performance profile")
plot_work_precision(quadratic_results, "CUTEst quadratic Optimization.jl work-precision")
```

```
Return code distribution:
  Success: 107
  SKIPPED: 36
  MaxIters: 26
  Failure: 21
  Infeasible: 8
  MaxTime: 2

Summary (local convergence-based solvers; success = return code in FirstOrd
erOptimal/Success/Terminated):
4×14 DataFrame
 Row │ category          solver_class          solver              complete
d_r ⋯
     │ String            String                String              Int64   
    ⋯
─────┼─────────────────────────────────────────────────────────────────────
─────
   1 │ quadratic linear  augmented Lagrangian  NLopt-AUGLAG-LBFGS          
    ⋯
   2 │ quadratic linear  interior point        Ipopt
   3 │ quadratic linear  interior point        MadNLP
   4 │ quadratic linear  sequential quadratic  NLopt-SLSQP
                                                              11 columns om
itted
```


![](figures/CUTEst_quadratic_4_1.png)
![](figures/CUTEst_quadratic_4_2.png)
![](figures/CUTEst_quadratic_4_3.png)
![](figures/CUTEst_quadratic_4_4.png)
![](figures/CUTEst_quadratic_4_5.png)


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/OptimizationCUTEst","CUTEst_quadratic.jmd")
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

