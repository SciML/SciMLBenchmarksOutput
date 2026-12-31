---
author: "SciMLBenchmarks contributors"
title: "CUTEst Box-Bounded Optimization.jl Benchmarks"
---


# CUTEst Box-Bounded Optimization.jl Benchmarks

This benchmark runs box-bounded problems (finite lower and/or upper bounds on at least one
variable, with no general equality or inequality constraints) from the
[CUTEst](https://github.com/JuliaSmoothOptimizers/CUTEst.jl) test set through the
Optimization.jl interface using `OptimizationNLPModels`. The problem pool is selected with
`CUTEst.select_sif_problems(max_con = 0, custom_filter = p -> p["variables"]["free"] < p["variables"]["number"])`.

All five CUTEst pages in this folder (`CUTEst_unconstrained`, `CUTEst_box_bounded`,
`CUTEst_bounded`, `CUTEst_unbounded`, `CUTEst_quadratic`) share the harness in
`cutest_benchmark_utils.jl`, which discovers applicable local solvers via
`SciMLBenchmarkTools.default_catalog()` / `benchmark_plan(..., LocalOptimization(...))`
and provides the guarded `Distributed` worker runner, warm-up, stratified problem
selection, solution-quality verification, Dolan–Moré performance profiles, and
work-precision plots.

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
selected and eligible counts are printed per bucket. This page sets `max_con = 0` because
its problems have box bounds only.

```julia
println("MAX_PROBLEMS_PER_CATEGORY = ", MAX_PROBLEMS_PER_CATEGORY)
println("MAX_NVAR = ", MAX_NVAR)
println("SOLVE_MAXITERS = ", SOLVE_MAXITERS)
println("SOLVE_TIMEOUT_SECONDS = ", SOLVE_TIMEOUT_SECONDS)
println("KNOWN_BAD_PROBLEMS = ", join(sort(collect(keys(KNOWN_BAD_PROBLEMS))), ", "))

box_bounded_candidates = collect(
    CUTEst.select_sif_problems(
        max_con = 0,
        max_var = MAX_NVAR,
        custom_filter = p -> p["variables"]["free"] < p["variables"]["number"],
    ),
)
box_bounded_problems = select_safe_problems(
    box_bounded_candidates;
    max_var = MAX_NVAR,
    max_con = 0,
)

println("Selected box-bounded problems: ", length(box_bounded_problems))
println(join(box_bounded_problems, ", "))

_, box_size_buckets = classification_buckets(MAX_NVAR, 0, NVAR_BUCKET_EDGES)
selected_size_buckets = zeros(Int, length(NVAR_BUCKET_EDGES) + 1)
for name in box_bounded_problems
    bucket = get(box_size_buckets, uppercase(name), 0)
    @assert bucket > 0 "selected problem $name is absent from CUTEst variable-count filters"
    selected_size_buckets[bucket] += 1
end
@assert all(>(0), selected_size_buckets) "box-bounded selection must cover every variable-size bucket"
@assert select_safe_problems(reverse(box_bounded_candidates); max_var = MAX_NVAR, max_con = 0) ==
    box_bounded_problems "selection must not depend on CUTEst candidate order"
```

```
MAX_PROBLEMS_PER_CATEGORY = 30
MAX_NVAR = 1000
SOLVE_MAXITERS = 1000
SOLVE_TIMEOUT_SECONDS = 60.0
KNOWN_BAD_PROBLEMS = 
Selected 30 of 117 eligible problems (selected/eligible per bucket): 1-10 v
ars: 10/89, 11-100 vars: 10/12, 101-1000 vars: 10/16
Selected box-bounded problems: 30
AIRCRFTB, DGOSPEC, HATFLDB, HS4, LEVYMONT9, PALMER2A, PALMER4E, PALMER8E, S
368, YFIT, 3PK, BLEACHNG, BQPGABIM, CHEBYQAD, DECONVB, DECONVU, HATFLDC, LE
VYMONT, MINSURF, SANTALS, DIAGIQE, DIAGNQB, DIAGNQE, DIAGPQB, DIAGPQT, GENR
OSEB, HARKERP2, POWELLBC, PROBPENL, SINEALI
Selected 30 of 117 eligible problems (selected/eligible per bucket): 1-10 v
ars: 10/89, 11-100 vars: 10/12, 101-1000 vars: 10/16
```





## Solvers

Applicable local solvers are discovered from `SciMLBenchmarkTools.default_catalog()` via
`discover_solvers(WARMUP_BOX_BOUNDED_PROBLEM; coverage = :recommended, include_derivative_free = true)`.
Without general constraints, box-capable solvers across Optim.jl (`Fminbox` wrappers for
`LBFGS`, `BFGS`, `ConjugateGradient`, `NelderMead`, plus `IPNewton`), `LBFGSB`,
`NLopt` (`LD_LBFGS`, `LN_BOBYQA`, `LD_SLSQP`, `AUGLAG`), `Ipopt`
(limited-memory Hessian via `OptimizationIpopt.IpoptOptimizer`), and `MadNLP`
(`CompactLBFGS` via `OptimizationMadNLP.MadNLPOptimizer`) compete directly.
`Optim.Fminbox` rejects `Newton`, `NewtonTrustRegion`, and `KrylovTrustRegion` inner
optimizers, so `solver_category_skip_reason` excludes those on box-bounded problems.

```julia
box_bounded_solvers = discover_solvers(
    WARMUP_BOX_BOUNDED_PROBLEM;
    coverage = :recommended,
    include_derivative_free = true,
)
```

```
[harness skip] Newton: Optim.Fminbox does not support Newton or trust-reg
ion inner optimizers
  [harness skip] NewtonTrustRegion: Optim.Fminbox does not support Newton o
r trust-region inner optimizers
Catalog discovery on AIRCRFTB (coverage=recommended):
  Local convergence-based (12): Ipopt, MadNLP, NLopt LD_LBFGS, BFGS, LBFGS,
 NelderMead, LBFGSB, NLopt AUGLAG (LD_LBFGS), NLopt LD_SLSQP, NLopt LN_BOBY
QA, ConjugateGradient, IPNewton
  Excluded by SciMLBenchmarkTools (9):
    - Adam: stochastic solvers disabled on LocalOptimization profile
    - PolyOpt: algorithm does not support box bounds (lb/ub)
    - NLopt GN_CRS2_LM: global optimization solvers disabled on LocalOptimi
zation profile
    - NLopt GN_DIRECT: global optimization solvers disabled on LocalOptimiz
ation profile
    - ParticleSwarm: global optimization solvers disabled on LocalOptimizat
ion profile
    - SAMIN: global optimization solvers disabled on LocalOptimization prof
ile
    - SimulatedAnnealing: global optimization solvers disabled on LocalOpti
mization profile
    - AdamW: stochastic solvers disabled on LocalOptimization profile
    - RMSProp: stochastic solvers disabled on LocalOptimization profile
12-element Vector{String}:
 "Ipopt"
 "MadNLP"
 "NLopt LD_LBFGS"
 "BFGS"
 "LBFGS"
 "NelderMead"
 "LBFGSB"
 "NLopt AUGLAG (LD_LBFGS)"
 "NLopt LD_SLSQP"
 "NLopt LN_BOBYQA"
 "ConjugateGradient"
 "IPNewton"
```





## Run

The harness starts each solver from the CUTEst initial point projected onto the closed
variable bounds. When projection changes the start, the log reports the maximum raw
bound violation and the number of coordinates changed.

Each (problem, solver) pair is run in a guarded `Distributed` worker process after a
per-solver warm-up. The first solve measures wall-clock time including any remaining
per-problem-shape compilation (`first_solve_secs`, `compile_secs`), and the second solve
on a fresh `OptimizationProblem` is the primary `secs` metric (skipped if the first run
hit `MaxTime` or exceeded `maxtime`). `run_benchmarks` errors if a category is degenerate
(too few completed rows or a solver with zero completions).

```julia
# Worst case: 30 problems x ~13 solvers x 30 s = 11,700 s.
box_bounded_timeout_seconds = 30.0

box_results = run_benchmarks(
    "box bounded",
    box_bounded_problems,
    box_bounded_solvers;
    maxtime = box_bounded_timeout_seconds,
)

display(box_results)
```

```
Hard timeout: 120.0s per solve (worker process)
      From worker 2:	[ Info: Using local problem directory: /home/fleet/.ju
lia/artifacts/447005f21c5764d18f6ace9915318fb802f6c548/optrove-sif-0b335a4b
1a3c
      From worker 2:	[ Info: Call set_mastsif() if you want to use the full
 SIF collection.
Benchmark worker 2 ready (startup 16.0s)

Warming up solvers (JIT), results are not benchmarked:
  Ipopt              ROSENBR                  OK Success first 3.918s compi
le 3.901s clean 0.009s (total 6.015s)
  MadNLP             ROSENBR                  OK Success first 7.087s compi
le 7.081s clean 0.005s (total 7.510s)
  NLopt LD_LBFGS     ROSENBR                  OK Success first 0.248s compi
le 0.246s clean 0.000s (total 0.502s)
  BFGS               ROSENBR                  OK Success first 1.277s compi
le 1.277s clean 0.000s (total 1.503s)
  LBFGS              ROSENBR                  OK Success first 0.697s compi
le 0.696s clean 0.000s (total 1.002s)
  NelderMead         ROSENBR                  OK Success first 0.574s compi
le 0.574s clean 0.000s (total 1.002s)
  LBFGSB             ROSENBR                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success first 0.566s compile 0.565s clean 0.000s (total 1.001s)
  NLopt AUGLAG (LD_LBFGS) HS35                          From worker 2:	CUTE
st solve skipped for HS35 with NLopt AUGLAG (LD_LBFGS): constraint bounds a
re not of the cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passe
s to NLopt
 SKIPPED SKIPPED first 0.000s compile 0.000s clean 0.000s (total 0.502s)
  NLopt LD_SLSQP     HS35                          From worker 2:	CUTEst so
lve skipped for HS35 with NLopt LD_SLSQP: constraint bounds are not of the 
cons(x) <= 0 / cons(x) == 0 form that OptimizationNLopt passes to NLopt
 SKIPPED SKIPPED first 0.000s compile 0.000s clean 0.000s (total 0.502s)
  NLopt LN_BOBYQA    ROSENBR                  OK Success first 0.001s compi
le 0.000s clean 0.000s (total 0.501s)
  ConjugateGradient  ROSENBR                  OK Success first 0.560s compi
le 0.560s clean 0.000s (total 1.002s)
  IPNewton           HS35                          From worker 2:	CUTEst so
lve skipped for HS35 with IPNewton: requires constraint Hessians (cons_h) n
ot supplied by OptimizationNLPModels
 SKIPPED SKIPPED first 0.000s compile 0.000s clean 0.000s (total 0.501s)

Running box bounded benchmarks
Problems: 30
Solvers: Ipopt, MadNLP, NLopt LD_LBFGS, BFGS, LBFGS, NelderMead, LBFGSB, NL
opt AUGLAG (LD_LBFGS), NLopt LD_SLSQP, NLopt LN_BOBYQA, ConjugateGradient, 
IPNewton
Per-solve time cap: 30.0 s
  Ipopt              AIRCRFTB                 OK Success 0.011s (first 0.29
7s, compile 0.285s, decode 0.129s)
  MadNLP             AIRCRFTB                 OK Success 0.012s (first 4.69
9s, compile 4.687s, decode 0.106s)
  NLopt LD_LBFGS     AIRCRFTB                 OK Success 0.000s (first 0.15
6s, compile 0.155s, decode 0.129s)
  BFGS               AIRCRFTB                      From worker 2:	┌ Warning
: Initial position cannot be on the boundary of the box. Moving elements to
 the interior.
      From worker 2:	│ Element indices affected: [6, 7, 8]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [6, 7, 8]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
 OK Success 0.000s (first 1.859s, compile 1.858s, decode 0.121s)
  LBFGS              AIRCRFTB                      From worker 2:	┌ Warning
: Initial position cannot be on the boundary of the box. Moving elements to
 the interior.
      From worker 2:	│ Element indices affected: [6, 7, 8]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [6, 7, 8]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
 OK Success 0.000s (first 0.860s, compile 0.859s, decode 0.115s)
  NelderMead         AIRCRFTB                      From worker 2:	┌ Warning
: Initial position cannot be on the boundary of the box. Moving elements to
 the interior.
      From worker 2:	│ Element indices affected: [6, 7, 8]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	CUTEst solve failed for AIRCRFTB with NelderMead: Argu
mentError: Could not compute finite initial mu for Fminbox, got: NaN. Pleas
e provide a finite mu0 value.
      From worker 2:	Stacktrace:
      From worker 2:	  [1] initial_mu(box::Optim.BoxBarrier{Vector{Float64}
, Vector{Float64}}, x::Vector{Float64}, g_x::Vector{Float64}, F::Fminbox{Ne
lderMead{Optim.AffineSimplexer, Optim.AdaptiveParameters}, Float64, Optim.v
ar"#Fminbox##0#Fminbox##1"})
      From worker 2:	    @ Optim ~/.julia/packages/Optim/z6105/src/multivar
iate/solvers/constrained/fminbox.jl:260
      From worker 2:	  [2] optimize(df::NLSolversBase.OnceDifferentiable{Fl
oat64, Vector{Float64}, Float64, Vector{Float64}}, l::Vector{Float64}, u::V
ector{Float64}, x0::Vector{Float64}, F::Fminbox{NelderMead{Optim.AffineSimp
lexer, Optim.AdaptiveParameters}, Float64, Optim.var"#Fminbox##0#Fminbox##1
"}, options::Optim.Options{Float64, OptimizationOptimJL.var"#_cb#_cb##1"{Op
timizationCache{Fminbox{NelderMead{Optim.AffineSimplexer, Optim.AdaptivePar
ameters}, Float64, Optim.var"#Fminbox##0#Fminbox##1"}, true, OptimizationFu
nction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, O
ptimizationBase.var"#grad#204"{SciMLBase.NullParameters, OptimizationFuncti
on{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, Optim
izationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationN
LPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels
.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME),
 Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, SciMLBase.FullSpecialize}}, Nothing, OptimizationBase.var"#
hess#206"{SciMLBase.NullParameters, OptimizationFunction{true, NoAD, Optimi
zationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"
#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"
{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstMod
el{Float64}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, No
thing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciML
Base.FullSpecialize}}, Nothing, OptimizationBase.var"#hv#208"{SciMLBase.Nul
lParameters, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#f#
2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Fl
oat64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}},
 Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciML
Base.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typ
eof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpeci
alize}, OptimizationBase.ReInitCache{Vector{Float64}, SciMLBase.NullParamet
ers}, Vector{Float64}, Vector{Float64}, Nothing, Nothing, ObjSense, Bool, O
ptimizationBase.NullCallback, Nothing, OptimizationVerbosity{true}, Nothing
}, NelderMead{Optim.AffineSimplexer, Optim.AdaptiveParameters}, Base.RefVal
ue{Int64}}})
      From worker 2:	    @ Optim ~/.julia/packages/Optim/z6105/src/multivar
iate/solvers/constrained/fminbox.jl:479
      From worker 2:	  [3] __solve(cache::OptimizationCache{Fminbox{NelderM
ead{Optim.AffineSimplexer, Optim.AdaptiveParameters}, Float64, Optim.var"#F
minbox##0#Fminbox##1"}, true, OptimizationFunction{true, NoAD, Optimization
NLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationBase.var"#grad#204"{
SciMLBase.NullParameters, OptimizationFunction{true, NoAD, OptimizationNLPM
odels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{C
UTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstMod
el{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64
}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing,
 typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullS
pecialize}}, Nothing, OptimizationBase.var"#hess#206"{SciMLBase.NullParamet
ers, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEs
tModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}},
 Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing
, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing,
 Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEF
AULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothin
g, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing,
 OptimizationBase.var"#hv#208"{SciMLBase.NullParameters, OptimizationFuncti
on{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, Optim
izationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationN
LPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels
.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME),
 Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, SciMLBase.FullSpecialize}}, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_
NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, Nothing, SciMLBase.FullSpecialize}, OptimizationBase.ReInit
Cache{Vector{Float64}, SciMLBase.NullParameters}, Vector{Float64}, Vector{F
loat64}, Nothing, Nothing, ObjSense, Bool, OptimizationBase.NullCallback, N
othing, OptimizationVerbosity{true}, Nothing})
      From worker 2:	    @ OptimizationOptimJL ~/.julia/packages/Optimizati
onOptimJL/b2I2H/src/OptimizationOptimJL.jl:405
      From worker 2:	  [4] solve!(cache::OptimizationCache{Fminbox{NelderMe
ad{Optim.AffineSimplexer, Optim.AdaptiveParameters}, Float64, Optim.var"#Fm
inbox##0#Fminbox##1"}, true, OptimizationFunction{true, NoAD, OptimizationN
LPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationBase.var"#grad#204"{S
ciMLBase.NullParameters, OptimizationFunction{true, NoAD, OptimizationNLPMo
dels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CU
TEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstMode
l{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}
}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, 
typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSp
ecialize}}, Nothing, OptimizationBase.var"#hess#206"{SciMLBase.NullParamete
rs, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEst
Model{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, 
Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing,
 OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFA
ULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing, 
OptimizationBase.var"#hv#208"{SciMLBase.NullParameters, OptimizationFunctio
n{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, Optimi
zationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNL
PModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.
var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, SciMLBase.FullSpecialize}}, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_N
O_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, SciMLBase.FullSpecialize}, OptimizationBase.ReInitC
ache{Vector{Float64}, SciMLBase.NullParameters}, Vector{Float64}, Vector{Fl
oat64}, Nothing, Nothing, ObjSense, Bool, OptimizationBase.NullCallback, No
thing, OptimizationVerbosity{true}, Nothing})
      From worker 2:	    @ OptimizationBase ~/.julia/packages/OptimizationB
ase/8JO8r/src/solve.jl:255
      From worker 2:	  [5] #solve_call#9
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:301 [inlined]
      From worker 2:	  [6] solve_call
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:288 [inlined]
      From worker 2:	  [7] #solve_up#8
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:284 [inlined]
      From worker 2:	  [8] solve_up
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:275 [inlined]
      From worker 2:	  [9] #solve#2
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:76 [inlined]
      From worker 2:	 [10] solve_once(prob::OptimizationProblem{true, Optim
izationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Flo
at64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, 
OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, Optimiza
tionNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSER
VED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, Vector{Float64}, Sc
iMLBase.NullParameters, Vector{Float64}, Vector{Float64}, Nothing, Nothing,
 Nothing, ObjSense, Nothing, @Kwargs{}}, solver_name::String; maxtime::Floa
t64)
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:484
      From worker 2:	 [11] (::var"#39#40"{Float64, String})()
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:654
      From worker 2:	 [12] with_logstate(f::var"#39#40"{Float64, String}, l
ogstate::Base.CoreLogging.LogState)
      From worker 2:	    @ Base.CoreLogging ./logging/logging.jl:542
      From worker 2:	 [13] with_logger
      From worker 2:	    @ ./logging/logging.jl:653 [inlined]
      From worker 2:	 [14] run_single_solve(problem_name::String, solver_na
me::String; maxtime::Float64)
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:653
      From worker 2:	 [15] top-level scope
      From worker 2:	    @ none:1
      From worker 2:	 [16] eval(m::Module, e::Any)
      From worker 2:	    @ Core ./boot.jl:489
      From worker 2:	 [17] (::Distributed.var"#handle_msg##4#handle_msg##5"
{Distributed.CallMsg{:call_fetch}})()
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:287
      From worker 2:	 [18] run_work_thunk(thunk::Distributed.var"#handle_ms
g##4#handle_msg##5"{Distributed.CallMsg{:call_fetch}}, print_error::Bool)
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:70
      From worker 2:	 [19] (::Distributed.var"#handle_msg##2#handle_msg##3"
{Distributed.CallMsg{:call_fetch}, Distributed.MsgHeader, Sockets.TCPSocket
})()
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:287
 FAILED FAILED 1.012s (first 0.507s, compile 0.506s, decode 0.106s)
  LBFGSB             AIRCRFTB                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.277s, compile 0.277s, decode 0.128s)
  NLopt AUGLAG (LD_LBFGS) AIRCRFTB                 OK Success 0.000s (first
 0.073s, compile 0.073s, decode 0.121s)
  NLopt LD_SLSQP     AIRCRFTB                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.117s)
  NLopt LN_BOBYQA    AIRCRFTB                 OK MaxIters 0.002s (first 0.0
02s, compile 0.000s, decode 0.110s)
  ConjugateGradient  AIRCRFTB                      From worker 2:	┌ Warning
: Initial position cannot be on the boundary of the box. Moving elements to
 the interior.
      From worker 2:	│ Element indices affected: [6, 7, 8]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [6, 7, 8]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
 OK Success 0.000s (first 1.067s, compile 1.066s, decode 0.111s)
  IPNewton           AIRCRFTB                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
 OK Success 0.001s (first 3.045s, compile 3.040s, decode 0.107s)
  Ipopt              DGOSPEC                  OK Success 0.007s (first 0.00
8s, compile 0.000s, decode 0.111s)
  MadNLP             DGOSPEC                  OK Success 0.007s (first 2.93
9s, compile 2.931s, decode 0.121s)
  NLopt LD_LBFGS     DGOSPEC                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.113s)
  BFGS               DGOSPEC                  OK Success 0.006s (first 0.01
4s, compile 0.008s, decode 0.123s)
  LBFGS              DGOSPEC                  OK Success 0.000s (first 0.24
8s, compile 0.248s, decode 0.119s)
  NelderMead         DGOSPEC                  OK Success 0.000s (first 0.35
2s, compile 0.352s, decode 0.107s)
  LBFGSB             DGOSPEC                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.121s)
  NLopt AUGLAG (LD_LBFGS) DGOSPEC                  OK Success 0.000s (first
 0.000s, compile 0.000s, decode 0.119s)
  NLopt LD_SLSQP     DGOSPEC                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.119s)
  NLopt LN_BOBYQA    DGOSPEC                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.125s)
  ConjugateGradient  DGOSPEC                  OK Success 0.002s (first 0.15
2s, compile 0.149s, decode 0.129s)
  IPNewton           DGOSPEC                       From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
 OK Success 0.000s (first 0.001s, compile 0.000s, decode 0.120s)
  Ipopt              HATFLDB                  OK Success 0.005s (first 0.00
6s, compile 0.000s, decode 0.121s)
  MadNLP             HATFLDB                  OK Success 0.002s (first 0.00
3s, compile 0.000s, decode 0.135s)
  NLopt LD_LBFGS     HATFLDB                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.119s)
  BFGS               HATFLDB                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.118s)
  LBFGS              HATFLDB                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.118s)
  NelderMead         HATFLDB                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.125s)
  LBFGSB             HATFLDB                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.127s)
  NLopt AUGLAG (LD_LBFGS) HATFLDB                  OK Success 0.000s (first
 0.000s, compile 0.000s, decode 0.120s)
  NLopt LD_SLSQP     HATFLDB                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.118s)
  NLopt LN_BOBYQA    HATFLDB                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.120s)
  ConjugateGradient  HATFLDB                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.125s)
  IPNewton           HATFLDB                       From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
 OK Success 0.000s (first 0.001s, compile 0.000s, decode 0.120s)
  Ipopt              HS4                      OK Success 0.001s (first 0.00
2s, compile 0.000s, decode 0.110s)
  MadNLP             HS4                      OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.096s)
  NLopt LD_LBFGS     HS4                      OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.097s)
  BFGS               HS4                      OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.107s)
  LBFGS              HS4                      OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.108s)
  NelderMead         HS4                      OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.106s)
  LBFGSB             HS4                           From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.106s)
  NLopt AUGLAG (LD_LBFGS) HS4                      OK Success 0.000s (first
 0.000s, compile 0.000s, decode 0.106s)
  NLopt LD_SLSQP     HS4                      OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.105s)
  NLopt LN_BOBYQA    HS4                      OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.110s)
  ConjugateGradient  HS4                      OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.105s)
  IPNewton           HS4                           From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
 OK Success 0.000s (first 0.001s, compile 0.000s, decode 0.106s)
  Ipopt              LEVYMONT9                OK Success 0.006s (first 0.00
7s, compile 0.000s, decode 0.127s)
  MadNLP             LEVYMONT9                OK Success 0.004s (first 0.00
4s, compile 0.000s, decode 0.127s)
  NLopt LD_LBFGS     LEVYMONT9                OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.135s)
  BFGS               LEVYMONT9                OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.127s)
  LBFGS              LEVYMONT9                OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.138s)
  NelderMead         LEVYMONT9                OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.131s)
  LBFGSB             LEVYMONT9                     From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.128s)
  NLopt AUGLAG (LD_LBFGS) LEVYMONT9                OK Success 0.000s (first
 0.000s, compile 0.000s, decode 0.129s)
  NLopt LD_SLSQP     LEVYMONT9                OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.129s)
  NLopt LN_BOBYQA    LEVYMONT9                OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.128s)
  ConjugateGradient  LEVYMONT9                OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.129s)
  IPNewton           LEVYMONT9                     From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.136s)
  Ipopt              PALMER2A                 OK Success 0.073s (first 0.08
0s, compile 0.000s, decode 0.127s)
  MadNLP             PALMER2A                 OK Infeasible 0.161s (first 0
.153s, compile 0.000s, decode 0.122s)
  NLopt LD_LBFGS     PALMER2A                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.108s)
  BFGS               PALMER2A                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.119s)
  LBFGS              PALMER2A                 OK Success 0.052s (first 0.05
6s, compile 0.000s, decode 0.121s)
  NelderMead         PALMER2A                 OK Success 0.007s (first 0.00
7s, compile 0.000s, decode 0.126s)
  LBFGSB             PALMER2A                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.121s)
  NLopt AUGLAG (LD_LBFGS) PALMER2A                 OK Success 0.000s (first
 0.000s, compile 0.000s, decode 0.120s)
  NLopt LD_SLSQP     PALMER2A                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.110s)
  NLopt LN_BOBYQA    PALMER2A                 OK MaxIters 0.002s (first 0.0
03s, compile 0.000s, decode 0.111s)
  ConjugateGradient  PALMER2A                 OK Success 0.058s (first 0.07
2s, compile 0.000s, decode 0.110s)
  IPNewton           PALMER2A                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.108s)
  Ipopt              PALMER4E                 OK Success 0.036s (first 0.04
0s, compile 0.000s, decode 0.126s)
  MadNLP             PALMER4E                 OK Success 0.114s (first 0.12
5s, compile 0.000s, decode 0.123s)
  NLopt LD_LBFGS     PALMER4E                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.109s)
  BFGS               PALMER4E                 OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.123s)
  LBFGS              PALMER4E                 OK Success 0.004s (first 0.00
4s, compile 0.000s, decode 0.120s)
  NelderMead         PALMER4E                 OK Success 0.005s (first 0.00
5s, compile 0.000s, decode 0.126s)
  LBFGSB             PALMER4E                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.122s)
  NLopt AUGLAG (LD_LBFGS) PALMER4E                      From worker 2:	┌ Wa
rning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 0.000s (first 0.005s, compile 0.005s, decode 0.123s)
  NLopt LD_SLSQP     PALMER4E                 OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.121s)
  NLopt LN_BOBYQA    PALMER4E                 OK MaxIters 0.003s (first 0.0
04s, compile 0.000s, decode 0.124s)
  ConjugateGradient  PALMER4E                 OK Success 0.991s (first 1.00
1s, compile 0.000s, decode 0.122s)
  IPNewton           PALMER4E                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
 OK Success 0.002s (first 0.002s, compile 0.000s, decode 0.122s)
  Ipopt              PALMER8E                 OK Failure 0.190s (first 0.19
1s, compile 0.000s, decode 0.114s)
  MadNLP             PALMER8E                 OK Success 0.238s (first 0.24
3s, compile 0.000s, decode 0.109s)
  NLopt LD_LBFGS     PALMER8E                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.113s)
  BFGS               PALMER8E                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.110s)
  LBFGS              PALMER8E                 OK Success 0.002s (first 0.00
3s, compile 0.000s, decode 0.113s)
  NelderMead         PALMER8E                 OK Success 0.006s (first 0.00
7s, compile 0.000s, decode 0.126s)
  LBFGSB             PALMER8E                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.003s (first 0.003s, compile 0.000s, decode 0.123s)
  NLopt AUGLAG (LD_LBFGS) PALMER8E                 OK Success 0.000s (first
 0.000s, compile 0.000s, decode 0.110s)
  NLopt LD_SLSQP     PALMER8E                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.114s)
  NLopt LN_BOBYQA    PALMER8E                 OK MaxIters 0.003s (first 0.0
04s, compile 0.000s, decode 0.122s)
  ConjugateGradient  PALMER8E                 OK Success 0.073s (first 0.07
7s, compile 0.000s, decode 0.118s)
  IPNewton           PALMER8E                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.113s)
  Ipopt              S368                     OK Success 0.003s (first 0.00
4s, compile 0.000s, decode 0.108s)
  MadNLP             S368                     OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.126s)
  NLopt LD_LBFGS     S368                     OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.111s)
  BFGS               S368                     OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.107s)
  LBFGS              S368                     OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.111s)
  NelderMead         S368                     OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.119s)
  LBFGSB             S368                          From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.123s)
  NLopt AUGLAG (LD_LBFGS) S368                     OK Success 0.000s (first
 0.000s, compile 0.000s, decode 0.118s)
  NLopt LD_SLSQP     S368                     OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.120s)
  NLopt LN_BOBYQA    S368                     OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.118s)
  ConjugateGradient  S368                     OK Success 0.001s (first 0.00
0s, compile 0.000s, decode 0.107s)
  IPNewton           S368                          From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.111s)
  Ipopt              YFIT                     OK Success 0.028s (first 0.02
9s, compile 0.000s, decode 0.114s)
  MadNLP             YFIT                     OK Success 0.055s (first 0.06
1s, compile 0.000s, decode 0.125s)
  NLopt LD_LBFGS     YFIT                     OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.122s)
  BFGS               YFIT                     OK Success 0.050s (first 0.05
5s, compile 0.000s, decode 0.129s)
  LBFGS              YFIT                     OK Success 0.005s (first 0.00
5s, compile 0.000s, decode 0.128s)
  NelderMead         YFIT                     OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.128s)
  LBFGSB             YFIT                          From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.130s)
  NLopt AUGLAG (LD_LBFGS) YFIT                     OK Success 0.000s (first
 0.001s, compile 0.000s, decode 0.127s)
  NLopt LD_SLSQP     YFIT                     OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.127s)
  NLopt LN_BOBYQA    YFIT                     OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.114s)
  ConjugateGradient  YFIT                     OK Success 0.002s (first 0.00
3s, compile 0.000s, decode 0.115s)
  IPNewton           YFIT                          From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.129s)
  Ipopt              3PK                      OK MaxIters 0.358s (first 0.3
72s, compile 0.000s, decode 0.115s)
  MadNLP             3PK                      OK MaxIters 0.606s (first 0.6
15s, compile 0.000s, decode 0.094s)
  NLopt LD_LBFGS     3PK                      OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.098s)
  BFGS               3PK                      OK Success 0.001s (first 0.00
2s, compile 0.000s, decode 0.098s)
  LBFGS              3PK                      OK Success 0.074s (first 0.07
9s, compile 0.000s, decode 0.107s)
  NelderMead         3PK                      OK Success 0.419s (first 0.42
0s, compile 0.000s, decode 0.097s)
  LBFGSB             3PK                           From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK MaxIters 0.009s (first 0.009s, compile 0.000s, decode 0.100s)
  NLopt AUGLAG (LD_LBFGS) 3PK                      OK Success 0.002s (first
 0.002s, compile 0.000s, decode 0.096s)
  NLopt LD_SLSQP     3PK                      OK Success 0.003s (first 0.00
3s, compile 0.000s, decode 0.113s)
  NLopt LN_BOBYQA    3PK                      OK MaxIters 0.025s (first 0.0
26s, compile 0.000s, decode 0.107s)
  ConjugateGradient  3PK                      OK Success 0.175s (first 0.17
8s, compile 0.000s, decode 0.105s)
  IPNewton           3PK                           From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.099s)
  Ipopt              BLEACHNG                      From worker 2:	EXTER_BLE
ACHNG.f:1652:72:
      From worker 2:	
      From worker 2:	 1652 |  26     IF (IOPT(I) .LT. 0 .OR. IOPT(I) .GT. 1
) GO TO 607
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 26 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1746:72:
      From worker 2:	
      From worker 2:	 1746 |  80     RWORK(I+LSAVF-1) = RWORK(I+LWM-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 80 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1790:72:
      From worker 2:	
      From worker 2:	 1790 |  110    IWORK(J + LNRS - 1) = 0
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1793:72:
      From worker 2:	
      From worker 2:	 1793 |  115    RWORK(I+LYH-1) = Y(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 115 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1800:72:
      From worker 2:	
      From worker 2:	 1800 |  120    RWORK(I+LEWT-1) = ONE/RWORK(I+LEWT-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1833:72:
      From worker 2:	
      From worker 2:	 1833 |  130    TOL = MAX(TOL,RTOL(I))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 130 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1854:72:
      From worker 2:	
      From worker 2:	 1854 |  190    RWORK(I+LF0-1) = H0*RWORK(I+LF0-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 190 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1906:72:
      From worker 2:	
      From worker 2:	 1906 |  260    RWORK(I+LEWT-1) = ONE/RWORK(I+LEWT-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 260 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1977:72:
      From worker 2:	
      From worker 2:	 1977 |  410    Y(I) = RWORK(I+LYH-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 410 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2057:72:
      From worker 2:	
      From worker 2:	 2057 |  590    Y(I) = RWORK(I+LYH-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 590 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2395:72:
      From worker 2:	
      From worker 2:	 2395 |  110    WM(I+2) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2400:72:
      From worker 2:	
      From worker 2:	 2400 |  120    WM(I+2) = WM(I+2)*CON
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2415:72:
      From worker 2:	
      From worker 2:	 2415 |  220      WM(I+J1) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 220 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2425:72:
      From worker 2:	
      From worker 2:	 2425 |  250    J = J + (N + 1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 250 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2434:72:
      From worker 2:	
      From worker 2:	 2434 |  310    Y(I) = Y(I) + R*(H*SAVF(I) - YH(I,2))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 310 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2456:72:
      From worker 2:	
      From worker 2:	 2456 |  410    WM(I+2) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 410 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2461:72:
      From worker 2:	
      From worker 2:	 2461 |  420    WM(I+2) = WM(I+2)*CON
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 420 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2478:72:
      From worker 2:	
      From worker 2:	 2478 |  530      Y(I) = Y(I) + R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 530 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2489:72:
      From worker 2:	
      From worker 2:	 2489 |  540        WM(II+I) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 540 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2498:72:
      From worker 2:	
      From worker 2:	 2498 |  580    II = II + MEBAND
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 580 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2547:72:
      From worker 2:	
      From worker 2:	 2547 |  110    DFDP(I) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2553:72:
      From worker 2:	
      From worker 2:	 2553 |  210    DFDP(I) = 0.0D0
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2596:72:
      From worker 2:	
      From worker 2:	 2596 |  10     IC = IC*JJ
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2599:72:
      From worker 2:	
      From worker 2:	 2599 |  20     DKY(I) = C*YH(I,L)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2609:72:
      From worker 2:	
      From worker 2:	 2609 |  30       IC = IC*JJ
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2612:72:
      From worker 2:	
      From worker 2:	 2612 |  40       DKY(I) = C*YH(I,JP1) + S*DKY(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2617:72:
      From worker 2:	
      From worker 2:	 2617 |  60     DKY(I) = R*DKY(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 60 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2696:72:
      From worker 2:	
      From worker 2:	 2696 |  20     Y(I,2) = Y(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2719:72:
      From worker 2:	
      From worker 2:	 2719 |  40       Y(I,J) = YH(I,J,1) - EL0*YH(I,J,2) +
 HL0*Y(I,J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2731:72:
      From worker 2:	
      From worker 2:	 2731 |  50       ACOR(I,J) = (Y(I,J) - YH(I,J,1))*EL0
I
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 50 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2742:72:
      From worker 2:	
      From worker 2:	 2742 |  60       Y(I,J) = ACOR(I,J) - YH(I,J,LMAX)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 60 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2927:72:
      From worker 2:	
      From worker 2:	 2927 |  125    EL(I) = ELCO(I,NQ)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 125 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2948:72:
      From worker 2:	
      From worker 2:	 2948 |  155    EL(I) = ELCO(I,NQ)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 155 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2971:72:
      From worker 2:	
      From worker 2:	 2971 |         DO 180 I = 1,NYH
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: Shared DO termi
nation label 180 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2972:72:
      From worker 2:	
      From worker 2:	 2972 |  180      YH(I,J) = YH(I,J)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 180 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2993:72:
      From worker 2:	
      From worker 2:	 2993 |  210      YH1(I) = YH1(I) + YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3005:72:
      From worker 2:	
      From worker 2:	 3005 |  230    Y(I) = YH(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 230 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3022:72:
      From worker 2:	
      From worker 2:	 3022 |  260    ACOR(I) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 260 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3031:72:
      From worker 2:	
      From worker 2:	 3031 |  290    Y(I) = SAVF(I) - ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 290 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3035:72:
      From worker 2:	
      From worker 2:	 3035 |  300    ACOR(I) = SAVF(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 300 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3043:72:
      From worker 2:	
      From worker 2:	 3043 |  360    Y(I) = H*SAVF(I) - (YH(I,2) + ACOR(I))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 360 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3050:72:
      From worker 2:	
      From worker 2:	 3050 |  380    Y(I) = YH(I,1) + EL(1)*ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 380 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3084:72:
      From worker 2:	
      From worker 2:	 3084 |  440      YH1(I) = YH1(I) - YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 440 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3133:72:
      From worker 2:	
      From worker 2:	 3133 |         DO 470 I = 1,NYH
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: Shared DO termi
nation label 470 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3134:72:
      From worker 2:	
      From worker 2:	 3134 |  470      YH(I,J) = YH(I,J) + EL(J)*ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 470 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3140:72:
      From worker 2:	
      From worker 2:	 3140 |  490    YH(I,LMAX) = ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 490 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3157:72:
      From worker 2:	
      From worker 2:	 3157 |  510      YH1(I) = YH1(I) - YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 510 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3180:72:
      From worker 2:	
      From worker 2:	 3180 |  530    SAVF(I) = ACOR(I) - YH(I,LMAX)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 530 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3216:72:
      From worker 2:	
      From worker 2:	 3216 |  600    YH(I,NEWQ+1) = ACOR(I)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 600 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3246:72:
      From worker 2:	
      From worker 2:	 3246 |  645    Y(I) = YH(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 645 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3254:72:
      From worker 2:	
      From worker 2:	 3254 |  646    YH(I,2) = H*YH(I,2)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 646 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3256:72:
      From worker 2:	
      From worker 2:	 3256 |  650    YH(I,2) = H*SAVF(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 650 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3277:72:
      From worker 2:	
      From worker 2:	 3277 |  710    ACOR(I) = ACOR(I)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 710 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3340:72:
      From worker 2:	
      From worker 2:	 3340 |  110      PC(I) = PC(I-1) + FNQM1*PC(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3349:72:
      From worker 2:	
      From worker 2:	 3349 |  120      XPIN = XPIN + TSIGN*PC(I)/REAL(I+1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3354:72:
      From worker 2:	
      From worker 2:	 3354 |  130      ELCO(I+1,NQ) = RQ1FAC*PC(I)/REAL(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 130 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3377:72:
      From worker 2:	
      From worker 2:	 3377 |  210      PC(I) = PC(I-1) + FNQ*PC(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3381:72:
      From worker 2:	
      From worker 2:	 3381 |  220      ELCO(I,NQ) = PC(I)/PC(2)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 220 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3437:72:
      From worker 2:	
      From worker 2:	 3437 |  320    WM(I+2) = ONE/DI
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 320 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3439:72:
      From worker 2:	
      From worker 2:	 3439 |  340    X(I) = WM(I+2)*X(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 340 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3558:72:
      From worker 2:	
      From worker 2:	 3558 |  10     RSAV(I) = RODE1(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3561:72:
      From worker 2:	
      From worker 2:	 3561 |  20     RSAV(J) = RODE2(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3563:72:
      From worker 2:	
      From worker 2:	 3563 |  30     ISAV(I) = IODE1(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3566:72:
      From worker 2:	
      From worker 2:	 3566 |  40     ISAV(J) = IODE2(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3587:72:
      From worker 2:	
      From worker 2:	 3587 |  10     RODE1(I) = RSAV(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3590:72:
      From worker 2:	
      From worker 2:	 3590 |  20     RODE2(I) = RSAV(J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3592:72:
      From worker 2:	
      From worker 2:	 3592 |  30     IODE1(I) = ISAV(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3595:72:
      From worker 2:	
      From worker 2:	 3595 |  40     IODE2(I) = ISAV(J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
 OK MaxTime 30.091s (first 30.091s, compile 0.000s, decode 0.846s)
  MadNLP             BLEACHNG                      From worker 2:	 [rerun s
kipped: first run ended with MaxTime]EXTER_BLEACHNG.f:1652:72:
      From worker 2:	
      From worker 2:	 1652 |  26     IF (IOPT(I) .LT. 0 .OR. IOPT(I) .GT. 1
) GO TO 607
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 26 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1746:72:
      From worker 2:	
      From worker 2:	 1746 |  80     RWORK(I+LSAVF-1) = RWORK(I+LWM-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 80 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1790:72:
      From worker 2:	
      From worker 2:	 1790 |  110    IWORK(J + LNRS - 1) = 0
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1793:72:
      From worker 2:	
      From worker 2:	 1793 |  115    RWORK(I+LYH-1) = Y(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 115 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1800:72:
      From worker 2:	
      From worker 2:	 1800 |  120    RWORK(I+LEWT-1) = ONE/RWORK(I+LEWT-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1833:72:
      From worker 2:	
      From worker 2:	 1833 |  130    TOL = MAX(TOL,RTOL(I))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 130 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1854:72:
      From worker 2:	
      From worker 2:	 1854 |  190    RWORK(I+LF0-1) = H0*RWORK(I+LF0-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 190 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1906:72:
      From worker 2:	
      From worker 2:	 1906 |  260    RWORK(I+LEWT-1) = ONE/RWORK(I+LEWT-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 260 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1977:72:
      From worker 2:	
      From worker 2:	 1977 |  410    Y(I) = RWORK(I+LYH-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 410 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2057:72:
      From worker 2:	
      From worker 2:	 2057 |  590    Y(I) = RWORK(I+LYH-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 590 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2395:72:
      From worker 2:	
      From worker 2:	 2395 |  110    WM(I+2) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2400:72:
      From worker 2:	
      From worker 2:	 2400 |  120    WM(I+2) = WM(I+2)*CON
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2415:72:
      From worker 2:	
      From worker 2:	 2415 |  220      WM(I+J1) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 220 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2425:72:
      From worker 2:	
      From worker 2:	 2425 |  250    J = J + (N + 1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 250 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2434:72:
      From worker 2:	
      From worker 2:	 2434 |  310    Y(I) = Y(I) + R*(H*SAVF(I) - YH(I,2))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 310 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2456:72:
      From worker 2:	
      From worker 2:	 2456 |  410    WM(I+2) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 410 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2461:72:
      From worker 2:	
      From worker 2:	 2461 |  420    WM(I+2) = WM(I+2)*CON
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 420 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2478:72:
      From worker 2:	
      From worker 2:	 2478 |  530      Y(I) = Y(I) + R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 530 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2489:72:
      From worker 2:	
      From worker 2:	 2489 |  540        WM(II+I) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 540 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2498:72:
      From worker 2:	
      From worker 2:	 2498 |  580    II = II + MEBAND
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 580 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2547:72:
      From worker 2:	
      From worker 2:	 2547 |  110    DFDP(I) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2553:72:
      From worker 2:	
      From worker 2:	 2553 |  210    DFDP(I) = 0.0D0
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2596:72:
      From worker 2:	
      From worker 2:	 2596 |  10     IC = IC*JJ
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2599:72:
      From worker 2:	
      From worker 2:	 2599 |  20     DKY(I) = C*YH(I,L)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2609:72:
      From worker 2:	
      From worker 2:	 2609 |  30       IC = IC*JJ
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2612:72:
      From worker 2:	
      From worker 2:	 2612 |  40       DKY(I) = C*YH(I,JP1) + S*DKY(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2617:72:
      From worker 2:	
      From worker 2:	 2617 |  60     DKY(I) = R*DKY(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 60 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2696:72:
      From worker 2:	
      From worker 2:	 2696 |  20     Y(I,2) = Y(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2719:72:
      From worker 2:	
      From worker 2:	 2719 |  40       Y(I,J) = YH(I,J,1) - EL0*YH(I,J,2) +
 HL0*Y(I,J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2731:72:
      From worker 2:	
      From worker 2:	 2731 |  50       ACOR(I,J) = (Y(I,J) - YH(I,J,1))*EL0
I
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 50 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2742:72:
      From worker 2:	
      From worker 2:	 2742 |  60       Y(I,J) = ACOR(I,J) - YH(I,J,LMAX)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 60 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2927:72:
      From worker 2:	
      From worker 2:	 2927 |  125    EL(I) = ELCO(I,NQ)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 125 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2948:72:
      From worker 2:	
      From worker 2:	 2948 |  155    EL(I) = ELCO(I,NQ)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 155 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2971:72:
      From worker 2:	
      From worker 2:	 2971 |         DO 180 I = 1,NYH
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: Shared DO termi
nation label 180 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2972:72:
      From worker 2:	
      From worker 2:	 2972 |  180      YH(I,J) = YH(I,J)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 180 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2993:72:
      From worker 2:	
      From worker 2:	 2993 |  210      YH1(I) = YH1(I) + YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3005:72:
      From worker 2:	
      From worker 2:	 3005 |  230    Y(I) = YH(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 230 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3022:72:
      From worker 2:	
      From worker 2:	 3022 |  260    ACOR(I) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 260 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3031:72:
      From worker 2:	
      From worker 2:	 3031 |  290    Y(I) = SAVF(I) - ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 290 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3035:72:
      From worker 2:	
      From worker 2:	 3035 |  300    ACOR(I) = SAVF(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 300 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3043:72:
      From worker 2:	
      From worker 2:	 3043 |  360    Y(I) = H*SAVF(I) - (YH(I,2) + ACOR(I))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 360 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3050:72:
      From worker 2:	
      From worker 2:	 3050 |  380    Y(I) = YH(I,1) + EL(1)*ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 380 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3084:72:
      From worker 2:	
      From worker 2:	 3084 |  440      YH1(I) = YH1(I) - YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 440 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3133:72:
      From worker 2:	
      From worker 2:	 3133 |         DO 470 I = 1,NYH
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: Shared DO termi
nation label 470 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3134:72:
      From worker 2:	
      From worker 2:	 3134 |  470      YH(I,J) = YH(I,J) + EL(J)*ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 470 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3140:72:
      From worker 2:	
      From worker 2:	 3140 |  490    YH(I,LMAX) = ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 490 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3157:72:
      From worker 2:	
      From worker 2:	 3157 |  510      YH1(I) = YH1(I) - YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 510 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3180:72:
      From worker 2:	
      From worker 2:	 3180 |  530    SAVF(I) = ACOR(I) - YH(I,LMAX)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 530 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3216:72:
      From worker 2:	
      From worker 2:	 3216 |  600    YH(I,NEWQ+1) = ACOR(I)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 600 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3246:72:
      From worker 2:	
      From worker 2:	 3246 |  645    Y(I) = YH(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 645 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3254:72:
      From worker 2:	
      From worker 2:	 3254 |  646    YH(I,2) = H*YH(I,2)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 646 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3256:72:
      From worker 2:	
      From worker 2:	 3256 |  650    YH(I,2) = H*SAVF(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 650 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3277:72:
      From worker 2:	
      From worker 2:	 3277 |  710    ACOR(I) = ACOR(I)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 710 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3340:72:
      From worker 2:	
      From worker 2:	 3340 |  110      PC(I) = PC(I-1) + FNQM1*PC(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3349:72:
      From worker 2:	
      From worker 2:	 3349 |  120      XPIN = XPIN + TSIGN*PC(I)/REAL(I+1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3354:72:
      From worker 2:	
      From worker 2:	 3354 |  130      ELCO(I+1,NQ) = RQ1FAC*PC(I)/REAL(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 130 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3377:72:
      From worker 2:	
      From worker 2:	 3377 |  210      PC(I) = PC(I-1) + FNQ*PC(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3381:72:
      From worker 2:	
      From worker 2:	 3381 |  220      ELCO(I,NQ) = PC(I)/PC(2)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 220 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3437:72:
      From worker 2:	
      From worker 2:	 3437 |  320    WM(I+2) = ONE/DI
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 320 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3439:72:
      From worker 2:	
      From worker 2:	 3439 |  340    X(I) = WM(I+2)*X(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 340 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3558:72:
      From worker 2:	
      From worker 2:	 3558 |  10     RSAV(I) = RODE1(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3561:72:
      From worker 2:	
      From worker 2:	 3561 |  20     RSAV(J) = RODE2(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3563:72:
      From worker 2:	
      From worker 2:	 3563 |  30     ISAV(I) = IODE1(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3566:72:
      From worker 2:	
      From worker 2:	 3566 |  40     ISAV(J) = IODE2(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3587:72:
      From worker 2:	
      From worker 2:	 3587 |  10     RODE1(I) = RSAV(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3590:72:
      From worker 2:	
      From worker 2:	 3590 |  20     RODE2(I) = RSAV(J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3592:72:
      From worker 2:	
      From worker 2:	 3592 |  30     IODE1(I) = ISAV(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3595:72:
      From worker 2:	
      From worker 2:	 3595 |  40     IODE2(I) = ISAV(J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
 OK Infeasible 14.166s (first 14.169s, compile 0.000s, decode 0.835s)
  NLopt LD_LBFGS     BLEACHNG                      From worker 2:	EXTER_BLE
ACHNG.f:1652:72:
      From worker 2:	
      From worker 2:	 1652 |  26     IF (IOPT(I) .LT. 0 .OR. IOPT(I) .GT. 1
) GO TO 607
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 26 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1746:72:
      From worker 2:	
      From worker 2:	 1746 |  80     RWORK(I+LSAVF-1) = RWORK(I+LWM-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 80 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1790:72:
      From worker 2:	
      From worker 2:	 1790 |  110    IWORK(J + LNRS - 1) = 0
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1793:72:
      From worker 2:	
      From worker 2:	 1793 |  115    RWORK(I+LYH-1) = Y(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 115 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1800:72:
      From worker 2:	
      From worker 2:	 1800 |  120    RWORK(I+LEWT-1) = ONE/RWORK(I+LEWT-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1833:72:
      From worker 2:	
      From worker 2:	 1833 |  130    TOL = MAX(TOL,RTOL(I))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 130 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1854:72:
      From worker 2:	
      From worker 2:	 1854 |  190    RWORK(I+LF0-1) = H0*RWORK(I+LF0-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 190 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1906:72:
      From worker 2:	
      From worker 2:	 1906 |  260    RWORK(I+LEWT-1) = ONE/RWORK(I+LEWT-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 260 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1977:72:
      From worker 2:	
      From worker 2:	 1977 |  410    Y(I) = RWORK(I+LYH-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 410 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2057:72:
      From worker 2:	
      From worker 2:	 2057 |  590    Y(I) = RWORK(I+LYH-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 590 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2395:72:
      From worker 2:	
      From worker 2:	 2395 |  110    WM(I+2) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2400:72:
      From worker 2:	
      From worker 2:	 2400 |  120    WM(I+2) = WM(I+2)*CON
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2415:72:
      From worker 2:	
      From worker 2:	 2415 |  220      WM(I+J1) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 220 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2425:72:
      From worker 2:	
      From worker 2:	 2425 |  250    J = J + (N + 1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 250 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2434:72:
      From worker 2:	
      From worker 2:	 2434 |  310    Y(I) = Y(I) + R*(H*SAVF(I) - YH(I,2))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 310 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2456:72:
      From worker 2:	
      From worker 2:	 2456 |  410    WM(I+2) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 410 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2461:72:
      From worker 2:	
      From worker 2:	 2461 |  420    WM(I+2) = WM(I+2)*CON
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 420 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2478:72:
      From worker 2:	
      From worker 2:	 2478 |  530      Y(I) = Y(I) + R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 530 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2489:72:
      From worker 2:	
      From worker 2:	 2489 |  540        WM(II+I) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 540 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2498:72:
      From worker 2:	
      From worker 2:	 2498 |  580    II = II + MEBAND
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 580 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2547:72:
      From worker 2:	
      From worker 2:	 2547 |  110    DFDP(I) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2553:72:
      From worker 2:	
      From worker 2:	 2553 |  210    DFDP(I) = 0.0D0
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2596:72:
      From worker 2:	
      From worker 2:	 2596 |  10     IC = IC*JJ
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2599:72:
      From worker 2:	
      From worker 2:	 2599 |  20     DKY(I) = C*YH(I,L)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2609:72:
      From worker 2:	
      From worker 2:	 2609 |  30       IC = IC*JJ
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2612:72:
      From worker 2:	
      From worker 2:	 2612 |  40       DKY(I) = C*YH(I,JP1) + S*DKY(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2617:72:
      From worker 2:	
      From worker 2:	 2617 |  60     DKY(I) = R*DKY(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 60 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2696:72:
      From worker 2:	
      From worker 2:	 2696 |  20     Y(I,2) = Y(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2719:72:
      From worker 2:	
      From worker 2:	 2719 |  40       Y(I,J) = YH(I,J,1) - EL0*YH(I,J,2) +
 HL0*Y(I,J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2731:72:
      From worker 2:	
      From worker 2:	 2731 |  50       ACOR(I,J) = (Y(I,J) - YH(I,J,1))*EL0
I
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 50 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2742:72:
      From worker 2:	
      From worker 2:	 2742 |  60       Y(I,J) = ACOR(I,J) - YH(I,J,LMAX)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 60 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2927:72:
      From worker 2:	
      From worker 2:	 2927 |  125    EL(I) = ELCO(I,NQ)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 125 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2948:72:
      From worker 2:	
      From worker 2:	 2948 |  155    EL(I) = ELCO(I,NQ)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 155 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2971:72:
      From worker 2:	
      From worker 2:	 2971 |         DO 180 I = 1,NYH
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: Shared DO termi
nation label 180 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2972:72:
      From worker 2:	
      From worker 2:	 2972 |  180      YH(I,J) = YH(I,J)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 180 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2993:72:
      From worker 2:	
      From worker 2:	 2993 |  210      YH1(I) = YH1(I) + YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3005:72:
      From worker 2:	
      From worker 2:	 3005 |  230    Y(I) = YH(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 230 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3022:72:
      From worker 2:	
      From worker 2:	 3022 |  260    ACOR(I) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 260 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3031:72:
      From worker 2:	
      From worker 2:	 3031 |  290    Y(I) = SAVF(I) - ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 290 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3035:72:
      From worker 2:	
      From worker 2:	 3035 |  300    ACOR(I) = SAVF(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 300 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3043:72:
      From worker 2:	
      From worker 2:	 3043 |  360    Y(I) = H*SAVF(I) - (YH(I,2) + ACOR(I))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 360 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3050:72:
      From worker 2:	
      From worker 2:	 3050 |  380    Y(I) = YH(I,1) + EL(1)*ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 380 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3084:72:
      From worker 2:	
      From worker 2:	 3084 |  440      YH1(I) = YH1(I) - YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 440 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3133:72:
      From worker 2:	
      From worker 2:	 3133 |         DO 470 I = 1,NYH
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: Shared DO termi
nation label 470 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3134:72:
      From worker 2:	
      From worker 2:	 3134 |  470      YH(I,J) = YH(I,J) + EL(J)*ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 470 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3140:72:
      From worker 2:	
      From worker 2:	 3140 |  490    YH(I,LMAX) = ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 490 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3157:72:
      From worker 2:	
      From worker 2:	 3157 |  510      YH1(I) = YH1(I) - YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 510 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3180:72:
      From worker 2:	
      From worker 2:	 3180 |  530    SAVF(I) = ACOR(I) - YH(I,LMAX)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 530 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3216:72:
      From worker 2:	
      From worker 2:	 3216 |  600    YH(I,NEWQ+1) = ACOR(I)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 600 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3246:72:
      From worker 2:	
      From worker 2:	 3246 |  645    Y(I) = YH(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 645 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3254:72:
      From worker 2:	
      From worker 2:	 3254 |  646    YH(I,2) = H*YH(I,2)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 646 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3256:72:
      From worker 2:	
      From worker 2:	 3256 |  650    YH(I,2) = H*SAVF(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 650 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3277:72:
      From worker 2:	
      From worker 2:	 3277 |  710    ACOR(I) = ACOR(I)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 710 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3340:72:
      From worker 2:	
      From worker 2:	 3340 |  110      PC(I) = PC(I-1) + FNQM1*PC(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3349:72:
      From worker 2:	
      From worker 2:	 3349 |  120      XPIN = XPIN + TSIGN*PC(I)/REAL(I+1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3354:72:
      From worker 2:	
      From worker 2:	 3354 |  130      ELCO(I+1,NQ) = RQ1FAC*PC(I)/REAL(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 130 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3377:72:
      From worker 2:	
      From worker 2:	 3377 |  210      PC(I) = PC(I-1) + FNQ*PC(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3381:72:
      From worker 2:	
      From worker 2:	 3381 |  220      ELCO(I,NQ) = PC(I)/PC(2)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 220 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3437:72:
      From worker 2:	
      From worker 2:	 3437 |  320    WM(I+2) = ONE/DI
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 320 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3439:72:
      From worker 2:	
      From worker 2:	 3439 |  340    X(I) = WM(I+2)*X(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 340 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3558:72:
      From worker 2:	
      From worker 2:	 3558 |  10     RSAV(I) = RODE1(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3561:72:
      From worker 2:	
      From worker 2:	 3561 |  20     RSAV(J) = RODE2(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3563:72:
      From worker 2:	
      From worker 2:	 3563 |  30     ISAV(I) = IODE1(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3566:72:
      From worker 2:	
      From worker 2:	 3566 |  40     ISAV(J) = IODE2(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3587:72:
      From worker 2:	
      From worker 2:	 3587 |  10     RODE1(I) = RSAV(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3590:72:
      From worker 2:	
      From worker 2:	 3590 |  20     RODE2(I) = RSAV(J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3592:72:
      From worker 2:	
      From worker 2:	 3592 |  30     IODE1(I) = ISAV(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3595:72:
      From worker 2:	
      From worker 2:	 3595 |  40     IODE2(I) = ISAV(J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 9.443s (first 9.437s, compile 0.000s, decode 0.842s)
  BFGS               BLEACHNG                      From worker 2:	EXTER_BLE
ACHNG.f:1652:72:
      From worker 2:	
      From worker 2:	 1652 |  26     IF (IOPT(I) .LT. 0 .OR. IOPT(I) .GT. 1
) GO TO 607
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 26 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1746:72:
      From worker 2:	
      From worker 2:	 1746 |  80     RWORK(I+LSAVF-1) = RWORK(I+LWM-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 80 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1790:72:
      From worker 2:	
      From worker 2:	 1790 |  110    IWORK(J + LNRS - 1) = 0
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1793:72:
      From worker 2:	
      From worker 2:	 1793 |  115    RWORK(I+LYH-1) = Y(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 115 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1800:72:
      From worker 2:	
      From worker 2:	 1800 |  120    RWORK(I+LEWT-1) = ONE/RWORK(I+LEWT-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1833:72:
      From worker 2:	
      From worker 2:	 1833 |  130    TOL = MAX(TOL,RTOL(I))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 130 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1854:72:
      From worker 2:	
      From worker 2:	 1854 |  190    RWORK(I+LF0-1) = H0*RWORK(I+LF0-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 190 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1906:72:
      From worker 2:	
      From worker 2:	 1906 |  260    RWORK(I+LEWT-1) = ONE/RWORK(I+LEWT-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 260 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1977:72:
      From worker 2:	
      From worker 2:	 1977 |  410    Y(I) = RWORK(I+LYH-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 410 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2057:72:
      From worker 2:	
      From worker 2:	 2057 |  590    Y(I) = RWORK(I+LYH-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 590 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2395:72:
      From worker 2:	
      From worker 2:	 2395 |  110    WM(I+2) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2400:72:
      From worker 2:	
      From worker 2:	 2400 |  120    WM(I+2) = WM(I+2)*CON
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2415:72:
      From worker 2:	
      From worker 2:	 2415 |  220      WM(I+J1) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 220 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2425:72:
      From worker 2:	
      From worker 2:	 2425 |  250    J = J + (N + 1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 250 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2434:72:
      From worker 2:	
      From worker 2:	 2434 |  310    Y(I) = Y(I) + R*(H*SAVF(I) - YH(I,2))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 310 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2456:72:
      From worker 2:	
      From worker 2:	 2456 |  410    WM(I+2) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 410 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2461:72:
      From worker 2:	
      From worker 2:	 2461 |  420    WM(I+2) = WM(I+2)*CON
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 420 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2478:72:
      From worker 2:	
      From worker 2:	 2478 |  530      Y(I) = Y(I) + R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 530 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2489:72:
      From worker 2:	
      From worker 2:	 2489 |  540        WM(II+I) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 540 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2498:72:
      From worker 2:	
      From worker 2:	 2498 |  580    II = II + MEBAND
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 580 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2547:72:
      From worker 2:	
      From worker 2:	 2547 |  110    DFDP(I) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2553:72:
      From worker 2:	
      From worker 2:	 2553 |  210    DFDP(I) = 0.0D0
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2596:72:
      From worker 2:	
      From worker 2:	 2596 |  10     IC = IC*JJ
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2599:72:
      From worker 2:	
      From worker 2:	 2599 |  20     DKY(I) = C*YH(I,L)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2609:72:
      From worker 2:	
      From worker 2:	 2609 |  30       IC = IC*JJ
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2612:72:
      From worker 2:	
      From worker 2:	 2612 |  40       DKY(I) = C*YH(I,JP1) + S*DKY(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2617:72:
      From worker 2:	
      From worker 2:	 2617 |  60     DKY(I) = R*DKY(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 60 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2696:72:
      From worker 2:	
      From worker 2:	 2696 |  20     Y(I,2) = Y(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2719:72:
      From worker 2:	
      From worker 2:	 2719 |  40       Y(I,J) = YH(I,J,1) - EL0*YH(I,J,2) +
 HL0*Y(I,J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2731:72:
      From worker 2:	
      From worker 2:	 2731 |  50       ACOR(I,J) = (Y(I,J) - YH(I,J,1))*EL0
I
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 50 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2742:72:
      From worker 2:	
      From worker 2:	 2742 |  60       Y(I,J) = ACOR(I,J) - YH(I,J,LMAX)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 60 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2927:72:
      From worker 2:	
      From worker 2:	 2927 |  125    EL(I) = ELCO(I,NQ)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 125 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2948:72:
      From worker 2:	
      From worker 2:	 2948 |  155    EL(I) = ELCO(I,NQ)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 155 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2971:72:
      From worker 2:	
      From worker 2:	 2971 |         DO 180 I = 1,NYH
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: Shared DO termi
nation label 180 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2972:72:
      From worker 2:	
      From worker 2:	 2972 |  180      YH(I,J) = YH(I,J)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 180 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2993:72:
      From worker 2:	
      From worker 2:	 2993 |  210      YH1(I) = YH1(I) + YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3005:72:
      From worker 2:	
      From worker 2:	 3005 |  230    Y(I) = YH(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 230 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3022:72:
      From worker 2:	
      From worker 2:	 3022 |  260    ACOR(I) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 260 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3031:72:
      From worker 2:	
      From worker 2:	 3031 |  290    Y(I) = SAVF(I) - ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 290 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3035:72:
      From worker 2:	
      From worker 2:	 3035 |  300    ACOR(I) = SAVF(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 300 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3043:72:
      From worker 2:	
      From worker 2:	 3043 |  360    Y(I) = H*SAVF(I) - (YH(I,2) + ACOR(I))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 360 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3050:72:
      From worker 2:	
      From worker 2:	 3050 |  380    Y(I) = YH(I,1) + EL(1)*ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 380 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3084:72:
      From worker 2:	
      From worker 2:	 3084 |  440      YH1(I) = YH1(I) - YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 440 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3133:72:
      From worker 2:	
      From worker 2:	 3133 |         DO 470 I = 1,NYH
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: Shared DO termi
nation label 470 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3134:72:
      From worker 2:	
      From worker 2:	 3134 |  470      YH(I,J) = YH(I,J) + EL(J)*ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 470 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3140:72:
      From worker 2:	
      From worker 2:	 3140 |  490    YH(I,LMAX) = ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 490 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3157:72:
      From worker 2:	
      From worker 2:	 3157 |  510      YH1(I) = YH1(I) - YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 510 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3180:72:
      From worker 2:	
      From worker 2:	 3180 |  530    SAVF(I) = ACOR(I) - YH(I,LMAX)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 530 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3216:72:
      From worker 2:	
      From worker 2:	 3216 |  600    YH(I,NEWQ+1) = ACOR(I)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 600 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3246:72:
      From worker 2:	
      From worker 2:	 3246 |  645    Y(I) = YH(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 645 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3254:72:
      From worker 2:	
      From worker 2:	 3254 |  646    YH(I,2) = H*YH(I,2)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 646 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3256:72:
      From worker 2:	
      From worker 2:	 3256 |  650    YH(I,2) = H*SAVF(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 650 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3277:72:
      From worker 2:	
      From worker 2:	 3277 |  710    ACOR(I) = ACOR(I)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 710 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3340:72:
      From worker 2:	
      From worker 2:	 3340 |  110      PC(I) = PC(I-1) + FNQM1*PC(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3349:72:
      From worker 2:	
      From worker 2:	 3349 |  120      XPIN = XPIN + TSIGN*PC(I)/REAL(I+1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3354:72:
      From worker 2:	
      From worker 2:	 3354 |  130      ELCO(I+1,NQ) = RQ1FAC*PC(I)/REAL(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 130 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3377:72:
      From worker 2:	
      From worker 2:	 3377 |  210      PC(I) = PC(I-1) + FNQ*PC(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3381:72:
      From worker 2:	
      From worker 2:	 3381 |  220      ELCO(I,NQ) = PC(I)/PC(2)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 220 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3437:72:
      From worker 2:	
      From worker 2:	 3437 |  320    WM(I+2) = ONE/DI
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 320 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3439:72:
      From worker 2:	
      From worker 2:	 3439 |  340    X(I) = WM(I+2)*X(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 340 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3558:72:
      From worker 2:	
      From worker 2:	 3558 |  10     RSAV(I) = RODE1(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3561:72:
      From worker 2:	
      From worker 2:	 3561 |  20     RSAV(J) = RODE2(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3563:72:
      From worker 2:	
      From worker 2:	 3563 |  30     ISAV(I) = IODE1(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3566:72:
      From worker 2:	
      From worker 2:	 3566 |  40     ISAV(J) = IODE2(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3587:72:
      From worker 2:	
      From worker 2:	 3587 |  10     RODE1(I) = RSAV(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3590:72:
      From worker 2:	
      From worker 2:	 3590 |  20     RODE2(I) = RSAV(J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3592:72:
      From worker 2:	
      From worker 2:	 3592 |  30     IODE1(I) = ISAV(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3595:72:
      From worker 2:	
      From worker 2:	 3595 |  40     IODE2(I) = ISAV(J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
 OK Success 0.275s (first 0.275s, compile 0.000s, decode 0.837s)
  LBFGS              BLEACHNG                      From worker 2:	EXTER_BLE
ACHNG.f:1652:72:
      From worker 2:	
      From worker 2:	 1652 |  26     IF (IOPT(I) .LT. 0 .OR. IOPT(I) .GT. 1
) GO TO 607
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 26 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1746:72:
      From worker 2:	
      From worker 2:	 1746 |  80     RWORK(I+LSAVF-1) = RWORK(I+LWM-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 80 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1790:72:
      From worker 2:	
      From worker 2:	 1790 |  110    IWORK(J + LNRS - 1) = 0
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1793:72:
      From worker 2:	
      From worker 2:	 1793 |  115    RWORK(I+LYH-1) = Y(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 115 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1800:72:
      From worker 2:	
      From worker 2:	 1800 |  120    RWORK(I+LEWT-1) = ONE/RWORK(I+LEWT-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1833:72:
      From worker 2:	
      From worker 2:	 1833 |  130    TOL = MAX(TOL,RTOL(I))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 130 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1854:72:
      From worker 2:	
      From worker 2:	 1854 |  190    RWORK(I+LF0-1) = H0*RWORK(I+LF0-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 190 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1906:72:
      From worker 2:	
      From worker 2:	 1906 |  260    RWORK(I+LEWT-1) = ONE/RWORK(I+LEWT-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 260 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1977:72:
      From worker 2:	
      From worker 2:	 1977 |  410    Y(I) = RWORK(I+LYH-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 410 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2057:72:
      From worker 2:	
      From worker 2:	 2057 |  590    Y(I) = RWORK(I+LYH-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 590 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2395:72:
      From worker 2:	
      From worker 2:	 2395 |  110    WM(I+2) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2400:72:
      From worker 2:	
      From worker 2:	 2400 |  120    WM(I+2) = WM(I+2)*CON
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2415:72:
      From worker 2:	
      From worker 2:	 2415 |  220      WM(I+J1) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 220 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2425:72:
      From worker 2:	
      From worker 2:	 2425 |  250    J = J + (N + 1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 250 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2434:72:
      From worker 2:	
      From worker 2:	 2434 |  310    Y(I) = Y(I) + R*(H*SAVF(I) - YH(I,2))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 310 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2456:72:
      From worker 2:	
      From worker 2:	 2456 |  410    WM(I+2) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 410 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2461:72:
      From worker 2:	
      From worker 2:	 2461 |  420    WM(I+2) = WM(I+2)*CON
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 420 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2478:72:
      From worker 2:	
      From worker 2:	 2478 |  530      Y(I) = Y(I) + R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 530 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2489:72:
      From worker 2:	
      From worker 2:	 2489 |  540        WM(II+I) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 540 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2498:72:
      From worker 2:	
      From worker 2:	 2498 |  580    II = II + MEBAND
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 580 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2547:72:
      From worker 2:	
      From worker 2:	 2547 |  110    DFDP(I) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2553:72:
      From worker 2:	
      From worker 2:	 2553 |  210    DFDP(I) = 0.0D0
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2596:72:
      From worker 2:	
      From worker 2:	 2596 |  10     IC = IC*JJ
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2599:72:
      From worker 2:	
      From worker 2:	 2599 |  20     DKY(I) = C*YH(I,L)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2609:72:
      From worker 2:	
      From worker 2:	 2609 |  30       IC = IC*JJ
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2612:72:
      From worker 2:	
      From worker 2:	 2612 |  40       DKY(I) = C*YH(I,JP1) + S*DKY(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2617:72:
      From worker 2:	
      From worker 2:	 2617 |  60     DKY(I) = R*DKY(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 60 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2696:72:
      From worker 2:	
      From worker 2:	 2696 |  20     Y(I,2) = Y(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2719:72:
      From worker 2:	
      From worker 2:	 2719 |  40       Y(I,J) = YH(I,J,1) - EL0*YH(I,J,2) +
 HL0*Y(I,J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2731:72:
      From worker 2:	
      From worker 2:	 2731 |  50       ACOR(I,J) = (Y(I,J) - YH(I,J,1))*EL0
I
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 50 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2742:72:
      From worker 2:	
      From worker 2:	 2742 |  60       Y(I,J) = ACOR(I,J) - YH(I,J,LMAX)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 60 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2927:72:
      From worker 2:	
      From worker 2:	 2927 |  125    EL(I) = ELCO(I,NQ)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 125 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2948:72:
      From worker 2:	
      From worker 2:	 2948 |  155    EL(I) = ELCO(I,NQ)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 155 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2971:72:
      From worker 2:	
      From worker 2:	 2971 |         DO 180 I = 1,NYH
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: Shared DO termi
nation label 180 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2972:72:
      From worker 2:	
      From worker 2:	 2972 |  180      YH(I,J) = YH(I,J)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 180 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2993:72:
      From worker 2:	
      From worker 2:	 2993 |  210      YH1(I) = YH1(I) + YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3005:72:
      From worker 2:	
      From worker 2:	 3005 |  230    Y(I) = YH(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 230 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3022:72:
      From worker 2:	
      From worker 2:	 3022 |  260    ACOR(I) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 260 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3031:72:
      From worker 2:	
      From worker 2:	 3031 |  290    Y(I) = SAVF(I) - ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 290 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3035:72:
      From worker 2:	
      From worker 2:	 3035 |  300    ACOR(I) = SAVF(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 300 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3043:72:
      From worker 2:	
      From worker 2:	 3043 |  360    Y(I) = H*SAVF(I) - (YH(I,2) + ACOR(I))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 360 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3050:72:
      From worker 2:	
      From worker 2:	 3050 |  380    Y(I) = YH(I,1) + EL(1)*ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 380 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3084:72:
      From worker 2:	
      From worker 2:	 3084 |  440      YH1(I) = YH1(I) - YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 440 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3133:72:
      From worker 2:	
      From worker 2:	 3133 |         DO 470 I = 1,NYH
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: Shared DO termi
nation label 470 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3134:72:
      From worker 2:	
      From worker 2:	 3134 |  470      YH(I,J) = YH(I,J) + EL(J)*ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 470 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3140:72:
      From worker 2:	
      From worker 2:	 3140 |  490    YH(I,LMAX) = ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 490 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3157:72:
      From worker 2:	
      From worker 2:	 3157 |  510      YH1(I) = YH1(I) - YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 510 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3180:72:
      From worker 2:	
      From worker 2:	 3180 |  530    SAVF(I) = ACOR(I) - YH(I,LMAX)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 530 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3216:72:
      From worker 2:	
      From worker 2:	 3216 |  600    YH(I,NEWQ+1) = ACOR(I)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 600 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3246:72:
      From worker 2:	
      From worker 2:	 3246 |  645    Y(I) = YH(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 645 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3254:72:
      From worker 2:	
      From worker 2:	 3254 |  646    YH(I,2) = H*YH(I,2)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 646 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3256:72:
      From worker 2:	
      From worker 2:	 3256 |  650    YH(I,2) = H*SAVF(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 650 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3277:72:
      From worker 2:	
      From worker 2:	 3277 |  710    ACOR(I) = ACOR(I)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 710 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3340:72:
      From worker 2:	
      From worker 2:	 3340 |  110      PC(I) = PC(I-1) + FNQM1*PC(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3349:72:
      From worker 2:	
      From worker 2:	 3349 |  120      XPIN = XPIN + TSIGN*PC(I)/REAL(I+1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3354:72:
      From worker 2:	
      From worker 2:	 3354 |  130      ELCO(I+1,NQ) = RQ1FAC*PC(I)/REAL(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 130 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3377:72:
      From worker 2:	
      From worker 2:	 3377 |  210      PC(I) = PC(I-1) + FNQ*PC(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3381:72:
      From worker 2:	
      From worker 2:	 3381 |  220      ELCO(I,NQ) = PC(I)/PC(2)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 220 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3437:72:
      From worker 2:	
      From worker 2:	 3437 |  320    WM(I+2) = ONE/DI
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 320 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3439:72:
      From worker 2:	
      From worker 2:	 3439 |  340    X(I) = WM(I+2)*X(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 340 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3558:72:
      From worker 2:	
      From worker 2:	 3558 |  10     RSAV(I) = RODE1(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3561:72:
      From worker 2:	
      From worker 2:	 3561 |  20     RSAV(J) = RODE2(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3563:72:
      From worker 2:	
      From worker 2:	 3563 |  30     ISAV(I) = IODE1(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3566:72:
      From worker 2:	
      From worker 2:	 3566 |  40     ISAV(J) = IODE2(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3587:72:
      From worker 2:	
      From worker 2:	 3587 |  10     RODE1(I) = RSAV(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3590:72:
      From worker 2:	
      From worker 2:	 3590 |  20     RODE2(I) = RSAV(J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3592:72:
      From worker 2:	
      From worker 2:	 3592 |  30     IODE1(I) = ISAV(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3595:72:
      From worker 2:	
      From worker 2:	 3595 |  40     IODE2(I) = ISAV(J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
 OK Success 0.293s (first 0.293s, compile 0.000s, decode 0.835s)
  NelderMead         BLEACHNG                      From worker 2:	EXTER_BLE
ACHNG.f:1652:72:
      From worker 2:	
      From worker 2:	 1652 |  26     IF (IOPT(I) .LT. 0 .OR. IOPT(I) .GT. 1
) GO TO 607
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 26 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1746:72:
      From worker 2:	
      From worker 2:	 1746 |  80     RWORK(I+LSAVF-1) = RWORK(I+LWM-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 80 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1790:72:
      From worker 2:	
      From worker 2:	 1790 |  110    IWORK(J + LNRS - 1) = 0
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1793:72:
      From worker 2:	
      From worker 2:	 1793 |  115    RWORK(I+LYH-1) = Y(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 115 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1800:72:
      From worker 2:	
      From worker 2:	 1800 |  120    RWORK(I+LEWT-1) = ONE/RWORK(I+LEWT-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1833:72:
      From worker 2:	
      From worker 2:	 1833 |  130    TOL = MAX(TOL,RTOL(I))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 130 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1854:72:
      From worker 2:	
      From worker 2:	 1854 |  190    RWORK(I+LF0-1) = H0*RWORK(I+LF0-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 190 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1906:72:
      From worker 2:	
      From worker 2:	 1906 |  260    RWORK(I+LEWT-1) = ONE/RWORK(I+LEWT-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 260 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1977:72:
      From worker 2:	
      From worker 2:	 1977 |  410    Y(I) = RWORK(I+LYH-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 410 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2057:72:
      From worker 2:	
      From worker 2:	 2057 |  590    Y(I) = RWORK(I+LYH-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 590 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2395:72:
      From worker 2:	
      From worker 2:	 2395 |  110    WM(I+2) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2400:72:
      From worker 2:	
      From worker 2:	 2400 |  120    WM(I+2) = WM(I+2)*CON
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2415:72:
      From worker 2:	
      From worker 2:	 2415 |  220      WM(I+J1) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 220 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2425:72:
      From worker 2:	
      From worker 2:	 2425 |  250    J = J + (N + 1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 250 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2434:72:
      From worker 2:	
      From worker 2:	 2434 |  310    Y(I) = Y(I) + R*(H*SAVF(I) - YH(I,2))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 310 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2456:72:
      From worker 2:	
      From worker 2:	 2456 |  410    WM(I+2) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 410 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2461:72:
      From worker 2:	
      From worker 2:	 2461 |  420    WM(I+2) = WM(I+2)*CON
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 420 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2478:72:
      From worker 2:	
      From worker 2:	 2478 |  530      Y(I) = Y(I) + R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 530 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2489:72:
      From worker 2:	
      From worker 2:	 2489 |  540        WM(II+I) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 540 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2498:72:
      From worker 2:	
      From worker 2:	 2498 |  580    II = II + MEBAND
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 580 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2547:72:
      From worker 2:	
      From worker 2:	 2547 |  110    DFDP(I) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2553:72:
      From worker 2:	
      From worker 2:	 2553 |  210    DFDP(I) = 0.0D0
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2596:72:
      From worker 2:	
      From worker 2:	 2596 |  10     IC = IC*JJ
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2599:72:
      From worker 2:	
      From worker 2:	 2599 |  20     DKY(I) = C*YH(I,L)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2609:72:
      From worker 2:	
      From worker 2:	 2609 |  30       IC = IC*JJ
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2612:72:
      From worker 2:	
      From worker 2:	 2612 |  40       DKY(I) = C*YH(I,JP1) + S*DKY(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2617:72:
      From worker 2:	
      From worker 2:	 2617 |  60     DKY(I) = R*DKY(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 60 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2696:72:
      From worker 2:	
      From worker 2:	 2696 |  20     Y(I,2) = Y(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2719:72:
      From worker 2:	
      From worker 2:	 2719 |  40       Y(I,J) = YH(I,J,1) - EL0*YH(I,J,2) +
 HL0*Y(I,J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2731:72:
      From worker 2:	
      From worker 2:	 2731 |  50       ACOR(I,J) = (Y(I,J) - YH(I,J,1))*EL0
I
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 50 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2742:72:
      From worker 2:	
      From worker 2:	 2742 |  60       Y(I,J) = ACOR(I,J) - YH(I,J,LMAX)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 60 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2927:72:
      From worker 2:	
      From worker 2:	 2927 |  125    EL(I) = ELCO(I,NQ)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 125 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2948:72:
      From worker 2:	
      From worker 2:	 2948 |  155    EL(I) = ELCO(I,NQ)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 155 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2971:72:
      From worker 2:	
      From worker 2:	 2971 |         DO 180 I = 1,NYH
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: Shared DO termi
nation label 180 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2972:72:
      From worker 2:	
      From worker 2:	 2972 |  180      YH(I,J) = YH(I,J)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 180 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2993:72:
      From worker 2:	
      From worker 2:	 2993 |  210      YH1(I) = YH1(I) + YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3005:72:
      From worker 2:	
      From worker 2:	 3005 |  230    Y(I) = YH(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 230 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3022:72:
      From worker 2:	
      From worker 2:	 3022 |  260    ACOR(I) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 260 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3031:72:
      From worker 2:	
      From worker 2:	 3031 |  290    Y(I) = SAVF(I) - ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 290 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3035:72:
      From worker 2:	
      From worker 2:	 3035 |  300    ACOR(I) = SAVF(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 300 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3043:72:
      From worker 2:	
      From worker 2:	 3043 |  360    Y(I) = H*SAVF(I) - (YH(I,2) + ACOR(I))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 360 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3050:72:
      From worker 2:	
      From worker 2:	 3050 |  380    Y(I) = YH(I,1) + EL(1)*ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 380 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3084:72:
      From worker 2:	
      From worker 2:	 3084 |  440      YH1(I) = YH1(I) - YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 440 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3133:72:
      From worker 2:	
      From worker 2:	 3133 |         DO 470 I = 1,NYH
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: Shared DO termi
nation label 470 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3134:72:
      From worker 2:	
      From worker 2:	 3134 |  470      YH(I,J) = YH(I,J) + EL(J)*ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 470 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3140:72:
      From worker 2:	
      From worker 2:	 3140 |  490    YH(I,LMAX) = ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 490 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3157:72:
      From worker 2:	
      From worker 2:	 3157 |  510      YH1(I) = YH1(I) - YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 510 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3180:72:
      From worker 2:	
      From worker 2:	 3180 |  530    SAVF(I) = ACOR(I) - YH(I,LMAX)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 530 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3216:72:
      From worker 2:	
      From worker 2:	 3216 |  600    YH(I,NEWQ+1) = ACOR(I)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 600 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3246:72:
      From worker 2:	
      From worker 2:	 3246 |  645    Y(I) = YH(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 645 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3254:72:
      From worker 2:	
      From worker 2:	 3254 |  646    YH(I,2) = H*YH(I,2)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 646 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3256:72:
      From worker 2:	
      From worker 2:	 3256 |  650    YH(I,2) = H*SAVF(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 650 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3277:72:
      From worker 2:	
      From worker 2:	 3277 |  710    ACOR(I) = ACOR(I)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 710 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3340:72:
      From worker 2:	
      From worker 2:	 3340 |  110      PC(I) = PC(I-1) + FNQM1*PC(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3349:72:
      From worker 2:	
      From worker 2:	 3349 |  120      XPIN = XPIN + TSIGN*PC(I)/REAL(I+1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3354:72:
      From worker 2:	
      From worker 2:	 3354 |  130      ELCO(I+1,NQ) = RQ1FAC*PC(I)/REAL(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 130 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3377:72:
      From worker 2:	
      From worker 2:	 3377 |  210      PC(I) = PC(I-1) + FNQ*PC(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3381:72:
      From worker 2:	
      From worker 2:	 3381 |  220      ELCO(I,NQ) = PC(I)/PC(2)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 220 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3437:72:
      From worker 2:	
      From worker 2:	 3437 |  320    WM(I+2) = ONE/DI
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 320 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3439:72:
      From worker 2:	
      From worker 2:	 3439 |  340    X(I) = WM(I+2)*X(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 340 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3558:72:
      From worker 2:	
      From worker 2:	 3558 |  10     RSAV(I) = RODE1(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3561:72:
      From worker 2:	
      From worker 2:	 3561 |  20     RSAV(J) = RODE2(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3563:72:
      From worker 2:	
      From worker 2:	 3563 |  30     ISAV(I) = IODE1(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3566:72:
      From worker 2:	
      From worker 2:	 3566 |  40     ISAV(J) = IODE2(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3587:72:
      From worker 2:	
      From worker 2:	 3587 |  10     RODE1(I) = RSAV(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3590:72:
      From worker 2:	
      From worker 2:	 3590 |  20     RODE2(I) = RSAV(J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3592:72:
      From worker 2:	
      From worker 2:	 3592 |  30     IODE1(I) = ISAV(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3595:72:
      From worker 2:	
      From worker 2:	 3595 |  40     IODE2(I) = ISAV(J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	CUTEst solve failed for BLEACHNG with NelderMead: Argu
mentError: Could not compute finite initial mu for Fminbox, got: NaN. Pleas
e provide a finite mu0 value.
      From worker 2:	Stacktrace:
      From worker 2:	  [1] initial_mu(box::Optim.BoxBarrier{Vector{Float64}
, Vector{Float64}}, x::Vector{Float64}, g_x::Vector{Float64}, F::Fminbox{Ne
lderMead{Optim.AffineSimplexer, Optim.AdaptiveParameters}, Float64, Optim.v
ar"#Fminbox##0#Fminbox##1"})
      From worker 2:	    @ Optim ~/.julia/packages/Optim/z6105/src/multivar
iate/solvers/constrained/fminbox.jl:260
      From worker 2:	  [2] optimize(df::NLSolversBase.OnceDifferentiable{Fl
oat64, Vector{Float64}, Float64, Vector{Float64}}, l::Vector{Float64}, u::V
ector{Float64}, x0::Vector{Float64}, F::Fminbox{NelderMead{Optim.AffineSimp
lexer, Optim.AdaptiveParameters}, Float64, Optim.var"#Fminbox##0#Fminbox##1
"}, options::Optim.Options{Float64, OptimizationOptimJL.var"#_cb#_cb##1"{Op
timizationCache{Fminbox{NelderMead{Optim.AffineSimplexer, Optim.AdaptivePar
ameters}, Float64, Optim.var"#Fminbox##0#Fminbox##1"}, true, OptimizationFu
nction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, O
ptimizationBase.var"#grad#204"{SciMLBase.NullParameters, OptimizationFuncti
on{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, Optim
izationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationN
LPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels
.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME),
 Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, SciMLBase.FullSpecialize}}, Nothing, OptimizationBase.var"#
hess#206"{SciMLBase.NullParameters, OptimizationFunction{true, NoAD, Optimi
zationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"
#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"
{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstMod
el{Float64}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, No
thing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciML
Base.FullSpecialize}}, Nothing, OptimizationBase.var"#hv#208"{SciMLBase.Nul
lParameters, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#f#
2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Fl
oat64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}},
 Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciML
Base.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typ
eof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpeci
alize}, OptimizationBase.ReInitCache{Vector{Float64}, SciMLBase.NullParamet
ers}, Vector{Float64}, Vector{Float64}, Nothing, Nothing, ObjSense, Bool, O
ptimizationBase.NullCallback, Nothing, OptimizationVerbosity{true}, Nothing
}, NelderMead{Optim.AffineSimplexer, Optim.AdaptiveParameters}, Base.RefVal
ue{Int64}}})
      From worker 2:	    @ Optim ~/.julia/packages/Optim/z6105/src/multivar
iate/solvers/constrained/fminbox.jl:479
      From worker 2:	  [3] __solve(cache::OptimizationCache{Fminbox{NelderM
ead{Optim.AffineSimplexer, Optim.AdaptiveParameters}, Float64, Optim.var"#F
minbox##0#Fminbox##1"}, true, OptimizationFunction{true, NoAD, Optimization
NLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationBase.var"#grad#204"{
SciMLBase.NullParameters, OptimizationFunction{true, NoAD, OptimizationNLPM
odels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{C
UTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstMod
el{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64
}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing,
 typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullS
pecialize}}, Nothing, OptimizationBase.var"#hess#206"{SciMLBase.NullParamet
ers, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEs
tModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}},
 Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing
, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing,
 Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEF
AULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothin
g, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing,
 OptimizationBase.var"#hv#208"{SciMLBase.NullParameters, OptimizationFuncti
on{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, Optim
izationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationN
LPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels
.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME),
 Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, SciMLBase.FullSpecialize}}, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_
NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, Nothing, SciMLBase.FullSpecialize}, OptimizationBase.ReInit
Cache{Vector{Float64}, SciMLBase.NullParameters}, Vector{Float64}, Vector{F
loat64}, Nothing, Nothing, ObjSense, Bool, OptimizationBase.NullCallback, N
othing, OptimizationVerbosity{true}, Nothing})
      From worker 2:	    @ OptimizationOptimJL ~/.julia/packages/Optimizati
onOptimJL/b2I2H/src/OptimizationOptimJL.jl:405
      From worker 2:	  [4] solve!(cache::OptimizationCache{Fminbox{NelderMe
ad{Optim.AffineSimplexer, Optim.AdaptiveParameters}, Float64, Optim.var"#Fm
inbox##0#Fminbox##1"}, true, OptimizationFunction{true, NoAD, OptimizationN
LPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationBase.var"#grad#204"{S
ciMLBase.NullParameters, OptimizationFunction{true, NoAD, OptimizationNLPMo
dels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CU
TEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstMode
l{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}
}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, 
typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSp
ecialize}}, Nothing, OptimizationBase.var"#hess#206"{SciMLBase.NullParamete
rs, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEst
Model{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, 
Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing,
 OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFA
ULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing, 
OptimizationBase.var"#hv#208"{SciMLBase.NullParameters, OptimizationFunctio
n{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, Optimi
zationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNL
PModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.
var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, SciMLBase.FullSpecialize}}, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_N
O_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, SciMLBase.FullSpecialize}, OptimizationBase.ReInitC
ache{Vector{Float64}, SciMLBase.NullParameters}, Vector{Float64}, Vector{Fl
oat64}, Nothing, Nothing, ObjSense, Bool, OptimizationBase.NullCallback, No
thing, OptimizationVerbosity{true}, Nothing})
      From worker 2:	    @ OptimizationBase ~/.julia/packages/OptimizationB
ase/8JO8r/src/solve.jl:255
      From worker 2:	  [5] #solve_call#9
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:301 [inlined]
      From worker 2:	  [6] solve_call
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:288 [inlined]
      From worker 2:	  [7] #solve_up#8
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:284 [inlined]
      From worker 2:	  [8] solve_up
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:275 [inlined]
      From worker 2:	  [9] #solve#2
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:76 [inlined]
      From worker 2:	 [10] solve_once(prob::OptimizationProblem{true, Optim
izationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Flo
at64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, 
OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, Optimiza
tionNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSER
VED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, Vector{Float64}, Sc
iMLBase.NullParameters, Vector{Float64}, Vector{Float64}, Nothing, Nothing,
 Nothing, ObjSense, Nothing, @Kwargs{}}, solver_name::String; maxtime::Floa
t64)
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:484
      From worker 2:	 [11] (::var"#39#40"{Float64, String})()
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:654
      From worker 2:	 [12] with_logstate(f::var"#39#40"{Float64, String}, l
ogstate::Base.CoreLogging.LogState)
      From worker 2:	    @ Base.CoreLogging ./logging/logging.jl:542
      From worker 2:	 [13] with_logger
      From worker 2:	    @ ./logging/logging.jl:653 [inlined]
      From worker 2:	 [14] run_single_solve(problem_name::String, solver_na
me::String; maxtime::Float64)
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:653
      From worker 2:	 [15] top-level scope
      From worker 2:	    @ none:1
      From worker 2:	 [16] eval(m::Module, e::Any)
      From worker 2:	    @ Core ./boot.jl:489
      From worker 2:	 [17] (::Distributed.var"#handle_msg##4#handle_msg##5"
{Distributed.CallMsg{:call_fetch}})()
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:287
      From worker 2:	 [18] run_work_thunk(thunk::Distributed.var"#handle_ms
g##4#handle_msg##5"{Distributed.CallMsg{:call_fetch}}, print_error::Bool)
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:70
      From worker 2:	 [19] (::Distributed.var"#handle_msg##2#handle_msg##3"
{Distributed.CallMsg{:call_fetch}, Distributed.MsgHeader, Sockets.TCPSocket
})()
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:287
 FAILED FAILED 1.030s (first 1.021s, compile 0.000s, decode 0.832s)
  LBFGSB             BLEACHNG                      From worker 2:	EXTER_BLE
ACHNG.f:1652:72:
      From worker 2:	
      From worker 2:	 1652 |  26     IF (IOPT(I) .LT. 0 .OR. IOPT(I) .GT. 1
) GO TO 607
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 26 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1746:72:
      From worker 2:	
      From worker 2:	 1746 |  80     RWORK(I+LSAVF-1) = RWORK(I+LWM-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 80 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1790:72:
      From worker 2:	
      From worker 2:	 1790 |  110    IWORK(J + LNRS - 1) = 0
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1793:72:
      From worker 2:	
      From worker 2:	 1793 |  115    RWORK(I+LYH-1) = Y(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 115 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1800:72:
      From worker 2:	
      From worker 2:	 1800 |  120    RWORK(I+LEWT-1) = ONE/RWORK(I+LEWT-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1833:72:
      From worker 2:	
      From worker 2:	 1833 |  130    TOL = MAX(TOL,RTOL(I))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 130 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1854:72:
      From worker 2:	
      From worker 2:	 1854 |  190    RWORK(I+LF0-1) = H0*RWORK(I+LF0-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 190 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1906:72:
      From worker 2:	
      From worker 2:	 1906 |  260    RWORK(I+LEWT-1) = ONE/RWORK(I+LEWT-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 260 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1977:72:
      From worker 2:	
      From worker 2:	 1977 |  410    Y(I) = RWORK(I+LYH-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 410 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2057:72:
      From worker 2:	
      From worker 2:	 2057 |  590    Y(I) = RWORK(I+LYH-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 590 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2395:72:
      From worker 2:	
      From worker 2:	 2395 |  110    WM(I+2) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2400:72:
      From worker 2:	
      From worker 2:	 2400 |  120    WM(I+2) = WM(I+2)*CON
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2415:72:
      From worker 2:	
      From worker 2:	 2415 |  220      WM(I+J1) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 220 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2425:72:
      From worker 2:	
      From worker 2:	 2425 |  250    J = J + (N + 1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 250 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2434:72:
      From worker 2:	
      From worker 2:	 2434 |  310    Y(I) = Y(I) + R*(H*SAVF(I) - YH(I,2))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 310 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2456:72:
      From worker 2:	
      From worker 2:	 2456 |  410    WM(I+2) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 410 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2461:72:
      From worker 2:	
      From worker 2:	 2461 |  420    WM(I+2) = WM(I+2)*CON
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 420 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2478:72:
      From worker 2:	
      From worker 2:	 2478 |  530      Y(I) = Y(I) + R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 530 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2489:72:
      From worker 2:	
      From worker 2:	 2489 |  540        WM(II+I) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 540 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2498:72:
      From worker 2:	
      From worker 2:	 2498 |  580    II = II + MEBAND
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 580 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2547:72:
      From worker 2:	
      From worker 2:	 2547 |  110    DFDP(I) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2553:72:
      From worker 2:	
      From worker 2:	 2553 |  210    DFDP(I) = 0.0D0
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2596:72:
      From worker 2:	
      From worker 2:	 2596 |  10     IC = IC*JJ
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2599:72:
      From worker 2:	
      From worker 2:	 2599 |  20     DKY(I) = C*YH(I,L)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2609:72:
      From worker 2:	
      From worker 2:	 2609 |  30       IC = IC*JJ
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2612:72:
      From worker 2:	
      From worker 2:	 2612 |  40       DKY(I) = C*YH(I,JP1) + S*DKY(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2617:72:
      From worker 2:	
      From worker 2:	 2617 |  60     DKY(I) = R*DKY(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 60 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2696:72:
      From worker 2:	
      From worker 2:	 2696 |  20     Y(I,2) = Y(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2719:72:
      From worker 2:	
      From worker 2:	 2719 |  40       Y(I,J) = YH(I,J,1) - EL0*YH(I,J,2) +
 HL0*Y(I,J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2731:72:
      From worker 2:	
      From worker 2:	 2731 |  50       ACOR(I,J) = (Y(I,J) - YH(I,J,1))*EL0
I
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 50 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2742:72:
      From worker 2:	
      From worker 2:	 2742 |  60       Y(I,J) = ACOR(I,J) - YH(I,J,LMAX)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 60 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2927:72:
      From worker 2:	
      From worker 2:	 2927 |  125    EL(I) = ELCO(I,NQ)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 125 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2948:72:
      From worker 2:	
      From worker 2:	 2948 |  155    EL(I) = ELCO(I,NQ)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 155 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2971:72:
      From worker 2:	
      From worker 2:	 2971 |         DO 180 I = 1,NYH
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: Shared DO termi
nation label 180 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2972:72:
      From worker 2:	
      From worker 2:	 2972 |  180      YH(I,J) = YH(I,J)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 180 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2993:72:
      From worker 2:	
      From worker 2:	 2993 |  210      YH1(I) = YH1(I) + YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3005:72:
      From worker 2:	
      From worker 2:	 3005 |  230    Y(I) = YH(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 230 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3022:72:
      From worker 2:	
      From worker 2:	 3022 |  260    ACOR(I) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 260 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3031:72:
      From worker 2:	
      From worker 2:	 3031 |  290    Y(I) = SAVF(I) - ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 290 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3035:72:
      From worker 2:	
      From worker 2:	 3035 |  300    ACOR(I) = SAVF(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 300 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3043:72:
      From worker 2:	
      From worker 2:	 3043 |  360    Y(I) = H*SAVF(I) - (YH(I,2) + ACOR(I))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 360 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3050:72:
      From worker 2:	
      From worker 2:	 3050 |  380    Y(I) = YH(I,1) + EL(1)*ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 380 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3084:72:
      From worker 2:	
      From worker 2:	 3084 |  440      YH1(I) = YH1(I) - YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 440 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3133:72:
      From worker 2:	
      From worker 2:	 3133 |         DO 470 I = 1,NYH
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: Shared DO termi
nation label 470 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3134:72:
      From worker 2:	
      From worker 2:	 3134 |  470      YH(I,J) = YH(I,J) + EL(J)*ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 470 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3140:72:
      From worker 2:	
      From worker 2:	 3140 |  490    YH(I,LMAX) = ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 490 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3157:72:
      From worker 2:	
      From worker 2:	 3157 |  510      YH1(I) = YH1(I) - YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 510 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3180:72:
      From worker 2:	
      From worker 2:	 3180 |  530    SAVF(I) = ACOR(I) - YH(I,LMAX)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 530 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3216:72:
      From worker 2:	
      From worker 2:	 3216 |  600    YH(I,NEWQ+1) = ACOR(I)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 600 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3246:72:
      From worker 2:	
      From worker 2:	 3246 |  645    Y(I) = YH(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 645 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3254:72:
      From worker 2:	
      From worker 2:	 3254 |  646    YH(I,2) = H*YH(I,2)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 646 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3256:72:
      From worker 2:	
      From worker 2:	 3256 |  650    YH(I,2) = H*SAVF(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 650 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3277:72:
      From worker 2:	
      From worker 2:	 3277 |  710    ACOR(I) = ACOR(I)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 710 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3340:72:
      From worker 2:	
      From worker 2:	 3340 |  110      PC(I) = PC(I-1) + FNQM1*PC(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3349:72:
      From worker 2:	
      From worker 2:	 3349 |  120      XPIN = XPIN + TSIGN*PC(I)/REAL(I+1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3354:72:
      From worker 2:	
      From worker 2:	 3354 |  130      ELCO(I+1,NQ) = RQ1FAC*PC(I)/REAL(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 130 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3377:72:
      From worker 2:	
      From worker 2:	 3377 |  210      PC(I) = PC(I-1) + FNQ*PC(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3381:72:
      From worker 2:	
      From worker 2:	 3381 |  220      ELCO(I,NQ) = PC(I)/PC(2)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 220 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3437:72:
      From worker 2:	
      From worker 2:	 3437 |  320    WM(I+2) = ONE/DI
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 320 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3439:72:
      From worker 2:	
      From worker 2:	 3439 |  340    X(I) = WM(I+2)*X(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 340 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3558:72:
      From worker 2:	
      From worker 2:	 3558 |  10     RSAV(I) = RODE1(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3561:72:
      From worker 2:	
      From worker 2:	 3561 |  20     RSAV(J) = RODE2(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3563:72:
      From worker 2:	
      From worker 2:	 3563 |  30     ISAV(I) = IODE1(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3566:72:
      From worker 2:	
      From worker 2:	 3566 |  40     ISAV(J) = IODE2(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3587:72:
      From worker 2:	
      From worker 2:	 3587 |  10     RODE1(I) = RSAV(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3590:72:
      From worker 2:	
      From worker 2:	 3590 |  20     RODE2(I) = RSAV(J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3592:72:
      From worker 2:	
      From worker 2:	 3592 |  30     IODE1(I) = ISAV(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3595:72:
      From worker 2:	
      From worker 2:	 3595 |  40     IODE2(I) = ISAV(J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 18.594s (first 18.597s, compile 0.000s, decode 0.839s)
  NLopt AUGLAG (LD_LBFGS) BLEACHNG                      From worker 2:	EXTE
R_BLEACHNG.f:1652:72:
      From worker 2:	
      From worker 2:	 1652 |  26     IF (IOPT(I) .LT. 0 .OR. IOPT(I) .GT. 1
) GO TO 607
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 26 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1746:72:
      From worker 2:	
      From worker 2:	 1746 |  80     RWORK(I+LSAVF-1) = RWORK(I+LWM-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 80 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1790:72:
      From worker 2:	
      From worker 2:	 1790 |  110    IWORK(J + LNRS - 1) = 0
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1793:72:
      From worker 2:	
      From worker 2:	 1793 |  115    RWORK(I+LYH-1) = Y(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 115 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1800:72:
      From worker 2:	
      From worker 2:	 1800 |  120    RWORK(I+LEWT-1) = ONE/RWORK(I+LEWT-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1833:72:
      From worker 2:	
      From worker 2:	 1833 |  130    TOL = MAX(TOL,RTOL(I))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 130 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1854:72:
      From worker 2:	
      From worker 2:	 1854 |  190    RWORK(I+LF0-1) = H0*RWORK(I+LF0-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 190 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1906:72:
      From worker 2:	
      From worker 2:	 1906 |  260    RWORK(I+LEWT-1) = ONE/RWORK(I+LEWT-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 260 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1977:72:
      From worker 2:	
      From worker 2:	 1977 |  410    Y(I) = RWORK(I+LYH-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 410 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2057:72:
      From worker 2:	
      From worker 2:	 2057 |  590    Y(I) = RWORK(I+LYH-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 590 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2395:72:
      From worker 2:	
      From worker 2:	 2395 |  110    WM(I+2) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2400:72:
      From worker 2:	
      From worker 2:	 2400 |  120    WM(I+2) = WM(I+2)*CON
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2415:72:
      From worker 2:	
      From worker 2:	 2415 |  220      WM(I+J1) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 220 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2425:72:
      From worker 2:	
      From worker 2:	 2425 |  250    J = J + (N + 1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 250 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2434:72:
      From worker 2:	
      From worker 2:	 2434 |  310    Y(I) = Y(I) + R*(H*SAVF(I) - YH(I,2))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 310 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2456:72:
      From worker 2:	
      From worker 2:	 2456 |  410    WM(I+2) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 410 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2461:72:
      From worker 2:	
      From worker 2:	 2461 |  420    WM(I+2) = WM(I+2)*CON
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 420 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2478:72:
      From worker 2:	
      From worker 2:	 2478 |  530      Y(I) = Y(I) + R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 530 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2489:72:
      From worker 2:	
      From worker 2:	 2489 |  540        WM(II+I) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 540 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2498:72:
      From worker 2:	
      From worker 2:	 2498 |  580    II = II + MEBAND
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 580 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2547:72:
      From worker 2:	
      From worker 2:	 2547 |  110    DFDP(I) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2553:72:
      From worker 2:	
      From worker 2:	 2553 |  210    DFDP(I) = 0.0D0
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2596:72:
      From worker 2:	
      From worker 2:	 2596 |  10     IC = IC*JJ
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2599:72:
      From worker 2:	
      From worker 2:	 2599 |  20     DKY(I) = C*YH(I,L)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2609:72:
      From worker 2:	
      From worker 2:	 2609 |  30       IC = IC*JJ
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2612:72:
      From worker 2:	
      From worker 2:	 2612 |  40       DKY(I) = C*YH(I,JP1) + S*DKY(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2617:72:
      From worker 2:	
      From worker 2:	 2617 |  60     DKY(I) = R*DKY(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 60 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2696:72:
      From worker 2:	
      From worker 2:	 2696 |  20     Y(I,2) = Y(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2719:72:
      From worker 2:	
      From worker 2:	 2719 |  40       Y(I,J) = YH(I,J,1) - EL0*YH(I,J,2) +
 HL0*Y(I,J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2731:72:
      From worker 2:	
      From worker 2:	 2731 |  50       ACOR(I,J) = (Y(I,J) - YH(I,J,1))*EL0
I
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 50 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2742:72:
      From worker 2:	
      From worker 2:	 2742 |  60       Y(I,J) = ACOR(I,J) - YH(I,J,LMAX)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 60 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2927:72:
      From worker 2:	
      From worker 2:	 2927 |  125    EL(I) = ELCO(I,NQ)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 125 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2948:72:
      From worker 2:	
      From worker 2:	 2948 |  155    EL(I) = ELCO(I,NQ)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 155 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2971:72:
      From worker 2:	
      From worker 2:	 2971 |         DO 180 I = 1,NYH
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: Shared DO termi
nation label 180 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2972:72:
      From worker 2:	
      From worker 2:	 2972 |  180      YH(I,J) = YH(I,J)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 180 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2993:72:
      From worker 2:	
      From worker 2:	 2993 |  210      YH1(I) = YH1(I) + YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3005:72:
      From worker 2:	
      From worker 2:	 3005 |  230    Y(I) = YH(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 230 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3022:72:
      From worker 2:	
      From worker 2:	 3022 |  260    ACOR(I) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 260 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3031:72:
      From worker 2:	
      From worker 2:	 3031 |  290    Y(I) = SAVF(I) - ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 290 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3035:72:
      From worker 2:	
      From worker 2:	 3035 |  300    ACOR(I) = SAVF(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 300 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3043:72:
      From worker 2:	
      From worker 2:	 3043 |  360    Y(I) = H*SAVF(I) - (YH(I,2) + ACOR(I))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 360 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3050:72:
      From worker 2:	
      From worker 2:	 3050 |  380    Y(I) = YH(I,1) + EL(1)*ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 380 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3084:72:
      From worker 2:	
      From worker 2:	 3084 |  440      YH1(I) = YH1(I) - YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 440 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3133:72:
      From worker 2:	
      From worker 2:	 3133 |         DO 470 I = 1,NYH
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: Shared DO termi
nation label 470 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3134:72:
      From worker 2:	
      From worker 2:	 3134 |  470      YH(I,J) = YH(I,J) + EL(J)*ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 470 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3140:72:
      From worker 2:	
      From worker 2:	 3140 |  490    YH(I,LMAX) = ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 490 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3157:72:
      From worker 2:	
      From worker 2:	 3157 |  510      YH1(I) = YH1(I) - YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 510 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3180:72:
      From worker 2:	
      From worker 2:	 3180 |  530    SAVF(I) = ACOR(I) - YH(I,LMAX)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 530 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3216:72:
      From worker 2:	
      From worker 2:	 3216 |  600    YH(I,NEWQ+1) = ACOR(I)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 600 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3246:72:
      From worker 2:	
      From worker 2:	 3246 |  645    Y(I) = YH(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 645 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3254:72:
      From worker 2:	
      From worker 2:	 3254 |  646    YH(I,2) = H*YH(I,2)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 646 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3256:72:
      From worker 2:	
      From worker 2:	 3256 |  650    YH(I,2) = H*SAVF(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 650 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3277:72:
      From worker 2:	
      From worker 2:	 3277 |  710    ACOR(I) = ACOR(I)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 710 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3340:72:
      From worker 2:	
      From worker 2:	 3340 |  110      PC(I) = PC(I-1) + FNQM1*PC(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3349:72:
      From worker 2:	
      From worker 2:	 3349 |  120      XPIN = XPIN + TSIGN*PC(I)/REAL(I+1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3354:72:
      From worker 2:	
      From worker 2:	 3354 |  130      ELCO(I+1,NQ) = RQ1FAC*PC(I)/REAL(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 130 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3377:72:
      From worker 2:	
      From worker 2:	 3377 |  210      PC(I) = PC(I-1) + FNQ*PC(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3381:72:
      From worker 2:	
      From worker 2:	 3381 |  220      ELCO(I,NQ) = PC(I)/PC(2)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 220 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3437:72:
      From worker 2:	
      From worker 2:	 3437 |  320    WM(I+2) = ONE/DI
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 320 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3439:72:
      From worker 2:	
      From worker 2:	 3439 |  340    X(I) = WM(I+2)*X(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 340 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3558:72:
      From worker 2:	
      From worker 2:	 3558 |  10     RSAV(I) = RODE1(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3561:72:
      From worker 2:	
      From worker 2:	 3561 |  20     RSAV(J) = RODE2(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3563:72:
      From worker 2:	
      From worker 2:	 3563 |  30     ISAV(I) = IODE1(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3566:72:
      From worker 2:	
      From worker 2:	 3566 |  40     ISAV(J) = IODE2(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3587:72:
      From worker 2:	
      From worker 2:	 3587 |  10     RODE1(I) = RSAV(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3590:72:
      From worker 2:	
      From worker 2:	 3590 |  20     RODE2(I) = RSAV(J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3592:72:
      From worker 2:	
      From worker 2:	 3592 |  30     IODE1(I) = ISAV(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3595:72:
      From worker 2:	
      From worker 2:	 3595 |  40     IODE2(I) = ISAV(J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 9.440s (first 9.433s, compile 0.000s, decode 0.836s)
  NLopt LD_SLSQP     BLEACHNG                      From worker 2:	EXTER_BLE
ACHNG.f:1652:72:
      From worker 2:	
      From worker 2:	 1652 |  26     IF (IOPT(I) .LT. 0 .OR. IOPT(I) .GT. 1
) GO TO 607
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 26 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1746:72:
      From worker 2:	
      From worker 2:	 1746 |  80     RWORK(I+LSAVF-1) = RWORK(I+LWM-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 80 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1790:72:
      From worker 2:	
      From worker 2:	 1790 |  110    IWORK(J + LNRS - 1) = 0
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1793:72:
      From worker 2:	
      From worker 2:	 1793 |  115    RWORK(I+LYH-1) = Y(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 115 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1800:72:
      From worker 2:	
      From worker 2:	 1800 |  120    RWORK(I+LEWT-1) = ONE/RWORK(I+LEWT-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1833:72:
      From worker 2:	
      From worker 2:	 1833 |  130    TOL = MAX(TOL,RTOL(I))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 130 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1854:72:
      From worker 2:	
      From worker 2:	 1854 |  190    RWORK(I+LF0-1) = H0*RWORK(I+LF0-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 190 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1906:72:
      From worker 2:	
      From worker 2:	 1906 |  260    RWORK(I+LEWT-1) = ONE/RWORK(I+LEWT-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 260 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1977:72:
      From worker 2:	
      From worker 2:	 1977 |  410    Y(I) = RWORK(I+LYH-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 410 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2057:72:
      From worker 2:	
      From worker 2:	 2057 |  590    Y(I) = RWORK(I+LYH-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 590 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2395:72:
      From worker 2:	
      From worker 2:	 2395 |  110    WM(I+2) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2400:72:
      From worker 2:	
      From worker 2:	 2400 |  120    WM(I+2) = WM(I+2)*CON
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2415:72:
      From worker 2:	
      From worker 2:	 2415 |  220      WM(I+J1) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 220 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2425:72:
      From worker 2:	
      From worker 2:	 2425 |  250    J = J + (N + 1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 250 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2434:72:
      From worker 2:	
      From worker 2:	 2434 |  310    Y(I) = Y(I) + R*(H*SAVF(I) - YH(I,2))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 310 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2456:72:
      From worker 2:	
      From worker 2:	 2456 |  410    WM(I+2) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 410 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2461:72:
      From worker 2:	
      From worker 2:	 2461 |  420    WM(I+2) = WM(I+2)*CON
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 420 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2478:72:
      From worker 2:	
      From worker 2:	 2478 |  530      Y(I) = Y(I) + R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 530 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2489:72:
      From worker 2:	
      From worker 2:	 2489 |  540        WM(II+I) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 540 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2498:72:
      From worker 2:	
      From worker 2:	 2498 |  580    II = II + MEBAND
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 580 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2547:72:
      From worker 2:	
      From worker 2:	 2547 |  110    DFDP(I) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2553:72:
      From worker 2:	
      From worker 2:	 2553 |  210    DFDP(I) = 0.0D0
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2596:72:
      From worker 2:	
      From worker 2:	 2596 |  10     IC = IC*JJ
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2599:72:
      From worker 2:	
      From worker 2:	 2599 |  20     DKY(I) = C*YH(I,L)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2609:72:
      From worker 2:	
      From worker 2:	 2609 |  30       IC = IC*JJ
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2612:72:
      From worker 2:	
      From worker 2:	 2612 |  40       DKY(I) = C*YH(I,JP1) + S*DKY(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2617:72:
      From worker 2:	
      From worker 2:	 2617 |  60     DKY(I) = R*DKY(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 60 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2696:72:
      From worker 2:	
      From worker 2:	 2696 |  20     Y(I,2) = Y(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2719:72:
      From worker 2:	
      From worker 2:	 2719 |  40       Y(I,J) = YH(I,J,1) - EL0*YH(I,J,2) +
 HL0*Y(I,J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2731:72:
      From worker 2:	
      From worker 2:	 2731 |  50       ACOR(I,J) = (Y(I,J) - YH(I,J,1))*EL0
I
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 50 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2742:72:
      From worker 2:	
      From worker 2:	 2742 |  60       Y(I,J) = ACOR(I,J) - YH(I,J,LMAX)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 60 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2927:72:
      From worker 2:	
      From worker 2:	 2927 |  125    EL(I) = ELCO(I,NQ)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 125 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2948:72:
      From worker 2:	
      From worker 2:	 2948 |  155    EL(I) = ELCO(I,NQ)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 155 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2971:72:
      From worker 2:	
      From worker 2:	 2971 |         DO 180 I = 1,NYH
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: Shared DO termi
nation label 180 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2972:72:
      From worker 2:	
      From worker 2:	 2972 |  180      YH(I,J) = YH(I,J)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 180 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2993:72:
      From worker 2:	
      From worker 2:	 2993 |  210      YH1(I) = YH1(I) + YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3005:72:
      From worker 2:	
      From worker 2:	 3005 |  230    Y(I) = YH(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 230 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3022:72:
      From worker 2:	
      From worker 2:	 3022 |  260    ACOR(I) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 260 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3031:72:
      From worker 2:	
      From worker 2:	 3031 |  290    Y(I) = SAVF(I) - ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 290 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3035:72:
      From worker 2:	
      From worker 2:	 3035 |  300    ACOR(I) = SAVF(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 300 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3043:72:
      From worker 2:	
      From worker 2:	 3043 |  360    Y(I) = H*SAVF(I) - (YH(I,2) + ACOR(I))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 360 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3050:72:
      From worker 2:	
      From worker 2:	 3050 |  380    Y(I) = YH(I,1) + EL(1)*ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 380 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3084:72:
      From worker 2:	
      From worker 2:	 3084 |  440      YH1(I) = YH1(I) - YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 440 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3133:72:
      From worker 2:	
      From worker 2:	 3133 |         DO 470 I = 1,NYH
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: Shared DO termi
nation label 470 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3134:72:
      From worker 2:	
      From worker 2:	 3134 |  470      YH(I,J) = YH(I,J) + EL(J)*ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 470 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3140:72:
      From worker 2:	
      From worker 2:	 3140 |  490    YH(I,LMAX) = ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 490 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3157:72:
      From worker 2:	
      From worker 2:	 3157 |  510      YH1(I) = YH1(I) - YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 510 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3180:72:
      From worker 2:	
      From worker 2:	 3180 |  530    SAVF(I) = ACOR(I) - YH(I,LMAX)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 530 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3216:72:
      From worker 2:	
      From worker 2:	 3216 |  600    YH(I,NEWQ+1) = ACOR(I)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 600 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3246:72:
      From worker 2:	
      From worker 2:	 3246 |  645    Y(I) = YH(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 645 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3254:72:
      From worker 2:	
      From worker 2:	 3254 |  646    YH(I,2) = H*YH(I,2)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 646 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3256:72:
      From worker 2:	
      From worker 2:	 3256 |  650    YH(I,2) = H*SAVF(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 650 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3277:72:
      From worker 2:	
      From worker 2:	 3277 |  710    ACOR(I) = ACOR(I)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 710 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3340:72:
      From worker 2:	
      From worker 2:	 3340 |  110      PC(I) = PC(I-1) + FNQM1*PC(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3349:72:
      From worker 2:	
      From worker 2:	 3349 |  120      XPIN = XPIN + TSIGN*PC(I)/REAL(I+1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3354:72:
      From worker 2:	
      From worker 2:	 3354 |  130      ELCO(I+1,NQ) = RQ1FAC*PC(I)/REAL(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 130 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3377:72:
      From worker 2:	
      From worker 2:	 3377 |  210      PC(I) = PC(I-1) + FNQ*PC(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3381:72:
      From worker 2:	
      From worker 2:	 3381 |  220      ELCO(I,NQ) = PC(I)/PC(2)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 220 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3437:72:
      From worker 2:	
      From worker 2:	 3437 |  320    WM(I+2) = ONE/DI
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 320 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3439:72:
      From worker 2:	
      From worker 2:	 3439 |  340    X(I) = WM(I+2)*X(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 340 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3558:72:
      From worker 2:	
      From worker 2:	 3558 |  10     RSAV(I) = RODE1(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3561:72:
      From worker 2:	
      From worker 2:	 3561 |  20     RSAV(J) = RODE2(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3563:72:
      From worker 2:	
      From worker 2:	 3563 |  30     ISAV(I) = IODE1(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3566:72:
      From worker 2:	
      From worker 2:	 3566 |  40     ISAV(J) = IODE2(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3587:72:
      From worker 2:	
      From worker 2:	 3587 |  10     RODE1(I) = RSAV(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3590:72:
      From worker 2:	
      From worker 2:	 3590 |  20     RODE2(I) = RSAV(J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3592:72:
      From worker 2:	
      From worker 2:	 3592 |  30     IODE1(I) = ISAV(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3595:72:
      From worker 2:	
      From worker 2:	 3595 |  40     IODE2(I) = ISAV(J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
 OK Success 21.075s (first 21.295s, compile 0.000s, decode 0.833s)
  NLopt LN_BOBYQA    BLEACHNG                      From worker 2:	EXTER_BLE
ACHNG.f:1652:72:
      From worker 2:	
      From worker 2:	 1652 |  26     IF (IOPT(I) .LT. 0 .OR. IOPT(I) .GT. 1
) GO TO 607
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 26 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1746:72:
      From worker 2:	
      From worker 2:	 1746 |  80     RWORK(I+LSAVF-1) = RWORK(I+LWM-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 80 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1790:72:
      From worker 2:	
      From worker 2:	 1790 |  110    IWORK(J + LNRS - 1) = 0
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1793:72:
      From worker 2:	
      From worker 2:	 1793 |  115    RWORK(I+LYH-1) = Y(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 115 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1800:72:
      From worker 2:	
      From worker 2:	 1800 |  120    RWORK(I+LEWT-1) = ONE/RWORK(I+LEWT-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1833:72:
      From worker 2:	
      From worker 2:	 1833 |  130    TOL = MAX(TOL,RTOL(I))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 130 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1854:72:
      From worker 2:	
      From worker 2:	 1854 |  190    RWORK(I+LF0-1) = H0*RWORK(I+LF0-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 190 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1906:72:
      From worker 2:	
      From worker 2:	 1906 |  260    RWORK(I+LEWT-1) = ONE/RWORK(I+LEWT-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 260 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1977:72:
      From worker 2:	
      From worker 2:	 1977 |  410    Y(I) = RWORK(I+LYH-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 410 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2057:72:
      From worker 2:	
      From worker 2:	 2057 |  590    Y(I) = RWORK(I+LYH-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 590 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2395:72:
      From worker 2:	
      From worker 2:	 2395 |  110    WM(I+2) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2400:72:
      From worker 2:	
      From worker 2:	 2400 |  120    WM(I+2) = WM(I+2)*CON
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2415:72:
      From worker 2:	
      From worker 2:	 2415 |  220      WM(I+J1) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 220 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2425:72:
      From worker 2:	
      From worker 2:	 2425 |  250    J = J + (N + 1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 250 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2434:72:
      From worker 2:	
      From worker 2:	 2434 |  310    Y(I) = Y(I) + R*(H*SAVF(I) - YH(I,2))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 310 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2456:72:
      From worker 2:	
      From worker 2:	 2456 |  410    WM(I+2) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 410 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2461:72:
      From worker 2:	
      From worker 2:	 2461 |  420    WM(I+2) = WM(I+2)*CON
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 420 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2478:72:
      From worker 2:	
      From worker 2:	 2478 |  530      Y(I) = Y(I) + R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 530 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2489:72:
      From worker 2:	
      From worker 2:	 2489 |  540        WM(II+I) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 540 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2498:72:
      From worker 2:	
      From worker 2:	 2498 |  580    II = II + MEBAND
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 580 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2547:72:
      From worker 2:	
      From worker 2:	 2547 |  110    DFDP(I) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2553:72:
      From worker 2:	
      From worker 2:	 2553 |  210    DFDP(I) = 0.0D0
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2596:72:
      From worker 2:	
      From worker 2:	 2596 |  10     IC = IC*JJ
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2599:72:
      From worker 2:	
      From worker 2:	 2599 |  20     DKY(I) = C*YH(I,L)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2609:72:
      From worker 2:	
      From worker 2:	 2609 |  30       IC = IC*JJ
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2612:72:
      From worker 2:	
      From worker 2:	 2612 |  40       DKY(I) = C*YH(I,JP1) + S*DKY(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2617:72:
      From worker 2:	
      From worker 2:	 2617 |  60     DKY(I) = R*DKY(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 60 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2696:72:
      From worker 2:	
      From worker 2:	 2696 |  20     Y(I,2) = Y(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2719:72:
      From worker 2:	
      From worker 2:	 2719 |  40       Y(I,J) = YH(I,J,1) - EL0*YH(I,J,2) +
 HL0*Y(I,J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2731:72:
      From worker 2:	
      From worker 2:	 2731 |  50       ACOR(I,J) = (Y(I,J) - YH(I,J,1))*EL0
I
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 50 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2742:72:
      From worker 2:	
      From worker 2:	 2742 |  60       Y(I,J) = ACOR(I,J) - YH(I,J,LMAX)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 60 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2927:72:
      From worker 2:	
      From worker 2:	 2927 |  125    EL(I) = ELCO(I,NQ)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 125 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2948:72:
      From worker 2:	
      From worker 2:	 2948 |  155    EL(I) = ELCO(I,NQ)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 155 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2971:72:
      From worker 2:	
      From worker 2:	 2971 |         DO 180 I = 1,NYH
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: Shared DO termi
nation label 180 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2972:72:
      From worker 2:	
      From worker 2:	 2972 |  180      YH(I,J) = YH(I,J)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 180 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2993:72:
      From worker 2:	
      From worker 2:	 2993 |  210      YH1(I) = YH1(I) + YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3005:72:
      From worker 2:	
      From worker 2:	 3005 |  230    Y(I) = YH(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 230 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3022:72:
      From worker 2:	
      From worker 2:	 3022 |  260    ACOR(I) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 260 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3031:72:
      From worker 2:	
      From worker 2:	 3031 |  290    Y(I) = SAVF(I) - ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 290 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3035:72:
      From worker 2:	
      From worker 2:	 3035 |  300    ACOR(I) = SAVF(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 300 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3043:72:
      From worker 2:	
      From worker 2:	 3043 |  360    Y(I) = H*SAVF(I) - (YH(I,2) + ACOR(I))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 360 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3050:72:
      From worker 2:	
      From worker 2:	 3050 |  380    Y(I) = YH(I,1) + EL(1)*ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 380 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3084:72:
      From worker 2:	
      From worker 2:	 3084 |  440      YH1(I) = YH1(I) - YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 440 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3133:72:
      From worker 2:	
      From worker 2:	 3133 |         DO 470 I = 1,NYH
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: Shared DO termi
nation label 470 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3134:72:
      From worker 2:	
      From worker 2:	 3134 |  470      YH(I,J) = YH(I,J) + EL(J)*ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 470 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3140:72:
      From worker 2:	
      From worker 2:	 3140 |  490    YH(I,LMAX) = ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 490 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3157:72:
      From worker 2:	
      From worker 2:	 3157 |  510      YH1(I) = YH1(I) - YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 510 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3180:72:
      From worker 2:	
      From worker 2:	 3180 |  530    SAVF(I) = ACOR(I) - YH(I,LMAX)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 530 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3216:72:
      From worker 2:	
      From worker 2:	 3216 |  600    YH(I,NEWQ+1) = ACOR(I)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 600 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3246:72:
      From worker 2:	
      From worker 2:	 3246 |  645    Y(I) = YH(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 645 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3254:72:
      From worker 2:	
      From worker 2:	 3254 |  646    YH(I,2) = H*YH(I,2)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 646 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3256:72:
      From worker 2:	
      From worker 2:	 3256 |  650    YH(I,2) = H*SAVF(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 650 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3277:72:
      From worker 2:	
      From worker 2:	 3277 |  710    ACOR(I) = ACOR(I)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 710 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3340:72:
      From worker 2:	
      From worker 2:	 3340 |  110      PC(I) = PC(I-1) + FNQM1*PC(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3349:72:
      From worker 2:	
      From worker 2:	 3349 |  120      XPIN = XPIN + TSIGN*PC(I)/REAL(I+1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3354:72:
      From worker 2:	
      From worker 2:	 3354 |  130      ELCO(I+1,NQ) = RQ1FAC*PC(I)/REAL(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 130 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3377:72:
      From worker 2:	
      From worker 2:	 3377 |  210      PC(I) = PC(I-1) + FNQ*PC(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3381:72:
      From worker 2:	
      From worker 2:	 3381 |  220      ELCO(I,NQ) = PC(I)/PC(2)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 220 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3437:72:
      From worker 2:	
      From worker 2:	 3437 |  320    WM(I+2) = ONE/DI
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 320 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3439:72:
      From worker 2:	
      From worker 2:	 3439 |  340    X(I) = WM(I+2)*X(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 340 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3558:72:
      From worker 2:	
      From worker 2:	 3558 |  10     RSAV(I) = RODE1(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3561:72:
      From worker 2:	
      From worker 2:	 3561 |  20     RSAV(J) = RODE2(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3563:72:
      From worker 2:	
      From worker 2:	 3563 |  30     ISAV(I) = IODE1(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3566:72:
      From worker 2:	
      From worker 2:	 3566 |  40     ISAV(J) = IODE2(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3587:72:
      From worker 2:	
      From worker 2:	 3587 |  10     RODE1(I) = RSAV(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3590:72:
      From worker 2:	
      From worker 2:	 3590 |  20     RODE2(I) = RSAV(J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3592:72:
      From worker 2:	
      From worker 2:	 3592 |  30     IODE1(I) = ISAV(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3595:72:
      From worker 2:	
      From worker 2:	 3595 |  40     IODE2(I) = ISAV(J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
 OK Success 12.265s (first 12.280s, compile 0.000s, decode 0.832s)
  ConjugateGradient  BLEACHNG                      From worker 2:	EXTER_BLE
ACHNG.f:1652:72:
      From worker 2:	
      From worker 2:	 1652 |  26     IF (IOPT(I) .LT. 0 .OR. IOPT(I) .GT. 1
) GO TO 607
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 26 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1746:72:
      From worker 2:	
      From worker 2:	 1746 |  80     RWORK(I+LSAVF-1) = RWORK(I+LWM-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 80 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1790:72:
      From worker 2:	
      From worker 2:	 1790 |  110    IWORK(J + LNRS - 1) = 0
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1793:72:
      From worker 2:	
      From worker 2:	 1793 |  115    RWORK(I+LYH-1) = Y(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 115 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1800:72:
      From worker 2:	
      From worker 2:	 1800 |  120    RWORK(I+LEWT-1) = ONE/RWORK(I+LEWT-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1833:72:
      From worker 2:	
      From worker 2:	 1833 |  130    TOL = MAX(TOL,RTOL(I))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 130 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1854:72:
      From worker 2:	
      From worker 2:	 1854 |  190    RWORK(I+LF0-1) = H0*RWORK(I+LF0-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 190 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1906:72:
      From worker 2:	
      From worker 2:	 1906 |  260    RWORK(I+LEWT-1) = ONE/RWORK(I+LEWT-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 260 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1977:72:
      From worker 2:	
      From worker 2:	 1977 |  410    Y(I) = RWORK(I+LYH-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 410 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2057:72:
      From worker 2:	
      From worker 2:	 2057 |  590    Y(I) = RWORK(I+LYH-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 590 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2395:72:
      From worker 2:	
      From worker 2:	 2395 |  110    WM(I+2) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2400:72:
      From worker 2:	
      From worker 2:	 2400 |  120    WM(I+2) = WM(I+2)*CON
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2415:72:
      From worker 2:	
      From worker 2:	 2415 |  220      WM(I+J1) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 220 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2425:72:
      From worker 2:	
      From worker 2:	 2425 |  250    J = J + (N + 1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 250 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2434:72:
      From worker 2:	
      From worker 2:	 2434 |  310    Y(I) = Y(I) + R*(H*SAVF(I) - YH(I,2))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 310 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2456:72:
      From worker 2:	
      From worker 2:	 2456 |  410    WM(I+2) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 410 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2461:72:
      From worker 2:	
      From worker 2:	 2461 |  420    WM(I+2) = WM(I+2)*CON
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 420 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2478:72:
      From worker 2:	
      From worker 2:	 2478 |  530      Y(I) = Y(I) + R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 530 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2489:72:
      From worker 2:	
      From worker 2:	 2489 |  540        WM(II+I) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 540 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2498:72:
      From worker 2:	
      From worker 2:	 2498 |  580    II = II + MEBAND
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 580 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2547:72:
      From worker 2:	
      From worker 2:	 2547 |  110    DFDP(I) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2553:72:
      From worker 2:	
      From worker 2:	 2553 |  210    DFDP(I) = 0.0D0
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2596:72:
      From worker 2:	
      From worker 2:	 2596 |  10     IC = IC*JJ
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2599:72:
      From worker 2:	
      From worker 2:	 2599 |  20     DKY(I) = C*YH(I,L)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2609:72:
      From worker 2:	
      From worker 2:	 2609 |  30       IC = IC*JJ
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2612:72:
      From worker 2:	
      From worker 2:	 2612 |  40       DKY(I) = C*YH(I,JP1) + S*DKY(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2617:72:
      From worker 2:	
      From worker 2:	 2617 |  60     DKY(I) = R*DKY(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 60 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2696:72:
      From worker 2:	
      From worker 2:	 2696 |  20     Y(I,2) = Y(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2719:72:
      From worker 2:	
      From worker 2:	 2719 |  40       Y(I,J) = YH(I,J,1) - EL0*YH(I,J,2) +
 HL0*Y(I,J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2731:72:
      From worker 2:	
      From worker 2:	 2731 |  50       ACOR(I,J) = (Y(I,J) - YH(I,J,1))*EL0
I
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 50 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2742:72:
      From worker 2:	
      From worker 2:	 2742 |  60       Y(I,J) = ACOR(I,J) - YH(I,J,LMAX)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 60 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2927:72:
      From worker 2:	
      From worker 2:	 2927 |  125    EL(I) = ELCO(I,NQ)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 125 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2948:72:
      From worker 2:	
      From worker 2:	 2948 |  155    EL(I) = ELCO(I,NQ)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 155 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2971:72:
      From worker 2:	
      From worker 2:	 2971 |         DO 180 I = 1,NYH
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: Shared DO termi
nation label 180 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2972:72:
      From worker 2:	
      From worker 2:	 2972 |  180      YH(I,J) = YH(I,J)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 180 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2993:72:
      From worker 2:	
      From worker 2:	 2993 |  210      YH1(I) = YH1(I) + YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3005:72:
      From worker 2:	
      From worker 2:	 3005 |  230    Y(I) = YH(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 230 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3022:72:
      From worker 2:	
      From worker 2:	 3022 |  260    ACOR(I) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 260 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3031:72:
      From worker 2:	
      From worker 2:	 3031 |  290    Y(I) = SAVF(I) - ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 290 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3035:72:
      From worker 2:	
      From worker 2:	 3035 |  300    ACOR(I) = SAVF(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 300 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3043:72:
      From worker 2:	
      From worker 2:	 3043 |  360    Y(I) = H*SAVF(I) - (YH(I,2) + ACOR(I))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 360 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3050:72:
      From worker 2:	
      From worker 2:	 3050 |  380    Y(I) = YH(I,1) + EL(1)*ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 380 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3084:72:
      From worker 2:	
      From worker 2:	 3084 |  440      YH1(I) = YH1(I) - YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 440 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3133:72:
      From worker 2:	
      From worker 2:	 3133 |         DO 470 I = 1,NYH
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: Shared DO termi
nation label 470 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3134:72:
      From worker 2:	
      From worker 2:	 3134 |  470      YH(I,J) = YH(I,J) + EL(J)*ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 470 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3140:72:
      From worker 2:	
      From worker 2:	 3140 |  490    YH(I,LMAX) = ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 490 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3157:72:
      From worker 2:	
      From worker 2:	 3157 |  510      YH1(I) = YH1(I) - YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 510 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3180:72:
      From worker 2:	
      From worker 2:	 3180 |  530    SAVF(I) = ACOR(I) - YH(I,LMAX)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 530 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3216:72:
      From worker 2:	
      From worker 2:	 3216 |  600    YH(I,NEWQ+1) = ACOR(I)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 600 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3246:72:
      From worker 2:	
      From worker 2:	 3246 |  645    Y(I) = YH(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 645 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3254:72:
      From worker 2:	
      From worker 2:	 3254 |  646    YH(I,2) = H*YH(I,2)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 646 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3256:72:
      From worker 2:	
      From worker 2:	 3256 |  650    YH(I,2) = H*SAVF(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 650 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3277:72:
      From worker 2:	
      From worker 2:	 3277 |  710    ACOR(I) = ACOR(I)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 710 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3340:72:
      From worker 2:	
      From worker 2:	 3340 |  110      PC(I) = PC(I-1) + FNQM1*PC(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3349:72:
      From worker 2:	
      From worker 2:	 3349 |  120      XPIN = XPIN + TSIGN*PC(I)/REAL(I+1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3354:72:
      From worker 2:	
      From worker 2:	 3354 |  130      ELCO(I+1,NQ) = RQ1FAC*PC(I)/REAL(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 130 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3377:72:
      From worker 2:	
      From worker 2:	 3377 |  210      PC(I) = PC(I-1) + FNQ*PC(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3381:72:
      From worker 2:	
      From worker 2:	 3381 |  220      ELCO(I,NQ) = PC(I)/PC(2)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 220 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3437:72:
      From worker 2:	
      From worker 2:	 3437 |  320    WM(I+2) = ONE/DI
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 320 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3439:72:
      From worker 2:	
      From worker 2:	 3439 |  340    X(I) = WM(I+2)*X(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 340 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3558:72:
      From worker 2:	
      From worker 2:	 3558 |  10     RSAV(I) = RODE1(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3561:72:
      From worker 2:	
      From worker 2:	 3561 |  20     RSAV(J) = RODE2(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3563:72:
      From worker 2:	
      From worker 2:	 3563 |  30     ISAV(I) = IODE1(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3566:72:
      From worker 2:	
      From worker 2:	 3566 |  40     ISAV(J) = IODE2(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3587:72:
      From worker 2:	
      From worker 2:	 3587 |  10     RODE1(I) = RSAV(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3590:72:
      From worker 2:	
      From worker 2:	 3590 |  20     RODE2(I) = RSAV(J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3592:72:
      From worker 2:	
      From worker 2:	 3592 |  30     IODE1(I) = ISAV(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3595:72:
      From worker 2:	
      From worker 2:	 3595 |  40     IODE2(I) = ISAV(J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
 OK Success 0.294s (first 0.294s, compile 0.000s, decode 0.832s)
  IPNewton           BLEACHNG                      From worker 2:	EXTER_BLE
ACHNG.f:1652:72:
      From worker 2:	
      From worker 2:	 1652 |  26     IF (IOPT(I) .LT. 0 .OR. IOPT(I) .GT. 1
) GO TO 607
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 26 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1746:72:
      From worker 2:	
      From worker 2:	 1746 |  80     RWORK(I+LSAVF-1) = RWORK(I+LWM-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 80 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1790:72:
      From worker 2:	
      From worker 2:	 1790 |  110    IWORK(J + LNRS - 1) = 0
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1793:72:
      From worker 2:	
      From worker 2:	 1793 |  115    RWORK(I+LYH-1) = Y(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 115 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1800:72:
      From worker 2:	
      From worker 2:	 1800 |  120    RWORK(I+LEWT-1) = ONE/RWORK(I+LEWT-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1833:72:
      From worker 2:	
      From worker 2:	 1833 |  130    TOL = MAX(TOL,RTOL(I))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 130 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1854:72:
      From worker 2:	
      From worker 2:	 1854 |  190    RWORK(I+LF0-1) = H0*RWORK(I+LF0-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 190 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1906:72:
      From worker 2:	
      From worker 2:	 1906 |  260    RWORK(I+LEWT-1) = ONE/RWORK(I+LEWT-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 260 at (1)
      From worker 2:	EXTER_BLEACHNG.f:1977:72:
      From worker 2:	
      From worker 2:	 1977 |  410    Y(I) = RWORK(I+LYH-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 410 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2057:72:
      From worker 2:	
      From worker 2:	 2057 |  590    Y(I) = RWORK(I+LYH-1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 590 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2395:72:
      From worker 2:	
      From worker 2:	 2395 |  110    WM(I+2) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2400:72:
      From worker 2:	
      From worker 2:	 2400 |  120    WM(I+2) = WM(I+2)*CON
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2415:72:
      From worker 2:	
      From worker 2:	 2415 |  220      WM(I+J1) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 220 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2425:72:
      From worker 2:	
      From worker 2:	 2425 |  250    J = J + (N + 1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 250 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2434:72:
      From worker 2:	
      From worker 2:	 2434 |  310    Y(I) = Y(I) + R*(H*SAVF(I) - YH(I,2))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 310 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2456:72:
      From worker 2:	
      From worker 2:	 2456 |  410    WM(I+2) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 410 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2461:72:
      From worker 2:	
      From worker 2:	 2461 |  420    WM(I+2) = WM(I+2)*CON
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 420 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2478:72:
      From worker 2:	
      From worker 2:	 2478 |  530      Y(I) = Y(I) + R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 530 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2489:72:
      From worker 2:	
      From worker 2:	 2489 |  540        WM(II+I) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 540 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2498:72:
      From worker 2:	
      From worker 2:	 2498 |  580    II = II + MEBAND
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 580 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2547:72:
      From worker 2:	
      From worker 2:	 2547 |  110    DFDP(I) = (FTEM(I) - SAVF(I))*FAC
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2553:72:
      From worker 2:	
      From worker 2:	 2553 |  210    DFDP(I) = 0.0D0
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2596:72:
      From worker 2:	
      From worker 2:	 2596 |  10     IC = IC*JJ
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2599:72:
      From worker 2:	
      From worker 2:	 2599 |  20     DKY(I) = C*YH(I,L)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2609:72:
      From worker 2:	
      From worker 2:	 2609 |  30       IC = IC*JJ
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2612:72:
      From worker 2:	
      From worker 2:	 2612 |  40       DKY(I) = C*YH(I,JP1) + S*DKY(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2617:72:
      From worker 2:	
      From worker 2:	 2617 |  60     DKY(I) = R*DKY(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 60 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2696:72:
      From worker 2:	
      From worker 2:	 2696 |  20     Y(I,2) = Y(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2719:72:
      From worker 2:	
      From worker 2:	 2719 |  40       Y(I,J) = YH(I,J,1) - EL0*YH(I,J,2) +
 HL0*Y(I,J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2731:72:
      From worker 2:	
      From worker 2:	 2731 |  50       ACOR(I,J) = (Y(I,J) - YH(I,J,1))*EL0
I
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 50 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2742:72:
      From worker 2:	
      From worker 2:	 2742 |  60       Y(I,J) = ACOR(I,J) - YH(I,J,LMAX)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 60 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2927:72:
      From worker 2:	
      From worker 2:	 2927 |  125    EL(I) = ELCO(I,NQ)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 125 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2948:72:
      From worker 2:	
      From worker 2:	 2948 |  155    EL(I) = ELCO(I,NQ)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 155 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2971:72:
      From worker 2:	
      From worker 2:	 2971 |         DO 180 I = 1,NYH
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: Shared DO termi
nation label 180 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2972:72:
      From worker 2:	
      From worker 2:	 2972 |  180      YH(I,J) = YH(I,J)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 180 at (1)
      From worker 2:	EXTER_BLEACHNG.f:2993:72:
      From worker 2:	
      From worker 2:	 2993 |  210      YH1(I) = YH1(I) + YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3005:72:
      From worker 2:	
      From worker 2:	 3005 |  230    Y(I) = YH(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 230 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3022:72:
      From worker 2:	
      From worker 2:	 3022 |  260    ACOR(I) = ZERO
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 260 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3031:72:
      From worker 2:	
      From worker 2:	 3031 |  290    Y(I) = SAVF(I) - ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 290 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3035:72:
      From worker 2:	
      From worker 2:	 3035 |  300    ACOR(I) = SAVF(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 300 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3043:72:
      From worker 2:	
      From worker 2:	 3043 |  360    Y(I) = H*SAVF(I) - (YH(I,2) + ACOR(I))
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 360 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3050:72:
      From worker 2:	
      From worker 2:	 3050 |  380    Y(I) = YH(I,1) + EL(1)*ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 380 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3084:72:
      From worker 2:	
      From worker 2:	 3084 |  440      YH1(I) = YH1(I) - YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 440 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3133:72:
      From worker 2:	
      From worker 2:	 3133 |         DO 470 I = 1,NYH
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: Shared DO termi
nation label 470 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3134:72:
      From worker 2:	
      From worker 2:	 3134 |  470      YH(I,J) = YH(I,J) + EL(J)*ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 470 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3140:72:
      From worker 2:	
      From worker 2:	 3140 |  490    YH(I,LMAX) = ACOR(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 490 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3157:72:
      From worker 2:	
      From worker 2:	 3157 |  510      YH1(I) = YH1(I) - YH1(I+NYH)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 510 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3180:72:
      From worker 2:	
      From worker 2:	 3180 |  530    SAVF(I) = ACOR(I) - YH(I,LMAX)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 530 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3216:72:
      From worker 2:	
      From worker 2:	 3216 |  600    YH(I,NEWQ+1) = ACOR(I)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 600 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3246:72:
      From worker 2:	
      From worker 2:	 3246 |  645    Y(I) = YH(I,1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 645 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3254:72:
      From worker 2:	
      From worker 2:	 3254 |  646    YH(I,2) = H*YH(I,2)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 646 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3256:72:
      From worker 2:	
      From worker 2:	 3256 |  650    YH(I,2) = H*SAVF(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 650 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3277:72:
      From worker 2:	
      From worker 2:	 3277 |  710    ACOR(I) = ACOR(I)*R
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 710 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3340:72:
      From worker 2:	
      From worker 2:	 3340 |  110      PC(I) = PC(I-1) + FNQM1*PC(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 110 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3349:72:
      From worker 2:	
      From worker 2:	 3349 |  120      XPIN = XPIN + TSIGN*PC(I)/REAL(I+1)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 120 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3354:72:
      From worker 2:	
      From worker 2:	 3354 |  130      ELCO(I+1,NQ) = RQ1FAC*PC(I)/REAL(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 130 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3377:72:
      From worker 2:	
      From worker 2:	 3377 |  210      PC(I) = PC(I-1) + FNQ*PC(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 210 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3381:72:
      From worker 2:	
      From worker 2:	 3381 |  220      ELCO(I,NQ) = PC(I)/PC(2)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 220 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3437:72:
      From worker 2:	
      From worker 2:	 3437 |  320    WM(I+2) = ONE/DI
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 320 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3439:72:
      From worker 2:	
      From worker 2:	 3439 |  340    X(I) = WM(I+2)*X(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 340 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3558:72:
      From worker 2:	
      From worker 2:	 3558 |  10     RSAV(I) = RODE1(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3561:72:
      From worker 2:	
      From worker 2:	 3561 |  20     RSAV(J) = RODE2(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3563:72:
      From worker 2:	
      From worker 2:	 3563 |  30     ISAV(I) = IODE1(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3566:72:
      From worker 2:	
      From worker 2:	 3566 |  40     ISAV(J) = IODE2(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3587:72:
      From worker 2:	
      From worker 2:	 3587 |  10     RODE1(I) = RSAV(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 10 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3590:72:
      From worker 2:	
      From worker 2:	 3590 |  20     RODE2(I) = RSAV(J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 20 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3592:72:
      From worker 2:	
      From worker 2:	 3592 |  30     IODE1(I) = ISAV(I)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 30 at (1)
      From worker 2:	EXTER_BLEACHNG.f:3595:72:
      From worker 2:	
      From worker 2:	 3595 |  40     IODE2(I) = ISAV(J)
      From worker 2:	      |                                               
                         1
      From worker 2:	Warning: Fortran 2018 deleted feature: DO termination 
statement which is not END DO or CONTINUE with label 40 at (1)
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
 OK Success 19.029s (first 19.071s, compile 0.000s, decode 0.831s)
  Ipopt              BQPGABIM                 OK Success 0.032s (first 0.03
3s, compile 0.000s, decode 0.107s)
  MadNLP             BQPGABIM                 OK Success 0.042s (first 0.04
2s, compile 0.000s, decode 0.102s)
  NLopt LD_LBFGS     BQPGABIM                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.103s)
  BFGS               BQPGABIM                      From worker 2:	┌ Warning
: Initial position cannot be on the boundary of the box. Moving elements to
 the interior.
      From worker 2:	│ Element indices affected: [1, 15, 42, 50]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1, 15, 42, 50]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.114s)
  LBFGS              BQPGABIM                      From worker 2:	┌ Warning
: Initial position cannot be on the boundary of the box. Moving elements to
 the interior.
      From worker 2:	│ Element indices affected: [1, 15, 42, 50]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1, 15, 42, 50]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.114s)
  NelderMead         BQPGABIM                      From worker 2:	┌ Warning
: Initial position cannot be on the boundary of the box. Moving elements to
 the interior.
      From worker 2:	│ Element indices affected: [1, 15, 42, 50]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	CUTEst solve failed for BQPGABIM with NelderMead: Argu
mentError: Could not compute finite initial mu for Fminbox, got: NaN. Pleas
e provide a finite mu0 value.
      From worker 2:	Stacktrace:
      From worker 2:	  [1] initial_mu(box::Optim.BoxBarrier{Vector{Float64}
, Vector{Float64}}, x::Vector{Float64}, g_x::Vector{Float64}, F::Fminbox{Ne
lderMead{Optim.AffineSimplexer, Optim.AdaptiveParameters}, Float64, Optim.v
ar"#Fminbox##0#Fminbox##1"})
      From worker 2:	    @ Optim ~/.julia/packages/Optim/z6105/src/multivar
iate/solvers/constrained/fminbox.jl:260
      From worker 2:	  [2] optimize(df::NLSolversBase.OnceDifferentiable{Fl
oat64, Vector{Float64}, Float64, Vector{Float64}}, l::Vector{Float64}, u::V
ector{Float64}, x0::Vector{Float64}, F::Fminbox{NelderMead{Optim.AffineSimp
lexer, Optim.AdaptiveParameters}, Float64, Optim.var"#Fminbox##0#Fminbox##1
"}, options::Optim.Options{Float64, OptimizationOptimJL.var"#_cb#_cb##1"{Op
timizationCache{Fminbox{NelderMead{Optim.AffineSimplexer, Optim.AdaptivePar
ameters}, Float64, Optim.var"#Fminbox##0#Fminbox##1"}, true, OptimizationFu
nction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, O
ptimizationBase.var"#grad#204"{SciMLBase.NullParameters, OptimizationFuncti
on{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, Optim
izationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationN
LPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels
.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME),
 Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, SciMLBase.FullSpecialize}}, Nothing, OptimizationBase.var"#
hess#206"{SciMLBase.NullParameters, OptimizationFunction{true, NoAD, Optimi
zationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"
#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"
{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstMod
el{Float64}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, No
thing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciML
Base.FullSpecialize}}, Nothing, OptimizationBase.var"#hv#208"{SciMLBase.Nul
lParameters, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#f#
2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Fl
oat64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}},
 Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciML
Base.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typ
eof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpeci
alize}, OptimizationBase.ReInitCache{Vector{Float64}, SciMLBase.NullParamet
ers}, Vector{Float64}, Vector{Float64}, Nothing, Nothing, ObjSense, Bool, O
ptimizationBase.NullCallback, Nothing, OptimizationVerbosity{true}, Nothing
}, NelderMead{Optim.AffineSimplexer, Optim.AdaptiveParameters}, Base.RefVal
ue{Int64}}})
      From worker 2:	    @ Optim ~/.julia/packages/Optim/z6105/src/multivar
iate/solvers/constrained/fminbox.jl:479
      From worker 2:	  [3] __solve(cache::OptimizationCache{Fminbox{NelderM
ead{Optim.AffineSimplexer, Optim.AdaptiveParameters}, Float64, Optim.var"#F
minbox##0#Fminbox##1"}, true, OptimizationFunction{true, NoAD, Optimization
NLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationBase.var"#grad#204"{
SciMLBase.NullParameters, OptimizationFunction{true, NoAD, OptimizationNLPM
odels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{C
UTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstMod
el{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64
}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing,
 typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullS
pecialize}}, Nothing, OptimizationBase.var"#hess#206"{SciMLBase.NullParamet
ers, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEs
tModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}},
 Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing
, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing,
 Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEF
AULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothin
g, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing,
 OptimizationBase.var"#hv#208"{SciMLBase.NullParameters, OptimizationFuncti
on{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, Optim
izationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationN
LPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels
.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME),
 Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, SciMLBase.FullSpecialize}}, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_
NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, Nothing, SciMLBase.FullSpecialize}, OptimizationBase.ReInit
Cache{Vector{Float64}, SciMLBase.NullParameters}, Vector{Float64}, Vector{F
loat64}, Nothing, Nothing, ObjSense, Bool, OptimizationBase.NullCallback, N
othing, OptimizationVerbosity{true}, Nothing})
      From worker 2:	    @ OptimizationOptimJL ~/.julia/packages/Optimizati
onOptimJL/b2I2H/src/OptimizationOptimJL.jl:405
      From worker 2:	  [4] solve!(cache::OptimizationCache{Fminbox{NelderMe
ad{Optim.AffineSimplexer, Optim.AdaptiveParameters}, Float64, Optim.var"#Fm
inbox##0#Fminbox##1"}, true, OptimizationFunction{true, NoAD, OptimizationN
LPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationBase.var"#grad#204"{S
ciMLBase.NullParameters, OptimizationFunction{true, NoAD, OptimizationNLPMo
dels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CU
TEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstMode
l{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}
}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, 
typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSp
ecialize}}, Nothing, OptimizationBase.var"#hess#206"{SciMLBase.NullParamete
rs, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEst
Model{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, 
Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing,
 OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFA
ULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing, 
OptimizationBase.var"#hv#208"{SciMLBase.NullParameters, OptimizationFunctio
n{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, Optimi
zationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNL
PModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.
var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, SciMLBase.FullSpecialize}}, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_N
O_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, SciMLBase.FullSpecialize}, OptimizationBase.ReInitC
ache{Vector{Float64}, SciMLBase.NullParameters}, Vector{Float64}, Vector{Fl
oat64}, Nothing, Nothing, ObjSense, Bool, OptimizationBase.NullCallback, No
thing, OptimizationVerbosity{true}, Nothing})
      From worker 2:	    @ OptimizationBase ~/.julia/packages/OptimizationB
ase/8JO8r/src/solve.jl:255
      From worker 2:	  [5] #solve_call#9
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:301 [inlined]
      From worker 2:	  [6] solve_call
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:288 [inlined]
      From worker 2:	  [7] #solve_up#8
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:284 [inlined]
      From worker 2:	  [8] solve_up
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:275 [inlined]
      From worker 2:	  [9] #solve#2
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:76 [inlined]
      From worker 2:	 [10] solve_once(prob::OptimizationProblem{true, Optim
izationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Flo
at64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, 
OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, Optimiza
tionNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSER
VED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, Vector{Float64}, Sc
iMLBase.NullParameters, Vector{Float64}, Vector{Float64}, Nothing, Nothing,
 Nothing, ObjSense, Nothing, @Kwargs{}}, solver_name::String; maxtime::Floa
t64)
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:484
      From worker 2:	 [11] (::var"#39#40"{Float64, String})()
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:654
      From worker 2:	 [12] with_logstate(f::var"#39#40"{Float64, String}, l
ogstate::Base.CoreLogging.LogState)
      From worker 2:	    @ Base.CoreLogging ./logging/logging.jl:542
      From worker 2:	 [13] with_logger
      From worker 2:	    @ ./logging/logging.jl:653 [inlined]
      From worker 2:	 [14] run_single_solve(problem_name::String, solver_na
me::String; maxtime::Float64)
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:653
      From worker 2:	 [15] top-level scope
      From worker 2:	    @ none:1
      From worker 2:	 [16] eval(m::Module, e::Any)
      From worker 2:	    @ Core ./boot.jl:489
      From worker 2:	 [17] (::Distributed.var"#handle_msg##4#handle_msg##5"
{Distributed.CallMsg{:call_fetch}})()
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:287
      From worker 2:	 [18] run_work_thunk(thunk::Distributed.var"#handle_ms
g##4#handle_msg##5"{Distributed.CallMsg{:call_fetch}}, print_error::Bool)
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:70
      From worker 2:	 [19] (::Distributed.var"#handle_msg##2#handle_msg##3"
{Distributed.CallMsg{:call_fetch}, Distributed.MsgHeader, Sockets.TCPSocket
})()
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:287
 FAILED FAILED 0.010s (first 0.000s, compile 0.000s, decode 0.131s)
  LBFGSB             BQPGABIM                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.106s)
  NLopt AUGLAG (LD_LBFGS) BQPGABIM                 OK Success 0.000s (first
 0.000s, compile 0.000s, decode 0.102s)
  NLopt LD_SLSQP     BQPGABIM                 OK Success 0.006s (first 0.00
6s, compile 0.000s, decode 0.103s)
  NLopt LN_BOBYQA    BQPGABIM                 OK MaxIters 0.054s (first 0.0
55s, compile 0.000s, decode 0.115s)
  ConjugateGradient  BQPGABIM                      From worker 2:	┌ Warning
: Initial position cannot be on the boundary of the box. Moving elements to
 the interior.
      From worker 2:	│ Element indices affected: [1, 15, 42, 50]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1, 15, 42, 50]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.106s)
  IPNewton           BQPGABIM                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
 OK Success 0.003s (first 0.008s, compile 0.000s, decode 0.119s)
  Ipopt              CHEBYQAD                 OK MaxIters 2.685s (first 2.6
99s, compile 0.000s, decode 0.161s)
  MadNLP             CHEBYQAD                 OK MaxIters 3.687s (first 3.7
72s, compile 0.000s, decode 0.146s)
  NLopt LD_LBFGS     CHEBYQAD                 OK Success 0.171s (first 0.17
2s, compile 0.000s, decode 0.143s)
  BFGS               CHEBYQAD                 OK Success 0.539s (first 0.53
2s, compile 0.000s, decode 0.145s)
  LBFGS              CHEBYQAD                 OK Success 15.453s (first 15.
477s, compile 0.000s, decode 0.151s)
  NelderMead         CHEBYQAD                 OK Success 0.032s (first 0.03
2s, compile 0.000s, decode 0.144s)
  LBFGSB             CHEBYQAD                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Warning: Verbosity toggle: singularity_at_bounds 
      From worker 2:	│  LBFGSB encountered Inf/NaN values during optimizati
on (likely due to function singularity at bounds). The solution has not mov
ed from the initial point. Consider using bounds that exclude singularities
.
      From worker 2:	└ @ OptimizationLBFGSB ~/.julia/packages/OptimizationL
BFGSB/Joheo/src/OptimizationLBFGSB.jl:278
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Warning: Verbosity toggle: singularity_at_bounds 
      From worker 2:	│  LBFGSB encountered Inf/NaN values during optimizati
on (likely due to function singularity at bounds). The solution has not mov
ed from the initial point. Consider using bounds that exclude singularities
.
      From worker 2:	└ @ OptimizationLBFGSB ~/.julia/packages/OptimizationL
BFGSB/Joheo/src/OptimizationLBFGSB.jl:278
 OK Failure 0.002s (first 0.002s, compile 0.000s, decode 0.140s)
  NLopt AUGLAG (LD_LBFGS) CHEBYQAD                 OK Success 0.438s (first
 0.438s, compile 0.000s, decode 0.149s)
  NLopt LD_SLSQP     CHEBYQAD                 OK Success 0.538s (first 0.54
0s, compile 0.000s, decode 0.142s)
  NLopt LN_BOBYQA    CHEBYQAD                 OK MaxIters 0.340s (first 0.3
41s, compile 0.000s, decode 0.152s)
  ConjugateGradient  CHEBYQAD                 OK Success 2.931s (first 2.92
4s, compile 0.000s, decode 0.146s)
  IPNewton           CHEBYQAD                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
 OK Success 0.716s (first 0.716s, compile 0.000s, decode 0.150s)
  Ipopt              DECONVB                  OK MaxIters 0.472s (first 0.5
05s, compile 0.000s, decode 0.116s)
  MadNLP             DECONVB                  OK Infeasible 0.190s (first 0
.195s, compile 0.000s, decode 0.109s)
  NLopt LD_LBFGS     DECONVB                  OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.110s)
  BFGS               DECONVB                       From worker 2:	┌ Warning
: Initial position cannot be on the boundary of the box. Moving elements to
 the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8, 9
, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 2
8, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 
47, 48, 49, 50, 51, 52, 58]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	CUTEst solve failed for DECONVB with BFGS: ArgumentErr
or: Could not compute finite initial mu for Fminbox, got: NaN. Please provi
de a finite mu0 value.
      From worker 2:	Stacktrace:
      From worker 2:	  [1] initial_mu(box::Optim.BoxBarrier{Vector{Float64}
, Vector{Float64}}, x::Vector{Float64}, g_x::Vector{Float64}, F::Fminbox{BF
GS{LineSearches.InitialStatic{Float64}, LineSearches.HagerZhang{Float64, Ba
se.RefValue{Bool}}, Nothing, Nothing, Optim.Flat}, Float64, Optim.var"#Fmin
box##0#Fminbox##1"})
      From worker 2:	    @ Optim ~/.julia/packages/Optim/z6105/src/multivar
iate/solvers/constrained/fminbox.jl:260
      From worker 2:	  [2] optimize(df::NLSolversBase.OnceDifferentiable{Fl
oat64, Vector{Float64}, Float64, Vector{Float64}}, l::Vector{Float64}, u::V
ector{Float64}, x0::Vector{Float64}, F::Fminbox{BFGS{LineSearches.InitialSt
atic{Float64}, LineSearches.HagerZhang{Float64, Base.RefValue{Bool}}, Nothi
ng, Nothing, Optim.Flat}, Float64, Optim.var"#Fminbox##0#Fminbox##1"}, opti
ons::Optim.Options{Float64, OptimizationOptimJL.var"#_cb#_cb##1"{Optimizati
onCache{Fminbox{BFGS{LineSearches.InitialStatic{Float64}, LineSearches.Hage
rZhang{Float64, Base.RefValue{Bool}}, Nothing, Nothing, Optim.Flat}, Float6
4, Optim.var"#Fminbox##0#Fminbox##1"}, true, OptimizationFunction{true, NoA
D, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationBase.
var"#grad#204"{SciMLBase.NullParameters, OptimizationFunction{true, NoAD, O
ptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels
.var"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#he
ss#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTE
stModel{Float64}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothin
g, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, 
SciMLBase.FullSpecialize}}, Nothing, OptimizationBase.var"#hess#206"{SciMLB
ase.NullParameters, OptimizationFunction{true, NoAD, OptimizationNLPModels.
var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstM
odel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Flo
at64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, No
thing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeo
f(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecial
ize}}, Nothing, OptimizationBase.var"#hv#208"{SciMLBase.NullParameters, Opt
imizationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{F
loat64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing
, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, Optimi
zationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBS
ERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DE
FAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, Optimiza
tionBase.ReInitCache{Vector{Float64}, SciMLBase.NullParameters}, Vector{Flo
at64}, Vector{Float64}, Nothing, Nothing, ObjSense, Bool, OptimizationBase.
NullCallback, Nothing, OptimizationVerbosity{true}, Nothing}, BFGS{LineSear
ches.InitialStatic{Float64}, LineSearches.HagerZhang{Float64, Base.RefValue
{Bool}}, Nothing, Nothing, Optim.Flat}, Base.RefValue{Int64}}})
      From worker 2:	    @ Optim ~/.julia/packages/Optim/z6105/src/multivar
iate/solvers/constrained/fminbox.jl:479
      From worker 2:	  [3] __solve(cache::OptimizationCache{Fminbox{BFGS{Li
neSearches.InitialStatic{Float64}, LineSearches.HagerZhang{Float64, Base.Re
fValue{Bool}}, Nothing, Nothing, Optim.Flat}, Float64, Optim.var"#Fminbox##
0#Fminbox##1"}, true, OptimizationFunction{true, NoAD, OptimizationNLPModel
s.var"#f#2"{CUTEstModel{Float64}}, OptimizationBase.var"#grad#204"{SciMLBas
e.NullParameters, OptimizationFunction{true, NoAD, OptimizationNLPModels.va
r"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstMod
el{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float
64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Noth
ing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(
SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecializ
e}}, Nothing, OptimizationBase.var"#hess#206"{SciMLBase.NullParameters, Opt
imizationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{F
loat64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing
, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, Optimi
zationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBS
ERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing, Optimiz
ationBase.var"#hv#208"{SciMLBase.NullParameters, OptimizationFunction{true,
 NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationN
LPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels
.var"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hv
#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, N
othing, SciMLBase.FullSpecialize}}, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME)
, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, N
othing, Nothing, SciMLBase.FullSpecialize}, OptimizationBase.ReInitCache{Ve
ctor{Float64}, SciMLBase.NullParameters}, Vector{Float64}, Vector{Float64},
 Nothing, Nothing, ObjSense, Bool, OptimizationBase.NullCallback, Nothing, 
OptimizationVerbosity{true}, Nothing})
      From worker 2:	    @ OptimizationOptimJL ~/.julia/packages/Optimizati
onOptimJL/b2I2H/src/OptimizationOptimJL.jl:405
      From worker 2:	  [4] solve!
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:255 [inlined]
      From worker 2:	  [5] #solve_call#9
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:301 [inlined]
      From worker 2:	  [6] solve_call
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:288 [inlined]
      From worker 2:	  [7] #solve_up#8
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:284 [inlined]
      From worker 2:	  [8] solve_up
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:275 [inlined]
      From worker 2:	  [9] #solve#2
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:76 [inlined]
      From worker 2:	 [10] solve_once(prob::OptimizationProblem{true, Optim
izationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Flo
at64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, 
OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, Optimiza
tionNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSER
VED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, Vector{Float64}, Sc
iMLBase.NullParameters, Vector{Float64}, Vector{Float64}, Nothing, Nothing,
 Nothing, ObjSense, Nothing, @Kwargs{}}, solver_name::String; maxtime::Floa
t64)
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:484
      From worker 2:	 [11] (::var"#39#40"{Float64, String})()
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:654
      From worker 2:	 [12] with_logstate(f::var"#39#40"{Float64, String}, l
ogstate::Base.CoreLogging.LogState)
      From worker 2:	    @ Base.CoreLogging ./logging/logging.jl:542
      From worker 2:	 [13] with_logger
      From worker 2:	    @ ./logging/logging.jl:653 [inlined]
      From worker 2:	 [14] run_single_solve(problem_name::String, solver_na
me::String; maxtime::Float64)
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:653
      From worker 2:	 [15] top-level scope
      From worker 2:	    @ none:1
      From worker 2:	 [16] eval(m::Module, e::Any)
      From worker 2:	    @ Core ./boot.jl:489
      From worker 2:	 [17] (::Distributed.var"#handle_msg##4#handle_msg##5"
{Distributed.CallMsg{:call_fetch}})()
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:287
      From worker 2:	 [18] run_work_thunk(thunk::Distributed.var"#handle_ms
g##4#handle_msg##5"{Distributed.CallMsg{:call_fetch}}, print_error::Bool)
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:70
      From worker 2:	 [19] (::Distributed.var"#handle_msg##2#handle_msg##3"
{Distributed.CallMsg{:call_fetch}, Distributed.MsgHeader, Sockets.TCPSocket
})()
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:287
 FAILED FAILED 0.010s (first 0.000s, compile 0.000s, decode 0.117s)
  LBFGS              DECONVB                       From worker 2:	┌ Warning
: Initial position cannot be on the boundary of the box. Moving elements to
 the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8, 9
, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 2
8, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 
47, 48, 49, 50, 51, 52, 58]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	CUTEst solve failed for DECONVB with LBFGS: ArgumentEr
ror: Could not compute finite initial mu for Fminbox, got: NaN. Please prov
ide a finite mu0 value.
      From worker 2:	Stacktrace:
      From worker 2:	  [1] initial_mu(box::Optim.BoxBarrier{Vector{Float64}
, Vector{Float64}}, x::Vector{Float64}, g_x::Vector{Float64}, F::Fminbox{LB
FGS{Nothing, LineSearches.InitialStatic{Float64}, LineSearches.HagerZhang{F
loat64, Base.RefValue{Bool}}, Returns{Nothing}}, Float64, Optim.var"#Fminbo
x##0#Fminbox##1"})
      From worker 2:	    @ Optim ~/.julia/packages/Optim/z6105/src/multivar
iate/solvers/constrained/fminbox.jl:260
      From worker 2:	  [2] optimize(df::NLSolversBase.OnceDifferentiable{Fl
oat64, Vector{Float64}, Float64, Vector{Float64}}, l::Vector{Float64}, u::V
ector{Float64}, x0::Vector{Float64}, F::Fminbox{LBFGS{Nothing, LineSearches
.InitialStatic{Float64}, LineSearches.HagerZhang{Float64, Base.RefValue{Boo
l}}, Returns{Nothing}}, Float64, Optim.var"#Fminbox##0#Fminbox##1"}, option
s::Optim.Options{Float64, OptimizationOptimJL.var"#_cb#_cb##1"{Optimization
Cache{Fminbox{LBFGS{Nothing, LineSearches.InitialStatic{Float64}, LineSearc
hes.HagerZhang{Float64, Base.RefValue{Bool}}, Returns{Nothing}}, Float64, O
ptim.var"#Fminbox##0#Fminbox##1"}, true, OptimizationFunction{true, NoAD, O
ptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationBase.var"
#grad#204"{SciMLBase.NullParameters, OptimizationFunction{true, NoAD, Optim
izationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var
"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4
"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstMo
del{Float64}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothin
g, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, N
othing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciM
LBase.FullSpecialize}}, Nothing, OptimizationBase.var"#hess#206"{SciMLBase.
NullParameters, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"
#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel
{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64
}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothin
g, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(Sc
iMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}
}, Nothing, OptimizationBase.var"#hv#208"{SciMLBase.NullParameters, Optimiz
ationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float
64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, Op
timizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, Optimizati
onNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, No
thing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVE
D_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, 
Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing, Nothing, No
thing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAUL
T_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, Optimization
Base.ReInitCache{Vector{Float64}, SciMLBase.NullParameters}, Vector{Float64
}, Vector{Float64}, Nothing, Nothing, ObjSense, Bool, OptimizationBase.Null
Callback, Nothing, OptimizationVerbosity{true}, Nothing}, LBFGS{Nothing, Li
neSearches.InitialStatic{Float64}, LineSearches.HagerZhang{Float64, Base.Re
fValue{Bool}}, Returns{Nothing}}, Base.RefValue{Int64}}})
      From worker 2:	    @ Optim ~/.julia/packages/Optim/z6105/src/multivar
iate/solvers/constrained/fminbox.jl:479
      From worker 2:	  [3] __solve(cache::OptimizationCache{Fminbox{LBFGS{N
othing, LineSearches.InitialStatic{Float64}, LineSearches.HagerZhang{Float6
4, Base.RefValue{Bool}}, Returns{Nothing}}, Float64, Optim.var"#Fminbox##0#
Fminbox##1"}, true, OptimizationFunction{true, NoAD, OptimizationNLPModels.
var"#f#2"{CUTEstModel{Float64}}, OptimizationBase.var"#grad#204"{SciMLBase.
NullParameters, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"
#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel
{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64
}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothin
g, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(Sc
iMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}
}, Nothing, OptimizationBase.var"#hess#206"{SciMLBase.NullParameters, Optim
izationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Flo
at64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, 
OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, Optimiza
tionNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSER
VED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing, Optimizat
ionBase.var"#hv#208"{SciMLBase.NullParameters, OptimizationFunction{true, N
oAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLP
Models.var"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.v
ar"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5
"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, SciMLBase.FullSpecialize}}, Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, SciMLBase.FullSpecialize}, OptimizationBase.ReInitCache{Vect
or{Float64}, SciMLBase.NullParameters}, Vector{Float64}, Vector{Float64}, N
othing, Nothing, ObjSense, Bool, OptimizationBase.NullCallback, Nothing, Op
timizationVerbosity{true}, Nothing})
      From worker 2:	    @ OptimizationOptimJL ~/.julia/packages/Optimizati
onOptimJL/b2I2H/src/OptimizationOptimJL.jl:405
      From worker 2:	  [4] solve!(cache::OptimizationCache{Fminbox{LBFGS{No
thing, LineSearches.InitialStatic{Float64}, LineSearches.HagerZhang{Float64
, Base.RefValue{Bool}}, Returns{Nothing}}, Float64, Optim.var"#Fminbox##0#F
minbox##1"}, true, OptimizationFunction{true, NoAD, OptimizationNLPModels.v
ar"#f#2"{CUTEstModel{Float64}}, OptimizationBase.var"#grad#204"{SciMLBase.N
ullParameters, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#
f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{
Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}
}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(Sci
MLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}
, Nothing, OptimizationBase.var"#hess#206"{SciMLBase.NullParameters, Optimi
zationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Floa
t64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, O
ptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, Optimizat
ionNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, N
othing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERV
ED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing,
 Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing, Optimizati
onBase.var"#hv#208"{SciMLBase.NullParameters, OptimizationFunction{true, No
AD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPM
odels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.va
r"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"
{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothin
g, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, N
othing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Noth
ing, SciMLBase.FullSpecialize}}, Nothing, Nothing, Nothing, Nothing, Nothin
g, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), N
othing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Noth
ing, Nothing, SciMLBase.FullSpecialize}, OptimizationBase.ReInitCache{Vecto
r{Float64}, SciMLBase.NullParameters}, Vector{Float64}, Vector{Float64}, No
thing, Nothing, ObjSense, Bool, OptimizationBase.NullCallback, Nothing, Opt
imizationVerbosity{true}, Nothing})
      From worker 2:	    @ OptimizationBase ~/.julia/packages/OptimizationB
ase/8JO8r/src/solve.jl:255
      From worker 2:	  [5] #solve_call#9
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:301 [inlined]
      From worker 2:	  [6] solve_call
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:288 [inlined]
      From worker 2:	  [7] #solve_up#8
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:284 [inlined]
      From worker 2:	  [8] solve_up
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:275 [inlined]
      From worker 2:	  [9] #solve#2
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:76 [inlined]
      From worker 2:	 [10] solve_once(prob::OptimizationProblem{true, Optim
izationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Flo
at64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, 
OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, Optimiza
tionNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSER
VED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, Vector{Float64}, Sc
iMLBase.NullParameters, Vector{Float64}, Vector{Float64}, Nothing, Nothing,
 Nothing, ObjSense, Nothing, @Kwargs{}}, solver_name::String; maxtime::Floa
t64)
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:484
      From worker 2:	 [11] (::var"#39#40"{Float64, String})()
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:654
      From worker 2:	 [12] with_logstate(f::var"#39#40"{Float64, String}, l
ogstate::Base.CoreLogging.LogState)
      From worker 2:	    @ Base.CoreLogging ./logging/logging.jl:542
      From worker 2:	 [13] with_logger
      From worker 2:	    @ ./logging/logging.jl:653 [inlined]
      From worker 2:	 [14] run_single_solve(problem_name::String, solver_na
me::String; maxtime::Float64)
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:653
      From worker 2:	 [15] top-level scope
      From worker 2:	    @ none:1
      From worker 2:	 [16] eval(m::Module, e::Any)
      From worker 2:	    @ Core ./boot.jl:489
      From worker 2:	 [17] (::Distributed.var"#handle_msg##4#handle_msg##5"
{Distributed.CallMsg{:call_fetch}})()
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:287
      From worker 2:	 [18] run_work_thunk(thunk::Distributed.var"#handle_ms
g##4#handle_msg##5"{Distributed.CallMsg{:call_fetch}}, print_error::Bool)
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:70
      From worker 2:	 [19] (::Distributed.var"#handle_msg##2#handle_msg##3"
{Distributed.CallMsg{:call_fetch}, Distributed.MsgHeader, Sockets.TCPSocket
})()
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:287
 FAILED FAILED 0.011s (first 0.000s, compile 0.000s, decode 0.131s)
  NelderMead         DECONVB                       From worker 2:	┌ Warning
: Initial position cannot be on the boundary of the box. Moving elements to
 the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8, 9
, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 2
8, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 
47, 48, 49, 50, 51, 52, 58]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	CUTEst solve failed for DECONVB with NelderMead: Argum
entError: Could not compute finite initial mu for Fminbox, got: NaN. Please
 provide a finite mu0 value.
      From worker 2:	Stacktrace:
      From worker 2:	  [1] initial_mu(box::Optim.BoxBarrier{Vector{Float64}
, Vector{Float64}}, x::Vector{Float64}, g_x::Vector{Float64}, F::Fminbox{Ne
lderMead{Optim.AffineSimplexer, Optim.AdaptiveParameters}, Float64, Optim.v
ar"#Fminbox##0#Fminbox##1"})
      From worker 2:	    @ Optim ~/.julia/packages/Optim/z6105/src/multivar
iate/solvers/constrained/fminbox.jl:260
      From worker 2:	  [2] optimize(df::NLSolversBase.OnceDifferentiable{Fl
oat64, Vector{Float64}, Float64, Vector{Float64}}, l::Vector{Float64}, u::V
ector{Float64}, x0::Vector{Float64}, F::Fminbox{NelderMead{Optim.AffineSimp
lexer, Optim.AdaptiveParameters}, Float64, Optim.var"#Fminbox##0#Fminbox##1
"}, options::Optim.Options{Float64, OptimizationOptimJL.var"#_cb#_cb##1"{Op
timizationCache{Fminbox{NelderMead{Optim.AffineSimplexer, Optim.AdaptivePar
ameters}, Float64, Optim.var"#Fminbox##0#Fminbox##1"}, true, OptimizationFu
nction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, O
ptimizationBase.var"#grad#204"{SciMLBase.NullParameters, OptimizationFuncti
on{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, Optim
izationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationN
LPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels
.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME),
 Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, SciMLBase.FullSpecialize}}, Nothing, OptimizationBase.var"#
hess#206"{SciMLBase.NullParameters, OptimizationFunction{true, NoAD, Optimi
zationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"
#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"
{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstMod
el{Float64}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, No
thing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciML
Base.FullSpecialize}}, Nothing, OptimizationBase.var"#hv#208"{SciMLBase.Nul
lParameters, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#f#
2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Fl
oat64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}},
 Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciML
Base.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typ
eof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpeci
alize}, OptimizationBase.ReInitCache{Vector{Float64}, SciMLBase.NullParamet
ers}, Vector{Float64}, Vector{Float64}, Nothing, Nothing, ObjSense, Bool, O
ptimizationBase.NullCallback, Nothing, OptimizationVerbosity{true}, Nothing
}, NelderMead{Optim.AffineSimplexer, Optim.AdaptiveParameters}, Base.RefVal
ue{Int64}}})
      From worker 2:	    @ Optim ~/.julia/packages/Optim/z6105/src/multivar
iate/solvers/constrained/fminbox.jl:479
      From worker 2:	  [3] __solve(cache::OptimizationCache{Fminbox{NelderM
ead{Optim.AffineSimplexer, Optim.AdaptiveParameters}, Float64, Optim.var"#F
minbox##0#Fminbox##1"}, true, OptimizationFunction{true, NoAD, Optimization
NLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationBase.var"#grad#204"{
SciMLBase.NullParameters, OptimizationFunction{true, NoAD, OptimizationNLPM
odels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{C
UTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstMod
el{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64
}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing,
 typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullS
pecialize}}, Nothing, OptimizationBase.var"#hess#206"{SciMLBase.NullParamet
ers, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEs
tModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}},
 Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing
, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing,
 Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEF
AULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothin
g, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing,
 OptimizationBase.var"#hv#208"{SciMLBase.NullParameters, OptimizationFuncti
on{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, Optim
izationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationN
LPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels
.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME),
 Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, SciMLBase.FullSpecialize}}, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_
NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, Nothing, SciMLBase.FullSpecialize}, OptimizationBase.ReInit
Cache{Vector{Float64}, SciMLBase.NullParameters}, Vector{Float64}, Vector{F
loat64}, Nothing, Nothing, ObjSense, Bool, OptimizationBase.NullCallback, N
othing, OptimizationVerbosity{true}, Nothing})
      From worker 2:	    @ OptimizationOptimJL ~/.julia/packages/Optimizati
onOptimJL/b2I2H/src/OptimizationOptimJL.jl:405
      From worker 2:	  [4] solve!(cache::OptimizationCache{Fminbox{NelderMe
ad{Optim.AffineSimplexer, Optim.AdaptiveParameters}, Float64, Optim.var"#Fm
inbox##0#Fminbox##1"}, true, OptimizationFunction{true, NoAD, OptimizationN
LPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationBase.var"#grad#204"{S
ciMLBase.NullParameters, OptimizationFunction{true, NoAD, OptimizationNLPMo
dels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CU
TEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstMode
l{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}
}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, 
typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSp
ecialize}}, Nothing, OptimizationBase.var"#hess#206"{SciMLBase.NullParamete
rs, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEst
Model{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, 
Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing,
 OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFA
ULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing, 
OptimizationBase.var"#hv#208"{SciMLBase.NullParameters, OptimizationFunctio
n{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, Optimi
zationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNL
PModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.
var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, SciMLBase.FullSpecialize}}, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_N
O_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, SciMLBase.FullSpecialize}, OptimizationBase.ReInitC
ache{Vector{Float64}, SciMLBase.NullParameters}, Vector{Float64}, Vector{Fl
oat64}, Nothing, Nothing, ObjSense, Bool, OptimizationBase.NullCallback, No
thing, OptimizationVerbosity{true}, Nothing})
      From worker 2:	    @ OptimizationBase ~/.julia/packages/OptimizationB
ase/8JO8r/src/solve.jl:255
      From worker 2:	  [5] #solve_call#9
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:301 [inlined]
      From worker 2:	  [6] solve_call
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:288 [inlined]
      From worker 2:	  [7] #solve_up#8
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:284 [inlined]
      From worker 2:	  [8] solve_up
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:275 [inlined]
      From worker 2:	  [9] #solve#2
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:76 [inlined]
      From worker 2:	 [10] solve_once(prob::OptimizationProblem{true, Optim
izationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Flo
at64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, 
OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, Optimiza
tionNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSER
VED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, Vector{Float64}, Sc
iMLBase.NullParameters, Vector{Float64}, Vector{Float64}, Nothing, Nothing,
 Nothing, ObjSense, Nothing, @Kwargs{}}, solver_name::String; maxtime::Floa
t64)
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:484
      From worker 2:	 [11] (::var"#39#40"{Float64, String})()
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:654
      From worker 2:	 [12] with_logstate(f::var"#39#40"{Float64, String}, l
ogstate::Base.CoreLogging.LogState)
      From worker 2:	    @ Base.CoreLogging ./logging/logging.jl:542
      From worker 2:	 [13] with_logger
      From worker 2:	    @ ./logging/logging.jl:653 [inlined]
      From worker 2:	 [14] run_single_solve(problem_name::String, solver_na
me::String; maxtime::Float64)
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:653
      From worker 2:	 [15] top-level scope
      From worker 2:	    @ none:1
      From worker 2:	 [16] eval(m::Module, e::Any)
      From worker 2:	    @ Core ./boot.jl:489
      From worker 2:	 [17] (::Distributed.var"#handle_msg##4#handle_msg##5"
{Distributed.CallMsg{:call_fetch}})()
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:287
      From worker 2:	 [18] run_work_thunk(thunk::Distributed.var"#handle_ms
g##4#handle_msg##5"{Distributed.CallMsg{:call_fetch}}, print_error::Bool)
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:70
      From worker 2:	 [19] (::Distributed.var"#handle_msg##2#handle_msg##3"
{Distributed.CallMsg{:call_fetch}, Distributed.MsgHeader, Sockets.TCPSocket
})()
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:287
 FAILED FAILED 0.009s (first 0.000s, compile 0.000s, decode 0.110s)
  LBFGSB             DECONVB                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.135s)
  NLopt AUGLAG (LD_LBFGS) DECONVB                  OK Success 0.001s (first
 0.001s, compile 0.000s, decode 0.113s)
  NLopt LD_SLSQP     DECONVB                  OK Success 0.020s (first 0.02
2s, compile 0.000s, decode 0.126s)
  NLopt LN_BOBYQA    DECONVB                  OK MaxIters 0.067s (first 0.0
69s, compile 0.000s, decode 0.142s)
  ConjugateGradient  DECONVB                       From worker 2:	┌ Warning
: Initial position cannot be on the boundary of the box. Moving elements to
 the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8, 9
, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 2
8, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 
47, 48, 49, 50, 51, 52, 58]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	CUTEst solve failed for DECONVB with ConjugateGradient
: ArgumentError: Could not compute finite initial mu for Fminbox, got: NaN.
 Please provide a finite mu0 value.
      From worker 2:	Stacktrace:
      From worker 2:	  [1] initial_mu(box::Optim.BoxBarrier{Vector{Float64}
, Vector{Float64}}, x::Vector{Float64}, g_x::Vector{Float64}, F::Fminbox{Co
njugateGradient{Float64, Nothing, Returns{Nothing}, LineSearches.InitialHag
erZhang{Float64}, LineSearches.HagerZhang{Float64, Base.RefValue{Bool}}}, F
loat64, Optim.var"#Fminbox##0#Fminbox##1"})
      From worker 2:	    @ Optim ~/.julia/packages/Optim/z6105/src/multivar
iate/solvers/constrained/fminbox.jl:260
      From worker 2:	  [2] optimize(df::NLSolversBase.OnceDifferentiable{Fl
oat64, Vector{Float64}, Float64, Vector{Float64}}, l::Vector{Float64}, u::V
ector{Float64}, x0::Vector{Float64}, F::Fminbox{ConjugateGradient{Float64, 
Nothing, Returns{Nothing}, LineSearches.InitialHagerZhang{Float64}, LineSea
rches.HagerZhang{Float64, Base.RefValue{Bool}}}, Float64, Optim.var"#Fminbo
x##0#Fminbox##1"}, options::Optim.Options{Float64, OptimizationOptimJL.var"
#_cb#_cb##1"{OptimizationCache{Fminbox{ConjugateGradient{Float64, Nothing, 
Returns{Nothing}, LineSearches.InitialHagerZhang{Float64}, LineSearches.Hag
erZhang{Float64, Base.RefValue{Bool}}}, Float64, Optim.var"#Fminbox##0#Fmin
box##1"}, true, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"
#f#2"{CUTEstModel{Float64}}, OptimizationBase.var"#grad#204"{SciMLBase.Null
Parameters, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#f#2
"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Flo
at64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, 
Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, N
othing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLB
ase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing,
 Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, N
othing, OptimizationBase.var"#hess#206"{SciMLBase.NullParameters, Optimizat
ionFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64
}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, Opti
mizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, Optimization
NLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_
NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing, OptimizationB
ase.var"#hv#208"{SciMLBase.NullParameters, OptimizationFunction{true, NoAD,
 OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPMode
ls.var"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#
hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CU
TEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, 
Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Noth
ing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, SciMLBase.FullSpecialize}}, Nothing, Nothing, Nothing, Nothing, Nothing, 
Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Noth
ing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, SciMLBase.FullSpecialize}, OptimizationBase.ReInitCache{Vector{F
loat64}, SciMLBase.NullParameters}, Vector{Float64}, Vector{Float64}, Nothi
ng, Nothing, ObjSense, Bool, OptimizationBase.NullCallback, Nothing, Optimi
zationVerbosity{true}, Nothing}, ConjugateGradient{Float64, Nothing, Return
s{Nothing}, LineSearches.InitialHagerZhang{Float64}, LineSearches.HagerZhan
g{Float64, Base.RefValue{Bool}}}, Base.RefValue{Int64}}})
      From worker 2:	    @ Optim ~/.julia/packages/Optim/z6105/src/multivar
iate/solvers/constrained/fminbox.jl:479
      From worker 2:	  [3] __solve(cache::OptimizationCache{Fminbox{Conjuga
teGradient{Float64, Nothing, Returns{Nothing}, LineSearches.InitialHagerZha
ng{Float64}, LineSearches.HagerZhang{Float64, Base.RefValue{Bool}}}, Float6
4, Optim.var"#Fminbox##0#Fminbox##1"}, true, OptimizationFunction{true, NoA
D, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationBase.
var"#grad#204"{SciMLBase.NullParameters, OptimizationFunction{true, NoAD, O
ptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels
.var"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#he
ss#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTE
stModel{Float64}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothin
g, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, 
SciMLBase.FullSpecialize}}, Nothing, OptimizationBase.var"#hess#206"{SciMLB
ase.NullParameters, OptimizationFunction{true, NoAD, OptimizationNLPModels.
var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstM
odel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Flo
at64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, No
thing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeo
f(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecial
ize}}, Nothing, OptimizationBase.var"#hv#208"{SciMLBase.NullParameters, Opt
imizationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{F
loat64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing
, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, Optimi
zationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBS
ERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DE
FAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, Optimiza
tionBase.ReInitCache{Vector{Float64}, SciMLBase.NullParameters}, Vector{Flo
at64}, Vector{Float64}, Nothing, Nothing, ObjSense, Bool, OptimizationBase.
NullCallback, Nothing, OptimizationVerbosity{true}, Nothing})
      From worker 2:	    @ OptimizationOptimJL ~/.julia/packages/Optimizati
onOptimJL/b2I2H/src/OptimizationOptimJL.jl:405
      From worker 2:	  [4] solve!
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:255 [inlined]
      From worker 2:	  [5] #solve_call#9
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:301 [inlined]
      From worker 2:	  [6] solve_call
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:288 [inlined]
      From worker 2:	  [7] #solve_up#8
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:284 [inlined]
      From worker 2:	  [8] solve_up
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:275 [inlined]
      From worker 2:	  [9] #solve#2
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:76 [inlined]
      From worker 2:	 [10] solve_once(prob::OptimizationProblem{true, Optim
izationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Flo
at64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, 
OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, Optimiza
tionNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSER
VED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, Vector{Float64}, Sc
iMLBase.NullParameters, Vector{Float64}, Vector{Float64}, Nothing, Nothing,
 Nothing, ObjSense, Nothing, @Kwargs{}}, solver_name::String; maxtime::Floa
t64)
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:484
      From worker 2:	 [11] (::var"#39#40"{Float64, String})()
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:654
      From worker 2:	 [12] with_logstate(f::var"#39#40"{Float64, String}, l
ogstate::Base.CoreLogging.LogState)
      From worker 2:	    @ Base.CoreLogging ./logging/logging.jl:542
      From worker 2:	 [13] with_logger
      From worker 2:	    @ ./logging/logging.jl:653 [inlined]
      From worker 2:	 [14] run_single_solve(problem_name::String, solver_na
me::String; maxtime::Float64)
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:653
      From worker 2:	 [15] top-level scope
      From worker 2:	    @ none:1
      From worker 2:	 [16] eval(m::Module, e::Any)
      From worker 2:	    @ Core ./boot.jl:489
      From worker 2:	 [17] (::Distributed.var"#handle_msg##4#handle_msg##5"
{Distributed.CallMsg{:call_fetch}})()
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:287
      From worker 2:	 [18] run_work_thunk(thunk::Distributed.var"#handle_ms
g##4#handle_msg##5"{Distributed.CallMsg{:call_fetch}}, print_error::Bool)
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:70
      From worker 2:	 [19] (::Distributed.var"#handle_msg##2#handle_msg##3"
{Distributed.CallMsg{:call_fetch}, Distributed.MsgHeader, Sockets.TCPSocket
})()
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:287
 FAILED FAILED 0.015s (first 0.000s, compile 0.000s, decode 0.110s)
  IPNewton           DECONVB                       From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
      From worker 2:	┌ Warning: Initial guess is not an interior point
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/ipnewton/ipnewton.jl:103
      From worker 2:	
      From worker 2:	Stacktrace:
      From worker 2:	  [1] initial_state(method::IPNewton{typeof(Optim.back
track_constrained_grad), Symbol}, options::Optim.Options{Float64, Optimizat
ionOptimJL.var"#_cb#_cb##2"{OptimizationCache{IPNewton{typeof(Optim.backtra
ck_constrained_grad), Symbol}, true, OptimizationFunction{true, NoAD, Optim
izationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationBase.var"#gra
d#204"{SciMLBase.NullParameters, OptimizationFunction{true, NoAD, Optimizat
ionNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#gr
ad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CU
TEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{
Float64}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, N
othing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBas
e.FullSpecialize}}, Nothing, OptimizationBase.var"#hess#206"{SciMLBase.Null
Parameters, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#f#2
"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Flo
at64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, 
Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, N
othing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLB
ase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing,
 Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, N
othing, OptimizationBase.var"#hv#208"{SciMLBase.NullParameters, Optimizatio
nFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}
, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, Optimi
zationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNL
PModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothin
g, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO
_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing, Nothing, Nothin
g, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OB
SERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, OptimizationBase
.ReInitCache{Vector{Float64}, SciMLBase.NullParameters}, Vector{Float64}, V
ector{Float64}, Nothing, Nothing, ObjSense, Bool, OptimizationBase.NullCall
back, Nothing, OptimizationVerbosity{true}, Nothing}, Base.RefValue{Int64}}
}, d::NLSolversBase.TwiceDifferentiable{Float64, Vector{Float64}, Float64, 
Matrix{Float64}, Vector{Float64}, Vector{Float64}}, constraints::NLSolversB
ase.TwiceDifferentiableConstraints{NLSolversBase.var"#TwiceDifferentiableCo
nstraints##5#TwiceDifferentiableConstraints##6", NLSolversBase.var"#TwiceDi
fferentiableConstraints##7#TwiceDifferentiableConstraints##8", NLSolversBas
e.var"#TwiceDifferentiableConstraints##9#TwiceDifferentiableConstraints##10
", Float64}, x0::Vector{Float64})
      From worker 2:	    @ Optim ~/.julia/packages/Optim/z6105/src/multivar
iate/solvers/constrained/ipnewton/ipnewton.jl:104
      From worker 2:	  [2] optimize(d::NLSolversBase.TwiceDifferentiable{Fl
oat64, Vector{Float64}, Float64, Matrix{Float64}, Vector{Float64}, Vector{F
loat64}}, constraints::NLSolversBase.TwiceDifferentiableConstraints{NLSolve
rsBase.var"#TwiceDifferentiableConstraints##5#TwiceDifferentiableConstraint
s##6", NLSolversBase.var"#TwiceDifferentiableConstraints##7#TwiceDifferenti
ableConstraints##8", NLSolversBase.var"#TwiceDifferentiableConstraints##9#T
wiceDifferentiableConstraints##10", Float64}, x0::Vector{Float64}, method::
IPNewton{typeof(Optim.backtrack_constrained_grad), Symbol}, options::Optim.
Options{Float64, OptimizationOptimJL.var"#_cb#_cb##2"{OptimizationCache{IPN
ewton{typeof(Optim.backtrack_constrained_grad), Symbol}, true, Optimization
Function{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}},
 OptimizationBase.var"#grad#204"{SciMLBase.NullParameters, OptimizationFunc
tion{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, Opt
imizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, Optimizatio
nNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPMode
ls.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME
), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, 
Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing, OptimizationBase.var
"#hess#206"{SciMLBase.NullParameters, OptimizationFunction{true, NoAD, Opti
mizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.va
r"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#
4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstM
odel{Float64}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Sci
MLBase.FullSpecialize}}, Nothing, OptimizationBase.var"#hv#208"{SciMLBase.N
ullParameters, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#
f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{
Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}
}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(Sci
MLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}
, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, t
ypeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpe
cialize}, OptimizationBase.ReInitCache{Vector{Float64}, SciMLBase.NullParam
eters}, Vector{Float64}, Vector{Float64}, Nothing, Nothing, ObjSense, Bool,
 OptimizationBase.NullCallback, Nothing, OptimizationVerbosity{true}, Nothi
ng}, Base.RefValue{Int64}}})
      From worker 2:	    @ Optim ~/.julia/packages/Optim/z6105/src/multivar
iate/solvers/constrained/ipnewton/interior.jl:252
      From worker 2:	  [3] __solve(cache::OptimizationCache{IPNewton{typeof
(Optim.backtrack_constrained_grad), Symbol}, true, OptimizationFunction{tru
e, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, Optimizatio
nBase.var"#grad#204"{SciMLBase.NullParameters, OptimizationFunction{true, N
oAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLP
Models.var"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.v
ar"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5
"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, SciMLBase.FullSpecialize}}, Nothing, OptimizationBase.var"#hess#206"{
SciMLBase.NullParameters, OptimizationFunction{true, NoAD, OptimizationNLPM
odels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{C
UTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstMod
el{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64
}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing,
 typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullS
pecialize}}, Nothing, OptimizationBase.var"#hv#208"{SciMLBase.NullParameter
s, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstM
odel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, N
othing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, 
OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, N
othing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAU
LT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing,
 Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing, N
othing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLB
ase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing,
 Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, Op
timizationBase.ReInitCache{Vector{Float64}, SciMLBase.NullParameters}, Vect
or{Float64}, Vector{Float64}, Nothing, Nothing, ObjSense, Bool, Optimizatio
nBase.NullCallback, Nothing, OptimizationVerbosity{true}, Nothing})
      From worker 2:	    @ OptimizationOptimJL ~/.julia/packages/Optimizati
onOptimJL/b2I2H/src/OptimizationOptimJL.jl:563
      From worker 2:	  [4] solve!
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:255 [inlined]
      From worker 2:	  [5] #solve_call#9
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:301 [inlined]
      From worker 2:	  [6] solve_call
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:288 [inlined]
      From worker 2:	  [7] #solve_up#8
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:284 [inlined]
      From worker 2:	  [8] solve_up
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:275 [inlined]
      From worker 2:	  [9] #solve#2
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:76 [inlined]
      From worker 2:	 [10] solve_once(prob::OptimizationProblem{true, Optim
izationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Flo
at64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, 
OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, Optimiza
tionNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSER
VED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, Vector{Float64}, Sc
iMLBase.NullParameters, Vector{Float64}, Vector{Float64}, Nothing, Nothing,
 Nothing, ObjSense, Nothing, @Kwargs{}}, solver_name::String; maxtime::Floa
t64)
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:484
      From worker 2:	 [11] (::var"#39#40"{Float64, String})()
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:654
      From worker 2:	 [12] with_logstate(f::var"#39#40"{Float64, String}, l
ogstate::Base.CoreLogging.LogState)
      From worker 2:	    @ Base.CoreLogging ./logging/logging.jl:542
      From worker 2:	 [13] with_logger
      From worker 2:	    @ ./logging/logging.jl:653 [inlined]
      From worker 2:	 [14] run_single_solve(problem_name::String, solver_na
me::String; maxtime::Float64)
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:653
      From worker 2:	 [15] top-level scope
      From worker 2:	    @ none:1
      From worker 2:	 [16] eval(m::Module, e::Any)
      From worker 2:	    @ Core ./boot.jl:489
      From worker 2:	 [17] (::Distributed.var"#handle_msg##4#handle_msg##5"
{Distributed.CallMsg{:call_fetch}})()
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:287
      From worker 2:	 [18] run_work_thunk(thunk::Distributed.var"#handle_ms
g##4#handle_msg##5"{Distributed.CallMsg{:call_fetch}}, print_error::Bool)
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:70
      From worker 2:	 [19] (::Distributed.var"#handle_msg##2#handle_msg##3"
{Distributed.CallMsg{:call_fetch}, Distributed.MsgHeader, Sockets.TCPSocket
})()
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:287
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
      From worker 2:	┌ Warning: Initial guess is not an interior point
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/ipnewton/ipnewton.jl:103
      From worker 2:	
      From worker 2:	Stacktrace:
      From worker 2:	  [1] initial_state(method::IPNewton{typeof(Optim.back
track_constrained_grad), Symbol}, options::Optim.Options{Float64, Optimizat
ionOptimJL.var"#_cb#_cb##2"{OptimizationCache{IPNewton{typeof(Optim.backtra
ck_constrained_grad), Symbol}, true, OptimizationFunction{true, NoAD, Optim
izationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationBase.var"#gra
d#204"{SciMLBase.NullParameters, OptimizationFunction{true, NoAD, Optimizat
ionNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#gr
ad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CU
TEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{
Float64}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, N
othing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBas
e.FullSpecialize}}, Nothing, OptimizationBase.var"#hess#206"{SciMLBase.Null
Parameters, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#f#2
"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Flo
at64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, 
Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, N
othing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLB
ase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing,
 Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, N
othing, OptimizationBase.var"#hv#208"{SciMLBase.NullParameters, Optimizatio
nFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}
, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, Optimi
zationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNL
PModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothin
g, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO
_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing, Nothing, Nothin
g, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OB
SERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, OptimizationBase
.ReInitCache{Vector{Float64}, SciMLBase.NullParameters}, Vector{Float64}, V
ector{Float64}, Nothing, Nothing, ObjSense, Bool, OptimizationBase.NullCall
back, Nothing, OptimizationVerbosity{true}, Nothing}, Base.RefValue{Int64}}
}, d::NLSolversBase.TwiceDifferentiable{Float64, Vector{Float64}, Float64, 
Matrix{Float64}, Vector{Float64}, Vector{Float64}}, constraints::NLSolversB
ase.TwiceDifferentiableConstraints{NLSolversBase.var"#TwiceDifferentiableCo
nstraints##5#TwiceDifferentiableConstraints##6", NLSolversBase.var"#TwiceDi
fferentiableConstraints##7#TwiceDifferentiableConstraints##8", NLSolversBas
e.var"#TwiceDifferentiableConstraints##9#TwiceDifferentiableConstraints##10
", Float64}, x0::Vector{Float64})
      From worker 2:	    @ Optim ~/.julia/packages/Optim/z6105/src/multivar
iate/solvers/constrained/ipnewton/ipnewton.jl:104
      From worker 2:	  [2] optimize(d::NLSolversBase.TwiceDifferentiable{Fl
oat64, Vector{Float64}, Float64, Matrix{Float64}, Vector{Float64}, Vector{F
loat64}}, constraints::NLSolversBase.TwiceDifferentiableConstraints{NLSolve
rsBase.var"#TwiceDifferentiableConstraints##5#TwiceDifferentiableConstraint
s##6", NLSolversBase.var"#TwiceDifferentiableConstraints##7#TwiceDifferenti
ableConstraints##8", NLSolversBase.var"#TwiceDifferentiableConstraints##9#T
wiceDifferentiableConstraints##10", Float64}, x0::Vector{Float64}, method::
IPNewton{typeof(Optim.backtrack_constrained_grad), Symbol}, options::Optim.
Options{Float64, OptimizationOptimJL.var"#_cb#_cb##2"{OptimizationCache{IPN
ewton{typeof(Optim.backtrack_constrained_grad), Symbol}, true, Optimization
Function{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}},
 OptimizationBase.var"#grad#204"{SciMLBase.NullParameters, OptimizationFunc
tion{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, Opt
imizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, Optimizatio
nNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPMode
ls.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME
), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, 
Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing, OptimizationBase.var
"#hess#206"{SciMLBase.NullParameters, OptimizationFunction{true, NoAD, Opti
mizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.va
r"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#
4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstM
odel{Float64}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Sci
MLBase.FullSpecialize}}, Nothing, OptimizationBase.var"#hv#208"{SciMLBase.N
ullParameters, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#
f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{
Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}
}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(Sci
MLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}
, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, t
ypeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpe
cialize}, OptimizationBase.ReInitCache{Vector{Float64}, SciMLBase.NullParam
eters}, Vector{Float64}, Vector{Float64}, Nothing, Nothing, ObjSense, Bool,
 OptimizationBase.NullCallback, Nothing, OptimizationVerbosity{true}, Nothi
ng}, Base.RefValue{Int64}}})
      From worker 2:	    @ Optim ~/.julia/packages/Optim/z6105/src/multivar
iate/solvers/constrained/ipnewton/interior.jl:252
      From worker 2:	  [3] __solve(cache::OptimizationCache{IPNewton{typeof
(Optim.backtrack_constrained_grad), Symbol}, true, OptimizationFunction{tru
e, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, Optimizatio
nBase.var"#grad#204"{SciMLBase.NullParameters, OptimizationFunction{true, N
oAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLP
Models.var"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.v
ar"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5
"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, SciMLBase.FullSpecialize}}, Nothing, OptimizationBase.var"#hess#206"{
SciMLBase.NullParameters, OptimizationFunction{true, NoAD, OptimizationNLPM
odels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{C
UTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstMod
el{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64
}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing,
 typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullS
pecialize}}, Nothing, OptimizationBase.var"#hv#208"{SciMLBase.NullParameter
s, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstM
odel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, N
othing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, 
OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, N
othing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAU
LT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing,
 Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing, N
othing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLB
ase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing,
 Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, Op
timizationBase.ReInitCache{Vector{Float64}, SciMLBase.NullParameters}, Vect
or{Float64}, Vector{Float64}, Nothing, Nothing, ObjSense, Bool, Optimizatio
nBase.NullCallback, Nothing, OptimizationVerbosity{true}, Nothing})
      From worker 2:	    @ OptimizationOptimJL ~/.julia/packages/Optimizati
onOptimJL/b2I2H/src/OptimizationOptimJL.jl:563
      From worker 2:	  [4] solve!
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:255 [inlined]
      From worker 2:	  [5] #solve_call#9
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:301 [inlined]
      From worker 2:	  [6] solve_call
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:288 [inlined]
      From worker 2:	  [7] #solve_up#8
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:284 [inlined]
      From worker 2:	  [8] solve_up
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:275 [inlined]
      From worker 2:	  [9] #solve#2
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:76 [inlined]
      From worker 2:	 [10] solve_once(prob::OptimizationProblem{true, Optim
izationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Flo
at64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, 
OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, Optimiza
tionNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSER
VED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, Vector{Float64}, Sc
iMLBase.NullParameters, Vector{Float64}, Vector{Float64}, Nothing, Nothing,
 Nothing, ObjSense, Nothing, @Kwargs{}}, solver_name::String; maxtime::Floa
t64)
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:484
      From worker 2:	 [11] (::var"#41#42"{Float64, String})()
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:668
      From worker 2:	 [12] with_logstate(f::var"#41#42"{Float64, String}, l
ogstate::Base.CoreLogging.LogState)
      From worker 2:	    @ Base.CoreLogging ./logging/logging.jl:542
      From worker 2:	 [13] with_logger
      From worker 2:	    @ ./logging/logging.jl:653 [inlined]
      From worker 2:	 [14] run_single_solve(problem_name::String, solver_na
me::String; maxtime::Float64)
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:667
      From worker 2:	 [15] top-level scope
      From worker 2:	    @ none:1
      From worker 2:	 [16] eval(m::Module, e::Any)
      From worker 2:	    @ Core ./boot.jl:489
      From worker 2:	 [17] (::Distributed.var"#handle_msg##4#handle_msg##5"
{Distributed.CallMsg{:call_fetch}})()
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:287
      From worker 2:	 [18] run_work_thunk(thunk::Distributed.var"#handle_ms
g##4#handle_msg##5"{Distributed.CallMsg{:call_fetch}}, print_error::Bool)
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:70
      From worker 2:	 [19] (::Distributed.var"#handle_msg##2#handle_msg##3"
{Distributed.CallMsg{:call_fetch}, Distributed.MsgHeader, Sockets.TCPSocket
})()
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:287
 OK MaxIters 0.369s (first 1.138s, compile 0.815s, decode 0.123s)
  Ipopt              DECONVU                  OK MaxIters 0.417s (first 0.4
18s, compile 0.000s, decode 0.115s)
  MadNLP             DECONVU                  OK MaxIters 0.825s (first 0.8
14s, compile 0.000s, decode 0.110s)
  NLopt LD_LBFGS     DECONVU                  OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.112s)
  BFGS               DECONVU                       From worker 2:	┌ Warning
: Initial position cannot be on the boundary of the box. Moving elements to
 the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8, 9
, 10, 11, 12]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8, 9
, 10, 11, 12]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.116s)
  LBFGS              DECONVU                       From worker 2:	┌ Warning
: Initial position cannot be on the boundary of the box. Moving elements to
 the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8, 9
, 10, 11, 12]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8, 9
, 10, 11, 12]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.113s)
  NelderMead         DECONVU                       From worker 2:	┌ Warning
: Initial position cannot be on the boundary of the box. Moving elements to
 the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8, 9
, 10, 11, 12]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	CUTEst solve failed for DECONVU with NelderMead: Argum
entError: Could not compute finite initial mu for Fminbox, got: NaN. Please
 provide a finite mu0 value.
      From worker 2:	Stacktrace:
      From worker 2:	  [1] initial_mu(box::Optim.BoxBarrier{Vector{Float64}
, Vector{Float64}}, x::Vector{Float64}, g_x::Vector{Float64}, F::Fminbox{Ne
lderMead{Optim.AffineSimplexer, Optim.AdaptiveParameters}, Float64, Optim.v
ar"#Fminbox##0#Fminbox##1"})
      From worker 2:	    @ Optim ~/.julia/packages/Optim/z6105/src/multivar
iate/solvers/constrained/fminbox.jl:260
      From worker 2:	  [2] optimize(df::NLSolversBase.OnceDifferentiable{Fl
oat64, Vector{Float64}, Float64, Vector{Float64}}, l::Vector{Float64}, u::V
ector{Float64}, x0::Vector{Float64}, F::Fminbox{NelderMead{Optim.AffineSimp
lexer, Optim.AdaptiveParameters}, Float64, Optim.var"#Fminbox##0#Fminbox##1
"}, options::Optim.Options{Float64, OptimizationOptimJL.var"#_cb#_cb##1"{Op
timizationCache{Fminbox{NelderMead{Optim.AffineSimplexer, Optim.AdaptivePar
ameters}, Float64, Optim.var"#Fminbox##0#Fminbox##1"}, true, OptimizationFu
nction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, O
ptimizationBase.var"#grad#204"{SciMLBase.NullParameters, OptimizationFuncti
on{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, Optim
izationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationN
LPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels
.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME),
 Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, SciMLBase.FullSpecialize}}, Nothing, OptimizationBase.var"#
hess#206"{SciMLBase.NullParameters, OptimizationFunction{true, NoAD, Optimi
zationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"
#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"
{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstMod
el{Float64}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, No
thing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciML
Base.FullSpecialize}}, Nothing, OptimizationBase.var"#hv#208"{SciMLBase.Nul
lParameters, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#f#
2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Fl
oat64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}},
 Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciML
Base.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typ
eof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpeci
alize}, OptimizationBase.ReInitCache{Vector{Float64}, SciMLBase.NullParamet
ers}, Vector{Float64}, Vector{Float64}, Nothing, Nothing, ObjSense, Bool, O
ptimizationBase.NullCallback, Nothing, OptimizationVerbosity{true}, Nothing
}, NelderMead{Optim.AffineSimplexer, Optim.AdaptiveParameters}, Base.RefVal
ue{Int64}}})
      From worker 2:	    @ Optim ~/.julia/packages/Optim/z6105/src/multivar
iate/solvers/constrained/fminbox.jl:479
      From worker 2:	  [3] __solve(cache::OptimizationCache{Fminbox{NelderM
ead{Optim.AffineSimplexer, Optim.AdaptiveParameters}, Float64, Optim.var"#F
minbox##0#Fminbox##1"}, true, OptimizationFunction{true, NoAD, Optimization
NLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationBase.var"#grad#204"{
SciMLBase.NullParameters, OptimizationFunction{true, NoAD, OptimizationNLPM
odels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{C
UTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstMod
el{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64
}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing,
 typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullS
pecialize}}, Nothing, OptimizationBase.var"#hess#206"{SciMLBase.NullParamet
ers, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEs
tModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}},
 Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing
, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing,
 Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEF
AULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothin
g, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing,
 OptimizationBase.var"#hv#208"{SciMLBase.NullParameters, OptimizationFuncti
on{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, Optim
izationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationN
LPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels
.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME),
 Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, SciMLBase.FullSpecialize}}, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_
NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, Nothing, SciMLBase.FullSpecialize}, OptimizationBase.ReInit
Cache{Vector{Float64}, SciMLBase.NullParameters}, Vector{Float64}, Vector{F
loat64}, Nothing, Nothing, ObjSense, Bool, OptimizationBase.NullCallback, N
othing, OptimizationVerbosity{true}, Nothing})
      From worker 2:	    @ OptimizationOptimJL ~/.julia/packages/Optimizati
onOptimJL/b2I2H/src/OptimizationOptimJL.jl:405
      From worker 2:	  [4] solve!(cache::OptimizationCache{Fminbox{NelderMe
ad{Optim.AffineSimplexer, Optim.AdaptiveParameters}, Float64, Optim.var"#Fm
inbox##0#Fminbox##1"}, true, OptimizationFunction{true, NoAD, OptimizationN
LPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationBase.var"#grad#204"{S
ciMLBase.NullParameters, OptimizationFunction{true, NoAD, OptimizationNLPMo
dels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CU
TEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstMode
l{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}
}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, 
typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSp
ecialize}}, Nothing, OptimizationBase.var"#hess#206"{SciMLBase.NullParamete
rs, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEst
Model{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, 
Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing,
 OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFA
ULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing, 
OptimizationBase.var"#hv#208"{SciMLBase.NullParameters, OptimizationFunctio
n{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, Optimi
zationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNL
PModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.
var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, SciMLBase.FullSpecialize}}, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_N
O_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, SciMLBase.FullSpecialize}, OptimizationBase.ReInitC
ache{Vector{Float64}, SciMLBase.NullParameters}, Vector{Float64}, Vector{Fl
oat64}, Nothing, Nothing, ObjSense, Bool, OptimizationBase.NullCallback, No
thing, OptimizationVerbosity{true}, Nothing})
      From worker 2:	    @ OptimizationBase ~/.julia/packages/OptimizationB
ase/8JO8r/src/solve.jl:255
      From worker 2:	  [5] #solve_call#9
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:301 [inlined]
      From worker 2:	  [6] solve_call
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:288 [inlined]
      From worker 2:	  [7] #solve_up#8
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:284 [inlined]
      From worker 2:	  [8] solve_up
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:275 [inlined]
      From worker 2:	  [9] #solve#2
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:76 [inlined]
      From worker 2:	 [10] solve_once(prob::OptimizationProblem{true, Optim
izationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Flo
at64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, 
OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, Optimiza
tionNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSER
VED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, Vector{Float64}, Sc
iMLBase.NullParameters, Vector{Float64}, Vector{Float64}, Nothing, Nothing,
 Nothing, ObjSense, Nothing, @Kwargs{}}, solver_name::String; maxtime::Floa
t64)
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:484
      From worker 2:	 [11] (::var"#39#40"{Float64, String})()
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:654
      From worker 2:	 [12] with_logstate(f::var"#39#40"{Float64, String}, l
ogstate::Base.CoreLogging.LogState)
      From worker 2:	    @ Base.CoreLogging ./logging/logging.jl:542
      From worker 2:	 [13] with_logger
      From worker 2:	    @ ./logging/logging.jl:653 [inlined]
      From worker 2:	 [14] run_single_solve(problem_name::String, solver_na
me::String; maxtime::Float64)
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:653
      From worker 2:	 [15] top-level scope
      From worker 2:	    @ none:1
      From worker 2:	 [16] eval(m::Module, e::Any)
      From worker 2:	    @ Core ./boot.jl:489
      From worker 2:	 [17] (::Distributed.var"#handle_msg##4#handle_msg##5"
{Distributed.CallMsg{:call_fetch}})()
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:287
      From worker 2:	 [18] run_work_thunk(thunk::Distributed.var"#handle_ms
g##4#handle_msg##5"{Distributed.CallMsg{:call_fetch}}, print_error::Bool)
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:70
      From worker 2:	 [19] (::Distributed.var"#handle_msg##2#handle_msg##3"
{Distributed.CallMsg{:call_fetch}, Distributed.MsgHeader, Sockets.TCPSocket
})()
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:287
 FAILED FAILED 0.009s (first 0.000s, compile 0.000s, decode 0.123s)
  LBFGSB             DECONVU                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.113s)
  NLopt AUGLAG (LD_LBFGS) DECONVU                  OK Success 0.002s (first
 0.002s, compile 0.000s, decode 0.121s)
  NLopt LD_SLSQP     DECONVU                  OK Success 0.020s (first 0.02
1s, compile 0.000s, decode 0.139s)
  NLopt LN_BOBYQA    DECONVU                  OK MaxIters 0.060s (first 0.0
61s, compile 0.000s, decode 0.114s)
  ConjugateGradient  DECONVU                       From worker 2:	┌ Warning
: Initial position cannot be on the boundary of the box. Moving elements to
 the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8, 9
, 10, 11, 12]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8, 9
, 10, 11, 12]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.110s)
  IPNewton           DECONVU                       From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
 OK MaxIters 0.130s (first 0.141s, compile 0.000s, decode 0.122s)
  Ipopt              HATFLDC                  OK Success 0.007s (first 0.00
9s, compile 0.000s, decode 0.110s)
  MadNLP             HATFLDC                  OK Success 0.007s (first 0.00
8s, compile 0.000s, decode 0.113s)
  NLopt LD_LBFGS     HATFLDC                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.107s)
  BFGS               HATFLDC                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.106s)
  LBFGS              HATFLDC                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.116s)
  NelderMead         HATFLDC                  OK Success 0.005s (first 0.00
5s, compile 0.000s, decode 0.121s)
  LBFGSB             HATFLDC                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.118s)
  NLopt AUGLAG (LD_LBFGS) HATFLDC                  OK Success 0.000s (first
 0.000s, compile 0.000s, decode 0.119s)
  NLopt LD_SLSQP     HATFLDC                  OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.118s)
  NLopt LN_BOBYQA    HATFLDC                  OK MaxIters 0.017s (first 0.0
18s, compile 0.000s, decode 0.117s)
  ConjugateGradient  HATFLDC                  OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.118s)
  IPNewton           HATFLDC                       From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.123s)
  Ipopt              LEVYMONT                 OK Success 0.007s (first 0.00
8s, compile 0.000s, decode 0.120s)
  MadNLP             LEVYMONT                 OK Infeasible 0.027s (first 0
.027s, compile 0.000s, decode 0.117s)
  NLopt LD_LBFGS     LEVYMONT                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.115s)
  BFGS               LEVYMONT                 OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.138s)
  LBFGS              LEVYMONT                 OK Success 0.000s (first 0.00
1s, compile 0.000s, decode 0.117s)
  NelderMead         LEVYMONT                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.116s)
  LBFGSB             LEVYMONT                      From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.114s)
  NLopt AUGLAG (LD_LBFGS) LEVYMONT                 OK Success 0.000s (first
 0.000s, compile 0.000s, decode 0.131s)
  NLopt LD_SLSQP     LEVYMONT                 OK Success 0.008s (first 0.00
8s, compile 0.000s, decode 0.130s)
  NLopt LN_BOBYQA    LEVYMONT                 OK Success 0.164s (first 0.16
9s, compile 0.000s, decode 0.129s)
  ConjugateGradient  LEVYMONT                 OK Success 0.002s (first 0.00
3s, compile 0.000s, decode 0.114s)
  IPNewton           LEVYMONT                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
 OK MaxIters 0.261s (first 0.259s, compile 0.000s, decode 0.126s)
  Ipopt              MINSURF                       From worker 2:	┌ Info: P
rojected CUTEst box start
      From worker 2:	│   problem = "MINSURF"
      From worker 2:	│   raw_violation = 1.0
      From worker 2:	└   changed = 28
 OK Success 0.005s (first 0.005s, compile 0.000s, decode 0.107s)
  MadNLP             MINSURF                       From worker 2:	┌ Info: P
rojected CUTEst box start
      From worker 2:	│   problem = "MINSURF"
      From worker 2:	│   raw_violation = 1.0
      From worker 2:	└   changed = 28
 OK Success 0.005s (first 0.006s, compile 0.000s, decode 0.119s)
  NLopt LD_LBFGS     MINSURF                       From worker 2:	┌ Info: P
rojected CUTEst box start
      From worker 2:	│   problem = "MINSURF"
      From worker 2:	│   raw_violation = 1.0
      From worker 2:	└   changed = 28
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.119s)
  BFGS               MINSURF                       From worker 2:	┌ Info: P
rojected CUTEst box start
      From worker 2:	│   problem = "MINSURF"
      From worker 2:	│   raw_violation = 1.0
      From worker 2:	└   changed = 28
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8, 9
, 16, 17, 24, 25, 32, 33, 40, 41, 48, 49, 56, 57, 58, 59, 60, 61, 62, 63, 6
4]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8, 9
, 16, 17, 24, 25, 32, 33, 40, 41, 48, 49, 56, 57, 58, 59, 60, 61, 62, 63, 6
4]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.121s)
  LBFGS              MINSURF                       From worker 2:	┌ Info: P
rojected CUTEst box start
      From worker 2:	│   problem = "MINSURF"
      From worker 2:	│   raw_violation = 1.0
      From worker 2:	└   changed = 28
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8, 9
, 16, 17, 24, 25, 32, 33, 40, 41, 48, 49, 56, 57, 58, 59, 60, 61, 62, 63, 6
4]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8, 9
, 16, 17, 24, 25, 32, 33, 40, 41, 48, 49, 56, 57, 58, 59, 60, 61, 62, 63, 6
4]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.119s)
  NelderMead         MINSURF                       From worker 2:	┌ Info: P
rojected CUTEst box start
      From worker 2:	│   problem = "MINSURF"
      From worker 2:	│   raw_violation = 1.0
      From worker 2:	└   changed = 28
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8, 9
, 16, 17, 24, 25, 32, 33, 40, 41, 48, 49, 56, 57, 58, 59, 60, 61, 62, 63, 6
4]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	CUTEst solve failed for MINSURF with NelderMead: Argum
entError: Could not compute finite initial mu for Fminbox, got: NaN. Please
 provide a finite mu0 value.
      From worker 2:	Stacktrace:
      From worker 2:	  [1] initial_mu(box::Optim.BoxBarrier{Vector{Float64}
, Vector{Float64}}, x::Vector{Float64}, g_x::Vector{Float64}, F::Fminbox{Ne
lderMead{Optim.AffineSimplexer, Optim.AdaptiveParameters}, Float64, Optim.v
ar"#Fminbox##0#Fminbox##1"})
      From worker 2:	    @ Optim ~/.julia/packages/Optim/z6105/src/multivar
iate/solvers/constrained/fminbox.jl:260
      From worker 2:	  [2] optimize(df::NLSolversBase.OnceDifferentiable{Fl
oat64, Vector{Float64}, Float64, Vector{Float64}}, l::Vector{Float64}, u::V
ector{Float64}, x0::Vector{Float64}, F::Fminbox{NelderMead{Optim.AffineSimp
lexer, Optim.AdaptiveParameters}, Float64, Optim.var"#Fminbox##0#Fminbox##1
"}, options::Optim.Options{Float64, OptimizationOptimJL.var"#_cb#_cb##1"{Op
timizationCache{Fminbox{NelderMead{Optim.AffineSimplexer, Optim.AdaptivePar
ameters}, Float64, Optim.var"#Fminbox##0#Fminbox##1"}, true, OptimizationFu
nction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, O
ptimizationBase.var"#grad#204"{SciMLBase.NullParameters, OptimizationFuncti
on{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, Optim
izationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationN
LPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels
.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME),
 Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, SciMLBase.FullSpecialize}}, Nothing, OptimizationBase.var"#
hess#206"{SciMLBase.NullParameters, OptimizationFunction{true, NoAD, Optimi
zationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"
#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"
{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstMod
el{Float64}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, No
thing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciML
Base.FullSpecialize}}, Nothing, OptimizationBase.var"#hv#208"{SciMLBase.Nul
lParameters, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#f#
2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Fl
oat64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}},
 Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciML
Base.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typ
eof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpeci
alize}, OptimizationBase.ReInitCache{Vector{Float64}, SciMLBase.NullParamet
ers}, Vector{Float64}, Vector{Float64}, Nothing, Nothing, ObjSense, Bool, O
ptimizationBase.NullCallback, Nothing, OptimizationVerbosity{true}, Nothing
}, NelderMead{Optim.AffineSimplexer, Optim.AdaptiveParameters}, Base.RefVal
ue{Int64}}})
      From worker 2:	    @ Optim ~/.julia/packages/Optim/z6105/src/multivar
iate/solvers/constrained/fminbox.jl:479
      From worker 2:	  [3] __solve(cache::OptimizationCache{Fminbox{NelderM
ead{Optim.AffineSimplexer, Optim.AdaptiveParameters}, Float64, Optim.var"#F
minbox##0#Fminbox##1"}, true, OptimizationFunction{true, NoAD, Optimization
NLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationBase.var"#grad#204"{
SciMLBase.NullParameters, OptimizationFunction{true, NoAD, OptimizationNLPM
odels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{C
UTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstMod
el{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64
}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing,
 typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullS
pecialize}}, Nothing, OptimizationBase.var"#hess#206"{SciMLBase.NullParamet
ers, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEs
tModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}},
 Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing
, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing,
 Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEF
AULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothin
g, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing,
 OptimizationBase.var"#hv#208"{SciMLBase.NullParameters, OptimizationFuncti
on{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, Optim
izationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationN
LPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels
.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME),
 Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, SciMLBase.FullSpecialize}}, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_
NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, Nothing, SciMLBase.FullSpecialize}, OptimizationBase.ReInit
Cache{Vector{Float64}, SciMLBase.NullParameters}, Vector{Float64}, Vector{F
loat64}, Nothing, Nothing, ObjSense, Bool, OptimizationBase.NullCallback, N
othing, OptimizationVerbosity{true}, Nothing})
      From worker 2:	    @ OptimizationOptimJL ~/.julia/packages/Optimizati
onOptimJL/b2I2H/src/OptimizationOptimJL.jl:405
      From worker 2:	  [4] solve!(cache::OptimizationCache{Fminbox{NelderMe
ad{Optim.AffineSimplexer, Optim.AdaptiveParameters}, Float64, Optim.var"#Fm
inbox##0#Fminbox##1"}, true, OptimizationFunction{true, NoAD, OptimizationN
LPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationBase.var"#grad#204"{S
ciMLBase.NullParameters, OptimizationFunction{true, NoAD, OptimizationNLPMo
dels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CU
TEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstMode
l{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}
}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, 
typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSp
ecialize}}, Nothing, OptimizationBase.var"#hess#206"{SciMLBase.NullParamete
rs, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEst
Model{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, 
Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing,
 OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFA
ULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing, 
OptimizationBase.var"#hv#208"{SciMLBase.NullParameters, OptimizationFunctio
n{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, Optimi
zationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNL
PModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.
var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, SciMLBase.FullSpecialize}}, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_N
O_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, SciMLBase.FullSpecialize}, OptimizationBase.ReInitC
ache{Vector{Float64}, SciMLBase.NullParameters}, Vector{Float64}, Vector{Fl
oat64}, Nothing, Nothing, ObjSense, Bool, OptimizationBase.NullCallback, No
thing, OptimizationVerbosity{true}, Nothing})
      From worker 2:	    @ OptimizationBase ~/.julia/packages/OptimizationB
ase/8JO8r/src/solve.jl:255
      From worker 2:	  [5] #solve_call#9
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:301 [inlined]
      From worker 2:	  [6] solve_call
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:288 [inlined]
      From worker 2:	  [7] #solve_up#8
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:284 [inlined]
      From worker 2:	  [8] solve_up
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:275 [inlined]
      From worker 2:	  [9] #solve#2
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:76 [inlined]
      From worker 2:	 [10] solve_once(prob::OptimizationProblem{true, Optim
izationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Flo
at64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, 
OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, Optimiza
tionNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSER
VED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, Vector{Float64}, Sc
iMLBase.NullParameters, Vector{Float64}, Vector{Float64}, Nothing, Nothing,
 Nothing, ObjSense, Nothing, @Kwargs{}}, solver_name::String; maxtime::Floa
t64)
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:484
      From worker 2:	 [11] (::var"#39#40"{Float64, String})()
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:654
      From worker 2:	 [12] with_logstate(f::var"#39#40"{Float64, String}, l
ogstate::Base.CoreLogging.LogState)
      From worker 2:	    @ Base.CoreLogging ./logging/logging.jl:542
      From worker 2:	 [13] with_logger
      From worker 2:	    @ ./logging/logging.jl:653 [inlined]
      From worker 2:	 [14] run_single_solve(problem_name::String, solver_na
me::String; maxtime::Float64)
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:653
      From worker 2:	 [15] top-level scope
      From worker 2:	    @ none:1
      From worker 2:	 [16] eval(m::Module, e::Any)
      From worker 2:	    @ Core ./boot.jl:489
      From worker 2:	 [17] (::Distributed.var"#handle_msg##4#handle_msg##5"
{Distributed.CallMsg{:call_fetch}})()
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:287
      From worker 2:	 [18] run_work_thunk(thunk::Distributed.var"#handle_ms
g##4#handle_msg##5"{Distributed.CallMsg{:call_fetch}}, print_error::Bool)
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:70
      From worker 2:	 [19] (::Distributed.var"#handle_msg##2#handle_msg##3"
{Distributed.CallMsg{:call_fetch}, Distributed.MsgHeader, Sockets.TCPSocket
})()
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:287
 FAILED FAILED 0.010s (first 0.000s, compile 0.000s, decode 0.118s)
  LBFGSB             MINSURF                       From worker 2:	┌ Info: P
rojected CUTEst box start
      From worker 2:	│   problem = "MINSURF"
      From worker 2:	│   raw_violation = 1.0
      From worker 2:	└   changed = 28
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.121s)
  NLopt AUGLAG (LD_LBFGS) MINSURF                       From worker 2:	┌ In
fo: Projected CUTEst box start
      From worker 2:	│   problem = "MINSURF"
      From worker 2:	│   raw_violation = 1.0
      From worker 2:	└   changed = 28
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.129s)
  NLopt LD_SLSQP     MINSURF                       From worker 2:	┌ Info: P
rojected CUTEst box start
      From worker 2:	│   problem = "MINSURF"
      From worker 2:	│   raw_violation = 1.0
      From worker 2:	└   changed = 28
 OK Success 0.005s (first 0.006s, compile 0.000s, decode 0.122s)
  NLopt LN_BOBYQA    MINSURF                       From worker 2:	┌ Info: P
rojected CUTEst box start
      From worker 2:	│   problem = "MINSURF"
      From worker 2:	│   raw_violation = 1.0
      From worker 2:	└   changed = 28
 OK Success 0.018s (first 0.018s, compile 0.000s, decode 0.122s)
  ConjugateGradient  MINSURF                       From worker 2:	┌ Info: P
rojected CUTEst box start
      From worker 2:	│   problem = "MINSURF"
      From worker 2:	│   raw_violation = 1.0
      From worker 2:	└   changed = 28
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8, 9
, 16, 17, 24, 25, 32, 33, 40, 41, 48, 49, 56, 57, 58, 59, 60, 61, 62, 63, 6
4]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8, 9
, 16, 17, 24, 25, 32, 33, 40, 41, 48, 49, 56, 57, 58, 59, 60, 61, 62, 63, 6
4]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.124s)
  IPNewton           MINSURF                       From worker 2:	┌ Info: P
rojected CUTEst box start
      From worker 2:	│   problem = "MINSURF"
      From worker 2:	│   raw_violation = 1.0
      From worker 2:	└   changed = 28
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
 OK Success 0.003s (first 0.014s, compile 0.000s, decode 0.118s)
  Ipopt              SANTALS                  OK Success 0.239s (first 0.25
1s, compile 0.000s, decode 0.156s)
  MadNLP             SANTALS                  OK Success 0.195s (first 0.19
7s, compile 0.000s, decode 0.130s)
  NLopt LD_LBFGS     SANTALS                  OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.131s)
  BFGS               SANTALS                  OK Success 0.001s (first 0.00
1s, compile 0.000s, decode 0.153s)
  LBFGS              SANTALS                  OK Success 0.001s (first 0.00
2s, compile 0.000s, decode 0.145s)
  NelderMead         SANTALS                  OK Success 0.216s (first 0.22
8s, compile 0.000s, decode 0.146s)
  LBFGSB             SANTALS                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.002s, compile 0.000s, decode 0.131s)
  NLopt AUGLAG (LD_LBFGS) SANTALS                  OK Success 0.001s (first
 0.001s, compile 0.000s, decode 0.144s)
  NLopt LD_SLSQP     SANTALS                  OK Success 0.001s (first 0.00
2s, compile 0.000s, decode 0.146s)
  NLopt LN_BOBYQA    SANTALS                  OK MaxIters 0.012s (first 0.0
12s, compile 0.000s, decode 0.135s)
  ConjugateGradient  SANTALS                  OK Success 0.006s (first 0.00
5s, compile 0.000s, decode 0.133s)
  IPNewton           SANTALS                       From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
 OK Success 0.001s (first 0.005s, compile 0.000s, decode 0.139s)
  Ipopt              DIAGIQE                  OK Success 0.990s (first 0.99
2s, compile 0.000s, decode 0.107s)
  MadNLP             DIAGIQE                  OK Infeasible 0.829s (first 0
.827s, compile 0.000s, decode 0.102s)
  NLopt LD_LBFGS     DIAGIQE                  OK Success 0.013s (first 0.01
5s, compile 0.000s, decode 0.103s)
  BFGS               DIAGIQE                  OK Success 2.670s (first 2.88
4s, compile 0.000s, decode 0.110s)
  LBFGS              DIAGIQE                  OK Success 1.963s (first 1.95
8s, compile 0.000s, decode 0.103s)
  NelderMead         DIAGIQE                  OK MaxIters 30.009s (first 30
.009s, compile 0.000s, decode 0.106s)
  LBFGSB             DIAGIQE                       From worker 2:	 [rerun s
kipped: first run ended with MaxIters]┌ Info: Verbosity toggle: unsupported
_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.005s (first 0.006s, compile 0.000s, decode 0.106s)
  NLopt AUGLAG (LD_LBFGS) DIAGIQE                  OK Success 0.021s (first
 0.024s, compile 0.000s, decode 0.114s)
  NLopt LD_SLSQP     DIAGIQE                       From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 12.292s (first 12.515s, compile 0.000s, decode 0.129s)
  NLopt LN_BOBYQA    DIAGIQE                  OK MaxIters 0.009s (first 0.0
10s, compile 0.000s, decode 0.105s)
  ConjugateGradient  DIAGIQE                  OK Success 0.004s (first 0.00
5s, compile 0.000s, decode 0.103s)
  IPNewton           DIAGIQE                       From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
 OK Success 16.042s (first 16.388s, compile 0.000s, decode 0.103s)
  Ipopt              DIAGNQB                  OK Success 0.352s (first 0.35
5s, compile 0.000s, decode 0.112s)
  MadNLP             DIAGNQB                  OK Success 0.118s (first 0.12
1s, compile 0.000s, decode 0.108s)
  NLopt LD_LBFGS     DIAGNQB                  OK MaxIters 0.020s (first 0.0
20s, compile 0.000s, decode 0.110s)
  BFGS               DIAGNQB                  OK Success 3.266s (first 3.03
2s, compile 0.000s, decode 0.108s)
  LBFGS              DIAGNQB                  OK Success 1.998s (first 2.00
6s, compile 0.000s, decode 0.108s)
  NelderMead         DIAGNQB                  OK MaxIters 30.030s (first 30
.030s, compile 0.000s, decode 0.108s)
  LBFGSB             DIAGNQB                       From worker 2:	 [rerun s
kipped: first run ended with MaxIters]┌ Info: Verbosity toggle: unsupported
_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.001s, compile 0.000s, decode 0.105s)
  NLopt AUGLAG (LD_LBFGS) DIAGNQB                  OK MaxIters 0.019s (firs
t 0.020s, compile 0.000s, decode 0.116s)
  NLopt LD_SLSQP     DIAGNQB                       From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 11.772s (first 11.743s, compile 0.000s, decode 0.103s)
  NLopt LN_BOBYQA    DIAGNQB                  OK MaxIters 0.009s (first 0.0
10s, compile 0.000s, decode 0.104s)
  ConjugateGradient  DIAGNQB                  OK Success 0.002s (first 0.00
3s, compile 0.000s, decode 0.105s)
  IPNewton           DIAGNQB                       From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
 OK Failure 30.058s (first 30.058s, compile 0.000s, decode 0.105s)
  Ipopt              DIAGNQE                  OK Success 0.426s (first 0.42
5s, compile 0.000s, decode 0.108s)
  MadNLP             DIAGNQE                  OK MaxIters 0.917s (first 0.9
14s, compile 0.000s, decode 0.104s)
  NLopt LD_LBFGS     DIAGNQE                  OK MaxIters 0.019s (first 0.0
19s, compile 0.000s, decode 0.109s)
  BFGS               DIAGNQE                  OK Success 2.924s (first 2.92
9s, compile 0.000s, decode 0.106s)
  LBFGS              DIAGNQE                  OK Success 2.069s (first 2.06
1s, compile 0.000s, decode 0.105s)
  NelderMead         DIAGNQE                  OK MaxIters 30.108s (first 30
.108s, compile 0.000s, decode 0.107s)
  LBFGSB             DIAGNQE                       From worker 2:	 [rerun s
kipped: first run ended with Failure] [rerun skipped: first run ended with 
MaxIters]┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.001s, compile 0.000s, decode 0.104s)
  NLopt AUGLAG (LD_LBFGS) DIAGNQE                  OK MaxIters 0.019s (firs
t 0.020s, compile 0.000s, decode 0.116s)
  NLopt LD_SLSQP     DIAGNQE                       From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 11.582s (first 11.538s, compile 0.000s, decode 0.116s)
  NLopt LN_BOBYQA    DIAGNQE                  OK MaxIters 0.010s (first 0.0
10s, compile 0.000s, decode 0.105s)
  ConjugateGradient  DIAGNQE                  OK Success 0.449s (first 0.45
0s, compile 0.000s, decode 0.113s)
  IPNewton           DIAGNQE                       From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
 OK Success 19.974s (first 21.729s, compile 0.000s, decode 0.106s)
  Ipopt              DIAGPQB                  OK MaxIters 3.245s (first 3.2
61s, compile 0.000s, decode 0.112s)
  MadNLP             DIAGPQB                  OK MaxIters 9.596s (first 9.5
78s, compile 0.000s, decode 0.106s)
  NLopt LD_LBFGS     DIAGPQB                  OK MaxIters 0.853s (first 0.8
53s, compile 0.000s, decode 0.105s)
  BFGS               DIAGPQB                  OK Success 1.071s (first 1.18
1s, compile 0.000s, decode 0.106s)
  LBFGS              DIAGPQB                  OK Success 0.353s (first 0.35
2s, compile 0.000s, decode 0.105s)
  NelderMead         DIAGPQB                  OK MaxIters 30.051s (first 30
.051s, compile 0.000s, decode 0.110s)
  LBFGSB             DIAGPQB                       From worker 2:	 [rerun s
kipped: first run ended with MaxIters]┌ Info: Verbosity toggle: unsupported
_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK MaxIters 0.070s (first 0.070s, compile 0.000s, decode 0.106s)
  NLopt AUGLAG (LD_LBFGS) DIAGPQB                  OK MaxIters 0.856s (firs
t 0.857s, compile 0.000s, decode 0.104s)
  NLopt LD_SLSQP     DIAGPQB                  OK MaxTime 30.327s (first 30.
327s, compile 0.000s, decode 0.105s)
  NLopt LN_BOBYQA    DIAGPQB                  OK MaxIters 0.009s (first 0.0
10s, compile 0.000s, decode 0.105s)
  ConjugateGradient  DIAGPQB                  OK Success 1.233s (first 1.22
8s, compile 0.000s, decode 0.102s)
  IPNewton           DIAGPQB                       From worker 2:	 [rerun s
kipped: first run ended with MaxTime]┌ Warning: Verbosity toggle: missing_s
econd_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
 OK Success 1.222s (first 1.536s, compile 0.000s, decode 0.109s)
  Ipopt              DIAGPQT                  OK MaxIters 3.251s (first 3.2
54s, compile 0.000s, decode 0.108s)
  MadNLP             DIAGPQT                  OK MaxIters 9.792s (first 9.9
54s, compile 0.000s, decode 0.106s)
  NLopt LD_LBFGS     DIAGPQT                  OK Success 0.023s (first 0.02
4s, compile 0.000s, decode 0.105s)
  BFGS               DIAGPQT                  OK Success 0.279s (first 0.22
4s, compile 0.000s, decode 0.105s)
  LBFGS              DIAGPQT                  OK Success 0.033s (first 0.03
3s, compile 0.000s, decode 0.104s)
  NelderMead         DIAGPQT                  OK Success 12.936s (first 13.
088s, compile 0.000s, decode 0.107s)
  LBFGSB             DIAGPQT                       From worker 2:	┌ Info: V
erbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.021s (first 0.021s, compile 0.000s, decode 0.105s)
  NLopt AUGLAG (LD_LBFGS) DIAGPQT                  OK Success 0.032s (first
 0.033s, compile 0.000s, decode 0.106s)
  NLopt LD_SLSQP     DIAGPQT                  OK MaxTime 30.480s (first 30.
480s, compile 0.000s, decode 0.105s)
  NLopt LN_BOBYQA    DIAGPQT                  OK MaxIters 0.009s (first 0.0
10s, compile 0.000s, decode 0.106s)
  ConjugateGradient  DIAGPQT                  OK Success 0.031s (first 0.03
4s, compile 0.000s, decode 0.111s)
  IPNewton           DIAGPQT                       From worker 2:	 [rerun s
kipped: first run ended with MaxTime]┌ Warning: Verbosity toggle: missing_s
econd_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
 OK Success 1.599s (first 1.891s, compile 0.000s, decode 0.112s)
  Ipopt              GENROSEB                      From worker 2:	┌ Info: P
rojected CUTEst box start
      From worker 2:	│   problem = "GENROSEB"
      From worker 2:	│   raw_violation = 0.49800399202
      From worker 2:	└   changed = 350
 OK Success 0.068s (first 0.069s, compile 0.000s, decode 0.116s)
  MadNLP             GENROSEB                      From worker 2:	┌ Info: P
rojected CUTEst box start
      From worker 2:	│   problem = "GENROSEB"
      From worker 2:	│   raw_violation = 0.49800399202
      From worker 2:	└   changed = 350
 OK Success 0.052s (first 0.053s, compile 0.000s, decode 0.113s)
  NLopt LD_LBFGS     GENROSEB                      From worker 2:	┌ Info: P
rojected CUTEst box start
      From worker 2:	│   problem = "GENROSEB"
      From worker 2:	│   raw_violation = 0.49800399202
      From worker 2:	└   changed = 350
 OK Success 0.007s (first 0.007s, compile 0.000s, decode 0.115s)
  BFGS               GENROSEB                      From worker 2:	┌ Info: P
rojected CUTEst box start
      From worker 2:	│   problem = "GENROSEB"
      From worker 2:	│   raw_violation = 0.49800399202
      From worker 2:	└   changed = 350
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8, 9
, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 2
8, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 
47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84
, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 251, 252
, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267
, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282
, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297
, 298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312
, 313, 314, 315, 316, 317, 318, 319, 320, 321, 322, 323, 324, 325, 326, 327
, 328, 329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342
, 343, 344, 345, 346, 347, 348, 349, 350, 351, 352, 353, 354, 355, 356, 357
, 358, 359, 360, 361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372
, 373, 374, 375, 376, 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 387
, 388, 389, 390, 391, 392, 393, 394, 395, 396, 397, 398, 399, 400, 401, 402
, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413, 414, 415, 416, 417
, 418, 419, 420, 421, 422, 423, 424, 425, 426, 427, 428, 429, 430, 431, 432
, 433, 434, 435, 436, 437, 438, 439, 440, 441, 442, 443, 444, 445, 446, 447
, 448, 449, 450, 451, 452, 453, 454, 455, 456, 457, 458, 459, 460, 461, 462
, 463, 464, 465, 466, 467, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477
, 478, 479, 480, 481, 482, 483, 484, 485, 486, 487, 488, 489, 490, 491, 492
, 493, 494, 495, 496, 497, 498, 499, 500]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8, 9
, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 2
8, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 
47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84
, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 251, 252
, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267
, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282
, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297
, 298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312
, 313, 314, 315, 316, 317, 318, 319, 320, 321, 322, 323, 324, 325, 326, 327
, 328, 329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342
, 343, 344, 345, 346, 347, 348, 349, 350, 351, 352, 353, 354, 355, 356, 357
, 358, 359, 360, 361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372
, 373, 374, 375, 376, 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 387
, 388, 389, 390, 391, 392, 393, 394, 395, 396, 397, 398, 399, 400, 401, 402
, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413, 414, 415, 416, 417
, 418, 419, 420, 421, 422, 423, 424, 425, 426, 427, 428, 429, 430, 431, 432
, 433, 434, 435, 436, 437, 438, 439, 440, 441, 442, 443, 444, 445, 446, 447
, 448, 449, 450, 451, 452, 453, 454, 455, 456, 457, 458, 459, 460, 461, 462
, 463, 464, 465, 466, 467, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477
, 478, 479, 480, 481, 482, 483, 484, 485, 486, 487, 488, 489, 490, 491, 492
, 493, 494, 495, 496, 497, 498, 499, 500]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
 OK Success 0.798s (first 0.798s, compile 0.000s, decode 0.116s)
  LBFGS              GENROSEB                      From worker 2:	┌ Info: P
rojected CUTEst box start
      From worker 2:	│   problem = "GENROSEB"
      From worker 2:	│   raw_violation = 0.49800399202
      From worker 2:	└   changed = 350
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8, 9
, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 2
8, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 
47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84
, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 251, 252
, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267
, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282
, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297
, 298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312
, 313, 314, 315, 316, 317, 318, 319, 320, 321, 322, 323, 324, 325, 326, 327
, 328, 329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342
, 343, 344, 345, 346, 347, 348, 349, 350, 351, 352, 353, 354, 355, 356, 357
, 358, 359, 360, 361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372
, 373, 374, 375, 376, 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 387
, 388, 389, 390, 391, 392, 393, 394, 395, 396, 397, 398, 399, 400, 401, 402
, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413, 414, 415, 416, 417
, 418, 419, 420, 421, 422, 423, 424, 425, 426, 427, 428, 429, 430, 431, 432
, 433, 434, 435, 436, 437, 438, 439, 440, 441, 442, 443, 444, 445, 446, 447
, 448, 449, 450, 451, 452, 453, 454, 455, 456, 457, 458, 459, 460, 461, 462
, 463, 464, 465, 466, 467, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477
, 478, 479, 480, 481, 482, 483, 484, 485, 486, 487, 488, 489, 490, 491, 492
, 493, 494, 495, 496, 497, 498, 499, 500]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8, 9
, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 2
8, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 
47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84
, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 251, 252
, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267
, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282
, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297
, 298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312
, 313, 314, 315, 316, 317, 318, 319, 320, 321, 322, 323, 324, 325, 326, 327
, 328, 329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342
, 343, 344, 345, 346, 347, 348, 349, 350, 351, 352, 353, 354, 355, 356, 357
, 358, 359, 360, 361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372
, 373, 374, 375, 376, 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 387
, 388, 389, 390, 391, 392, 393, 394, 395, 396, 397, 398, 399, 400, 401, 402
, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413, 414, 415, 416, 417
, 418, 419, 420, 421, 422, 423, 424, 425, 426, 427, 428, 429, 430, 431, 432
, 433, 434, 435, 436, 437, 438, 439, 440, 441, 442, 443, 444, 445, 446, 447
, 448, 449, 450, 451, 452, 453, 454, 455, 456, 457, 458, 459, 460, 461, 462
, 463, 464, 465, 466, 467, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477
, 478, 479, 480, 481, 482, 483, 484, 485, 486, 487, 488, 489, 490, 491, 492
, 493, 494, 495, 496, 497, 498, 499, 500]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
 OK Success 1.182s (first 1.177s, compile 0.000s, decode 0.114s)
  NelderMead         GENROSEB                      From worker 2:	┌ Info: P
rojected CUTEst box start
      From worker 2:	│   problem = "GENROSEB"
      From worker 2:	│   raw_violation = 0.49800399202
      From worker 2:	└   changed = 350
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8, 9
, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 2
8, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 
47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84
, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 251, 252
, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267
, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282
, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297
, 298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312
, 313, 314, 315, 316, 317, 318, 319, 320, 321, 322, 323, 324, 325, 326, 327
, 328, 329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342
, 343, 344, 345, 346, 347, 348, 349, 350, 351, 352, 353, 354, 355, 356, 357
, 358, 359, 360, 361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372
, 373, 374, 375, 376, 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 387
, 388, 389, 390, 391, 392, 393, 394, 395, 396, 397, 398, 399, 400, 401, 402
, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413, 414, 415, 416, 417
, 418, 419, 420, 421, 422, 423, 424, 425, 426, 427, 428, 429, 430, 431, 432
, 433, 434, 435, 436, 437, 438, 439, 440, 441, 442, 443, 444, 445, 446, 447
, 448, 449, 450, 451, 452, 453, 454, 455, 456, 457, 458, 459, 460, 461, 462
, 463, 464, 465, 466, 467, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477
, 478, 479, 480, 481, 482, 483, 484, 485, 486, 487, 488, 489, 490, 491, 492
, 493, 494, 495, 496, 497, 498, 499, 500]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8, 9
, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 2
8, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 
47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84
, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 251, 252
, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267
, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282
, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297
, 298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312
, 313, 314, 315, 316, 317, 318, 319, 320, 321, 322, 323, 324, 325, 326, 327
, 328, 329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342
, 343, 344, 345, 346, 347, 348, 349, 350, 351, 352, 353, 354, 355, 356, 357
, 358, 359, 360, 361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372
, 373, 374, 375, 376, 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 387
, 388, 389, 390, 391, 392, 393, 394, 395, 396, 397, 398, 399, 400, 401, 402
, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413, 414, 415, 416, 417
, 418, 419, 420, 421, 422, 423, 424, 425, 426, 427, 428, 429, 430, 431, 432
, 433, 434, 435, 436, 437, 438, 439, 440, 441, 442, 443, 444, 445, 446, 447
, 448, 449, 450, 451, 452, 453, 454, 455, 456, 457, 458, 459, 460, 461, 462
, 463, 464, 465, 466, 467, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477
, 478, 479, 480, 481, 482, 483, 484, 485, 486, 487, 488, 489, 490, 491, 492
, 493, 494, 495, 496, 497, 498, 499, 500]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
 OK Success 0.006s (first 0.006s, compile 0.000s, decode 0.116s)
  LBFGSB             GENROSEB                      From worker 2:	┌ Info: P
rojected CUTEst box start
      From worker 2:	│   problem = "GENROSEB"
      From worker 2:	│   raw_violation = 0.49800399202
      From worker 2:	└   changed = 350
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.005s (first 0.005s, compile 0.000s, decode 0.119s)
  NLopt AUGLAG (LD_LBFGS) GENROSEB                      From worker 2:	┌ In
fo: Projected CUTEst box start
      From worker 2:	│   problem = "GENROSEB"
      From worker 2:	│   raw_violation = 0.49800399202
      From worker 2:	└   changed = 350
 OK Success 0.007s (first 0.008s, compile 0.000s, decode 0.119s)
  NLopt LD_SLSQP     GENROSEB                      From worker 2:	┌ Info: P
rojected CUTEst box start
      From worker 2:	│   problem = "GENROSEB"
      From worker 2:	│   raw_violation = 0.49800399202
      From worker 2:	└   changed = 350
 OK Success 24.029s (first 24.031s, compile 0.000s, decode 0.116s)
  NLopt LN_BOBYQA    GENROSEB                      From worker 2:	┌ Info: P
rojected CUTEst box start
      From worker 2:	│   problem = "GENROSEB"
      From worker 2:	│   raw_violation = 0.49800399202
      From worker 2:	└   changed = 350
 OK MaxIters 0.004s (first 0.005s, compile 0.000s, decode 0.112s)
  ConjugateGradient  GENROSEB                      From worker 2:	┌ Info: P
rojected CUTEst box start
      From worker 2:	│   problem = "GENROSEB"
      From worker 2:	│   raw_violation = 0.49800399202
      From worker 2:	└   changed = 350
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8, 9
, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 2
8, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 
47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84
, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 251, 252
, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267
, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282
, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297
, 298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312
, 313, 314, 315, 316, 317, 318, 319, 320, 321, 322, 323, 324, 325, 326, 327
, 328, 329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342
, 343, 344, 345, 346, 347, 348, 349, 350, 351, 352, 353, 354, 355, 356, 357
, 358, 359, 360, 361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372
, 373, 374, 375, 376, 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 387
, 388, 389, 390, 391, 392, 393, 394, 395, 396, 397, 398, 399, 400, 401, 402
, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413, 414, 415, 416, 417
, 418, 419, 420, 421, 422, 423, 424, 425, 426, 427, 428, 429, 430, 431, 432
, 433, 434, 435, 436, 437, 438, 439, 440, 441, 442, 443, 444, 445, 446, 447
, 448, 449, 450, 451, 452, 453, 454, 455, 456, 457, 458, 459, 460, 461, 462
, 463, 464, 465, 466, 467, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477
, 478, 479, 480, 481, 482, 483, 484, 485, 486, 487, 488, 489, 490, 491, 492
, 493, 494, 495, 496, 497, 498, 499, 500]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1, 2, 3, 4, 5, 6, 7, 8, 9
, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 2
8, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 
47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84
, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 251, 252
, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267
, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282
, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297
, 298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312
, 313, 314, 315, 316, 317, 318, 319, 320, 321, 322, 323, 324, 325, 326, 327
, 328, 329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342
, 343, 344, 345, 346, 347, 348, 349, 350, 351, 352, 353, 354, 355, 356, 357
, 358, 359, 360, 361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372
, 373, 374, 375, 376, 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 387
, 388, 389, 390, 391, 392, 393, 394, 395, 396, 397, 398, 399, 400, 401, 402
, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413, 414, 415, 416, 417
, 418, 419, 420, 421, 422, 423, 424, 425, 426, 427, 428, 429, 430, 431, 432
, 433, 434, 435, 436, 437, 438, 439, 440, 441, 442, 443, 444, 445, 446, 447
, 448, 449, 450, 451, 452, 453, 454, 455, 456, 457, 458, 459, 460, 461, 462
, 463, 464, 465, 466, 467, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477
, 478, 479, 480, 481, 482, 483, 484, 485, 486, 487, 488, 489, 490, 491, 492
, 493, 494, 495, 496, 497, 498, 499, 500]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
 OK Success 0.147s (first 0.149s, compile 0.000s, decode 0.112s)
  IPNewton           GENROSEB                      From worker 2:	┌ Info: P
rojected CUTEst box start
      From worker 2:	│   problem = "GENROSEB"
      From worker 2:	│   raw_violation = 0.49800399202
      From worker 2:	└   changed = 350
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
      From worker 2:	┌ Warning: Initial guess is not an interior point
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/ipnewton/ipnewton.jl:103
      From worker 2:	
      From worker 2:	Stacktrace:
      From worker 2:	  [1] initial_state(method::IPNewton{typeof(Optim.back
track_constrained_grad), Symbol}, options::Optim.Options{Float64, Optimizat
ionOptimJL.var"#_cb#_cb##2"{OptimizationCache{IPNewton{typeof(Optim.backtra
ck_constrained_grad), Symbol}, true, OptimizationFunction{true, NoAD, Optim
izationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationBase.var"#gra
d#204"{SciMLBase.NullParameters, OptimizationFunction{true, NoAD, Optimizat
ionNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#gr
ad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CU
TEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{
Float64}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, N
othing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBas
e.FullSpecialize}}, Nothing, OptimizationBase.var"#hess#206"{SciMLBase.Null
Parameters, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#f#2
"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Flo
at64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, 
Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, N
othing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLB
ase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing,
 Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, N
othing, OptimizationBase.var"#hv#208"{SciMLBase.NullParameters, Optimizatio
nFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}
, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, Optimi
zationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNL
PModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothin
g, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO
_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing, Nothing, Nothin
g, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OB
SERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, OptimizationBase
.ReInitCache{Vector{Float64}, SciMLBase.NullParameters}, Vector{Float64}, V
ector{Float64}, Nothing, Nothing, ObjSense, Bool, OptimizationBase.NullCall
back, Nothing, OptimizationVerbosity{true}, Nothing}, Base.RefValue{Int64}}
}, d::NLSolversBase.TwiceDifferentiable{Float64, Vector{Float64}, Float64, 
Matrix{Float64}, Vector{Float64}, Vector{Float64}}, constraints::NLSolversB
ase.TwiceDifferentiableConstraints{NLSolversBase.var"#TwiceDifferentiableCo
nstraints##5#TwiceDifferentiableConstraints##6", NLSolversBase.var"#TwiceDi
fferentiableConstraints##7#TwiceDifferentiableConstraints##8", NLSolversBas
e.var"#TwiceDifferentiableConstraints##9#TwiceDifferentiableConstraints##10
", Float64}, x0::Vector{Float64})
      From worker 2:	    @ Optim ~/.julia/packages/Optim/z6105/src/multivar
iate/solvers/constrained/ipnewton/ipnewton.jl:104
      From worker 2:	  [2] optimize(d::NLSolversBase.TwiceDifferentiable{Fl
oat64, Vector{Float64}, Float64, Matrix{Float64}, Vector{Float64}, Vector{F
loat64}}, constraints::NLSolversBase.TwiceDifferentiableConstraints{NLSolve
rsBase.var"#TwiceDifferentiableConstraints##5#TwiceDifferentiableConstraint
s##6", NLSolversBase.var"#TwiceDifferentiableConstraints##7#TwiceDifferenti
ableConstraints##8", NLSolversBase.var"#TwiceDifferentiableConstraints##9#T
wiceDifferentiableConstraints##10", Float64}, x0::Vector{Float64}, method::
IPNewton{typeof(Optim.backtrack_constrained_grad), Symbol}, options::Optim.
Options{Float64, OptimizationOptimJL.var"#_cb#_cb##2"{OptimizationCache{IPN
ewton{typeof(Optim.backtrack_constrained_grad), Symbol}, true, Optimization
Function{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}},
 OptimizationBase.var"#grad#204"{SciMLBase.NullParameters, OptimizationFunc
tion{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, Opt
imizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, Optimizatio
nNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPMode
ls.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME
), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, 
Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing, OptimizationBase.var
"#hess#206"{SciMLBase.NullParameters, OptimizationFunction{true, NoAD, Opti
mizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.va
r"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#
4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstM
odel{Float64}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Sci
MLBase.FullSpecialize}}, Nothing, OptimizationBase.var"#hv#208"{SciMLBase.N
ullParameters, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#
f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{
Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}
}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(Sci
MLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}
, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, t
ypeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpe
cialize}, OptimizationBase.ReInitCache{Vector{Float64}, SciMLBase.NullParam
eters}, Vector{Float64}, Vector{Float64}, Nothing, Nothing, ObjSense, Bool,
 OptimizationBase.NullCallback, Nothing, OptimizationVerbosity{true}, Nothi
ng}, Base.RefValue{Int64}}})
      From worker 2:	    @ Optim ~/.julia/packages/Optim/z6105/src/multivar
iate/solvers/constrained/ipnewton/interior.jl:252
      From worker 2:	  [3] __solve(cache::OptimizationCache{IPNewton{typeof
(Optim.backtrack_constrained_grad), Symbol}, true, OptimizationFunction{tru
e, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, Optimizatio
nBase.var"#grad#204"{SciMLBase.NullParameters, OptimizationFunction{true, N
oAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLP
Models.var"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.v
ar"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5
"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, SciMLBase.FullSpecialize}}, Nothing, OptimizationBase.var"#hess#206"{
SciMLBase.NullParameters, OptimizationFunction{true, NoAD, OptimizationNLPM
odels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{C
UTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstMod
el{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64
}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing,
 typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullS
pecialize}}, Nothing, OptimizationBase.var"#hv#208"{SciMLBase.NullParameter
s, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstM
odel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, N
othing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, 
OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, N
othing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAU
LT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing,
 Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing, N
othing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLB
ase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing,
 Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, Op
timizationBase.ReInitCache{Vector{Float64}, SciMLBase.NullParameters}, Vect
or{Float64}, Vector{Float64}, Nothing, Nothing, ObjSense, Bool, Optimizatio
nBase.NullCallback, Nothing, OptimizationVerbosity{true}, Nothing})
      From worker 2:	    @ OptimizationOptimJL ~/.julia/packages/Optimizati
onOptimJL/b2I2H/src/OptimizationOptimJL.jl:563
      From worker 2:	  [4] solve!
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:255 [inlined]
      From worker 2:	  [5] #solve_call#9
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:301 [inlined]
      From worker 2:	  [6] solve_call
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:288 [inlined]
      From worker 2:	  [7] #solve_up#8
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:284 [inlined]
      From worker 2:	  [8] solve_up
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:275 [inlined]
      From worker 2:	  [9] #solve#2
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:76 [inlined]
      From worker 2:	 [10] solve_once(prob::OptimizationProblem{true, Optim
izationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Flo
at64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, 
OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, Optimiza
tionNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSER
VED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, Vector{Float64}, Sc
iMLBase.NullParameters, Vector{Float64}, Vector{Float64}, Nothing, Nothing,
 Nothing, ObjSense, Nothing, @Kwargs{}}, solver_name::String; maxtime::Floa
t64)
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:484
      From worker 2:	 [11] (::var"#39#40"{Float64, String})()
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:654
      From worker 2:	 [12] with_logstate(f::var"#39#40"{Float64, String}, l
ogstate::Base.CoreLogging.LogState)
      From worker 2:	    @ Base.CoreLogging ./logging/logging.jl:542
      From worker 2:	 [13] with_logger
      From worker 2:	    @ ./logging/logging.jl:653 [inlined]
      From worker 2:	 [14] run_single_solve(problem_name::String, solver_na
me::String; maxtime::Float64)
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:653
      From worker 2:	 [15] top-level scope
      From worker 2:	    @ none:1
      From worker 2:	 [16] eval(m::Module, e::Any)
      From worker 2:	    @ Core ./boot.jl:489
      From worker 2:	 [17] (::Distributed.var"#handle_msg##4#handle_msg##5"
{Distributed.CallMsg{:call_fetch}})()
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:287
      From worker 2:	 [18] run_work_thunk(thunk::Distributed.var"#handle_ms
g##4#handle_msg##5"{Distributed.CallMsg{:call_fetch}}, print_error::Bool)
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:70
      From worker 2:	 [19] (::Distributed.var"#handle_msg##2#handle_msg##3"
{Distributed.CallMsg{:call_fetch}, Distributed.MsgHeader, Sockets.TCPSocket
})()
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:287
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
      From worker 2:	┌ Warning: Initial guess is not an interior point
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/ipnewton/ipnewton.jl:103
      From worker 2:	
      From worker 2:	Stacktrace:
      From worker 2:	  [1] initial_state(method::IPNewton{typeof(Optim.back
track_constrained_grad), Symbol}, options::Optim.Options{Float64, Optimizat
ionOptimJL.var"#_cb#_cb##2"{OptimizationCache{IPNewton{typeof(Optim.backtra
ck_constrained_grad), Symbol}, true, OptimizationFunction{true, NoAD, Optim
izationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationBase.var"#gra
d#204"{SciMLBase.NullParameters, OptimizationFunction{true, NoAD, Optimizat
ionNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#gr
ad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CU
TEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{
Float64}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, N
othing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBas
e.FullSpecialize}}, Nothing, OptimizationBase.var"#hess#206"{SciMLBase.Null
Parameters, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#f#2
"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Flo
at64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, 
Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, N
othing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLB
ase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing,
 Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, N
othing, OptimizationBase.var"#hv#208"{SciMLBase.NullParameters, Optimizatio
nFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}
, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, Optimi
zationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNL
PModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothin
g, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO
_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing, Nothing, Nothin
g, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OB
SERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, OptimizationBase
.ReInitCache{Vector{Float64}, SciMLBase.NullParameters}, Vector{Float64}, V
ector{Float64}, Nothing, Nothing, ObjSense, Bool, OptimizationBase.NullCall
back, Nothing, OptimizationVerbosity{true}, Nothing}, Base.RefValue{Int64}}
}, d::NLSolversBase.TwiceDifferentiable{Float64, Vector{Float64}, Float64, 
Matrix{Float64}, Vector{Float64}, Vector{Float64}}, constraints::NLSolversB
ase.TwiceDifferentiableConstraints{NLSolversBase.var"#TwiceDifferentiableCo
nstraints##5#TwiceDifferentiableConstraints##6", NLSolversBase.var"#TwiceDi
fferentiableConstraints##7#TwiceDifferentiableConstraints##8", NLSolversBas
e.var"#TwiceDifferentiableConstraints##9#TwiceDifferentiableConstraints##10
", Float64}, x0::Vector{Float64})
      From worker 2:	    @ Optim ~/.julia/packages/Optim/z6105/src/multivar
iate/solvers/constrained/ipnewton/ipnewton.jl:104
      From worker 2:	  [2] optimize(d::NLSolversBase.TwiceDifferentiable{Fl
oat64, Vector{Float64}, Float64, Matrix{Float64}, Vector{Float64}, Vector{F
loat64}}, constraints::NLSolversBase.TwiceDifferentiableConstraints{NLSolve
rsBase.var"#TwiceDifferentiableConstraints##5#TwiceDifferentiableConstraint
s##6", NLSolversBase.var"#TwiceDifferentiableConstraints##7#TwiceDifferenti
ableConstraints##8", NLSolversBase.var"#TwiceDifferentiableConstraints##9#T
wiceDifferentiableConstraints##10", Float64}, x0::Vector{Float64}, method::
IPNewton{typeof(Optim.backtrack_constrained_grad), Symbol}, options::Optim.
Options{Float64, OptimizationOptimJL.var"#_cb#_cb##2"{OptimizationCache{IPN
ewton{typeof(Optim.backtrack_constrained_grad), Symbol}, true, Optimization
Function{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}},
 OptimizationBase.var"#grad#204"{SciMLBase.NullParameters, OptimizationFunc
tion{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, Opt
imizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, Optimizatio
nNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPMode
ls.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME
), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, 
Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing, OptimizationBase.var
"#hess#206"{SciMLBase.NullParameters, OptimizationFunction{true, NoAD, Opti
mizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.va
r"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#
4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstM
odel{Float64}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Sci
MLBase.FullSpecialize}}, Nothing, OptimizationBase.var"#hv#208"{SciMLBase.N
ullParameters, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#
f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{
Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}
}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(Sci
MLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}
, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, t
ypeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpe
cialize}, OptimizationBase.ReInitCache{Vector{Float64}, SciMLBase.NullParam
eters}, Vector{Float64}, Vector{Float64}, Nothing, Nothing, ObjSense, Bool,
 OptimizationBase.NullCallback, Nothing, OptimizationVerbosity{true}, Nothi
ng}, Base.RefValue{Int64}}})
      From worker 2:	    @ Optim ~/.julia/packages/Optim/z6105/src/multivar
iate/solvers/constrained/ipnewton/interior.jl:252
      From worker 2:	  [3] __solve(cache::OptimizationCache{IPNewton{typeof
(Optim.backtrack_constrained_grad), Symbol}, true, OptimizationFunction{tru
e, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, Optimizatio
nBase.var"#grad#204"{SciMLBase.NullParameters, OptimizationFunction{true, N
oAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLP
Models.var"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.v
ar"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5
"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, SciMLBase.FullSpecialize}}, Nothing, OptimizationBase.var"#hess#206"{
SciMLBase.NullParameters, OptimizationFunction{true, NoAD, OptimizationNLPM
odels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{C
UTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstMod
el{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64
}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing,
 typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullS
pecialize}}, Nothing, OptimizationBase.var"#hv#208"{SciMLBase.NullParameter
s, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstM
odel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, N
othing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, 
OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, N
othing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAU
LT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing,
 Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing, N
othing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLB
ase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing,
 Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, Op
timizationBase.ReInitCache{Vector{Float64}, SciMLBase.NullParameters}, Vect
or{Float64}, Vector{Float64}, Nothing, Nothing, ObjSense, Bool, Optimizatio
nBase.NullCallback, Nothing, OptimizationVerbosity{true}, Nothing})
      From worker 2:	    @ OptimizationOptimJL ~/.julia/packages/Optimizati
onOptimJL/b2I2H/src/OptimizationOptimJL.jl:563
      From worker 2:	  [4] solve!
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:255 [inlined]
      From worker 2:	  [5] #solve_call#9
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:301 [inlined]
      From worker 2:	  [6] solve_call
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:288 [inlined]
      From worker 2:	  [7] #solve_up#8
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:284 [inlined]
      From worker 2:	  [8] solve_up
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:275 [inlined]
      From worker 2:	  [9] #solve#2
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:76 [inlined]
      From worker 2:	 [10] solve_once(prob::OptimizationProblem{true, Optim
izationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Flo
at64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, 
OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, Optimiza
tionNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSER
VED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, Vector{Float64}, Sc
iMLBase.NullParameters, Vector{Float64}, Vector{Float64}, Nothing, Nothing,
 Nothing, ObjSense, Nothing, @Kwargs{}}, solver_name::String; maxtime::Floa
t64)
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:484
      From worker 2:	 [11] (::var"#41#42"{Float64, String})()
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:668
      From worker 2:	 [12] with_logstate(f::var"#41#42"{Float64, String}, l
ogstate::Base.CoreLogging.LogState)
      From worker 2:	    @ Base.CoreLogging ./logging/logging.jl:542
      From worker 2:	 [13] with_logger
      From worker 2:	    @ ./logging/logging.jl:653 [inlined]
      From worker 2:	 [14] run_single_solve(problem_name::String, solver_na
me::String; maxtime::Float64)
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:667
      From worker 2:	 [15] top-level scope
      From worker 2:	    @ none:1
      From worker 2:	 [16] eval(m::Module, e::Any)
      From worker 2:	    @ Core ./boot.jl:489
      From worker 2:	 [17] (::Distributed.var"#handle_msg##4#handle_msg##5"
{Distributed.CallMsg{:call_fetch}})()
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:287
      From worker 2:	 [18] run_work_thunk(thunk::Distributed.var"#handle_ms
g##4#handle_msg##5"{Distributed.CallMsg{:call_fetch}}, print_error::Bool)
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:70
      From worker 2:	 [19] (::Distributed.var"#handle_msg##2#handle_msg##3"
{Distributed.CallMsg{:call_fetch}, Distributed.MsgHeader, Sockets.TCPSocket
})()
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:287
 OK MaxIters 5.793s (first 6.196s, compile 0.000s, decode 0.112s)
  Ipopt              HARKERP2                 OK Success 0.234s (first 0.23
6s, compile 0.000s, decode 2.246s)
  MadNLP             HARKERP2                 OK Success 0.279s (first 0.28
0s, compile 0.000s, decode 2.081s)
  NLopt LD_LBFGS     HARKERP2                 OK MaxIters 1.480s (first 1.4
77s, compile 0.000s, decode 2.118s)
  BFGS               HARKERP2                 OK MaxIters 41.681s (first 41
.681s, compile 0.000s, decode 2.078s)
  LBFGS              HARKERP2                 OK Success 0.737s (first 0.73
8s, compile 0.000s, decode 2.075s)
  NelderMead         HARKERP2                 OK MaxIters 30.065s (first 30
.065s, compile 0.000s, decode 2.127s)
  LBFGSB             HARKERP2                      From worker 2:	 [rerun s
kipped: first run ended with MaxIters] [rerun skipped: first run ended with
 MaxIters]┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.024s (first 0.024s, compile 0.000s, decode 2.089s)
  NLopt AUGLAG (LD_LBFGS) HARKERP2                 OK MaxIters 1.507s (firs
t 1.510s, compile 0.000s, decode 2.072s)
  NLopt LD_SLSQP     HARKERP2                 OK Success 10.933s (first 11.
521s, compile 0.000s, decode 2.080s)
  NLopt LN_BOBYQA    HARKERP2                 OK MaxIters 0.192s (first 0.1
94s, compile 0.000s, decode 2.276s)
  ConjugateGradient  HARKERP2                 OK Success 0.368s (first 0.36
9s, compile 0.000s, decode 2.139s)
  IPNewton           HARKERP2                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
 OK Failure 32.621s (first 32.621s, compile 0.000s, decode 2.133s)
  Ipopt              POWELLBC                 OK Failure 0.006s (first 0.00
5s, compile 0.000s, decode 0.647s)
  MadNLP             POWELLBC                 OK Failure 0.007s (first 0.00
5s, compile 0.000s, decode 0.643s)
  NLopt LD_LBFGS     POWELLBC                 OK MaxIters 2.059s (first 2.0
70s, compile 0.000s, decode 0.651s)
  BFGS               POWELLBC                      From worker 2:	 [rerun s
kipped: first run ended with Failure]┌ Warning: Initial position cannot be 
on the boundary of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1000]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
 OK Failure 33.384s (first 33.384s, compile 0.000s, decode 0.648s)
  LBFGS              POWELLBC                      From worker 2:	 [rerun s
kipped: first run ended with Failure]┌ Warning: Initial position cannot be 
on the boundary of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1000]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1000]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
 OK Success 16.577s (first 16.512s, compile 0.000s, decode 0.643s)
  NelderMead         POWELLBC                      From worker 2:	┌ Warning
: Initial position cannot be on the boundary of the box. Moving elements to
 the interior.
      From worker 2:	│ Element indices affected: [1000]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
 OK Failure 30.056s (first 30.056s, compile 0.000s, decode 0.654s)
  LBFGSB             POWELLBC                      From worker 2:	 [rerun s
kipped: first run ended with Failure]┌ Info: Verbosity toggle: unsupported_
kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Warning: Verbosity toggle: singularity_at_bounds 
      From worker 2:	│  LBFGSB encountered Inf/NaN values during optimizati
on (likely due to function singularity at bounds). The solution has not mov
ed from the initial point. Consider using bounds that exclude singularities
.
      From worker 2:	└ @ OptimizationLBFGSB ~/.julia/packages/OptimizationL
BFGSB/Joheo/src/OptimizationLBFGSB.jl:278
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Warning: Verbosity toggle: singularity_at_bounds 
      From worker 2:	│  LBFGSB encountered Inf/NaN values during optimizati
on (likely due to function singularity at bounds). The solution has not mov
ed from the initial point. Consider using bounds that exclude singularities
.
      From worker 2:	└ @ OptimizationLBFGSB ~/.julia/packages/OptimizationL
BFGSB/Joheo/src/OptimizationLBFGSB.jl:278
 OK Failure 0.006s (first 0.006s, compile 0.000s, decode 0.643s)
  NLopt AUGLAG (LD_LBFGS) POWELLBC                 OK MaxIters 2.058s (firs
t 2.063s, compile 0.000s, decode 0.650s)
  NLopt LD_SLSQP     POWELLBC                      From worker 2:	┌ Warning
: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
      From worker 2:	┌ Warning: Verbosity toggle: convergence_failure 
      From worker 2:	│  NLopt failed to converge: FAILURE
      From worker 2:	└ @ OptimizationNLopt ~/.julia/packages/OptimizationNL
opt/ah6Sq/src/OptimizationNLopt.jl:285
 OK Failure 9.640s (first 9.639s, compile 0.000s, decode 0.650s)
  NLopt LN_BOBYQA    POWELLBC                 OK MaxIters 0.337s (first 0.3
37s, compile 0.000s, decode 0.646s)
  ConjugateGradient  POWELLBC                      From worker 2:	┌ Warning
: Initial position cannot be on the boundary of the box. Moving elements to
 the interior.
      From worker 2:	│ Element indices affected: [1000]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
      From worker 2:	┌ Warning: Initial position cannot be on the boundary 
of the box. Moving elements to the interior.
      From worker 2:	│ Element indices affected: [1000]
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/fminbox.jl:459
 OK Success 12.772s (first 12.874s, compile 0.000s, decode 0.681s)
  IPNewton           POWELLBC                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
      From worker 2:	┌ Warning: Initial guess is not an interior point
      From worker 2:	└ @ Optim ~/.julia/packages/Optim/z6105/src/multivaria
te/solvers/constrained/ipnewton/ipnewton.jl:103
      From worker 2:	
      From worker 2:	Stacktrace:
      From worker 2:	  [1] initial_state(method::IPNewton{typeof(Optim.back
track_constrained_grad), Symbol}, options::Optim.Options{Float64, Optimizat
ionOptimJL.var"#_cb#_cb##2"{OptimizationCache{IPNewton{typeof(Optim.backtra
ck_constrained_grad), Symbol}, true, OptimizationFunction{true, NoAD, Optim
izationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationBase.var"#gra
d#204"{SciMLBase.NullParameters, OptimizationFunction{true, NoAD, Optimizat
ionNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#gr
ad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CU
TEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{
Float64}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, N
othing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBas
e.FullSpecialize}}, Nothing, OptimizationBase.var"#hess#206"{SciMLBase.Null
Parameters, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#f#2
"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Flo
at64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, 
Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, N
othing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLB
ase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing,
 Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, N
othing, OptimizationBase.var"#hv#208"{SciMLBase.NullParameters, Optimizatio
nFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}
, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, Optimi
zationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNL
PModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothin
g, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO
_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing, Nothing, Nothin
g, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OB
SERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, OptimizationBase
.ReInitCache{Vector{Float64}, SciMLBase.NullParameters}, Vector{Float64}, V
ector{Float64}, Nothing, Nothing, ObjSense, Bool, OptimizationBase.NullCall
back, Nothing, OptimizationVerbosity{true}, Nothing}, Base.RefValue{Int64}}
}, d::NLSolversBase.TwiceDifferentiable{Float64, Vector{Float64}, Float64, 
Matrix{Float64}, Vector{Float64}, Vector{Float64}}, constraints::NLSolversB
ase.TwiceDifferentiableConstraints{NLSolversBase.var"#TwiceDifferentiableCo
nstraints##5#TwiceDifferentiableConstraints##6", NLSolversBase.var"#TwiceDi
fferentiableConstraints##7#TwiceDifferentiableConstraints##8", NLSolversBas
e.var"#TwiceDifferentiableConstraints##9#TwiceDifferentiableConstraints##10
", Float64}, x0::Vector{Float64})
      From worker 2:	    @ Optim ~/.julia/packages/Optim/z6105/src/multivar
iate/solvers/constrained/ipnewton/ipnewton.jl:104
      From worker 2:	  [2] optimize(d::NLSolversBase.TwiceDifferentiable{Fl
oat64, Vector{Float64}, Float64, Matrix{Float64}, Vector{Float64}, Vector{F
loat64}}, constraints::NLSolversBase.TwiceDifferentiableConstraints{NLSolve
rsBase.var"#TwiceDifferentiableConstraints##5#TwiceDifferentiableConstraint
s##6", NLSolversBase.var"#TwiceDifferentiableConstraints##7#TwiceDifferenti
ableConstraints##8", NLSolversBase.var"#TwiceDifferentiableConstraints##9#T
wiceDifferentiableConstraints##10", Float64}, x0::Vector{Float64}, method::
IPNewton{typeof(Optim.backtrack_constrained_grad), Symbol}, options::Optim.
Options{Float64, OptimizationOptimJL.var"#_cb#_cb##2"{OptimizationCache{IPN
ewton{typeof(Optim.backtrack_constrained_grad), Symbol}, true, Optimization
Function{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}},
 OptimizationBase.var"#grad#204"{SciMLBase.NullParameters, OptimizationFunc
tion{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, Opt
imizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, Optimizatio
nNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPMode
ls.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME
), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, 
Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing, OptimizationBase.var
"#hess#206"{SciMLBase.NullParameters, OptimizationFunction{true, NoAD, Opti
mizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.va
r"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#
4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstM
odel{Float64}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Sci
MLBase.FullSpecialize}}, Nothing, OptimizationBase.var"#hv#208"{SciMLBase.N
ullParameters, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#
f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{
Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}
}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(Sci
MLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}
, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, t
ypeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpe
cialize}, OptimizationBase.ReInitCache{Vector{Float64}, SciMLBase.NullParam
eters}, Vector{Float64}, Vector{Float64}, Nothing, Nothing, ObjSense, Bool,
 OptimizationBase.NullCallback, Nothing, OptimizationVerbosity{true}, Nothi
ng}, Base.RefValue{Int64}}})
      From worker 2:	    @ Optim ~/.julia/packages/Optim/z6105/src/multivar
iate/solvers/constrained/ipnewton/interior.jl:252
      From worker 2:	  [3] __solve(cache::OptimizationCache{IPNewton{typeof
(Optim.backtrack_constrained_grad), Symbol}, true, OptimizationFunction{tru
e, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, Optimizatio
nBase.var"#grad#204"{SciMLBase.NullParameters, OptimizationFunction{true, N
oAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLP
Models.var"#grad#3"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.v
ar"#hess#4"{CUTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5
"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, SciMLBase.FullSpecialize}}, Nothing, OptimizationBase.var"#hess#206"{
SciMLBase.NullParameters, OptimizationFunction{true, NoAD, OptimizationNLPM
odels.var"#f#2"{CUTEstModel{Float64}}, OptimizationNLPModels.var"#grad#3"{C
UTEstModel{Float64}}, Nothing, OptimizationNLPModels.var"#hess#4"{CUTEstMod
el{Float64}}, Nothing, OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64
}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing,
 typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullS
pecialize}}, Nothing, OptimizationBase.var"#hv#208"{SciMLBase.NullParameter
s, OptimizationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstM
odel{Float64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, N
othing, OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, 
OptimizationNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, N
othing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAU
LT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing,
 Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}}, Nothing, N
othing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLB
ase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing,
 Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, Op
timizationBase.ReInitCache{Vector{Float64}, SciMLBase.NullParameters}, Vect
or{Float64}, Vector{Float64}, Nothing, Nothing, ObjSense, Bool, Optimizatio
nBase.NullCallback, Nothing, OptimizationVerbosity{true}, Nothing})
      From worker 2:	    @ OptimizationOptimJL ~/.julia/packages/Optimizati
onOptimJL/b2I2H/src/OptimizationOptimJL.jl:563
      From worker 2:	  [4] solve!
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:255 [inlined]
      From worker 2:	  [5] #solve_call#9
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:301 [inlined]
      From worker 2:	  [6] solve_call
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:288 [inlined]
      From worker 2:	  [7] #solve_up#8
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:284 [inlined]
      From worker 2:	  [8] solve_up
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:275 [inlined]
      From worker 2:	  [9] #solve#2
      From worker 2:	    @ ~/.julia/packages/OptimizationBase/8JO8r/src/sol
ve.jl:76 [inlined]
      From worker 2:	 [10] solve_once(prob::OptimizationProblem{true, Optim
izationFunction{true, NoAD, OptimizationNLPModels.var"#f#2"{CUTEstModel{Flo
at64}}, OptimizationNLPModels.var"#grad#3"{CUTEstModel{Float64}}, Nothing, 
OptimizationNLPModels.var"#hess#4"{CUTEstModel{Float64}}, Nothing, Optimiza
tionNLPModels.var"#hv#5"{CUTEstModel{Float64}}, Nothing, Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSER
VED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, Vector{Float64}, Sc
iMLBase.NullParameters, Vector{Float64}, Vector{Float64}, Nothing, Nothing,
 Nothing, ObjSense, Nothing, @Kwargs{}}, solver_name::String; maxtime::Floa
t64)
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:484
      From worker 2:	 [11] (::var"#39#40"{Float64, String})()
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:654
      From worker 2:	 [12] with_logstate(f::var"#39#40"{Float64, String}, l
ogstate::Base.CoreLogging.LogState)
      From worker 2:	    @ Base.CoreLogging ./logging/logging.jl:542
      From worker 2:	 [13] with_logger
      From worker 2:	    @ ./logging/logging.jl:653 [inlined]
      From worker 2:	 [14] run_single_solve(problem_name::String, solver_na
me::String; maxtime::Float64)
      From worker 2:	    @ Main ~/.local/share/fleet/sciml-benchmark-runner
/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/OptimizationCUTEst/
cutest_benchmark_utils.jl:653
      From worker 2:	 [15] top-level scope
      From worker 2:	    @ none:1
      From worker 2:	 [16] eval(m::Module, e::Any)
      From worker 2:	    @ Core ./boot.jl:489
      From worker 2:	 [17] (::Distributed.var"#handle_msg##4#handle_msg##5"
{Distributed.CallMsg{:call_fetch}})()
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:287
      From worker 2:	 [18] run_work_thunk(thunk::Distributed.var"#handle_ms
g##4#handle_msg##5"{Distributed.CallMsg{:call_fetch}}, print_error::Bool)
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:70
      From worker 2:	 [19] (::Distributed.var"#handle_msg##2#handle_msg##3"
{Distributed.CallMsg{:call_fetch}, Distributed.MsgHeader, Sockets.TCPSocket
})()
      From worker 2:	    @ Distributed ~/.local/share/fleet/sciml-benchmark
-runner/_work/_tool/julia/1.12.7/x64/share/julia/stdlib/v1.12/Distributed/s
rc/process_messages.jl:287
 OK Failure 30.137s (first 30.137s, compile 0.000s, decode 0.651s)
  Ipopt              PROBPENL                 OK Success 0.006s (first 0.00
8s, compile 0.000s, decode 0.118s)
  MadNLP             PROBPENL                 OK Success 0.006s (first 0.00
6s, compile 0.000s, decode 0.122s)
  NLopt LD_LBFGS     PROBPENL                 OK Success 0.000s (first 0.00
0s, compile 0.000s, decode 0.136s)
  BFGS               PROBPENL                 OK Success 0.462s (first 0.44
7s, compile 0.000s, decode 0.133s)
  LBFGS              PROBPENL                 OK Success 0.179s (first 0.17
6s, compile 0.000s, decode 0.123s)
  NelderMead         PROBPENL                 OK Success 0.040s (first 0.04
1s, compile 0.000s, decode 0.120s)
  LBFGSB             PROBPENL                      From worker 2:	 [rerun s
kipped: first run ended with Failure]┌ Info: Verbosity toggle: unsupported_
kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.000s (first 0.000s, compile 0.000s, decode 0.122s)
  NLopt AUGLAG (LD_LBFGS) PROBPENL                 OK Success 0.012s (first
 0.012s, compile 0.000s, decode 0.119s)
  NLopt LD_SLSQP     PROBPENL                 OK Success 0.829s (first 0.83
0s, compile 0.000s, decode 0.121s)
  NLopt LN_BOBYQA    PROBPENL                 OK MaxIters 0.005s (first 0.0
06s, compile 0.000s, decode 0.123s)
  ConjugateGradient  PROBPENL                 OK Success 0.040s (first 0.04
0s, compile 0.000s, decode 0.119s)
  IPNewton           PROBPENL                      From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
      From worker 2:	┌ Warning: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
 OK Success 0.638s (first 0.652s, compile 0.000s, decode 0.118s)
  Ipopt              SINEALI                  OK Success 0.065s (first 0.06
6s, compile 0.000s, decode 0.120s)
  MadNLP             SINEALI                  OK Success 0.152s (first 0.15
2s, compile 0.000s, decode 0.118s)
  NLopt LD_LBFGS     SINEALI                  OK Success 0.002s (first 0.00
2s, compile 0.000s, decode 0.117s)
  BFGS               SINEALI                  OK Success 0.675s (first 0.68
4s, compile 0.000s, decode 0.117s)
  LBFGS              SINEALI                  OK Success 0.108s (first 0.10
9s, compile 0.000s, decode 0.120s)
  NelderMead         SINEALI                  OK MaxIters 33.631s (first 33
.631s, compile 0.000s, decode 0.117s)
  LBFGSB             SINEALI                       From worker 2:	 [rerun s
kipped: first run ended with MaxIters]┌ Info: Verbosity toggle: unsupported
_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
      From worker 2:	┌ Info: Verbosity toggle: unsupported_kwargs 
      From worker 2:	└  common maxtime is currently not used by LBFGSB(10, 
0.5, 10.0, -1.0e20, 1.0e20, 0.0, 1.0e20, 1.0e-8)
 OK Success 0.001s (first 0.001s, compile 0.000s, decode 0.116s)
  NLopt AUGLAG (LD_LBFGS) SINEALI                  OK Success 0.003s (first
 0.003s, compile 0.000s, decode 0.116s)
  NLopt LD_SLSQP     SINEALI                  OK Success 24.007s (first 24.
487s, compile 0.000s, decode 0.130s)
  NLopt LN_BOBYQA    SINEALI                  OK MaxIters 0.015s (first 0.0
16s, compile 0.000s, decode 0.120s)
  ConjugateGradient  SINEALI                  OK Success 0.031s (first 0.03
2s, compile 0.000s, decode 0.118s)
  IPNewton           SINEALI                       From worker 2:	┌ Warning
: Verbosity toggle: missing_second_order_ad 
      From worker 2:	│  The selected optimization algorithm requires second
 order derivatives, but `SecondOrder` ADtype was not provided. So a `Second
Order` with NoAD() for both inner and outer will be created, this can be su
boptimal and not work in some cases so an explicit `SecondOrder` ADtype is 
recommended.
      From worker 2:	└ @ OptimizationBase ~/.julia/packages/OptimizationBas
e/8JO8r/src/cache.jl:140
 OK Failure 30.161s (first 30.161s, compile 0.000s, decode 0.122s)
  box bounded: 351/360 attempted rows completed (97.5%); status: OK=351, FA
ILED=9
360×19 DataFrame
 Row │ category     problem   solver                   solver_class        
  n ⋯
     │ String       String    String                   String              
  I ⋯
─────┼─────────────────────────────────────────────────────────────────────
─────
   1 │ box bounded  AIRCRFTB  Ipopt                    interior point      
    ⋯
   2 │ box bounded  AIRCRFTB  MadNLP                   interior point
   3 │ box bounded  AIRCRFTB  NLopt LD_LBFGS           quasi-Newton
   4 │ box bounded  AIRCRFTB  BFGS                     quasi-Newton
   5 │ box bounded  AIRCRFTB  LBFGS                    quasi-Newton        
    ⋯
   6 │ box bounded  AIRCRFTB  NelderMead               derivative-free
   7 │ box bounded  AIRCRFTB  LBFGSB                   quasi-Newton
   8 │ box bounded  AIRCRFTB  NLopt AUGLAG (LD_LBFGS)  augmented Lagrangian
  ⋮  │      ⋮          ⋮                 ⋮                      ⋮          
    ⋱
 354 │ box bounded  SINEALI   NelderMead               derivative-free     
    ⋯
 355 │ box bounded  SINEALI   LBFGSB                   quasi-Newton
 356 │ box bounded  SINEALI   NLopt AUGLAG (LD_LBFGS)  augmented Lagrangian
 357 │ box bounded  SINEALI   NLopt LD_SLSQP           sequential quadratic
 358 │ box bounded  SINEALI   NLopt LN_BOBYQA          derivative-free     
    ⋯
 359 │ box bounded  SINEALI   ConjugateGradient        conjugate gradient
 360 │ box bounded  SINEALI   IPNewton                 interior point
                                                 15 columns and 345 rows om
itted
```





## Summary

`summarize_results` groups rows by category, solver class, and solver. `completion_rate`
is the share of runs with `status == "OK"`, `success_rate` is the share of runs whose
return code is in `SUCCESS_RETCODES` (`Success`, `Terminated`, `FirstOrderOptimal`), and
`verified_success_rate` further checks solution quality: constraint and bound violation
at most `FEAS_TOL` (`1e-6`), and either projected gradient norm at most `OPT_TOL` (`1e-5`)
or relative objective gap at most `GAP_TOL` (`1e-6`) from the best feasible objective found
for that problem. `median_secs` is the median attempted-run time; `median_compile_secs`
and `total_compile_secs` cover rows with recorded first-solve compilation timings.

```julia
box_summary = summarize_results(box_results)

plot_solve_times(box_results, "CUTEst box-bounded Optimization.jl solve time")
plot_success_rates(box_summary, "CUTEst box-bounded Optimization.jl success rate")
plot_compile_times(box_results, "CUTEst box-bounded Optimization.jl compile time")
plot_performance_profile(box_results,
    "CUTEst box-bounded Optimization.jl performance profile")
plot_work_precision(box_results, "CUTEst box-bounded Optimization.jl work-precision";
    metric = :grad_norm)
```

```
Return code distribution:
  Success: 269
  MaxIters: 56
  Failure: 18
  FAILED: 9
  Infeasible: 5
  MaxTime: 3

Summary (local convergence-based solvers; success = return code in FirstOrd
erOptimal/Success/Terminated):
12×14 DataFrame
 Row │ category     solver_class          solver                   complete
d_r ⋯
     │ String       String                String                   Int64   
    ⋯
─────┼─────────────────────────────────────────────────────────────────────
─────
   1 │ box bounded  augmented Lagrangian  NLopt AUGLAG (LD_LBFGS)          
    ⋯
   2 │ box bounded  conjugate gradient    ConjugateGradient
   3 │ box bounded  derivative-free       NLopt LN_BOBYQA
   4 │ box bounded  derivative-free       NelderMead
   5 │ box bounded  interior point        IPNewton                         
    ⋯
   6 │ box bounded  interior point        Ipopt
   7 │ box bounded  interior point        MadNLP
   8 │ box bounded  quasi-Newton          BFGS
   9 │ box bounded  quasi-Newton          LBFGS                            
    ⋯
  10 │ box bounded  quasi-Newton          LBFGSB
  11 │ box bounded  quasi-Newton          NLopt LD_LBFGS
  12 │ box bounded  sequential quadratic  NLopt LD_SLSQP
                                                              11 columns om
itted
```


![](figures/CUTEst_box_bounded_5_1.png)
![](figures/CUTEst_box_bounded_5_2.png)
![](figures/CUTEst_box_bounded_5_3.png)
![](figures/CUTEst_box_bounded_5_4.png)
![](figures/CUTEst_box_bounded_5_5.png)


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/OptimizationCUTEst","CUTEst_box_bounded.jmd")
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
⌃ [47edcb42] ADTypes v1.25.1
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
⌃ [b2a6c25c] BinaryHeaps v1.1.0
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
⌃ [77dc65aa] FunctionWrappersWrappers v1.13.1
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
⌃ [2faa5264] LHLFactorization v2.6.0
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
⌃ [a3da1e36] MatchMaker v1.3.3
⌃ [b8f27783] MathOptInterface v1.55.0
⌃ [bb5d69b7] MaybeInplace v0.1.9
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
⌃ [e409e4f3] PoissonRandom v0.4.16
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
⌃ [0c0d3e7f] PureKLU v1.8.0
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
⌃ [431bcebd] SciMLPublic v1.3.1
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
⌃ [a57abbd0] SparseColumnPivotedQR v2.2.1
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
⌃ [19f23fe9] SymbolicLimits v1.3.6
⌃ [d1185830] SymbolicUtils v4.58.4
⌃ [0c5d862f] Symbolics v7.55.2
  [ab02a1b2] TableOperations v1.3.0
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [62fd8b95] TensorCore v0.1.1
⌃ [8ea1fca8] TermInterface v2.0.1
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

