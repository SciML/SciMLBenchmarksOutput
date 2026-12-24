---
author: "Avik Pal"
title: "Quadratic Nonlinear Rootfinding Benchmark"
---


This is a test of a simple small nonlinear rootfinding problem. The work-precision
suites below are generated automatically via `SciMLBenchmarkTools.autobenchmark` with
`NonlinearRootfind`, discovering loaded solvers from `SciMLBase.NonlinearAlgSpec`
metadata and ranking methods by Pareto frontier (`best_ranking = :pareto`).

```julia
using NonlinearSolve, StaticArrays, Sundials, LinearSolve, LinearAlgebra,
      StableRNGs, BenchmarkTools, Plots, SciMLBenchmarkTools, RecursiveFactorization
import PolyesterForwardDiff, MINPACK, NLsolve, SpeedMapping

f_oop(u, p) = u .* u .- p
f_iip(du, u, p) = @. du = u * u - p

function generate_prob(::Val{N}, ::Val{static}) where {N, static}
    u0_ = ones(N) .+ randn(StableRNG(0), N) * 0.01
    u0 = static ? SVector{N, Float64}(u0_) : u0_
    prob = static ?
           NonlinearProblem{false}(f_oop, u0, 2.0) :
           NonlinearProblem{true}(f_iip, u0, 2.0)
    return prob
end

abstols = 1.0 ./ 10.0 .^ (3:2:12)
reltols = 1.0 ./ 10.0 .^ (3:2:12)

profile_reg = NonlinearRootfind(
    coverage = :comprehensive,
    external = :available,
    abstols = abstols,
    reltols = reltols,
    maxiters = 10000,
    numruns = 20,
    timeout = 30.0,
)

profile_static = NonlinearRootfind(
    coverage = :comprehensive,
    external = :none,
    abstols = abstols,
    reltols = reltols,
    maxiters = 10000,
    numruns = 20,
    timeout = 30.0,
)
```

```
SciMLBenchmarkTools.NonlinearRootfind(:comprehensive, (:standard,), (:endpo
int,), :none, true, false, false, false, false, nothing, (:l2, :l∞), :l∞, [
0.001, 1.0e-5, 1.0e-7, 1.0e-9, 1.0e-11], [0.001, 1.0e-5, 1.0e-7, 1.0e-9, 1.
0e-11], 20, 10000, 30.0, (:newton_raphson, :trust_region), Symbol[], Dict{S
ymbol, Any}[])
```





## Regular and Static Arrays (`N = 4`)

Benchmarks both mutable in-place `Vector` and out-of-place `SVector` variants at
`N = 4`, discovering native and external rootfinding solvers across loaded packages
and automatically emitting a static-vs-mutable comparison view.

```julia
prob_reg_4 = generate_prob(Val(4), Val(false))
prob_sa_4 = generate_prob(Val(4), Val(true))

report_n4 = autobenchmark(
    prob_reg_4, profile_reg;
    static_prob = prob_sa_4,
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "QuadraticNonlinear4",
)
for view in plot_views(report_n4)
    display(plot(view))
end
```

![](figures/quadratic_nonlinear_2_1.png)
![](figures/quadratic_nonlinear_2_2.png)
![](figures/quadratic_nonlinear_2_3.png)
![](figures/quadratic_nonlinear_2_4.png)
![](figures/quadratic_nonlinear_2_5.png)
![](figures/quadratic_nonlinear_2_6.png)
![](figures/quadratic_nonlinear_2_7.png)
![](figures/quadratic_nonlinear_2_8.png)

```julia
Base.Text(report_summary_markdown(report_n4))
```

# Benchmark Report: QuadraticNonlinear4

## Lane: `:endpoint` (`:l∞`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| NewtonRaphson | 5/5 | 8.37e-12 | 1.26e-06 | newton, nonlinearsolve, nonlinear, reference |
| NewtonRaphson Static | 5/5 | 8.37e-12 | 3.3e-07 | newton, nonlinearsolve, nonlinear, static |
| TrustRegion | 5/5 | 8.37e-12 | 2.12e-06 | trust_region, nonlinearsolve, nonlinear, nlls, reference |
| TrustRegion Static | 5/5 | 8.37e-12 | 5.91e-07 | trust_region, nonlinearsolve, nonlinear, nlls, static |
| CMINPACK | 5/5 | 8.88e-16 | 2.92e-06 | trust_region, least_squares, minpack, nonlinear, nlls, external |
| NLsolveJL (Newton) | 5/5 | 8.37e-12 | 4.47e-06 | newton, nlsolve, nonlinear, external |
| NLsolveJL (TrustRegion) | 5/5 | 8.37e-12 | 5e-06 | trust_region, nlsolve, nonlinear, external |
| DFSane | 5/5 | 8.88e-16 | 1.25e-06 | spectral, nonlinearsolve, nonlinear |
| DFSane Static | 5/5 | 8.88e-16 | 3.21e-07 | spectral, nonlinearsolve, nonlinear, static |
| LevenbergMarquardt | 5/5 | 3.24e-14 | 1.5e-05 | trust_region, least_squares, nonlinearsolve, nonlinear, nlls, reference |
| LevenbergMarquardt Static | 5/5 | 1.73e-14 | 1.4e-05 | trust_region, least_squares, nonlinearsolve, nonlinear, nlls, static |
| SimpleBroyden | 5/5 | 4.44e-16 | 4.81e-07 | quasi_newton, simplenonlinearsolve, nonlinear |
| SimpleBroyden Static | 5/5 | 4.44e-16 | 8e-08 | quasi_newton, simplenonlinearsolve, nonlinear, static |
| SimpleDFSane | 5/5 | 2.77e-12 | 3.1e-07 | spectral, simplenonlinearsolve, nonlinear |
| SimpleDFSane Static | 5/5 | 2.77e-12 | 1.41e-07 | spectral, simplenonlinearsolve, nonlinear, static |
| SimpleKlement | 5/5 | 8.88e-16 | 2.4e-07 | quasi_newton, simplenonlinearsolve, nonlinear |
| SimpleKlement Static | 5/5 | 8.88e-16 | 7e-08 | quasi_newton, simplenonlinearsolve, nonlinear, static |
| SimpleNewtonRaphson | 5/5 | 8.37e-12 | 7.52e-07 | newton, simplenonlinearsolve, nonlinear, nlls, reference |
| SimpleNewtonRaphson Static | 5/5 | 8.37e-12 | 2.7e-07 | newton, simplenonlinearsolve, nonlinear, nlls, static |
| SimpleTrustRegion | 5/5 | 4.44e-16 | 3.69e-06 | trust_region, simplenonlinearsolve, nonlinear, nlls |
| SimpleTrustRegion Static | 5/5 | 4.44e-16 | 3.7e-07 | trust_region, simplenonlinearsolve, nonlinear, nlls, static |
| KINSOL (Dense) | 5/5 | 8.42e-12 | 3.57e-06 | newton, sundials, nonlinear, external |
| KINSOL (GMRES) | 5/5 | 5.18e-12 | 3.79e-06 | newton, krylov, sundials, nonlinear, external |
| PseudoTransient | 4/5 | 7.75e-14 | 0.000134 | newton, pseudo_transient, nonlinearsolve, nonlinear |
| PseudoTransient Static | 4/5 | 7.75e-14 | 7.27e-05 | newton, pseudo_transient, nonlinearsolve, nonlinear, static |
| SimpleHalley | 5/5 | 4.44e-16 | 3.09e-06 | higher_order, simplenonlinearsolve, nonlinear |
| SimpleHalley Static | 5/5 | 4.44e-16 | 4e-07 | higher_order, simplenonlinearsolve, nonlinear, static |
| SimpleLimitedMemoryBroyden | 5/5 | 4.44e-16 | 4.91e-07 | quasi_newton, simplenonlinearsolve, nonlinear |
| SimpleLimitedMemoryBroyden Static | 0/5 | — | — | quasi_newton, simplenonlinearsolve, nonlinear, static |
| SpeedMappingJL | 5/5 | 4.44e-16 | 2.96e-06 | fixed_point, speedmapping, nonlinear, external |

## Failures and Timeouts

| Lane | Algorithm | abstol | reltol | Status | Detail |
|:--|:--|--:|--:|:--|:--|
| endpoint | PseudoTransient | 0.001 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, l∞=NaN) |
| endpoint | PseudoTransient Static | 0.001 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, l∞=NaN) |
| endpoint | SimpleLimitedMemoryBroyden Static | 0.001 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, l∞=NaN) |
| endpoint | SimpleLimitedMemoryBroyden Static | 1e-05 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, l∞=NaN) |
| endpoint | SimpleLimitedMemoryBroyden Static | 1e-07 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, l∞=NaN) |
| endpoint | SimpleLimitedMemoryBroyden Static | 1e-09 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, l∞=NaN) |
| endpoint | SimpleLimitedMemoryBroyden Static | 1e-11 | 1e-11 | failed_or_timed_out | Non-finite result (time=NaN, l∞=NaN) |

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| BoundedGaussNewton | nonlinearsolve | bounded solver skipped on unbounded problem (set include_bounded = true to include) |
| BoundedLevenbergMarquardt | nonlinearsolve | bounded solver skipped on unbounded problem (set include_bounded = true to include) |
| BoundedTrustRegion | nonlinearsolve | bounded solver skipped on unbounded problem (set include_bounded = true to include) |
| TrustRegionReflective | nonlinearsolve | bounded solver skipped on unbounded problem (set include_bounded = true to include) |
| PETScSNES (newtonls) | petsc | inapplicable to benchmark context |
| PETScSNES (newtontr) | petsc | inapplicable to benchmark context |
| FixedPointAccelerationJL | fixedpoint_acceleration | inapplicable to benchmark context |
| Dogbox | nonlinearsolve | bounded solver skipped on unbounded problem (set include_bounded = true to include) |
| SIAMFANLEquationsJL | siamfanlequations | inapplicable to benchmark context |






## Static Arrays (`N = 12`)

Standalone `SVector` benchmark at `N = 12` with `external = :none`, since external
wrappers (`MINPACK`, `NLsolve`, `Sundials`, `SpeedMapping`) declare
`supports_static = false` and expect mutable `Vector` inputs.

```julia
prob_sa_12 = generate_prob(Val(12), Val(true))

report_sa12 = autobenchmark(
    prob_sa_12, profile_static;
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "QuadraticNonlinearStatic12",
)
for view in plot_views(report_sa12)
    display(plot(view))
end
```

![](figures/quadratic_nonlinear_4_1.png)
![](figures/quadratic_nonlinear_4_2.png)
![](figures/quadratic_nonlinear_4_3.png)
![](figures/quadratic_nonlinear_4_4.png)
![](figures/quadratic_nonlinear_4_5.png)

```julia
Base.Text(report_summary_markdown(report_sa12))
```

# Benchmark Report: QuadraticNonlinearStatic12

## Lane: `:endpoint` (`:l∞`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| NewtonRaphson | 5/5 | 9.25e-12 | 2.79e-06 | newton, nonlinearsolve, nonlinear, reference |
| TrustRegion | 5/5 | 9.25e-12 | 3.71e-06 | trust_region, nonlinearsolve, nonlinear, nlls, reference |
| DFSane | 5/5 | 8.88e-16 | 7.81e-07 | spectral, nonlinearsolve, nonlinear |
| LevenbergMarquardt | 5/5 | 5.13e-14 | 3.29e-05 | trust_region, least_squares, nonlinearsolve, nonlinear, nlls, reference |
| SimpleBroyden | 5/5 | 4.44e-16 | 2.7e-07 | quasi_newton, simplenonlinearsolve, nonlinear |
| SimpleDFSane | 5/5 | 2.66e-12 | 2.7e-07 | spectral, simplenonlinearsolve, nonlinear |
| SimpleKlement | 5/5 | 1.33e-15 | 1.1e-07 | quasi_newton, simplenonlinearsolve, nonlinear |
| SimpleNewtonRaphson | 5/5 | 9.25e-12 | 2.29e-06 | newton, simplenonlinearsolve, nonlinear, nlls, reference |
| SimpleTrustRegion | 5/5 | 4.44e-16 | 3.89e-06 | trust_region, simplenonlinearsolve, nonlinear, nlls |
| PseudoTransient | 3/5 | 1.55e-15 | 0.000329 | newton, pseudo_transient, nonlinearsolve, nonlinear |
| SimpleHalley | 5/5 | 4.44e-16 | 2.53e-06 | higher_order, simplenonlinearsolve, nonlinear |
| SimpleLimitedMemoryBroyden | 0/5 | — | — | quasi_newton, simplenonlinearsolve, nonlinear |

## Failures and Timeouts

| Lane | Algorithm | abstol | reltol | Status | Detail |
|:--|:--|--:|--:|:--|:--|
| endpoint | PseudoTransient | 0.001 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, l∞=NaN) |
| endpoint | PseudoTransient | 1e-09 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, l∞=NaN) |
| endpoint | SimpleLimitedMemoryBroyden | 0.001 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, l∞=NaN) |
| endpoint | SimpleLimitedMemoryBroyden | 1e-05 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, l∞=NaN) |
| endpoint | SimpleLimitedMemoryBroyden | 1e-07 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, l∞=NaN) |
| endpoint | SimpleLimitedMemoryBroyden | 1e-09 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, l∞=NaN) |
| endpoint | SimpleLimitedMemoryBroyden | 1e-11 | 1e-11 | failed_or_timed_out | Non-finite result (time=NaN, l∞=NaN) |

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| BoundedGaussNewton | nonlinearsolve | bounded solver skipped on unbounded problem (set include_bounded = true to include) |
| BoundedLevenbergMarquardt | nonlinearsolve | bounded solver skipped on unbounded problem (set include_bounded = true to include) |
| BoundedTrustRegion | nonlinearsolve | bounded solver skipped on unbounded problem (set include_bounded = true to include) |
| TrustRegionReflective | nonlinearsolve | bounded solver skipped on unbounded problem (set include_bounded = true to include) |
| Dogbox | nonlinearsolve | bounded solver skipped on unbounded problem (set include_bounded = true to include) |






## Regular Julia Arrays (`N = 128`)

Mutable in-place `Vector` benchmark at `N = 128` across all discovered native and
external solvers.

```julia
prob_reg_128 = generate_prob(Val(128), Val(false))

report_reg128 = autobenchmark(
    prob_reg_128, profile_reg;
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "QuadraticNonlinear128",
)
for view in plot_views(report_reg128)
    display(plot(view))
end
```

![](figures/quadratic_nonlinear_6_1.png)
![](figures/quadratic_nonlinear_6_2.png)
![](figures/quadratic_nonlinear_6_3.png)
![](figures/quadratic_nonlinear_6_4.png)
![](figures/quadratic_nonlinear_6_5.png)
![](figures/quadratic_nonlinear_6_6.png)
![](figures/quadratic_nonlinear_6_7.png)

```julia
Base.Text(report_summary_markdown(report_reg128))
```

# Benchmark Report: QuadraticNonlinear128

## Lane: `:endpoint` (`:l∞`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| NewtonRaphson | 5/5 | 2.72e-12 | 8.88e-05 | newton, nonlinearsolve, nonlinear, reference |
| TrustRegion | 5/5 | 2.72e-12 | 0.00105 | trust_region, nonlinearsolve, nonlinear, nlls, reference |
| CMINPACK | 4/5 | 4.22e-13 | 0.000855 | trust_region, least_squares, minpack, nonlinear, nlls, external |
| NLsolveJL (Newton) | 5/5 | 4.44e-16 | 0.000209 | newton, nlsolve, nonlinear, external |
| NLsolveJL (TrustRegion) | 5/5 | 4.44e-16 | 0.000188 | trust_region, nlsolve, nonlinear, external |
| DFSane | 5/5 | 8.88e-16 | 4.15e-06 | spectral, nonlinearsolve, nonlinear |
| LevenbergMarquardt | 5/5 | 8.44e-13 | 0.00145 | trust_region, least_squares, nonlinearsolve, nonlinear, nlls, reference |
| SimpleBroyden | 5/5 | 1.33e-15 | 3.5e-05 | quasi_newton, simplenonlinearsolve, nonlinear |
| SimpleDFSane | 5/5 | 2.62e-12 | 1.64e-06 | spectral, simplenonlinearsolve, nonlinear |
| SimpleKlement | 5/5 | 1.33e-15 | 2.41e-06 | quasi_newton, simplenonlinearsolve, nonlinear |
| SimpleNewtonRaphson | 5/5 | 4.44e-16 | 8.38e-05 | newton, simplenonlinearsolve, nonlinear, nlls, reference |
| SimpleTrustRegion | 5/5 | 4.44e-16 | 0.016 | trust_region, simplenonlinearsolve, nonlinear, nlls |
| KINSOL (Dense) | 5/5 | 4.44e-16 | 0.000162 | newton, sundials, nonlinear, external |
| KINSOL (GMRES) | 5/5 | 4.79e-12 | 8.78e-06 | newton, krylov, sundials, nonlinear, external |
| PseudoTransient | 4/5 | 1.11e-14 | 0.0165 | newton, pseudo_transient, nonlinearsolve, nonlinear |
| SimpleHalley | 5/5 | 4.44e-16 | 0.000265 | higher_order, simplenonlinearsolve, nonlinear |
| SimpleLimitedMemoryBroyden | 5/5 | 3.75e-12 | 1.07e-05 | quasi_newton, simplenonlinearsolve, nonlinear |
| SpeedMappingJL | 5/5 | 4.44e-16 | 4.85e-06 | fixed_point, speedmapping, nonlinear, external |

## Failures and Timeouts

| Lane | Algorithm | abstol | reltol | Status | Detail |
|:--|:--|--:|--:|:--|:--|
| endpoint | CMINPACK | 0.001 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, l∞=NaN) |
| endpoint | PseudoTransient | 0.001 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, l∞=NaN) |

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| BoundedGaussNewton | nonlinearsolve | bounded solver skipped on unbounded problem (set include_bounded = true to include) |
| BoundedLevenbergMarquardt | nonlinearsolve | bounded solver skipped on unbounded problem (set include_bounded = true to include) |
| BoundedTrustRegion | nonlinearsolve | bounded solver skipped on unbounded problem (set include_bounded = true to include) |
| TrustRegionReflective | nonlinearsolve | bounded solver skipped on unbounded problem (set include_bounded = true to include) |
| PETScSNES (newtonls) | petsc | inapplicable to benchmark context |
| PETScSNES (newtontr) | petsc | inapplicable to benchmark context |
| FixedPointAccelerationJL | fixedpoint_acceleration | inapplicable to benchmark context |
| Dogbox | nonlinearsolve | bounded solver skipped on unbounded problem (set include_bounded = true to include) |
| SIAMFANLEquationsJL | siamfanlequations | inapplicable to benchmark context |





## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/NonlinearProblem","quadratic_nonlinear.jmd")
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
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/NonlinearProblem/Project.toml`
⌃ [47edcb42] ADTypes v1.25.0
  [2169fc97] AlgebraicMultigrid v2.0.2
  [6e4b80f9] BenchmarkTools v1.8.0
  [13f3f980] CairoMakie v0.15.17
⌃ [2b5f629d] DiffEqBase v7.23.2
⌃ [f3b72e0c] DiffEqDevTools v3.7.0
  [a0c0ee7d] DifferentiationInterface v0.7.22
⌃ [7da242da] Enzyme v0.13.225
  [f6369f11] ForwardDiff v1.5.1
  [40713840] IncompleteLU v0.2.1
  [b964fa9f] LaTeXStrings v1.4.1
  [d3d80556] LineSearches v7.8.2
⌃ [7ed4a6bd] LinearSolve v5.21.0
  [4854310b] MINPACK v1.3.0
  [2774e3e8] NLsolve v5.0.2
⌃ [b7050fa9] NonlinearProblemLibrary v0.1.8
⌃ [8913a72c] NonlinearSolve v4.33.0
  [be0214bd] NonlinearSolveBase v2.59.0
  [5959db7a] NonlinearSolveFirstOrder v2.11.3
⌅ [ace2c81b] PETSc v0.4.14
  [91a5bcdd] Plots v1.41.11
  [98d1487c] PolyesterForwardDiff v0.1.5
  [08abe8d2] PrettyTables v3.5.1
  [f2c3362d] RecursiveFactorization v0.2.30
⌃ [0bca4576] SciMLBase v3.61.1
  [b3e5b1b7] SciMLBenchmarkTools v1.0.0 `https://github.com/SciML/SciMLBenchmarkTools.jl#41c45c7`
⌃ [31c91b34] SciMLBenchmarks v0.2.2
⌃ [a6db7da4] SciMLLogging v2.1.0
  [efcf1570] Setfield v1.2.0
  [727e6d20] SimpleNonlinearSolve v2.15.2
  [9f842d2f] SparseConnectivityTracer v1.2.5
  [0a514795] SparseMatrixColorings v0.4.30
  [f1835b91] SpeedMapping v0.4.1
  [860ef19b] StableRNGs v1.1.0
  [90137ffa] StaticArrays v1.9.26
  [10745b16] Statistics v1.11.5
⌃ [c3572dad] Sundials v6.10.0
⌃ [0c5d862f] Symbolics v7.53.4
  [37e2e46d] LinearAlgebra v1.12.0
  [2f01184e] SparseArrays v1.12.0
  [8dfed614] Test v1.11.0
Info Packages marked with ⌃ and ⌅ have new versions available. Those with ⌃ may be upgradable, but those with ⌅ are restricted by compatibility constraints from upgrading. To see why use `status --outdated`
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/NonlinearProblem/Manifest.toml`
⌃ [47edcb42] ADTypes v1.25.0
  [14f7f29c] AMD v0.5.4
  [621f4979] AbstractFFTs v1.5.0
  [6e696c72] AbstractPlutoDingetjes v1.4.1
  [1520ce14] AbstractTrees v0.4.5
  [7d9f7c33] Accessors v0.1.46
  [79e6a3ab] Adapt v4.8.1
  [4f381ef7] AdaptiveArrayPools v0.3.12
  [35492f91] AdaptivePredicates v1.2.0
  [2169fc97] AlgebraicMultigrid v2.0.2
  [66dad0bd] AliasTables v1.1.3
  [27a7e980] Animations v0.4.2
  [ec485272] ArnoldiMethod v0.4.0
  [4fba245c] ArrayInterface v7.31.0
  [67c07d97] Automa v1.2.0
  [13072b0f] AxisAlgorithms v1.1.0
  [39de3d68] AxisArrays v0.4.8
  [18cc8868] BaseDirs v1.4.0
  [6e4b80f9] BenchmarkTools v1.8.0
  [e2ed5e7c] Bijections v0.2.2
  [62783981] BitTwiddlingConvenienceFunctions v0.1.6
  [70df07ce] BracketingNonlinearSolve v1.16.0
⌅ [fa961155] CEnum v0.5.0
  [2a0fbf3d] CPUSummary v0.2.7
  [96374032] CRlibm v1.2.0
  [159f3aea] Cairo v1.1.1
  [13f3f980] CairoMakie v0.15.17
  [d360d2e6] ChainRulesCore v1.27.0
  [fb6a15b2] CloseOpenIntervals v0.1.13
  [6b39b394] CodecZstd v0.8.7
  [a2cac450] ColorBrewer v0.4.2
  [35d6a980] ColorSchemes v3.32.0
  [3da002f7] ColorTypes v0.12.5
  [c3611d14] ColorVectorSpace v0.11.3
  [5ae59095] Colors v0.13.4
⌅ [861a8166] Combinatorics v1.0.2
  [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
⌃ [f70d9fcc] CommonWorldInvalidations v1.2.2
  [34da2185] Compat v4.18.1
  [b152e2b5] CompositeTypes v0.1.4
  [a33af91c] CompositionsBase v0.1.2
  [95dc2771] ComputePipeline v0.1.9
⌃ [2569d6c7] ConcreteStructs v0.2.8
  [187b0558] ConstructionBase v1.6.1
  [d38c429a] Contour v0.6.3
  [b7a15901] CoreMath v0.1.0
  [adafc99b] CpuId v0.3.3
  [a8cc5b0e] Crayons v4.2.0
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [927a84f5] DelaunayTriangulation v1.7.0
  [8bb1440f] DelimitedFiles v1.9.1
⌃ [2b5f629d] DiffEqBase v7.23.2
⌃ [f3b72e0c] DiffEqDevTools v3.7.0
⌃ [77a26b50] DiffEqNoiseProcess v5.36.6
  [163ba53b] DiffResults v1.1.0
  [b552c78f] DiffRules v1.18.1
  [a0c0ee7d] DifferentiationInterface v0.7.22
  [b4f34e82] Distances v0.10.12
  [31c24e10] Distributions v0.25.136
⌅ [ffbed154] DocStringExtensions v0.9.5
  [5b8099bc] DomainSets v0.8.3
  [7c1d4256] DynamicPolynomials v0.7.1
  [4e289a0a] EnumX v1.0.7
⌃ [7da242da] Enzyme v0.13.225
⌃ [f151be2c] EnzymeCore v0.8.29
  [429591f6] ExactPredicates v2.3.0
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [55351af7] ExproniconLite v0.10.16
  [c87230d0] FFMPEG v0.4.6
  [b86e33f2] FFTA v0.3.3
⌅ [7034ab61] FastBroadcast v1.5.2
  [9aa1b823] FastClosures v0.3.2
  [9ea80cae] FastInterpolations v0.4.20
⌃ [a4df4552] FastPower v1.5.2
  [5789e2e9] FileIO v1.20.0
  [8fc22ac5] FilePaths v0.9.0
⌃ [48062228] FilePathsBase v0.9.24
  [1a297f60] FillArrays v1.19.0
⌃ [64ca27bc] FindFirstFunctions v3.4.1
⌃ [6a86dc24] FiniteDiff v2.33.0
⌅ [53c48c17] FixedPointNumbers v0.8.6
  [1fa38f19] Format v1.3.7
  [f6369f11] ForwardDiff v1.5.1
  [b38be410] FreeType v4.1.1
  [663a7486] FreeTypeAbstraction v0.10.8
  [a85aefff] FunctionMaps v0.1.2
  [069b7b12] FunctionWrappers v1.1.3
⌃ [77dc65aa] FunctionWrappersWrappers v1.13.0
  [46192b85] GPUArraysCore v0.2.2
⌃ [61eb1bfa] GPUCompiler v1.23.1
  [28b8d3ca] GR v0.73.30
  [a0844989] Gamma v1.2.2
  [5c1252a2] GeometryBasics v0.5.13
  [a2bd30eb] Graphics v1.1.3
  [86223c79] Graphs v1.15.0
  [3955a311] GridLayoutBase v0.11.3
  [076d061b] HashArrayMappedTries v0.2.0
  [5880b2e8] HelpPlots v1.1.1
⌅ [eafb193a] Highlights v0.5.3
  [3e5b6fbb] HostCPUFeatures v0.1.18
  [34004b35] HypergeometricFunctions v0.3.31
  [615f187c] IfElse v0.1.1
  [2803e5a7] ImageAxes v0.6.12
  [c817782e] ImageBase v0.1.7
  [a09fc81d] ImageCore v0.10.5
  [82e4d734] ImageIO v0.6.10
  [bc367c6b] ImageMetadata v0.9.10
  [40713840] IncompleteLU v0.2.1
  [9b13fd28] IndirectArrays v1.0.0
  [d25df0c9] Inflate v0.1.5
  [842dd82b] InlineStrings v2.0.1
  [18e54dd8] IntegerMathUtils v0.1.4
  [a98d9a8b] Interpolations v0.16.3
⌃ [d1acc4aa] IntervalArithmetic v1.0.15
  [8197267c] IntervalSets v0.7.15
  [3587e190] InverseFunctions v0.1.18
  [41ab1584] InvertedIndices v1.3.1
  [92d709cd] IrrationalConstants v0.2.7
  [f1662d9f] Isoband v0.1.1
  [c8e1da08] IterTools v1.11.0
  [82899510] IteratorInterfaceExtensions v1.0.0
  [1019f520] JLFzf v0.1.11
  [692b3bcd] JLLWrappers v1.8.0
⌅ [682c06a0] JSON v0.21.4
  [ae98c720] Jieko v0.2.1
  [b835a17e] JpegTurbo v0.1.6
  [5ab0869b] KernelDensity v0.6.13
⌃ [ba0b0d4f] Krylov v0.10.13
⌃ [2faa5264] LHLFactorization v2.2.3
⌃ [929cbde3] LLVM v10.12.0
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.18
  [10f19ff3] LayoutPointers v0.1.17
  [21706172] LazyJLLWrappers v1.2.7
  [8cdb02fc] LazyModules v0.3.1
⌃ [87fe0de2] LineSearch v0.1.21
  [d3d80556] LineSearches v7.8.2
⌃ [7ed4a6bd] LinearSolve v5.21.0
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [bdcacae8] LoopVectorization v0.12.178
  [4854310b] MINPACK v1.3.0
  [da04e1cc] MPI v0.20.29
  [3da0fdf6] MPIPreferences v0.1.12
  [1914dd2f] MacroTools v0.5.17
  [ee78f7c6] Makie v0.24.17
  [d125e4d3] ManualMemory v0.1.8
  [dbb5928d] MappedArrays v0.4.3
  [299715c1] MarchingCubes v0.1.11
  [a3da1e36] MatchMaker v1.3.3
  [0a4f8689] MathTeXEngine v0.6.9
⌃ [bb5d69b7] MaybeInplace v0.1.8
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
  [e94cdb99] MosaicViews v0.3.4
  [2e0e35c7] Moshi v0.3.13
⌃ [46d2c3a1] MuladdMacro v0.2.7
⌃ [102ac46a] MultivariatePolynomials v0.6.6
  [ffc61752] Mustache v1.1.0
  [d8a4904e] MutableArithmetics v1.9.5
  [d41bc354] NLSolversBase v8.0.1
  [2774e3e8] NLsolve v5.0.2
  [77ba4419] NaNMath v1.2.0
  [f09324ee] Netpbm v1.1.1
⌃ [b7050fa9] NonlinearProblemLibrary v0.1.8
⌃ [8913a72c] NonlinearSolve v4.33.0
  [be0214bd] NonlinearSolveBase v2.59.0
  [5959db7a] NonlinearSolveFirstOrder v2.11.3
⌃ [9a2c21bd] NonlinearSolveQuasiNewton v1.16.1
⌃ [26075421] NonlinearSolveSpectralMethods v1.9.0
⌅ [d8793406] ObjectFile v0.5.1
  [510215fc] Observables v0.5.7
  [6fe1bfb0] OffsetArrays v1.18.0
  [52e1d378] OpenEXR v0.3.3
  [bac558e1] OrderedCollections v2.0.3
  [90014a1f] PDMats v0.11.41
⌅ [ace2c81b] PETSc v0.4.14
  [f57f5aa1] PNGFiles v0.4.5
  [19eb6ba3] Packing v0.5.1
  [5432bcbf] PaddedViews v0.5.12
⌅ [69de0a69] Parsers v2.8.11
  [eebad327] PkgVersion v0.3.4
  [ccf2f8ad] PlotThemes v3.3.0
  [995b91a9] PlotUtils v1.5.1
  [91a5bcdd] Plots v1.41.11
⌃ [e409e4f3] PoissonRandom v0.4.15
  [f517fe37] Polyester v0.7.19
  [98d1487c] PolyesterForwardDiff v0.1.5
  [1d0040c9] PolyesterWeave v0.2.2
  [647866c9] PolygonOps v0.1.2
  [2dfb63ee] PooledArrays v1.4.3
⌃ [d236fae5] PreallocationTools v1.7.2
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [27ebfcd6] Primes v0.5.7
  [92933f4c] ProgressMeter v1.13.0
  [43287f4e] PtrArrays v1.4.0
⌃ [0c0d3e7f] PureKLU v1.7.0
  [4b34888f] QOI v1.0.3
  [1fd47b50] QuadGK v2.11.3
  [b3c3ace0] RangeArrays v0.3.2
  [c84ed2f1] Ratios v0.4.5
  [a3311ec8] ReactantCore v0.1.28
  [988b38a3] ReadOnlyArrays v0.2.0
  [3cdcf5f2] RecipesBase v1.4.0
  [01d81517] RecipesPipeline v0.6.12
⌃ [731186ca] RecursiveArrayTools v4.6.2
  [f2c3362d] RecursiveFactorization v0.2.30
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
⌃ [ae5879a3] ResettableStacks v1.4.0
⌃ [9fe22ead] RespecializeParams v1.3.0
  [79098fc4] Rmath v0.9.0
⌃ [47965b36] RootedTrees v2.27.0
⌃ [f2b01f46] Roots v3.0.17
⌃ [5eaf0fd0] RoundingEmulator v0.2.1
⌃ [7e49a35a] RuntimeGeneratedFunctions v0.5.27
  [fdea26ae] SIMD v3.10.1
  [94e857df] SIMDTypes v0.1.0
  [476501e8] SLEEFPirates v0.6.46
⌃ [0bca4576] SciMLBase v3.61.1
  [b3e5b1b7] SciMLBenchmarkTools v1.0.0 `https://github.com/SciML/SciMLBenchmarkTools.jl#41c45c7`
⌃ [31c91b34] SciMLBenchmarks v0.2.2
⌃ [19f34311] SciMLJacobianOperators v0.1.20
⌃ [a6db7da4] SciMLLogging v2.1.0
⌃ [c0aeaf25] SciMLOperators v1.30.5
⌃ [431bcebd] SciMLPublic v1.3.0
⌃ [53ae85a6] SciMLStructures v1.10.6
  [7e506255] ScopedValues v1.6.2
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [65257c39] ShaderAbstractions v0.5.2
  [992d4aef] Showoff v1.1.1
  [73760f76] SignedDistanceFields v0.4.1
  [727e6d20] SimpleNonlinearSolve v2.15.2
  [699a6c99] SimpleTraits v0.9.6
  [45858cf5] Sixel v0.1.7
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
⌃ [bd59d7e1] SparseBandedMatrices v1.4.1
⌃ [a57abbd0] SparseColumnPivotedQR v2.2.0
  [9f842d2f] SparseConnectivityTracer v1.2.5
  [0a514795] SparseMatrixColorings v0.4.30
  [276daf66] SpecialFunctions v2.9.2
⌅ [d9f839d0] SpecializedDeepcopy v0.2.2
  [f1835b91] SpeedMapping v0.4.1
  [860ef19b] StableRNGs v1.1.0
  [cae243ae] StackViews v0.1.2
⌃ [0c0c59c1] StarAlgebras v0.4.6
⌃ [aedffcd0] Static v1.4.6
  [0d7ed370] StaticArrayInterface v1.10.0
  [90137ffa] StaticArrays v1.9.26
  [1e83bf80] StaticArraysCore v1.4.5
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
  [2913bbd2] StatsBase v0.34.14
  [4c63d2b9] StatsFuns v2.3.1
  [7792a7ef] StrideArraysCore v0.5.9
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
  [09ab397b] StructArrays v0.7.5
  [53d494c1] StructIO v0.3.1
⌃ [c3572dad] Sundials v6.10.0
⌃ [2efcf032] SymbolicIndexingInterface v0.3.57
⌃ [19f23fe9] SymbolicLimits v1.2.3
⌃ [d1185830] SymbolicUtils v4.57.2
⌃ [0c5d862f] Symbolics v7.53.4
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [62fd8b95] TensorCore v0.1.1
  [8ea1fca8] TermInterface v2.0.1
⌃ [8290d209] ThreadingUtilities v0.5.7
  [731e570b] TiffImages v0.11.10
  [a759f4b9] TimerOutputs v1.2.3
  [e689c965] Tracy v0.1.6
  [3bb67fe8] TranscodingStreams v0.11.3
  [d5829a12] TriangularSolve v0.2.6
  [981d1d27] TriplotBase v0.1.0
  [781d530d] TruncatedStacktraces v1.4.0
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
  [b8865327] UnicodePlots v3.9.0
  [1986cc42] Unitful v1.29.0
  [41fe7b60] Unzip v0.2.0
  [3d5dd08c] VectorizationBase v0.21.74
  [33b4df10] VectorizedRNG v0.2.26
  [d30d5f5c] WeakCacheSets v0.1.1
  [44d3d7a6] Weave v0.10.12
  [e3aaa7dc] WebP v0.1.3
  [efce3f68] WoodburyMatrices v1.1.0
  [ddb6d928] YAML v0.4.18
⌃ [6e34b625] Bzip2_jll v1.0.10
  [4e9b3aee] CRlibm_jll v1.0.3+0
  [83423d85] Cairo_jll v1.18.8+1
  [a38c48d9] CoreMath_jll v0.1.0+0
  [ee1fde0b] Dbus_jll v1.16.2+0
⌅ [5ae413db] EarCut_jll v2.2.4+0
⌅ [7cc45869] Enzyme_jll v0.0.318+0
  [2702e6a9] EpollShim_jll v0.0.20230411+1
  [2e619515] Expat_jll v2.11.0+0
  [b22a6f82] FFMPEG_jll v9.1.0+0
  [a3f928ae] Fontconfig_jll v2.18.4+0
⌅ [d7e528f0] FreeType2_jll v2.14.3+1
  [559328eb] FriBidi_jll v1.0.19+0
  [0656b61e] GLFW_jll v3.5.1+0
  [d2c73de3] GR_jll v0.73.30+0
⌅ [b0724c58] GettextRuntime_jll v0.22.4+0
  [61579ee1] Ghostscript_jll v10.8.0+0
  [59f7168a] Giflib_jll v6.1.3+0
⌃ [7746bdde] Glib_jll v2.90.2+0
  [3b182d85] Graphite2_jll v1.3.16+0
  [0234f1f7] HDF5_jll v2.3.0+0
⌅ [5bee2580] HYPRE64_jll v3.1.0+3
⌅ [0a602bbd] HYPRE_jll v3.1.2+0
  [2e76f6c2] HarfBuzz_jll v100.15002.0+0
  [e33a78d0] Hwloc_jll v2.16.0+0
  [905a6f67] Imath_jll v3.2.2+0
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
  [83cbd138] Jansson_jll v2.14.1+0
⌃ [aacddb02] JpegTurbo_jll v3.2.1+0
  [c1c5ebd0] LAME_jll v4.1.0
  [88015f11] LERC_jll v4.3.1
  [dad2f222] LLVMExtra_jll v0.0.62+0
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
  [ad6e5548] LibTracyClient_jll v0.13.1+0
⌅ [e9f186c6] Libffi_jll v3.4.7+0
  [7e76a0d4] Libglvnd_jll v1.7.2+0
⌃ [94ce4f54] Libiconv_jll v1.18.1
  [4b2f31a3] Libmount_jll v2.42.4+0
  [89763e89] Libtiff_jll v4.7.3+0
  [38a345b3] Libuuid_jll v2.42.4+0
  [d00139f3] METIS_jll v5.1.4+1
  [856f044c] MKL_jll v2025.2.0+0
⌃ [b5ada748] MPIABI_jll v1.0.1+0
⌃ [7cb0a576] MPICH_jll v5.0.3+0
  [f1f71cc9] MPItrampoline_jll v5.5.7+0
  [ca64183c] MUMPS_jll v5.9.6+0
  [9237b28f] MicrosoftMPI_jll v10.1.5+0
  [e7412a2a] Ogg_jll v1.3.6+0
  [656ef2d0] OpenBLAS32_jll v0.3.34+2
  [6cdc7f73] OpenBLASConsistentFPCSR_jll v0.3.34+0
  [18a262bb] OpenEXR_jll v3.5.5+0
⌅ [95196869] OpenJPH_jll v0.32.0+0
  [fe0851c0] OpenMPI_jll v5.0.14+0
  [efe28fd5] OpenSpecFun_jll v0.5.6+0
  [91d4177d] Opus_jll v1.6.1+0
  [6b5a15aa] P4est_jll v2.8.10+0
  [b247a4be] PARMETIS_jll v4.0.9+0
  [8fa3689e] PETSc_jll v3.25.8+0
  [36c8627f] Pango_jll v1.58.3+0
  [30392449] Pixman_jll v0.46.4+0
  [c0090381] Qt6Base_jll v6.10.2+2
  [629bc702] Qt6Declarative_jll v6.10.2+2
  [ce943373] Qt6ShaderTools_jll v6.10.2+1
  [6de9746b] Qt6Svg_jll v6.10.2+0
  [e99dba38] Qt6Wayland_jll v6.10.2+1
  [f50d1b31] Rmath_jll v0.5.2+0
  [aabda75e] SCALAPACK32_jll v2.2.302+0
  [a8d0f55d] SCOTCH_jll v7.0.11+0
  [fb77eaff] Sundials_jll v7.9.0+0
  [9a1356b0] SuperLU_DIST_jll v9.3.2+0
⌃ [b47fdcd6] TetGen_jll v1.6.2+0
  [5639c1d2] Triangle_jll v1.6.3+2
  [a44049a8] Vulkan_Loader_jll v1.3.243+0
  [a2964d1f] Wayland_jll v1.24.0+0
⌃ [02c8fc9c] XML2_jll v2.15.6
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
  [2b3700d1] aws_c_auth_jll v1.0.1+0
  [70f11efc] aws_c_cal_jll v1.0.0+0
  [73048d1d] aws_c_common_jll v1.0.3+1
  [73a04cd5] aws_c_compression_jll v1.0.0+1
⌅ [3254fc65] aws_c_http_jll v1.0.0+0
⌅ [13c41daa] aws_c_io_jll v1.0.0+0
  [bd1f34fb] aws_c_s3_jll v1.3.1+0
  [1282aa60] aws_c_sdkutils_jll v1.0.0+0
  [b2a88e68] aws_checksums_jll v1.0.1+1
  [b792d7bf] cminpack_jll v1.3.12+0
  [c4b69c83] dlfcn_win32_jll v1.4.3
  [35ca27e7] eudev_jll v3.2.14+0
⌅ [214eeab7] fzf_jll v0.61.1+0
  [9a68df92] isoband_jll v0.2.4+0
  [477f73a3] libaec_jll v1.1.8+0
  [a4ae2306] libaom_jll v3.15.3+0
  [0ac62f75] libass_jll v0.17.5+0
  [1183f4f0] libdecor_jll v0.2.2+0
  [46979653] libdeflate_jll v1.27.0+0
  [8e53e030] libdrm_jll v2.4.134+0
  [2db6ffa8] libevdev_jll v1.13.4+0
  [f638f0a6] libfdk_aac_jll v3.0.0+0
  [36db933b] libinput_jll v1.30.4+0
  [b53b4c65] libpng_jll v1.6.59+1
  [075b6546] libsixel_jll v1.80.702+0
  [9a156e7d] libva_jll v2.24.1+0
  [f27f6e37] libvorbis_jll v1.3.8+0
  [c5f90fcd] libwebp_jll v1.6.1+0
  [3205ef68] mpg123_jll v1.34.0
  [9aeb927a] mpif_jll v1.0.1+0
  [009596ad] mtdev_jll v1.1.7+0
  [1317d2d5] oneTBB_jll v2023.1.0+0
  [cddc5d3d] s2n_tls_jll v1.7.12+0
  [1270edf5] x264_jll v10165.0.0+0
  [dfaa095f] x265_jll v4.2.0+0
  [d8fb68d0] xkbcommon_jll v1.13.0+0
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
  [9abbd945] Profile v1.11.0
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

