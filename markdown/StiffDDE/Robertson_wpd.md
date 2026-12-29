---
author: "Chris Rackauckas"
title: "RADAR5 Robertson Work-Precision Diagrams"
---


# RADAR5 Robertson Chemical Reaction

This is a stiff delay differential equation model of a chemical reaction with a
steady state solution, taken from the RADAR5 test suite by Guglielmi and Hairer. The
system has dimension 3 with one constant delay.

```math
u_1'(t) = -a \, u_1(t) + b \, u_2(t - \tau) \, u_3(t)
```
```math
u_2'(t) = a \, u_1(t) - b \, u_2(t - \tau) \, u_3(t) - c \, u_2(t)^2
```
```math
u_3'(t) = c \, u_2(t)^2
```

for $t \in [0, 1]$ with initial conditions $u_1(0) = 1$, $u_2(t) = 0$ for
$t \in [-\tau, 0]$, and $u_3(0) = 0$, where $a = 0.04$, $b = 10000$, $c = 3 \times 10^7$,
and $\tau = 0.01$.

This is the DDE analogue of the classic Robertson ODE problem. The extreme stiffness
arises from the ratio $c/a = 7.5 \times 10^8$ between the fastest and slowest time
scales. In the original RADAR5 formulation the problem is integrated up to $t = 10^{10}$;
here we benchmark on the interval $[0, 1]$.

## References

Guglielmi, N. and Hairer, E. (2001). Implementing Radau IIA methods for stiff delay
differential equations, Computing (67), pp. 1-12.

```julia
using DelayDiffEq, DiffEqDevTools, DDEProblemLibrary, Plots, SciMLLogging
using OrdinaryDiffEqCore: IController
using OrdinaryDiffEqHighOrderRK, OrdinaryDiffEqLowOrderRK, OrdinaryDiffEqRosenbrock,
    OrdinaryDiffEqSDIRK, OrdinaryDiffEqTsit5, OrdinaryDiffEqVerner
import DDEProblemLibrary: prob_dde_RADAR5_robertson
gr()
```

```
Plots.GRBackend()
```





## Problem Setup

We use a truncated time span of $[0, 1]$ with initial step size `dt = 1e-6` for benchmarking:

```julia
prob = remake(prob_dde_RADAR5_robertson; tspan = (0.0, 1.0), dt = 1e-6)
```

```
DDEProblem with uType Vector{Float64} and tType Float64. In-place: true
Non-trivial mass matrix: false
timespan: (0.0, 1.0)
u0: 3-element Vector{Float64}:
 1.0
 0.0
 0.0
```





## Reference Solution

Due to the extreme stiffness and the small scale of the second component ($u_2 \sim O(10^{-5})$),
we use component-wise absolute tolerances to compute the reference solution:

```julia
sol = solve(prob, MethodOfSteps(Rodas5P());
    reltol = 1e-14, abstol = [1e-14, 1e-20, 1e-14], dt = 1e-6)
plot(sol; title = "Robertson DDE Solution (t ∈ [0, 1])")
```

![](figures/Robertson_wpd_3_1.png)



The benchmark suite is generated automatically via `DiffEqDevTools.autobenchmark`
with `StiffDDE`, wrapping loaded `OrdinaryDiffEq` Rosenbrock, SDIRK/ESDIRK, and
explicit Runge-Kutta solvers with `MethodOfSteps`.

```julia
abstols = 1.0 ./ 10.0 .^ (4:11)
reltols = 1.0 ./ 10.0 .^ (1:8)

profile = StiffDDE(
    coverage = :comprehensive,
    outputs = (:endpoint, :dense),
    include_explicit = true,
    abstols = abstols,
    reltols = reltols,
    numruns = 10,
    maxiters = Int(1e5),
    timeout = 60.0,
)
report = autobenchmark(
    prob, profile;
    reference = sol,
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "Robertson",
    verbose = SciMLLogging.None(),
)
```

```
BenchmarkReport("Robertson", lanes=[:endpoint, :dense_output], failures=40,
 skipped=3, fingerprint=0441b0a41795...)
  :endpoint -> 26 series (default :final)
  :dense_output -> 26 series (default :L2)
```





## Endpoint Work-Precision

```julia
for view in plot_views(report; lanes = (:endpoint,))
    display(plot(view))
end
```

![](figures/Robertson_wpd_5_1.png)
![](figures/Robertson_wpd_5_2.png)
![](figures/Robertson_wpd_5_3.png)
![](figures/Robertson_wpd_5_4.png)
![](figures/Robertson_wpd_5_5.png)



## Dense Interpolation Work-Precision

Continuous $L^2$ error tests each solver interpolant over the integration
interval.

```julia
for view in plot_views(report; lanes = (:dense_output,))
    display(plot(view))
end
```

![](figures/Robertson_wpd_6_1.png)
![](figures/Robertson_wpd_6_2.png)
![](figures/Robertson_wpd_6_3.png)
![](figures/Robertson_wpd_6_4.png)
![](figures/Robertson_wpd_6_5.png)



## Summary

```julia
Base.Text(report_summary_markdown(report; error_floor = 1e-13))
```

# Benchmark Report: Robertson

## Lane: `:endpoint` (`:final`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| Rodas5P | 8/8 | 7.53e-09 | 0.000158 | order_5, adaptive, rosenbrock, ordinarydiffeq, stiff, recommended, reference, dde |
| Rosenbrock23 | 8/8 | 1.35e-09 | 0.000151 | order_2, adaptive, rosenbrock, ordinarydiffeq, stiff, reference, dde |
| TRBDF2 | 8/8 | 2.17e-07 | 0.000165 | order_2, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, reference, dde |
| KenCarp4 | 8/8 | 1.15e-08 | 0.000159 | order_4, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| Rodas4P | 8/8 | 5.92e-09 | 0.000144 | order_4, adaptive, rosenbrock, ordinarydiffeq, stiff, dde |
| KenCarp3 | 8/8 | 1.13e-08 | 0.000141 | order_3, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| KenCarp47 | 8/8 | 1.01e-08 | 0.00016 | order_4, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| Kvaerno4 | 8/8 | 1.8e-10 | 0.000157 | order_4, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| Kvaerno5 | 8/8 | 2.7e-09 | 0.000164 | order_5, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| Rodas4 | 8/8 | 3.53e-09 | 0.000146 | order_4, adaptive, rosenbrock, ordinarydiffeq, stiff, dde |
| Rodas5 | 8/8 | 1.96e-08 | 0.000146 | order_5, adaptive, rosenbrock, ordinarydiffeq, stiff, dde |
| Rosenbrock32 | 7/8 | 2.35e-08 | 0.000148 | order_3, adaptive, rosenbrock, ordinarydiffeq, stiff, dde |
| SDIRK2 | 8/8 | 6.18e-09 | 0.000332 | order_2, adaptive, sdirk, ordinarydiffeq, stiff, dde |
| DP5 | 4/8 | 1.35e-06 | 0.000865 | order_5, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| Tsit5 | 7/8 | 1.67e-12 | 0.000209 | order_5, adaptive, explicit_rk, ordinarydiffeq, nonstiff, recommended, reference, dde |
| Vern7 | 7/8 | 2.85e-12 | 0.000543 | order_7, adaptive, explicit_rk, ordinarydiffeq, nonstiff, recommended, reference, dde |
| Vern9 | 8/8 | 1.22e-11 | 0.000943 | order_9, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| BS3 | 6/8 | 3.28e-11 | 0.000187 | order_3, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| BS5 | 6/8 | 1.08e-11 | 0.000412 | order_5, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| DP8 | 7/8 | 7.49e-08 | 0.000558 | order_8, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| Vern6 | 5/8 | 1.76e-11 | 0.000704 | order_6, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| Vern8 | 6/8 | 6.45e-12 | 0.000709 | order_8, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| OwrenZen3 | 7/8 | 1.9e-11 | 0.000225 | order_3, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| OwrenZen4 | 7/8 | 5.5e-12 | 0.000283 | order_4, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| OwrenZen5 | 7/8 | 1.89e-12 | 0.000349 | order_5, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| RK4 | 8/8 | 5.89e-11 | 0.000227 | order_4, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |

## Lane: `:dense_output` (`:L2`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| Rodas5P | 8/8 | 3.73e-12 | 0.000156 | order_5, adaptive, rosenbrock, ordinarydiffeq, stiff, recommended, reference, dde |
| Rosenbrock23 | 8/8 | 7.88e-10 | 0.000139 | order_2, adaptive, rosenbrock, ordinarydiffeq, stiff, reference, dde |
| TRBDF2 | 8/8 | 1.58e-07 | 0.000147 | order_2, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, reference, dde |
| KenCarp4 | 8/8 | 2.26e-08 | 0.000162 | order_4, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| Rodas4P | 8/8 | 1.3e-10 | 0.000152 | order_4, adaptive, rosenbrock, ordinarydiffeq, stiff, dde |
| KenCarp3 | 8/8 | 1.3e-08 | 0.000146 | order_3, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| KenCarp47 | 8/8 | 1.82e-08 | 0.000165 | order_4, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| Kvaerno4 | 8/8 | 4.24e-10 | 0.000156 | order_4, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| Kvaerno5 | 8/8 | 1.17e-08 | 0.000166 | order_5, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| Rodas4 | 8/8 | 1.8e-11 | 0.000151 | order_4, adaptive, rosenbrock, ordinarydiffeq, stiff, dde |
| Rodas5 | 8/8 | 3.88e-12 | 0.000153 | order_5, adaptive, rosenbrock, ordinarydiffeq, stiff, dde |
| Rosenbrock32 | 7/8 | 1.59e-08 | 0.00015 | order_3, adaptive, rosenbrock, ordinarydiffeq, stiff, dde |
| SDIRK2 | 8/8 | 1.66e-08 | 0.000347 | order_2, adaptive, sdirk, ordinarydiffeq, stiff, dde |
| DP5 | 6/8 | 7.07e-11 | 0.000304 | order_5, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| Tsit5 | 7/8 | 4.86e-12 | 0.000276 | order_5, adaptive, explicit_rk, ordinarydiffeq, nonstiff, recommended, reference, dde |
| Vern7 | 7/8 | 1.67e-12 | 0.000649 | order_7, adaptive, explicit_rk, ordinarydiffeq, nonstiff, recommended, reference, dde |
| Vern9 | 8/8 | 7.03e-12 | 0.00112 | order_9, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| BS3 | 6/8 | 2.3e-11 | 0.000236 | order_3, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| BS5 | 6/8 | 7.97e-11 | 0.000503 | order_5, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| DP8 | 5/8 | 6.89e-11 | 0.000859 | order_8, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| Vern6 | 5/8 | 2.22e-11 | 0.000838 | order_6, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| Vern8 | 6/8 | 2.02e-11 | 0.000783 | order_8, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| OwrenZen3 | 7/8 | 1.15e-11 | 0.000311 | order_3, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| OwrenZen4 | 7/8 | 3.61e-12 | 0.000368 | order_4, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| OwrenZen5 | 7/8 | 7.54e-12 | 0.000448 | order_5, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| RK4 | 8/8 | 3.53e-11 | 0.000276 | order_4, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |

## Failures and Timeouts

| Lane | Algorithm | abstol | reltol | Status | Detail |
|:--|:--|--:|--:|:--|:--|
| endpoint | Rosenbrock32 | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | DP5 | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | DP5 | 1e-05 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | DP5 | 1e-06 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | DP5 | 1e-11 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Tsit5 | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Vern7 | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | BS3 | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | BS3 | 1e-05 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | BS5 | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | BS5 | 1e-05 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | DP8 | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Vern6 | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Vern6 | 1e-05 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Vern6 | 1e-06 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Vern8 | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Vern8 | 1e-05 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | OwrenZen3 | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | OwrenZen4 | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | OwrenZen5 | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| dense_output | Rosenbrock32 | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | DP5 | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | DP5 | 1e-05 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Tsit5 | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Vern7 | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | BS3 | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | BS3 | 1e-05 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | BS5 | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | BS5 | 1e-05 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | DP8 | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | DP8 | 1e-05 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | DP8 | 1e-06 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Vern6 | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Vern6 | 1e-05 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Vern6 | 1e-06 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Vern8 | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Vern8 | 1e-05 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | OwrenZen3 | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | OwrenZen4 | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | OwrenZen5 | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| FBDF | ordinarydiffeq | algorithm family not enabled for StiffDDE MethodOfSteps wrapping |
| QNDF | ordinarydiffeq | algorithm family not enabled for StiffDDE MethodOfSteps wrapping |
| NordsieckBDF | ordinarydiffeq | algorithm family not enabled for StiffDDE MethodOfSteps wrapping |





## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/StiffDDE","Robertson_wpd.jmd")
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
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/StiffDDE/Project.toml`
  [f42792ee] DDEProblemLibrary v0.1.12
⌃ [bcd4f6db] DelayDiffEq v6.5.0
  [f3b72e0c] DiffEqDevTools v5.0.0
⌃ [bbf590c4] OrdinaryDiffEqCore v4.23.1
  [d28bc4f8] OrdinaryDiffEqHighOrderRK v2.3.1
  [1344f307] OrdinaryDiffEqLowOrderRK v2.5.1
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.9.3
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.11.1
  [b1df2697] OrdinaryDiffEqTsit5 v2.2.1
⌃ [79d7bb75] OrdinaryDiffEqVerner v2.5.3
  [91a5bcdd] Plots v1.41.11
⌃ [31c91b34] SciMLBenchmarks v0.2.3
⌃ [a6db7da4] SciMLLogging v2.1.1
Info Packages marked with ⌃ have new versions available and may be upgradable.
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/StiffDDE/Manifest.toml`
  [47edcb42] ADTypes v1.25.1
  [14f7f29c] AMD v0.5.4
  [7d9f7c33] Accessors v0.1.46
  [79e6a3ab] Adapt v4.8.1
  [66dad0bd] AliasTables v1.1.3
  [4fba245c] ArrayInterface v7.31.0
  [b2a6c25c] BinaryHeaps v1.1.0
⌃ [70df07ce] BracketingNonlinearSolve v1.15.1
  [35d6a980] ColorSchemes v3.32.0
⌃ [3da002f7] ColorTypes v0.12.5
  [c3611d14] ColorVectorSpace v0.11.3
⌃ [5ae59095] Colors v0.13.4
⌃ [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
  [34da2185] Compat v4.18.1
  [a33af91c] CompositionsBase v0.1.2
⌃ [2569d6c7] ConcreteStructs v0.2.9
  [187b0558] ConstructionBase v1.6.1
  [d38c429a] Contour v0.6.3
  [a8cc5b0e] Crayons v4.2.0
  [f42792ee] DDEProblemLibrary v0.1.12
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
⌃ [bcd4f6db] DelayDiffEq v6.5.0
  [8bb1440f] DelimitedFiles v1.9.1
⌃ [2b5f629d] DiffEqBase v7.23.3
  [f3b72e0c] DiffEqDevTools v5.0.0
⌃ [77a26b50] DiffEqNoiseProcess v5.36.7
  [163ba53b] DiffResults v1.1.0
  [b552c78f] DiffRules v1.18.1
  [a0c0ee7d] DifferentiationInterface v0.7.22
⌃ [31c24e10] Distributions v0.25.136
⌅ [ffbed154] DocStringExtensions v0.9.5
  [4e289a0a] EnumX v1.0.7
⌃ [f151be2c] EnzymeCore v0.8.30
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [c87230d0] FFMPEG v0.4.6
⌃ [7034ab61] FastBroadcast v2.0.0
  [9aa1b823] FastClosures v0.3.2
  [a4df4552] FastPower v1.5.3
  [1a297f60] FillArrays v1.19.0
⌃ [64ca27bc] FindFirstFunctions v3.4.2
  [6a86dc24] FiniteDiff v2.33.1
  [53c48c17] FixedPointNumbers v0.9.4
  [1fa38f19] Format v1.3.7
  [f6369f11] ForwardDiff v1.5.1
  [069b7b12] FunctionWrappers v1.1.3
  [77dc65aa] FunctionWrappersWrappers v1.13.1
  [46192b85] GPUArraysCore v0.2.2
⌃ [28b8d3ca] GR v0.73.30
  [a0844989] Gamma v1.2.2
⌅ [eafb193a] Highlights v0.5.3
  [34004b35] HypergeometricFunctions v0.3.31
  [842dd82b] InlineStrings v2.0.1
  [3587e190] InverseFunctions v0.1.18
  [41ab1584] InvertedIndices v1.3.1
  [92d709cd] IrrationalConstants v0.2.7
  [82899510] IteratorInterfaceExtensions v1.0.0
  [1019f520] JLFzf v0.1.11
  [692b3bcd] JLLWrappers v1.8.0
⌅ [682c06a0] JSON v0.21.4
⌃ [ba0b0d4f] Krylov v0.10.13
⌃ [2faa5264] LHLFactorization v2.5.1
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.18
⌃ [21706172] LazyJLLWrappers v1.2.7
⌃ [87fe0de2] LineSearch v0.1.22
⌃ [7ed4a6bd] LinearSolve v5.23.0
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [1914dd2f] MacroTools v0.5.17
  [bb5d69b7] MaybeInplace v0.1.9
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
⌃ [46d2c3a1] MuladdMacro v0.2.8
  [ffc61752] Mustache v1.1.0
  [77ba4419] NaNMath v1.2.0
⌃ [8913a72c] NonlinearSolve v4.34.0
⌃ [be0214bd] NonlinearSolveBase v2.58.2
⌃ [5959db7a] NonlinearSolveFirstOrder v2.11.2
  [9a2c21bd] NonlinearSolveQuasiNewton v1.17.2
  [26075421] NonlinearSolveSpectralMethods v1.9.1
  [bac558e1] OrderedCollections v2.0.3
⌃ [6ad6398a] OrdinaryDiffEqBDF v2.6.2
⌃ [bbf590c4] OrdinaryDiffEqCore v4.23.1
⌃ [50262376] OrdinaryDiffEqDefault v2.6.3
⌃ [4302a76b] OrdinaryDiffEqDifferentiation v3.16.2
  [d3585ca7] OrdinaryDiffEqFunctionMap v2.3.2
  [d28bc4f8] OrdinaryDiffEqHighOrderRK v2.3.1
  [1344f307] OrdinaryDiffEqLowOrderRK v2.5.1
⌃ [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.13.0
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.9.3
  [b4bd8bb3] OrdinaryDiffEqRosenbrockTableaus v2.4.2
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.11.1
  [b1df2697] OrdinaryDiffEqTsit5 v2.2.1
⌃ [79d7bb75] OrdinaryDiffEqVerner v2.5.3
  [90014a1f] PDMats v0.11.41
⌅ [69de0a69] Parsers v2.8.11
  [ccf2f8ad] PlotThemes v3.3.0
⌅ [995b91a9] PlotUtils v1.5.1
  [91a5bcdd] Plots v1.41.11
  [e409e4f3] PoissonRandom v0.4.16
  [2dfb63ee] PooledArrays v1.4.3
⌃ [d236fae5] PreallocationTools v1.7.3
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [43287f4e] PtrArrays v1.4.0
  [0c0d3e7f] PureKLU v1.8.0
  [1fd47b50] QuadGK v2.11.3
⌃ [a3311ec8] ReactantCore v0.1.28
  [3cdcf5f2] RecipesBase v1.4.0
  [01d81517] RecipesPipeline v0.6.12
⌃ [731186ca] RecursiveArrayTools v4.7.0
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
  [ae5879a3] ResettableStacks v1.4.1
  [9fe22ead] RespecializeParams v1.3.1
  [79098fc4] Rmath v0.9.0
⌃ [47965b36] RootedTrees v2.27.1
  [f2b01f46] Roots v3.0.18
⌃ [7e49a35a] RuntimeGeneratedFunctions v0.5.28
⌃ [0bca4576] SciMLBase v3.63.1
  [b3e5b1b7] SciMLBenchmarkTools v1.3.1
⌃ [31c91b34] SciMLBenchmarks v0.2.3
  [19f34311] SciMLJacobianOperators v0.1.21
⌃ [a6db7da4] SciMLLogging v2.1.1
⌃ [c0aeaf25] SciMLOperators v1.30.7
  [431bcebd] SciMLPublic v1.3.1
  [53ae85a6] SciMLStructures v1.10.7
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [992d4aef] Showoff v1.1.1
⌃ [727e6d20] SimpleNonlinearSolve v2.15.1
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
  [a57abbd0] SparseColumnPivotedQR v2.2.1
  [0a514795] SparseMatrixColorings v0.4.30
  [276daf66] SpecialFunctions v2.9.2
⌅ [d9f839d0] SpecializedDeepcopy v0.2.3
⌃ [90137ffa] StaticArrays v1.9.26
  [1e83bf80] StaticArraysCore v1.4.5
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
  [2913bbd2] StatsBase v0.34.14
  [4c63d2b9] StatsFuns v2.3.1
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
  [09ab397b] StructArrays v0.7.5
⌃ [2efcf032] SymbolicIndexingInterface v0.3.58
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [62fd8b95] TensorCore v0.1.1
  [a759f4b9] TimerOutputs v1.2.3
  [781d530d] TruncatedStacktraces v1.4.0
  [1cfade01] UnicodeFun v0.4.1
  [41fe7b60] Unzip v0.2.0
  [44d3d7a6] Weave v0.10.12
  [ddb6d928] YAML v0.4.18
  [6e34b625] Bzip2_jll v1.0.11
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
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
  [aacddb02] JpegTurbo_jll v3.2.2
  [c1c5ebd0] LAME_jll v4.1.0
  [88015f11] LERC_jll v4.3.1
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
⌅ [e9f186c6] Libffi_jll v3.4.7+0
  [7e76a0d4] Libglvnd_jll v1.7.2+0
  [94ce4f54] Libiconv_jll v1.18.2
  [4b2f31a3] Libmount_jll v2.42.4+0
  [89763e89] Libtiff_jll v4.7.3+0
  [38a345b3] Libuuid_jll v2.42.4+0
  [856f044c] MKL_jll v2025.2.0+0
  [e7412a2a] Ogg_jll v1.3.6+0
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
  [a44049a8] Vulkan_Loader_jll v1.3.243+0
  [a2964d1f] Wayland_jll v1.24.0+0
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

