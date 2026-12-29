---
author: "David Widmann, Chris Rackauckas"
title: "Quorum Sensing Work-Precision Diagrams"
---


# Quorum Sensing

Here we test a model of quorum sensing of Pseudomonas putida IsoF in continuous cultures with constant
delay which was published by K. Buddrus-Schiemann et al. in "Analysis of N-Acylhomoserine Lactone Dynamics in Continuous
Cultures of Pseudomonas Putida IsoF By Use of ELISA and UHPLC/qTOF-MS-derived Measurements
and Mathematical Models", Analytical and Bioanalytical Chemistry, 2014.

```julia
using DelayDiffEq, DiffEqDevTools, DDEProblemLibrary, Plots, SciMLLogging
using OrdinaryDiffEqHighOrderRK, OrdinaryDiffEqLowOrderRK, OrdinaryDiffEqRosenbrock, OrdinaryDiffEqSDIRK,
    OrdinaryDiffEqTsit5, OrdinaryDiffEqVerner
import DDEProblemLibrary: prob_dde_qs
gr()

sol = solve(prob_dde_qs, MethodOfSteps(Vern9()); reltol = 1e-14, abstol = 1e-14)
plot(sol)
```

![](figures/QuorumSensing_1_1.png)



Particularly, we are interested in the third, low-level component of the system:

```julia
ref_sol = solve(prob_dde_qs, MethodOfSteps(Vern9()); reltol = 1e-14, abstol = 1e-14,
    save_idxs = 3)
plot(ref_sol)
```

![](figures/QuorumSensing_2_1.png)



## Qualitative comparisons

First we compare the quality of the solution's third component for different algorithms.

### RK methods

```julia
sol = solve(prob_dde_qs, MethodOfSteps(BS3()); reltol = 1e-3, abstol = 1e-6, save_idxs = 3)
p = plot(sol);
scatter!(p, sol.t, sol.u)
p
```

![](figures/QuorumSensing_3_1.png)

```julia
sol = solve(
    prob_dde_qs, MethodOfSteps(Tsit5()); reltol = 1e-3, abstol = 1e-6, save_idxs = 3)
p = plot(sol);
scatter!(p, sol.t, sol.u)
p
```

![](figures/QuorumSensing_4_1.png)

```julia
sol = solve(prob_dde_qs, MethodOfSteps(RK4()); reltol = 1e-3, abstol = 1e-6, save_idxs = 3)
p = plot(sol);
scatter!(p, sol.t, sol.u)
p
```

![](figures/QuorumSensing_5_1.png)

```julia
sol = solve(prob_dde_qs, MethodOfSteps(DP5()); reltol = 1e-3, abstol = 1e-6, save_idxs = 3)
p = plot(sol);
scatter!(p, sol.t, sol.u)
p
```

![](figures/QuorumSensing_6_1.png)

```julia
sol = solve(prob_dde_qs, MethodOfSteps(DP8()); reltol = 1e-3, abstol = 1e-6, save_idxs = 3)
p = plot(sol);
scatter!(p, sol.t, sol.u)
p
```

![](figures/QuorumSensing_7_1.png)

```julia
sol = solve(
    prob_dde_qs, MethodOfSteps(OwrenZen3()); reltol = 1e-3, abstol = 1e-6, save_idxs = 3)
p = plot(sol);
scatter!(p, sol.t, sol.u)
p
```

![](figures/QuorumSensing_8_1.png)

```julia
sol = solve(
    prob_dde_qs, MethodOfSteps(OwrenZen4()); reltol = 1e-3, abstol = 1e-6, save_idxs = 3)
p = plot(sol);
scatter!(p, sol.t, sol.u)
p
```

![](figures/QuorumSensing_9_1.png)

```julia
sol = solve(
    prob_dde_qs, MethodOfSteps(OwrenZen5()); reltol = 1e-3, abstol = 1e-6, save_idxs = 3)
p = plot(sol);
scatter!(p, sol.t, sol.u)
p
```

![](figures/QuorumSensing_10_1.png)



### Rosenbrock methods

```julia
sol = solve(
    prob_dde_qs, MethodOfSteps(Rosenbrock23()); reltol = 1e-3, abstol = 1e-6, save_idxs = 3)
p = plot(sol);
scatter!(p, sol.t, sol.u)
p
```

![](figures/QuorumSensing_11_1.png)

```julia
sol = solve(
    prob_dde_qs, MethodOfSteps(Rosenbrock32()); reltol = 1e-3, abstol = 1e-6, save_idxs = 3)
p = plot(sol);
scatter!(p, sol.t, sol.u)
p
```

![](figures/QuorumSensing_12_1.png)

```julia
sol = solve(
    prob_dde_qs, MethodOfSteps(Rodas4()); reltol = 1e-3, abstol = 1e-6, save_idxs = 3)
p = plot(sol);
scatter!(p, sol.t, sol.u)
p
```

![](figures/QuorumSensing_13_1.png)

```julia
sol = solve(
    prob_dde_qs, MethodOfSteps(Rodas5()); reltol = 1e-4, abstol = 1e-6, save_idxs = 3)
p = plot(sol);
scatter!(p, sol.t, sol.u)
p
```

![](figures/QuorumSensing_14_1.png)



### Lazy interpolants

```julia
sol = solve(
    prob_dde_qs, MethodOfSteps(Vern7()); reltol = 1e-3, abstol = 1e-6, save_idxs = 3)
p = plot(sol);
scatter!(p, sol.t, sol.u)
p
```

![](figures/QuorumSensing_15_1.png)

```julia
sol = solve(
    prob_dde_qs, MethodOfSteps(Vern9()); reltol = 1e-3, abstol = 1e-6, save_idxs = 3)
p = plot(sol);
scatter!(p, sol.t, sol.u)
p
```

![](figures/QuorumSensing_16_1.png)



## Quantitative comparisons

The benchmark suite is generated automatically via `DiffEqDevTools.autobenchmark`
with `StiffDDE(include_explicit = true)`, wrapping loaded `OrdinaryDiffEq`
Rosenbrock, SDIRK/ESDIRK, and explicit Runge-Kutta solvers with `MethodOfSteps`.
Because `autobenchmark` does not expose `save_idxs` directly as a keyword
argument, we pass `prob_u3 = remake(prob_dde_qs; save_idxs = 3)` so every solver
in both the endpoint and dense lanes evaluates and compares the third component.

```julia
prob_u3 = remake(prob_dde_qs; save_idxs = 3)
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
    prob_u3, profile;
    reference = ref_sol,
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "QuorumSensing",
    verbose = SciMLLogging.None(),
)
```

```
BenchmarkReport("QuorumSensing", lanes=[:endpoint, :dense_output], failures
=3, skipped=3, fingerprint=4cf564ca2e01...)
  :endpoint -> 26 series (default :final)
  :dense_output -> 26 series (default :L2)
```





### Endpoint Work-Precision

```julia
for view in plot_views(report; lanes = (:endpoint,))
    display(plot(view))
end
```

![](figures/QuorumSensing_18_1.png)
![](figures/QuorumSensing_18_2.png)
![](figures/QuorumSensing_18_3.png)
![](figures/QuorumSensing_18_4.png)
![](figures/QuorumSensing_18_5.png)



### Dense Interpolation Work-Precision

Continuous $L^2$ error tests each solver interpolant over the integration
interval.

```julia
for view in plot_views(report; lanes = (:dense_output,))
    display(plot(view))
end
```

![](figures/QuorumSensing_19_1.png)
![](figures/QuorumSensing_19_2.png)
![](figures/QuorumSensing_19_3.png)
![](figures/QuorumSensing_19_4.png)
![](figures/QuorumSensing_19_5.png)



The errors in these diagrams are absolute errors of the third component, so they are best read against its scale in the reference solution, printed below. The model guards only against negative $u_1$ and $u_4$. The chunk below solves the problem with `Tsit5` at the loosest tolerance pair of the diagrams above, with and without `constrained = true`, and prints each solve's return code, the smallest value of the third component and when it occurs, and the largest magnitude of the third component.

```julia
println("Largest |u₃| in the reference solution: ", round(maximum(abs, ref_sol.u); sigdigits = 3))
for (label, alg) in (("Tsit5", MethodOfSteps(Tsit5())), ("Tsit5, constrained", MethodOfSteps(Tsit5(); constrained = true)))
    dsol = solve(prob_dde_qs, alg; abstol = abstols[1], reltol = reltols[1], maxiters = Int(1.0e5))
    u3 = dsol[3, :]
    k = argmin(u3)
    largest = maximum(abs, u3)
    println(
        "$label at abstol = $(abstols[1]), reltol = $(reltols[1]): retcode $(dsol.retcode), ",
        "smallest u₃ = $(round(u3[k]; sigdigits = 3)) at t = $(round(dsol.t[k]; sigdigits = 4)), ",
        "largest |u₃| = $(round(largest; sigdigits = 3))"
    )
end
```

```
Largest |u₃| in the reference solution: 6.89e-7
Tsit5 at abstol = 0.0001, reltol = 0.1: retcode Unstable, smallest u₃ = -1.94e9 at t = 36.29, largest |u₃| = 1.94e9
Tsit5, constrained at abstol = 0.0001, reltol = 0.1: retcode Success, smallest u₃ = -5.63e-6 at t = 35.84, largest |u₃| = 0.000132
```





## Summary

```julia
Base.Text(report_summary_markdown(report))
```

# Benchmark Report: QuorumSensing

## Lane: `:endpoint` (`:final`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| Rodas5P | 8/8 | 1.08e-12 | 0.0002 | order_5, adaptive, rosenbrock, ordinarydiffeq, stiff, recommended, reference, dde |
| Rosenbrock23 | 8/8 | 7.78e-14 | 0.000148 | order_2, adaptive, rosenbrock, ordinarydiffeq, stiff, reference, dde |
| TRBDF2 | 8/8 | 1.64e-12 | 0.000185 | order_2, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, reference, dde |
| KenCarp4 | 8/8 | 1.43e-14 | 0.000206 | order_4, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| Rodas4P | 8/8 | 2.43e-13 | 0.000189 | order_4, adaptive, rosenbrock, ordinarydiffeq, stiff, dde |
| KenCarp3 | 8/8 | 7.22e-14 | 0.000191 | order_3, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| KenCarp47 | 8/8 | 6.47e-13 | 0.000217 | order_4, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| Kvaerno4 | 8/8 | 2.58e-14 | 0.000202 | order_4, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| Kvaerno5 | 8/8 | 3.18e-14 | 0.000201 | order_5, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| Rodas4 | 8/8 | 1.23e-13 | 0.000198 | order_4, adaptive, rosenbrock, ordinarydiffeq, stiff, dde |
| Rodas5 | 8/8 | 6.45e-14 | 0.000192 | order_5, adaptive, rosenbrock, ordinarydiffeq, stiff, dde |
| Rosenbrock32 | 8/8 | 5.08e-12 | 0.000166 | order_3, adaptive, rosenbrock, ordinarydiffeq, stiff, dde |
| SDIRK2 | 8/8 | 1.62e-14 | 0.000212 | order_2, adaptive, sdirk, ordinarydiffeq, stiff, dde |
| DP5 | 8/8 | 1.25e-10 | 6.63e-05 | order_5, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| Tsit5 | 7/8 | 2.42e-12 | 4.13e-05 | order_5, adaptive, explicit_rk, ordinarydiffeq, nonstiff, recommended, reference, dde |
| Vern7 | 8/8 | 2.13e-13 | 8.56e-05 | order_7, adaptive, explicit_rk, ordinarydiffeq, nonstiff, recommended, reference, dde |
| Vern9 | 8/8 | 2.14e-14 | 0.000117 | order_9, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| BS3 | 8/8 | 2.8e-15 | 2.2e-05 | order_3, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| BS5 | 8/8 | 8.58e-12 | 5.71e-05 | order_5, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| DP8 | 7/8 | 3.96e-11 | 0.000124 | order_8, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| Vern6 | 8/8 | 6.15e-14 | 6.97e-05 | order_6, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| Vern8 | 8/8 | 4.49e-13 | 0.000114 | order_8, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| OwrenZen3 | 8/8 | 1.69e-15 | 2.55e-05 | order_3, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| OwrenZen4 | 8/8 | 4.21e-14 | 4.9e-05 | order_4, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| OwrenZen5 | 8/8 | 2.49e-13 | 5.68e-05 | order_5, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| RK4 | 8/8 | 9.24e-14 | 3.99e-05 | order_4, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |

## Lane: `:dense_output` (`:L2`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| Rodas5P | 8/8 | 4.98e-14 | 0.000195 | order_5, adaptive, rosenbrock, ordinarydiffeq, stiff, recommended, reference, dde |
| Rosenbrock23 | 8/8 | 1.31e-12 | 0.000153 | order_2, adaptive, rosenbrock, ordinarydiffeq, stiff, reference, dde |
| TRBDF2 | 8/8 | 1.12e-11 | 0.000183 | order_2, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, reference, dde |
| KenCarp4 | 8/8 | 1.71e-13 | 0.000212 | order_4, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| Rodas4P | 8/8 | 5.59e-14 | 0.000192 | order_4, adaptive, rosenbrock, ordinarydiffeq, stiff, dde |
| KenCarp3 | 8/8 | 6.17e-13 | 0.000195 | order_3, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| KenCarp47 | 8/8 | 1.46e-12 | 0.000221 | order_4, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| Kvaerno4 | 8/8 | 1.07e-13 | 0.000205 | order_4, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| Kvaerno5 | 8/8 | 1.73e-12 | 0.000207 | order_5, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| Rodas4 | 8/8 | 1.08e-14 | 0.00019 | order_4, adaptive, rosenbrock, ordinarydiffeq, stiff, dde |
| Rodas5 | 8/8 | 2.04e-14 | 0.000198 | order_5, adaptive, rosenbrock, ordinarydiffeq, stiff, dde |
| Rosenbrock32 | 8/8 | 5.79e-12 | 0.000169 | order_3, adaptive, rosenbrock, ordinarydiffeq, stiff, dde |
| SDIRK2 | 8/8 | 8.37e-13 | 0.000224 | order_2, adaptive, sdirk, ordinarydiffeq, stiff, dde |
| DP5 | 8/8 | 3.06e-12 | 4.92e-05 | order_5, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| Tsit5 | 7/8 | 1.5e-12 | 4.14e-05 | order_5, adaptive, explicit_rk, ordinarydiffeq, nonstiff, recommended, reference, dde |
| Vern7 | 8/8 | 2.51e-13 | 0.000108 | order_7, adaptive, explicit_rk, ordinarydiffeq, nonstiff, recommended, reference, dde |
| Vern9 | 8/8 | 5.21e-14 | 0.00012 | order_9, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| BS3 | 8/8 | 2.96e-13 | 2.43e-05 | order_3, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| BS5 | 8/8 | 3.64e-11 | 8.05e-05 | order_5, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| DP8 | 8/8 | 5e-11 | 0.000121 | order_8, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| Vern6 | 8/8 | 1.53e-12 | 6.88e-05 | order_6, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| Vern8 | 8/8 | 1.46e-12 | 0.000101 | order_8, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| OwrenZen3 | 8/8 | 2.56e-14 | 3.46e-05 | order_3, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| OwrenZen4 | 8/8 | 4.21e-14 | 5.18e-05 | order_4, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| OwrenZen5 | 8/8 | 3.86e-13 | 5.99e-05 | order_5, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |
| RK4 | 8/8 | 3.07e-13 | 4.39e-05 | order_4, adaptive, explicit_rk, ordinarydiffeq, nonstiff, dde |

## Failures and Timeouts

| Lane | Algorithm | abstol | reltol | Status | Detail |
|:--|:--|--:|--:|:--|:--|
| endpoint | Tsit5 | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | DP8 | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| dense_output | Tsit5 | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |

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
SciMLBenchmarks.weave_file("benchmarks/StiffDDE","QuorumSensing.jmd")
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

