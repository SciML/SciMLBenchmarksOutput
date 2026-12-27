---
author: "Chris Rackauckas"
title: "SDE Basic Weak Work-Precision Diagrams"
---


# SDE Basic Weak Work-Precision Diagrams

In this notebook we will run some benchmarks for the weak error on some simple sample SDEs using `DiffEqDevTools.autobenchmark` with `NonstiffSDE(error_mode = :weak, ...)`. The weak error is defined as:

```math
E_W = \mathbb{E}[Y_\delta(t)] - \mathbb{E}[Y(t)]
```

and is thus a measure of how close the mean of the numerical solution is to the mean of the true solution. Other moments can be measured as well, but the mean is a good stand-in for other properties. Note that convergence of the mean is calculated on a sample. Thus there are actually two sources of error. We have not only the error between the numerical and actual results, but we also have the error of the mean to the true mean due to only taking a finite sample. Using the normal confidence interval of the mean due to the Central Limit Theorem, the error due to finite sampling is

```math
E_S = \sqrt{V[Y(t)]/N}
```

for $N$ being the number of samples. In practice,

```math
E = \max(E_W,E_S)
```

Thus in each case, we will determine the variance of the true solution and use that to estimate the sample error, and the goal is thus to find the numerical method that achieves the sample error most efficiently.

```julia
using StochasticDiffEq, DiffEqDevTools, ParameterizedFunctions, SDEProblemLibrary
using SciMLLogging
using Plots
gr()
import SDEProblemLibrary: prob_sde_additive,
                          prob_sde_linear, prob_sde_wave
const N = 1000
const RELTOLS = 1.0 ./ 10.0 .^ (1:5)
const ABSTOLS = RELTOLS
const DTS = 1.0 ./ 5.0 .^ ((1:length(RELTOLS)) .+ 1)
const SAMPLE_SIZE = Int[10; 1e2; 1e3; 1e4]
weak_results = NamedTuple[]
function record_weak_results!(problem, wp_set, se)
    methods = [
        (
            name = wp.name,
            errors = Float64.(getproperty(wp.errors, wp_set.error_estimate)),
            times = Float64.(wp.times),
        ) for wp in wp_set.wps
    ]
    push!(weak_results, (problem = problem, line = Float64(se[3]), methods = methods))
end
function plot_weak_views(report, se_line)
    for view in plot_views(report; lanes = (:weak,))
        p = plot(view)
        wp_set = last(view)
        finite_times = [t for wp in wp_set.wps for t in wp.times if isfinite(t) && t > 0]
        if !isempty(finite_times) && isfinite(se_line) && se_line > 0
            plot!(p, [se_line; se_line], [minimum(finite_times), maximum(finite_times)];
                color = :red, linestyle = :dash, label = "Sample Error: 1000", lw = 3)
        end
        display(p)
    end
end
```

```
plot_weak_views (generic function with 1 method)
```





### Additive Noise Problem

```math
dX_{t}=\left(\frac{\beta}{\sqrt{1+t}}-\frac{1}{2\left(1+t\right)}X_{t}\right)dt+\frac{\alpha\beta}{\sqrt{1+t}}dW_{t},\thinspace\thinspace\thinspace X_{0}=1
```

where $\alpha=\frac{1}{10}$ and $\beta=\frac{1}{20}$. Actual Solution:

```math
X_{t}=\frac{1}{\sqrt{1+t}}X_{0}+\frac{\beta}{\sqrt{1+t}}\left(t+\alpha W_{t}\right).
```

with exact final expectation $\mathbb{E}[X_1] = (1 + \beta)/\sqrt{2}$.

```julia
prob_add = prob_sde_additive
expected_add = (prob_add.u0 + prob_add.p[2] * prob_add.tspan[2]) / sqrt(1 + prob_add.tspan[2])

profile_add = NonstiffSDE(
    coverage = :comprehensive,
    error_mode = :weak,
    noise_type = :additive,
    abstols = ABSTOLS,
    reltols = RELTOLS,
    dts = DTS,
    expected_value = expected_add,
    numruns = 20,
    numruns_error = N,
    parallel_type = :threads,
    maxiters = Int(1e7),
    timeout = 60.0,
)
report_add = autobenchmark(
    prob_add, profile_add;
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "Additive Noise Weak SDE",
    verbose = SciMLLogging.None(),
)
se_add = get_sample_errors(prob_add, Dict(:alg => SRIW1()), numruns = SAMPLE_SIZE,
    save_everystep = false, parallel_type = :threads,
    sample_error_runs = 100_000, solution_runs = 100)
record_weak_results!("Additive noise", report_add.lanes[:weak], se_add)
plot_weak_views(report_add, se_add[3])
```

![](figures/BasicSDEWeakWorkPrecision_2_1.png)
![](figures/BasicSDEWeakWorkPrecision_2_2.png)
![](figures/BasicSDEWeakWorkPrecision_2_3.png)

```julia
Base.Text(report_summary_markdown(report_add))
```

# Benchmark Report: Additive Noise Weak SDE

## Lane: `:weak` (`:weak_final`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| DRI1 | 5/5 | 2.67e-05 | 0.00515 | order_1_1, adaptive, sde, weak_srk, stochasticdiffeq, weak, recommended, reference |
| EM | 5/5 | 0.000114 | 0.00454 | order_1_2, fixed_step, sde, euler_maruyama, stochasticdiffeq, nonstiff, stiff, weak, reference |
| RDI1WM | 5/5 | 2.63e-06 | 0.00438 | order_1_1, fixed_step, sde, weak_srk, stochasticdiffeq, weak |
| PL1WM | 5/5 | 1.97e-06 | 0.0041 | order_1_1, fixed_step, sde, weak_srk, stochasticdiffeq, weak |
| RDI2WM | 5/5 | 6.11e-05 | 0.00455 | order_1_1, adaptive, sde, weak_srk, stochasticdiffeq, weak |
| SimplifiedEM | 5/5 | 5.81e-06 | 0.00433 | order_1_2, fixed_step, sde, euler_maruyama, stochasticdiffeq, weak |
| RI1 | 5/5 | 8.23e-05 | 0.00443 | order_1_1, adaptive, sde, weak_srk, stochasticdiffeq, weak |
| RI3 | 5/5 | 7.19e-05 | 0.00451 | order_1_1, adaptive, sde, weak_srk, stochasticdiffeq, weak |
| RI5 | 3/5 | 1.97e-05 | 0.00584 | order_1_1, adaptive, sde, weak_srk, stochasticdiffeq, weak |
| RI6 | 5/5 | 1.28e-05 | 0.00472 | order_1_1, adaptive, sde, weak_srk, stochasticdiffeq, weak |
| W2Ito1 | 5/5 | 0.00111 | 0.00491 | order_1_1, adaptive, sde, weak_srk, stochasticdiffeq, weak |

## Failures and Timeouts

| Lane | Algorithm | abstol | reltol | Status | Detail |
|:--|:--|--:|--:|:--|:--|
| weak | RI5 | 0.0001 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, weak_final=NaN) |
| weak | RI5 | 1e-05 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, weak_final=NaN) |

## Skipped / Unavailable Candidates

_No candidate algorithms skipped._






### Scalar Noise

We will use the linear SDE (also known as the Black-Scholes equation)

```math
dX_{t}=\alpha X_{t}dt+\beta X_{t}dW_{t},\thinspace\thinspace\thinspace X_{0}=\frac{1}{2}
```

where $\alpha=1.01$ and $\beta=0.87$. Actual Solution:

```math
X_{t}=X_{0}e^{\left(\alpha-\frac{\beta^{2}}{2}\right)t+\beta W_{t}}.
```

with exact final expectation $\mathbb{E}[X_1] = X_0 e^{\alpha}$.

```julia
prob_lin = prob_sde_linear
expected_lin = prob_lin.u0 * exp(1.01 * prob_lin.tspan[2])

profile_lin = NonstiffSDE(
    coverage = :comprehensive,
    error_mode = :weak,
    noise_type = :diagonal,
    # RI5 diverges to NaN slowly on linear multiplicative noise.
    exclude = [:ri5],
    abstols = ABSTOLS,
    reltols = RELTOLS,
    dts = DTS,
    expected_value = expected_lin,
    numruns = 20,
    numruns_error = N,
    parallel_type = :threads,
    maxiters = Int(1e7),
    timeout = 60.0,
)
report_lin = autobenchmark(
    prob_lin, profile_lin;
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "Linear Scalar Noise Weak SDE",
    verbose = SciMLLogging.None(),
)
se_lin = get_sample_errors(prob_lin, Dict(:alg => SRIW1()), numruns = SAMPLE_SIZE,
    save_everystep = false, parallel_type = :threads,
    sample_error_runs = 100_000, solution_runs = 100)
record_weak_results!("Linear scalar noise", report_lin.lanes[:weak], se_lin)
plot_weak_views(report_lin, se_lin[3])
```

![](figures/BasicSDEWeakWorkPrecision_4_1.png)
![](figures/BasicSDEWeakWorkPrecision_4_2.png)
![](figures/BasicSDEWeakWorkPrecision_4_3.png)

```julia
Base.Text(report_summary_markdown(report_lin))
```

# Benchmark Report: Linear Scalar Noise Weak SDE

## Lane: `:weak` (`:weak_final`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| DRI1 | 5/5 | 0.0263 | 0.00798 | order_1_1, adaptive, sde, weak_srk, stochasticdiffeq, weak, recommended, reference |
| EM | 5/5 | 0.0112 | 0.00433 | order_1_2, fixed_step, sde, euler_maruyama, stochasticdiffeq, nonstiff, stiff, weak, reference |
| RDI1WM | 5/5 | 0.00174 | 0.00432 | order_1_1, fixed_step, sde, weak_srk, stochasticdiffeq, weak |
| PL1WM | 5/5 | 0.00991 | 0.00411 | order_1_1, fixed_step, sde, weak_srk, stochasticdiffeq, weak |
| RDI2WM | 5/5 | 0.00578 | 0.00784 | order_1_1, adaptive, sde, weak_srk, stochasticdiffeq, weak |
| SimplifiedEM | 5/5 | 0.00467 | 0.00398 | order_1_2, fixed_step, sde, euler_maruyama, stochasticdiffeq, weak |
| RI1 | 5/5 | 0.0353 | 0.00876 | order_1_1, adaptive, sde, weak_srk, stochasticdiffeq, weak |
| RI3 | 5/5 | 0.0237 | 0.00908 | order_1_1, adaptive, sde, weak_srk, stochasticdiffeq, weak |
| RI6 | 5/5 | 0.0188 | 0.00797 | order_1_1, adaptive, sde, weak_srk, stochasticdiffeq, weak |
| W2Ito1 | 5/5 | 0.148 | 0.00902 | order_1_1, adaptive, sde, weak_srk, stochasticdiffeq, weak |

## Failures and Timeouts

_No solver failures or timeouts recorded._

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| RI5 | stochasticdiffeq | excluded by profile/caller |






### Scalar Wave SDE

```math
dX_{t}=-\left(\frac{1}{10}\right)^{2}\sin\left(X_{t}\right)\cos^{3}\left(X_{t}\right)dt+\frac{1}{10}\cos^{2}\left(X_{t}\right)dW_{t},\thinspace\thinspace\thinspace X_{0}=1
```

Actual Solution:

```math
X_{t}=\arctan\left(\frac{1}{10}W_{t}+\tan\left(X_{0}\right)\right).
```

```julia
prob_wave = prob_sde_wave

profile_wave = NonstiffSDE(
    coverage = :comprehensive,
    error_mode = :weak,
    noise_type = :diagonal,
    abstols = ABSTOLS,
    reltols = RELTOLS,
    dts = DTS,
    numruns = 20,
    numruns_error = N,
    parallel_type = :threads,
    maxiters = Int(1e7),
    timeout = 60.0,
)
report_wave = autobenchmark(
    prob_wave, profile_wave;
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "Scalar Wave Weak SDE",
    verbose = SciMLLogging.None(),
)
se_wave = get_sample_errors(prob_wave, Dict(:alg => SRIW1()), numruns = SAMPLE_SIZE,
    save_everystep = false, parallel_type = :threads,
    sample_error_runs = 100_000, solution_runs = 100)
record_weak_results!("Scalar wave", report_wave.lanes[:weak], se_wave)
plot_weak_views(report_wave, se_wave[3])
```

![](figures/BasicSDEWeakWorkPrecision_6_1.png)
![](figures/BasicSDEWeakWorkPrecision_6_2.png)
![](figures/BasicSDEWeakWorkPrecision_6_3.png)

```julia
Base.Text(report_summary_markdown(report_wave))
```

# Benchmark Report: Scalar Wave Weak SDE

## Lane: `:weak` (`:weak_final`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| DRI1 | 5/5 | 0.000118 | 2.74e-05 | order_1_1, adaptive, sde, weak_srk, stochasticdiffeq, weak, recommended, reference |
| EM | 5/5 | 2.09e-07 | 2.45e-05 | order_1_2, fixed_step, sde, euler_maruyama, stochasticdiffeq, nonstiff, stiff, weak, reference |
| RDI1WM | 5/5 | 3.07e-05 | 2.5e-05 | order_1_1, fixed_step, sde, weak_srk, stochasticdiffeq, weak |
| PL1WM | 5/5 | 0.00017 | 2.45e-05 | order_1_1, fixed_step, sde, weak_srk, stochasticdiffeq, weak |
| RDI2WM | 5/5 | 4.02e-05 | 2.58e-05 | order_1_1, adaptive, sde, weak_srk, stochasticdiffeq, weak |
| SimplifiedEM | 5/5 | 8.83e-05 | 2.67e-05 | order_1_2, fixed_step, sde, euler_maruyama, stochasticdiffeq, weak |
| RI1 | 5/5 | 1.6e-05 | 2.61e-05 | order_1_1, adaptive, sde, weak_srk, stochasticdiffeq, weak |
| RI3 | 5/5 | 0.000131 | 2.61e-05 | order_1_1, adaptive, sde, weak_srk, stochasticdiffeq, weak |
| RI5 | 2/5 | 0.0014 | 0.000777 | order_1_1, adaptive, sde, weak_srk, stochasticdiffeq, weak |
| RI6 | 5/5 | 0.000141 | 2.72e-05 | order_1_1, adaptive, sde, weak_srk, stochasticdiffeq, weak |
| W2Ito1 | 5/5 | 0.000187 | 2.67e-05 | order_1_1, adaptive, sde, weak_srk, stochasticdiffeq, weak |

## Failures and Timeouts

| Lane | Algorithm | abstol | reltol | Status | Detail |
|:--|:--|--:|--:|:--|:--|
| weak | RI5 | 0.001 | 0.001 | nonfinite_error | Non-finite result (time=4.4205496772999995, weak_final=NaN) |
| weak | RI5 | 0.0001 | 0.0001 | nonfinite_error | Non-finite result (time=4.4589422766, weak_final=NaN) |
| weak | RI5 | 1e-05 | 1e-05 | nonfinite_error | Non-finite result (time=4.360282015200001, weak_final=NaN) |

## Skipped / Unavailable Candidates

_No candidate algorithms skipped._






## Summary

The lines below use each work-precision set and its own dashed sample-error line. A method reaches that line when at least one measured weak error is at or below it; reaching methods are ordered by their cheapest qualifying elapsed time. The dashed "Sample Error: 1000" line comes from `DiffEqDevTools.get_sample_errors`, which currently divides by $\sqrt{N}$ twice, so it is a factor of about $\sqrt{1000}$ below $E_S = \sqrt{V/N}$ (a fix is proposed in https://github.com/SciML/OrdinaryDiffEq.jl/pull/4612); treat comparisons against that line as provisional.

```julia
println("Weak work-precision results computed from the curves above:")
for result in weak_results
    reaching = NamedTuple{(:name, :time), Tuple{String, Float64}}[]
    not_reached = String[]
    for method in result.methods
        qualifying_times = [time for (error, time) in zip(method.errors, method.times) if isfinite(error) && error <= result.line && isfinite(time) && time >= 0]
        if isempty(qualifying_times)
            push!(not_reached, method.name)
        else
            push!(reaching, (name = method.name, time = minimum(qualifying_times)))
        end
    end
    sort!(reaching; by = r -> r.time)
    ordered = isempty(reaching) ? "none" : join(["$(r.name) ($(round(r.time; sigdigits = 3)) s)" for r in reaching], " < ")
    not_reaching = isempty(not_reached) ? "none" : join(not_reached, ", ")
    println("  $(result.problem), sample-error line = $(round(result.line; sigdigits = 4)): reaching, cheapest first: $ordered; not reaching: $not_reaching")
end
```

```
Weak work-precision results computed from the curves above:
  Additive noise, sample-error line = 0.0002303: reaching, cheapest first: 
RDI1WM (0.00438 s) < RI3 (0.00455 s) < RDI2WM (0.00455 s) < RI1 (0.00465 s)
 < RI6 (0.00472 s) < DRI1 (0.00515 s) < SimplifiedEM (0.00792 s) < EM (0.00
814 s) < PL1WM (0.00874 s) < RI5 (0.0631 s); not reaching: W2Ito1
  Linear scalar noise, sample-error line = 0.08229: reaching, cheapest firs
t: SimplifiedEM (0.00398 s) < PL1WM (0.00411 s) < RDI1WM (0.00432 s) < EM (
0.00463 s) < RDI2WM (0.00784 s) < RI6 (0.00797 s) < DRI1 (0.00798 s) < RI1 
(0.00876 s) < RI3 (0.00908 s); not reaching: W2Ito1
  Scalar wave, sample-error line = 0.001774: reaching, cheapest first: EM (
2.45e-5 s) < PL1WM (2.45e-5 s) < RDI1WM (2.5e-5 s) < RDI2WM (2.58e-5 s) < R
I3 (2.61e-5 s) < RI1 (2.61e-5 s) < SimplifiedEM (2.67e-5 s) < W2Ito1 (2.67e
-5 s) < RI6 (2.72e-5 s) < DRI1 (2.74e-5 s) < RI5 (0.158 s); not reaching: n
one
```




## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/NonStiffSDE","BasicSDEWeakWorkPrecision.jmd")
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
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/NonStiffSDE/Project.toml`
  [f3b72e0c] DiffEqDevTools v5.0.0
  [77a26b50] DiffEqNoiseProcess v5.36.7
  [65888b18] ParameterizedFunctions v5.27.3
  [91a5bcdd] Plots v1.41.11
⌃ [c72e72a9] SDEProblemLibrary v1.2.5
  [31c91b34] SciMLBenchmarks v0.2.3
⌃ [a6db7da4] SciMLLogging v2.1.1
  [789caeaf] StochasticDiffEq v7.2.1
Info Packages marked with ⌃ have new versions available and may be upgradable.
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/NonStiffSDE/Manifest.toml`
  [47edcb42] ADTypes v1.25.1
  [14f7f29c] AMD v0.5.4
  [6e696c72] AbstractPlutoDingetjes v1.4.1
  [1520ce14] AbstractTrees v0.4.5
  [7d9f7c33] Accessors v0.1.46
  [79e6a3ab] Adapt v4.8.1
  [66dad0bd] AliasTables v1.1.3
  [ec485272] ArnoldiMethod v0.4.0
  [4fba245c] ArrayInterface v7.31.0
  [4c555306] ArrayLayouts v1.16.2
  [aae01518] BandedMatrices v1.15.0
  [e2ed5e7c] Bijections v0.2.2
  [b2a6c25c] BinaryHeaps v1.1.0
⌃ [caf10ac8] BipartiteGraphs v0.1.16
  [8e7c35d0] BlockArrays v1.11.0
⌃ [70df07ce] BracketingNonlinearSolve v1.15.1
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
⌃ [2569d6c7] ConcreteStructs v0.2.9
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
  [f3b72e0c] DiffEqDevTools v5.0.0
  [77a26b50] DiffEqNoiseProcess v5.36.7
  [163ba53b] DiffResults v1.1.0
  [b552c78f] DiffRules v1.18.1
  [a0c0ee7d] DifferentiationInterface v0.7.22
⌃ [31c24e10] Distributions v0.25.136
⌅ [ffbed154] DocStringExtensions v0.9.5
  [5b8099bc] DomainSets v0.8.3
  [7c1d4256] DynamicPolynomials v0.7.1
  [4e289a0a] EnumX v1.0.7
⌃ [f151be2c] EnzymeCore v0.8.30
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [55351af7] ExproniconLite v0.10.16
  [c87230d0] FFMPEG v0.4.6
  [7034ab61] FastBroadcast v2.0.0
  [9aa1b823] FastClosures v0.3.2
  [a4df4552] FastPower v1.5.3
  [1a297f60] FillArrays v1.19.0
  [64ca27bc] FindFirstFunctions v3.4.2
  [6a86dc24] FiniteDiff v2.33.1
  [53c48c17] FixedPointNumbers v0.9.4
  [1fa38f19] Format v1.3.7
  [f6369f11] ForwardDiff v1.5.1
  [a85aefff] FunctionMaps v0.1.2
  [069b7b12] FunctionWrappers v1.1.3
  [77dc65aa] FunctionWrappersWrappers v1.13.1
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
  [8197267c] IntervalSets v0.7.15
  [3587e190] InverseFunctions v0.1.18
  [41ab1584] InvertedIndices v1.3.1
  [92d709cd] IrrationalConstants v0.2.7
  [82899510] IteratorInterfaceExtensions v1.0.0
  [1019f520] JLFzf v0.1.11
  [692b3bcd] JLLWrappers v1.8.0
⌅ [682c06a0] JSON v0.21.4
  [ae98c720] Jieko v0.2.1
  [ccbc3e58] JumpProcesses v10.3.0
⌃ [ba0b0d4f] Krylov v0.10.13
⌃ [2faa5264] LHLFactorization v2.5.1
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.18
  [21706172] LazyJLLWrappers v1.2.7
⌃ [87fe0de2] LineSearch v0.1.22
⌃ [7ed4a6bd] LinearSolve v5.23.0
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [1914dd2f] MacroTools v0.5.17
  [a3da1e36] MatchMaker v1.3.3
  [bb5d69b7] MaybeInplace v0.1.9
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
⌃ [961ee093] ModelingToolkit v11.49.0
⌃ [7771a370] ModelingToolkitBase v1.85.2
  [6bb917b9] ModelingToolkitTearing v1.20.10
  [2e0e35c7] Moshi v0.3.13
  [46d2c3a1] MuladdMacro v0.2.8
  [102ac46a] MultivariatePolynomials v0.6.7
  [ffc61752] Mustache v1.1.0
  [d8a4904e] MutableArithmetics v1.9.5
  [77ba4419] NaNMath v1.2.0
⌃ [8913a72c] NonlinearSolve v4.34.0
⌃ [be0214bd] NonlinearSolveBase v2.58.2
⌃ [5959db7a] NonlinearSolveFirstOrder v2.11.2
  [9a2c21bd] NonlinearSolveQuasiNewton v1.17.2
  [26075421] NonlinearSolveSpectralMethods v1.9.1
  [6fe1bfb0] OffsetArrays v1.18.0
  [bac558e1] OrderedCollections v2.0.3
⌃ [bbf590c4] OrdinaryDiffEqCore v4.23.1
⌃ [4302a76b] OrdinaryDiffEqDifferentiation v3.16.2
⌃ [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.13.0
  [90014a1f] PDMats v0.11.41
  [65888b18] ParameterizedFunctions v5.27.3
⌅ [69de0a69] Parsers v2.8.11
  [ccf2f8ad] PlotThemes v3.3.0
⌃ [995b91a9] PlotUtils v1.5.1
  [91a5bcdd] Plots v1.41.11
  [e409e4f3] PoissonRandom v0.4.16
  [2dfb63ee] PooledArrays v1.4.3
  [d236fae5] PreallocationTools v1.7.3
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [27ebfcd6] Primes v0.5.7
  [43287f4e] PtrArrays v1.4.0
  [0c0d3e7f] PureKLU v1.8.0
  [1fd47b50] QuadGK v2.11.3
  [a3311ec8] ReactantCore v0.1.28
  [988b38a3] ReadOnlyArrays v0.2.0
  [795d4caa] ReadOnlyDicts v1.0.1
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
  [7e49a35a] RuntimeGeneratedFunctions v0.5.28
⌃ [9dfe8606] SCCNonlinearSolve v1.17.0
⌃ [c72e72a9] SDEProblemLibrary v1.2.5
⌃ [0bca4576] SciMLBase v3.63.1
  [b3e5b1b7] SciMLBenchmarkTools v1.2.0
  [31c91b34] SciMLBenchmarks v0.2.3
  [19f34311] SciMLJacobianOperators v0.1.21
⌃ [a6db7da4] SciMLLogging v2.1.1
⌃ [c0aeaf25] SciMLOperators v1.30.7
  [431bcebd] SciMLPublic v1.3.1
  [53ae85a6] SciMLStructures v1.10.7
  [7e506255] ScopedValues v1.6.2
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [992d4aef] Showoff v1.1.1
⌃ [727e6d20] SimpleNonlinearSolve v2.15.1
  [699a6c99] SimpleTraits v0.9.6
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
  [a57abbd0] SparseColumnPivotedQR v2.2.1
  [0a514795] SparseMatrixColorings v0.4.30
  [276daf66] SpecialFunctions v2.9.2
⌅ [d9f839d0] SpecializedDeepcopy v0.2.3
  [0c0c59c1] StarAlgebras v0.4.7
  [64909d44] StateSelection v1.11.1
⌃ [90137ffa] StaticArrays v1.9.26
  [1e83bf80] StaticArraysCore v1.4.5
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
  [2913bbd2] StatsBase v0.34.14
  [4c63d2b9] StatsFuns v2.3.1
  [789caeaf] StochasticDiffEq v7.2.1
  [19c5a474] StochasticDiffEqCore v2.2.8
  [0520c28c] StochasticDiffEqHighOrder v2.3.0
  [ebf54054] StochasticDiffEqIIF v2.1.2
  [5080b986] StochasticDiffEqImplicit v2.4.0
  [aefaaa88] StochasticDiffEqLeaping v2.1.2
  [90dbc90e] StochasticDiffEqLevyArea v2.1.1
  [d15fe365] StochasticDiffEqLowOrder v2.1.0
  [8c95a807] StochasticDiffEqMilstein v2.2.0
  [db241ea8] StochasticDiffEqROCK v2.2.0
  [49714585] StochasticDiffEqRODE v2.2.3
  [af2a2fcd] StochasticDiffEqWeak v2.3.1
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
  [09ab397b] StructArrays v0.7.5
⌃ [2efcf032] SymbolicIndexingInterface v0.3.58
⌃ [19f23fe9] SymbolicLimits v1.3.3
⌃ [d1185830] SymbolicUtils v4.58.1
⌃ [0c5d862f] Symbolics v7.53.6
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [62fd8b95] TensorCore v0.1.1
  [8ea1fca8] TermInterface v2.0.1
  [a759f4b9] TimerOutputs v1.2.3
  [781d530d] TruncatedStacktraces v1.4.0
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
  [41fe7b60] Unzip v0.2.0
  [d30d5f5c] WeakCacheSets v0.1.1
  [44d3d7a6] Weave v0.10.12
  [ddb6d928] YAML v0.4.18
  [6e34b625] Bzip2_jll v1.0.11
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

