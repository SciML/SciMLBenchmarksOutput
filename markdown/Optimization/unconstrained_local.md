---
author: "SciMLBenchmarks.jl Contributors"
title: "Nonlinear Local Optimization — Unconstrained and Box-Bounded Suite"
---


This benchmark evaluates Julia nonlinear local optimization solvers across 14 classic
smooth test problems: 10 unconstrained problems (dimension $n = 2$ to $n = 100$) and
4 box-bounded problems (including problems with active bounds at the solution).
All objectives use `Optimization.AutoForwardDiff()` for first-order gradients and
(where requested by Hessian-based solvers) nested forward-mode second-order derivatives.

Solvers are discovered automatically from loaded `SciMLBase.OptimizationAlgSpec`
metadata via `SciMLBenchmarkTools.autobenchmark` and `SciMLBenchmarkTools.benchmark_plan`
with `LocalOptimization(coverage = :comprehensive, include_derivative_free = true)`.
Loaded solver packages include `OptimizationOptimJL`, `OptimizationOptimisers`,
`OptimizationIpopt`, `OptimizationLBFGSB`, `OptimizationMadNLP`, `OptimizationNLopt`,
`OptimizationPolyalgorithms`, and `SimpleOptimization` (`OptimizationPRIMA` is
omitted because `PRIMA_jll` ships `libprimac.so` requiring an executable stack, which
fails `dlopen` on glibc 2.41+ Linux runners).

```julia
using Optimization, OptimizationIpopt, OptimizationLBFGSB, OptimizationMadNLP,
    OptimizationNLopt, OptimizationOptimJL, OptimizationOptimisers,
    OptimizationPolyalgorithms, SimpleOptimization,
    ForwardDiff, LinearAlgebra, Statistics, Printf, Logging, Plots,
    SciMLBenchmarkTools

include(joinpath(isdefined(Main, :WEAVE_ARGS) ? WEAVE_ARGS[:folder] : @__DIR__,
    "reference_tools.jl"))

const AD = Optimization.AutoForwardDiff()

function quiet_call(f)
    redirect_stdout(devnull) do
        Logging.with_logger(Logging.NullLogger()) do
            return f()
        end
    end
end

function silent_autobenchmark(prob, profile; kw...)
    return quiet_call(() -> autobenchmark(prob, profile; kw...))
end
```

```
silent_autobenchmark (generic function with 1 method)
```





## Problem Definitions

Each problem records its dimension, starting point, optional box bounds, and a verified
optimal objective value $f^*$. The values $f^* = 0$ are exact because the objectives are
sums of squares with a known zero (for example $x = \mathbf{1}$ for the Rosenbrock, Wood
and HS38 problems), and the box-bounded Rosenbrock and HS45 optima follow from placing each
variable at its bound. For problems without such a closed form (`Penalty I`,
`2D Minimal Surface`, and `Box-Bounded Broyden Tridiagonal`), the reference comes from
`kkt_reference`: Newton's method in 256-bit `BigFloat` arithmetic on the KKT system of the
stated active set, validated by `validate_reference` (KKT residual below $10^{-30}$,
multiplier signs, feasibility and a positive definite reduced Hessian). No solver from the
comparison contributes to these values.

```julia
function ext_rosenbrock(x, p)
    s = zero(eltype(x))
    for i in 1:(length(x) ÷ 2)
        s += 100 * (x[2i] - x[2i - 1]^2)^2 + (1 - x[2i - 1])^2
    end
    return s
end
x0_rosenbrock(n) = [isodd(i) ? -1.2 : 1.0 for i in 1:n]

function powell_singular(x, p)
    s = zero(eltype(x))
    for k in 1:(length(x) ÷ 4)
        j = 4 * (k - 1) + 1
        s += (x[j] + 10 * x[j + 1])^2 + 5 * (x[j + 2] - x[j + 3])^2 +
             (x[j + 1] - 2 * x[j + 2])^4 + 10 * (x[j] - x[j + 3])^4
    end
    return s
end
x0_powell(n) = repeat([3.0, -1.0, 0.0, 1.0], n ÷ 4)

function wood(x, p)
    return 100 * (x[1]^2 - x[2])^2 + (x[1] - 1)^2 + (x[3] - 1)^2 +
           90 * (x[3]^2 - x[4])^2 + 10.1 * ((x[2] - 1)^2 + (x[4] - 1)^2) +
           19.8 * (x[2] - 1) * (x[4] - 1)
end

function beale(x, p)
    return (1.5 - x[1] * (1 - x[2]))^2 + (2.25 - x[1] * (1 - x[2]^2))^2 +
           (2.625 - x[1] * (1 - x[2]^3))^2
end

function helical_valley(x, p)
    theta = atan(x[2], x[1]) / (2pi)
    return 100 * ((x[3] - 10 * theta)^2 + (sqrt(x[1]^2 + x[2]^2) - 1)^2) + x[3]^2
end

function trigonometric(x, p)
    n = length(x)
    sc = sum(cos, x)
    s = zero(eltype(x))
    for i in 1:n
        r = n - sc + i * (1 - cos(x[i])) - sin(x[i])
        s += r^2
    end
    return s
end

function penalty1(x, p)
    a = 1.0e-5
    return a * sum(xi -> (xi - 1)^2, x) + (sum(abs2, x) - 0.25)^2
end

function broyden_tridiag(x, p)
    n = length(x)
    s = zero(eltype(x))
    for i in 1:n
        r = (3 - 2 * x[i]) * x[i] + 1
        i > 1 && (r -= x[i - 1])
        i < n && (r -= 2 * x[i + 1])
        s += r^2
    end
    return s
end

function minimal_surface_2d(x, p)
    m = round(Int, sqrt(length(x)))
    h = 1.0 / (m + 1)
    inv_h = m + 1.0
    u(i, j) = (1 <= i <= m && 1 <= j <= m) ? x[(j - 1) * m + i] :
              ((j == 0 || j == m + 1) ? sin(pi * i * h) : zero(eltype(x)))
    area = zero(eltype(x))
    for j in 0:m, i in 0:m
        ux = (u(i + 1, j) - u(i, j)) * inv_h
        uy = (u(i, j + 1) - u(i, j)) * inv_h
        ux2 = (u(i + 1, j + 1) - u(i, j + 1)) * inv_h
        uy2 = (u(i + 1, j + 1) - u(i + 1, j)) * inv_h
        area += 0.5 * (sqrt(1 + ux^2 + uy^2) + sqrt(1 + ux2^2 + uy2^2)) * h^2
    end
    return area
end

function hs38(x, p)
    return 100 * (x[2] - x[1]^2)^2 + (1 - x[1])^2 + 90 * (x[4] - x[3]^2)^2 +
           (1 - x[3])^2 + 10.1 * ((x[2] - 1)^2 + (x[4] - 1)^2) +
           19.8 * (x[2] - 1) * (x[4] - 1)
end

hs45(x, p) = 2.0 - prod(x) / 120.0

function make_prob(f, x0; lb = nothing, ub = nothing)
    optf = OptimizationFunction(f, AD)
    return lb === nothing ? OptimizationProblem(optf, copy(x0)) :
           OptimizationProblem(optf, copy(x0); lb = lb, ub = ub)
end

prob_pen1_20 = make_prob(penalty1, Float64.(1:20))
prob_ms_64 = make_prob(minimal_surface_2d, zeros(64))
prob_box_broyden_50 = make_prob(broyden_tridiag, fill(-0.2, 50); lb = fill(-0.5, 50), ub = fill(0.5, 50))

reference(prob; kw...) = validate_reference(prob, kkt_reference(prob; kw...))

# All stationary points of Penalty I have equal coordinates c solving
# 2n c^3 + (a - 1/2) c - a = 0, which has a single positive root near 0.1118.
ref_pen1_20 = reference(prob_pen1_20; seed = fill(0.11, 20))
# The area functional is convex, so its stationary point is the global minimum.
ref_ms_64 = reference(prob_ms_64)
# Every interior variable sits at the lower bound; only the end variables are free.
ref_box_broyden_50 = reference(
    prob_box_broyden_50; seed = fill(-0.5, 50),
    active_bounds = Dict(i => :lower for i in 2:49),
)

unconstrained_problems = [
    (name = "ExtRosenbrock (n=20)", prob = make_prob(ext_rosenbrock, x0_rosenbrock(20)), fstar = 0.0, active = 0),
    (name = "ExtRosenbrock (n=100)", prob = make_prob(ext_rosenbrock, x0_rosenbrock(100)), fstar = 0.0, active = 0),
    (name = "PowellSingular (n=20)", prob = make_prob(powell_singular, x0_powell(20)), fstar = 0.0, active = 0),
    (name = "Wood (n=4)", prob = make_prob(wood, [-3.0, -1.0, -3.0, -1.0]), fstar = 0.0, active = 0),
    (name = "Beale (n=2)", prob = make_prob(beale, [1.0, 1.0]), fstar = 0.0, active = 0),
    (name = "HelicalValley (n=3)", prob = make_prob(helical_valley, [-1.0, 0.0, 0.0]), fstar = 0.0, active = 0),
    (name = "Trigonometric (n=20)", prob = make_prob(trigonometric, fill(1.0 / 20, 20)), fstar = 0.0, active = 0),
    (name = "PenaltyI (n=20)", prob = prob_pen1_20, fstar = Float64(ref_pen1_20.fstar), active = 0),
    (name = "BroydenTridiag (n=50)", prob = make_prob(broyden_tridiag, fill(-1.0, 50)), fstar = 0.0, active = 0),
    (name = "MinimalSurface2D (n=64)", prob = prob_ms_64, fstar = Float64(ref_ms_64.fstar), active = 0),
]

bounded_problems = [
    (name = "BoxExtRosenbrock (n=20)", prob = make_prob(ext_rosenbrock, [isodd(i) ? -1.2 : 0.5 for i in 1:20]; lb = fill(-2.0, 20), ub = fill(0.8, 20)), fstar = 0.4, active = 10),
    (name = "BoxBroydenTridiag (n=50)", prob = prob_box_broyden_50, fstar = Float64(ref_box_broyden_50.fstar), active = length(ref_box_broyden_50.active_bounds)),
    (name = "HS38 (n=4)", prob = make_prob(hs38, [-3.0, -1.0, -3.0, -1.0]; lb = fill(-10.0, 4), ub = fill(10.0, 4)), fstar = 0.0, active = 0),
    (name = "HS45 (n=5)", prob = make_prob(hs45, [0.5, 1.0, 1.5, 2.0, 2.5]; lb = zeros(5), ub = [1.0, 2.0, 3.0, 4.0, 5.0]), fstar = 1.0, active = 5),
]

# The remaining reference values are exact: each objective is nonnegative and vanishes at the
# stated point, or (box-bounded cases) every variable sits at the bound that minimizes it.
for (f, x_opt, f_opt) in (
        (ext_rosenbrock, ones(20), 0.0), (ext_rosenbrock, ones(100), 0.0),
        (powell_singular, zeros(20), 0.0), (wood, ones(4), 0.0), (beale, [3.0, 0.5], 0.0),
        (helical_valley, [1.0, 0.0, 0.0], 0.0), (trigonometric, zeros(20), 0.0),
        (hs38, ones(4), 0.0), (hs45, [1.0, 2.0, 3.0, 4.0, 5.0], 1.0),
        (ext_rosenbrock, repeat([0.8, 0.64], 10), 0.4),
    )
    isapprox(f(x_opt, nothing), f_opt; atol = 1.0e-12) ||
        error("$f at its stated optimum is $(f(x_opt, nothing)), not $f_opt")
end
# Broyden Tridiagonal has a zero residual; Newton on its KKT system reaches it.
reference(make_prob(broyden_tridiag, fill(-1.0, 50)); seed = fill(-0.8, 50)).fstar < 1.0e-30 ||
    error("Broyden Tridiagonal has no zero-residual point near the seed")
```

```
true
```





Note on `Trigonometric (n=20)`: while $x^* = 0$ gives the global minimum $f^* = 0$, the
standard Moré-Garbow-Hillstrom starting point $x_0 = \frac{1}{n}\mathbf{1}$ lies near a
well-known local stationary point around $f \approx 1.35 \times 10^{-6}$ (or
$6.86 \times 10^{-6}$), so local solvers may converge to that basin rather than $f^* = 0$.

| Problem | Category | n | Active bounds | Reference f* |
|:--|:--|--:|--:|--:|
| ExtRosenbrock (n=20) | Unconstrained | 20 | 0 | 0 |
| ExtRosenbrock (n=100) | Unconstrained | 100 | 0 | 0 |
| PowellSingular (n=20) | Unconstrained | 20 | 0 | 0 |
| Wood (n=4) | Unconstrained | 4 | 0 | 0 |
| Beale (n=2) | Unconstrained | 2 | 0 | 0 |
| HelicalValley (n=3) | Unconstrained | 3 | 0 | 0 |
| Trigonometric (n=20) | Unconstrained | 20 | 0 | 0 |
| PenaltyI (n=20) | Unconstrained | 20 | 0 | 0.000157777062805 |
| BroydenTridiag (n=50) | Unconstrained | 50 | 0 | 0 |
| MinimalSurface2D (n=64) | Unconstrained | 64 | 0 | 1.85844297098 |
| BoxExtRosenbrock (n=20) | Box-bounded | 20 | 10 | 0.4 |
| BoxBroydenTridiag (n=50) | Box-bounded | 50 | 48 | 11.8112708037 |
| HS38 (n=4) | Box-bounded | 4 | 0 | 0 |
| HS45 (n=5) | Box-bounded | 5 | 5 | 1 |





## Work-Precision Showcases

Representative work-precision sweeps generated via
`SciMLBenchmarkTools.autobenchmark(..., LocalOptimization(coverage = :comprehensive, include_derivative_free = true); best_ranking = :pareto)`.
Each tolerance point runs `numruns = 5` timed repetitions with a finite `timeout = 15.0`
seconds so slow derivative-free solvers cannot stall the benchmark.

```julia
function run_showcase(item; abstols = 1.0 ./ 10.0 .^ (3:8), maxiters = 2000, numruns = 5, timeout = 15.0)
    profile = LocalOptimization(
        coverage = :comprehensive,
        include_derivative_free = true,
        opt_value = item.fstar,
        abstols = abstols,
        reltols = abstols,
        maxiters = maxiters,
        numruns = numruns,
        timeout = timeout,
    )
    return silent_autobenchmark(
        item.prob, profile;
        env = @__MODULE__,
        best_ranking = :pareto,
        problem_name = item.name,
    )
end
```

```
run_showcase (generic function with 1 method)
```





### Extended Rosenbrock (`n = 20`)

```julia
report_ros20 = run_showcase(unconstrained_problems[1])
for view in plot_views(report_ros20)
    display(plot(view))
end
```

![](figures/unconstrained_local_5_1.png)
![](figures/unconstrained_local_5_2.png)
![](figures/unconstrained_local_5_3.png)
![](figures/unconstrained_local_5_4.png)
![](figures/unconstrained_local_5_5.png)
![](figures/unconstrained_local_5_6.png)

```julia
Base.Text(report_summary_markdown(report_ros20))
```

# Benchmark Report: ExtRosenbrock (n=20)

## Lane: `:optimization` (`:objective_gap`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| Ipopt | 6/6 | 3.74e-20 | 0.00205 | interior_point, ipopt, optimization, reference, local_optimization, unconstrained, external |
| MadNLP | 6/6 | 3.74e-20 | 0.00068 | interior_point, madnlp, optimization, reference, local_optimization, unconstrained, external |
| NLopt LD_LBFGS | 6/6 | 6.87e-16 | 7.52e-05 | quasi_newton, nlopt, optimization, reference, local_optimization, unconstrained, external |
| BFGS | 6/6 | 2.75e-07 | 9.74e-05 | quasi_newton, optim, optimization, reference, local_optimization, unconstrained |
| LBFGS | 6/6 | 1.65e-19 | 0.000128 | quasi_newton, optim, optimization, reference, local_optimization, unconstrained |
| NelderMead | 0/6 | — | — | simplex, optim, optimization, local_optimization, derivative_free, unconstrained |
| PolyOpt | 6/6 | 1.23e-14 | 0.0056 | polyalgorithm, optimization, reference, local_optimization, unconstrained |
| LBFGSB | 6/6 | 5.74e-17 | 0.000191 | quasi_newton, lbfgsb, optimization, local_optimization, unconstrained, external |
| NLopt AUGLAG (LD_LBFGS) | 6/6 | 9e-22 | 0.000139 | augmented_lagrangian, nlopt, optimization, local_optimization, unconstrained, external |
| NLopt LD_SLSQP | 6/6 | 2.91e-06 | 0.000721 | sqp, nlopt, optimization, local_optimization, unconstrained, external |
| NLopt LN_BOBYQA | 3/6 | 39.6 | 0.000188 | trust_region, nlopt, optimization, local_optimization, derivative_free, unconstrained, external |
| ConjugateGradient | 6/6 | 1.08e-17 | 4.27e-05 | conjugate_gradient, optim, optimization, local_optimization, unconstrained |
| Newton | 6/6 | 1.53e-27 | 0.000217 | newton, optim, optimization, local_optimization, unconstrained |
| NewtonTrustRegion | 6/6 | 8.54e-25 | 0.000405 | newton, trust_region, optim, optimization, local_optimization, unconstrained |
| KrylovTrustRegion | 6/6 | 8.65e-17 | 0.00015 | newton, trust_region, krylov, optim, optimization, local_optimization, unconstrained |

## Failures and Timeouts

| Lane | Algorithm | abstol | reltol | Status | Detail |
|:--|:--|--:|--:|:--|:--|
| optimization | NelderMead | 0.001 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | NelderMead | 0.0001 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | NelderMead | 1e-05 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | NelderMead | 1e-06 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | NelderMead | 1e-07 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | NelderMead | 1e-08 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | NLopt LN_BOBYQA | 1e-06 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | NLopt LN_BOBYQA | 1e-07 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | NLopt LN_BOBYQA | 1e-08 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| Adam | optimisers | stochastic solvers disabled on LocalOptimization profile |
| NLopt GN_CRS2_LM | nlopt | global optimization solvers disabled on LocalOptimization profile |
| NLopt GN_DIRECT | nlopt | global optimization solvers disabled on LocalOptimization profile |
| IPNewton | optim | algorithm requires box bounds or nonlinear constraints |
| ParticleSwarm | optim | global optimization solvers disabled on LocalOptimization profile |
| SAMIN | optim | global optimization solvers disabled on LocalOptimization profile |
| SimulatedAnnealing | optim | global optimization solvers disabled on LocalOptimization profile |
| AdamW | optimisers | stochastic solvers disabled on LocalOptimization profile |
| RMSProp | optimisers | stochastic solvers disabled on LocalOptimization profile |
| NLopt GN_ESCH | nlopt | global optimization solvers disabled on LocalOptimization profile |






### Powell Singular (`n = 20`)

```julia
report_pow20 = run_showcase(unconstrained_problems[3])
for view in plot_views(report_pow20)
    display(plot(view))
end
```

![](figures/unconstrained_local_7_1.png)
![](figures/unconstrained_local_7_2.png)
![](figures/unconstrained_local_7_3.png)
![](figures/unconstrained_local_7_4.png)
![](figures/unconstrained_local_7_5.png)
![](figures/unconstrained_local_7_6.png)

```julia
Base.Text(report_summary_markdown(report_pow20))
```

# Benchmark Report: PowellSingular (n=20)

## Lane: `:optimization` (`:objective_gap`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| Ipopt | 6/6 | 3.33e-11 | 0.00168 | interior_point, ipopt, optimization, reference, local_optimization, unconstrained, external |
| MadNLP | 6/6 | 3.33e-11 | 0.000456 | interior_point, madnlp, optimization, reference, local_optimization, unconstrained, external |
| NLopt LD_LBFGS | 6/6 | 9.67e-09 | 4.61e-05 | quasi_newton, nlopt, optimization, reference, local_optimization, unconstrained, external |
| BFGS | 6/6 | 2.13e-08 | 4.04e-05 | quasi_newton, optim, optimization, reference, local_optimization, unconstrained |
| LBFGS | 6/6 | 1.31e-08 | 4.16e-05 | quasi_newton, optim, optimization, reference, local_optimization, unconstrained |
| NelderMead | 0/6 | — | — | simplex, optim, optimization, local_optimization, derivative_free, unconstrained |
| PolyOpt | 6/6 | 1.53e-09 | 0.00601 | polyalgorithm, optimization, reference, local_optimization, unconstrained |
| LBFGSB | 6/6 | 8.47e-09 | 0.00014 | quasi_newton, lbfgsb, optimization, local_optimization, unconstrained, external |
| NLopt AUGLAG (LD_LBFGS) | 6/6 | 3.09e-15 | 0.000193 | augmented_lagrangian, nlopt, optimization, local_optimization, unconstrained, external |
| NLopt LD_SLSQP | 6/6 | 2.76e-08 | 0.000162 | sqp, nlopt, optimization, local_optimization, unconstrained, external |
| NLopt LN_BOBYQA | 6/6 | 9.07e-05 | 0.000425 | trust_region, nlopt, optimization, local_optimization, derivative_free, unconstrained, external |
| ConjugateGradient | 6/6 | 3.35e-07 | 4.39e-05 | conjugate_gradient, optim, optimization, local_optimization, unconstrained |
| Newton | 6/6 | 1.69e-10 | 0.000175 | newton, optim, optimization, local_optimization, unconstrained |
| NewtonTrustRegion | 6/6 | 3.18e-10 | 0.000316 | newton, trust_region, optim, optimization, local_optimization, unconstrained |
| KrylovTrustRegion | 4/6 | 5.26e-10 | 0.000147 | newton, trust_region, krylov, optim, optimization, local_optimization, unconstrained |

## Failures and Timeouts

| Lane | Algorithm | abstol | reltol | Status | Detail |
|:--|:--|--:|--:|:--|:--|
| optimization | NelderMead | 0.001 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | NelderMead | 0.0001 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | NelderMead | 1e-05 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | NelderMead | 1e-06 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | NelderMead | 1e-07 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | NelderMead | 1e-08 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | KrylovTrustRegion | 1e-07 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | KrylovTrustRegion | 1e-08 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| Adam | optimisers | stochastic solvers disabled on LocalOptimization profile |
| NLopt GN_CRS2_LM | nlopt | global optimization solvers disabled on LocalOptimization profile |
| NLopt GN_DIRECT | nlopt | global optimization solvers disabled on LocalOptimization profile |
| IPNewton | optim | algorithm requires box bounds or nonlinear constraints |
| ParticleSwarm | optim | global optimization solvers disabled on LocalOptimization profile |
| SAMIN | optim | global optimization solvers disabled on LocalOptimization profile |
| SimulatedAnnealing | optim | global optimization solvers disabled on LocalOptimization profile |
| AdamW | optimisers | stochastic solvers disabled on LocalOptimization profile |
| RMSProp | optimisers | stochastic solvers disabled on LocalOptimization profile |
| NLopt GN_ESCH | nlopt | global optimization solvers disabled on LocalOptimization profile |






### Broyden Tridiagonal (`n = 50`)

```julia
report_broy50 = run_showcase(unconstrained_problems[9])
for view in plot_views(report_broy50)
    display(plot(view))
end
```

![](figures/unconstrained_local_9_1.png)
![](figures/unconstrained_local_9_2.png)
![](figures/unconstrained_local_9_3.png)
![](figures/unconstrained_local_9_4.png)
![](figures/unconstrained_local_9_5.png)
![](figures/unconstrained_local_9_6.png)

```julia
Base.Text(report_summary_markdown(report_broy50))
```

# Benchmark Report: BroydenTridiag (n=50)

## Lane: `:optimization` (`:objective_gap`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| Ipopt | 6/6 | 6.02e-30 | 0.00175 | interior_point, ipopt, optimization, reference, local_optimization, unconstrained, external |
| MadNLP | 6/6 | 4.93e-30 | 0.00093 | interior_point, madnlp, optimization, reference, local_optimization, unconstrained, external |
| NLopt LD_LBFGS | 6/6 | 4.9e-10 | 6.05e-05 | quasi_newton, nlopt, optimization, reference, local_optimization, unconstrained, external |
| BFGS | 6/6 | 6.38e-09 | 0.000111 | quasi_newton, optim, optimization, reference, local_optimization, unconstrained |
| LBFGS | 6/6 | 7.97e-10 | 4.65e-05 | quasi_newton, optim, optimization, reference, local_optimization, unconstrained |
| NelderMead | 0/6 | — | — | simplex, optim, optimization, local_optimization, derivative_free, unconstrained |
| PolyOpt | 6/6 | 3.56e-30 | 0.00755 | polyalgorithm, optimization, reference, local_optimization, unconstrained |
| LBFGSB | 6/6 | 1.9e-09 | 0.000116 | quasi_newton, lbfgsb, optimization, local_optimization, unconstrained, external |
| NLopt AUGLAG (LD_LBFGS) | 6/6 | 7.68e-18 | 0.000208 | augmented_lagrangian, nlopt, optimization, local_optimization, unconstrained, external |
| NLopt LD_SLSQP | 6/6 | 0.713 | 0.00343 | sqp, nlopt, optimization, local_optimization, unconstrained, external |
| NLopt LN_BOBYQA | 6/6 | 1.3e-05 | 0.0113 | trust_region, nlopt, optimization, local_optimization, derivative_free, unconstrained, external |
| ConjugateGradient | 6/6 | 9.33e-10 | 3.98e-05 | conjugate_gradient, optim, optimization, local_optimization, unconstrained |
| Newton | 6/6 | 5.47e-30 | 0.000948 | newton, optim, optimization, local_optimization, unconstrained |
| NewtonTrustRegion | 6/6 | 4.85e-28 | 0.00192 | newton, trust_region, optim, optimization, local_optimization, unconstrained |
| KrylovTrustRegion | 6/6 | 3.8e-19 | 0.00035 | newton, trust_region, krylov, optim, optimization, local_optimization, unconstrained |

## Failures and Timeouts

| Lane | Algorithm | abstol | reltol | Status | Detail |
|:--|:--|--:|--:|:--|:--|
| optimization | NelderMead | 0.001 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | NelderMead | 0.0001 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | NelderMead | 1e-05 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | NelderMead | 1e-06 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | NelderMead | 1e-07 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | NelderMead | 1e-08 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| Adam | optimisers | stochastic solvers disabled on LocalOptimization profile |
| NLopt GN_CRS2_LM | nlopt | global optimization solvers disabled on LocalOptimization profile |
| NLopt GN_DIRECT | nlopt | global optimization solvers disabled on LocalOptimization profile |
| IPNewton | optim | algorithm requires box bounds or nonlinear constraints |
| ParticleSwarm | optim | global optimization solvers disabled on LocalOptimization profile |
| SAMIN | optim | global optimization solvers disabled on LocalOptimization profile |
| SimulatedAnnealing | optim | global optimization solvers disabled on LocalOptimization profile |
| AdamW | optimisers | stochastic solvers disabled on LocalOptimization profile |
| RMSProp | optimisers | stochastic solvers disabled on LocalOptimization profile |
| NLopt GN_ESCH | nlopt | global optimization solvers disabled on LocalOptimization profile |






### Box-Bounded Extended Rosenbrock (`n = 20`)

```julia
report_box_ros20 = run_showcase(bounded_problems[1])
for view in plot_views(report_box_ros20)
    display(plot(view))
end
```

![](figures/unconstrained_local_11_1.png)
![](figures/unconstrained_local_11_2.png)
![](figures/unconstrained_local_11_3.png)
![](figures/unconstrained_local_11_4.png)
![](figures/unconstrained_local_11_5.png)
![](figures/unconstrained_local_11_6.png)

```julia
Base.Text(report_summary_markdown(report_box_ros20))
```

# Benchmark Report: BoxExtRosenbrock (n=20)

## Lane: `:optimization` (`:objective_gap`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| Ipopt | 6/6 | 7.42e-08 | 0.00198 | interior_point, ipopt, optimization, reference, local_optimization, bounded, external |
| MadNLP | 6/6 | 7.42e-08 | 0.000643 | interior_point, madnlp, optimization, reference, local_optimization, bounded, external |
| NLopt LD_LBFGS | 6/6 | 2.22e-16 | 5.42e-05 | quasi_newton, nlopt, optimization, reference, local_optimization, bounded, external |
| BFGS | 6/6 | 4.83e-08 | 0.000287 | quasi_newton, optim, optimization, reference, local_optimization, bounded |
| LBFGS | 6/6 | 7.22e-16 | 0.000126 | quasi_newton, optim, optimization, reference, local_optimization, bounded |
| NelderMead | 6/6 | 32.4 | 0.000796 | simplex, optim, optimization, local_optimization, derivative_free, bounded |
| LBFGSB | 6/6 | 2.22e-16 | 2.74e-05 | quasi_newton, lbfgsb, optimization, local_optimization, bounded, external |
| NLopt AUGLAG (LD_LBFGS) | 6/6 | 2.22e-16 | 0.000105 | augmented_lagrangian, nlopt, optimization, local_optimization, bounded, external |
| NLopt LD_SLSQP | 6/6 | 9.39e-10 | 9.64e-05 | sqp, nlopt, optimization, local_optimization, bounded, external |
| NLopt LN_BOBYQA | 3/6 | 18.4 | 0.000777 | trust_region, nlopt, optimization, local_optimization, derivative_free, bounded, external |
| ConjugateGradient | 6/6 | 1.39e-15 | 0.000155 | conjugate_gradient, optim, optimization, local_optimization, bounded |
| IPNewton | 6/6 | 4.81e-11 | 0.000447 | interior_point, optim, optimization, local_optimization, bounded, constrained_only |
| Newton | 0/6 | — | — | newton, optim, optimization, local_optimization, bounded |
| NewtonTrustRegion | 0/6 | — | — | newton, trust_region, optim, optimization, local_optimization, bounded |
| KrylovTrustRegion | 0/6 | — | — | newton, trust_region, krylov, optim, optimization, local_optimization, bounded |

## Failures and Timeouts

| Lane | Algorithm | abstol | reltol | Status | Detail |
|:--|:--|--:|--:|:--|:--|
| optimization | NLopt LN_BOBYQA | 1e-06 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | NLopt LN_BOBYQA | 1e-07 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | NLopt LN_BOBYQA | 1e-08 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | Newton | 0.001 | 0.001 | exception | ArgumentError: Newton is not supported as the Fminbox optimizer. |
| optimization | Newton | 0.0001 | 0.0001 | exception | ArgumentError: Newton is not supported as the Fminbox optimizer. |
| optimization | Newton | 1e-05 | 1e-05 | exception | ArgumentError: Newton is not supported as the Fminbox optimizer. |
| optimization | Newton | 1e-06 | 1e-06 | exception | ArgumentError: Newton is not supported as the Fminbox optimizer. |
| optimization | Newton | 1e-07 | 1e-07 | exception | ArgumentError: Newton is not supported as the Fminbox optimizer. |
| optimization | Newton | 1e-08 | 1e-08 | exception | ArgumentError: Newton is not supported as the Fminbox optimizer. |
| optimization | NewtonTrustRegion | 0.001 | 0.001 | exception | ArgumentError: Newton is not supported as the Fminbox optimizer. |
| optimization | NewtonTrustRegion | 0.0001 | 0.0001 | exception | ArgumentError: Newton is not supported as the Fminbox optimizer. |
| optimization | NewtonTrustRegion | 1e-05 | 1e-05 | exception | ArgumentError: Newton is not supported as the Fminbox optimizer. |
| optimization | NewtonTrustRegion | 1e-06 | 1e-06 | exception | ArgumentError: Newton is not supported as the Fminbox optimizer. |
| optimization | NewtonTrustRegion | 1e-07 | 1e-07 | exception | ArgumentError: Newton is not supported as the Fminbox optimizer. |
| optimization | NewtonTrustRegion | 1e-08 | 1e-08 | exception | ArgumentError: Newton is not supported as the Fminbox optimizer. |
| optimization | KrylovTrustRegion | 0.001 | 0.001 | exception | You need to specify a valid inner optimizer for Fminbox, Optim.KrylovTrustRegion{Float64}(1.0, 100.0, 0.1, 0.25, 0.75, 0.01) is not supported. Please consult the documentation. |
| optimization | KrylovTrustRegion | 0.0001 | 0.0001 | exception | You need to specify a valid inner optimizer for Fminbox, Optim.KrylovTrustRegion{Float64}(1.0, 100.0, 0.1, 0.25, 0.75, 0.01) is not supported. Please consult the documentation. |
| optimization | KrylovTrustRegion | 1e-05 | 1e-05 | exception | You need to specify a valid inner optimizer for Fminbox, Optim.KrylovTrustRegion{Float64}(1.0, 100.0, 0.1, 0.25, 0.75, 0.01) is not supported. Please consult the documentation. |
| optimization | KrylovTrustRegion | 1e-06 | 1e-06 | exception | You need to specify a valid inner optimizer for Fminbox, Optim.KrylovTrustRegion{Float64}(1.0, 100.0, 0.1, 0.25, 0.75, 0.01) is not supported. Please consult the documentation. |
| optimization | KrylovTrustRegion | 1e-07 | 1e-07 | exception | You need to specify a valid inner optimizer for Fminbox, Optim.KrylovTrustRegion{Float64}(1.0, 100.0, 0.1, 0.25, 0.75, 0.01) is not supported. Please consult the documentation. |
| optimization | KrylovTrustRegion | 1e-08 | 1e-08 | exception | You need to specify a valid inner optimizer for Fminbox, Optim.KrylovTrustRegion{Float64}(1.0, 100.0, 0.1, 0.25, 0.75, 0.01) is not supported. Please consult the documentation. |

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| Adam | optimisers | stochastic solvers disabled on LocalOptimization profile |
| PolyOpt | optimization | algorithm does not support box bounds (lb/ub) |
| NLopt GN_CRS2_LM | nlopt | global optimization solvers disabled on LocalOptimization profile |
| NLopt GN_DIRECT | nlopt | global optimization solvers disabled on LocalOptimization profile |
| ParticleSwarm | optim | global optimization solvers disabled on LocalOptimization profile |
| SAMIN | optim | global optimization solvers disabled on LocalOptimization profile |
| SimulatedAnnealing | optim | global optimization solvers disabled on LocalOptimization profile |
| AdamW | optimisers | stochastic solvers disabled on LocalOptimization profile |
| RMSProp | optimisers | stochastic solvers disabled on LocalOptimization profile |
| NLopt GN_ESCH | nlopt | global optimization solvers disabled on LocalOptimization profile |






## Multi-Problem Sweep and Dolan-Moré Performance Profiles

To compare robustness and speed across every problem in each category, we use
`SciMLBenchmarkTools.benchmark_plan` to automatically discover all compatible loaded
solvers, then execute each solver once after warm-up with a finite time budget
(`maxtime = 10.0` seconds, `maxiters = 2000`, target tolerance `1e-6`). A solve counts as
**successful** when it returns a successful `retcode` (`SciMLBase.successful_retcode`;
`MaxIters` and every other failure code count as non-converged) and a finite objective with
$|f(x) - f^*| \le \max(10^{-4}, 10^{-4} |f^*|)$.

```julia
const _SETUP_META_KEYS = (:alg, :tags, :spec_id, :name, :auto_tags,
    :allow_maxiters_retcode, :fixed_budget, :prob_choice, :abstol, :reltol)

function safe_solve(prob, setup; tol = 1.0e-6, maxiters = 2000, maxtime = 10.0)
    alg = setup[:alg]
    extra = Dict{Symbol, Any}(k => v for (k, v) in setup if !(k in _SETUP_META_KEYS))
    kw = merge(extra, Dict{Symbol, Any}(:abstol => tol, :reltol => tol, :maxiters => maxiters, :maxtime => maxtime))
    t0 = time_ns()
    sol = quiet_call(() -> solve(prob, alg; kw...))
    dt = (time_ns() - t0) * 1.0e-9
    return sol, dt
end

function classify_solution(sol, fstar; gap_tol = 1.0e-4)
    obj = Float64(sol.objective)
    finite = isfinite(obj)
    gap = finite ? abs(obj - fstar) : NaN
    solved = finite && successful_retcode(sol.retcode) && gap <= max(gap_tol, gap_tol * abs(fstar))
    return (; solved, finite, gap)
end

function run_category_sweep(items; tol = 1.0e-6, maxiters = 2000, maxtime = 10.0, gap_tol = 1.0e-4)
    profile = LocalOptimization(
        coverage = :comprehensive,
        include_derivative_free = true,
        opt_value = 0.0,
        maxiters = maxiters,
        numruns = 1,
        timeout = maxtime,
    )
    # Discover union of compatible solvers across all problems in category
    solver_order = Symbol[]
    solver_names = Dict{Symbol, String}()
    plans = Vector{Any}(undef, length(items))
    for (pi, item) in enumerate(items)
        plan = benchmark_plan(item.prob, profile; env = @__MODULE__, problem_name = item.name)
        plans[pi] = plan
        lane = plan.lanes[1]
        for (sid, s) in zip(lane.spec_ids, lane.setups)
            if !haskey(solver_names, sid)
                push!(solver_order, sid)
                solver_names[sid] = String(s[:name])
            end
        end
    end

    np = length(items)
    ns = length(solver_order)
    times = fill(NaN, np, ns)
    gaps = fill(NaN, np, ns)
    solved = falses(np, ns)
    failed = falses(np, ns)
    applicable = falses(np, ns)

    for (pi, item) in enumerate(items)
        lane = plans[pi].lanes[1]
        sid_to_setup = Dict(sid => s for (sid, s) in zip(lane.spec_ids, lane.setups))
        for (si, sid) in enumerate(solver_order)
            haskey(sid_to_setup, sid) || continue
            applicable[pi, si] = true
            setup = sid_to_setup[sid]
            try
                # Warm-up solve (captures compilation outside timed solve)
                safe_solve(item.prob, setup; tol = tol, maxiters = maxiters, maxtime = maxtime)
                sol, dt = safe_solve(item.prob, setup; tol = tol, maxiters = maxiters, maxtime = maxtime)
                outcome = classify_solution(sol, item.fstar; gap_tol)
                if outcome.finite
                    times[pi, si] = dt
                    gaps[pi, si] = outcome.gap
                end
                solved[pi, si] = outcome.solved
                failed[pi, si] = !outcome.solved
            catch
                failed[pi, si] = true
            end
        end
    end

    return (;
        solver_ids = solver_order,
        solver_names = [solver_names[sid] for sid in solver_order],
        times, gaps, solved, failed, applicable,
    )
end

function dolan_more_plot(res; title::String, max_ratio::Float64 = 100.0)
    np, ns = size(res.times)
    ratios = fill(Inf, np, ns)
    for pi in 1:np
        best = Inf
        for si in 1:ns
            if res.solved[pi, si] && isfinite(res.times[pi, si]) && res.times[pi, si] > 0
                best = min(best, res.times[pi, si])
            end
        end
        if isfinite(best)
            for si in 1:ns
                if res.solved[pi, si] && isfinite(res.times[pi, si])
                    ratios[pi, si] = res.times[pi, si] / best
                end
            end
        end
    end

    # Rank solvers by total solved then median ratio for readable legend order
    order = sort(1:ns; by = si -> (-count(@view res.solved[:, si]), begin
        rs = filter(isfinite, @view ratios[:, si])
        isempty(rs) ? Inf : median(rs)
    end))

    p = plot(;
        title = title,
        xlabel = "Performance ratio tau (time / best solver time)",
        ylabel = "Fraction of problems solved",
        xscale = :log10,
        xlims = (1.0, max_ratio),
        ylims = (0.0, 1.05),
        legend = :outertopright,
        size = (920, 480),
        left_margin = 5Plots.mm,
        bottom_margin = 5Plots.mm,
    )

    for si in order
        rs = sort(filter(r -> isfinite(r) && r <= max_ratio, @view ratios[:, si]))
        xs = Float64[1.0]
        ys = Float64[0.0]
        for (k, r) in enumerate(rs)
            push!(xs, r)
            push!(ys, (k - 1) / np)
            push!(xs, r)
            push!(ys, k / np)
        end
        push!(xs, max_ratio)
        push!(ys, length(rs) / np)
        plot!(p, xs, ys; label = res.solver_names[si], linewidth = 2)
    end
    return p
end

function scoreboard_markdown(res; title::String)
    np, ns = size(res.times)
    rows = NamedTuple[]
    for si in 1:ns
        n_app = count(@view res.applicable[:, si])
        n_sol = count(@view res.solved[:, si])
        n_fail = count(@view res.failed[:, si])
        t_vals = [res.times[pi, si] for pi in 1:np if res.solved[pi, si] && isfinite(res.times[pi, si])]
        g_vals = [res.gaps[pi, si] for pi in 1:np if isfinite(res.gaps[pi, si])]
        push!(rows, (;
            name = res.solver_names[si],
            solved = n_sol,
            applicable = n_app,
            rate = n_app > 0 ? 100.0 * n_sol / n_app : 0.0,
            med_ms = isempty(t_vals) ? NaN : 1.0e3 * median(t_vals),
            med_gap = isempty(g_vals) ? NaN : median(g_vals),
            failed = n_fail,
        ))
    end
    sort!(rows; by = r -> (-r.solved, isnan(r.med_ms) ? Inf : r.med_ms))
    io = IOBuffer()
    println(io, "### ", title)
    println(io)
    println(io, "| Solver | Solved | Success Rate | Median Time (ms) | Median Gap | Non-converged / Failed |")
    println(io, "|:--|--:|--:|--:|--:|--:|")
    for r in rows
        t_str = isnan(r.med_ms) ? "-" : @sprintf("%.3f", r.med_ms)
        g_str = isnan(r.med_gap) ? "-" : @sprintf("%.2e", r.med_gap)
        @printf(io, "| %s | %d/%d | %.1f%% | %s | %s | %d |\n",
            r.name, r.solved, r.applicable, r.rate, t_str, g_str, r.failed)
    end
    return String(take!(io))
end
```

```
scoreboard_markdown (generic function with 1 method)
```





### Unconstrained Suite (10 Problems)

```julia
# A solution with the optimal objective counts as solved only with a successful retcode.
let optimal = (; objective = 0.0, u = ones(4))
    classify_solution((; optimal..., retcode = ReturnCode.Success), 0.0).solved ||
        error("a successful optimal solution must count as solved")
    for code in (ReturnCode.MaxIters, ReturnCode.Failure, ReturnCode.Infeasible)
        classify_solution((; optimal..., retcode = code), 0.0).solved &&
            error("a $code solution must not count as solved")
    end
end

res_uncon = run_category_sweep(unconstrained_problems; tol = 1.0e-6, maxiters = 2000, maxtime = 10.0, gap_tol = 1.0e-4)
dolan_more_plot(res_uncon; title = "Dolan-Moré Performance Profile — Unconstrained (10 problems)", max_ratio = 1000.0)
```

![](figures/unconstrained_local_14_1.png)

```julia
Base.Text(scoreboard_markdown(res_uncon; title = "Unconstrained Cross-Problem Scoreboard"))
```

### Unconstrained Cross-Problem Scoreboard

| Solver | Solved | Success Rate | Median Time (ms) | Median Gap | Non-converged / Failed |
|:--|--:|--:|--:|--:|--:|
| NLopt LD_LBFGS | 10/10 | 100.0% | 0.158 | 3.63e-08 | 0 |
| BFGS | 10/10 | 100.0% | 0.187 | 3.02e-06 | 0 |
| NLopt AUGLAG (LD_LBFGS) | 10/10 | 100.0% | 0.369 | 3.85e-18 | 0 |
| KrylovTrustRegion | 10/10 | 100.0% | 0.417 | 1.31e-16 | 0 |
| Newton | 10/10 | 100.0% | 0.481 | 1.64e-23 | 0 |
| MadNLP | 10/10 | 100.0% | 1.219 | 8.65e-15 | 0 |
| NewtonTrustRegion | 10/10 | 100.0% | 1.617 | 1.29e-19 | 0 |
| Ipopt | 10/10 | 100.0% | 2.955 | 8.65e-15 | 0 |
| LBFGS | 9/10 | 90.0% | 0.203 | 1.55e-07 | 1 |
| ConjugateGradient | 9/10 | 90.0% | 0.207 | 3.35e-06 | 1 |
| LBFGSB | 9/10 | 90.0% | 0.346 | 1.03e-09 | 1 |
| PolyOpt | 9/10 | 90.0% | 6.503 | 1.17e-08 | 1 |
| NLopt LD_SLSQP | 8/10 | 80.0% | 0.290 | 3.39e-05 | 2 |
| NelderMead | 4/10 | 40.0% | 0.187 | 1.24e-01 | 6 |
| NLopt LN_BOBYQA | 3/10 | 30.0% | 0.162 | 1.04e-03 | 7 |





### Box-Bounded Suite (4 Problems)

```julia
res_box = run_category_sweep(bounded_problems; tol = 1.0e-6, maxiters = 2000, maxtime = 10.0, gap_tol = 1.0e-4)
dolan_more_plot(res_box; title = "Dolan-Moré Performance Profile — Box-Bounded (4 problems)", max_ratio = 1000.0)
```

![](figures/unconstrained_local_16_1.png)

```julia
Base.Text(scoreboard_markdown(res_box; title = "Box-Bounded Cross-Problem Scoreboard"))
```

### Box-Bounded Cross-Problem Scoreboard

| Solver | Solved | Success Rate | Median Time (ms) | Median Gap | Non-converged / Failed |
|:--|--:|--:|--:|--:|--:|
| LBFGSB | 4/4 | 100.0% | 0.256 | 9.99e-16 | 0 |
| NLopt AUGLAG (LD_LBFGS) | 4/4 | 100.0% | 0.308 | 1.11e-16 | 0 |
| ConjugateGradient | 4/4 | 100.0% | 0.646 | 4.21e-09 | 0 |
| LBFGS | 4/4 | 100.0% | 0.786 | 1.69e-09 | 0 |
| IPNewton | 4/4 | 100.0% | 0.894 | 3.53e-08 | 0 |
| MadNLP | 4/4 | 100.0% | 1.271 | 1.93e-06 | 0 |
| Ipopt | 4/4 | 100.0% | 3.436 | 1.93e-06 | 0 |
| NLopt LD_LBFGS | 3/4 | 75.0% | 0.155 | 7.98e-10 | 1 |
| BFGS | 3/4 | 75.0% | 0.743 | 1.87e-05 | 1 |
| NLopt LD_SLSQP | 3/4 | 75.0% | 1.035 | 3.79e-08 | 1 |
| NLopt LN_BOBYQA | 2/4 | 50.0% | 2.888 | 5.85e-01 | 2 |
| NelderMead | 1/4 | 25.0% | 0.505 | 5.25e+00 | 3 |
| Newton | 0/4 | 0.0% | - | - | 4 |
| NewtonTrustRegion | 0/4 | 0.0% | - | - | 4 |
| KrylovTrustRegion | 0/4 | 0.0% | - | - | 4 |



```julia
Threads.nthreads()
```

```
10
```





## Appendix


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/Optimization","unconstrained_local.jmd")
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
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/Optimization/Project.toml`
  [6e4b80f9] BenchmarkTools v1.8.0
  [f6369f11] ForwardDiff v1.5.1
  [961ee093] ModelingToolkit v11.49.1
⌃ [7f7a1694] Optimization v5.9.2
  [3e6eede4] OptimizationBBO v0.4.18
  [bd407f91] OptimizationCMAEvolutionStrategy v0.3.18
  [cb963754] OptimizationEvolutionary v0.4.19
  [43fad042] OptimizationIpopt v1.5.1
⌃ [22f7324a] OptimizationLBFGSB v1.6.1
  [5d9c809f] OptimizationMadNLP v2.4.1
  [4e6fcdb7] OptimizationNLopt v0.3.23
  [36348300] OptimizationOptimJL v0.4.27
  [42dfb2eb] OptimizationOptimisers v0.3.29
  [500b13db] OptimizationPolyalgorithms v0.3.14
  [91a5bcdd] Plots v1.41.11
  [b3e5b1b7] SciMLBenchmarkTools v1.1.0
  [31c91b34] SciMLBenchmarks v0.2.3
  [510db2f7] SimpleOptimization v2.0.4
  [10745b16] Statistics v1.11.5
⌃ [e88e6eb3] Zygote v0.7.24
  [37e2e46d] LinearAlgebra v1.12.0
  [de0858da] Printf v1.11.0
Info Packages marked with ⌃ have new versions available and may be upgradable.
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/Optimization/Manifest.toml`
  [47edcb42] ADTypes v1.25.1
  [14f7f29c] AMD v0.5.4
  [621f4979] AbstractFFTs v1.5.0
  [6e696c72] AbstractPlutoDingetjes v1.4.1
  [1520ce14] AbstractTrees v0.4.5
  [7d9f7c33] Accessors v0.1.46
  [79e6a3ab] Adapt v4.8.1
  [66dad0bd] AliasTables v1.1.3
  [ec485272] ArnoldiMethod v0.4.0
  [4fba245c] ArrayInterface v7.31.0
  [4c555306] ArrayLayouts v1.16.2
  [aae01518] BandedMatrices v1.15.0
  [6e4b80f9] BenchmarkTools v1.8.0
  [e2ed5e7c] Bijections v0.2.2
  [b2a6c25c] BinaryHeaps v1.1.0
  [caf10ac8] BipartiteGraphs v0.1.16
⌃ [a134a8b2] BlackBoxOptim v0.6.12
  [8e7c35d0] BlockArrays v1.11.0
⌃ [70df07ce] BracketingNonlinearSolve v1.16.0
  [fa961155] CEnum v1.0.0
  [8d3b24bd] CMAEvolutionStrategy v0.2.6
  [082447d4] ChainRules v1.74.15
⌃ [d360d2e6] ChainRulesCore v1.27.0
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
  [31c24e10] Distributions v0.25.136
⌅ [ffbed154] DocStringExtensions v0.9.5
  [5b8099bc] DomainSets v0.8.3
  [7c1d4256] DynamicPolynomials v0.7.1
  [4e289a0a] EnumX v1.0.7
  [f151be2c] EnzymeCore v0.8.31
  [86b6b26d] Evolutionary v0.12.5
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
  [d9f16b24] Functors v0.5.5
  [46192b85] GPUArraysCore v0.2.2
  [28b8d3ca] GR v0.73.30
  [a0844989] Gamma v1.2.2
  [86223c79] Graphs v1.15.0
  [076d061b] HashArrayMappedTries v0.2.0
⌅ [eafb193a] Highlights v0.5.3
  [34004b35] HypergeometricFunctions v0.3.31
⌃ [7869d1d1] IRTools v0.4.26
  [3263718b] ImplicitDiscreteSolve v2.3.1
  [d25df0c9] Inflate v0.1.5
  [842dd82b] InlineStrings v2.0.1
  [18e54dd8] IntegerMathUtils v0.1.4
  [8197267c] IntervalSets v0.7.15
  [3587e190] InverseFunctions v0.1.18
  [41ab1584] InvertedIndices v1.3.1
  [b6b21f68] Ipopt v1.17.3
  [92d709cd] IrrationalConstants v0.2.7
  [82899510] IteratorInterfaceExtensions v1.0.0
  [1019f520] JLFzf v0.1.11
  [692b3bcd] JLLWrappers v1.8.0
⌅ [682c06a0] JSON v0.21.4
  [ae98c720] Jieko v0.2.1
  [ccbc3e58] JumpProcesses v10.3.0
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
⌅ [2621e9c9] MadNLP v0.11.0
  [a3da1e36] MatchMaker v1.3.3
  [bb5d69b7] MaybeInplace v0.1.9
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
  [961ee093] ModelingToolkit v11.49.1
⌃ [7771a370] ModelingToolkitBase v1.86.0
  [6bb917b9] ModelingToolkitTearing v1.20.10
  [2e0e35c7] Moshi v0.3.13
  [46d2c3a1] MuladdMacro v0.2.8
  [102ac46a] MultivariatePolynomials v0.6.7
  [ffc61752] Mustache v1.1.0
  [d8a4904e] MutableArithmetics v1.9.5
  [a4795742] NLPModels v0.21.12
  [d41bc354] NLSolversBase v8.0.1
  [76087f3c] NLopt v1.3.0
  [77ba4419] NaNMath v1.2.0
⌃ [be0214bd] NonlinearSolveBase v2.59.0
⌃ [5959db7a] NonlinearSolveFirstOrder v2.11.3
  [6fe1bfb0] OffsetArrays v1.18.0
  [429524aa] Optim v2.3.2
  [3bd65402] Optimisers v0.4.14
⌃ [7f7a1694] Optimization v5.9.2
  [3e6eede4] OptimizationBBO v0.4.18
⌃ [bca83a33] OptimizationBase v5.11.1
  [bd407f91] OptimizationCMAEvolutionStrategy v0.3.18
  [cb963754] OptimizationEvolutionary v0.4.19
  [43fad042] OptimizationIpopt v1.5.1
⌃ [22f7324a] OptimizationLBFGSB v1.6.1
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
  [a3311ec8] ReactantCore v0.1.28
  [988b38a3] ReadOnlyArrays v0.2.0
  [795d4caa] ReadOnlyDicts v1.0.1
  [c1ae055f] RealDot v0.1.0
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
  [510db2f7] SimpleOptimization v2.0.4
  [699a6c99] SimpleTraits v0.9.6
  [ed01d8cd] Sobol v1.5.0
  [ff4d7338] SolverCore v0.3.11
  [a2af1166] SortingAlgorithms v1.2.3
  [a57abbd0] SparseColumnPivotedQR v2.2.1
  [9f842d2f] SparseConnectivityTracer v1.2.5
  [dc90abb0] SparseInverseSubset v0.1.3
  [0a514795] SparseMatrixColorings v0.4.30
  [276daf66] SpecialFunctions v2.9.2
  [d9f839d0] SpecializedDeepcopy v0.3.1
  [cae243ae] StackViews v0.1.2
  [0c0c59c1] StarAlgebras v0.4.7
  [64909d44] StateSelection v1.11.1
  [90137ffa] StaticArrays v1.9.26
  [1e83bf80] StaticArraysCore v1.4.5
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
  [2913bbd2] StatsBase v0.34.14
  [4c63d2b9] StatsFuns v2.3.1
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
  [09ab397b] StructArrays v0.7.5
  [2efcf032] SymbolicIndexingInterface v0.3.59
  [19f23fe9] SymbolicLimits v1.3.6
⌃ [d1185830] SymbolicUtils v4.58.2
⌃ [0c5d862f] Symbolics v7.55.0
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [62fd8b95] TensorCore v0.1.1
  [8ea1fca8] TermInterface v2.0.1
  [5d786b92] TerminalLoggers v0.1.8
  [a759f4b9] TimerOutputs v1.2.3
  [781d530d] TruncatedStacktraces v1.4.0
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
  [41fe7b60] Unzip v0.2.0
  [d30d5f5c] WeakCacheSets v0.1.1
  [44d3d7a6] Weave v0.10.12
  [ddb6d928] YAML v0.4.18
⌃ [e88e6eb3] Zygote v0.7.24
  [700de1a5] ZygoteRules v0.2.8
  [ae81ac8f] ASL_jll v0.1.5+0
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
  [e33a78d0] Hwloc_jll v2.16.0+0
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
  [9cc047cb] Ipopt_jll v300.1400.2001+0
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
  [9abbd945] Profile v1.11.0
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

