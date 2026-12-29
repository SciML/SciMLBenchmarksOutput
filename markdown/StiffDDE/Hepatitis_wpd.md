---
author: "Chris Rackauckas"
title: "RADAR5 Hepatitis B Work-Precision Diagrams"
---


# RADAR5 Hepatitis B Virus Infection

This is a stiff delay differential equation model of acute hepatitis B virus infection,
taken from the RADAR5 test suite by Guglielmi and Hairer. The system has dimension 10
with 5 constant delays ($\tau_1 = 0.6$, $\tau_2 = 0.6$, $\tau_3 = 2.0$, $\tau_4 = 2.0$,
$\tau_5 = 3.0$ days).

The model describes the dynamics of the immune response to hepatitis B virus infection,
including free virus ($u_1$), infected hepatocytes ($u_2$), damaged hepatocytes ($u_3$),
stimulated macrophages ($u_4$), helper T cells, cytotoxic T cells, B cells, and plasma
cells ($u_5, \dots, u_9$), and antibodies ($u_{10}$). The
delays represent the time lags in the immune response cascade.

The problem is extremely stiff due to parameters spanning over 50 orders of magnitude
(from $O(10^{-22})$ to $O(10^{33})$), making it an excellent test case for stiff DDE
solvers.

## References

Guglielmi, N. and Hairer, E. (2005). Users' Guide for the code RADAR5 - Version 2.1.

```julia
using DelayDiffEq, DiffEqDevTools, Plots, SciMLLogging
using OrdinaryDiffEqRosenbrock, OrdinaryDiffEqSDIRK
gr()
```

```
Plots.GRBackend()
```





## Problem Definition

All solves cap the step size at the shortest delay, so delayed evaluations use
already computed history and avoid fixed-point iteration within a step.

```julia
function f_hepatitis!(du, u, h, p, t)
    α = p
    xi(z) = 1.0 - z / α[7]

    # Delayed values for 5 delays
    y4_τ1 = h(p, t - α[41]; idxs = 4)
    y4_τ2 = h(p, t - α[42]; idxs = 4)
    y4_τ3 = h(p, t - α[43]; idxs = 4)
    y4_τ4 = h(p, t - α[44]; idxs = 4)
    y4_τ5 = h(p, t - α[45]; idxs = 4)

    y5_τ1 = h(p, t - α[41]; idxs = 5)
    y5_τ3 = h(p, t - α[43]; idxs = 5)

    y6_τ2 = h(p, t - α[42]; idxs = 6)
    y6_τ4 = h(p, t - α[44]; idxs = 6)
    y6_τ5 = h(p, t - α[45]; idxs = 6)

    y7_τ3 = h(p, t - α[43]; idxs = 7)

    y8_τ4 = h(p, t - α[44]; idxs = 8)
    y8_τ5 = h(p, t - α[45]; idxs = 8)

    du[1] = α[1] * u[2] + α[2] * α[3] * u[2] * u[7] - α[4] * u[1] * u[10] -
            α[5] * u[1] - α[6] * u[1] * (α[7] - u[2] - u[3])
    du[2] = α[8] * u[1] * (α[7] - u[2] - u[3]) - α[3] * u[2] * u[7] - α[9] * u[2]
    du[3] = α[3] * u[2] * u[7] + α[9] * u[2] - α[10] * u[3]
    du[4] = α[11] * α[12] * u[1] - α[13] * u[4]
    du[5] = α[14] * (xi(u[3]) * α[15] * y4_τ1 * y5_τ1 - u[4] * u[5]) -
            α[16] * u[4] * u[5] * u[7] + α[17] * (α[18] - u[5])
    du[6] = α[19] * (xi(u[3]) * α[20] * y4_τ2 * y6_τ2 - u[4] * u[6]) -
            α[21] * u[4] * u[6] * u[8] + α[22] * (α[23] - u[6])
    du[7] = α[24] * (xi(u[3]) * α[25] * y4_τ3 * y5_τ3 * y7_τ3 -
            u[4] * u[5] * u[7]) - α[26] * u[2] * u[7] + α[27] * (α[28] - u[7])
    du[8] = α[29] * (xi(u[3]) * α[30] * y4_τ4 * y6_τ4 * y8_τ4 -
            u[4] * u[6] * u[8]) + α[31] * (α[32] - u[8])
    du[9] = α[33] * xi(u[3]) * α[34] * y4_τ5 * y6_τ5 * y8_τ5 +
            α[35] * (α[36] - u[9])
    du[10] = α[37] * u[9] - α[38] * u[10] * u[1] - α[39] * u[10]

    nothing
end

α = zeros(45)
# Kinetic parameters
α[1] = 83.0;      α[2] = 5.0;     α[3] = 6.6e14;  α[4] = 3.0e11;  α[5] = 0.4
α[6] = 2.5e7;     α[7] = 0.5e-12; α[8] = 2.3e9;   α[9] = 0.052;   α[10] = 0.15
α[11] = 9.4e9;    α[12] = 1.0e-15; α[13] = 1.2;    α[14] = 2.7e16; α[15] = 2.0
α[16] = 5.3e27;   α[17] = 1.0;    α[18] = 1.0e-18; α[19] = 2.7e16; α[20] = 2.0
α[21] = 8.0e28;   α[22] = 1.0;    α[23] = 1.0e-19; α[24] = 5.3e33; α[25] = 16.0
α[26] = 1.6e14;   α[27] = 0.4;    α[28] = 1.0e-18; α[29] = 8.0e32; α[30] = 16.0
α[31] = 0.1;      α[32] = 1.0e-18; α[33] = 1.7e30; α[34] = 3.0;    α[35] = 0.4
α[36] = 4.3e-22;  α[37] = 0.85e7; α[38] = 8.6e11;  α[39] = 0.043
# Delays
α[41] = 0.6; α[42] = 0.6; α[43] = 2.0; α[44] = 2.0; α[45] = 3.0

function h_hepatitis(p, t; idxs::Union{Nothing, Int} = nothing)
    α = p
    u0 = [2.9e-16, 0.0, 0.0, 0.0, α[18], α[23], α[28], α[32], α[36],
        α[37] * α[36] / α[39]]
    if idxs === nothing
        u0
    else
        u0[idxs]
    end
end

lags = unique(α[41:45])
prob = DDEProblem(f_hepatitis!, h_hepatitis, (0.0, 130.0), α;
    constant_lags = lags, dt = 1e-6, dtmax = minimum(lags))
```

```
DDEProblem with uType Vector{Float64} and tType Float64. In-place: true
Non-trivial mass matrix: false
timespan: (0.0, 130.0)
u0: 10-element Vector{Float64}:
 2.9e-16
 0.0
 0.0
 0.0
 1.0e-18
 1.0e-19
 1.0e-18
 1.0e-18
 4.3e-22
 8.500000000000002e-14
```





## Reference Solution

```julia
sol = solve(prob, MethodOfSteps(Rodas5P());
    reltol = 1e-13, abstol = 1e-24)
@assert SciMLBase.successful_retcode(sol) "Reference solve failed: $(sol.retcode)"
@assert sol.t[end] == prob.tspan[end] "Reference solve stopped at t = $(sol.t[end])"
@assert all(isfinite, sol.t) && all(u -> all(isfinite, u), sol.u) "Reference solution contains nonfinite values"
plot(sol; title = "Hepatitis B Solution")
```

![](figures/Hepatitis_wpd_3_1.png)



We also plot the first three components (virus dynamics) separately:

```julia
plot(sol; idxs = [1, 2, 3], title = "Hepatitis B: Virus Dynamics")
```

![](figures/Hepatitis_wpd_4_1.png)



The benchmark suite is generated automatically via `DiffEqDevTools.autobenchmark`
with `StiffDDE`, wrapping loaded `OrdinaryDiffEq` Rosenbrock and SDIRK/ESDIRK
solvers with `MethodOfSteps`.

Several populations start below $10^{-17}$. Scaling the absolute tolerance by
$10^{-17}$ times the relative tolerance keeps the absolute error allowance small
on that population scale. A floor of $10^{-23}$ sets a minimum absolute tolerance
for near-zero components.

```julia
reltols = 1.0 ./ 10.0 .^ (1:8)
abstols = max.(1e-23, 1e-17 .* reltols)

profile = StiffDDE(
    coverage = :comprehensive,
    outputs = (:endpoint, :dense),
    include_explicit = false,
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
    problem_name = "Hepatitis",
    verbose = SciMLLogging.None(),
)
```

```
BenchmarkReport("Hepatitis", lanes=[:endpoint, :dense_output], failures=22,
 skipped=3, fingerprint=05861f8b1849...)
  :endpoint -> 13 series (default :final)
  :dense_output -> 13 series (default :L2)
```





## Endpoint Work-Precision

```julia
for view in plot_views(report; lanes = (:endpoint,))
    display(plot(view))
end
```

![](figures/Hepatitis_wpd_6_1.png)
![](figures/Hepatitis_wpd_6_2.png)
![](figures/Hepatitis_wpd_6_3.png)
![](figures/Hepatitis_wpd_6_4.png)



## Dense Interpolation Work-Precision

Continuous $L^2$ error tests each solver interpolant over the integration
interval.

```julia
for view in plot_views(report; lanes = (:dense_output,))
    display(plot(view))
end
```

![](figures/Hepatitis_wpd_7_1.png)
![](figures/Hepatitis_wpd_7_2.png)
![](figures/Hepatitis_wpd_7_3.png)
![](figures/Hepatitis_wpd_7_4.png)



## Summary

```julia
Base.Text(report_summary_markdown(report; error_floor = 1e-11))
```

# Benchmark Report: Hepatitis

## Lane: `:endpoint` (`:final`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| Rodas5P | 8/8 | 1.06e-11 | 0.00155 | order_5, adaptive, rosenbrock, ordinarydiffeq, stiff, recommended, reference, dde |
| Rosenbrock23 | 3/8 | 5.32e-11 | 0.000713 | order_2, adaptive, rosenbrock, ordinarydiffeq, stiff, reference, dde |
| TRBDF2 | 4/8 | 1.05e-11 | 0.000876 | order_2, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, reference, dde |
| KenCarp4 | 1/8 | 3.98e-11 | 0.00146 | order_4, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| Rodas4P | 6/8 | 1.33e-11 | 0.00121 | order_4, adaptive, rosenbrock, ordinarydiffeq, stiff, dde |
| KenCarp3 | 4/8 | 2.86e-11 | 0.000947 | order_3, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| KenCarp47 | 1/8 | 3.09e-11 | 0.00189 | order_4, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| Kvaerno4 | 2/8 | 1.25e-11 | 0.00136 | order_4, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| Kvaerno5 | 3/8 | 1.55e-11 | 0.00223 | order_5, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| Rodas4 | 5/8 | 4.88e-11 | 0.00123 | order_4, adaptive, rosenbrock, ordinarydiffeq, stiff, dde |
| Rodas5 | 7/8 | 1.07e-11 | 0.00162 | order_5, adaptive, rosenbrock, ordinarydiffeq, stiff, dde |
| Rosenbrock32 | 0/8 | — | — | order_3, adaptive, rosenbrock, ordinarydiffeq, stiff, dde |
| SDIRK2 | 2/8 | 1.17e-11 | 0.00911 | order_2, adaptive, sdirk, ordinarydiffeq, stiff, dde |

## Lane: `:dense_output` (`:L2`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| Rodas5P | 2/8 | 2.75e-11 | 0.0017 | order_5, adaptive, rosenbrock, ordinarydiffeq, stiff, recommended, reference, dde |
| Rosenbrock23 | 5/8 | 1.69e-11 | 0.000731 | order_2, adaptive, rosenbrock, ordinarydiffeq, stiff, reference, dde |
| TRBDF2 | 6/8 | 1.1e-11 | 0.000956 | order_2, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, reference, dde |
| KenCarp4 | 1/8 | 4.52e-11 | 0.00155 | order_4, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| Rodas4P | 4/8 | 1.34e-11 | 0.00135 | order_4, adaptive, rosenbrock, ordinarydiffeq, stiff, dde |
| KenCarp3 | 4/8 | 3.48e-11 | 0.000981 | order_3, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| KenCarp47 | 1/8 | 3.36e-11 | 0.00194 | order_4, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| Kvaerno4 | 3/8 | 1.14e-11 | 0.00137 | order_4, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| Kvaerno5 | 3/8 | 1.71e-11 | 0.00226 | order_5, adaptive, sdirk, esdirk, ordinarydiffeq, stiff, dde |
| Rodas4 | 3/8 | 1.82e-11 | 0.00119 | order_4, adaptive, rosenbrock, ordinarydiffeq, stiff, dde |
| Rodas5 | 1/8 | 1.02e-11 | 0.00157 | order_5, adaptive, rosenbrock, ordinarydiffeq, stiff, dde |
| Rosenbrock32 | 0/8 | — | — | order_3, adaptive, rosenbrock, ordinarydiffeq, stiff, dde |
| SDIRK2 | 3/8 | 2.63e-11 | 0.00931 | order_2, adaptive, sdirk, ordinarydiffeq, stiff, dde |

## Measurements Below the Error Floor

| Lane | Algorithm | abstol | reltol | Error | Time (s) | Reason |
|:--|:--|--:|--:|--:|--:|:--|
| endpoint | Rosenbrock23 | 1e-19 | 0.01 | 9.42e-12 | 0.00102 | Below error floor (1.0e-11) |
| endpoint | Rosenbrock23 | 1e-22 | 1e-05 | 7.97e-12 | 0.00488 | Below error floor (1.0e-11) |
| endpoint | Rosenbrock23 | 1e-23 | 1e-06 | 1.35e-12 | 0.011 | Below error floor (1.0e-11) |
| endpoint | Rosenbrock23 | 1e-23 | 1e-07 | 3.94e-13 | 0.0225 | Below error floor (1.0e-11) |
| endpoint | Rosenbrock23 | 1e-23 | 1e-08 | 1.64e-13 | 0.0431 | Below error floor (1.0e-11) |
| endpoint | TRBDF2 | 1e-22 | 1e-05 | 8.16e-12 | 0.00146 | Below error floor (1.0e-11) |
| endpoint | TRBDF2 | 1e-23 | 1e-06 | 4.2e-12 | 0.00253 | Below error floor (1.0e-11) |
| endpoint | TRBDF2 | 1e-23 | 1e-07 | 1.48e-12 | 0.00397 | Below error floor (1.0e-11) |
| endpoint | TRBDF2 | 1e-23 | 1e-08 | 6.69e-13 | 0.00708 | Below error floor (1.0e-11) |
| endpoint | KenCarp4 | 1e-19 | 0.01 | 2.81e-12 | 0.00149 | Below error floor (1.0e-11) |
| endpoint | KenCarp4 | 1e-20 | 0.001 | 4.33e-12 | 0.00164 | Below error floor (1.0e-11) |
| endpoint | KenCarp4 | 1e-21 | 0.0001 | 1.09e-12 | 0.00172 | Below error floor (1.0e-11) |
| endpoint | KenCarp4 | 1e-22 | 1e-05 | 1.34e-12 | 0.00168 | Below error floor (1.0e-11) |
| endpoint | KenCarp4 | 1e-23 | 1e-06 | 1.68e-12 | 0.00229 | Below error floor (1.0e-11) |
| endpoint | KenCarp4 | 1e-23 | 1e-07 | 1.93e-12 | 0.00317 | Below error floor (1.0e-11) |
| endpoint | KenCarp4 | 1e-23 | 1e-08 | 5.77e-13 | 0.00395 | Below error floor (1.0e-11) |
| endpoint | Rodas4P | 1e-23 | 1e-07 | 7.54e-12 | 0.0309 | Below error floor (1.0e-11) |
| endpoint | Rodas4P | 1e-23 | 1e-08 | 4.79e-12 | 0.0598 | Below error floor (1.0e-11) |
| endpoint | KenCarp3 | 1e-22 | 1e-05 | 5.01e-12 | 0.00157 | Below error floor (1.0e-11) |
| endpoint | KenCarp3 | 1e-23 | 1e-06 | 3.03e-12 | 0.00239 | Below error floor (1.0e-11) |
| endpoint | KenCarp3 | 1e-23 | 1e-07 | 9.39e-13 | 0.00368 | Below error floor (1.0e-11) |
| endpoint | KenCarp3 | 1e-23 | 1e-08 | 2.96e-13 | 0.00588 | Below error floor (1.0e-11) |
| endpoint | KenCarp47 | 1e-19 | 0.01 | 8.42e-12 | 0.002 | Below error floor (1.0e-11) |
| endpoint | KenCarp47 | 1e-20 | 0.001 | 7.39e-13 | 0.00216 | Below error floor (1.0e-11) |
| endpoint | KenCarp47 | 1e-21 | 0.0001 | 8.17e-13 | 0.00219 | Below error floor (1.0e-11) |
| endpoint | KenCarp47 | 1e-22 | 1e-05 | 2.16e-12 | 0.00227 | Below error floor (1.0e-11) |
| endpoint | KenCarp47 | 1e-23 | 1e-06 | 1.88e-12 | 0.00239 | Below error floor (1.0e-11) |
| endpoint | KenCarp47 | 1e-23 | 1e-07 | 4.24e-12 | 0.00263 | Below error floor (1.0e-11) |
| endpoint | KenCarp47 | 1e-23 | 1e-08 | 3.78e-12 | 0.0032 | Below error floor (1.0e-11) |
| endpoint | Kvaerno4 | 1e-18 | 0.1 | 9.78e-12 | 0.00127 | Below error floor (1.0e-11) |
| endpoint | Kvaerno4 | 1e-21 | 0.0001 | 4.23e-12 | 0.00171 | Below error floor (1.0e-11) |
| endpoint | Kvaerno4 | 1e-22 | 1e-05 | 3.32e-13 | 0.00224 | Below error floor (1.0e-11) |
| endpoint | Kvaerno4 | 1e-23 | 1e-06 | 1.05e-12 | 0.00339 | Below error floor (1.0e-11) |
| endpoint | Kvaerno4 | 1e-23 | 1e-07 | 4.35e-13 | 0.00468 | Below error floor (1.0e-11) |
| endpoint | Kvaerno4 | 1e-23 | 1e-08 | 1.4e-13 | 0.00725 | Below error floor (1.0e-11) |
| endpoint | Kvaerno5 | 1e-21 | 0.0001 | 3.51e-12 | 0.00343 | Below error floor (1.0e-11) |
| endpoint | Kvaerno5 | 1e-22 | 1e-05 | 3.09e-12 | 0.00331 | Below error floor (1.0e-11) |
| endpoint | Kvaerno5 | 1e-23 | 1e-06 | 2.11e-12 | 0.00413 | Below error floor (1.0e-11) |
| endpoint | Kvaerno5 | 1e-23 | 1e-07 | 9.54e-13 | 0.00524 | Below error floor (1.0e-11) |
| endpoint | Kvaerno5 | 1e-23 | 1e-08 | 2.7e-13 | 0.00674 | Below error floor (1.0e-11) |
| endpoint | Rodas4 | 1e-23 | 1e-06 | 7.5e-12 | 0.0176 | Below error floor (1.0e-11) |
| endpoint | Rodas4 | 1e-23 | 1e-07 | 4.47e-12 | 0.0367 | Below error floor (1.0e-11) |
| endpoint | Rodas4 | 1e-23 | 1e-08 | 2.4e-12 | 0.0708 | Below error floor (1.0e-11) |
| endpoint | Rodas5 | 1e-18 | 0.1 | 5.86e-12 | 0.00154 | Below error floor (1.0e-11) |
| endpoint | SDIRK2 | 1e-23 | 1e-06 | 5.06e-12 | 0.0242 | Below error floor (1.0e-11) |
| endpoint | SDIRK2 | 1e-23 | 1e-07 | 7.57e-12 | 0.0527 | Below error floor (1.0e-11) |
| endpoint | SDIRK2 | 1e-23 | 1e-08 | 3.08e-12 | 0.0895 | Below error floor (1.0e-11) |
| dense_output | Rodas5P | 1e-20 | 0.001 | 7.55e-12 | 0.00187 | Below error floor (1.0e-11) |
| dense_output | Rodas5P | 1e-21 | 0.0001 | 2.94e-12 | 0.00198 | Below error floor (1.0e-11) |
| dense_output | Rodas5P | 1e-22 | 1e-05 | 6.48e-13 | 0.00269 | Below error floor (1.0e-11) |
| dense_output | Rodas5P | 1e-23 | 1e-06 | 8.52e-14 | 0.00395 | Below error floor (1.0e-11) |
| dense_output | Rodas5P | 1e-23 | 1e-07 | 1.54e-14 | 0.00547 | Below error floor (1.0e-11) |
| dense_output | Rodas5P | 1e-23 | 1e-08 | 4.19e-15 | 0.0079 | Below error floor (1.0e-11) |
| dense_output | Rosenbrock23 | 1e-23 | 1e-06 | 3.92e-12 | 0.0112 | Below error floor (1.0e-11) |
| dense_output | Rosenbrock23 | 1e-23 | 1e-07 | 9.93e-13 | 0.0233 | Below error floor (1.0e-11) |
| dense_output | Rosenbrock23 | 1e-23 | 1e-08 | 3.42e-13 | 0.045 | Below error floor (1.0e-11) |
| dense_output | TRBDF2 | 1e-23 | 1e-07 | 3.9e-12 | 0.00438 | Below error floor (1.0e-11) |
| dense_output | TRBDF2 | 1e-23 | 1e-08 | 1.99e-12 | 0.00775 | Below error floor (1.0e-11) |
| dense_output | KenCarp4 | 1e-19 | 0.01 | 3.71e-12 | 0.00156 | Below error floor (1.0e-11) |
| dense_output | KenCarp4 | 1e-20 | 0.001 | 5.37e-12 | 0.00172 | Below error floor (1.0e-11) |
| dense_output | KenCarp4 | 1e-21 | 0.0001 | 1.82e-12 | 0.00179 | Below error floor (1.0e-11) |
| dense_output | KenCarp4 | 1e-22 | 1e-05 | 1.43e-12 | 0.00179 | Below error floor (1.0e-11) |
| dense_output | KenCarp4 | 1e-23 | 1e-06 | 1.85e-12 | 0.00238 | Below error floor (1.0e-11) |
| dense_output | KenCarp4 | 1e-23 | 1e-07 | 2.27e-12 | 0.00335 | Below error floor (1.0e-11) |
| dense_output | KenCarp4 | 1e-23 | 1e-08 | 6.35e-13 | 0.00414 | Below error floor (1.0e-11) |
| dense_output | Rodas4P | 1e-22 | 1e-05 | 3.93e-12 | 0.00261 | Below error floor (1.0e-11) |
| dense_output | Rodas4P | 1e-23 | 1e-06 | 3.89e-13 | 0.00435 | Below error floor (1.0e-11) |
| dense_output | Rodas4P | 1e-23 | 1e-07 | 7.54e-14 | 0.00678 | Below error floor (1.0e-11) |
| dense_output | Rodas4P | 1e-23 | 1e-08 | 1.81e-14 | 0.011 | Below error floor (1.0e-11) |
| dense_output | KenCarp3 | 1e-22 | 1e-05 | 7.6e-12 | 0.00168 | Below error floor (1.0e-11) |
| dense_output | KenCarp3 | 1e-23 | 1e-06 | 3.17e-12 | 0.00251 | Below error floor (1.0e-11) |
| dense_output | KenCarp3 | 1e-23 | 1e-07 | 1.06e-12 | 0.00369 | Below error floor (1.0e-11) |
| dense_output | KenCarp3 | 1e-23 | 1e-08 | 3.33e-13 | 0.0057 | Below error floor (1.0e-11) |
| dense_output | KenCarp47 | 1e-19 | 0.01 | 9.99e-12 | 0.00204 | Below error floor (1.0e-11) |
| dense_output | KenCarp47 | 1e-20 | 0.001 | 1.19e-12 | 0.00219 | Below error floor (1.0e-11) |
| dense_output | KenCarp47 | 1e-21 | 0.0001 | 1.29e-12 | 0.00221 | Below error floor (1.0e-11) |
| dense_output | KenCarp47 | 1e-22 | 1e-05 | 2.71e-12 | 0.0023 | Below error floor (1.0e-11) |
| dense_output | KenCarp47 | 1e-23 | 1e-06 | 2.02e-12 | 0.00241 | Below error floor (1.0e-11) |
| dense_output | KenCarp47 | 1e-23 | 1e-07 | 4.7e-12 | 0.00267 | Below error floor (1.0e-11) |
| dense_output | KenCarp47 | 1e-23 | 1e-08 | 4.23e-12 | 0.00326 | Below error floor (1.0e-11) |
| dense_output | Kvaerno4 | 1e-21 | 0.0001 | 4.56e-12 | 0.00178 | Below error floor (1.0e-11) |
| dense_output | Kvaerno4 | 1e-22 | 1e-05 | 1.11e-12 | 0.0023 | Below error floor (1.0e-11) |
| dense_output | Kvaerno4 | 1e-23 | 1e-06 | 1.09e-12 | 0.00344 | Below error floor (1.0e-11) |
| dense_output | Kvaerno4 | 1e-23 | 1e-07 | 4.75e-13 | 0.00478 | Below error floor (1.0e-11) |
| dense_output | Kvaerno4 | 1e-23 | 1e-08 | 1.53e-13 | 0.00703 | Below error floor (1.0e-11) |
| dense_output | Kvaerno5 | 1e-21 | 0.0001 | 4.08e-12 | 0.00349 | Below error floor (1.0e-11) |
| dense_output | Kvaerno5 | 1e-22 | 1e-05 | 3.55e-12 | 0.00346 | Below error floor (1.0e-11) |
| dense_output | Kvaerno5 | 1e-23 | 1e-06 | 2.46e-12 | 0.00431 | Below error floor (1.0e-11) |
| dense_output | Kvaerno5 | 1e-23 | 1e-07 | 1.1e-12 | 0.00535 | Below error floor (1.0e-11) |
| dense_output | Kvaerno5 | 1e-23 | 1e-08 | 3.12e-13 | 0.00688 | Below error floor (1.0e-11) |
| dense_output | Rodas4 | 1e-21 | 0.0001 | 1.85e-12 | 0.00193 | Below error floor (1.0e-11) |
| dense_output | Rodas4 | 1e-22 | 1e-05 | 1.47e-12 | 0.00278 | Below error floor (1.0e-11) |
| dense_output | Rodas4 | 1e-23 | 1e-06 | 8.42e-14 | 0.00566 | Below error floor (1.0e-11) |
| dense_output | Rodas4 | 1e-23 | 1e-07 | 2.96e-14 | 0.0104 | Below error floor (1.0e-11) |
| dense_output | Rodas4 | 1e-23 | 1e-08 | 1.23e-14 | 0.0191 | Below error floor (1.0e-11) |
| dense_output | Rodas5 | 1e-19 | 0.01 | 8.66e-12 | 0.00155 | Below error floor (1.0e-11) |
| dense_output | Rodas5 | 1e-20 | 0.001 | 1.28e-12 | 0.00174 | Below error floor (1.0e-11) |
| dense_output | Rodas5 | 1e-21 | 0.0001 | 4.76e-13 | 0.00193 | Below error floor (1.0e-11) |
| dense_output | Rodas5 | 1e-22 | 1e-05 | 1.23e-13 | 0.00213 | Below error floor (1.0e-11) |
| dense_output | Rodas5 | 1e-23 | 1e-06 | 1.46e-14 | 0.00272 | Below error floor (1.0e-11) |
| dense_output | Rodas5 | 1e-23 | 1e-07 | 8.43e-16 | 0.005 | Below error floor (1.0e-11) |
| dense_output | Rodas5 | 1e-23 | 1e-08 | 3.41e-16 | 0.00817 | Below error floor (1.0e-11) |
| dense_output | SDIRK2 | 1e-23 | 1e-06 | 7.95e-12 | 0.0247 | Below error floor (1.0e-11) |
| dense_output | SDIRK2 | 1e-23 | 1e-08 | 8.41e-12 | 0.0924 | Below error floor (1.0e-11) |

## Failures and Timeouts

| Lane | Algorithm | abstol | reltol | Status | Detail |
|:--|:--|--:|--:|:--|:--|
| endpoint | Rosenbrock32 | 1e-18 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Rosenbrock32 | 1e-19 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Rosenbrock32 | 1e-20 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Rosenbrock32 | 1e-21 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Rosenbrock32 | 1e-22 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Rosenbrock32 | 1e-23 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Rosenbrock32 | 1e-23 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Rosenbrock32 | 1e-23 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 1e-18 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 1e-19 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 1e-20 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| dense_output | Rosenbrock32 | 1e-18 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Rosenbrock32 | 1e-19 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Rosenbrock32 | 1e-20 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Rosenbrock32 | 1e-21 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Rosenbrock32 | 1e-22 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Rosenbrock32 | 1e-23 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Rosenbrock32 | 1e-23 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Rosenbrock32 | 1e-23 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 1e-18 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 1e-19 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 1e-20 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |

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
SciMLBenchmarks.weave_file("benchmarks/StiffDDE","Hepatitis_wpd.jmd")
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

