---
author: "Chris Rackauckas"
title: "Ring Modulator Work-Precision Diagrams"
---
```julia
using OrdinaryDiffEq, DiffEqDevTools, Sundials, Plots, ODEInterfaceDiffEq, LSODA
using OrdinaryDiffEqBDF, OrdinaryDiffEqExponentialRK, OrdinaryDiffEqExtrapolation, OrdinaryDiffEqFIRK, OrdinaryDiffEqRosenbrock, OrdinaryDiffEqSDIRK, OrdinaryDiffEqStabilizedRK
using SciMLLogging
using LinearAlgebra, StaticArrays, RecursiveFactorization, Polyester, OrdinaryDiffEqCore
gr()

# Ring Modulator problem from the IVP Test Set
# Stiff system of 15 nonlinear ODEs from electrical circuit analysis
# Exact translation from Fortran feval subroutine at:
# http://archimede.dm.uniba.it/~testset/src/problems/ringmod.f

# Circuit parameters
const c_rm = 1.6e-8
const cs_rm = 2e-12
const cp_rm = 1e-8
const r_rm = 25e3
const rp_rm = 50.0
const lh_rm = 4.45
const ls1_rm = 2e-3
const ls2_rm = 5e-4
const ls3_rm = 5e-4
const rg1_rm = 36.3
const rg2_rm = 17.3
const rg3_rm = 17.3
const ri_rm = 50.0
const rc_rm = 600.0
const gamma_rm = 40.67286402e-9
const delta_rm = 17.7493332

function ringmod!(f, y, p, t)
    pi_val = 3.141592653589793238462643383

    uin1 = 0.5 * sin(2e3 * pi_val * t)
    uin2 = 2.0 * sin(2e4 * pi_val * t)
    ud1  = +y[3] - y[5] - y[7] - uin2
    ud2  = -y[4] + y[6] - y[7] - uin2
    ud3  = +y[4] + y[5] + y[7] + uin2
    ud4  = -y[3] - y[6] + y[7] + uin2

    qud1 = gamma_rm * (exp(delta_rm * ud1) - 1.0)
    qud2 = gamma_rm * (exp(delta_rm * ud2) - 1.0)
    qud3 = gamma_rm * (exp(delta_rm * ud3) - 1.0)
    qud4 = gamma_rm * (exp(delta_rm * ud4) - 1.0)

    f[1]  = (y[8] - 0.5*y[10] + 0.5*y[11] + y[14] - y[1]/r_rm) / c_rm
    f[2]  = (y[9] - 0.5*y[12] + 0.5*y[13] + y[15] - y[2]/r_rm) / c_rm
    f[3]  = (y[10] - qud1 + qud4) / cs_rm
    f[4]  = (-y[11] + qud2 - qud3) / cs_rm
    f[5]  = (y[12] + qud1 - qud3) / cs_rm
    f[6]  = (-y[13] - qud2 + qud4) / cs_rm
    f[7]  = (-y[7]/rp_rm + qud1 + qud2 - qud3 - qud4) / cp_rm
    f[8]  = -y[1] / lh_rm
    f[9]  = -y[2] / lh_rm
    f[10] = (0.5*y[1] - y[3] - rg2_rm*y[10]) / ls2_rm
    f[11] = (-0.5*y[1] + y[4] - rg3_rm*y[11]) / ls3_rm
    f[12] = (0.5*y[2] - y[5] - rg2_rm*y[12]) / ls2_rm
    f[13] = (-0.5*y[2] + y[6] - rg3_rm*y[13]) / ls3_rm
    f[14] = (-y[1] + uin1 - (ri_rm + rg1_rm)*y[14]) / ls1_rm
    f[15] = (-y[2] - (rc_rm + rg1_rm)*y[15]) / ls1_rm
end

u0 = zeros(15)
tspan = (0.0, 1e-3)

prob = ODEProblem{true, SciMLBase.FullSpecialize}(ringmod!, u0, tspan)

# Generate reference solution using tight tolerances
sol = solve(prob, Rodas5P(); abstol = 1e-14, reltol = 1e-14, maxiters = Int(1e7))
@assert SciMLBase.successful_retcode(sol) "Ring Modulator reference solve failed: $(sol.retcode)"
@assert last(sol.t) == last(prob.tspan) "Ring Modulator reference solve did not reach the endpoint"
@assert all(u -> all(isfinite, u), sol.u) "Ring Modulator reference solution contains nonfinite values"
test_sol = TestSolution(sol)

abstols = 1.0 ./ 10.0 .^ (4:8)
reltols = 1.0 ./ 10.0 .^ (1:5);
```




The Ring Modulator describes an electrical circuit with diodes. The system has 15 variables:
y[1]-y[2] are capacitor voltages, y[3]-y[7] involve diode voltages, y[8]-y[9] are inductor
currents, and y[10]-y[15] are transformer currents. The forcing includes two sinusoidal
inputs at 1kHz and 10kHz.

Reference plots from the IVP Test Set show oscillatory behavior in all components over [0, 1e-3]:

```julia
plot(sol, layout=(3,5), size=(1200,600), title=permutedims(["y$i" for i in 1:15]),
    legend=false, fmt=:png)
```

![](figures/RingModulator_2_1.png)

```julia
# Detailed view of first 4 components matching reference plots
p1 = plot(sol, idxs=[1], title="y(1)", legend=false)
p2 = plot(sol, idxs=[2], title="y(2)", legend=false)
p3 = plot(sol, idxs=[3], title="y(3)", legend=false)
p4 = plot(sol, idxs=[4], title="y(4)", legend=false)
plot(p1, p2, p3, p4, layout=(2,2), size=(800,600))
```

![](figures/RingModulator_3_1.png)

```julia
# Components y(5)-y(8) matching reference plots
p5 = plot(sol, idxs=[5], title="y(5)", legend=false)
p6 = plot(sol, idxs=[6], title="y(6)", legend=false)
p7 = plot(sol, idxs=[7], title="y(7)", legend=false)
p8 = plot(sol, idxs=[8], title="y(8)", legend=false)
plot(p5, p6, p7, p8, layout=(2,2), size=(800,600))
```

![](figures/RingModulator_4_1.png)



Note: `ROCK2` is excluded because it is unstable on this problem.

The benchmark suite is generated automatically via `DiffEqDevTools.autobenchmark`
with `StiffODE`, discovering loaded solvers from `SciMLBase.alg_spec` metadata.

```julia
profile = StiffODE(
    coverage = :comprehensive,
    outputs = (:endpoint, :dense),
    external = :available,
    include_static = false,
    reference_ids = (:rodas5p, :fbdf, :nordsieckbdf),
    abstols = abstols,
    reltols = reltols,
    maxiters = Int(1e6),
    numruns = 10,
    timeout = 60.0,
    exclude = [:rock2],
)
report = autobenchmark(
    prob, profile;
    reference = test_sol,
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "RingModulator",
    verbose = SciMLLogging.None(),
)
```

```
[WARNING][rank 0][/workspace/srcdir/sundials/src/cvodes/cvodes.c:3546][CVod
e] Internal t = 8.29760436121621e-06 and h = 6.45561191722281e-23 are such 
that t + h = t on the next step. The solver will continue anyway.
[WARNING][rank 0][/workspace/srcdir/sundials/src/cvodes/cvodes.c:3546][CVod
e] Internal t = 8.29760436121621e-06 and h = 6.45561191722281e-23 are such 
that t + h = t on the next step. The solver will continue anyway.
[WARNING][rank 0][/workspace/srcdir/sundials/src/cvodes/cvodes.c:3546][CVod
e] Internal t = 8.29760436121621e-06 and h = 6.45561191722281e-22 are such 
that t + h = t on the next step. The solver will continue anyway.
[WARNING][rank 0][/workspace/srcdir/sundials/src/cvodes/cvodes.c:3546][CVod
e] Internal t = 5.84572589239219e-05 and h = 9.61459484411761e-22 are such 
that t + h = t on the next step. The solver will continue anyway.
[WARNING][rank 0][/workspace/srcdir/sundials/src/cvodes/cvodes.c:3546][CVod
e] Internal t = 5.84572589239219e-05 and h = 9.61459484411761e-22 are such 
that t + h = t on the next step. The solver will continue anyway.
[WARNING][rank 0][/workspace/srcdir/sundials/src/cvodes/cvodes.c:3546][CVod
e] Internal t = 5.84572589239219e-05 and h = 1.98989892580442e-21 are such 
that t + h = t on the next step. The solver will continue anyway.
[WARNING][rank 0][/workspace/srcdir/sundials/src/cvodes/cvodes.c:3546][CVod
e] Internal t = 5.84572589239219e-05 and h = 4.18500878880391e-22 are such 
that t + h = t on the next step. The solver will continue anyway.
[WARNING][rank 0][/workspace/srcdir/sundials/src/cvodes/cvodes.c:3546][CVod
e] Internal t = 5.84572589239219e-05 and h = 4.18500878880391e-22 are such 
that t + h = t on the next step. The solver will continue anyway.
[WARNING][rank 0][/workspace/srcdir/sundials/src/cvodes/cvodes.c:3546][CVod
e] Internal t = 5.84572589239219e-05 and h = 4.18500878880391e-22 are such 
that t + h = t on the next step. The solver will continue anyway.
[WARNING][rank 0][/workspace/srcdir/sundials/src/cvodes/cvodes.c:3546][CVod
e] Internal t = 5.84572589239219e-05 and h = 4.18500878880391e-22 are such 
that t + h = t on the next step. The solver will continue anyway.
[WARNING][rank 0][/workspace/srcdir/sundials/src/cvodes/cvodes.c:3546][CVod
e] Internal t = 5.84572589239219e-05 and h = 6.27798294216125e-22 are such 
that t + h = t on the next step. The solver will continue anyway.
[WARNING][rank 0][/workspace/srcdir/sundials/src/cvodes/cvodes.c:3546][CVod
e] Internal t = 5.84572589239219e-05 and h = 1.25448967609108e-21 are such 
that t + h = t on the next step. The solver will continue anyway.
[WARNING][rank 0][/workspace/srcdir/sundials/src/cvodes/cvodes.c:3546][CVod
e] Internal t = 8.29760436121621e-06 and h = 6.45561191722281e-23 are such 
that t + h = t on the next step. The solver will continue anyway.
[WARNING][rank 0][/workspace/srcdir/sundials/src/cvodes/cvodes.c:3546][CVod
e] Internal t = 8.29760436121621e-06 and h = 6.45561191722281e-23 are such 
that t + h = t on the next step. The solver will continue anyway.
[WARNING][rank 0][/workspace/srcdir/sundials/src/cvodes/cvodes.c:3546][CVod
e] Internal t = 8.29760436121621e-06 and h = 6.45561191722281e-22 are such 
that t + h = t on the next step. The solver will continue anyway.
[WARNING][rank 0][/workspace/srcdir/sundials/src/cvodes/cvodes.c:3546][CVod
e] Internal t = 5.84572589239219e-05 and h = 9.61459484411761e-22 are such 
that t + h = t on the next step. The solver will continue anyway.
[WARNING][rank 0][/workspace/srcdir/sundials/src/cvodes/cvodes.c:3546][CVod
e] Internal t = 5.84572589239219e-05 and h = 9.61459484411761e-22 are such 
that t + h = t on the next step. The solver will continue anyway.
[WARNING][rank 0][/workspace/srcdir/sundials/src/cvodes/cvodes.c:3546][CVod
e] Internal t = 5.84572589239219e-05 and h = 1.98989892580442e-21 are such 
that t + h = t on the next step. The solver will continue anyway.
[WARNING][rank 0][/workspace/srcdir/sundials/src/cvodes/cvodes.c:3546][CVod
e] Internal t = 5.84572589239219e-05 and h = 4.18500878880391e-22 are such 
that t + h = t on the next step. The solver will continue BenchmarkReport("
RingModulator", lanes=[:endpoint, :dense_output], failures=23, skipped=4, f
ingerprint=ffceb3ec3a16...)
  :endpoint -> 16 series (default :final)
  :dense_output -> 13 series (default :L2)
```





## Endpoint Work-Precision

```julia
for view in plot_views(report; lanes = (:endpoint,))
    display(plot(view))
end
```

![](figures/RingModulator_6_1.png)
![](figures/RingModulator_6_2.png)
![](figures/RingModulator_6_3.png)
![](figures/RingModulator_6_4.png)
![](figures/RingModulator_6_5.png)
![](figures/RingModulator_6_6.png)
![](figures/RingModulator_6_7.png)
![](figures/RingModulator_6_8.png)



## Dense Interpolation Work-Precision

Continuous $L^2$ error tests each solver interpolant over the integration
interval.

```julia
for view in plot_views(report; lanes = (:dense_output,))
    display(plot(view))
end
```

![](figures/RingModulator_7_1.png)
![](figures/RingModulator_7_2.png)
![](figures/RingModulator_7_3.png)
![](figures/RingModulator_7_4.png)
![](figures/RingModulator_7_5.png)
![](figures/RingModulator_7_6.png)
![](figures/RingModulator_7_7.png)



## Summary

```julia
Base.Text(report_summary_markdown(report; error_floor = 1e-13))
```

# Benchmark Report: RingModulator

## Lane: `:endpoint` (`:final`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| FBDF | 5/5 | 1.8e-05 | 0.00705 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, reference |
| NordsieckBDF | 4/5 | 0.00102 | 0.02 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, reference |
| RadauIIA5 | 5/5 | 5.88e-05 | 0.0194 | order_5, adaptive, implicit, ordinarydiffeq, firk, stiff, recommended |
| Rodas5P | 5/5 | 1.57e-05 | 0.012 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, reference |
| Rosenbrock23 | 5/5 | 0.00191 | 0.00539 | order_2, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, reference |
| TRBDF2 | 5/5 | 0.0181 | 0.0114 | order_2, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, reference |
| CVODE_BDF | 3/5 | 0.00325 | 0.0883 | order_5, adaptive, bdf, multistep, sundials, stiff, reference, external |
| KenCarp4 | 5/5 | 0.0176 | 0.0151 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff |
| QNDF | 4/5 | 0.000994 | 0.00762 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff |
| Rodas4P | 5/5 | 1.52e-05 | 0.00959 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff |
| ImplicitEulerExtrapolation | 1/5 | 0.0177 | 0.864 | adaptive, implicit, ordinarydiffeq, extrapolation, stiff |
| KenCarp47 | 5/5 | 0.0174 | 0.0207 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff |
| Kvaerno5 | 5/5 | 0.0174 | 0.0211 | order_5, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff |
| radau | 0/5 | — | — | order_13, adaptive, firk, odeinterface, stiff, external |
| rodas | 5/5 | 8.66e-06 | 0.0108 | order_4, adaptive, rosenbrock, odeinterface, stiff, external |
| lsoda | 3/5 | 0.000913 | 0.0858 | order_12, adaptive, multistep, lsoda, nonstiff, stiff, external, accepted_steps_unavailable |

## Lane: `:dense_output` (`:L2`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| FBDF | 5/5 | 0.000387 | 0.00755 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, reference |
| NordsieckBDF | 4/5 | 0.00155 | 0.0218 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, reference |
| RadauIIA5 | 5/5 | 4.33e-05 | 0.0195 | order_5, adaptive, implicit, ordinarydiffeq, firk, stiff, recommended |
| Rodas5P | 5/5 | 1.39e-05 | 0.0127 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, reference |
| Rosenbrock23 | 5/5 | 0.00729 | 0.00538 | order_2, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, reference |
| TRBDF2 | 5/5 | 0.0301 | 0.0114 | order_2, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, reference |
| CVODE_BDF | 3/5 | 0.00234 | 0.106 | order_5, adaptive, bdf, multistep, sundials, stiff, reference, external |
| KenCarp4 | 5/5 | 0.0273 | 0.0149 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff |
| QNDF | 4/5 | 0.0018 | 0.00778 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff |
| Rodas4P | 5/5 | 0.000119 | 0.00994 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff |
| ImplicitEulerExtrapolation | 1/5 | 1.88e+04 | 0.867 | adaptive, implicit, ordinarydiffeq, extrapolation, stiff |
| KenCarp47 | 5/5 | 0.0297 | 0.0206 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff |
| Kvaerno5 | 5/5 | 0.0266 | 0.021 | order_5, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff |

## Failures and Timeouts

| Lane | Algorithm | abstol | reltol | Status | Detail |
|:--|:--|--:|--:|:--|:--|
| endpoint | NordsieckBDF | 1e-05 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | CVODE_BDF | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | CVODE_BDF | 1e-05 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | QNDF | 1e-05 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | ImplicitEulerExtrapolation | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | ImplicitEulerExtrapolation | 1e-06 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | ImplicitEulerExtrapolation | 1e-07 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | ImplicitEulerExtrapolation | 1e-08 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | radau | 0.0001 | 0.1 | nonfinite_error | Non-finite result (time=0.001586114, final=NaN) |
| endpoint | radau | 1e-05 | 0.01 | nonfinite_error | Non-finite result (time=0.003041368, final=NaN) |
| endpoint | radau | 1e-06 | 0.001 | nonfinite_error | Non-finite result (time=0.00349501, final=NaN) |
| endpoint | radau | 1e-07 | 0.0001 | nonfinite_error | Non-finite result (time=0.005152719, final=NaN) |
| endpoint | radau | 1e-08 | 1e-05 | nonfinite_error | Non-finite result (time=0.042655176, final=NaN) |
| endpoint | lsoda | 0.0001 | 0.1 | nonfinite_error | Non-finite result (time=0.002565774, final=NaN) |
| endpoint | lsoda | 1e-05 | 0.01 | nonfinite_error | Non-finite result (time=0.041233396, final=NaN) |
| dense_output | NordsieckBDF | 1e-05 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | CVODE_BDF | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | CVODE_BDF | 1e-05 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | QNDF | 1e-05 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | ImplicitEulerExtrapolation | 0.0001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | ImplicitEulerExtrapolation | 1e-06 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | ImplicitEulerExtrapolation | 1e-07 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | ImplicitEulerExtrapolation | 1e-08 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| ROCK2 | ordinarydiffeq | excluded by profile/caller |
| radau | odeinterface | dense_output lane skipped: specification marks supports_dense = false |
| rodas | odeinterface | dense_output lane skipped: specification marks supports_dense = false |
| lsoda | lsoda | dense_output lane skipped: specification marks supports_dense = false |





## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/StiffODE","RingModulator.jmd")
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
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/StiffODE/Project.toml`
  [2169fc97] AlgebraicMultigrid v2.0.2
  [6e4b80f9] BenchmarkTools v1.8.0
⌃ [f3b72e0c] DiffEqDevTools v5.0.0
⌅ [5b8099bc] DomainSets v0.7.18
  [d4d017d3] ExponentialUtilities v1.39.1
  [b53ef638] FFTL v0.3.6
⌅ [5a33fad7] GeometricIntegratorsDiffEq v1.3.3
  [40713840] IncompleteLU v0.2.1
  [7f56f5a3] LSODA v1.2.0
  [7ed4a6bd] LinearSolve v5.26.16
⌃ [94925ecb] MethodOfLines v1.9.3
⌃ [961ee093] ModelingToolkit v11.48.0
⌅ [09606e27] ODEInterfaceDiffEq v4.1.0
⌃ [1dea7af3] OrdinaryDiffEq v7.8.2
  [6ad6398a] OrdinaryDiffEqBDF v2.8.3
⌃ [bbf590c4] OrdinaryDiffEqCore v4.22.1
⌃ [e0540318] OrdinaryDiffEqExponentialRK v2.4.0
⌃ [becaefa8] OrdinaryDiffEqExtrapolation v2.8.0
⌃ [5960d6e9] OrdinaryDiffEqFIRK v2.9.0
⌃ [5dd0a6cf] OrdinaryDiffEqPDIRK v2.5.4
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.8.0
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.10.0
  [358294b1] OrdinaryDiffEqStabilizedRK v2.8.2
⌃ [65888b18] ParameterizedFunctions v5.27.2
  [91a5bcdd] Plots v1.41.11
  [f517fe37] Polyester v0.7.19
⌃ [d236fae5] PreallocationTools v1.7.2
  [132c30aa] ProfileSVG v0.2.3
  [f2c3362d] RecursiveFactorization v0.2.30
⌃ [31c91b34] SciMLBenchmarks v0.2.3
⌃ [a6db7da4] SciMLLogging v2.1.1
⌃ [c0aeaf25] SciMLOperators v1.30.5
⌃ [90137ffa] StaticArrays v1.9.26
  [c3572dad] Sundials v6.12.11
⌃ [0c5d862f] Symbolics v7.53.4
⌅ [a759f4b9] TimerOutputs v0.5.29
  [aae0fff6] LSODA_jll v0.1.3+0
  [37e2e46d] LinearAlgebra v1.12.0
  [de0858da] Printf v1.11.0
  [2f01184e] SparseArrays v1.12.0
Info Packages marked with ⌃ and ⌅ have new versions available. Those with ⌃ may be upgradable, but those with ⌅ are restricted by compatibility constraints from upgrading. To see why use `status --outdated`
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/StiffODE/Manifest.toml`
⌃ [47edcb42] ADTypes v1.25.0
  [14f7f29c] AMD v0.5.4
  [a4c015fc] ANSIColoredPrinters v0.0.1
  [621f4979] AbstractFFTs v1.5.0
  [6e696c72] AbstractPlutoDingetjes v1.4.1
  [1520ce14] AbstractTrees v0.4.5
  [7d9f7c33] Accessors v0.1.46
  [79e6a3ab] Adapt v4.8.1
  [2169fc97] AlgebraicMultigrid v2.0.2
  [66dad0bd] AliasTables v1.1.3
  [ec485272] ArnoldiMethod v0.4.0
  [4fba245c] ArrayInterface v7.31.0
  [4c555306] ArrayLayouts v1.16.2
  [13072b0f] AxisAlgorithms v1.1.0
  [aae01518] BandedMatrices v1.15.0
  [6e4b80f9] BenchmarkTools v1.8.0
  [0e736298] Bessels v0.2.8
  [e2ed5e7c] Bijections v0.2.2
⌃ [b2a6c25c] BinaryHeaps v1.1.0
⌃ [caf10ac8] BipartiteGraphs v0.1.15
  [62783981] BitTwiddlingConvenienceFunctions v0.1.6
  [8e7c35d0] BlockArrays v1.11.0
⌃ [70df07ce] BracketingNonlinearSolve v1.15.0
  [fa961155] CEnum v1.0.0
  [2a0fbf3d] CPUSummary v0.2.7
⌃ [d360d2e6] ChainRulesCore v1.27.0
  [fb6a15b2] CloseOpenIntervals v0.1.13
  [944b1d66] CodecZlib v0.7.9
  [35d6a980] ColorSchemes v3.32.0
⌃ [3da002f7] ColorTypes v0.12.5
  [c3611d14] ColorVectorSpace v0.11.3
⌃ [5ae59095] Colors v0.13.4
⌅ [861a8166] Combinatorics v1.0.2
⌃ [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
⌃ [f70d9fcc] CommonWorldInvalidations v1.2.2
⌅ [a09551c4] CompactBasisFunctions v0.2.15
  [34da2185] Compat v4.18.1
  [b152e2b5] CompositeTypes v0.1.4
  [a33af91c] CompositionsBase v0.1.2
⌃ [2569d6c7] ConcreteStructs v0.2.9
  [187b0558] ConstructionBase v1.6.1
⌅ [7ae1f121] ContinuumArrays v0.20.10
  [d38c429a] Contour v0.6.3
  [adafc99b] CpuId v0.3.3
  [a8cc5b0e] Crayons v4.2.0
  [717857b8] DSP v0.8.7
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [8bb1440f] DelimitedFiles v1.9.1
⌃ [2b5f629d] DiffEqBase v7.23.2
⌃ [459566f4] DiffEqCallbacks v4.20.0
⌃ [f3b72e0c] DiffEqDevTools v5.0.0
⌃ [77a26b50] DiffEqNoiseProcess v5.36.6
  [163ba53b] DiffResults v1.1.0
  [b552c78f] DiffRules v1.18.1
  [a0c0ee7d] DifferentiationInterface v0.7.22
  [b4f34e82] Distances v0.10.12
⌃ [31c24e10] Distributions v0.25.136
⌅ [ffbed154] DocStringExtensions v0.9.5
  [e30172f5] Documenter v1.20.0
⌅ [5b8099bc] DomainSets v0.7.18
  [7c1d4256] DynamicPolynomials v0.7.1
  [4e289a0a] EnumX v1.0.7
⌃ [f151be2c] EnzymeCore v0.8.30
  [d4d017d3] ExponentialUtilities v1.39.1
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [55351af7] ExproniconLite v0.10.16
  [c87230d0] FFMPEG v0.4.6
  [b53ef638] FFTL v0.3.6
  [7a1cc6ca] FFTW v1.10.0
⌅ [7034ab61] FastBroadcast v1.5.2
  [9aa1b823] FastClosures v0.3.2
  [442a2c76] FastGaussQuadrature v1.3.0
⌃ [a4df4552] FastPower v1.5.2
  [057dd010] FastTransforms v0.17.7
  [5789e2e9] FileIO v1.20.0
  [1a297f60] FillArrays v1.19.0
⌃ [64ca27bc] FindFirstFunctions v3.4.1
⌃ [6a86dc24] FiniteDiff v2.33.0
⌅ [53c48c17] FixedPointNumbers v0.8.6
  [08572546] FlameGraphs v1.2.0
  [1fa38f19] Format v1.3.7
  [f6369f11] ForwardDiff v1.5.1
  [a85aefff] FunctionMaps v0.1.2
  [069b7b12] FunctionWrappers v1.1.3
⌃ [77dc65aa] FunctionWrappersWrappers v1.13.1
  [46192b85] GPUArraysCore v0.2.2
⌃ [28b8d3ca] GR v0.73.30
  [a0844989] Gamma v1.2.2
  [a8297547] GenericFFT v0.1.7
  [14197337] GenericLinearAlgebra v0.4.2
  [c145ed77] GenericSchur v0.6.0
⌅ [9a0b12b7] GeometricBase v0.14.12
⌃ [c85262ba] GeometricEquations v0.21.4
⌅ [dcce2d33] GeometricIntegrators v0.16.10
⌅ [71212ab4] GeometricIntegratorsBase v0.4.2
⌅ [5a33fad7] GeometricIntegratorsDiffEq v1.3.3
⌅ [7843afe4] GeometricSolutions v0.6.5
  [d7ba0133] Git v1.6.0
  [86223c79] Graphs v1.15.0
  [076d061b] HashArrayMappedTries v0.2.0
⌅ [eafb193a] Highlights v0.5.3
  [3e5b6fbb] HostCPUFeatures v0.1.18
  [34004b35] HypergeometricFunctions v0.3.31
  [b5f81e59] IOCapture v1.0.0
  [615f187c] IfElse v0.1.1
  [3263718b] ImplicitDiscreteSolve v2.3.1
  [40713840] IncompleteLU v0.2.1
  [9b13fd28] IndirectArrays v1.0.0
  [4858937d] InfiniteArrays v0.15.26
  [e1ba4f0e] Infinities v0.1.13
  [d25df0c9] Inflate v0.1.5
  [842dd82b] InlineStrings v2.0.1
  [18e54dd8] IntegerMathUtils v0.1.4
  [a98d9a8b] Interpolations v0.16.3
  [8197267c] IntervalSets v0.7.15
  [3587e190] InverseFunctions v0.1.18
  [41ab1584] InvertedIndices v1.3.1
  [92d709cd] IrrationalConstants v0.2.7
  [c8e1da08] IterTools v1.11.0
  [82899510] IteratorInterfaceExtensions v1.0.0
  [1019f520] JLFzf v0.1.11
  [692b3bcd] JLLWrappers v1.8.0
⌅ [682c06a0] JSON v0.21.4
  [ae98c720] Jieko v0.2.1
  [ccbc3e58] JumpProcesses v10.3.0
⌃ [ba0b0d4f] Krylov v0.10.13
⌃ [2faa5264] LHLFactorization v2.5.1
  [7f56f5a3] LSODA v1.2.0
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.18
  [10f19ff3] LayoutPointers v0.1.17
  [0e77f7df] LazilyInitializedFields v1.3.0
  [5078a376] LazyArrays v2.14.14
⌃ [21706172] LazyJLLWrappers v1.2.7
  [1d6d02ad] LeftChildRightSiblingTrees v0.3.0
⌃ [87fe0de2] LineSearch v0.1.21
  [7ed4a6bd] LinearSolve v5.26.16
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [bdcacae8] LoopVectorization v0.12.178
  [1914dd2f] MacroTools v0.5.17
  [d125e4d3] ManualMemory v0.1.8
  [d0879d2d] MarkdownAST v0.1.3
⌃ [a3da1e36] MatchMaker v1.3.3
  [a3b82374] MatrixFactorizations v3.2.1
⌃ [bb5d69b7] MaybeInplace v0.1.8
  [442fdcdd] Measures v0.3.3
⌃ [94925ecb] MethodOfLines v1.9.3
  [e1d29d7a] Missings v1.2.1
⌃ [961ee093] ModelingToolkit v11.48.0
⌃ [7771a370] ModelingToolkitBase v1.85.1
⌃ [6bb917b9] ModelingToolkitTearing v1.20.10
  [2e0e35c7] Moshi v0.3.13
⌃ [46d2c3a1] MuladdMacro v0.2.8
  [102ac46a] MultivariatePolynomials v0.6.7
  [ffc61752] Mustache v1.1.0
  [d8a4904e] MutableArithmetics v1.9.5
  [77ba4419] NaNMath v1.2.0
⌃ [8913a72c] NonlinearSolve v4.34.0
⌃ [be0214bd] NonlinearSolveBase v2.58.0
⌃ [5959db7a] NonlinearSolveFirstOrder v2.11.1
⌃ [9a2c21bd] NonlinearSolveQuasiNewton v1.17.1
⌃ [26075421] NonlinearSolveSpectralMethods v1.9.0
  [54ca160b] ODEInterface v0.5.2
⌅ [09606e27] ODEInterfaceDiffEq v4.1.0
  [6fe1bfb0] OffsetArrays v1.18.0
⌅ [bac558e1] OrderedCollections v1.8.2
⌃ [1dea7af3] OrdinaryDiffEq v7.8.2
  [6ad6398a] OrdinaryDiffEqBDF v2.8.3
⌃ [bbf590c4] OrdinaryDiffEqCore v4.22.1
⌃ [50262376] OrdinaryDiffEqDefault v2.6.3
  [4302a76b] OrdinaryDiffEqDifferentiation v3.16.5
⌃ [e0540318] OrdinaryDiffEqExponentialRK v2.4.0
⌃ [becaefa8] OrdinaryDiffEqExtrapolation v2.8.0
⌃ [5960d6e9] OrdinaryDiffEqFIRK v2.9.0
⌃ [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.12.1
⌃ [5dd0a6cf] OrdinaryDiffEqPDIRK v2.5.4
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.8.0
⌃ [b4bd8bb3] OrdinaryDiffEqRosenbrockTableaus v2.4.2
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.10.0
  [358294b1] OrdinaryDiffEqStabilizedRK v2.8.2
⌃ [b1df2697] OrdinaryDiffEqTsit5 v2.2.0
⌃ [79d7bb75] OrdinaryDiffEqVerner v2.5.1
⌃ [a7812802] PDEBase v0.1.47
  [90014a1f] PDMats v0.11.41
⌃ [65888b18] ParameterizedFunctions v5.27.2
⌅ [d96e819e] Parameters v0.12.3
⌅ [69de0a69] Parsers v2.8.11
  [ccf2f8ad] PlotThemes v3.3.0
⌅ [995b91a9] PlotUtils v1.5.1
  [91a5bcdd] Plots v1.41.11
⌃ [e409e4f3] PoissonRandom v0.4.16
  [f517fe37] Polyester v0.7.19
  [1d0040c9] PolyesterWeave v0.2.2
⌃ [f27b6e38] Polynomials v4.1.6
  [2dfb63ee] PooledArrays v1.4.3
⌃ [d236fae5] PreallocationTools v1.7.2
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [27ebfcd6] Primes v0.5.7
  [132c30aa] ProfileSVG v0.2.3
  [92933f4c] ProgressMeter v1.13.0
  [43287f4e] PtrArrays v1.4.0
⌃ [78ab2635] PureGebal v1.1.2
⌃ [0c0d3e7f] PureKLU v1.7.1
  [1fd47b50] QuadGK v2.11.3
⌅ [a08977f5] QuadratureRules v0.1.10
⌃ [c4ea9172] QuasiArrays v0.13.8
  [c84ed2f1] Ratios v0.4.5
⌃ [a3311ec8] ReactantCore v0.1.28
  [988b38a3] ReadOnlyArrays v0.2.0
  [795d4caa] ReadOnlyDicts v1.0.1
  [3cdcf5f2] RecipesBase v1.4.0
  [01d81517] RecipesPipeline v0.6.12
  [807425ed] RecurrenceRelationships v0.2.1
⌃ [731186ca] RecursiveArrayTools v4.6.2
  [f2c3362d] RecursiveFactorization v0.2.30
  [189a3867] Reexport v1.2.2
  [2792f1a3] RegistryInstances v0.1.0
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
⌃ [ae5879a3] ResettableStacks v1.4.1
  [9fe22ead] RespecializeParams v1.3.1
  [79098fc4] Rmath v0.9.0
⌃ [47965b36] RootedTrees v2.27.0
⌃ [f2b01f46] Roots v3.0.18
⌅ [fb486d5c] RungeKutta v0.5.23
⌃ [7e49a35a] RuntimeGeneratedFunctions v0.5.27
⌃ [9dfe8606] SCCNonlinearSolve v1.16.0
  [fdea26ae] SIMD v3.10.1
  [94e857df] SIMDTypes v0.1.0
  [476501e8] SLEEFPirates v0.6.46
  [1bc83da4] SafeTestsets v0.1.0
⌃ [0bca4576] SciMLBase v3.62.0
  [b3e5b1b7] SciMLBenchmarkTools v1.3.1
⌃ [31c91b34] SciMLBenchmarks v0.2.3
⌃ [19f34311] SciMLJacobianOperators v0.1.20
⌃ [a6db7da4] SciMLLogging v2.1.1
⌃ [c0aeaf25] SciMLOperators v1.30.5
⌃ [431bcebd] SciMLPublic v1.3.1
⌃ [53ae85a6] SciMLStructures v1.10.6
  [7e506255] ScopedValues v1.6.2
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [992d4aef] Showoff v1.1.1
  [67d14529] SimpleImageMetadata v0.1.0
⌃ [727e6d20] SimpleNonlinearSolve v2.15.0
⌅ [36b790f5] SimpleSolvers v0.9.2
  [699a6c99] SimpleTraits v0.9.6
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
⌃ [bd59d7e1] SparseBandedMatrices v1.4.1
⌃ [a57abbd0] SparseColumnPivotedQR v2.2.0
  [0a514795] SparseMatrixColorings v0.4.30
  [276daf66] SpecialFunctions v2.9.2
⌃ [d9f839d0] SpecializedDeepcopy v0.2.2
  [0c0c59c1] StarAlgebras v0.4.7
⌃ [64909d44] StateSelection v1.11.1
  [aedffcd0] Static v1.4.7
  [0d7ed370] StaticArrayInterface v1.10.0
⌃ [90137ffa] StaticArrays v1.9.26
  [1e83bf80] StaticArraysCore v1.4.5
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
  [2913bbd2] StatsBase v0.34.14
  [4c63d2b9] StatsFuns v2.3.1
  [7792a7ef] StrideArraysCore v0.5.9
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
  [09ab397b] StructArrays v0.7.5
  [c3572dad] Sundials v6.12.11
⌃ [2efcf032] SymbolicIndexingInterface v0.3.57
⌃ [19f23fe9] SymbolicLimits v1.3.0
⌃ [d1185830] SymbolicUtils v4.57.4
⌃ [0c5d862f] Symbolics v7.53.4
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [62fd8b95] TensorCore v0.1.1
⌃ [8ea1fca8] TermInterface v2.0.1
  [8290d209] ThreadingUtilities v0.5.8
⌅ [a759f4b9] TimerOutputs v0.5.29
  [c751599d] ToeplitzMatrices v0.8.5
  [3bb67fe8] TranscodingStreams v0.11.3
  [d5829a12] TriangularSolve v0.2.6
  [781d530d] TruncatedStacktraces v1.4.0
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
  [41fe7b60] Unzip v0.2.0
  [3d5dd08c] VectorizationBase v0.21.74
  [33b4df10] VectorizedRNG v0.2.26
  [d30d5f5c] WeakCacheSets v0.1.1
  [44d3d7a6] Weave v0.10.12
  [efce3f68] WoodburyMatrices v1.1.0
  [ddb6d928] YAML v0.4.18
⌃ [6e34b625] Bzip2_jll v1.0.10
  [83423d85] Cairo_jll v1.18.8+1
  [ee1fde0b] Dbus_jll v1.16.2+0
  [2702e6a9] EpollShim_jll v0.0.20230411+1
  [2e619515] Expat_jll v2.11.0+0
  [b22a6f82] FFMPEG_jll v9.1.0+0
  [f5851436] FFTW_jll v3.3.12+0
  [34b6f7d7] FastTransforms_jll v0.6.4+0
⌃ [a3f928ae] Fontconfig_jll v2.18.4+0
  [d7e528f0] FreeType2_jll v2.15.0+0
  [559328eb] FriBidi_jll v1.0.19+0
  [0656b61e] GLFW_jll v3.5.1+0
⌅ [d2c73de3] GR_jll v0.73.30+0
⌅ [b0724c58] GettextRuntime_jll v0.22.4+0
  [61579ee1] Ghostscript_jll v10.8.0+0
  [020c3dae] Git_LFS_jll v3.8.1+0
  [f8c6e375] Git_jll v2.56.0+0
  [7746bdde] Glib_jll v2.90.3+0
  [3b182d85] Graphite2_jll v1.3.16+0
  [2e76f6c2] HarfBuzz_jll v100.15002.0+0
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
  [aacddb02] JpegTurbo_jll v3.2.2
  [c1c5ebd0] LAME_jll v4.1.0
  [88015f11] LERC_jll v4.3.1
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
  [aae0fff6] LSODA_jll v0.1.3+0
⌅ [e9f186c6] Libffi_jll v3.4.7+0
  [7e76a0d4] Libglvnd_jll v1.7.2+0
⌃ [94ce4f54] Libiconv_jll v1.18.1
  [4b2f31a3] Libmount_jll v2.42.4+0
  [89763e89] Libtiff_jll v4.7.3+0
  [38a345b3] Libuuid_jll v2.42.4+0
  [856f044c] MKL_jll v2025.2.0+0
  [c771fb93] ODEInterface_jll v0.0.2+2
  [e7412a2a] Ogg_jll v1.3.6+0
⌃ [9bd350c2] OpenSSH_jll v10.6.2+0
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
  [fb77eaff] Sundials_jll v7.9.0+0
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
  [781609d7] GMP_jll v6.3.0+2
  [deac9b47] LibCURL_jll v8.15.0+0
  [e37daf67] LibGit2_jll v1.9.0+0
  [29816b5a] LibSSH2_jll v1.11.3+1
  [3a97d323] MPFR_jll v4.2.2+0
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

