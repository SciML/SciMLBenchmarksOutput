---
author: "Chris Rackauckas"
title: "2-Dimensional Rosenbrock Function Nonlinear Optimization Benchmark"
---


This is a test of the 2-dimensional Rosenbrock function, a standard nonlinear optimization
test case. The work-precision suites below are generated automatically via
`SciMLBenchmarkTools.autobenchmark` with `LocalOptimization` and `GlobalOptimization`,
discovering loaded solvers from `SciMLBase.alg_spec` metadata.

```julia
# Define the problem to solve
using Optimization, OptimizationOptimJL, OptimizationOptimisers,
    OptimizationCMAEvolutionStrategy, OptimizationNLopt,
    OptimizationEvolutionary, OptimizationBBO,
    ForwardDiff, BenchmarkTools, Plots, SciMLBenchmarkTools

rosenbrock(x, p) = (p[1] - x[1])^2 + p[2] * (x[2] - x[1]^2)^2
x0 = zeros(2)
_p = [1.0, 100.0]

f = OptimizationFunction(rosenbrock, Optimization.AutoForwardDiff())
```

```
SciMLBase.OptimizationFunction{true, ADTypes.AutoForwardDiff{nothing, Nothi
ng}, typeof(Main.var"##WeaveSandBox#277".rosenbrock), Nothing, Nothing, Not
hing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothin
g, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, N
othing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Noth
ing, SciMLBase.FullSpecialize}(Main.var"##WeaveSandBox#277".rosenbrock, ADT
ypes.AutoForwardDiff(), nothing, nothing, nothing, nothing, nothing, nothin
g, nothing, nothing, nothing, nothing, nothing, nothing, nothing, SciMLBase
.DEFAULT_OBSERVED_NO_TIME, nothing, nothing, nothing, nothing, nothing, not
hing, nothing, nothing, nothing, nothing)
```





## Local Optimization Work-Precision

Unconstrained 2D Rosenbrock (`f(1, 1) = 0`) swept across tolerances with
`LocalOptimization(coverage = :comprehensive, include_derivative_free = true)`.

```julia
prob_local = OptimizationProblem(f, x0, _p)

profile_local = LocalOptimization(
    coverage = :comprehensive,
    include_derivative_free = true,
    opt_value = 0.0,
    abstols = 1.0 ./ 10.0 .^ (3:10),
    reltols = 1.0 ./ 10.0 .^ (3:10),
    maxiters = 1000,
    numruns = 20,
    timeout = 30.0,
)
report_local = autobenchmark(
    prob_local, profile_local;
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "Rosenbrock2DLocal",
)
for view in plot_views(report_local)
    display(plot(view))
end
```

![](figures/2drosenbrock_2_1.png)
![](figures/2drosenbrock_2_2.png)
![](figures/2drosenbrock_2_3.png)
![](figures/2drosenbrock_2_4.png)
![](figures/2drosenbrock_2_5.png)
![](figures/2drosenbrock_2_6.png)
![](figures/2drosenbrock_2_7.png)
![](figures/2drosenbrock_2_8.png)
![](figures/2drosenbrock_2_9.png)
![](figures/2drosenbrock_2_10.png)
![](figures/2drosenbrock_2_11.png)

```julia
Base.Text(report_summary_markdown(report_local))
```

# Benchmark Report: Rosenbrock2DLocal

## Lane: `:optimization` (`:objective_gap`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| NLopt LD_LBFGS | 8/8 | 3.25e-21 | 2.57e-05 | quasi_newton, nlopt, optimization, reference, local_optimization, unconstrained, external |
| BFGS | 8/8 | 4.7e-21 | 1.6e-05 | quasi_newton, optim, optimization, reference, local_optimization, unconstrained |
| LBFGS | 8/8 | 1.41e-15 | 2.69e-05 | quasi_newton, optim, optimization, reference, local_optimization, unconstrained |
| NelderMead | 8/8 | 3.53e-09 | 1.66e-05 | simplex, optim, optimization, local_optimization, derivative_free, unconstrained |
| NLopt AUGLAG (LD_LBFGS) | 8/8 | 3.25e-21 | 5.84e-05 | augmented_lagrangian, nlopt, optimization, local_optimization, unconstrained, external |
| NLopt LD_SLSQP | 8/8 | 3.42e-16 | 2.78e-05 | sqp, nlopt, optimization, local_optimization, unconstrained, external |
| NLopt LN_BOBYQA | 8/8 | 7.06e-11 | 4.87e-05 | trust_region, nlopt, optimization, local_optimization, derivative_free, unconstrained, external |
| ConjugateGradient | 8/8 | 1.64e-12 | 2.1e-05 | conjugate_gradient, optim, optimization, local_optimization, unconstrained |
| IPNewton | 0/8 | — | — | interior_point, optim, optimization, local_optimization, unconstrained |
| Newton | 8/8 | 9.47e-18 | 4.57e-05 | newton, optim, optimization, local_optimization, unconstrained |
| NewtonTrustRegion | 8/8 | 8.32e-24 | 5.19e-05 | newton, trust_region, optim, optimization, local_optimization, unconstrained |
| KrylovTrustRegion | 8/8 | 9.13e-25 | 4.05e-05 | newton, trust_region, krylov, optim, optimization, local_optimization, unconstrained |

## Failures and Timeouts

| Lane | Algorithm | abstol | reltol | Status | Detail |
|:--|:--|--:|--:|:--|:--|
| optimization | IPNewton | 0.001 | 0.001 | exception | MethodError: no method matching Optim.BarrierLineSearchGrad(::Vector{Float64}, ::Matrix{Float64}, ::Optim.BarrierStateVars{Union{}}, ::Optim.BarrierStateVars{Union{}})
The type `Optim.BarrierLineSearchGrad` exists, but no method is defined for this combination of argument types when trying to construct it.

Closest candidates are:
  Optim.BarrierLineSearchGrad(::Vector{T}, ::Matrix{T}, !Matched::Optim.BarrierStateVars{T}, !Matched::Optim.BarrierStateVars{T}) where T
   @ Optim ~/.julia/packages/Optim/z6105/src/multivariate/solvers/constrained/ipnewton/interior.jl:163
 |
| optimization | IPNewton | 0.0001 | 0.0001 | exception | MethodError: no method matching Optim.BarrierLineSearchGrad(::Vector{Float64}, ::Matrix{Float64}, ::Optim.BarrierStateVars{Union{}}, ::Optim.BarrierStateVars{Union{}})
The type `Optim.BarrierLineSearchGrad` exists, but no method is defined for this combination of argument types when trying to construct it.

Closest candidates are:
  Optim.BarrierLineSearchGrad(::Vector{T}, ::Matrix{T}, !Matched::Optim.BarrierStateVars{T}, !Matched::Optim.BarrierStateVars{T}) where T
   @ Optim ~/.julia/packages/Optim/z6105/src/multivariate/solvers/constrained/ipnewton/interior.jl:163
 |
| optimization | IPNewton | 1e-05 | 1e-05 | exception | MethodError: no method matching Optim.BarrierLineSearchGrad(::Vector{Float64}, ::Matrix{Float64}, ::Optim.BarrierStateVars{Union{}}, ::Optim.BarrierStateVars{Union{}})
The type `Optim.BarrierLineSearchGrad` exists, but no method is defined for this combination of argument types when trying to construct it.

Closest candidates are:
  Optim.BarrierLineSearchGrad(::Vector{T}, ::Matrix{T}, !Matched::Optim.BarrierStateVars{T}, !Matched::Optim.BarrierStateVars{T}) where T
   @ Optim ~/.julia/packages/Optim/z6105/src/multivariate/solvers/constrained/ipnewton/interior.jl:163
 |
| optimization | IPNewton | 1e-06 | 1e-06 | exception | MethodError: no method matching Optim.BarrierLineSearchGrad(::Vector{Float64}, ::Matrix{Float64}, ::Optim.BarrierStateVars{Union{}}, ::Optim.BarrierStateVars{Union{}})
The type `Optim.BarrierLineSearchGrad` exists, but no method is defined for this combination of argument types when trying to construct it.

Closest candidates are:
  Optim.BarrierLineSearchGrad(::Vector{T}, ::Matrix{T}, !Matched::Optim.BarrierStateVars{T}, !Matched::Optim.BarrierStateVars{T}) where T
   @ Optim ~/.julia/packages/Optim/z6105/src/multivariate/solvers/constrained/ipnewton/interior.jl:163
 |
| optimization | IPNewton | 1e-07 | 1e-07 | exception | MethodError: no method matching Optim.BarrierLineSearchGrad(::Vector{Float64}, ::Matrix{Float64}, ::Optim.BarrierStateVars{Union{}}, ::Optim.BarrierStateVars{Union{}})
The type `Optim.BarrierLineSearchGrad` exists, but no method is defined for this combination of argument types when trying to construct it.

Closest candidates are:
  Optim.BarrierLineSearchGrad(::Vector{T}, ::Matrix{T}, !Matched::Optim.BarrierStateVars{T}, !Matched::Optim.BarrierStateVars{T}) where T
   @ Optim ~/.julia/packages/Optim/z6105/src/multivariate/solvers/constrained/ipnewton/interior.jl:163
 |
| optimization | IPNewton | 1e-08 | 1e-08 | exception | MethodError: no method matching Optim.BarrierLineSearchGrad(::Vector{Float64}, ::Matrix{Float64}, ::Optim.BarrierStateVars{Union{}}, ::Optim.BarrierStateVars{Union{}})
The type `Optim.BarrierLineSearchGrad` exists, but no method is defined for this combination of argument types when trying to construct it.

Closest candidates are:
  Optim.BarrierLineSearchGrad(::Vector{T}, ::Matrix{T}, !Matched::Optim.BarrierStateVars{T}, !Matched::Optim.BarrierStateVars{T}) where T
   @ Optim ~/.julia/packages/Optim/z6105/src/multivariate/solvers/constrained/ipnewton/interior.jl:163
 |
| optimization | IPNewton | 1e-09 | 1e-09 | exception | MethodError: no method matching Optim.BarrierLineSearchGrad(::Vector{Float64}, ::Matrix{Float64}, ::Optim.BarrierStateVars{Union{}}, ::Optim.BarrierStateVars{Union{}})
The type `Optim.BarrierLineSearchGrad` exists, but no method is defined for this combination of argument types when trying to construct it.

Closest candidates are:
  Optim.BarrierLineSearchGrad(::Vector{T}, ::Matrix{T}, !Matched::Optim.BarrierStateVars{T}, !Matched::Optim.BarrierStateVars{T}) where T
   @ Optim ~/.julia/packages/Optim/z6105/src/multivariate/solvers/constrained/ipnewton/interior.jl:163
 |
| optimization | IPNewton | 1e-10 | 1e-10 | exception | MethodError: no method matching Optim.BarrierLineSearchGrad(::Vector{Float64}, ::Matrix{Float64}, ::Optim.BarrierStateVars{Union{}}, ::Optim.BarrierStateVars{Union{}})
The type `Optim.BarrierLineSearchGrad` exists, but no method is defined for this combination of argument types when trying to construct it.

Closest candidates are:
  Optim.BarrierLineSearchGrad(::Vector{T}, ::Matrix{T}, !Matched::Optim.BarrierStateVars{T}, !Matched::Optim.BarrierStateVars{T}) where T
   @ Optim ~/.julia/packages/Optim/z6105/src/multivariate/solvers/constrained/ipnewton/interior.jl:163
 |

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| Adam | optimisers | stochastic solvers disabled on LocalOptimization profile |
| BBO_adaptive_de_rand_1_bin | blackboxoptim | global optimization solvers disabled on LocalOptimization profile |
| BBO_adaptive_de_rand_1_bin_radiuslimited | blackboxoptim | global optimization solvers disabled on LocalOptimization profile |
| BBO_de_rand_2_bin | blackboxoptim | global optimization solvers disabled on LocalOptimization profile |
| BBO_separable_nes | blackboxoptim | global optimization solvers disabled on LocalOptimization profile |
| CMAEvolutionStrategyOpt | cmaes | global optimization solvers disabled on LocalOptimization profile |
| Evolutionary CMAES | evolutionary | global optimization solvers disabled on LocalOptimization profile |
| Evolutionary DE | evolutionary | global optimization solvers disabled on LocalOptimization profile |
| Evolutionary ES | evolutionary | global optimization solvers disabled on LocalOptimization profile |
| Evolutionary GA | evolutionary | global optimization solvers disabled on LocalOptimization profile |
| NLopt GN_CRS2_LM | nlopt | global optimization solvers disabled on LocalOptimization profile |
| NLopt GN_DIRECT | nlopt | global optimization solvers disabled on LocalOptimization profile |
| ParticleSwarm | optim | global optimization solvers disabled on LocalOptimization profile |
| SAMIN | optim | global optimization solvers disabled on LocalOptimization profile |
| SimulatedAnnealing | optim | global optimization solvers disabled on LocalOptimization profile |
| AdamW | optimisers | stochastic solvers disabled on LocalOptimization profile |
| RMSProp | optimisers | stochastic solvers disabled on LocalOptimization profile |
| BBO_de_rand_1_bin | blackboxoptim | global optimization solvers disabled on LocalOptimization profile |
| BBO_de_rand_1_bin_radiuslimited | blackboxoptim | global optimization solvers disabled on LocalOptimization profile |
| BBO_de_rand_2_bin_radiuslimited | blackboxoptim | global optimization solvers disabled on LocalOptimization profile |
| BBO_dxnes | blackboxoptim | global optimization solvers disabled on LocalOptimization profile |
| BBO_generating_set_search | blackboxoptim | global optimization solvers disabled on LocalOptimization profile |
| BBO_probabilistic_descent | blackboxoptim | global optimization solvers disabled on LocalOptimization profile |
| BBO_random_search | blackboxoptim | global optimization solvers disabled on LocalOptimization profile |
| BBO_resampling_inheritance_memetic_search | blackboxoptim | global optimization solvers disabled on LocalOptimization profile |
| BBO_resampling_memetic_search | blackboxoptim | global optimization solvers disabled on LocalOptimization profile |
| BBO_simultaneous_perturbation_stochastic_approximation | blackboxoptim | global optimization solvers disabled on LocalOptimization profile |
| BBO_xnes | blackboxoptim | global optimization solvers disabled on LocalOptimization profile |
| NLopt GN_ESCH | nlopt | global optimization solvers disabled on LocalOptimization profile |






## Global / Box-Constrained Optimization Work-Precision

Box-constrained 2D Rosenbrock (`lb = [-2.0, -2.0], ub = [2.0, 2.0]`, `f(1, 1) = 0`) swept
across iteration budgets with `GlobalOptimization(coverage = :comprehensive)`.

```julia
prob_global = OptimizationProblem(f, x0, _p; lb = [-2.0, -2.0], ub = [2.0, 2.0])

profile_global = GlobalOptimization(
    coverage = :comprehensive,
    opt_value = 0.0,
    budgets = [50, 100, 250, 500, 1000, 2500],
    numruns = 5,
    timeout = 30.0,
)
report_global = autobenchmark(
    prob_global, profile_global;
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "Rosenbrock2DGlobal",
)
for view in plot_views(report_global)
    display(plot(view))
end
```

![](figures/2drosenbrock_4_1.png)
![](figures/2drosenbrock_4_2.png)
![](figures/2drosenbrock_4_3.png)
![](figures/2drosenbrock_4_4.png)
![](figures/2drosenbrock_4_5.png)
![](figures/2drosenbrock_4_6.png)
![](figures/2drosenbrock_4_7.png)
![](figures/2drosenbrock_4_8.png)
![](figures/2drosenbrock_4_9.png)

```julia
Base.Text(report_summary_markdown(report_global))
```

# Benchmark Report: Rosenbrock2DGlobal

## Lane: `:optimization` (`:objective_gap`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| BBO_adaptive_de_rand_1_bin | 6/6 | 2.6e-05 | 0.000102 | evolutionary, blackboxoptim, optimization, global_optimization, global_opt, derivative_free, stochastic, fixed_budget, bounded, reference, external |
| BBO_adaptive_de_rand_1_bin_radiuslimited | 6/6 | 1.5e-06 | 0.000107 | evolutionary, blackboxoptim, optimization, global_optimization, global_opt, derivative_free, stochastic, fixed_budget, bounded, external |
| BBO_de_rand_2_bin | 6/6 | 7.94e-05 | 9.39e-05 | evolutionary, blackboxoptim, optimization, global_optimization, global_opt, derivative_free, stochastic, fixed_budget, bounded, external |
| BBO_separable_nes | 6/6 | 0.0186 | 6.86e-05 | evolutionary, blackboxoptim, optimization, global_optimization, global_opt, derivative_free, stochastic, fixed_budget, bounded, external |
| CMAEvolutionStrategyOpt | 6/6 | 8.63e-16 | 0.000186 | evolutionary, cmaes, optimization, global_optimization, global_opt, derivative_free, stochastic, bounded, external |
| Evolutionary CMAES | 5/6 | 1.06e-16 | 0.000382 | evolutionary, optimization, global_optimization, global_opt, derivative_free, stochastic, fixed_budget, bounded, external |
| Evolutionary DE | 6/6 | 0.00236 | 0.000184 | evolutionary, optimization, global_optimization, global_opt, derivative_free, stochastic, fixed_budget, bounded, external |
| Evolutionary ES | 6/6 | 1.76 | 2.25e-05 | evolutionary, optimization, global_optimization, global_opt, derivative_free, stochastic, fixed_budget, bounded, external |
| Evolutionary GA | 6/6 | 0.323 | 6.3e-05 | evolutionary, optimization, global_optimization, global_opt, derivative_free, stochastic, fixed_budget, bounded, external |
| NLopt GN_CRS2_LM | 6/6 | 1.96e-08 | 3.66e-05 | global_search, nlopt, optimization, global_optimization, global_opt, derivative_free, stochastic, bounded, external |
| NLopt GN_DIRECT | 6/6 | 0.000107 | 3.53e-05 | global_search, nlopt, optimization, global_optimization, global_opt, derivative_free, bounded, external |
| ParticleSwarm | 6/6 | 1.48e-05 | 6.02e-05 | swarm, optim, optimization, global_optimization, global_opt, derivative_free, stochastic, fixed_budget, bounded, reference |
| SAMIN | 6/6 | 0.000209 | 1.65e-05 | metaheuristic, optim, optimization, global_optimization, global_opt, derivative_free, stochastic, fixed_budget, bounded, reference |
| BBO_de_rand_1_bin | 6/6 | 1.45e-07 | 9.61e-05 | evolutionary, blackboxoptim, optimization, global_optimization, global_opt, derivative_free, stochastic, fixed_budget, bounded, external |
| BBO_de_rand_1_bin_radiuslimited | 6/6 | 6.3e-09 | 9.22e-05 | evolutionary, blackboxoptim, optimization, global_optimization, global_opt, derivative_free, stochastic, fixed_budget, bounded, external |
| BBO_de_rand_2_bin_radiuslimited | 6/6 | 7.29e-06 | 9.85e-05 | evolutionary, blackboxoptim, optimization, global_optimization, global_opt, derivative_free, stochastic, fixed_budget, bounded, external |
| BBO_dxnes | 6/6 | 0 | 0.000104 | evolutionary, blackboxoptim, optimization, global_optimization, global_opt, derivative_free, stochastic, fixed_budget, bounded, external |
| BBO_generating_set_search | 6/6 | 0.00021 | 2.92e-05 | direct_search, blackboxoptim, optimization, global_optimization, global_opt, derivative_free, stochastic, fixed_budget, bounded, external |
| BBO_probabilistic_descent | 6/6 | 0.00035 | 3.23e-05 | direct_search, blackboxoptim, optimization, global_optimization, global_opt, derivative_free, stochastic, fixed_budget, bounded, external |
| BBO_random_search | 0/6 | — | — | random_search, blackboxoptim, optimization, global_optimization, global_opt, derivative_free, stochastic, fixed_budget, bounded, external |
| BBO_resampling_inheritance_memetic_search | 6/6 | 3.05e-11 | 0.0116 | evolutionary, blackboxoptim, optimization, global_optimization, global_opt, derivative_free, stochastic, fixed_budget, bounded, external |
| BBO_resampling_memetic_search | 6/6 | 2.09e-07 | 0.000816 | evolutionary, blackboxoptim, optimization, global_optimization, global_opt, derivative_free, stochastic, fixed_budget, bounded, external |
| BBO_simultaneous_perturbation_stochastic_approximation | 6/6 | 1.98 | 5.24e-05 | stochastic_approximation, blackboxoptim, optimization, global_optimization, global_opt, derivative_free, stochastic, fixed_budget, bounded, external |
| BBO_xnes | 6/6 | 0 | 0.000106 | evolutionary, blackboxoptim, optimization, global_optimization, global_opt, derivative_free, stochastic, fixed_budget, bounded, external |
| NLopt GN_ESCH | 6/6 | 0.105 | 4.9e-05 | evolutionary, nlopt, optimization, global_optimization, global_opt, derivative_free, stochastic, fixed_budget, bounded, external |

## Failures and Timeouts

| Lane | Algorithm | abstol | reltol | Status | Detail |
|:--|:--|--:|--:|:--|:--|
| optimization | Evolutionary CMAES | NaN | NaN | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | BBO_random_search | NaN | NaN | exception | No set_candidate! method defined for BlackBoxOptim.RandomSearcher{BlackBoxOptim.ContinuousRectSearchSpace} |
| optimization | BBO_random_search | NaN | NaN | exception | No set_candidate! method defined for BlackBoxOptim.RandomSearcher{BlackBoxOptim.ContinuousRectSearchSpace} |
| optimization | BBO_random_search | NaN | NaN | exception | No set_candidate! method defined for BlackBoxOptim.RandomSearcher{BlackBoxOptim.ContinuousRectSearchSpace} |
| optimization | BBO_random_search | NaN | NaN | exception | No set_candidate! method defined for BlackBoxOptim.RandomSearcher{BlackBoxOptim.ContinuousRectSearchSpace} |
| optimization | BBO_random_search | NaN | NaN | exception | No set_candidate! method defined for BlackBoxOptim.RandomSearcher{BlackBoxOptim.ContinuousRectSearchSpace} |
| optimization | BBO_random_search | NaN | NaN | exception | No set_candidate! method defined for BlackBoxOptim.RandomSearcher{BlackBoxOptim.ContinuousRectSearchSpace} |

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| NLopt LD_LBFGS | nlopt | local optimization solvers disabled on GlobalOptimization profile |
| BFGS | optim | local optimization solvers disabled on GlobalOptimization profile |
| LBFGS | optim | local optimization solvers disabled on GlobalOptimization profile |
| NelderMead | optim | local optimization solvers disabled on GlobalOptimization profile |
| Adam | optimisers | local optimization solvers disabled on GlobalOptimization profile |
| NLopt AUGLAG (LD_LBFGS) | nlopt | local optimization solvers disabled on GlobalOptimization profile |
| NLopt LD_SLSQP | nlopt | local optimization solvers disabled on GlobalOptimization profile |
| NLopt LN_BOBYQA | nlopt | local optimization solvers disabled on GlobalOptimization profile |
| ConjugateGradient | optim | local optimization solvers disabled on GlobalOptimization profile |
| IPNewton | optim | local optimization solvers disabled on GlobalOptimization profile |
| Newton | optim | local optimization solvers disabled on GlobalOptimization profile |
| NewtonTrustRegion | optim | local optimization solvers disabled on GlobalOptimization profile |
| SimulatedAnnealing | optim | algorithm does not support box bounds (lb/ub) |
| AdamW | optimisers | local optimization solvers disabled on GlobalOptimization profile |
| RMSProp | optimisers | local optimization solvers disabled on GlobalOptimization profile |
| KrylovTrustRegion | optim | local optimization solvers disabled on GlobalOptimization profile |






## Constrained `IPNewton` Examples

Derivative-based interior-point solves with nonlinear and box constraints.

```julia
cons = (res, x, p) -> res .= [x[1]^2 + x[2]^2]
optf_cons = OptimizationFunction(rosenbrock, Optimization.AutoForwardDiff(); cons = cons)

prob_cons = OptimizationProblem(optf_cons, x0, _p, lcons = [-Inf], ucons = [Inf])
@btime sol = solve(prob_cons, IPNewton()) # -Inf < x[1]^2 + x[2]^2 < Inf
```

```
182.667 μs (8326 allocations: 369.44 KiB)
retcode: Success
u: 2-element Vector{Float64}:
 0.9999999992619217
 0.9999999985003628
```



```julia
prob_cons = OptimizationProblem(optf_cons, x0, _p, lcons = [-5.0], ucons = [10.0])
@btime sol = solve(prob_cons, IPNewton()) # -5.0 < x[1]^2 + x[2]^2 < 10.0
```

```
204.128 μs (9589 allocations: 425.64 KiB)
retcode: Success
u: 2-element Vector{Float64}:
 0.9999999992669327
 0.9999999985109471
```



```julia
prob_cons = OptimizationProblem(optf_cons, x0, _p, lcons = [-Inf], ucons = [Inf],
    lb = [-500.0, -500.0], ub = [50.0, 50.0])
@btime sol = solve(prob_cons, IPNewton())
```

```
200.271 μs (8640 allocations: 393.80 KiB)
retcode: Success
u: 2-element Vector{Float64}:
 0.9999999992541948
 0.9999999984843432
```



```julia
prob_cons = OptimizationProblem(optf_cons, x0, _p, lcons = [0.5], ucons = [0.5],
    lb = [-500.0, -500.0], ub = [50.0, 50.0])
@btime sol = solve(prob_cons, IPNewton()) # x[1]^2 + x[2]^2 ≈ 0.5
```

```
300.291 μs (13504 allocations: 578.20 KiB)
retcode: Success
u: 2-element Vector{Float64}:
 0.6054802051930538
 0.3652310516910871
```



```julia
prob_cons = OptimizationProblem(optf_cons, x0, _p, lcons = [-Inf], ucons = [0.25^2])
@btime sol = solve(prob_cons, IPNewton()) # -Inf < x[1]^2 + x[2]^2 <= 0.25^2
```

```
179.241 μs (8542 allocations: 374.02 KiB)
retcode: Success
u: 2-element Vector{Float64}:
 0.24327905408863862
 0.05757865786675858
```



```julia
function con2_c(res, x, p)
    res .= [x[1]^2 + x[2]^2, x[2] * sin(x[1]) - x[1]]
end

optf_cons2 = OptimizationFunction(rosenbrock, Optimization.AutoForwardDiff(); cons = con2_c)
prob_cons2 = OptimizationProblem(optf_cons2, x0, _p, lcons = [-Inf, -Inf], ucons = [Inf, Inf])
@btime sol = solve(prob_cons2, IPNewton())
```

```
201.824 μs (8416 allocations: 402.42 KiB)
retcode: Success
u: 2-element Vector{Float64}:
 0.9999999992619217
 0.9999999985003628
```





## SimpleBFGS vs. Optim BFGS

Both solvers use the unconstrained Rosenbrock objective above, `Vector{Float64}` inputs,
the same parameters, `AutoForwardDiff()`, and a 1,000-iteration budget. The analytic
minimum is zero at `(1, 1)` because both squared terms vanish there. We set the
absolute gradient infinity-norm tolerance to `tol` via `abstol` for SimpleBFGS and
`g_abstol` for Optim BFGS. Optim's step and objective change tolerances are disabled.
A run meets the common target when the final objective error and gradient infinity
norm are both at most `tol`. The accuracy table reports this check alongside the solver's return code.

The reference run used Julia 1.12.7 with single-threaded ILP64 OpenBLAS 0.3.29
(ZEN kernel). The OpenBLAS kernel can affect timing, SimpleBFGS iteration counts,
and whether SimpleBFGS reaches the target.

The timing is the median over warmed `solve` calls, with a fresh starting vector prepared
outside each sample. Allocation counts and bytes come from the same BenchmarkTools trial.
A separate solve counts every call to the objective, including calls on ForwardDiff dual
inputs. Each dual call evaluates the full two-variable gradient and contributes to both
counts. The final accuracy check runs separately. SimpleBFGS uses SimpleBroyden without
a line search, with one initial gradient evaluation and one per iteration. Its iteration
count comes from those calls.
Optim BFGS uses its default line search and supplies its own iteration count.
[SimpleBFGS implementation](https://github.com/SciML/Optimization.jl/blob/SimpleOptimization-v2.0.2/lib/SimpleOptimization/src/SimpleOptimization.jl)
[SimpleBroyden implementation](https://github.com/SciML/NonlinearSolve.jl/blob/SimpleNonlinearSolve-v2.14.6/lib/SimpleNonlinearSolve/src/broyden.jl)

```julia
using SimpleOptimization: SimpleBFGS
using Printf: @printf, @sprintf

function measure_rosenbrock_bfgs(start, p, solver, options, tol, minimum_value)
    maxiters = 1000
    ad = Optimization.AutoForwardDiff()
    prob = OptimizationProblem(OptimizationFunction(rosenbrock, ad), copy(start), p)
    sol = solve(prob, solver; maxiters, options...)
    trial = @benchmark solve(sample_prob, $solver; maxiters = $maxiters, $options...) setup = (
        sample_prob = remake($prob; u0 = copy($start))
    ) evals = 1 seconds = 0.25
    timing = BenchmarkTools.median(trial)

    objective_evals, gradient_evals = Ref(0), Ref(0)
    function counted_objective(x, p)
        objective_evals[] += 1
        if eltype(x) <: ForwardDiff.Dual
            gradient_evals[] += 1
        end
        return rosenbrock(x, p)
    end
    counted_f = OptimizationFunction(counted_objective, ad)
    counted_prob = OptimizationProblem(counted_f, copy(start), p)
    counted_sol = solve(counted_prob, solver; maxiters, options...)
    @assert isequal(sol.u, counted_sol.u) && sol.retcode == counted_sol.retcode

    iterations = solver isa SimpleBFGS ? gradient_evals[] - 1 : sol.stats.iterations
    value = rosenbrock(sol.u, p)
    gradient_norm = maximum(abs, ForwardDiff.gradient(x -> rosenbrock(x, p), sol.u))
    return (;
        start = Tuple(start), tol, solver = nameof(typeof(solver)), sol.retcode,
        meets_target = abs(value - minimum_value) <= tol && gradient_norm <= tol,
        iterations, objective_evals = objective_evals[], gradient_evals = gradient_evals[],
        value, gradient_norm, time_us = timing.time / 1000, timing.allocs, timing.memory,
    )
end

rosenbrock_minimizer = [1.0, 1.0]
rosenbrock_minimum = 0.0
@assert rosenbrock(rosenbrock_minimizer, _p) == rosenbrock_minimum

bfgs_starts = (x0, [-1.2, 1.0], [0.8, 0.64], [1.2, 1.2])
bfgs_cases = [(; start, tol) for start in bfgs_starts for tol in (1.0e-6, 1.0e-10)]
bfgs_results = [
    measure_rosenbrock_bfgs(start, _p, solver, options, tol, rosenbrock_minimum)
        for (; start, tol) in bfgs_cases for (solver, options) in (
            (SimpleBFGS(), (; abstol = tol)),
            (Optim.BFGS(), (; g_abstol = tol, x_abstol = NaN, x_reltol = NaN, f_abstol = NaN, f_reltol = NaN)),
        )
]

@printf(
    "%11s %6s %10s %8s %4s %10s %10s\n",
    "Start", "Target", "Solver", "Retcode", "Met?", "f(x)", "‖∇f‖∞"
)
for row in bfgs_results
    @printf(
        "%11s %6.0e %10s %8s %4s %10.3e %10.3e\n",
        string(row.start), row.tol, row.solver, row.retcode, row.meets_target ? "yes" : "no",
        row.value, row.gradient_norm
    )
end

println()
@printf(
    "%11s %6s %10s %5s %6s %7s %9s %6s %6s\n",
    "Start", "Target", "Solver", "Iters", "f eval", "∇f eval", "Median μs", "Allocs", "Bytes"
)
for row in bfgs_results
    @printf(
        "%11s %6.0e %10s %5d %6d %7d %9.3f %6d %6d\n",
        string(row.start), row.tol, row.solver, row.iterations, row.objective_evals, row.gradient_evals,
        row.time_us, row.allocs, row.memory
    )
end
```

```
      Start Target     Solver  Retcode Met?       f(x)      ‖∇f‖∞
 (0.0, 0.0)  1e-06 SimpleBFGS  Success  yes  9.912e-16  6.789e-08
 (0.0, 0.0)  1e-06       BFGS  Success  yes  1.127e-16  2.927e-07
 (0.0, 0.0)  1e-10 SimpleBFGS  Success  yes  8.702e-26  6.788e-13
 (0.0, 0.0)  1e-10       BFGS  Success  yes  8.777e-27  2.720e-12
(-1.2, 1.0)  1e-06 SimpleBFGS  Success  yes  7.146e-16  6.286e-08
(-1.2, 1.0)  1e-06       BFGS  Success  yes  5.438e-19  2.346e-08
(-1.2, 1.0)  1e-10 SimpleBFGS  Success  yes  2.865e-26  5.160e-13
(-1.2, 1.0)  1e-10       BFGS  Success  yes  5.374e-30  8.749e-14
(0.8, 0.64)  1e-06 SimpleBFGS  Success  yes  2.363e-16  3.607e-08
(0.8, 0.64)  1e-06       BFGS  Success  yes  9.973e-21  1.801e-09
(0.8, 0.64)  1e-10 SimpleBFGS  Success  yes  1.647e-24  2.922e-12
(0.8, 0.64)  1e-10       BFGS  Success  yes  2.569e-29  1.728e-13
 (1.2, 1.2)  1e-06 SimpleBFGS  Success  yes  1.433e-14  2.624e-07
 (1.2, 1.2)  1e-06       BFGS  Success  yes  1.545e-18  2.652e-09
 (1.2, 1.2)  1e-10 SimpleBFGS  Success  yes  1.972e-31  8.882e-16
 (1.2, 1.2)  1e-10       BFGS  Success  yes  2.444e-28  6.251e-13

      Start Target     Solver Iters f eval ∇f eval Median μs Allocs  Bytes
 (0.0, 0.0)  1e-06 SimpleBFGS   894    896     895   387.797  11752 392288
 (0.0, 0.0)  1e-06       BFGS    20     33      33    18.044    448  24432
 (0.0, 0.0)  1e-10 SimpleBFGS   897    899     898   384.305  11791 393584
 (0.0, 0.0)  1e-10       BFGS    22     35      35    18.565    474  25360
(-1.2, 1.0)  1e-06 SimpleBFGS   205    207     206    94.600   2795  94640
(-1.2, 1.0)  1e-06       BFGS    40     56      56    26.530    715  33712
(-1.2, 1.0)  1e-10 SimpleBFGS   208    210     209    97.245   2834  95936
(-1.2, 1.0)  1e-10       BFGS    41     57      57    27.271    728  34176
(0.8, 0.64)  1e-06 SimpleBFGS   485    487     486   213.135   6435 215600
(0.8, 0.64)  1e-06       BFGS    13     17      17    15.029    310  19600
(0.8, 0.64)  1e-10 SimpleBFGS   487    489     488   214.052   6461 216464
(0.8, 0.64)  1e-10       BFGS    14     18      18    15.649    323  20064
 (1.2, 1.2)  1e-06 SimpleBFGS    20     22      21    20.629    390  14720
 (1.2, 1.2)  1e-06       BFGS    15     19      19    15.740    337  20576
 (1.2, 1.2)  1e-10 SimpleBFGS    23     25      24    21.862    429  16016
 (1.2, 1.2)  1e-10       BFGS    17     21      21    16.331    363  21504
```





The plot includes timings for every returned solve. Use the target check and return
code in the accuracy table to interpret the cost of runs that stalled or missed the target.

```julia
using Plots: Plots, scatter, scatter!

case_positions = 1:length(bfgs_cases)
case_labels = [@sprintf("%s\n%.0e", string(Tuple(start)), tol) for (; start, tol) in bfgs_cases]
time_plot = scatter(;
    xticks = (case_positions, case_labels), xlabel = "Starting point and tolerance",
    ylabel = "Median solve time (μs)", yscale = :log10, size = (820, 380), legend = :topright,
    left_margin = 5Plots.mm, bottom_margin = 5Plots.mm,
)
for (solver, offset, marker) in ((:SimpleBFGS, -0.08, :circle), (:BFGS, 0.08, :diamond))
    times = [row.time_us for row in bfgs_results if row.solver == solver]
    scatter!(time_plot, case_positions .+ offset, times; label = string(solver), markershape = marker)
end
time_plot
```

![](figures/2drosenbrock_13_1.png)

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
SciMLBenchmarks.weave_file("benchmarks/Optimization","2drosenbrock.jmd")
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
  [961ee093] ModelingToolkit v11.49.0
  [7f7a1694] Optimization v5.9.2
⌃ [3e6eede4] OptimizationBBO v0.4.17
  [bd407f91] OptimizationCMAEvolutionStrategy v0.3.18
  [cb963754] OptimizationEvolutionary v0.4.19
  [4e6fcdb7] OptimizationNLopt v0.3.23
⌃ [36348300] OptimizationOptimJL v0.4.26
  [42dfb2eb] OptimizationOptimisers v0.3.29
  [91a5bcdd] Plots v1.41.11
  [b3e5b1b7] SciMLBenchmarkTools v1.0.0 `https://github.com/SciML/SciMLBenchmarkTools.jl#d6de373`
  [31c91b34] SciMLBenchmarks v0.2.3
  [510db2f7] SimpleOptimization v2.0.4
⌃ [e88e6eb3] Zygote v0.7.22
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
⌃ [70df07ce] BracketingNonlinearSolve v1.15.1
  [fa961155] CEnum v1.0.0
  [8d3b24bd] CMAEvolutionStrategy v0.2.6
  [082447d4] ChainRules v1.74.15
  [d360d2e6] ChainRulesCore v1.27.0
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
  [2569d6c7] ConcreteStructs v0.2.9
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
  [f151be2c] EnzymeCore v0.8.30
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
  [7869d1d1] IRTools v0.4.25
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
  [ba0b0d4f] Krylov v0.10.13
⌃ [2faa5264] LHLFactorization v2.5.0
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.18
  [21706172] LazyJLLWrappers v1.2.7
  [1d6d02ad] LeftChildRightSiblingTrees v0.3.0
  [87fe0de2] LineSearch v0.1.22
  [d3d80556] LineSearches v7.8.2
⌃ [7ed4a6bd] LinearSolve v5.22.0
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [1914dd2f] MacroTools v0.5.17
  [a3da1e36] MatchMaker v1.3.3
  [bb5d69b7] MaybeInplace v0.1.9
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
  [961ee093] ModelingToolkit v11.49.0
⌃ [7771a370] ModelingToolkitBase v1.85.2
  [6bb917b9] ModelingToolkitTearing v1.20.10
  [2e0e35c7] Moshi v0.3.13
  [46d2c3a1] MuladdMacro v0.2.8
  [102ac46a] MultivariatePolynomials v0.6.7
  [ffc61752] Mustache v1.1.0
  [d8a4904e] MutableArithmetics v1.9.5
  [d41bc354] NLSolversBase v8.0.1
  [76087f3c] NLopt v1.3.0
  [77ba4419] NaNMath v1.2.0
⌃ [be0214bd] NonlinearSolveBase v2.58.1
  [5959db7a] NonlinearSolveFirstOrder v2.11.2
  [6fe1bfb0] OffsetArrays v1.18.0
  [429524aa] Optim v2.3.2
  [3bd65402] Optimisers v0.4.14
  [7f7a1694] Optimization v5.9.2
⌃ [3e6eede4] OptimizationBBO v0.4.17
  [bca83a33] OptimizationBase v5.10.5
  [bd407f91] OptimizationCMAEvolutionStrategy v0.3.18
  [cb963754] OptimizationEvolutionary v0.4.19
  [4e6fcdb7] OptimizationNLopt v0.3.23
⌃ [36348300] OptimizationOptimJL v0.4.26
  [42dfb2eb] OptimizationOptimisers v0.3.29
  [bac558e1] OrderedCollections v2.0.3
⌃ [bbf590c4] OrdinaryDiffEqCore v4.23.1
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
⌃ [0c0d3e7f] PureKLU v1.7.2
  [1fd47b50] QuadGK v2.11.3
  [a3311ec8] ReactantCore v0.1.28
  [988b38a3] ReadOnlyArrays v0.2.0
  [795d4caa] ReadOnlyDicts v1.0.1
  [c1ae055f] RealDot v0.1.0
  [3cdcf5f2] RecipesBase v1.4.0
  [01d81517] RecipesPipeline v0.6.12
  [731186ca] RecursiveArrayTools v4.7.0
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
  [9fe22ead] RespecializeParams v1.3.1
  [79098fc4] Rmath v0.9.0
  [f2b01f46] Roots v3.0.18
  [7e49a35a] RuntimeGeneratedFunctions v0.5.28
⌃ [9dfe8606] SCCNonlinearSolve v1.17.0
⌃ [0bca4576] SciMLBase v3.63.0
  [b3e5b1b7] SciMLBenchmarkTools v1.0.0 `https://github.com/SciML/SciMLBenchmarkTools.jl#d6de373`
  [31c91b34] SciMLBenchmarks v0.2.3
  [19f34311] SciMLJacobianOperators v0.1.21
  [a6db7da4] SciMLLogging v2.1.1
⌃ [c0aeaf25] SciMLOperators v1.30.7
  [431bcebd] SciMLPublic v1.3.1
  [53ae85a6] SciMLStructures v1.10.7
  [7e506255] ScopedValues v1.6.2
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [992d4aef] Showoff v1.1.1
  [727e6d20] SimpleNonlinearSolve v2.15.1
  [510db2f7] SimpleOptimization v2.0.4
  [699a6c99] SimpleTraits v0.9.6
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
  [a57abbd0] SparseColumnPivotedQR v2.2.1
  [9f842d2f] SparseConnectivityTracer v1.2.5
  [dc90abb0] SparseInverseSubset v0.1.3
  [0a514795] SparseMatrixColorings v0.4.30
  [276daf66] SpecialFunctions v2.9.2
⌅ [d9f839d0] SpecializedDeepcopy v0.2.2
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
  [2efcf032] SymbolicIndexingInterface v0.3.58
⌃ [19f23fe9] SymbolicLimits v1.3.2
⌃ [d1185830] SymbolicUtils v4.58.1
⌃ [0c5d862f] Symbolics v7.53.6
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
⌃ [e88e6eb3] Zygote v0.7.22
  [700de1a5] ZygoteRules v0.2.8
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
  [079eb43e] NLopt_jll v2.11.0+0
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

