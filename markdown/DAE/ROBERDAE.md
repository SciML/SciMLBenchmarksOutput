---
author: "Chris Rackauckas"
title: "ROBER Differential-Algebraic Equation (DAE) Work-Precision Diagrams"
---
```julia
using OrdinaryDiffEq, DiffEqDevTools, Sundials, ModelingToolkit, ODEInterfaceDiffEq,
      Plots, DASSL, DASKR, SciMLLogging
using OrdinaryDiffEqBDF, OrdinaryDiffEqFIRK, OrdinaryDiffEqRosenbrock, OrdinaryDiffEqSDIRK
using LinearAlgebra, PETScDiffEq
using ModelingToolkit: t_nounits as t, D_nounits as D

@variables y₁(t)=1.0 y₂(t)=0.0 y₃(t)=0.0
@parameters k₁=0.04 k₂=3e7 k₃=1e4

eqs = [D(y₁) ~ -k₁*y₁ + k₃*y₂*y₃
       D(y₂) ~ k₁*y₁ - k₃*y₂*y₃ - k₂*y₂^2
       0 ~ y₁ + y₂ + y₃ - 1]
@mtkcompile sys = System(eqs, t)
mtkprob = ODEProblem(sys, [], (0.0, 1e5))
daeprob = DAEProblem(sys, [D(y₁)=>-0.04,
        D(y₂)=>0.04], (0.0, 1e5))
odaeprob = ODEProblem(sys, [], (0.0, 1e5))

ref_sol = solve(daeprob, IDA(), abstol = 1/10^14, reltol = 1/10^14);
ode_ref_sol = solve(odaeprob, CVODE_BDF(), abstol = 1/10^14, reltol = 1/10^14);

function rober(du, u, p, t)
    y₁, y₂, y₃ = u
    k₁, k₂, k₃ = p
    du[1] = -k₁ * y₁ + k₃ * y₂ * y₃
    du[2] = k₁ * y₁ - k₃ * y₂ * y₃ - k₂ * y₂^2
    du[3] = y₁ + y₂ + y₃ - 1
    nothing
end
M = [1.0 0 0
     0 1.0 0
     0 0 0]
mmf = ODEFunction(rober, mass_matrix = M)
mmprob = ODEProblem(mmf, [1.0, 0.0, 0.0], (0.0, 1e5), (0.04, 3e7, 1e4))
mm_refsol = solve(mmprob, Rodas5(), reltol = 1e-12, abstol = 1e-12)
```

```
retcode: Success
Interpolation: specialized 4th (Rodas6P = 5th) order "free" stiffness-aware
 interpolation
t: 877-element Vector{Float64}:
      0.0
      1.0e-6
      1.2069895246908155e-5
      3.4643167545668013e-5
      6.232065774338486e-5
      9.577088601235121e-5
      0.00013392571009580867
      0.00017659207939437922
      0.0002230117195624273
      0.0002729137908589267
      ⋮
  89289.71962712149
  90690.46979629967
  92115.75927831988
  93566.1513750151
  95042.0668839896
  96544.09903695209
  98072.71016129281
  99628.46550715141
 100000.0
u: 877-element Vector{Vector{Float64}}:
 [1.0, 0.0, 0.0]
 [0.9999999600000008, 3.9999983200008075e-8, 1.60582664436107e-14]
 [0.9999995172043067, 4.827675613721354e-7, 2.8132016259682304e-11]
 [0.9999986142742582, 1.3850608938938207e-6, 6.6484795426026e-10]
 [0.9999975071767985, 2.488957695079435e-6, 3.865506515191407e-9]
 [0.9999961691719073, 3.816835070213813e-6, 1.3993022534426609e-8]
 [0.9999946429859994, 5.3189085135787555e-6, 3.810548701917888e-8]
 [0.9999929363419874, 6.9768459961398064e-6, 8.681201651898768e-8]
 [0.999991079571689, 8.747104927218818e-6, 1.733233838167102e-7]
 [0.9999890835098013, 1.0602480027394827e-5, 3.1401017133268185e-7]
 ⋮
 [0.019749013087436856, 8.056771837480457e-8, 0.9802509063448447]
 [0.019480027970405996, 7.944884768949967e-8, 0.9805198925807463]
 [0.01921389017566002, 7.834241690841409e-8, 0.9807860314819231]
 [0.018950566412440462, 7.724826824418889e-8, 0.9810493563392914]
 [0.018690051627867754, 7.616636167306905e-8, 0.9813098722057706]
 [0.018432311952789677, 7.509653786332928e-8, 0.9815676129506725]
 [0.018177338545549496, 7.403874180149033e-8, 0.9818225874157087]
 [0.01792510688050578, 7.299285375114651e-8, 0.9820748201266405]
 [0.017865921142271667, 7.2747514685077e-8, 0.9821340061102136]
```



```julia
plot(ode_ref_sol, idxs = [y₁, y₂, y₃])
```

![](figures/ROBERDAE_2_1.png)



The benchmark suite is generated automatically via `DiffEqDevTools.autobenchmark`
with the `DAE` profile, pairing the 3-variable singular mass-matrix `ODEProblem`
(`mmprob`) with the fully implicit `DAEProblem` (`daeprob`) and discovering loaded
solvers from `SciMLBase.alg_spec` metadata.

DASKR prints `DASKR-- AT CURRENT T (=R1) 500 STEPS … TAKEN ON THIS CALL
BEFORE REACHING TOUT` during the low-tolerance sweep below.
DDASKR returns to its Julia wrapper every 500 internal steps
(`IDID = -1`); the DASKR.jl version used here ends the solve at that point
instead of continuing, so every DASKR solve that needs more than 500 steps
returns `MaxIters` with only the initial point saved and contributes no
point to the diagram.
[SciML/DASKR.jl#122](https://github.com/SciML/DASKR.jl/pull/122) is a
draft fix.

```julia
abstols = 1.0 ./ 10.0 .^ (5:12)
reltols = 1.0 ./ 10.0 .^ (1:8)

profile = DAE(
    coverage = :comprehensive,
    outputs = (:endpoint, :dense),
    external = :available,
    reference_ids = (:rodas5p, :fbdf, :nordsieckbdf, :dfbdf, :dnordsieckbdf, :ida),
    abstols = abstols,
    reltols = reltols,
    numruns = 10,
    maxiters = Int(1e5),
    timeout = 60.0,
)
report = autobenchmark(
    mmprob, profile;
    dae_prob = daeprob,
    reference = [mm_refsol, ref_sol],
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "ROBERDAE",
    verbose = SciMLLogging.None(),
)
```

```
DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.2669301541542D+05
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.2669301541542D+05
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.2669301541542D+05
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.2669301541542D+05
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.2669301541542D+05
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.2669301541542D+05
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.2669301541542D+05
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.2669301541542D+05
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.2669301541542D+05
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.2669301541542D+05
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.2669301541542D+05
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.2669301541542D+05
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.7523278738633D+03
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.7523278738633D+03
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.7523278738633D+03
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.7523278738633D+03
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.7523278738633D+03
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.7523278738633D+03
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.7523278738633D+03
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.7523278738633D+03
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.7523278738633D+03
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.7523278738633D+03
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.7523278738633D+03
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.7523278738633D+03
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.2265684536005D+03
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.5943024262237D+04
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.2265684536005D+03
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.5943024262237D+04
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.2265684536005D+03
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.5943024262237D+04
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.2265684536005D+03
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.5943024262237D+04
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.2265684536005D+03
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.5943024262237D+04
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.2265684536005D+03
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.5943024262237D+04
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.2265684536005D+03
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.5943024262237D+04
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.2265684536005D+03
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.5943024262237D+04
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.2265684536005D+03
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.5943024262237D+04
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.2265684536005D+03
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.5943024262237D+04
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.2265684536005D+03
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.5943024262237D+04
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.2265684536005D+03
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.5943024262237D+04
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
BenchmarkReport("ROBERDAE", lanes=[:endpoint, :dense_output], failures=20, 
skipped=6, fingerprint=1e8906ab4e48...)
  :endpoint -> 28 series (default :final)
  :dense_output -> 23 series (default :L2)
```





## Endpoint Work-Precision

```julia
for view in plot_views(report; lanes = (:endpoint,))
    display(plot(view))
end
```

![](figures/ROBERDAE_4_1.png)
![](figures/ROBERDAE_4_2.png)
![](figures/ROBERDAE_4_3.png)
![](figures/ROBERDAE_4_4.png)
![](figures/ROBERDAE_4_5.png)
![](figures/ROBERDAE_4_6.png)
![](figures/ROBERDAE_4_7.png)
![](figures/ROBERDAE_4_8.png)



## Dense Interpolation Work-Precision

Continuous $L^2$ error tests each solver interpolant over the integration
interval.

```julia
for view in plot_views(report; lanes = (:dense_output,))
    display(plot(view))
end
```

![](figures/ROBERDAE_5_1.png)
![](figures/ROBERDAE_5_2.png)
![](figures/ROBERDAE_5_3.png)
![](figures/ROBERDAE_5_4.png)
![](figures/ROBERDAE_5_5.png)
![](figures/ROBERDAE_5_6.png)
![](figures/ROBERDAE_5_7.png)
![](figures/ROBERDAE_5_8.png)



## Summary

```julia
Base.Text(report_summary_markdown(report; error_floor = 1e-13))
```

# Benchmark Report: ROBERDAE

## Lane: `:endpoint` (`:final`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| radau | 8/8 | 2.56e-11 | 8.12e-05 | order_13, adaptive, firk, odeinterface, stiff, reference, external, mass_matrix |
| FBDF | 8/8 | 2.16e-10 | 5.06e-05 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, reference, mass_matrix |
| RadauIIA5 | 8/8 | 9.29e-11 | 4.55e-05 | order_5, adaptive, implicit, ordinarydiffeq, firk, stiff, recommended, mass_matrix |
| Rodas5P | 8/8 | 1.69e-11 | 4.44e-05 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, reference, mass_matrix |
| Rosenbrock23 | 8/8 | 1.72e-08 | 1.91e-05 | order_2, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, reference, mass_matrix |
| TRBDF2 | 8/8 | 5.47e-09 | 6.82e-05 | order_2, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, reference, mass_matrix |
| rodas | 8/8 | 7.6e-10 | 5.03e-05 | order_4, adaptive, rosenbrock, odeinterface, stiff, external, mass_matrix |
| KenCarp4 | 8/8 | 7.2e-11 | 8.26e-05 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| QNDF | 8/8 | 1.95e-09 | 5.4e-05 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, mass_matrix |
| Rodas4P | 8/8 | 7.17e-12 | 3.43e-05 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| seulex | 8/8 | 1.11e-10 | 5.37e-05 | order_12, adaptive, extrapolation, odeinterface, stiff, external, mass_matrix |
| KenCarp3 | 8/8 | 5.89e-10 | 5.61e-05 | order_3, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| KenCarp47 | 8/8 | 1.07e-10 | 8.1e-05 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| Kvaerno4 | 7/8 | 2.84e-10 | 0.000265 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, mass_matrix |
| Kvaerno5 | 8/8 | 1.95e-10 | 0.000123 | order_5, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, mass_matrix |
| NordsieckBDF | 8/8 | 4.95e-10 | 3.75e-05 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, reference, mass_matrix |
| RadauIIA3 | 8/8 | 1.05e-12 | 0.000107 | order_3, adaptive, implicit, ordinarydiffeq, firk, stiff, mass_matrix |
| RadauIIA9 | 8/8 | 1.61e-12 | 7.11e-05 | order_9, adaptive, implicit, ordinarydiffeq, firk, stiff, mass_matrix |
| Rodas4 | 8/8 | 1.01e-12 | 3.63e-05 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| Rodas5 | 8/8 | 2.44e-11 | 4.48e-05 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| SDIRK2 | 7/8 | 5.33e-10 | 0.00093 | order_2, adaptive, implicit, ordinarydiffeq, sdirk, stiff, mass_matrix |
| DFBDF | 8/8 | 2.87e-11 | 8.36e-05 | order_1, adaptive, dae, implicit, ordinarydiffeq, bdf, multistep, recommended, reference, dae_residual |
| DABDF2 | 1/8 | 0.00289 | 4.93e-05 | order_2, adaptive, dae, implicit, ordinarydiffeq, bdf, multistep, dae_residual |
| DImplicitEuler | 7/8 | 2.01e-06 | 4.47e-05 | order_1, adaptive, dae, implicit, ordinarydiffeq, bdf, multistep, dae_residual |
| DNordsieckBDF | 8/8 | 1.48e-09 | 4.56e-05 | order_1, adaptive, dae, implicit, ordinarydiffeq, bdf, multistep, reference, dae_residual |
| IDA | 8/8 | 2.25e-09 | 9.07e-05 | order_5, adaptive, bdf, sundials, dae, reference, external, dae_residual |
| DASKR | 8/8 | 3.27e-10 | 0.000116 | adaptive, bdf, daskr, dae, external, dae_residual |
| DASSL | 8/8 | 3.61e-11 | 0.000117 | adaptive, bdf, dassl, dae, external, dae_residual |

## Lane: `:dense_output` (`:L2`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| radau | 8/8 | 0.00013 | 0.000178 | order_13, adaptive, firk, odeinterface, stiff, reference, external, mass_matrix |
| FBDF | 8/8 | 7.71e-10 | 5.82e-05 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, reference, mass_matrix |
| RadauIIA5 | 8/8 | 2.41e-09 | 4.62e-05 | order_5, adaptive, implicit, ordinarydiffeq, firk, stiff, recommended, mass_matrix |
| Rodas5P | 8/8 | 2.16e-10 | 4.73e-05 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, reference, mass_matrix |
| Rosenbrock23 | 8/8 | 3.09e-08 | 2.02e-05 | order_2, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, reference, mass_matrix |
| TRBDF2 | 8/8 | 5.29e-08 | 7.08e-05 | order_2, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, reference, mass_matrix |
| KenCarp4 | 8/8 | 1.34e-06 | 8.54e-05 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| QNDF | 8/8 | 5.52e-09 | 5.56e-05 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, mass_matrix |
| Rodas4P | 8/8 | 2.97e-11 | 3.73e-05 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| KenCarp3 | 8/8 | 3.89e-08 | 5.72e-05 | order_3, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| KenCarp47 | 8/8 | 2.63e-06 | 8.06e-05 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| Kvaerno4 | 7/8 | 2.69e-07 | 0.00027 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, mass_matrix |
| Kvaerno5 | 8/8 | 4.63e-06 | 0.000125 | order_5, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, mass_matrix |
| NordsieckBDF | 8/8 | 4.57e-09 | 4.07e-05 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, reference, mass_matrix |
| RadauIIA3 | 8/8 | 1.23e-12 | 0.000111 | order_3, adaptive, implicit, ordinarydiffeq, firk, stiff, mass_matrix |
| RadauIIA9 | 8/8 | 1.75e-09 | 7.22e-05 | order_9, adaptive, implicit, ordinarydiffeq, firk, stiff, mass_matrix |
| Rodas4 | 8/8 | 1.26e-10 | 3.78e-05 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| Rodas5 | 8/8 | 6.57e-11 | 4.52e-05 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| SDIRK2 | 7/8 | 2.04e-08 | 0.000944 | order_2, adaptive, implicit, ordinarydiffeq, sdirk, stiff, mass_matrix |
| DFBDF | 8/8 | 2.22e-10 | 8.93e-05 | order_1, adaptive, dae, implicit, ordinarydiffeq, bdf, multistep, recommended, reference, dae_residual |
| DABDF2 | 1/8 | 69.8 | 5.35e-05 | order_2, adaptive, dae, implicit, ordinarydiffeq, bdf, multistep, dae_residual |
| DImplicitEuler | 7/8 | 8.33e-06 | 4.68e-05 | order_1, adaptive, dae, implicit, ordinarydiffeq, bdf, multistep, dae_residual |
| DNordsieckBDF | 8/8 | 3.69e-09 | 5.35e-05 | order_1, adaptive, dae, implicit, ordinarydiffeq, bdf, multistep, reference, dae_residual |

## Failures and Timeouts

| Lane | Algorithm | abstol | reltol | Status | Detail |
|:--|:--|--:|--:|:--|:--|
| endpoint | Kvaerno4 | 1e-05 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 1e-12 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | DABDF2 | 1e-06 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | DABDF2 | 1e-07 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | DABDF2 | 1e-08 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | DABDF2 | 1e-09 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | DABDF2 | 1e-10 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | DABDF2 | 1e-11 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | DABDF2 | 1e-12 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | DImplicitEuler | 1e-12 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| dense_output | Kvaerno4 | 1e-05 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 1e-12 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | DABDF2 | 1e-06 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | DABDF2 | 1e-07 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | DABDF2 | 1e-08 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | DABDF2 | 1e-09 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | DABDF2 | 1e-10 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | DABDF2 | 1e-11 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | DABDF2 | 1e-12 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | DImplicitEuler | 1e-12 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| rodas | odeinterface | dense_output lane skipped: specification marks supports_dense = false |
| seulex | odeinterface | dense_output lane skipped: specification marks supports_dense = false |
| Rosenbrock32 | ordinarydiffeq | Rosenbrock32 does not support singular mass matrices (DAEs) |
| IDA | sundials | dense_output lane skipped: specification marks supports_dense = false |
| DASKR | daskr | dense_output lane skipped: specification marks supports_dense = false |
| DASSL | dassl | dense_output lane skipped: specification marks supports_dense = false |






## PETScDiffEq

The next diagram adds [PETScDiffEq.jl](https://github.com/SciML/PETScDiffEq.jl), which calls
the time integrators of [PETSc's TS](https://petsc.org/release/manual/ts/). `TSDAE` is PETSc's
BDF at order 5 on the residual form, `TSImplicit` the same BDF on the mass-matrix form, and
`TSRosW` PETSc's Rosenbrock-W `"ra34pw2"`, which shares its coefficients with `ROS34PW2`.
At `abstol = 1e-5`, `reltol = 1e-1` both PETSc BDF solves stop with `Unstable` before
``t = 0.01``, so this diagram starts one step tighter.

```julia
petsc_probs = [daeprob, mmprob]
petsc_refs = [ref_sol, mm_refsol]
petsc_abstols = 1.0 ./ 10.0 .^ (6:8)
petsc_reltols = 1.0 ./ 10.0 .^ (2:4)
petsc_setups = [Dict(:prob_choice => 1, :alg=>TSDAE("bdf"; order = 5)),
    Dict(:prob_choice => 1, :alg=>DFBDF()),
    Dict(:prob_choice => 1, :alg=>DNordsieckBDF()),
    Dict(:prob_choice => 1, :alg=>IDA()),
    Dict(:prob_choice => 2, :alg=>TSImplicit("bdf"; order = 5)),
    Dict(:prob_choice => 2, :alg=>FBDF()),
    Dict(:prob_choice => 2, :alg=>NordsieckBDF()),
    Dict(:prob_choice => 2, :alg=>TSRosW("ra34pw2")),
    Dict(:prob_choice => 2, :alg=>ROS34PW2()),
    Dict(:prob_choice => 2, :alg=>Rodas5P())
]
wp = WorkPrecisionSet(petsc_probs, petsc_abstols, petsc_reltols, petsc_setups;
    save_everystep = false, appxsol = petsc_refs, maxiters = Int(1e5), numruns = 10)
plot(wp)
```

![](figures/ROBERDAE_7_1.png)



Total solve times over a very short span, which include setting up PETSc's objects for
PETScDiffEq. The methods take different numbers of steps here, so the count is printed next to
the time:

```julia
for (name, alg, prob) in [("TSDAE", TSDAE("bdf"; order = 5), daeprob), ("DFBDF", DFBDF(), daeprob),
        ("DNordsieckBDF", DNordsieckBDF(), daeprob),
        ("TSRosW", TSRosW("ra34pw2"), mmprob), ("ROS34PW2", ROS34PW2(), mmprob)]
    short = remake(prob, tspan = (0.0, 1e-6))
    local sol = solve(short, alg, save_everystep = false)
    tmin = minimum(@elapsed(solve(short, alg, save_everystep = false)) for _ in 1:100)
    println(rpad(name, 10), round(1e6 * tmin, sigdigits = 3), " µs, ", sol.stats.naccept, " steps")
end
```

```
TSDAE     257.0 µs, 27 steps
DFBDF     25.2 µs, 4 steps
DNordsieckBDF20.7 µs, 4 steps
TSRosW    124.0 µs, 1 steps
ROS34PW2  3.98 µs, 1 steps
```





The PETScDiffEq methods at tighter tolerances (final-time error):

```julia
petsc_abstols_hi = 1.0 ./ 10.0 .^ (7:12)
petsc_reltols_hi = 1.0 ./ 10.0 .^ (4:9)
wp = WorkPrecisionSet(petsc_probs, petsc_abstols_hi, petsc_reltols_hi, petsc_setups;
    save_everystep = false, appxsol = petsc_refs, maxiters = Int(1e5), numruns = 10)
plot(wp)
```

![](figures/ROBERDAE_9_1.png)


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/DAE","ROBERDAE.jmd")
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
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/DAE/Project.toml`
  [165a45c3] DASKR v3.2.3
⌃ [e993076c] DASSL v3.2.1
  [f3b72e0c] DiffEqDevTools v5.0.0
⌃ [961ee093] ModelingToolkit v11.49.0
⌃ [09606e27] ODEInterfaceDiffEq v5.5.1
⌃ [1dea7af3] OrdinaryDiffEq v7.8.3
⌃ [6ad6398a] OrdinaryDiffEqBDF v2.7.1
  [5960d6e9] OrdinaryDiffEqFIRK v2.10.1
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.9.3
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.11.1
  [0a65194f] PETScDiffEq v0.16.4
  [91a5bcdd] Plots v1.41.11
⌃ [731186ca] RecursiveArrayTools v4.7.0
  [31c91b34] SciMLBenchmarks v0.2.3
⌃ [a6db7da4] SciMLLogging v2.1.1
⌃ [90137ffa] StaticArrays v1.9.26
  [10745b16] Statistics v1.11.5
⌃ [c3572dad] Sundials v6.12.0
⌃ [2efcf032] SymbolicIndexingInterface v0.3.58
⌃ [0c5d862f] Symbolics v7.53.6
Info Packages marked with ⌃ have new versions available and may be upgradable.
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/DAE/Manifest.toml`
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
  [62783981] BitTwiddlingConvenienceFunctions v0.1.6
  [8e7c35d0] BlockArrays v1.11.0
⌃ [70df07ce] BracketingNonlinearSolve v1.15.1
  [fa961155] CEnum v1.0.0
  [2a0fbf3d] CPUSummary v0.2.7
  [fb6a15b2] CloseOpenIntervals v0.1.13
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
  [adafc99b] CpuId v0.3.3
  [a8cc5b0e] Crayons v4.2.0
  [165a45c3] DASKR v3.2.3
⌃ [e993076c] DASSL v3.2.1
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
  [442a2c76] FastGaussQuadrature v1.3.0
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
  [615f187c] IfElse v0.1.1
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
  [10f19ff3] LayoutPointers v0.1.17
  [21706172] LazyJLLWrappers v1.2.7
⌃ [87fe0de2] LineSearch v0.1.22
⌃ [7ed4a6bd] LinearSolve v5.23.0
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [da04e1cc] MPI v0.20.29
  [3da0fdf6] MPIPreferences v0.1.12
  [1914dd2f] MacroTools v0.5.17
  [d125e4d3] ManualMemory v0.1.8
  [299715c1] MarchingCubes v0.1.11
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
  [54ca160b] ODEInterface v0.5.2
⌃ [09606e27] ODEInterfaceDiffEq v5.5.1
  [6fe1bfb0] OffsetArrays v1.18.0
  [bac558e1] OrderedCollections v2.0.3
⌃ [1dea7af3] OrdinaryDiffEq v7.8.3
⌃ [6ad6398a] OrdinaryDiffEqBDF v2.7.1
⌃ [bbf590c4] OrdinaryDiffEqCore v4.23.1
⌃ [50262376] OrdinaryDiffEqDefault v2.6.3
⌃ [4302a76b] OrdinaryDiffEqDifferentiation v3.16.2
  [5960d6e9] OrdinaryDiffEqFIRK v2.10.1
⌃ [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.13.0
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.9.3
  [b4bd8bb3] OrdinaryDiffEqRosenbrockTableaus v2.4.2
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.11.1
  [b1df2697] OrdinaryDiffEqTsit5 v2.2.1
⌃ [79d7bb75] OrdinaryDiffEqVerner v2.5.3
  [90014a1f] PDMats v0.11.41
⌅ [ace2c81b] PETSc v0.4.14
  [0a65194f] PETScDiffEq v0.16.4
⌅ [69de0a69] Parsers v2.8.11
  [eebad327] PkgVersion v0.3.4
  [ccf2f8ad] PlotThemes v3.3.0
⌃ [995b91a9] PlotUtils v1.5.1
  [91a5bcdd] Plots v1.41.11
  [e409e4f3] PoissonRandom v0.4.16
  [f517fe37] Polyester v0.7.19
  [1d0040c9] PolyesterWeave v0.2.2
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
  [94e857df] SIMDTypes v0.1.0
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
⌃ [c3572dad] Sundials v6.12.0
⌃ [2efcf032] SymbolicIndexingInterface v0.3.58
⌃ [19f23fe9] SymbolicLimits v1.3.3
⌃ [d1185830] SymbolicUtils v4.58.1
⌃ [0c5d862f] Symbolics v7.53.6
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [62fd8b95] TensorCore v0.1.1
  [8ea1fca8] TermInterface v2.0.1
  [8290d209] ThreadingUtilities v0.5.8
  [a759f4b9] TimerOutputs v1.2.3
  [781d530d] TruncatedStacktraces v1.4.0
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
  [b8865327] UnicodePlots v3.9.0
  [41fe7b60] Unzip v0.2.0
  [d30d5f5c] WeakCacheSets v0.1.1
  [44d3d7a6] Weave v0.10.12
  [ddb6d928] YAML v0.4.18
  [6e34b625] Bzip2_jll v1.0.11
  [83423d85] Cairo_jll v1.18.8+1
  [655fdf9c] DASKR_jll v1.0.1+0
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
⌃ [0234f1f7] HDF5_jll v2.3.0+0
⌅ [5bee2580] HYPRE64_jll v3.1.0+3
⌅ [0a602bbd] HYPRE_jll v3.1.2+0
  [2e76f6c2] HarfBuzz_jll v100.15002.0+0
  [e33a78d0] Hwloc_jll v2.16.0+0
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
  [83cbd138] Jansson_jll v2.14.1+0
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
  [d00139f3] METIS_jll v5.1.4+1
  [856f044c] MKL_jll v2025.2.0+0
  [b5ada748] MPIABI_jll v1.0.2+0
  [7cb0a576] MPICH_jll v5.0.4+0
  [f1f71cc9] MPItrampoline_jll v5.5.7+0
  [ca64183c] MUMPS_jll v5.9.6+0
  [9237b28f] MicrosoftMPI_jll v10.1.5+0
  [c771fb93] ODEInterface_jll v0.0.2+2
  [e7412a2a] Ogg_jll v1.3.6+0
  [656ef2d0] OpenBLAS32_jll v0.3.34+2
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
  [b47fdcd6] TetGen_jll v1.6.3+0
  [5639c1d2] Triangle_jll v1.6.3+2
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
  [2b3700d1] aws_c_auth_jll v1.0.1+0
  [70f11efc] aws_c_cal_jll v1.0.0+0
  [73048d1d] aws_c_common_jll v1.0.3+1
  [73a04cd5] aws_c_compression_jll v1.0.0+1
⌅ [3254fc65] aws_c_http_jll v1.0.0+0
⌅ [13c41daa] aws_c_io_jll v1.0.0+0
  [bd1f34fb] aws_c_s3_jll v1.3.1+0
  [1282aa60] aws_c_sdkutils_jll v1.0.0+0
  [b2a88e68] aws_checksums_jll v1.0.1+1
  [c4b69c83] dlfcn_win32_jll v1.4.3
  [35ca27e7] eudev_jll v3.2.14+0
⌅ [214eeab7] fzf_jll v0.61.1+0
  [477f73a3] libaec_jll v1.1.8+0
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

