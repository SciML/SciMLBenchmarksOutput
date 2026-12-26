---
author: "Vaibhav Dixit, Chris Rackauckas"
title: "Lotka-Volterra Parameter Estimation Benchmarks"
---


# Parameter estimation of Lotka Volterra model using optimisation methods

```julia
using ParameterizedFunctions, OrdinaryDiffEq, DiffEqParamEstim, Optimization, ForwardDiff
using OptimizationBBO, OptimizationNLopt, Plots, RecursiveArrayTools, BenchmarkTools
using ModelingToolkit
using ModelingToolkitBase
using SciCompDSL
using ModelingToolkit: @mtkbuild, D_nounits as D, t_nounits as t
gr(fmt = :png)
```

```
Plots.GRBackend()
```



```julia
loc_bounds = Tuple{Float64, Float64}[(0, 5), (0, 5), (
    0, 5), (0, 5)]
glo_bounds = Tuple{Float64, Float64}[(0, 10), (0, 10), (
    0, 10), (0, 10)]
loc_init = [1, 0.5, 3.5, 1.5]
glo_init = [5.0, 5.0, 5.0, 5.0]
```

```
4-element Vector{Float64}:
 5.0
 5.0
 5.0
 5.0
```



```julia
@mtkmodel LotkaVolterraTest begin
    @parameters begin
        a = 1.5  # Growth rate of prey
        b = 1.0  # Predation rate
        c = 3.0  # Death rate of predators
        d = 1.0  # Reproduction rate of predators
    end
    @variables begin
        x(t) = 1.0  # Population of prey with initial condition
        y(t) = 1.0  # Population of predators with initial condition
    end
    @equations begin
        D(x) ~ a * x - b * x * y
        D(y) ~ -c * y + d * x * y
    end
end

@mtkbuild f = LotkaVolterraTest()
```

```
Model f:
Equations (2):
  2 standard: see equations(f)
Unknowns (2): see unknowns(f)
  y(t)
  x(t)
Parameters (4): see parameters(f)
  a
  b
  c
  d
```



```julia
u0 = [1.0, 1.0]                          #initial values
tspan = (0.0, 10.0)
p = [1.5, 1.0, 3.0, 1.0]                   #parameters used, these need to be estimated from the data
tspan = (0.0, 30.0)                     # sample of 3000 observations over the (0,30) timespan
# unknowns(f) is ordered [y, x] rather than in declaration order, so the
# initial condition and parameters are keyed by name instead of positionally.
varmap = merge(Dict([f.x, f.y] .=> u0), Dict([f.a, f.b, f.c, f.d] .=> p))
prob = ODEProblem(f, varmap, tspan)
tspan2 = (0.0, 3.0)                     # sample of 300 observations over the (0,3) timespan
prob_short = ODEProblem(f, varmap, tspan2)
```

```
ODEProblem with uType Vector{Float64} and tType Float64. In-place: true
Initialization status: FULLY_DETERMINED
Non-trivial mass matrix: false
timespan: (0.0, 3.0)
u0: 2-element Vector{Float64}:
 1.0
 1.0
```



```julia
dt = 30.0/3000
tf = 30.0
tinterval = 0:dt:tf
time_points = collect(tinterval)
```

```
3001-element Vector{Float64}:
  0.0
  0.01
  0.02
  0.03
  0.04
  0.05
  0.06
  0.07
  0.08
  0.09
  ⋮
 29.92
 29.93
 29.94
 29.95
 29.96
 29.97
 29.98
 29.99
 30.0
```



```julia
h = 0.01
M = 300
tstart = 0.0
tstop = tstart + M * h
tinterval_short = 0:h:tstop
t_short = collect(tinterval_short)
```

```
301-element Vector{Float64}:
 0.0
 0.01
 0.02
 0.03
 0.04
 0.05
 0.06
 0.07
 0.08
 0.09
 ⋮
 2.92
 2.93
 2.94
 2.95
 2.96
 2.97
 2.98
 2.99
 3.0
```



```julia
#Generate Data
data_sol_short = solve(prob_short, Tsit5(), saveat = t_short, reltol = 1e-9, abstol = 1e-9)
data_short = convert(Array, data_sol_short)
data_sol = solve(prob, Tsit5(), saveat = time_points, reltol = 1e-9, abstol = 1e-9)
data = convert(Array, data_sol)
```

```
2×3001 Matrix{Float64}:
 1.0  0.980224  0.960888  0.941986  0.923508  …  0.785597  0.770673  0.7560
92
 1.0  1.00511   1.01045   1.01601   1.02179      1.07814   1.08595   1.0939
8
```





#### Plot of the solution

##### Short Solution

```julia
p1 = plot(data_sol_short)
```

![](figures/LotkaVolterraParameterEstimation_8_1.png)



##### Longer Solution

```julia
p2 = plot(data_sol)
```

![](figures/LotkaVolterraParameterEstimation_9_1.png)



### Local Solution from the short data set

```julia
obj_short = build_loss_objective(prob_short, Tsit5(), L2Loss(t_short, data_short), tstops = t_short)
optprob = OptimizationProblem(obj_short, loc_init, lb = first.(loc_bounds), ub = last.(loc_bounds))
short_solutions = Dict{String, Any}()
res1 = @btime solve(optprob, BBO_adaptive_de_rand_1_bin(); maxiters = 7e3)
short_solutions["BBO (Tsit5 default tol)"] = res1
```

```
772.826 ms (21360068 allocations: 768.96 MiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 1.4995632650913044
 0.9999801179500521
 3.0026625587525415
 1.0007361971550723
```



```julia
obj_short = build_loss_objective(
    prob_short, Tsit5(), L2Loss(t_short, data_short), tstops = t_short, reltol = 1e-9)
optprob = OptimizationProblem(obj_short, loc_init, lb = first.(loc_bounds), ub = last.(loc_bounds))
res1 = @btime solve(optprob, BBO_adaptive_de_rand_1_bin(); maxiters = 7e3)
short_solutions["BBO (Tsit5 reltol=1e-9)"] = res1
```

```
782.049 ms (21354043 allocations: 769.08 MiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 1.4993829966387577
 0.9999792758262142
 3.0019537880662432
 1.0007852447354089
```



```julia
obj_short = build_loss_objective(prob_short, Vern9(), L2Loss(t_short, data_short),
    tstops = t_short, reltol = 1e-9, abstol = 1e-9)
optprob = OptimizationProblem(obj_short, loc_init, lb = first.(loc_bounds), ub = last.(loc_bounds))
res1 = @btime solve(optprob, BBO_adaptive_de_rand_1_bin(); maxiters = 7e3)
short_solutions["BBO (Vern9 1e-9)"] = res1
```

```
1.234 s (42650397 allocations: 1.08 GiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 1.5015494201260355
 1.0001996646589602
 2.9925935362053475
 0.997509885464707
```





# Using NLopt

#### Global Optimisation first

```julia
obj_short = build_loss_objective(prob_short, Vern9(), L2Loss(t_short, data_short),
    Optimization.AutoForwardDiff(), tstops = t_short, reltol = 1e-9, abstol = 1e-9)
optprob = OptimizationProblem(obj_short, glo_init, lb = first.(glo_bounds), ub = last.(glo_bounds))
```

```
OptimizationProblem. In-place: true
u0: 4-element Vector{Float64}:
 5.0
 5.0
 5.0
 5.0
```



```julia
opt = Opt(:GN_ORIG_DIRECT_L, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12)
short_solutions["GN_ORIG_DIRECT_L"] = res1
```

```
1.750 s (60174903 allocations: 1.51 GiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 1.321930647932454
 1.1111111111111114
 4.444444444444443
 1.4814814814814825
```



```julia
opt = Opt(:GN_CRS2_LM, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12)
short_solutions["GN_CRS2_LM"] = res1
```

```
1.754 s (60160450 allocations: 1.51 GiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 1.500000000070225
 1.0000000000848912
 2.999999999508483
 0.9999999999253978
```



```julia
opt = Opt(:GN_ISRES, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12)
short_solutions["GN_ISRES"] = res1
```

```
1.752 s (60140368 allocations: 1.51 GiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 1.4804045507734238
 0.9710356439602459
 3.0284747687337177
 1.018643958466578
```



```julia
opt = Opt(:GN_ESCH, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12)
short_solutions["GN_ESCH"] = res1
```

```
1.741 s (60103200 allocations: 1.51 GiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 1.233738442588384
 0.9619599825859528
 5.0010280443038315
 1.6790524672434453
```





Now local optimization algorithms are used to verify the global ones. These use the local bounds (`loc_bounds`) and initial values (`loc_init`).

```julia
optprob = OptimizationProblem(obj_short, loc_init, lb = first.(loc_bounds), ub = last.(loc_bounds))
```

```
OptimizationProblem. In-place: true
u0: 4-element Vector{Float64}:
 1.0
 0.5
 3.5
 1.5
```



```julia
opt = Opt(:LN_BOBYQA, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12)
short_solutions["LN_BOBYQA"] = res1
```

```
98.822 ms (3489568 allocations: 89.96 MiB)
retcode: Success
u: 4-element Vector{Float64}:
 1.5000000000702391
 1.0000000000848932
 2.999999999508423
 0.9999999999253991
```



```julia
opt = Opt(:LN_NELDERMEAD, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12)
short_solutions["LN_NELDERMEAD"] = res1
```

```
86.534 ms (3063430 allocations: 78.98 MiB)
retcode: Success
u: 4-element Vector{Float64}:
 1.5000000000702232
 1.0000000000848486
 2.9999999995081956
 0.9999999999253929
```



```julia
opt = Opt(:LD_SLSQP, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12)
short_solutions["LD_SLSQP"] = res1
```

```
2.227 s (71101916 allocations: 1.84 GiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 1.5000000000702538
 1.0000000000849316
 2.9999999995084377
 0.9999999999253777
```



```julia
opt = Opt(:LN_COBYLA, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12)
short_solutions["LN_COBYLA"] = res1
```

```
1.756 s (60060082 allocations: 1.51 GiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 1.4999988368725048
 0.9999996556629059
 3.000005985093387
 1.0000018887493796
```



```julia
# LN_NEWUOA_BOUND is pathologically slow on this objective with NLopt_jll 2.11
# (https://github.com/jump-dev/NLopt.jl/issues/280); it is given a 300 s
# wall-time budget so the page terminates.
opt = Opt(:LN_NEWUOA_BOUND, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12, maxtime = 300)
short_solutions["LN_NEWUOA_BOUND"] = res1
```

```
221.848 ms (4816898 allocations: 124.18 MiB)
retcode: Success
u: 4-element Vector{Float64}:
 1.49999781815484
 0.9999958251679799
 3.00000972665372
 1.0000027446148552
```



```julia
opt = Opt(:LN_PRAXIS, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12)
short_solutions["LN_PRAXIS"] = res1
```

```
32.559 ms (1213294 allocations: 31.28 MiB)
retcode: Success
u: 4-element Vector{Float64}:
 1.5000000000701497
 1.00000000008498
 2.999999999508671
 0.9999999999255746
```



```julia
opt = Opt(:LN_SBPLX, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12)
short_solutions["LN_SBPLX"] = res1
```

```
1.751 s (60060067 allocations: 1.51 GiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 1.4999999301104459
 0.9999999814386067
 3.000000353466034
 1.0000001103210938
```



```julia
opt = Opt(:LD_MMA, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12)
short_solutions["LD_MMA"] = res1
```

```
4.157 s (120070438 allocations: 3.28 GiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 1.5000000000672384
 1.0000000000839204
 2.999999999523096
 0.9999999999300937
```



```julia
opt = Opt(:LD_TNEWTON_PRECOND_RESTART, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12)
short_solutions["LD_TNEWTON_PRECOND_RESTART"] = res1
```

```
15.271 ms (468720 allocations: 13.15 MiB)
retcode: Success
u: 4-element Vector{Float64}:
 1.5000000000702232
 1.0000000000849014
 2.999999999508525
 0.9999999999254183
```





Each run's estimate, retcode, loss and largest componentwise distance from the true parameters `[1.5, 1.0, 3.0, 1.0]` on the short problem, together with the lowest-loss and closest runs:

```julia
for (name, sol) in sort!(collect(short_solutions); by = first)
    println(rpad(name, 28),
        "estimate=", round.(sol.u; digits = 3),
        "  retcode=", sol.retcode,
        "  loss=", sol.objective,
        "  max|est-true|=", round(maximum(abs.(sol.u .- p)); sigdigits = 3))
end
best_loss, best_loss_name = minimum((sol.objective, name) for (name, sol) in short_solutions)
best_dist, best_dist_name = minimum((maximum(abs.(sol.u .- p)), name) for (name, sol) in short_solutions)
println("lowest loss: ", best_loss_name, " (loss = ", best_loss, ")")
println("closest to the true parameters: ", best_dist_name, " (max|est-true| = ", best_dist, ")")
```

```
BBO (Tsit5 default tol)     estimate=[1.5, 1.0, 3.003, 1.001]  retcode=MaxI
ters  loss=0.00026493497486206014  max|est-true|=0.00266
BBO (Tsit5 reltol=1e-9)     estimate=[1.499, 1.0, 3.002, 1.001]  retcode=Ma
xIters  loss=0.000933548736951784  max|est-true|=0.00195
BBO (Vern9 1e-9)            estimate=[1.502, 1.0, 2.993, 0.998]  retcode=Ma
xIters  loss=0.0021561548982642195  max|est-true|=0.00741
GN_CRS2_LM                  estimate=[1.5, 1.0, 3.0, 1.0]  retcode=MaxIters
  loss=1.6660904425976077e-16  max|est-true|=4.92e-10
GN_ESCH                     estimate=[1.234, 0.962, 5.001, 1.679]  retcode=
MaxIters  loss=88.47500784605238  max|est-true|=2.0
GN_ISRES                    estimate=[1.48, 0.971, 3.028, 1.019]  retcode=M
axIters  loss=1.0350633722873857  max|est-true|=0.029
GN_ORIG_DIRECT_L            estimate=[1.322, 1.111, 4.444, 1.481]  retcode=
MaxIters  loss=73.06637193676283  max|est-true|=1.44
LD_MMA                      estimate=[1.5, 1.0, 3.0, 1.0]  retcode=MaxIters
  loss=1.6661576882143817e-16  max|est-true|=4.77e-10
LD_SLSQP                    estimate=[1.5, 1.0, 3.0, 1.0]  retcode=MaxIters
  loss=1.666090325729929e-16  max|est-true|=4.92e-10
LD_TNEWTON_PRECOND_RESTART  estimate=[1.5, 1.0, 3.0, 1.0]  retcode=Success 
 loss=1.666091068620382e-16  max|est-true|=4.91e-10
LN_BOBYQA                   estimate=[1.5, 1.0, 3.0, 1.0]  retcode=Success 
 loss=1.6660905416303533e-16  max|est-true|=4.92e-10
LN_COBYLA                   estimate=[1.5, 1.0, 3.0, 1.0]  retcode=MaxIters
  loss=1.0729013696975007e-9  max|est-true|=5.99e-6
LN_NELDERMEAD               estimate=[1.5, 1.0, 3.0, 1.0]  retcode=Success 
 loss=1.666091963678923e-16  max|est-true|=4.92e-10
LN_NEWUOA_BOUND             estimate=[1.5, 1.0, 3.0, 1.0]  retcode=Success 
 loss=3.378041699841116e-8  max|est-true|=9.73e-6
LN_PRAXIS                   estimate=[1.5, 1.0, 3.0, 1.0]  retcode=Success 
 loss=1.6660923867994826e-16  max|est-true|=4.91e-10
LN_SBPLX                    estimate=[1.5, 1.0, 3.0, 1.0]  retcode=MaxIters
  loss=3.857624250181749e-12  max|est-true|=3.53e-7
lowest loss: LD_SLSQP (loss = 1.666090325729929e-16)
closest to the true parameters: LD_MMA (max|est-true| = 4.769038497443034e-
10)
```





## Now the longer problem is solved for a global solution

The Vern9 solver with reltol=1e-9 and abstol=1e-9 is used, and the dataset is increased to 3000 observations per variable with the same integration time step of 0.01.

```julia
t_concrete = collect(0.0:dt:tf)
obj = build_loss_objective(prob, Vern9(), L2Loss(t_concrete, data),
    tstops = t_concrete, reltol = 1e-9, abstol = 1e-9)
optprob = OptimizationProblem(obj, glo_init, lb = first.(glo_bounds), ub = last.(glo_bounds))
```

```
OptimizationProblem. In-place: true
u0: 4-element Vector{Float64}:
 5.0
 5.0
 5.0
 5.0
```



```julia
long_solutions = Dict{String, Any}()
res1 = @btime solve(optprob, BBO_adaptive_de_rand_1_bin(), maxiters = 4e3)
long_solutions["BBO_adaptive_de_rand_1_bin"] = res1
```

```
6.117 s (226042416 allocations: 4.65 GiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 4.539813447440026
 4.871009250408629
 0.8233303854504357
 0.3886229322181026
```



```julia
opt = Opt(:GN_ORIG_DIRECT_L, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12)
long_solutions["GN_ORIG_DIRECT_L"] = res1
```

```
15.191 s (547943376 allocations: 11.27 GiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 0.558785786229086
 0.3703703703710262
 7.777777777777123
 5.212620027435056
```



```julia
opt = Opt(:GN_CRS2_LM, 4)
res1 = @btime solve(optprob, opt, maxiters = 20000, xtol_rel = 1e-12)
long_solutions["GN_CRS2_LM"] = res1
```

```
30.075 s (1092274162 allocations: 22.46 GiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 1.4999999994908149
 1.0000000002370428
 3.000000001758921
 1.0000000007519412
```



```julia
opt = Opt(:GN_ISRES, 4)
res1 = @btime solve(optprob, opt, maxiters = 50000, xtol_rel = 1e-12)
long_solutions["GN_ISRES"] = res1
```

```
75.167 s (2731364709 allocations: 56.16 GiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 7.59000584723803
 8.507131736401405
 0.5218968487585562
 0.19471962537621246
```



```julia
opt = Opt(:GN_ESCH, 4)
res1 = @btime solve(optprob, opt, maxiters = 20000, xtol_rel = 1e-12)
long_solutions["GN_ESCH"] = res1
```

```
30.134 s (1093191487 allocations: 22.47 GiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 6.225234269518902
 6.127185456793472
 0.6163873510964231
 0.20634102082876038
```





Each global run's estimate, retcode, loss and largest componentwise distance from the true parameters `[1.5, 1.0, 3.0, 1.0]` on the longer problem, together with the lowest-loss and closest runs:

```julia
for (name, sol) in sort!(collect(long_solutions); by = first)
    println(rpad(name, 28),
        "estimate=", round.(sol.u; digits = 3),
        "  retcode=", sol.retcode,
        "  loss=", sol.objective,
        "  max|est-true|=", round(maximum(abs.(sol.u .- p)); sigdigits = 3))
end
best_loss, best_loss_name = minimum((sol.objective, name) for (name, sol) in long_solutions)
best_dist, best_dist_name = minimum((maximum(abs.(sol.u .- p)), name) for (name, sol) in long_solutions)
println("lowest loss: ", best_loss_name, " (loss = ", best_loss, ")")
println("closest to the true parameters: ", best_dist_name, " (max|est-true| = ", best_dist, ")")
```

```
BBO_adaptive_de_rand_1_bin  estimate=[4.54, 4.871, 0.823, 0.389]  retcode=M
axIters  loss=11574.057219143186  max|est-true|=3.87
GN_CRS2_LM                  estimate=[1.5, 1.0, 3.0, 1.0]  retcode=MaxIters
  loss=1.2706819776607991e-14  max|est-true|=1.76e-9
GN_ESCH                     estimate=[6.225, 6.127, 0.616, 0.206]  retcode=
MaxIters  loss=5578.722733843517  max|est-true|=5.13
GN_ISRES                    estimate=[7.59, 8.507, 0.522, 0.195]  retcode=M
axIters  loss=7750.2927156261485  max|est-true|=7.51
GN_ORIG_DIRECT_L            estimate=[0.559, 0.37, 7.778, 5.213]  retcode=M
axIters  loss=14653.110751552671  max|est-true|=4.78
lowest loss: GN_CRS2_LM (loss = 1.2706819776607991e-14)
closest to the true parameters: GN_CRS2_LM (max|est-true| = 1.7589210088431
173e-9)
```





## Local problem

Each local solve on the long problem is given a 300 s wall-time budget so the
page terminates even when an optimizer does not converge.

```julia
obj = build_loss_objective(prob, Vern9(), L2Loss(time_points, data), Optimization.AutoForwardDiff(),
    tstops = time_points, reltol = 1e-9, abstol = 1e-9)
optprob = OptimizationProblem(obj, loc_init, lb = first.(loc_bounds), ub = last.(loc_bounds))
```

```
OptimizationProblem. In-place: true
u0: 4-element Vector{Float64}:
 1.0
 0.5
 3.5
 1.5
```



```julia
opt = Opt(:LN_BOBYQA, 4)
local_solutions = Dict{String, Any}()
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12, maxtime = 300)
local_solutions["LN_BOBYQA"] = res1
```

```
1.223 s (45111247 allocations: 949.84 MiB)
retcode: Success
u: 4-element Vector{Float64}:
 1.4999999994907056
 1.0000000002356957
 3.000000001759066
 1.0000000007522927
```



```julia
opt = Opt(:LN_NELDERMEAD, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12, maxtime = 300)
local_solutions["LN_NELDERMEAD"] = res1
```

```
861.827 ms (31949678 allocations: 672.72 MiB)
retcode: Success
u: 4-element Vector{Float64}:
 1.4999999994916395
 1.0000000002364189
 3.0000000017567476
 1.0000000007512404
```



```julia
opt = Opt(:LD_SLSQP, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12, maxtime = 300)
local_solutions["LD_SLSQP"] = res1
```

```
18.804 s (647509533 allocations: 13.66 GiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 3.259711773106216
 2.723841017413967
 0.8581704765176188
 0.40449683479473536
```



```julia
for (name, sol) in sort!(collect(local_solutions); by = first)
    println(rpad(name, 28),
        "estimate=", round.(sol.u; digits = 3),
        "  retcode=", sol.retcode,
        "  loss=", sol.objective,
        "  max|est-true|=", round(maximum(abs.(sol.u .- p)); sigdigits = 3),
        "  strictly inside loc_bounds: ", all(first.(loc_bounds) .< sol.u .< last.(loc_bounds)))
end
best_loss, best_loss_name = minimum((sol.objective, name) for (name, sol) in local_solutions)
best_dist, best_dist_name = minimum((maximum(abs.(sol.u .- p)), name) for (name, sol) in local_solutions)
println("lowest loss: ", best_loss_name, " (loss = ", best_loss, ")")
println("closest to the true parameters: ", best_dist_name, " (max|est-true| = ", best_dist, ")")
```

```
LD_SLSQP                    estimate=[3.26, 2.724, 0.858, 0.404]  retcode=M
axIters  loss=21569.71360893268  max|est-true|=2.14  strictly inside loc_bo
unds: true
LN_BOBYQA                   estimate=[1.5, 1.0, 3.0, 1.0]  retcode=Success 
 loss=1.270691198627082e-14  max|est-true|=1.76e-9  strictly inside loc_bou
nds: true
LN_NELDERMEAD               estimate=[1.5, 1.0, 3.0, 1.0]  retcode=Success 
 loss=1.2706959749287449e-14  max|est-true|=1.76e-9  strictly inside loc_bo
unds: true
lowest loss: LN_BOBYQA (loss = 1.270691198627082e-14)
closest to the true parameters: LN_NELDERMEAD (max|est-true| = 1.7567476362
50111e-9)
```





The two tables above summarize the longer-problem runs: each global run's estimate, retcode, loss and distance from the true parameters `[1.5, 1.0, 3.0, 1.0]`, and each local run's estimate, retcode, loss, distance and whether the estimate lies strictly inside `loc_bounds`. `LD_SLSQP` uses the objective's gradient, which is why `obj` is built with `Optimization.AutoForwardDiff()`.

# Conclusion

Tighter ODE solver tolerances make each objective evaluation more expensive: the three BBO runs on the short problem use the default `Tsit5` tolerance, `Tsit5` at `reltol = 1e-9` and `Vern9` at `reltol = abstol = 1e-9`, and the printed timings and the distance column in the summary table show what each setting buys. `LN_NEWUOA_BOUND` on the short problem is given a 300 s wall-time budget because NLopt_jll 2.11's newuoa is pathologically slow on this objective (see the note above). The summary tables print each run's estimate, retcode, loss and distance from the true parameters `[1.5, 1.0, 3.0, 1.0]` on both the short and the longer problem, including which run has the lowest loss and which lands closest; the global optimizers are stochastic, so the distances and winners differ from run to run.


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/ParameterEstimation","LotkaVolterraParameterEstimation.jmd")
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
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/ParameterEstimation/Project.toml`
  [6e4b80f9] BenchmarkTools v1.8.0
⌃ [a134a8b2] BlackBoxOptim v0.6.12
  [a93c6f00] DataFrames v1.8.3
  [bcd4f6db] DelayDiffEq v6.5.2
  [1130ab10] DiffEqParamEstim v2.7.1
  [31c24e10] Distributions v0.25.136
  [f6369f11] ForwardDiff v1.5.1
  [961ee093] ModelingToolkit v11.49.1
⌃ [7771a370] ModelingToolkitBase v1.86.0
  [76087f3c] NLopt v1.3.0
  [7f7a1694] Optimization v5.9.3
  [3e6eede4] OptimizationBBO v0.4.18
  [4e6fcdb7] OptimizationNLopt v0.3.23
  [1dea7af3] OrdinaryDiffEq v7.8.4
  [ab63da0c] ParallelParticleSwarms v1.8.1
  [65888b18] ParameterizedFunctions v5.27.3
  [91a5bcdd] Plots v1.41.11
  [731186ca] RecursiveArrayTools v4.8.0
  [91a8cdf1] SciCompDSL v1.0.6
  [31c91b34] SciMLBenchmarks v0.2.3
Info Packages marked with ⌃ have new versions available and may be upgradable.
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/ParameterEstimation/Manifest.toml`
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
⌃ [a9b6321e] Atomix v1.2.1
  [aae01518] BandedMatrices v1.15.0
  [6e4b80f9] BenchmarkTools v1.8.0
  [e2ed5e7c] Bijections v0.2.2
  [b2a6c25c] BinaryHeaps v1.1.0
  [caf10ac8] BipartiteGraphs v0.1.16
⌃ [a134a8b2] BlackBoxOptim v0.6.12
  [8e7c35d0] BlockArrays v1.11.0
  [70df07ce] BracketingNonlinearSolve v1.17.0
  [fa961155] CEnum v1.0.0
  [d360d2e6] ChainRulesCore v1.27.1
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
  [bcd4f6db] DelayDiffEq v6.5.2
  [8bb1440f] DelimitedFiles v1.9.1
  [39dd38d3] Dierckx v0.5.4
  [2b5f629d] DiffEqBase v7.23.3
  [459566f4] DiffEqCallbacks v4.20.1
  [071ae1c0] DiffEqGPU v3.24.1
  [1130ab10] DiffEqParamEstim v2.7.1
  [163ba53b] DiffResults v1.1.0
  [b552c78f] DiffRules v1.18.1
  [a0c0ee7d] DifferentiationInterface v0.7.22
  [31c24e10] Distributions v0.25.136
⌅ [ffbed154] DocStringExtensions v0.9.5
  [5b8099bc] DomainSets v0.8.3
  [7c1d4256] DynamicPolynomials v0.7.1
  [4e289a0a] EnumX v1.0.7
  [7da242da] Enzyme v0.13.233
  [f151be2c] EnzymeCore v0.8.31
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
⌃ [61eb1bfa] GPUCompiler v1.23.1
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
⌅ [63c18a36] KernelAbstractions v0.9.48
  [ba0b0d4f] Krylov v0.10.14
  [2faa5264] LHLFactorization v2.6.0
  [929cbde3] LLVM v10.14.1
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.18
  [73f95e8e] LatticeRules v0.0.3
  [21706172] LazyJLLWrappers v1.2.7
  [1d6d02ad] LeftChildRightSiblingTrees v0.3.0
⌃ [87fe0de2] LineSearch v0.1.22
  [7ed4a6bd] LinearSolve v5.26.1
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [d8e11817] MLStyle v0.4.17
  [1914dd2f] MacroTools v0.5.17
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
  [76087f3c] NLopt v1.3.0
  [77ba4419] NaNMath v1.2.0
  [8913a72c] NonlinearSolve v4.34.1
⌃ [be0214bd] NonlinearSolveBase v2.59.0
  [5959db7a] NonlinearSolveFirstOrder v2.11.3
  [9a2c21bd] NonlinearSolveQuasiNewton v1.17.2
  [26075421] NonlinearSolveSpectralMethods v1.9.1
  [d8793406] ObjectFile v0.6.5
  [6fe1bfb0] OffsetArrays v1.18.0
  [7f7a1694] Optimization v5.9.3
  [3e6eede4] OptimizationBBO v0.4.18
  [bca83a33] OptimizationBase v5.11.2
  [4e6fcdb7] OptimizationNLopt v0.3.23
  [bac558e1] OrderedCollections v2.0.3
  [1dea7af3] OrdinaryDiffEq v7.8.4
  [6ad6398a] OrdinaryDiffEqBDF v2.7.1
⌃ [bbf590c4] OrdinaryDiffEqCore v4.23.4
  [50262376] OrdinaryDiffEqDefault v2.6.4
  [4302a76b] OrdinaryDiffEqDifferentiation v3.16.3
  [d3585ca7] OrdinaryDiffEqFunctionMap v2.3.2
  [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.13.1
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.9.4
  [b4bd8bb3] OrdinaryDiffEqRosenbrockTableaus v2.4.2
  [2d112036] OrdinaryDiffEqSDIRK v2.11.3
  [b1df2697] OrdinaryDiffEqTsit5 v2.2.1
  [79d7bb75] OrdinaryDiffEqVerner v2.5.4
  [90014a1f] PDMats v0.11.41
  [ab63da0c] ParallelParticleSwarms v1.8.1
  [65888b18] ParameterizedFunctions v5.27.3
  [d96e819e] Parameters v0.13.1
⌅ [69de0a69] Parsers v2.8.11
  [06bb1623] PenaltyFunctions v0.3.0
  [ccf2f8ad] PlotThemes v3.3.0
  [995b91a9] PlotUtils v1.5.1
  [91a5bcdd] Plots v1.41.11
  [e409e4f3] PoissonRandom v0.4.16
  [2dfb63ee] PooledArrays v1.4.3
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
  [8a4e6c94] QuasiMonteCarlo v0.5.4
  [a3311ec8] ReactantCore v0.1.28
  [988b38a3] ReadOnlyArrays v0.2.0
  [795d4caa] ReadOnlyDicts v1.0.1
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
  [91a8cdf1] SciCompDSL v1.0.6
⌃ [0bca4576] SciMLBase v3.63.5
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
  [05bca326] SimpleDiffEq v1.18.2
  [727e6d20] SimpleNonlinearSolve v2.15.2
  [510db2f7] SimpleOptimization v2.0.4
  [699a6c99] SimpleTraits v0.9.6
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
  [a57abbd0] SparseColumnPivotedQR v2.2.1
  [9f842d2f] SparseConnectivityTracer v1.2.5
  [0a514795] SparseMatrixColorings v0.4.30
  [276daf66] SpecialFunctions v2.9.2
  [d9f839d0] SpecializedDeepcopy v0.3.1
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
  [53d494c1] StructIO v0.3.1
  [2efcf032] SymbolicIndexingInterface v0.3.59
  [19f23fe9] SymbolicLimits v1.3.6
⌃ [d1185830] SymbolicUtils v4.58.3
⌃ [0c5d862f] Symbolics v7.55.1
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [62fd8b95] TensorCore v0.1.1
  [8ea1fca8] TermInterface v2.0.1
  [5d786b92] TerminalLoggers v0.1.8
  [a759f4b9] TimerOutputs v1.2.3
  [e689c965] Tracy v0.1.6
  [781d530d] TruncatedStacktraces v1.4.0
  [5c2747f8] URIs v1.8.0
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
⌅ [013be700] UnsafeAtomics v0.3.4
  [41fe7b60] Unzip v0.2.0
  [d30d5f5c] WeakCacheSets v0.1.1
  [44d3d7a6] Weave v0.10.12
  [ddb6d928] YAML v0.4.18
  [700de1a5] ZygoteRules v0.2.8
  [6e34b625] Bzip2_jll v1.0.11
  [83423d85] Cairo_jll v1.18.8+1
  [ee1fde0b] Dbus_jll v1.16.2+0
  [cd4c43a9] Dierckx_jll v0.2.0+0
  [7cc45869] Enzyme_jll v0.0.320+0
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
  [dad2f222] LLVMExtra_jll v0.0.62+0
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
  [ad6e5548] LibTracyClient_jll v0.13.1+0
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

