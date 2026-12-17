---
author: "Chris Rackauckas"
title: "Pleiades Work-Precision Diagrams"
---
```julia
using OrdinaryDiffEq, ODEInterfaceDiffEq, LSODA, Sundials, DiffEqDevTools, IRKGaussLegendre
using OrdinaryDiffEqAdamsBashforthMoulton, OrdinaryDiffEqExtrapolation, OrdinaryDiffEqHighOrderRK, OrdinaryDiffEqLowOrderRK, OrdinaryDiffEqSDC
using SciMLLogging

f = (du, u, p, t) -> begin
    @inbounds begin
        x = view(u, 1:7)   # x
        y = view(u, 8:14)  # y
        v = view(u, 15:21) # x′
        w = view(u, 22:28) # y′
        du[1:7] .= v
        du[8:14] .= w
        for i in 15:28
            du[i] = zero(u[1])
        end
        for i in 1:7, j in 1:7

            if i != j
                r = ((x[i]-x[j])^2 + (y[i] - y[j])^2)^(3/2)
                du[14 + i] += j*(x[j] - x[i])/r
                du[21 + i] += j*(y[j] - y[i])/r
            end
        end
    end
end

prob = ODEProblem{true, SciMLBase.FullSpecialize}(f,
    [3.0, 3.0, -1.0, -3.0, 2.0, -2.0, 2.0, 3.0, -3.0, 2.0, 0, 0,
        -4.0, 4.0, 0, 0, 0, 0, 0, 1.75, -1.5, 0, 0, 0, -1.25, 1, 0, 0],
    (0.0, 3.0))

abstols = 1.0 ./ 10.0 .^ (6:9)
reltols = 1.0 ./ 10.0 .^ (3:6);

using Plots;
gr()
```

```
Plots.GRBackend()
```



```julia
sol = solve(prob, Vern8(), abstol = 1/10^12, reltol = 1/10^10, maxiters = 1000000)
test_sol = TestSolution(sol);
plot(sol)
```

![](figures/Pleiades_wpd_2_1.png)



## Low Order

ODE.jl is not part of this benchmark's environment; its setups are left commented out for reference.

```julia
#setups = [Dict(:alg=>ode45())]
#wp = WorkPrecisionSet(prob,abstols,reltols,setups;appxsol=test_sol,save_everystep=false,numruns=100,maxiters=10000)
#plot(wp)
```


```julia
setups = [Dict(:alg=>DP5())
          Dict(:alg=>dopri5())
          Dict(:alg=>Tsit5())
          Dict(:alg=>Vern6())
          Dict(:alg=>IRKGL16(simd = false))
          Dict(:alg=>IRKGL16(simd = true))]
wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol,
    save_everystep = false, verbose = SciMLLogging.None(), numruns = 100, maxiters = 10000)
plot(wp)
```

![](figures/Pleiades_wpd_4_1.png)



### Interpolation

```julia
setups = [Dict(:alg=>DP5())
          Dict(:alg=>Tsit5())
          Dict(:alg=>Vern6())
          Dict(:alg=>IRKGL16(simd = false))
          Dict(:alg=>IRKGL16(simd = true))]
wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol, verbose = SciMLLogging.None(), numruns = 100,
    maxiters = 10000, error_estimate = :L2, dense_errors = true)
plot(wp)
```

![](figures/Pleiades_wpd_5_1.png)



## Higher Order

ODE.jl is again left out.

```julia
#setups = [Dict(:alg=>ode78())]
#wp = WorkPrecisionSet(prob,abstols,reltols,setups;appxsol=test_sol,save_everystep=false,numruns=100,maxiters=1000)
#plot(wp)
```


```julia
setups = [Dict(:alg=>DP8())
          Dict(:alg=>Vern6())
          Dict(:alg=>Vern7())
          Dict(:alg=>Vern8())
          Dict(:alg=>Vern9())
          Dict(:alg=>IRKGL16(simd = false))
          Dict(:alg=>IRKGL16(simd = true))
          Dict(:alg=>dop853())]
wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol,
    save_everystep = false, verbose = SciMLLogging.None(), numruns = 100, maxiters = 1000)
plot(wp)
```

![](figures/Pleiades_wpd_7_1.png)

```julia
setups = [Dict(:alg=>odex())
          Dict(:alg=>Vern7())
          Dict(:alg=>CVODE_Adams())
          Dict(:alg=>lsoda())
          Dict(:alg=>Vern6())
          Dict(:alg=>Tsit5())
          Dict(:alg=>IRKGL16(simd = false))
          Dict(:alg=>IRKGL16(simd = true))
          Dict(:alg=>ddeabm())
          Dict(:alg=>ARKODE(Sundials.Explicit(), order = 6))]
wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol,
    save_everystep = false, verbose = SciMLLogging.None(), numruns = 20)
plot(wp)
```

![](figures/Pleiades_wpd_8_1.png)



### Interpolations

```julia
setups = [Dict(:alg=>DP8())
          Dict(:alg=>Vern6())
          Dict(:alg=>Vern7())
          Dict(:alg=>Vern8())
          Dict(:alg=>Vern9())
          Dict(:alg=>IRKGL16(simd = false))
          Dict(:alg=>IRKGL16(simd = true))]
wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol, verbose = SciMLLogging.None(), numruns = 100,
    maxiters = 1000, error_estimate = :L2, dense_errors = true)
plot(wp)
```

![](figures/Pleiades_wpd_9_1.png)



## Comparison with Non-RK methods

Now let's test Tsit5 and Vern9 against parallel extrapolation methods and an
Adams-Bashforth-Moulton:

```julia
setups = [Dict(:alg=>Tsit5())
          Dict(:alg=>Vern9())
          Dict(:alg=>VCABM())
          Dict(:alg=>IRKGL16(simd = false))
          Dict(:alg=>IRKGL16(simd = true))
          Dict(:alg=>AitkenNeville(min_order = 1, max_order = 9, init_order = 4, threading = true))
          Dict(:alg=>ExtrapolationMidpointDeuflhard(
              min_order = 1, max_order = 9, init_order = 4, threading = true))
          Dict(:alg=>ExtrapolationMidpointHairerWanner(
              min_order = 2, max_order = 11, init_order = 4, threading = true))]
solnames = ["Tsit5", "Vern9", "VCABM", "IRKGL16", "IRKGL16 SIMD",
    "AitkenNeville", "Midpoint Deuflhard", "Midpoint Hairer Wanner"]
wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol, names = solnames,
    save_everystep = false, verbose = SciMLLogging.None(), numruns = 100)
plot(wp)
```

![](figures/Pleiades_wpd_10_1.png)

```julia
setups = [Dict(:alg=>ExtrapolationMidpointDeuflhard(
              min_order = 1, max_order = 9, init_order = 9, threading = false))
          Dict(:alg=>ExtrapolationMidpointHairerWanner(
              min_order = 2, max_order = 11, init_order = 4, threading = false))
          Dict(:alg=>ExtrapolationMidpointHairerWanner(
              min_order = 2, max_order = 11, init_order = 4, threading = true))
          Dict(:alg=>ExtrapolationMidpointHairerWanner(
              min_order = 2, max_order = 11, init_order = 4,
              sequence = :romberg, threading = true))
          Dict(:alg=>ExtrapolationMidpointHairerWanner(
              min_order = 2, max_order = 11, init_order = 4,
              sequence = :bulirsch, threading = true))]
solnames = ["Deuflhard", "No threads", "standard", "Romberg", "Bulirsch"]
wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol, names = solnames,
    save_everystep = false, verbose = SciMLLogging.None(), numruns = 100)
plot(wp)
```

![](figures/Pleiades_wpd_11_1.png)

```julia
setups = [Dict(:alg=>ExtrapolationMidpointHairerWanner(
              min_order = 2, max_order = 11, init_order = 10, threading = true))
          Dict(:alg=>ExtrapolationMidpointHairerWanner(
              min_order = 2, max_order = 11, init_order = 4, threading = true))
          Dict(:alg=>ExtrapolationMidpointHairerWanner(
              min_order = 5, max_order = 11, init_order = 10, threading = true))
          Dict(:alg=>ExtrapolationMidpointHairerWanner(
              min_order = 2, max_order = 15, init_order = 10, threading = true))
          Dict(:alg=>ExtrapolationMidpointHairerWanner(
              min_order = 5, max_order = 7, init_order = 6, threading = true))]
solnames = ["1", "2", "3", "4", "5"]
wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol, names = solnames,
    save_everystep = false, verbose = SciMLLogging.None(), numruns = 100)
plot(wp)
```

![](figures/Pleiades_wpd_12_1.png)



## Spectral Deferred Correction

`SDC` from OrdinaryDiffEqSDC iterates a cheap sweeper over the nodes of a
collocation problem instead of applying a fixed tableau. With the explicit-Euler
sweeper `SDCSweeper.FE`, each node update is one explicit Euler step between
adjacent nodes plus a correction integral. Every attempted step first evaluates
the right-hand side at all `M` nodes during copy initialisation and then once
per node in each of the `K` sweeps, so a step on `M` nodes costs `(K+1)*M`
evaluations: 20 for `num_sweeps = 4` and 32 for `num_sweeps = 7` on the four
nodes used here. Each sweep raises the order by about one until the collocation
order is reached, so `num_sweeps` rather than a new tableau is what changes the
accuracy. The default `SDCStepUpdate.Quadrature` step update adds one further
order, so on the default Radau-right Legendre nodes `num_nodes = 4` —
collocation order 7 — `num_sweeps = 4` gives an adaptive method of solution
order 5 and `num_sweeps = 7` reaches the collocation cap of 7. The error
estimate is the difference between the last two sweep updates, so the embedded
solution is the step update formed one sweep earlier: the 4-sweep pair is
orders 5 and 4. At `num_sweeps = 7` the embedded update is the six-sweep
value, which already reaches the same order-7 cap, so both updates are order
7 — the adaptive-order value of 6 that OrdinaryDiffEqSDC reports is the
[reported order rule](https://github.com/SciML/OrdinaryDiffEq.jl/blob/OrdinaryDiffEqSDC-v1.0.0/lib/OrdinaryDiffEqSDC/src/alg_utils.jl#L16-L35)
(solution order minus one), not the achieved order of the
[embedded update](https://github.com/SciML/OrdinaryDiffEq.jl/blob/OrdinaryDiffEqSDC-v1.0.0/lib/OrdinaryDiffEqSDC/src/sdc_perform_step.jl#L271-L287).

```julia
setups = [Dict(:alg=>Tsit5())
          Dict(:alg=>Vern9())
          Dict(:alg=>SDC(sweeper = SDCSweeper.FE, num_nodes = 4, num_sweeps = 4))
          Dict(:alg=>SDC(sweeper = SDCSweeper.FE, num_nodes = 4, num_sweeps = 7))]
solnames = ["Tsit5", "Vern9", "SDC-FE (4 nodes, 4 sweeps)", "SDC-FE (4 nodes, 7 sweeps)"]
wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol, names = solnames,
    save_everystep = false, verbose = SciMLLogging.None(), numruns = 100)
plot(wp)
```

![](figures/Pleiades_wpd_13_1.png)



How many right-hand-side evaluations does each sweep count spend, and are any of
the SDC points only reporting the accuracy of the reference trajectory? The
reference is bounded against a tighter solve first; an achieved error within an
order of magnitude of that gap is marked reference-limited.

```julia
using Statistics
tighter_ref = solve(prob, Vern9(), abstol = 1 / 10^14, reltol = 1 / 10^12,
    maxiters = 1000000)
ref_floor = mean(abs.(sol.u[end] - tighter_ref.u[end]))
println("Final-point gap between the reference and a tighter solve: ", ref_floor)
for (name, setup) in zip(solnames[3:4], setups[3:4])
    for (abstol, reltol) in zip(abstols, reltols)
        s = solve(prob, setup[:alg]; abstol = abstol, reltol = reltol)
        err = mean(abs.(s.u[end] - test_sol(s.t[end])))
        flag = err <= 10 * ref_floor ? " (reference-limited)" : ""
        println("$name abstol=$abstol reltol=$reltol: nf=$(s.stats.nf), final error=$err$flag")
    end
end
```

```
Final-point gap between the reference and a tighter solve: 5.25936689041043
1e-10
SDC-FE (4 nodes, 4 sweeps) abstol=1.0e-6 reltol=0.001: nf=1703, final error
=0.018402915497825228
SDC-FE (4 nodes, 4 sweeps) abstol=1.0e-7 reltol=0.0001: nf=2463, final erro
r=0.002868114200366389
SDC-FE (4 nodes, 4 sweeps) abstol=1.0e-8 reltol=1.0e-5: nf=3783, final erro
r=0.00020325819216038463
SDC-FE (4 nodes, 4 sweeps) abstol=1.0e-9 reltol=1.0e-6: nf=5623, final erro
r=1.952165418207708e-5
SDC-FE (4 nodes, 7 sweeps) abstol=1.0e-6 reltol=0.001: nf=1667, final error
=0.3777085801340289
SDC-FE (4 nodes, 7 sweeps) abstol=1.0e-7 reltol=0.0001: nf=2147, final erro
r=0.03090059581240198
SDC-FE (4 nodes, 7 sweeps) abstol=1.0e-8 reltol=1.0e-5: nf=2403, final erro
r=0.0028874526672832304
SDC-FE (4 nodes, 7 sweeps) abstol=1.0e-9 reltol=1.0e-6: nf=3171, final erro
r=0.001589657689081218
```





The 7-sweep method takes far fewer steps at each tolerance, but each step costs
about 1.6× more evaluations, so the two curves nearly coincide on the
error-against-work plane: around a 2e-3–3e-3 final error both sweep counts
spend roughly 2400 evaluations and about the same time, which is the one place
the extra sweeps recover their per-step cost. Elsewhere they do not. At the
loosest tolerance both spend about 1700 evaluations yet the 4-sweep run is
about twenty times more accurate, and at the tight end the 7-sweep runs never
get below a 1e-3 final error while the 4-sweep method continues to about 2e-5.
Those are endpoint errors; the audit records no per-step local estimates, so
this page cannot say how the sweep-difference estimate is calibrated against
the [tolerances the step-size controller
targets](https://docs.sciml.ai/DiffEqDocs/stable/basics/common_solver_opts/#Basic-Stepsize-Control). Neither SDC
variant is reference-limited at any tolerance: the reference trajectory agrees
with a tighter solve to about 5e-10 in the same mean-absolute final error, more
than four orders of magnitude below the smallest error either reaches here. Both explicit SDC variants sit above the Tsit5 and Vern9 lines at
every accuracy level — the repeated first-order sweeps spend more evaluations
per unit of accuracy than a purpose-built high-order Runge–Kutta step on this
smooth non-stiff problem.

## Conclusion

The OrdinaryDiffEq.jl algorithms come out as faster in each case than the ODEInterface algorithms. Overall, the Verner methods have a really good showing once again. The `CVODE_Adams` method does really well here when the tolerances are higher.


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/NonStiffODE","Pleiades_wpd.jmd")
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
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/NonStiffODE/Project.toml`
⌃ [2b5f629d] DiffEqBase v7.21.6
⌃ [f3b72e0c] DiffEqDevTools v3.6.3
⌅ [58bc7355] IRKGaussLegendre v1.0.4
  [7f56f5a3] LSODA v1.2.0
⌃ [961ee093] ModelingToolkit v11.46.1
  [54ca160b] ODEInterface v0.5.2
⌅ [09606e27] ODEInterfaceDiffEq v4.1.0
⌃ [1dea7af3] OrdinaryDiffEq v7.8.1
⌃ [89bda076] OrdinaryDiffEqAdamsBashforthMoulton v2.2.1
⌃ [bbf590c4] OrdinaryDiffEqCore v4.19.1
⌃ [becaefa8] OrdinaryDiffEqExtrapolation v2.6.4
  [5960d6e9] OrdinaryDiffEqFIRK v2.8.9
⌃ [d28bc4f8] OrdinaryDiffEqHighOrderRK v2.2.2
⌃ [1344f307] OrdinaryDiffEqLowOrderRK v2.2.6
⌃ [aadddb15] OrdinaryDiffEqSDC v1.0.0
⌃ [dc97f408] OrdinaryDiffEqSIMDRK v2.2.0
⌃ [79d7bb75] OrdinaryDiffEqVerner v2.4.2
  [65888b18] ParameterizedFunctions v5.27.2
⌃ [91a5bcdd] Plots v1.41.7
  [f517fe37] Polyester v0.7.19
⌃ [31c91b34] SciMLBenchmarks v0.2.1
  [a6db7da4] SciMLLogging v2.1.0
⌃ [90137ffa] StaticArrays v1.9.24
⌃ [c3572dad] Sundials v6.7.3
⌃ [0c5d862f] Symbolics v7.48.0
  [37e2e46d] LinearAlgebra v1.12.0
  [9a3f8284] Random v1.11.0
Info Packages marked with ⌃ and ⌅ have new versions available. Those with ⌃ may be upgradable, but those with ⌅ are restricted by compatibility constraints from upgrading. To see why use `status --outdated`
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/NonStiffODE/Manifest.toml`
⌃ [47edcb42] ADTypes v1.24.0
  [14f7f29c] AMD v0.5.4
  [6e696c72] AbstractPlutoDingetjes v1.4.1
  [1520ce14] AbstractTrees v0.4.5
  [7d9f7c33] Accessors v0.1.46
⌃ [79e6a3ab] Adapt v4.8.0
  [66dad0bd] AliasTables v1.1.3
  [ec485272] ArnoldiMethod v0.4.0
⌃ [4fba245c] ArrayInterface v7.30.2
⌃ [4c555306] ArrayLayouts v1.16.0
⌃ [aae01518] BandedMatrices v1.14.0
  [e2ed5e7c] Bijections v0.2.2
  [b2a6c25c] BinaryHeaps v1.1.0
  [caf10ac8] BipartiteGraphs v0.1.15
  [62783981] BitTwiddlingConvenienceFunctions v0.1.6
⌃ [8e7c35d0] BlockArrays v1.10.3
⌃ [70df07ce] BracketingNonlinearSolve v1.12.8
⌅ [fa961155] CEnum v0.5.0
  [2a0fbf3d] CPUSummary v0.2.7
  [fb6a15b2] CloseOpenIntervals v0.1.13
  [35d6a980] ColorSchemes v3.32.0
  [3da002f7] ColorTypes v0.12.5
⌃ [c3611d14] ColorVectorSpace v0.11.2
  [5ae59095] Colors v0.13.4
⌅ [861a8166] Combinatorics v1.0.2
  [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
  [f70d9fcc] CommonWorldInvalidations v1.2.2
  [34da2185] Compat v4.18.1
  [b152e2b5] CompositeTypes v0.1.4
  [a33af91c] CompositionsBase v0.1.2
  [2569d6c7] ConcreteStructs v0.2.8
  [187b0558] ConstructionBase v1.6.1
  [d38c429a] Contour v0.6.3
  [adafc99b] CpuId v0.3.3
  [a8cc5b0e] Crayons v4.2.0
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
⌃ [864edb3b] DataStructures v0.19.6
  [e2d170a0] DataValueInterfaces v1.0.0
  [8bb1440f] DelimitedFiles v1.9.1
⌃ [2b5f629d] DiffEqBase v7.21.6
⌃ [459566f4] DiffEqCallbacks v4.19.6
⌃ [f3b72e0c] DiffEqDevTools v3.6.3
⌃ [77a26b50] DiffEqNoiseProcess v5.36.5
  [163ba53b] DiffResults v1.1.0
⌃ [b552c78f] DiffRules v1.16.0
  [a0c0ee7d] DifferentiationInterface v0.7.22
⌃ [31c24e10] Distributions v0.25.134
⌅ [ffbed154] DocStringExtensions v0.9.5
  [5b8099bc] DomainSets v0.8.3
⌅ [7c1d4256] DynamicPolynomials v0.6.8
  [4e289a0a] EnumX v1.0.7
⌃ [f151be2c] EnzymeCore v0.8.27
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [55351af7] ExproniconLite v0.10.16
  [c87230d0] FFMPEG v0.4.6
⌃ [7034ab61] FastBroadcast v1.5.1
  [9aa1b823] FastClosures v0.3.2
  [442a2c76] FastGaussQuadrature v1.3.0
⌃ [a4df4552] FastPower v1.5.1
⌃ [1a297f60] FillArrays v1.18.2
  [64ca27bc] FindFirstFunctions v3.4.1
  [6a86dc24] FiniteDiff v2.33.0
⌅ [53c48c17] FixedPointNumbers v0.8.6
  [1fa38f19] Format v1.3.7
⌃ [f6369f11] ForwardDiff v1.4.7
  [a85aefff] FunctionMaps v0.1.2
  [069b7b12] FunctionWrappers v1.1.3
  [77dc65aa] FunctionWrappersWrappers v1.13.0
  [46192b85] GPUArraysCore v0.2.2
⌃ [28b8d3ca] GR v0.73.27
⌃ [a0844989] Gamma v1.2.0
  [86223c79] Graphs v1.15.0
⌅ [eafb193a] Highlights v0.5.3
  [3e5b6fbb] HostCPUFeatures v0.1.18
  [34004b35] HypergeometricFunctions v0.3.31
⌅ [58bc7355] IRKGaussLegendre v1.0.4
  [615f187c] IfElse v0.1.1
⌃ [3263718b] ImplicitDiscreteSolve v2.3.0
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
⌃ [ccbc3e58] JumpProcesses v10.1.1
⌃ [ba0b0d4f] Krylov v0.10.12
⌃ [2faa5264] LHLFactorization v2.2.2
  [7f56f5a3] LSODA v1.2.0
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.12
  [10f19ff3] LayoutPointers v0.1.17
⌃ [87fe0de2] LineSearch v0.1.20
⌃ [7ed4a6bd] LinearSolve v5.18.3
⌃ [2ab3a3ac] LogExpFunctions v1.0.3
⌃ [e6f89c97] LoggingExtras v1.2.0
⌃ [1914dd2f] MacroTools v0.5.16
  [d125e4d3] ManualMemory v0.1.8
  [bb5d69b7] MaybeInplace v0.1.8
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
⌃ [961ee093] ModelingToolkit v11.46.1
⌃ [7771a370] ModelingToolkitBase v1.80.0
⌃ [6bb917b9] ModelingToolkitTearing v1.20.9
  [2e0e35c7] Moshi v0.3.13
  [46d2c3a1] MuladdMacro v0.2.7
⌅ [102ac46a] MultivariatePolynomials v0.5.20
  [ffc61752] Mustache v1.1.0
⌃ [d8a4904e] MutableArithmetics v1.9.3
⌃ [77ba4419] NaNMath v1.1.5
  [8913a72c] NonlinearSolve v4.32.0
⌃ [be0214bd] NonlinearSolveBase v2.55.1
  [5959db7a] NonlinearSolveFirstOrder v2.10.0
⌃ [9a2c21bd] NonlinearSolveQuasiNewton v1.15.3
⌃ [26075421] NonlinearSolveSpectralMethods v1.8.3
  [54ca160b] ODEInterface v0.5.2
⌅ [09606e27] ODEInterfaceDiffEq v4.1.0
  [6fe1bfb0] OffsetArrays v1.18.0
⌅ [bac558e1] OrderedCollections v1.8.2
⌃ [1dea7af3] OrdinaryDiffEq v7.8.1
⌃ [89bda076] OrdinaryDiffEqAdamsBashforthMoulton v2.2.1
⌃ [6ad6398a] OrdinaryDiffEqBDF v2.4.14
⌃ [bbf590c4] OrdinaryDiffEqCore v4.19.1
⌃ [50262376] OrdinaryDiffEqDefault v2.6.2
⌃ [4302a76b] OrdinaryDiffEqDifferentiation v3.12.5
⌃ [becaefa8] OrdinaryDiffEqExtrapolation v2.6.4
  [5960d6e9] OrdinaryDiffEqFIRK v2.8.9
⌃ [d28bc4f8] OrdinaryDiffEqHighOrderRK v2.2.2
⌃ [1344f307] OrdinaryDiffEqLowOrderRK v2.2.6
⌃ [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.9.10
  [43230ef6] OrdinaryDiffEqRosenbrock v2.7.5
  [b4bd8bb3] OrdinaryDiffEqRosenbrockTableaus v2.4.2
⌃ [aadddb15] OrdinaryDiffEqSDC v1.0.0
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.9.8
⌃ [dc97f408] OrdinaryDiffEqSIMDRK v2.2.0
⌃ [b1df2697] OrdinaryDiffEqTsit5 v2.1.5
⌃ [79d7bb75] OrdinaryDiffEqVerner v2.4.2
  [90014a1f] PDMats v0.11.41
  [65888b18] ParameterizedFunctions v5.27.2
⌅ [d96e819e] Parameters v0.12.3
⌅ [69de0a69] Parsers v2.8.11
  [ccf2f8ad] PlotThemes v3.3.0
  [995b91a9] PlotUtils v1.5.1
⌃ [91a5bcdd] Plots v1.41.7
⌃ [e409e4f3] PoissonRandom v0.4.14
  [f517fe37] Polyester v0.7.19
  [1d0040c9] PolyesterWeave v0.2.2
  [2dfb63ee] PooledArrays v1.4.3
⌃ [d236fae5] PreallocationTools v1.7.1
⌃ [aea7be01] PrecompileTools v1.3.4
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [27ebfcd6] Primes v0.5.7
  [43287f4e] PtrArrays v1.4.0
⌃ [0c0d3e7f] PureKLU v1.6.0
  [1fd47b50] QuadGK v2.11.3
⌃ [a3311ec8] ReactantCore v0.1.26
  [988b38a3] ReadOnlyArrays v0.2.0
  [795d4caa] ReadOnlyDicts v1.0.1
  [3cdcf5f2] RecipesBase v1.4.0
  [01d81517] RecipesPipeline v0.6.12
⌃ [731186ca] RecursiveArrayTools v4.5.6
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
  [ae5879a3] ResettableStacks v1.4.0
  [9fe22ead] RespecializeParams v1.3.0
  [79098fc4] Rmath v0.9.0
  [47965b36] RootedTrees v2.27.0
⌃ [f2b01f46] Roots v3.0.14
  [7e49a35a] RuntimeGeneratedFunctions v0.5.27
  [9dfe8606] SCCNonlinearSolve v1.16.0
⌃ [fdea26ae] SIMD v3.8.2
  [94e857df] SIMDTypes v0.1.0
  [476501e8] SLEEFPirates v0.6.46
⌃ [0bca4576] SciMLBase v3.58.0
⌃ [31c91b34] SciMLBenchmarks v0.2.1
  [19f34311] SciMLJacobianOperators v0.1.20
  [a6db7da4] SciMLLogging v2.1.0
⌃ [c0aeaf25] SciMLOperators v1.30.4
  [431bcebd] SciMLPublic v1.3.0
  [53ae85a6] SciMLStructures v1.10.6
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [992d4aef] Showoff v1.1.1
  [727e6d20] SimpleNonlinearSolve v2.14.6
  [699a6c99] SimpleTraits v0.9.6
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
⌃ [a57abbd0] SparseColumnPivotedQR v2.1.8
⌃ [0a514795] SparseMatrixColorings v0.4.29
⌃ [276daf66] SpecialFunctions v2.9.1
⌅ [0c0c59c1] StarAlgebras v0.3.1
  [64909d44] StateSelection v1.11.1
  [aedffcd0] Static v1.4.6
  [0d7ed370] StaticArrayInterface v1.10.0
⌃ [90137ffa] StaticArrays v1.9.24
  [1e83bf80] StaticArraysCore v1.4.5
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
⌃ [2913bbd2] StatsBase v0.34.13
⌃ [4c63d2b9] StatsFuns v2.2.1
  [7792a7ef] StrideArraysCore v0.5.9
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
⌃ [09ab397b] StructArrays v0.7.4
⌃ [c3572dad] Sundials v6.7.3
⌃ [2efcf032] SymbolicIndexingInterface v0.3.56
⌃ [19f23fe9] SymbolicLimits v1.2.2
⌃ [d1185830] SymbolicUtils v4.55.0
⌃ [0c5d862f] Symbolics v7.48.0
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [62fd8b95] TensorCore v0.1.1
  [8ea1fca8] TermInterface v2.0.1
  [8290d209] ThreadingUtilities v0.5.7
⌃ [a759f4b9] TimerOutputs v1.2.2
  [781d530d] TruncatedStacktraces v1.4.0
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
  [41fe7b60] Unzip v0.2.0
  [3d5dd08c] VectorizationBase v0.21.74
⌃ [d30d5f5c] WeakCacheSets v0.1.0
  [44d3d7a6] Weave v0.10.12
⌃ [ddb6d928] YAML v0.4.17
⌃ [6e34b625] Bzip2_jll v1.0.9+0
  [83423d85] Cairo_jll v1.18.8+1
  [ee1fde0b] Dbus_jll v1.16.2+0
  [2702e6a9] EpollShim_jll v0.0.20230411+1
⌃ [2e619515] Expat_jll v2.10.0+0
⌃ [b22a6f82] FFMPEG_jll v9.0.2+0
⌃ [a3f928ae] Fontconfig_jll v2.18.3+0
  [d7e528f0] FreeType2_jll v2.15.0+0
  [559328eb] FriBidi_jll v1.0.19+0
  [0656b61e] GLFW_jll v3.5.1+0
⌅ [d2c73de3] GR_jll v0.73.27+0
⌅ [b0724c58] GettextRuntime_jll v0.22.4+0
⌅ [61579ee1] Ghostscript_jll v9.55.1+0
⌃ [7746bdde] Glib_jll v2.90.1+0
  [3b182d85] Graphite2_jll v1.3.16+0
⌃ [2e76f6c2] HarfBuzz_jll v100.15001.0+0
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
  [aacddb02] JpegTurbo_jll v3.2.1+0
⌃ [c1c5ebd0] LAME_jll v3.100.3+0
⌃ [88015f11] LERC_jll v4.3.0+0
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
⌃ [aae0fff6] LSODA_jll v0.1.2+0
⌅ [e9f186c6] Libffi_jll v3.4.7+0
⌃ [7e76a0d4] Libglvnd_jll v1.7.1+1
⌃ [94ce4f54] Libiconv_jll v1.18.0+0
  [4b2f31a3] Libmount_jll v2.42.4+0
  [89763e89] Libtiff_jll v4.7.3+0
  [38a345b3] Libuuid_jll v2.42.4+0
  [856f044c] MKL_jll v2025.2.0+0
  [c771fb93] ODEInterface_jll v0.0.2+2
  [e7412a2a] Ogg_jll v1.3.6+0
⌃ [656ef2d0] OpenBLAS32_jll v0.3.34+1
  [efe28fd5] OpenSpecFun_jll v0.5.6+0
  [91d4177d] Opus_jll v1.6.1+0
⌃ [36c8627f] Pango_jll v1.58.2+0
  [30392449] Pixman_jll v0.46.4+0
  [c0090381] Qt6Base_jll v6.10.2+2
  [629bc702] Qt6Declarative_jll v6.10.2+2
  [ce943373] Qt6ShaderTools_jll v6.10.2+1
  [6de9746b] Qt6Svg_jll v6.10.2+0
  [e99dba38] Qt6Wayland_jll v6.10.2+1
  [f50d1b31] Rmath_jll v0.5.2+0
  [ca45d3f4] SuiteSparse32_jll v7.12.1+1
⌃ [fb77eaff] Sundials_jll v7.5.0+0
  [a44049a8] Vulkan_Loader_jll v1.3.243+0
  [a2964d1f] Wayland_jll v1.24.0+0
⌃ [ffd25f8a] XZ_jll v5.8.4+0
  [f67eecfb] Xorg_libICE_jll v1.1.2+0
  [c834827a] Xorg_libSM_jll v1.2.6+0
⌃ [4f6342f7] Xorg_libX11_jll v1.8.14+0
  [0c0b7dd1] Xorg_libXau_jll v1.0.13+0
⌃ [935fb764] Xorg_libXcursor_jll v1.2.4+0
  [a3789734] Xorg_libXdmcp_jll v1.1.6+0
  [1082639a] Xorg_libXext_jll v1.3.8+0
  [d091e8ba] Xorg_libXfixes_jll v6.0.2+0
  [a51aa0fd] Xorg_libXi_jll v1.8.5+0
  [d1454406] Xorg_libXinerama_jll v1.1.7+0
  [ec84b674] Xorg_libXrandr_jll v1.5.6+0
  [ea2f1a96] Xorg_libXrender_jll v0.9.13+0
⌃ [a65dc6b1] Xorg_libpciaccess_jll v0.19.0+0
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
⌃ [3161d3a3] Zstd_jll v1.5.7+1
  [35ca27e7] eudev_jll v3.2.14+0
⌅ [214eeab7] fzf_jll v0.61.1+0
  [a4ae2306] libaom_jll v3.15.3+0
  [0ac62f75] libass_jll v0.17.5+0
  [1183f4f0] libdecor_jll v0.2.2+0
  [8e53e030] libdrm_jll v2.4.134+0
  [2db6ffa8] libevdev_jll v1.13.4+0
⌅ [f638f0a6] libfdk_aac_jll v2.0.4+0
⌃ [36db933b] libinput_jll v1.28.1+0
  [b53b4c65] libpng_jll v1.6.59+1
  [9a156e7d] libva_jll v2.24.1+0
  [f27f6e37] libvorbis_jll v1.3.8+0
  [009596ad] mtdev_jll v1.1.7+0
  [1317d2d5] oneTBB_jll v2023.1.0+0
⌅ [1270edf5] x264_jll v10164.0.1+0
⌅ [dfaa095f] x265_jll v4.1.0+0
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

