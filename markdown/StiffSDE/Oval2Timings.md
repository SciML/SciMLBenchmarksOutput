---
author: "Chris Rackauckas"
title: "Oval2 Timings"
---
```julia
using StochasticDiffEq, SDEProblemLibrary, Random, Base.Threads
import OrdinaryDiffEqCore: PIController
using SciMLLogging
prob = SDEProblemLibrary.oval2ModelExample(largeFluctuations=true,useBigs=false)
prob_func(prob, ctx) = remake(prob, seed = ctx.sim_id)
prob = EnsembleProblem(remake(prob,tspan=(0.0,1.0)),prob_func=prob_func)
js = 16:21
dts = 1.0 ./ 2.0 .^ (js)
trajectories = 1000
fails = fill(-1, length(dts), 3)
times = fill(NaN, length(dts), 3)
adaptive_runs = NamedTuple{(:label, :time, :numfails),Tuple{String,Float64,Int}}[]
function time_adaptive!(label, alg; abstol, reltol)
  solve(prob,alg,EnsembleThreads(),abstol=abstol,reltol=reltol,maxiters=Int(1e11),controller=PIController(alg; qmax=1.125),save_everystep=false,trajectories=Threads.nthreads())
  adaptive_time = @elapsed sol = solve(prob,alg,EnsembleThreads(),abstol=abstol,reltol=reltol,maxiters=Int(1e11),controller=PIController(alg; qmax=1.125),save_everystep=false,trajectories=trajectories)
  numfails = sum([Int(any(isnan,sol.u[i]) || sol.u[i].t[end] != 1) for i in 1:trajectories])
  push!(adaptive_runs, (; label, time = adaptive_time, numfails))
  println("The number of Adaptive Fails is $numfails. Elapsed time was $adaptive_time")
end
```

```
time_adaptive! (generic function with 1 method)
```





This page times 1000 trajectories of the Oval2 model on $t \in [0, 1]$. A trajectory counts
as failed if its final state contains `NaN` or it stops before $t = 1$. The adaptive runs
use several Rössler SRI methods. The fixed-step runs set `adaptive = false`
and sweep $\Delta t = 2^{-16}, \dots, 2^{-21}$ ($2^{-17}, \dots, 2^{-21}$ for the implicit
methods, $2^{-16}, \dots, 2^{-19}$ for `SRIW1`). The final plot shows the elapsed time of the
explicit fixed-step methods against $\Delta t$, the fastest adaptive run without failures
(dashed), and red dots at the largest $\Delta t$ at which each fixed-step method has no
failed trajectories.

## Timing Runs

```julia
time_adaptive!("SRIW1 (abstol = 2^-13, reltol = 2^-7)", SRIW1(); abstol=2.0^(-13), reltol=2.0^(-7))
```

```
The number of Adaptive Fails is 0. Elapsed time was 1.411790391
```



```julia
time_adaptive!("SRI(error_terms = 2) (abstol = 2^-13, reltol = 2^-7)", SRI(error_terms=2); abstol=2.0^(-13), reltol=2.0^(-7))
```

```
The number of Adaptive Fails is 0. Elapsed time was 3.015634327
```



```julia
time_adaptive!("SRI (abstol = 2^-14, reltol = 2^-18)", SRI(); abstol=2.0^(-14), reltol=2.0^(-18))
```

```
The number of Adaptive Fails is 0. Elapsed time was 37.811578388
```



```julia
time_adaptive!("SRI(tableau = constructSRIOpt1()) (abstol = 2^-7, reltol = 2^-4)", SRI(tableau=StochasticDiffEq.constructSRIOpt1()); abstol=2.0^(-7), reltol=2.0^(-4))
```

```
The number of Adaptive Fails is 0. Elapsed time was 0.394167389
```



```julia
time_adaptive!("SOSRI (abstol = 2^-7, reltol = 2^-4)", SOSRI(); abstol=2.0^(-7), reltol=2.0^(-4))
```

```
The number of Adaptive Fails is 0. Elapsed time was 0.223687883
```



```julia
time_adaptive!("SOSRI (abstol = 2^-7, reltol = 2^-6)", SOSRI(); abstol=2.0^(-7), reltol=2.0^(-6))
```

```
The number of Adaptive Fails is 0. Elapsed time was 0.206259777
```



```julia
time_adaptive!("SOSRI (abstol = 2^-12, reltol = 2^-15)", SOSRI(); abstol=2.0^(-12), reltol=2.0^(-15))
```

```
The number of Adaptive Fails is 0. Elapsed time was 3.774751906
```



```julia
time_adaptive!("SOSRI (abstol = 2^-13, reltol = 2^-7)", SOSRI(); abstol=2.0^(-13), reltol=2.0^(-7))
```

```
The number of Adaptive Fails is 0. Elapsed time was 0.441815645
```



```julia
time_adaptive!("SOSRI (abstol = 2^-12, reltol = 2^-15)", SOSRI(); abstol=2.0^(-12), reltol=2.0^(-15))
```

```
The number of Adaptive Fails is 0. Elapsed time was 4.099228891
```



```julia
time_adaptive!("SOSRI2 (abstol = 2^-12, reltol = 2^-15)", SOSRI2(); abstol=2.0^(-12), reltol=2.0^(-15))
```

```
The number of Adaptive Fails is 0. Elapsed time was 4.230031367
```



```julia
time_adaptive!("SOSRI2 (abstol = 2^-13, reltol = 2^-11)", SOSRI2(); abstol=2.0^(-13), reltol=2.0^(-11))
```

```
The number of Adaptive Fails is 0. Elapsed time was 2.329598241
```



```julia
time_adaptive!("SOSRI2 (abstol = 2^-13, reltol = 2^-11)", SOSRI2(); abstol=2.0^(-13), reltol=2.0^(-11))
```

```
The number of Adaptive Fails is 0. Elapsed time was 2.434839639
```



```julia
for j in eachindex(js)
  println("j = $j")
  sol =solve(prob,EM(),EnsembleThreads(),dt=dts[j],maxiters=Int(1e11),save_everystep=false,verbose=SciMLLogging.None(),trajectories=Threads.nthreads())
  t1 = @elapsed sol = solve(prob,EM(),EnsembleThreads(),dt=dts[j],maxiters=Int(1e11),save_everystep=false,verbose=SciMLLogging.None(),trajectories=trajectories)
  numfails = sum([Int(any(isnan,sol.u[i]) || sol.u[i].t[end] != 1) for i in 1:trajectories])
  println("The number of Euler-Maruyama Fails is $numfails. Elapsed time was $t1")
  fails[j,1] = numfails
  times[j,1] = t1
end
```

```
j = 1
The number of Euler-Maruyama Fails is 10. Elapsed time was 2.605318105
j = 2
The number of Euler-Maruyama Fails is 1. Elapsed time was 5.352597489
j = 3
The number of Euler-Maruyama Fails is 1. Elapsed time was 10.879678835
j = 4
The number of Euler-Maruyama Fails is 0. Elapsed time was 21.647647731
j = 5
The number of Euler-Maruyama Fails is 0. Elapsed time was 42.78149295
j = 6
The number of Euler-Maruyama Fails is 0. Elapsed time was 85.868771782
```



```julia
for j in 1:4
  println("j = $j")
  sol =solve(prob,SRIW1(),EnsembleThreads(),dt=dts[j],adaptive=false,maxiters=Int(1e11),save_everystep=false,verbose=SciMLLogging.None(),trajectories=Threads.nthreads())
  t1 = @elapsed sol = solve(prob,SRIW1(),EnsembleThreads(),dt=dts[j],adaptive=false,maxiters=Int(1e11),save_everystep=false,verbose=SciMLLogging.None(),trajectories=trajectories)
  numfails = sum([Int(any(isnan,sol.u[i]) || sol.u[i].t[end] != 1) for i in 1:trajectories])
  println("The number of SRIW1 Fails is $numfails. Elapsed time was $t1")
  fails[j,3] = numfails
  times[j,3] = t1
end
```

```
j = 1
The number of SRIW1 Fails is 8. Elapsed time was 5.756627358
j = 2
The number of SRIW1 Fails is 4. Elapsed time was 11.92177247
j = 3
The number of SRIW1 Fails is 2. Elapsed time was 23.586792368
j = 4
The number of SRIW1 Fails is 0. Elapsed time was 47.206917818
```



```julia
js_imp = 17:21
dts_imp = 1.0 ./ 2.0 .^ (js_imp)
fails_imp = fill(-1, length(dts_imp), 2)
times_imp = fill(NaN, length(dts_imp), 2)
for j in eachindex(dts_imp)
  println("j = $j")
  sol =solve(prob,ImplicitEM(),EnsembleThreads(),dt=dts_imp[j],adaptive=false,maxiters=Int(1e11),save_everystep=false,verbose=SciMLLogging.None(),trajectories=Threads.nthreads())
  t1 = @elapsed sol = solve(prob,ImplicitEM(),EnsembleThreads(),dt=dts_imp[j],adaptive=false,maxiters=Int(1e11),save_everystep=false,verbose=SciMLLogging.None(),trajectories=trajectories)
  numfails = sum([Int(any(isnan,sol.u[i]) || sol.u[i].t[end] != 1) for i in 1:trajectories])
  println("The number of Implicit-EM Fails is $numfails. Elapsed time was $t1")
  fails_imp[j,1] = numfails
  times_imp[j,1] = t1
end
```

```
j = 1
The number of Implicit-EM Fails is 0. Elapsed time was 68.896571687
j = 2
The number of Implicit-EM Fails is 0. Elapsed time was 138.216579037
j = 3
The number of Implicit-EM Fails is 0. Elapsed time was 273.012958422
j = 4
The number of Implicit-EM Fails is 0. Elapsed time was 544.280612649
j = 5
The number of Implicit-EM Fails is 0. Elapsed time was 1079.80834381
```



```julia
for j in eachindex(dts_imp)
  println("j = $j")
  sol =solve(prob,ImplicitRKMil(),EnsembleThreads(),dt=dts_imp[j],adaptive=false,maxiters=Int(1e11),save_everystep=false,verbose=SciMLLogging.None(),trajectories=Threads.nthreads())
  t1 = @elapsed sol = solve(prob,ImplicitRKMil(),EnsembleThreads(),dt=dts_imp[j],adaptive=false,maxiters=Int(1e11),save_everystep=false,verbose=SciMLLogging.None(),trajectories=trajectories)
  numfails = sum([Int(any(isnan,sol.u[i]) || sol.u[i].t[end] != 1) for i in 1:trajectories])
  println("The number of Implicit-RKMil Fails is $numfails. Elapsed time was $t1")
  fails_imp[j,2] = numfails
  times_imp[j,2] = t1
end
```

```
j = 1
The number of Implicit-RKMil Fails is 0. Elapsed time was 70.98794725
j = 2
The number of Implicit-RKMil Fails is 0. Elapsed time was 142.815382266
j = 3
The number of Implicit-RKMil Fails is 0. Elapsed time was 280.004569501
j = 4
The number of Implicit-RKMil Fails is 0. Elapsed time was 556.79169261
j = 5
The number of Implicit-RKMil Fails is 0. Elapsed time was 1126.386368266
```



```julia
for j in eachindex(dts)
  println("j = $j")
  sol =solve(prob,RKMil(),EnsembleThreads(),dt=dts[j],adaptive=false,maxiters=Int(1e11),save_everystep=false,verbose=SciMLLogging.None(),trajectories=Threads.nthreads())
  t1 = @elapsed sol = solve(prob,RKMil(),EnsembleThreads(),dt=dts[j],adaptive=false,maxiters=Int(1e11),save_everystep=false,verbose=SciMLLogging.None(),trajectories=trajectories)
  numfails = sum([Int(any(isnan,sol.u[i]) || sol.u[i].t[end] != 1) for i in 1:trajectories])
  println("The number of RKMil Fails is $numfails. Elapsed time was $t1")
  fails[j,2] = numfails
  times[j,2] = t1
end
```

```
j = 1
The number of RKMil Fails is 10. Elapsed time was 2.535017985
j = 2
The number of RKMil Fails is 1. Elapsed time was 6.007230675
j = 3
The number of RKMil Fails is 1. Elapsed time was 12.461222214
j = 4
The number of RKMil Fails is 0. Elapsed time was 22.865894036
j = 5
The number of RKMil Fails is 0. Elapsed time was 45.057560292
j = 6
The number of RKMil Fails is 0. Elapsed time was 89.695969761
```



```julia
using Plots, LaTeXStrings
best_adaptive_time, best_adaptive_idx = findmin(r -> r.numfails == 0 ? r.time : Inf, adaptive_runs)
best_adaptive_run = isfinite(best_adaptive_time) ? adaptive_runs[best_adaptive_idx].label : "no failure-free adaptive run"
lw = 3
p2 = plot(dts,times,xscale=:log2,yscale=:log2,guidefont=font(16),tickfont=font(14),yguide="Elapsed Time (s)",xguide=L"Chosen $\Delta t$",linewidth=lw,lab=["Euler-Maruyama" "RK-Mil" "RosslerSRI"],legendfont=font(14))
plot!(dts,fill(best_adaptive_time, length(dts)),linewidth=lw,line=:dash,lab=best_adaptive_run)
stable = map(1:3) do i
    ok = findall(==(0), fails[:, i])
    isempty(ok) ? nothing : ok[argmax(dts[ok])]
end
stable_idxs = [(j,i) for (i,j) in enumerate(stable) if j !== nothing]
scatter!(Float64[dts[j] for (j,i) in stable_idxs],Float64[times[j,i] for (j,i) in stable_idxs],markersize=20,c=:red,lab="")
plot(p2,size=(800,800))
```

![](figures/Oval2Timings_19_1.png)

```julia
method_names = ["Euler-Maruyama", "RKMil", "SRIW1"]
imp_names = ["ImplicitEM", "ImplicitRKMil"]
fmt_dt(dt) = "2^-$(round(Int, -log2(dt)))"
println("Verdict computed from the stored failure and timing data:")
for i in 1:3
    tested = [j for j in eachindex(dts) if fails[j, i] != -1]
    passing = [j for j in tested if fails[j, i] == 0]
    if isempty(passing)
        println("  $(method_names[i]): failed trajectories at every tested Δt")
    else
        jcoarse = passing[argmax(dts[passing])]
        failing = [j for j in tested if fails[j, i] > 0]
        largest_failing = isempty(failing) ? "none" : fmt_dt(maximum(dts[failing]))
        println("  $(method_names[i]): failures on $(length(failing)) of $(length(tested)) tested Δt (largest failing Δt = $largest_failing); coarsest failure-free Δt = $(fmt_dt(dts[jcoarse])) ($(round(times[jcoarse, i]; sigdigits = 3)) s)")
    end
end
for i in 1:2
    clean_imp = [j for j in eachindex(dts_imp) if fails_imp[j, i] == 0]
    fastest = isempty(clean_imp) ? "none" : "$(round(minimum(times_imp[clean_imp, i]); sigdigits = 3)) s"
    println("  $(imp_names[i]): $(sum(fails_imp[:, i])) failed trajectories over all $(length(dts_imp)) tested Δt; fastest failure-free run = $fastest")
end
fixed_successes = NamedTuple{(:label, :dt, :time),Tuple{String,Float64,Float64}}[]
for i in 1:3, j in eachindex(dts)
    fails[j, i] == 0 && push!(fixed_successes, (; label = method_names[i], dt = dts[j], time = times[j, i]))
end
for i in 1:2, j in eachindex(dts_imp)
    fails_imp[j, i] == 0 && push!(fixed_successes, (; label = imp_names[i], dt = dts_imp[j], time = times_imp[j, i]))
end
cheapest = isempty(fixed_successes) ? nothing : argmin(r -> r.time, fixed_successes)
if cheapest === nothing
    println("  No failure-free fixed-step run exists among the tested methods and step sizes")
else
    println("  Cheapest failure-free fixed-step run: $(cheapest.label) at Δt = $(fmt_dt(cheapest.dt)) ($(round(cheapest.time; sigdigits = 3)) s)")
end
if isfinite(best_adaptive_time)
    println("  Fastest adaptive run without failures: $best_adaptive_run ($(round(best_adaptive_time; sigdigits = 3)) s)")
    if cheapest === nothing
        println("  No failure-free fixed-step baseline exists, so no fixed-step/adaptive ratio is reported")
    else
        ratio = cheapest.time / best_adaptive_time
        magnitude_note = ratio > 10 ? " (more than an order of magnitude faster)" : ""
        println("  Ratio of cheapest failure-free fixed-step to fastest adaptive: $(round(ratio; sigdigits = 3))$magnitude_note")
    end
else
    println("  No adaptive run completed without failures")
end
```

```
Verdict computed from the stored failure and timing data:
  Euler-Maruyama: failures on 3 of 6 tested Δt (largest failing Δt = 2^-16)
; coarsest failure-free Δt = 2^-19 (21.6 s)
  RKMil: failures on 3 of 6 tested Δt (largest failing Δt = 2^-16); coarses
t failure-free Δt = 2^-19 (22.9 s)
  SRIW1: failures on 3 of 4 tested Δt (largest failing Δt = 2^-16); coarses
t failure-free Δt = 2^-19 (47.2 s)
  ImplicitEM: 0 failed trajectories over all 5 tested Δt; fastest failure-f
ree run = 68.9 s
  ImplicitRKMil: 0 failed trajectories over all 5 tested Δt; fastest failur
e-free run = 71.0 s
  Cheapest failure-free fixed-step run: Euler-Maruyama at Δt = 2^-19 (21.6 
s)
  Fastest adaptive run without failures: SOSRI (abstol = 2^-7, reltol = 2^-
6) (0.206 s)
  Ratio of cheapest failure-free fixed-step to fastest adaptive: 105.0 (mor
e than an order of magnitude faster)
```





## Conclusion

The summary above computes every printed quantity from the stored failure counts and
timings. For each explicit fixed-step method it reports how many of the tested
$\Delta t$ produce failed trajectories, the largest tested $\Delta t$ with failures,
and the coarsest failure-free $\Delta t$ together with its elapsed time. For each
implicit method it reports the failed-trajectory total over all tested $\Delta t$ and
the fastest failure-free run. It then reports the cheapest failure-free run across all
measured fixed-step methods and step sizes and the ratio of that run's time to the
fastest failure-free adaptive run; when either side of that comparison has no
failure-free run the summary says so instead of printing a ratio. Read the printed
lines for what holds in the latest weave; absolute wall-clock times vary with machine
load.


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/StiffSDE","Oval2Timings.jmd")
```

Computer Information:

```
Julia Version 1.12.7
Commit 6d172b025e4 (2026-08-15 08:05 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 10 × 12th Gen Intel(R) Core(TM) i5-12600
  WORD_SIZE: 64
  LLVM: libLLVM-18.1.7 (ORCJIT, alderlake)
  GC: Built with stock GC
Threads: 10 default, 1 interactive, 10 GC (on 10 virtual cores)
Environment:
  JULIA_NUM_THREADS = auto

```

Package Information:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/StiffSDE/Project.toml`
  [f3b72e0c] DiffEqDevTools v5.0.0
  [77a26b50] DiffEqNoiseProcess v5.36.7
  [b964fa9f] LaTeXStrings v1.4.1
⌃ [bbf590c4] OrdinaryDiffEqCore v4.23.1
  [91a5bcdd] Plots v1.41.11
⌃ [c72e72a9] SDEProblemLibrary v1.2.5
⌃ [0bca4576] SciMLBase v3.63.1
  [31c91b34] SciMLBenchmarks v0.2.3
⌃ [a6db7da4] SciMLLogging v2.1.1
  [10745b16] Statistics v1.11.5
  [789caeaf] StochasticDiffEq v7.2.1
  [37e2e46d] LinearAlgebra v1.12.0
  [9a3f8284] Random v1.11.0
Info Packages marked with ⌃ have new versions available and may be upgradable.
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/StiffSDE/Manifest.toml`
  [47edcb42] ADTypes v1.25.1
  [14f7f29c] AMD v0.5.4
  [7d9f7c33] Accessors v0.1.46
  [79e6a3ab] Adapt v4.8.1
  [66dad0bd] AliasTables v1.1.3
  [ec485272] ArnoldiMethod v0.4.0
  [4fba245c] ArrayInterface v7.31.0
  [b2a6c25c] BinaryHeaps v1.1.0
⌃ [70df07ce] BracketingNonlinearSolve v1.15.1
  [35d6a980] ColorSchemes v3.32.0
  [3da002f7] ColorTypes v0.12.5
  [c3611d14] ColorVectorSpace v0.11.3
  [5ae59095] Colors v0.13.4
  [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
  [34da2185] Compat v4.18.1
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
  [f3b72e0c] DiffEqDevTools v5.0.0
  [77a26b50] DiffEqNoiseProcess v5.36.7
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
  [7034ab61] FastBroadcast v2.0.0
  [9aa1b823] FastClosures v0.3.2
  [a4df4552] FastPower v1.5.3
  [1a297f60] FillArrays v1.19.0
  [64ca27bc] FindFirstFunctions v3.4.2
  [6a86dc24] FiniteDiff v2.33.1
  [53c48c17] FixedPointNumbers v0.9.4
  [1fa38f19] Format v1.3.7
  [f6369f11] ForwardDiff v1.5.1
  [069b7b12] FunctionWrappers v1.1.3
  [77dc65aa] FunctionWrappersWrappers v1.13.1
  [46192b85] GPUArraysCore v0.2.2
  [28b8d3ca] GR v0.73.30
  [a0844989] Gamma v1.2.2
  [86223c79] Graphs v1.15.0
⌅ [eafb193a] Highlights v0.5.3
  [34004b35] HypergeometricFunctions v0.3.31
  [d25df0c9] Inflate v0.1.5
  [842dd82b] InlineStrings v2.0.1
  [3587e190] InverseFunctions v0.1.18
  [41ab1584] InvertedIndices v1.3.1
  [92d709cd] IrrationalConstants v0.2.7
  [82899510] IteratorInterfaceExtensions v1.0.0
  [1019f520] JLFzf v0.1.11
  [692b3bcd] JLLWrappers v1.8.0
⌅ [682c06a0] JSON v0.21.4
  [ccbc3e58] JumpProcesses v10.3.0
⌃ [ba0b0d4f] Krylov v0.10.13
  [2faa5264] LHLFactorization v2.6.0
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.18
  [21706172] LazyJLLWrappers v1.2.7
⌃ [87fe0de2] LineSearch v0.1.22
⌃ [7ed4a6bd] LinearSolve v5.23.0
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [1914dd2f] MacroTools v0.5.17
  [bb5d69b7] MaybeInplace v0.1.9
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
  [46d2c3a1] MuladdMacro v0.2.8
  [ffc61752] Mustache v1.1.0
  [77ba4419] NaNMath v1.2.0
⌃ [8913a72c] NonlinearSolve v4.34.0
⌃ [be0214bd] NonlinearSolveBase v2.58.2
⌃ [5959db7a] NonlinearSolveFirstOrder v2.11.2
  [9a2c21bd] NonlinearSolveQuasiNewton v1.17.2
  [26075421] NonlinearSolveSpectralMethods v1.9.1
  [bac558e1] OrderedCollections v2.0.3
⌃ [bbf590c4] OrdinaryDiffEqCore v4.23.1
⌃ [4302a76b] OrdinaryDiffEqDifferentiation v3.16.2
⌃ [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.13.0
  [90014a1f] PDMats v0.11.41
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
  [43287f4e] PtrArrays v1.4.0
  [0c0d3e7f] PureKLU v1.8.0
  [1fd47b50] QuadGK v2.11.3
  [a3311ec8] ReactantCore v0.1.28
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
⌃ [c72e72a9] SDEProblemLibrary v1.2.5
⌃ [0bca4576] SciMLBase v3.63.1
  [b3e5b1b7] SciMLBenchmarkTools v1.2.0
  [31c91b34] SciMLBenchmarks v0.2.3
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
  [699a6c99] SimpleTraits v0.9.6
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

