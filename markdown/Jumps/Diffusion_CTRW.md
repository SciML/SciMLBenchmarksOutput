---
author: "Samuel Isaacson, Chris Rackauckas"
title: "Diffusion (Continuous-Time Random Walk) Model"
---
```julia
using Catalyst, JumpProcesses, JumpProblemLibrary, Plots, Statistics, DataFrames
```




# Model and example solutions

Here we implement a 1D continuous time random walk approximation of diffusion
for $N$ lattice sites on $\left[0,1\right]$, with reflecting boundary conditions
at $x=0$ and $x=1$. Note that our goal is to benchmark the non-spatial
well-mixed stochastic simulation algorithms (SSAs), so we do not benchmark the
spatial SSAs too here.

```julia
N = 256
h = 1 / N
tf = 0.01
methods = (Direct(), FRM(), SortingDirect(), NRM(), DirectCR(),
    RSSA(), RSSACR(), Coevolve(), RDirect())
shortlabels = [string(leg)[15:(end - 2)] for leg in methods]
jprob = JumpProblemLibrary.prob_jump_diffnetwork
rn = jprob.network(N)
u0 = jprob.u0(rn, N)
rates = [:K => 1 / (h * h)]
ploth = plot(reuse = false)
for (i, method) in enumerate(methods)
    println("Benchmarking method: ", method)
    jump_prob = JumpProblem(
        rn, u0, (0.0, tf), rates; aggregator = method, save_positions = (false, false)
    )
    sol = solve(jump_prob, SSAStepper(); saveat = tf/1000.0)
    plot!(ploth, sol.t, sol[Int(N//2), :], label = shortlabels[i])
end
plot!(ploth, title = "Population at middle lattice site", xlabel = "time")
```

```
Benchmarking method: JumpProcesses.Direct()
Benchmarking method: JumpProcesses.FRM()
Benchmarking method: JumpProcesses.SortingDirect()
Benchmarking method: JumpProcesses.NRM()
Benchmarking method: JumpProcesses.DirectCR()
Benchmarking method: JumpProcesses.RSSA()
Benchmarking method: JumpProcesses.RSSACR()
Benchmarking method: JumpProcesses.Coevolve()
Benchmarking method: JumpProcesses.RDirect()
```


![](figures/Diffusion_CTRW_2_1.png)



# Benchmarking performance of the methods

```julia
function run_benchmark!(t, jump_prob, stepper)
    sol = solve(jump_prob, stepper)
    @inbounds for i in 1:length(t)
        t[i] = @elapsed (sol = solve(jump_prob, stepper))
    end
end
```

```
run_benchmark! (generic function with 1 method)
```



```julia
nsims = 50
benchmarks = Vector{Vector{Float64}}()
for method in methods
    jump_prob = JumpProblem(
        rn, u0, (0.0, tf), rates; aggregator = method, save_positions = (false, false)
    )
    stepper = SSAStepper()
    t = Vector{Float64}(undef, nsims)
    run_benchmark!(t, jump_prob, stepper)
    push!(benchmarks, t)
end
```


```julia
medtimes = Vector{Float64}(undef, length(methods))
stdtimes = Vector{Float64}(undef, length(methods))
avgtimes = Vector{Float64}(undef, length(methods))
for i in 1:length(methods)
    medtimes[i] = median(benchmarks[i])
    avgtimes[i] = mean(benchmarks[i])
    stdtimes[i] = std(benchmarks[i])
end

df = DataFrame(
    names = shortlabels, medtimes = medtimes, relmedtimes = (medtimes/medtimes[1]),
    avgtimes = avgtimes, std = stdtimes, cv = stdtimes ./ avgtimes)
```

```
9×6 DataFrame
 Row │ names          medtimes  relmedtimes  avgtimes  std         cv
     │ String         Float64   Float64      Float64   Float64     Float64
─────┼─────────────────────────────────────────────────────────────────────
───
   1 │ Direct         3.0975      1.0        3.11999   0.0748985   0.024006
   2 │ FRM            8.85486     2.85871    8.90198   0.161682    0.018162
5
   3 │ SortingDirect  0.513842    0.16589    0.514979  0.00818521  0.015894
3
   4 │ NRM            0.433674    0.140008   0.435684  0.00945515  0.021701
9
   5 │ DirectCR       0.231009    0.0745793  0.231428  0.0022058   0.009531
27
   6 │ RSSA           0.696413    0.224831   0.699468  0.011664    0.016675
6
   7 │ RSSACR         0.206389    0.066631   0.207755  0.0052939   0.025481
5
   8 │ Coevolve       0.498961    0.161085   0.512509  0.0345956   0.067502
3
   9 │ RDirect        0.171317    0.0553082  0.171723  0.00227539  0.013250
4
```





# Plotting

```julia
sa = [string(round(mt, digits = 4), "s") for mt in df.medtimes]
bar(df.names, df.relmedtimes, legend = :false)
scatter!(df.names, 0.05 .+ df.relmedtimes, markeralpha = 0, series_annotations = sa)
ylabel!("median relative to Direct")
title!("256 Site 1D Diffusion CTRW")
```

![](figures/Diffusion_CTRW_6_1.png)



# Weak error of adaptive tau-leaping

`SimpleAdaptiveTauLeaping` groups many reaction events into a single Poisson
leap, trading exactness for runtime. To measure what that trade buys on this
model we run a separate weak-error study on the same reflecting lattice, rates,
uniform initial occupancy and final time. The leaper needs a pure mass-action
jump problem built with the `PureLeaping()` aggregator, and `Direct()` with
`SSAStepper()` stays as the exact stochastic control.

The uniform initialization keeps the exact mean occupancy at 10 particles per site.
A leaper that never moves particles would still pass a mean-only check. We
therefore grade on the ensemble variance of the midpoint site occupancy at the
final time, whose exact value is `9.922077282` (a frozen trajectory returns zero
variance instead). The mean profile, total mass and nonnegativity are kept as
sanity checks. Each trajectory reseeds the problem RNG from a fixed seed set
generated by `StableRNG(1981)`, so the ensemble is reproducible and independent
of the thread count. Sampling uncertainty on the variance estimate is computed
from the fourth central moment of the midpoint samples, so a bias that is small
relative to it is reported as unresolved at this ensemble size.

```julia
using StableRNGs

exact_var_mid = 9.922077282
exact_mean_site = 10.0
total_mass = 10 * N
mid = Int(N // 2)
ensemble_size = 512
ensemble_seeds = rand(StableRNG(1981), 1:typemax(Int32), ensemble_size)
epsilons = (0.02, 0.05, 0.1, 0.2, 0.4)
```

```
(0.02, 0.05, 0.1, 0.2, 0.4)
```



```julia
# Run one seeded trajectory per entry of `seeds` and collect the final state and
# runtime of each. Every thread solves its own deepcopy of the problem so the
# per-solve seeded RNGs are never shared between trajectories.
function final_occupancy_ensemble(jprob, alg, seeds)
    jprobs = [deepcopy(jprob) for _ in 1:Threads.maxthreadid()]
    solve(jprobs[1], alg; seed = first(seeds), saveat = tf)  # warm up for timing
    finals = Vector{Vector{Int}}(undef, length(seeds))
    times = Vector{Float64}(undef, length(seeds))
    Threads.@threads for i in eachindex(seeds)
        times[i] = @elapsed sol = solve(
            jprobs[Threads.threadid()], alg; seed = seeds[i], saveat = tf
        )
        finals[i] = sol.u[end]
    end
    return finals, times
end

function midpoint_variance_summary(finals, times)
    mids = Float64[f[mid] for f in finals]
    v = var(mids)
    fourthmoment = mean((mids .- mean(mids)) .^ 4)
    # leading term of Var(sample variance) for M i.i.d. samples
    se = sqrt(max(fourthmoment - v^2, 0.0) / length(mids))
    bias = v - exact_var_mid
    meanprofile = sum(finals) ./ length(finals)
    return (;
        variance = v, se, bias,
        unresolved = abs(bias) <= 2 * se,
        mean_mid = mean(mids),
        max_mean_dev = maximum(abs.(meanprofile .- exact_mean_site)),
        min_occupancy = minimum(minimum.(finals)),
        mass_conserved = all(==(total_mass), sum.(finals)),
        medtime = median(times),
    )
end
```

```
midpoint_variance_summary (generic function with 1 method)
```



```julia
weakrows = NamedTuple[]
println("Weak-error ensemble control: Direct() + SSAStepper()")
direct_finals, direct_times = final_occupancy_ensemble(
    JumpProblem(
        rn, u0, (0.0, tf), rates; aggregator = Direct(),
        save_positions = (false, false)
    ),
    SSAStepper(), ensemble_seeds
)
push!(
    weakrows, (;
        method = "Direct (exact control)",
        midpoint_variance_summary(direct_finals, direct_times)...,
    )
)
GC.gc()

leap_jprob = JumpProblem(rn, u0, (0.0, tf), rates; aggregator = PureLeaping())
for eps in epsilons
    println("Weak-error ensemble: SimpleAdaptiveTauLeaping epsilon = ", eps)
    leap_finals, leap_times = final_occupancy_ensemble(
        leap_jprob, SimpleAdaptiveTauLeaping(epsilon = eps), ensemble_seeds
    )
    push!(
        weakrows, (;
            method = "SimpleAdaptiveTauLeaping ε = $eps",
            midpoint_variance_summary(leap_finals, leap_times)...,
        )
    )
    GC.gc()
end

weakdf = DataFrame(
    method = [r.method for r in weakrows],
    var_mid = [r.variance for r in weakrows],
    se_var = [r.se for r in weakrows],
    bias = [r.bias for r in weakrows],
    unresolved = [r.unresolved for r in weakrows],
    mean_mid = [r.mean_mid for r in weakrows],
    max_mean_dev = [r.max_mean_dev for r in weakrows],
    min_occupancy = [r.min_occupancy for r in weakrows],
    mass_conserved = [r.mass_conserved for r in weakrows],
    medtime = [r.medtime for r in weakrows]
)
show(stdout, MIME"text/plain"(), weakdf; allcols = true, truncate = 0)
```

```
Weak-error ensemble control: Direct() + SSAStepper()
Weak-error ensemble: SimpleAdaptiveTauLeaping epsilon = 0.02
Weak-error ensemble: SimpleAdaptiveTauLeaping epsilon = 0.05
Weak-error ensemble: SimpleAdaptiveTauLeaping epsilon = 0.1
Weak-error ensemble: SimpleAdaptiveTauLeaping epsilon = 0.2
Weak-error ensemble: SimpleAdaptiveTauLeaping epsilon = 0.4
6×10 DataFrame
 Row │ method                             var_mid   se_var    bias       unresolved  mean_mid  max_mean_dev  min_occupancy  mass_conserved  medtime
     │ String                             Float64   Float64   Float64    Bool        Float64   Float64       Int64          Bool            Float64
─────┼───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
   1 │ Direct (exact control)              8.74281  0.549374  -1.17927        false   9.94727      0.414062              0            true   5.10048
   2 │ SimpleAdaptiveTauLeaping ε = 0.02  10.1509   0.605362   0.228837        true   9.90234      0.492188              0            true  13.7948
   3 │ SimpleAdaptiveTauLeaping ε = 0.05  10.1767   0.707308   0.254595        true   9.79883      0.396484              0            true  13.8523
   4 │ SimpleAdaptiveTauLeaping ε = 0.1    9.20844  0.578273  -0.713636        true   9.89648      0.449219              0            true  11.1501
   5 │ SimpleAdaptiveTauLeaping ε = 0.2    9.1048   0.586311  -0.817274        true  10.082        0.378906              0            true   8.44881
   6 │ SimpleAdaptiveTauLeaping ε = 0.4   10.5949   0.648719   0.672835        true   9.875        0.416016              0            true   5.18085
```



```julia
eps_markers = (:circle, :rect, :diamond, :utriangle, :star5)
eps_colors = (:royalblue, :darkorange, :forestgreen, :purple, :crimson)

wpfig = plot(
    xlabel = "median wall time per trajectory (s, $(Threads.nthreads()) workers)",
    ylabel = "|Var(X_mid(tf)) - $(exact_var_mid)|",
    title = "Adaptive tau-leaping weak error vs runtime",
    xscale = :log10, yscale = :log10, legend = :outertopright,
    left_margin = 5 * Plots.mm, bottom_margin = 5 * Plots.mm, size = (780, 440)
)
vline!(
    wpfig, [weakdf.medtime[1]]; label = "Direct (exact) median runtime",
    linestyle = :dash, color = :black
)
hline!(
    wpfig, [2 * weakdf.se_var[1]]; label = "2 x control sampling s.e.",
    linestyle = :dot, color = :gray
)
for (i, eps) in enumerate(epsilons)
    row = weakdf[i + 1, :]
    c = eps_colors[i]
    status = row.unresolved ? "unresolved" : "resolved"
    scatter!(
        wpfig, [row.medtime], [abs(row.bias)];
        label = "ε = $(eps) ($(status))",
        markershape = eps_markers[i],
        markersize = 7,
        markercolor = row.unresolved ? :white : c,
        markerstrokecolor = c,
        markerstrokewidth = 2
    )
end
wpfig
```

![](figures/Diffusion_CTRW_10_1.png)


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/Jumps","Diffusion_CTRW.jmd")
```

Computer Information:

```
Julia Version 1.10.14
Commit 86ef4a7b91d (2026-11-20 19:17 UTC)
Build Info:
  Official https://julialang.org/ release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 10 × 12th Gen Intel(R) Core(TM) i5-12600
  WORD_SIZE: 64
  LIBM: libopenlibm
  LLVM: libLLVM-15.0.7 (ORCJIT, alderlake)
Threads: 10 default, 0 interactive, 5 GC (on 10 virtual cores)
Environment:
  JULIA_NUM_THREADS = auto

```

Package Information:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/Jumps/Project.toml`
  [6e4b80f9] BenchmarkTools v1.8.0
⌃ [479239e8] Catalyst v17.0.2
⌃ [8f4d0f93] Conda v1.10.3
  [a93c6f00] DataFrames v1.8.3
  [0c46a032] DifferentialEquations v8.1.1
⌃ [31c24e10] Distributions v0.25.127
  [523d8e89] Gillespie v0.2.0
  [86223c79] Graphs v1.15.0
  [faf0f6d7] JumpProblemLibrary v2.0.4
⌃ [ccbc3e58] JumpProcesses v10.2.0
⌃ [961ee093] ModelingToolkit v11.46.1
⌃ [1dea7af3] OrdinaryDiffEq v7.8.1
⌃ [91a5bcdd] Plots v1.41.8
  [438e738f] PyCall v1.97.0
  [b4db0fb7] ReactionNetworkImporters v1.5.3
⌃ [31c91b34] SciMLBenchmarks v0.2.1
  [860ef19b] StableRNGs v1.1.0
  [f3b207a7] StatsPlots v0.15.8
⌃ [c3572dad] Sundials v6.7.3
⌃ [2efcf032] SymbolicIndexingInterface v0.3.56
  [37e2e46d] LinearAlgebra
  [9a3f8284] Random
  [10745b16] Statistics v1.10.0
Info Packages marked with ⌃ have new versions available and may be upgradable.
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/Jumps/Manifest.toml`
⌃ [47edcb42] ADTypes v1.24.0
  [14f7f29c] AMD v0.5.4
  [621f4979] AbstractFFTs v1.5.0
  [6e696c72] AbstractPlutoDingetjes v1.4.1
  [1520ce14] AbstractTrees v0.4.5
  [7d9f7c33] Accessors v0.1.46
⌃ [79e6a3ab] Adapt v4.8.0
  [66dad0bd] AliasTables v1.1.3
  [ec485272] ArnoldiMethod v0.4.0
  [7d9fca2a] Arpack v0.5.4
⌃ [4fba245c] ArrayInterface v7.30.2
⌃ [4c555306] ArrayLayouts v1.16.1
  [13072b0f] AxisAlgorithms v1.1.0
⌃ [aae01518] BandedMatrices v1.14.0
  [6e4b80f9] BenchmarkTools v1.8.0
  [e2ed5e7c] Bijections v0.2.2
  [b2a6c25c] BinaryHeaps v1.1.0
  [caf10ac8] BipartiteGraphs v0.1.15
  [8e7c35d0] BlockArrays v1.11.0
⌃ [70df07ce] BracketingNonlinearSolve v1.12.8
⌅ [fa961155] CEnum v0.5.0
⌃ [479239e8] Catalyst v17.0.2
⌃ [d360d2e6] ChainRulesCore v1.26.8
⌃ [aaaa29a8] Clustering v0.15.8
  [35d6a980] ColorSchemes v3.32.0
  [3da002f7] ColorTypes v0.12.5
  [c3611d14] ColorVectorSpace v0.11.3
  [5ae59095] Colors v0.13.4
⌅ [861a8166] Combinatorics v1.0.2
  [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
  [f70d9fcc] CommonWorldInvalidations v1.2.2
  [34da2185] Compat v4.18.1
  [b152e2b5] CompositeTypes v0.1.4
  [a33af91c] CompositionsBase v0.1.2
⌃ [2569d6c7] ConcreteStructs v0.2.8
⌃ [8f4d0f93] Conda v1.10.3
  [187b0558] ConstructionBase v1.6.1
  [d38c429a] Contour v0.6.3
  [a8cc5b0e] Crayons v4.2.0
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [8bb1440f] DelimitedFiles v1.9.1
⌃ [2b5f629d] DiffEqBase v7.21.6
⌃ [459566f4] DiffEqCallbacks v4.19.6
  [163ba53b] DiffResults v1.1.0
⌃ [b552c78f] DiffRules v1.18.0
  [0c46a032] DifferentialEquations v8.1.1
  [a0c0ee7d] DifferentiationInterface v0.7.22
  [8d63f2c5] DispatchDoctor v0.4.29
  [b4f34e82] Distances v0.10.12
⌃ [31c24e10] Distributions v0.25.127
⌅ [ffbed154] DocStringExtensions v0.9.5
  [5b8099bc] DomainSets v0.8.3
⌅ [7c1d4256] DynamicPolynomials v0.6.8
  [06fc5a27] DynamicQuantities v1.14.0
  [4e289a0a] EnumX v1.0.7
⌃ [f151be2c] EnzymeCore v0.8.28
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [55351af7] ExproniconLite v0.10.16
  [c87230d0] FFMPEG v0.4.6
  [b86e33f2] FFTA v0.3.3
⌃ [7034ab61] FastBroadcast v1.5.1
  [9aa1b823] FastClosures v0.3.2
⌃ [a4df4552] FastPower v1.5.1
  [1a297f60] FillArrays v1.19.0
  [64ca27bc] FindFirstFunctions v3.4.1
  [6a86dc24] FiniteDiff v2.33.0
⌃ [53c48c17] FixedPointNumbers v0.8.6
  [1fa38f19] Format v1.3.7
⌃ [f6369f11] ForwardDiff v1.5.0
  [a85aefff] FunctionMaps v0.1.2
  [069b7b12] FunctionWrappers v1.1.3
⌃ [77dc65aa] FunctionWrappersWrappers v1.13.0
  [46192b85] GPUArraysCore v0.2.2
⌃ [28b8d3ca] GR v0.73.27
⌃ [a0844989] Gamma v1.2.1
  [523d8e89] Gillespie v0.2.0
  [86223c79] Graphs v1.15.0
⌅ [eafb193a] Highlights v0.5.3
  [34004b35] HypergeometricFunctions v0.3.31
⌃ [3263718b] ImplicitDiscreteSolve v2.3.0
  [d25df0c9] Inflate v0.1.5
  [842dd82b] InlineStrings v2.0.1
  [18e54dd8] IntegerMathUtils v0.1.4
  [a98d9a8b] Interpolations v0.16.3
  [8197267c] IntervalSets v0.7.15
  [3587e190] InverseFunctions v0.1.18
  [41ab1584] InvertedIndices v1.3.1
  [92d709cd] IrrationalConstants v0.2.7
  [82899510] IteratorInterfaceExtensions v1.0.0
  [1019f520] JLFzf v0.1.11
  [692b3bcd] JLLWrappers v1.8.0
⌅ [682c06a0] JSON v0.21.4
  [ae98c720] Jieko v0.2.1
  [faf0f6d7] JumpProblemLibrary v2.0.4
⌃ [ccbc3e58] JumpProcesses v10.2.0
  [5ab0869b] KernelDensity v0.6.13
⌃ [ba0b0d4f] Krylov v0.10.12
⌃ [2faa5264] LHLFactorization v2.2.2
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.12
  [21706172] LazyJLLWrappers v1.2.7
⌃ [87fe0de2] LineSearch v0.1.20
⌃ [7ed4a6bd] LinearSolve v5.18.3
  [2ab3a3ac] LogExpFunctions v1.0.6
⌃ [e6f89c97] LoggingExtras v1.2.0
⌃ [1914dd2f] MacroTools v0.5.16
  [bb5d69b7] MaybeInplace v0.1.8
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
⌃ [961ee093] ModelingToolkit v11.46.1
⌃ [7771a370] ModelingToolkitBase v1.81.0
⌃ [6bb917b9] ModelingToolkitTearing v1.20.9
  [2e0e35c7] Moshi v0.3.13
⌃ [46d2c3a1] MuladdMacro v0.2.7
⌅ [102ac46a] MultivariatePolynomials v0.5.20
  [6f286f6a] MultivariateStats v0.10.5
  [ffc61752] Mustache v1.1.0
  [d8a4904e] MutableArithmetics v1.9.5
⌃ [77ba4419] NaNMath v1.1.5
⌅ [b8a86587] NearestNeighbors v0.4.29
⌃ [8913a72c] NonlinearSolve v4.32.0
⌃ [be0214bd] NonlinearSolveBase v2.55.1
⌃ [5959db7a] NonlinearSolveFirstOrder v2.10.0
⌃ [9a2c21bd] NonlinearSolveQuasiNewton v1.15.3
⌃ [26075421] NonlinearSolveSpectralMethods v1.8.3
⌃ [510215fc] Observables v0.5.5
  [6fe1bfb0] OffsetArrays v1.18.0
  [bac558e1] OrderedCollections v2.0.3
⌃ [1dea7af3] OrdinaryDiffEq v7.8.1
⌃ [6ad6398a] OrdinaryDiffEqBDF v2.4.14
⌃ [bbf590c4] OrdinaryDiffEqCore v4.19.1
⌃ [50262376] OrdinaryDiffEqDefault v2.6.2
⌃ [4302a76b] OrdinaryDiffEqDifferentiation v3.12.5
⌃ [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.9.10
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.7.5
  [b4bd8bb3] OrdinaryDiffEqRosenbrockTableaus v2.4.2
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.9.8
⌃ [b1df2697] OrdinaryDiffEqTsit5 v2.1.5
⌃ [79d7bb75] OrdinaryDiffEqVerner v2.4.2
  [90014a1f] PDMats v0.11.41
  [d96e819e] Parameters v0.13.1
⌅ [69de0a69] Parsers v2.8.11
  [ccf2f8ad] PlotThemes v3.3.0
  [995b91a9] PlotUtils v1.5.1
⌃ [91a5bcdd] Plots v1.41.8
⌃ [e409e4f3] PoissonRandom v0.4.14
  [2dfb63ee] PooledArrays v1.4.3
⌃ [d236fae5] PreallocationTools v1.7.1
⌅ [aea7be01] PrecompileTools v1.2.1
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [27ebfcd6] Primes v0.5.7
  [43287f4e] PtrArrays v1.4.0
⌃ [0c0d3e7f] PureKLU v1.6.0
  [438e738f] PyCall v1.97.0
  [1fd47b50] QuadGK v2.11.3
  [c84ed2f1] Ratios v0.4.5
⌃ [a3311ec8] ReactantCore v0.1.26
  [b4db0fb7] ReactionNetworkImporters v1.5.3
  [988b38a3] ReadOnlyArrays v0.2.0
  [795d4caa] ReadOnlyDicts v1.0.1
⌅ [3cdcf5f2] RecipesBase v1.3.4
  [01d81517] RecipesPipeline v0.6.12
⌃ [731186ca] RecursiveArrayTools v4.5.6
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
⌃ [9fe22ead] RespecializeParams v1.3.0
  [79098fc4] Rmath v0.9.0
⌅ [f2b01f46] Roots v2.3.0
  [7e49a35a] RuntimeGeneratedFunctions v0.5.27
  [9dfe8606] SCCNonlinearSolve v1.16.0
⌃ [0bca4576] SciMLBase v3.58.0
⌃ [31c91b34] SciMLBenchmarks v0.2.1
  [19f34311] SciMLJacobianOperators v0.1.20
⌃ [a6db7da4] SciMLLogging v2.1.0
⌃ [c0aeaf25] SciMLOperators v1.30.4
⌃ [431bcebd] SciMLPublic v1.3.0
  [53ae85a6] SciMLStructures v1.10.6
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [992d4aef] Showoff v1.1.1
⌃ [727e6d20] SimpleNonlinearSolve v2.14.6
  [699a6c99] SimpleTraits v0.9.6
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
⌃ [a57abbd0] SparseColumnPivotedQR v2.1.8
⌃ [0a514795] SparseMatrixColorings v0.4.29
  [276daf66] SpecialFunctions v2.9.2
  [860ef19b] StableRNGs v1.1.0
⌅ [0c0c59c1] StarAlgebras v0.3.1
  [64909d44] StateSelection v1.11.1
⌃ [90137ffa] StaticArrays v1.9.25
  [1e83bf80] StaticArraysCore v1.4.5
  [82ae8749] StatsAPI v1.8.0
  [2913bbd2] StatsBase v0.34.14
  [4c63d2b9] StatsFuns v2.3.1
  [f3b207a7] StatsPlots v0.15.8
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
  [f489334b] StyledStrings v1.0.3
⌃ [c3572dad] Sundials v6.7.3
⌃ [2efcf032] SymbolicIndexingInterface v0.3.56
⌃ [19f23fe9] SymbolicLimits v1.2.2
⌃ [d1185830] SymbolicUtils v4.56.2
⌃ [0c5d862f] Symbolics v7.49.0
  [ab02a1b2] TableOperations v1.3.0
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [62fd8b95] TensorCore v0.1.1
  [8ea1fca8] TermInterface v2.0.1
  [1c621080] TestItems v1.1.0
  [a759f4b9] TimerOutputs v1.2.3
  [410a4b4d] Tricks v0.1.13
  [781d530d] TruncatedStacktraces v1.4.0
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
  [41fe7b60] Unzip v0.2.0
  [81def892] VersionParsing v1.3.0
⌃ [d30d5f5c] WeakCacheSets v0.1.0
  [44d3d7a6] Weave v0.10.12
  [cc8bc4a8] Widgets v0.6.8
  [efce3f68] WoodburyMatrices v1.1.0
⌃ [ddb6d928] YAML v0.4.17
⌅ [68821587] Arpack_jll v3.5.2+0
⌃ [6e34b625] Bzip2_jll v1.0.9+0
  [83423d85] Cairo_jll v1.18.8+1
  [ee1fde0b] Dbus_jll v1.16.2+0
  [2702e6a9] EpollShim_jll v0.0.20230411+1
⌃ [2e619515] Expat_jll v2.10.0+0
⌃ [b22a6f82] FFMPEG_jll v9.0.2+0
  [a3f928ae] Fontconfig_jll v2.18.4+0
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
⌃ [aacddb02] JpegTurbo_jll v3.2.1+0
⌃ [c1c5ebd0] LAME_jll v3.100.3+0
⌃ [88015f11] LERC_jll v4.3.0+0
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
⌅ [e9f186c6] Libffi_jll v3.4.7+0
⌃ [7e76a0d4] Libglvnd_jll v1.7.1+1
  [94ce4f54] Libiconv_jll v1.18.1
  [4b2f31a3] Libmount_jll v2.42.4+0
  [89763e89] Libtiff_jll v4.7.3+0
  [38a345b3] Libuuid_jll v2.42.4+0
  [856f044c] MKL_jll v2025.2.0+0
  [e7412a2a] Ogg_jll v1.3.6+0
⌃ [458c3c95] OpenSSL_jll v3.5.9+0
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
  [fb77eaff] Sundials_jll v7.9.0+0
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
⌃ [3161d3a3] Zstd_jll v1.5.7+2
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
  [0dad84c5] ArgTools v1.1.1
  [56f22d72] Artifacts
  [2a0f44e3] Base64
  [ade2ca70] Dates
  [8ba89e20] Distributed
  [f43a241f] Downloads v1.6.0
  [7b1f6079] FileWatching
  [9fa8497b] Future
  [b77e0a4c] InteractiveUtils
  [4af54fe1] LazyArtifacts
  [b27032c2] LibCURL v0.6.4
  [76f85450] LibGit2
  [8f399da3] Libdl
  [37e2e46d] LinearAlgebra
  [56ddb016] Logging
  [d6f4376e] Markdown
  [a63ad114] Mmap
  [ca575930] NetworkOptions v1.2.0
  [44cfe95a] Pkg v1.10.0
  [de0858da] Printf
  [9abbd945] Profile
  [3fa0cd96] REPL
  [9a3f8284] Random
  [ea8e919c] SHA v0.7.0
  [9e88b42a] Serialization
  [1a1011a3] SharedArrays
  [6462fe0b] Sockets
  [2f01184e] SparseArrays v1.10.0
  [10745b16] Statistics v1.10.0
  [4607b0f0] SuiteSparse
  [fa267f1f] TOML v1.0.3
  [a4e569a6] Tar v1.10.0
  [8dfed614] Test
  [cf7118a7] UUIDs
  [4ec0a83e] Unicode
  [e66e0078] CompilerSupportLibraries_jll v1.1.2+1
  [deac9b47] LibCURL_jll v8.7.1+0
  [e37daf67] LibGit2_jll v1.7.2+0
  [29816b5a] LibSSH2_jll v1.11.0+1
  [c8ffd9c3] MbedTLS_jll v2.28.1010+0
  [14a3606d] MozillaCACerts_jll v2026.10.20
  [4536629a] OpenBLAS_jll v0.3.23+5
  [05823500] OpenLibm_jll v0.8.5+0
  [efcefdf7] PCRE2_jll v10.42.0+1
  [bea87d4a] SuiteSparse_jll v7.2.1+1
  [83775a58] Zlib_jll v1.3.2+0
  [8e850b90] libblastrampoline_jll v5.11.0+0
  [8e850ede] nghttp2_jll v1.70.0+0
  [3f19e933] p7zip_jll v17.8.3+0
Info Packages marked with ⌃ and ⌅ have new versions available. Those with ⌃ may be upgradable, but those with ⌅ are restricted by compatibility constraints from upgrading. To see why use `status --outdated -m`
```

