---
title: "Bacterial Stress CRN SDE Ensemble"
author: "Utkarsh, Chris Rackauckas"
---


Chemical Langevin ensemble of the four-species generalised bacterial stress
response network from Utkarsh et al.,
[Comput. Methods Appl. Mech. Eng. 428 (2024) 117109](https://doi.org/10.1016/j.cma.2023.117109)
([arXiv:2304.06835](https://arxiv.org/abs/2304.06835);
[artifacts](https://github.com/utkarsh530/GPUODEBenchmarks),
credit Torkel Loman for the Catalyst network). The paper converted a
Catalyst `SDEProblem` through ModelingToolkit into an out-of-place
`StaticArray` form. This notebook uses that CLE directly so the benchmark
does not depend on Catalyst / MTK conversion.

Species $(\sigma, A_1, A_2, A_3)$, parameters $(S, D, \tau, v_0, n, \eta)$.
Production / degradation pairs:

* $\emptyset \leftrightarrow \sigma$ at $v_0 + \frac{(S\sigma)^n}{(S\sigma)^n + (DA_3)^n + 1}$ and $\sigma$
* $\emptyset \leftrightarrow A_1$ at $\sigma/\tau$ and $A_1/\tau$
* $\emptyset \leftrightarrow A_2$ at $A_1/\tau$ and $A_2/\tau$
* $\emptyset \leftrightarrow A_3$ at $A_2/\tau$ and $A_3/\tau$

Diffusion columns are $\eta\,\nu_j\sqrt{r_j}$. $t \in [0, 1000]$,
`EM` / `GPUEM` with $dt = 0.1$. Parameter grids are the paper's; $N$ is the
number of $S$ and $D$ log-spaced samples (the runner used $N = 2, 4$).

```julia
using Printf
using CUDA
using DiffEqGPU, StochasticDiffEq, StaticArrays
using Plots

@assert CUDA.functional() "This benchmark requires a functional CUDA GPU"
println("GPU: ", CUDA.name(CUDA.device()))

const BACKEND = CUDA.CUDABackend()
const KERNEL = EnsembleGPUKernel(BACKEND, 0.0)

gr()
```

```
GPU: NVIDIA GeForce RTX 5080
Plots.GRBackend()
```



```julia
function crn_f(u, p, t)
    T = eltype(u)
    σ, A1, A2, A3 = u
    S, D, τ, v0, n, η = p
    hill_num = (S * σ)^n
    hill = hill_num / (hill_num + (D * A3)^n + one(T))
    dσ = v0 + hill - σ
    dA1 = (σ - A1) / τ
    dA2 = (A1 - A2) / τ
    dA3 = (A2 - A3) / τ
    return SVector{4, T}(dσ, dA1, dA2, dA3)
end

function crn_g(u, p, t)
    T = eltype(u)
    σ, A1, A2, A3 = u
    S, D, τ, v0, n, η = p
    z = zero(T)
    hill_num = (S * σ)^n
    hill = hill_num / (hill_num + (D * A3)^n + one(T))
    s1 = η * sqrt(max(v0 + hill, z))
    s2 = η * sqrt(max(σ, z))
    s3 = η * sqrt(max(σ / τ, z))
    s4 = η * sqrt(max(A1 / τ, z))
    s5 = η * sqrt(max(A1 / τ, z))
    s6 = η * sqrt(max(A2 / τ, z))
    s7 = η * sqrt(max(A2 / τ, z))
    s8 = η * sqrt(max(A3 / τ, z))
    return SMatrix{4, 8, T}(
        s1, z, z, z,
        -s2, z, z, z,
        z, s3, z, z,
        z, -s4, z, z,
        z, z, s5, z,
        z, z, -s6, z,
        z, z, z, s7,
        z, z, z, -s8
    )
end

function crn_parameters(N; T::Type = Float32)
    S_grid = T.(10 .^ range(T(-1), stop = T(2), length = max(N, 2))[1:N])
    D_grid = T.(10 .^ range(T(-1), stop = T(2), length = max(N, 2))[1:N])
    τ_grid = T[0.1, 0.15, 0.20, 0.30, 0.50, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 7.50,
               10.0, 15.0, 20.0, 30.0, 50.0, 75.0, 100.0][1:2:19]
    v0_grid = T[0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.20]
    n_grid = T[2.0, 3.0, 4.0]
    η_grid = T[0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]
    return collect(Iterators.product(S_grid, D_grid, τ_grid, v0_grid, n_grid, η_grid))
end

function make_crn_ensemble(parameters; T::Type = Float32)
    u0 = SVector{4, T}(T(0.1), T(0.1), T(0.1), T(0.1))
    tspan = (zero(T), T(1000))
    p0 = SVector{6, T}(T(2.3), T(5), T(10), T(0.1), T(3), T(0.1))
    g0 = zeros(SMatrix{4, 8, T})
    prob = SDEProblem{false}(crn_f, crn_g, u0, tspan, p0; noise_rate_prototype = g0)
    function prob_func(prob, ctx)
        pi = parameters[ctx.sim_id]
        remake(prob;
            p = SVector{6, T}(pi[1], pi[2], pi[3], pi[4], pi[5], pi[6]),
            u0 = SVector{4, T}(pi[4], pi[4], pi[4], pi[4]))
    end
    return EnsembleProblem(prob, prob_func = prob_func, safetycopy = false)
end

function min_seconds(fn; warmup = 1, samples = 3)
    for _ in 1:warmup
        fn()
    end
    ts = Vector{Float64}(undef, samples)
    for i in 1:samples
        ts[i] = @elapsed fn()
    end
    return minimum(ts)
end
```

```
min_seconds (generic function with 1 method)
```



```julia
let
    ps = crn_parameters(2)
    ens = make_crn_ensemble(ps)
    sol = solve(ens, GPUEM(), KERNEL; trajectories = 2, save_everystep = false,
        adaptive = false, dt = 0.1f0)
    println("CRN smoke: 2 trajectories, u[1][end] = ", sol.u[1].u[end])
    @assert all(i -> length(sol.u[i].u[end]) == 4, 1:2)
end
```

```
CRN smoke: 2 trajectories, u[1][end] = Float32[0.009919406, 0.010128644, 0.
010087123, 0.010349157]
```



```julia
const NS = [2, 4]
ntraj = Int[]
t_gpu = Float64[]
t_cpu = Float64[]

for N in NS
    ps = crn_parameters(N)
    n = length(ps)
    push!(ntraj, n)
    @info "crn gpu" N n
    ens = make_crn_ensemble(ps)
    push!(t_gpu,
        min_seconds(() -> (CUDA.@sync solve(ens, GPUEM(), KERNEL; trajectories = n,
            save_everystep = false, adaptive = false, dt = 0.1f0); nothing)))
    @info "crn cpu" N n
    ens64 = make_crn_ensemble(crn_parameters(N; T = Float64); T = Float64)
    push!(t_cpu,
        min_seconds(() -> (solve(ens64, EM(), EnsembleThreads(); trajectories = n,
            save_everystep = false, adaptive = false, dt = 0.1); nothing);
            samples = 2))
end
```


```julia
p = plot(ntraj, t_gpu .* 1e3; xscale = :log10, yscale = :log10,
    xlabel = "trajectories", ylabel = "time (ms)",
    label = "GPUEM + EnsembleGPUKernel", marker = :circle, legend = :topleft,
    title = "CRN SDE ensemble, EM dt = 0.1")
plot!(p, ntraj, t_cpu .* 1e3; label = "EM + EnsembleThreads", marker = :utriangle)
p
```

![](figures/crn_sde_5_1.png)

```julia
println("CRN SDE (ms)")
@printf("%6s %10s %12s %12s\n", "N", "traj", "GPU", "CPU")
for (i, N) in enumerate(NS)
    @printf("%6d %10d %12.3f %12.3f\n", N, ntraj[i], t_gpu[i] * 1e3, t_cpu[i] * 1e3)
end
```

```
CRN SDE (ms)
     N       traj          GPU          CPU
     2       6720       39.855      538.140
     4      26880      112.892     2125.662
```




## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/DiffEqGPU","crn_sde.jmd")
```

Computer Information:

```
Julia Version 1.13.5
Commit f7631d18750 (2026-12-10 07:42 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 28 × AMD Ryzen 9 5950X 16-Core Processor
  WORD_SIZE: 64
  LLVM: libLLVM-20.1.8 (ORCJIT, znver3)
  GC: Built with stock GC
Threads: 28 default, 1 interactive, 28 GC (on 28 virtual cores)
Environment:
  JULIA_NUM_THREADS = auto

```

Package Information:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/DiffEqGPU/Project.toml`
⌃ [052768ef] CUDA v6.2.2
⌃ [992eb4ea] CondaPkg v0.2.33
  [071ae1c0] DiffEqGPU v3.21.6 `https://github.com/SciML/DiffEqGPU.jl.git#9cef7c8`
⌃ [46d2c3a1] MuladdMacro v0.2.7
⌃ [1dea7af3] OrdinaryDiffEq v7.8.1
⌃ [1344f307] OrdinaryDiffEqLowOrderRK v2.2.6
⌃ [79d7bb75] OrdinaryDiffEqVerner v2.4.2
⌃ [91a5bcdd] Plots v1.41.7
⌃ [6099a3de] PythonCall v0.9.36
⌃ [0bca4576] SciMLBase v3.58.0
⌃ [31c91b34] SciMLBenchmarks v0.2.1
⌃ [90137ffa] StaticArrays v1.9.24
⌃ [789caeaf] StochasticDiffEq v7.2.0
  [37e2e46d] LinearAlgebra v1.13.0
  [de0858da] Printf v1.11.0
Info Packages marked with ⌃ have new versions available and may be upgradable.
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/DiffEqGPU/Manifest.toml`
⌃ [47edcb42] ADTypes v1.24.0
  [14f7f29c] AMD v0.5.4
  [621f4979] AbstractFFTs v1.5.0
  [7d9f7c33] Accessors v0.1.46
⌃ [79e6a3ab] Adapt v4.7.4
  [66dad0bd] AliasTables v1.1.3
  [ec485272] ArnoldiMethod v0.4.0
⌃ [4fba245c] ArrayInterface v7.30.2
⌃ [a9b6321e] Atomix v1.2.1
⌃ [ab4f0b2a] BFloat16s v0.6.3
  [b2a6c25c] BinaryHeaps v1.1.0
⌃ [70df07ce] BracketingNonlinearSolve v1.12.8
⌅ [fa961155] CEnum v0.5.0
⌃ [052768ef] CUDA v6.2.2
⌅ [bd0ed864] CUDACore v6.2.2
⌅ [9ec180c6] CUDATools v6.2.2
⌃ [1af6417a] CUDA_Runtime_Discovery v2.1.1
⌅ [9e67e8f6] CUPTI v6.2.2
⌃ [d360d2e6] ChainRulesCore v1.26.8
⌃ [35d6a980] ColorSchemes v3.31.0
  [3da002f7] ColorTypes v0.12.5
⌃ [c3611d14] ColorVectorSpace v0.11.2
  [5ae59095] Colors v0.13.4
  [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
  [34da2185] Compat v4.18.1
  [a33af91c] CompositionsBase v0.1.2
⌃ [2569d6c7] ConcreteStructs v0.2.8
⌃ [992eb4ea] CondaPkg v0.2.33
⌃ [187b0558] ConstructionBase v1.6.0
  [d38c429a] Contour v0.6.3
  [a8cc5b0e] Crayons v4.2.0
  [9a962f9c] DataAPI v1.16.0
⌃ [a93c6f00] DataFrames v1.8.2
⌃ [864edb3b] DataStructures v0.19.6
  [e2d170a0] DataValueInterfaces v1.0.0
  [8bb1440f] DelimitedFiles v1.9.1
⌃ [2b5f629d] DiffEqBase v7.21.5
⌃ [459566f4] DiffEqCallbacks v4.19.5
  [071ae1c0] DiffEqGPU v3.21.6 `https://github.com/SciML/DiffEqGPU.jl.git#9cef7c8`
⌃ [77a26b50] DiffEqNoiseProcess v5.36.5
  [163ba53b] DiffResults v1.1.0
⌃ [b552c78f] DiffRules v1.16.0
⌃ [a0c0ee7d] DifferentiationInterface v0.7.21
⌃ [31c24e10] Distributions v0.25.132
⌅ [ffbed154] DocStringExtensions v0.9.5
  [4e289a0a] EnumX v1.0.7
⌃ [f151be2c] EnzymeCore v0.8.26
  [e2ba6199] ExprTools v0.1.11
  [c87230d0] FFMPEG v0.4.6
⌃ [7034ab61] FastBroadcast v1.5.0
  [9aa1b823] FastClosures v0.3.2
⌃ [a4df4552] FastPower v1.5.1
⌃ [1a297f60] FillArrays v1.18.2
  [64ca27bc] FindFirstFunctions v3.4.1
  [6a86dc24] FiniteDiff v2.33.0
⌅ [53c48c17] FixedPointNumbers v0.8.6
  [1fa38f19] Format v1.3.7
⌃ [f6369f11] ForwardDiff v1.4.6
  [069b7b12] FunctionWrappers v1.1.3
⌃ [77dc65aa] FunctionWrappersWrappers v1.13.0
⌅ [0c68f7d7] GPUArrays v11.5.16
⌅ [46192b85] GPUArraysCore v0.2.1
⌅ [61eb1bfa] GPUCompiler v1.23.0
⌃ [096a3bc2] GPUToolbox v3.5.0
⌃ [28b8d3ca] GR v0.73.27
⌃ [a0844989] Gamma v1.2.0
  [86223c79] Graphs v1.15.0
  [076d061b] HashArrayMappedTries v0.2.0
⌅ [eafb193a] Highlights v0.5.3
  [34004b35] HypergeometricFunctions v0.3.31
  [d25df0c9] Inflate v0.1.5
⌅ [842dd82b] InlineStrings v1.4.6
  [3587e190] InverseFunctions v0.1.18
  [41ab1584] InvertedIndices v1.3.1
  [92d709cd] IrrationalConstants v0.2.7
  [82899510] IteratorInterfaceExtensions v1.0.0
  [1019f520] JLFzf v0.1.11
  [692b3bcd] JLLWrappers v1.8.0
⌅ [682c06a0] JSON v0.21.4
  [0f8b85d8] JSON3 v1.14.4 [deprecated]
⌃ [ccbc3e58] JumpProcesses v10.0.1
⌅ [63c18a36] KernelAbstractions v0.9.45
⌃ [ba0b0d4f] Krylov v0.10.12
⌃ [2faa5264] LHLFactorization v2.2.2
⌅ [929cbde3] LLVM v9.13.2
  [8b046642] LLVMLoopInfo v1.0.0
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.12
⌃ [87fe0de2] LineSearch v0.1.19
⌃ [7ed4a6bd] LinearSolve v5.18.3
⌃ [2ab3a3ac] LogExpFunctions v1.0.3
⌃ [e6f89c97] LoggingExtras v1.2.0
⌃ [1914dd2f] MacroTools v0.5.16
  [bb5d69b7] MaybeInplace v0.1.8
  [442fdcdd] Measures v0.3.3
  [0b3b1443] MicroMamba v0.1.15
  [e1d29d7a] Missings v1.2.1
⌃ [46d2c3a1] MuladdMacro v0.2.7
  [ffc61752] Mustache v1.1.0
⌅ [611af6d1] NVML v6.2.2
  [5da4648a] NVTX v1.0.3
⌃ [77ba4419] NaNMath v1.1.5
⌃ [8913a72c] NonlinearSolve v4.32.0
⌃ [be0214bd] NonlinearSolveBase v2.55.1
⌃ [5959db7a] NonlinearSolveFirstOrder v2.10.0
⌃ [9a2c21bd] NonlinearSolveQuasiNewton v1.15.3
⌃ [26075421] NonlinearSolveSpectralMethods v1.8.3
  [bac558e1] OrderedCollections v2.0.3
⌃ [1dea7af3] OrdinaryDiffEq v7.8.1
⌃ [6ad6398a] OrdinaryDiffEqBDF v2.4.14
⌃ [bbf590c4] OrdinaryDiffEqCore v4.19.1
⌃ [50262376] OrdinaryDiffEqDefault v2.6.2
⌃ [4302a76b] OrdinaryDiffEqDifferentiation v3.12.5
⌃ [1344f307] OrdinaryDiffEqLowOrderRK v2.2.6
⌃ [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.9.10
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.7.5
  [b4bd8bb3] OrdinaryDiffEqRosenbrockTableaus v2.4.2
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.9.8
⌃ [b1df2697] OrdinaryDiffEqTsit5 v2.1.5
⌃ [79d7bb75] OrdinaryDiffEqVerner v2.4.2
  [90014a1f] PDMats v0.11.41
  [d96e819e] Parameters v0.13.1
⌅ [69de0a69] Parsers v2.8.11
  [fa939f87] Pidfile v1.3.0
  [ccf2f8ad] PlotThemes v3.3.0
  [995b91a9] PlotUtils v1.5.1
⌃ [91a5bcdd] Plots v1.41.7
⌃ [e409e4f3] PoissonRandom v0.4.14
  [2dfb63ee] PooledArrays v1.4.3
⌃ [d236fae5] PreallocationTools v1.7.1
⌃ [aea7be01] PrecompileTools v1.3.4
  [21216c6a] Preferences v1.6.1
⌃ [08abe8d2] PrettyTables v3.5.0
  [43287f4e] PtrArrays v1.4.0
⌃ [0c0d3e7f] PureKLU v1.6.0
⌃ [6099a3de] PythonCall v0.9.36
  [1fd47b50] QuadGK v2.11.3
  [74087812] Random123 v1.7.1
  [e6cf234a] RandomNumbers v1.6.0
  [3cdcf5f2] RecipesBase v1.4.0
  [01d81517] RecipesPipeline v0.6.12
⌃ [731186ca] RecursiveArrayTools v4.5.6
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
⌃ [ae5879a3] ResettableStacks v1.4.0
⌃ [9fe22ead] RespecializeParams v1.3.0
  [79098fc4] Rmath v0.9.0
⌃ [f2b01f46] Roots v3.0.13
  [7e49a35a] RuntimeGeneratedFunctions v0.5.27
⌃ [0bca4576] SciMLBase v3.58.0
⌃ [31c91b34] SciMLBenchmarks v0.2.1
  [19f34311] SciMLJacobianOperators v0.1.20
⌃ [a6db7da4] SciMLLogging v2.1.0
⌃ [c0aeaf25] SciMLOperators v1.30.4
⌃ [431bcebd] SciMLPublic v1.3.0
  [53ae85a6] SciMLStructures v1.10.6
  [7e506255] ScopedValues v1.6.2
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [992d4aef] Showoff v1.1.1
⌃ [05bca326] SimpleDiffEq v1.18.0
⌃ [727e6d20] SimpleNonlinearSolve v2.14.6
  [699a6c99] SimpleTraits v0.9.6
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
⌃ [a57abbd0] SparseColumnPivotedQR v2.1.8
⌃ [0a514795] SparseMatrixColorings v0.4.29
⌃ [276daf66] SpecialFunctions v2.9.1
⌃ [90137ffa] StaticArrays v1.9.24
⌃ [1e83bf80] StaticArraysCore v1.4.4
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
⌃ [2913bbd2] StatsBase v0.34.13
⌃ [4c63d2b9] StatsFuns v2.2.1
⌃ [789caeaf] StochasticDiffEq v7.2.0
⌃ [19c5a474] StochasticDiffEqCore v2.2.5
  [0520c28c] StochasticDiffEqHighOrder v2.2.1
  [ebf54054] StochasticDiffEqIIF v2.1.0
⌃ [5080b986] StochasticDiffEqImplicit v2.2.2
⌃ [aefaaa88] StochasticDiffEqLeaping v2.1.1
  [90dbc90e] StochasticDiffEqLevyArea v2.1.1
  [d15fe365] StochasticDiffEqLowOrder v2.0.7
  [8c95a807] StochasticDiffEqMilstein v2.1.3
  [db241ea8] StochasticDiffEqROCK v2.1.2
⌃ [49714585] StochasticDiffEqRODE v2.2.1
  [af2a2fcd] StochasticDiffEqWeak v2.2.1
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
  [856f2bd8] StructTypes v1.11.1
⌃ [2efcf032] SymbolicIndexingInterface v0.3.55
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [62fd8b95] TensorCore v0.1.1
⌃ [a759f4b9] TimerOutputs v1.2.2
  [e689c965] Tracy v0.1.6
  [781d530d] TruncatedStacktraces v1.4.0
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
⌅ [013be700] UnsafeAtomics v0.3.2
  [e17b2a0c] UnsafePointers v1.0.0
  [41fe7b60] Unzip v0.2.0
  [44d3d7a6] Weave v0.10.12
⌃ [ddb6d928] YAML v0.4.17
  [700de1a5] ZygoteRules v0.2.8
⌅ [182d3088] cuBLAS v6.2.2
⌅ [533571aa] cuFFT v6.2.2
⌅ [20fd9a0b] cuRAND v6.2.2
⌅ [887afef0] cuSOLVER v6.2.2
⌅ [b26da814] cuSPARSE v6.2.2
⌃ [6e34b625] Bzip2_jll v1.0.9+0
⌅ [d1e2174e] CUDA_Compiler_jll v0.4.4+1
⌅ [4ee394cb] CUDA_Driver_jll v13.3.1+0
⌅ [76a88914] CUDA_Runtime_jll v0.23.0+1
  [83423d85] Cairo_jll v1.18.8+1
  [ee1fde0b] Dbus_jll v1.16.2+0
  [2702e6a9] EpollShim_jll v0.0.20230411+1
⌃ [2e619515] Expat_jll v2.9.0+0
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
⌃ [2e76f6c2] HarfBuzz_jll v100.15000.0+0
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
⌃ [aacddb02] JpegTurbo_jll v3.2.1+0
⌃ [9c1d0b0a] JuliaNVTXCallbacks_jll v0.2.1+0
⌃ [c1c5ebd0] LAME_jll v3.100.3+0
⌃ [88015f11] LERC_jll v4.3.0+0
⌅ [dad2f222] LLVMExtra_jll v0.0.47+0
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
  [ad6e5548] LibTracyClient_jll v0.13.1+0
⌅ [e9f186c6] Libffi_jll v3.4.7+0
⌃ [7e76a0d4] Libglvnd_jll v1.7.1+1
⌃ [94ce4f54] Libiconv_jll v1.18.0+0
  [4b2f31a3] Libmount_jll v2.42.4+0
  [89763e89] Libtiff_jll v4.7.3+0
  [38a345b3] Libuuid_jll v2.42.4+0
  [856f044c] MKL_jll v2025.2.0+0
⌅ [ef6e0fe3] NVPTX_LLVM_Backend_jll v22.1.7+1
  [e98f9f5b] NVTX_jll v3.2.2+0
  [e7412a2a] Ogg_jll v1.3.6+0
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
  [1e29f10c] demumble_jll v1.3.0+0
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
  [f8abcde7] micromamba_jll v2.3.1+0
  [009596ad] mtdev_jll v1.1.7+0
  [1317d2d5] oneTBB_jll v2023.1.0+0
⌃ [4d7b5844] pixi_jll v0.76.2+0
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
  [b27032c2] LibCURL v1.0.0
  [76f85450] LibGit2 v1.11.0
  [8f399da3] Libdl v1.11.0
  [37e2e46d] LinearAlgebra v1.13.0
  [56ddb016] Logging v1.11.0
  [d6f4376e] Markdown v1.11.0
  [a63ad114] Mmap v1.11.0
  [ca575930] NetworkOptions v1.3.0
  [44cfe95a] Pkg v1.13.0
  [de0858da] Printf v1.11.0
  [3fa0cd96] REPL v1.11.0
  [9a3f8284] Random v1.11.0
  [ea8e919c] SHA v1.0.0
  [9e88b42a] Serialization v1.11.0
  [6462fe0b] Sockets v1.11.0
  [2f01184e] SparseArrays v1.13.0
  [f489334b] StyledStrings v1.11.0
  [4607b0f0] SuiteSparse
  [fa267f1f] TOML v1.0.3
  [a4e569a6] Tar v1.10.0
  [8dfed614] Test v1.11.0
  [cf7118a7] UUIDs v1.11.0
  [4ec0a83e] Unicode v1.11.0
  [e66e0078] CompilerSupportLibraries_jll v1.5.5+2
  [deac9b47] LibCURL_jll v8.22.0+0
  [e37daf67] LibGit2_jll v1.9.7+0
  [29816b5a] LibSSH2_jll v1.11.104+0
  [14a3606d] MozillaCACerts_jll v2026.8.13
  [4536629a] OpenBLAS_jll v0.3.30+0
  [05823500] OpenLibm_jll v0.8.7+0
  [458c3c95] OpenSSL_jll v3.5.8+0
  [efcefdf7] PCRE2_jll v10.46.0+0
  [bea87d4a] SuiteSparse_jll v7.10.1+0
  [83775a58] Zlib_jll v1.3.2+0
  [3161d3a3] Zstd_jll v1.5.7+1
  [8e850b90] libblastrampoline_jll v5.15.0+0
  [8e850ede] nghttp2_jll v1.70.0+0
  [3f19e933] p7zip_jll v17.8.3+0
Info Packages marked with ⌃ and ⌅ have new versions available. Those with ⌃ may be upgradable, but those with ⌅ are restricted by compatibility constraints from upgrading. To see why use `status --outdated -m`
Info Packages marked with [deprecated] are no longer maintained. Use `status --deprecated -m` to see more information.
```

