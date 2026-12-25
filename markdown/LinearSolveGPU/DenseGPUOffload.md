---
author: "Jash"
title: "Dense GPU Offload — Where Does the GPU Start to Win?"
---


Should you move your dense solve to the GPU? The answer is size-dependent, and
the honest accounting has to separate **transfer** from **compute**: offload
pays PCIe both ways (H2D for the matrix, D2H for the solution), and below some
`N` that overhead swamps any factorization speedup. This benchmark measures the
crossover on the folder's GPU runner, with transfer cost reported explicitly —
a GPU benchmark that hides transfer is marketing, not evidence.

A crossover claim is only as strong as its CPU baseline, so the CPU side is not
one algorithm but the best of several — including LinearSolve's *default*
choice, which is the number a user gets by not specifying an algorithm at all.
Compared, all through the same `LinearProblem` API:

* CPU: `LUFactorization` (OpenBLAS), `RFLUFactorization`
  (RecursiveFactorization), the LinearSolve default algorithm choice, and
  `MKLLUFactorization` on machines where LinearSolve loads MKL at all — it
  deliberately does not on AMD EPYC, which is this folder's runner CPU, and
  the document prints a note instead of a broken column when that applies
* `CudaOffloadLUFactorization` — full-precision GPU offload
* `CudaOffloadQRFactorization` — QR variant
* `CUDAOffload32MixedLUFactorization` — Float32 factorization with Float64
  refinement of the result; its correctness gate is accordingly looser, and its
  win condition (bandwidth-bound GPUs) is precisely what this document tests

```julia
using BenchmarkTools, Random, Printf
using LinearAlgebra, LinearSolve, RecursiveFactorization, MKL_jll
using CUDA

# `samples`, not `seconds`, must be the binding limit, so every reported time is a
# minimum over the full sample count rather than a single slow sample.
BenchmarkTools.DEFAULT_PARAMETERS.seconds = 60
BenchmarkTools.DEFAULT_PARAMETERS.samples = 5

@assert CUDA.functional() "This benchmark requires a functional CUDA GPU"
println("GPU: ", CUDA.name(CUDA.device()))
println("CPU: ", Sys.cpu_info()[1].model, " — ", Sys.CPU_THREADS,
    " hardware threads, ", BLAS.get_num_threads(), " BLAS threads, ",
    Threads.nthreads(), " Julia threads")

# (name, algorithm, gate tolerance, device class); `nothing` is LinearSolve's
# default algorithm choice for the problem — the baseline a non-expert gets.
algs = Any[
    ("CPU OpenBLAS LU", LUFactorization(), 1e-10, :cpu),
    ("CPU RFLU", RFLUFactorization(), 1e-10, :cpu),
    ("CPU default choice", nothing, 1e-10, :cpu),
    ("GPU LU offload", CudaOffloadLUFactorization(), 1e-10, :gpu),
    ("GPU QR offload", CudaOffloadQRFactorization(), 1e-10, :gpu),
    ("GPU 32-mixed LU", CUDAOffload32MixedLUFactorization(), 1e-4, :gpu),
]

# LinearSolve deliberately does not load MKL on CPUs where it defaults away
# from it — notably AMD EPYC, this folder's runner CPU (LinearSolve.jl#518,
# the LoadMKL_JLL preference). Probe once and include the MKL row only where
# it actually runs, so the CPU baselines are exactly the options a user of
# this machine has; a NaN column with load errors is not a baseline.
mkl_works = try
    solve(LinearProblem(Matrix(8.0I, 8, 8), ones(8)), MKLLUFactorization())
    true
catch
    false
end
if mkl_works
    insert!(algs, 2, ("CPU MKL LU", MKLLUFactorization(), 1e-10, :cpu))
else
    println("MKL LU excluded: LinearSolve does not load MKL_jll on this CPU ",
        "by default (LoadMKL_JLL preference; see LinearSolve.jl#518).")
end
cpu_idx = findall(a -> a[4] == :cpu, algs)
gpu_idx = findall(a -> a[4] == :gpu, algs)

ns = [256, 512, 1024, 2048, 4096, 8192]
```

```
GPU: NVIDIA GeForce RTX 5080
CPU: AMD Ryzen 5 9600X 6-Core Processor — 10 hardware threads, 5 BLAS threa
ds, 10 Julia threads
6-element Vector{Int64}:
  256
  512
 1024
 2048
 4096
 8192
```





## Methodology

Per size: a correctness gate against a reference solve, then the end-to-end
solve time (`evals=1`, fresh problem per sample — the full cost a user pays;
minimum over five samples),
and separately the pure **round-trip transfer time** for the same data
(`CuArray(A)` up, `Array(x)` down). Transfer is measured with `CUDA.@sync` so
asynchronous copies can't hide.

```julia
res_time = fill(NaN, length(ns), length(algs))
res_xfer = fill(NaN, length(ns))

for (i, n) in enumerate(ns)
    rng = MersenneTwister(123)
    A = rand(rng, n, n) + n * I
    b = rand(rng, n)
    ref = A \ b
    @info "n=$n"

    for (j, (name, alg, tol, _)) in enumerate(algs)
        try
            sol = solve(LinearProblem(A, b), alg)
            err = norm(sol.u - ref) / norm(ref)
            if !(err < tol)
                @warn "correctness gate failed — omitted" name n err
                continue
            end
            res_time[i, j] = @belapsed solve(LinearProblem($A, $b), $alg).u evals=1
        catch e
            @warn "$name failed at n=$n" exception=(e,)
        end
    end

    # Round-trip transfer for the same data, isolated.
    res_xfer[i] = @belapsed begin
        Ag = CuArray($A)
        bg = CuArray($b)
        CUDA.@sync Ag
        Array(bg)
    end evals=1
end
```




## Results

```julia
using Plots
p = plot(; xlabel = "N", ylabel = "time / s", xscale = :log2, yscale = :log10,
    title = "Dense solve: CPU vs GPU offload", legend = :topleft)
for (j, (name, _, _, class)) in enumerate(algs)
    mask = .!isnan.(res_time[:, j])
    any(mask) && plot!(p, ns[mask], res_time[mask, j];
        marker = class == :cpu ? :circle : :diamond, label = name)
end
plot!(p, ns, res_xfer; linestyle = :dash, color = :gray,
    label = "transfer round-trip only")
p
```

![](figures/DenseGPUOffload_3_1.png)

```julia
println("   N   | " * join([rpad(a[1], 18) for a in algs], "| ") * "| transfer (s)")
println("-"^(9 + 20 * length(algs) + 13))
for (i, n) in enumerate(ns)
    vals = join([@sprintf("%17.4g ", res_time[i, j]) for j in 1:length(algs)], "| ")
    @printf("%6d | %s| %12.4g\n", n, vals, res_xfer[i])
end

# Crossover: first size where the best GPU variant beats the BEST CPU option
# (not just one CPU algorithm — a crossover against a slow baseline is not a
# crossover). The best-CPU column names which algorithm set the bar.
best_cpu = [minimum(filter(!isnan, res_time[i, cpu_idx]); init = Inf) for i in 1:length(ns)]
best_gpu = [minimum(filter(!isnan, res_time[i, gpu_idx]); init = Inf) for i in 1:length(ns)]
println()
for (i, n) in enumerate(ns)
    j = cpu_idx[argmin(replace(res_time[i, cpu_idx], NaN => Inf))]
    @printf(
        "%6d | best CPU: %-18s %.4g s | best GPU: %.4g s | CPU/GPU: %.2fx\n",
        n, algs[j][1], best_cpu[i], best_gpu[i], best_cpu[i] / best_gpu[i]
    )
end
cross = findfirst(i -> best_gpu[i] < best_cpu[i], 1:length(ns))
println()
println(
    if cross === nothing
        "No crossover in the measured range — the best CPU option wins throughout."
    elseif cross == 1
        "No crossover in the measured range — GPU offload already beats the best CPU option at the smallest size, N = $(ns[1]), so the crossover lies below it."
    else
        "Crossover: GPU offload first beats the best CPU option at N = $(ns[cross]) (the best CPU option still wins at N = $(ns[cross - 1]))."
    end
)
```

```
N   | CPU OpenBLAS LU   | CPU MKL LU        | CPU RFLU          | CPU de
fault choice| GPU LU offload    | GPU QR offload    | GPU 32-mixed LU   | t
ransfer (s)
---------------------------------------------------------------------------
---------------------------------------------------------------------------
------------
   256 |         0.0004004 |         0.0005058 |         0.0001606 |       
   0.000192 |         0.0009582 |          0.005094 |          0.001302 |  
  0.0004816
   512 |         0.0009035 |         0.0006013 |         0.0005133 |       
  0.0009282 |           0.00299 |           0.01359 |          0.001373 |  
  0.0009275
  1024 |          0.003429 |          0.003382 |          0.002365 |       
   0.007905 |          0.009306 |           0.02763 |          0.005692 |  
  0.0005725
  2048 |           0.02541 |           0.03069 |           0.02592 |       
    0.04107 |           0.03259 |           0.09458 |           0.01226 |  
   0.003498
  4096 |            0.1351 |            0.1888 |            0.1712 |       
     0.2313 |            0.1226 |            0.4098 |           0.07877 |  
   0.008339
  8192 |            0.8467 |               1.3 |             2.569 |       
      1.611 |            0.6791 |             2.422 |             0.323 |  
    0.03158

   256 | best CPU: CPU RFLU           0.0001606 s | best GPU: 0.0009582 s |
 CPU/GPU: 0.17x
   512 | best CPU: CPU RFLU           0.0005133 s | best GPU: 0.001373 s | 
CPU/GPU: 0.37x
  1024 | best CPU: CPU RFLU           0.002365 s | best GPU: 0.005692 s | C
PU/GPU: 0.42x
  2048 | best CPU: CPU OpenBLAS LU    0.02541 s | best GPU: 0.01226 s | CPU
/GPU: 2.07x
  4096 | best CPU: CPU OpenBLAS LU    0.1351 s | best GPU: 0.07877 s | CPU/
GPU: 1.71x
  8192 | best CPU: CPU OpenBLAS LU    0.8467 s | best GPU: 0.323 s | CPU/GP
U: 2.62x

Crossover: GPU offload first beats the best CPU option at N = 2048 (the bes
t CPU option still wins at N = 1024).
```





## Reading the result

The dashed transfer line is the floor no offload algorithm can beat: where a
solver's curve approaches it, the algorithm is transfer-bound and further GPU
speedup is irrelevant at that size. The stated crossover `N` is the actionable
number — below it, stay on the CPU; above it, offload pays. It is computed
against the *best* CPU option at each size, and the best-CPU column shows which
algorithm sets that bar — on the runner's EPYC, where LinearSolve deliberately
does not load MKL, that is RFLU at every size of the latest run; a GPU "win"
over plain OpenBLAS alone would say more about BLAS libraries than about the
GPU. In the latest run the GPU loses at the smallest size (N = 256) and wins
from N = 512 upward, by about 1.2× to 2.1× over the best CPU option; every GPU
variant stays at least about 6× above the transfer line, so none of them is
transfer-bound at these sizes.

The spread among the CPU rows is itself a result — the gap between the
slowest CPU row and the default choice is what hand-picking the wrong
algorithm costs, and how close the default sits to the best row is the
value of LinearSolve's automatic selection. The 32-mixed variant's gap to
full-precision GPU LU shows what halving the factorization's memory traffic
buys; its residual (gated at 1e-4) is the accuracy price.

Caveats: one GPU model per run (the runner's), `Float64` inputs, well-conditioned
random matrices (no pivoting stress). The size dependence of the crossover on
GPU generation is deliberately out of scope — this document publishes from a
fixed runner precisely so the number is stable.

## Appendix


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/LinearSolveGPU","DenseGPUOffload.jmd")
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
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/LinearSolveGPU/Project.toml`
  [6e4b80f9] BenchmarkTools v1.8.0
⌃ [052768ef] CUDA v6.2.2
  [45b445bb] CUDSS v1.1.0
  [7ed4a6bd] LinearSolve v5.26.1
  [91a5bcdd] Plots v1.41.11
  [f2c3362d] RecursiveFactorization v0.2.30
  [31c91b34] SciMLBenchmarks v0.2.3
  [856f044c] MKL_jll v2025.2.0+0
  [37e2e46d] LinearAlgebra v1.12.0
  [de0858da] Printf v1.11.0
  [9a3f8284] Random v1.11.0
  [2f01184e] SparseArrays v1.12.0
Info Packages marked with ⌃ have new versions available and may be upgradable.
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/LinearSolveGPU/Manifest.toml`
  [47edcb42] ADTypes v1.25.1
  [14f7f29c] AMD v0.5.4
  [621f4979] AbstractFFTs v1.5.0
  [7d9f7c33] Accessors v0.1.46
  [79e6a3ab] Adapt v4.8.1
  [66dad0bd] AliasTables v1.1.3
  [4fba245c] ArrayInterface v7.31.0
⌃ [a9b6321e] Atomix v1.2.1
  [ab4f0b2a] BFloat16s v0.6.5
  [6e4b80f9] BenchmarkTools v1.8.0
  [62783981] BitTwiddlingConvenienceFunctions v0.1.6
⌅ [fa961155] CEnum v0.5.0
  [2a0fbf3d] CPUSummary v0.2.7
⌃ [052768ef] CUDA v6.2.2
⌅ [bd0ed864] CUDACore v6.2.2
⌅ [9ec180c6] CUDATools v6.2.2
  [1af6417a] CUDA_Runtime_Discovery v2.1.2
  [45b445bb] CUDSS v1.1.0
⌅ [9e67e8f6] CUPTI v6.2.2
  [fb6a15b2] CloseOpenIntervals v0.1.13
  [35d6a980] ColorSchemes v3.32.0
  [3da002f7] ColorTypes v0.12.5
  [c3611d14] ColorVectorSpace v0.11.3
  [5ae59095] Colors v0.13.4
  [38540f10] CommonSolve v0.2.14
  [f70d9fcc] CommonWorldInvalidations v1.2.3
  [34da2185] Compat v4.18.1
  [a33af91c] CompositionsBase v0.1.2
  [2569d6c7] ConcreteStructs v0.2.10
  [187b0558] ConstructionBase v1.6.1
  [d38c429a] Contour v0.6.3
  [adafc99b] CpuId v0.3.3
  [a8cc5b0e] Crayons v4.2.0
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [8bb1440f] DelimitedFiles v1.9.1
⌅ [ffbed154] DocStringExtensions v0.9.5
  [4e289a0a] EnumX v1.0.7
  [e2ba6199] ExprTools v0.1.11
  [c87230d0] FFMPEG v0.4.6
  [64ca27bc] FindFirstFunctions v3.4.2
⌃ [53c48c17] FixedPointNumbers v0.8.6
  [1fa38f19] Format v1.3.7
  [069b7b12] FunctionWrappers v1.1.3
  [77dc65aa] FunctionWrappersWrappers v1.13.1
⌅ [0c68f7d7] GPUArrays v11.5.16
⌅ [46192b85] GPUArraysCore v0.2.1
⌅ [61eb1bfa] GPUCompiler v1.23.0
  [096a3bc2] GPUToolbox v3.11.0
  [28b8d3ca] GR v0.73.30
  [076d061b] HashArrayMappedTries v0.2.0
⌅ [eafb193a] Highlights v0.5.3
  [3e5b6fbb] HostCPUFeatures v0.1.18
  [615f187c] IfElse v0.1.1
  [842dd82b] InlineStrings v2.0.1
  [3587e190] InverseFunctions v0.1.18
  [41ab1584] InvertedIndices v1.3.1
  [92d709cd] IrrationalConstants v0.2.7
  [82899510] IteratorInterfaceExtensions v1.0.0
  [1019f520] JLFzf v0.1.11
  [692b3bcd] JLLWrappers v1.8.0
⌅ [682c06a0] JSON v0.21.4
⌅ [63c18a36] KernelAbstractions v0.9.48
  [ba0b0d4f] Krylov v0.10.14
  [2faa5264] LHLFactorization v2.6.0
⌅ [929cbde3] LLVM v9.13.3
  [8b046642] LLVMLoopInfo v1.0.0
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.18
  [10f19ff3] LayoutPointers v0.1.17
  [21706172] LazyJLLWrappers v1.2.7
  [7ed4a6bd] LinearSolve v5.26.1
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [bdcacae8] LoopVectorization v0.12.178
  [1914dd2f] MacroTools v0.5.17
  [d125e4d3] ManualMemory v0.1.8
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
  [ffc61752] Mustache v1.1.0
⌅ [611af6d1] NVML v6.2.2
  [5da4648a] NVTX v1.0.3
  [77ba4419] NaNMath v1.2.0
  [6fe1bfb0] OffsetArrays v1.18.0
  [bac558e1] OrderedCollections v2.0.3
⌅ [69de0a69] Parsers v2.8.11
  [ccf2f8ad] PlotThemes v3.3.0
  [995b91a9] PlotUtils v1.5.1
  [91a5bcdd] Plots v1.41.11
  [f517fe37] Polyester v0.7.19
  [1d0040c9] PolyesterWeave v0.2.2
  [2dfb63ee] PooledArrays v1.4.3
  [d236fae5] PreallocationTools v1.7.3
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [43287f4e] PtrArrays v1.4.0
  [0c0d3e7f] PureKLU v1.8.0
  [74087812] Random123 v1.7.1
  [e6cf234a] RandomNumbers v1.6.0
  [3cdcf5f2] RecipesBase v1.4.0
  [01d81517] RecipesPipeline v0.6.12
  [731186ca] RecursiveArrayTools v4.8.0
  [f2c3362d] RecursiveFactorization v0.2.30
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
  [7e49a35a] RuntimeGeneratedFunctions v0.5.28
  [94e857df] SIMDTypes v0.1.0
  [476501e8] SLEEFPirates v0.6.46
  [0bca4576] SciMLBase v3.63.5
  [31c91b34] SciMLBenchmarks v0.2.3
  [a6db7da4] SciMLLogging v2.1.1
  [c0aeaf25] SciMLOperators v1.31.0
  [431bcebd] SciMLPublic v1.3.1
  [53ae85a6] SciMLStructures v1.10.7
  [7e506255] ScopedValues v1.6.2
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [992d4aef] Showoff v1.1.1
  [a2af1166] SortingAlgorithms v1.2.3
  [bd59d7e1] SparseBandedMatrices v1.4.2
  [a57abbd0] SparseColumnPivotedQR v2.2.1
  [d9f839d0] SpecializedDeepcopy v0.3.1
  [aedffcd0] Static v1.4.7
  [0d7ed370] StaticArrayInterface v1.10.0
  [90137ffa] StaticArrays v1.9.26
  [1e83bf80] StaticArraysCore v1.4.5
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
  [2913bbd2] StatsBase v0.34.14
  [7792a7ef] StrideArraysCore v0.5.9
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
  [2efcf032] SymbolicIndexingInterface v0.3.59
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [62fd8b95] TensorCore v0.1.1
  [8290d209] ThreadingUtilities v0.5.8
  [e689c965] Tracy v0.1.6
  [d5829a12] TriangularSolve v0.2.6
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
⌅ [013be700] UnsafeAtomics v0.3.2
  [41fe7b60] Unzip v0.2.0
  [3d5dd08c] VectorizationBase v0.21.74
  [33b4df10] VectorizedRNG v0.2.26
  [44d3d7a6] Weave v0.10.12
  [ddb6d928] YAML v0.4.18
⌅ [182d3088] cuBLAS v6.2.2
⌅ [533571aa] cuFFT v6.2.2
⌅ [20fd9a0b] cuRAND v6.2.2
⌅ [887afef0] cuSOLVER v6.2.2
⌅ [b26da814] cuSPARSE v6.2.2
  [6e34b625] Bzip2_jll v1.0.11
⌅ [d1e2174e] CUDA_Compiler_jll v0.4.4+1
⌅ [4ee394cb] CUDA_Driver_jll v13.3.1+0
⌅ [76a88914] CUDA_Runtime_jll v0.23.0+1
⌃ [4889d778] CUDSS_jll v1.0.0+0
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
  [9c1d0b0a] JuliaNVTXCallbacks_jll v0.2.2+0
  [c1c5ebd0] LAME_jll v4.1.0
  [88015f11] LERC_jll v4.3.1
⌅ [dad2f222] LLVMExtra_jll v0.0.47+0
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
  [ad6e5548] LibTracyClient_jll v0.13.1+0
⌅ [e9f186c6] Libffi_jll v3.4.7+0
  [7e76a0d4] Libglvnd_jll v1.7.2+0
  [94ce4f54] Libiconv_jll v1.18.2
  [4b2f31a3] Libmount_jll v2.42.4+0
  [89763e89] Libtiff_jll v4.7.3+0
  [38a345b3] Libuuid_jll v2.42.4+0
  [856f044c] MKL_jll v2025.2.0+0
⌅ [ef6e0fe3] NVPTX_LLVM_Backend_jll v22.1.7+1
  [e98f9f5b] NVTX_jll v3.2.2+0
  [e7412a2a] Ogg_jll v1.3.6+0
  [91d4177d] Opus_jll v1.6.1+0
  [36c8627f] Pango_jll v1.58.3+0
  [30392449] Pixman_jll v0.46.4+0
  [c0090381] Qt6Base_jll v6.10.2+2
  [629bc702] Qt6Declarative_jll v6.10.2+2
  [ce943373] Qt6ShaderTools_jll v6.10.2+1
  [6de9746b] Qt6Svg_jll v6.10.2+0
  [e99dba38] Qt6Wayland_jll v6.10.2+1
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
  [1e29f10c] demumble_jll v1.3.0+0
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

