---
author: "Chris Rackauckas"
title: "LU Factorization Benchmarks"
---
```julia
using BenchmarkTools, Random, VectorizationBase
using LinearAlgebra, LinearSolve, RecursiveFactorization, MKL_jll
# FastLapackInterface backs FastLUFactorization: its `init_cacheval`/`solve!` live in
# LinearSolveFastLapackInterfaceExt, so the algorithm silently has no method unless the
# package is loaded here. Same reason RecursiveFactorization is loaded above (it backs
# both RFLUFactorization and ButterflyFactorization).
using FastLapackInterface
nc = min(Int(VectorizationBase.num_cores()), Threads.nthreads())
BLAS.set_num_threads(nc)
BenchmarkTools.DEFAULT_PARAMETERS.seconds = 0.5

function luflop(m, n = m; innerflop = 2)
    sum(1:min(m, n)) do k
        invflop = 1
        scaleflop = max(m - k, 0)
        updateflop = innerflop * max(m - k, 0) * max(n - k, 0)
        invflop + scaleflop + updateflop
    end
end

# LinearSolve's LoadMKL_JLL preference defaults to false on AMD EPYC (this
# runner's CPU; SciML/LinearSolve.jl#518), and when it is false MKL_jll is not loaded
# at all, so MKLLUFactorization throws instead of running. This folder's
# Project.toml sets the preference to true precisely so MKL IS measured here:
# whether MKL still loses to OpenBLAS and RF on EPYC is a question this
# benchmark should answer, not assume. The probe is a safety net: if MKL
# still cannot load, say so on the page rather than erroring the sweep.
mkl_works = try
    solve(LinearProblem(Matrix(8.0I, 8, 8), ones(8)), MKLLUFactorization())
    true
catch
    false
end
mkl_works || println("MKLLUFactorization excluded: MKL failed to load in this ",
    "environment even with LoadMKL_JLL = true (see SciML/LinearSolve.jl#518).")

algs = [LUFactorization(), GenericLUFactorization(), RFLUFactorization(),
    (mkl_works ? [MKLLUFactorization()] : [])...,
    FastLUFactorization(), SimpleLUFactorization(),
    ButterflyFactorization(Val(true))]
res = [Float64[] for i in 1:length(algs)]

ns = 4:8:500
for i in 1:length(ns)
    n = ns[i]
    @info "$n × $n"
    rng = MersenneTwister(123)
    global A = rand(rng, n, n)
    global b = rand(rng, n)
    global u0 = rand(rng, n)

    for j in 1:length(algs)
        bt = @belapsed solve(prob, $(algs[j])).u setup=(prob = LinearProblem(
            copy(A), copy(b); u0 = copy(u0),
            alias = LinearAliasSpecifier(alias_A = true, alias_b = true)))
        push!(res[j], luflop(n) / bt / 1e9)
    end
end

using Plots
__parameterless_type(T) = Base.typename(T).wrapper
parameterless_type(x) = __parameterless_type(typeof(x))
parameterless_type(::Type{T}) where {T} = __parameterless_type(T)

p = plot(
    ns, res[1]; ylabel = "GFLOPs", xlabel = "N", title = "GFLOPs for NxN LU Factorization",
    label = string(Symbol(parameterless_type(algs[1]))), legend = :outertopright)
for i in 2:length(res)
    plot!(p, ns, res[i]; label = string(Symbol(parameterless_type(algs[i]))))
end
p
```

![](figures/LUFactorization_1_1.png)



## Declarative Work-Precision & Cache Reuse

The section below uses `SciMLBenchmarkTools.autobenchmark` with `DenseLinearSolve`
to discover loaded dense direct solvers via `SciMLBase.alg_spec`, report both
fresh-factorization (`:factorize`) and cached re-solve (`:resolve`) performance
at `N = 500`, and rank methods by Pareto frontier.

```julia
using SciMLBenchmarkTools

rng_wp = MersenneTwister(123)
A_dense = rand(rng_wp, 500, 500)
b_dense = rand(rng_wp, 500)
prob_dense = LinearProblem(A_dense, b_dense)

dense_profile = DenseLinearSolve(
    coverage = :comprehensive,
    outputs = (:factorize, :resolve),
    include_cache_reuse = true,
    exclude = mkl_works ? Symbol[] : [:mkl_lu],
    numruns = 20,
    timeout = 30.0,
)
dense_report = autobenchmark(
    prob_dense, dense_profile;
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "DenseLU500",
)
for view in plot_views(dense_report; lanes = (:factorize, :resolve))
    display(plot(view))
end
```

![](figures/LUFactorization_2_1.png)
![](figures/LUFactorization_2_2.png)
![](figures/LUFactorization_2_3.png)
![](figures/LUFactorization_2_4.png)
![](figures/LUFactorization_2_5.png)
![](figures/LUFactorization_2_6.png)
![](figures/LUFactorization_2_7.png)
![](figures/LUFactorization_2_8.png)
![](figures/LUFactorization_2_9.png)
![](figures/LUFactorization_2_10.png)
![](figures/LUFactorization_2_11.png)
![](figures/LUFactorization_2_12.png)
![](figures/LUFactorization_2_13.png)
![](figures/LUFactorization_2_14.png)
![](figures/LUFactorization_2_15.png)
![](figures/LUFactorization_2_16.png)

```julia
Base.Text(report_summary_markdown(dense_report))
```

# Benchmark Report: DenseLU500

## Lane: `:factorize` (`:relres`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| Default | 4/4 | 8.64e-14 | 0.000568 | polyalgorithm, linearsolve, reference, dense, factorize, linear_solver |
| LUFactorization | 4/4 | 5.71e-14 | 0.000643 | lu, linearsolve, reference, direct, dense, factorize, linear_solver |
| QRFactorization | 4/4 | 1.24e-14 | 0.00131 | qr, linearsolve, reference, direct, dense, factorize, linear_solver |
| LHLFactorization | 4/4 | 7e-15 | 0.00514 | lu, linearsolve, direct, dense, factorize, linear_solver |
| MKLLUFactorization | 4/4 | 9.12e-14 | 0.000517 | lu, linearsolve, mkl, direct, dense, factorize, linear_solver |
| OpenBLASLUFactorization | 4/4 | 5.71e-14 | 0.00075 | lu, linearsolve, direct, dense, factorize, linear_solver |
| RFLUFactorization | 4/4 | 8.64e-14 | 0.000532 | lu, linearsolve, recursive_factorization, direct, dense, factorize, linear_solver |
| BunchKaufmanFactorization | 0/4 | — | — | symmetric, linearsolve, direct, dense, factorize, linear_solver |
| ButterflyFactorization | 0/4 | — | — | lu, linearsolve, direct, dense, factorize, linear_solver |
| FastLUFactorization | 0/4 | — | — | lu, linearsolve, direct, dense, factorize, linear_solver |
| GenericLUFactorization | 4/4 | 9.59e-14 | 0.00158 | lu, linearsolve, direct, dense, factorize, linear_solver |
| LDLtFactorization | 0/4 | — | — | symmetric, linearsolve, direct, dense, factorize, linear_solver |
| NormalCholeskyFactorization | 4/4 | 8.04e-12 | 0.000748 | cholesky, least_squares, linearsolve, direct, dense, factorize, linear_solver |
| SimpleLUFactorization | 4/4 | 9.93e-14 | 0.0133 | lu, linearsolve, direct, dense, factorize, linear_solver |
| SVDFactorization | 4/4 | 2.2e-14 | 0.0211 | svd, linearsolve, direct, dense, factorize, linear_solver |

## Lane: `:resolve` (`:relres`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| Default | 4/4 | 1.22e-13 | 1.51e-05 | polyalgorithm, linearsolve, reference, dense, resolve, cache_reuse, linear_solver |
| LUFactorization | 4/4 | 8.34e-14 | 2.46e-05 | lu, linearsolve, reference, direct, dense, resolve, cache_reuse, linear_solver |
| QRFactorization | 4/4 | 2.05e-14 | 3.81e-05 | qr, linearsolve, reference, direct, dense, resolve, cache_reuse, linear_solver |
| LHLFactorization | 4/4 | 1.14e-14 | 6.71e-05 | lu, linearsolve, direct, dense, resolve, cache_reuse, linear_solver |
| MKLLUFactorization | 4/4 | 1.17e-13 | 2.25e-05 | lu, linearsolve, mkl, direct, dense, resolve, cache_reuse, linear_solver |
| OpenBLASLUFactorization | 4/4 | 8.34e-14 | 2.39e-05 | lu, linearsolve, direct, dense, resolve, cache_reuse, linear_solver |
| RFLUFactorization | 4/4 | 1.22e-13 | 1.49e-05 | lu, linearsolve, recursive_factorization, direct, dense, resolve, cache_reuse, linear_solver |
| BunchKaufmanFactorization | 0/4 | — | — | symmetric, linearsolve, direct, dense, resolve, cache_reuse, linear_solver |
| ButterflyFactorization | 0/4 | — | — | lu, linearsolve, direct, dense, resolve, cache_reuse, linear_solver |
| FastLUFactorization | 0/4 | — | — | lu, linearsolve, direct, dense, resolve, cache_reuse, linear_solver |
| GenericLUFactorization | 4/4 | 1.17e-13 | 2.43e-05 | lu, linearsolve, direct, dense, resolve, cache_reuse, linear_solver |
| LDLtFactorization | 0/4 | — | — | symmetric, linearsolve, direct, dense, resolve, cache_reuse, linear_solver |
| NormalCholeskyFactorization | 4/4 | 1.17e-11 | 7.22e-05 | cholesky, least_squares, linearsolve, direct, dense, resolve, cache_reuse, linear_solver |
| SimpleLUFactorization | 4/4 | 1.17e-13 | 8.88e-05 | lu, linearsolve, direct, dense, resolve, cache_reuse, linear_solver |
| SVDFactorization | 4/4 | 2.65e-14 | 3.28e-05 | svd, linearsolve, direct, dense, resolve, cache_reuse, linear_solver |

## Failures and Timeouts

| Lane | Algorithm | abstol | reltol | Status | Detail |
|:--|:--|--:|--:|:--|:--|
| factorize | BunchKaufmanFactorization | 0.0001 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| factorize | BunchKaufmanFactorization | 1e-06 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| factorize | BunchKaufmanFactorization | 1e-08 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| factorize | BunchKaufmanFactorization | 1e-10 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| factorize | ButterflyFactorization | 0.0001 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| factorize | ButterflyFactorization | 1e-06 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| factorize | ButterflyFactorization | 1e-08 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| factorize | ButterflyFactorization | 1e-10 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| factorize | FastLUFactorization | 0.0001 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| factorize | FastLUFactorization | 1e-06 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| factorize | FastLUFactorization | 1e-08 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| factorize | FastLUFactorization | 1e-10 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| factorize | LDLtFactorization | 0.0001 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| factorize | LDLtFactorization | 1e-06 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| factorize | LDLtFactorization | 1e-08 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| factorize | LDLtFactorization | 1e-10 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| resolve | BunchKaufmanFactorization | 0.0001 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| resolve | BunchKaufmanFactorization | 1e-06 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| resolve | BunchKaufmanFactorization | 1e-08 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| resolve | BunchKaufmanFactorization | 1e-10 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| resolve | ButterflyFactorization | 0.0001 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| resolve | ButterflyFactorization | 1e-06 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| resolve | ButterflyFactorization | 1e-08 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| resolve | ButterflyFactorization | 1e-10 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| resolve | FastLUFactorization | 0.0001 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| resolve | FastLUFactorization | 1e-06 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| resolve | FastLUFactorization | 1e-08 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| resolve | FastLUFactorization | 1e-10 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| resolve | LDLtFactorization | 0.0001 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| resolve | LDLtFactorization | 1e-06 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| resolve | LDLtFactorization | 1e-08 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| resolve | LDLtFactorization | 1e-10 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| KrylovJL_GMRES | krylov | iterative solver disabled (set include_iterative = true) |
| KLUFactorization | linearsolve | sparse-only solver skipped on DenseLinearSolve profile |
| UMFPACKFactorization | linearsolve | sparse-only solver skipped on DenseLinearSolve profile |
| CudaOffloadLUFactorization | cuda | GPU offload solver disabled (set include_gpu = true) |
| KrylovJL_BICGSTAB | krylov | iterative solver disabled (set include_iterative = true) |
| KrylovJL_CG | krylov | iterative solver disabled (set include_iterative = true) |
| AppleAccelerateLUFactorization | linearsolve | inapplicable to benchmark context |
| CholeskyFactorization | linearsolve | SPD-only solver skipped: matrix definiteness not auto-checked above 256×256 (set spd = true to include) |
| CHOLMODFactorization | linearsolve | sparse-only solver skipped on DenseLinearSolve profile |
| PureKLUFactorization | linearsolve | sparse-only solver skipped on DenseLinearSolve profile |
| PureUMFPACKFactorization | linearsolve | sparse-only solver skipped on DenseLinearSolve profile |
| SupernodalLUFactorization | linearsolve | sparse-only solver skipped on DenseLinearSolve profile |
| MetalLUFactorization | metal | GPU offload solver disabled (set include_gpu = true) |
| MKLPardisoFactorize | pardiso | sparse-only solver skipped on DenseLinearSolve profile |
| SparspakFactorization | sparspak | sparse-only solver skipped on DenseLinearSolve profile |
| CUDAOffload32MixedLUFactorization | cuda | GPU offload solver disabled (set include_gpu = true) |
| CudaOffloadQRFactorization | cuda | GPU offload solver disabled (set include_gpu = true) |
| CUSOLVERRFFactorization | cuda | sparse-only solver skipped on DenseLinearSolve profile |
| HYPREAlgorithm | hypre | sparse-only solver skipped on DenseLinearSolve profile |
| KrylovJL_CRAIGMR | krylov | iterative solver disabled (set include_iterative = true) |
| KrylovJL_FGMRES | krylov | iterative solver disabled (set include_iterative = true) |
| KrylovJL_LSMR | krylov | iterative solver disabled (set include_iterative = true) |
| KrylovJL_MINARES | krylov | iterative solver disabled (set include_iterative = true) |
| KrylovJL_MINRES | krylov | iterative solver disabled (set include_iterative = true) |
| BLISLUFactorization | linearsolve | inapplicable to benchmark context |
| SimpleGMRES | linearsolve | iterative solver disabled (set include_iterative = true) |
| SparseColumnPivotedQRFactorization | linearsolve | sparse-only solver skipped on DenseLinearSolve profile |
| SupernodalLUFactorization (threaded) | linearsolve | sparse-only solver skipped on DenseLinearSolve profile |
| MUMPSFactorization | mumps | sparse-only solver skipped on DenseLinearSolve profile |
| ParUFactorization | paru | sparse-only solver skipped on DenseLinearSolve profile |
| PETScAlgorithm | petsc | sparse-only solver skipped on DenseLinearSolve profile |
| SuperLUDISTFactorization | superlu_dist | sparse-only solver skipped on DenseLinearSolve profile |






## Appendix


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/LinearSolve","LUFactorization.jmd")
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
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/LinearSolve/Project.toml`
  [6e4b80f9] BenchmarkTools v1.8.0
  [29a986be] FastLapackInterface v2.1.1
⌃ [7ed4a6bd] LinearSolve v5.22.0
  [b51810bb] MatrixDepot v1.1.3
  [46dd5b70] Pardiso v1.1.2
  [91a5bcdd] Plots v1.41.11
  [b7e1f0a2] PureUMFPACK v1.2.1
  [f2c3362d] RecursiveFactorization v0.2.30
⌃ [0bca4576] SciMLBase v3.63.0
  [b3e5b1b7] SciMLBenchmarkTools v1.0.0 `https://github.com/SciML/SciMLBenchmarkTools.jl#d6de373`
  [31c91b34] SciMLBenchmarks v0.2.3
  [e56a9233] Sparspak v0.3.15
  [10745b16] Statistics v1.11.5
  [3d5dd08c] VectorizationBase v0.21.74
  [856f044c] MKL_jll v2025.2.0+0
⌃ [9e0b026c] ParU_jll v1.0.0+0
  [37e2e46d] LinearAlgebra v1.12.0
  [44cfe95a] Pkg v1.12.1
  [9a3f8284] Random v1.11.0
  [2f01184e] SparseArrays v1.12.0
Info Packages marked with ⌃ have new versions available and may be upgradable.
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/LinearSolve/Manifest.toml`
  [47edcb42] ADTypes v1.25.1
  [14f7f29c] AMD v0.5.4
  [7d9f7c33] Accessors v0.1.46
  [79e6a3ab] Adapt v4.8.1
  [66dad0bd] AliasTables v1.1.3
  [4fba245c] ArrayInterface v7.31.0
  [6e4b80f9] BenchmarkTools v1.8.0
  [62783981] BitTwiddlingConvenienceFunctions v0.1.6
  [2a0fbf3d] CPUSummary v0.2.7
  [79a69506] ChannelBuffers v0.4.5
  [0b6fb165] ChunkCodecCore v1.0.2
  [4c0bbee4] ChunkCodecLibZlib v1.1.0
  [55437552] ChunkCodecLibZstd v1.0.0
  [fb6a15b2] CloseOpenIntervals v0.1.13
  [944b1d66] CodecZlib v0.7.9
  [35d6a980] ColorSchemes v3.32.0
  [3da002f7] ColorTypes v0.12.5
  [c3611d14] ColorVectorSpace v0.11.3
  [5ae59095] Colors v0.13.4
  [38540f10] CommonSolve v0.2.14
  [f70d9fcc] CommonWorldInvalidations v1.2.3
  [34da2185] Compat v4.18.1
  [a33af91c] CompositionsBase v0.1.2
  [2569d6c7] ConcreteStructs v0.2.9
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
  [29a986be] FastLapackInterface v2.1.1
  [5789e2e9] FileIO v1.20.0
  [64ca27bc] FindFirstFunctions v3.4.2
  [53c48c17] FixedPointNumbers v0.9.4
  [1fa38f19] Format v1.3.7
  [069b7b12] FunctionWrappers v1.1.3
  [77dc65aa] FunctionWrappersWrappers v1.13.1
  [46192b85] GPUArraysCore v0.2.2
  [28b8d3ca] GR v0.73.30
  [f67ccb44] HDF5 v0.17.5
  [0e5da7e1] HDF5DocURLs v1.1.0
  [076d061b] HashArrayMappedTries v0.2.0
⌅ [eafb193a] Highlights v0.5.3
  [3e5b6fbb] HostCPUFeatures v0.1.18
  [615f187c] IfElse v0.1.1
  [842dd82b] InlineStrings v2.0.1
  [3587e190] InverseFunctions v0.1.18
  [41ab1584] InvertedIndices v1.3.1
  [92d709cd] IrrationalConstants v0.2.7
  [82899510] IteratorInterfaceExtensions v1.0.0
  [033835bb] JLD2 v0.6.8
  [1019f520] JLFzf v0.1.11
  [692b3bcd] JLLWrappers v1.8.0
⌅ [682c06a0] JSON v0.21.4
  [ba0b0d4f] Krylov v0.10.13
⌃ [2faa5264] LHLFactorization v2.5.0
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.18
  [10f19ff3] LayoutPointers v0.1.17
  [21706172] LazyJLLWrappers v1.2.7
⌃ [7ed4a6bd] LinearSolve v5.22.0
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [bdcacae8] LoopVectorization v0.12.178
  [23992714] MAT v0.13.0
  [3da0fdf6] MPIPreferences v0.1.12
  [1914dd2f] MacroTools v0.5.17
  [d125e4d3] ManualMemory v0.1.8
  [b51810bb] MatrixDepot v1.1.3
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
  [ffc61752] Mustache v1.1.0
  [77ba4419] NaNMath v1.2.0
  [6fe1bfb0] OffsetArrays v1.18.0
  [bac558e1] OrderedCollections v2.0.3
  [46dd5b70] Pardiso v1.1.2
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
⌃ [0c0d3e7f] PureKLU v1.7.2
  [b7e1f0a2] PureUMFPACK v1.2.1
  [3cdcf5f2] RecipesBase v1.4.0
  [01d81517] RecipesPipeline v0.6.12
  [731186ca] RecursiveArrayTools v4.7.0
  [f2c3362d] RecursiveFactorization v0.2.30
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
  [7e49a35a] RuntimeGeneratedFunctions v0.5.28
  [94e857df] SIMDTypes v0.1.0
  [476501e8] SLEEFPirates v0.6.46
⌃ [0bca4576] SciMLBase v3.63.0
  [b3e5b1b7] SciMLBenchmarkTools v1.0.0 `https://github.com/SciML/SciMLBenchmarkTools.jl#d6de373`
  [31c91b34] SciMLBenchmarks v0.2.3
  [a6db7da4] SciMLLogging v2.1.1
⌃ [c0aeaf25] SciMLOperators v1.30.7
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
  [e56a9233] Sparspak v0.3.15
⌅ [d9f839d0] SpecializedDeepcopy v0.2.2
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
  [09ab397b] StructArrays v0.7.5
  [ec057cc2] StructUtils v2.12.1
  [2efcf032] SymbolicIndexingInterface v0.3.58
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [62fd8b95] TensorCore v0.1.1
  [8290d209] ThreadingUtilities v0.5.8
  [3bb67fe8] TranscodingStreams v0.11.3
  [d5829a12] TriangularSolve v0.2.6
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
  [41fe7b60] Unzip v0.2.0
  [3d5dd08c] VectorizationBase v0.21.74
  [33b4df10] VectorizedRNG v0.2.26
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
  [0234f1f7] HDF5_jll v2.3.0+0
  [2e76f6c2] HarfBuzz_jll v100.15002.0+0
  [e33a78d0] Hwloc_jll v2.16.0+0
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
  [b5ada748] MPIABI_jll v1.0.2+0
  [7cb0a576] MPICH_jll v5.0.4+0
  [f1f71cc9] MPItrampoline_jll v5.5.7+0
  [9237b28f] MicrosoftMPI_jll v10.1.5+0
  [e7412a2a] Ogg_jll v1.3.6+0
  [fe0851c0] OpenMPI_jll v5.0.14+0
  [91d4177d] Opus_jll v1.6.1+0
  [36c8627f] Pango_jll v1.58.3+0
⌃ [9e0b026c] ParU_jll v1.0.0+0
  [30392449] Pixman_jll v0.46.4+0
  [c0090381] Qt6Base_jll v6.10.2+2
  [629bc702] Qt6Declarative_jll v6.10.2+2
  [ce943373] Qt6ShaderTools_jll v6.10.2+1
  [6de9746b] Qt6Svg_jll v6.10.2+0
  [e99dba38] Qt6Wayland_jll v6.10.2+1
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

