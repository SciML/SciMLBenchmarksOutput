---
author: "Jash"
title: "Sparse Direct Solver Comparison — Factorization and Cached Re-solve"
---


Which sparse direct solver should you use? This benchmark compares the sparse LU
backends LinearSolve.jl ships (all except ParU, which is excluded for the reason
given at the end) — including the new pure-Julia
`SupernodalLUFactorization` (Schenk–Gärtner supernodal LU) — on finite-difference
matrices in 1, 2, and 3 space dimensions, across sizes from 10 to ~40,000 unknowns.

Two costs are reported separately, because real workloads pay them differently:

* **First solve** — `init` + numeric factorization + triangular solve. What you pay
  the first time, or every time if you throw the factorization away.
* **Cached re-solve** — a new right-hand side through the *existing* factorization
  via `solve!` on the cache. This is the cost that dominates ODE/nonlinear workflows,
  and the reason LinearSolve's `init`/`solve!` API exists.

The **Default** line runs `LinearProblem` with no algorithm specified — it shows what
LinearSolve's automatic selection actually picks for these matrices, so you can judge
whether hand-picking is worth it.

CI budget note: the size sweep is bounded by `kmax` below (~40k unknowns max per
dimension). Expected wall time is well under two hours on the benchmark runner; if
sizes are raised, raise the folder timeout to match.

```julia
using BenchmarkTools, Random
using LinearAlgebra, SparseArrays, LinearSolve, Sparspak
# PureUMFPACK backs PureUMFPACKFactorization via LinearSolvePureUMFPACKExt.
# Use `import` (not `using`): PureUMFPACK ≤0.1 exports `solve`, which collides
# with LinearSolve/CommonSolve. PureKLU / SupernodalLU need no extra load.
import PureUMFPACK
import Pardiso
import ParU_jll
using Plots

BenchmarkTools.DEFAULT_PARAMETERS.seconds = 0.5
BenchmarkTools.DEFAULT_PARAMETERS.samples = 10

# Sparse matrix generation on an n-dimensional rectangular grid. After
# https://discourse.julialang.org/t/seven-lines-of-julia-examples-sought/50416/135
# by A. Braunstein (same generator as SparsePDE.jmd).

A ⊕ B = kron(I(size(B, 1)), A) + kron(B, I(size(A, 1)))

function lattice(n; Tv = Float64)
    d = fill(2 * one(Tv), n)
    d[1] = one(Tv)
    d[end] = one(Tv)
    spdiagm(1 => -ones(Tv, n - 1), 0 => d, -1 => -ones(Tv, n - 1))
end

lattice(L...; Tv = Float64) = lattice(L[1]; Tv) ⊕ lattice(L[2:end]...; Tv)

#
# Matrix like a finite difference discretization of ``-Δu + δu`` in a
# `dim`-dimensional unit cube with approximately N unknowns; strictly diagonally
# dominant, so every method here should succeed — and we verify that they do.
#
function fdmatrix(N; dim = 2, Tv = Float64, δ = 1.0e-2)
    n = N^(1 / dim) |> ceil |> Int
    lattice([n for i in 1:dim]...; Tv) + Tv(δ) * I
end

# `nothing` = LinearSolve's automatic default selection.
algs = [
    ("UMFPACK", UMFPACKFactorization()),
    ("KLU", KLUFactorization()),
    ("Pardiso", MKLPardisoFactorize()),
    ("Sparspak", SparspakFactorization()),
    ("PureKLU", PureKLUFactorization()),
    ("PureUMFPACK", PureUMFPACKFactorization()),
    # ParU is EXCLUDED from this sweep. Its METIS-based analysis routes every
    # allocation through Julia's counted-malloc path, and across many
    # factorizations this ratchets the GC's allocation accounting upward
    # irreversibly (GC.gc(true) does not reset it). Once tripped, EVERY
    # allocation-heavy code path in the process crawls — a later sweep wedged
    # inside SupernodalLU's symbolic analysis purely as collateral. Sub-second
    # solves become hours. See the LinearSolve.jl issue for the reproducer.
    ("SupernodalLU", SupernodalLUFactorization()),
    ("SupernodalLU (threaded)", SupernodalLUFactorization(threaded = true)),
    ("Default", nothing),
]
algnames = first.(algs)
cols = [:red, :blue, :green, :magenta, :gold, :brown, :turquoise, :orange, :black]
```

```
9-element Vector{Symbol}:
 :red
 :blue
 :green
 :magenta
 :gold
 :brown
 :turquoise
 :orange
 :black
```





## Methodology

For each matrix and algorithm we measure:

1. `t_first`: `init` + `solve!` from scratch, fresh per sample. Includes symbolic
   analysis, numeric factorization, and one triangular solve.
2. `t_resolve`: `solve!` on the already-factorized cache. LinearSolve only refactors
   when the matrix changes, so this isolates the backsolve.

Every timed configuration is first checked for correctness (relative residual
`< 1e-8`); a failing method is recorded as `NaN` and reported, never silently
plotted. A fast wrong answer must not appear in these curves.

```julia
function bench_alg(A, b, alg)
    prob = LinearProblem(A, b)
    mk() = alg === nothing ? init(prob) : init(prob, alg)

    # Correctness gate before any timing.
    cache = mk()
    sol = solve!(cache)
    res = norm(A * sol.u - b) / norm(b)
    if !(res < 1e-8)
        @warn "correctness gate failed — omitting from plot" alg res
        return (first = NaN, resolve = NaN)
    end

    t_first = @belapsed solve!(c) setup=(c = $mk()) evals=1
    # `cache` is factorized above; repeated solve! reuses the factorization.
    t_resolve = @belapsed solve!($cache)

    return (first = t_first, resolve = t_resolve)
end

# kmax=12 gives ≈ 40_000 unknowns max — the historical bound this folder's sweeps
# have used (SparsePDE.jmd), chosen so 3-D KLU stays tractable.
function sweep(dim; kmax = 12)
    ns = [10 * 2^k for k in 0:kmax]
    tfirst = fill(NaN, length(ns), length(algs))
    tresolve = fill(NaN, length(ns), length(algs))
    sizes = zeros(Int, length(ns))
    for (i, N) in enumerate(ns)
        rng = MersenneTwister(123)
        A = fdmatrix(N; dim)
        n = size(A, 1)
        sizes[i] = n
        b = rand(rng, n)
        @info "dim=$dim: $n × $n, nnz=$(nnz(A))"
        for (j, (name, alg)) in enumerate(algs)
            try
                r = bench_alg(A, b, alg)
                tfirst[i, j] = r.first
                tresolve[i, j] = r.resolve
            catch e
                @warn "$(name) failed at n=$(n)" exception=(e,)
            end
        end
    end
    return (; sizes, tfirst, tresolve)
end

function plot_sweep(sizes, times, dim, phase)
    p = plot(;
        ylabel = "Time / s", xlabel = "N",
        yscale = :log10, xscale = :log10,
        title = "$(phase), $(dim)D FD matrix",
        legend = :outertopright)
    for j in 1:length(algs)
        mask = .!isnan.(times[:, j])
        any(mask) && plot!(p, sizes[mask], times[mask, j];
            linecolor = cols[j], marker = :circle, markersize = 2,
            label = algnames[j])
    end
    p
end
```

```
plot_sweep (generic function with 1 method)
```





## 1D

```julia
r1 = sweep(1)
plot_sweep(r1.sizes, r1.tfirst, 1, "Factor + first solve")
```

![](figures/SparseDirect_3_1.png)

```julia
plot_sweep(r1.sizes, r1.tresolve, 1, "Cached re-solve")
```

![](figures/SparseDirect_4_1.png)



## 2D

```julia
r2 = sweep(2)
plot_sweep(r2.sizes, r2.tfirst, 2, "Factor + first solve")
```

![](figures/SparseDirect_5_1.png)

```julia
plot_sweep(r2.sizes, r2.tresolve, 2, "Cached re-solve")
```

![](figures/SparseDirect_6_1.png)



## 3D

```julia
r3 = sweep(3)
plot_sweep(r3.sizes, r3.tfirst, 3, "Factor + first solve")
```

![](figures/SparseDirect_7_1.png)

```julia
plot_sweep(r3.sizes, r3.tresolve, 3, "Cached re-solve")
```

![](figures/SparseDirect_8_1.png)



## Reading the result

```julia
using Printf
# Winner-per-regime table: for each dimension, which algorithm is fastest at the
# largest size, for each phase. A concrete recommendation, not just curves.
println("dim | phase           | fastest at N=max | time (s)")
println("----+-----------------+------------------+---------")
for (dim, r) in ((1, r1), (2, r2), (3, r3))
    for (phase, times) in (("first solve", r.tfirst), ("cached re-solve", r.tresolve))
        row = times[end, :]
        valid = findall(!isnan, row)
        isempty(valid) && continue
        j = valid[argmin(row[valid])]
        @printf("%3d | %-15s | %-16s | %.3g\n", dim, phase, algnames[j], row[j])
    end
end
```

```
dim | phase           | fastest at N=max | time (s)
----+-----------------+------------------+---------
  1 | first solve     | PureKLU          | 0.00245
  1 | cached re-solve | PureKLU          | 0.000327
  2 | first solve     | Sparspak         | 0.0289
  2 | cached re-solve | UMFPACK          | 0.00118
  3 | first solve     | Pardiso          | 0.155
  3 | cached re-solve | Pardiso          | 0.00857
```





Two things to look for, beyond the raw winner:

* **Does the Default line track the best hand-picked method?** LinearSolve routes
  structured-sparse LU problems automatically; if the black line hugs the winner, the
  automatic choice is doing its job and most users never need to pick by hand.
* **First solve vs re-solve can have different winners.** A method with expensive
  analysis but fast backsolves wins workloads that re-solve many times (ODE Jacobians,
  Newton iterations); a method with cheap factorization wins one-shot solves. This is
  why the two phases are plotted separately.

What this document does *not* show: fill-in (factor nnz), peak memory, and
non-grid sparsity structures (see the SuiteSparse benchmark in this folder for
structure variety). **ParU is omitted from this sweep entirely**: repeated ParU
factorizations within one process ratchet Julia's GC allocation accounting
upward irreversibly (its METIS ordering routes every allocation through the
counted-malloc path, and `GC.gc(true)` does not reset the pressure). Once
tripped, *every* allocation-heavy code path in the process slows to a crawl —
one sweep run wedged inside a different solver's symbolic analysis purely as
collateral damage. Standalone ParU solves are unaffected, and a capped variant
(N ≤ 10,240) still poisoned the process for later sizes, so exclusion is the
only honest option until the upstream issue is resolved. Found by this
benchmark's own runs and reported upstream rather than silently plotted.

Matrices here are diagonally dominant FD discretizations —
well-conditioned, no pivoting stress; conclusions transfer to problems of similar
structure, not to arbitrary sparse matrices.

## Declarative Work-Precision & Cache Reuse

The section below uses `SciMLBenchmarkTools.autobenchmark` with `SparseLinearSolve`
to discover loaded sparse direct solvers via `SciMLBase.alg_spec` on a
representative 2D finite-difference matrix (`N = 10_000`), reporting both
fresh-factorization (`:factorize`) and cached re-solve (`:resolve`) lanes with
Pareto ranking. `:paru` is excluded for the GC-accounting reason documented above.

```julia
using SciMLBenchmarkTools

rng_wp = MersenneTwister(123)
A_sparse = fdmatrix(10_000; dim = 2)
b_sparse = rand(rng_wp, size(A_sparse, 1))
prob_sparse = LinearProblem(A_sparse, b_sparse)

sparse_profile = SparseLinearSolve(
    coverage = :comprehensive,
    outputs = (:factorize, :resolve),
    include_cache_reuse = true,
    exclude = [:paru],
    numruns = 10,
    timeout = 60.0,
)
sparse_report = autobenchmark(
    prob_sparse, sparse_profile;
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "SparseFD2D",
)
for view in plot_views(sparse_report; lanes = (:factorize, :resolve))
    display(plot(view))
end
```

![](figures/SparseDirect_10_1.png)
![](figures/SparseDirect_10_2.png)
![](figures/SparseDirect_10_3.png)
![](figures/SparseDirect_10_4.png)
![](figures/SparseDirect_10_5.png)
![](figures/SparseDirect_10_6.png)
![](figures/SparseDirect_10_7.png)
![](figures/SparseDirect_10_8.png)
![](figures/SparseDirect_10_9.png)
![](figures/SparseDirect_10_10.png)
![](figures/SparseDirect_10_11.png)
![](figures/SparseDirect_10_12.png)

```julia
Base.Text(report_summary_markdown(sparse_report))
```

# Benchmark Report: SparseFD2D

## Lane: `:factorize` (`:relres`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| Default | 4/4 | 4.62e-14 | 0.00758 | polyalgorithm, linearsolve, reference, sparse, factorize, linear_solver |
| KLUFactorization | 4/4 | 7.28e-14 | 0.0091 | sparse_lu, linearsolve, reference, direct, sparse, factorize, linear_solver |
| QRFactorization | 4/4 | 1.45e-13 | 0.022 | qr, linearsolve, direct, sparse, factorize, linear_solver |
| UMFPACKFactorization | 4/4 | 4.82e-14 | 0.00874 | sparse_lu, linearsolve, reference, direct, sparse, factorize, linear_solver |
| PureKLUFactorization | 4/4 | 6.44e-14 | 0.00906 | sparse_lu, linearsolve, pure_julia, direct, sparse, factorize, linear_solver |
| PureUMFPACKFactorization | 4/4 | 7.01e-14 | 0.0153 | sparse_lu, linearsolve, pure_julia, direct, sparse, factorize, linear_solver |
| SupernodalLUFactorization | 4/4 | 4.62e-14 | 0.00756 | sparse_lu, linearsolve, pure_julia, direct, sparse, factorize, linear_solver |
| MKLPardisoFactorize | 0/4 | — | — | sparse_lu, pardiso, external, direct, sparse, factorize, linear_solver |
| SparspakFactorization | 0/4 | — | — | sparse_lu, sparspak, external, direct, sparse, factorize, linear_solver |
| SparseColumnPivotedQRFactorization | 4/4 | 1.04e-13 | 0.557 | sparse_qr, linearsolve, direct, sparse, factorize, linear_solver |
| SupernodalLUFactorization (threaded) | 4/4 | 4.62e-14 | 0.00813 | sparse_lu, linearsolve, pure_julia, threaded, direct, sparse, factorize, linear_solver |

## Lane: `:resolve` (`:relres`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| Default | 4/4 | 3.5e-14 | 0.00026 | polyalgorithm, linearsolve, reference, sparse, resolve, cache_reuse, linear_solver |
| KLUFactorization | 4/4 | 5.52e-14 | 0.000193 | sparse_lu, linearsolve, reference, direct, sparse, resolve, cache_reuse, linear_solver |
| QRFactorization | 4/4 | 1.09e-13 | 0.00131 | qr, linearsolve, direct, sparse, resolve, cache_reuse, linear_solver |
| UMFPACKFactorization | 4/4 | 3.68e-14 | 0.00019 | sparse_lu, linearsolve, reference, direct, sparse, resolve, cache_reuse, linear_solver |
| PureKLUFactorization | 4/4 | 4.87e-14 | 0.000218 | sparse_lu, linearsolve, pure_julia, direct, sparse, resolve, cache_reuse, linear_solver |
| PureUMFPACKFactorization | 4/4 | 5.33e-14 | 0.000234 | sparse_lu, linearsolve, pure_julia, direct, sparse, resolve, cache_reuse, linear_solver |
| SupernodalLUFactorization | 4/4 | 3.5e-14 | 0.00026 | sparse_lu, linearsolve, pure_julia, direct, sparse, resolve, cache_reuse, linear_solver |
| MKLPardisoFactorize | 0/4 | — | — | sparse_lu, pardiso, external, direct, sparse, resolve, cache_reuse, linear_solver |
| SparspakFactorization | 0/4 | — | — | sparse_lu, sparspak, external, direct, sparse, resolve, cache_reuse, linear_solver |
| SparseColumnPivotedQRFactorization | 4/4 | 7.85e-14 | 0.00383 | sparse_qr, linearsolve, direct, sparse, resolve, cache_reuse, linear_solver |
| SupernodalLUFactorization (threaded) | 4/4 | 3.5e-14 | 0.000303 | sparse_lu, linearsolve, pure_julia, threaded, direct, sparse, resolve, cache_reuse, linear_solver |

## Failures and Timeouts

| Lane | Algorithm | abstol | reltol | Status | Detail |
|:--|:--|--:|--:|:--|:--|
| factorize | MKLPardisoFactorize | 0.0001 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| factorize | MKLPardisoFactorize | 1e-06 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| factorize | MKLPardisoFactorize | 1e-08 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| factorize | MKLPardisoFactorize | 1e-10 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| factorize | SparspakFactorization | 0.0001 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| factorize | SparspakFactorization | 1e-06 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| factorize | SparspakFactorization | 1e-08 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| factorize | SparspakFactorization | 1e-10 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| resolve | MKLPardisoFactorize | 0.0001 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| resolve | MKLPardisoFactorize | 1e-06 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| resolve | MKLPardisoFactorize | 1e-08 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| resolve | MKLPardisoFactorize | 1e-10 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| resolve | SparspakFactorization | 0.0001 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| resolve | SparspakFactorization | 1e-06 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| resolve | SparspakFactorization | 1e-08 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |
| resolve | SparspakFactorization | 1e-10 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, relres=NaN) |

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| KrylovJL_GMRES | krylov | iterative solver disabled (set include_iterative = true) |
| LUFactorization | linearsolve | dense-only solver skipped on SparseLinearSolve profile |
| CudaOffloadLUFactorization | cuda | dense-only solver skipped on SparseLinearSolve profile |
| KrylovJL_BICGSTAB | krylov | iterative solver disabled (set include_iterative = true) |
| KrylovJL_CG | krylov | iterative solver disabled (set include_iterative = true) |
| AppleAccelerateLUFactorization | linearsolve | dense-only solver skipped on SparseLinearSolve profile |
| CholeskyFactorization | linearsolve | dense-only solver skipped on SparseLinearSolve profile |
| CHOLMODFactorization | linearsolve | SPD-only solver skipped: matrix definiteness not auto-checked above 256×256 (set spd = true to include) |
| LHLFactorization | linearsolve | dense-only solver skipped on SparseLinearSolve profile |
| MKLLUFactorization | linearsolve | dense-only solver skipped on SparseLinearSolve profile |
| OpenBLASLUFactorization | linearsolve | dense-only solver skipped on SparseLinearSolve profile |
| RFLUFactorization | linearsolve | dense-only solver skipped on SparseLinearSolve profile |
| MetalLUFactorization | metal | dense-only solver skipped on SparseLinearSolve profile |
| CUDAOffload32MixedLUFactorization | cuda | dense-only solver skipped on SparseLinearSolve profile |
| CudaOffloadQRFactorization | cuda | dense-only solver skipped on SparseLinearSolve profile |
| CUSOLVERRFFactorization | cuda | GPU offload solver disabled (set include_gpu = true) |
| HYPREAlgorithm | hypre | iterative solver disabled (set include_iterative = true) |
| KrylovJL_CRAIGMR | krylov | iterative solver disabled (set include_iterative = true) |
| KrylovJL_FGMRES | krylov | iterative solver disabled (set include_iterative = true) |
| KrylovJL_LSMR | krylov | iterative solver disabled (set include_iterative = true) |
| KrylovJL_MINARES | krylov | iterative solver disabled (set include_iterative = true) |
| KrylovJL_MINRES | krylov | iterative solver disabled (set include_iterative = true) |
| BLISLUFactorization | linearsolve | dense-only solver skipped on SparseLinearSolve profile |
| BunchKaufmanFactorization | linearsolve | dense-only solver skipped on SparseLinearSolve profile |
| ButterflyFactorization | linearsolve | dense-only solver skipped on SparseLinearSolve profile |
| FastLUFactorization | linearsolve | dense-only solver skipped on SparseLinearSolve profile |
| GenericLUFactorization | linearsolve | dense-only solver skipped on SparseLinearSolve profile |
| LDLtFactorization | linearsolve | dense-only solver skipped on SparseLinearSolve profile |
| NormalCholeskyFactorization | linearsolve | dense-only solver skipped on SparseLinearSolve profile |
| SimpleGMRES | linearsolve | iterative solver disabled (set include_iterative = true) |
| SimpleLUFactorization | linearsolve | dense-only solver skipped on SparseLinearSolve profile |
| SVDFactorization | linearsolve | dense-only solver skipped on SparseLinearSolve profile |
| MUMPSFactorization | mumps | distributed solver disabled (set include_distributed = true) |
| ParUFactorization | paru | excluded by profile/caller |
| PETScAlgorithm | petsc | iterative solver disabled (set include_iterative = true) |
| SuperLUDISTFactorization | superlu_dist | distributed solver disabled (set include_distributed = true) |






## Appendix


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/LinearSolve","SparseDirect.jmd")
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

