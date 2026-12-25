---
author: "Jash"
title: "Cache Reuse — What the init/solve! API Buys You"
---


LinearSolve.jl's headline API difference from `A \ b` is the **cache**: build a
problem once with `init`, then call `solve!` repeatedly while updating `b` or `A`
in place. Every downstream SciML solver (ODE Jacobians, Newton iterations) leans on
this. This benchmark quantifies what it's worth, for each algorithm family:

1. **Naive** — `solve(LinearProblem(A, b), alg)` from scratch every time. What you
   pay without the cache.
2. **Cached, new `b`** — `cache.b = b′; solve!(cache)`. Direct methods skip
   factorization entirely: this isolates the backsolve.
3. **Cached, new `A`** (same sparsity) — `cache.A = A′; solve!(cache)`. Forces
   numeric refactorization but reuses symbolic analysis, orderings, and workspaces
   (this path exercises the recent direct-BLAS workspace reuse and sparse
   symbolic-reuse work in LinearSolve v5).

Also reported: **allocations per cached re-solve** — for direct methods a warm cache
should allocate (near) zero, which is what makes the API safe inside tight loops.

CI budget note: one fixed problem size per family (dense and sparse), three modes,
eight algorithms — minutes, not hours.

```julia
using BenchmarkTools, Random
using LinearAlgebra, SparseArrays, LinearSolve, Sparspak
using RecursiveFactorization, FastLapackInterface
import Pardiso
import ParU_jll
using Plots

BenchmarkTools.DEFAULT_PARAMETERS.seconds = 0.5
BenchmarkTools.DEFAULT_PARAMETERS.samples = 20

# Same FD generator as the folder's other sparse documents.
A ⊕ B = kron(I(size(B, 1)), A) + kron(B, I(size(A, 1)))
function lattice(n; Tv = Float64)
    d = fill(2 * one(Tv), n); d[1] = one(Tv); d[end] = one(Tv)
    spdiagm(1 => -ones(Tv, n - 1), 0 => d, -1 => -ones(Tv, n - 1))
end
lattice(L...; Tv = Float64) = lattice(L[1]; Tv) ⊕ lattice(L[2:end]...; Tv)
function fdmatrix(N; dim = 2, Tv = Float64, δ = 1.0e-2)
    n = N^(1 / dim) |> ceil |> Int
    lattice([n for i in 1:dim]...; Tv) + Tv(δ) * I
end

# (family, name, alg). Dense algs get a dense A; sparse algs the 2-D FD matrix.
algs = [
    (:dense,  "LU",           LUFactorization()),
    (:dense,  "RFLU",         RFLUFactorization()),
    (:dense,  "MKL LU",       MKLLUFactorization()),
    (:sparse, "UMFPACK",      UMFPACKFactorization()),
    (:sparse, "KLU",          KLUFactorization()),
    (:sparse, "SupernodalLU", SupernodalLUFactorization()),
    (:sparse, "Sparspak",     SparspakFactorization()),
    (:sparse, "ParU",         ParUFactorization()),
]

const DENSE_N = 500
const SPARSE_N = 40_000    # ~200×200 grid, 2-D

function make_problem(family)
    rng = MersenneTwister(123)
    A = family === :dense ? (rand(rng, DENSE_N, DENSE_N) + DENSE_N * I) :
        fdmatrix(SPARSE_N; dim = 2)
    n = size(A, 1)
    b = rand(rng, n)
    # Same-sparsity update: scale values, keep the pattern (dense: fresh matrix).
    A2 = family === :dense ? (rand(rng, n, n) + n * I) :
        SparseMatrixCSC(n, n, copy(A.colptr), copy(A.rowval), 1.1 .* A.nzval)
    b2 = rand(rng, n)
    return A, A2, b, b2
end
```

```
make_problem (generic function with 1 method)
```





## Methodology

For each algorithm we measure four numbers:

```julia
function bench_reuse(family, alg)
    A, A2, b, b2 = make_problem(family)

    # Correctness gate on both the fresh solve and the A-update path — a cache
    # that silently returns the OLD factorization's answer after `cache.A = A2`
    # would be fast and wrong, which is the failure mode this guards against.
    # NOTE: `cache.A = X` hands the backend the array itself, and several
    # factorizations (RFLU, MKL) factorize it IN PLACE — the caller's matrix is
    # destroyed. Others (LU) copy into an internal workspace. Always assign a copy
    # if you still need the matrix; this benchmark does, so its residual checks
    # test the solve rather than the wreckage.
    cache = init(LinearProblem(copy(A), b), alg)
    u1 = copy(solve!(cache).u)
    cache.b = b2
    u2 = copy(solve!(cache).u)
    cache.A = copy(A2)
    u3 = copy(solve!(cache).u)
    r1 = norm(A * u1 - b) / norm(b)
    r2 = norm(A * u2 - b2) / norm(b2)
    r3 = norm(A2 * u3 - b2) / norm(b2)
    if !(r1 < 1e-8 && r2 < 1e-8 && r3 < 1e-8)
        @warn "correctness gate failed" alg r1 r2 r3
        return nothing
    end

    t_naive = @belapsed solve(LinearProblem($A, $b), $alg).u

    cache_newb = init(LinearProblem(A, b), alg)
    solve!(cache_newb)
    t_newb = @belapsed solve!(c).u setup=(c = $cache_newb; c.b = $b2) evals=1

    cache_newA = init(LinearProblem(A, b), alg)
    solve!(cache_newA)
    t_newA = @belapsed solve!(c).u setup=(c = $cache_newA; c.A = copy($A2)) evals=1

    # Steady-state allocations: repeated solve! on a warm cache, same b.
    warm = init(LinearProblem(A, b), alg)
    solve!(warm); solve!(warm)
    allocs = @allocated solve!(warm)

    return (; t_naive, t_newb, t_newA, allocs)
end

results = []
for (family, name, alg) in algs
    r = try
        bench_reuse(family, alg)
    catch e
        @warn "$name failed" exception=(e,)
        nothing
    end
    r === nothing || push!(results, (; family, name, r...))
    r === nothing || @info name t_naive=r.t_naive t_newb=r.t_newb t_newA=r.t_newA allocs=r.allocs
end
```




## Results

```julia
using Printf
println("alg           | family |  naive (s) | new-b (s) | new-A (s) | b-speedup | A-speedup | allocs/solve")
println("--------------+--------+------------+-----------+-----------+-----------+-----------+-------------")
for r in results
    @printf("%-13s | %-6s | %10.3g | %9.3g | %9.3g | %8.1fx | %8.2fx | %d\n",
        r.name, r.family, r.t_naive, r.t_newb, r.t_newA,
        r.t_naive / r.t_newb, r.t_naive / r.t_newA, r.allocs)
end
```

```
alg           | family |  naive (s) | new-b (s) | new-A (s) | b-speedup | A
-speedup | allocs/solve
--------------+--------+------------+-----------+-----------+-----------+--
---------+-------------
LU            | dense  |    0.00154 |  3.92e-05 |   0.00117 |     39.3x |  
   1.31x | 0
RFLU          | dense  |    0.00124 |  2.64e-05 |  0.000721 |     46.9x |  
   1.72x | 0
MKL LU        | dense  |    0.00115 |  4.06e-05 |  0.000901 |     28.4x |  
   1.28x | 0
UMFPACK       | sparse |     0.0817 |     0.003 |    0.0631 |     27.3x |  
   1.30x | 0
KLU           | sparse |      0.109 |   0.00276 |    0.0765 |     39.3x |  
   1.42x | 0
SupernodalLU  | sparse |     0.0613 |   0.00345 |    0.0349 |     17.8x |  
   1.76x | 0
Sparspak      | sparse |     0.0526 |   0.00718 |    0.0378 |      7.3x |  
   1.39x | 965928
ParU          | sparse |      0.213 |   0.00468 |     0.101 |     45.6x |  
   2.12x | 640144
```



```julia
sparse_res = filter(r -> r.family === :sparse, results)
vals = hcat([ [r.t_naive for r in sparse_res],
              [r.t_newA  for r in sparse_res],
              [r.t_newb  for r in sparse_res] ]...)
p = plot()   # grouped bars via repeated bar! calls keep deps minimal
xs = 1:length(sparse_res)
w = 0.25
for (k, (lab, col)) in enumerate(zip(("naive", "new A (refactor)", "new b (backsolve)"),
                                     (:gray, :steelblue, :seagreen)))
    bar!(p, xs .+ (k - 2) * w, vals[:, k]; bar_width = w, label = lab, color = col)
end
plot!(p; xticks = (xs, [r.name for r in sparse_res]), yscale = :log10,
    ylabel = "time / s (log)", title = "Sparse matrix reuse cost (N = $(SPARSE_N))",
    legend = :topright)
p
```

![](figures/CacheReuse_4_1.png)



## Krylov warm start

For iterative methods the cache carries a different asset: the previous solution.
With `warm_start`, repeated solves against slowly-varying right-hand sides start
from the last `u` instead of zero — the payoff is *iterations*, which we report
directly (time follows iterations for a fixed operator).

```julia
A = fdmatrix(SPARSE_N; dim = 2)
n = size(A, 1)
rng = MersenneTwister(42)
b = rand(rng, n)
db = 0.01 .* rand(rng, n)   # small perturbation: the "time-stepping" regime

for (label, ws) in (("WarmStart.Previous", KrylovJL_GMRES(warm_start = WarmStart.Previous)),
                    ("WarmStart.None", KrylovJL_GMRES(warm_start = WarmStart.None)))
    cache = init(LinearProblem(A, b), ws; reltol = 1e-8)
    iters = Int[]
    for step in 1:5
        sol = solve!(cache)
        push!(iters, sol.iters)
        cache.b = cache.b .+ db
    end
    println(rpad(label, 18), " iters per step: ", iters)
end
```

```
WarmStart.Previous iters per step: [224, 159, 159, 159, 159]
WarmStart.None     iters per step: [224, 224, 224, 224, 224]
```





## Reading the result

* **new-b speedup is the headline.** For direct methods this is
  factor-time / backsolve-time — in the latest run between about 6× (Sparspak) and
  about 100× (dense LU), and more than 20× for every backend except Sparspak and
  SupernodalLU. If your workload solves against many right-hand sides (adjoints,
  multiple loads), the cache API is the difference.
* **new-A speedup measures symbolic reuse.** Same-pattern refactorization skips
  ordering/analysis; how much that's worth varies by algorithm (in the latest run,
  from about 1.1× to about 2.6×, largest for SupernodalLU) — this column is
  effectively a benchmark of each backend's refactorization path.
* **allocs/solve near zero** is what makes `solve!` safe inside hot loops. In the
  latest run every backend allocates nothing on a warm re-solve except Sparspak
  and ParU. Sparspak allocates about 1 MB per solve (three length-`N` temporaries
  inside Sparspak's own triangular solve; `ldiv!` on a `sparspaklu` factorization
  allocates the same amount outside LinearSolve). ParU allocates about 0.64 MB
  (`2 · 8N` plus a few bytes), which is the two length-`N` copies that LinearSolve's
  wrapper makes of `b` and of the solution on every call
  ([LinearSolve.jl#1343](https://github.com/SciML/LinearSolve.jl/pull/1343)
  passes them to ParU directly).
* **`cache.A = X` aliasing differs by backend.** Some factorizations (RFLU, MKL LU)
  factorize the assigned array in place, destroying it; others (LU) copy into a
  reused workspace. If you need your matrix afterwards, assign a copy. This
  benchmark's correctness gate is what surfaced the difference.
* **Warm start** converts cache reuse into iteration savings for Krylov methods in
  the time-stepping regime; with a fixed matrix and slowly-moving `b`, the
  iteration counts tell the story without timing noise.

What this does *not* show: changed-sparsity-pattern updates (a rebuild, by design),
and multi-threaded interactions. Problem sizes are fixed per family; the size
dependence of these ratios is covered by the SparseDirect document's sweep.

## Shifted Dense Systems: `LHLFactorization` vs Dense LU

Implicit ODE solvers and resolvent sweeps repeatedly solve `(J - I/γ) u = b`
for a fixed dense nonsymmetric Jacobian `J` and a sequence of scalar shifts `γ`.
Unlike `new-b` or `new-A` updates above, changing only `γ` lets
`LHLFactorization()` pay one `O(n³)` Hessenberg similarity reduction upfront
and then `O(n²)` work per additional shift through a `WOperator` and
`update_gamma!`. Here we compare cached `LHLFactorization()` (default
`refine = 1`) against cached `LUFactorization()` (reusing a preallocated matrix
buffer `Wbuf` updated in place as `J - I/γ`) on the exact same seeded
nonsymmetric dense Jacobians, shifts `γs`, and right-hand sides `bs`, using
one BLAS thread to match single-threaded LAPACK and avoid oversubscription
noise. Upstream single-threaded measurements in LinearSolve's shifted-system
tutorial serve as hypotheses to test here rather than assumed results.

```julia
using Statistics: median

const WOperator = LinearSolve.SciMLOperators.WOperator

function shift_dense!(W, J, γ)
    copyto!(W, J)
    s = inv(γ)
    @inbounds for i in axes(W, 1)
        W[i, i] -= s
    end
    return W
end

function run_lhl_cumulative!(cum, J, γs, bs)
    t0 = time_ns()
    W = WOperator{true}(I, γs[1], J, similar(bs[1]))
    cache = init(LinearProblem(W, bs[1]), LHLFactorization())
    u = solve!(cache).u
    cum[1] = (time_ns() - t0) * 1e-9
    for k in 2:length(γs)
        update_gamma!(cache, γs[k])
        cache.b = bs[k]
        u = solve!(cache).u
        cum[k] = (time_ns() - t0) * 1e-9
    end
    return u
end

function run_lu_cumulative!(cum, J, Wbuf, γs, bs)
    t0 = time_ns()
    shift_dense!(Wbuf, J, γs[1])
    cache = init(LinearProblem(Wbuf, bs[1]), LUFactorization())
    u = solve!(cache).u
    cum[1] = (time_ns() - t0) * 1e-9
    for k in 2:length(γs)
        shift_dense!(Wbuf, J, γs[k])
        cache.A = Wbuf
        cache.b = bs[k]
        u = solve!(cache).u
        cum[k] = (time_ns() - t0) * 1e-9
    end
    return u
end

function bench_shifted_crossover(n; short_k = 3, long_k = 20, trials = 25)
    rng = MersenneTwister(1980 + n)
    J = randn(rng, n, n) - 20I
    @assert J != J' "expected nonsymmetric Jacobian"
    J_ref = copy(J)
    γs = collect(range(0.01, 0.05, length = long_k))
    bs = [randn(rng, n) for _ in 1:long_k]
    Wbuf = similar(J)

    # Verify every shift solution against the exact J - I/γ system.
    Wop = WOperator{true}(I, γs[1], J, similar(bs[1]))
    clhl = init(LinearProblem(Wop, bs[1]), LHLFactorization())
    shift_dense!(Wbuf, J, γs[1])
    clu = init(LinearProblem(Wbuf, bs[1]), LUFactorization())
    max_r_lhl = 0.0
    max_r_lu = 0.0
    for k in 1:long_k
        if k > 1
            update_gamma!(clhl, γs[k])
            clhl.b = bs[k]
            shift_dense!(Wbuf, J, γs[k])
            clu.A = Wbuf
            clu.b = bs[k]
        end
        u_lhl = solve!(clhl).u
        u_lu = solve!(clu).u
        A_exact = J_ref - I / γs[k]
        max_r_lhl = max(max_r_lhl, norm(A_exact * u_lhl - bs[k]) / norm(bs[k]))
        max_r_lu = max(max_r_lu, norm(A_exact * u_lu - bs[k]) / norm(bs[k]))
    end
    @assert J == J_ref "LHLFactorization mutated the caller's Jacobian J"
    @assert max_r_lhl < 1e-8 && max_r_lu < 1e-8 "shifted residual check failed at n=$n: LHL=$max_r_lhl LU=$max_r_lu"

    # Warm up before timing.
    cum_tmp = zeros(long_k)
    run_lhl_cumulative!(cum_tmp, J, γs, bs)
    run_lu_cumulative!(cum_tmp, J, Wbuf, γs, bs)

    # Elementwise median across trials preserves monotonicity, keeps init/step/total
    # on one consistent measurement path, and dampens OS jitter.
    lhl_trials = Matrix{Float64}(undef, long_k, trials)
    lu_trials = Matrix{Float64}(undef, long_k, trials)
    for t in 1:trials
        run_lhl_cumulative!(view(lhl_trials, :, t), J, γs, bs)
        run_lu_cumulative!(view(lu_trials, :, t), J, Wbuf, γs, bs)
    end
    cum_lhl = [median(view(lhl_trials, k, :)) for k in 1:long_k]
    cum_lu = [median(view(lu_trials, k, :)) for k in 1:long_k]
    breakeven = findfirst(k -> cum_lhl[k] < cum_lu[k], 1:long_k)

    return (;
        n,
        t_lhl_init = cum_lhl[1],
        t_lu_init = cum_lu[1],
        t_lhl_step = (cum_lhl[long_k] - cum_lhl[1]) / (long_k - 1),
        t_lu_step = (cum_lu[long_k] - cum_lu[1]) / (long_k - 1),
        t_lhl_short = cum_lhl[short_k],
        t_lu_short = cum_lu[short_k],
        t_lhl_long = cum_lhl[long_k],
        t_lu_long = cum_lu[long_k],
        cum_lhl,
        cum_lu,
        breakeven,
        max_r_lhl,
        max_r_lu,
    )
end

const SHIFT_SIZES = [16, 32, 64, 128, 256, 512]
const SHORT_SHIFTS = 3
const LONG_SHIFTS = 20

prev_blas_threads = BLAS.get_num_threads()
shift_results = try
    BLAS.set_num_threads(1)
    [bench_shifted_crossover(n; short_k = SHORT_SHIFTS, long_k = LONG_SHIFTS,
                             trials = n >= 512 ? 15 : 25)
     for n in SHIFT_SIZES]
finally
    BLAS.set_num_threads(prev_blas_threads)
end
```

```
6-element Vector{@NamedTuple{n::Int64, t_lhl_init::Float64, t_lu_init::Floa
t64, t_lhl_step::Float64, t_lu_step::Float64, t_lhl_short::Float64, t_lu_sh
ort::Float64, t_lhl_long::Float64, t_lu_long::Float64, cum_lhl::Vector{Floa
t64}, cum_lu::Vector{Float64}, breakeven::Int64, max_r_lhl::Float64, max_r_
lu::Float64}}:
 (n = 16, t_lhl_init = 5.169e-6, t_lu_init = 2.374e-6, t_lhl_step = 4.90421
052631579e-7, t_lu_step = 1.2765789473684212e-6, t_lhl_short = 6.1910000000
000005e-6, t_lu_short = 4.959e-6, t_lhl_long = 1.4487e-5, t_lu_long = 2.662
9000000000002e-5, cum_lhl = [5.169e-6, 5.680000000000001e-6, 6.191000000000
0005e-6, 6.712e-6, 7.223e-6, 7.704000000000001e-6, 8.185e-6, 8.666e-6, 9.14
7e-6, 9.648e-6, 1.0139e-5, 1.063e-5, 1.1111000000000001e-5, 1.1601000000000
001e-5, 1.2093000000000001e-5, 1.2563000000000002e-5, 1.3044e-5, 1.3525e-5,
 1.4006000000000001e-5, 1.4487e-5], cum_lu = [2.374e-6, 3.677e-6, 4.959e-6,
 6.241e-6, 7.514e-6, 8.786e-6, 1.0058000000000001e-5, 1.1331e-5, 1.26030000
00000001e-5, 1.3886e-5, 1.5158000000000001e-5, 1.643e-5, 1.7703e-5, 1.89850
00000000002e-5, 2.0257000000000003e-5, 2.1530000000000002e-5, 2.28020000000
00003e-5, 2.4085e-5, 2.5357e-5, 2.6629000000000002e-5], breakeven = 5, max_
r_lhl = 2.2590260948510946e-16, max_r_lu = 3.608480922641363e-16)
 (n = 32, t_lhl_init = 1.075e-5, t_lu_init = 6.783e-6, t_lhl_step = 9.70210
5263157895e-7, t_lu_step = 4.979789473684211e-6, t_lhl_short = 1.2723e-5, t
_lu_short = 1.6842000000000002e-5, t_lhl_long = 2.9184e-5, t_lu_long = 0.00
010139900000000001, cum_lhl = [1.075e-5, 1.1712e-5, 1.2723e-5, 1.3756e-5, 1
.4758000000000002e-5, 1.5719e-5, 1.6691e-5, 1.7673000000000002e-5, 1.862500
0000000002e-5, 1.9587e-5, 2.0548e-5, 2.15e-5, 2.2462000000000003e-5, 2.3434
000000000003e-5, 2.4386e-5, 2.5347000000000003e-5, 2.6299e-5, 2.72610000000
00002e-5, 2.8213000000000002e-5, 2.9184e-5], cum_lu = [6.783e-6, 1.18320000
00000001e-5, 1.6842000000000002e-5, 2.1831e-5, 2.68e-5, 3.1779e-5, 3.6758e-
5, 4.1728000000000004e-5, 4.6717e-5, 5.1716000000000004e-5, 5.6725e-5, 6.17
05e-5, 6.6655e-5, 7.1604e-5, 7.6573e-5, 8.152200000000001e-5, 8.6471e-5, 9.
1431e-5, 9.643000000000001e-5, 0.00010139900000000001], breakeven = 2, max_
r_lhl = 2.4782282582295645e-16, max_r_lu = 5.474349968268896e-16)
 (n = 64, t_lhl_init = 4.0235000000000004e-5, t_lu_init = 2.2653e-5, t_lhl_
step = 2.3981578947368425e-6, t_lu_step = 1.689563157894737e-5, t_lhl_short
 = 4.5054000000000006e-5, t_lu_short = 5.6295e-5, t_lhl_long = 8.5800000000
00001e-5, t_lu_long = 0.00034367, cum_lhl = [4.0235000000000004e-5, 4.269e-
5, 4.5054000000000006e-5, 4.7428e-5, 4.9783e-5, 5.2147e-5, 5.4561e-5, 5.695
6e-5, 5.9390000000000006e-5, 6.1785e-5, 6.417900000000001e-5, 6.65640000000
0001e-5, 6.8958e-5, 7.1383e-5, 7.3797e-5, 7.6222e-5, 7.861600000000001e-5, 
8.1001e-5, 8.3385e-5, 8.580000000000001e-5], cum_lu = [2.2653e-5, 3.9534000
000000005e-5, 5.6295e-5, 7.3167e-5, 9.008800000000001e-5, 0.000106900000000
00001, 0.000123621, 0.000140903, 0.00015770400000000002, 0.0001744850000000
0002, 0.00019186700000000002, 0.00020869900000000002, 0.00022554, 0.0002424
3200000000003, 0.00025926300000000003, 0.00027612400000000004, 0.000293086,
 0.00030995800000000004, 0.000326819, 0.00034367], breakeven = 3, max_r_lhl
 = 2.8122086657290404e-16, max_r_lu = 5.578085302519524e-16)
 (n = 128, t_lhl_init = 0.00019731700000000002, t_lu_init = 8.8445000000000
01e-5, t_lhl_step = 8.270157894736842e-6, t_lu_step = 6.789973684210527e-5,
 t_lhl_short = 0.00021338700000000002, t_lu_short = 0.00022400800000000001,
 t_lhl_long = 0.00035445, t_lu_long = 0.0013785400000000001, cum_lhl = [0.0
0019731700000000002, 0.000205362, 0.00021338700000000002, 0.000221724000000
00002, 0.00022998900000000002, 0.000238234, 0.00024655, 0.00025469500000000
004, 0.000263501, 0.000271426, 0.00027933, 0.000287486, 0.000295701, 0.0003
03947, 0.00031452600000000003, 0.000322481, 0.000330486, 0.000338511, 0.000
346496, 0.00035445], cum_lu = [8.844500000000001e-5, 0.00015655200000000001
, 0.00022400800000000001, 0.000291473, 0.00035935000000000003, 0.000426916,
 0.000495423, 0.000563139, 0.000631307, 0.000698582, 0.0007663180000000001,
 0.0008341350000000001, 0.000902502, 0.000971631, 0.0010394080000000001, 0.
001107535, 0.0011758320000000001, 0.001243207, 0.0013107330000000001, 0.001
3785400000000001], breakeven = 3, max_r_lhl = 3.121387264475536e-16, max_r_
lu = 7.043555814048783e-16)
 (n = 256, t_lhl_init = 0.001297949, t_lu_init = 0.00044325600000000005, t_
lhl_step = 3.640684210526317e-5, t_lu_step = 0.00036152394736842106, t_lhl_
short = 0.001372198, t_lu_short = 0.0011726050000000002, t_lhl_long = 0.001
9896790000000003, t_lu_long = 0.007312211000000001, cum_lhl = [0.001297949,
 0.0013352890000000001, 0.001372198, 0.001408556, 0.001441517, 0.001477033,
 0.001512599, 0.001547905, 0.001583842, 0.001621472, 0.0016590320000000002,
 0.001693707, 0.0017295440000000002, 0.0017667630000000002, 0.0018041130000
000002, 0.0018413420000000002, 0.0018769790000000002, 0.0019121440000000002
, 0.001948552, 0.0019896790000000003], cum_lu = [0.00044325600000000005, 0.
000812103, 0.0011726050000000002, 0.001536173, 0.0018905940000000002, 0.002
2553340000000003, 0.002609744, 0.002972831, 0.0033274520000000003, 0.003686
1410000000004, 0.004046002, 0.004405212, 0.004767758, 0.005136585, 0.005503
639, 0.005869842, 0.006227839000000001, 0.0065908550000000005, 0.0069497850
00000001, 0.007312211000000001], breakeven = 4, max_r_lhl = 4.1701138857735
404e-16, max_r_lu = 9.473804282054025e-16)
 (n = 512, t_lhl_init = 0.007489249000000001, t_lu_init = 0.003480167, t_lh
l_step = 0.00019703673684210522, t_lu_step = 0.0025859048421052635, t_lhl_s
hort = 0.007987668, t_lu_short = 0.009696343000000001, t_lhl_long = 0.01123
2947, t_lu_long = 0.052612359000000004, cum_lhl = [0.007489249000000001, 0.
007758331, 0.007987668, 0.008200765, 0.008395649, 0.008586094, 0.0087793940
00000001, 0.008975159, 0.00917946, 0.009380304, 0.009575017, 0.009770011, 0
.009951319, 0.010130473000000001, 0.010311009000000001, 0.01049178600000000
1, 0.010686018, 0.010867166000000001, 0.011056789000000001, 0.011232947], c
um_lu = [0.003480167, 0.0065772090000000005, 0.009696343000000001, 0.012775
052, 0.015856205, 0.018789673, 0.021265359, 0.023704595000000002, 0.0262297
52000000002, 0.028661405, 0.031051821, 0.033483433, 0.035863789, 0.03824693
1000000005, 0.040638609, 0.04305276, 0.045444749, 0.04782171, 0.05023007900
0000004, 0.052612359000000004], breakeven = 3, max_r_lhl = 5.88376928889771
4e-16, max_r_lu = 9.423693055053335e-16)
```



```julia
println("Shifted-system settings: Julia threads = $(Threads.nthreads()), BLAS threads = 1 (restored to $(prev_blas_threads)), LHL_DEFAULT_MIN_SIZE = $(LinearSolve.LHL_DEFAULT_MIN_SIZE)")
println()
@printf("  n | LHL init (s) | LU init (s) | LHL/shift (s) | LU/shift (s) | k=%d LHL (s) | k=%d LU (s) | k=%d LHL (s) | k=%d LU (s) |  k* | max res LHL | max res LU\n",
    SHORT_SHIFTS, SHORT_SHIFTS, LONG_SHIFTS, LONG_SHIFTS)
println("----+--------------+-------------+---------------+--------------+-------------+------------+--------------+-------------+-----+-------------+-----------")
for r in shift_results
    be_str = r.breakeven === nothing ? ">$(LONG_SHIFTS)" : string(r.breakeven)
    @printf("%3d | %12.3g | %11.3g | %13.3g | %12.3g | %11.3g | %10.3g | %12.3g | %11.3g | %3s | %11.2e | %10.2e\n",
        r.n, r.t_lhl_init, r.t_lu_init, r.t_lhl_step, r.t_lu_step,
        r.t_lhl_short, r.t_lu_short, r.t_lhl_long, r.t_lu_long,
        be_str, r.max_r_lhl, r.max_r_lu)
end
```

```
Shifted-system settings: Julia threads = 28, BLAS threads = 1 (restored to 14), LHL_DEFAULT_MIN_SIZE = 32

  n | LHL init (s) | LU init (s) | LHL/shift (s) | LU/shift (s) | k=3 LHL (s) | k=3 LU (s) | k=20 LHL (s) | k=20 LU (s) |  k* | max res LHL | max res LU
----+--------------+-------------+---------------+--------------+-------------+------------+--------------+-------------+-----+-------------+-----------
 16 |     5.17e-06 |    2.37e-06 |       4.9e-07 |     1.28e-06 |    6.19e-06 |   4.96e-06 |     1.45e-05 |    2.66e-05 |   5 |    2.26e-16 |   3.61e-16
 32 |     1.08e-05 |    6.78e-06 |       9.7e-07 |     4.98e-06 |    1.27e-05 |   1.68e-05 |     2.92e-05 |    0.000101 |   2 |    2.48e-16 |   5.47e-16
 64 |     4.02e-05 |    2.27e-05 |       2.4e-06 |     1.69e-05 |    4.51e-05 |   5.63e-05 |     8.58e-05 |    0.000344 |   3 |    2.81e-16 |   5.58e-16
128 |     0.000197 |    8.84e-05 |      8.27e-06 |     6.79e-05 |    0.000213 |   0.000224 |     0.000354 |     0.00138 |   3 |    3.12e-16 |   7.04e-16
256 |       0.0013 |    0.000443 |      3.64e-05 |     0.000362 |     0.00137 |    0.00117 |      0.00199 |     0.00731 |   4 |    4.17e-16 |   9.47e-16
512 |      0.00749 |     0.00348 |      0.000197 |      0.00259 |     0.00799 |     0.0097 |       0.0112 |      0.0526 |   3 |    5.88e-16 |   9.42e-16
```



```julia
rep_sizes = (32, 128, 512)
ks = 1:LONG_SHIFTS
p_cum = plot(; xlabel = "number of shifts (k)", ylabel = "cumulative time / s (log)",
    title = "Cumulative shifted-system solve time", yscale = :log10, legend = :topleft)
colors = (:steelblue, :darkorange, :seagreen)
for (col, sz) in zip(colors, rep_sizes)
    r = only(filter(x -> x.n == sz, shift_results))
    plot!(p_cum, ks, r.cum_lhl; color = col, lw = 2, label = "LHL n=$sz")
    plot!(p_cum, ks, r.cum_lu; color = col, lw = 2, ls = :dash, label = "LU n=$sz")
end

ns_shift = [r.n for r in shift_results]
init_ratio = [r.t_lhl_init / r.t_lu_init for r in shift_results]
step_speedup = [r.t_lu_step / r.t_lhl_step for r in shift_results]
p_ratio = plot(ns_shift, step_speedup; marker = :circle, lw = 2, color = :seagreen,
    xscale = :log2, xticks = (ns_shift, string.(ns_shift)),
    xlabel = "matrix size n", ylabel = "ratio",
    title = "Init overhead vs per-shift speedup", label = "LU/LHL per shift",
    legend = :topleft)
plot!(p_ratio, ns_shift, init_ratio; marker = :square, lw = 2, color = :firebrick,
    label = "LHL/LU init")
plot(p_cum, p_ratio; layout = (1, 2), size = (960, 380))
```

![](figures/CacheReuse_8_1.png)



Note on reading these ratios: `LHLFactorization()` here uses its default
`refine = 1` and solves against a fresh `b` at every shift, so the per-shift
column includes both the Hessenberg re-shift and the refined solve rather than
just the raw re-shift kernel. The `k*` column reports the first shift count in
`1:20` where the median cumulative `LHLFactorization()` time drops below
cached `LUFactorization()`; for shift sequences shorter than `k*`, cached
dense LU remains faster.

## Declarative Work-Precision & Cache Reuse

The sections below run `SciMLBenchmarkTools.autobenchmark` with
`DenseLinearSolve` and `SparseLinearSolve` on the dense (`N = 500`) and
sparse (`N = 40_000`) cache-reuse problems above, measuring both
fresh-factorization (`:factorize`) and cached re-solve (`:resolve`) lanes with
Pareto ranking.

### Dense

```julia
using SciMLBenchmarkTools

mkl_works = try
    solve(LinearProblem(Matrix(8.0I, 8, 8), ones(8)), MKLLUFactorization())
    true
catch
    false
end

A_d, _, b_d, _ = make_problem(:dense)
prob_dense = LinearProblem(A_d, b_d)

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
    problem_name = "CacheReuseDense",
)
for view in plot_views(dense_report; lanes = (:factorize, :resolve))
    display(plot(view))
end
```

![](figures/CacheReuse_9_1.png)
![](figures/CacheReuse_9_2.png)
![](figures/CacheReuse_9_3.png)
![](figures/CacheReuse_9_4.png)
![](figures/CacheReuse_9_5.png)
![](figures/CacheReuse_9_6.png)

```julia
Base.Text(report_summary_markdown(dense_report))
```

# Benchmark Report: CacheReuseDense

## Lane: `:factorize` (`:relres`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| Default | 4/4 | 9.38e-16 | 0.00107 | polyalgorithm, linearsolve, reference, dense, factorize, linear_solver |
| LUFactorization | 4/4 | 6.19e-16 | 0.00125 | lu, linearsolve, reference, direct, dense, factorize, linear_solver |
| QRFactorization | 4/4 | 6.17e-16 | 0.00398 | qr, linearsolve, reference, direct, dense, factorize, linear_solver |
| LHLFactorization | 4/4 | 2.49e-16 | 0.00621 | lu, linearsolve, direct, dense, factorize, linear_solver |
| MKLLUFactorization | 4/4 | 1.04e-15 | 0.000969 | lu, linearsolve, mkl, direct, dense, factorize, linear_solver |
| OpenBLASLUFactorization | 4/4 | 6.19e-16 | 0.00137 | lu, linearsolve, direct, dense, factorize, linear_solver |
| RFLUFactorization | 4/4 | 9.38e-16 | 0.000938 | lu, linearsolve, recursive_factorization, direct, dense, factorize, linear_solver |
| ButterflyFactorization | 4/4 | 9.82e-16 | 0.00193 | lu, linearsolve, direct, dense, factorize, linear_solver |
| FastLUFactorization | 4/4 | 6.19e-16 | 0.00134 | lu, linearsolve, direct, dense, factorize, linear_solver |
| GenericLUFactorization | 4/4 | 1.03e-15 | 0.00214 | lu, linearsolve, direct, dense, factorize, linear_solver |
| NormalCholeskyFactorization | 4/4 | 6.06e-16 | 0.00154 | cholesky, least_squares, linearsolve, direct, dense, factorize, linear_solver |
| SimpleLUFactorization | 4/4 | 5.13e-16 | 0.016 | lu, linearsolve, direct, dense, factorize, linear_solver |
| SVDFactorization | 4/4 | 1.87e-15 | 0.0356 | svd, linearsolve, direct, dense, factorize, linear_solver |

## Lane: `:resolve` (`:relres`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| Default | 4/4 | 1.17e-15 | 2.64e-05 | polyalgorithm, linearsolve, reference, dense, resolve, cache_reuse, linear_solver |
| LUFactorization | 4/4 | 7.26e-16 | 3.25e-05 | lu, linearsolve, reference, direct, dense, resolve, cache_reuse, linear_solver |
| QRFactorization | 4/4 | 7.1e-16 | 0.000152 | qr, linearsolve, reference, direct, dense, resolve, cache_reuse, linear_solver |
| LHLFactorization | 4/4 | 3.58e-16 | 0.000117 | lu, linearsolve, direct, dense, resolve, cache_reuse, linear_solver |
| MKLLUFactorization | 4/4 | 1.27e-15 | 4.08e-05 | lu, linearsolve, mkl, direct, dense, resolve, cache_reuse, linear_solver |
| OpenBLASLUFactorization | 4/4 | 7.26e-16 | 4.25e-05 | lu, linearsolve, direct, dense, resolve, cache_reuse, linear_solver |
| RFLUFactorization | 4/4 | 1.17e-15 | 2.67e-05 | lu, linearsolve, recursive_factorization, direct, dense, resolve, cache_reuse, linear_solver |
| ButterflyFactorization | 4/4 | 1.04e-15 | 7.92e-05 | lu, linearsolve, direct, dense, resolve, cache_reuse, linear_solver |
| FastLUFactorization | 4/4 | 7.26e-16 | 3.22e-05 | lu, linearsolve, direct, dense, resolve, cache_reuse, linear_solver |
| GenericLUFactorization | 4/4 | 1.26e-15 | 3.69e-05 | lu, linearsolve, direct, dense, resolve, cache_reuse, linear_solver |
| NormalCholeskyFactorization | 4/4 | 6.66e-16 | 0.000121 | cholesky, least_squares, linearsolve, direct, dense, resolve, cache_reuse, linear_solver |
| SimpleLUFactorization | 4/4 | 5.33e-16 | 0.000156 | lu, linearsolve, direct, dense, resolve, cache_reuse, linear_solver |
| SVDFactorization | 4/4 | 2.51e-15 | 0.000113 | svd, linearsolve, direct, dense, resolve, cache_reuse, linear_solver |

## Failures and Timeouts

_No solver failures or timeouts recorded._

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
| BunchKaufmanFactorization | linearsolve | symmetric-only solver skipped for non-symmetric matrix |
| LDLtFactorization | linearsolve | symmetric-only solver skipped for non-symmetric matrix |
| SimpleGMRES | linearsolve | iterative solver disabled (set include_iterative = true) |
| SparseColumnPivotedQRFactorization | linearsolve | sparse-only solver skipped on DenseLinearSolve profile |
| SupernodalLUFactorization (threaded) | linearsolve | sparse-only solver skipped on DenseLinearSolve profile |
| MUMPSFactorization | mumps | sparse-only solver skipped on DenseLinearSolve profile |
| ParUFactorization | paru | sparse-only solver skipped on DenseLinearSolve profile |
| PETScAlgorithm | petsc | sparse-only solver skipped on DenseLinearSolve profile |
| SuperLUDISTFactorization | superlu_dist | sparse-only solver skipped on DenseLinearSolve profile |






### Sparse

`:paru` is excluded from the repeated `autobenchmark` sweep for the GC-accounting
reason documented in `SparseDirect.jmd`.

```julia
A_s, _, b_s, _ = make_problem(:sparse)
prob_sparse = LinearProblem(A_s, b_s)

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
    problem_name = "CacheReuseSparse",
)
for view in plot_views(sparse_report; lanes = (:factorize, :resolve))
    display(plot(view))
end
```

![](figures/CacheReuse_11_1.png)
![](figures/CacheReuse_11_2.png)
![](figures/CacheReuse_11_3.png)
![](figures/CacheReuse_11_4.png)
![](figures/CacheReuse_11_5.png)
![](figures/CacheReuse_11_6.png)
![](figures/CacheReuse_11_7.png)
![](figures/CacheReuse_11_8.png)

```julia
Base.Text(report_summary_markdown(sparse_report))
```

# Benchmark Report: CacheReuseSparse

## Lane: `:factorize` (`:relres`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| Default | 4/4 | 9.76e-05 | 0.0228 | polyalgorithm, linearsolve, reference, sparse, factorize, linear_solver |
| KLUFactorization | 4/4 | 8.55e-14 | 0.0997 | sparse_lu, linearsolve, reference, direct, sparse, factorize, linear_solver |
| QRFactorization | 4/4 | 1.51e-13 | 0.203 | qr, linearsolve, direct, sparse, factorize, linear_solver |
| UMFPACKFactorization | 4/4 | 5.21e-14 | 0.0695 | sparse_lu, linearsolve, reference, direct, sparse, factorize, linear_solver |
| PureKLUFactorization | 4/4 | 7.61e-14 | 0.0697 | sparse_lu, linearsolve, pure_julia, direct, sparse, factorize, linear_solver |
| SupernodalLUFactorization | 4/4 | 4.43e-14 | 0.0614 | sparse_lu, linearsolve, pure_julia, direct, sparse, factorize, linear_solver |
| MKLPardisoFactorize | 4/4 | 3.13e-14 | 0.0741 | sparse_lu, pardiso, external, direct, sparse, factorize, linear_solver |
| SparspakFactorization | 4/4 | 4.04e-14 | 0.0516 | sparse_lu, sparspak, external, direct, sparse, factorize, linear_solver |
| SparseColumnPivotedQRFactorization | 4/4 | 1.23e-13 | 14.5 | sparse_qr, linearsolve, direct, sparse, factorize, linear_solver |
| SupernodalLUFactorization (threaded) | 4/4 | 4.43e-14 | 0.063 | sparse_lu, linearsolve, pure_julia, threaded, direct, sparse, factorize, linear_solver |

## Lane: `:resolve` (`:relres`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| Default | 4/4 | 9.12e-05 | 0.019 | polyalgorithm, linearsolve, reference, sparse, resolve, cache_reuse, linear_solver |
| KLUFactorization | 4/4 | 6.5e-14 | 0.0029 | sparse_lu, linearsolve, reference, direct, sparse, resolve, cache_reuse, linear_solver |
| QRFactorization | 4/4 | 1.14e-13 | 0.013 | qr, linearsolve, direct, sparse, resolve, cache_reuse, linear_solver |
| UMFPACKFactorization | 4/4 | 3.95e-14 | 0.00332 | sparse_lu, linearsolve, reference, direct, sparse, resolve, cache_reuse, linear_solver |
| PureKLUFactorization | 4/4 | 5.81e-14 | 0.00228 | sparse_lu, linearsolve, pure_julia, direct, sparse, resolve, cache_reuse, linear_solver |
| SupernodalLUFactorization | 4/4 | 3.36e-14 | 0.00577 | sparse_lu, linearsolve, pure_julia, direct, sparse, resolve, cache_reuse, linear_solver |
| MKLPardisoFactorize | 4/4 | 2.37e-14 | 0.0039 | sparse_lu, pardiso, external, direct, sparse, resolve, cache_reuse, linear_solver |
| SparspakFactorization | 4/4 | 3.09e-14 | 0.00779 | sparse_lu, sparspak, external, direct, sparse, resolve, cache_reuse, linear_solver |
| SparseColumnPivotedQRFactorization | 4/4 | 9.26e-14 | 0.0424 | sparse_qr, linearsolve, direct, sparse, resolve, cache_reuse, linear_solver |
| SupernodalLUFactorization (threaded) | 4/4 | 3.36e-14 | 0.00456 | sparse_lu, linearsolve, pure_julia, threaded, direct, sparse, resolve, cache_reuse, linear_solver |

## Failures and Timeouts

_No solver failures or timeouts recorded._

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
| PureUMFPACKFactorization | linearsolve | inapplicable to benchmark context |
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
SciMLBenchmarks.weave_file("benchmarks/LinearSolve","CacheReuse.jmd")
```

Computer Information:

```
Julia Version 1.12.7
Commit 6d172b025e4 (2026-08-15 08:05 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 28 × AMD Ryzen 9 5950X 16-Core Processor
  WORD_SIZE: 64
  LLVM: libLLVM-18.1.7 (ORCJIT, znver3)
  GC: Built with stock GC
Threads: 28 default, 1 interactive, 28 GC (on 28 virtual cores)
Environment:
  JULIA_NUM_THREADS = auto

```

Package Information:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/LinearSolve/Project.toml`
  [6e4b80f9] BenchmarkTools v1.8.0
  [29a986be] FastLapackInterface v2.1.1
⌃ [7ed4a6bd] LinearSolve v5.26.0
  [b51810bb] MatrixDepot v1.1.3
  [46dd5b70] Pardiso v1.1.2
  [91a5bcdd] Plots v1.41.11
  [b7e1f0a2] PureUMFPACK v1.2.1
  [f2c3362d] RecursiveFactorization v0.2.30
⌃ [0bca4576] SciMLBase v3.63.0
  [b3e5b1b7] SciMLBenchmarkTools v1.0.0 `https://github.com/SciML/SciMLBenchmarkTools.jl#41c45c7`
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
⌃ [2569d6c7] ConcreteStructs v0.2.9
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
⌃ [ba0b0d4f] Krylov v0.10.13
⌃ [2faa5264] LHLFactorization v2.5.0
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.18
  [10f19ff3] LayoutPointers v0.1.17
  [21706172] LazyJLLWrappers v1.2.7
⌃ [7ed4a6bd] LinearSolve v5.26.0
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
⌃ [731186ca] RecursiveArrayTools v4.7.0
  [f2c3362d] RecursiveFactorization v0.2.30
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
  [7e49a35a] RuntimeGeneratedFunctions v0.5.28
  [94e857df] SIMDTypes v0.1.0
  [476501e8] SLEEFPirates v0.6.46
⌃ [0bca4576] SciMLBase v3.63.0
  [b3e5b1b7] SciMLBenchmarkTools v1.0.0 `https://github.com/SciML/SciMLBenchmarkTools.jl#41c45c7`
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
⌃ [d9f839d0] SpecializedDeepcopy v0.2.2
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
⌃ [2efcf032] SymbolicIndexingInterface v0.3.58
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
⌃ [0234f1f7] HDF5_jll v2.3.0+0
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

