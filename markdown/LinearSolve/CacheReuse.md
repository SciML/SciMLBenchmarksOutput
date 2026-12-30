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

Also reported: **bytes allocated per cached re-solve** — for direct methods a warm cache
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
println("alg           | family |  naive (s) | new-b (s) | new-A (s) | b-speedup | A-speedup | bytes/solve")
println("--------------+--------+------------+-----------+-----------+-----------+-----------+-------------")
for r in results
    @printf("%-13s | %-6s | %10.3g | %9.3g | %9.3g | %8.1fx | %8.2fx | %d\n",
        r.name, r.family, r.t_naive, r.t_newb, r.t_newA,
        r.t_naive / r.t_newb, r.t_naive / r.t_newA, r.allocs)
end
```

```
alg           | family |  naive (s) | new-b (s) | new-A (s) | b-speedup | A
-speedup | bytes/solve
--------------+--------+------------+-----------+-----------+-----------+--
---------+-------------
LU            | dense  |   0.000879 |  2.04e-05 |  0.000605 |     43.1x |  
   1.45x | 0
RFLU          | dense  |   0.000377 |  1.53e-05 |  0.000336 |     24.7x |  
   1.12x | 0
MKL LU        | dense  |   0.000544 |  3.35e-05 |  0.000437 |     16.3x |  
   1.24x | 0
UMFPACK       | sparse |     0.0572 |  0.000947 |    0.0375 |     60.5x |  
   1.53x | 0
KLU           | sparse |     0.0793 |   0.00299 |    0.0489 |     26.5x |  
   1.62x | 0
SupernodalLU  | sparse |     0.0333 |   0.00234 |    0.0139 |     14.2x |  
   2.40x | 0
Sparspak      | sparse |     0.0282 |   0.00439 |    0.0196 |      6.4x |  
   1.44x | 965928
ParU          | sparse |      0.154 |   0.00304 |    0.0535 |     50.6x |  
   2.87x | 640144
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

* **b-speedup** divides the fresh solve time by the cached time for a new
  right-hand side. Direct solvers can reuse the factorization.
* **A-speedup** uses the cached time after changing matrix values while
  retaining the sparsity pattern. It measures the benefit of reusing
  symbolic analysis and workspace.
* **bytes/solve** reports bytes allocated by a warm `solve!` with unchanged
  inputs, as measured by `@allocated`.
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
 (n = 16, t_lhl_init = 3.6470000000000004e-6, t_lu_init = 1.744000000000000
2e-6, t_lhl_step = 4.213157894736842e-7, t_lu_step = 8.916315789473686e-7, 
t_lhl_short = 4.488e-6, t_lu_short = 3.5770000000000002e-6, t_lhl_long = 1.
1652000000000001e-5, t_lu_long = 1.8685e-5, cum_lhl = [3.6470000000000004e-
6, 4.068e-6, 4.488e-6, 4.909e-6, 5.3400000000000005e-6, 5.7510000000000005e
-6, 6.172e-6, 6.592000000000001e-6, 7.0130000000000004e-6, 7.444e-6, 7.865e
-6, 8.295000000000001e-6, 8.716000000000001e-6, 9.137e-6, 9.558e-6, 9.989e-
6, 1.0409000000000001e-5, 1.0821e-5, 1.1232e-5, 1.1652000000000001e-5], cum
_lu = [1.7440000000000002e-6, 2.685e-6, 3.5770000000000002e-6, 4.488e-6, 5.
3500000000000004e-6, 6.251000000000001e-6, 7.134000000000001e-6, 8.036e-6, 
8.927000000000001e-6, 9.818e-6, 1.0701000000000001e-5, 1.1582e-5, 1.2494000
000000001e-5, 1.3376e-5, 1.4267e-5, 1.5149e-5, 1.6031e-5, 1.6912e-5, 1.7804
e-5, 1.8685e-5], breakeven = 5, max_r_lhl = 2.2974289224843407e-16, max_r_l
u = 3.2748446262350306e-16)
 (n = 32, t_lhl_init = 7.494000000000001e-6, t_lu_init = 4.4380000000000005
e-6, t_lhl_step = 8.300000000000002e-7, t_lu_step = 2.994105263157895e-6, t
_lhl_short = 9.117000000000001e-6, t_lu_short = 1.045e-5, t_lhl_long = 2.32
64000000000003e-5, t_lu_long = 6.1326e-5, cum_lhl = [7.494000000000001e-6, 
8.316000000000001e-6, 9.117000000000001e-6, 9.949e-6, 1.0801e-5, 1.16520000
00000001e-5, 1.2504000000000001e-5, 1.3385000000000001e-5, 1.42370000000000
01e-5, 1.5089e-5, 1.594e-5, 1.6752e-5, 1.7563e-5, 1.8375000000000003e-5, 1.
9197000000000003e-5, 2.0008000000000002e-5, 2.082e-5, 2.1631e-5, 2.2453e-5,
 2.3264000000000003e-5], cum_lu = [4.4380000000000005e-6, 7.475000000000000
4e-6, 1.045e-5, 1.3445000000000001e-5, 1.6441e-5, 1.9437e-5, 2.2413e-5, 2.5
398000000000003e-5, 2.8373e-5, 3.1419000000000005e-5, 3.4435000000000005e-5
, 3.7391e-5, 4.0416e-5, 4.3382000000000006e-5, 4.6388000000000004e-5, 4.935
3e-5, 5.2349e-5, 5.5345000000000006e-5, 5.8341e-5, 6.1326e-5], breakeven = 
3, max_r_lhl = 2.50048936634185e-16, max_r_lu = 5.505175793305611e-16)
 (n = 64, t_lhl_init = 2.2984000000000002e-5, t_lu_init = 1.401600000000000
1e-5, t_lhl_step = 1.9868947368421053e-6, t_lu_step = 1.1226578947368421e-5
, t_lhl_short = 2.7081e-5, t_lu_short = 3.6570000000000004e-5, t_lhl_long =
 6.0735e-5, t_lu_long = 0.000227321, cum_lhl = [2.2984000000000002e-5, 2.50
28e-5, 2.7081e-5, 2.9095000000000002e-5, 3.1099e-5, 3.3153e-5, 3.5187e-5, 3
.714e-5, 3.9084e-5, 4.1008000000000004e-5, 4.2931e-5, 4.4925e-5, 4.68990000
00000006e-5, 4.8883000000000006e-5, 5.0846e-5, 5.2820000000000006e-5, 5.480
4000000000006e-5, 5.6788000000000006e-5, 5.8751e-5, 6.0735e-5], cum_lu = [1
.4016000000000001e-5, 2.5268000000000003e-5, 3.6570000000000004e-5, 4.775e-
5, 5.8972000000000004e-5, 7.022300000000001e-5, 8.1425e-5, 9.2606e-5, 0.000
103776, 0.000114988, 0.00012619, 0.00013745, 0.000148662, 0.000159933000000
00002, 0.00017120400000000002, 0.000182465, 0.00019365700000000002, 0.00020
484800000000001, 0.00021607900000000002, 0.000227321], breakeven = 2, max_r
_lhl = 2.160472445033445e-16, max_r_lu = 5.377378114837546e-16)
 (n = 128, t_lhl_init = 0.00011659100000000001, t_lu_init = 6.0816e-5, t_lh
l_step = 6.009789473684211e-6, t_lu_step = 4.7891789473684213e-5, t_lhl_sho
rt = 0.000128023, t_lu_short = 0.000155465, t_lhl_long = 0.0002307770000000
0002, t_lu_long = 0.0009707600000000001, cum_lhl = [0.00011659100000000001,
 0.000122282, 0.000128023, 0.00013389400000000002, 0.000139855, 0.000145937
, 0.000151888, 0.00015964200000000001, 0.00016550400000000002, 0.000171385,
 0.000177306, 0.00018318700000000002, 0.000189098, 0.0001951, 0.000201091, 
0.000207032, 0.00021299400000000001, 0.000218965, 0.000224896, 0.0002307770
0000000002], cum_lu = [6.0816e-5, 0.000108726, 0.000155465, 0.0002048480000
0000001, 0.000253811, 0.00030183200000000003, 0.00034880100000000004, 0.000
39621100000000005, 0.00044488300000000003, 0.000491571, 0.00053833000000000
01, 0.000589227, 0.000640444, 0.000688895, 0.000735644, 0.00078330500000000
01, 0.0008303340000000001, 0.000877183, 0.000923911, 0.0009707600000000001]
, breakeven = 3, max_r_lhl = 3.2112002234859025e-16, max_r_lu = 6.928692247
118849e-16)
 (n = 256, t_lhl_init = 0.000689847, t_lu_init = 0.00027344800000000003, t_
lhl_step = 2.096394736842106e-5, t_lu_step = 0.00024018100000000004, t_lhl_
short = 0.000732608, t_lu_short = 0.0007591690000000001, t_lhl_long = 0.001
0881620000000002, t_lu_long = 0.004836887000000001, cum_lhl = [0.000689847,
 0.000711528, 0.000732608, 0.000753538, 0.000774447, 0.000795628, 0.0008165
370000000001, 0.0008371460000000001, 0.0008573140000000001, 0.0008781440000
000001, 0.000898853, 0.0009213960000000001, 0.0009423760000000001, 0.000963
0950000000001, 0.000987321, 0.001007669, 0.001027537, 0.001047475, 0.001067
403, 0.0010881620000000002], cum_lu = [0.00027344800000000003, 0.0005135340
000000001, 0.0007591690000000001, 0.0010047040000000001, 0.001241754, 0.001
4860860000000002, 0.0017246890000000002, 0.001961117, 0.002197666, 0.002434
004, 0.002681703, 0.0029196530000000004, 0.0031621630000000004, 0.003400664
0000000003, 0.003637453, 0.0038741220000000002, 0.004109919, 0.004347399, 0
.004584098, 0.004836887000000001], breakeven = 3, max_r_lhl = 4.20133818649
59604e-16, max_r_lu = 9.851919233712872e-16)
 (n = 512, t_lhl_init = 0.005365819, t_lu_init = 0.001526213, t_lhl_step = 
9.316757894736842e-5, t_lu_step = 0.001357475105263158, t_lhl_short = 0.005
549277, t_lu_short = 0.004260103, t_lhl_long = 0.007136003, t_lu_long = 0.0
2731824, cum_lhl = [0.005365819, 0.005457864000000001, 0.005549277, 0.00563
9679000000001, 0.005730740000000001, 0.00582548, 0.0059290160000000005, 0.0
06021692, 0.006114658, 0.006208776, 0.006301833000000001, 0.006394388, 0.00
64888260000000005, 0.006579298000000001, 0.0066705210000000004, 0.006761112
0000000005, 0.006852305, 0.006944009, 0.007045522, 0.007136003], cum_lu = [
0.001526213, 0.002887572, 0.004260103, 0.005623126, 0.006989605, 0.00834098
6, 0.009707035000000001, 0.01106583, 0.012427451, 0.013780324, 0.0151397710
00000002, 0.016481263, 0.017835419, 0.019191499, 0.020539714, 0.02188581500
0000003, 0.023243548000000003, 0.024586482000000003, 0.025958212, 0.0273182
4], breakeven = 5, max_r_lhl = 5.954844434922226e-16, max_r_lu = 9.13645009
4573728e-16)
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
Shifted-system settings: Julia threads = 10, BLAS threads = 1 (restored to 5), LHL_DEFAULT_MIN_SIZE = 32

  n | LHL init (s) | LU init (s) | LHL/shift (s) | LU/shift (s) | k=3 LHL (s) | k=3 LU (s) | k=20 LHL (s) | k=20 LU (s) |  k* | max res LHL | max res LU
----+--------------+-------------+---------------+--------------+-------------+------------+--------------+-------------+-----+-------------+-----------
 16 |     3.65e-06 |    1.74e-06 |      4.21e-07 |     8.92e-07 |    4.49e-06 |   3.58e-06 |     1.17e-05 |    1.87e-05 |   5 |    2.30e-16 |   3.27e-16
 32 |     7.49e-06 |    4.44e-06 |       8.3e-07 |     2.99e-06 |    9.12e-06 |   1.04e-05 |     2.33e-05 |    6.13e-05 |   3 |    2.50e-16 |   5.51e-16
 64 |      2.3e-05 |     1.4e-05 |      1.99e-06 |     1.12e-05 |    2.71e-05 |   3.66e-05 |     6.07e-05 |    0.000227 |   2 |    2.16e-16 |   5.38e-16
128 |     0.000117 |    6.08e-05 |      6.01e-06 |     4.79e-05 |    0.000128 |   0.000155 |     0.000231 |    0.000971 |   3 |    3.21e-16 |   6.93e-16
256 |      0.00069 |    0.000273 |       2.1e-05 |      0.00024 |    0.000733 |   0.000759 |      0.00109 |     0.00484 |   3 |    4.20e-16 |   9.85e-16
512 |      0.00537 |     0.00153 |      9.32e-05 |      0.00136 |     0.00555 |    0.00426 |      0.00714 |      0.0273 |   5 |    5.95e-16 |   9.14e-16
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
| Default | 4/4 | 9.37e-16 | 0.000462 | polyalgorithm, linearsolve, reference, dense, factorize, linear_solver |
| LUFactorization | 4/4 | 6.25e-16 | 0.00074 | lu, linearsolve, reference, direct, dense, factorize, linear_solver |
| QRFactorization | 4/4 | 6.14e-16 | 0.00152 | qr, linearsolve, reference, direct, dense, factorize, linear_solver |
| LHLFactorization | 4/4 | 2.8e-16 | 0.00496 | lu, linearsolve, direct, dense, factorize, linear_solver |
| MKLLUFactorization | 4/4 | 1.03e-15 | 0.000469 | lu, linearsolve, mkl, direct, dense, factorize, linear_solver |
| OpenBLASLUFactorization | 4/4 | 6.25e-16 | 0.000692 | lu, linearsolve, direct, dense, factorize, linear_solver |
| RFLUFactorization | 4/4 | 9.37e-16 | 0.000431 | lu, linearsolve, recursive_factorization, direct, dense, factorize, linear_solver |
| ButterflyFactorization | 4/4 | 9.97e-16 | 0.000713 | lu, linearsolve, direct, dense, factorize, linear_solver |
| FastLUFactorization | 4/4 | 6.25e-16 | 0.000696 | lu, linearsolve, direct, dense, factorize, linear_solver |
| GenericLUFactorization | 4/4 | 1.02e-15 | 0.00142 | lu, linearsolve, direct, dense, factorize, linear_solver |
| NormalCholeskyFactorization | 4/4 | 6.83e-16 | 0.00084 | cholesky, least_squares, linearsolve, direct, dense, factorize, linear_solver |
| SimpleLUFactorization | 4/4 | 5.16e-16 | 0.0131 | lu, linearsolve, direct, dense, factorize, linear_solver |
| SVDFactorization | 4/4 | 2.22e-15 | 0.0201 | svd, linearsolve, direct, dense, factorize, linear_solver |

## Lane: `:resolve` (`:relres`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| Default | 4/4 | 1.17e-15 | 1.65e-05 | polyalgorithm, linearsolve, reference, dense, resolve, cache_reuse, linear_solver |
| LUFactorization | 4/4 | 7.29e-16 | 2.11e-05 | lu, linearsolve, reference, direct, dense, resolve, cache_reuse, linear_solver |
| QRFactorization | 4/4 | 7.07e-16 | 3.98e-05 | qr, linearsolve, reference, direct, dense, resolve, cache_reuse, linear_solver |
| LHLFactorization | 4/4 | 3.85e-16 | 6.67e-05 | lu, linearsolve, direct, dense, resolve, cache_reuse, linear_solver |
| MKLLUFactorization | 4/4 | 1.27e-15 | 2.25e-05 | lu, linearsolve, mkl, direct, dense, resolve, cache_reuse, linear_solver |
| OpenBLASLUFactorization | 4/4 | 7.29e-16 | 2.09e-05 | lu, linearsolve, direct, dense, resolve, cache_reuse, linear_solver |
| RFLUFactorization | 4/4 | 1.17e-15 | 1.65e-05 | lu, linearsolve, recursive_factorization, direct, dense, resolve, cache_reuse, linear_solver |
| ButterflyFactorization | 4/4 | 1.15e-15 | 5.42e-05 | lu, linearsolve, direct, dense, resolve, cache_reuse, linear_solver |
| FastLUFactorization | 4/4 | 7.29e-16 | 2.13e-05 | lu, linearsolve, direct, dense, resolve, cache_reuse, linear_solver |
| GenericLUFactorization | 4/4 | 1.27e-15 | 2.28e-05 | lu, linearsolve, direct, dense, resolve, cache_reuse, linear_solver |
| NormalCholeskyFactorization | 4/4 | 7.26e-16 | 7.21e-05 | cholesky, least_squares, linearsolve, direct, dense, resolve, cache_reuse, linear_solver |
| SimpleLUFactorization | 4/4 | 5.4e-16 | 9.06e-05 | lu, linearsolve, direct, dense, resolve, cache_reuse, linear_solver |
| SVDFactorization | 4/4 | 2.74e-15 | 3.18e-05 | svd, linearsolve, direct, dense, resolve, cache_reuse, linear_solver |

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

LinearSolve's default can select an iterative method for this matrix. Enable
iterative benchmarking so both lanes measure the default at each tolerance
instead of reusing the first result across the sweep.

`:paru` is excluded from the repeated `autobenchmark` sweep for the GC-accounting
reason documented in `SparseDirect.jmd`.

```julia
A_s, _, b_s, _ = make_problem(:sparse)
prob_sparse = LinearProblem(A_s, b_s)

sparse_profile = SparseLinearSolve(
    coverage = :comprehensive,
    outputs = (:factorize, :resolve),
    include_iterative = true,
    include_cache_reuse = true,
    exclude = [:paru],
    numruns = 10,
    maxiters = 10_000,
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
| KrylovJL_GMRES | 4/4 | 1.01e-10 | 0.0242 | krylov, reference, iterative, sparse, factorize, linear_solver |
| Default | 4/4 | 4.45e-14 | 0.0328 | polyalgorithm, linearsolve, reference, sparse, factorize, linear_solver |
| KLUFactorization | 4/4 | 8.55e-14 | 0.0781 | sparse_lu, linearsolve, reference, direct, sparse, factorize, linear_solver |
| QRFactorization | 4/4 | 1.51e-13 | 0.118 | qr, linearsolve, direct, sparse, factorize, linear_solver |
| UMFPACKFactorization | 4/4 | 5.19e-14 | 0.0552 | sparse_lu, linearsolve, reference, direct, sparse, factorize, linear_solver |
| KrylovJL_BICGSTAB | 4/4 | 2.97e-11 | 0.0191 | krylov, iterative, sparse, factorize, linear_solver |
| PureKLUFactorization | 4/4 | 7.61e-14 | 0.0686 | sparse_lu, linearsolve, pure_julia, direct, sparse, factorize, linear_solver |
| SupernodalLUFactorization | 4/4 | 4.45e-14 | 0.0335 | sparse_lu, linearsolve, pure_julia, direct, sparse, factorize, linear_solver |
| MKLPardisoFactorize | 4/4 | 3.12e-14 | 0.0522 | sparse_lu, pardiso, external, direct, sparse, factorize, linear_solver |
| SparspakFactorization | 4/4 | 4.04e-14 | 0.0284 | sparse_lu, sparspak, external, direct, sparse, factorize, linear_solver |
| KrylovJL_CRAIGMR | 4/4 | 1.01e-10 | 0.729 | krylov, least_norm, iterative, sparse, factorize, linear_solver |
| KrylovJL_FGMRES | 4/4 | 1.01e-10 | 0.0254 | krylov, iterative, sparse, factorize, linear_solver |
| KrylovJL_LSMR | 4/4 | 0.000336 | 0.285 | krylov, least_squares, iterative, sparse, factorize, linear_solver |
| KrylovJL_MINARES | 4/4 | 1.79e-06 | 0.0169 | krylov, iterative, sparse, factorize, linear_solver |
| KrylovJL_MINRES | 4/4 | 1.51e-08 | 0.000423 | krylov, iterative, sparse, factorize, linear_solver |
| SimpleGMRES | 4/4 | 9.84e-11 | 0.0255 | krylov, linearsolve, iterative, sparse, factorize, linear_solver |
| SparseColumnPivotedQRFactorization | 4/4 | 1.15e-13 | 10.1 | sparse_qr, linearsolve, direct, sparse, factorize, linear_solver |
| SupernodalLUFactorization (threaded) | 4/4 | 4.45e-14 | 0.0374 | sparse_lu, linearsolve, pure_julia, threaded, direct, sparse, factorize, linear_solver |

## Lane: `:resolve` (`:relres`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| KrylovJL_GMRES | 4/4 | 9.4e-11 | 0.0231 | krylov, reference, iterative, sparse, resolve, cache_reuse, linear_solver |
| Default | 4/4 | 3.37e-14 | 0.00303 | polyalgorithm, linearsolve, reference, sparse, resolve, cache_reuse, linear_solver |
| KLUFactorization | 4/4 | 6.5e-14 | 0.00234 | sparse_lu, linearsolve, reference, direct, sparse, resolve, cache_reuse, linear_solver |
| QRFactorization | 4/4 | 1.14e-13 | 0.00729 | qr, linearsolve, direct, sparse, resolve, cache_reuse, linear_solver |
| UMFPACKFactorization | 4/4 | 3.96e-14 | 0.00129 | sparse_lu, linearsolve, reference, direct, sparse, resolve, cache_reuse, linear_solver |
| KrylovJL_BICGSTAB | 4/4 | 9.5e-11 | 0.0201 | krylov, iterative, sparse, resolve, cache_reuse, linear_solver |
| PureKLUFactorization | 4/4 | 5.81e-14 | 0.00222 | sparse_lu, linearsolve, pure_julia, direct, sparse, resolve, cache_reuse, linear_solver |
| SupernodalLUFactorization | 4/4 | 3.37e-14 | 0.00321 | sparse_lu, linearsolve, pure_julia, direct, sparse, resolve, cache_reuse, linear_solver |
| MKLPardisoFactorize | 4/4 | 2.37e-14 | 0.00351 | sparse_lu, pardiso, external, direct, sparse, resolve, cache_reuse, linear_solver |
| SparspakFactorization | 4/4 | 3.08e-14 | 0.00441 | sparse_lu, sparspak, external, direct, sparse, resolve, cache_reuse, linear_solver |
| KrylovJL_CRAIGMR | 4/4 | 1e-10 | 0.74 | krylov, least_norm, iterative, sparse, resolve, cache_reuse, linear_solver |
| KrylovJL_FGMRES | 4/4 | 9.4e-11 | 0.0247 | krylov, iterative, sparse, resolve, cache_reuse, linear_solver |
| KrylovJL_LSMR | 4/4 | 0.000261 | 0.245 | krylov, least_squares, iterative, sparse, resolve, cache_reuse, linear_solver |
| KrylovJL_MINARES | 4/4 | 2.29e-06 | 0.0166 | krylov, iterative, sparse, resolve, cache_reuse, linear_solver |
| KrylovJL_MINRES | 4/4 | 1.4e-08 | 0.000308 | krylov, iterative, sparse, resolve, cache_reuse, linear_solver |
| SimpleGMRES | 4/4 | 9.66e-11 | 0.0244 | krylov, linearsolve, iterative, sparse, resolve, cache_reuse, linear_solver |
| SparseColumnPivotedQRFactorization | 4/4 | 8.66e-14 | 0.032 | sparse_qr, linearsolve, direct, sparse, resolve, cache_reuse, linear_solver |
| SupernodalLUFactorization (threaded) | 4/4 | 3.37e-14 | 0.00296 | sparse_lu, linearsolve, pure_julia, threaded, direct, sparse, resolve, cache_reuse, linear_solver |

## Failures and Timeouts

_No solver failures or timeouts recorded._

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| LUFactorization | linearsolve | dense-only solver skipped on SparseLinearSolve profile |
| CudaOffloadLUFactorization | cuda | dense-only solver skipped on SparseLinearSolve profile |
| KrylovJL_CG | krylov | SPD-only solver skipped: matrix definiteness not auto-checked above 256×256 (set spd = true to include) |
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
| HYPREAlgorithm | hypre | distributed solver disabled (set include_distributed = true) |
| BLISLUFactorization | linearsolve | dense-only solver skipped on SparseLinearSolve profile |
| BunchKaufmanFactorization | linearsolve | dense-only solver skipped on SparseLinearSolve profile |
| ButterflyFactorization | linearsolve | dense-only solver skipped on SparseLinearSolve profile |
| FastLUFactorization | linearsolve | dense-only solver skipped on SparseLinearSolve profile |
| GenericLUFactorization | linearsolve | dense-only solver skipped on SparseLinearSolve profile |
| LDLtFactorization | linearsolve | dense-only solver skipped on SparseLinearSolve profile |
| NormalCholeskyFactorization | linearsolve | dense-only solver skipped on SparseLinearSolve profile |
| SimpleLUFactorization | linearsolve | dense-only solver skipped on SparseLinearSolve profile |
| SVDFactorization | linearsolve | dense-only solver skipped on SparseLinearSolve profile |
| MUMPSFactorization | mumps | distributed solver disabled (set include_distributed = true) |
| ParUFactorization | paru | excluded by profile/caller |
| PETScAlgorithm | petsc | distributed solver disabled (set include_distributed = true) |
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
⌃ [7ed4a6bd] LinearSolve v5.26.2
  [b51810bb] MatrixDepot v1.1.3
  [46dd5b70] Pardiso v1.1.2
  [91a5bcdd] Plots v1.41.11
⌃ [b7e1f0a2] PureUMFPACK v1.2.1
  [f2c3362d] RecursiveFactorization v0.2.30
⌃ [0bca4576] SciMLBase v3.63.0
⌃ [b3e5b1b7] SciMLBenchmarkTools v1.1.0
⌃ [31c91b34] SciMLBenchmarks v0.2.3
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
⌃ [47edcb42] ADTypes v1.25.1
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
⌃ [3da002f7] ColorTypes v0.12.5
  [c3611d14] ColorVectorSpace v0.11.3
⌃ [5ae59095] Colors v0.13.4
⌃ [38540f10] CommonSolve v0.2.14
⌃ [f70d9fcc] CommonWorldInvalidations v1.2.3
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
⌃ [64ca27bc] FindFirstFunctions v3.4.2
  [53c48c17] FixedPointNumbers v0.9.4
  [1fa38f19] Format v1.3.7
  [069b7b12] FunctionWrappers v1.1.3
⌃ [77dc65aa] FunctionWrappersWrappers v1.13.1
  [46192b85] GPUArraysCore v0.2.2
⌃ [28b8d3ca] GR v0.73.30
⌅ [f67ccb44] HDF5 v0.17.5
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
⌃ [21706172] LazyJLLWrappers v1.2.7
⌃ [7ed4a6bd] LinearSolve v5.26.2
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
⌅ [995b91a9] PlotUtils v1.5.1
  [91a5bcdd] Plots v1.41.11
  [f517fe37] Polyester v0.7.19
  [1d0040c9] PolyesterWeave v0.2.2
  [2dfb63ee] PooledArrays v1.4.3
⌃ [d236fae5] PreallocationTools v1.7.3
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [43287f4e] PtrArrays v1.4.0
⌃ [0c0d3e7f] PureKLU v1.7.2
⌃ [b7e1f0a2] PureUMFPACK v1.2.1
  [3cdcf5f2] RecipesBase v1.4.0
  [01d81517] RecipesPipeline v0.6.12
⌃ [731186ca] RecursiveArrayTools v4.7.0
  [f2c3362d] RecursiveFactorization v0.2.30
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
⌃ [7e49a35a] RuntimeGeneratedFunctions v0.5.28
  [94e857df] SIMDTypes v0.1.0
  [476501e8] SLEEFPirates v0.6.46
⌃ [0bca4576] SciMLBase v3.63.0
⌃ [b3e5b1b7] SciMLBenchmarkTools v1.1.0
⌃ [31c91b34] SciMLBenchmarks v0.2.3
⌃ [a6db7da4] SciMLLogging v2.1.1
⌃ [c0aeaf25] SciMLOperators v1.30.7
⌃ [431bcebd] SciMLPublic v1.3.1
  [53ae85a6] SciMLStructures v1.10.7
  [7e506255] ScopedValues v1.6.2
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [992d4aef] Showoff v1.1.1
  [a2af1166] SortingAlgorithms v1.2.3
⌃ [bd59d7e1] SparseBandedMatrices v1.4.2
⌃ [a57abbd0] SparseColumnPivotedQR v2.2.1
  [e56a9233] Sparspak v0.3.15
⌃ [d9f839d0] SpecializedDeepcopy v0.2.2
  [aedffcd0] Static v1.4.7
  [0d7ed370] StaticArrayInterface v1.10.0
⌃ [90137ffa] StaticArrays v1.9.26
  [1e83bf80] StaticArraysCore v1.4.5
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
  [2913bbd2] StatsBase v0.34.14
  [7792a7ef] StrideArraysCore v0.5.9
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
  [09ab397b] StructArrays v0.7.5
⌃ [ec057cc2] StructUtils v2.12.1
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
⌃ [a3f928ae] Fontconfig_jll v2.18.4+0
  [d7e528f0] FreeType2_jll v2.15.0+0
  [559328eb] FriBidi_jll v1.0.19+0
  [0656b61e] GLFW_jll v3.5.1+0
⌅ [d2c73de3] GR_jll v0.73.30+0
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

