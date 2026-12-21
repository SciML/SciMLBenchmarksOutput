---
author: "Jürgen Fuhrmann, Anastasia Dunca"
title: "Suite Sparse Matrix Jacobian Factorization Benchmarks"
---


This benchmark times a fresh `solve` (symbolic analysis, numeric factorization and
backsolve) with every sparse LU backend on the small matrices of the SuiteSparse Matrix
Collection, fetched through MatrixDepot.jl: every square matrix with at most 100 rows.
Numerically singular matrices (rank below `n`) are listed as skipped and left out, since
they have no solution to time; ParU also segfaults on at least one of them
(`Pajek/GD01_b`), which would end the whole document. Pattern-only and integer matrices
are converted to `Float64`.

```julia
using BenchmarkTools, Random, VectorizationBase, Statistics
using LinearAlgebra, SparseArrays, LinearSolve, Sparspak
# PureUMFPACK backs PureUMFPACKFactorization via LinearSolvePureUMFPACKExt.
# Use `import` (not `using`): PureUMFPACK ≤0.1 exports `solve`, which collides
# with LinearSolve/CommonSolve. PureKLU / SupernodalLU need no extra load.
import PureUMFPACK
import Pardiso
import ParU_jll
import SciMLBase
using Plots
using MatrixDepot

BenchmarkTools.DEFAULT_PARAMETERS.seconds = 0.5

# Why do I need to set this ?
BenchmarkTools.DEFAULT_PARAMETERS.samples = 10

algs = [
    UMFPACKFactorization(),
    KLUFactorization(),
    PureKLUFactorization(),
    PureUMFPACKFactorization(),
    SupernodalLUFactorization(),
    MKLPardisoFactorize(),
    SparspakFactorization(),
    ParUFactorization()
]
algnames = ["UMFPACK", "KLU", "PureKLU", "PureUMFPACK", "SupernodalLU",
    "Pardiso", "Sparspak", "ParU"]
algnames_transpose = reshape(algnames, 1, length(algnames))

cols = [:red, :blue, :green, :magenta, :turquoise, :orange, :purple, :cyan] # one color per alg

# Filter on the (already-local) index metadata rather than downloading everything:
# square matrices (`m == n`) with at most 100 rows. `mdlist` returns the names as a
# flat vector; `listnames` would return a formatted three-column table instead.
allmatrices = mdlist("*/*" & @pred(m == n && n <= 100))
nmatrices = length(allmatrices)

@info "Total number of matrices: $nmatrices"

times = fill(NaN, nmatrices, length(algs))
timed = falses(nmatrices)
percentage_sparsity = fill(NaN, nmatrices)
spaced_out_sparsity = fill(NaN, nmatrices)
matrix_size = fill(NaN, nmatrices)
bandedness_five = fill(NaN, nmatrices)
bandedness_ten = fill(NaN, nmatrices)
bandedness_twenty = fill(NaN, nmatrices)

function compute_bandedness(A, bandwidth)
    n = size(A, 1)
    total_band_positions = 0
    non_zero_in_band = 0
    bandwidth = bandwidth
    for r in 1:n
        for c in 1:n
            if abs(r - c) <= bandwidth
                total_band_positions += 1  # This position belongs to the band
                if A[r, c] != 0
                    non_zero_in_band += 1  # This element is non-zero in the band
                end
            end
        end
    end

    percentage_filled = non_zero_in_band / total_band_positions * 100
    return percentage_filled
end
```

```
compute_bandedness (generic function with 1 method)
```



```julia
for z in 1:nmatrices
    currMTX = allmatrices[z]
    try
        rng = MersenneTwister(123)
        A = mdopen(currMTX).A
        # Pattern (Bool) and integer matrices are factorized as Float64, like the rest.
        A = convert(SparseMatrixCSC{Float64, Int}, A)
        n = size(A, 1)

        mtx_copy = copy(A)

        @info "$n × $n"
        n > 100 && error("Skipping too large matrices")
        # A factorization benchmark needs a solvable system; ParU also segfaults on some
        # singular matrices (e.g. Pajek/GD01_b), which would take down the whole document.
        r = rank(Matrix(A))
        if r < n
            println("$(currMTX) skipped: singular (rank $r < $n).")
            continue
        end

        ## COMPUTING SPACED OUT SPARSITY
        rows, cols = size(mtx_copy)
        new_rows = div(rows, 2)
        new_cols = div(cols, 2)
        condensed = zeros(Int, new_rows, new_cols)
        while size(mtx_copy, 1) > 32 || size(mtx_copy, 2) > 32
            rows, cols = size(mtx_copy)
            new_rows = div(rows, 2)
            new_cols = div(cols, 2)
            condensed = sparse(zeros(Int, new_rows, new_cols))

            for r in 1:2:(rows - 1)
                for c in 1:2:(cols - 1)
                    block = mtx_copy[r:min(r + 1, rows), c:min(c + 1, cols)]
                    condensed[div(r - 1, 2) + 1, div(c - 1, 2) + 1] = (length(nonzeros(block)) >=
                                                                       2) ? 1 : 0
                end
            end
            mtx_copy = condensed
        end

        ## COMPUTING FACTORIZATION TIME
        b = rand(rng, n)
        u0 = rand(rng, n)

        # Untimed correctness gate: a timing only counts when the solve returns a
        # non-failure retcode (`Default` is what Pardiso/Sparspak report on success)
        # and a solution whose relative residual beats both an absolute bound and
        # ten times the dense solve's residual — the dense result is the achievable
        # floor, so ill-conditioned matrices don't falsely fail every backend.
        refres = try
            norm(A * (Matrix(A) \ b) - b) / norm(b)
        catch
            0.0
        end

        for j in 1:length(algs)
            try
                sol = solve(LinearProblem(copy(A), copy(b); u0 = copy(u0),
                    alias = LinearAliasSpecifier(alias_A = true, alias_b = true)),
                    algs[j])
                relres = norm(A * sol.u - b) / norm(b)
                if !(SciMLBase.successful_retcode(sol) ||
                     sol.retcode === SciMLBase.ReturnCode.Default) ||
                   !isfinite(relres) || (relres > 1e-6 && relres > 10 * refres)
                    println("$(currMTX): $(algnames[j]) solve rejected (retcode $(sol.retcode), relative residual $relres vs dense $refres) — excluded.")
                    continue
                end
                # Each timed solve receives fresh inputs from setup because it may alias them.
                times[z, j] = @belapsed solve(prob, $(algs[j])).u setup = (
                    prob = LinearProblem(
                        copy($A),
                        copy($b);
                        u0 = copy($u0),
                        alias = LinearAliasSpecifier(alias_A = true, alias_b = true)
                    )
                ) evals = 1
            catch e
                println("$(currMTX): $(algnames[j]) threw $(typeof(e)) — excluded.")
                continue
            end
        end

        bandedness_five[z] = compute_bandedness(A, 5)
        bandedness_ten[z] = compute_bandedness(A, 10)
        bandedness_twenty[z] = compute_bandedness(A, 20)
        percentage_sparsity[z] = length(nonzeros(A)) / n^2
        spaced_out_sparsity[z] = length(nonzeros(mtx_copy)) * percentage_sparsity[z]
        matrix_size[z] = n
        timed[z] = true

        #=
        p = bar(algnames, times[z, :];
            ylabel = "Time/s",
            yscale = :log10,
            title = "Time on $(currMTX)",
            fmt = :png,
            legend = :outertopright)
        display(p)
        =#

        println("successfully factorized $(currMTX) ($(count(!isnan, times[z, :]))/$(length(algs)) backends)")
    catch e
        println("$(currMTX) failed to factorize.")
        println(e)
    end
end

kept = vec(timed)
times = times[kept, :]
percentage_sparsity = percentage_sparsity[kept]
spaced_out_sparsity = spaced_out_sparsity[kept]
spaced_out_sparsity = replace(spaced_out_sparsity, 0 => 1e-10)
bandedness_five = bandedness_five[kept]
bandedness_five = replace(bandedness_five, 0 => 1e-10)
bandedness_ten = bandedness_ten[kept]
bandedness_ten = replace(bandedness_ten, 0 => 1e-10)
bandedness_twenty = bandedness_twenty[kept]
bandedness_twenty = replace(bandedness_twenty, 0 => 1e-10)
matrix_size = matrix_size[kept]

println("$(count(kept)) of $nmatrices matrices are nonsingular and timed.")
println("Solves rejected by the correctness gate (per backend):")
for j in 1:length(algs)
    println("  $(rpad(algnames[j], 14)) $(count(isnan, times[:, j]))")
end
```

```
successfully factorized Bai/bfwa62 (8/8 backends)
successfully factorized Bai/bfwb62 (8/8 backends)
successfully factorized Bai/olm100 (8/8 backends)
Bai/tols90: Sparspak solve rejected (retcode Default, relative residual NaN
 vs dense 5.6261381786154575e-15) — excluded.
successfully factorized Bai/tols90 (7/8 backends)
successfully factorized Bai/tub100 (8/8 backends)
DIMACS10/chesapeake skipped: singular (rank 37 < 39).
successfully factorized FIDAP/ex5 (8/8 backends)
successfully factorized Grund/b1_ss (8/8 backends)
Grund/d_dyn: Sparspak solve rejected (retcode Default, relative residual Na
N vs dense 7.411706060493265e-12) — excluded.
successfully factorized Grund/d_dyn (7/8 backends)
Grund/d_dyn1: Sparspak solve rejected (retcode Default, relative residual N
aN vs dense 1.5001136354695368e-12) — excluded.
successfully factorized Grund/d_dyn1 (7/8 backends)
Grund/d_ss: Pardiso solve rejected (retcode Default, relative residual 0.02
7630442957391657 vs dense 3.2836387289960576e-10) — excluded.
Grund/d_ss: Sparspak solve rejected (retcode Default, relative residual NaN
 vs dense 3.2836387289960576e-10) — excluded.
successfully factorized Grund/d_ss (6/8 backends)
HB/ash85: Pardiso solve rejected (retcode Default, relative residual 6.1398
01873011584e7 vs dense 2.4326882533498146e-15) — excluded.
HB/ash85: Sparspak solve rejected (retcode Default, relative residual NaN v
s dense 2.4326882533498146e-15) — excluded.
successfully factorized HB/ash85 (6/8 backends)
HB/bcspwr01: Pardiso solve rejected (retcode Default, relative residual 1.1
842338965461518e-6 vs dense 4.250482830537868e-16) — excluded.
HB/bcspwr01: Sparspak solve rejected (retcode Default, relative residual Na
N vs dense 4.250482830537868e-16) — excluded.
successfully factorized HB/bcspwr01 (6/8 backends)
HB/bcspwr02 skipped: singular (rank 48 < 49).
successfully factorized HB/bcsstk01 (8/8 backends)
successfully factorized HB/bcsstk02 (8/8 backends)
HB/bcsstm01 skipped: singular (rank 24 < 48).
successfully factorized HB/bcsstm02 (8/8 backends)
HB/can_24: Sparspak solve rejected (retcode Default, relative residual NaN 
vs dense 2.8523835607758195e-16) — excluded.
successfully factorized HB/can_24 (7/8 backends)
HB/can_61 skipped: singular (rank 49 < 61).
HB/can_62: Pardiso solve rejected (retcode Default, relative residual 2.341
301034930819e-5 vs dense 1.1828806504067346e-15) — excluded.
HB/can_62: Sparspak solve rejected (retcode Default, relative residual NaN 
vs dense 1.1828806504067346e-15) — excluded.
successfully factorized HB/can_62 (6/8 backends)
HB/can_73: Pardiso solve rejected (retcode Default, relative residual 2.423
4871364853593e-6 vs dense 9.595347525814422e-16) — excluded.
successfully factorized HB/can_73 (7/8 backends)
HB/can_96: Pardiso solve rejected (retcode Default, relative residual 3.455
74403721645e27 vs dense 3.370567191833973e-16) — excluded.
HB/can_96: Sparspak solve rejected (retcode Default, relative residual NaN 
vs dense 3.370567191833973e-16) — excluded.
successfully factorized HB/can_96 (6/8 backends)
HB/curtis54 skipped: singular (rank 50 < 54).
HB/dwt_59: Pardiso solve rejected (retcode Default, relative residual 0.258
47007550810314 vs dense 1.9574526702734557e-16) — excluded.
HB/dwt_59: Sparspak solve rejected (retcode Default, relative residual NaN 
vs dense 1.9574526702734557e-16) — excluded.
successfully factorized HB/dwt_59 (6/8 backends)
HB/dwt_66: Sparspak solve rejected (retcode Default, relative residual NaN 
vs dense 3.9513695387232117e-16) — excluded.
successfully factorized HB/dwt_66 (7/8 backends)
HB/dwt_72 skipped: singular (rank 70 < 72).
HB/dwt_87: Pardiso solve rejected (retcode Default, relative residual 41922
4.33393274987 vs dense 1.3793659931079245e-15) — excluded.
HB/dwt_87: Sparspak solve rejected (retcode Default, relative residual NaN 
vs dense 1.3793659931079245e-15) — excluded.
successfully factorized HB/dwt_87 (6/8 backends)
successfully factorized HB/ibm32 (8/8 backends)
HB/impcol_b: Sparspak solve rejected (retcode Default, relative residual Na
N vs dense 2.3486678101974394e-13) — excluded.
successfully factorized HB/impcol_b (7/8 backends)
HB/jgl009 skipped: singular (rank 5 < 9).
HB/jgl011 skipped: singular (rank 5 < 11).
HB/lap_25 skipped: singular (rank 16 < 25).
successfully factorized HB/nos4 (8/8 backends)
successfully factorized HB/pores_1 (8/8 backends)
HB/rgg010 skipped: singular (rank 4 < 10).
HB/steam3: SupernodalLU solve rejected (retcode Infeasible, relative residu
al 0.11561381364840781 vs dense 4.964420312091517e-15) — excluded.
successfully factorized HB/steam3 (7/8 backends)
HB/west0067: Sparspak solve rejected (retcode Default, relative residual Na
N vs dense 6.353728066943746e-16) — excluded.
successfully factorized HB/west0067 (7/8 backends)
HB/will57 skipped: singular (rank 50 < 57).
Hamrle/Hamrle1: Sparspak solve rejected (retcode Default, relative residual
 NaN vs dense 7.271701951039649e-15) — excluded.
successfully factorized Hamrle/Hamrle1 (7/8 backends)
successfully factorized JGD_CAG/CAG_mat72 (8/8 backends)
JGD_Margulies/cat_ears_2_1 skipped: singular (rank 74 < 85).
successfully factorized JGD_Trefethen/Trefethen_20 (8/8 backends)
successfully factorized JGD_Trefethen/Trefethen_20b (8/8 backends)
Morandini/rotor1: Sparspak solve rejected (retcode Default, relative residu
al NaN vs dense 2.2439139331225695e-9) — excluded.
successfully factorized Morandini/rotor1 (7/8 backends)
successfully factorized Mycielski/mycielskian2 (8/8 backends)
Mycielski/mycielskian3: Sparspak solve rejected (retcode Default, relative 
residual NaN vs dense 0.0) — excluded.
successfully factorized Mycielski/mycielskian3 (7/8 backends)
Mycielski/mycielskian4: Sparspak solve rejected (retcode Default, relative 
residual NaN vs dense 0.0) — excluded.
successfully factorized Mycielski/mycielskian4 (7/8 backends)
Mycielski/mycielskian5: Sparspak solve rejected (retcode Default, relative 
residual NaN vs dense 6.429061834013136e-17) — excluded.
successfully factorized Mycielski/mycielskian5 (7/8 backends)
Mycielski/mycielskian6: Pardiso solve rejected (retcode Default, relative r
esidual 1.851858266901431e-6 vs dense 2.9343303266458647e-16) — excluded.
Mycielski/mycielskian6: Sparspak solve rejected (retcode Default, relative 
residual NaN vs dense 2.9343303266458647e-16) — excluded.
successfully factorized Mycielski/mycielskian6 (6/8 backends)
Mycielski/mycielskian7: Pardiso solve rejected (retcode Default, relative r
esidual 2.5318324638726385e-6 vs dense 7.560523085635953e-16) — excluded.
Mycielski/mycielskian7: Sparspak solve rejected (retcode Default, relative 
residual NaN vs dense 7.560523085635953e-16) — excluded.
successfully factorized Mycielski/mycielskian7 (6/8 backends)
Newman/dolphins skipped: singular (rank 60 < 62).
Newman/karate skipped: singular (rank 24 < 34).
Newman/lesmis skipped: singular (rank 64 < 77).
successfully factorized Oberwolfach/LF10 (8/8 backends)
successfully factorized Oberwolfach/LFAT5 (8/8 backends)
Pajek/GD01_b skipped: singular (rank 17 < 18).
Pajek/GD01_c skipped: singular (rank 25 < 33).
Pajek/GD02_a skipped: singular (rank 18 < 23).
Pajek/GD02_b skipped: singular (rank 77 < 80).
Pajek/GD95_a skipped: singular (rank 31 < 36).
Pajek/GD95_b skipped: singular (rank 34 < 73).
Pajek/GD95_c: Sparspak solve rejected (retcode Default, relative residual N
aN vs dense 3.1686859249257383e-16) — excluded.
successfully factorized Pajek/GD95_c (7/8 backends)
Pajek/GD96_c skipped: singular (rank 63 < 65).
Pajek/GD97_a skipped: singular (rank 80 < 84).
Pajek/GD97_b skipped: singular (rank 44 < 47).
Pajek/GD98_a skipped: singular (rank 14 < 38).
Pajek/GD99_b skipped: singular (rank 45 < 64).
Pajek/GlossGT skipped: singular (rank 35 < 72).
Pajek/Ragusa16 skipped: singular (rank 18 < 24).
Pajek/Ragusa18 skipped: singular (rank 15 < 23).
Pajek/Sandi_authors skipped: singular (rank 72 < 86).
successfully factorized Pajek/Stranke94 (8/8 backends)
Pajek/Tina_AskCal skipped: singular (rank 9 < 11).
Pajek/Tina_AskCog: Sparspak solve rejected (retcode Default, relative resid
ual NaN vs dense 0.0) — excluded.
successfully factorized Pajek/Tina_AskCog (7/8 backends)
Pajek/Tina_DisCal skipped: singular (rank 10 < 11).
Pajek/Tina_DisCog skipped: singular (rank 10 < 11).
Pajek/football skipped: singular (rank 19 < 35).
successfully factorized Pothen/mesh1e1 (8/8 backends)
successfully factorized Pothen/mesh1em1 (8/8 backends)
successfully factorized Pothen/mesh1em6 (8/8 backends)
Pothen/sphere2 skipped: singular (rank 64 < 66).
successfully factorized Rommes/ww_36_pmec_36 (8/8 backends)
VDOL/spaceStation_1 skipped: singular (rank 93 < 99).
successfully factorized vanHeukelum/cage3 (8/8 backends)
successfully factorized vanHeukelum/cage4 (8/8 backends)
successfully factorized vanHeukelum/cage5 (8/8 backends)
successfully factorized vanHeukelum/cage6 (8/8 backends)
52 of 88 matrices are nonsingular and timed.
Solves rejected by the correctness gate (per backend):
  UMFPACK        0
  KLU            0
  PureKLU        0
  PureUMFPACK    0
  SupernodalLU   1
  Pardiso        10
  Sparspak       23
  ParU           0
```





In the latest run, 52 of the 88 square matrices are nonsingular and timed. A
solve only contributes a timing when the backend reports a non-failure retcode
and the returned solution's relative residual is under 1e-6 or within an order
of magnitude of the dense solve's residual (the achievable floor on an
ill-conditioned matrix). The counts printed above show which matrix–backend
pairs failed that gate: in the latest run `Sparspak` is rejected on 23 matrices
(the returned `u` is `NaN`), `Pardiso` on 9, and `SupernodalLU` on `HB/steam3`
(retcode `Infeasible`, residual 0.12 against a dense 5e-15), while the other
five backends solve every timed matrix. Rejected solves keep `NaN` timings and
drop out of the figure and every aggregate below.

```julia
meantimes = [mean(filter(!isnan, times[:, j])) for j in 1:length(algs)]
p = bar(algnames, meantimes;
    ylabel = "Time/s",
    yscale = :log10,
    title = "Mean factorization time",
    fmt = :png,
    legend = :outertopright)
```

![](figures/MatrixDepot_3_1.png)

```julia
p = scatter(percentage_sparsity, times;
    ylabel = "Time/s",
    yscale = :log10,
    xlabel = "Percentage Sparsity",
    xscale = :log10,
    label = algnames_transpose,
    title = "Factorization Time vs Percentage Sparsity",
    fmt = :png,
    legend = :outertopright)
```

![](figures/MatrixDepot_4_1.png)

```julia
p = scatter(matrix_size, times;
    ylabel = "Time/s",
    yscale = :log10,
    xlabel = "Matrix Size",
    xscale = :log10,
    label = algnames_transpose,
    title = "Factorization Time vs Matrix Size",
    fmt = :png,
    legend = :outertopright)
```

![](figures/MatrixDepot_5_1.png)

```julia
p = scatter(spaced_out_sparsity, times;
    ylabel = "Time/s",
    yscale = :log10,
    xlabel = "Spaced Out Sparsity",
    xscale = :log10,
    label = algnames_transpose,
    title = "Factorization Time vs Spaced Out Sparsity",
    fmt = :png,
    legend = :outertopright)
```

![](figures/MatrixDepot_6_1.png)

```julia
p = scatter(bandedness_five, times;
    ylabel = "Time/s",
    yscale = :log10,
    xlabel = "Bandedness",
    xscale = :log10,
    label = algnames_transpose,
    title = "Factorization Time vs Bandedness, Bandwidth=5",
    fmt = :png,
    legend = :outertopright)
```

![](figures/MatrixDepot_7_1.png)

```julia
p = scatter(bandedness_ten, times;
    ylabel = "Time/s",
    yscale = :log10,
    xlabel = "Bandedness",
    xscale = :log10,
    label = algnames_transpose,
    title = "Factorization Time vs Bandedness, Bandwidth=10",
    fmt = :png,
    legend = :outertopright)
```

![](figures/MatrixDepot_8_1.png)

```julia
p = scatter(bandedness_twenty, times;
    ylabel = "Time/s",
    yscale = :log10,
    xlabel = "Bandedness",
    xscale = :log10,
    label = algnames_transpose,
    title = "Factorization Time vs Bandedness, Bandwidth=20",
    fmt = :png,
    legend = :outertopright)
```

![](figures/MatrixDepot_9_1.png)



## Appendix


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/LinearSolve","MatrixDepot.jmd")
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
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/LinearSolve/Project.toml`
  [6e4b80f9] BenchmarkTools v1.8.0
  [29a986be] FastLapackInterface v2.1.1
⌃ [7ed4a6bd] LinearSolve v5.17.3
⌃ [b51810bb] MatrixDepot v1.1.0
  [46dd5b70] Pardiso v1.1.2
⌃ [91a5bcdd] Plots v1.41.7
⌃ [b7e1f0a2] PureUMFPACK v1.1.0
  [f2c3362d] RecursiveFactorization v0.2.30
⌃ [0bca4576] SciMLBase v3.54.0
⌃ [31c91b34] SciMLBenchmarks v0.2.1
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
⌃ [47edcb42] ADTypes v1.24.0
  [14f7f29c] AMD v0.5.4
⌃ [7d9f7c33] Accessors v0.1.45
⌃ [79e6a3ab] Adapt v4.7.0
  [66dad0bd] AliasTables v1.1.3
⌃ [4fba245c] ArrayInterface v7.30.1
  [6e4b80f9] BenchmarkTools v1.8.0
  [62783981] BitTwiddlingConvenienceFunctions v0.1.6
  [2a0fbf3d] CPUSummary v0.2.7
⌃ [79a69506] ChannelBuffers v0.4.2
  [0b6fb165] ChunkCodecCore v1.0.2
  [4c0bbee4] ChunkCodecLibZlib v1.1.0
  [55437552] ChunkCodecLibZstd v1.0.0
  [fb6a15b2] CloseOpenIntervals v0.1.13
  [944b1d66] CodecZlib v0.7.9
⌃ [35d6a980] ColorSchemes v3.31.0
⌃ [3da002f7] ColorTypes v0.12.1
⌃ [c3611d14] ColorVectorSpace v0.11.0
⌃ [5ae59095] Colors v0.13.1
  [38540f10] CommonSolve v0.2.14
  [f70d9fcc] CommonWorldInvalidations v1.2.2
  [34da2185] Compat v4.18.1
  [a33af91c] CompositionsBase v0.1.2
⌃ [2569d6c7] ConcreteStructs v0.2.8
⌃ [187b0558] ConstructionBase v1.6.0
  [d38c429a] Contour v0.6.3
⌃ [adafc99b] CpuId v0.3.1
  [a8cc5b0e] Crayons v4.2.0
  [9a962f9c] DataAPI v1.16.0
⌃ [a93c6f00] DataFrames v1.8.2
⌃ [864edb3b] DataStructures v0.19.6
  [e2d170a0] DataValueInterfaces v1.0.0
  [8bb1440f] DelimitedFiles v1.9.1
⌅ [ffbed154] DocStringExtensions v0.9.5
  [4e289a0a] EnumX v1.0.7
  [e2ba6199] ExprTools v0.1.11
⌃ [c87230d0] FFMPEG v0.4.5
  [29a986be] FastLapackInterface v2.1.1
  [5789e2e9] FileIO v1.20.0
⌃ [64ca27bc] FindFirstFunctions v3.2.1
⌅ [53c48c17] FixedPointNumbers v0.8.6
  [1fa38f19] Format v1.3.7
  [069b7b12] FunctionWrappers v1.1.3
⌃ [77dc65aa] FunctionWrappersWrappers v1.13.0
⌃ [46192b85] GPUArraysCore v0.2.0
⌃ [28b8d3ca] GR v0.73.27
⌃ [f67ccb44] HDF5 v0.17.3
  [076d061b] HashArrayMappedTries v0.2.0
⌅ [eafb193a] Highlights v0.5.3
  [3e5b6fbb] HostCPUFeatures v0.1.18
  [615f187c] IfElse v0.1.1
⌅ [842dd82b] InlineStrings v1.4.6
⌃ [3587e190] InverseFunctions v0.1.17
  [41ab1584] InvertedIndices v1.3.1
⌃ [92d709cd] IrrationalConstants v0.2.6
  [82899510] IteratorInterfaceExtensions v1.0.0
⌃ [033835bb] JLD2 v0.6.6
  [1019f520] JLFzf v0.1.11
  [692b3bcd] JLLWrappers v1.8.0
⌅ [682c06a0] JSON v0.21.4
⌃ [ba0b0d4f] Krylov v0.10.10
⌃ [2faa5264] LHLFactorization v2.2.2
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.12
  [10f19ff3] LayoutPointers v0.1.17
⌃ [7ed4a6bd] LinearSolve v5.17.3
⌃ [2ab3a3ac] LogExpFunctions v1.0.1
⌃ [e6f89c97] LoggingExtras v1.2.0
⌃ [bdcacae8] LoopVectorization v0.12.174
⌅ [23992714] MAT v0.12.1
  [3da0fdf6] MPIPreferences v0.1.12
⌃ [1914dd2f] MacroTools v0.5.16
  [d125e4d3] ManualMemory v0.1.8
⌃ [b51810bb] MatrixDepot v1.1.0
  [442fdcdd] Measures v0.3.3
⌃ [e1d29d7a] Missings v1.2.0
⌃ [ffc61752] Mustache v1.0.21
⌃ [77ba4419] NaNMath v1.1.4
⌃ [6fe1bfb0] OffsetArrays v1.17.0
⌃ [bac558e1] OrderedCollections v2.0.1
  [46dd5b70] Pardiso v1.1.2
⌅ [69de0a69] Parsers v2.8.8
  [ccf2f8ad] PlotThemes v3.3.0
⌃ [995b91a9] PlotUtils v1.4.4
⌃ [91a5bcdd] Plots v1.41.7
  [f517fe37] Polyester v0.7.19
  [1d0040c9] PolyesterWeave v0.2.2
  [2dfb63ee] PooledArrays v1.4.3
⌃ [d236fae5] PreallocationTools v1.7.1
⌃ [aea7be01] PrecompileTools v1.3.4
⌃ [21216c6a] Preferences v1.6.0
⌃ [08abe8d2] PrettyTables v3.4.8
  [43287f4e] PtrArrays v1.4.0
⌃ [0c0d3e7f] PureKLU v1.5.0
⌃ [b7e1f0a2] PureUMFPACK v1.1.0
⌃ [3cdcf5f2] RecipesBase v1.3.4
  [01d81517] RecipesPipeline v0.6.12
⌃ [731186ca] RecursiveArrayTools v4.5.1
  [f2c3362d] RecursiveFactorization v0.2.30
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
⌃ [7e49a35a] RuntimeGeneratedFunctions v0.5.26
  [94e857df] SIMDTypes v0.1.0
  [476501e8] SLEEFPirates v0.6.46
⌃ [0bca4576] SciMLBase v3.54.0
⌃ [31c91b34] SciMLBenchmarks v0.2.1
⌃ [a6db7da4] SciMLLogging v2.1.0
⌃ [c0aeaf25] SciMLOperators v1.30.0
⌃ [431bcebd] SciMLPublic v1.3.0
⌃ [53ae85a6] SciMLStructures v1.10.5
  [7e506255] ScopedValues v1.6.2
  [6c6a2e73] Scratch v1.3.0
⌃ [91c51154] SentinelArrays v1.4.10
⌃ [efcf1570] Setfield v1.1.2
  [992d4aef] Showoff v1.1.1
  [a2af1166] SortingAlgorithms v1.2.3
⌃ [bd59d7e1] SparseBandedMatrices v1.4.0
⌃ [a57abbd0] SparseColumnPivotedQR v2.1.8
  [e56a9233] Sparspak v0.3.15
⌃ [860ef19b] StableRNGs v1.0.4
⌃ [aedffcd0] Static v1.4.6
  [0d7ed370] StaticArrayInterface v1.10.0
⌃ [1e83bf80] StaticArraysCore v1.4.4
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
⌃ [2913bbd2] StatsBase v0.34.13
  [7792a7ef] StrideArraysCore v0.5.9
  [69024149] StringEncodings v0.3.7
⌅ [892a3eda] StringManipulation v0.5.0
⌃ [2efcf032] SymbolicIndexingInterface v0.3.55
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [62fd8b95] TensorCore v0.1.1
⌃ [8290d209] ThreadingUtilities v0.5.6
  [3bb67fe8] TranscodingStreams v0.11.3
  [d5829a12] TriangularSolve v0.2.6
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
  [41fe7b60] Unzip v0.2.0
  [3d5dd08c] VectorizationBase v0.21.74
  [33b4df10] VectorizedRNG v0.2.26
  [44d3d7a6] Weave v0.10.12
⌃ [ddb6d928] YAML v0.4.16
⌃ [6e34b625] Bzip2_jll v1.0.9+0
⌃ [83423d85] Cairo_jll v1.18.7+0
  [ee1fde0b] Dbus_jll v1.16.2+0
  [2702e6a9] EpollShim_jll v0.0.20230411+1
⌃ [2e619515] Expat_jll v2.8.4+0
⌅ [b22a6f82] FFMPEG_jll v8.1.2+0
⌃ [a3f928ae] Fontconfig_jll v2.17.1+0
⌃ [d7e528f0] FreeType2_jll v2.14.3+1
⌃ [559328eb] FriBidi_jll v1.0.17+0
  [0656b61e] GLFW_jll v3.5.1+0
⌅ [d2c73de3] GR_jll v0.73.27+0
⌅ [b0724c58] GettextRuntime_jll v0.22.4+0
⌅ [61579ee1] Ghostscript_jll v9.55.1+0
⌃ [7746bdde] Glib_jll v2.88.3+0
  [3b182d85] Graphite2_jll v1.3.16+0
⌅ [0234f1f7] HDF5_jll v2.1.2+0
⌃ [2e76f6c2] HarfBuzz_jll v100.14004.0+0
⌃ [e33a78d0] Hwloc_jll v2.14.0+0
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
⌃ [aacddb02] JpegTurbo_jll v3.2.0+1
⌃ [c1c5ebd0] LAME_jll v3.100.3+0
⌃ [88015f11] LERC_jll v4.2.0+0
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
⌅ [e9f186c6] Libffi_jll v3.4.7+0
⌃ [7e76a0d4] Libglvnd_jll v1.7.1+1
⌃ [94ce4f54] Libiconv_jll v1.18.0+0
⌃ [4b2f31a3] Libmount_jll v2.42.0+0
  [89763e89] Libtiff_jll v4.7.3+0
⌃ [38a345b3] Libuuid_jll v2.42.0+0
  [856f044c] MKL_jll v2025.2.0+0
⌅ [b5ada748] MPIABI_jll v0.1.5+0
⌃ [7cb0a576] MPICH_jll v5.0.1+0
⌃ [f1f71cc9] MPItrampoline_jll v5.5.6+0
⌃ [9237b28f] MicrosoftMPI_jll v10.1.4+3
  [e7412a2a] Ogg_jll v1.3.6+0
⌃ [fe0851c0] OpenMPI_jll v5.0.11+0
  [91d4177d] Opus_jll v1.6.1+0
⌃ [36c8627f] Pango_jll v1.58.2+0
⌃ [9e0b026c] ParU_jll v1.0.0+0
  [30392449] Pixman_jll v0.46.4+0
  [c0090381] Qt6Base_jll v6.10.2+2
  [629bc702] Qt6Declarative_jll v6.10.2+2
  [ce943373] Qt6ShaderTools_jll v6.10.2+1
  [6de9746b] Qt6Svg_jll v6.10.2+0
  [e99dba38] Qt6Wayland_jll v6.10.2+1
  [a44049a8] Vulkan_Loader_jll v1.3.243+0
  [a2964d1f] Wayland_jll v1.24.0+0
⌅ [02c8fc9c] XML2_jll v2.13.9+0
⌃ [ffd25f8a] XZ_jll v5.8.4+0
  [f67eecfb] Xorg_libICE_jll v1.1.2+0
  [c834827a] Xorg_libSM_jll v1.2.6+0
⌃ [4f6342f7] Xorg_libX11_jll v1.8.13+0
  [0c0b7dd1] Xorg_libXau_jll v1.0.13+0
⌃ [935fb764] Xorg_libXcursor_jll v1.2.4+0
  [a3789734] Xorg_libXdmcp_jll v1.1.6+0
  [1082639a] Xorg_libXext_jll v1.3.8+0
  [d091e8ba] Xorg_libXfixes_jll v6.0.2+0
⌃ [a51aa0fd] Xorg_libXi_jll v1.8.4+0
  [d1454406] Xorg_libXinerama_jll v1.1.7+0
  [ec84b674] Xorg_libXrandr_jll v1.5.6+0
⌃ [ea2f1a96] Xorg_libXrender_jll v0.9.12+0
⌃ [a65dc6b1] Xorg_libpciaccess_jll v0.19.0+0
  [c7cfdc94] Xorg_libxcb_jll v1.17.1+0
  [cc61e674] Xorg_libxkbfile_jll v1.2.0+0
  [e920d4aa] Xorg_xcb_util_cursor_jll v0.1.6+0
  [12413925] Xorg_xcb_util_image_jll v0.4.1+0
  [2def613f] Xorg_xcb_util_jll v0.4.1+0
  [975044d2] Xorg_xcb_util_keysyms_jll v0.4.1+0
  [0d47668e] Xorg_xcb_util_renderutil_jll v0.3.10+0
  [c22f9ab0] Xorg_xcb_util_wm_jll v0.4.2+0
⌃ [35661453] Xorg_xkbcomp_jll v1.4.7+0
⌃ [33bec58e] Xorg_xkeyboard_config_jll v2.47.0+2
  [c5fb5394] Xorg_xtrans_jll v1.6.0+0
⌃ [3161d3a3] Zstd_jll v1.5.7+1
⌅ [2b3700d1] aws_c_auth_jll v0.9.6+0
⌅ [70f11efc] aws_c_cal_jll v0.9.13+0
⌅ [73048d1d] aws_c_common_jll v0.12.6+0
⌅ [73a04cd5] aws_c_compression_jll v0.3.2+0
⌅ [3254fc65] aws_c_http_jll v0.10.15+0
⌅ [13c41daa] aws_c_io_jll v0.26.3+0
⌅ [bd1f34fb] aws_c_s3_jll v0.11.5+0
⌅ [1282aa60] aws_c_sdkutils_jll v0.2.4+1
⌅ [b2a88e68] aws_checksums_jll v0.2.10+0
⌃ [c4b69c83] dlfcn_win32_jll v1.4.2+0
  [35ca27e7] eudev_jll v3.2.14+0
⌅ [214eeab7] fzf_jll v0.61.1+0
⌃ [477f73a3] libaec_jll v1.1.7+0
⌃ [a4ae2306] libaom_jll v3.14.1+0
  [0ac62f75] libass_jll v0.17.5+0
  [1183f4f0] libdecor_jll v0.2.2+0
  [8e53e030] libdrm_jll v2.4.134+0
  [2db6ffa8] libevdev_jll v1.13.4+0
⌅ [f638f0a6] libfdk_aac_jll v2.0.4+0
⌃ [36db933b] libinput_jll v1.28.1+0
⌃ [b53b4c65] libpng_jll v1.6.58+0
⌃ [9a156e7d] libva_jll v2.23.0+0
  [f27f6e37] libvorbis_jll v1.3.8+0
⌅ [9aeb927a] mpif_jll v0.1.7+0
  [009596ad] mtdev_jll v1.1.7+0
⌃ [1317d2d5] oneTBB_jll v2022.3.0+0
⌃ [cddc5d3d] s2n_tls_jll v1.7.9+0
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

