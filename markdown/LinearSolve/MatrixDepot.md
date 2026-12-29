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

Alongside the default solves, two series measure the cost and accuracy of
additional safeguards. SupernodalLU uses structural matching to reduce the
need for pivot perturbations. MKL Pardiso uses `iparm[8] = 4` to allow up
to four iterative refinement steps. Each setting applies to every matrix
in its series and its cost is included in the timing.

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
    ParUFactorization(),
    SupernodalLUFactorization(matching = true),
    MKLPardisoFactorize(iparm = [(8, 4)])
]
algnames = ["UMFPACK", "KLU", "PureKLU", "PureUMFPACK", "SupernodalLU",
    "Pardiso", "Sparspak", "ParU", "SupernodalLU (matching)", "Pardiso (iparm[8] = 4)"]
algnames_transpose = reshape(algnames, 1, length(algnames))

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

        println("successfully factorized $(currMTX) ($(count(!isnan, times[z, :]))/$(length(algs)) configurations)")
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
println("Solves rejected by the correctness gate (per configuration):")
for j in 1:length(algs)
    println("  $(rpad(algnames[j], 14)) $(count(isnan, times[:, j]))")
end
```

```
successfully factorized Bai/bfwa62 (10/10 configurations)
successfully factorized Bai/bfwb62 (10/10 configurations)
successfully factorized Bai/olm100 (10/10 configurations)
Bai/tols90: Sparspak solve rejected (retcode Success, relative residual NaN
 vs dense 3.354213404750415e-15) — excluded.
successfully factorized Bai/tols90 (9/10 configurations)
successfully factorized Bai/tub100 (10/10 configurations)
DIMACS10/chesapeake skipped: singular (rank 37 < 39).
successfully factorized FIDAP/ex5 (10/10 configurations)
successfully factorized Grund/b1_ss (10/10 configurations)
Grund/d_dyn: Sparspak solve rejected (retcode Success, relative residual Na
N vs dense 1.992469175354944e-12) — excluded.
successfully factorized Grund/d_dyn (9/10 configurations)
Grund/d_dyn1: Sparspak solve rejected (retcode Success, relative residual N
aN vs dense 4.3442710562670174e-12) — excluded.
successfully factorized Grund/d_dyn1 (9/10 configurations)
Grund/d_ss: Pardiso solve rejected (retcode Success, relative residual 0.04
380929904610861 vs dense 5.842899270934634e-11) — excluded.
Grund/d_ss: Sparspak solve rejected (retcode Success, relative residual NaN
 vs dense 5.842899270934634e-11) — excluded.
successfully factorized Grund/d_ss (8/10 configurations)
HB/ash85: Sparspak solve rejected (retcode Success, relative residual NaN v
s dense 2.354658093014449e-15) — excluded.
successfully factorized HB/ash85 (9/10 configurations)
HB/bcspwr01: Sparspak solve rejected (retcode Success, relative residual Na
N vs dense 6.512465828630705e-16) — excluded.
successfully factorized HB/bcspwr01 (9/10 configurations)
HB/bcspwr02 skipped: singular (rank 48 < 49).
successfully factorized HB/bcsstk01 (10/10 configurations)
successfully factorized HB/bcsstk02 (10/10 configurations)
HB/bcsstm01 skipped: singular (rank 24 < 48).
successfully factorized HB/bcsstm02 (10/10 configurations)
HB/can_24: Sparspak solve rejected (retcode Success, relative residual NaN 
vs dense 2.8523835607758195e-16) — excluded.
successfully factorized HB/can_24 (9/10 configurations)
HB/can_61 skipped: singular (rank 49 < 61).
HB/can_62: Sparspak solve rejected (retcode Success, relative residual NaN 
vs dense 1.1107792111024262e-15) — excluded.
successfully factorized HB/can_62 (9/10 configurations)
successfully factorized HB/can_73 (10/10 configurations)
HB/can_96: Sparspak solve rejected (retcode Success, relative residual NaN 
vs dense 3.5903415980779663e-16) — excluded.
successfully factorized HB/can_96 (9/10 configurations)
HB/curtis54 skipped: singular (rank 50 < 54).
HB/dwt_59: Sparspak solve rejected (retcode Success, relative residual NaN 
vs dense 2.260271652216663e-16) — excluded.
successfully factorized HB/dwt_59 (9/10 configurations)
HB/dwt_66: Sparspak solve rejected (retcode Success, relative residual NaN 
vs dense 3.9513695387232117e-16) — excluded.
successfully factorized HB/dwt_66 (9/10 configurations)
HB/dwt_72 skipped: singular (rank 70 < 72).
HB/dwt_87: Sparspak solve rejected (retcode Success, relative residual NaN 
vs dense 1.1815525787894428e-15) — excluded.
successfully factorized HB/dwt_87 (9/10 configurations)
successfully factorized HB/ibm32 (10/10 configurations)
HB/impcol_b: Sparspak solve rejected (retcode Success, relative residual Na
N vs dense 9.005507892684513e-14) — excluded.
successfully factorized HB/impcol_b (9/10 configurations)
HB/jgl009 skipped: singular (rank 5 < 9).
HB/jgl011 skipped: singular (rank 5 < 11).
HB/lap_25 skipped: singular (rank 16 < 25).
successfully factorized HB/nos4 (10/10 configurations)
successfully factorized HB/pores_1 (10/10 configurations)
HB/rgg010 skipped: singular (rank 4 < 10).
HB/steam3: SupernodalLU solve rejected (retcode APosterioriSafetyFailure, r
elative residual 0.11561381364840781 vs dense 4.053507023857863e-15) — excl
uded.
successfully factorized HB/steam3 (9/10 configurations)
HB/west0067: Sparspak solve rejected (retcode Success, relative residual Na
N vs dense 7.682533815315153e-16) — excluded.
successfully factorized HB/west0067 (9/10 configurations)
HB/will57 skipped: singular (rank 50 < 57).
Hamrle/Hamrle1: Sparspak solve rejected (retcode Success, relative residual
 NaN vs dense 5.741246999943636e-15) — excluded.
successfully factorized Hamrle/Hamrle1 (9/10 configurations)
successfully factorized JGD_CAG/CAG_mat72 (10/10 configurations)
JGD_Margulies/cat_ears_2_1 skipped: singular (rank 74 < 85).
successfully factorized JGD_Trefethen/Trefethen_20 (10/10 configurations)
successfully factorized JGD_Trefethen/Trefethen_20b (10/10 configurations)
Morandini/rotor1: Sparspak solve rejected (retcode Success, relative residu
al NaN vs dense 5.393545364499661e-9) — excluded.
successfully factorized Morandini/rotor1 (9/10 configurations)
successfully factorized Mycielski/mycielskian2 (10/10 configurations)
Mycielski/mycielskian3: Sparspak solve rejected (retcode Success, relative 
residual NaN vs dense 0.0) — excluded.
successfully factorized Mycielski/mycielskian3 (9/10 configurations)
Mycielski/mycielskian4: Sparspak solve rejected (retcode Success, relative 
residual NaN vs dense 0.0) — excluded.
successfully factorized Mycielski/mycielskian4 (9/10 configurations)
Mycielski/mycielskian5: Sparspak solve rejected (retcode Success, relative 
residual NaN vs dense 6.429061834013136e-17) — excluded.
successfully factorized Mycielski/mycielskian5 (9/10 configurations)
Mycielski/mycielskian6: Sparspak solve rejected (retcode Success, relative 
residual NaN vs dense 2.9343303266458647e-16) — excluded.
successfully factorized Mycielski/mycielskian6 (9/10 configurations)
Mycielski/mycielskian7: Sparspak solve rejected (retcode Success, relative 
residual NaN vs dense 6.240489419576648e-16) — excluded.
successfully factorized Mycielski/mycielskian7 (9/10 configurations)
Newman/dolphins skipped: singular (rank 60 < 62).
Newman/karate skipped: singular (rank 24 < 34).
Newman/lesmis skipped: singular (rank 64 < 77).
successfully factorized Oberwolfach/LF10 (10/10 configurations)
successfully factorized Oberwolfach/LFAT5 (10/10 configurations)
Pajek/GD01_b skipped: singular (rank 17 < 18).
Pajek/GD01_c skipped: singular (rank 25 < 33).
Pajek/GD02_a skipped: singular (rank 18 < 23).
Pajek/GD02_b skipped: singular (rank 77 < 80).
Pajek/GD95_a skipped: singular (rank 31 < 36).
Pajek/GD95_b skipped: singular (rank 34 < 73).
Pajek/GD95_c: Sparspak solve rejected (retcode Success, relative residual N
aN vs dense 2.988646323181063e-16) — excluded.
successfully factorized Pajek/GD95_c (9/10 configurations)
Pajek/GD96_c skipped: singular (rank 63 < 65).
Pajek/GD97_a skipped: singular (rank 80 < 84).
Pajek/GD97_b skipped: singular (rank 44 < 47).
Pajek/GD98_a skipped: singular (rank 14 < 38).
Pajek/GD99_b skipped: singular (rank 45 < 64).
Pajek/GlossGT skipped: singular (rank 35 < 72).
Pajek/Ragusa16 skipped: singular (rank 18 < 24).
Pajek/Ragusa18 skipped: singular (rank 15 < 23).
Pajek/Sandi_authors skipped: singular (rank 72 < 86).
successfully factorized Pajek/Stranke94 (10/10 configurations)
Pajek/Tina_AskCal skipped: singular (rank 9 < 11).
Pajek/Tina_AskCog: Sparspak solve rejected (retcode Success, relative resid
ual NaN vs dense 0.0) — excluded.
successfully factorized Pajek/Tina_AskCog (9/10 configurations)
Pajek/Tina_DisCal skipped: singular (rank 10 < 11).
Pajek/Tina_DisCog skipped: singular (rank 10 < 11).
Pajek/football skipped: singular (rank 19 < 35).
successfully factorized Pothen/mesh1e1 (10/10 configurations)
successfully factorized Pothen/mesh1em1 (10/10 configurations)
successfully factorized Pothen/mesh1em6 (10/10 configurations)
Pothen/sphere2 skipped: singular (rank 64 < 66).
successfully factorized Rommes/ww_36_pmec_36 (10/10 configurations)
VDOL/spaceStation_1 skipped: singular (rank 93 < 99).
successfully factorized vanHeukelum/cage3 (10/10 configurations)
successfully factorized vanHeukelum/cage4 (10/10 configurations)
successfully factorized vanHeukelum/cage5 (10/10 configurations)
successfully factorized vanHeukelum/cage6 (10/10 configurations)
52 of 88 matrices are nonsingular and timed.
Solves rejected by the correctness gate (per configuration):
  UMFPACK        0
  KLU            0
  PureKLU        0
  PureUMFPACK    0
  SupernodalLU   1
  Pardiso        1
  Sparspak       23
  ParU           0
  SupernodalLU (matching) 0
  Pardiso (iparm[8] = 4) 0
```





The summary above counts the matrices timed and the rejections for each
configuration. A timing requires a non-failure return code and a relative residual
below `1e-6` or within a factor of ten of the dense reference residual.
Rejected solves have `NaN` times. Each mean below uses only the accepted
times for that configuration, so the sets of matrices can differ.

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
⌃ [7ed4a6bd] LinearSolve v5.26.0
  [b51810bb] MatrixDepot v1.1.3
  [46dd5b70] Pardiso v1.1.2
  [91a5bcdd] Plots v1.41.11
  [b7e1f0a2] PureUMFPACK v1.2.1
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
  [b7e1f0a2] PureUMFPACK v1.2.1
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

