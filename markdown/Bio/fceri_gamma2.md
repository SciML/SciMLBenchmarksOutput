---
author: "Torkel Loman"
title: "FcεRI Signaling (fceri_gamma2) Work-Precision Diagrams"
---


The following benchmark is of 3744 ODEs with 58276 terms that describe a stiff
chemical reaction network - the largest network in this folder. This fceri_gamma2 model was used as a benchmark model in [Gupta et
al.](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6013266/). It describes high-affinity human IgE receptor signalling [Faeder et
al.](https://www.jimmunol.org/content/170/7/3769.long). We use
[`ReactionNetworkImporters`](https://github.com/isaacsas/ReactionNetworkImporters.jl)
to load the BioNetGen model files as a
[Catalyst](https://github.com/SciML/Catalyst.jl) model, and then use
[ModelingToolkit](https://github.com/SciML/ModelingToolkit.jl) to convert the
Catalyst network model to ODEs.

```julia
using DiffEqBase, OrdinaryDiffEq, Catalyst, ReactionNetworkImporters,
      Sundials, Plots, DiffEqDevTools, ODEInterface, ODEInterfaceDiffEq,
      LSODA, TimerOutputs, LinearAlgebra, ModelingToolkit, BenchmarkTools,
      LinearSolve, RecursiveFactorization
using OrdinaryDiffEqAdamsBashforthMoulton, OrdinaryDiffEqBDF, OrdinaryDiffEqSDIRK, OrdinaryDiffEqVerner, OrdinaryDiffEqLowOrderRK

gr()
const to = TimerOutput()
tf = 150.0

# generate ModelingToolkit ODEs
@timeit to "Parse Network" prnbng = loadrxnetwork(BNGNetwork(), joinpath(@__DIR__, "Models/fceri_gamma2.net"))
show(to)
rn = complete(prnbng)
obs = [eq.lhs for eq in observed(rn)]

@timeit to "Create ODESys" osys = complete(Catalyst.ode_model(rn))
show(to)

tspan = (0.0, tf)
@timeit to "ODEProb SparseJac" sparsejacprob = ODEProblem{true, SciMLBase.FullSpecialize}(
    osys, Float64[], tspan, Float64[], jac = true, sparse = true)
show(to)
@timeit to "ODEProb No Jac" oprob = ODEProblem{true, SciMLBase.FullSpecialize}(
    osys, Float64[], tspan, Float64[])
show(to)
oprob_sparse = ODEProblem{true, SciMLBase.FullSpecialize}(
    osys, Float64[], tspan, Float64[]; sparse = true);
```

```
Scanning blocks...done
Parsing parameters...done
Creating parameters...done
Parsing species...done
Creating variables...done
Setting up expression bindings...done
Parsing groups...done
Parsing functions...done
Parsing and adding reactions...done
───────────────────────────────────────────────────────────────────────────
────────────────────
                                      Time                             Allo
cations
                        ────────────────────────────────    ───────────────
───────────────────
   Tot / % measured:             14.7s / 88.4%                       4.16Gi
B / 95.4%
 ─────────────────────  ────────────────────────────────    ───────────────
───────────────────
 Section        ncalls    time    %tot     avg                alloc    %tot
      avg
───────────────────────────────────────────────────────────────────────────
────────────────────
 Parse Network       1   13.0s  100.0%   13.0s  ████████    3.97GiB  100.0%
  3.97GiB  ████████
───────────────────────────────────────────────────────────────────────────
────────────────────
───────────────────────────────────────────────────────────────────────────
────────────────────
                                      Time                             Allo
cations
                        ────────────────────────────────    ───────────────
───────────────────
   Tot / % measured:             30.0s / 82.3%                       11.1Gi
B / 83.6%
 ─────────────────────  ────────────────────────────────    ───────────────
───────────────────
 Section        ncalls    time    %tot     avg                alloc    %tot
      avg
───────────────────────────────────────────────────────────────────────────
────────────────────
 Parse Network       1   13.0s   52.7%   13.0s  ████▎       3.97GiB   42.7%
  3.97GiB  ███▍
 Create ODESys       1   11.7s   47.3%   11.7s  ███▊        5.33GiB   57.3%
  5.33GiB  ████▋
───────────────────────────────────────────────────────────────────────────
────────────────────
───────────────────────────────────────────────────────────────────────────
────────────────────────
                                          Time                             
Allocations
                            ────────────────────────────────    ───────────
───────────────────────
     Tot / % measured:                277s / 98.1%                       74
.7GiB / 97.6%
 ─────────────────────────  ────────────────────────────────    ───────────
───────────────────────
 Section            ncalls    time    %tot     avg                alloc    
%tot      avg
───────────────────────────────────────────────────────────────────────────
────────────────────────
 ODEProb SparseJac       1    247s   90.9%    247s  ███████▎    63.6GiB   8
7.2%  63.6GiB  ███████
 Parse Network           1   13.0s    4.8%   13.0s  ▍           3.97GiB    
5.4%  3.97GiB  ▍
 Create ODESys           1   11.7s    4.3%   11.7s  ▍           5.33GiB    
7.3%  5.33GiB  ▋
───────────────────────────────────────────────────────────────────────────
────────────────────────
───────────────────────────────────────────────────────────────────────────
────────────────────────
                                          Time                             
Allocations
                            ────────────────────────────────    ───────────
───────────────────────
     Tot / % measured:                286s / 98.1%                       76
.5GiB / 97.6%
 ─────────────────────────  ────────────────────────────────    ───────────
───────────────────────
 Section            ncalls    time    %tot     avg                alloc    
%tot      avg
───────────────────────────────────────────────────────────────────────────
────────────────────────
 ODEProb SparseJac       1    247s   87.8%    247s  ███████     63.6GiB   8
5.1%  63.6GiB  ██████▊
 Parse Network           1   13.0s    4.6%   13.0s  ▍           3.97GiB    
5.3%  3.97GiB  ▍
 Create ODESys           1   11.7s    4.2%   11.7s  ▍           5.33GiB    
7.1%  5.33GiB  ▋
 ODEProb No Jac          1   9.51s    3.4%   9.51s  ▎           1.81GiB    
2.4%  1.81GiB  ▎
───────────────────────────────────────────────────────────────────────────
────────────────────────
```





Each diagram is followed by a summary computed from its runs. It lists the tolerances at which a method produced no finite error and time (the solve failed, timed out or diverged), the smallest error each method reached, and each method's unbeaten runs with their errors and times. A run is beaten when another run on the same diagram is at least as accurate, comparing errors as printed to 3 significant digits, and more than 1.2× faster; the factor keeps timing noise from deciding a comparison, so two methods within it of each other both keep their runs. In the smallest-error list, ≈ marks an error within 1.2× of the one listed before it and < one further away.

```julia
function wp_verdict(wp; estimate = wp.error_estimate, margin = 1.2)
    fmt(x) = string(round(x; sigdigits = 3))
    println("Summary computed from the $estimate errors and times above:")
    if !all(w -> hasproperty(w.errors, estimate), wp.wps)
        println("  No $estimate errors were recorded, so nothing is compared.")
        return nothing
    end
    runs = map(wp.wps) do w
        errors = getproperty(w.errors, estimate)
        bad = [i for i in eachindex(w.times) if !(isfinite(errors[i]) && isfinite(w.times[i]))]
        good = setdiff(eachindex(w.times), bad)
        steps = w.dts === nothing ? ("abstol", w.abstols) : ("dt", w.dts)
        (; name = w.name, errors = errors[good], times = w.times[good], bad = steps[2][bad], label = steps[1])
    end
    allunique(r.name for r in runs) ||
        println("  Note: several setups share a legend name, so their lines below cannot be told apart.")
    failed = [r for r in runs if !isempty(r.bad)]
    println(
        "  Runs without a finite error and time (failed, timed out or diverged): ",
        isempty(failed) ? "none" :
            join(("$(r.name) at $(r.label) $(join(fmt.(r.bad), ", "))" for r in failed), "; ")
    )
    ok = [r for r in runs if !isempty(r.errors)]
    if length(ok) < 2
        who = isempty(ok) ? "No method" : "Only $(only(ok).name)"
        println("  $who produced a usable run, so nothing is compared.")
        return nothing
    end
    best = sort!([(r.name, minimum(r.errors)) for r in ok]; by = last)
    parts = String[]
    for (i, (name, e)) in enumerate(best)
        i > 1 && push!(parts, e <= margin * best[i - 1][2] ? "≈" : "<")
        push!(parts, "$name ($(fmt(e)))")
    end
    println("  Smallest error reached, most accurate first: ", join(parts, " "))
    points = [(e, t) for r in ok for (e, t) in zip(r.errors, r.times)]
    shown(x) = round(x; sigdigits = 3)
    beaten(e, t) = any(p -> shown(p[1]) <= shown(e) && margin * p[2] < t, points)
    front = map(ok) do r
        kept = sort!([(e, t) for (e, t) in zip(r.errors, r.times) if !beaten(e, t)]; by = first)
        (; r.name, kept, n = length(r.errors))
    end
    sort!(front; by = f -> isempty(f.kept) ? Inf : first(f.kept[1]))
    println(
        "  Unbeaten runs by method, as error (time); a run is beaten when another run",
        " is at least as accurate (as printed) and more than $(margin)x faster:"
    )
    for f in front
        runs_of = "of $(f.n) usable $(f.n == 1 ? "run" : "runs")"
        println(
            "    $(f.name): ",
            isempty(f.kept) ? "none $runs_of (every run is beaten)" :
                "$(length(f.kept)) $runs_of: " * join(("$(fmt(e)) ($(fmt(t)) s)" for (e, t) in f.kept), ", ")
        )
    end
    return nothing
end
```

```
wp_verdict (generic function with 1 method)
```



```julia
@show numspecies(rn) # Number of ODEs
@show numreactions(rn) # Approx. number of terms in the ODE
@show length(parameters(rn)); # Number of Parameters
```

```
numspecies(rn) = 3744
numreactions(rn) = 58276
length(parameters(rn)) = 26
```





## Time ODE derivative function compilation

We first force compilation by evaluating these functions one time.

```julia
u = oprob.u0
du = copy(u)
p = oprob.p
@timeit to "ODE rhs Eval1" sparsejacprob.f(du, u, p, 0.0)
sparsejacprob.f(du, u, p, 0.0)
```

```
3744-element Vector{Float64}:
   -6.376571413863561
 -560.0
    0.0
 -566.3765714138635
    6.376571413863561
  560.0
    0.0
    0.0
    0.0
    0.0
    ⋮
    0.0
    0.0
    0.0
    0.0
    0.0
    0.0
    0.0
    0.0
    0.0
```





We also time the ODE rhs function with BenchmarkTools as it is more accurate
given how fast evaluating `f` is:

```julia
@btime sparsejacprob.f($du, $u, $p, 0.0)
```

```
58.812 μs (2 allocations: 368 bytes)
3744-element Vector{Float64}:
   -6.376571413863561
 -560.0
    0.0
 -566.3765714138635
    6.376571413863561
  560.0
    0.0
    0.0
    0.0
    0.0
    ⋮
    0.0
    0.0
    0.0
    0.0
    0.0
    0.0
    0.0
    0.0
    0.0
```





## Picture of the solution

```julia
sol = solve(oprob, CVODE_BDF(), saveat = tf/1000.0, reltol = 1e-5, abstol = 1e-5)
plot(sol; idxs = obs, legend = false, fmt = :png)
```

![](figures/fceri_gamma2_6_1.png)



For these benchmarks we will be using the time-series error with these saving
points.

## Generate Test Solution

```julia
@time sol = solve(sparsejacprob, CVODE_BDF(linear_solver = :GMRES), reltol = 1e-15, abstol = 1e-15)
test_sol = TestSolution(sol);
```

```
52.992368 seconds (25.48 M allocations: 1.540 GiB, 1.52% gc time, 89.76% c
ompilation time)
```





## Setups

#### Sets plotting defaults

```julia
default(legendfontsize = 7, framestyle = :box, gridalpha = 0.3, gridlinewidth = 2.5)
```




#### Declare pre-conditioners

```julia
using IncompleteLU, LinearAlgebra

# Reuse the in-place Jacobian for setup and preconditioner updates.
jaccache = similar(sparsejacprob.f.jac_prototype)
sparsejacprob.f.jac(jaccache, oprob.u0, oprob.p, 0.0)
W = I - 1.0*jaccache
prectmp = ilu(W, τ = 50.0)
preccache = Ref(prectmp)

const τ1 = 5
function psetupilu(p, t, u, du, jok, jcurPtr, gamma)
    if !jok
        sparsejacprob.f.jac(jaccache, u, p, t)
        jcurPtr[] = true

        # W = I - gamma*J
        @. W = -gamma*jaccache
        idxs = diagind(W)
        @. @view(W[idxs]) = @view(W[idxs]) + 1

        # Build preconditioner on W
        preccache[] = ilu(W, τ = τ1)
    end
end
function precilu(z, r, p, t, y, fy, gamma, delta, lr)
    ldiv!(z, preccache[], r)
end

const τ2 = 5
function incompletelu(A, p)
    Pl = ilu(convert(AbstractMatrix, A); τ = τ2)
    return Pl, I
end;
```




#### Sets tolerances

```julia
abstols = 1.0 ./ 10.0 .^ (5:7)
reltols = 1.0 ./ 10.0 .^ (5:7);
```




Note on cost: every work-precision point costs at least three solves (one for
the error, one to warm up, one that is timed; only solves faster than 2 s are
repeated up to `numruns` times). The tolerance grid was cut from four points
(`1e-5 … 1e-8`) to three, `saveat` was relaxed from `tf/10000` to `tf/1000`, and
some methods are timed once in the isolation section below instead of being
swept across every tolerance.

## Work-Precision Diagrams (CVODE and lsoda solvers)

#### Declare solvers

`lsoda` and the default (dense direct) `CVODE_BDF` are not in this suite; both
are timed once in the isolation section below.

```julia
setups = [
    Dict(:alg=>CVODE_BDF(linear_solver = :LapackDense), :prob_choice => 1),
    Dict(:alg=>CVODE_BDF(linear_solver = :GMRES), :prob_choice => 1),
    Dict(
        :alg=>CVODE_BDF(linear_solver = :GMRES, prec = precilu, psetup = psetupilu, prec_side = 1),
        :prob_choice => 2),
    Dict(:alg=>CVODE_BDF(linear_solver = :KLU), :prob_choice => 3)
];
```




#### Plot Work-Precision Diagram

```julia
wp = WorkPrecisionSet(
    [oprob, oprob_sparse, sparsejacprob], abstols, reltols, setups; error_estimate = :l2,
    saveat = tf/1000.0, appxsol = [test_sol, test_sol, test_sol], maxiters = Int(1e6), numruns = 10)

names = ["CVODE_BDF (LapackDense)" "CVODE_BDF (GMRES)" "CVODE_BDF (GMRES, iLU)" "CVODE_BDF (KLU, sparse jac)"]
plot(wp; label = names)
```

![](figures/fceri_gamma2_12_1.png)

```julia
foreach((w, n) -> w.name = n, wp.wps, names)
wp_verdict(wp)
```

```
Summary computed from the l2 errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: CVODE_BDF (LapackDense) (3.5e-6) < CVODE_BDF (KLU, sparse jac) (6.49e-6) < CVODE_BDF (GMRES, iLU) (9.95e-6) < CVODE_BDF (GMRES) (3.22e-5)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    CVODE_BDF (LapackDense): 1 of 3 usable runs: 3.5e-6 (10.7 s)
    CVODE_BDF (GMRES, iLU): 2 of 3 usable runs: 9.95e-6 (0.147 s), 0.000501 (0.0673 s)
    CVODE_BDF (GMRES): none of 3 usable runs (every run is beaten)
    CVODE_BDF (KLU, sparse jac): none of 3 usable runs (every run is beaten)
```





## Work-Precision Diagrams (various Julia solvers)

#### Declare solvers (using default linear solver)

```julia
setups = [
    Dict(:alg=>QNDF(autodiff = AutoFiniteDiff())),
    Dict(:alg=>FBDF(autodiff = AutoFiniteDiff())),
    Dict(:alg=>NordsieckBDF(autodiff = AutoFiniteDiff())),
    Dict(:alg=>KenCarp4(autodiff = AutoFiniteDiff()))
];
```




#### Plot Work-Precision Diagram (using default linear solver)

```julia
wp = WorkPrecisionSet(oprob, abstols, reltols, setups; error_estimate = :l2,
    saveat = tf/1000.0, appxsol = test_sol, maxiters = Int(1e6), numruns = 10)

names = ["QNDF" "FBDF" "NordsieckBDF" "KenCarp4"]
plot(wp; label = names)
```

![](figures/fceri_gamma2_15_1.png)

```julia
foreach((w, n) -> w.name = n, wp.wps, names)
wp_verdict(wp)
```

```
Summary computed from the l2 errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: NordsieckBDF (7.1e-7) < KenCarp4 (9.59e-7) < FBDF (1.15e-6) < QNDF (1.88e-6)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    NordsieckBDF: 2 of 3 usable runs: 7.1e-7 (8.27 s), 0.000171 (4.79 s)
    KenCarp4: 3 of 3 usable runs: 9.59e-7 (9.56 s), 4.47e-6 (7.86 s), 1.81e-5 (6.7 s)
    FBDF: 3 of 3 usable runs: 1.15e-6 (8.36 s), 1.68e-5 (7.16 s), 3.01e-5 (6.42 s)
    QNDF: 3 of 3 usable runs: 1.88e-6 (7.03 s), 1.37e-5 (6.0 s), 9.5e-5 (5.05 s)
```





#### Declare solvers (using GMRES linear solver)

```julia
setups = [
    Dict(:alg=>QNDF(linsolve = KrylovJL_GMRES(), autodiff = AutoFiniteDiff())),
    Dict(:alg=>FBDF(linsolve = KrylovJL_GMRES(), autodiff = AutoFiniteDiff())),
    Dict(:alg=>NordsieckBDF(linsolve = KrylovJL_GMRES(), autodiff = AutoFiniteDiff())),
    Dict(:alg=>KenCarp4(linsolve = KrylovJL_GMRES(), autodiff = AutoFiniteDiff()))
];
```




#### Plot Work-Precision Diagram (using GMRES linear solver)

```julia
wp = WorkPrecisionSet(oprob, abstols, reltols, setups; error_estimate = :l2,
    saveat = tf/1000.0, appxsol = test_sol, maxiters = Int(1e6), numruns = 10)

names = ["QNDF (GMRES)" "FBDF (GMRES)" "NordsieckBDF (GMRES)" "KenCarp4 (GMRES)"]
plot(wp; label = names)
```

![](figures/fceri_gamma2_18_1.png)

```julia
foreach((w, n) -> w.name = n, wp.wps, names)
wp_verdict(wp)
```

```
Summary computed from the l2 errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: KenCarp4 (GMRES) (9.59e-7) ≈ QNDF (GMRES) (1.05e-6) ≈ NordsieckBDF (GMRES) (1.25e-6) < FBDF (GMRES) (1.72e-6)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    KenCarp4 (GMRES): 1 of 3 usable runs: 9.59e-7 (10.5 s)
    QNDF (GMRES): 3 of 3 usable runs: 1.05e-6 (1.91 s), 5.37e-6 (1.35 s), 8.42e-5 (0.96 s)
    NordsieckBDF (GMRES): 3 of 3 usable runs: 1.25e-6 (2.18 s), 6.47e-6 (1.37 s), 9.56e-5 (0.944 s)
    FBDF (GMRES): 2 of 3 usable runs: 1.72e-6 (1.5 s), 2.3e-5 (1.07 s)
```





#### Declare solvers (using GMRES linear solver, with pre-conditioner)

```julia
setups = [
    Dict(:alg=>QNDF(linsolve = KrylovJL_GMRES(; precs = incompletelu), autodiff = AutoFiniteDiff(), concrete_jac = true)),
    Dict(:alg=>FBDF(linsolve = KrylovJL_GMRES(; precs = incompletelu), autodiff = AutoFiniteDiff(), concrete_jac = true)),
    Dict(:alg=>NordsieckBDF(linsolve = KrylovJL_GMRES(; precs = incompletelu), autodiff = AutoFiniteDiff(), concrete_jac = true)),
    Dict(:alg=>KenCarp4(
        linsolve = KrylovJL_GMRES(; precs = incompletelu), autodiff = AutoFiniteDiff(), concrete_jac = true))
];
```




#### Plot Work-Precision Diagram (using GMRES linear solver, with pre-conditioner)

```julia
wp = WorkPrecisionSet(sparsejacprob, abstols, reltols, setups; error_estimate = :l2,
    saveat = tf/1000.0, appxsol = test_sol, maxiters = Int(1e6), numruns = 10)

names = ["QNDF (GMRES, iLU)" "FBDF (GMRES, iLU)" "NordsieckBDF (GMRES, iLU)" "KenCarp4 (GMRES, iLU)"]
plot(wp; label = names)
```

![](figures/fceri_gamma2_21_1.png)

```julia
foreach((w, n) -> w.name = n, wp.wps, names)
wp_verdict(wp)
```

```
Summary computed from the l2 errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: FBDF (GMRES, iLU) (2.58e-7) < NordsieckBDF (GMRES, iLU) (9.49e-7) ≈ QNDF (GMRES, iLU) (1.01e-6) ≈ KenCarp4 (GMRES, iLU) (1.04e-6)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    FBDF (GMRES, iLU): 3 of 3 usable runs: 2.58e-7 (0.202 s), 1.78e-6 (0.207 s), 6.84e-5 (0.164 s)
    NordsieckBDF (GMRES, iLU): 3 of 3 usable runs: 9.49e-7 (0.185 s), 6.6e-6 (0.173 s), 9.03e-5 (0.141 s)
    QNDF (GMRES, iLU): 3 of 3 usable runs: 1.01e-6 (0.182 s), 7.98e-6 (0.16 s), 9.11e-5 (0.163 s)
    KenCarp4 (GMRES, iLU): none of 3 usable runs (every run is beaten)
```





#### Declare solvers (using sparse Jacobian)

We designate the solvers we wish to use.

```julia
setups = [
    Dict(:alg=>QNDF(linsolve = KLUFactorization(), autodiff = AutoFiniteDiff())),
    Dict(:alg=>FBDF(linsolve = KLUFactorization(), autodiff = AutoFiniteDiff())),
    Dict(:alg=>NordsieckBDF(linsolve = KLUFactorization(), autodiff = AutoFiniteDiff())),
    Dict(:alg=>KenCarp4(linsolve = KLUFactorization(), autodiff = AutoFiniteDiff()))
];
```




#### Plot Work-Precision Diagram (using sparse Jacobian)

Finally, we generate a work-precision diagram for the selection of solvers.

```julia
wp = WorkPrecisionSet(sparsejacprob, abstols, reltols, setups; error_estimate = :l2,
    saveat = tf/1000.0, appxsol = test_sol, maxiters = Int(1e6), numruns = 10)

names = ["QNDF (KLU, sparse jac)" "FBDF (KLU, sparse jac)" "NordsieckBDF (KLU, sparse jac)" "KenCarp4 (KLU, sparse jac)"]
plot(wp; label = names)
```

![](figures/fceri_gamma2_24_1.png)

```julia
foreach((w, n) -> w.name = n, wp.wps, names)
wp_verdict(wp)
```

```
Summary computed from the l2 errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: KenCarp4 (KLU, sparse jac) (9.59e-7) < FBDF (KLU, sparse jac) (1.16e-6) < NordsieckBDF (KLU, sparse jac) (1.4e-6) ≈ QNDF (KLU, sparse jac) (1.4e-6)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    KenCarp4 (KLU, sparse jac): 3 of 3 usable runs: 9.59e-7 (22.0 s), 4.47e-6 (20.6 s), 1.81e-5 (17.0 s)
    NordsieckBDF (KLU, sparse jac): 2 of 3 usable runs: 1.4e-6 (23.9 s), 0.000171 (16.5 s)
    QNDF (KLU, sparse jac): 3 of 3 usable runs: 1.4e-6 (23.9 s), 1.26e-5 (19.3 s), 0.000111 (15.6 s)
    FBDF (KLU, sparse jac): none of 3 usable runs (every run is beaten)
```





## Methods timed in isolation (capped)

`lsoda`, the dense direct `CVODE_BDF` and `TRBDF2` (KLU) are not part of the
work-precision diagrams above. Each is solved once, at a fixed tolerance, next
to the `CVODE_BDF` GMRES + incomplete LU reference. Every solve except `lsoda`,
which does not support callbacks, is stopped by a wall-clock cap; a solve that
hits the cap is a lower bound, labelled `(>cap)`, and the summary below the
chart prints its time and ratio with ≥.

```julia
const _loser_tol = 1e-6
const _loser_cap = 300.0   # seconds of wall clock per isolated solve

loser_labels = String[]
loser_elapsed = Float64[]
loser_retcodes = Any[]
loser_capped = Bool[]

# LSODA.jl does not support callbacks, so `lsoda` is the one entry that has to
# run to completion; everything else is stopped by the wall-clock callback.
function _time_loser!(label, prob, alg; cap = true)
    println("--- $label ---")
    tstart = time()
    kw = if cap
        capcb = DiscreteCallback(
            (u, t, integrator) -> time() - tstart > _loser_cap,
            integrator -> terminate!(integrator); save_positions = (false, false))
        (; callback = capcb)
    else
        (;)
    end
    t = @elapsed sol = solve(prob, alg; abstol = _loser_tol, reltol = _loser_tol,
        maxiters = Int(1e6), save_everystep = false, kw...)
    hit_cap = cap && t >= _loser_cap
    @show sol.retcode
    println("elapsed = ", t, " s", hit_cap ? " (hit the $(_loser_cap) s cap)" : "")
    push!(loser_labels, hit_cap ? label * " (>cap)" : label)
    push!(loser_elapsed, t)
    push!(loser_retcodes, sol.retcode)
    push!(loser_capped, hit_cap)
    return sol
end

# Competitive reference (preconditioned Krylov CVODE)
_time_loser!("CVODE_BDF GMRES+iLU (reference)", oprob_sparse,
    CVODE_BDF(linear_solver = :GMRES, prec = precilu, psetup = psetupilu, prec_side = 1))

# Dense direct solves
_time_loser!("lsoda", oprob, lsoda(); cap = false)
_time_loser!("CVODE_BDF (dense)", oprob, CVODE_BDF())

_time_loser!("TRBDF2 (KLU, sparse jac)", sparsejacprob,
    TRBDF2(linsolve = KLUFactorization(), autodiff = AutoFiniteDiff()))
```

```
--- CVODE_BDF GMRES+iLU (reference) ---
sol.retcode = SciMLBase.ReturnCode.Success
elapsed = 0.553496632 s
--- lsoda ---
sol.retcode = SciMLBase.ReturnCode.Success
elapsed = 335.697361607 s
--- CVODE_BDF (dense) ---
sol.retcode = SciMLBase.ReturnCode.Terminated
elapsed = 307.135745511 s (hit the 300.0 s cap)
--- TRBDF2 (KLU, sparse jac) ---
sol.retcode = SciMLBase.ReturnCode.Success
elapsed = 70.728781108 s
retcode: Success
Interpolation: 1st order linear
t: 2-element Vector{Float64}:
   0.0
 150.0
u: 2-element Vector{Vector{Float64}}:
 [6000.0, 28.0, 400.0, 400.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0  …  0.0, 0.0, 0.
0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
 [5801.866727092474, 4.725742505234095, 282.2499604588429, 3.75080132760329
65, 0.06094070526783917, 0.044313541823646704, 0.0007199792129283032, 123.3
7779361668146, 1.5841617436999789, 0.008779928720564082  …  0.1111548373328
653, 0.0009650481538352046, 0.01991743907826512, 1.0954003933591117, 2.4218
686853779523e-6, 2.1077233803550235e-6, 0.0004893685873482326, 7.1532925034
88712e-6, 0.007209793268933075, 1.3601527782446157]
```



```julia
ref_t = loser_elapsed[1]
bar(loser_labels, loser_elapsed ./ ref_t; xrotation = 20, legend = false,
    ylabel = "wall time / (CVODE_BDF GMRES+iLU reference)",
    title = "fceri_gamma2 isolation (tol=$_loser_tol, one solve each)",
    size = (900, 500), left_margin = 5Plots.mm, bottom_margin = 15Plots.mm)
```

![](figures/fceri_gamma2_27_1.png)

```julia
ref = loser_elapsed[1]
println("Summary computed from the timings above (tolerance $_loser_tol, one solve each, $(_loser_cap) s cap):")
loser_capped[1] && println("  The reference hit the cap, so no ratios are reported.")
for (label, t, rc, capped) in zip(loser_labels, loser_elapsed, loser_retcodes, loser_capped)
    bound = capped ? "≥ " : ""
    ratio = loser_capped[1] ? "" : ", $(bound)$(round(t / ref; sigdigits = 3))x the reference"
    println("  $label: $(bound)$(round(t; sigdigits = 3)) s$ratio, retcode $rc")
end
```

```
Summary computed from the timings above (tolerance 1.0e-6, one solve each, 300.0 s cap):
  CVODE_BDF GMRES+iLU (reference): 0.553 s, 1.0x the reference, retcode Success
  lsoda: 336.0 s, 607.0x the reference, retcode Success
  CVODE_BDF (dense) (>cap): ≥ 307.0 s, ≥ 555.0x the reference, retcode Terminated
  TRBDF2 (KLU, sparse jac): 70.7 s, 128.0x the reference, retcode Success
```





## Explicit Work-Precision Diagram

Benchmarks for explicit solvers.

#### Declare solvers

We designate the solvers we wish to use; this also includes `CVODE_Adams`.

```julia
setups = [
    Dict(:alg=>CVODE_Adams()),
    Dict(:alg=>Tsit5()),
    Dict(:alg=>BS5()),
    Dict(:alg=>VCABM()),
    Dict(:alg=>Vern6()),
    Dict(:alg=>Vern9())
];
```




`Vern7` and `Vern8` are not in this panel.

#### Plot Work-Precision Diagram

```julia
wp = WorkPrecisionSet(oprob, abstols, reltols, setups; error_estimate = :l2,
    saveat = tf/1000.0, appxsol = test_sol, maxiters = Int(1e6), numruns = 10)

names = ["CVODE_Adams" "Tsit5" "BS5" "VCABM" "Vern6" "Vern9"]
plot(wp; label = names)
```

![](figures/fceri_gamma2_30_1.png)

```julia
foreach((w, n) -> w.name = n, wp.wps, names)
wp_verdict(wp)
```

```
Summary computed from the l2 errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: Vern9 (1.06e-9) < Tsit5 (1.91e-8) < Vern6 (8.64e-8) < VCABM (1.92e-7) < BS5 (3.16e-7) < CVODE_Adams (2.07e-5)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    Vern9: 2 of 3 usable runs: 1.06e-9 (46.6 s), 1.06e-8 (47.7 s)
    Tsit5: 3 of 3 usable runs: 1.91e-8 (23.3 s), 1.91e-7 (22.4 s), 1.91e-6 (22.2 s)
    Vern6: 3 of 3 usable runs: 8.64e-8 (22.2 s), 8.63e-7 (20.9 s), 8.63e-6 (21.8 s)
    VCABM: 3 of 3 usable runs: 1.92e-7 (21.2 s), 2.14e-6 (22.4 s), 1.83e-5 (20.9 s)
    BS5: 3 of 3 usable runs: 3.16e-7 (22.9 s), 3.17e-6 (23.2 s), 3.17e-5 (23.3 s)
    CVODE_Adams: none of 3 usable runs (every run is beaten)
```





## Summary of results

Finally, we compute a single diagram comparing the various solvers used.

#### Declare solvers

We designate the solvers we wish to compare.

```julia
setups = [
    Dict(:alg=>CVODE_BDF(linear_solver = :GMRES), :prob_choice => 1),
    Dict(
        :alg=>CVODE_BDF(linear_solver = :GMRES, prec = precilu, psetup = psetupilu, prec_side = 1),
        :prob_choice => 2),
    Dict(
        :alg=>QNDF(linsolve = KrylovJL_GMRES(; precs = incompletelu), autodiff = AutoFiniteDiff(), concrete_jac = true),
        :prob_choice => 3),
    Dict(
        :alg=>FBDF(linsolve = KrylovJL_GMRES(; precs = incompletelu), autodiff = AutoFiniteDiff(), concrete_jac = true),
        :prob_choice => 3),
    Dict(
        :alg=>NordsieckBDF(linsolve = KrylovJL_GMRES(; precs = incompletelu), autodiff = AutoFiniteDiff(), concrete_jac = true),
        :prob_choice => 3),
    Dict(:alg=>Tsit5())
];
```




#### Plot Work-Precision Diagram

For these, we generate a work-precision diagram for the selection of solvers.

```julia
wp = WorkPrecisionSet(
    [oprob, oprob_sparse, sparsejacprob], abstols, reltols, setups; error_estimate = :l2,
    saveat = tf/1000.0, appxsol = [test_sol, test_sol, test_sol], maxiters = Int(1e6), numruns = 200)

names = ["CVODE_BDF (GMRES)" "CVODE_BDF (GMRES, iLU)" "QNDF (GMRES, iLU)" "FBDF (GMRES, iLU)" "NordsieckBDF (GMRES, iLU)" "Tsit5"]
colors = [:darkgreen :green :deepskyblue1 :dodgerblue2 :mediumorchid :orchid2]
markershapes = [:rect :octagon :hexagon :rtriangle :diamond :ltriangle]
plot(wp; label = names, left_margin = 10Plots.mm, right_margin = 10Plots.mm,
    xticks = [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
    yticks = [1e-1, 1e0, 1e1, 1e2], color = colors, markershape = markershapes,
    legendfontsize = 15, tickfontsize = 15, guidefontsize = 15, legend = :topright,
    lw = 20, la = 0.8, markersize = 20, markerstrokealpha = 1.0,
    markerstrokewidth = 1.5, gridalpha = 0.3, gridlinewidth = 7.5, size = (1100, 1000))
```

![](figures/fceri_gamma2_33_1.png)

```julia
foreach((w, n) -> w.name = n, wp.wps, names)
wp_verdict(wp)
```

```
Summary computed from the l2 errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: Tsit5 (1.91e-8) < FBDF (GMRES, iLU) (2.58e-7) < NordsieckBDF (GMRES, iLU) (9.49e-7) ≈ QNDF (GMRES, iLU) (1.01e-6) < CVODE_BDF (GMRES, iLU) (9.95e-6) < CVODE_BDF (GMRES) (3.22e-5)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    Tsit5: 2 of 3 usable runs: 1.91e-8 (22.5 s), 1.91e-7 (21.6 s)
    FBDF (GMRES, iLU): 3 of 3 usable runs: 2.58e-7 (0.201 s), 1.78e-6 (0.198 s), 6.84e-5 (0.164 s)
    NordsieckBDF (GMRES, iLU): 3 of 3 usable runs: 9.49e-7 (0.184 s), 6.6e-6 (0.166 s), 9.03e-5 (0.14 s)
    QNDF (GMRES, iLU): 3 of 3 usable runs: 1.01e-6 (0.18 s), 7.98e-6 (0.158 s), 9.11e-5 (0.149 s)
    CVODE_BDF (GMRES, iLU): 2 of 3 usable runs: 9.95e-6 (0.14 s), 0.000501 (0.0666 s)
    CVODE_BDF (GMRES): none of 3 usable runs (every run is beaten)
```




## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/Bio","fceri_gamma2.jmd")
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
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/Bio/Project.toml`
⌃ [47edcb42] ADTypes v1.25.0
  [6e4b80f9] BenchmarkTools v1.8.0
⌃ [479239e8] Catalyst v17.2.0
⌃ [d360d2e6] ChainRulesCore v1.27.0
⌃ [2b5f629d] DiffEqBase v7.23.2
⌃ [f3b72e0c] DiffEqDevTools v5.0.0
  [40713840] IncompleteLU v0.2.1
  [033835bb] JLD2 v0.6.8
  [7f56f5a3] LSODA v1.2.0
⌃ [7ed4a6bd] LinearSolve v5.21.0
⌃ [961ee093] ModelingToolkit v11.48.0
  [54ca160b] ODEInterface v0.5.2
⌃ [09606e27] ODEInterfaceDiffEq v5.5.0
⌃ [1dea7af3] OrdinaryDiffEq v7.8.2
⌃ [89bda076] OrdinaryDiffEqAdamsBashforthMoulton v2.2.3
  [6ad6398a] OrdinaryDiffEqBDF v2.8.3
⌃ [bbf590c4] OrdinaryDiffEqCore v4.22.0
⌃ [becaefa8] OrdinaryDiffEqExtrapolation v2.6.5
⌃ [1344f307] OrdinaryDiffEqLowOrderRK v2.2.8
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.7.5
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.9.11
  [358294b1] OrdinaryDiffEqStabilizedRK v2.8.2
⌃ [79d7bb75] OrdinaryDiffEqVerner v2.4.3
  [91a5bcdd] Plots v1.41.11
⌃ [b4db0fb7] ReactionNetworkImporters v1.5.3
  [f2c3362d] RecursiveFactorization v0.2.30
⌃ [31c91b34] SciMLBenchmarks v0.2.2
⌃ [c3572dad] Sundials v6.12.11
  [a759f4b9] TimerOutputs v1.2.3
Info Packages marked with ⌃ have new versions available and may be upgradable.
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/Bio/Manifest.toml`
⌃ [47edcb42] ADTypes v1.25.0
  [14f7f29c] AMD v0.5.4
  [6e696c72] AbstractPlutoDingetjes v1.4.1
  [1520ce14] AbstractTrees v0.4.5
  [7d9f7c33] Accessors v0.1.46
  [79e6a3ab] Adapt v4.8.1
  [66dad0bd] AliasTables v1.1.3
  [ec485272] ArnoldiMethod v0.4.0
  [4fba245c] ArrayInterface v7.31.0
  [4c555306] ArrayLayouts v1.16.2
  [aae01518] BandedMatrices v1.15.0
  [6e4b80f9] BenchmarkTools v1.8.0
  [e2ed5e7c] Bijections v0.2.2
⌃ [b2a6c25c] BinaryHeaps v1.1.0
⌃ [caf10ac8] BipartiteGraphs v0.1.15
  [62783981] BitTwiddlingConvenienceFunctions v0.1.6
  [8e7c35d0] BlockArrays v1.11.0
⌃ [70df07ce] BracketingNonlinearSolve v1.15.0
⌃ [fa961155] CEnum v0.5.0
  [2a0fbf3d] CPUSummary v0.2.7
⌃ [479239e8] Catalyst v17.2.0
⌃ [d360d2e6] ChainRulesCore v1.27.0
  [0b6fb165] ChunkCodecCore v1.0.2
  [4c0bbee4] ChunkCodecLibZlib v1.1.0
  [55437552] ChunkCodecLibZstd v1.0.0
  [fb6a15b2] CloseOpenIntervals v0.1.13
  [35d6a980] ColorSchemes v3.32.0
⌃ [3da002f7] ColorTypes v0.12.5
  [c3611d14] ColorVectorSpace v0.11.3
⌃ [5ae59095] Colors v0.13.4
⌅ [861a8166] Combinatorics v1.0.2
⌃ [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
⌃ [f70d9fcc] CommonWorldInvalidations v1.2.2
  [34da2185] Compat v4.18.1
  [b152e2b5] CompositeTypes v0.1.4
  [a33af91c] CompositionsBase v0.1.2
⌃ [2569d6c7] ConcreteStructs v0.2.8
  [187b0558] ConstructionBase v1.6.1
  [d38c429a] Contour v0.6.3
  [adafc99b] CpuId v0.3.3
  [a8cc5b0e] Crayons v4.2.0
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [8bb1440f] DelimitedFiles v1.9.1
⌃ [2b5f629d] DiffEqBase v7.23.2
⌃ [459566f4] DiffEqCallbacks v4.20.0
⌃ [f3b72e0c] DiffEqDevTools v5.0.0
⌃ [77a26b50] DiffEqNoiseProcess v5.36.6
  [163ba53b] DiffResults v1.1.0
  [b552c78f] DiffRules v1.18.1
  [a0c0ee7d] DifferentiationInterface v0.7.22
⌃ [8d63f2c5] DispatchDoctor v0.4.29
⌃ [31c24e10] Distributions v0.25.136
⌅ [ffbed154] DocStringExtensions v0.9.5
  [5b8099bc] DomainSets v0.8.3
⌃ [7c1d4256] DynamicPolynomials v0.6.8
  [06fc5a27] DynamicQuantities v1.14.0
  [4e289a0a] EnumX v1.0.7
⌃ [f151be2c] EnzymeCore v0.8.29
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [55351af7] ExproniconLite v0.10.16
  [c87230d0] FFMPEG v0.4.6
⌅ [7034ab61] FastBroadcast v1.5.2
  [9aa1b823] FastClosures v0.3.2
⌃ [a4df4552] FastPower v1.5.2
  [5789e2e9] FileIO v1.20.0
  [1a297f60] FillArrays v1.19.0
⌃ [64ca27bc] FindFirstFunctions v3.4.1
⌃ [6a86dc24] FiniteDiff v2.33.0
  [53c48c17] FixedPointNumbers v0.9.4
  [1fa38f19] Format v1.3.7
  [f6369f11] ForwardDiff v1.5.1
  [a85aefff] FunctionMaps v0.1.2
  [069b7b12] FunctionWrappers v1.1.3
⌃ [77dc65aa] FunctionWrappersWrappers v1.13.0
  [46192b85] GPUArraysCore v0.2.2
⌃ [28b8d3ca] GR v0.73.30
  [a0844989] Gamma v1.2.2
  [86223c79] Graphs v1.15.0
  [076d061b] HashArrayMappedTries v0.2.0
⌅ [eafb193a] Highlights v0.5.3
  [3e5b6fbb] HostCPUFeatures v0.1.18
  [34004b35] HypergeometricFunctions v0.3.31
  [615f187c] IfElse v0.1.1
  [3263718b] ImplicitDiscreteSolve v2.3.1
  [40713840] IncompleteLU v0.2.1
  [d25df0c9] Inflate v0.1.5
  [842dd82b] InlineStrings v2.0.1
  [18e54dd8] IntegerMathUtils v0.1.4
  [8197267c] IntervalSets v0.7.15
  [3587e190] InverseFunctions v0.1.18
  [41ab1584] InvertedIndices v1.3.1
  [92d709cd] IrrationalConstants v0.2.7
  [82899510] IteratorInterfaceExtensions v1.0.0
  [033835bb] JLD2 v0.6.8
  [1019f520] JLFzf v0.1.11
  [692b3bcd] JLLWrappers v1.8.0
⌅ [682c06a0] JSON v0.21.4
  [ae98c720] Jieko v0.2.1
⌃ [ccbc3e58] JumpProcesses v10.2.1
⌃ [ba0b0d4f] Krylov v0.10.13
⌃ [2faa5264] LHLFactorization v2.2.3
  [7f56f5a3] LSODA v1.2.0
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.18
  [10f19ff3] LayoutPointers v0.1.17
⌃ [21706172] LazyJLLWrappers v1.2.7
⌃ [87fe0de2] LineSearch v0.1.21
⌃ [7ed4a6bd] LinearSolve v5.21.0
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [bdcacae8] LoopVectorization v0.12.178
  [1914dd2f] MacroTools v0.5.17
  [d125e4d3] ManualMemory v0.1.8
⌃ [a3da1e36] MatchMaker v1.3.3
⌃ [bb5d69b7] MaybeInplace v0.1.8
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
⌃ [961ee093] ModelingToolkit v11.48.0
⌃ [7771a370] ModelingToolkitBase v1.84.0
⌃ [6bb917b9] ModelingToolkitTearing v1.20.10
  [2e0e35c7] Moshi v0.3.13
⌃ [46d2c3a1] MuladdMacro v0.2.7
⌅ [102ac46a] MultivariatePolynomials v0.5.20
  [ffc61752] Mustache v1.1.0
  [d8a4904e] MutableArithmetics v1.9.5
  [77ba4419] NaNMath v1.2.0
⌃ [8913a72c] NonlinearSolve v4.33.0
⌃ [be0214bd] NonlinearSolveBase v2.56.0
⌃ [5959db7a] NonlinearSolveFirstOrder v2.10.0
⌃ [9a2c21bd] NonlinearSolveQuasiNewton v1.16.1
⌃ [26075421] NonlinearSolveSpectralMethods v1.9.0
  [54ca160b] ODEInterface v0.5.2
⌃ [09606e27] ODEInterfaceDiffEq v5.5.0
  [6fe1bfb0] OffsetArrays v1.18.0
⌅ [bac558e1] OrderedCollections v1.8.2
⌃ [1dea7af3] OrdinaryDiffEq v7.8.2
⌃ [89bda076] OrdinaryDiffEqAdamsBashforthMoulton v2.2.3
  [6ad6398a] OrdinaryDiffEqBDF v2.8.3
⌃ [bbf590c4] OrdinaryDiffEqCore v4.22.0
⌃ [50262376] OrdinaryDiffEqDefault v2.6.3
⌃ [4302a76b] OrdinaryDiffEqDifferentiation v3.13.1
⌃ [becaefa8] OrdinaryDiffEqExtrapolation v2.6.5
⌃ [1344f307] OrdinaryDiffEqLowOrderRK v2.2.8
⌃ [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.10.0
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.7.5
⌃ [b4bd8bb3] OrdinaryDiffEqRosenbrockTableaus v2.4.2
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.9.11
  [358294b1] OrdinaryDiffEqStabilizedRK v2.8.2
⌃ [b1df2697] OrdinaryDiffEqTsit5 v2.1.6
⌃ [79d7bb75] OrdinaryDiffEqVerner v2.4.3
  [90014a1f] PDMats v0.11.41
⌅ [d96e819e] Parameters v0.12.3
⌅ [69de0a69] Parsers v2.8.11
  [ccf2f8ad] PlotThemes v3.3.0
⌅ [995b91a9] PlotUtils v1.5.1
  [91a5bcdd] Plots v1.41.11
⌃ [e409e4f3] PoissonRandom v0.4.15
  [f517fe37] Polyester v0.7.19
  [1d0040c9] PolyesterWeave v0.2.2
  [2dfb63ee] PooledArrays v1.4.3
⌃ [d236fae5] PreallocationTools v1.7.2
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [27ebfcd6] Primes v0.5.7
  [43287f4e] PtrArrays v1.4.0
⌃ [0c0d3e7f] PureKLU v1.7.0
⌃ [1fd47b50] QuadGK v2.11.3
⌃ [a3311ec8] ReactantCore v0.1.28
⌃ [b4db0fb7] ReactionNetworkImporters v1.5.3
  [988b38a3] ReadOnlyArrays v0.2.0
  [795d4caa] ReadOnlyDicts v1.0.1
  [3cdcf5f2] RecipesBase v1.4.0
  [01d81517] RecipesPipeline v0.6.12
⌃ [731186ca] RecursiveArrayTools v4.6.2
  [f2c3362d] RecursiveFactorization v0.2.30
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
⌃ [ae5879a3] ResettableStacks v1.4.0
⌃ [9fe22ead] RespecializeParams v1.3.0
  [79098fc4] Rmath v0.9.0
⌃ [47965b36] RootedTrees v2.27.0
⌃ [f2b01f46] Roots v3.0.17
⌃ [7e49a35a] RuntimeGeneratedFunctions v0.5.27
⌃ [9dfe8606] SCCNonlinearSolve v1.16.0
  [94e857df] SIMDTypes v0.1.0
  [476501e8] SLEEFPirates v0.6.46
⌃ [0bca4576] SciMLBase v3.61.1
⌃ [b3e5b1b7] SciMLBenchmarkTools v1.2.0
⌃ [31c91b34] SciMLBenchmarks v0.2.2
⌃ [19f34311] SciMLJacobianOperators v0.1.20
⌃ [a6db7da4] SciMLLogging v2.1.0
⌃ [c0aeaf25] SciMLOperators v1.30.5
⌃ [431bcebd] SciMLPublic v1.3.0
⌃ [53ae85a6] SciMLStructures v1.10.6
  [7e506255] ScopedValues v1.6.2
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [992d4aef] Showoff v1.1.1
⌃ [727e6d20] SimpleNonlinearSolve v2.15.0
  [699a6c99] SimpleTraits v0.9.6
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
⌃ [bd59d7e1] SparseBandedMatrices v1.4.1
⌃ [a57abbd0] SparseColumnPivotedQR v2.2.0
  [0a514795] SparseMatrixColorings v0.4.30
  [276daf66] SpecialFunctions v2.9.2
⌅ [d9f839d0] SpecializedDeepcopy v0.2.2
⌅ [0c0c59c1] StarAlgebras v0.3.1
⌃ [64909d44] StateSelection v1.11.1
⌃ [aedffcd0] Static v1.4.6
  [0d7ed370] StaticArrayInterface v1.10.0
⌃ [90137ffa] StaticArrays v1.9.26
  [1e83bf80] StaticArraysCore v1.4.5
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
  [2913bbd2] StatsBase v0.34.14
  [4c63d2b9] StatsFuns v2.3.1
  [7792a7ef] StrideArraysCore v0.5.9
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
  [09ab397b] StructArrays v0.7.5
⌃ [c3572dad] Sundials v6.12.11
⌃ [2efcf032] SymbolicIndexingInterface v0.3.57
⌃ [19f23fe9] SymbolicLimits v1.2.3
⌃ [d1185830] SymbolicUtils v4.57.2
⌃ [0c5d862f] Symbolics v7.53.4
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [62fd8b95] TensorCore v0.1.1
⌃ [8ea1fca8] TermInterface v2.0.1
  [1c621080] TestItems v1.1.0
⌃ [8290d209] ThreadingUtilities v0.5.7
  [a759f4b9] TimerOutputs v1.2.3
  [d5829a12] TriangularSolve v0.2.6
  [410a4b4d] Tricks v0.1.13
  [781d530d] TruncatedStacktraces v1.4.0
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
  [41fe7b60] Unzip v0.2.0
  [3d5dd08c] VectorizationBase v0.21.74
  [33b4df10] VectorizedRNG v0.2.26
  [d30d5f5c] WeakCacheSets v0.1.1
  [44d3d7a6] Weave v0.10.12
  [ddb6d928] YAML v0.4.18
⌃ [6e34b625] Bzip2_jll v1.0.10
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
⌃ [7746bdde] Glib_jll v2.90.2+0
  [3b182d85] Graphite2_jll v1.3.16+0
  [2e76f6c2] HarfBuzz_jll v100.15002.0+0
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
⌃ [aacddb02] JpegTurbo_jll v3.2.1+0
  [c1c5ebd0] LAME_jll v4.1.0
  [88015f11] LERC_jll v4.3.1
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
  [aae0fff6] LSODA_jll v0.1.3+0
⌅ [e9f186c6] Libffi_jll v3.4.7+0
  [7e76a0d4] Libglvnd_jll v1.7.2+0
⌃ [94ce4f54] Libiconv_jll v1.18.1
  [4b2f31a3] Libmount_jll v2.42.4+0
  [89763e89] Libtiff_jll v4.7.3+0
  [38a345b3] Libuuid_jll v2.42.4+0
  [856f044c] MKL_jll v2025.2.0+0
  [c771fb93] ODEInterface_jll v0.0.2+2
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
  [fb77eaff] Sundials_jll v7.9.0+0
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
  [9abbd945] Profile v1.11.0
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

