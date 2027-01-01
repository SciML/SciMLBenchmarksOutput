---
author: "Luis Munoz Heinen"
title: "Spring-Block PDE Work-Precision Diagrams"
---


This spring-block model with nonlinear (rate-and-state) resistance comes from
[this Julia Discourse thread](https://discourse.julialang.org/t/boundserror-on-odeproblem-accelerated-with-modelingtoolkit-jl).

```julia
using OrdinaryDiffEq, Symbolics, ModelingToolkit, Sundials, LinearSolve, SparseArrays
using OrdinaryDiffEqRosenbrock, OrdinaryDiffEqSDIRK
using NonlinearSolve
using GaussianRandomFields
using StableRNGs
using DiffEqDevTools, RecursiveFactorization
using Plots;
gr()

rng = StableRNG(3); #make the example reproducible
#Function which defines the spatial distribution of Parameters
function get_parameterDistribution(xmin, xmax; l = 6, p = 3)
    #parameters vary from 'xmin' at the center to 'xmax' at the boundaries, over a number of blocks l, with p defining the order of the transition-curve
    x = xmin .* ones(Ny, Nx);
    [x[(l - i + 1):(Ny - (l - i)), (l - i + 1):(Nx - (l - i))] .= (xmax-xmin)*(i-1)^p/(l-1)^p+xmin
     for i in l:-1:1]
    return x
end
#Helper function to convert from vectorized form back to matrix implementation
function vec2matrix(uvec)
    m = zeros(Ny, Nx)
    i = 1
    for x in 1:Nx
        for y in 1:Ny
            m[y, x] = uvec[i]
            i += 1
        end
    end
    return m
end
#Helper function to convert initial conditions from vectorized form back to matrix implementation
function convU0(uvec)
    m = zeros(Ny, Nx, 3)
    m[:, :, 1] = vec2matrix(uvec[1:(Nx * Ny)])
    m[:, :, 2] = vec2matrix(uvec[(Nx * Ny + 1):(2 * Nx * Ny)])
    m[:, :, 3] = vec2matrix(uvec[(2Nx * Ny + 1):(3 * Nx * Ny)])
    return m
end

#Model Parameters---------------------------------------------------------------------------------------------------------------------
#Model size
const Nx = 66;
const Ny = 18;
#block density
const m = 2.5;
#driving speed
const v = 34*1e-3/(365*24*60*60);
#stiffness
const kp = 8.0;
const kc = 44.0;
#resistance (rate and state type)
const v0 = 1e-3;
const σn = [1.8y+46 for y in 1:Ny, x in 1:Nx];
const τ0 = 0.4;
const Dc = get_parameterDistribution(0.004, 1e2*0.004);
const a = 0.015;
const b = get_parameterDistribution(0.02, 0.01);

function f0(du, u, p, t)
    #du+dθ-----------------------------------------------------------------------
    @inbounds for i in 1:Nx, j in 1:Ny

        du[j, i, 1] = @. u[j, i, 2] - v
        du[j, i, 3] = @. 1.0 - u[j, i, 2]*u[j, i, 3]/Dc[j, i]
    end
    #dv--------------------------------------------------------------------------
    #inner blocks
    @inbounds for i in 2:(Nx - 1), j in 2:(Ny - 1)

        du[j, i, 2] = @. 1/m*kc*(u[j, i + 1, 1]+u[j, i - 1, 1]+u[j + 1, i, 1]+u[j - 1, i, 1]-4*u[j, i, 1]) -
                         1/m*kp*u[j, i, 1] -
                         1/m*σn[j, i]*a*asinh(u[j, i, 2]/2/v0*exp((τ0+b[j, i]*log(v0*abs(u[j, i, 3])/Dc[j, i]))/a))
    end
    #left right blocks
    @inbounds for j in 2:(Ny - 1)
        #first col
        du[j, 1, 2] = @. 1/m*kc*(u[j, 2, 1]+u[j + 1, 1, 1]+u[j - 1, 1, 1]-3*u[j, 1, 1]) -
                         1/m*kp*u[j, 1, 1] -
                         1/m*σn[j, 1]*a*asinh(u[j, 1, 2]/2/v0*exp((τ0+b[j, 1]*log(v0*abs(u[j, 1, 3])/Dc[j, 1]))/a))
        #right (last col)
        du[j, Nx, 2] = @. 1/m*kc*(u[j, Nx - 1, 1]+u[j + 1, Nx, 1]+u[j - 1, Nx, 1]-3*u[j, Nx, 1]) -
                          1/m*kp*u[j, Nx, 1] -
                          1/m*σn[j, Nx]*a*asinh(u[j, Nx, 2]/2/v0*exp((τ0+b[j, Nx]*log(v0*abs(u[j, Nx, 3])/Dc[j, Nx]))/a))
    end
    #top bottom blocks
    @inbounds for i in 2:(Nx - 1)
        #top (first row)
        du[1, i, 2] = @. 1/m*kc*(u[1, i + 1, 1]+u[1, i - 1, 1]+u[2, i, 1]-3*u[1, i, 1]) -
                         1/m*kp*u[1, i, 1] -
                         1/m*σn[1, i]*a*asinh(u[1, i, 2]/2/v0*exp((τ0+b[1, i]*log(v0*abs(u[1, i, 3])/Dc[1, i]))/a))
        #bottom (last row)
        du[Ny, i, 2] = @. 1/m*kc*(u[Ny, i + 1, 1]+u[Ny, i - 1, 1]+u[Ny - 1, i, 1]-3*u[Ny, i, 1]) -
                          1/m*kp*u[Ny, i, 1] -
                          1/m*σn[Ny, i]*a*asinh(u[Ny, i, 2]/2/v0*exp((τ0+b[Ny, i]*log(v0*abs(u[Ny, i, 3])/Dc[Ny, i]))/a))
    end
    #Corner Blocks (closed loop)
    @inbounds begin
        du[1, 1, 2] = @. 1/m*kc*(u[1, 2, 1]+u[2, 1, 1]-2*u[1, 1, 1]) - 1/m*kp*u[1, 1, 1] -
                         1/m*σn[1, 1]*a*asinh(u[1, 1, 2]/2/v0*exp((τ0+b[1, 1]*log(v0*abs(u[1, 1, 3])/Dc[1, 1]))/a))
        du[1, Nx, 2] = @. 1/m*kc*(u[1, Nx - 1, 1]+u[2, Nx, 1]-2*u[1, Nx, 1]) -
                          1/m*kp*u[1, Nx, 1] -
                          1/m*σn[1, Nx]*a*asinh(u[1, Nx, 2]/2/v0*exp((τ0+b[1, Nx]*log(v0*abs(u[1, Nx, 3])/Dc[1, Nx]))/a))
        du[Ny, 1, 2] = @. 1/m*kc*(u[Ny, 2, 1]+u[Ny - 1, 1, 1]-2*u[Ny, 1, 1]) -
                          1/m*kp*u[Ny, 1, 1] -
                          1/m*σn[Ny, 1]*a*asinh(u[Ny, 1, 2]/2/v0*exp((τ0+b[Ny, 1]*log(v0*abs(u[Ny, 1, 3])/Dc[Ny, 1]))/a))
        du[Ny, Nx, 2] = @. 1/m*kc*(u[Ny, Nx - 1, 1]+u[Ny - 1, Nx, 1]-2*u[Ny, Nx, 1]) -
                           1/m*kp*u[Ny, Nx, 1] -
                           1/m*σn[Ny, Nx]*a*asinh(u[
            Ny, Nx, 2]/2/v0*exp((τ0+b[Ny, Nx]*log(v0*abs(u[Ny, Nx, 3])/Dc[Ny, Nx]))/a))
    end
end

function get_IC()
    #derives initial conditions from equilibrium + perturbation of the initial position using GaussianRandomFields
    probN = NonlinearProblem(f, input, nothing);
    u0 = solve(probN, NewtonRaphson(), reltol = 1e-8, abstol = 1e-12).u;
    #smooth spatial perturbation (see GaussianRandomFields docs)
    cov = CovarianceFunction(2, Matern(20, 2))
    pts = range(1, stop = 66, step = 1/1)
    grf = GaussianRandomField(cov, CirculantEmbedding(), pts, pts, minpadding = 256)
    rn = randn(rng, Int(1e7))
    s = GaussianRandomFields.sample(grf, xi = rn[1:randdim(grf)])
    u0[:, :, 1] = (1.0 .+ 0.001 .- 1e-7 .* s[1:Ny, 1:Nx]) .* u0[:, :, 1] #makes sure only forward acceleration takes place when launching the simulation
    return u0
end

input = rand(StableRNG(1), Ny, Nx, 3); #Newton start guess, seeded so the equilibrium is reproducible
output = similar(input);
sparsity_pattern = Symbolics.jacobian_sparsity(f0, output, input, nothing, 0.0);
jac_sparsity = Float64.(sparse(sparsity_pattern));
f = ODEFunction{true, SciMLBase.FullSpecialize}(f0; jac_prototype = jac_sparsity);
#Solver Setup-------------------------------------------------------------------------------------------------------------------
solver = KenCarp47(linsolve = KLUFactorization());
abstol = 1e-12;
reltol = 1e-8;

u0 = get_IC();
tspan = (0.0, 1e9);
prob1 = ODEProblem(f, u0, tspan, nothing);
@named uncompiled_sys = modelingtoolkitize(prob1)
sys = mtkcompile(uncompiled_sys)
prob_mtk1 = ODEProblem(sys, [], tspan, jac = true, sparse = true);
state_indices1 = Dict(state => i for (i, state) in pairs(unknowns(sys)))
original_state_indices1 = [state_indices1[state] for state in unknowns(uncompiled_sys)]
velocity_indices1 = original_state_indices1[(Ny * Nx + 1):(2 * Ny * Nx)]
slip_threshold(indices) = (u, t, integrator) -> sum(abs, @view(u[indices])) - 0.01
cb1 = ContinuousCallback(slip_threshold(velocity_indices1), terminate!, nothing; save_positions = (true, false))
global sol, tcpu,
bytes,
gctime,
memallocs = @timed solve(
    prob_mtk1, solver, reltol = reltol, abstol = abstol, maxiters = Int(1e12),
    save_everystep = false, dtmin = 1.0e-20, callback = cb1
);
@assert sol.retcode == SciMLBase.ReturnCode.Terminated "Phase 1 did not terminate at slip onset: $(sol.retcode)"
println("Phase 1 reference solve: $(round(tcpu; sigdigits = 3)) s")
u1 = sol.u[end][original_state_indices1];
t1 = sol.t[end];
test_sol1 = TestSolution(sol)
#code (2): high cumulative velocity (>0.01) following phase (1)
tspan = (0.0, 1e4);
prob2 = ODEProblem(f, convU0(u1), tspan, nothing);
@named uncompiled_sys2 = modelingtoolkitize(prob2)
sys2 = mtkcompile(uncompiled_sys2)
prob_mtk2 = ODEProblem(sys2, [], tspan, jac = true, sparse = true);
state_indices2 = Dict(state => i for (i, state) in pairs(unknowns(sys2)))
original_state_indices2 = [state_indices2[state] for state in unknowns(uncompiled_sys2)]
velocity_indices2 = original_state_indices2[(Ny * Nx + 1):(2 * Ny * Nx)]
cb2 = ContinuousCallback(slip_threshold(velocity_indices2), nothing, terminate!; save_positions = (true, false))
global sol, tcpu,
bytes,
gctime,
memallocs = @timed solve(
    prob_mtk2, solver, reltol = reltol, abstol = abstol, maxiters = Int(1e12),
    save_everystep = false, dtmin = 1.0e-20, callback = cb2
);
@assert sol.retcode == SciMLBase.ReturnCode.Terminated "Phase 2 did not terminate at slip end: $(sol.retcode)"
println("Phase 2 reference solve: $(round(tcpu; sigdigits = 3)) s")
u2 = sol.u[end];
t2 = t1 + sol.t[end];
println("Slip onset at $t1 s, end at $t2 s, duration $(sol.t[end]) s.")

test_sol2 = TestSolution(sol)
```

```
Phase 1 reference solve: 66.1 s
Phase 2 reference solve: 92.6 s
Slip onset at 2.9379543154994905e7 s, end at 2.9379940495922323e7 s, durati
on 397.3409274196303 s.
retcode: Success
Interpolation: 1st order linear
t: nothing
u: nothing
```





The work-precision diagrams are computed separately for the two phases, each
with its own reference solution and termination callback: phase 1 runs until the
cumulative speed crosses 0.01 upwards (`cb1`), and phase 2 starts from that
state and runs until the downcrossing (`cb2`). Both callbacks locate the
crossing by interpolation within the accepted step.

```julia
abstols = 1.0 ./ 10.0 .^ (6:11)
reltols = 1.0 ./ 10.0 .^ (2:7)
setups = [
    Dict(:alg=>KenCarp47(linsolve = KLUFactorization())),
    Dict(:alg=>Rodas5(linsolve = KLUFactorization())),
    Dict(:alg=>Rodas5P(linsolve = KLUFactorization()))
];
names = ["KenCarp47 KLU MTK", "Rodas5 KLU MTK", "Rodas5P KLU MTK"]

function spring_block_wp(prob, test_sol, cb; require_all = true)
    wp = WorkPrecisionSet(
        prob, abstols, reltols, setups; names = names,
        save_everystep = false, maxiters = Int(1.0e5),
        numruns = 10, appxsol = test_sol, callback = cb, dtmin = 1.0e-20
    )
    for (w, name) in zip(wp.wps, names)
        for (i, error) in enumerate(w.errors)
            e = error[:final]
            if !(isfinite(e) && e > 0)
                println("$name at abstol=$(abstols[i]), reltol=$(reltols[i]): no valid work-precision point (error = $e)")
            end
        end
        require_all && @assert any(error -> isfinite(error[:final]) && error[:final] > 0, w.errors) "$name produced no valid work-precision point at any tolerance"
    end
    @assert any(w -> any(error -> isfinite(error[:final]) && error[:final] > 0, w.errors), wp.wps) "no method produced a valid work-precision point"
    return wp
end
```

```
spring_block_wp (generic function with 1 method)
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





### Phase 1: loading until slip onset

```julia
wp1 = spring_block_wp(prob_mtk1, test_sol1, cb1)
plot(wp1, label = reduce(hcat, names), markershape = :auto,
    title = "Spring Block PDE, phase 1 (loading until slip onset)")
```

![](figures/SpringBlockNonLinearResistance_4_1.png)

```julia
wp_verdict(wp1)
```

```
Summary computed from the final errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: Rodas5 KLU MTK (0.123) < Rodas5P KLU MTK (0.15) ≈ KenCarp47 KLU MTK (0.164)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    Rodas5 KLU MTK: 1 of 6 usable runs: 0.123 (0.247 s)
    Rodas5P KLU MTK: 1 of 6 usable runs: 0.15 (0.262 s)
    KenCarp47 KLU MTK: 1 of 6 usable runs: 0.244 (0.022 s)
```





### Phase 2: slip event

The slip phase requires at least one usable run. Check the summary for
which methods reached the event before comparing errors and times. A
single surviving method provides no comparison.

```julia
wp2 = spring_block_wp(prob_mtk2, test_sol2, cb2; require_all = false)
plot(wp2, label = reduce(hcat, names), markershape = :auto,
    title = "Spring Block PDE, phase 2 (slip event)")
```

```
KenCarp47 KLU MTK at abstol=1.0e-6, reltol=0.01: no valid work-precision po
int (error = NaN)
KenCarp47 KLU MTK at abstol=1.0e-7, reltol=0.001: no valid work-precision p
oint (error = NaN)
KenCarp47 KLU MTK at abstol=1.0e-8, reltol=0.0001: no valid work-precision 
point (error = NaN)
KenCarp47 KLU MTK at abstol=1.0e-9, reltol=1.0e-5: no valid work-precision 
point (error = NaN)
KenCarp47 KLU MTK at abstol=1.0e-10, reltol=1.0e-6: no valid work-precision
 point (error = NaN)
Rodas5 KLU MTK at abstol=1.0e-6, reltol=0.01: no valid work-precision point
 (error = NaN)
Rodas5 KLU MTK at abstol=1.0e-7, reltol=0.001: no valid work-precision poin
t (error = NaN)
Rodas5 KLU MTK at abstol=1.0e-8, reltol=0.0001: no valid work-precision poi
nt (error = NaN)
Rodas5 KLU MTK at abstol=1.0e-9, reltol=1.0e-5: no valid work-precision poi
nt (error = NaN)
Rodas5 KLU MTK at abstol=1.0e-10, reltol=1.0e-6: no valid work-precision po
int (error = NaN)
Rodas5 KLU MTK at abstol=1.0e-11, reltol=1.0e-7: no valid work-precision po
int (error = NaN)
Rodas5P KLU MTK at abstol=1.0e-6, reltol=0.01: no valid work-precision poin
t (error = NaN)
Rodas5P KLU MTK at abstol=1.0e-7, reltol=0.001: no valid work-precision poi
nt (error = NaN)
Rodas5P KLU MTK at abstol=1.0e-8, reltol=0.0001: no valid work-precision po
int (error = NaN)
Rodas5P KLU MTK at abstol=1.0e-9, reltol=1.0e-5: no valid work-precision po
int (error = NaN)
Rodas5P KLU MTK at abstol=1.0e-10, reltol=1.0e-6: no valid work-precision p
oint (error = NaN)
Rodas5P KLU MTK at abstol=1.0e-11, reltol=1.0e-7: no valid work-precision p
oint (error = NaN)
```


![](figures/SpringBlockNonLinearResistance_6_1.png)

```julia
wp_verdict(wp2)
```

```
Summary computed from the final errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): KenCarp47 KLU MTK at abstol 1.0e-6, 1.0e-7, 1.0e-8, 1.0e-9, 1.0e-10; Rodas5 KLU MTK at abstol 1.0e-6, 1.0e-7, 1.0e-8, 1.0e-9, 1.0e-10, 1.0e-11; Rodas5P KLU MTK at abstol 1.0e-6, 1.0e-7, 1.0e-8, 1.0e-9, 1.0e-10, 1.0e-11
  Only KenCarp47 KLU MTK produced a usable run, so nothing is compared.
```




## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/ComplicatedPDE","SpringBlockNonLinearResistance.jmd")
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
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/ComplicatedPDE/Project.toml`
⌃ [47edcb42] ADTypes v1.25.0
⌃ [f3b72e0c] DiffEqDevTools v5.0.0
  [e4b2fa32] GaussianRandomFields v2.2.7
  [7073ff75] IJulia v1.34.5
  [7f56f5a3] LSODA v1.2.0
⌃ [7ed4a6bd] LinearSolve v5.21.0
⌃ [961ee093] ModelingToolkit v11.48.0
⌃ [8913a72c] NonlinearSolve v4.33.0
⌃ [09606e27] ODEInterfaceDiffEq v5.5.0
⌃ [1dea7af3] OrdinaryDiffEq v7.8.2
⌃ [6ad6398a] OrdinaryDiffEqBDF v2.7.1
⌃ [e0540318] OrdinaryDiffEqExponentialRK v2.4.0
⌃ [becaefa8] OrdinaryDiffEqExtrapolation v2.6.5
⌃ [5960d6e9] OrdinaryDiffEqFIRK v2.8.9
⌃ [1344f307] OrdinaryDiffEqLowOrderRK v2.2.8
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.7.5
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.9.11
  [358294b1] OrdinaryDiffEqStabilizedRK v2.8.2
  [91a5bcdd] Plots v1.41.11
  [f2c3362d] RecursiveFactorization v0.2.30
⌃ [31c91b34] SciMLBenchmarks v0.2.2
⌃ [a6db7da4] SciMLLogging v2.1.0
  [860ef19b] StableRNGs v1.1.0
⌃ [c3572dad] Sundials v6.10.0
⌃ [0c5d862f] Symbolics v7.53.4
  [2f01184e] SparseArrays v1.12.0
Info Packages marked with ⌃ have new versions available and may be upgradable.
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/ComplicatedPDE/Manifest.toml`
⌃ [47edcb42] ADTypes v1.25.0
  [14f7f29c] AMD v0.5.4
  [621f4979] AbstractFFTs v1.5.0
  [6e696c72] AbstractPlutoDingetjes v1.4.1
  [1520ce14] AbstractTrees v0.4.5
  [7d9f7c33] Accessors v0.1.46
  [79e6a3ab] Adapt v4.8.1
  [66dad0bd] AliasTables v1.1.3
  [ec485272] ArnoldiMethod v0.4.0
  [7d9fca2a] Arpack v0.5.4
  [4fba245c] ArrayInterface v7.31.0
  [4c555306] ArrayLayouts v1.16.2
  [aae01518] BandedMatrices v1.15.0
  [e2ed5e7c] Bijections v0.2.2
⌃ [b2a6c25c] BinaryHeaps v1.1.0
⌃ [caf10ac8] BipartiteGraphs v0.1.15
  [62783981] BitTwiddlingConvenienceFunctions v0.1.6
  [8e7c35d0] BlockArrays v1.11.0
⌃ [70df07ce] BracketingNonlinearSolve v1.15.0
⌅ [fa961155] CEnum v0.5.0
  [2a0fbf3d] CPUSummary v0.2.7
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
  [8f4d0f93] Conda v1.10.4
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
⌃ [31c24e10] Distributions v0.25.136
⌅ [ffbed154] DocStringExtensions v0.9.5
  [5b8099bc] DomainSets v0.8.3
  [7c1d4256] DynamicPolynomials v0.7.1
  [4e289a0a] EnumX v1.0.7
⌃ [f151be2c] EnzymeCore v0.8.29
⌃ [d4d017d3] ExponentialUtilities v1.38.2
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [55351af7] ExproniconLite v0.10.16
  [c87230d0] FFMPEG v0.4.6
  [7a1cc6ca] FFTW v1.10.0
⌅ [7034ab61] FastBroadcast v1.5.2
  [9aa1b823] FastClosures v0.3.2
  [442a2c76] FastGaussQuadrature v1.3.0
⌃ [a4df4552] FastPower v1.5.2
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
  [e4b2fa32] GaussianRandomFields v2.2.7
  [c145ed77] GenericSchur v0.6.0
  [86223c79] Graphs v1.15.0
⌅ [eafb193a] Highlights v0.5.3
  [3e5b6fbb] HostCPUFeatures v0.1.18
  [34004b35] HypergeometricFunctions v0.3.31
  [7073ff75] IJulia v1.34.5
  [615f187c] IfElse v0.1.1
  [3263718b] ImplicitDiscreteSolve v2.3.1
  [d25df0c9] Inflate v0.1.5
  [842dd82b] InlineStrings v2.0.1
  [18e54dd8] IntegerMathUtils v0.1.4
  [8197267c] IntervalSets v0.7.15
  [3587e190] InverseFunctions v0.1.18
  [41ab1584] InvertedIndices v1.3.1
  [92d709cd] IrrationalConstants v0.2.7
  [82899510] IteratorInterfaceExtensions v1.0.0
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
  [a3b82374] MatrixFactorizations v3.2.1
⌃ [bb5d69b7] MaybeInplace v0.1.8
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
⌃ [961ee093] ModelingToolkit v11.48.0
⌃ [7771a370] ModelingToolkitBase v1.84.0
⌃ [6bb917b9] ModelingToolkitTearing v1.20.10
  [2e0e35c7] Moshi v0.3.13
⌃ [46d2c3a1] MuladdMacro v0.2.7
⌃ [102ac46a] MultivariatePolynomials v0.6.6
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
⌃ [6ad6398a] OrdinaryDiffEqBDF v2.7.1
⌃ [bbf590c4] OrdinaryDiffEqCore v4.22.0
⌃ [50262376] OrdinaryDiffEqDefault v2.6.3
⌃ [4302a76b] OrdinaryDiffEqDifferentiation v3.13.1
⌃ [e0540318] OrdinaryDiffEqExponentialRK v2.4.0
⌃ [becaefa8] OrdinaryDiffEqExtrapolation v2.6.5
⌃ [5960d6e9] OrdinaryDiffEqFIRK v2.8.9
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
⌃ [78ab2635] PureGebal v1.1.1
⌃ [0c0d3e7f] PureKLU v1.7.0
  [1fd47b50] QuadGK v2.11.3
⌃ [a3311ec8] ReactantCore v0.1.28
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
  [860ef19b] StableRNGs v1.1.0
⌃ [0c0c59c1] StarAlgebras v0.4.6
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
⌃ [c3572dad] Sundials v6.10.0
⌃ [2efcf032] SymbolicIndexingInterface v0.3.57
⌃ [19f23fe9] SymbolicLimits v1.2.3
⌃ [d1185830] SymbolicUtils v4.57.2
⌃ [0c5d862f] Symbolics v7.53.4
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [62fd8b95] TensorCore v0.1.1
⌃ [8ea1fca8] TermInterface v2.0.1
⌃ [8290d209] ThreadingUtilities v0.5.7
  [a759f4b9] TimerOutputs v1.2.3
  [d5829a12] TriangularSolve v0.2.6
  [781d530d] TruncatedStacktraces v1.4.0
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
  [41fe7b60] Unzip v0.2.0
  [3d5dd08c] VectorizationBase v0.21.74
  [33b4df10] VectorizedRNG v0.2.26
  [81def892] VersionParsing v1.3.0
  [d30d5f5c] WeakCacheSets v0.1.1
  [44d3d7a6] Weave v0.10.12
  [ddb6d928] YAML v0.4.18
  [c2297ded] ZMQ v1.5.1
⌅ [68821587] Arpack_jll v3.5.2+0
⌃ [6e34b625] Bzip2_jll v1.0.10
  [83423d85] Cairo_jll v1.18.8+1
  [ee1fde0b] Dbus_jll v1.16.2+0
  [2702e6a9] EpollShim_jll v0.0.20230411+1
  [2e619515] Expat_jll v2.11.0+0
  [b22a6f82] FFMPEG_jll v9.1.0+0
  [f5851436] FFTW_jll v3.3.12+0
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
  [8f1865be] ZeroMQ_jll v4.3.6+0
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
  [a9144af2] libsodium_jll v1.0.21+0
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

