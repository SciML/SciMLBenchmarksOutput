---
author: "Marc D. Berliner & Avik Pal"
title: "Doyle-Fuller-Newman (DFN) Battery Model Initialization"
---


These benchmarks compare the runtime and error of a range of nonlinear solvers on the
initialization problem of a Doyle-Fuller-Newman (DFN) battery model, which is defined in the
setup below. We test the following solvers:

  - NonlinearSolve.jl's default polyalgorithm, [Newton Raphson](https://docs.sciml.ai/NonlinearSolve/stable/api/nonlinearsolve/#NonlinearSolve.NewtonRaphson) (with and without line searches), Newton-Krylov with GMRES, `DFSane`, [trust region](https://docs.sciml.ai/NonlinearSolve/stable/api/nonlinearsolve/#NonlinearSolve.TrustRegion) (with several radius update schemes, and with the Dogleg step), and Levenberg-Marquardt (with and without geodesic acceleration, and with a Cholesky linear solver).
  - Sundials's [KINSOL](https://docs.sciml.ai/NonlinearSolve/stable/api/sundials/#Solver-API) (`KINSOL()`): Newton Raphson, Newton-Krylov, and Newton Raphson with a line search.
  - NLsolve.jl's [Newton Raphson and trust region](https://docs.sciml.ai/NonlinearSolve/stable/api/nlsolve/#Solver-API) methods (`NLsolveJL(method=:newton)` and `NLsolveJL()`).
  - MINPACK's [Modified Powell and Levenberg-Marquardt](https://docs.sciml.ai/NonlinearSolve/stable/api/minpack/#NonlinearSolveMINPACK.CMINPACK) methods (`CMINPACK(method=:hybr)` and `CMINPACK(method=:lm)`).
  - SpeedMapping.jl's speed mapping method (`SpeedMappingJL()`).
  - PETSc's SNES solvers (`PETScSNES`): Newton Raphson (with and without a backtracking line search and a QR preconditioner), trust region, and Newton-Krylov with GMRES.

# Setup

Fetch required packages.

```julia
using NonlinearSolve, LinearSolve, StaticArrays, Sundials, SpeedMapping,
      BenchmarkTools, LinearAlgebra, DiffEqDevTools, PolyesterForwardDiff, CairoMakie,
      RecursiveFactorization, Enzyme
using SciMLLogging
import MINPACK, NLsolve, PETSc
import LineSearches

const RUS = RadiusUpdateSchemes;
```




Declare the benchmarked solvers (and their names and plotting options).

```julia
HagerZhang() = LineSearchesJL(; method = LineSearches.HagerZhang())
MoreThuente() = LineSearchesJL(; method = LineSearches.MoreThuente())

GC.enable(false) # for PETSc

solvers_all = [
    (; pkg = :nonlinearsolve, name = "Default PolyAlgorithm",
        solver = Dict(:alg => FastShortcutNonlinearPolyalg(; autodiff = AutoEnzyme()))),
    (; pkg = :nonlinearsolve, name = "Newton Raphson",
        solver = Dict(:alg => NewtonRaphson(; autodiff = AutoEnzyme()))),
    (; pkg = :nonlinearsolve,
        name = "Newton Raphson (HagerZhang LineSearch)",
        solver = Dict(:alg => NewtonRaphson(; linesearch = HagerZhang(), autodiff = AutoEnzyme()))),
    (; pkg = :nonlinearsolve,
        name = "Newton Raphson (MoreThuente LineSearch)",
        solver = Dict(:alg => NewtonRaphson(; linesearch = MoreThuente(), autodiff = AutoEnzyme()))),
    (; pkg = :nonlinearsolve,
        name = "Newton Raphson (BackTracking LineSearch)",
        solver = Dict(:alg => NewtonRaphson(; linesearch = BackTracking(), autodiff = AutoEnzyme()))),
    (; pkg = :nonlinearsolve,
        name = "Newton Krylov with GMRES",
        solver = Dict(:alg => NewtonRaphson(; linsolve = KrylovJL_GMRES(), autodiff = AutoEnzyme()))),
    (; pkg = :nonlinearsolve, name = "DFSane", solver = Dict(:alg => DFSane())),
    (; pkg = :nonlinearsolve, name = "Trust Region",
        solver = Dict(:alg => TrustRegion(; autodiff = AutoEnzyme()))),
    (; pkg = :nonlinearsolve, name = "Trust Region (Dogleg)",
        solver = Dict(:alg => TrustRegionDogleg(; autodiff = AutoEnzyme()))),
    (; pkg = :nonlinearsolve,
        name = "Trust Region (NLsolve Update)",
        solver = Dict(:alg => TrustRegion(; radius_update_scheme = RUS.NLsolve, autodiff = AutoEnzyme()))),
    (; pkg = :nonlinearsolve,
        name = "Trust Region (Nocedal Wright)",
        solver = Dict(:alg => TrustRegion(; radius_update_scheme = RUS.NocedalWright, autodiff = AutoEnzyme()))),
    (; pkg = :nonlinearsolve,
        name = "Trust Region (Hei)",
        solver = Dict(:alg => TrustRegion(; radius_update_scheme = RUS.Hei, autodiff = AutoEnzyme()))),
    (; pkg = :nonlinearsolve,
        name = "Trust Region (Yuan)",
        solver = Dict(:alg => TrustRegion(; radius_update_scheme = RUS.Yuan, autodiff = AutoEnzyme()))),
    (; pkg = :nonlinearsolve,
        name = "Trust Region (Bastin)",
        solver = Dict(:alg => TrustRegion(; radius_update_scheme = RUS.Bastin, autodiff = AutoEnzyme()))),
    (; pkg = :nonlinearsolve,
        name = "Trust Region (Fan)",
        solver = Dict(:alg => TrustRegion(; radius_update_scheme = RUS.Fan, autodiff = AutoEnzyme()))),
    (; pkg = :nonlinearsolve, name = "Levenberg-Marquardt",
        solver = Dict(:alg => LevenbergMarquardt(; autodiff = AutoEnzyme()))),
    (; pkg = :nonlinearsolve,
        name = "Levenberg-Marquardt with Cholesky",
        solver = Dict(:alg => LevenbergMarquardt(;
            linsolve = CholeskyFactorization(), autodiff = AutoEnzyme()))),
    (; pkg = :nonlinearsolve,
        name = "Levenberg-Marquardt (No Geodesic Accln.)",
        solver = Dict(:alg => LevenbergMarquardt(; disable_geodesic = Val(true), autodiff = AutoEnzyme()))),
    (; pkg = :nonlinearsolve,
        name = "Levenberg-Marquardt (No Geodesic Accln.) with Cholesky",
        solver = Dict(:alg => LevenbergMarquardt(; disable_geodesic = Val(true),
            linsolve = CholeskyFactorization(), autodiff = AutoEnzyme()))), (;
        pkg = :wrapper, name = "Newton Raphson [Sundials]",
        solver = Dict(:alg => KINSOL(; linear_solver = :LapackDense, maxsetupcalls = 1))),
    (; pkg = :wrapper,
        name = "Newton Krylov [Sundials]",
        solver = Dict(:alg => KINSOL(; linear_solver = :GMRES, maxsetupcalls = 1, krylov_dim = 1000))),
    (; pkg = :wrapper,
        name = "Newton Raphson with LineSearch [Sundials]",
        solver = Dict(:alg => KINSOL(; globalization_strategy = :LineSearch, maxsetupcalls = 1))), (;
        pkg = :wrapper, name = "Newton Raphson [NLsolve.jl]",
        solver = Dict(:alg => NLsolveJL(; method = :newton, autodiff = :forward))),
    (; pkg = :wrapper, name = "Trust Region [NLsolve.jl]",
        solver = Dict(:alg => NLsolveJL(; autodiff = :forward))), (;
        pkg = :wrapper, name = "Modified Powell [MINPACK]",
        solver = Dict(:alg => CMINPACK(; method = :hybr))),
    (; pkg = :wrapper, name = "Levenberg-Marquardt [MINPACK]",
        solver = Dict(:alg => CMINPACK(; method = :lm))), (;
        pkg = :wrapper, name = "Speed Mapping [SpeedMapping.jl]",
        solver = Dict(:alg => SpeedMappingJL())),
    (; pkg = :wrapper,
        name = "Newton Raphson [PETSc]",
        solver = Dict(:alg => PETScSNES(; snes_type = "newtonls", snes_linesearch_type = "basic"))),
    (; pkg = :wrapper,
        name = "Newton Raphson with QR [PETSc]",
        solver = Dict(:alg => PETScSNES(;
            snes_type = "newtonls", snes_linesearch_type = "basic", pc_type = "qr"))),
    (; pkg = :wrapper, name = "Newton Raphson with BackTracking [PETSc]",
        solver = Dict(:alg => PETScSNES(; snes_type = "newtonls"))),
    (; pkg = :wrapper, name = "Newton Raphson with BackTracking & QR [PETSc]",
        solver = Dict(:alg => PETScSNES(; snes_type = "newtonls", pc_type = "qr"))),
    (; pkg = :wrapper, name = "Trust Region [PETSc]",
        solver = Dict(:alg => PETScSNES(; snes_type = "newtontr"))),
    (; pkg = :wrapper,
        name = "Newton Krylov with GMRES [PETSc]",
        solver = Dict(:alg => PETScSNES(;
            snes_type = "newtonls", snes_linesearch_type = "basic",
            ksp_type = "gmres", ksp_gmres_restart = 1000)))
];
```




Set up the problem.

```julia
function f!(out, u, p = nothing)
    out[1] = -u[33]
    out[2] = -u[32]
    out[3] = -u[31]
    out[4] = 1.9876764062810574e10(u[1] + u[4]) - 1.9876764062810574e10u[23]
    out[5] = -u[2] + (-1.5546404484393263e-11exp(-19.460872248113507(-0.4 - u[10] + u[26])))
    out[6] = -1.9876764062810574e10u[14] + 1.9876764062810574e10(u[3] + u[6])
    out[7] = -1.9876764062810574e10u[4] +
             114676.11822324689(-exp(-19.460872248113507(-0.6608489145760508 + u[25])) +
                                exp(19.460872248113507(-0.6608489145760508 + u[25])))
    out[8] = -1.9876764062810574e10u[12] + 1.9876764062810574e10(u[2] + u[5])
    out[9] = -1.9876764062810574e10u[6] +
             114676.1182232469(-exp(-19.460872248113507(-0.6608489145760508 - u[11] +
                                                        u[27])) +
                               exp(19.460872248113507(-0.6608489145760508 - u[11] + u[27])))
    out[10] = -4.284490145672665e10u[19] + 4.284490145672665e10(u[31] + u[7])
    out[11] = -4.284490145672665e10u[21] + 4.284490145672665e10(u[32] + u[8])
    out[12] = -4.284490145672665e10u[22] + 4.284490145672665e10(u[33] + u[9])
    out[13] = 0.025692579121085843(7.680104664733624e7(u[10] - u[11]) +
                                   7.680104664733624e7u[10]) - 1.793773306620288e9u[12]
    out[14] = -u[3] +
              (-1.5546404484393263e-11exp(-19.460872248113507(-0.4 - u[11] + u[27])))
    out[15] = -1.9876764062810574e10u[5] +
              114676.1182232469(-exp(-19.460872248113507(-0.6608489145760506 - u[10] +
                                                         u[26])) +
                                exp(19.460872248113507(-0.6608489145760506 - u[10] +
                                                       u[26])))
    out[16] = 0.025692579121085843(7.680104664733624e7(-u[10] + u[11]) +
                                   1.4529008434739566e8(u[11] - u[13])) -
              1.793773306620288e9u[14]
    out[17] = -1.793773306620288e9u[14] - 1.4404300298567445e9(-u[26] + u[27])
    out[18] = 0.025692579121085843(5.1142109690283257e8(-u[11] + u[13]) +
                                   4.7254130462088e9(u[13] - u[15]))
    out[19] = 0.025692579121085843(4.7254130462088e9(-u[13] + u[15]) +
                                   4.7254130462088e9(u[15] - u[16]))
    out[20] = 0.025692579121085843(4.7254130462088e9(-u[15] + u[16]) +
                                   2.3040372207628164e8(u[16] - u[17]))
    out[21] = 0.025692579121085843(7.200116314883803e7(-u[16] + u[17]) +
                                   3.6900178974461965e7(u[17] - u[18])) -
              2.193876971198113e9u[19]
    out[22] = -4.284490145672665e10u[7] +
              147554.10828979727(-exp(-19.460872248113507(-3.3618450059739535 - u[17] +
                                                          u[28])) +
                                 exp(19.460872248113507(-3.3618450059739535 - u[17] +
                                                        u[28])))
    out[23] = 0.025692579121085843(3.6900178974461965e7(-u[17] + u[18]) +
                                   3.6900178974461965e7(u[18] - u[20])) -
              2.193876971198113e9u[21]
    out[24] = -4.284490145672665e10u[8] +
              147554.10828979727(-exp(-19.460872248113507(-3.3618450059739535 - u[18] +
                                                          u[29])) +
                                 exp(19.460872248113507(-3.3618450059739535 - u[18] +
                                                        u[29])))
    out[25] = 948060.7678835923(-u[18] + u[20]) - 2.193876971198113e9u[22]
    out[26] = -u[1] + (-1.5546404484393263e-11exp(-19.460872248113507(-0.4 + u[25])))
    out[27] = -2.193876971198113e9u[22] +
              0.025692579121085843(-37499.99999999999u[24] -
                                   8.296874999999998e10(-u[29] + u[30]))
    out[28] = -1.793773306620288e9u[23] +
              0.025692579121085843(34090.90909090909u[24] -
                                   5.6064049586776855e10(u[25] - u[26]))
    out[29] = -1.793773306620288e9u[12] +
              0.025692579121085843(-5.6064049586776855e10(-u[25] + u[26]) -
                                   5.6064049586776855e10(u[26] - u[27]))
    out[30] = -2.193876971198113e9u[19] - 2.1316811739525905e9(u[28] - u[29])
    out[31] = -2.193876971198113e9u[21] +
              0.025692579121085843(-8.296874999999998e10(-u[28] + u[29]) -
                                   8.296874999999998e10(u[29] - u[30]))
    out[32] = -4.284490145672665e10u[9] +
              147554.10828979727(-exp(-19.460872248113507(-3.3618450059739535 - u[20] +
                                                          u[30])) +
                                 exp(19.460872248113507(-3.3618450059739535 - u[20] +
                                                        u[30])))
    out[33] = 292.3000724036127 + u[24]
    nothing
end

n = 1
x_sol = [
    -3.889310081682032e-13,
    -5.690845522092043e-13,
    -1.4900105367898274e-12,
    -2.1680981422696e-5,
    -3.284624075480569e-5,
    -8.820027287447222e-5,
    9.53999632159426e-5,
    2.1138249693289567e-5,
    1.1829446876191545e-5,
    0.019709320908045884,
    0.06927785744111935,
    -3.2846241323890243e-5,
    0.13786323434647954,
    -8.820027436448276e-5,
    0.14528607936456214,
    0.15270892438264475,
    0.3049460860584471,
    0.3812355737657502,
    9.53999632159426e-5,
    0.40860971681949443,
    2.1138249693289567e-5,
    1.1829446876191545e-5,
    -2.1680981811627007e-5,
    -292.3000724036127,
    0.5895178515117894,
    0.5896685912243755,
    0.5897784273806014,
    3.837532182598256,
    3.8376303660343676,
    3.837750304468262,
    0.0,
    0.0,
    0.0
]
x_start = zeros(length(x_sol))
x_start[25:27] .= 0.6608489145760508
x_start[28:30] .= 3.3618450059739433

dict = Dict("n" => n, "start" => x_start, "sol" => x_sol,
    "title" => "Doyle-Fuller-Newman (DFN) Battery Model Initialization")

testcase = (; prob = NonlinearProblem(f!, dict["start"]), true_sol = dict["sol"])
```

```
(prob = SciMLBase.NonlinearProblem{Vector{Float64}, true, SciMLBase.NullPar
ameters, SciMLBase.NonlinearFunction{true, SciMLBase.AutoSpecialize, typeof
(Main.var"##WeaveSandBox#277".f!), LinearAlgebra.UniformScaling{Bool}, Noth
ing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, No
thing, Nothing}, Base.Pairs{Symbol, Union{}, Nothing, @NamedTuple{}}, SciML
Base.StandardNonlinearProblem, Nothing, Nothing}(SciMLBase.NonlinearFunctio
n{true, SciMLBase.AutoSpecialize, typeof(Main.var"##WeaveSandBox#277".f!), 
LinearAlgebra.UniformScaling{Bool}, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT
_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing}(Main.var"##WeaveSan
dBox#277".f!, LinearAlgebra.UniformScaling{Bool}(true), nothing, nothing, n
othing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, SciM
LBase.DEFAULT_OBSERVED_NO_TIME, nothing, nothing, nothing, nothing), [0.0, 
0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0  …  0.0, 0.6608489145760508, 0.
6608489145760508, 0.6608489145760508, 3.3618450059739433, 3.361845005973943
3, 3.3618450059739433, 0.0, 0.0, 0.0], SciMLBase.NullParameters(), SciMLBas
e.StandardNonlinearProblem(), nothing, nothing, Base.Pairs{Symbol, Union{},
 Nothing, @NamedTuple{}}()), true_sol = [-3.889310081682032e-13, -5.6908455
22092043e-13, -1.4900105367898274e-12, -2.1680981422696e-5, -3.284624075480
569e-5, -8.820027287447222e-5, 9.53999632159426e-5, 2.1138249693289567e-5, 
1.1829446876191545e-5, 0.019709320908045884  …  -292.3000724036127, 0.58951
78515117894, 0.5896685912243755, 0.5897784273806014, 3.837532182598256, 3.8
376303660343676, 3.837750304468262, 0.0, 0.0, 0.0])
```





Set the tolerances.

```julia
abstols = 1.0 ./ 10.0 .^ (3:0.5:6)
reltols = 1.0 ./ 10.0 .^ (3:0.5:6);
```




Prepare various helper functions for benchmarking a specific problem.

```julia
function log_msg(msg; kwargs...)
    if startswith(msg, "[Info]")
        @info msg
    elseif startswith(msg, "[Warn]")
        @warn msg
    elseif startswith(msg, "[Error]")
        @error msg
    else
        @info msg
    end
    Base.printstyled(msg; kwargs...)
    return
end

function check_solver(prob, solver)
    try
        sol = solve(prob.prob, solver.solver[:alg]; abstol = 1e-4, reltol = 1e-4,
            maxiters = 10000)
        err = norm(sol.resid, Inf)
        if !SciMLBase.successful_retcode(sol.retcode)
            log_msg(
                "[Warn] Solver $(solver.name) returned retcode $(sol.retcode) with an residual norm = $(norm(sol.resid)).\n";
                color = :red)
            return false
        elseif err > 1e3
            log_msg(
                "[Warn] Solver $(solver.name) had a very large residual (norm = $(norm(sol.resid))).\n";
                color = :red)
            return false
        elseif isinf(err) || isnan(err)
            log_msg("[Warn] Solver $(solver.name) had a residual of $(err).\n";
                color = :red)
            return false
        end
        log_msg(
            "[Info] Solver $(solver.name) successfully solved the problem (norm = $(norm(sol.resid))).\n";
            color = :green)
    catch e
        log_msg("[Warn] Solver $(solver.name) threw an error: $e.\n"; color = :red)
        return false
    end
    return true
end

function generate_wpset(prob, solvers)
    # Finds the solvers that can solve the problem
    successful_solvers = filter(solver -> check_solver(prob, solver), solvers)

    return WorkPrecisionSet(prob.prob, abstols, reltols,
        getfield.(successful_solvers, :solver);
        names = getfield.(successful_solvers, :name), numruns = 50, error_estimate = :l∞,
        maxiters = 10000, verbose = SciMLLogging.Standard()),
    successful_solvers
end
```

```
generate_wpset (generic function with 1 method)
```





# Benchmarks

We here run benchmarks for each of the solvers.

## Problem

```julia
wp_set, successful_solvers = generate_wpset(testcase, solvers_all);
```

```
[Info] Solver Default PolyAlgorithm successfully solved the problem (norm =
 3.7679587000433744e-5).
[Info] Solver Newton Raphson successfully solved the problem (norm = 3.7679
587000433744e-5).
[Warn] Solver Newton Raphson (HagerZhang LineSearch) returned retcode MaxIt
ers with an residual norm = 202.47344633685796.
[Warn] Solver Newton Raphson (MoreThuente LineSearch) returned retcode MaxI
ters with an residual norm = 208.56523105443586.
[Warn] Solver Newton Raphson (BackTracking LineSearch) returned retcode Max
Iters with an residual norm = 205.065780919762.
[Warn] Solver Newton Krylov with GMRES returned retcode Unstable with an re
sidual norm = 292.3000724036127.
[Warn] Solver DFSane returned retcode Stalled with an residual norm = 292.3
000724036127.
[Warn] Solver Trust Region returned retcode Stalled with an residual norm =
 0.00044282986340086767.
[Info] Solver Trust Region (Dogleg) successfully solved the problem (norm =
 1.593985556218051e-6).
[Warn] Solver Trust Region (NLsolve Update) returned retcode Stalled with a
n residual norm = 0.0004428306912648371.
[Warn] Solver Trust Region (Nocedal Wright) returned retcode Stalled with a
n residual norm = 0.00046575575710301346.
[Warn] Solver Trust Region (Hei) returned retcode Stalled with an residual 
norm = 0.00047680449450661155.
[Warn] Solver Trust Region (Yuan) returned retcode Stalled with an residual
 norm = 292.2989932006222.
[Warn] Solver Trust Region (Bastin) returned retcode Stalled with an residu
al norm = 0.0003976362077557496.
[Warn] Solver Trust Region (Fan) returned retcode Stalled with an residual 
norm = 0.0005251016981030653.
[Info] Solver Levenberg-Marquardt successfully solved the problem (norm = 1
.6024528775228913e-5).
[Warn] Solver Levenberg-Marquardt with Cholesky returned retcode Stalled wi
th an residual norm = 0.0004154671668663372.
[Info] Solver Levenberg-Marquardt (No Geodesic Accln.) successfully solved 
the problem (norm = 1.1429514775589135e-5).
[Warn] Solver Levenberg-Marquardt (No Geodesic Accln.) with Cholesky return
ed retcode InternalLinearSolveFailed with an residual norm = 0.000301550622
4049135.
[Info] Solver Newton Raphson [Sundials] successfully solved the problem (no
rm = 7.519869977085293e-7).
[Warn] Solver Newton Krylov [Sundials] had a very large residual (norm = In
f).
[Warn] Solver Newton Raphson with LineSearch [Sundials] returned retcode Fa
ilure with an residual norm = 203.8024932082229.
[Info] Solver Newton Raphson [NLsolve.jl] successfully solved the problem (
norm = 1.5941061369767164e-6).
[Info] Solver Trust Region [NLsolve.jl] successfully solved the problem (no
rm = 8.132133785364999e-7).
[Warn] Solver Modified Powell [MINPACK] returned retcode Failure with an re
sidual norm = 292.3000724036127.
[Warn] Solver Levenberg-Marquardt [MINPACK] returned retcode Failure with a
n residual norm = 292.3000724036127.
[Warn] Solver Speed Mapping [SpeedMapping.jl] returned retcode Failure with
 an residual norm = 773.9600302958914.
[Warn] Solver Newton Raphson [PETSc] returned retcode Failure with an resid
ual norm = 8.91859815191676e8.
[Warn] Solver Newton Raphson with QR [PETSc] returned retcode Failure with 
an residual norm = 8.918582023795861e8.
[Warn] Solver Newton Raphson with BackTracking [PETSc] returned retcode Fai
lure with an residual norm = 280.83522493089725.
[Warn] Solver Newton Raphson with BackTracking & QR [PETSc] returned retcod
e Failure with an residual norm = 280.83281790703404.
[Warn] Solver Trust Region [PETSc] returned retcode Failure with an residua
l norm = 202.0073047929393.
[Warn] Solver Newton Krylov with GMRES [PETSc] returned retcode Failure wit
h an residual norm = 8.91859815191676e8.
```





## Plot and Save the Plot

```julia
fig = begin
    LINESTYLES = Dict(:nonlinearsolve => :solid, :simplenonlinearsolve => :dash,
        :wrapper => :dot)
    ASPECT_RATIO = 0.7
    WIDTH = 1200
    HEIGHT = round(Int, WIDTH * ASPECT_RATIO)
    STROKEWIDTH = 2.5

    colors = cgrad(:tableau_20, length(successful_solvers); categorical = true)
    cycle = Cycle([:marker], covary = true)
    plot_theme = Theme(Lines = (; cycle), Scatter = (; cycle))

    idxs = sortperm(median.(getfield.(wp_set.wps, :times)))

    with_theme(plot_theme) do
        fig = Figure(; size = (WIDTH, HEIGHT))
        # `textbf` doesn't work
        ax = Axis(fig[1, 1], ylabel = L"Time $\mathbf{(s)}$",
            xlabelsize = 22, ylabelsize = 22,
            xlabel = L"Error: $\mathbf{||f(u^\ast)||_\infty}$",
            xscale = log10, yscale = log10, xtickwidth = STROKEWIDTH,
            ytickwidth = STROKEWIDTH, spinewidth = STROKEWIDTH,
            xticklabelsize = 20, yticklabelsize = 20)

        ls, scs = [], []

        for (i, (wp, solver)) in enumerate(zip(wp_set.wps[idxs], successful_solvers[idxs]))
            (; name, times, errors) = wp
            errors = [err.l∞ for err in errors]
            l = lines!(ax, errors, times; linestyle = LINESTYLES[solver.pkg], label = name,
                linewidth = 5, color = colors[i])
            sc = scatter!(
                ax, errors, times; label = name, markersize = 16, strokewidth = 3,
                color = colors[i])
            push!(ls, l)
            push!(scs, sc)
        end

        axislegend(ax, [[l, sc] for (l, sc) in zip(ls, scs)],
            [solver.name for solver in successful_solvers[idxs]], "Successful Solvers";
            framevisible = true, framewidth = STROKEWIDTH, orientation = :vertical,
            titlesize = 20, nbanks = 1, labelsize = 16,#  margin = (0.0, 80.0, 0.0, 0.0),
            tellheight = false, tellwidth = true, patchsize = (40.0f0, 20.0f0),
            position = :rb)

        fig[0, :] = Label(fig,
            "Doyle-Fuller-Newman (DFN) Battery Model Initialization: Work Precision Diagram",
            fontsize = 24, tellwidth = false, font = :bold)

        fig
    end
end
```

![](figures/nonlinear_battery_problem_7_1.png)

```julia
save("battery_problem_work_precision.svg", fig)
```

```
CairoMakie.Screen{SVG}
```





## Summary of successful solvers

Finally, we print a summary of which solvers successfully solved the problem.

```julia
solver_successes = [(solver in successful_solvers) ? "✔" : "✖" for solver in solvers_all];
```


```julia
using PrettyTables
io = IOBuffer()
println(io, "```@raw html")
pretty_table(io, reshape(solver_successes, 1, :); backend = :html,
    column_labels = getfield.(solvers_all, :name), alignment = :c)
println(io, "```")
Docs.Text(String(take!(io)))
```

```@raw html
<table>
  <thead>
    <tr class = "columnLabelRow">
      <th style = "font-weight: bold; text-align: center;">Default PolyAlgorithm</th>
      <th style = "font-weight: bold; text-align: center;">Newton Raphson</th>
      <th style = "font-weight: bold; text-align: center;">Newton Raphson (HagerZhang LineSearch)</th>
      <th style = "font-weight: bold; text-align: center;">Newton Raphson (MoreThuente LineSearch)</th>
      <th style = "font-weight: bold; text-align: center;">Newton Raphson (BackTracking LineSearch)</th>
      <th style = "font-weight: bold; text-align: center;">Newton Krylov with GMRES</th>
      <th style = "font-weight: bold; text-align: center;">DFSane</th>
      <th style = "font-weight: bold; text-align: center;">Trust Region</th>
      <th style = "font-weight: bold; text-align: center;">Trust Region (Dogleg)</th>
      <th style = "font-weight: bold; text-align: center;">Trust Region (NLsolve Update)</th>
      <th style = "font-weight: bold; text-align: center;">Trust Region (Nocedal Wright)</th>
      <th style = "font-weight: bold; text-align: center;">Trust Region (Hei)</th>
      <th style = "font-weight: bold; text-align: center;">Trust Region (Yuan)</th>
      <th style = "font-weight: bold; text-align: center;">Trust Region (Bastin)</th>
      <th style = "font-weight: bold; text-align: center;">Trust Region (Fan)</th>
      <th style = "font-weight: bold; text-align: center;">Levenberg-Marquardt</th>
      <th style = "font-weight: bold; text-align: center;">Levenberg-Marquardt with Cholesky</th>
      <th style = "font-weight: bold; text-align: center;">Levenberg-Marquardt (No Geodesic Accln.)</th>
      <th style = "font-weight: bold; text-align: center;">Levenberg-Marquardt (No Geodesic Accln.) with Cholesky</th>
      <th style = "font-weight: bold; text-align: center;">Newton Raphson [Sundials]</th>
      <th style = "font-weight: bold; text-align: center;">Newton Krylov [Sundials]</th>
      <th style = "font-weight: bold; text-align: center;">Newton Raphson with LineSearch [Sundials]</th>
      <th style = "font-weight: bold; text-align: center;">Newton Raphson [NLsolve.jl]</th>
      <th style = "font-weight: bold; text-align: center;">Trust Region [NLsolve.jl]</th>
      <th style = "font-weight: bold; text-align: center;">Modified Powell [MINPACK]</th>
      <th style = "font-weight: bold; text-align: center;">Levenberg-Marquardt [MINPACK]</th>
      <th style = "font-weight: bold; text-align: center;">Speed Mapping [SpeedMapping.jl]</th>
      <th style = "font-weight: bold; text-align: center;">Newton Raphson [PETSc]</th>
      <th style = "font-weight: bold; text-align: center;">Newton Raphson with QR [PETSc]</th>
      <th style = "font-weight: bold; text-align: center;">Newton Raphson with BackTracking [PETSc]</th>
      <th style = "font-weight: bold; text-align: center;">Newton Raphson with BackTracking &amp; QR [PETSc]</th>
      <th style = "font-weight: bold; text-align: center;">Trust Region [PETSc]</th>
      <th style = "font-weight: bold; text-align: center;">Newton Krylov with GMRES [PETSc]</th>
    </tr>
  </thead>
  <tbody>
    <tr class = "dataRow">
      <td style = "text-align: center;">✔</td>
      <td style = "text-align: center;">✔</td>
      <td style = "text-align: center;">✖</td>
      <td style = "text-align: center;">✖</td>
      <td style = "text-align: center;">✖</td>
      <td style = "text-align: center;">✖</td>
      <td style = "text-align: center;">✖</td>
      <td style = "text-align: center;">✖</td>
      <td style = "text-align: center;">✔</td>
      <td style = "text-align: center;">✖</td>
      <td style = "text-align: center;">✖</td>
      <td style = "text-align: center;">✖</td>
      <td style = "text-align: center;">✖</td>
      <td style = "text-align: center;">✖</td>
      <td style = "text-align: center;">✖</td>
      <td style = "text-align: center;">✔</td>
      <td style = "text-align: center;">✖</td>
      <td style = "text-align: center;">✔</td>
      <td style = "text-align: center;">✖</td>
      <td style = "text-align: center;">✔</td>
      <td style = "text-align: center;">✖</td>
      <td style = "text-align: center;">✖</td>
      <td style = "text-align: center;">✔</td>
      <td style = "text-align: center;">✔</td>
      <td style = "text-align: center;">✖</td>
      <td style = "text-align: center;">✖</td>
      <td style = "text-align: center;">✖</td>
      <td style = "text-align: center;">✖</td>
      <td style = "text-align: center;">✖</td>
      <td style = "text-align: center;">✖</td>
      <td style = "text-align: center;">✖</td>
      <td style = "text-align: center;">✖</td>
      <td style = "text-align: center;">✖</td>
    </tr>
  </tbody>
</table>
```





`TrustRegion` computes its steps with Moré's method by default, and stalls on this problem with
every radius update scheme. The equations are badly scaled (the Jacobian's condition number is
about 10¹⁴). With its default radius update, Moré's method stops making progress about 1.07
from the solution, and the same happens in 200-bit arithmetic, so rounding error is not the
cause. The Dogleg step (`TrustRegionDogleg`) reaches the solution, and so does Moré's method
once each equation is divided by its largest Jacobian entry.

None of the six PETSc SNES configurations solves this problem, for three different reasons.
The runs without a line search (plain Newton Raphson, with QR, and Newton-Krylov with GMRES)
stop after one iteration at a residual norm of about 9e8. PETSc's default divergence tolerance
ends a solve once the residual exceeds 10⁴ times the initial residual, and the first undamped
Newton step here raises it from about 292 to about 9e8. The native `NewtonRaphson`, which has no
such check, recovers from that step and converges. If the divergence tolerance is lifted
(`snes_divergence_tolerance = 1e30`), PETSc reports convergence by its relative criterion
(`snes_rtol`) at a residual norm of about 0.02, but the `PETScSNES` wrapper judges success only
by `abstol` and still returns `Failure`
([NonlinearSolve.jl#1318](https://github.com/SciML/NonlinearSolve.jl/issues/1318)). The
backtracking line-search and trust-region configurations exhaust PETSc's function-evaluation
limit at residual norms of about 280 and 200, much like the native line-search variants.

## Moré row-scaling control

These solves use the same starting point, Moré step, radius update, differentiation backend,
and tolerances as the raw `TrustRegion` benchmark. Each row weight is the inverse of the
largest absolute entry in that row of the initial Jacobian, with unit weight for a zero row.
The weights stay fixed throughout the solve. The guarded variant takes steps on the scaled
equations and checks convergence in the original equations by undoing the weights in the
termination norm. The table shows both residual infinity norms and the infinity-norm error
against an independent Newton solve of the original equations in 256-bit arithmetic.

```julia
import ForwardDiff
using NonlinearSolveBase: AbsNormSafeBestTerminationMode
using Test: @test, @testset

function dfn_scaled_residual!(out, u, weights)
    f!(out, u)
    for i in eachindex(out, weights)
        out[i] *= weights[i]
    end
    return nothing
end

dfn_scaling_results = let
    raw = testcase.prob
    residual = similar(raw.u0)
    jacobian = ForwardDiff.jacobian(f!, residual, raw.u0)
    row_maxima = vec(maximum(abs, jacobian; dims = 2))
    weights = [iszero(row_max) ? one(row_max) : inv(row_max) for row_max in row_maxima]
    scaled = NonlinearProblem(dfn_scaled_residual!, raw.u0, weights)
    guard = AbsNormSafeBestTerminationMode(r -> norm(r ./ weights, Inf); max_stalled_steps = 32)
    alg = only(solver.solver[:alg] for solver in solvers_all if solver.name == "Trust Region")

    reference = setprecision(BigFloat, 256) do
        tol = BigFloat("1e-30")
        prob = NonlinearProblem(f!, BigFloat.(testcase.true_sol))
        sol = solve(prob, NewtonRaphson(; autodiff = AutoForwardDiff(),
            linsolve = LinearSolve.GenericLUFactorization()); abstol = tol, reltol = tol)
        r = similar(sol.u)
        f!(r, sol.u)
        @assert SciMLBase.successful_retcode(sol) && norm(r, Inf) <= tol "DFN Newton reference failed"
        sol.u
    end

    cases = (("Raw", raw, nothing), ("Scaled", scaled, nothing), ("Scaled with guard", scaled, guard))
    [
        begin
            sol = solve(prob, alg; abstol, reltol, maxiters = 10000, termination_condition = mode)
            f!(residual, sol.u)
            (; case_name, abstol, reltol, retcode = sol.retcode,
                original_residual = norm(residual, Inf), scaled_residual = norm(weights .* residual, Inf),
                solution_error = Float64(norm(sol.u .- reference, Inf)))
        end
        for (abstol, reltol) in zip(abstols, reltols) for (case_name, prob, mode) in cases
    ]
end;

@testset "DFN guarded row scaling" begin
    for row in dfn_scaling_results
        row.case_name == "Scaled with guard" || continue
        @test SciMLBase.successful_retcode(row.retcode)
        @test row.original_residual <= row.abstol
        @test row.scaled_residual <= row.abstol
        @test row.solution_error <= row.abstol
    end
end
```

```
Test Summary:           | Pass  Total  Time
DFN guarded row scaling |   28     28  0.5s
Test.DefaultTestSet("DFN guarded row scaling", Any[], 28, false, false, tru
e, 1.798519604042154e9, 1.79851960456942e9, false, "/home/fleet/.local/shar
e/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/
benchmarks/NonlinearProblem/nonlinear_battery_problem.jmd", Random.Xoshiro(
0xd344f21e6fab7e7c, 0xdfa100a07a1ac6c8, 0x6a91483d79a5db2b, 0x54ed3afa1992f
df6, 0xd97afa09f13e0c65))
```



```julia
io = IOBuffer()
println(io, "```@raw html")
pretty_table(io, dfn_scaling_results; backend = :html,
    column_labels = ["Equations and termination", "Absolute tolerance", "Relative tolerance",
        "Return code", "Original residual", "Scaled residual", "Solution error"])
println(io, "```")
Docs.Text(String(take!(io)))
```

```@raw html
<table>
  <thead>
    <tr class = "columnLabelRow">
      <th style = "font-weight: bold; text-align: right;">Equations and termination</th>
      <th style = "font-weight: bold; text-align: right;">Absolute tolerance</th>
      <th style = "font-weight: bold; text-align: right;">Relative tolerance</th>
      <th style = "font-weight: bold; text-align: right;">Return code</th>
      <th style = "font-weight: bold; text-align: right;">Original residual</th>
      <th style = "font-weight: bold; text-align: right;">Scaled residual</th>
      <th style = "font-weight: bold; text-align: right;">Solution error</th>
    </tr>
  </thead>
  <tbody>
    <tr class = "dataRow">
      <td style = "text-align: right;">Raw</td>
      <td style = "text-align: right;">0.001</td>
      <td style = "text-align: right;">0.001</td>
      <td style = "text-align: right;">Stalled</td>
      <td style = "text-align: right;">0.00292543</td>
      <td style = "text-align: right;">0.00292543</td>
      <td style = "text-align: right;">0.475861</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: right;">Scaled</td>
      <td style = "text-align: right;">0.001</td>
      <td style = "text-align: right;">0.001</td>
      <td style = "text-align: right;">Success</td>
      <td style = "text-align: right;">1.48966e7</td>
      <td style = "text-align: right;">0.000347687</td>
      <td style = "text-align: right;">0.0771024</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: right;">Scaled with guard</td>
      <td style = "text-align: right;">0.001</td>
      <td style = "text-align: right;">0.001</td>
      <td style = "text-align: right;">Success</td>
      <td style = "text-align: right;">3.75793e-5</td>
      <td style = "text-align: right;">8.77102e-16</td>
      <td style = "text-align: right;">4.29677e-13</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: right;">Raw</td>
      <td style = "text-align: right;">0.000316228</td>
      <td style = "text-align: right;">0.000316228</td>
      <td style = "text-align: right;">Stalled</td>
      <td style = "text-align: right;">0.000752217</td>
      <td style = "text-align: right;">0.000752217</td>
      <td style = "text-align: right;">0.47586</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: right;">Scaled</td>
      <td style = "text-align: right;">0.000316228</td>
      <td style = "text-align: right;">0.000316228</td>
      <td style = "text-align: right;">Success</td>
      <td style = "text-align: right;">4.491e6</td>
      <td style = "text-align: right;">0.00010482</td>
      <td style = "text-align: right;">0.0358344</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: right;">Scaled with guard</td>
      <td style = "text-align: right;">0.000316228</td>
      <td style = "text-align: right;">0.000316228</td>
      <td style = "text-align: right;">Success</td>
      <td style = "text-align: right;">3.75793e-5</td>
      <td style = "text-align: right;">8.77102e-16</td>
      <td style = "text-align: right;">4.29677e-13</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: right;">Raw</td>
      <td style = "text-align: right;">0.0001</td>
      <td style = "text-align: right;">0.0001</td>
      <td style = "text-align: right;">Stalled</td>
      <td style = "text-align: right;">0.000279035</td>
      <td style = "text-align: right;">0.000279035</td>
      <td style = "text-align: right;">0.47586</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: right;">Scaled</td>
      <td style = "text-align: right;">0.0001</td>
      <td style = "text-align: right;">0.0001</td>
      <td style = "text-align: right;">Success</td>
      <td style = "text-align: right;">9.18008e5</td>
      <td style = "text-align: right;">2.14263e-5</td>
      <td style = "text-align: right;">0.0094652</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: right;">Scaled with guard</td>
      <td style = "text-align: right;">0.0001</td>
      <td style = "text-align: right;">0.0001</td>
      <td style = "text-align: right;">Success</td>
      <td style = "text-align: right;">3.75793e-5</td>
      <td style = "text-align: right;">8.77102e-16</td>
      <td style = "text-align: right;">4.29677e-13</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: right;">Raw</td>
      <td style = "text-align: right;">3.16228e-5</td>
      <td style = "text-align: right;">3.16228e-5</td>
      <td style = "text-align: right;">Stalled</td>
      <td style = "text-align: right;">0.000279029</td>
      <td style = "text-align: right;">0.000279029</td>
      <td style = "text-align: right;">0.47586</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: right;">Scaled</td>
      <td style = "text-align: right;">3.16228e-5</td>
      <td style = "text-align: right;">3.16228e-5</td>
      <td style = "text-align: right;">Success</td>
      <td style = "text-align: right;">9.18008e5</td>
      <td style = "text-align: right;">2.14263e-5</td>
      <td style = "text-align: right;">0.0094652</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: right;">Scaled with guard</td>
      <td style = "text-align: right;">3.16228e-5</td>
      <td style = "text-align: right;">3.16228e-5</td>
      <td style = "text-align: right;">Success</td>
      <td style = "text-align: right;">5.98899e-7</td>
      <td style = "text-align: right;">1.8108e-16</td>
      <td style = "text-align: right;">8.73114e-16</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: right;">Raw</td>
      <td style = "text-align: right;">1.0e-5</td>
      <td style = "text-align: right;">1.0e-5</td>
      <td style = "text-align: right;">Stalled</td>
      <td style = "text-align: right;">0.000279029</td>
      <td style = "text-align: right;">0.000279029</td>
      <td style = "text-align: right;">0.47586</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: right;">Scaled</td>
      <td style = "text-align: right;">1.0e-5</td>
      <td style = "text-align: right;">1.0e-5</td>
      <td style = "text-align: right;">Success</td>
      <td style = "text-align: right;">66849.3</td>
      <td style = "text-align: right;">1.56026e-6</td>
      <td style = "text-align: right;">0.000751204</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: right;">Scaled with guard</td>
      <td style = "text-align: right;">1.0e-5</td>
      <td style = "text-align: right;">1.0e-5</td>
      <td style = "text-align: right;">Success</td>
      <td style = "text-align: right;">5.98899e-7</td>
      <td style = "text-align: right;">1.8108e-16</td>
      <td style = "text-align: right;">8.73114e-16</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: right;">Raw</td>
      <td style = "text-align: right;">3.16228e-6</td>
      <td style = "text-align: right;">3.16228e-6</td>
      <td style = "text-align: right;">Stalled</td>
      <td style = "text-align: right;">0.000279029</td>
      <td style = "text-align: right;">0.000279029</td>
      <td style = "text-align: right;">0.47586</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: right;">Scaled</td>
      <td style = "text-align: right;">3.16228e-6</td>
      <td style = "text-align: right;">3.16228e-6</td>
      <td style = "text-align: right;">Success</td>
      <td style = "text-align: right;">66849.3</td>
      <td style = "text-align: right;">1.56026e-6</td>
      <td style = "text-align: right;">0.000751204</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: right;">Scaled with guard</td>
      <td style = "text-align: right;">3.16228e-6</td>
      <td style = "text-align: right;">3.16228e-6</td>
      <td style = "text-align: right;">Success</td>
      <td style = "text-align: right;">5.98899e-7</td>
      <td style = "text-align: right;">1.8108e-16</td>
      <td style = "text-align: right;">8.73114e-16</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: right;">Raw</td>
      <td style = "text-align: right;">1.0e-6</td>
      <td style = "text-align: right;">1.0e-6</td>
      <td style = "text-align: right;">Stalled</td>
      <td style = "text-align: right;">0.000279029</td>
      <td style = "text-align: right;">0.000279029</td>
      <td style = "text-align: right;">0.47586</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: right;">Scaled</td>
      <td style = "text-align: right;">1.0e-6</td>
      <td style = "text-align: right;">1.0e-6</td>
      <td style = "text-align: right;">Success</td>
      <td style = "text-align: right;">9861.01</td>
      <td style = "text-align: right;">2.30156e-7</td>
      <td style = "text-align: right;">0.000111739</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: right;">Scaled with guard</td>
      <td style = "text-align: right;">1.0e-6</td>
      <td style = "text-align: right;">1.0e-6</td>
      <td style = "text-align: right;">Success</td>
      <td style = "text-align: right;">5.98899e-7</td>
      <td style = "text-align: right;">1.8108e-16</td>
      <td style = "text-align: right;">8.73114e-16</td>
    </tr>
  </tbody>
</table>
```




## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/NonlinearProblem","nonlinear_battery_problem.jmd")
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
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/NonlinearProblem/Project.toml`
⌃ [47edcb42] ADTypes v1.25.0
  [2169fc97] AlgebraicMultigrid v2.0.2
  [6e4b80f9] BenchmarkTools v1.8.0
  [13f3f980] CairoMakie v0.15.17
⌃ [2b5f629d] DiffEqBase v7.23.2
  [f3b72e0c] DiffEqDevTools v5.0.0
  [a0c0ee7d] DifferentiationInterface v0.7.22
⌃ [7da242da] Enzyme v0.13.225
  [f6369f11] ForwardDiff v1.5.1
  [40713840] IncompleteLU v0.2.1
  [b964fa9f] LaTeXStrings v1.4.1
  [d3d80556] LineSearches v7.8.2
⌃ [7ed4a6bd] LinearSolve v5.21.0
  [4854310b] MINPACK v1.3.0
  [2774e3e8] NLsolve v5.0.2
⌃ [b7050fa9] NonlinearProblemLibrary v0.1.8
⌃ [8913a72c] NonlinearSolve v4.33.0
⌃ [be0214bd] NonlinearSolveBase v2.59.0
⌃ [5959db7a] NonlinearSolveFirstOrder v2.11.3
⌅ [ace2c81b] PETSc v0.4.14
  [91a5bcdd] Plots v1.41.11
  [98d1487c] PolyesterForwardDiff v0.1.5
  [08abe8d2] PrettyTables v3.5.1
  [f2c3362d] RecursiveFactorization v0.2.30
⌃ [0bca4576] SciMLBase v3.63.8
⌃ [b3e5b1b7] SciMLBenchmarkTools v1.2.0
⌃ [31c91b34] SciMLBenchmarks v0.2.2
⌃ [a6db7da4] SciMLLogging v2.1.0
  [efcf1570] Setfield v1.2.0
  [727e6d20] SimpleNonlinearSolve v2.15.4
  [9f842d2f] SparseConnectivityTracer v1.2.5
  [0a514795] SparseMatrixColorings v0.4.30
  [f1835b91] SpeedMapping v0.4.1
  [860ef19b] StableRNGs v1.1.0
⌃ [90137ffa] StaticArrays v1.9.26
  [10745b16] Statistics v1.11.5
⌃ [c3572dad] Sundials v6.10.0
⌃ [0c5d862f] Symbolics v7.53.4
  [37e2e46d] LinearAlgebra v1.12.0
  [2f01184e] SparseArrays v1.12.0
  [8dfed614] Test v1.11.0
Info Packages marked with ⌃ and ⌅ have new versions available. Those with ⌃ may be upgradable, but those with ⌅ are restricted by compatibility constraints from upgrading. To see why use `status --outdated`
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/NonlinearProblem/Manifest.toml`
⌃ [47edcb42] ADTypes v1.25.0
  [14f7f29c] AMD v0.5.4
  [621f4979] AbstractFFTs v1.5.0
  [6e696c72] AbstractPlutoDingetjes v1.4.1
  [1520ce14] AbstractTrees v0.4.5
  [7d9f7c33] Accessors v0.1.46
  [79e6a3ab] Adapt v4.8.1
  [4f381ef7] AdaptiveArrayPools v0.3.12
  [35492f91] AdaptivePredicates v1.2.0
  [2169fc97] AlgebraicMultigrid v2.0.2
  [66dad0bd] AliasTables v1.1.3
  [27a7e980] Animations v0.4.2
  [ec485272] ArnoldiMethod v0.4.0
  [4fba245c] ArrayInterface v7.31.0
  [67c07d97] Automa v1.2.0
  [13072b0f] AxisAlgorithms v1.1.0
  [39de3d68] AxisArrays v0.4.8
  [18cc8868] BaseDirs v1.4.0
  [6e4b80f9] BenchmarkTools v1.8.0
  [e2ed5e7c] Bijections v0.2.2
  [62783981] BitTwiddlingConvenienceFunctions v0.1.6
⌃ [70df07ce] BracketingNonlinearSolve v1.16.0
⌅ [fa961155] CEnum v0.5.0
  [2a0fbf3d] CPUSummary v0.2.7
  [96374032] CRlibm v1.2.0
  [159f3aea] Cairo v1.1.1
  [13f3f980] CairoMakie v0.15.17
⌃ [d360d2e6] ChainRulesCore v1.27.0
  [fb6a15b2] CloseOpenIntervals v0.1.13
  [6b39b394] CodecZstd v0.8.7
  [a2cac450] ColorBrewer v0.4.2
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
  [95dc2771] ComputePipeline v0.1.9
⌃ [2569d6c7] ConcreteStructs v0.2.8
  [187b0558] ConstructionBase v1.6.1
  [d38c429a] Contour v0.6.3
  [b7a15901] CoreMath v0.1.0
  [adafc99b] CpuId v0.3.3
  [a8cc5b0e] Crayons v4.2.0
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [927a84f5] DelaunayTriangulation v1.7.0
  [8bb1440f] DelimitedFiles v1.9.1
⌃ [2b5f629d] DiffEqBase v7.23.2
  [f3b72e0c] DiffEqDevTools v5.0.0
⌃ [77a26b50] DiffEqNoiseProcess v5.36.6
  [163ba53b] DiffResults v1.1.0
  [b552c78f] DiffRules v1.18.1
  [a0c0ee7d] DifferentiationInterface v0.7.22
  [b4f34e82] Distances v0.10.12
⌃ [31c24e10] Distributions v0.25.136
⌅ [ffbed154] DocStringExtensions v0.9.5
  [5b8099bc] DomainSets v0.8.3
  [7c1d4256] DynamicPolynomials v0.7.1
  [4e289a0a] EnumX v1.0.7
⌃ [7da242da] Enzyme v0.13.225
⌃ [f151be2c] EnzymeCore v0.8.29
  [429591f6] ExactPredicates v2.3.0
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [55351af7] ExproniconLite v0.10.16
  [c87230d0] FFMPEG v0.4.6
  [b86e33f2] FFTA v0.3.3
⌅ [7034ab61] FastBroadcast v1.5.2
  [9aa1b823] FastClosures v0.3.2
  [9ea80cae] FastInterpolations v0.4.20
⌃ [a4df4552] FastPower v1.5.2
  [5789e2e9] FileIO v1.20.0
  [8fc22ac5] FilePaths v0.9.0
⌃ [48062228] FilePathsBase v0.9.24
  [1a297f60] FillArrays v1.19.0
⌃ [64ca27bc] FindFirstFunctions v3.4.1
⌃ [6a86dc24] FiniteDiff v2.33.0
⌅ [53c48c17] FixedPointNumbers v0.8.6
  [1fa38f19] Format v1.3.7
  [f6369f11] ForwardDiff v1.5.1
  [b38be410] FreeType v4.1.1
  [663a7486] FreeTypeAbstraction v0.10.8
  [a85aefff] FunctionMaps v0.1.2
  [069b7b12] FunctionWrappers v1.1.3
⌃ [77dc65aa] FunctionWrappersWrappers v1.13.0
  [46192b85] GPUArraysCore v0.2.2
⌃ [61eb1bfa] GPUCompiler v1.23.1
  [28b8d3ca] GR v0.73.30
  [a0844989] Gamma v1.2.2
  [5c1252a2] GeometryBasics v0.5.13
  [a2bd30eb] Graphics v1.1.3
  [86223c79] Graphs v1.15.0
  [3955a311] GridLayoutBase v0.11.3
  [076d061b] HashArrayMappedTries v0.2.0
  [5880b2e8] HelpPlots v1.1.1
⌅ [eafb193a] Highlights v0.5.3
  [3e5b6fbb] HostCPUFeatures v0.1.18
  [34004b35] HypergeometricFunctions v0.3.31
  [615f187c] IfElse v0.1.1
  [2803e5a7] ImageAxes v0.6.12
  [c817782e] ImageBase v0.1.7
  [a09fc81d] ImageCore v0.10.5
  [82e4d734] ImageIO v0.6.10
  [bc367c6b] ImageMetadata v0.9.10
  [40713840] IncompleteLU v0.2.1
  [9b13fd28] IndirectArrays v1.0.0
  [d25df0c9] Inflate v0.1.5
  [842dd82b] InlineStrings v2.0.1
  [18e54dd8] IntegerMathUtils v0.1.4
  [a98d9a8b] Interpolations v0.16.3
⌃ [d1acc4aa] IntervalArithmetic v1.0.15
  [8197267c] IntervalSets v0.7.15
  [3587e190] InverseFunctions v0.1.18
  [41ab1584] InvertedIndices v1.3.1
  [92d709cd] IrrationalConstants v0.2.7
  [f1662d9f] Isoband v0.1.1
  [c8e1da08] IterTools v1.11.0
  [82899510] IteratorInterfaceExtensions v1.0.0
  [1019f520] JLFzf v0.1.11
  [692b3bcd] JLLWrappers v1.8.0
⌅ [682c06a0] JSON v0.21.4
  [ae98c720] Jieko v0.2.1
  [b835a17e] JpegTurbo v0.1.6
  [5ab0869b] KernelDensity v0.6.13
⌃ [ba0b0d4f] Krylov v0.10.13
⌃ [2faa5264] LHLFactorization v2.2.3
⌃ [929cbde3] LLVM v10.12.0
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.18
  [10f19ff3] LayoutPointers v0.1.17
⌃ [21706172] LazyJLLWrappers v1.2.7
  [8cdb02fc] LazyModules v0.3.1
⌃ [87fe0de2] LineSearch v0.1.21
  [d3d80556] LineSearches v7.8.2
⌃ [7ed4a6bd] LinearSolve v5.21.0
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [bdcacae8] LoopVectorization v0.12.178
  [4854310b] MINPACK v1.3.0
  [da04e1cc] MPI v0.20.29
  [3da0fdf6] MPIPreferences v0.1.12
  [1914dd2f] MacroTools v0.5.17
  [ee78f7c6] Makie v0.24.17
  [d125e4d3] ManualMemory v0.1.8
  [dbb5928d] MappedArrays v0.4.3
  [299715c1] MarchingCubes v0.1.11
  [a3da1e36] MatchMaker v1.3.3
  [0a4f8689] MathTeXEngine v0.6.9
⌃ [bb5d69b7] MaybeInplace v0.1.8
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
  [e94cdb99] MosaicViews v0.3.4
  [2e0e35c7] Moshi v0.3.13
⌃ [46d2c3a1] MuladdMacro v0.2.7
⌃ [102ac46a] MultivariatePolynomials v0.6.6
  [ffc61752] Mustache v1.1.0
  [d8a4904e] MutableArithmetics v1.9.5
  [d41bc354] NLSolversBase v8.0.1
  [2774e3e8] NLsolve v5.0.2
  [77ba4419] NaNMath v1.2.0
  [f09324ee] Netpbm v1.1.1
⌃ [b7050fa9] NonlinearProblemLibrary v0.1.8
⌃ [8913a72c] NonlinearSolve v4.33.0
⌃ [be0214bd] NonlinearSolveBase v2.59.0
⌃ [5959db7a] NonlinearSolveFirstOrder v2.11.3
⌃ [9a2c21bd] NonlinearSolveQuasiNewton v1.16.1
⌃ [26075421] NonlinearSolveSpectralMethods v1.9.0
⌅ [d8793406] ObjectFile v0.5.1
  [510215fc] Observables v0.5.7
  [6fe1bfb0] OffsetArrays v1.18.0
  [52e1d378] OpenEXR v0.3.3
  [bac558e1] OrderedCollections v2.0.3
  [90014a1f] PDMats v0.11.41
⌅ [ace2c81b] PETSc v0.4.14
  [f57f5aa1] PNGFiles v0.4.5
  [19eb6ba3] Packing v0.5.1
  [5432bcbf] PaddedViews v0.5.12
⌅ [69de0a69] Parsers v2.8.11
  [eebad327] PkgVersion v0.3.4
  [ccf2f8ad] PlotThemes v3.3.0
⌅ [995b91a9] PlotUtils v1.5.1
  [91a5bcdd] Plots v1.41.11
⌃ [e409e4f3] PoissonRandom v0.4.15
  [f517fe37] Polyester v0.7.19
  [98d1487c] PolyesterForwardDiff v0.1.5
  [1d0040c9] PolyesterWeave v0.2.2
  [647866c9] PolygonOps v0.1.2
  [2dfb63ee] PooledArrays v1.4.3
⌃ [d236fae5] PreallocationTools v1.7.2
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [27ebfcd6] Primes v0.5.7
  [92933f4c] ProgressMeter v1.13.0
  [43287f4e] PtrArrays v1.4.0
⌃ [0c0d3e7f] PureKLU v1.7.0
  [4b34888f] QOI v1.0.3
  [1fd47b50] QuadGK v2.11.3
  [b3c3ace0] RangeArrays v0.3.2
  [c84ed2f1] Ratios v0.4.5
⌃ [a3311ec8] ReactantCore v0.1.28
  [988b38a3] ReadOnlyArrays v0.2.0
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
⌃ [5eaf0fd0] RoundingEmulator v0.2.1
⌃ [7e49a35a] RuntimeGeneratedFunctions v0.5.27
  [fdea26ae] SIMD v3.10.1
  [94e857df] SIMDTypes v0.1.0
  [476501e8] SLEEFPirates v0.6.46
⌃ [0bca4576] SciMLBase v3.63.8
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
  [65257c39] ShaderAbstractions v0.5.2
  [992d4aef] Showoff v1.1.1
  [73760f76] SignedDistanceFields v0.4.1
  [727e6d20] SimpleNonlinearSolve v2.15.4
  [699a6c99] SimpleTraits v0.9.6
  [45858cf5] Sixel v0.1.7
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
⌃ [bd59d7e1] SparseBandedMatrices v1.4.1
⌃ [a57abbd0] SparseColumnPivotedQR v2.2.0
  [9f842d2f] SparseConnectivityTracer v1.2.5
  [0a514795] SparseMatrixColorings v0.4.30
  [276daf66] SpecialFunctions v2.9.2
⌅ [d9f839d0] SpecializedDeepcopy v0.2.2
  [f1835b91] SpeedMapping v0.4.1
  [860ef19b] StableRNGs v1.1.0
  [cae243ae] StackViews v0.1.2
⌃ [0c0c59c1] StarAlgebras v0.4.6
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
  [53d494c1] StructIO v0.3.1
⌃ [c3572dad] Sundials v6.10.0
⌃ [2efcf032] SymbolicIndexingInterface v0.3.57
⌃ [19f23fe9] SymbolicLimits v1.2.3
⌃ [d1185830] SymbolicUtils v4.57.2
⌃ [0c5d862f] Symbolics v7.53.4
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [62fd8b95] TensorCore v0.1.1
  [8ea1fca8] TermInterface v2.0.1
⌃ [8290d209] ThreadingUtilities v0.5.7
  [731e570b] TiffImages v0.11.10
  [a759f4b9] TimerOutputs v1.2.3
  [e689c965] Tracy v0.1.6
  [3bb67fe8] TranscodingStreams v0.11.3
  [d5829a12] TriangularSolve v0.2.6
  [981d1d27] TriplotBase v0.1.0
  [781d530d] TruncatedStacktraces v1.4.0
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
  [b8865327] UnicodePlots v3.9.0
  [1986cc42] Unitful v1.29.0
  [41fe7b60] Unzip v0.2.0
  [3d5dd08c] VectorizationBase v0.21.74
  [33b4df10] VectorizedRNG v0.2.26
  [d30d5f5c] WeakCacheSets v0.1.1
  [44d3d7a6] Weave v0.10.12
  [e3aaa7dc] WebP v0.1.3
  [efce3f68] WoodburyMatrices v1.1.0
  [ddb6d928] YAML v0.4.18
⌃ [6e34b625] Bzip2_jll v1.0.10
  [4e9b3aee] CRlibm_jll v1.0.3+0
  [83423d85] Cairo_jll v1.18.8+1
  [a38c48d9] CoreMath_jll v0.1.0+0
  [ee1fde0b] Dbus_jll v1.16.2+0
⌅ [5ae413db] EarCut_jll v2.2.4+0
⌅ [7cc45869] Enzyme_jll v0.0.318+0
  [2702e6a9] EpollShim_jll v0.0.20230411+1
  [2e619515] Expat_jll v2.11.0+0
  [b22a6f82] FFMPEG_jll v9.1.0+0
⌃ [a3f928ae] Fontconfig_jll v2.18.4+0
⌅ [d7e528f0] FreeType2_jll v2.14.3+1
  [559328eb] FriBidi_jll v1.0.19+0
  [0656b61e] GLFW_jll v3.5.1+0
  [d2c73de3] GR_jll v0.73.30+0
⌅ [b0724c58] GettextRuntime_jll v0.22.4+0
  [61579ee1] Ghostscript_jll v10.8.0+0
  [59f7168a] Giflib_jll v6.1.3+0
⌃ [7746bdde] Glib_jll v2.90.2+0
  [3b182d85] Graphite2_jll v1.3.16+0
⌃ [0234f1f7] HDF5_jll v2.3.0+0
⌅ [5bee2580] HYPRE64_jll v3.1.0+3
⌅ [0a602bbd] HYPRE_jll v3.1.2+0
  [2e76f6c2] HarfBuzz_jll v100.15002.0+0
  [e33a78d0] Hwloc_jll v2.16.0+0
  [905a6f67] Imath_jll v3.2.2+0
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
  [83cbd138] Jansson_jll v2.14.1+0
⌃ [aacddb02] JpegTurbo_jll v3.2.1+0
  [c1c5ebd0] LAME_jll v4.1.0
  [88015f11] LERC_jll v4.3.1
  [dad2f222] LLVMExtra_jll v0.0.62+0
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
  [ad6e5548] LibTracyClient_jll v0.13.1+0
⌅ [e9f186c6] Libffi_jll v3.4.7+0
  [7e76a0d4] Libglvnd_jll v1.7.2+0
⌃ [94ce4f54] Libiconv_jll v1.18.1
  [4b2f31a3] Libmount_jll v2.42.4+0
  [89763e89] Libtiff_jll v4.7.3+0
  [38a345b3] Libuuid_jll v2.42.4+0
  [d00139f3] METIS_jll v5.1.4+1
  [856f044c] MKL_jll v2025.2.0+0
⌃ [b5ada748] MPIABI_jll v1.0.1+0
⌃ [7cb0a576] MPICH_jll v5.0.3+0
  [f1f71cc9] MPItrampoline_jll v5.5.7+0
  [ca64183c] MUMPS_jll v5.9.6+0
  [9237b28f] MicrosoftMPI_jll v10.1.5+0
  [e7412a2a] Ogg_jll v1.3.6+0
  [656ef2d0] OpenBLAS32_jll v0.3.34+2
  [6cdc7f73] OpenBLASConsistentFPCSR_jll v0.3.34+0
  [18a262bb] OpenEXR_jll v3.5.5+0
⌅ [95196869] OpenJPH_jll v0.32.0+0
  [fe0851c0] OpenMPI_jll v5.0.14+0
  [efe28fd5] OpenSpecFun_jll v0.5.6+0
  [91d4177d] Opus_jll v1.6.1+0
  [6b5a15aa] P4est_jll v2.8.10+0
  [b247a4be] PARMETIS_jll v4.0.9+0
  [8fa3689e] PETSc_jll v3.25.8+0
  [36c8627f] Pango_jll v1.58.3+0
  [30392449] Pixman_jll v0.46.4+0
  [c0090381] Qt6Base_jll v6.10.2+2
  [629bc702] Qt6Declarative_jll v6.10.2+2
  [ce943373] Qt6ShaderTools_jll v6.10.2+1
  [6de9746b] Qt6Svg_jll v6.10.2+0
  [e99dba38] Qt6Wayland_jll v6.10.2+1
  [f50d1b31] Rmath_jll v0.5.2+0
  [aabda75e] SCALAPACK32_jll v2.2.302+0
  [a8d0f55d] SCOTCH_jll v7.0.11+0
  [fb77eaff] Sundials_jll v7.9.0+0
  [9a1356b0] SuperLU_DIST_jll v9.3.2+0
⌃ [b47fdcd6] TetGen_jll v1.6.2+0
  [5639c1d2] Triangle_jll v1.6.3+2
  [a44049a8] Vulkan_Loader_jll v1.3.243+0
  [a2964d1f] Wayland_jll v1.24.0+0
⌃ [02c8fc9c] XML2_jll v2.15.6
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
  [b792d7bf] cminpack_jll v1.3.12+0
  [c4b69c83] dlfcn_win32_jll v1.4.3
  [35ca27e7] eudev_jll v3.2.14+0
⌅ [214eeab7] fzf_jll v0.61.1+0
  [9a68df92] isoband_jll v0.2.4+0
  [477f73a3] libaec_jll v1.1.8+0
  [a4ae2306] libaom_jll v3.15.3+0
  [0ac62f75] libass_jll v0.17.5+0
  [1183f4f0] libdecor_jll v0.2.2+0
  [46979653] libdeflate_jll v1.27.0+0
  [8e53e030] libdrm_jll v2.4.134+0
  [2db6ffa8] libevdev_jll v1.13.4+0
  [f638f0a6] libfdk_aac_jll v3.0.0+0
  [36db933b] libinput_jll v1.30.4+0
  [b53b4c65] libpng_jll v1.6.59+1
  [075b6546] libsixel_jll v1.80.702+0
  [9a156e7d] libva_jll v2.24.1+0
  [f27f6e37] libvorbis_jll v1.3.8+0
  [c5f90fcd] libwebp_jll v1.6.1+0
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
  [8bf52ea8] CRC32c v1.11.0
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
  [1a1011a3] SharedArrays v1.11.0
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

