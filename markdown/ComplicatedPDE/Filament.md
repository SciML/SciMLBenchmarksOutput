---
author: "dextorious, Chris Rackauckas"
title: "Filament Work-Precision Diagrams"
---


# Filament Benchmark

In this notebook we will benchmark a real-world biological model from a paper entitled [Magnetic dipole with a flexible tail as a self-propelling microdevice](https://doi.org/10.1103/PhysRevE.85.041502). This is a system of PDEs representing a Kirchhoff model of an elastic rod, where the equations of motion are given by the Rouse approximation with free boundary conditions.

## Model Implementation

First we will show the full model implementation. It is not necessary to understand the full model specification in order to understand the benchmark results, but it's all contained here for completeness. The model is highly optimized, with all internal vectors pre-cached, loops unrolled for efficiency (along with `@simd` annotations), a pre-defined Jacobian, all matrix multiplications in-place, etc. Thus this model is a good stand-in for other optimized PDE solving cases.

The model is thus defined as follows:

```julia
using OrdinaryDiffEq, ODEInterfaceDiffEq, Sundials, DiffEqDevTools, LSODA, LinearSolve
using OrdinaryDiffEqBDF, OrdinaryDiffEqExponentialRK, OrdinaryDiffEqExtrapolation,
    OrdinaryDiffEqFIRK, OrdinaryDiffEqLowOrderRK, OrdinaryDiffEqRosenbrock,
    OrdinaryDiffEqSDIRK, OrdinaryDiffEqStabilizedRK
using SciMLLogging, ADTypes
using LinearAlgebra, RecursiveFactorization
using Plots
gr()
```

```
Plots.GRBackend()
```



```julia
const T = Float64
abstract type AbstractFilamentCache end
abstract type AbstractMagneticForce end
abstract type AbstractInextensibilityCache end
abstract type AbstractSolver end
abstract type AbstractSolverCache end
```


```julia
struct FerromagneticContinuous <: AbstractMagneticForce
    ω::T
    F::Vector{T}
end

mutable struct FilamentCache{
    MagneticForce <: AbstractMagneticForce,
    InextensibilityCache <: AbstractInextensibilityCache,
    SolverCache <: AbstractSolverCache
} <: AbstractFilamentCache
    N::Int
    μ::T
    Cm::T
    x::SubArray{T, 1, Vector{T}, Tuple{StepRange{Int, Int}}, true}
    y::SubArray{T, 1, Vector{T}, Tuple{StepRange{Int, Int}}, true}
    z::SubArray{T, 1, Vector{T}, Tuple{StepRange{Int, Int}}, true}
    A::Matrix{T}
    P::InextensibilityCache
    F::MagneticForce
    Sc::SolverCache
end
```


```julia
struct NoHydroProjectionCache <: AbstractInextensibilityCache
    J::Matrix{T}
    P::Matrix{T}
    J_JT::Matrix{T}
    J_JT_LDLT::LinearAlgebra.LDLt{T, SymTridiagonal{T, Vector{T}}}
    P0::Matrix{T}

    function NoHydroProjectionCache(N::Int)
        new(
            zeros(N, 3*(N+1)),          # J
            zeros(3*(N+1), 3*(N+1)),    # P
            zeros(N, N),                 # J_JT
            LinearAlgebra.LDLt(SymTridiagonal(zeros(N), zeros(N - 1))),
            zeros(N, 3*(N+1))
        )
    end
end
```


```julia
struct DiffEqSolverCache <: AbstractSolverCache
    S1::Vector{T}
    S2::Vector{T}

    DiffEqSolverCache(N::Integer) = new(zeros(T, 3*(N+1)), zeros(T, 3*(N+1)))
end
```


```julia
function FilamentCache(N = 20; Cm = 32, ω = 200, Solver = SolverDiffEq)
    InextensibilityCache = NoHydroProjectionCache
    SolverCache = DiffEqSolverCache
    tmp = zeros(3*(N+1))
    FilamentCache{FerromagneticContinuous, InextensibilityCache, SolverCache}(
        N, N+1, Cm, view(tmp, 1:3:(3 * (N + 1))),
        view(tmp, 2:3:(3 * (N + 1))), view(tmp, 3:3:(3 * (N + 1))),
        zeros(3*(N+1), 3*(N+1)), # A
        InextensibilityCache(N), # P
        FerromagneticContinuous(ω, zeros(3*(N+1))),
        SolverCache(N)
    )
end
```

```
Main.var"##WeaveSandBox#277".FilamentCache
```



```julia
function stiffness_matrix!(f::AbstractFilamentCache)
    N, μ, A = f.N, f.μ, f.A
    @inbounds for j in axes(A, 2), i in axes(A, 1)

        A[i, j] = j == i ? 1 : 0
    end
    @inbounds for i in 1:3
        A[i, i] = 1
        A[i, 3 + i] = -2
        A[i, 6 + i] = 1

        A[3 + i, i] = -2
        A[3 + i, 3 + i] = 5
        A[3 + i, 6 + i] = -4
        A[3 + i, 9 + i] = 1

        A[3 * (N - 1) + i, 3 * (N - 3) + i] = 1
        A[3 * (N - 1) + i, 3 * (N - 2) + i] = -4
        A[3 * (N - 1) + i, 3 * (N - 1) + i] = 5
        A[3 * (N - 1) + i, 3 * N + i] = -2

        A[3 * N + i, 3 * (N - 2) + i] = 1
        A[3 * N + i, 3 * (N - 1) + i] = -2
        A[3 * N + i, 3 * N + i] = 1

        for j in 2:(N - 2)
            A[3 * j + i, 3 * j + i] = 6
            A[3 * j + i, 3 * (j - 1) + i] = -4
            A[3 * j + i, 3 * (j + 1) + i] = -4
            A[3 * j + i, 3 * (j - 2) + i] = 1
            A[3 * j + i, 3 * (j + 2) + i] = 1
        end
    end
    rmul!(A, -μ^4)
    nothing
end
```

```
stiffness_matrix! (generic function with 1 method)
```



```julia
function update_separate_coordinates!(f::AbstractFilamentCache, r)
    N, x, y, z = f.N, f.x, f.y, f.z
    @inbounds for i in 1:length(x)
        x[i] = r[3 * i - 2]
        y[i] = r[3 * i - 1]
        z[i] = r[3 * i]
    end
    nothing
end

function update_united_coordinates!(f::AbstractFilamentCache, r)
    N, x, y, z = f.N, f.x, f.y, f.z
    @inbounds for i in 1:length(x)
        r[3 * i - 2] = x[i]
        r[3 * i - 1] = y[i]
        r[3 * i] = z[i]
    end
    nothing
end

function update_united_coordinates(f::AbstractFilamentCache)
    r = zeros(T, 3*length(f.x))
    update_united_coordinates!(f, r)
    r
end
```

```
update_united_coordinates (generic function with 1 method)
```



```julia
function initialize!(initial_conf_type::Symbol, f::AbstractFilamentCache)
    N, x, y, z = f.N, f.x, f.y, f.z
    if initial_conf_type == :StraightX
        x .= range(0, stop = 1, length = N+1)
        y .= 0
        z .= 0
    else
        error("Unknown initial configuration requested.")
    end
    update_united_coordinates(f)
end
```

```
initialize! (generic function with 1 method)
```



```julia
function magnetic_force!(::FerromagneticContinuous, f::AbstractFilamentCache, t)
    # TODO: generalize this for different magnetic fields as well
    N, μ, Cm, ω, F = f.N, f.μ, f.Cm, f.F.ω, f.F.F
    F[1] = -μ * Cm * cos(ω*t)
    F[2] = -μ * Cm * sin(ω*t)
    F[3 * (N + 1) - 2] = μ * Cm * cos(ω*t)
    F[3 * (N + 1) - 1] = μ * Cm * sin(ω*t)
    nothing
end
```

```
magnetic_force! (generic function with 1 method)
```



```julia
struct SolverDiffEq <: AbstractSolver end

function (f::FilamentCache)(dr, r, p, t)
    @views f.x, f.y, f.z = r[1:3:end], r[2:3:end], r[3:3:end]
    jacobian!(f)
    projection!(f)
    magnetic_force!(f.F, f, t)
    A, P, F, S1, S2 = f.A, f.P.P, f.F.F, f.Sc.S1, f.Sc.S2

    # implement dr = P * (A*r + F) in an optimized way to avoid temporaries
    mul!(S1, A, r)
    S1 .+= F
    mul!(S2, P, S1)
    copyto!(dr, S2)
    return dr
end
```


```julia
function jacobian!(f::FilamentCache)
    N, x, y, z, J = f.N, f.x, f.y, f.z, f.P.J
    @inbounds for i in 1:N
        J[i, 3 * i - 2] = -2 * (x[i + 1]-x[i])
        J[i, 3 * i - 1] = -2 * (y[i + 1]-y[i])
        J[i, 3 * i] = -2 * (z[i + 1]-z[i])
        J[i, 3 * (i + 1) - 2] = 2 * (x[i + 1]-x[i])
        J[i, 3 * (i + 1) - 1] = 2 * (y[i + 1]-y[i])
        J[i, 3 * (i + 1)] = 2 * (z[i + 1]-z[i])
    end
    nothing
end
```

```
jacobian! (generic function with 1 method)
```



```julia
function projection!(f::FilamentCache)
    # implement P[:] = I - J'/(J*J')*J in an optimized way to avoid temporaries
    J, P, J_JT, J_JT_LDLT, P0 = f.P.J, f.P.P, f.P.J_JT, f.P.J_JT_LDLT, f.P.P0
    mul!(J_JT, J, J')
    LDLt_inplace!(J_JT_LDLT, J_JT)
    ldiv!(P0, J_JT_LDLT, J)
    mul!(P, P0', J)
    subtract_from_identity!(P)
    nothing
end
```

```
projection! (generic function with 1 method)
```



```julia
function subtract_from_identity!(A)
    lmul!(-1, A)
    @inbounds for i in 1:size(A, 1)
        A[i, i] += 1
    end
    nothing
end
```

```
subtract_from_identity! (generic function with 1 method)
```



```julia
function LDLt_inplace!(L::LinearAlgebra.LDLt{T, <:SymTridiagonal}, A::Matrix{T}) where {T <: Real}
    n = size(A, 1)
    dv, ev = L.data.dv, L.data.ev
    @inbounds for (i, d) in enumerate(diagind(A))
        dv[i] = A[d]
    end
    @inbounds for (i, d) in enumerate(diagind(A, -1))
        ev[i] = A[d]
    end
    @inbounds @simd for i in 1:(n - 1)
        ev[i] /= dv[i]
        dv[i + 1] -= abs2(ev[i]) * dv[i]
    end
    L
end
```

```
LDLt_inplace! (generic function with 1 method)
```





# Investigating the model

Let's take a look at what results of the model look like:

```julia
function run(::SolverDiffEq; N = 20, Cm = 32, ω = 200, time_end = 1.0,
        solver = TRBDF2(autodiff = AutoFiniteDiff()), reltol = 1e-6, abstol = 1e-6)
    f = FilamentCache(N, Solver = SolverDiffEq, Cm = Cm, ω = ω)
    r0 = initialize!(:StraightX, f)
    stiffness_matrix!(f)
    prob = ODEProblem(ODEFunction(f, jac = (J, u, p, t)->(mul!(J, f.P.P, f.A); nothing)), r0, (
        0.0, time_end))
    sol = solve(prob, solver, dense = false, reltol = reltol, abstol = abstol)
end
```

```
run (generic function with 1 method)
```





This method runs the model with the `TRBDF2` method and the default parameters.

```julia
sol = run(SolverDiffEq())
plot(sol, vars = (0, 25))
```

![](figures/Filament_17_1.png)



# Work-Precision Diagrams

Now let's build the problem and solve it once at high accuracy to get a
reference solution. The `ODEFunction` is given the approximate Jacobian
`J = P*A`, the same one the `run` helper passes; the implicit solvers in the
diagrams below pick it up from the problem. `J = P*A` is approximate because
the projection `P` is recomputed from the state `r` on every RHS evaluation,
so the true Jacobian contains additional `dP/dr` terms that `P*A` omits.

```julia
N=20
f = FilamentCache(N, Solver = SolverDiffEq)
r0 = initialize!(:StraightX, f)
stiffness_matrix!(f)
filament_jac! = let f = f
    (J, u, p, t) -> (mul!(J, f.P.P, f.A); nothing)
end
prob = ODEProblem(ODEFunction{true, SciMLBase.FullSpecialize}(f, jac = filament_jac!), r0, (0.0, 0.01))

sol = solve(prob, Vern9(), reltol = 1e-14, abstol = 1e-14)
test_sol = TestSolution(sol);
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





## Omissions

```julia
abstols=1 ./ 10 .^ (3:8)
reltols=1 ./ 10 .^ (3:8)
setups = [
    Dict(:alg => CVODE_BDF()),
    Dict(:alg => Rosenbrock23(autodiff = AutoFiniteDiff())),
    Dict(:alg => Rodas4(autodiff = AutoFiniteDiff())),
    Dict(:alg => radau()),
    Dict(:alg=>Exprb43(autodiff = AutoFiniteDiff())),
    Dict(:alg=>Exprb32(autodiff = AutoFiniteDiff())),
    Dict(:alg=>ImplicitEulerExtrapolation(autodiff = AutoFiniteDiff())),
    Dict(:alg=>ImplicitDeuflhardExtrapolation(autodiff = AutoFiniteDiff())),
    Dict(:alg=>ImplicitHairerWannerExtrapolation(autodiff = AutoFiniteDiff()))
];

wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol,
    maxiters = Int(1e6), verbose = SciMLLogging.None())
plot(wp)
```



This cell is not evaluated in the current build. It keeps the setups for
`Rosenbrock23`, `Rodas4`, `Exprb32`, `Exprb43` and the extrapolation methods,
which are left out of the diagrams below; `radau` is also left out of the
high-tolerance sections.

The EPIRK methods are not part of the diagrams. The fixed-step `EPIRK4s3B`
solve below is kept to track them and prints its result.

```julia
try
    sol = solve(prob, EPIRK4s3B(autodiff = AutoFiniteDiff()), dt = 2^-3)
catch e
    println("EPIRK4s3B failed: $e")
end
```

```
retcode: Success
Interpolation: 3rd order Hermite
t: 2-element Vector{Float64}:
 0.0
 0.01
u: 2-element Vector{Vector{Float64}}:
 [0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.1, 0.0, 0.0, 0.15  …  0.0, 0.9, 0.0, 0.0
, 0.95, 0.0, 0.0, 1.0, 0.0, 0.0]
 [1.6463275187551228e-13, 1.0998846082335807, 0.0, 0.050000000000171005, 0.
8706804191458993, 0.0, 0.100000000000171, 0.6579384064187387, 0.0, 0.150000
00000017016  …  0.0, 0.9000000000001562, -0.6579384064195534, 0.0, 0.950000
000000152, -0.870680419146801, 0.0, 1.0000000000001537, -1.0998846082345684
, 0.0]
```





In the diagrams they would be called like:

```julia
abstols=1 ./ 10 .^ (3:5)
reltols=1 ./ 10 .^ (3:5)
setups = [
    Dict(:alg => CVODE_BDF()),
    Dict(:alg => HochOst4(), :dts=>2.0 .^ (-3:-1:-5)),
    Dict(:alg => EPIRK4s3B(), :dts=>2.0 .^ (-3:-1:-5)),
    Dict(:alg => EXPRB53s3(), :dts=>2.0 .^ (-3:-1:-5))
];

wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol,
    maxiters = Int(1e6), verbose = SciMLLogging.None())
plot(wp)
```



## High Tolerance (Low Accuracy)

### Endpoint Error

```julia
abstols=1 ./ 10 .^ (3:8)
reltols=1 ./ 10 .^ (3:8)
setups = [
    Dict(:alg => CVODE_BDF()),
    Dict(:alg => BS3()),
    Dict(:alg => Tsit5()),
    Dict(:alg => ImplicitEuler(autodiff = AutoFiniteDiff())),
    Dict(:alg => Trapezoid(autodiff = AutoFiniteDiff())),
    Dict(:alg => TRBDF2(autodiff = AutoFiniteDiff())),
    Dict(:alg => rodas()),
    Dict(:alg => dop853()),
    Dict(:alg => lsoda()),
    Dict(:alg => ROCK2()),
    Dict(:alg => ROCK4()),
    Dict(:alg => ESERK5()),
    Dict(:alg => RKC()),
    Dict(:alg => TSRKC3())
];

wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol,
    maxiters = Int(1e6), verbose = SciMLLogging.None())
plot(wp)
```

![](figures/Filament_23_1.png)

```julia
wp_verdict(wp)
```

```
Summary computed from the final errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): dop853 at abstol 0.001, 0.0001, 1.0e-5, 1.0e-6, 1.0e-7, 1.0e-8
  Smallest error reached, most accurate first: ESERK5 (1.19e-9) ≈ ROCK2 (1.39e-9) < TSRKC3 (1.79e-9) ≈ ROCK4 (1.81e-9) < BS3 (2.6e-9) < Tsit5 (4.88e-9) < lsoda (8.41e-8) < CVODE_BDF (1.94e-7) < RKC (2.74e-7) < Trapezoid (6.02e-7) < rodas (8.2e-7) < TRBDF2 (1.58e-5) < ImplicitEuler (2.07e-5)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    ESERK5: 1 of 6 usable runs: 1.19e-9 (0.735 s)
    ROCK2: 2 of 6 usable runs: 1.39e-9 (0.0915 s), 1.35e-7 (0.0252 s)
    TSRKC3: 3 of 6 usable runs: 1.79e-9 (0.0331 s), 1.76e-8 (0.0215 s), 1.71e-7 (0.0143 s)
    CVODE_BDF: 6 of 6 usable runs: 1.94e-7 (0.00476 s), 9.15e-7 (0.00453 s), 4.31e-6 (0.00282 s), 0.000175 (0.00268 s), 0.000272 (0.00134 s), 0.00118 (0.00147 s)
    Trapezoid: 1 of 6 usable runs: 5.2e-5 (0.00274 s)
    BS3: none of 6 usable runs (every run is beaten)
    Tsit5: none of 6 usable runs (every run is beaten)
    ImplicitEuler: none of 6 usable runs (every run is beaten)
    TRBDF2: none of 6 usable runs (every run is beaten)
    rodas: none of 6 usable runs (every run is beaten)
    lsoda: none of 6 usable runs (every run is beaten)
    ROCK4: none of 6 usable runs (every run is beaten)
    RKC: none of 6 usable runs (every run is beaten)
```



```julia
abstols=1 ./ 10 .^ (3:8)
reltols=1 ./ 10 .^ (3:8)
setups = [
    Dict(:alg => CVODE_BDF()),
    Dict(:alg => ImplicitEuler(autodiff = AutoFiniteDiff())),
    Dict(:alg => TRBDF2(autodiff = AutoFiniteDiff())),
    Dict(:alg => KenCarp3(autodiff = AutoFiniteDiff())),
    Dict(:alg => KenCarp4(autodiff = AutoFiniteDiff())),
    Dict(:alg => Kvaerno3(autodiff = AutoFiniteDiff())),
    Dict(:alg => Kvaerno4(autodiff = AutoFiniteDiff())),
    Dict(:alg => ABDF2(autodiff = AutoFiniteDiff())),
    Dict(:alg => QNDF(autodiff = AutoFiniteDiff())),
    Dict(:alg => NordsieckBDF(autodiff = AutoFiniteDiff())),
    Dict(:alg => RadauIIA5(autodiff = AutoFiniteDiff()))
];

wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol,
    maxiters = Int(1e6), verbose = SciMLLogging.None())
plot(wp)
```

![](figures/Filament_25_1.png)

```julia
wp_verdict(wp)
```

```
Summary computed from the final errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: Kvaerno4 (7.63e-9) < QNDF (1.55e-8) ≈ RadauIIA5 (1.65e-8) < KenCarp4 (2.25e-8) < NordsieckBDF (9.17e-8) < CVODE_BDF (1.94e-7) < KenCarp3 (8.93e-7) ≈ ABDF2 (9.35e-7) ≈ Kvaerno3 (1.04e-6) < TRBDF2 (1.58e-5) < ImplicitEuler (2.07e-5)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    Kvaerno4: 2 of 6 usable runs: 7.63e-9 (0.0274 s), 1.02e-8 (0.0241 s)
    QNDF: 4 of 6 usable runs: 1.55e-8 (0.00329 s), 1.09e-7 (0.00218 s), 1.97e-6 (0.0015 s), 1.54e-5 (0.00128 s)
    NordsieckBDF: 4 of 6 usable runs: 9.17e-8 (0.00205 s), 4.48e-7 (0.00178 s), 2.33e-6 (0.00119 s), 0.000186 (0.00129 s)
    CVODE_BDF: 1 of 6 usable runs: 0.000272 (0.00134 s)
    ImplicitEuler: none of 6 usable runs (every run is beaten)
    TRBDF2: none of 6 usable runs (every run is beaten)
    KenCarp3: none of 6 usable runs (every run is beaten)
    KenCarp4: none of 6 usable runs (every run is beaten)
    Kvaerno3: none of 6 usable runs (every run is beaten)
    ABDF2: none of 6 usable runs (every run is beaten)
    RadauIIA5: none of 6 usable runs (every run is beaten)
```



```julia
abstols=1 ./ 10 .^ (3:8)
reltols=1 ./ 10 .^ (3:8)
setups = [
    Dict(:alg => CVODE_BDF()),
    Dict(:alg => CVODE_BDF(linear_solver = :GMRES)),
    Dict(:alg => TRBDF2(autodiff = AutoFiniteDiff())),
    Dict(:alg => TRBDF2(autodiff = AutoFiniteDiff(), linsolve = KrylovJL_GMRES())),
    Dict(:alg => KenCarp4(autodiff = AutoFiniteDiff())),
    Dict(:alg => KenCarp4(autodiff = AutoFiniteDiff(), linsolve = KrylovJL_GMRES()))
];

names = [
    "CVODE-BDF",
    "CVODE-BDF (GMRES)",
    "TRBDF2",
    "TRBDF2 (GMRES)",
    "KenCarp4",
    "KenCarp4 (GMRES)"
];

wp = WorkPrecisionSet(prob, abstols, reltols, setups; names = names, appxsol = test_sol,
    maxiters = Int(1e6), verbose = SciMLLogging.None())
plot(wp)
```

![](figures/Filament_27_1.png)

```julia
wp_verdict(wp)
```

```
Summary computed from the final errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: KenCarp4 (2.25e-8) < CVODE-BDF (GMRES) (6.42e-8) < CVODE-BDF (1.94e-7) < KenCarp4 (GMRES) (1.83e-6) < TRBDF2 (1.58e-5) < TRBDF2 (GMRES) (8.78e-5)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    KenCarp4: 3 of 6 usable runs: 2.25e-8 (0.0211 s), 3.17e-8 (0.0234 s), 4.7e-8 (0.0178 s)
    CVODE-BDF: 6 of 6 usable runs: 1.94e-7 (0.00477 s), 9.15e-7 (0.00454 s), 4.31e-6 (0.00284 s), 0.000175 (0.00269 s), 0.000272 (0.00134 s), 0.00118 (0.00147 s)
    CVODE-BDF (GMRES): none of 6 usable runs (every run is beaten)
    TRBDF2: none of 6 usable runs (every run is beaten)
    TRBDF2 (GMRES): none of 6 usable runs (every run is beaten)
    KenCarp4 (GMRES): none of 6 usable runs (every run is beaten)
```





### Timeseries Error

```julia
abstols=1 ./ 10 .^ (3:8)
reltols=1 ./ 10 .^ (3:8)
setups = [
    Dict(:alg => CVODE_BDF()),
    Dict(:alg => Trapezoid(autodiff = AutoFiniteDiff())),
    Dict(:alg => TRBDF2(autodiff = AutoFiniteDiff())),
    Dict(:alg => rodas()),
    Dict(:alg => lsoda()),
    Dict(:alg => KenCarp3(autodiff = AutoFiniteDiff())),
    Dict(:alg => KenCarp4(autodiff = AutoFiniteDiff())),
    Dict(:alg => Kvaerno3(autodiff = AutoFiniteDiff())),
    Dict(:alg => Kvaerno4(autodiff = AutoFiniteDiff())),
    Dict(:alg => ROCK2()),
    Dict(:alg => ROCK4()),
    Dict(:alg => ESERK5()),
    Dict(:alg => RKC()),
    Dict(:alg => TSRKC3())
];

wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol,
    maxiters = Int(1e6), verbose = SciMLLogging.None(), error_estimate = :l2)
plot(wp)
```

![](figures/Filament_29_1.png)

```julia
wp_verdict(wp)
```

```
Summary computed from the l2 errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: TSRKC3 (1.42e-9) < ROCK2 (2.01e-9) < ESERK5 (3.75e-9) < ROCK4 (6.23e-9) < Kvaerno4 (5.02e-8) < KenCarp4 (8.7e-8) < lsoda (1.24e-7) < CVODE_BDF (1.51e-7) < RKC (3.32e-7) < Trapezoid (7.12e-7) ≈ rodas (7.84e-7) ≈ Kvaerno3 (8.37e-7) < KenCarp3 (1.27e-6) < TRBDF2 (2.23e-5)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    TSRKC3: 3 of 6 usable runs: 1.42e-9 (0.033 s), 1.39e-8 (0.0215 s), 1.45e-7 (0.0143 s)
    Kvaerno4: 2 of 6 usable runs: 5.88e-8 (0.0249 s), 6.79e-8 (0.0242 s)
    KenCarp4: 1 of 6 usable runs: 8.7e-8 (0.0211 s)
    CVODE_BDF: 6 of 6 usable runs: 1.51e-7 (0.00492 s), 1.69e-6 (0.00449 s), 5.43e-6 (0.00283 s), 0.00016 (0.00268 s), 0.000368 (0.00134 s), 0.0016 (0.00147 s)
    Trapezoid: 1 of 6 usable runs: 5.1e-5 (0.00275 s)
    TRBDF2: none of 6 usable runs (every run is beaten)
    rodas: none of 6 usable runs (every run is beaten)
    lsoda: none of 6 usable runs (every run is beaten)
    KenCarp3: none of 6 usable runs (every run is beaten)
    Kvaerno3: none of 6 usable runs (every run is beaten)
    ROCK2: none of 6 usable runs (every run is beaten)
    ROCK4: none of 6 usable runs (every run is beaten)
    ESERK5: none of 6 usable runs (every run is beaten)
    RKC: none of 6 usable runs (every run is beaten)
```





With `error_estimate = :l2` this cell measures the L2 error over the saved time
series rather than the error at the final point. That is a different error
metric than the endpoint diagrams above use, so the x-axes are not directly
comparable; this diagram shows how the methods order under trajectory error.

### Dense Error

```julia
abstols=1 ./ 10 .^ (3:8)
reltols=1 ./ 10 .^ (3:8)
setups = [
    Dict(:alg => CVODE_BDF()),
    Dict(:alg => TRBDF2(autodiff = AutoFiniteDiff())),
    Dict(:alg => KenCarp3(autodiff = AutoFiniteDiff())),
    Dict(:alg => KenCarp4(autodiff = AutoFiniteDiff())),
    Dict(:alg => Kvaerno3(autodiff = AutoFiniteDiff())),
    Dict(:alg => Kvaerno4(autodiff = AutoFiniteDiff())),
    Dict(:alg => ROCK2()),
    Dict(:alg => ROCK4()),
    Dict(:alg => ESERK5()),
    Dict(:alg => RKC()),
    Dict(:alg => TSRKC3())
];

wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol,
    maxiters = Int(1e6), verbose = SciMLLogging.None(), dense_errors = true, error_estimate = :L2)
plot(wp)
```

![](figures/Filament_31_1.png)

```julia
wp_verdict(wp)
```

```
Summary computed from the L2 errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: TSRKC3 (1.52e-9) < ROCK2 (2.09e-9) < ESERK5 (5.11e-9) < ROCK4 (1.94e-8) < Kvaerno4 (8.82e-8) < KenCarp4 (1.26e-7) < CVODE_BDF (2.03e-7) < RKC (3.64e-7) < Kvaerno3 (8.77e-7) < KenCarp3 (1.28e-6) < TRBDF2 (2.26e-5)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    TSRKC3: 3 of 6 usable runs: 1.52e-9 (0.033 s), 1.5e-8 (0.0215 s), 1.58e-7 (0.0143 s)
    Kvaerno4: 1 of 6 usable runs: 8.82e-8 (0.0241 s)
    KenCarp4: 1 of 6 usable runs: 1.26e-7 (0.0211 s)
    CVODE_BDF: 6 of 6 usable runs: 2.03e-7 (0.00477 s), 1.81e-6 (0.00454 s), 5.66e-6 (0.00284 s), 0.000163 (0.00268 s), 0.000385 (0.00133 s), 0.00156 (0.00147 s)
    TRBDF2: none of 6 usable runs (every run is beaten)
    KenCarp3: none of 6 usable runs (every run is beaten)
    Kvaerno3: none of 6 usable runs (every run is beaten)
    ROCK2: none of 6 usable runs (every run is beaten)
    ROCK4: none of 6 usable runs (every run is beaten)
    ESERK5: none of 6 usable runs (every run is beaten)
    RKC: none of 6 usable runs (every run is beaten)
```





## Low Tolerance (High Accuracy)

```julia
abstols=1 ./ 10 .^ (6:12)
reltols=1 ./ 10 .^ (6:12)
setups = [
    Dict(:alg => CVODE_BDF()),
    Dict(:alg => Vern7()),
    Dict(:alg => Vern9()),
    Dict(:alg => TRBDF2(autodiff = AutoFiniteDiff())),
    Dict(:alg => dop853()),
    Dict(:alg => ROCK4())
];

wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol,
    maxiters = Int(1e6), verbose = SciMLLogging.None())
plot(wp)
```

![](figures/Filament_33_1.png)

```julia
wp_verdict(wp)
```

```
Summary computed from the final errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): dop853 at abstol 1.0e-6, 1.0e-7, 1.0e-8, 1.0e-9, 1.0e-10, 1.0e-11, 1.0e-12
  Smallest error reached, most accurate first: Vern7 (2.81e-15) < Vern9 (4.58e-15) < ROCK4 (2.66e-13) < CVODE_BDF (4.6e-11) < TRBDF2 (9.51e-7)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    Vern7: 2 of 7 usable runs: 2.81e-15 (0.379 s), 8.46e-14 (0.379 s)
    ROCK4: 3 of 7 usable runs: 2.66e-13 (0.157 s), 8.1e-12 (0.0989 s), 3.33e-11 (0.076 s)
    CVODE_BDF: 7 of 7 usable runs: 4.6e-11 (0.0116 s), 2.71e-10 (0.0109 s), 4.28e-9 (0.00657 s), 5.47e-8 (0.00446 s), 1.94e-7 (0.00477 s), 9.15e-7 (0.00454 s), 4.31e-6 (0.00283 s)
    Vern9: none of 7 usable runs (every run is beaten)
    TRBDF2: none of 7 usable runs (every run is beaten)
```



```julia
abstols=1 ./ 10 .^ (6:12)
reltols=1 ./ 10 .^ (6:12)
setups = [
    Dict(:alg => CVODE_BDF()),
    Dict(:alg => radau()),
    Dict(:alg => RadauIIA5(autodiff = AutoFiniteDiff())),
    Dict(:alg => TRBDF2(autodiff = AutoFiniteDiff())),
    Dict(:alg => Kvaerno3(autodiff = AutoFiniteDiff())),
    Dict(:alg => KenCarp3(autodiff = AutoFiniteDiff())),
    Dict(:alg => Kvaerno4(autodiff = AutoFiniteDiff())),
    Dict(:alg => KenCarp4(autodiff = AutoFiniteDiff())),
    Dict(:alg => Kvaerno5(autodiff = AutoFiniteDiff())),
    Dict(:alg => KenCarp5(autodiff = AutoFiniteDiff())),
    Dict(:alg => lsoda())
];

wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol,
    maxiters = Int(1e6), verbose = SciMLLogging.None())
plot(wp)
```

```
EXIT OF RADAU AT X=        0.1000E-01
  STEP SIZE T0O SMALL, H=   1.7347234759768071E-018
```


![](figures/Filament_35_1.png)

```julia
wp_verdict(wp)
```

```
Summary computed from the final errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): radau at abstol 1.0e-7
  Smallest error reached, most accurate first: radau (1.81e-12) < lsoda (1.84e-11) < CVODE_BDF (4.6e-11) < KenCarp5 (9.52e-11) < Kvaerno5 (2.72e-10) < Kvaerno4 (6.56e-10) < RadauIIA5 (8.18e-10) < KenCarp4 (1.29e-9) < Kvaerno3 (5.16e-9) < KenCarp3 (3.03e-8) < TRBDF2 (9.51e-7)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    radau: 4 of 6 usable runs: 1.81e-12 (0.0133 s), 9.27e-12 (0.011 s), 3.42e-10 (0.0128 s), 4.42e-10 (0.0126 s)
    CVODE_BDF: 7 of 7 usable runs: 4.6e-11 (0.0115 s), 2.71e-10 (0.0109 s), 4.28e-9 (0.00658 s), 5.47e-8 (0.00448 s), 1.94e-7 (0.00474 s), 9.15e-7 (0.00451 s), 4.31e-6 (0.00284 s)
    RadauIIA5: 3 of 7 usable runs: 8.18e-10 (0.0116 s), 8.51e-10 (0.0126 s), 3.55e-9 (0.00989 s)
    TRBDF2: none of 7 usable runs (every run is beaten)
    Kvaerno3: none of 7 usable runs (every run is beaten)
    KenCarp3: none of 7 usable runs (every run is beaten)
    Kvaerno4: none of 7 usable runs (every run is beaten)
    KenCarp4: none of 7 usable runs (every run is beaten)
    Kvaerno5: none of 7 usable runs (every run is beaten)
    KenCarp5: none of 7 usable runs (every run is beaten)
    lsoda: none of 7 usable runs (every run is beaten)
```





### Timeseries Error

```julia
abstols=1 ./ 10 .^ (6:12)
reltols=1 ./ 10 .^ (6:12)
setups = [
    Dict(:alg => CVODE_BDF()),
    Dict(:alg => radau()),
    Dict(:alg => RadauIIA5(autodiff = AutoFiniteDiff())),
    Dict(:alg => TRBDF2(autodiff = AutoFiniteDiff())),
    Dict(:alg => Kvaerno3(autodiff = AutoFiniteDiff())),
    Dict(:alg => KenCarp3(autodiff = AutoFiniteDiff())),
    Dict(:alg => Kvaerno4(autodiff = AutoFiniteDiff())),
    Dict(:alg => KenCarp4(autodiff = AutoFiniteDiff())),
    Dict(:alg => Kvaerno5(autodiff = AutoFiniteDiff())),
    Dict(:alg => KenCarp5(autodiff = AutoFiniteDiff())),
    Dict(:alg => lsoda())
];

wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol,
    maxiters = Int(1e6), verbose = SciMLLogging.None(), error_estimate = :l2)
plot(wp)
```



### Dense Error

```julia
abstols=1 ./ 10 .^ (6:12)
reltols=1 ./ 10 .^ (6:12)
setups = [
    Dict(:alg => CVODE_BDF()),
    Dict(:alg => radau()),
    Dict(:alg => RadauIIA5(autodiff = AutoFiniteDiff())),
    Dict(:alg => TRBDF2(autodiff = AutoFiniteDiff())),
    Dict(:alg => Kvaerno3(autodiff = AutoFiniteDiff())),
    Dict(:alg => KenCarp3(autodiff = AutoFiniteDiff())),
    Dict(:alg => Kvaerno4(autodiff = AutoFiniteDiff())),
    Dict(:alg => KenCarp4(autodiff = AutoFiniteDiff())),
    Dict(:alg => Kvaerno5(autodiff = AutoFiniteDiff())),
    Dict(:alg => KenCarp5(autodiff = AutoFiniteDiff())),
    Dict(:alg => lsoda())
];

wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol,
    maxiters = Int(1e6), verbose = SciMLLogging.None(), dense_errors = true, error_estimate = :L2)
plot(wp)
```



# No Jacobian Work-Precision Diagrams

Here the problem is built with `jac = nothing`, so no Jacobian is supplied
to the solvers and methods that need one compute it by finite differences.
The problem in the previous sections passes the approximate Jacobian
`J = P*A` (the same one the `run` helper uses), so this section repeats the
diagrams without it for comparison.

Note that the pre-caching means that the model is not compatible with automatic differentiation by ForwardDiff. Thus all of the native Julia solvers are set to `autodiff=AutoFiniteDiff()` to use FiniteDiff.jl's numerical differentiation backend.

```julia
N=20
f = FilamentCache(N, Solver = SolverDiffEq)
r0 = initialize!(:StraightX, f)
stiffness_matrix!(f)
prob = ODEProblem(ODEFunction{true, SciMLBase.FullSpecialize}(f, jac = nothing), r0, (0.0, 0.01))

sol = solve(prob, Vern9(), reltol = 1e-14, abstol = 1e-14)
test_sol = TestSolution(sol.t, sol.u);
```




## High Tolerance (Low Accuracy)

```julia
abstols=1 ./ 10 .^ (3:8)
reltols=1 ./ 10 .^ (3:8)
setups = [
    Dict(:alg => CVODE_BDF()),
    Dict(:alg => BS3()),
    Dict(:alg => Tsit5()),
    Dict(:alg => ImplicitEuler(autodiff = AutoFiniteDiff())),
    Dict(:alg => Trapezoid(autodiff = AutoFiniteDiff())),
    Dict(:alg => TRBDF2(autodiff = AutoFiniteDiff())),
    Dict(:alg => rodas()),
    Dict(:alg => dop853()),
    Dict(:alg => lsoda())
];

wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol,
    maxiters = Int(1e6), verbose = SciMLLogging.None())
plot(wp)
```

![](figures/Filament_40_1.png)

```julia
wp_verdict(wp)
```

```
Summary computed from the final errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): dop853 at abstol 0.001, 0.0001, 1.0e-5, 1.0e-6, 1.0e-7, 1.0e-8
  Smallest error reached, most accurate first: BS3 (2.6e-9) < Tsit5 (4.88e-9) < rodas (2.36e-8) < lsoda (8.41e-8) ≈ CVODE_BDF (9.32e-8) < Trapezoid (6.75e-7) < TRBDF2 (9.66e-6) < ImplicitEuler (2.07e-5)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    BS3: 1 of 6 usable runs: 2.6e-9 (0.209 s)
    rodas: 2 of 6 usable runs: 2.36e-8 (0.101 s), 7.49e-8 (0.0348 s)
    CVODE_BDF: 5 of 6 usable runs: 9.32e-8 (0.0138 s), 2.61e-6 (0.013 s), 9.11e-6 (0.0127 s), 7.24e-5 (0.0107 s), 0.00012 (0.00939 s)
    Trapezoid: 1 of 6 usable runs: 6.79e-5 (0.014 s)
    Tsit5: none of 6 usable runs (every run is beaten)
    ImplicitEuler: none of 6 usable runs (every run is beaten)
    TRBDF2: none of 6 usable runs (every run is beaten)
    lsoda: none of 6 usable runs (every run is beaten)
```



```julia
abstols=1 ./ 10 .^ (3:8)
reltols=1 ./ 10 .^ (3:8)
setups = [
    Dict(:alg => CVODE_BDF()),
    Dict(:alg => BS3()),
    Dict(:alg => Tsit5()),
    Dict(:alg => ImplicitEuler(autodiff = AutoFiniteDiff())),
    Dict(:alg => Trapezoid(autodiff = AutoFiniteDiff())),
    Dict(:alg => TRBDF2(autodiff = AutoFiniteDiff())),
    Dict(:alg => rodas()),
    Dict(:alg => dop853()),
    Dict(:alg => lsoda()),
    Dict(:alg => ROCK2()),
    Dict(:alg => ROCK4()),
    Dict(:alg => ESERK5()),
    Dict(:alg => RKC()),
    Dict(:alg => TSRKC3())
];

wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol,
    maxiters = Int(1e6), verbose = SciMLLogging.None())
plot(wp)
```

![](figures/Filament_42_1.png)

```julia
wp_verdict(wp)
```

```
Summary computed from the final errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): dop853 at abstol 0.001, 0.0001, 1.0e-5, 1.0e-6, 1.0e-7, 1.0e-8
  Smallest error reached, most accurate first: ESERK5 (1.19e-9) ≈ ROCK2 (1.39e-9) < TSRKC3 (1.79e-9) ≈ ROCK4 (1.81e-9) < BS3 (2.6e-9) < Tsit5 (4.88e-9) < rodas (2.36e-8) < lsoda (8.41e-8) ≈ CVODE_BDF (9.32e-8) < RKC (2.74e-7) < Trapezoid (6.75e-7) < TRBDF2 (9.66e-6) < ImplicitEuler (2.07e-5)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    ESERK5: 1 of 6 usable runs: 1.19e-9 (0.726 s)
    ROCK2: 4 of 6 usable runs: 1.39e-9 (0.0898 s), 1.31e-6 (0.0136 s), 1.31e-5 (0.00819 s), 0.000108 (0.00523 s)
    TSRKC3: 6 of 6 usable runs: 1.79e-9 (0.0325 s), 1.76e-8 (0.0212 s), 1.71e-7 (0.0141 s), 1.66e-6 (0.00973 s), 2.3e-5 (0.0073 s), 5.68e-5 (0.00759 s)
    CVODE_BDF: 1 of 6 usable runs: 9.32e-8 (0.0138 s)
    RKC: 3 of 6 usable runs: 2.72e-5 (0.00806 s), 0.000124 (0.00572 s), 0.00052 (0.00438 s)
    BS3: none of 6 usable runs (every run is beaten)
    Tsit5: none of 6 usable runs (every run is beaten)
    ImplicitEuler: none of 6 usable runs (every run is beaten)
    Trapezoid: none of 6 usable runs (every run is beaten)
    TRBDF2: none of 6 usable runs (every run is beaten)
    rodas: none of 6 usable runs (every run is beaten)
    lsoda: none of 6 usable runs (every run is beaten)
    ROCK4: none of 6 usable runs (every run is beaten)
```



```julia
abstols=1 ./ 10 .^ (3:8)
reltols=1 ./ 10 .^ (3:8)
setups = [
    Dict(:alg => CVODE_BDF()),
    Dict(:alg => CVODE_BDF(linear_solver = :GMRES)),
    Dict(:alg => TRBDF2(autodiff = AutoFiniteDiff())),
    Dict(:alg => TRBDF2(autodiff = AutoFiniteDiff(), linsolve = KrylovJL_GMRES())),
    Dict(:alg => KenCarp4(autodiff = AutoFiniteDiff())),
    Dict(:alg => KenCarp4(autodiff = AutoFiniteDiff(), linsolve = KrylovJL_GMRES()))
];

names = [
    "CVODE-BDF",
    "CVODE-BDF (GMRES)",
    "TRBDF2",
    "TRBDF2 (GMRES)",
    "KenCarp4",
    "KenCarp4 (GMRES)"
];

wp = WorkPrecisionSet(prob, abstols, reltols, setups; names = names, appxsol = test_sol,
    maxiters = Int(1e6), verbose = SciMLLogging.None())
plot(wp)
```

![](figures/Filament_44_1.png)

```julia
wp_verdict(wp)
```

```
Summary computed from the final errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: KenCarp4 (2.08e-8) < CVODE-BDF (GMRES) (6.42e-8) < CVODE-BDF (9.32e-8) < KenCarp4 (GMRES) (1.83e-6) < TRBDF2 (9.66e-6) < TRBDF2 (GMRES) (8.78e-5)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    KenCarp4: 3 of 6 usable runs: 2.08e-8 (0.025 s), 2.81e-8 (0.0233 s), 4.01e-8 (0.0258 s)
    CVODE-BDF (GMRES): 2 of 6 usable runs: 6.42e-8 (0.0233 s), 3.09e-5 (0.00958 s)
    CVODE-BDF: 5 of 6 usable runs: 9.32e-8 (0.0138 s), 2.61e-6 (0.013 s), 9.11e-6 (0.0127 s), 7.24e-5 (0.0107 s), 0.00012 (0.00935 s)
    KenCarp4 (GMRES): 4 of 6 usable runs: 1.46e-5 (0.0139 s), 5.05e-5 (0.0101 s), 0.00018 (0.00627 s), 0.000443 (0.00554 s)
    TRBDF2 (GMRES): 2 of 6 usable runs: 0.00165 (0.00467 s), 0.0039 (0.00455 s)
    TRBDF2: none of 6 usable runs (every run is beaten)
```





## Low Tolerance (High Accuracy)

```julia
abstols=1 ./ 10 .^ (6:12)
reltols=1 ./ 10 .^ (6:12)
setups = [
    Dict(:alg => CVODE_BDF()),
    Dict(:alg => radau()),
    Dict(:alg => RadauIIA5(autodiff = AutoFiniteDiff())),
    Dict(:alg => TRBDF2(autodiff = AutoFiniteDiff())),
    Dict(:alg => Kvaerno3(autodiff = AutoFiniteDiff())),
    Dict(:alg => KenCarp3(autodiff = AutoFiniteDiff())),
    Dict(:alg => Kvaerno4(autodiff = AutoFiniteDiff())),
    Dict(:alg => KenCarp4(autodiff = AutoFiniteDiff())),
    Dict(:alg => Kvaerno5(autodiff = AutoFiniteDiff())),
    Dict(:alg => KenCarp5(autodiff = AutoFiniteDiff())),
    Dict(:alg => lsoda())
];
wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol,
    maxiters = Int(1e6), verbose = SciMLLogging.None())
plot(wp)
```

```
EXIT OF RADAU AT X=        0.1000E-01
  STEP SIZE T0O SMALL, H=   1.7347234759768071E-018
```


![](figures/Filament_46_1.png)

```julia
wp_verdict(wp)
```

```
Summary computed from the final errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): radau at abstol 1.0e-7
  Smallest error reached, most accurate first: CVODE_BDF (1.53e-11) ≈ radau (1.7e-11) ≈ lsoda (1.84e-11) < RadauIIA5 (2.01e-10) < Kvaerno4 (3.39e-10) < Kvaerno5 (4.48e-10) < KenCarp4 (5.92e-10) < KenCarp5 (4.85e-9) ≈ Kvaerno3 (5.18e-9) < KenCarp3 (3.06e-8) < TRBDF2 (9.55e-7)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    CVODE_BDF: 7 of 7 usable runs: 1.53e-11 (0.0177 s), 9.53e-11 (0.0162 s), 4.62e-9 (0.015 s), 4.2e-8 (0.0136 s), 9.32e-8 (0.0138 s), 2.61e-6 (0.013 s), 9.11e-6 (0.0127 s)
    radau: none of 6 usable runs (every run is beaten)
    RadauIIA5: none of 7 usable runs (every run is beaten)
    TRBDF2: none of 7 usable runs (every run is beaten)
    Kvaerno3: none of 7 usable runs (every run is beaten)
    KenCarp3: none of 7 usable runs (every run is beaten)
    Kvaerno4: none of 7 usable runs (every run is beaten)
    KenCarp4: none of 7 usable runs (every run is beaten)
    Kvaerno5: none of 7 usable runs (every run is beaten)
    KenCarp5: none of 7 usable runs (every run is beaten)
    lsoda: none of 7 usable runs (every run is beaten)
```





## Conclusion

The summary after each diagram reports, for that diagram only, the tolerances
without a usable run, the smallest error each method reached and the runs that
no other run beats. Several of the "No Jacobian Work-Precision Diagrams" run
the same methods as a diagram above without the supplied approximate Jacobian
`J = P*A`; reading those summaries side by side shows where `J = P*A` helps a
method and where it does not.


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/ComplicatedPDE","Filament.jmd")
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
  [f3b72e0c] DiffEqDevTools v5.0.0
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
⌃ [358294b1] OrdinaryDiffEqStabilizedRK v2.7.2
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
  [b2a6c25c] BinaryHeaps v1.1.0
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
  [f3b72e0c] DiffEqDevTools v5.0.0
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
  [28b8d3ca] GR v0.73.30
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
  [a3da1e36] MatchMaker v1.3.3
  [a3b82374] MatrixFactorizations v3.2.1
⌃ [bb5d69b7] MaybeInplace v0.1.8
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
⌃ [961ee093] ModelingToolkit v11.48.0
⌃ [7771a370] ModelingToolkitBase v1.84.0
  [6bb917b9] ModelingToolkitTearing v1.20.10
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
  [b4bd8bb3] OrdinaryDiffEqRosenbrockTableaus v2.4.2
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.9.11
⌃ [358294b1] OrdinaryDiffEqStabilizedRK v2.7.2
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
  [64909d44] StateSelection v1.11.1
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
  [8ea1fca8] TermInterface v2.0.1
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

