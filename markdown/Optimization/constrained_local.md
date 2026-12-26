---
author: "SciMLBenchmarks.jl Contributors"
title: "Nonlinear Local Optimization — Constrained Suite"
---


This benchmark evaluates Julia nonlinearly constrained local optimization solvers across
8 classic test problems covering nonlinear inequalities, nonlinear equalities, mixed
constraints, box bounds, and a 20-variable hanging chain (catenary) problem.

All constraints are expressed in canonical form so every constrained solver package
(`OptimizationIpopt`, `OptimizationMadNLP`, `OptimizationNLopt`, and
`OptimizationOptimJL.IPNewton`) receives the identical problem formulation:

- Inequalities: $g(x) \le 0$ (`lcons = -Inf, ucons = 0.0`)
- Equalities: $h(x) = 0$ (`lcons = 0.0, ucons = 0.0`)

All objectives and constraints use `Optimization.AutoForwardDiff()`. Solvers are discovered
automatically via `SciMLBenchmarkTools.autobenchmark` and
`SciMLBenchmarkTools.benchmark_plan` with
`LocalOptimization(coverage = :comprehensive, include_derivative_free = true)`.

> Note on solver availability and capabilities: `OptimizationLBFGSB` handles general
> nonlinear constraints through an internal augmented-Lagrangian wrapper
> (`allowsconstraints(::LBFGSB) = true`). `OptimizationPRIMA` is omitted because
> `PRIMA_jll` ships `libprimac.so` requiring an executable stack, which fails `dlopen`
> on glibc 2.41+ Linux runners.

```julia
using Optimization, OptimizationIpopt, OptimizationLBFGSB, OptimizationMadNLP,
    OptimizationNLopt, OptimizationOptimJL, OptimizationOptimisers,
    OptimizationPolyalgorithms, SimpleOptimization,
    ForwardDiff, LinearAlgebra, Statistics, Printf, Logging, Plots,
    SciMLBenchmarkTools

include(joinpath(isdefined(Main, :WEAVE_ARGS) ? WEAVE_ARGS[:folder] : @__DIR__,
    "reference_tools.jl"))

const AD = Optimization.AutoForwardDiff()

function quiet_call(f)
    redirect_stdout(devnull) do
        Logging.with_logger(Logging.NullLogger()) do
            return f()
        end
    end
end

function silent_autobenchmark(prob, profile; kw...)
    return quiet_call(() -> autobenchmark(prob, profile; kw...))
end

function max_violation(prob, x)
    viol = 0.0
    if prob.lb !== nothing
        for i in eachindex(x)
            isfinite(prob.lb[i]) && (viol = max(viol, prob.lb[i] - x[i]))
        end
    end
    if prob.ub !== nothing
        for i in eachindex(x)
            isfinite(prob.ub[i]) && (viol = max(viol, x[i] - prob.ub[i]))
        end
    end
    if prob.f.cons !== nothing && prob.lcons !== nothing && prob.ucons !== nothing
        res = similar(prob.lcons, float(eltype(x)))
        prob.f.cons(res, x, prob.p)
        for j in eachindex(res)
            isfinite(prob.lcons[j]) && (viol = max(viol, prob.lcons[j] - res[j]))
            isfinite(prob.ucons[j]) && (viol = max(viol, res[j] - prob.ucons[j]))
        end
    end
    return viol
end
```

```
max_violation (generic function with 1 method)
```





## Problem Definitions

Notes on specific formulations:

- **HS71**: Uses the strictly interior starting point `[2.0, 4.0, 4.0, 2.0]` so that
  log-barrier interior-point methods such as `Optim.IPNewton()` start cleanly without
  hitting a boundary singularity (the classic Hock-Schittkowski boundary start
  `[1, 5, 5, 1]` causes `IPNewton` to produce `NaN`). In IEEE Float64, `Ipopt`, `MadNLP`,
  and `IPNewton` all converge to $f^* \approx 17.0140172892$, which agrees with the
  published value $17.0140173$ to its printed digits.
- **Catenary (`n = 20`)**: 10 interior nodes $(x_i, y_i)$ suspended between $(0, 0)$ and
  $(1, 0)$ with 11 fixed segment-length equality constraints of length
  $L_{\mathrm{seg}} = 1.4 / 11$, minimizing discrete gravitational potential energy.

```julia
# 1. HS71 (n=4, 1 ineq + 1 eq + bounds)
hs71_f(x, p) = x[1] * x[4] * (x[1] + x[2] + x[3]) + x[3]
function hs71_cons(res, x, p)
    res[1] = 25.0 - x[1] * x[2] * x[3] * x[4]
    res[2] = x[1]^2 + x[2]^2 + x[3]^2 + x[4]^2 - 40.0
    return nothing
end
prob_hs71 = OptimizationProblem(
    OptimizationFunction(hs71_f, AD; cons = hs71_cons),
    [2.0, 4.0, 4.0, 2.0];
    lb = fill(1.0, 4), ub = fill(5.0, 4),
    lcons = [-Inf, 0.0], ucons = [0.0, 0.0],
)

# 2. Rosen-Suzuki (n=4, 3 quadratic ineqs)
rosen_suzuki_f(x, p) = x[1]^2 + x[2]^2 + 2 * x[3]^2 + x[4]^2 - 5 * x[1] - 5 * x[2] - 21 * x[3] + 7 * x[4]
function rosen_suzuki_cons(res, x, p)
    res[1] = x[1]^2 + x[2]^2 + x[3]^2 + x[4]^2 + x[1] - x[2] + x[3] - x[4] - 8.0
    res[2] = x[1]^2 + 2 * x[2]^2 + x[3]^2 + 2 * x[4]^2 - x[1] - x[4] - 10.0
    res[3] = 2 * x[1]^2 + x[2]^2 + x[3]^2 + 2 * x[1] - x[2] - x[4] - 5.0
    return nothing
end
prob_rs = OptimizationProblem(
    OptimizationFunction(rosen_suzuki_f, AD; cons = rosen_suzuki_cons),
    zeros(4);
    lcons = fill(-Inf, 3), ucons = zeros(3),
)

# 3. HS100 (n=7, 4 nonlinear ineqs)
function hs100_f(x, p)
    return (x[1] - 10)^2 + 5 * (x[2] - 12)^2 + x[3]^4 + 3 * (x[4] - 11)^2 +
           10 * x[5]^6 + 7 * x[6]^2 + x[7]^4 - 4 * x[6] * x[7] - 10 * x[6] - 8 * x[7]
end
function hs100_cons(res, x, p)
    res[1] = 2 * x[1]^2 + 3 * x[2]^4 + x[3] + 4 * x[4]^2 + 5 * x[5] - 127.0
    res[2] = 7 * x[1] + 3 * x[2] + 10 * x[3]^2 + x[4] - x[5] - 282.0
    res[3] = 23 * x[1] + x[2]^2 + 6 * x[6]^2 - 8 * x[7] - 196.0
    res[4] = 4 * x[1]^2 + x[2]^2 - 3 * x[1] * x[2] + 2 * x[3]^2 + 5 * x[6] - 11 * x[7]
    return nothing
end
prob_hs100 = OptimizationProblem(
    OptimizationFunction(hs100_f, AD; cons = hs100_cons),
    [1.0, 2.0, 0.0, 4.0, 0.0, 1.0, 1.0];
    lcons = fill(-Inf, 4), ucons = zeros(4),
)

# 4. HS77 (n=5, 2 nonlinear eqs)
function hs77_f(x, p)
    return (x[1] - 1)^2 + (x[1] - x[2])^2 + (x[3] - 1)^2 + (x[4] - 1)^4 + (x[5] - 1)^6
end
function hs77_cons(res, x, p)
    res[1] = x[1]^2 * x[4] + sin(x[4] - x[5]) - 2 * sqrt(2)
    res[2] = x[2] + x[3]^4 * x[4]^2 - (8 + sqrt(2))
    return nothing
end
prob_hs77 = OptimizationProblem(
    OptimizationFunction(hs77_f, AD; cons = hs77_cons),
    fill(2.0, 5);
    lcons = zeros(2), ucons = zeros(2),
)

# 5. HS78 (n=5, 3 nonlinear eqs)
hs78_f(x, p) = prod(x)
function hs78_cons(res, x, p)
    res[1] = sum(abs2, x) - 10.0
    res[2] = x[2] * x[3] - 5 * x[4] * x[5]
    res[3] = x[1]^3 + x[2]^3 + 1.0
    return nothing
end
prob_hs78 = OptimizationProblem(
    OptimizationFunction(hs78_f, AD; cons = hs78_cons),
    [-2.0, 1.5, 2.0, -1.0, -1.0];
    lcons = zeros(3), ucons = zeros(3),
)

# 6. HS80 (n=5, 3 nonlinear eqs + bounds)
hs80_f(x, p) = exp(prod(x))
prob_hs80 = OptimizationProblem(
    OptimizationFunction(hs80_f, AD; cons = hs78_cons),
    [-2.0, 2.0, 2.0, -1.0, -1.0];
    lb = [-2.3, -2.3, -3.2, -3.2, -3.2], ub = [2.3, 2.3, 3.2, 3.2, 3.2],
    lcons = zeros(3), ucons = zeros(3),
)

# 7. HS26 (n=3, 1 nonlinear eq)
hs26_f(x, p) = (x[1] - x[2])^2 + (x[2] - x[3])^4
function hs26_cons(res, x, p)
    res[1] = (1 + x[2]^2) * x[1] + x[3]^4 - 3.0
    return nothing
end
prob_hs26 = OptimizationProblem(
    OptimizationFunction(hs26_f, AD; cons = hs26_cons),
    [-2.6, 2.0, 2.0];
    lcons = [0.0], ucons = [0.0],
)

# 8. Catenary / Hanging Chain (n=20, 11 nonlinear segment-length eqs)
const CAT_M = 10
const CAT_L = 1.4 / (CAT_M + 1)
function catenary_f(x, p)
    s = zero(eltype(x))
    y_prev = zero(eltype(x))
    for i in 1:CAT_M
        yi = x[2i]
        s += 0.5 * (y_prev + yi)
        y_prev = yi
    end
    return s + 0.5 * y_prev
end
function catenary_cons(res, x, p)
    xp, yp = zero(eltype(x)), zero(eltype(x))
    for i in 1:CAT_M
        xi, yi = x[2i - 1], x[2i]
        res[i] = (xi - xp)^2 + (yi - yp)^2 - CAT_L^2
        xp, yp = xi, yi
    end
    res[CAT_M + 1] = (1.0 - xp)^2 + yp^2 - CAT_L^2
    return nothing
end
cat_x0 = Float64[]
for i in 1:CAT_M
    t = i / (CAT_M + 1)
    push!(cat_x0, t, -0.4 * sin(pi * t))
end
prob_cat = OptimizationProblem(
    OptimizationFunction(catenary_f, AD; cons = catenary_cons),
    cat_x0;
    lcons = zeros(CAT_M + 1), ucons = zeros(CAT_M + 1),
)
```

```
OptimizationProblem. In-place: true
u0: 20-element Vector{Float64}:
  0.09090909090909091
 -0.11269302273657188
  0.18181818181818182
 -0.21625632698223904
  0.2727272727272727
 -0.30229982974170333
  0.36363636363636365
 -0.3638527981418074
  0.45454545454545453
 -0.3959285767523731
  0.5454545454545454
 -0.39592857675237314
  0.6363636363636364
 -0.3638527981418074
  0.7272727272727273
 -0.30229982974170333
  0.8181818181818182
 -0.21625632698223898
  0.9090909090909091
 -0.11269302273657203
```





## Reference Optima

The reference objective values do not come from any solver in the comparison. Each
active set is stated explicitly and `kkt_reference` solves the resulting KKT system by
Newton's method in 256-bit `BigFloat` arithmetic (derivatives from `ForwardDiff`).
`validate_reference` then requires a KKT residual below $10^{-30}$, the correct sign of
every inequality and bound multiplier, feasibility of everything held inactive, and a
positive definite Hessian of the Lagrangian on the tangent space of the active
constraints. The seeds are the rounded published solutions (the catenary uses its own
starting chain). The objective of `HS26` is a sum of even powers that vanishes at the
feasible point $(1, 1, 1)$, so its optimum is exactly $0$. The computed values are also
compared with the published optima of Hock and Schittkowski (1981) to their printed digits.

```julia
reference(prob; kw...) = validate_reference(prob, kkt_reference(prob; kw...))

ref_hs71 = reference(prob_hs71; seed = [1.0, 4.743, 3.8211, 1.3794],
    active_cons = [1, 2], active_bounds = Dict(1 => :lower))
ref_rs = reference(prob_rs; seed = [0.0, 1.0, 2.0, -1.0], active_cons = [1, 3])
ref_hs100 = reference(
    prob_hs100;
    seed = [2.330499, 1.951372, -0.4775414, 4.365726, -0.624487, 1.038131, 1.594227],
    active_cons = [1, 4],
)
ref_hs77 = reference(
    prob_hs77; seed = [1.166172, 1.182111, 1.380257, 1.506036, 0.6109203],
    active_cons = [1, 2],
)
ref_hs78 = reference(
    prob_hs78; seed = [-1.717143, 1.595709, 1.827247, -0.7636413, -0.7636439],
    active_cons = [1, 2, 3],
)
ref_hs80 = reference(
    prob_hs80; seed = [-1.717143, 1.595709, 1.827247, -0.7636413, -0.7636439],
    active_cons = [1, 2, 3],
)
ref_cat = reference(prob_cat; active_cons = collect(1:(CAT_M + 1)))

for (ref, published) in (
        (ref_hs71, 17.0140173), (ref_rs, -44.0), (ref_hs100, 680.6300573),
        (ref_hs77, 0.2415051288), (ref_hs78, -2.91970041), (ref_hs80, 0.0539498478),
    )
    abs(Float64(ref.fstar) - published) <= 1.0e-7 * max(1.0, abs(published)) ||
        error("reference $(Float64(ref.fstar)) disagrees with published value $published")
end
abs(Float64(ref_hs71.fstar) - 17.014017289156302) < 1.0e-12 ||
    error("HS71 reference moved: $(Float64(ref_hs71.fstar))")
max_violation(prob_hs26, ones(3)) <= 1.0e-12 && hs26_f(ones(3), nothing) == 0.0 ||
    error("HS26 optimum (1, 1, 1) is not feasible with zero objective")

constrained_problems = [
    (name = "HS71 (n=4)", prob = prob_hs71, fstar = Float64(ref_hs71.fstar)),
    (name = "RosenSuzuki (n=4)", prob = prob_rs, fstar = Float64(ref_rs.fstar)),
    (name = "HS100 (n=7)", prob = prob_hs100, fstar = Float64(ref_hs100.fstar)),
    (name = "HS77 (n=5)", prob = prob_hs77, fstar = Float64(ref_hs77.fstar)),
    (name = "HS78 (n=5)", prob = prob_hs78, fstar = Float64(ref_hs78.fstar)),
    (name = "HS80 (n=5)", prob = prob_hs80, fstar = Float64(ref_hs80.fstar)),
    (name = "HS26 (n=3)", prob = prob_hs26, fstar = 0.0),
    (name = "Catenary (n=20)", prob = prob_cat, fstar = Float64(ref_cat.fstar)),
]
```

```
8-element Vector{NamedTuple{(:name, :prob, :fstar)}}:
 (name = "HS71 (n=4)", prob = SciMLBase.OptimizationProblem{true, SciMLBase
.OptimizationFunction{true, ADTypes.AutoForwardDiff{nothing, Nothing}, type
of(Main.var"##WeaveSandBox#277".hs71_f), Nothing, Nothing, Nothing, Nothing
, Nothing, typeof(Main.var"##WeaveSandBox#277".hs71_cons), Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBS
ERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, Vector{Float64}, 
SciMLBase.NullParameters, Vector{Float64}, Vector{Float64}, Nothing, Vector
{Float64}, Vector{Float64}, Nothing, Nothing, Base.Pairs{Symbol, Union{}, N
othing, @NamedTuple{}}}(SciMLBase.OptimizationFunction{true, ADTypes.AutoFo
rwardDiff{nothing, Nothing}, typeof(Main.var"##WeaveSandBox#277".hs71_f), N
othing, Nothing, Nothing, Nothing, Nothing, typeof(Main.var"##WeaveSandBox#
277".hs71_cons), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Noth
ing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing,
 Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.F
ullSpecialize}(Main.var"##WeaveSandBox#277".hs71_f, ADTypes.AutoForwardDiff
(), nothing, nothing, nothing, nothing, nothing, Main.var"##WeaveSandBox#27
7".hs71_cons, nothing, nothing, nothing, nothing, nothing, nothing, nothing
, SciMLBase.DEFAULT_OBSERVED_NO_TIME, nothing, nothing, nothing, nothing, n
othing, nothing, nothing, nothing, nothing, nothing), [2.0, 4.0, 4.0, 2.0],
 SciMLBase.NullParameters(), [1.0, 1.0, 1.0, 1.0], [5.0, 5.0, 5.0, 5.0], no
thing, [-Inf, 0.0], [0.0, 0.0], nothing, nothing, Base.Pairs{Symbol, Union{
}, Nothing, @NamedTuple{}}()), fstar = 17.014017289156303)
 (name = "RosenSuzuki (n=4)", prob = SciMLBase.OptimizationProblem{true, Sc
iMLBase.OptimizationFunction{true, ADTypes.AutoForwardDiff{nothing, Nothing
}, typeof(Main.var"##WeaveSandBox#277".rosen_suzuki_f), Nothing, Nothing, N
othing, Nothing, Nothing, typeof(Main.var"##WeaveSandBox#277".rosen_suzuki_
cons), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeo
f(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecial
ize}, Vector{Float64}, SciMLBase.NullParameters, Nothing, Nothing, Nothing,
 Vector{Float64}, Vector{Float64}, Nothing, Nothing, Base.Pairs{Symbol, Uni
on{}, Nothing, @NamedTuple{}}}(SciMLBase.OptimizationFunction{true, ADTypes
.AutoForwardDiff{nothing, Nothing}, typeof(Main.var"##WeaveSandBox#277".ros
en_suzuki_f), Nothing, Nothing, Nothing, Nothing, Nothing, typeof(Main.var"
##WeaveSandBox#277".rosen_suzuki_cons), Nothing, Nothing, Nothing, Nothing,
 Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Not
hing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothin
g, Nothing, SciMLBase.FullSpecialize}(Main.var"##WeaveSandBox#277".rosen_su
zuki_f, ADTypes.AutoForwardDiff(), nothing, nothing, nothing, nothing, noth
ing, Main.var"##WeaveSandBox#277".rosen_suzuki_cons, nothing, nothing, noth
ing, nothing, nothing, nothing, nothing, SciMLBase.DEFAULT_OBSERVED_NO_TIME
, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, n
othing, nothing), [0.0, 0.0, 0.0, 0.0], SciMLBase.NullParameters(), nothing
, nothing, nothing, [-Inf, -Inf, -Inf], [0.0, 0.0, 0.0], nothing, nothing, 
Base.Pairs{Symbol, Union{}, Nothing, @NamedTuple{}}()), fstar = -44.0)
 (name = "HS100 (n=7)", prob = SciMLBase.OptimizationProblem{true, SciMLBas
e.OptimizationFunction{true, ADTypes.AutoForwardDiff{nothing, Nothing}, typ
eof(Main.var"##WeaveSandBox#277".hs100_f), Nothing, Nothing, Nothing, Nothi
ng, Nothing, typeof(Main.var"##WeaveSandBox#277".hs100_cons), Nothing, Noth
ing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_
OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, Vector{Float64
}, SciMLBase.NullParameters, Nothing, Nothing, Nothing, Vector{Float64}, Ve
ctor{Float64}, Nothing, Nothing, Base.Pairs{Symbol, Union{}, Nothing, @Name
dTuple{}}}(SciMLBase.OptimizationFunction{true, ADTypes.AutoForwardDiff{not
hing, Nothing}, typeof(Main.var"##WeaveSandBox#277".hs100_f), Nothing, Noth
ing, Nothing, Nothing, Nothing, typeof(Main.var"##WeaveSandBox#277".hs100_c
ons), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof
(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, N
othing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpeciali
ze}(Main.var"##WeaveSandBox#277".hs100_f, ADTypes.AutoForwardDiff(), nothin
g, nothing, nothing, nothing, nothing, Main.var"##WeaveSandBox#277".hs100_c
ons, nothing, nothing, nothing, nothing, nothing, nothing, nothing, SciMLBa
se.DEFAULT_OBSERVED_NO_TIME, nothing, nothing, nothing, nothing, nothing, n
othing, nothing, nothing, nothing, nothing), [1.0, 2.0, 0.0, 4.0, 0.0, 1.0,
 1.0], SciMLBase.NullParameters(), nothing, nothing, nothing, [-Inf, -Inf, 
-Inf, -Inf], [0.0, 0.0, 0.0, 0.0], nothing, nothing, Base.Pairs{Symbol, Uni
on{}, Nothing, @NamedTuple{}}()), fstar = 680.6300573744021)
 (name = "HS77 (n=5)", prob = SciMLBase.OptimizationProblem{true, SciMLBase
.OptimizationFunction{true, ADTypes.AutoForwardDiff{nothing, Nothing}, type
of(Main.var"##WeaveSandBox#277".hs77_f), Nothing, Nothing, Nothing, Nothing
, Nothing, typeof(Main.var"##WeaveSandBox#277".hs77_cons), Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBS
ERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, Vector{Float64}, 
SciMLBase.NullParameters, Nothing, Nothing, Nothing, Vector{Float64}, Vecto
r{Float64}, Nothing, Nothing, Base.Pairs{Symbol, Union{}, Nothing, @NamedTu
ple{}}}(SciMLBase.OptimizationFunction{true, ADTypes.AutoForwardDiff{nothin
g, Nothing}, typeof(Main.var"##WeaveSandBox#277".hs77_f), Nothing, Nothing,
 Nothing, Nothing, Nothing, typeof(Main.var"##WeaveSandBox#277".hs77_cons),
 Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciM
LBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothin
g, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}(M
ain.var"##WeaveSandBox#277".hs77_f, ADTypes.AutoForwardDiff(), nothing, not
hing, nothing, nothing, nothing, Main.var"##WeaveSandBox#277".hs77_cons, no
thing, nothing, nothing, nothing, nothing, nothing, nothing, SciMLBase.DEFA
ULT_OBSERVED_NO_TIME, nothing, nothing, nothing, nothing, nothing, nothing,
 nothing, nothing, nothing, nothing), [2.0, 2.0, 2.0, 2.0, 2.0], SciMLBase.
NullParameters(), nothing, nothing, nothing, [0.0, 0.0], [0.0, 0.0], nothin
g, nothing, Base.Pairs{Symbol, Union{}, Nothing, @NamedTuple{}}()), fstar =
 0.24150512879017874)
 (name = "HS78 (n=5)", prob = SciMLBase.OptimizationProblem{true, SciMLBase
.OptimizationFunction{true, ADTypes.AutoForwardDiff{nothing, Nothing}, type
of(Main.var"##WeaveSandBox#277".hs78_f), Nothing, Nothing, Nothing, Nothing
, Nothing, typeof(Main.var"##WeaveSandBox#277".hs78_cons), Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBS
ERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, Vector{Float64}, 
SciMLBase.NullParameters, Nothing, Nothing, Nothing, Vector{Float64}, Vecto
r{Float64}, Nothing, Nothing, Base.Pairs{Symbol, Union{}, Nothing, @NamedTu
ple{}}}(SciMLBase.OptimizationFunction{true, ADTypes.AutoForwardDiff{nothin
g, Nothing}, typeof(Main.var"##WeaveSandBox#277".hs78_f), Nothing, Nothing,
 Nothing, Nothing, Nothing, typeof(Main.var"##WeaveSandBox#277".hs78_cons),
 Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciM
LBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothin
g, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}(M
ain.var"##WeaveSandBox#277".hs78_f, ADTypes.AutoForwardDiff(), nothing, not
hing, nothing, nothing, nothing, Main.var"##WeaveSandBox#277".hs78_cons, no
thing, nothing, nothing, nothing, nothing, nothing, nothing, SciMLBase.DEFA
ULT_OBSERVED_NO_TIME, nothing, nothing, nothing, nothing, nothing, nothing,
 nothing, nothing, nothing, nothing), [-2.0, 1.5, 2.0, -1.0, -1.0], SciMLBa
se.NullParameters(), nothing, nothing, nothing, [0.0, 0.0, 0.0], [0.0, 0.0,
 0.0], nothing, nothing, Base.Pairs{Symbol, Union{}, Nothing, @NamedTuple{}
}()), fstar = -2.9197004089636795)
 (name = "HS80 (n=5)", prob = SciMLBase.OptimizationProblem{true, SciMLBase
.OptimizationFunction{true, ADTypes.AutoForwardDiff{nothing, Nothing}, type
of(Main.var"##WeaveSandBox#277".hs80_f), Nothing, Nothing, Nothing, Nothing
, Nothing, typeof(Main.var"##WeaveSandBox#277".hs78_cons), Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBS
ERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, Vector{Float64}, 
SciMLBase.NullParameters, Vector{Float64}, Vector{Float64}, Nothing, Vector
{Float64}, Vector{Float64}, Nothing, Nothing, Base.Pairs{Symbol, Union{}, N
othing, @NamedTuple{}}}(SciMLBase.OptimizationFunction{true, ADTypes.AutoFo
rwardDiff{nothing, Nothing}, typeof(Main.var"##WeaveSandBox#277".hs80_f), N
othing, Nothing, Nothing, Nothing, Nothing, typeof(Main.var"##WeaveSandBox#
277".hs78_cons), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Noth
ing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing,
 Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.F
ullSpecialize}(Main.var"##WeaveSandBox#277".hs80_f, ADTypes.AutoForwardDiff
(), nothing, nothing, nothing, nothing, nothing, Main.var"##WeaveSandBox#27
7".hs78_cons, nothing, nothing, nothing, nothing, nothing, nothing, nothing
, SciMLBase.DEFAULT_OBSERVED_NO_TIME, nothing, nothing, nothing, nothing, n
othing, nothing, nothing, nothing, nothing, nothing), [-2.0, 2.0, 2.0, -1.0
, -1.0], SciMLBase.NullParameters(), [-2.3, -2.3, -3.2, -3.2, -3.2], [2.3, 
2.3, 3.2, 3.2, 3.2], nothing, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], nothing, no
thing, Base.Pairs{Symbol, Union{}, Nothing, @NamedTuple{}}()), fstar = 0.05
394984777027201)
 (name = "HS26 (n=3)", prob = SciMLBase.OptimizationProblem{true, SciMLBase
.OptimizationFunction{true, ADTypes.AutoForwardDiff{nothing, Nothing}, type
of(Main.var"##WeaveSandBox#277".hs26_f), Nothing, Nothing, Nothing, Nothing
, Nothing, typeof(Main.var"##WeaveSandBox#277".hs26_cons), Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBS
ERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, Vector{Float64}, 
SciMLBase.NullParameters, Nothing, Nothing, Nothing, Vector{Float64}, Vecto
r{Float64}, Nothing, Nothing, Base.Pairs{Symbol, Union{}, Nothing, @NamedTu
ple{}}}(SciMLBase.OptimizationFunction{true, ADTypes.AutoForwardDiff{nothin
g, Nothing}, typeof(Main.var"##WeaveSandBox#277".hs26_f), Nothing, Nothing,
 Nothing, Nothing, Nothing, typeof(Main.var"##WeaveSandBox#277".hs26_cons),
 Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciM
LBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothin
g, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}(M
ain.var"##WeaveSandBox#277".hs26_f, ADTypes.AutoForwardDiff(), nothing, not
hing, nothing, nothing, nothing, Main.var"##WeaveSandBox#277".hs26_cons, no
thing, nothing, nothing, nothing, nothing, nothing, nothing, SciMLBase.DEFA
ULT_OBSERVED_NO_TIME, nothing, nothing, nothing, nothing, nothing, nothing,
 nothing, nothing, nothing, nothing), [-2.6, 2.0, 2.0], SciMLBase.NullParam
eters(), nothing, nothing, nothing, [0.0], [0.0], nothing, nothing, Base.Pa
irs{Symbol, Union{}, Nothing, @NamedTuple{}}()), fstar = 0.0)
 (name = "Catenary (n=20)", prob = SciMLBase.OptimizationProblem{true, SciM
LBase.OptimizationFunction{true, ADTypes.AutoForwardDiff{nothing, Nothing},
 typeof(Main.var"##WeaveSandBox#277".catenary_f), Nothing, Nothing, Nothing
, Nothing, Nothing, typeof(Main.var"##WeaveSandBox#277".catenary_cons), Not
hing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBas
e.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing, N
othing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}, Vect
or{Float64}, SciMLBase.NullParameters, Nothing, Nothing, Nothing, Vector{Fl
oat64}, Vector{Float64}, Nothing, Nothing, Base.Pairs{Symbol, Union{}, Noth
ing, @NamedTuple{}}}(SciMLBase.OptimizationFunction{true, ADTypes.AutoForwa
rdDiff{nothing, Nothing}, typeof(Main.var"##WeaveSandBox#277".catenary_f), 
Nothing, Nothing, Nothing, Nothing, Nothing, typeof(Main.var"##WeaveSandBox
#277".catenary_cons), Nothing, Nothing, Nothing, Nothing, Nothing, Nothing,
 Nothing, typeof(SciMLBase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Not
hing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, SciMLB
ase.FullSpecialize}(Main.var"##WeaveSandBox#277".catenary_f, ADTypes.AutoFo
rwardDiff(), nothing, nothing, nothing, nothing, nothing, Main.var"##WeaveS
andBox#277".catenary_cons, nothing, nothing, nothing, nothing, nothing, not
hing, nothing, SciMLBase.DEFAULT_OBSERVED_NO_TIME, nothing, nothing, nothin
g, nothing, nothing, nothing, nothing, nothing, nothing, nothing), [0.09090
909090909091, -0.11269302273657188, 0.18181818181818182, -0.216256326982239
04, 0.2727272727272727, -0.30229982974170333, 0.36363636363636365, -0.36385
27981418074, 0.45454545454545453, -0.3959285767523731, 0.5454545454545454, 
-0.39592857675237314, 0.6363636363636364, -0.3638527981418074, 0.7272727272
727273, -0.30229982974170333, 0.8181818181818182, -0.21625632698223898, 0.9
090909090909091, -0.11269302273657203], SciMLBase.NullParameters(), nothing
, nothing, nothing, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], nothing, nothing
, Base.Pairs{Symbol, Union{}, Nothing, @NamedTuple{}}()), fstar = -2.933993
948199599)
```



| Problem | n | Eq | Ineq | Box bounds | Reference f* |
|:--|--:|--:|--:|:--|--:|
| HS71 (n=4) | 4 | 1 | 1 | yes | 17.0140172892 |
| RosenSuzuki (n=4) | 4 | 0 | 3 | no | -44 |
| HS100 (n=7) | 7 | 0 | 4 | no | 680.630057374 |
| HS77 (n=5) | 5 | 2 | 0 | no | 0.24150512879 |
| HS78 (n=5) | 5 | 3 | 0 | no | -2.91970040896 |
| HS80 (n=5) | 5 | 3 | 0 | yes | 0.0539498477703 |
| HS26 (n=3) | 3 | 1 | 0 | no | 0 |
| Catenary (n=20) | 20 | 11 | 0 | no | -2.9339939482 |





Verify the solved hanging chain geometry against its initial guess:

```julia
xs_0 = vcat(0.0, cat_x0[1:2:end], 1.0)
ys_0 = vcat(0.0, cat_x0[2:2:end], 0.0)
cat_x_ref = Float64.(ref_cat.x)
xs_s = vcat(0.0, cat_x_ref[1:2:end], 1.0)
ys_s = vcat(0.0, cat_x_ref[2:2:end], 0.0)
plot(xs_0, ys_0; label = "Initial guess", linestyle = :dash, marker = :circle,
    xlabel = "x", ylabel = "y", title = "Catenary (n=20) Reference Solution",
    aspect_ratio = :equal, legend = :bottomleft, size = (640, 380))
plot!(xs_s, ys_s; label = "Reference optimum", linewidth = 2, marker = :diamond)
```

![](figures/constrained_local_5_1.png)



## Work-Precision Showcases

Representative work-precision sweeps via
`SciMLBenchmarkTools.autobenchmark(..., LocalOptimization(coverage = :comprehensive, include_derivative_free = true); best_ranking = :pareto)`
on `HS71`, `HS100`, and `Catenary (n=20)`. We use `timeout = 25.0` seconds so
first-compile latency in interior-point solvers does not prematurely fail the coarsest
tolerance point.

```julia
function run_showcase(item; abstols = 1.0 ./ 10.0 .^ (3:8), maxiters = 1000, numruns = 3, timeout = 25.0)
    profile = LocalOptimization(
        coverage = :comprehensive,
        include_derivative_free = true,
        opt_value = item.fstar,
        abstols = abstols,
        reltols = abstols,
        maxiters = maxiters,
        numruns = numruns,
        timeout = timeout,
    )
    return silent_autobenchmark(
        item.prob, profile;
        env = @__MODULE__,
        best_ranking = :pareto,
        problem_name = item.name,
    )
end
```

```
run_showcase (generic function with 1 method)
```





### HS71 (`n = 4`, 1 ineq + 1 eq + bounds)

```julia
report_hs71 = run_showcase(constrained_problems[1])
for view in plot_views(report_hs71)
    display(plot(view))
end
```

![](figures/constrained_local_7_1.png)
![](figures/constrained_local_7_2.png)
![](figures/constrained_local_7_3.png)

```julia
Base.Text(report_summary_markdown(report_hs71))
```

# Benchmark Report: HS71 (n=4)

## Lane: `:optimization` (`:objective_gap`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| Ipopt | 6/6 | 1.74e-09 | 0.00116 | interior_point, ipopt, optimization, reference, local_optimization, bounded, constrained, external |
| MadNLP | 6/6 | 1.74e-09 | 0.000273 | interior_point, madnlp, optimization, reference, local_optimization, bounded, constrained, external |
| LBFGSB | 0/6 | — | — | quasi_newton, lbfgsb, optimization, local_optimization, bounded, constrained, external |
| NLopt AUGLAG (LD_LBFGS) | 6/6 | 1.37e-09 | 0.000206 | augmented_lagrangian, nlopt, optimization, local_optimization, bounded, constrained, external |
| NLopt LD_SLSQP | 6/6 | 5.68e-09 | 2.3e-05 | sqp, nlopt, optimization, local_optimization, bounded, constrained, external |
| IPNewton | 6/6 | 4.06e-09 | 0.000169 | interior_point, optim, optimization, local_optimization, bounded, constrained, constrained_only |

## Failures and Timeouts

| Lane | Algorithm | abstol | reltol | Status | Detail |
|:--|:--|--:|--:|:--|:--|
| optimization | LBFGSB | 0.001 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | LBFGSB | 0.0001 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | LBFGSB | 1e-05 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | LBFGSB | 1e-06 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | LBFGSB | 1e-07 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | LBFGSB | 1e-08 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| NLopt LD_LBFGS | nlopt | algorithm does not support nonlinear constraints |
| BFGS | optim | algorithm does not support nonlinear constraints |
| LBFGS | optim | algorithm does not support nonlinear constraints |
| NelderMead | optim | algorithm does not support nonlinear constraints |
| Adam | optimisers | stochastic solvers disabled on LocalOptimization profile |
| PolyOpt | optimization | algorithm does not support box bounds (lb/ub) |
| NLopt GN_CRS2_LM | nlopt | global optimization solvers disabled on LocalOptimization profile |
| NLopt GN_DIRECT | nlopt | global optimization solvers disabled on LocalOptimization profile |
| NLopt LN_BOBYQA | nlopt | algorithm does not support nonlinear constraints |
| ConjugateGradient | optim | algorithm does not support nonlinear constraints |
| Newton | optim | algorithm does not support nonlinear constraints |
| NewtonTrustRegion | optim | algorithm does not support nonlinear constraints |
| ParticleSwarm | optim | global optimization solvers disabled on LocalOptimization profile |
| SAMIN | optim | global optimization solvers disabled on LocalOptimization profile |
| SimulatedAnnealing | optim | global optimization solvers disabled on LocalOptimization profile |
| AdamW | optimisers | stochastic solvers disabled on LocalOptimization profile |
| RMSProp | optimisers | stochastic solvers disabled on LocalOptimization profile |
| NLopt GN_ESCH | nlopt | global optimization solvers disabled on LocalOptimization profile |
| KrylovTrustRegion | optim | algorithm does not support nonlinear constraints |






### HS100 (`n = 7`, 4 nonlinear ineqs)

```julia
report_hs100 = run_showcase(constrained_problems[3])
for view in plot_views(report_hs100)
    display(plot(view))
end
```

![](figures/constrained_local_9_1.png)
![](figures/constrained_local_9_2.png)
![](figures/constrained_local_9_3.png)

```julia
Base.Text(report_summary_markdown(report_hs100))
```

# Benchmark Report: HS100 (n=7)

## Lane: `:optimization` (`:objective_gap`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| Ipopt | 6/6 | 3.1e-09 | 0.00149 | interior_point, ipopt, optimization, reference, local_optimization, constrained, external |
| MadNLP | 6/6 | 3.1e-09 | 0.000419 | interior_point, madnlp, optimization, reference, local_optimization, constrained, external |
| LBFGSB | 6/6 | 10.4 | 0.000705 | quasi_newton, lbfgsb, optimization, local_optimization, constrained, external |
| NLopt AUGLAG (LD_LBFGS) | 6/6 | 3.33e-07 | 0.000477 | augmented_lagrangian, nlopt, optimization, local_optimization, constrained, external |
| NLopt LD_SLSQP | 6/6 | 2.94e-08 | 5.48e-05 | sqp, nlopt, optimization, local_optimization, constrained, external |
| IPNewton | 6/6 | 1.12e-07 | 0.000164 | interior_point, optim, optimization, local_optimization, constrained, constrained_only |

## Failures and Timeouts

_No solver failures or timeouts recorded._

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| NLopt LD_LBFGS | nlopt | algorithm does not support nonlinear constraints |
| BFGS | optim | algorithm does not support nonlinear constraints |
| LBFGS | optim | algorithm does not support nonlinear constraints |
| NelderMead | optim | algorithm does not support nonlinear constraints |
| Adam | optimisers | stochastic solvers disabled on LocalOptimization profile |
| PolyOpt | optimization | algorithm does not support nonlinear constraints |
| NLopt GN_CRS2_LM | nlopt | global optimization solvers disabled on LocalOptimization profile |
| NLopt GN_DIRECT | nlopt | global optimization solvers disabled on LocalOptimization profile |
| NLopt LN_BOBYQA | nlopt | algorithm does not support nonlinear constraints |
| ConjugateGradient | optim | algorithm does not support nonlinear constraints |
| Newton | optim | algorithm does not support nonlinear constraints |
| NewtonTrustRegion | optim | algorithm does not support nonlinear constraints |
| ParticleSwarm | optim | global optimization solvers disabled on LocalOptimization profile |
| SAMIN | optim | global optimization solvers disabled on LocalOptimization profile |
| SimulatedAnnealing | optim | global optimization solvers disabled on LocalOptimization profile |
| AdamW | optimisers | stochastic solvers disabled on LocalOptimization profile |
| RMSProp | optimisers | stochastic solvers disabled on LocalOptimization profile |
| NLopt GN_ESCH | nlopt | global optimization solvers disabled on LocalOptimization profile |
| KrylovTrustRegion | optim | algorithm does not support nonlinear constraints |






### Catenary (`n = 20`, 11 nonlinear eqs)

```julia
report_cat = run_showcase(constrained_problems[8])
for view in plot_views(report_cat)
    display(plot(view))
end
```

![](figures/constrained_local_11_1.png)
![](figures/constrained_local_11_2.png)
![](figures/constrained_local_11_3.png)

```julia
Base.Text(report_summary_markdown(report_cat))
```

# Benchmark Report: Catenary (n=20)

## Lane: `:optimization` (`:objective_gap`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| Ipopt | 6/6 | 1.94e-09 | 0.00136 | interior_point, ipopt, optimization, reference, local_optimization, constrained, external |
| MadNLP | 6/6 | 1.94e-09 | 0.000548 | interior_point, madnlp, optimization, reference, local_optimization, constrained, external |
| LBFGSB | 0/6 | — | — | quasi_newton, lbfgsb, optimization, local_optimization, constrained, external |
| NLopt AUGLAG (LD_LBFGS) | 6/6 | 6.71e-08 | 0.00128 | augmented_lagrangian, nlopt, optimization, local_optimization, constrained, external |
| NLopt LD_SLSQP | 6/6 | 6.02e-06 | 0.000119 | sqp, nlopt, optimization, local_optimization, constrained, external |
| IPNewton | 6/6 | 3.06e-06 | 0.00101 | interior_point, optim, optimization, local_optimization, constrained, constrained_only |

## Failures and Timeouts

| Lane | Algorithm | abstol | reltol | Status | Detail |
|:--|:--|--:|--:|:--|:--|
| optimization | LBFGSB | 0.001 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | LBFGSB | 0.0001 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | LBFGSB | 1e-05 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | LBFGSB | 1e-06 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | LBFGSB | 1e-07 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |
| optimization | LBFGSB | 1e-08 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, objective_gap=NaN) |

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| NLopt LD_LBFGS | nlopt | algorithm does not support nonlinear constraints |
| BFGS | optim | algorithm does not support nonlinear constraints |
| LBFGS | optim | algorithm does not support nonlinear constraints |
| NelderMead | optim | algorithm does not support nonlinear constraints |
| Adam | optimisers | stochastic solvers disabled on LocalOptimization profile |
| PolyOpt | optimization | algorithm does not support nonlinear constraints |
| NLopt GN_CRS2_LM | nlopt | global optimization solvers disabled on LocalOptimization profile |
| NLopt GN_DIRECT | nlopt | global optimization solvers disabled on LocalOptimization profile |
| NLopt LN_BOBYQA | nlopt | algorithm does not support nonlinear constraints |
| ConjugateGradient | optim | algorithm does not support nonlinear constraints |
| Newton | optim | algorithm does not support nonlinear constraints |
| NewtonTrustRegion | optim | algorithm does not support nonlinear constraints |
| ParticleSwarm | optim | global optimization solvers disabled on LocalOptimization profile |
| SAMIN | optim | global optimization solvers disabled on LocalOptimization profile |
| SimulatedAnnealing | optim | global optimization solvers disabled on LocalOptimization profile |
| AdamW | optimisers | stochastic solvers disabled on LocalOptimization profile |
| RMSProp | optimisers | stochastic solvers disabled on LocalOptimization profile |
| NLopt GN_ESCH | nlopt | global optimization solvers disabled on LocalOptimization profile |
| KrylovTrustRegion | optim | algorithm does not support nonlinear constraints |






## Multi-Problem Sweep and Dolan-Moré Performance Profile

Across all 8 constrained problems, we use `SciMLBenchmarkTools.benchmark_plan` to
discover all compatible loaded solvers automatically and run each solver after warm-up
with a finite time budget (`maxtime = 15.0` seconds, `maxiters = 1500`, tolerance `1e-6`).
A solve counts as **successful** when it returns a successful `retcode`
(`SciMLBase.successful_retcode`; `MaxIters` and every other failure code count as
non-converged) and a finite objective satisfying both:

- Optimality: $|f(x) - f^*| \le \max(10^{-3}, 10^{-3} |f^*|)$
- Feasibility: maximum bound and constraint violation $\le 10^{-5}$

```julia
const _SETUP_META_KEYS = (:alg, :tags, :spec_id, :name, :auto_tags,
    :allow_maxiters_retcode, :fixed_budget, :prob_choice, :abstol, :reltol)

function safe_solve(prob, setup; tol = 1.0e-6, maxiters = 1500, maxtime = 15.0)
    alg = setup[:alg]
    extra = Dict{Symbol, Any}(k => v for (k, v) in setup if !(k in _SETUP_META_KEYS))
    kw = merge(extra, Dict{Symbol, Any}(:abstol => tol, :reltol => tol, :maxiters => maxiters, :maxtime => maxtime))
    t0 = time_ns()
    sol = quiet_call(() -> solve(prob, alg; kw...))
    dt = (time_ns() - t0) * 1.0e-9
    return sol, dt
end

function classify_solution(prob, sol, fstar; gap_tol = 1.0e-3, feas_tol = 1.0e-5)
    obj = Float64(sol.objective)
    finite = isfinite(obj) && all(isfinite, sol.u)
    gap = finite ? abs(obj - fstar) : NaN
    viol = finite ? max_violation(prob, sol.u) : NaN
    solved = finite && successful_retcode(sol.retcode) &&
        gap <= max(gap_tol, gap_tol * abs(fstar)) && viol <= feas_tol
    return (; solved, finite, gap, viol)
end

function run_constrained_sweep(items; tol = 1.0e-6, maxiters = 1500, maxtime = 15.0, gap_tol = 1.0e-3, feas_tol = 1.0e-5)
    profile = LocalOptimization(
        coverage = :comprehensive,
        include_derivative_free = true,
        opt_value = 0.0,
        maxiters = maxiters,
        numruns = 1,
        timeout = maxtime,
    )
    solver_order = Symbol[]
    solver_names = Dict{Symbol, String}()
    plans = Vector{Any}(undef, length(items))
    for (pi, item) in enumerate(items)
        plan = benchmark_plan(item.prob, profile; env = @__MODULE__, problem_name = item.name)
        plans[pi] = plan
        lane = plan.lanes[1]
        for (sid, s) in zip(lane.spec_ids, lane.setups)
            if !haskey(solver_names, sid)
                push!(solver_order, sid)
                solver_names[sid] = String(s[:name])
            end
        end
    end

    np = length(items)
    ns = length(solver_order)
    times = fill(NaN, np, ns)
    gaps = fill(NaN, np, ns)
    viols = fill(NaN, np, ns)
    solved = falses(np, ns)
    failed = falses(np, ns)
    applicable = falses(np, ns)

    for (pi, item) in enumerate(items)
        lane = plans[pi].lanes[1]
        sid_to_setup = Dict(sid => s for (sid, s) in zip(lane.spec_ids, lane.setups))
        for (si, sid) in enumerate(solver_order)
            haskey(sid_to_setup, sid) || continue
            applicable[pi, si] = true
            setup = sid_to_setup[sid]
            try
                # Warm-up solve
                safe_solve(item.prob, setup; tol = tol, maxiters = maxiters, maxtime = maxtime)
                sol, dt = safe_solve(item.prob, setup; tol = tol, maxiters = maxiters, maxtime = maxtime)
                outcome = classify_solution(item.prob, sol, item.fstar; gap_tol, feas_tol)
                if outcome.finite
                    times[pi, si] = dt
                    gaps[pi, si] = outcome.gap
                    viols[pi, si] = outcome.viol
                end
                solved[pi, si] = outcome.solved
                failed[pi, si] = !outcome.solved
            catch
                failed[pi, si] = true
            end
        end
    end

    return (;
        solver_ids = solver_order,
        solver_names = [solver_names[sid] for sid in solver_order],
        times, gaps, viols, solved, failed, applicable,
    )
end

function dolan_more_plot(res; title::String, max_ratio::Float64 = 1000.0)
    np, ns = size(res.times)
    ratios = fill(Inf, np, ns)
    for pi in 1:np
        best = Inf
        for si in 1:ns
            if res.solved[pi, si] && isfinite(res.times[pi, si]) && res.times[pi, si] > 0
                best = min(best, res.times[pi, si])
            end
        end
        if isfinite(best)
            for si in 1:ns
                if res.solved[pi, si] && isfinite(res.times[pi, si])
                    ratios[pi, si] = res.times[pi, si] / best
                end
            end
        end
    end

    order = sort(1:ns; by = si -> (-count(@view res.solved[:, si]), begin
        rs = filter(isfinite, @view ratios[:, si])
        isempty(rs) ? Inf : median(rs)
    end))

    p = plot(;
        title = title,
        xlabel = "Performance ratio tau (time / best solver time)",
        ylabel = "Fraction of problems solved",
        xscale = :log10,
        xlims = (1.0, max_ratio),
        ylims = (0.0, 1.05),
        legend = :outertopright,
        size = (920, 480),
        left_margin = 5Plots.mm,
        bottom_margin = 5Plots.mm,
    )
    for si in order
        rs = sort(filter(r -> isfinite(r) && r <= max_ratio, @view ratios[:, si]))
        xs = Float64[1.0]
        ys = Float64[0.0]
        for (k, r) in enumerate(rs)
            push!(xs, r)
            push!(ys, (k - 1) / np)
            push!(xs, r)
            push!(ys, k / np)
        end
        push!(xs, max_ratio)
        push!(ys, length(rs) / np)
        plot!(p, xs, ys; label = res.solver_names[si], linewidth = 2)
    end
    return p
end

function constrained_scoreboard_markdown(res; title::String)
    np, ns = size(res.times)
    rows = NamedTuple[]
    for si in 1:ns
        n_app = count(@view res.applicable[:, si])
        n_sol = count(@view res.solved[:, si])
        n_fail = count(@view res.failed[:, si])
        t_vals = [res.times[pi, si] for pi in 1:np if res.solved[pi, si] && isfinite(res.times[pi, si])]
        g_vals = [res.gaps[pi, si] for pi in 1:np if isfinite(res.gaps[pi, si])]
        v_vals = [res.viols[pi, si] for pi in 1:np if isfinite(res.viols[pi, si])]
        push!(rows, (;
            name = res.solver_names[si],
            solved = n_sol,
            applicable = n_app,
            rate = n_app > 0 ? 100.0 * n_sol / n_app : 0.0,
            med_ms = isempty(t_vals) ? NaN : 1.0e3 * median(t_vals),
            med_gap = isempty(g_vals) ? NaN : median(g_vals),
            med_viol = isempty(v_vals) ? NaN : median(v_vals),
            failed = n_fail,
        ))
    end
    sort!(rows; by = r -> (-r.solved, isnan(r.med_ms) ? Inf : r.med_ms))
    io = IOBuffer()
    println(io, "### ", title)
    println(io)
    println(io, "| Solver | Solved | Success Rate | Median Time (ms) | Median Gap | Median Max Viol | Non-converged / Failed |")
    println(io, "|:--|--:|--:|--:|--:|--:|--:|")
    for r in rows
        t_str = isnan(r.med_ms) ? "-" : @sprintf("%.3f", r.med_ms)
        g_str = isnan(r.med_gap) ? "-" : @sprintf("%.2e", r.med_gap)
        v_str = isnan(r.med_viol) ? "-" : @sprintf("%.2e", r.med_viol)
        @printf(io, "| %s | %d/%d | %.1f%% | %s | %s | %s | %d |\n",
            r.name, r.solved, r.applicable, r.rate, t_str, g_str, v_str, r.failed)
    end
    return String(take!(io))
end

# A feasible point with the optimal objective counts as solved only with a successful retcode.
let x_opt = ones(3), optimal = (; objective = 0.0, u = x_opt)
    classify_solution(prob_hs26, (; optimal..., retcode = ReturnCode.Success), 0.0).solved ||
        error("a successful optimal solution must count as solved")
    for code in (ReturnCode.MaxIters, ReturnCode.Failure, ReturnCode.Infeasible)
        classify_solution(prob_hs26, (; optimal..., retcode = code), 0.0).solved &&
            error("a $code solution must not count as solved")
    end
end

res_cons = run_constrained_sweep(constrained_problems; tol = 1.0e-6, maxiters = 1500, maxtime = 15.0, gap_tol = 1.0e-3, feas_tol = 1.0e-5)
dolan_more_plot(res_cons; title = "Dolan-Moré Performance Profile — Constrained (8 problems)", max_ratio = 1000.0)
```

![](figures/constrained_local_13_1.png)

```julia
Base.Text(constrained_scoreboard_markdown(res_cons; title = "Constrained Cross-Problem Scoreboard"))
```

### Constrained Cross-Problem Scoreboard

| Solver | Solved | Success Rate | Median Time (ms) | Median Gap | Median Max Viol | Non-converged / Failed |
|:--|--:|--:|--:|--:|--:|--:|
| NLopt LD_SLSQP | 8/8 | 100.0% | 0.212 | 1.98e-09 | 2.14e-08 | 0 |
| NLopt AUGLAG (LD_LBFGS) | 8/8 | 100.0% | 0.611 | 5.42e-08 | 2.30e-07 | 0 |
| MadNLP | 8/8 | 100.0% | 1.001 | 9.80e-10 | 4.47e-11 | 0 |
| Ipopt | 8/8 | 100.0% | 2.329 | 9.80e-10 | 4.47e-11 | 0 |
| IPNewton | 7/8 | 87.5% | 0.552 | 2.04e-06 | 2.50e-08 | 1 |
| LBFGSB | 0/8 | 0.0% | - | 3.21e-07 | 2.00e-15 | 8 |



```julia
Threads.nthreads()
```

```
10
```





## Appendix


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/Optimization","constrained_local.jmd")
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
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/Optimization/Project.toml`
  [6e4b80f9] BenchmarkTools v1.8.0
  [f6369f11] ForwardDiff v1.5.1
  [961ee093] ModelingToolkit v11.49.1
⌃ [7f7a1694] Optimization v5.9.2
  [3e6eede4] OptimizationBBO v0.4.18
  [bd407f91] OptimizationCMAEvolutionStrategy v0.3.18
  [cb963754] OptimizationEvolutionary v0.4.19
  [43fad042] OptimizationIpopt v1.5.1
⌃ [22f7324a] OptimizationLBFGSB v1.6.1
  [5d9c809f] OptimizationMadNLP v2.4.1
  [4e6fcdb7] OptimizationNLopt v0.3.23
  [36348300] OptimizationOptimJL v0.4.27
  [42dfb2eb] OptimizationOptimisers v0.3.29
  [500b13db] OptimizationPolyalgorithms v0.3.14
  [91a5bcdd] Plots v1.41.11
  [b3e5b1b7] SciMLBenchmarkTools v1.1.0
  [31c91b34] SciMLBenchmarks v0.2.3
  [510db2f7] SimpleOptimization v2.0.4
  [10745b16] Statistics v1.11.5
⌃ [e88e6eb3] Zygote v0.7.24
  [37e2e46d] LinearAlgebra v1.12.0
  [de0858da] Printf v1.11.0
Info Packages marked with ⌃ have new versions available and may be upgradable.
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/Optimization/Manifest.toml`
  [47edcb42] ADTypes v1.25.1
  [14f7f29c] AMD v0.5.4
  [621f4979] AbstractFFTs v1.5.0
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
  [b2a6c25c] BinaryHeaps v1.1.0
  [caf10ac8] BipartiteGraphs v0.1.16
⌃ [a134a8b2] BlackBoxOptim v0.6.12
  [8e7c35d0] BlockArrays v1.11.0
⌃ [70df07ce] BracketingNonlinearSolve v1.16.0
  [fa961155] CEnum v1.0.0
  [8d3b24bd] CMAEvolutionStrategy v0.2.6
  [082447d4] ChainRules v1.74.15
⌃ [d360d2e6] ChainRulesCore v1.27.0
  [35d6a980] ColorSchemes v3.32.0
  [3da002f7] ColorTypes v0.12.5
  [c3611d14] ColorVectorSpace v0.11.3
  [5ae59095] Colors v0.13.4
⌅ [861a8166] Combinatorics v1.0.2
  [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
  [f70d9fcc] CommonWorldInvalidations v1.2.3
  [34da2185] Compat v4.18.1
  [b152e2b5] CompositeTypes v0.1.4
  [a33af91c] CompositionsBase v0.1.2
  [2569d6c7] ConcreteStructs v0.2.10
  [88cd18e8] ConsoleProgressMonitor v0.1.2
  [187b0558] ConstructionBase v1.6.1
  [d38c429a] Contour v0.6.3
  [a8cc5b0e] Crayons v4.2.0
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [8bb1440f] DelimitedFiles v1.9.1
  [2b5f629d] DiffEqBase v7.23.3
  [459566f4] DiffEqCallbacks v4.20.1
  [163ba53b] DiffResults v1.1.0
  [b552c78f] DiffRules v1.18.1
  [a0c0ee7d] DifferentiationInterface v0.7.22
  [31c24e10] Distributions v0.25.136
⌅ [ffbed154] DocStringExtensions v0.9.5
  [5b8099bc] DomainSets v0.8.3
  [7c1d4256] DynamicPolynomials v0.7.1
  [4e289a0a] EnumX v1.0.7
  [f151be2c] EnzymeCore v0.8.31
  [86b6b26d] Evolutionary v0.12.5
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [55351af7] ExproniconLite v0.10.16
  [c87230d0] FFMPEG v0.4.6
  [7034ab61] FastBroadcast v2.0.0
  [9aa1b823] FastClosures v0.3.2
  [a4df4552] FastPower v1.5.3
  [1a297f60] FillArrays v1.19.0
  [64ca27bc] FindFirstFunctions v3.4.2
  [6a86dc24] FiniteDiff v2.33.1
  [53c48c17] FixedPointNumbers v0.9.4
  [1fa38f19] Format v1.3.7
  [f6369f11] ForwardDiff v1.5.1
  [a85aefff] FunctionMaps v0.1.2
  [069b7b12] FunctionWrappers v1.1.3
  [77dc65aa] FunctionWrappersWrappers v1.13.1
  [d9f16b24] Functors v0.5.5
  [46192b85] GPUArraysCore v0.2.2
  [28b8d3ca] GR v0.73.30
  [a0844989] Gamma v1.2.2
  [86223c79] Graphs v1.15.0
  [076d061b] HashArrayMappedTries v0.2.0
⌅ [eafb193a] Highlights v0.5.3
  [34004b35] HypergeometricFunctions v0.3.31
⌃ [7869d1d1] IRTools v0.4.26
  [3263718b] ImplicitDiscreteSolve v2.3.1
  [d25df0c9] Inflate v0.1.5
  [842dd82b] InlineStrings v2.0.1
  [18e54dd8] IntegerMathUtils v0.1.4
  [8197267c] IntervalSets v0.7.15
  [3587e190] InverseFunctions v0.1.18
  [41ab1584] InvertedIndices v1.3.1
  [b6b21f68] Ipopt v1.17.3
  [92d709cd] IrrationalConstants v0.2.7
  [82899510] IteratorInterfaceExtensions v1.0.0
  [1019f520] JLFzf v0.1.11
  [692b3bcd] JLLWrappers v1.8.0
⌅ [682c06a0] JSON v0.21.4
  [ae98c720] Jieko v0.2.1
  [ccbc3e58] JumpProcesses v10.3.0
  [ba0b0d4f] Krylov v0.10.14
  [5be7bae1] LBFGSB v0.4.1
  [40e66cde] LDLFactorizations v0.10.2
  [2faa5264] LHLFactorization v2.6.0
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.18
  [21706172] LazyJLLWrappers v1.2.7
  [1d6d02ad] LeftChildRightSiblingTrees v0.3.0
⌃ [87fe0de2] LineSearch v0.1.22
  [d3d80556] LineSearches v7.8.2
  [5c8ed15e] LinearOperators v2.14.4
⌃ [7ed4a6bd] LinearSolve v5.26.0
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [1914dd2f] MacroTools v0.5.17
⌅ [2621e9c9] MadNLP v0.11.0
  [a3da1e36] MatchMaker v1.3.3
  [bb5d69b7] MaybeInplace v0.1.9
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
  [961ee093] ModelingToolkit v11.49.1
⌃ [7771a370] ModelingToolkitBase v1.86.0
  [6bb917b9] ModelingToolkitTearing v1.20.10
  [2e0e35c7] Moshi v0.3.13
  [46d2c3a1] MuladdMacro v0.2.8
  [102ac46a] MultivariatePolynomials v0.6.7
  [ffc61752] Mustache v1.1.0
  [d8a4904e] MutableArithmetics v1.9.5
  [a4795742] NLPModels v0.21.12
  [d41bc354] NLSolversBase v8.0.1
  [76087f3c] NLopt v1.3.0
  [77ba4419] NaNMath v1.2.0
⌃ [be0214bd] NonlinearSolveBase v2.59.0
⌃ [5959db7a] NonlinearSolveFirstOrder v2.11.3
  [6fe1bfb0] OffsetArrays v1.18.0
  [429524aa] Optim v2.3.2
  [3bd65402] Optimisers v0.4.14
⌃ [7f7a1694] Optimization v5.9.2
  [3e6eede4] OptimizationBBO v0.4.18
⌃ [bca83a33] OptimizationBase v5.11.1
  [bd407f91] OptimizationCMAEvolutionStrategy v0.3.18
  [cb963754] OptimizationEvolutionary v0.4.19
  [43fad042] OptimizationIpopt v1.5.1
⌃ [22f7324a] OptimizationLBFGSB v1.6.1
  [5d9c809f] OptimizationMadNLP v2.4.1
  [064b21be] OptimizationNLPModels v1.6.2
  [4e6fcdb7] OptimizationNLopt v0.3.23
  [36348300] OptimizationOptimJL v0.4.27
  [42dfb2eb] OptimizationOptimisers v0.3.29
  [500b13db] OptimizationPolyalgorithms v0.3.14
  [bac558e1] OrderedCollections v2.0.3
⌃ [bbf590c4] OrdinaryDiffEqCore v4.23.4
  [90014a1f] PDMats v0.11.41
⌅ [69de0a69] Parsers v2.8.11
  [ccf2f8ad] PlotThemes v3.3.0
  [995b91a9] PlotUtils v1.5.1
  [91a5bcdd] Plots v1.41.11
  [e409e4f3] PoissonRandom v0.4.16
  [2dfb63ee] PooledArrays v1.4.3
  [85a6dd25] PositiveFactorizations v0.2.4
  [d236fae5] PreallocationTools v1.7.3
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [27ebfcd6] Primes v0.5.7
  [33c8b6b6] ProgressLogging v0.1.6
  [92933f4c] ProgressMeter v1.13.0
  [43287f4e] PtrArrays v1.4.0
  [0c0d3e7f] PureKLU v1.8.0
  [1fd47b50] QuadGK v2.11.3
  [a3311ec8] ReactantCore v0.1.28
  [988b38a3] ReadOnlyArrays v0.2.0
  [795d4caa] ReadOnlyDicts v1.0.1
  [c1ae055f] RealDot v0.1.0
  [3cdcf5f2] RecipesBase v1.4.0
  [01d81517] RecipesPipeline v0.6.12
  [731186ca] RecursiveArrayTools v4.8.0
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
  [9fe22ead] RespecializeParams v1.3.1
  [79098fc4] Rmath v0.9.0
  [f2b01f46] Roots v3.0.18
  [7e49a35a] RuntimeGeneratedFunctions v0.5.28
  [9dfe8606] SCCNonlinearSolve v1.17.2
⌃ [0bca4576] SciMLBase v3.63.5
  [b3e5b1b7] SciMLBenchmarkTools v1.1.0
  [31c91b34] SciMLBenchmarks v0.2.3
  [19f34311] SciMLJacobianOperators v0.1.21
  [a6db7da4] SciMLLogging v2.1.1
  [c0aeaf25] SciMLOperators v1.31.0
  [431bcebd] SciMLPublic v1.3.1
  [53ae85a6] SciMLStructures v1.10.7
  [7e506255] ScopedValues v1.6.2
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [992d4aef] Showoff v1.1.1
  [727e6d20] SimpleNonlinearSolve v2.15.2
  [510db2f7] SimpleOptimization v2.0.4
  [699a6c99] SimpleTraits v0.9.6
  [ed01d8cd] Sobol v1.5.0
  [ff4d7338] SolverCore v0.3.11
  [a2af1166] SortingAlgorithms v1.2.3
  [a57abbd0] SparseColumnPivotedQR v2.2.1
  [9f842d2f] SparseConnectivityTracer v1.2.5
  [dc90abb0] SparseInverseSubset v0.1.3
  [0a514795] SparseMatrixColorings v0.4.30
  [276daf66] SpecialFunctions v2.9.2
  [d9f839d0] SpecializedDeepcopy v0.3.1
  [cae243ae] StackViews v0.1.2
  [0c0c59c1] StarAlgebras v0.4.7
  [64909d44] StateSelection v1.11.1
  [90137ffa] StaticArrays v1.9.26
  [1e83bf80] StaticArraysCore v1.4.5
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
  [2913bbd2] StatsBase v0.34.14
  [4c63d2b9] StatsFuns v2.3.1
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
  [09ab397b] StructArrays v0.7.5
  [2efcf032] SymbolicIndexingInterface v0.3.59
  [19f23fe9] SymbolicLimits v1.3.6
⌃ [d1185830] SymbolicUtils v4.58.2
⌃ [0c5d862f] Symbolics v7.55.0
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [62fd8b95] TensorCore v0.1.1
  [8ea1fca8] TermInterface v2.0.1
  [5d786b92] TerminalLoggers v0.1.8
  [a759f4b9] TimerOutputs v1.2.3
  [781d530d] TruncatedStacktraces v1.4.0
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
  [41fe7b60] Unzip v0.2.0
  [d30d5f5c] WeakCacheSets v0.1.1
  [44d3d7a6] Weave v0.10.12
  [ddb6d928] YAML v0.4.18
⌃ [e88e6eb3] Zygote v0.7.24
  [700de1a5] ZygoteRules v0.2.8
  [ae81ac8f] ASL_jll v0.1.5+0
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
  [2e76f6c2] HarfBuzz_jll v100.15002.0+0
  [e33a78d0] Hwloc_jll v2.16.0+0
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
  [9cc047cb] Ipopt_jll v300.1400.2001+0
  [aacddb02] JpegTurbo_jll v3.2.2
  [c1c5ebd0] LAME_jll v4.1.0
  [88015f11] LERC_jll v4.3.1
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
  [81d17ec3] L_BFGS_B_jll v3.0.1+0
⌅ [e9f186c6] Libffi_jll v3.4.7+0
  [7e76a0d4] Libglvnd_jll v1.7.2+0
  [94ce4f54] Libiconv_jll v1.18.2
  [4b2f31a3] Libmount_jll v2.42.4+0
  [89763e89] Libtiff_jll v4.7.3+0
  [38a345b3] Libuuid_jll v2.42.4+0
  [d00139f3] METIS_jll v5.1.4+1
  [856f044c] MKL_jll v2025.2.0+0
  [d7ed1dd3] MUMPS_seq_jll v500.900.200+1
  [079eb43e] NLopt_jll v2.11.0+0
  [e7412a2a] Ogg_jll v1.3.6+0
  [656ef2d0] OpenBLAS32_jll v0.3.34+2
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
  [319450e9] SPRAL_jll v2025.9.18+1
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

