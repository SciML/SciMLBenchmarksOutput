---
author: "Aayush Sabharwal, Polic Marko"
title: "Transistor Amplifier DAE Work-Precision Diagrams"
---
```julia
using DiffEqDevTools, ODEInterfaceDiffEq, Plots
using OrdinaryDiffEq
using OrdinaryDiffEqBDF, OrdinaryDiffEqFIRK, OrdinaryDiffEqRosenbrock
using LinearAlgebra

# MTK structural simplify on this circuit leaves singular SCCs and an unstable
# reduced system (y₇ˍt / y₄ˍt / y₁ˍt blow up). Benchmark the hand mass-matrix
# form only, which matches the IVP Test Set residual structure.

const Ub = 6.0
const UF = 0.026
const α = 0.99
const β = 1e-6
const R₀ = 1e3
const R₁ = 9e3
const R₂ = 9e3
const R₃ = 9e3
const R₄ = 9e3
const R₅ = 9e3
const R₆ = 9e3
const R₇ = 9e3
const R₈ = 9e3
const R₉ = 9e3
const C₁ = 1e-6
const C₂ = 2e-6
const C₃ = 3e-6
const C₄ = 4e-6
const C₅ = 5e-6

tspan = (0.0, 0.2)

function transamp(du, u, p, t)
    y₁, y₂, y₃, y₄, y₅, y₆, y₇, y₈ = u
    Uₑ = 0.1 * sin(200π * t)
    g(x) = β * (exp(x / UF) - 1)

    du[1] = -Uₑ / R₀ + y₁ / R₀
    du[2] = -Ub / R₂ + y₂ * (1 / R₁ + 1 / R₂) - (α - 1) * g(y₂ - y₃)
    du[3] = -g(y₂ - y₃) + y₃ / R₃
    du[4] = -Ub / R₄ + y₄ / R₄ + α * g(y₂ - y₃)
    du[5] = -Ub / R₆ + y₅ * (1 / R₅ + 1 / R₆) - (α - 1) * g(y₅ - y₆)
    du[6] = -g(y₅ - y₆) + y₆ / R₇
    du[7] = -Ub / R₈ + y₇ / R₈ + α * g(y₅ - y₆)
    du[8] = y₈ / R₉
    nothing
end

dirMassMatrix = [-C₁ C₁ 0 0 0 0 0 0
                 C₁ -C₁ 0 0 0 0 0 0
                 0 0 -C₂ 0 0 0 0 0
                 0 0 0 -C₃ C₃ 0 0 0
                 0 0 0 C₃ -C₃ 0 0 0
                 0 0 0 0 0 -C₄ 0 0
                 0 0 0 0 0 0 -C₅ C₅
                 0 0 0 0 0 0 C₅ -C₅]
mmf = ODEFunction(transamp, mass_matrix = dirMassMatrix)
mmprob = ODEProblem(mmf, [0.0, 3.0, 3.0, 6.0, 3.0, 3.0, 6.0, 0.0], tspan)
mm_refsol = solve(mmprob, Rodas5(), reltol = 1e-12, abstol = 1e-12)

probs = [mmprob]
refs = [mm_refsol]
```

```
1-element Vector{SciMLBase.ODESolution{Float64, 2, Vector{Vector{Float64}},
 Nothing, Nothing, Vector{Float64}, Vector{Vector{Vector{Float64}}}, Nothin
g, SciMLBase.ODEProblem{Vector{Float64}, Tuple{Float64, Float64}, true, Sci
MLBase.NullParameters, SciMLBase.ODEFunction{true, SciMLBase.AutoSpecialize
, FunctionWrappersWrappers.FunctionWrappersWrapper{Tuple{FunctionWrappers.F
unctionWrapper{Nothing, Tuple{Vector{Float64}, Vector{Float64}, SciMLBase.N
ullParameters, Float64}}, FunctionWrappers.FunctionWrapper{Nothing, Tuple{V
ector{ForwardDiff.Dual{ForwardDiff.Tag{DiffEqBase.OrdinaryDiffEqTag, Float6
4}, Float64, 1}}, Vector{ForwardDiff.Dual{ForwardDiff.Tag{DiffEqBase.Ordina
ryDiffEqTag, Float64}, Float64, 1}}, SciMLBase.NullParameters, Float64}}, F
unctionWrappers.FunctionWrapper{Nothing, Tuple{Vector{ForwardDiff.Dual{Forw
ardDiff.Tag{DiffEqBase.OrdinaryDiffEqTag, Float64}, Float64, 1}}, Vector{Fl
oat64}, SciMLBase.NullParameters, ForwardDiff.Dual{ForwardDiff.Tag{DiffEqBa
se.OrdinaryDiffEqTag, Float64}, Float64, 1}}}, FunctionWrappers.FunctionWra
pper{Nothing, Tuple{Vector{ForwardDiff.Dual{ForwardDiff.Tag{DiffEqBase.Ordi
naryDiffEqTag, Float64}, Float64, 1}}, Vector{ForwardDiff.Dual{ForwardDiff.
Tag{DiffEqBase.OrdinaryDiffEqTag, Float64}, Float64, 1}}, SciMLBase.NullPar
ameters, ForwardDiff.Dual{ForwardDiff.Tag{DiffEqBase.OrdinaryDiffEqTag, Flo
at64}, Float64, 1}}}}, FunctionWrappersWrappers.AllowNonIsBits, FunctionWra
ppersWrappers.SingleCacheStorage}, Matrix{Float64}, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing,
 Nothing, typeof(SciMLBase.DEFAULT_OBSERVED), Nothing, Nothing, Nothing, No
thing}, Base.Pairs{Symbol, SciMLBase.CallbackSet{Vector{Any}, Vector{Any}},
 Nothing, @NamedTuple{callback::SciMLBase.CallbackSet{Vector{Any}, Vector{A
ny}}}}, SciMLBase.StandardODEProblem}, OrdinaryDiffEqRosenbrock.Rodas5{ADTy
pes.AutoForwardDiff{1, ForwardDiff.Tag{DiffEqBase.OrdinaryDiffEqTag, Float6
4}}, Nothing, typeof(OrdinaryDiffEqCore.trivial_limiter!), typeof(OrdinaryD
iffEqCore.trivial_limiter!), Nothing}, OrdinaryDiffEqCore.InterpolationData
{SciMLBase.ODEFunction{true, SciMLBase.AutoSpecialize, FunctionWrappersWrap
pers.FunctionWrappersWrapper{Tuple{FunctionWrappers.FunctionWrapper{Nothing
, Tuple{Vector{Float64}, Vector{Float64}, SciMLBase.NullParameters, Float64
}}, FunctionWrappers.FunctionWrapper{Nothing, Tuple{Vector{ForwardDiff.Dual
{ForwardDiff.Tag{DiffEqBase.OrdinaryDiffEqTag, Float64}, Float64, 1}}, Vect
or{ForwardDiff.Dual{ForwardDiff.Tag{DiffEqBase.OrdinaryDiffEqTag, Float64},
 Float64, 1}}, SciMLBase.NullParameters, Float64}}, FunctionWrappers.Functi
onWrapper{Nothing, Tuple{Vector{ForwardDiff.Dual{ForwardDiff.Tag{DiffEqBase
.OrdinaryDiffEqTag, Float64}, Float64, 1}}, Vector{Float64}, SciMLBase.Null
Parameters, ForwardDiff.Dual{ForwardDiff.Tag{DiffEqBase.OrdinaryDiffEqTag, 
Float64}, Float64, 1}}}, FunctionWrappers.FunctionWrapper{Nothing, Tuple{Ve
ctor{ForwardDiff.Dual{ForwardDiff.Tag{DiffEqBase.OrdinaryDiffEqTag, Float64
}, Float64, 1}}, Vector{ForwardDiff.Dual{ForwardDiff.Tag{DiffEqBase.Ordinar
yDiffEqTag, Float64}, Float64, 1}}, SciMLBase.NullParameters, ForwardDiff.D
ual{ForwardDiff.Tag{DiffEqBase.OrdinaryDiffEqTag, Float64}, Float64, 1}}}},
 FunctionWrappersWrappers.AllowNonIsBits, FunctionWrappersWrappers.SingleCa
cheStorage}, Matrix{Float64}, Nothing, Nothing, Nothing, Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciML
Base.DEFAULT_OBSERVED), Nothing, Nothing, Nothing, Nothing}, Vector{Vector{
Float64}}, Vector{Float64}, Vector{Vector{Vector{Float64}}}, Nothing, Ordin
aryDiffEqRosenbrock.RosenbrockCache{Vector{Float64}, Vector{Float64}, Float
64, Vector{Float64}, Matrix{Float64}, Matrix{Float64}, OrdinaryDiffEqRosenb
rockTableaus.RodasTableau{Float64, Float64, Vector{Float64}}, SciMLBase.Tim
eGradientWrapper{true, SciMLBase.ODEFunction{true, SciMLBase.AutoSpecialize
, FunctionWrappersWrappers.FunctionWrappersWrapper{Tuple{FunctionWrappers.F
unctionWrapper{Nothing, Tuple{Vector{Float64}, Vector{Float64}, SciMLBase.N
ullParameters, Float64}}, FunctionWrappers.FunctionWrapper{Nothing, Tuple{V
ector{ForwardDiff.Dual{ForwardDiff.Tag{DiffEqBase.OrdinaryDiffEqTag, Float6
4}, Float64, 1}}, Vector{ForwardDiff.Dual{ForwardDiff.Tag{DiffEqBase.Ordina
ryDiffEqTag, Float64}, Float64, 1}}, SciMLBase.NullParameters, Float64}}, F
unctionWrappers.FunctionWrapper{Nothing, Tuple{Vector{ForwardDiff.Dual{Forw
ardDiff.Tag{DiffEqBase.OrdinaryDiffEqTag, Float64}, Float64, 1}}, Vector{Fl
oat64}, SciMLBase.NullParameters, ForwardDiff.Dual{ForwardDiff.Tag{DiffEqBa
se.OrdinaryDiffEqTag, Float64}, Float64, 1}}}, FunctionWrappers.FunctionWra
pper{Nothing, Tuple{Vector{ForwardDiff.Dual{ForwardDiff.Tag{DiffEqBase.Ordi
naryDiffEqTag, Float64}, Float64, 1}}, Vector{ForwardDiff.Dual{ForwardDiff.
Tag{DiffEqBase.OrdinaryDiffEqTag, Float64}, Float64, 1}}, SciMLBase.NullPar
ameters, ForwardDiff.Dual{ForwardDiff.Tag{DiffEqBase.OrdinaryDiffEqTag, Flo
at64}, Float64, 1}}}}, FunctionWrappersWrappers.AllowNonIsBits, FunctionWra
ppersWrappers.SingleCacheStorage}, Matrix{Float64}, Nothing, Nothing, Nothi
ng, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing,
 Nothing, typeof(SciMLBase.DEFAULT_OBSERVED), Nothing, Nothing, Nothing, No
thing}, Vector{Float64}, SciMLBase.NullParameters}, SciMLBase.UJacobianWrap
per{true, SciMLBase.ODEFunction{true, SciMLBase.AutoSpecialize, FunctionWra
ppersWrappers.FunctionWrappersWrapper{Tuple{FunctionWrappers.FunctionWrappe
r{Nothing, Tuple{Vector{Float64}, Vector{Float64}, SciMLBase.NullParameters
, Float64}}, FunctionWrappers.FunctionWrapper{Nothing, Tuple{Vector{Forward
Diff.Dual{ForwardDiff.Tag{DiffEqBase.OrdinaryDiffEqTag, Float64}, Float64, 
1}}, Vector{ForwardDiff.Dual{ForwardDiff.Tag{DiffEqBase.OrdinaryDiffEqTag, 
Float64}, Float64, 1}}, SciMLBase.NullParameters, Float64}}, FunctionWrappe
rs.FunctionWrapper{Nothing, Tuple{Vector{ForwardDiff.Dual{ForwardDiff.Tag{D
iffEqBase.OrdinaryDiffEqTag, Float64}, Float64, 1}}, Vector{Float64}, SciML
Base.NullParameters, ForwardDiff.Dual{ForwardDiff.Tag{DiffEqBase.OrdinaryDi
ffEqTag, Float64}, Float64, 1}}}, FunctionWrappers.FunctionWrapper{Nothing,
 Tuple{Vector{ForwardDiff.Dual{ForwardDiff.Tag{DiffEqBase.OrdinaryDiffEqTag
, Float64}, Float64, 1}}, Vector{ForwardDiff.Dual{ForwardDiff.Tag{DiffEqBas
e.OrdinaryDiffEqTag, Float64}, Float64, 1}}, SciMLBase.NullParameters, Forw
ardDiff.Dual{ForwardDiff.Tag{DiffEqBase.OrdinaryDiffEqTag, Float64}, Float6
4, 1}}}}, FunctionWrappersWrappers.AllowNonIsBits, FunctionWrappersWrappers
.SingleCacheStorage}, Matrix{Float64}, Nothing, Nothing, Nothing, Nothing, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typ
eof(SciMLBase.DEFAULT_OBSERVED), Nothing, Nothing, Nothing, Nothing}, Float
64, SciMLBase.NullParameters}, LinearSolve.LinearCache{Matrix{Float64}, Vec
tor{Float64}, Vector{Float64}, Tuple{Nothing, Vector{Float64}, SciMLBase.Nu
llParameters, Float64}, LinearSolve.DefaultLinearSolver, LinearSolve.Defaul
tLinearSolverInit{LinearAlgebra.LU{Float64, Matrix{Float64}, Vector{Int64}}
, LinearAlgebra.QRCompactWY{Float64, Matrix{Float64}, Matrix{Float64}}, Not
hing, Nothing, Nothing, Nothing, Nothing, Nothing, LinearSolve._GenericLUFa
ctorizationCache{LinearAlgebra.LU{Float64, Matrix{Float64}, Vector{Int64}},
 Vector{Int64}, Vector{Float64}}, Tuple{LinearAlgebra.LU{Float64, Matrix{Fl
oat64}, Vector{Int64}}, Vector{Int64}}, Nothing, Nothing, Nothing, LinearAl
gebra.SVD{Float64, Float64, Matrix{Float64}, Vector{Float64}}, LinearAlgebr
a.Cholesky{Float64, Matrix{Float64}}, LinearAlgebra.Cholesky{Float64, Matri
x{Float64}}, LinearSolve.AppleAccelerateLUCache{Matrix{Float64}, Vector{Int
32}, Base.RefValue{Int32}}, Tuple{LinearAlgebra.LU{Float64, Matrix{Float64}
, Vector{Int64}}, Base.RefValue{Int64}}, LinearAlgebra.QRPivoted{Float64, M
atrix{Float64}, Vector{Float64}, Vector{Int64}}, Nothing, Nothing, Nothing,
 Nothing, Nothing, Nothing, Nothing, Matrix{Float64}, Vector{Float64}, Noth
ing}, SciMLOperators.IdentityOperator, SciMLOperators.IdentityOperator, Flo
at64, LinearSolve.LinearVerbosity{true}, Bool, LinearSolve.LinearSolveAdjoi
nt{Missing, Missing, Missing}, Nothing}, Tuple{DifferentiationInterfaceForw
ardDiffExt.ForwardDiffTwoArgJacobianPrep{Nothing, ForwardDiff.JacobianConfi
g{ForwardDiff.Tag{DiffEqBase.OrdinaryDiffEqTag, Float64}, Float64, 1, Tuple
{Vector{ForwardDiff.Dual{ForwardDiff.Tag{DiffEqBase.OrdinaryDiffEqTag, Floa
t64}, Float64, 1}}, Vector{ForwardDiff.Dual{ForwardDiff.Tag{DiffEqBase.Ordi
naryDiffEqTag, Float64}, Float64, 1}}}}, Tuple{}}, DifferentiationInterface
ForwardDiffExt.ForwardDiffTwoArgJacobianPrep{Nothing, ForwardDiff.JacobianC
onfig{ForwardDiff.Tag{DiffEqBase.OrdinaryDiffEqTag, Float64}, Float64, 1, T
uple{Vector{ForwardDiff.Dual{ForwardDiff.Tag{DiffEqBase.OrdinaryDiffEqTag, 
Float64}, Float64, 1}}, Vector{ForwardDiff.Dual{ForwardDiff.Tag{DiffEqBase.
OrdinaryDiffEqTag, Float64}, Float64, 1}}}}, Tuple{}}}, Tuple{Differentiati
onInterfaceForwardDiffExt.ForwardDiffTwoArgDerivativePrep{Tuple{SciMLBase.T
imeGradientWrapper{true, SciMLBase.ODEFunction{true, SciMLBase.AutoSpeciali
ze, FunctionWrappersWrappers.FunctionWrappersWrapper{Tuple{FunctionWrappers
.FunctionWrapper{Nothing, Tuple{Vector{Float64}, Vector{Float64}, SciMLBase
.NullParameters, Float64}}, FunctionWrappers.FunctionWrapper{Nothing, Tuple
{Vector{ForwardDiff.Dual{ForwardDiff.Tag{DiffEqBase.OrdinaryDiffEqTag, Floa
t64}, Float64, 1}}, Vector{ForwardDiff.Dual{ForwardDiff.Tag{DiffEqBase.Ordi
naryDiffEqTag, Float64}, Float64, 1}}, SciMLBase.NullParameters, Float64}},
 FunctionWrappers.FunctionWrapper{Nothing, Tuple{Vector{ForwardDiff.Dual{Fo
rwardDiff.Tag{DiffEqBase.OrdinaryDiffEqTag, Float64}, Float64, 1}}, Vector{
Float64}, SciMLBase.NullParameters, ForwardDiff.Dual{ForwardDiff.Tag{DiffEq
Base.OrdinaryDiffEqTag, Float64}, Float64, 1}}}, FunctionWrappers.FunctionW
rapper{Nothing, Tuple{Vector{ForwardDiff.Dual{ForwardDiff.Tag{DiffEqBase.Or
dinaryDiffEqTag, Float64}, Float64, 1}}, Vector{ForwardDiff.Dual{ForwardDif
f.Tag{DiffEqBase.OrdinaryDiffEqTag, Float64}, Float64, 1}}, SciMLBase.NullP
arameters, ForwardDiff.Dual{ForwardDiff.Tag{DiffEqBase.OrdinaryDiffEqTag, F
loat64}, Float64, 1}}}}, FunctionWrappersWrappers.AllowNonIsBits, FunctionW
rappersWrappers.SingleCacheStorage}, Matrix{Float64}, Nothing, Nothing, Not
hing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothin
g, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED), Nothing, Nothing, Nothing, 
Nothing}, Vector{Float64}, SciMLBase.NullParameters}, Vector{Float64}, ADTy
pes.AutoForwardDiff{1, ForwardDiff.Tag{DiffEqBase.OrdinaryDiffEqTag, Float6
4}}, Float64, Tuple{}}, Float64, ForwardDiff.DerivativeConfig{ForwardDiff.T
ag{DiffEqBase.OrdinaryDiffEqTag, Float64}, Vector{ForwardDiff.Dual{ForwardD
iff.Tag{DiffEqBase.OrdinaryDiffEqTag, Float64}, Float64, 1}}}, Tuple{}}, Di
fferentiationInterfaceForwardDiffExt.ForwardDiffTwoArgDerivativePrep{Tuple{
SciMLBase.TimeGradientWrapper{true, SciMLBase.ODEFunction{true, SciMLBase.A
utoSpecialize, FunctionWrappersWrappers.FunctionWrappersWrapper{Tuple{Funct
ionWrappers.FunctionWrapper{Nothing, Tuple{Vector{Float64}, Vector{Float64}
, SciMLBase.NullParameters, Float64}}, FunctionWrappers.FunctionWrapper{Not
hing, Tuple{Vector{ForwardDiff.Dual{ForwardDiff.Tag{DiffEqBase.OrdinaryDiff
EqTag, Float64}, Float64, 1}}, Vector{ForwardDiff.Dual{ForwardDiff.Tag{Diff
EqBase.OrdinaryDiffEqTag, Float64}, Float64, 1}}, SciMLBase.NullParameters,
 Float64}}, FunctionWrappers.FunctionWrapper{Nothing, Tuple{Vector{ForwardD
iff.Dual{ForwardDiff.Tag{DiffEqBase.OrdinaryDiffEqTag, Float64}, Float64, 1
}}, Vector{Float64}, SciMLBase.NullParameters, ForwardDiff.Dual{ForwardDiff
.Tag{DiffEqBase.OrdinaryDiffEqTag, Float64}, Float64, 1}}}, FunctionWrapper
s.FunctionWrapper{Nothing, Tuple{Vector{ForwardDiff.Dual{ForwardDiff.Tag{Di
ffEqBase.OrdinaryDiffEqTag, Float64}, Float64, 1}}, Vector{ForwardDiff.Dual
{ForwardDiff.Tag{DiffEqBase.OrdinaryDiffEqTag, Float64}, Float64, 1}}, SciM
LBase.NullParameters, ForwardDiff.Dual{ForwardDiff.Tag{DiffEqBase.OrdinaryD
iffEqTag, Float64}, Float64, 1}}}}, FunctionWrappersWrappers.AllowNonIsBits
, FunctionWrappersWrappers.SingleCacheStorage}, Matrix{Float64}, Nothing, N
othing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED), Nothing, Nothing
, Nothing, Nothing}, Vector{Float64}, SciMLBase.NullParameters}, Vector{Flo
at64}, ADTypes.AutoForwardDiff{1, ForwardDiff.Tag{DiffEqBase.OrdinaryDiffEq
Tag, Float64}}, Float64, Tuple{}}, Float64, ForwardDiff.DerivativeConfig{Fo
rwardDiff.Tag{DiffEqBase.OrdinaryDiffEqTag, Float64}, Vector{ForwardDiff.Du
al{ForwardDiff.Tag{DiffEqBase.OrdinaryDiffEqTag, Float64}, Float64, 1}}}, T
uple{}}}, Float64, OrdinaryDiffEqRosenbrock.Rodas5{ADTypes.AutoForwardDiff{
1, ForwardDiff.Tag{DiffEqBase.OrdinaryDiffEqTag, Float64}}, Nothing, typeof
(OrdinaryDiffEqCore.trivial_limiter!), typeof(OrdinaryDiffEqCore.trivial_li
miter!), Nothing}, typeof(OrdinaryDiffEqCore.trivial_limiter!), typeof(Ordi
naryDiffEqCore.trivial_limiter!), OrdinaryDiffEqRosenbrock.JacReuseState{Fl
oat64, Matrix{Float64}, Vector{Float64}, Matrix{Float64}}}, OrdinaryDiffEqC
ore.DifferentialVarsUndefined}, SciMLBase.DEStats, Nothing, Nothing, Nothin
g, Nothing, Nothing, SciMLBase.ReturnCode.T}}:
 [0.0 5.1340033168300436e-5 … -0.005580491916239755 -0.005562145012257117; 
3.0 3.0000513342871336 … 3.0065060692452654 3.006522471903033; … ; 6.0 5.99
9990006369713 … 4.770923507454095 4.770927631616742; 0.0 -9.993519222579535
e-6 … 1.2370013557819357 1.2369958680915516]
```



```julia
plot(mm_refsol)
```

![](figures/TransistorAmplifier_2_1.png)



## Omissions

The ModelingToolkit formulation is omitted: after `@mtkcompile` the system has
singular SCCs and is unstable under Rosenbrock methods. DAE residual solvers
(`IDA`, `DASKR`, `DASSL`) are omitted for the same singular mass-matrix structure
on this problem. `rodas()` is too slow at low tolerances.

RADAU prints `EXIT OF RADAU … MATRIX IS REPEATEDLY SINGULAR` during this
sweep and the first timeseries sweep. The message comes from the loosest
pair, abstol 1e-5 with reltol 1e-1. The chunk below shows where each Radau
implementation ends at that pair.

```julia
for (name, alg) in (("radau", radau()), ("radau5", radau5()),
                    ("RadauIIA5", RadauIIA5()))
    sol = solve(mmprob, alg; abstol = 1e-5, reltol = 1e-1)
    println(rpad(name, 10), " retcode = ", rpad(string(sol.retcode), 9),
            " t_final = ", round(sol.t[end], sigdigits = 4),
            ", steps = ", length(sol.t) - 1)
end
```

```
EXIT OF RADAU AT X=        0.1260E-01
  MATRIX IS REPEATEDLY SINGULAR, IER=                    8
radau      retcode = Unstable  t_final = 0.0126, steps = 14
 EXIT OF RADAU5 AT X=        0.1260E-01
  MATRIX IS REPEATEDLY SINGULAR, IER=                    8
radau5     retcode = Unstable  t_final = 0.0126, steps = 14
RadauIIA5  retcode = Success   t_final = 0.2, steps = 292
```





At reltol 1e-1 the Fortran codes RADAU and RADAU5 take 14 steps, against
304 for RadauIIA5. They then stop at t ≈ 0.0126 of 0.2 because their Newton
iteration matrix is singular. That point is therefore missing from the
`radau` curve in this diagram and in the first timeseries diagram. RadauIIA5
completes the interval, and RADAU completes every tighter pair.


The benchmark suite is generated automatically via `DiffEqDevTools.autobenchmark`
with the `DAE` profile on the singular mass-matrix formulation
(`include_dae_residual = false`). `:rosenbrock23` is excluded because it requires
a diagonal mass matrix, and `:rodas` is excluded because it is prohibitively
slow at tight tolerances.

```julia
abstols = 1.0 ./ 10.0 .^ (5:12)
reltols = 1.0 ./ 10.0 .^ (1:8)

profile = DAE(
    coverage = :comprehensive,
    outputs = (:endpoint, :dense),
    external = :available,
    include_mass_matrix = true,
    include_dae_residual = false,
    exclude = [:rosenbrock23, :rodas],
    abstols = abstols,
    reltols = reltols,
    numruns = 10,
    maxiters = Int(1e5),
    timeout = 60.0,
)
report = autobenchmark(
    mmprob, profile;
    reference = mm_refsol,
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "TransistorAmplifier",
    verbose = SciMLLogging.None(),
)
```

```
EXIT OF RADAU AT X=        0.1260E-01
  MATRIX IS REPEATEDLY SINGULAR, IER=                    8
 EXIT OF SEULEX AT X= 0.1406478D-01   H= 0.0000000D+00
 EXIT OF SEULEX AT X= 0.1153854D-01   H= 0.0000000D+00
 EXIT OF RADAU AT X=        0.1260E-01
  MATRIX IS REPEATEDLY SINGULAR, IER=                    8
BenchmarkReport("TransistorAmplifier", lanes=[:endpoint, :dense_output], fa
ilures=76, skipped=10, fingerprint=b0d391fa0c49...)
  :endpoint -> 13 series (default :final)
  :dense_output -> 12 series (default :L2)
```





## Endpoint Work-Precision

```julia
for view in plot_views(report; lanes = (:endpoint,))
    display(plot(view))
end
```

![](figures/TransistorAmplifier_5_1.png)
![](figures/TransistorAmplifier_5_2.png)
![](figures/TransistorAmplifier_5_3.png)
![](figures/TransistorAmplifier_5_4.png)
![](figures/TransistorAmplifier_5_5.png)
![](figures/TransistorAmplifier_5_6.png)
![](figures/TransistorAmplifier_5_7.png)
![](figures/TransistorAmplifier_5_8.png)



## Dense Interpolation Work-Precision

Continuous $L^2$ error tests each solver interpolant over the integration
interval.

```julia
for view in plot_views(report; lanes = (:dense_output,))
    display(plot(view))
end
```

![](figures/TransistorAmplifier_6_1.png)
![](figures/TransistorAmplifier_6_2.png)
![](figures/TransistorAmplifier_6_3.png)
![](figures/TransistorAmplifier_6_4.png)
![](figures/TransistorAmplifier_6_5.png)
![](figures/TransistorAmplifier_6_6.png)
![](figures/TransistorAmplifier_6_7.png)



## Summary

```julia
Base.Text(report_summary_markdown(report; error_floor = 1e-13))
```

# Benchmark Report: TransistorAmplifier

## Lane: `:endpoint` (`:final`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| radau | 7/8 | 5.7e-09 | 0.00163 | order_13, adaptive, firk, odeinterface, stiff, reference, external, mass_matrix |
| FBDF | 2/8 | 5.06e-05 | 0.00169 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, reference, mass_matrix |
| RadauIIA5 | 7/8 | 6.09e-09 | 0.00195 | order_5, adaptive, implicit, ordinarydiffeq, firk, stiff, recommended, mass_matrix |
| Rodas5P | 8/8 | 1.97e-11 | 0.000911 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, reference, mass_matrix |
| QNDF | 5/8 | 3.92e-07 | 0.00324 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, mass_matrix |
| Rodas4P | 8/8 | 1.3e-10 | 0.000833 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| seulex | 6/8 | 3.33e-09 | 0.00254 | order_12, adaptive, extrapolation, odeinterface, stiff, external, mass_matrix |
| NordsieckBDF | 0/8 | — | — | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, mass_matrix |
| RadauIIA3 | 1/8 | 1.32e+05 | 0.00149 | order_3, adaptive, implicit, ordinarydiffeq, firk, stiff, mass_matrix |
| RadauIIA9 | 5/8 | 4.27e-07 | 0.00286 | order_9, adaptive, implicit, ordinarydiffeq, firk, stiff, mass_matrix |
| Rodas4 | 8/8 | 2.42e-10 | 0.00102 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| Rodas5 | 8/8 | 1.13e-09 | 0.000838 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| SDIRK2 | 0/8 | — | — | order_2, adaptive, implicit, ordinarydiffeq, sdirk, stiff, mass_matrix |

## Lane: `:dense_output` (`:L2`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| radau | 7/8 | 0.00146 | 0.00178 | order_13, adaptive, firk, odeinterface, stiff, reference, external, mass_matrix |
| FBDF | 2/8 | 0.00128 | 0.00189 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, reference, mass_matrix |
| RadauIIA5 | 7/8 | 7.37e-07 | 0.00197 | order_5, adaptive, implicit, ordinarydiffeq, firk, stiff, recommended, mass_matrix |
| Rodas5P | 8/8 | 1.81e-08 | 0.000945 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, reference, mass_matrix |
| QNDF | 5/8 | 1.63e-05 | 0.0034 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, mass_matrix |
| Rodas4P | 8/8 | 1.85e-07 | 0.000855 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| NordsieckBDF | 0/8 | — | — | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, mass_matrix |
| RadauIIA3 | 1/8 | 2.46e+06 | 0.00148 | order_3, adaptive, implicit, ordinarydiffeq, firk, stiff, mass_matrix |
| RadauIIA9 | 5/8 | 1.21e-05 | 0.00288 | order_9, adaptive, implicit, ordinarydiffeq, firk, stiff, mass_matrix |
| Rodas4 | 8/8 | 1.42e-07 | 0.00103 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| Rodas5 | 8/8 | 6.72e-09 | 0.000869 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| SDIRK2 | 0/8 | — | — | order_2, adaptive, implicit, ordinarydiffeq, sdirk, stiff, mass_matrix |

## Failures and Timeouts

| Lane | Algorithm | abstol | reltol | Status | Detail |
|:--|:--|--:|--:|:--|:--|
| endpoint | radau | 1e-05 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | FBDF | 1e-05 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | FBDF | 1e-08 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | FBDF | 1e-09 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | FBDF | 1e-10 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | FBDF | 1e-11 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | FBDF | 1e-12 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | RadauIIA5 | 1e-11 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | QNDF | 1e-05 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | QNDF | 1e-11 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | QNDF | 1e-12 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | seulex | 1e-05 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | seulex | 1e-06 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | NordsieckBDF | 1e-05 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | NordsieckBDF | 1e-06 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | NordsieckBDF | 1e-07 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | NordsieckBDF | 1e-08 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | NordsieckBDF | 1e-09 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | NordsieckBDF | 1e-10 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | NordsieckBDF | 1e-11 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | NordsieckBDF | 1e-12 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | RadauIIA3 | 1e-05 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | RadauIIA3 | 1e-06 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | RadauIIA3 | 1e-08 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | RadauIIA3 | 1e-09 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | RadauIIA3 | 1e-10 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | RadauIIA3 | 1e-11 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | RadauIIA3 | 1e-12 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | RadauIIA9 | 1e-05 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | RadauIIA9 | 1e-10 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | RadauIIA9 | 1e-12 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 1e-05 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 1e-06 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 1e-07 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 1e-08 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 1e-09 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 1e-10 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 1e-11 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 1e-12 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| dense_output | radau | 1e-05 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | FBDF | 1e-05 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | FBDF | 1e-08 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | FBDF | 1e-09 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | FBDF | 1e-10 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | FBDF | 1e-11 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | FBDF | 1e-12 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | RadauIIA5 | 1e-11 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | QNDF | 1e-05 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | QNDF | 1e-11 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | QNDF | 1e-12 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | NordsieckBDF | 1e-05 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | NordsieckBDF | 1e-06 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | NordsieckBDF | 1e-07 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | NordsieckBDF | 1e-08 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | NordsieckBDF | 1e-09 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | NordsieckBDF | 1e-10 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | NordsieckBDF | 1e-11 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | NordsieckBDF | 1e-12 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | RadauIIA3 | 1e-05 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | RadauIIA3 | 1e-06 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | RadauIIA3 | 1e-08 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | RadauIIA3 | 1e-09 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | RadauIIA3 | 1e-10 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | RadauIIA3 | 1e-11 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | RadauIIA3 | 1e-12 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | RadauIIA9 | 1e-05 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | RadauIIA9 | 1e-10 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | RadauIIA9 | 1e-12 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 1e-05 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 1e-06 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 1e-07 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 1e-08 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 1e-09 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 1e-10 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 1e-11 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 1e-12 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| Rosenbrock23 | ordinarydiffeq | excluded by profile/caller |
| TRBDF2 | ordinarydiffeq | TRBDF2 only supports diagonal mass matrices |
| rodas | odeinterface | excluded by profile/caller |
| KenCarp4 | ordinarydiffeq | KenCarp4 only supports diagonal mass matrices |
| seulex | odeinterface | dense_output lane skipped: specification marks supports_dense = false |
| KenCarp3 | ordinarydiffeq | KenCarp3 only supports diagonal mass matrices |
| KenCarp47 | ordinarydiffeq | KenCarp47 only supports diagonal mass matrices |
| Kvaerno4 | ordinarydiffeq | Kvaerno4 only supports diagonal mass matrices |
| Kvaerno5 | ordinarydiffeq | Kvaerno5 only supports diagonal mass matrices |
| Rosenbrock32 | ordinarydiffeq | Rosenbrock32 only supports diagonal mass matrices |





## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/DAE","TransistorAmplifier.jmd")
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
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/DAE/Project.toml`
  [165a45c3] DASKR v3.2.3
  [e993076c] DASSL v3.2.1
⌃ [f3b72e0c] DiffEqDevTools v3.13.0
⌃ [961ee093] ModelingToolkit v11.49.0
  [09606e27] ODEInterfaceDiffEq v5.5.1
⌃ [1dea7af3] OrdinaryDiffEq v7.8.3
⌃ [6ad6398a] OrdinaryDiffEqBDF v2.6.2
  [5960d6e9] OrdinaryDiffEqFIRK v2.10.1
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.9.3
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.11.1
  [0a65194f] PETScDiffEq v0.16.4
  [91a5bcdd] Plots v1.41.11
⌃ [731186ca] RecursiveArrayTools v4.7.0
  [31c91b34] SciMLBenchmarks v0.2.3
  [a6db7da4] SciMLLogging v2.1.1
  [90137ffa] StaticArrays v1.9.26
  [10745b16] Statistics v1.11.5
⌃ [c3572dad] Sundials v6.12.0
⌃ [2efcf032] SymbolicIndexingInterface v0.3.58
⌃ [0c5d862f] Symbolics v7.53.6
Info Packages marked with ⌃ have new versions available and may be upgradable.
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/DAE/Manifest.toml`
  [47edcb42] ADTypes v1.25.1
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
  [e2ed5e7c] Bijections v0.2.2
  [b2a6c25c] BinaryHeaps v1.1.0
  [caf10ac8] BipartiteGraphs v0.1.16
  [62783981] BitTwiddlingConvenienceFunctions v0.1.6
  [8e7c35d0] BlockArrays v1.11.0
⌃ [70df07ce] BracketingNonlinearSolve v1.15.1
  [fa961155] CEnum v1.0.0
  [2a0fbf3d] CPUSummary v0.2.7
  [fb6a15b2] CloseOpenIntervals v0.1.13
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
⌃ [2569d6c7] ConcreteStructs v0.2.9
  [187b0558] ConstructionBase v1.6.1
  [d38c429a] Contour v0.6.3
  [adafc99b] CpuId v0.3.3
  [a8cc5b0e] Crayons v4.2.0
  [165a45c3] DASKR v3.2.3
  [e993076c] DASSL v3.2.1
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [8bb1440f] DelimitedFiles v1.9.1
  [2b5f629d] DiffEqBase v7.23.3
  [459566f4] DiffEqCallbacks v4.20.1
⌃ [f3b72e0c] DiffEqDevTools v3.13.0
  [77a26b50] DiffEqNoiseProcess v5.36.7
  [163ba53b] DiffResults v1.1.0
  [b552c78f] DiffRules v1.18.1
  [a0c0ee7d] DifferentiationInterface v0.7.22
  [31c24e10] Distributions v0.25.136
⌅ [ffbed154] DocStringExtensions v0.9.5
  [5b8099bc] DomainSets v0.8.3
  [7c1d4256] DynamicPolynomials v0.7.1
  [4e289a0a] EnumX v1.0.7
⌃ [f151be2c] EnzymeCore v0.8.30
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [55351af7] ExproniconLite v0.10.16
  [c87230d0] FFMPEG v0.4.6
  [7034ab61] FastBroadcast v2.0.0
  [9aa1b823] FastClosures v0.3.2
  [442a2c76] FastGaussQuadrature v1.3.0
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
  [46192b85] GPUArraysCore v0.2.2
  [28b8d3ca] GR v0.73.30
  [a0844989] Gamma v1.2.2
  [86223c79] Graphs v1.15.0
  [076d061b] HashArrayMappedTries v0.2.0
⌅ [eafb193a] Highlights v0.5.3
  [34004b35] HypergeometricFunctions v0.3.31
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
  [ccbc3e58] JumpProcesses v10.3.0
⌃ [ba0b0d4f] Krylov v0.10.13
⌃ [2faa5264] LHLFactorization v2.5.1
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.18
  [10f19ff3] LayoutPointers v0.1.17
  [21706172] LazyJLLWrappers v1.2.7
⌃ [87fe0de2] LineSearch v0.1.22
⌃ [7ed4a6bd] LinearSolve v5.23.0
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [da04e1cc] MPI v0.20.29
  [3da0fdf6] MPIPreferences v0.1.12
  [1914dd2f] MacroTools v0.5.17
  [d125e4d3] ManualMemory v0.1.8
  [299715c1] MarchingCubes v0.1.11
  [a3da1e36] MatchMaker v1.3.3
  [bb5d69b7] MaybeInplace v0.1.9
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
⌃ [961ee093] ModelingToolkit v11.49.0
⌃ [7771a370] ModelingToolkitBase v1.85.2
  [6bb917b9] ModelingToolkitTearing v1.20.10
  [2e0e35c7] Moshi v0.3.13
  [46d2c3a1] MuladdMacro v0.2.8
  [102ac46a] MultivariatePolynomials v0.6.7
  [ffc61752] Mustache v1.1.0
  [d8a4904e] MutableArithmetics v1.9.5
  [77ba4419] NaNMath v1.2.0
⌃ [8913a72c] NonlinearSolve v4.34.0
⌃ [be0214bd] NonlinearSolveBase v2.58.2
⌃ [5959db7a] NonlinearSolveFirstOrder v2.11.2
  [9a2c21bd] NonlinearSolveQuasiNewton v1.17.2
  [26075421] NonlinearSolveSpectralMethods v1.9.1
  [54ca160b] ODEInterface v0.5.2
  [09606e27] ODEInterfaceDiffEq v5.5.1
  [6fe1bfb0] OffsetArrays v1.18.0
  [bac558e1] OrderedCollections v2.0.3
⌃ [1dea7af3] OrdinaryDiffEq v7.8.3
⌃ [6ad6398a] OrdinaryDiffEqBDF v2.6.2
⌃ [bbf590c4] OrdinaryDiffEqCore v4.23.1
⌃ [50262376] OrdinaryDiffEqDefault v2.6.3
⌃ [4302a76b] OrdinaryDiffEqDifferentiation v3.16.2
  [5960d6e9] OrdinaryDiffEqFIRK v2.10.1
⌃ [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.13.0
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.9.3
  [b4bd8bb3] OrdinaryDiffEqRosenbrockTableaus v2.4.2
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.11.1
  [b1df2697] OrdinaryDiffEqTsit5 v2.2.1
⌃ [79d7bb75] OrdinaryDiffEqVerner v2.5.3
  [90014a1f] PDMats v0.11.41
⌅ [ace2c81b] PETSc v0.4.14
  [0a65194f] PETScDiffEq v0.16.4
⌅ [69de0a69] Parsers v2.8.11
  [eebad327] PkgVersion v0.3.4
  [ccf2f8ad] PlotThemes v3.3.0
  [995b91a9] PlotUtils v1.5.1
  [91a5bcdd] Plots v1.41.11
  [e409e4f3] PoissonRandom v0.4.16
  [f517fe37] Polyester v0.7.19
  [1d0040c9] PolyesterWeave v0.2.2
  [2dfb63ee] PooledArrays v1.4.3
  [d236fae5] PreallocationTools v1.7.3
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [27ebfcd6] Primes v0.5.7
  [43287f4e] PtrArrays v1.4.0
  [0c0d3e7f] PureKLU v1.8.0
  [1fd47b50] QuadGK v2.11.3
  [a3311ec8] ReactantCore v0.1.28
  [988b38a3] ReadOnlyArrays v0.2.0
  [795d4caa] ReadOnlyDicts v1.0.1
  [3cdcf5f2] RecipesBase v1.4.0
  [01d81517] RecipesPipeline v0.6.12
⌃ [731186ca] RecursiveArrayTools v4.7.0
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
  [ae5879a3] ResettableStacks v1.4.1
  [9fe22ead] RespecializeParams v1.3.1
  [79098fc4] Rmath v0.9.0
⌃ [47965b36] RootedTrees v2.27.1
  [f2b01f46] Roots v3.0.18
  [7e49a35a] RuntimeGeneratedFunctions v0.5.28
⌃ [9dfe8606] SCCNonlinearSolve v1.17.0
  [94e857df] SIMDTypes v0.1.0
⌃ [0bca4576] SciMLBase v3.63.1
  [31c91b34] SciMLBenchmarks v0.2.3
  [19f34311] SciMLJacobianOperators v0.1.21
  [a6db7da4] SciMLLogging v2.1.1
⌃ [c0aeaf25] SciMLOperators v1.30.7
  [431bcebd] SciMLPublic v1.3.1
  [53ae85a6] SciMLStructures v1.10.7
  [7e506255] ScopedValues v1.6.2
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [992d4aef] Showoff v1.1.1
⌃ [727e6d20] SimpleNonlinearSolve v2.15.1
  [699a6c99] SimpleTraits v0.9.6
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
  [a57abbd0] SparseColumnPivotedQR v2.2.1
  [0a514795] SparseMatrixColorings v0.4.30
  [276daf66] SpecialFunctions v2.9.2
⌅ [d9f839d0] SpecializedDeepcopy v0.2.3
  [0c0c59c1] StarAlgebras v0.4.7
  [64909d44] StateSelection v1.11.1
  [aedffcd0] Static v1.4.7
  [0d7ed370] StaticArrayInterface v1.10.0
  [90137ffa] StaticArrays v1.9.26
  [1e83bf80] StaticArraysCore v1.4.5
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
  [2913bbd2] StatsBase v0.34.14
  [4c63d2b9] StatsFuns v2.3.1
  [7792a7ef] StrideArraysCore v0.5.9
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
  [09ab397b] StructArrays v0.7.5
⌃ [c3572dad] Sundials v6.12.0
⌃ [2efcf032] SymbolicIndexingInterface v0.3.58
⌃ [19f23fe9] SymbolicLimits v1.3.3
⌃ [d1185830] SymbolicUtils v4.58.1
⌃ [0c5d862f] Symbolics v7.53.6
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [62fd8b95] TensorCore v0.1.1
  [8ea1fca8] TermInterface v2.0.1
  [8290d209] ThreadingUtilities v0.5.8
  [a759f4b9] TimerOutputs v1.2.3
  [781d530d] TruncatedStacktraces v1.4.0
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
  [b8865327] UnicodePlots v3.9.0
  [41fe7b60] Unzip v0.2.0
  [d30d5f5c] WeakCacheSets v0.1.1
  [44d3d7a6] Weave v0.10.12
  [ddb6d928] YAML v0.4.18
  [6e34b625] Bzip2_jll v1.0.11
  [83423d85] Cairo_jll v1.18.8+1
  [655fdf9c] DASKR_jll v1.0.1+0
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
⌅ [5bee2580] HYPRE64_jll v3.1.0+3
⌅ [0a602bbd] HYPRE_jll v3.1.2+0
  [2e76f6c2] HarfBuzz_jll v100.15002.0+0
  [e33a78d0] Hwloc_jll v2.16.0+0
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
  [83cbd138] Jansson_jll v2.14.1+0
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
  [d00139f3] METIS_jll v5.1.4+1
  [856f044c] MKL_jll v2025.2.0+0
  [b5ada748] MPIABI_jll v1.0.2+0
  [7cb0a576] MPICH_jll v5.0.4+0
  [f1f71cc9] MPItrampoline_jll v5.5.7+0
  [ca64183c] MUMPS_jll v5.9.6+0
  [9237b28f] MicrosoftMPI_jll v10.1.5+0
  [c771fb93] ODEInterface_jll v0.0.2+2
  [e7412a2a] Ogg_jll v1.3.6+0
  [656ef2d0] OpenBLAS32_jll v0.3.34+2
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
  [b47fdcd6] TetGen_jll v1.6.3+0
  [5639c1d2] Triangle_jll v1.6.3+2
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

