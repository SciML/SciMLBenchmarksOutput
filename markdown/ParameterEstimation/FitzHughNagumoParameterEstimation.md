---
author: "Vaibhav Dixit, Chris Rackauckas"
title: "FitzHugh-Nagumo Parameter Estimation Benchmarks"
---


# Parameter estimation of FitzHugh-Nagumo model using optimisation methods

```julia
using ParameterizedFunctions, OrdinaryDiffEq, DiffEqParamEstim, Optimization
using OptimizationBBO, OptimizationNLopt, ForwardDiff, Plots, BenchmarkTools
using ModelingToolkit
using ModelingToolkitBase
using SciCompDSL
using ModelingToolkit: @mtkbuild, D_nounits as D, t_nounits as t
gr(fmt = :png)
```

```
Plots.GRBackend()
```



```julia
loc_bounds = Tuple{Float64, Float64}[(0, 1), (0, 1), (
    0, 1), (0, 1)]
glo_bounds = Tuple{Float64, Float64}[(0, 5), (0, 5), (
    0, 5), (0, 5)]
loc_init = [0.5, 0.5, 0.5, 0.5]
glo_init = [2.5, 2.5, 2.5, 2.5]
```

```
4-element Vector{Float64}:
 2.5
 2.5
 2.5
 2.5
```



```julia
@mtkmodel FitzHughNagumo begin
    @parameters begin
        a = 0.7      # Parameter for excitability
        b = 0.8      # Recovery rate parameter
        τinv = 0.08  # Inverse of the time constant
        l = 0.5      # External stimulus
    end
    @variables begin
        v(t) = 1.0  # Membrane potential with initial condition
        w(t) = 1.0  # Recovery variable with initial condition
    end
    @equations begin
        D(v) ~ v - v^3 / 3 - w + l
        D(w) ~ τinv * (v + a - b * w)
    end
end

@mtkbuild fitz = FitzHughNagumo()
```

```
Model fitz:
Equations (2):
  2 standard: see equations(fitz)
Unknowns (2): see unknowns(fitz)
  w(t)
  v(t)
Parameters (4): see parameters(fitz)
  a
  b
  τinv
  l
```



```julia
p = [0.7, 0.8, 0.08, 0.5]              # Parameters used to construct the dataset
r0 = [1.0; 1.0]                     # initial value
tspan = (0.0, 30.0)                 # sample of 3000 observations over the (0,30) timespan
# unknowns(fitz) is ordered [w, v] rather than in declaration order, so the
# initial condition and parameters are keyed by name instead of positionally.
varmap = merge(Dict([fitz.v, fitz.w] .=> r0), Dict([fitz.a, fitz.b, fitz.τinv, fitz.l] .=> p))
prob = ODEProblem(fitz, varmap, tspan)
tspan2 = (0.0, 3.0)                 # sample of 300 observations with a timestep of 0.01
prob_short = ODEProblem(fitz, varmap, tspan2)
```

```
ODEProblem with uType Vector{Float64} and tType Float64. In-place: true
Initialization status: FULLY_DETERMINED
Non-trivial mass matrix: false
timespan: (0.0, 3.0)
u0: 2-element Vector{Float64}:
 1.0
 1.0
```



```julia
dt = 30.0/3000
tf = 30.0
tinterval = 0:dt:tf
time_points = collect(tinterval)
```

```
3001-element Vector{Float64}:
  0.0
  0.01
  0.02
  0.03
  0.04
  0.05
  0.06
  0.07
  0.08
  0.09
  ⋮
 29.92
 29.93
 29.94
 29.95
 29.96
 29.97
 29.98
 29.99
 30.0
```



```julia
h = 0.01
M = 300
tstart = 0.0
tstop = tstart + M * h
tinterval_short = 0:h:tstop
t_short = collect(tinterval_short)
```

```
301-element Vector{Float64}:
 0.0
 0.01
 0.02
 0.03
 0.04
 0.05
 0.06
 0.07
 0.08
 0.09
 ⋮
 2.92
 2.93
 2.94
 2.95
 2.96
 2.97
 2.98
 2.99
 3.0
```



```julia
#Generate Data
data_sol_short = solve(prob_short, Vern9(), saveat = t_short, reltol = 1e-9, abstol = 1e-9)
data_short = convert(Array, data_sol_short) # This operation produces column major dataset obs as columns, equations as rows
data_sol = solve(prob, Vern9(), saveat = time_points, reltol = 1e-9, abstol = 1e-9)
data = convert(Array, data_sol)
```

```
2×3001 Matrix{Float64}:
 1.0  1.00072  1.00144  1.00216  1.00289  …  -0.229157  -0.228976  -0.22879
3
 1.0  1.00166  1.00332  1.00497  1.00661     -0.65759   -0.655923  -0.65424
8
```





#### Plot of the solution

##### Short Solution

```julia
plot(data_sol_short)
```

![](figures/FitzHughNagumoParameterEstimation_8_1.png)



##### Longer Solution

```julia
plot(data_sol)
```

![](figures/FitzHughNagumoParameterEstimation_9_1.png)



## Local Solution from the short data set

```julia
obj_short = build_loss_objective(prob_short, Tsit5(), L2Loss(t_short, data_short), tstops = t_short)
optprob = OptimizationProblem(obj_short, glo_init, lb = first.(glo_bounds), ub = last.(glo_bounds))
short_solutions = Dict{String, Any}()
res1 = @btime solve(optprob, BBO_adaptive_de_rand_1_bin(), maxiters = 7e3)
short_solutions["BBO (Tsit5 default tol)"] = res1
```

```
1.417 s (21360331 allocations: 768.95 MiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 3.762472168905958
 1.3971921513454382
 0.022549688442491434
 0.5004370857371305
```



```julia
obj_short = build_loss_objective(
    prob_short, Tsit5(), L2Loss(t_short, data_short), tstops = t_short, reltol = 1e-9)
optprob = OptimizationProblem(obj_short, glo_init, lb = first.(glo_bounds), ub = last.(glo_bounds))
res1 = @btime solve(optprob, BBO_adaptive_de_rand_1_bin(), maxiters = 7e3)
short_solutions["BBO (Tsit5 reltol=1e-9)"] = res1
```

```
1.403 s (21319842 allocations: 767.92 MiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 0.2730584940108278
 0.6362511430749966
 0.10876775989479234
 0.5005479956144829
```



```julia
obj_short = build_loss_objective(prob_short, Vern9(), L2Loss(t_short, data_short),
    tstops = t_short, reltol = 1e-9, abstol = 1e-9)
optprob = OptimizationProblem(obj_short, glo_init, lb = first.(glo_bounds), ub = last.(glo_bounds))
res1 = @btime solve(optprob, BBO_adaptive_de_rand_1_bin(), maxiters = 7e3)
short_solutions["BBO (Vern9 1e-9)"] = res1
```

```
2.120 s (42680719 allocations: 1.08 GiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 0.5292460478252097
 0.7989852318108686
 0.09760164050678732
 0.4999313598974934
```





## Using NLopt

#### Global Optimisation

```julia
obj_short = build_loss_objective(prob_short, Vern9(), L2Loss(t_short, data_short),
    tstops = t_short, reltol = 1e-9, abstol = 1e-9)
```

```
SciMLBase.OptimizationFunction{true, SciMLBase.NoAD, DiffEqParamEstim.var"#
37#38"{Nothing, typeof(DiffEqParamEstim.STANDARD_PROB_GENERATOR), Base.Pair
s{Symbol, Any, Nothing, @NamedTuple{tstops::Vector{Float64}, reltol::Float6
4, abstol::Float64}}, SciMLBase.ODEProblem{Vector{Float64}, Tuple{Float64, 
Float64}, true, ModelingToolkitBase.MTKParameters{Vector{Float64}, Vector{F
loat64}, Tuple{}, Tuple{}, Tuple{}, Tuple{}}, SciMLBase.ODEFunction{true, S
ciMLBase.AutoDespecialize, ModelingToolkitBase.GeneratedFunctionWrapper{Tup
le{2, 3, true}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(:___mtk
unknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), Modeling
ToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xc2
249ee7, 0x844790e4, 0xb59318de, 0xd148a2f0, 0xe9929989), Nothing}, RuntimeG
eneratedFunctions.RuntimeGeneratedFunction{(:__argₛᵧₘ8385217700582483117, :
___mtkunknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), Mo
delingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag",
 (0x0d2857fa, 0xff9da2d5, 0x8eb9e410, 0xa4a731f4, 0x869398a8), Nothing}}, L
inearAlgebra.UniformScaling{Bool}, Nothing, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Modelin
gToolkitBase.ObservedFunctionCache{ModelingToolkitBase.System, Nothing}, No
thing, ModelingToolkitBase.System, Union{Nothing, SciMLBase.OverrideInitDat
a}, Union{Nothing, SciMLBase.ODENLStepData}}, Base.Pairs{Symbol, Union{}, N
othing, @NamedTuple{}}, SciMLBase.StandardODEProblem}, OrdinaryDiffEqVerner
.Vern9{typeof(OrdinaryDiffEqCore.trivial_limiter!), typeof(OrdinaryDiffEqCo
re.trivial_limiter!), FastBroadcast.Serial, Val{true}}, DiffEqParamEstim.L2
Loss{Vector{Float64}, Matrix{Float64}, Nothing, Nothing, Nothing, Nothing},
 Nothing, Tuple{}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, N
othing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLB
ase.DEFAULT_OBSERVED_NO_TIME), Nothing, Nothing, Nothing, Nothing, Nothing,
 Nothing, Nothing, Nothing, Nothing, Nothing, SciMLBase.FullSpecialize}(Dif
fEqParamEstim.var"#37#38"{Nothing, typeof(DiffEqParamEstim.STANDARD_PROB_GE
NERATOR), Base.Pairs{Symbol, Any, Nothing, @NamedTuple{tstops::Vector{Float
64}, reltol::Float64, abstol::Float64}}, SciMLBase.ODEProblem{Vector{Float6
4}, Tuple{Float64, Float64}, true, ModelingToolkitBase.MTKParameters{Vector
{Float64}, Vector{Float64}, Tuple{}, Tuple{}, Tuple{}, Tuple{}}, SciMLBase.
ODEFunction{true, SciMLBase.AutoDespecialize, ModelingToolkitBase.Generated
FunctionWrapper{Tuple{2, 3, true}, RuntimeGeneratedFunctions.RuntimeGenerat
edFunction{(:___mtkunknowns___, :___mtkparameters___, :__argₛᵧₘ110940910586
16676188), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#
_RGF_ModTag", (0xc2249ee7, 0x844790e4, 0xb59318de, 0xd148a2f0, 0xe9929989),
 Nothing}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(:__argₛᵧₘ838
5217700582483117, :___mtkunknowns___, :___mtkparameters___, :__argₛᵧₘ110940
91058616676188), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase
.var"#_RGF_ModTag", (0x0d2857fa, 0xff9da2d5, 0x8eb9e410, 0xa4a731f4, 0x8693
98a8), Nothing}}, LinearAlgebra.UniformScaling{Bool}, Nothing, Nothing, Not
hing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothin
g, Nothing, ModelingToolkitBase.ObservedFunctionCache{ModelingToolkitBase.S
ystem, Nothing}, Nothing, ModelingToolkitBase.System, Union{Nothing, SciMLB
ase.OverrideInitData}, Union{Nothing, SciMLBase.ODENLStepData}}, Base.Pairs
{Symbol, Union{}, Nothing, @NamedTuple{}}, SciMLBase.StandardODEProblem}, O
rdinaryDiffEqVerner.Vern9{typeof(OrdinaryDiffEqCore.trivial_limiter!), type
of(OrdinaryDiffEqCore.trivial_limiter!), FastBroadcast.Serial, Val{true}}, 
DiffEqParamEstim.L2Loss{Vector{Float64}, Matrix{Float64}, Nothing, Nothing,
 Nothing, Nothing}, Nothing, Tuple{}}(nothing, DiffEqParamEstim.STANDARD_PR
OB_GENERATOR, Base.Pairs{Symbol, Any, Nothing, @NamedTuple{tstops::Vector{F
loat64}, reltol::Float64, abstol::Float64}}(:tstops => [0.0, 0.01, 0.02, 0.
03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09  …  2.91, 2.92, 2.93, 2.94, 2.95, 2.
96, 2.97, 2.98, 2.99, 3.0], :reltol => 1.0e-9, :abstol => 1.0e-9), SciMLBas
e.ODEProblem{Vector{Float64}, Tuple{Float64, Float64}, true, ModelingToolki
tBase.MTKParameters{Vector{Float64}, Vector{Float64}, Tuple{}, Tuple{}, Tup
le{}, Tuple{}}, SciMLBase.ODEFunction{true, SciMLBase.AutoDespecialize, Mod
elingToolkitBase.GeneratedFunctionWrapper{Tuple{2, 3, true}, RuntimeGenerat
edFunctions.RuntimeGeneratedFunction{(:___mtkunknowns___, :___mtkparameters
___, :__argₛᵧₘ11094091058616676188), ModelingToolkitBase.var"#_RGF_ModTag",
 ModelingToolkitBase.var"#_RGF_ModTag", (0xc2249ee7, 0x844790e4, 0xb59318de
, 0xd148a2f0, 0xe9929989), Nothing}, RuntimeGeneratedFunctions.RuntimeGener
atedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunknowns___, :___mtkpara
meters___, :__argₛᵧₘ11094091058616676188), ModelingToolkitBase.var"#_RGF_Mo
dTag", ModelingToolkitBase.var"#_RGF_ModTag", (0x0d2857fa, 0xff9da2d5, 0x8e
b9e410, 0xa4a731f4, 0x869398a8), Nothing}}, LinearAlgebra.UniformScaling{Bo
ol}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, ModelingToolkitBase.ObservedFunctionC
ache{ModelingToolkitBase.System, Nothing}, Nothing, ModelingToolkitBase.Sys
tem, Union{Nothing, SciMLBase.OverrideInitData}, Union{Nothing, SciMLBase.O
DENLStepData}}, Base.Pairs{Symbol, Union{}, Nothing, @NamedTuple{}}, SciMLB
ase.StandardODEProblem}(SciMLBase.ODEFunction{true, SciMLBase.AutoDespecial
ize, ModelingToolkitBase.GeneratedFunctionWrapper{Tuple{2, 3, true}, Runtim
eGeneratedFunctions.RuntimeGeneratedFunction{(:___mtkunknowns___, :___mtkpa
rameters___, :__argₛᵧₘ11094091058616676188), ModelingToolkitBase.var"#_RGF_
ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xc2249ee7, 0x844790e4, 0x
b59318de, 0xd148a2f0, 0xe9929989), Nothing}, RuntimeGeneratedFunctions.Runt
imeGeneratedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunknowns___, :__
_mtkparameters___, :__argₛᵧₘ11094091058616676188), ModelingToolkitBase.var"
#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0x0d2857fa, 0xff9da2
d5, 0x8eb9e410, 0xa4a731f4, 0x869398a8), Nothing}}, LinearAlgebra.UniformSc
aling{Bool}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing,
 Nothing, Nothing, Nothing, Nothing, Nothing, ModelingToolkitBase.ObservedF
unctionCache{ModelingToolkitBase.System, Nothing}, Nothing, ModelingToolkit
Base.System, Union{Nothing, SciMLBase.OverrideInitData}, Union{Nothing, Sci
MLBase.ODENLStepData}}(ModelingToolkitBase.GeneratedFunctionWrapper{Tuple{2
, 3, true}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(:___mtkunkn
owns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), ModelingTool
kitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xc2249e
e7, 0x844790e4, 0xb59318de, 0xd148a2f0, 0xe9929989), Nothing}, RuntimeGener
atedFunctions.RuntimeGeneratedFunction{(:__argₛᵧₘ8385217700582483117, :___m
tkunknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), Modeli
ngToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0x
0d2857fa, 0xff9da2d5, 0x8eb9e410, 0xa4a731f4, 0x869398a8), Nothing}}(Runtim
eGeneratedFunctions.RuntimeGeneratedFunction{(:___mtkunknowns___, :___mtkpa
rameters___, :__argₛᵧₘ11094091058616676188), ModelingToolkitBase.var"#_RGF_
ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xc2249ee7, 0x844790e4, 0x
b59318de, 0xd148a2f0, 0xe9929989), Nothing}(nothing), RuntimeGeneratedFunct
ions.RuntimeGeneratedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunknown
s___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), ModelingToolkit
Base.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0x0d2857fa,
 0xff9da2d5, 0x8eb9e410, 0xa4a731f4, 0x869398a8), Nothing}(nothing)), Linea
rAlgebra.UniformScaling{Bool}(true), nothing, nothing, nothing, nothing, no
thing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, Model
ingToolkitBase.ObservedFunctionCache{ModelingToolkitBase.System, Nothing}(M
odel fitz:
Equations (2):
  2 standard: see equations(fitz)
Unknowns (2): see unknowns(fitz)
  w(t)
  v(t)
Parameters (4): see parameters(fitz)
  a
  b
  τinv
  l, Dict{Any, Any}(), false, false, ModelingToolkitBase, false, nothing), 
nothing, Model fitz:
Equations (2):
  2 standard: see equations(fitz)
Unknowns (2): see unknowns(fitz)
  w(t)
  v(t)
Parameters (4): see parameters(fitz)
  a
  b
  τinv
  l, SciMLBase.OverrideInitData{SciMLBase.NonlinearProblem{Nothing, true, M
odelingToolkitBase.MTKParameters{Vector{Float64}, StaticArraysCore.SVector{
0, Float64}, Tuple{}, Tuple{}, Tuple{}, Tuple{}}, SciMLBase.NonlinearFuncti
on{true, SciMLBase.AutoDespecialize, ModelingToolkitBase.GeneratedFunctionW
rapper{Tuple{2, 2, true}, RuntimeGeneratedFunctions.RuntimeGeneratedFunctio
n{(:u, :p), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"
#_RGF_ModTag", (0xca24697c, 0x674bfe89, 0x2a1d4769, 0xeba31d79, 0x1b52e52c)
, Nothing}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(:out, :u, :
p), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_Mo
dTag", (0xdba85283, 0x03e767e7, 0xe3c28699, 0x9e120758, 0xa397c469), Nothin
g}}, LinearAlgebra.UniformScaling{Bool}, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, ModelingToolkitBase
.ObservedFunctionCache{ModelingToolkitBase.System, Nothing}, Nothing, Model
ingToolkitBase.System, Nothing, Nothing}, Base.Pairs{Symbol, SciMLLogging.M
inimal, Nothing, @NamedTuple{verbose::SciMLLogging.Minimal}}, SciMLBase.Sta
ndardNonlinearProblem, Nothing, Nothing}, typeof(ModelingToolkitBase.update
_initializeprob!), ModelingToolkitBase.InitializationMap{true, typeof(ident
ity), ModelingToolkitBase.PromoteToTunableEltype{ModelingToolkitBase.CopyPa
ramsByTemplate{true, Vector{ModelingToolkitBase.ParameterIndex{SciMLStructu
res.Tunable, UnitRange{Int64}}}, 1, Nothing}, Float64}}, ModelingToolkitBas
e.InitializeprobParameterMap{ModelingToolkitBase.MTKParametersReconstructor
{ComposedFunction{ModelingToolkitBase.PConstructorApplicator{typeof(identit
y)}, ModelingToolkitBase.CopyParamsByTemplate{true, Vector{ModelingToolkitB
ase.ParameterIndex{SciMLStructures.Tunable, UnitRange{Int64}}}, 1, Nothing}
}, ComposedFunction{ModelingToolkitBase.PConstructorApplicator{typeof(ident
ity)}, ModelingToolkitBase.CopyParamsByTemplate{true, Vector{ModelingToolki
tBase.ParameterIndex{SciMLStructures.Tunable, UnitRange{Int64}}}, 1, Nothin
g}}, Returns{Tuple{}}, Returns{Tuple{}}, Returns{Tuple{}}}}, ModelingToolki
tBase.InitializationMetadata{ModelingToolkitBase.ReconstructInitializeprob{
ModelingToolkitBase.MTKParametersReconstructor{ComposedFunction{ModelingToo
lkitBase.PConstructorApplicator{typeof(identity)}, ModelingToolkitBase.Copy
ParamsByTemplate{true, Vector{Union{ModelingToolkitBase.IndepVarTemplate, M
odelingToolkitBase.ParameterIndex{SciMLStructures.Initials, UnitRange{Int64
}}, ModelingToolkitBase.ParameterIndex{SciMLStructures.Tunable, UnitRange{I
nt64}}}}, 1, Nothing}}, Returns{StaticArraysCore.SVector{0, Float64}}, Retu
rns{Tuple{}}, Returns{Tuple{}}, Returns{Tuple{}}}, ComposedFunction{typeof(
identity), ModelingToolkitBase.ObservedWrapper{true, Any}}}, ModelingToolki
tBase.GetUpdatedU0{Nothing, SymbolicIndexingInterface.MultipleParametersGet
ter{SymbolicIndexingInterface.IndexerNotTimeseries, Vector{SymbolicIndexing
Interface.GetParameterIndex{ModelingToolkitBase.ParameterIndex{SciMLStructu
res.Initials, Int64}, false}}, Nothing}}, ModelingToolkitBase.SetInitialUnk
nowns{SymbolicIndexingInterface.MultipleSetters{Vector{SymbolicIndexingInte
rface.ParameterHookWrapper{SymbolicIndexingInterface.SetParameterIndex{Mode
lingToolkitBase.ParameterIndex{SciMLStructures.Initials, Int64}, false}, Sy
mbolicUtils.BasicSymbolicImpl.var"typeof(BasicSymbolicImpl)"{SymbolicUtils.
SymReal}}}}}}, Val{true}, Nothing}(SciMLBase.NonlinearProblem{Nothing, true
, ModelingToolkitBase.MTKParameters{Vector{Float64}, StaticArraysCore.SVect
or{0, Float64}, Tuple{}, Tuple{}, Tuple{}, Tuple{}}, SciMLBase.NonlinearFun
ction{true, SciMLBase.AutoDespecialize, ModelingToolkitBase.GeneratedFuncti
onWrapper{Tuple{2, 2, true}, RuntimeGeneratedFunctions.RuntimeGeneratedFunc
tion{(:u, :p), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.v
ar"#_RGF_ModTag", (0xca24697c, 0x674bfe89, 0x2a1d4769, 0xeba31d79, 0x1b52e5
2c), Nothing}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(:out, :u
, :p), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF
_ModTag", (0xdba85283, 0x03e767e7, 0xe3c28699, 0x9e120758, 0xa397c469), Not
hing}}, LinearAlgebra.UniformScaling{Bool}, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, ModelingToolkitB
ase.ObservedFunctionCache{ModelingToolkitBase.System, Nothing}, Nothing, Mo
delingToolkitBase.System, Nothing, Nothing}, Base.Pairs{Symbol, SciMLLoggin
g.Minimal, Nothing, @NamedTuple{verbose::SciMLLogging.Minimal}}, SciMLBase.
StandardNonlinearProblem, Nothing, Nothing}(SciMLBase.NonlinearFunction{tru
e, SciMLBase.AutoDespecialize, ModelingToolkitBase.GeneratedFunctionWrapper
{Tuple{2, 2, true}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(:u,
 :p), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_
ModTag", (0xca24697c, 0x674bfe89, 0x2a1d4769, 0xeba31d79, 0x1b52e52c), Noth
ing}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(:out, :u, :p), Mo
delingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag",
 (0xdba85283, 0x03e767e7, 0xe3c28699, 0x9e120758, 0xa397c469), Nothing}}, L
inearAlgebra.UniformScaling{Bool}, Nothing, Nothing, Nothing, Nothing, Noth
ing, Nothing, Nothing, Nothing, Nothing, Nothing, ModelingToolkitBase.Obser
vedFunctionCache{ModelingToolkitBase.System, Nothing}, Nothing, ModelingToo
lkitBase.System, Nothing, Nothing}(ModelingToolkitBase.GeneratedFunctionWra
pper{Tuple{2, 2, true}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{
(:u, :p), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_
RGF_ModTag", (0xca24697c, 0x674bfe89, 0x2a1d4769, 0xeba31d79, 0x1b52e52c), 
Nothing}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(:out, :u, :p)
, ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModT
ag", (0xdba85283, 0x03e767e7, 0xe3c28699, 0x9e120758, 0xa397c469), Nothing}
}(RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(:u, :p), ModelingTool
kitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xca2469
7c, 0x674bfe89, 0x2a1d4769, 0xeba31d79, 0x1b52e52c), Nothing}(nothing), Run
timeGeneratedFunctions.RuntimeGeneratedFunction{(:out, :u, :p), ModelingToo
lkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xdba85
283, 0x03e767e7, 0xe3c28699, 0x9e120758, 0xa397c469), Nothing}(nothing)), L
inearAlgebra.UniformScaling{Bool}(true), nothing, nothing, nothing, nothing
, nothing, nothing, nothing, nothing, nothing, nothing, ModelingToolkitBase
.ObservedFunctionCache{ModelingToolkitBase.System, Nothing}(Model fitz:
Parameters (9): see parameters(fitz)
  t
  a
  b
  τinv
  ⋮
Observed (4): see observed(fitz), Dict{Any, Any}(), false, false, ModelingT
oolkitBase, false, nothing), nothing, Model fitz:
Parameters (9): see parameters(fitz)
  t
  a
  b
  τinv
  ⋮
Observed (4): see observed(fitz), nothing, nothing), nothing, ModelingToolk
itBase.MTKParameters{Vector{Float64}, StaticArraysCore.SVector{0, Float64},
 Tuple{}, Tuple{}, Tuple{}, Tuple{}}([0.0, 0.7, 0.8, 0.08, 0.5, 1.0, 0.0, 0
.0, 1.0], Float64[], (), (), (), ()), SciMLBase.StandardNonlinearProblem(),
 nothing, nothing, Base.Pairs(:verbose => SciMLLogging.Minimal())), Modelin
gToolkitBase.update_initializeprob!, ModelingToolkitBase.InitializationMap{
true, typeof(identity), ModelingToolkitBase.PromoteToTunableEltype{Modeling
ToolkitBase.CopyParamsByTemplate{true, Vector{ModelingToolkitBase.Parameter
Index{SciMLStructures.Tunable, UnitRange{Int64}}}, 1, Nothing}, Float64}}(i
dentity, ModelingToolkitBase.PromoteToTunableEltype{ModelingToolkitBase.Cop
yParamsByTemplate{true, Vector{ModelingToolkitBase.ParameterIndex{SciMLStru
ctures.Tunable, UnitRange{Int64}}}, 1, Nothing}, Float64}(ModelingToolkitBa
se.CopyParamsByTemplate{true, Vector{ModelingToolkitBase.ParameterIndex{Sci
MLStructures.Tunable, UnitRange{Int64}}}, 1, Nothing}(ModelingToolkitBase.P
arameterIndex{SciMLStructures.Tunable, UnitRange{Int64}}[ModelingToolkitBas
e.ParameterIndex{SciMLStructures.Tunable, UnitRange{Int64}}(SciMLStructures
.Tunable(), 6:6, false), ModelingToolkitBase.ParameterIndex{SciMLStructures
.Tunable, UnitRange{Int64}}(SciMLStructures.Tunable(), 9:9, false)], (2,), 
nothing))), ModelingToolkitBase.InitializeprobParameterMap{ModelingToolkitB
ase.MTKParametersReconstructor{ComposedFunction{ModelingToolkitBase.PConstr
uctorApplicator{typeof(identity)}, ModelingToolkitBase.CopyParamsByTemplate
{true, Vector{ModelingToolkitBase.ParameterIndex{SciMLStructures.Tunable, U
nitRange{Int64}}}, 1, Nothing}}, ComposedFunction{ModelingToolkitBase.PCons
tructorApplicator{typeof(identity)}, ModelingToolkitBase.CopyParamsByTempla
te{true, Vector{ModelingToolkitBase.ParameterIndex{SciMLStructures.Tunable,
 UnitRange{Int64}}}, 1, Nothing}}, Returns{Tuple{}}, Returns{Tuple{}}, Retu
rns{Tuple{}}}}(ModelingToolkitBase.MTKParametersReconstructor{ComposedFunct
ion{ModelingToolkitBase.PConstructorApplicator{typeof(identity)}, ModelingT
oolkitBase.CopyParamsByTemplate{true, Vector{ModelingToolkitBase.ParameterI
ndex{SciMLStructures.Tunable, UnitRange{Int64}}}, 1, Nothing}}, ComposedFun
ction{ModelingToolkitBase.PConstructorApplicator{typeof(identity)}, Modelin
gToolkitBase.CopyParamsByTemplate{true, Vector{ModelingToolkitBase.Paramete
rIndex{SciMLStructures.Tunable, UnitRange{Int64}}}, 1, Nothing}}, Returns{T
uple{}}, Returns{Tuple{}}, Returns{Tuple{}}}(ModelingToolkitBase.PConstruct
orApplicator{typeof(identity)}(identity) ∘ ModelingToolkitBase.CopyParamsBy
Template{true, Vector{ModelingToolkitBase.ParameterIndex{SciMLStructures.Tu
nable, UnitRange{Int64}}}, 1, Nothing}(ModelingToolkitBase.ParameterIndex{S
ciMLStructures.Tunable, UnitRange{Int64}}[ModelingToolkitBase.ParameterInde
x{SciMLStructures.Tunable, UnitRange{Int64}}(SciMLStructures.Tunable(), 2:5
, false)], (4,), nothing), ModelingToolkitBase.PConstructorApplicator{typeo
f(identity)}(identity) ∘ ModelingToolkitBase.CopyParamsByTemplate{true, Vec
tor{ModelingToolkitBase.ParameterIndex{SciMLStructures.Tunable, UnitRange{I
nt64}}}, 1, Nothing}(ModelingToolkitBase.ParameterIndex{SciMLStructures.Tun
able, UnitRange{Int64}}[ModelingToolkitBase.ParameterIndex{SciMLStructures.
Tunable, UnitRange{Int64}}(SciMLStructures.Tunable(), 6:9, false)], (4,), n
othing), Returns{Tuple{}}(()), Returns{Tuple{}}(()), Returns{Tuple{}}(()), 
0)), ModelingToolkitBase.InitializationMetadata{ModelingToolkitBase.Reconst
ructInitializeprob{ModelingToolkitBase.MTKParametersReconstructor{ComposedF
unction{ModelingToolkitBase.PConstructorApplicator{typeof(identity)}, Model
ingToolkitBase.CopyParamsByTemplate{true, Vector{Union{ModelingToolkitBase.
IndepVarTemplate, ModelingToolkitBase.ParameterIndex{SciMLStructures.Initia
ls, UnitRange{Int64}}, ModelingToolkitBase.ParameterIndex{SciMLStructures.T
unable, UnitRange{Int64}}}}, 1, Nothing}}, Returns{StaticArraysCore.SVector
{0, Float64}}, Returns{Tuple{}}, Returns{Tuple{}}, Returns{Tuple{}}}, Compo
sedFunction{typeof(identity), ModelingToolkitBase.ObservedWrapper{true, Any
}}}, ModelingToolkitBase.GetUpdatedU0{Nothing, SymbolicIndexingInterface.Mu
ltipleParametersGetter{SymbolicIndexingInterface.IndexerNotTimeseries, Vect
or{SymbolicIndexingInterface.GetParameterIndex{ModelingToolkitBase.Paramete
rIndex{SciMLStructures.Initials, Int64}, false}}, Nothing}}, ModelingToolki
tBase.SetInitialUnknowns{SymbolicIndexingInterface.MultipleSetters{Vector{S
ymbolicIndexingInterface.ParameterHookWrapper{SymbolicIndexingInterface.Set
ParameterIndex{ModelingToolkitBase.ParameterIndex{SciMLStructures.Initials,
 Int64}, false}, SymbolicUtils.BasicSymbolicImpl.var"typeof(BasicSymbolicIm
pl)"{SymbolicUtils.SymReal}}}}}}(ModelingToolkitBase.AtomicArrayDict{Symbol
icUtils.BasicSymbolicImpl.var"typeof(BasicSymbolicImpl)"{SymbolicUtils.SymR
eal}, Dict{SymbolicUtils.BasicSymbolicImpl.var"typeof(BasicSymbolicImpl)"{S
ymbolicUtils.SymReal}, SymbolicUtils.BasicSymbolicImpl.var"typeof(BasicSymb
olicImpl)"{SymbolicUtils.SymReal}}}(w(t) => 1.0, a => 0.7, b => 0.8, Initia
l(wˍt(t)) => false, Initial(vˍt(t)) => false, Initial(w(t)) => false, l => 
0.5, τinv => 0.08, v(t) => 1.0, Initial(v(t)) => false…), ModelingToolkitBa
se.AtomicArrayDict{SymbolicUtils.BasicSymbolicImpl.var"typeof(BasicSymbolic
Impl)"{SymbolicUtils.SymReal}, Dict{SymbolicUtils.BasicSymbolicImpl.var"typ
eof(BasicSymbolicImpl)"{SymbolicUtils.SymReal}, SymbolicUtils.BasicSymbolic
Impl.var"typeof(BasicSymbolicImpl)"{SymbolicUtils.SymReal}}}(), Symbolics.E
quation[], true, true, ModelingToolkitBase.ReconstructInitializeprob{Modeli
ngToolkitBase.MTKParametersReconstructor{ComposedFunction{ModelingToolkitBa
se.PConstructorApplicator{typeof(identity)}, ModelingToolkitBase.CopyParams
ByTemplate{true, Vector{Union{ModelingToolkitBase.IndepVarTemplate, Modelin
gToolkitBase.ParameterIndex{SciMLStructures.Initials, UnitRange{Int64}}, Mo
delingToolkitBase.ParameterIndex{SciMLStructures.Tunable, UnitRange{Int64}}
}}, 1, Nothing}}, Returns{StaticArraysCore.SVector{0, Float64}}, Returns{Tu
ple{}}, Returns{Tuple{}}, Returns{Tuple{}}}, ComposedFunction{typeof(identi
ty), ModelingToolkitBase.ObservedWrapper{true, Any}}}(ModelingToolkitBase.M
TKParametersReconstructor{ComposedFunction{ModelingToolkitBase.PConstructor
Applicator{typeof(identity)}, ModelingToolkitBase.CopyParamsByTemplate{true
, Vector{Union{ModelingToolkitBase.IndepVarTemplate, ModelingToolkitBase.Pa
rameterIndex{SciMLStructures.Initials, UnitRange{Int64}}, ModelingToolkitBa
se.ParameterIndex{SciMLStructures.Tunable, UnitRange{Int64}}}}, 1, Nothing}
}, Returns{StaticArraysCore.SVector{0, Float64}}, Returns{Tuple{}}, Returns
{Tuple{}}, Returns{Tuple{}}}(ModelingToolkitBase.PConstructorApplicator{typ
eof(identity)}(identity) ∘ ModelingToolkitBase.CopyParamsByTemplate{true, V
ector{Union{ModelingToolkitBase.IndepVarTemplate, ModelingToolkitBase.Param
eterIndex{SciMLStructures.Initials, UnitRange{Int64}}, ModelingToolkitBase.
ParameterIndex{SciMLStructures.Tunable, UnitRange{Int64}}}}, 1, Nothing}(Un
ion{ModelingToolkitBase.IndepVarTemplate, ModelingToolkitBase.ParameterInde
x{SciMLStructures.Initials, UnitRange{Int64}}, ModelingToolkitBase.Paramete
rIndex{SciMLStructures.Tunable, UnitRange{Int64}}}[ModelingToolkitBase.Inde
pVarTemplate(), ModelingToolkitBase.ParameterIndex{SciMLStructures.Tunable,
 UnitRange{Int64}}(SciMLStructures.Tunable(), 1:4, false), ModelingToolkitB
ase.ParameterIndex{SciMLStructures.Initials, UnitRange{Int64}}(SciMLStructu
res.Initials(), 1:4, false)], (9,), nothing), Returns{StaticArraysCore.SVec
tor{0, Float64}}(Float64[]), Returns{Tuple{}}(()), Returns{Tuple{}}(()), Re
turns{Tuple{}}(()), 0), identity ∘ ModelingToolkitBase.ObservedWrapper{true
, Any}(ModelingToolkitBase.GeneratedFunctionWrapper{Tuple{2, 3, true}, Runt
imeGeneratedFunctions.RuntimeGeneratedFunction{(:__mtk_arg_1, :___mtkparame
ters___, :__argₛᵧₘ11094091058616676188), ModelingToolkitBase.var"#_RGF_ModT
ag", ModelingToolkitBase.var"#_RGF_ModTag", (0x63636eb5, 0x8bf0a93f, 0x9960
c6c9, 0x671cdae4, 0x35d07830), Nothing}, RuntimeGeneratedFunctions.RuntimeG
eneratedFunction{(:x1, :x2, :x3, :x4), ModelingToolkitBase.var"#_RGF_ModTag
", ModelingToolkitBase.var"#_RGF_ModTag", (0x31c3e887, 0x0dcece7a, 0x0f8d7e
cc, 0xc94f4953, 0xe209970a), Nothing}}(RuntimeGeneratedFunctions.RuntimeGen
eratedFunction{(:__mtk_arg_1, :___mtkparameters___, :__argₛᵧₘ11094091058616
676188), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_R
GF_ModTag", (0x63636eb5, 0x8bf0a93f, 0x9960c6c9, 0x671cdae4, 0x35d07830), N
othing}(nothing), RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(:x1, 
:x2, :x3, :x4), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.
var"#_RGF_ModTag", (0x31c3e887, 0x0dcece7a, 0x0f8d7ecc, 0xc94f4953, 0xe2099
70a), Nothing}(nothing)))), ModelingToolkitBase.GetUpdatedU0{Nothing, Symbo
licIndexingInterface.MultipleParametersGetter{SymbolicIndexingInterface.Ind
exerNotTimeseries, Vector{SymbolicIndexingInterface.GetParameterIndex{Model
ingToolkitBase.ParameterIndex{SciMLStructures.Initials, Int64}, false}}, No
thing}}(Bool[0, 0], nothing, SymbolicIndexingInterface.MultipleParametersGe
tter{SymbolicIndexingInterface.IndexerNotTimeseries, Vector{SymbolicIndexin
gInterface.GetParameterIndex{ModelingToolkitBase.ParameterIndex{SciMLStruct
ures.Initials, Int64}, false}}, Nothing}(SymbolicIndexingInterface.GetParam
eterIndex{ModelingToolkitBase.ParameterIndex{SciMLStructures.Initials, Int6
4}, false}[SymbolicIndexingInterface.GetParameterIndex{ModelingToolkitBase.
ParameterIndex{SciMLStructures.Initials, Int64}, false}(ModelingToolkitBase
.ParameterIndex{SciMLStructures.Initials, Int64}(SciMLStructures.Initials()
, 1, false)), SymbolicIndexingInterface.GetParameterIndex{ModelingToolkitBa
se.ParameterIndex{SciMLStructures.Initials, Int64}, false}(ModelingToolkitB
ase.ParameterIndex{SciMLStructures.Initials, Int64}(SciMLStructures.Initial
s(), 4, false))], nothing)), ModelingToolkitBase.SetInitialUnknowns{Symboli
cIndexingInterface.MultipleSetters{Vector{SymbolicIndexingInterface.Paramet
erHookWrapper{SymbolicIndexingInterface.SetParameterIndex{ModelingToolkitBa
se.ParameterIndex{SciMLStructures.Initials, Int64}, false}, SymbolicUtils.B
asicSymbolicImpl.var"typeof(BasicSymbolicImpl)"{SymbolicUtils.SymReal}}}}}(
SymbolicIndexingInterface.MultipleSetters{Vector{SymbolicIndexingInterface.
ParameterHookWrapper{SymbolicIndexingInterface.SetParameterIndex{ModelingTo
olkitBase.ParameterIndex{SciMLStructures.Initials, Int64}, false}, Symbolic
Utils.BasicSymbolicImpl.var"typeof(BasicSymbolicImpl)"{SymbolicUtils.SymRea
l}}}}(SymbolicIndexingInterface.ParameterHookWrapper{SymbolicIndexingInterf
ace.SetParameterIndex{ModelingToolkitBase.ParameterIndex{SciMLStructures.In
itials, Int64}, false}, SymbolicUtils.BasicSymbolicImpl.var"typeof(BasicSym
bolicImpl)"{SymbolicUtils.SymReal}}[SymbolicIndexingInterface.ParameterHook
Wrapper{SymbolicIndexingInterface.SetParameterIndex{ModelingToolkitBase.Par
ameterIndex{SciMLStructures.Initials, Int64}, false}, SymbolicUtils.BasicSy
mbolicImpl.var"typeof(BasicSymbolicImpl)"{SymbolicUtils.SymReal}}(SymbolicI
ndexingInterface.SetParameterIndex{ModelingToolkitBase.ParameterIndex{SciML
Structures.Initials, Int64}, false}(ModelingToolkitBase.ParameterIndex{SciM
LStructures.Initials, Int64}(SciMLStructures.Initials(), 1, false)), Initia
l(w(t))), SymbolicIndexingInterface.ParameterHookWrapper{SymbolicIndexingIn
terface.SetParameterIndex{ModelingToolkitBase.ParameterIndex{SciMLStructure
s.Initials, Int64}, false}, SymbolicUtils.BasicSymbolicImpl.var"typeof(Basi
cSymbolicImpl)"{SymbolicUtils.SymReal}}(SymbolicIndexingInterface.SetParame
terIndex{ModelingToolkitBase.ParameterIndex{SciMLStructures.Initials, Int64
}, false}(ModelingToolkitBase.ParameterIndex{SciMLStructures.Initials, Int6
4}(SciMLStructures.Initials(), 4, false)), Initial(v(t)))]), [1, 4]), Model
ingToolkitBase.MissingGuessValue.var"typeof(MissingGuessValue)"(ModelingToo
lkitBase.MissingGuessValue.var"##Storage#HashedRandom"())), Val{true}(), no
thing), nothing), [1.0, 1.0], (0.0, 3.0), ModelingToolkitBase.MTKParameters
{Vector{Float64}, Vector{Float64}, Tuple{}, Tuple{}, Tuple{}, Tuple{}}([0.7
, 0.8, 0.08, 0.5], [1.0, 0.0, 0.0, 1.0], (), (), (), ()), Base.Pairs{Symbol
, Union{}, Nothing, @NamedTuple{}}(), SciMLBase.StandardODEProblem()), Ordi
naryDiffEqVerner.Vern9{typeof(OrdinaryDiffEqCore.trivial_limiter!), typeof(
OrdinaryDiffEqCore.trivial_limiter!), FastBroadcast.Serial, Val{true}}(Ordi
naryDiffEqCore.trivial_limiter!, OrdinaryDiffEqCore.trivial_limiter!, FastB
roadcast.Serial(), Val{true}()), DiffEqParamEstim.L2Loss{Vector{Float64}, M
atrix{Float64}, Nothing, Nothing, Nothing, Nothing}([0.0, 0.01, 0.02, 0.03,
 0.04, 0.05, 0.06, 0.07, 0.08, 0.09  …  2.91, 2.92, 2.93, 2.94, 2.95, 2.96,
 2.97, 2.98, 2.99, 3.0], [1.0 1.000720435211627 … 1.2219333117794102 1.2226
01511669354; 1.0 1.001663055982029 … 1.1134077677575762 1.1127191068787272]
, nothing, nothing, nothing, nothing, nothing), nothing, ()), SciMLBase.NoA
D(), nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing
, nothing, nothing, nothing, nothing, nothing, SciMLBase.DEFAULT_OBSERVED_N
O_TIME, nothing, nothing, nothing, nothing, nothing, nothing, nothing, noth
ing, nothing, nothing)
```



```julia
opt = Opt(:GN_ORIG_DIRECT_L, 4)
optprob = OptimizationProblem(obj_short, glo_init, lb = first.(glo_bounds), ub = last.(glo_bounds))
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12)
short_solutions["GN_ORIG_DIRECT_L"] = res1
```

```
2.979 s (60186200 allocations: 1.52 GiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 0.1920438957477088
 1.1316872427984634
 1.1111111111112206
 0.5095776833464908
```



```julia
opt = Opt(:GN_CRS2_LM, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12)
short_solutions["GN_CRS2_LM"] = res1
```

```
3.058 s (60060224 allocations: 1.51 GiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 0.7000013410945122
 0.7999993929217036
 0.0799998301430816
 0.4999999956054101
```



```julia
opt = Opt(:GN_ISRES, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12)
short_solutions["GN_ISRES"] = res1
```

```
3.014 s (60090053 allocations: 1.51 GiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 2.5108228722566825
 2.548627937925693
 0.08953843521121066
 0.5037056174462327
```



```julia
opt = Opt(:GN_ESCH, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12)
short_solutions["GN_ESCH"] = res1
```

```
3.046 s (60090050 allocations: 1.51 GiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 2.6478774653012707
 3.052619503792574
 0.17922865521233994
 0.5110471933431938
```





Now local optimization algorithms are used to check the global ones. These use the local bounds (`loc_bounds`) and initial values (`loc_init`).

```julia
obj_short = build_loss_objective(prob_short, Vern9(), L2Loss(t_short, data_short),
    Optimization.AutoForwardDiff(), tstops = t_short, reltol = 1e-9, abstol = 1e-9)
optprob = OptimizationProblem(obj_short, loc_init, lb = first.(loc_bounds), ub = last.(loc_bounds))
```

```
OptimizationProblem. In-place: true
u0: 4-element Vector{Float64}:
 0.5
 0.5
 0.5
 0.5
```



```julia
opt = Opt(:LN_BOBYQA, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12)
short_solutions["LN_BOBYQA"] = res1
```

```
583.869 ms (11807878 allocations: 304.40 MiB)
retcode: Success
u: 4-element Vector{Float64}:
 0.70000000010441
 0.8000000000254527
 0.07999999999345833
 0.5000000000000694
```



```julia
opt = Opt(:LN_NELDERMEAD, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12)
short_solutions["LN_NELDERMEAD"] = res1
```

```
282.561 ms (5857081 allocations: 150.99 MiB)
retcode: Success
u: 4-element Vector{Float64}:
 1.0
 1.0
 0.07355092591608449
 0.5004047024350059
```



```julia
opt = Opt(:LD_SLSQP, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12)
short_solutions["LD_SLSQP"] = res1
```

```
3.781 s (71533988 allocations: 1.85 GiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 0.7000000000161535
 0.8000000000052339
 0.07999999999909321
 0.5000000000000312
```



```julia
opt = Opt(:LN_COBYLA, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12)
short_solutions["LN_COBYLA"] = res1
```

```
3.044 s (60060082 allocations: 1.51 GiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 0.18190025435284607
 0.8348606429890544
 0.19555100419881727
 0.5003664735511508
```



```julia
opt = Opt(:LN_NEWUOA_BOUND, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12)
short_solutions["LN_NEWUOA_BOUND"] = res1
```

```
243.100 ms (3891973 allocations: 100.34 MiB)
retcode: Success
u: 4-element Vector{Float64}:
 0.28295427531132983
 0.4294814951577709
 0.08123611934184236
 0.49913952320972194
```



```julia
opt = Opt(:LN_PRAXIS, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12)
short_solutions["LN_PRAXIS"] = res1
```

```
235.574 ms (4762840 allocations: 122.79 MiB)
retcode: Success
u: 4-element Vector{Float64}:
 0.7000000000169565
 0.8000000000055876
 0.07999999999905871
 0.5000000000000296
```



```julia
opt = Opt(:LN_SBPLX, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12)
short_solutions["LN_SBPLX"] = res1
```

```
3.024 s (60060067 allocations: 1.51 GiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 0.7000321694862391
 0.8000052284268913
 0.07999774792380704
 0.5000000089912358
```



```julia
opt = Opt(:LD_MMA, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12)
short_solutions["LD_MMA"] = res1
```

```
6.926 s (120070438 allocations: 3.28 GiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 0.2232238558520124
 0.7089353937602468
 0.13364915789779225
 0.49972733388123874
```





Each run's estimate, retcode, loss and largest componentwise distance from the true parameters `[0.7, 0.8, 0.08, 0.5]` on the short problem, together with the lowest-loss and closest runs:

```julia
for (name, sol) in sort!(collect(short_solutions); by = first)
    println(rpad(name, 28),
        "estimate=", round.(sol.u; digits = 3),
        "  retcode=", sol.retcode,
        "  loss=", sol.objective,
        "  max|est-true|=", round(maximum(abs.(sol.u .- p)); sigdigits = 3))
end
best_loss, best_loss_name = minimum((sol.objective, name) for (name, sol) in short_solutions)
best_dist, best_dist_name = minimum((maximum(abs.(sol.u .- p)), name) for (name, sol) in short_solutions)
println("lowest loss: ", best_loss_name, " (loss = ", best_loss, ")")
println("closest to the true parameters: ", best_dist_name, " (max|est-true| = ", best_dist, ")")
```

```
BBO (Tsit5 default tol)     estimate=[3.762, 1.397, 0.023, 0.5]  retcode=Ma
xIters  loss=0.0003090209378534969  max|est-true|=3.06
BBO (Tsit5 reltol=1e-9)     estimate=[0.273, 0.636, 0.109, 0.501]  retcode=
MaxIters  loss=0.0005551268373674322  max|est-true|=0.427
BBO (Vern9 1e-9)            estimate=[0.529, 0.799, 0.098, 0.5]  retcode=Ma
xIters  loss=1.7551962692374875e-5  max|est-true|=0.171
GN_CRS2_LM                  estimate=[0.7, 0.8, 0.08, 0.5]  retcode=MaxIter
s  loss=8.024537643233074e-15  max|est-true|=1.34e-6
GN_ESCH                     estimate=[2.648, 3.053, 0.179, 0.511]  retcode=
MaxIters  loss=0.06817304775656777  max|est-true|=2.25
GN_ISRES                    estimate=[2.511, 2.549, 0.09, 0.504]  retcode=M
axIters  loss=0.01130796266445874  max|est-true|=1.81
GN_ORIG_DIRECT_L            estimate=[0.192, 1.132, 1.111, 0.51]  retcode=M
axIters  loss=0.11016600767988446  max|est-true|=1.03
LD_MMA                      estimate=[0.223, 0.709, 0.134, 0.5]  retcode=Ma
xIters  loss=0.00010715002301351689  max|est-true|=0.477
LD_SLSQP                    estimate=[0.7, 0.8, 0.08, 0.5]  retcode=MaxIter
s  loss=4.472909371856212e-25  max|est-true|=1.62e-11
LN_BOBYQA                   estimate=[0.7, 0.8, 0.08, 0.5]  retcode=Success
  loss=1.7846600925307716e-24  max|est-true|=1.04e-10
LN_COBYLA                   estimate=[0.182, 0.835, 0.196, 0.5]  retcode=Ma
xIters  loss=0.000761253109761801  max|est-true|=0.518
LN_NELDERMEAD               estimate=[1.0, 1.0, 0.074, 0.5]  retcode=Succes
s  loss=8.965505337548781e-5  max|est-true|=0.3
LN_NEWUOA_BOUND             estimate=[0.283, 0.429, 0.081, 0.499]  retcode=
Success  loss=0.00042645927135157805  max|est-true|=0.417
LN_PRAXIS                   estimate=[0.7, 0.8, 0.08, 0.5]  retcode=Success
  loss=4.574380550094791e-25  max|est-true|=1.7e-11
LN_SBPLX                    estimate=[0.7, 0.8, 0.08, 0.5]  retcode=MaxIter
s  loss=1.7798231603684167e-13  max|est-true|=3.22e-5
lowest loss: LD_SLSQP (loss = 4.472909371856212e-25)
closest to the true parameters: LD_SLSQP (max|est-true| = 1.615352296369110
3e-11)
```





### Now the longer problem is solved for a global solution

Vern9 solver with reltol=1e-9 and abstol=1e-9 is used and the dataset is increased to 3000 observations per variable with the same integration time step of 0.01.

```julia
obj = build_loss_objective(
    prob, Vern9(), L2Loss(time_points, data), Optimization.AutoForwardDiff(),
    tstops = time_points, reltol = 1e-9, abstol = 1e-9)
optprob = OptimizationProblem(obj, glo_init, lb = first.(glo_bounds), ub = last.(glo_bounds))
long_solutions = Dict{String, Any}()
res1 = @btime solve(optprob, BBO_adaptive_de_rand_1_bin(), maxiters = 4e3)
long_solutions["BBO_adaptive_de_rand_1_bin"] = res1
```

```
9.455 s (224386429 allocations: 4.62 GiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 0.6639572621558805
 0.6858020527698282
 0.07305240352344057
 0.5183117891810276
```



```julia
opt = Opt(:GN_ORIG_DIRECT_L, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12)
long_solutions["GN_ORIG_DIRECT_L"] = res1
```

```
23.352 s (546413155 allocations: 11.24 GiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 1.1111111111111116
 1.1111111111111107
 0.10059442158207525
 0.5761316872427985
```



```julia
opt = Opt(:GN_CRS2_LM, 4)
res1 = @btime solve(optprob, opt, maxiters = 20000, xtol_rel = 1e-12)
long_solutions["GN_CRS2_LM"] = res1
```

```
46.767 s (1092280235 allocations: 22.46 GiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 0.6999999999965278
 0.8000000000027585
 0.08000000000038548
 0.49999999999820843
```



```julia
opt = Opt(:GN_ISRES, 4)
res1 = @btime solve(optprob, opt, maxiters = 50000, xtol_rel = 1e-12)
long_solutions["GN_ISRES"] = res1
```

```
116.516 s (2730850064 allocations: 56.15 GiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 0.6999999999333361
 0.7999999996490138
 0.07999999999039313
 0.5000000001662656
```



```julia
opt = Opt(:GN_ESCH, 4)
res1 = @btime solve(optprob, opt, maxiters = 20000, xtol_rel = 1e-12)
long_solutions["GN_ESCH"] = res1
```

```
46.591 s (1092340064 allocations: 22.46 GiB)
retcode: MaxIters
u: 4-element Vector{Float64}:
 0.3704560220729178
 0.5922788885347691
 0.06001899132013366
 0.41620382811434514
```



```julia
optprob = OptimizationProblem(obj, loc_init, lb = first.(loc_bounds), ub = last.(loc_bounds))
```

```
OptimizationProblem. In-place: true
u0: 4-element Vector{Float64}:
 0.5
 0.5
 0.5
 0.5
```



```julia
opt = Opt(:LN_BOBYQA, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12)
long_solutions["LN_BOBYQA"] = res1
```

```
1.452 s (34516130 allocations: 726.75 MiB)
retcode: Success
u: 4-element Vector{Float64}:
 0.6999999999964981
 0.8000000000027336
 0.08000000000038526
 0.49999999999820777
```



```julia
opt = Opt(:LN_NELDERMEAD, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-9)
long_solutions["LN_NELDERMEAD"] = res1
```

```
1.351 s (32277709 allocations: 679.63 MiB)
retcode: Success
u: 4-element Vector{Float64}:
 1.0
 1.0
 1.0
 0.865698715499895
```



```julia
opt = Opt(:LD_SLSQP, 4)
res1 = @btime solve(optprob, opt, maxiters = 10000, xtol_rel = 1e-12)
long_solutions["LD_SLSQP"] = res1
```

```
134.921 ms (3003741 allocations: 67.25 MiB)
retcode: Success
u: 4-element Vector{Float64}:
 0.9999999999918097
 0.9999814334662246
 0.999999999984595
 0.8657131758785741
```





Each run's estimate, retcode, loss and largest componentwise distance from the true parameters `[0.7, 0.8, 0.08, 0.5]` on the longer problem, together with the lowest-loss and closest runs:

```julia
for (name, sol) in sort!(collect(long_solutions); by = first)
    println(rpad(name, 28),
        "estimate=", round.(sol.u; digits = 3),
        "  retcode=", sol.retcode,
        "  loss=", sol.objective,
        "  max|est-true|=", round(maximum(abs.(sol.u .- p)); sigdigits = 3))
end
best_loss, best_loss_name = minimum((sol.objective, name) for (name, sol) in long_solutions)
best_dist, best_dist_name = minimum((maximum(abs.(sol.u .- p)), name) for (name, sol) in long_solutions)
println("lowest loss: ", best_loss_name, " (loss = ", best_loss, ")")
println("closest to the true parameters: ", best_dist_name, " (max|est-true| = ", best_dist, ")")
```

```
BBO_adaptive_de_rand_1_bin  estimate=[0.664, 0.686, 0.073, 0.518]  retcode=
MaxIters  loss=38.372418064368645  max|est-true|=0.114
GN_CRS2_LM                  estimate=[0.7, 0.8, 0.08, 0.5]  retcode=MaxIter
s  loss=7.654162988267057e-19  max|est-true|=3.47e-12
GN_ESCH                     estimate=[0.37, 0.592, 0.06, 0.416]  retcode=Ma
xIters  loss=31.45533928884995  max|est-true|=0.33
GN_ISRES                    estimate=[0.7, 0.8, 0.08, 0.5]  retcode=MaxIter
s  loss=8.339623610248336e-16  max|est-true|=3.51e-10
GN_ORIG_DIRECT_L            estimate=[1.111, 1.111, 0.101, 0.576]  retcode=
MaxIters  loss=81.06091854607918  max|est-true|=0.411
LD_SLSQP                    estimate=[1.0, 1.0, 1.0, 0.866]  retcode=Succes
s  loss=3160.5636759299055  max|est-true|=0.92
LN_BOBYQA                   estimate=[0.7, 0.8, 0.08, 0.5]  retcode=Success
  loss=7.654285874559308e-19  max|est-true|=3.5e-12
LN_NELDERMEAD               estimate=[1.0, 1.0, 1.0, 0.866]  retcode=Succes
s  loss=3160.405522283202  max|est-true|=0.92
lowest loss: GN_CRS2_LM (loss = 7.654162988267057e-19)
closest to the true parameters: GN_CRS2_LM (max|est-true| = 3.4721114872127
146e-12)
```





# Conclusion

The parameters used to generate the data are `[0.7, 0.8, 0.08, 0.5]`. The summary tables above print each run's estimate, retcode, loss and largest componentwise distance from these parameters on the short (300-observation) and longer (3000-observation) problems, including which run has the lowest loss and which lands closest. The global optimizers search `glo_bounds` starting from `glo_init`, while the local optimizers search the narrower `loc_bounds` starting from `loc_init`; the global optimizers are stochastic, so the distances and winners differ from run to run.


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/ParameterEstimation","FitzHughNagumoParameterEstimation.jmd")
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
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/ParameterEstimation/Project.toml`
  [6e4b80f9] BenchmarkTools v1.8.0
⌃ [a134a8b2] BlackBoxOptim v0.6.12
  [a93c6f00] DataFrames v1.8.3
  [bcd4f6db] DelayDiffEq v6.5.2
  [1130ab10] DiffEqParamEstim v2.7.1
  [31c24e10] Distributions v0.25.136
  [f6369f11] ForwardDiff v1.5.1
  [961ee093] ModelingToolkit v11.49.1
⌃ [7771a370] ModelingToolkitBase v1.86.0
  [76087f3c] NLopt v1.3.0
  [7f7a1694] Optimization v5.9.3
  [3e6eede4] OptimizationBBO v0.4.18
  [4e6fcdb7] OptimizationNLopt v0.3.23
  [1dea7af3] OrdinaryDiffEq v7.8.4
  [ab63da0c] ParallelParticleSwarms v1.8.1
  [65888b18] ParameterizedFunctions v5.27.3
  [91a5bcdd] Plots v1.41.11
  [731186ca] RecursiveArrayTools v4.8.0
  [91a8cdf1] SciCompDSL v1.0.6
  [31c91b34] SciMLBenchmarks v0.2.3
Info Packages marked with ⌃ have new versions available and may be upgradable.
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/ParameterEstimation/Manifest.toml`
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
⌃ [a9b6321e] Atomix v1.2.1
  [aae01518] BandedMatrices v1.15.0
  [6e4b80f9] BenchmarkTools v1.8.0
  [e2ed5e7c] Bijections v0.2.2
  [b2a6c25c] BinaryHeaps v1.1.0
  [caf10ac8] BipartiteGraphs v0.1.16
⌃ [a134a8b2] BlackBoxOptim v0.6.12
  [8e7c35d0] BlockArrays v1.11.0
  [70df07ce] BracketingNonlinearSolve v1.17.0
  [fa961155] CEnum v1.0.0
  [d360d2e6] ChainRulesCore v1.27.1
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
  [bcd4f6db] DelayDiffEq v6.5.2
  [8bb1440f] DelimitedFiles v1.9.1
  [39dd38d3] Dierckx v0.5.4
  [2b5f629d] DiffEqBase v7.23.3
  [459566f4] DiffEqCallbacks v4.20.1
  [071ae1c0] DiffEqGPU v3.24.1
  [1130ab10] DiffEqParamEstim v2.7.1
  [163ba53b] DiffResults v1.1.0
  [b552c78f] DiffRules v1.18.1
  [a0c0ee7d] DifferentiationInterface v0.7.22
  [31c24e10] Distributions v0.25.136
⌅ [ffbed154] DocStringExtensions v0.9.5
  [5b8099bc] DomainSets v0.8.3
  [7c1d4256] DynamicPolynomials v0.7.1
  [4e289a0a] EnumX v1.0.7
  [7da242da] Enzyme v0.13.233
  [f151be2c] EnzymeCore v0.8.31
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
  [46192b85] GPUArraysCore v0.2.2
⌃ [61eb1bfa] GPUCompiler v1.23.1
  [28b8d3ca] GR v0.73.30
  [a0844989] Gamma v1.2.2
  [86223c79] Graphs v1.15.0
  [076d061b] HashArrayMappedTries v0.2.0
⌅ [eafb193a] Highlights v0.5.3
  [34004b35] HypergeometricFunctions v0.3.31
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
⌅ [63c18a36] KernelAbstractions v0.9.48
  [ba0b0d4f] Krylov v0.10.14
  [2faa5264] LHLFactorization v2.6.0
  [929cbde3] LLVM v10.14.1
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.18
  [73f95e8e] LatticeRules v0.0.3
  [21706172] LazyJLLWrappers v1.2.7
  [1d6d02ad] LeftChildRightSiblingTrees v0.3.0
⌃ [87fe0de2] LineSearch v0.1.22
  [7ed4a6bd] LinearSolve v5.26.1
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [d8e11817] MLStyle v0.4.17
  [1914dd2f] MacroTools v0.5.17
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
  [76087f3c] NLopt v1.3.0
  [77ba4419] NaNMath v1.2.0
  [8913a72c] NonlinearSolve v4.34.1
⌃ [be0214bd] NonlinearSolveBase v2.59.0
  [5959db7a] NonlinearSolveFirstOrder v2.11.3
  [9a2c21bd] NonlinearSolveQuasiNewton v1.17.2
  [26075421] NonlinearSolveSpectralMethods v1.9.1
  [d8793406] ObjectFile v0.6.5
  [6fe1bfb0] OffsetArrays v1.18.0
  [7f7a1694] Optimization v5.9.3
  [3e6eede4] OptimizationBBO v0.4.18
  [bca83a33] OptimizationBase v5.11.2
  [4e6fcdb7] OptimizationNLopt v0.3.23
  [bac558e1] OrderedCollections v2.0.3
  [1dea7af3] OrdinaryDiffEq v7.8.4
  [6ad6398a] OrdinaryDiffEqBDF v2.7.1
⌃ [bbf590c4] OrdinaryDiffEqCore v4.23.4
  [50262376] OrdinaryDiffEqDefault v2.6.4
  [4302a76b] OrdinaryDiffEqDifferentiation v3.16.3
  [d3585ca7] OrdinaryDiffEqFunctionMap v2.3.2
  [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.13.1
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.9.4
  [b4bd8bb3] OrdinaryDiffEqRosenbrockTableaus v2.4.2
  [2d112036] OrdinaryDiffEqSDIRK v2.11.3
  [b1df2697] OrdinaryDiffEqTsit5 v2.2.1
  [79d7bb75] OrdinaryDiffEqVerner v2.5.4
  [90014a1f] PDMats v0.11.41
  [ab63da0c] ParallelParticleSwarms v1.8.1
  [65888b18] ParameterizedFunctions v5.27.3
  [d96e819e] Parameters v0.13.1
⌅ [69de0a69] Parsers v2.8.11
  [06bb1623] PenaltyFunctions v0.3.0
  [ccf2f8ad] PlotThemes v3.3.0
  [995b91a9] PlotUtils v1.5.1
  [91a5bcdd] Plots v1.41.11
  [e409e4f3] PoissonRandom v0.4.16
  [2dfb63ee] PooledArrays v1.4.3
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
  [8a4e6c94] QuasiMonteCarlo v0.5.4
  [a3311ec8] ReactantCore v0.1.28
  [988b38a3] ReadOnlyArrays v0.2.0
  [795d4caa] ReadOnlyDicts v1.0.1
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
  [91a8cdf1] SciCompDSL v1.0.6
⌃ [0bca4576] SciMLBase v3.63.5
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
  [05bca326] SimpleDiffEq v1.18.2
  [727e6d20] SimpleNonlinearSolve v2.15.2
  [510db2f7] SimpleOptimization v2.0.4
  [699a6c99] SimpleTraits v0.9.6
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
  [a57abbd0] SparseColumnPivotedQR v2.2.1
  [9f842d2f] SparseConnectivityTracer v1.2.5
  [0a514795] SparseMatrixColorings v0.4.30
  [276daf66] SpecialFunctions v2.9.2
  [d9f839d0] SpecializedDeepcopy v0.3.1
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
  [53d494c1] StructIO v0.3.1
  [2efcf032] SymbolicIndexingInterface v0.3.59
  [19f23fe9] SymbolicLimits v1.3.6
⌃ [d1185830] SymbolicUtils v4.58.3
⌃ [0c5d862f] Symbolics v7.55.1
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [62fd8b95] TensorCore v0.1.1
  [8ea1fca8] TermInterface v2.0.1
  [5d786b92] TerminalLoggers v0.1.8
  [a759f4b9] TimerOutputs v1.2.3
  [e689c965] Tracy v0.1.6
  [781d530d] TruncatedStacktraces v1.4.0
  [5c2747f8] URIs v1.8.0
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
⌅ [013be700] UnsafeAtomics v0.3.4
  [41fe7b60] Unzip v0.2.0
  [d30d5f5c] WeakCacheSets v0.1.1
  [44d3d7a6] Weave v0.10.12
  [ddb6d928] YAML v0.4.18
  [700de1a5] ZygoteRules v0.2.8
  [6e34b625] Bzip2_jll v1.0.11
  [83423d85] Cairo_jll v1.18.8+1
  [ee1fde0b] Dbus_jll v1.16.2+0
  [cd4c43a9] Dierckx_jll v0.2.0+0
  [7cc45869] Enzyme_jll v0.0.320+0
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
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
  [aacddb02] JpegTurbo_jll v3.2.2
  [c1c5ebd0] LAME_jll v4.1.0
  [88015f11] LERC_jll v4.3.1
  [dad2f222] LLVMExtra_jll v0.0.62+0
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
  [ad6e5548] LibTracyClient_jll v0.13.1+0
⌅ [e9f186c6] Libffi_jll v3.4.7+0
  [7e76a0d4] Libglvnd_jll v1.7.2+0
  [94ce4f54] Libiconv_jll v1.18.2
  [4b2f31a3] Libmount_jll v2.42.4+0
  [89763e89] Libtiff_jll v4.7.3+0
  [38a345b3] Libuuid_jll v2.42.4+0
  [856f044c] MKL_jll v2025.2.0+0
  [079eb43e] NLopt_jll v2.11.0+0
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

