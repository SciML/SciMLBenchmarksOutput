---
author: "Alex Jones"
title: "Burgers FDM Work-Precision Diagrams with Various MethodOfLines Methods"
---


This benchmark is for the MethodOfLines package, which is an automatic PDE discretization package.
It is concerned with comparing the performance of various discretization methods for the Burgers equation.

```julia
using MethodOfLines, DomainSets, OrdinaryDiffEq, ModelingToolkit, DiffEqDevTools,
      LinearAlgebra,
      LinearSolve, Plots, RecursiveFactorization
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





Here is the Burgers equation with Dirichlet and Neumann boundary conditions,

```julia
# pdesys1 has Dirichlet BCs, pdesys2 has Neumann BCs
const N = 30

@parameters x t
@variables u(..)
Dx = Differential(x)
Dt = Differential(t)
x_min = 0.0
x_max = 1.0
t_min = 0.0
t_max = 20.0

solver = FBDF()

analytic_u(p, t, x) = x / (t + 1)

analytic = [u(t, x) ~ analytic_u([], t, x)]

eq = Dt(u(t, x)) ~ -u(t, x) * Dx(u(t, x))

bcs1 = [u(0, x) ~ x,
    u(t, x_min) ~ analytic_u([], t, x_min),
    u(t, x_max) ~ analytic_u([], t, x_max)]

bcs2 = [u(0, x) ~ x,
    Dx(u(t, x_min)) ~ 1 / (t + 1),
    Dx(u(t, x_max)) ~ 1 / (t + 1)]

domains = [t ∈ Interval(t_min, t_max),
    x ∈ Interval(x_min, x_max)]

@named pdesys1 = PDESystem(eq, bcs1, domains, [t, x], [u(t, x)], analytic = analytic)
@named pdesys2 = PDESystem(eq, bcs2, domains, [t, x], [u(t, x)], analytic = analytic)
```

```
PDESystem
Equations: Symbolics.Equation[Differential(t, 1)(u(t, x)) ~ -Differential(x
, 1)(u(t, x))*u(t, x)]
Boundary Conditions: Symbolics.Equation[u(0, x) ~ x, Differential(x, 1)(u(t
, 0.0)) ~ 1 / (1 + t), Differential(x, 1)(u(t, 1.0)) ~ 1 / (1 + t)]
Domain: Symbolics.VarDomainPairing[Symbolics.VarDomainPairing(t, 0.0 .. 20.
0), Symbolics.VarDomainPairing(x, 0.0 .. 1.0)]
Dependent Variables: Symbolics.Num[u(t, x)]
Independent Variables: Symbolics.Num[t, x]
Parameters: SciMLBase.NullParameters()
Default Parameter ValuesModelingToolkitBase.AtomicArrayDict{SymbolicUtils.B
asicSymbolicImpl.var"typeof(BasicSymbolicImpl)"{SymbolicUtils.SymReal}, Dic
t{SymbolicUtils.BasicSymbolicImpl.var"typeof(BasicSymbolicImpl)"{SymbolicUt
ils.SymReal}, SymbolicUtils.BasicSymbolicImpl.var"typeof(BasicSymbolicImpl)
"{SymbolicUtils.SymReal}}}()
```





Here is a uniform discretization with the Upwind scheme:

```julia
discupwind1 = MOLFiniteDifference([x => N], t, advection_scheme = UpwindScheme())
discupwind2 = MOLFiniteDifference([x => N-1], t, advection_scheme = UpwindScheme(), grid_align = edge_align)
```

```
MethodOfLines.MOLFiniteDifference{MethodOfLines.EdgeAlignedGrid}(Dict{Symbo
lics.Num, Int64}(x => 29), t, 2, MethodOfLines.UpwindScheme(1), MethodOfLin
es.EdgeAlignedGrid(), true, true, Any[], Base.Pairs{Symbol, Union{}, Nothin
g, @NamedTuple{}}(), Any[])
```





Here is a uniform discretization with the WENO scheme:

```julia
discweno1 = MOLFiniteDifference([x => N], t, advection_scheme = WENOScheme())
discweno2 = MOLFiniteDifference([x => N-1], t, advection_scheme = WENOScheme(), grid_align = edge_align)
```

```
MethodOfLines.MOLFiniteDifference{MethodOfLines.EdgeAlignedGrid}(Dict{Symbo
lics.Num, Int64}(x => 29), t, 2, MethodOfLines.FunctionalScheme{typeof(Meth
odOfLines.weno_f), Vector{MethodOfLines.WENONonUniformBoundary}, Vector{Met
hodOfLines.WENONonUniformBoundary}, Vector{Float64}}(MethodOfLines.weno_f, 
MethodOfLines.WENONonUniformBoundary[MethodOfLines.WENONonUniformBoundary{1
}(), MethodOfLines.WENONonUniformBoundary{2}()], MethodOfLines.WENONonUnifo
rmBoundary[MethodOfLines.WENONonUniformBoundary{5}(), MethodOfLines.WENONon
UniformBoundary{4}()], 5, 5, true, [1.0e-6], "WENO"), MethodOfLines.EdgeAli
gnedGrid(), true, true, Any[], Base.Pairs{Symbol, Union{}, Nothing, @NamedT
uple{}}(), Any[])
```





Here is a non-uniform discretization with the Upwind scheme, using tanh (nonuniform WENO is not implemented yet):

```julia

gridnu1 = chebyspace(N, domains[2])
gridnu2 = chebyspace(N-1, domains[2])

discnu1 = MOLFiniteDifference([gridnu1], t, advection_scheme = UpwindScheme())
discnu2 = MOLFiniteDifference([gridnu2], t, advection_scheme = UpwindScheme(), grid_align = edge_align)
```

```
MethodOfLines.MOLFiniteDifference{MethodOfLines.EdgeAlignedGrid}(Dict{Symbo
licUtils.BasicSymbolicImpl.var"typeof(BasicSymbolicImpl)"{SymbolicUtils.Sym
Real}, Vector{Float64}}(x => [0.0, 0.0065867387292369295, 0.018225003740388
49, 0.03551164009160429, 0.05824397777698853, 0.08615550092155477, 0.118918
97243618177, 0.15615027057328829, 0.19741289240311743, 0.24222307141148913 
 …  0.7577769285885109, 0.8025871075968827, 0.8438497294267115, 0.881081027
5638182, 0.9138444990784453, 0.9417560222230115, 0.9644883599083958, 0.9817
749962596114, 0.9934132612707631, 1.0]), t, 2, MethodOfLines.UpwindScheme(1
), MethodOfLines.EdgeAlignedGrid(), true, true, Any[], Base.Pairs{Symbol, U
nion{}, Nothing, @NamedTuple{}}(), Any[])
```





Here are the problems for pdesys1:

```julia
probupwind1 = discretize(pdesys1, discupwind1; analytic = pdesys1.analytic_func)
probupwind2 = discretize(pdesys1, discupwind2; analytic = pdesys1.analytic_func)

probweno1 = discretize(pdesys1, discweno1; analytic = pdesys1.analytic_func)
probweno2 = discretize(pdesys1, discweno2; analytic = pdesys1.analytic_func)

probnu1 = discretize(pdesys1, discnu1; analytic = pdesys1.analytic_func)
probnu2 = discretize(pdesys1, discnu2; analytic = pdesys1.analytic_func)

probs1 = [probupwind1, probupwind2, probnu1, probnu2, probweno1, probweno2]
```

```
6-element Vector{SciMLBase.ODEProblem{Vector{Float64}, Tuple{Float64, Float
64}, true, ModelingToolkitBase.MTKParameters{StaticArraysCore.SVector{0, Fl
oat64}, Vector{Float64}, Tuple{}, Tuple{}, Tuple{}, Tuple{}}, F, Base.Pairs
{Symbol, Union{}, Nothing, @NamedTuple{}}, SciMLBase.StandardODEProblem} wh
ere F}:
 SciMLBase.ODEProblem{Vector{Float64}, Tuple{Float64, Float64}, true, Model
ingToolkitBase.MTKParameters{StaticArraysCore.SVector{0, Float64}, Vector{F
loat64}, Tuple{}, Tuple{}, Tuple{}, Tuple{}}, SciMLBase.ODEFunction{true, S
ciMLBase.AutoDespecialize, ModelingToolkitBase.GeneratedFunctionWrapper{Tup
le{2, 3, true}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(:___mtk
unknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOf
Lines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x48c76298, 0x51
e751f7, 0xf1ec6ac7, 0xece70c21, 0x2bb6fd33), Nothing}, RuntimeGeneratedFunc
tions.RuntimeGeneratedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunknow
ns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.
var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x70cd7bec, 0x53181636
, 0xdc004907, 0x7e7f1ec7, 0x3d01f805), Nothing}}, LinearAlgebra.UniformScal
ing{Bool}, MethodOfLines.var"#generate_function_from_gridlocs##12#generate_
function_from_gridlocs##13"{Vector{MethodOfLines.var"#generate_function_fro
m_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeG
eneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601114242
96"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.v
ar"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc053
8e), Nothing}}}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, Nothing, Nothing, ModelingToolkitBase.ObservedFunct
ionCache{ModelingToolkitBase.System, Nothing}, Nothing, ModelingToolkitBase
.System, Union{Nothing, SciMLBase.OverrideInitData}, Union{Nothing, SciMLBa
se.ODENLStepData}}, Base.Pairs{Symbol, Union{}, Nothing, @NamedTuple{}}, Sc
iMLBase.StandardODEProblem}(SciMLBase.ODEFunction{true, SciMLBase.AutoDespe
cialize, ModelingToolkitBase.GeneratedFunctionWrapper{Tuple{2, 3, true}, Ru
ntimeGeneratedFunctions.RuntimeGeneratedFunction{(:___mtkunknowns___, :___m
tkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_Mo
dTag", MethodOfLines.var"#_RGF_ModTag", (0x48c76298, 0x51e751f7, 0xf1ec6ac7
, 0xece70c21, 0x2bb6fd33), Nothing}, RuntimeGeneratedFunctions.RuntimeGener
atedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunknowns___, :___mtkpara
meters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag",
 MethodOfLines.var"#_RGF_ModTag", (0x70cd7bec, 0x53181636, 0xdc004907, 0x7e
7f1ec7, 0x3d01f805), Nothing}}, LinearAlgebra.UniformScaling{Bool}, MethodO
fLines.var"#generate_function_from_gridlocs##12#generate_function_from_grid
locs##13"{Vector{MethodOfLines.var"#generate_function_from_gridlocs##8#gene
rate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.
RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mod
elingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", 
(0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}}}, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, ModelingToolkitBase.ObservedFunctionCache{ModelingT
oolkitBase.System, Nothing}, Nothing, ModelingToolkitBase.System, Union{Not
hing, SciMLBase.OverrideInitData}, Union{Nothing, SciMLBase.ODENLStepData}}
(ModelingToolkitBase.GeneratedFunctionWrapper{Tuple{2, 3, true}, RuntimeGen
eratedFunctions.RuntimeGeneratedFunction{(:___mtkunknowns___, :___mtkparame
ters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag", M
ethodOfLines.var"#_RGF_ModTag", (0x48c76298, 0x51e751f7, 0xf1ec6ac7, 0xece7
0c21, 0x2bb6fd33), Nothing}, RuntimeGeneratedFunctions.RuntimeGeneratedFunc
tion{(:__argₛᵧₘ8385217700582483117, :___mtkunknowns___, :___mtkparameters__
_, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag", MethodO
fLines.var"#_RGF_ModTag", (0x70cd7bec, 0x53181636, 0xdc004907, 0x7e7f1ec7, 
0x3d01f805), Nothing}}(RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(
:___mtkunknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), M
ethodOfLines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x48c7629
8, 0x51e751f7, 0xf1ec6ac7, 0xece70c21, 0x2bb6fd33), Nothing}(nothing), Runt
imeGeneratedFunctions.RuntimeGeneratedFunction{(:__argₛᵧₘ838521770058248311
7, :___mtkunknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188)
, MethodOfLines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x70cd
7bec, 0x53181636, 0xdc004907, 0x7e7f1ec7, 0x3d01f805), Nothing}(nothing)), 
LinearAlgebra.UniformScaling{Bool}(true), MethodOfLines.var"#generate_funct
ion_from_gridlocs##12#generate_function_from_gridlocs##13"{Vector{MethodOfL
ines.var"#generate_function_from_gridlocs##8#generate_function_from_gridloc
s##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(
Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF
_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0
xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}}}(MethodOfLines.var"#generate
_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float
64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964
805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Modeling
ToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37
cd9, 0x8fc0538e), Nothing}}[MethodOfLines.var"#generate_function_from_gridl
ocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGenerate
dFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :
t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RG
F_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), No
thing}}([0.9655172413793104], RuntimeGeneratedFunctions.RuntimeGeneratedFun
ction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.va
r"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13fa
f7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLine
s.var"#generate_function_from_gridlocs##8#generate_function_from_gridlocs##
9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Sym
bol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_Mo
dTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7
683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.9310344827586207], RuntimeGen
eratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296
"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var
"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e
), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##
8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunc
tions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x
), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_Mod
Tag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing
}}([0.896551724137931], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{
(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RG
F_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 
0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"
#generate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vec
tor{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("#
#arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag",
 ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183
, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.8620689655172413], RuntimeGenerated
Functions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t
, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF
_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Not
hing}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##8#gene
rate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.
RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mod
elingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", 
(0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.
8275862068965517], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symb
ol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_Mod
Tag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb76
83183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#gene
rate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{F
loat64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#
5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Mode
lingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf
2d37cd9, 0x8fc0538e), Nothing}}([0.7931034482758621], RuntimeGeneratedFunct
ions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x)
, ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModT
ag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}
(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##8#generate_
function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.Runti
meGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modeling
ToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xea
ed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.75862
06896551724], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("#
#arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag",
 ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183
, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_
function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float6
4}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648
05160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingT
oolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37c
d9, 0x8fc0538e), Nothing}}([0.7241379310344828], RuntimeGeneratedFunctions.
RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mod
elingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", 
(0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(noth
ing)), MethodOfLines.var"#generate_function_from_gridlocs##8#generate_funct
ion_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGen
eratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolk
itBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af
7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.6896551724
137931], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#
5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Mode
lingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf
2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_funct
ion_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, R
untimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160
111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolki
tBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0
x8fc0538e), Nothing}}([0.6551724137931034], RuntimeGeneratedFunctions.Runti
meGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modeling
ToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xea
ed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing))
  …  MethodOfLines.var"#generate_function_from_gridlocs##8#generate_functio
n_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGener
atedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkit
Base.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7,
 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.344827586206
8966], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59
64805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Modeli
ngToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d
37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_functio
n_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, Run
timeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#596480516011
1424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitB
ase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8
fc0538e), Nothing}}([0.3103448275862069], RuntimeGeneratedFunctions.Runtime
GeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingTo
olkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed
8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), 
MethodOfLines.var"#generate_function_from_gridlocs##8#generate_function_fro
m_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedF
unction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.
var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13
faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.27586206896551724
], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#596480
5160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingTo
olkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd
9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_fr
om_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, Runtime
GeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424
296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.
var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc05
38e), Nothing}}([0.2413793103448276], RuntimeGeneratedFunctions.RuntimeGene
ratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolki
tBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7
, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), Meth
odOfLines.var"#generate_function_from_gridlocs##8#generate_function_from_gr
idlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunct
ion{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"
#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7
b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.20689655172413793], R
untimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160
111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolki
tBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0
x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_g
ridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGene
ratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"
), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"
#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e)
, Nothing}}([0.1724137931034483], RuntimeGeneratedFunctions.RuntimeGenerate
dFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBas
e.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x
13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOf
Lines.var"#generate_function_from_gridlocs##8#generate_function_from_gridlo
cs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{
(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RG
F_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 
0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.13793103448275862], Runti
meGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601114
24296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBas
e.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc
0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_gridl
ocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGenerate
dFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :
t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RG
F_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), No
thing}}([0.10344827586206896], RuntimeGeneratedFunctions.RuntimeGeneratedFu
nction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.v
ar"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13f
af7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLin
es.var"#generate_function_from_gridlocs##8#generate_function_from_gridlocs#
#9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Sy
mbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_M
odTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb
7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.06896551724137931], RuntimeG
eneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601114242
96"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.v
ar"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc053
8e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs
##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFu
nctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, 
:x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_M
odTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothi
ng}}([0.034482758620689655], RuntimeGeneratedFunctions.RuntimeGeneratedFunc
tion{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var
"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf
7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing))]), nothing, no
thing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothi
ng, nothing, ModelingToolkitBase.ObservedFunctionCache{ModelingToolkitBase.
System, Nothing}(Model pdesys1:
Equations (28):
  28 standard: see equations(pdesys1)
Unknowns (28): see unknowns(pdesys1)
  (u(t))[29]
  (u(t))[28]
  (u(t))[27]
  (u(t))[26]
  ⋮
Observed (3): see observed(pdesys1), Dict{Any, Any}(), false, false, Method
OfLines, false, nothing), nothing, Model pdesys1:
Equations (28):
  28 standard: see equations(pdesys1)
Unknowns (28): see unknowns(pdesys1)
  (u(t))[29]
  (u(t))[28]
  (u(t))[27]
  (u(t))[26]
  ⋮
Observed (3): see observed(pdesys1), nothing, nothing), [0.9655172413793104
, 0.9310344827586207, 0.896551724137931, 0.8620689655172413, 0.827586206896
5517, 0.7931034482758621, 0.7586206896551724, 0.7241379310344828, 0.6896551
724137931, 0.6551724137931034  …  0.3448275862068966, 0.3103448275862069, 0
.27586206896551724, 0.2413793103448276, 0.20689655172413793, 0.172413793103
4483, 0.13793103448275862, 0.10344827586206896, 0.06896551724137931, 0.0344
82758620689655], (0.0, 20.0), ModelingToolkitBase.MTKParameters{StaticArray
sCore.SVector{0, Float64}, Vector{Float64}, Tuple{}, Tuple{}, Tuple{}, Tupl
e{}}(Float64[], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0  …  0.0, 
0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], (), (), (), ()), Base.Pairs{S
ymbol, Union{}, Nothing, @NamedTuple{}}(), SciMLBase.StandardODEProblem())
 SciMLBase.ODEProblem{Vector{Float64}, Tuple{Float64, Float64}, true, Model
ingToolkitBase.MTKParameters{StaticArraysCore.SVector{0, Float64}, Vector{F
loat64}, Tuple{}, Tuple{}, Tuple{}, Tuple{}}, SciMLBase.ODEFunction{true, S
ciMLBase.AutoDespecialize, ModelingToolkitBase.GeneratedFunctionWrapper{Tup
le{2, 3, true}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(:___mtk
unknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOf
Lines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x2e874166, 0xf3
34673e, 0x784ae14a, 0xdfd263c7, 0xd0db8c9f), Nothing}, RuntimeGeneratedFunc
tions.RuntimeGeneratedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunknow
ns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.
var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x518da761, 0x37c0dc5c
, 0x4b699b6e, 0xa142e01a, 0x3129ca1e), Nothing}}, LinearAlgebra.UniformScal
ing{Bool}, MethodOfLines.var"#generate_function_from_gridlocs##12#generate_
function_from_gridlocs##13"{Vector{MethodOfLines.var"#generate_function_fro
m_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeG
eneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601114242
96"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.v
ar"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc053
8e), Nothing}}}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, Nothing, Nothing, ModelingToolkitBase.ObservedFunct
ionCache{ModelingToolkitBase.System, Nothing}, Nothing, ModelingToolkitBase
.System, Union{Nothing, SciMLBase.OverrideInitData}, Union{Nothing, SciMLBa
se.ODENLStepData}}, Base.Pairs{Symbol, Union{}, Nothing, @NamedTuple{}}, Sc
iMLBase.StandardODEProblem}(SciMLBase.ODEFunction{true, SciMLBase.AutoDespe
cialize, ModelingToolkitBase.GeneratedFunctionWrapper{Tuple{2, 3, true}, Ru
ntimeGeneratedFunctions.RuntimeGeneratedFunction{(:___mtkunknowns___, :___m
tkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_Mo
dTag", MethodOfLines.var"#_RGF_ModTag", (0x2e874166, 0xf334673e, 0x784ae14a
, 0xdfd263c7, 0xd0db8c9f), Nothing}, RuntimeGeneratedFunctions.RuntimeGener
atedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunknowns___, :___mtkpara
meters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag",
 MethodOfLines.var"#_RGF_ModTag", (0x518da761, 0x37c0dc5c, 0x4b699b6e, 0xa1
42e01a, 0x3129ca1e), Nothing}}, LinearAlgebra.UniformScaling{Bool}, MethodO
fLines.var"#generate_function_from_gridlocs##12#generate_function_from_grid
locs##13"{Vector{MethodOfLines.var"#generate_function_from_gridlocs##8#gene
rate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.
RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mod
elingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", 
(0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}}}, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, ModelingToolkitBase.ObservedFunctionCache{ModelingT
oolkitBase.System, Nothing}, Nothing, ModelingToolkitBase.System, Union{Not
hing, SciMLBase.OverrideInitData}, Union{Nothing, SciMLBase.ODENLStepData}}
(ModelingToolkitBase.GeneratedFunctionWrapper{Tuple{2, 3, true}, RuntimeGen
eratedFunctions.RuntimeGeneratedFunction{(:___mtkunknowns___, :___mtkparame
ters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag", M
ethodOfLines.var"#_RGF_ModTag", (0x2e874166, 0xf334673e, 0x784ae14a, 0xdfd2
63c7, 0xd0db8c9f), Nothing}, RuntimeGeneratedFunctions.RuntimeGeneratedFunc
tion{(:__argₛᵧₘ8385217700582483117, :___mtkunknowns___, :___mtkparameters__
_, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag", MethodO
fLines.var"#_RGF_ModTag", (0x518da761, 0x37c0dc5c, 0x4b699b6e, 0xa142e01a, 
0x3129ca1e), Nothing}}(RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(
:___mtkunknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), M
ethodOfLines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x2e87416
6, 0xf334673e, 0x784ae14a, 0xdfd263c7, 0xd0db8c9f), Nothing}(nothing), Runt
imeGeneratedFunctions.RuntimeGeneratedFunction{(:__argₛᵧₘ838521770058248311
7, :___mtkunknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188)
, MethodOfLines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x518d
a761, 0x37c0dc5c, 0x4b699b6e, 0xa142e01a, 0x3129ca1e), Nothing}(nothing)), 
LinearAlgebra.UniformScaling{Bool}(true), MethodOfLines.var"#generate_funct
ion_from_gridlocs##12#generate_function_from_gridlocs##13"{Vector{MethodOfL
ines.var"#generate_function_from_gridlocs##8#generate_function_from_gridloc
s##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(
Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF
_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0
xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}}}(MethodOfLines.var"#generate
_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float
64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964
805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Modeling
ToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37
cd9, 0x8fc0538e), Nothing}}[MethodOfLines.var"#generate_function_from_gridl
ocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGenerate
dFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :
t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RG
F_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), No
thing}}([0.9827586206896551], RuntimeGeneratedFunctions.RuntimeGeneratedFun
ction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.va
r"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13fa
f7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLine
s.var"#generate_function_from_gridlocs##8#generate_function_from_gridlocs##
9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Sym
bol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_Mo
dTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7
683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.9482758620689655], RuntimeGen
eratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296
"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var
"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e
), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##
8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunc
tions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x
), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_Mod
Tag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing
}}([0.9137931034482759], RuntimeGeneratedFunctions.RuntimeGeneratedFunction
{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_R
GF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7,
 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var
"#generate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Ve
ctor{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("
##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag"
, ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb768318
3, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.8793103448275862], RuntimeGenerate
dFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :
t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RG
F_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), No
thing}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##8#gen
erate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions
.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mo
delingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag",
 (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0
.8448275862068966], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Sym
bol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_Mo
dTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7
683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#gen
erate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{
Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg
#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Mod
elingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0x
f2d37cd9, 0x8fc0538e), Nothing}}([0.8103448275862069], RuntimeGeneratedFunc
tions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x
), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_Mod
Tag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing
}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##8#generate
_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.Runt
imeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modelin
gToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xe
aed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.7758
620689655172], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("
##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag"
, ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb768318
3, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate
_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float
64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964
805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Modeling
ToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37
cd9, 0x8fc0538e), Nothing}}([0.7413793103448276], RuntimeGeneratedFunctions
.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mo
delingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag",
 (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(not
hing)), MethodOfLines.var"#generate_function_from_gridlocs##8#generate_func
tion_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGe
neratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingTool
kitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8a
f7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.706896551
7241379], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg
#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Mod
elingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0x
f2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_func
tion_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, 
RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#596480516
0111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolk
itBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 
0x8fc0538e), Nothing}}([0.6724137931034483], RuntimeGeneratedFunctions.Runt
imeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modelin
gToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xe
aed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)
)  …  MethodOfLines.var"#generate_function_from_gridlocs##8#generate_functi
on_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGene
ratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolki
tBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7
, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.32758620689
65517], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5
964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Model
ingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2
d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_functi
on_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, Ru
ntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601
11424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkit
Base.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x
8fc0538e), Nothing}}([0.29310344827586204], RuntimeGeneratedFunctions.Runti
meGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modeling
ToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xea
ed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing))
, MethodOfLines.var"#generate_function_from_gridlocs##8#generate_function_f
rom_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGenerate
dFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBas
e.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x
13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.258620689655172
43], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964
805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Modeling
ToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37
cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_
from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, Runti
meGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601114
24296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBas
e.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc
0538e), Nothing}}([0.22413793103448276], RuntimeGeneratedFunctions.RuntimeG
eneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToo
lkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8
af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), M
ethodOfLines.var"#generate_function_from_gridlocs##8#generate_function_from
_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFu
nction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.v
ar"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13f
af7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.1896551724137931],
 RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051
60111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingTool
kitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9,
 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from
_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGe
neratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#596480516011142429
6"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.va
r"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538
e), Nothing}}([0.15517241379310345], RuntimeGeneratedFunctions.RuntimeGener
atedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkit
Base.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7,
 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), Metho
dOfLines.var"#generate_function_from_gridlocs##8#generate_function_from_gri
dlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFuncti
on{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#
_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b
7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.1206896551724138], Run
timeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#596480516011
1424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitB
ase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8
fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_gri
dlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGenera
tedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"),
 :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_
RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), 
Nothing}}([0.08620689655172414], RuntimeGeneratedFunctions.RuntimeGenerated
Function{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase
.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x1
3faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfL
ines.var"#generate_function_from_gridlocs##8#generate_function_from_gridloc
s##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(
Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF
_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0
xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.05172413793103448], Runtim
eGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#596480516011142
4296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase
.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0
538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_gridlo
cs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGenerated
Functions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t
, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF
_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Not
hing}}([0.017241379310344827], RuntimeGeneratedFunctions.RuntimeGeneratedFu
nction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.v
ar"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13f
af7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing))]), nothing, 
nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, not
hing, nothing, ModelingToolkitBase.ObservedFunctionCache{ModelingToolkitBas
e.System, Nothing}(Model pdesys1:
Equations (29):
  29 standard: see equations(pdesys1)
Unknowns (29): see unknowns(pdesys1)
  (u(t))[30]
  (u(t))[29]
  (u(t))[28]
  (u(t))[27]
  ⋮
Observed (3): see observed(pdesys1), Dict{Any, Any}(), false, false, Method
OfLines, false, nothing), nothing, Model pdesys1:
Equations (29):
  29 standard: see equations(pdesys1)
Unknowns (29): see unknowns(pdesys1)
  (u(t))[30]
  (u(t))[29]
  (u(t))[28]
  (u(t))[27]
  ⋮
Observed (3): see observed(pdesys1), nothing, nothing), [0.9827586206896551
, 0.9482758620689655, 0.9137931034482759, 0.8793103448275862, 0.84482758620
68966, 0.8103448275862069, 0.7758620689655172, 0.7413793103448276, 0.706896
5517241379, 0.6724137931034483  …  0.3275862068965517, 0.29310344827586204,
 0.25862068965517243, 0.22413793103448276, 0.1896551724137931, 0.1551724137
9310345, 0.1206896551724138, 0.08620689655172414, 0.05172413793103448, 0.01
7241379310344827], (0.0, 20.0), ModelingToolkitBase.MTKParameters{StaticArr
aysCore.SVector{0, Float64}, Vector{Float64}, Tuple{}, Tuple{}, Tuple{}, Tu
ple{}}(Float64[], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0  …  0.0
, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], (), (), (), ()), Base.Pairs
{Symbol, Union{}, Nothing, @NamedTuple{}}(), SciMLBase.StandardODEProblem()
)
 SciMLBase.ODEProblem{Vector{Float64}, Tuple{Float64, Float64}, true, Model
ingToolkitBase.MTKParameters{StaticArraysCore.SVector{0, Float64}, Vector{F
loat64}, Tuple{}, Tuple{}, Tuple{}, Tuple{}}, SciMLBase.ODEFunction{true, S
ciMLBase.AutoDespecialize, ModelingToolkitBase.GeneratedFunctionWrapper{Tup
le{2, 3, true}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(:___mtk
unknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOf
Lines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x75cb9290, 0x33
e632ff, 0x01308cd0, 0xb0e8d834, 0xf52bab6e), Nothing}, RuntimeGeneratedFunc
tions.RuntimeGeneratedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunknow
ns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.
var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0xd615f996, 0x3a4b0647
, 0x27aed8e7, 0x6ff37858, 0x96c078ab), Nothing}}, LinearAlgebra.UniformScal
ing{Bool}, MethodOfLines.var"#generate_function_from_gridlocs##12#generate_
function_from_gridlocs##13"{Vector{MethodOfLines.var"#generate_function_fro
m_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeG
eneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601114242
96"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.v
ar"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc053
8e), Nothing}}}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, Nothing, Nothing, ModelingToolkitBase.ObservedFunct
ionCache{ModelingToolkitBase.System, Nothing}, Nothing, ModelingToolkitBase
.System, Union{Nothing, SciMLBase.OverrideInitData}, Union{Nothing, SciMLBa
se.ODENLStepData}}, Base.Pairs{Symbol, Union{}, Nothing, @NamedTuple{}}, Sc
iMLBase.StandardODEProblem}(SciMLBase.ODEFunction{true, SciMLBase.AutoDespe
cialize, ModelingToolkitBase.GeneratedFunctionWrapper{Tuple{2, 3, true}, Ru
ntimeGeneratedFunctions.RuntimeGeneratedFunction{(:___mtkunknowns___, :___m
tkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_Mo
dTag", MethodOfLines.var"#_RGF_ModTag", (0x75cb9290, 0x33e632ff, 0x01308cd0
, 0xb0e8d834, 0xf52bab6e), Nothing}, RuntimeGeneratedFunctions.RuntimeGener
atedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunknowns___, :___mtkpara
meters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag",
 MethodOfLines.var"#_RGF_ModTag", (0xd615f996, 0x3a4b0647, 0x27aed8e7, 0x6f
f37858, 0x96c078ab), Nothing}}, LinearAlgebra.UniformScaling{Bool}, MethodO
fLines.var"#generate_function_from_gridlocs##12#generate_function_from_grid
locs##13"{Vector{MethodOfLines.var"#generate_function_from_gridlocs##8#gene
rate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.
RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mod
elingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", 
(0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}}}, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, ModelingToolkitBase.ObservedFunctionCache{ModelingT
oolkitBase.System, Nothing}, Nothing, ModelingToolkitBase.System, Union{Not
hing, SciMLBase.OverrideInitData}, Union{Nothing, SciMLBase.ODENLStepData}}
(ModelingToolkitBase.GeneratedFunctionWrapper{Tuple{2, 3, true}, RuntimeGen
eratedFunctions.RuntimeGeneratedFunction{(:___mtkunknowns___, :___mtkparame
ters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag", M
ethodOfLines.var"#_RGF_ModTag", (0x75cb9290, 0x33e632ff, 0x01308cd0, 0xb0e8
d834, 0xf52bab6e), Nothing}, RuntimeGeneratedFunctions.RuntimeGeneratedFunc
tion{(:__argₛᵧₘ8385217700582483117, :___mtkunknowns___, :___mtkparameters__
_, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag", MethodO
fLines.var"#_RGF_ModTag", (0xd615f996, 0x3a4b0647, 0x27aed8e7, 0x6ff37858, 
0x96c078ab), Nothing}}(RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(
:___mtkunknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), M
ethodOfLines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x75cb929
0, 0x33e632ff, 0x01308cd0, 0xb0e8d834, 0xf52bab6e), Nothing}(nothing), Runt
imeGeneratedFunctions.RuntimeGeneratedFunction{(:__argₛᵧₘ838521770058248311
7, :___mtkunknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188)
, MethodOfLines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0xd615
f996, 0x3a4b0647, 0x27aed8e7, 0x6ff37858, 0x96c078ab), Nothing}(nothing)), 
LinearAlgebra.UniformScaling{Bool}(true), MethodOfLines.var"#generate_funct
ion_from_gridlocs##12#generate_function_from_gridlocs##13"{Vector{MethodOfL
ines.var"#generate_function_from_gridlocs##8#generate_function_from_gridloc
s##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(
Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF
_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0
xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}}}(MethodOfLines.var"#generate
_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float
64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964
805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Modeling
ToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37
cd9, 0x8fc0538e), Nothing}}[MethodOfLines.var"#generate_function_from_gridl
ocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGenerate
dFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :
t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RG
F_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), No
thing}}([0.9938441702975689], RuntimeGeneratedFunctions.RuntimeGeneratedFun
ction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.va
r"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13fa
f7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLine
s.var"#generate_function_from_gridlocs##8#generate_function_from_gridlocs##
9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Sym
bol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_Mo
dTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7
683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.9829629131445341], RuntimeGen
eratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296
"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var
"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e
), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##
8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunc
tions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x
), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_Mod
Tag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing
}}([0.9667902132486008], RuntimeGeneratedFunctions.RuntimeGeneratedFunction
{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_R
GF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7,
 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var
"#generate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Ve
ctor{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("
##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag"
, ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb768318
3, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.9455032620941839], RuntimeGenerate
dFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :
t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RG
F_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), No
thing}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##8#gen
erate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions
.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mo
delingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag",
 (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0
.919335283972712], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symb
ol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_Mod
Tag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb76
83183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#gene
rate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{F
loat64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#
5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Mode
lingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf
2d37cd9, 0x8fc0538e), Nothing}}([0.8885729807284855], RuntimeGeneratedFunct
ions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x)
, ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModT
ag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}
(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##8#generate_
function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.Runti
meGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modeling
ToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xea
ed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.85355
33905932737], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("#
#arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag",
 ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183
, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_
function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float6
4}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648
05160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingT
oolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37c
d9, 0x8fc0538e), Nothing}}([0.8146601955249188], RuntimeGeneratedFunctions.
RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mod
elingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", 
(0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(noth
ing)), MethodOfLines.var"#generate_function_from_gridlocs##8#generate_funct
ion_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGen
eratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolk
itBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af
7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.7723195175
075135], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#
5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Mode
lingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf
2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_funct
ion_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, R
untimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160
111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolki
tBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0
x8fc0538e), Nothing}}([0.7269952498697734], RuntimeGeneratedFunctions.Runti
meGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modeling
ToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xea
ed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing))
  …  MethodOfLines.var"#generate_function_from_gridlocs##8#generate_functio
n_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGener
atedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkit
Base.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7,
 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.273004750130
22657], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5
964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Model
ingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2
d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_functi
on_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, Ru
ntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601
11424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkit
Base.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x
8fc0538e), Nothing}}([0.22768048249248646], RuntimeGeneratedFunctions.Runti
meGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modeling
ToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xea
ed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing))
, MethodOfLines.var"#generate_function_from_gridlocs##8#generate_function_f
rom_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGenerate
dFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBas
e.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x
13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.185339804475081
25], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964
805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Modeling
ToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37
cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_
from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, Runti
meGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601114
24296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBas
e.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc
0538e), Nothing}}([0.1464466094067262], RuntimeGeneratedFunctions.RuntimeGe
neratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingTool
kitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8a
f7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), Me
thodOfLines.var"#generate_function_from_gridlocs##8#generate_function_from_
gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFun
ction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.va
r"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13fa
f7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.11142701927151455],
 RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051
60111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingTool
kitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9,
 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from
_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGe
neratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#596480516011142429
6"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.va
r"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538
e), Nothing}}([0.08066471602728797], RuntimeGeneratedFunctions.RuntimeGener
atedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkit
Base.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7,
 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), Metho
dOfLines.var"#generate_function_from_gridlocs##8#generate_function_from_gri
dlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFuncti
on{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#
_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b
7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.054496737905816106], R
untimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160
111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolki
tBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0
x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_g
ridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGene
ratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"
), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"
#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e)
, Nothing}}([0.03320978675139913], RuntimeGeneratedFunctions.RuntimeGenerat
edFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBa
se.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0
x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodO
fLines.var"#generate_function_from_gridlocs##8#generate_function_from_gridl
ocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction
{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_R
GF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7,
 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.017037086855465844], Run
timeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#596480516011
1424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitB
ase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8
fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_gri
dlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGenera
tedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"),
 :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_
RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), 
Nothing}}([0.00615582970243117], RuntimeGeneratedFunctions.RuntimeGenerated
Function{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase
.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x1
3faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing))]), nothing
, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, n
othing, nothing, ModelingToolkitBase.ObservedFunctionCache{ModelingToolkitB
ase.System, Nothing}(Model pdesys1:
Equations (28):
  28 standard: see equations(pdesys1)
Unknowns (28): see unknowns(pdesys1)
  (u(t))[29]
  (u(t))[28]
  (u(t))[27]
  (u(t))[26]
  ⋮
Observed (3): see observed(pdesys1), Dict{Any, Any}(), false, false, Method
OfLines, false, nothing), nothing, Model pdesys1:
Equations (28):
  28 standard: see equations(pdesys1)
Unknowns (28): see unknowns(pdesys1)
  (u(t))[29]
  (u(t))[28]
  (u(t))[27]
  (u(t))[26]
  ⋮
Observed (3): see observed(pdesys1), nothing, nothing), [0.9938441702975689
, 0.9829629131445341, 0.9667902132486008, 0.9455032620941839, 0.91933528397
2712, 0.8885729807284855, 0.8535533905932737, 0.8146601955249188, 0.7723195
175075135, 0.7269952498697734  …  0.27300475013022657, 0.22768048249248646,
 0.18533980447508125, 0.1464466094067262, 0.11142701927151455, 0.0806647160
2728797, 0.054496737905816106, 0.03320978675139913, 0.017037086855465844, 0
.00615582970243117], (0.0, 20.0), ModelingToolkitBase.MTKParameters{StaticA
rraysCore.SVector{0, Float64}, Vector{Float64}, Tuple{}, Tuple{}, Tuple{}, 
Tuple{}}(Float64[], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0  …  0
.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], (), (), (), ()), Base.Pai
rs{Symbol, Union{}, Nothing, @NamedTuple{}}(), SciMLBase.StandardODEProblem
())
 SciMLBase.ODEProblem{Vector{Float64}, Tuple{Float64, Float64}, true, Model
ingToolkitBase.MTKParameters{StaticArraysCore.SVector{0, Float64}, Vector{F
loat64}, Tuple{}, Tuple{}, Tuple{}, Tuple{}}, SciMLBase.ODEFunction{true, S
ciMLBase.AutoDespecialize, ModelingToolkitBase.GeneratedFunctionWrapper{Tup
le{2, 3, true}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(:___mtk
unknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOf
Lines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0xaa53fa61, 0x81
b011b6, 0x32921bf3, 0x5a499f3d, 0xe0edc95a), Nothing}, RuntimeGeneratedFunc
tions.RuntimeGeneratedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunknow
ns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.
var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x6b1c2fde, 0xacbf7238
, 0xb49646e3, 0x746d10bf, 0xceefd8f4), Nothing}}, LinearAlgebra.UniformScal
ing{Bool}, MethodOfLines.var"#generate_function_from_gridlocs##12#generate_
function_from_gridlocs##13"{Vector{MethodOfLines.var"#generate_function_fro
m_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeG
eneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601114242
96"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.v
ar"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc053
8e), Nothing}}}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, Nothing, Nothing, ModelingToolkitBase.ObservedFunct
ionCache{ModelingToolkitBase.System, Nothing}, Nothing, ModelingToolkitBase
.System, Union{Nothing, SciMLBase.OverrideInitData}, Union{Nothing, SciMLBa
se.ODENLStepData}}, Base.Pairs{Symbol, Union{}, Nothing, @NamedTuple{}}, Sc
iMLBase.StandardODEProblem}(SciMLBase.ODEFunction{true, SciMLBase.AutoDespe
cialize, ModelingToolkitBase.GeneratedFunctionWrapper{Tuple{2, 3, true}, Ru
ntimeGeneratedFunctions.RuntimeGeneratedFunction{(:___mtkunknowns___, :___m
tkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_Mo
dTag", MethodOfLines.var"#_RGF_ModTag", (0xaa53fa61, 0x81b011b6, 0x32921bf3
, 0x5a499f3d, 0xe0edc95a), Nothing}, RuntimeGeneratedFunctions.RuntimeGener
atedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunknowns___, :___mtkpara
meters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag",
 MethodOfLines.var"#_RGF_ModTag", (0x6b1c2fde, 0xacbf7238, 0xb49646e3, 0x74
6d10bf, 0xceefd8f4), Nothing}}, LinearAlgebra.UniformScaling{Bool}, MethodO
fLines.var"#generate_function_from_gridlocs##12#generate_function_from_grid
locs##13"{Vector{MethodOfLines.var"#generate_function_from_gridlocs##8#gene
rate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.
RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mod
elingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", 
(0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}}}, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, ModelingToolkitBase.ObservedFunctionCache{ModelingT
oolkitBase.System, Nothing}, Nothing, ModelingToolkitBase.System, Union{Not
hing, SciMLBase.OverrideInitData}, Union{Nothing, SciMLBase.ODENLStepData}}
(ModelingToolkitBase.GeneratedFunctionWrapper{Tuple{2, 3, true}, RuntimeGen
eratedFunctions.RuntimeGeneratedFunction{(:___mtkunknowns___, :___mtkparame
ters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag", M
ethodOfLines.var"#_RGF_ModTag", (0xaa53fa61, 0x81b011b6, 0x32921bf3, 0x5a49
9f3d, 0xe0edc95a), Nothing}, RuntimeGeneratedFunctions.RuntimeGeneratedFunc
tion{(:__argₛᵧₘ8385217700582483117, :___mtkunknowns___, :___mtkparameters__
_, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag", MethodO
fLines.var"#_RGF_ModTag", (0x6b1c2fde, 0xacbf7238, 0xb49646e3, 0x746d10bf, 
0xceefd8f4), Nothing}}(RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(
:___mtkunknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), M
ethodOfLines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0xaa53fa6
1, 0x81b011b6, 0x32921bf3, 0x5a499f3d, 0xe0edc95a), Nothing}(nothing), Runt
imeGeneratedFunctions.RuntimeGeneratedFunction{(:__argₛᵧₘ838521770058248311
7, :___mtkunknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188)
, MethodOfLines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x6b1c
2fde, 0xacbf7238, 0xb49646e3, 0x746d10bf, 0xceefd8f4), Nothing}(nothing)), 
LinearAlgebra.UniformScaling{Bool}(true), MethodOfLines.var"#generate_funct
ion_from_gridlocs##12#generate_function_from_gridlocs##13"{Vector{MethodOfL
ines.var"#generate_function_from_gridlocs##8#generate_function_from_gridloc
s##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(
Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF
_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0
xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}}}(MethodOfLines.var"#generate
_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float
64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964
805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Modeling
ToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37
cd9, 0x8fc0538e), Nothing}}[MethodOfLines.var"#generate_function_from_gridl
ocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGenerate
dFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :
t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RG
F_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), No
thing}}([0.9967066306353816], RuntimeGeneratedFunctions.RuntimeGeneratedFun
ction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.va
r"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13fa
f7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLine
s.var"#generate_function_from_gridlocs##8#generate_function_from_gridlocs##
9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Sym
bol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_Mo
dTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7
683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.9875941287651873], RuntimeGen
eratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296
"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var
"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e
), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##
8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunc
tions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x
), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_Mod
Tag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing
}}([0.9731316780840036], RuntimeGeneratedFunctions.RuntimeGeneratedFunction
{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_R
GF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7,
 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var
"#generate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Ve
ctor{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("
##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag"
, ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb768318
3, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.9531221910657036], RuntimeGenerate
dFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :
t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RG
F_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), No
thing}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##8#gen
erate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions
.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mo
delingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag",
 (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0
.9278002606507284], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Sym
bol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_Mo
dTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7
683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#gen
erate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{
Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg
#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Mod
elingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0x
f2d37cd9, 0x8fc0538e), Nothing}}([0.8974627633211318], RuntimeGeneratedFunc
tions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x
), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_Mod
Tag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing
}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##8#generate
_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.Runt
imeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modelin
gToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xe
aed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.8624
65378495265], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("#
#arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag",
 ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183
, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_
function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float6
4}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648
05160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingT
oolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37c
d9, 0x8fc0538e), Nothing}}([0.8232184185117971], RuntimeGeneratedFunctions.
RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mod
elingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", 
(0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(noth
ing)), MethodOfLines.var"#generate_function_from_gridlocs##8#generate_funct
ion_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGen
eratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolk
itBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af
7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.7801820180
926968], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#
5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Mode
lingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf
2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_funct
ion_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, R
untimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160
111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolki
tBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0
x8fc0538e), Nothing}}([0.7338607396843215], RuntimeGeneratedFunctions.Runti
meGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modeling
ToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xea
ed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing))
  …  MethodOfLines.var"#generate_function_from_gridlocs##8#generate_functio
n_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGener
atedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkit
Base.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7,
 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.266139260315
67836], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5
964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Model
ingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2
d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_functi
on_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, Ru
ntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601
11424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkit
Base.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x
8fc0538e), Nothing}}([0.21981798190730328], RuntimeGeneratedFunctions.Runti
meGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modeling
ToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xea
ed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing))
, MethodOfLines.var"#generate_function_from_gridlocs##8#generate_function_f
rom_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGenerate
dFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBas
e.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x
13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.176781581488202
86], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964
805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Modeling
ToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37
cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_
from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, Runti
meGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601114
24296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBas
e.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc
0538e), Nothing}}([0.13753462150473503], RuntimeGeneratedFunctions.RuntimeG
eneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToo
lkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8
af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), M
ethodOfLines.var"#generate_function_from_gridlocs##8#generate_function_from
_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFu
nction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.v
ar"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13f
af7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.10253723667886827]
, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805
160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToo
lkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9
, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_fro
m_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeG
eneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601114242
96"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.v
ar"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc053
8e), Nothing}}([0.07219973934927165], RuntimeGeneratedFunctions.RuntimeGene
ratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolki
tBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7
, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), Meth
odOfLines.var"#generate_function_from_gridlocs##8#generate_function_from_gr
idlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunct
ion{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"
#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7
b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.04687780893429641], R
untimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160
111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolki
tBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0
x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_g
ridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGene
ratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"
), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"
#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e)
, Nothing}}([0.02686832191599639], RuntimeGeneratedFunctions.RuntimeGenerat
edFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBa
se.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0
x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodO
fLines.var"#generate_function_from_gridlocs##8#generate_function_from_gridl
ocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction
{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_R
GF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7,
 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.01240587123481271], Runt
imeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111
424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBa
se.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8f
c0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_grid
locs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGenerat
edFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), 
:t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_R
GF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), N
othing}}([0.0032933693646184647], RuntimeGeneratedFunctions.RuntimeGenerate
dFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBas
e.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x
13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing))]), nothin
g, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, 
nothing, nothing, ModelingToolkitBase.ObservedFunctionCache{ModelingToolkit
Base.System, Nothing}(Model pdesys1:
Equations (28):
  28 standard: see equations(pdesys1)
Unknowns (28): see unknowns(pdesys1)
  (u(t))[29]
  (u(t))[28]
  (u(t))[27]
  (u(t))[26]
  ⋮
Observed (3): see observed(pdesys1), Dict{Any, Any}(), false, false, Method
OfLines, false, nothing), nothing, Model pdesys1:
Equations (28):
  28 standard: see equations(pdesys1)
Unknowns (28): see unknowns(pdesys1)
  (u(t))[29]
  (u(t))[28]
  (u(t))[27]
  (u(t))[26]
  ⋮
Observed (3): see observed(pdesys1), nothing, nothing), [0.9967066306353816
, 0.9875941287651873, 0.9731316780840036, 0.9531221910657036, 0.92780026065
07284, 0.8974627633211318, 0.862465378495265, 0.8232184185117971, 0.7801820
180926968, 0.7338607396843215  …  0.26613926031567836, 0.21981798190730328,
 0.17678158148820286, 0.13753462150473503, 0.10253723667886827, 0.072199739
34927165, 0.04687780893429641, 0.02686832191599639, 0.01240587123481271, 0.
0032933693646184647], (0.0, 20.0), ModelingToolkitBase.MTKParameters{Static
ArraysCore.SVector{0, Float64}, Vector{Float64}, Tuple{}, Tuple{}, Tuple{},
 Tuple{}}(Float64[], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0  …  
0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], (), (), (), ()), Base.Pa
irs{Symbol, Union{}, Nothing, @NamedTuple{}}(), SciMLBase.StandardODEProble
m())
 SciMLBase.ODEProblem{Vector{Float64}, Tuple{Float64, Float64}, true, Model
ingToolkitBase.MTKParameters{StaticArraysCore.SVector{0, Float64}, Vector{F
loat64}, Tuple{}, Tuple{}, Tuple{}, Tuple{}}, SciMLBase.ODEFunction{true, S
ciMLBase.AutoDespecialize, ModelingToolkitBase.GeneratedFunctionWrapper{Tup
le{2, 3, true}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(:___mtk
unknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOf
Lines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0xc5e9e805, 0x99
44bebc, 0x9a43842c, 0x63d02ea3, 0x8c16ad89), Nothing}, RuntimeGeneratedFunc
tions.RuntimeGeneratedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunknow
ns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.
var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0xef85e219, 0x9ba3fcb7
, 0xea3de7eb, 0x1eb722e5, 0x1b40ba6f), Nothing}}, LinearAlgebra.UniformScal
ing{Bool}, MethodOfLines.var"#generate_function_from_gridlocs##12#generate_
function_from_gridlocs##13"{Vector{MethodOfLines.var"#generate_function_fro
m_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeG
eneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601114242
96"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.v
ar"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc053
8e), Nothing}}}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, Nothing, Nothing, ModelingToolkitBase.ObservedFunct
ionCache{ModelingToolkitBase.System, Nothing}, Nothing, ModelingToolkitBase
.System, Union{Nothing, SciMLBase.OverrideInitData}, Union{Nothing, SciMLBa
se.ODENLStepData}}, Base.Pairs{Symbol, Union{}, Nothing, @NamedTuple{}}, Sc
iMLBase.StandardODEProblem}(SciMLBase.ODEFunction{true, SciMLBase.AutoDespe
cialize, ModelingToolkitBase.GeneratedFunctionWrapper{Tuple{2, 3, true}, Ru
ntimeGeneratedFunctions.RuntimeGeneratedFunction{(:___mtkunknowns___, :___m
tkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_Mo
dTag", MethodOfLines.var"#_RGF_ModTag", (0xc5e9e805, 0x9944bebc, 0x9a43842c
, 0x63d02ea3, 0x8c16ad89), Nothing}, RuntimeGeneratedFunctions.RuntimeGener
atedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunknowns___, :___mtkpara
meters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag",
 MethodOfLines.var"#_RGF_ModTag", (0xef85e219, 0x9ba3fcb7, 0xea3de7eb, 0x1e
b722e5, 0x1b40ba6f), Nothing}}, LinearAlgebra.UniformScaling{Bool}, MethodO
fLines.var"#generate_function_from_gridlocs##12#generate_function_from_grid
locs##13"{Vector{MethodOfLines.var"#generate_function_from_gridlocs##8#gene
rate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.
RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mod
elingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", 
(0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}}}, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, ModelingToolkitBase.ObservedFunctionCache{ModelingT
oolkitBase.System, Nothing}, Nothing, ModelingToolkitBase.System, Union{Not
hing, SciMLBase.OverrideInitData}, Union{Nothing, SciMLBase.ODENLStepData}}
(ModelingToolkitBase.GeneratedFunctionWrapper{Tuple{2, 3, true}, RuntimeGen
eratedFunctions.RuntimeGeneratedFunction{(:___mtkunknowns___, :___mtkparame
ters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag", M
ethodOfLines.var"#_RGF_ModTag", (0xc5e9e805, 0x9944bebc, 0x9a43842c, 0x63d0
2ea3, 0x8c16ad89), Nothing}, RuntimeGeneratedFunctions.RuntimeGeneratedFunc
tion{(:__argₛᵧₘ8385217700582483117, :___mtkunknowns___, :___mtkparameters__
_, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag", MethodO
fLines.var"#_RGF_ModTag", (0xef85e219, 0x9ba3fcb7, 0xea3de7eb, 0x1eb722e5, 
0x1b40ba6f), Nothing}}(RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(
:___mtkunknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), M
ethodOfLines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0xc5e9e80
5, 0x9944bebc, 0x9a43842c, 0x63d02ea3, 0x8c16ad89), Nothing}(nothing), Runt
imeGeneratedFunctions.RuntimeGeneratedFunction{(:__argₛᵧₘ838521770058248311
7, :___mtkunknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188)
, MethodOfLines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0xef85
e219, 0x9ba3fcb7, 0xea3de7eb, 0x1eb722e5, 0x1b40ba6f), Nothing}(nothing)), 
LinearAlgebra.UniformScaling{Bool}(true), MethodOfLines.var"#generate_funct
ion_from_gridlocs##12#generate_function_from_gridlocs##13"{Vector{MethodOfL
ines.var"#generate_function_from_gridlocs##8#generate_function_from_gridloc
s##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(
Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF
_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0
xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}}}(MethodOfLines.var"#generate
_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float
64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964
805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Modeling
ToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37
cd9, 0x8fc0538e), Nothing}}[MethodOfLines.var"#generate_function_from_gridl
ocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGenerate
dFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :
t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RG
F_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), No
thing}}([0.9655172413793104], RuntimeGeneratedFunctions.RuntimeGeneratedFun
ction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.va
r"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13fa
f7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLine
s.var"#generate_function_from_gridlocs##8#generate_function_from_gridlocs##
9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Sym
bol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_Mo
dTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7
683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.9310344827586207], RuntimeGen
eratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296
"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var
"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e
), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##
8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunc
tions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x
), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_Mod
Tag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing
}}([0.896551724137931], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{
(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RG
F_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 
0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"
#generate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vec
tor{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("#
#arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag",
 ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183
, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.8620689655172413], RuntimeGenerated
Functions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t
, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF
_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Not
hing}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##8#gene
rate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.
RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mod
elingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", 
(0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.
8275862068965517], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symb
ol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_Mod
Tag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb76
83183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#gene
rate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{F
loat64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#
5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Mode
lingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf
2d37cd9, 0x8fc0538e), Nothing}}([0.7931034482758621], RuntimeGeneratedFunct
ions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x)
, ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModT
ag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}
(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##8#generate_
function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.Runti
meGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modeling
ToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xea
ed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.75862
06896551724], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("#
#arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag",
 ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183
, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_
function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float6
4}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648
05160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingT
oolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37c
d9, 0x8fc0538e), Nothing}}([0.7241379310344828], RuntimeGeneratedFunctions.
RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mod
elingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", 
(0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(noth
ing)), MethodOfLines.var"#generate_function_from_gridlocs##8#generate_funct
ion_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGen
eratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolk
itBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af
7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.6896551724
137931], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#
5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Mode
lingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf
2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_funct
ion_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, R
untimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160
111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolki
tBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0
x8fc0538e), Nothing}}([0.6551724137931034], RuntimeGeneratedFunctions.Runti
meGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modeling
ToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xea
ed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing))
  …  MethodOfLines.var"#generate_function_from_gridlocs##8#generate_functio
n_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGener
atedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkit
Base.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7,
 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.344827586206
8966], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59
64805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Modeli
ngToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d
37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_functio
n_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, Run
timeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#596480516011
1424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitB
ase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8
fc0538e), Nothing}}([0.3103448275862069], RuntimeGeneratedFunctions.Runtime
GeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingTo
olkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed
8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), 
MethodOfLines.var"#generate_function_from_gridlocs##8#generate_function_fro
m_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedF
unction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.
var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13
faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.27586206896551724
], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#596480
5160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingTo
olkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd
9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_fr
om_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, Runtime
GeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424
296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.
var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc05
38e), Nothing}}([0.2413793103448276], RuntimeGeneratedFunctions.RuntimeGene
ratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolki
tBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7
, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), Meth
odOfLines.var"#generate_function_from_gridlocs##8#generate_function_from_gr
idlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunct
ion{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"
#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7
b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.20689655172413793], R
untimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160
111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolki
tBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0
x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_g
ridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGene
ratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"
), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"
#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e)
, Nothing}}([0.1724137931034483], RuntimeGeneratedFunctions.RuntimeGenerate
dFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBas
e.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x
13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOf
Lines.var"#generate_function_from_gridlocs##8#generate_function_from_gridlo
cs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{
(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RG
F_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 
0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.13793103448275862], Runti
meGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601114
24296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBas
e.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc
0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_gridl
ocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGenerate
dFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :
t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RG
F_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), No
thing}}([0.10344827586206896], RuntimeGeneratedFunctions.RuntimeGeneratedFu
nction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.v
ar"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13f
af7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLin
es.var"#generate_function_from_gridlocs##8#generate_function_from_gridlocs#
#9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Sy
mbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_M
odTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb
7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.06896551724137931], RuntimeG
eneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601114242
96"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.v
ar"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc053
8e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs
##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFu
nctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, 
:x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_M
odTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothi
ng}}([0.034482758620689655], RuntimeGeneratedFunctions.RuntimeGeneratedFunc
tion{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var
"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf
7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing))]), nothing, no
thing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothi
ng, nothing, ModelingToolkitBase.ObservedFunctionCache{ModelingToolkitBase.
System, Nothing}(Model pdesys1:
Equations (28):
  28 standard: see equations(pdesys1)
Unknowns (28): see unknowns(pdesys1)
  (u(t))[29]
  (u(t))[28]
  (u(t))[27]
  (u(t))[26]
  ⋮
Observed (3): see observed(pdesys1), Dict{Any, Any}(), false, false, Method
OfLines, false, nothing), nothing, Model pdesys1:
Equations (28):
  28 standard: see equations(pdesys1)
Unknowns (28): see unknowns(pdesys1)
  (u(t))[29]
  (u(t))[28]
  (u(t))[27]
  (u(t))[26]
  ⋮
Observed (3): see observed(pdesys1), nothing, nothing), [0.9655172413793104
, 0.9310344827586207, 0.896551724137931, 0.8620689655172413, 0.827586206896
5517, 0.7931034482758621, 0.7586206896551724, 0.7241379310344828, 0.6896551
724137931, 0.6551724137931034  …  0.3448275862068966, 0.3103448275862069, 0
.27586206896551724, 0.2413793103448276, 0.20689655172413793, 0.172413793103
4483, 0.13793103448275862, 0.10344827586206896, 0.06896551724137931, 0.0344
82758620689655], (0.0, 20.0), ModelingToolkitBase.MTKParameters{StaticArray
sCore.SVector{0, Float64}, Vector{Float64}, Tuple{}, Tuple{}, Tuple{}, Tupl
e{}}(Float64[], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0  …  0.0, 
0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], (), (), (), ()), Base.Pairs{S
ymbol, Union{}, Nothing, @NamedTuple{}}(), SciMLBase.StandardODEProblem())
 SciMLBase.ODEProblem{Vector{Float64}, Tuple{Float64, Float64}, true, Model
ingToolkitBase.MTKParameters{StaticArraysCore.SVector{0, Float64}, Vector{F
loat64}, Tuple{}, Tuple{}, Tuple{}, Tuple{}}, SciMLBase.ODEFunction{true, S
ciMLBase.AutoDespecialize, ModelingToolkitBase.GeneratedFunctionWrapper{Tup
le{2, 3, true}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(:___mtk
unknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOf
Lines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x9ad25a19, 0x5d
116793, 0x3752c99b, 0x37eaafbf, 0x3a7e4523), Nothing}, RuntimeGeneratedFunc
tions.RuntimeGeneratedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunknow
ns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.
var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x538ee1dd, 0x5fbd1860
, 0x21bdd340, 0x982dede9, 0x39887419), Nothing}}, LinearAlgebra.Diagonal{Fl
oat64, Vector{Float64}}, MethodOfLines.var"#generate_function_from_gridlocs
##12#generate_function_from_gridlocs##13"{Vector{MethodOfLines.var"#generat
e_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Floa
t64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#596
4805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Modelin
gToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d3
7cd9, 0x8fc0538e), Nothing}}}}, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, ModelingToolkitBase
.ObservedFunctionCache{ModelingToolkitBase.System, Nothing}, Nothing, Model
ingToolkitBase.System, Union{Nothing, SciMLBase.OverrideInitData}, Union{No
thing, SciMLBase.ODENLStepData}}, Base.Pairs{Symbol, Union{}, Nothing, @Nam
edTuple{}}, SciMLBase.StandardODEProblem}(SciMLBase.ODEFunction{true, SciML
Base.AutoDespecialize, ModelingToolkitBase.GeneratedFunctionWrapper{Tuple{2
, 3, true}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(:___mtkunkn
owns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLine
s.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x9ad25a19, 0x5d1167
93, 0x3752c99b, 0x37eaafbf, 0x3a7e4523), Nothing}, RuntimeGeneratedFunction
s.RuntimeGeneratedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunknowns__
_, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"
#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x538ee1dd, 0x5fbd1860, 0x
21bdd340, 0x982dede9, 0x39887419), Nothing}}, LinearAlgebra.Diagonal{Float6
4, Vector{Float64}}, MethodOfLines.var"#generate_function_from_gridlocs##12
#generate_function_from_gridlocs##13"{Vector{MethodOfLines.var"#generate_fu
nction_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}
, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805
160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToo
lkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9
, 0x8fc0538e), Nothing}}}}, Nothing, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, Nothing, Nothing, Nothing, Nothing, ModelingToolkitBase.Obs
ervedFunctionCache{ModelingToolkitBase.System, Nothing}, Nothing, ModelingT
oolkitBase.System, Union{Nothing, SciMLBase.OverrideInitData}, Union{Nothin
g, SciMLBase.ODENLStepData}}(ModelingToolkitBase.GeneratedFunctionWrapper{T
uple{2, 3, true}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(:___m
tkunknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), Method
OfLines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x9ad25a19, 0x
5d116793, 0x3752c99b, 0x37eaafbf, 0x3a7e4523), Nothing}, RuntimeGeneratedFu
nctions.RuntimeGeneratedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunkn
owns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLine
s.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x538ee1dd, 0x5fbd18
60, 0x21bdd340, 0x982dede9, 0x39887419), Nothing}}(RuntimeGeneratedFunction
s.RuntimeGeneratedFunction{(:___mtkunknowns___, :___mtkparameters___, :__ar
gₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag", MethodOfLines.v
ar"#_RGF_ModTag", (0x9ad25a19, 0x5d116793, 0x3752c99b, 0x37eaafbf, 0x3a7e45
23), Nothing}(nothing), RuntimeGeneratedFunctions.RuntimeGeneratedFunction{
(:__argₛᵧₘ8385217700582483117, :___mtkunknowns___, :___mtkparameters___, :_
_argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag", MethodOfLine
s.var"#_RGF_ModTag", (0x538ee1dd, 0x5fbd1860, 0x21bdd340, 0x982dede9, 0x398
87419), Nothing}(nothing)), Diagonal([1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.
0, 1.0, 1.0  …  1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]), MethodO
fLines.var"#generate_function_from_gridlocs##12#generate_function_from_grid
locs##13"{Vector{MethodOfLines.var"#generate_function_from_gridlocs##8#gene
rate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.
RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mod
elingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", 
(0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}}}(M
ethodOfLines.var"#generate_function_from_gridlocs##8#generate_function_from
_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFu
nction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.v
ar"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13f
af7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}[MethodOfLines.var"#ge
nerate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector
{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##ar
g#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Mo
delingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0
xf2d37cd9, 0x8fc0538e), Nothing}}([0.9482758620689655], RuntimeGeneratedFun
ctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :
x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_Mo
dTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothin
g}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##8#generat
e_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.Run
timeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modeli
ngToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0x
eaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.913
7931034482759], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol(
"##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag
", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb76831
83, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generat
e_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Floa
t64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#596
4805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Modelin
gToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d3
7cd9, 0x8fc0538e), Nothing}}([0.8793103448275862], RuntimeGeneratedFunction
s.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), M
odelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag"
, (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(no
thing)), MethodOfLines.var"#generate_function_from_gridlocs##8#generate_fun
ction_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeG
eneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToo
lkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8
af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.84482758
62068966], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##ar
g#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Mo
delingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0
xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_fun
ction_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64},
 RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051
60111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingTool
kitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9,
 0x8fc0538e), Nothing}}([0.9827586206896551], RuntimeGeneratedFunctions.Run
timeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modeli
ngToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0x
eaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing
)), MethodOfLines.var"#generate_function_from_gridlocs##8#generate_function
_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGenera
tedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitB
ase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 
0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.8103448275862
069], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#596
4805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Modelin
gToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d3
7cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function
_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, Runt
imeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111
424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBa
se.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8f
c0538e), Nothing}}([0.7758620689655172], RuntimeGeneratedFunctions.RuntimeG
eneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToo
lkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8
af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), M
ethodOfLines.var"#generate_function_from_gridlocs##8#generate_function_from
_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFu
nction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.v
ar"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13f
af7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.7413793103448276],
 RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051
60111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingTool
kitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9,
 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from
_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGe
neratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#596480516011142429
6"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.va
r"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538
e), Nothing}}([0.7068965517241379], RuntimeGeneratedFunctions.RuntimeGenera
tedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitB
ase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 
0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), Method
OfLines.var"#generate_function_from_gridlocs##8#generate_function_from_grid
locs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunctio
n{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_
RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7
, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.6724137931034483], Runt
imeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111
424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBa
se.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8f
c0538e), Nothing}(nothing))  …  MethodOfLines.var"#generate_function_from_g
ridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGene
ratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"
), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"
#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e)
, Nothing}}([0.3275862068965517], RuntimeGeneratedFunctions.RuntimeGenerate
dFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBas
e.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x
13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOf
Lines.var"#generate_function_from_gridlocs##8#generate_function_from_gridlo
cs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{
(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RG
F_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 
0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.29310344827586204], Runti
meGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601114
24296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBas
e.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc
0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_gridl
ocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGenerate
dFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :
t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RG
F_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), No
thing}}([0.25862068965517243], RuntimeGeneratedFunctions.RuntimeGeneratedFu
nction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.v
ar"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13f
af7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLin
es.var"#generate_function_from_gridlocs##8#generate_function_from_gridlocs#
#9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Sy
mbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_M
odTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb
7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.22413793103448276], RuntimeG
eneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601114242
96"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.v
ar"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc053
8e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs
##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFu
nctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, 
:x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_M
odTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothi
ng}}([0.1896551724137931], RuntimeGeneratedFunctions.RuntimeGeneratedFuncti
on{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#
_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b
7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.v
ar"#generate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{
Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol
("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTa
g", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683
183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.15517241379310345], RuntimeGener
atedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296")
, :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#
_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e),
 Nothing}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##8#
generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFuncti
ons.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x),
 ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTa
g", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}
([0.1206896551724138], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(
Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF
_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0
xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#
generate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vect
or{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##
arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", 
ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183,
 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.08620689655172414], RuntimeGenerated
Functions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t
, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF
_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Not
hing}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##8#gene
rate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.
RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mod
elingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", 
(0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.
05172413793103448], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Sym
bol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_Mo
dTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7
683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#gen
erate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{
Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg
#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Mod
elingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0x
f2d37cd9, 0x8fc0538e), Nothing}}([-0.017241379310344827], RuntimeGeneratedF
unctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t,
 :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_
ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Noth
ing}(nothing))]), nothing, nothing, nothing, nothing, nothing, nothing, not
hing, nothing, nothing, nothing, nothing, ModelingToolkitBase.ObservedFunct
ionCache{ModelingToolkitBase.System, Nothing}(Model pdesys1:
Equations (29):
  29 standard: see equations(pdesys1)
Unknowns (29): see unknowns(pdesys1)
  (u(t))[29]
  (u(t))[28]
  (u(t))[27]
  (u(t))[26]
  ⋮
Observed (3): see observed(pdesys1), Dict{Any, Any}(), false, false, Method
OfLines, false, nothing), nothing, Model pdesys1:
Equations (29):
  29 standard: see equations(pdesys1)
Unknowns (29): see unknowns(pdesys1)
  (u(t))[29]
  (u(t))[28]
  (u(t))[27]
  (u(t))[26]
  ⋮
Observed (3): see observed(pdesys1), nothing, nothing), [0.9482758620689655
, 0.9137931034482759, 0.8793103448275862, 0.8448275862068966, 0.98275862068
9655, 0.8103448275862069, 0.7758620689655172, 0.7413793103448276, 0.7068965
517241379, 0.6724137931034483  …  0.3275862068965517, 0.29310344827586204, 
0.25862068965517243, 0.22413793103448276, 0.1896551724137931, 0.15517241379
310345, 0.1206896551724138, 0.08620689655172414, 0.05172413793103448, -0.01
7241379310344807], (0.0, 20.0), ModelingToolkitBase.MTKParameters{StaticArr
aysCore.SVector{0, Float64}, Vector{Float64}, Tuple{}, Tuple{}, Tuple{}, Tu
ple{}}(Float64[], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0  …  0.0
, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], (), (), (), ()), Base.Pairs
{Symbol, Union{}, Nothing, @NamedTuple{}}(), SciMLBase.StandardODEProblem()
)
```





## Work-Precision Plot for Burgers Equation, Dirichlet BCs

```julia
dummy_appxsol = [nothing for i in 1:length(probs1)]
abstols = 1.0 ./ 10.0 .^ (5:8)
reltols = 1.0 ./ 10.0 .^ (1:4);
setups = [Dict(:alg => solver, :prob_choice => 1),
    Dict(:alg => solver, :prob_choice => 2),
    Dict(:alg => solver, :prob_choice => 3),
    Dict(:alg => solver, :prob_choice => 4),
    Dict(:alg => solver, :prob_choice => 5),
    Dict(:alg => solver, :prob_choice => 6)]
names = ["Uniform Upwind, center_align", "Uniform Upwind, edge_align",
    "Nonuniform Upwind, center_align",
    "Nonuniform Upwind, edge_align", "WENO, center_align", "WENO, edge_align"];

wp = WorkPrecisionSet(probs1, abstols, reltols, setups; names = names,
    save_everystep = false, appxsol = dummy_appxsol, maxiters = Int(1e5),
    numruns = 10, wrap = Val(false))
plot(wp)
```

![](figures/MOL_fdm_8_1.png)

```julia
wp_verdict(wp)
```

```
Summary computed from the final errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: WENO, center_align (2.14e-6) < Nonuniform Upwind, center_align (2.63e-6) ≈ Uniform Upwind, center_align (2.79e-6) ≈ Uniform Upwind, edge_align (2.84e-6) ≈ Nonuniform Upwind, edge_align (3.08e-6) < WENO, edge_align (4.67e-6)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    WENO, center_align: 1 of 4 usable runs: 2.14e-6 (0.00102 s)
    Nonuniform Upwind, center_align: 4 of 4 usable runs: 2.63e-6 (0.00019 s), 3.01e-5 (0.000145 s), 0.000114 (0.000122 s), 0.000477 (8.6e-5 s)
    Uniform Upwind, center_align: 4 of 4 usable runs: 2.79e-6 (0.000184 s), 2.95e-5 (0.000145 s), 0.000115 (0.000117 s), 0.000472 (8.29e-5 s)
    Uniform Upwind, edge_align: 4 of 4 usable runs: 2.84e-6 (0.00018 s), 2.96e-5 (0.000149 s), 0.000115 (0.000121 s), 0.000473 (8.62e-5 s)
    Nonuniform Upwind, edge_align: 4 of 4 usable runs: 3.08e-6 (0.000192 s), 3.05e-5 (0.000143 s), 0.000113 (0.000117 s), 0.000482 (8.15e-5 s)
    WENO, edge_align: 1 of 4 usable runs: 0.000106 (0.000147 s)
```





Here are the problems for pdesys2:

```julia
probupwind1 = discretize(pdesys2, discupwind1; analytic = pdesys2.analytic_func)
probupwind2 = discretize(pdesys2, discupwind2; analytic = pdesys2.analytic_func)

probweno1 = discretize(pdesys2, discweno1; analytic = pdesys2.analytic_func)
probweno2 = discretize(pdesys2, discweno2; analytic = pdesys2.analytic_func)

probnu1 = discretize(pdesys2, discnu1; analytic = pdesys2.analytic_func)
probnu2 = discretize(pdesys2, discnu2; analytic = pdesys2.analytic_func)

probs2 = [probupwind1, probupwind2, probnu1, probnu2, probweno1, probweno2]
```

```
6-element Vector{SciMLBase.ODEProblem{Vector{Float64}, Tuple{Float64, Float
64}, true, ModelingToolkitBase.MTKParameters{StaticArraysCore.SVector{0, Fl
oat64}, Vector{Float64}, Tuple{}, Tuple{}, Tuple{}, Tuple{}}, F, Base.Pairs
{Symbol, Union{}, Nothing, @NamedTuple{}}, SciMLBase.StandardODEProblem} wh
ere F}:
 SciMLBase.ODEProblem{Vector{Float64}, Tuple{Float64, Float64}, true, Model
ingToolkitBase.MTKParameters{StaticArraysCore.SVector{0, Float64}, Vector{F
loat64}, Tuple{}, Tuple{}, Tuple{}, Tuple{}}, SciMLBase.ODEFunction{true, S
ciMLBase.AutoDespecialize, ModelingToolkitBase.GeneratedFunctionWrapper{Tup
le{2, 3, true}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(:___mtk
unknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOf
Lines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x1cc49107, 0xf7
a9c42c, 0x90e22d65, 0xbabdbd94, 0x87f8ac5d), Nothing}, RuntimeGeneratedFunc
tions.RuntimeGeneratedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunknow
ns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.
var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x74435a2f, 0x1bcfcaaa
, 0x8f47334f, 0x668ad998, 0x3cac5d24), Nothing}}, LinearAlgebra.UniformScal
ing{Bool}, MethodOfLines.var"#generate_function_from_gridlocs##12#generate_
function_from_gridlocs##13"{Vector{MethodOfLines.var"#generate_function_fro
m_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeG
eneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601114242
96"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.v
ar"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc053
8e), Nothing}}}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, Nothing, Nothing, ModelingToolkitBase.ObservedFunct
ionCache{ModelingToolkitBase.System, Nothing}, Nothing, ModelingToolkitBase
.System, Union{Nothing, SciMLBase.OverrideInitData}, Union{Nothing, SciMLBa
se.ODENLStepData}}, Base.Pairs{Symbol, Union{}, Nothing, @NamedTuple{}}, Sc
iMLBase.StandardODEProblem}(SciMLBase.ODEFunction{true, SciMLBase.AutoDespe
cialize, ModelingToolkitBase.GeneratedFunctionWrapper{Tuple{2, 3, true}, Ru
ntimeGeneratedFunctions.RuntimeGeneratedFunction{(:___mtkunknowns___, :___m
tkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_Mo
dTag", MethodOfLines.var"#_RGF_ModTag", (0x1cc49107, 0xf7a9c42c, 0x90e22d65
, 0xbabdbd94, 0x87f8ac5d), Nothing}, RuntimeGeneratedFunctions.RuntimeGener
atedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunknowns___, :___mtkpara
meters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag",
 MethodOfLines.var"#_RGF_ModTag", (0x74435a2f, 0x1bcfcaaa, 0x8f47334f, 0x66
8ad998, 0x3cac5d24), Nothing}}, LinearAlgebra.UniformScaling{Bool}, MethodO
fLines.var"#generate_function_from_gridlocs##12#generate_function_from_grid
locs##13"{Vector{MethodOfLines.var"#generate_function_from_gridlocs##8#gene
rate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.
RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mod
elingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", 
(0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}}}, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, ModelingToolkitBase.ObservedFunctionCache{ModelingT
oolkitBase.System, Nothing}, Nothing, ModelingToolkitBase.System, Union{Not
hing, SciMLBase.OverrideInitData}, Union{Nothing, SciMLBase.ODENLStepData}}
(ModelingToolkitBase.GeneratedFunctionWrapper{Tuple{2, 3, true}, RuntimeGen
eratedFunctions.RuntimeGeneratedFunction{(:___mtkunknowns___, :___mtkparame
ters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag", M
ethodOfLines.var"#_RGF_ModTag", (0x1cc49107, 0xf7a9c42c, 0x90e22d65, 0xbabd
bd94, 0x87f8ac5d), Nothing}, RuntimeGeneratedFunctions.RuntimeGeneratedFunc
tion{(:__argₛᵧₘ8385217700582483117, :___mtkunknowns___, :___mtkparameters__
_, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag", MethodO
fLines.var"#_RGF_ModTag", (0x74435a2f, 0x1bcfcaaa, 0x8f47334f, 0x668ad998, 
0x3cac5d24), Nothing}}(RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(
:___mtkunknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), M
ethodOfLines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x1cc4910
7, 0xf7a9c42c, 0x90e22d65, 0xbabdbd94, 0x87f8ac5d), Nothing}(nothing), Runt
imeGeneratedFunctions.RuntimeGeneratedFunction{(:__argₛᵧₘ838521770058248311
7, :___mtkunknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188)
, MethodOfLines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x7443
5a2f, 0x1bcfcaaa, 0x8f47334f, 0x668ad998, 0x3cac5d24), Nothing}(nothing)), 
LinearAlgebra.UniformScaling{Bool}(true), MethodOfLines.var"#generate_funct
ion_from_gridlocs##12#generate_function_from_gridlocs##13"{Vector{MethodOfL
ines.var"#generate_function_from_gridlocs##8#generate_function_from_gridloc
s##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(
Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF
_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0
xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}}}(MethodOfLines.var"#generate
_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float
64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964
805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Modeling
ToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37
cd9, 0x8fc0538e), Nothing}}[MethodOfLines.var"#generate_function_from_gridl
ocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGenerate
dFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :
t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RG
F_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), No
thing}}([0.9655172413793104], RuntimeGeneratedFunctions.RuntimeGeneratedFun
ction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.va
r"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13fa
f7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLine
s.var"#generate_function_from_gridlocs##8#generate_function_from_gridlocs##
9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Sym
bol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_Mo
dTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7
683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.9310344827586207], RuntimeGen
eratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296
"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var
"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e
), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##
8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunc
tions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x
), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_Mod
Tag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing
}}([0.896551724137931], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{
(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RG
F_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 
0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"
#generate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vec
tor{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("#
#arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag",
 ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183
, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.8620689655172413], RuntimeGenerated
Functions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t
, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF
_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Not
hing}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##8#gene
rate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.
RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mod
elingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", 
(0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.
8275862068965517], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symb
ol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_Mod
Tag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb76
83183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#gene
rate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{F
loat64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#
5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Mode
lingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf
2d37cd9, 0x8fc0538e), Nothing}}([0.7931034482758621], RuntimeGeneratedFunct
ions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x)
, ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModT
ag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}
(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##8#generate_
function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.Runti
meGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modeling
ToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xea
ed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.75862
06896551724], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("#
#arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag",
 ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183
, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_
function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float6
4}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648
05160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingT
oolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37c
d9, 0x8fc0538e), Nothing}}([0.7241379310344828], RuntimeGeneratedFunctions.
RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mod
elingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", 
(0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(noth
ing)), MethodOfLines.var"#generate_function_from_gridlocs##8#generate_funct
ion_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGen
eratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolk
itBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af
7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.6896551724
137931], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#
5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Mode
lingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf
2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_funct
ion_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, R
untimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160
111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolki
tBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0
x8fc0538e), Nothing}}([0.6551724137931034], RuntimeGeneratedFunctions.Runti
meGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modeling
ToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xea
ed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing))
  …  MethodOfLines.var"#generate_function_from_gridlocs##8#generate_functio
n_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGener
atedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkit
Base.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7,
 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.344827586206
8966], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59
64805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Modeli
ngToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d
37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_functio
n_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, Run
timeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#596480516011
1424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitB
ase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8
fc0538e), Nothing}}([0.3103448275862069], RuntimeGeneratedFunctions.Runtime
GeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingTo
olkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed
8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), 
MethodOfLines.var"#generate_function_from_gridlocs##8#generate_function_fro
m_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedF
unction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.
var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13
faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.27586206896551724
], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#596480
5160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingTo
olkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd
9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_fr
om_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, Runtime
GeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424
296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.
var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc05
38e), Nothing}}([0.2413793103448276], RuntimeGeneratedFunctions.RuntimeGene
ratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolki
tBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7
, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), Meth
odOfLines.var"#generate_function_from_gridlocs##8#generate_function_from_gr
idlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunct
ion{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"
#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7
b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.20689655172413793], R
untimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160
111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolki
tBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0
x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_g
ridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGene
ratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"
), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"
#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e)
, Nothing}}([0.1724137931034483], RuntimeGeneratedFunctions.RuntimeGenerate
dFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBas
e.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x
13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOf
Lines.var"#generate_function_from_gridlocs##8#generate_function_from_gridlo
cs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{
(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RG
F_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 
0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.13793103448275862], Runti
meGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601114
24296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBas
e.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc
0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_gridl
ocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGenerate
dFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :
t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RG
F_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), No
thing}}([0.10344827586206896], RuntimeGeneratedFunctions.RuntimeGeneratedFu
nction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.v
ar"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13f
af7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLin
es.var"#generate_function_from_gridlocs##8#generate_function_from_gridlocs#
#9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Sy
mbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_M
odTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb
7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.06896551724137931], RuntimeG
eneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601114242
96"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.v
ar"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc053
8e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs
##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFu
nctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, 
:x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_M
odTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothi
ng}}([0.034482758620689655], RuntimeGeneratedFunctions.RuntimeGeneratedFunc
tion{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var
"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf
7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing))]), nothing, no
thing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothi
ng, nothing, ModelingToolkitBase.ObservedFunctionCache{ModelingToolkitBase.
System, Nothing}(Model pdesys2:
Equations (28):
  28 standard: see equations(pdesys2)
Unknowns (28): see unknowns(pdesys2)
  (u(t))[29]
  (u(t))[28]
  (u(t))[27]
  (u(t))[26]
  ⋮
Observed (3): see observed(pdesys2), Dict{Any, Any}(), false, false, Method
OfLines, false, nothing), nothing, Model pdesys2:
Equations (28):
  28 standard: see equations(pdesys2)
Unknowns (28): see unknowns(pdesys2)
  (u(t))[29]
  (u(t))[28]
  (u(t))[27]
  (u(t))[26]
  ⋮
Observed (3): see observed(pdesys2), nothing, nothing), [0.9655172413793104
, 0.9310344827586207, 0.896551724137931, 0.8620689655172413, 0.827586206896
5517, 0.7931034482758621, 0.7586206896551724, 0.7241379310344828, 0.6896551
724137931, 0.6551724137931034  …  0.3448275862068966, 0.3103448275862069, 0
.27586206896551724, 0.2413793103448276, 0.20689655172413793, 0.172413793103
4483, 0.13793103448275862, 0.10344827586206896, 0.06896551724137931, 0.0344
82758620689655], (0.0, 20.0), ModelingToolkitBase.MTKParameters{StaticArray
sCore.SVector{0, Float64}, Vector{Float64}, Tuple{}, Tuple{}, Tuple{}, Tupl
e{}}(Float64[], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0  …  0.0, 
0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], (), (), (), ()), Base.Pairs{S
ymbol, Union{}, Nothing, @NamedTuple{}}(), SciMLBase.StandardODEProblem())
 SciMLBase.ODEProblem{Vector{Float64}, Tuple{Float64, Float64}, true, Model
ingToolkitBase.MTKParameters{StaticArraysCore.SVector{0, Float64}, Vector{F
loat64}, Tuple{}, Tuple{}, Tuple{}, Tuple{}}, SciMLBase.ODEFunction{true, S
ciMLBase.AutoDespecialize, ModelingToolkitBase.GeneratedFunctionWrapper{Tup
le{2, 3, true}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(:___mtk
unknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOf
Lines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x5bdd3ad8, 0xb3
5497cb, 0x6406e8f4, 0xa8035434, 0xb164afdd), Nothing}, RuntimeGeneratedFunc
tions.RuntimeGeneratedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunknow
ns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.
var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x0e3e8cb7, 0xd3d69138
, 0xc3fb1d88, 0x97c2ea72, 0xbc60eab3), Nothing}}, LinearAlgebra.UniformScal
ing{Bool}, MethodOfLines.var"#generate_function_from_gridlocs##12#generate_
function_from_gridlocs##13"{Vector{MethodOfLines.var"#generate_function_fro
m_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeG
eneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601114242
96"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.v
ar"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc053
8e), Nothing}}}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, Nothing, Nothing, ModelingToolkitBase.ObservedFunct
ionCache{ModelingToolkitBase.System, Nothing}, Nothing, ModelingToolkitBase
.System, Union{Nothing, SciMLBase.OverrideInitData}, Union{Nothing, SciMLBa
se.ODENLStepData}}, Base.Pairs{Symbol, Union{}, Nothing, @NamedTuple{}}, Sc
iMLBase.StandardODEProblem}(SciMLBase.ODEFunction{true, SciMLBase.AutoDespe
cialize, ModelingToolkitBase.GeneratedFunctionWrapper{Tuple{2, 3, true}, Ru
ntimeGeneratedFunctions.RuntimeGeneratedFunction{(:___mtkunknowns___, :___m
tkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_Mo
dTag", MethodOfLines.var"#_RGF_ModTag", (0x5bdd3ad8, 0xb35497cb, 0x6406e8f4
, 0xa8035434, 0xb164afdd), Nothing}, RuntimeGeneratedFunctions.RuntimeGener
atedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunknowns___, :___mtkpara
meters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag",
 MethodOfLines.var"#_RGF_ModTag", (0x0e3e8cb7, 0xd3d69138, 0xc3fb1d88, 0x97
c2ea72, 0xbc60eab3), Nothing}}, LinearAlgebra.UniformScaling{Bool}, MethodO
fLines.var"#generate_function_from_gridlocs##12#generate_function_from_grid
locs##13"{Vector{MethodOfLines.var"#generate_function_from_gridlocs##8#gene
rate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.
RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mod
elingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", 
(0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}}}, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, ModelingToolkitBase.ObservedFunctionCache{ModelingT
oolkitBase.System, Nothing}, Nothing, ModelingToolkitBase.System, Union{Not
hing, SciMLBase.OverrideInitData}, Union{Nothing, SciMLBase.ODENLStepData}}
(ModelingToolkitBase.GeneratedFunctionWrapper{Tuple{2, 3, true}, RuntimeGen
eratedFunctions.RuntimeGeneratedFunction{(:___mtkunknowns___, :___mtkparame
ters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag", M
ethodOfLines.var"#_RGF_ModTag", (0x5bdd3ad8, 0xb35497cb, 0x6406e8f4, 0xa803
5434, 0xb164afdd), Nothing}, RuntimeGeneratedFunctions.RuntimeGeneratedFunc
tion{(:__argₛᵧₘ8385217700582483117, :___mtkunknowns___, :___mtkparameters__
_, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag", MethodO
fLines.var"#_RGF_ModTag", (0x0e3e8cb7, 0xd3d69138, 0xc3fb1d88, 0x97c2ea72, 
0xbc60eab3), Nothing}}(RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(
:___mtkunknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), M
ethodOfLines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x5bdd3ad
8, 0xb35497cb, 0x6406e8f4, 0xa8035434, 0xb164afdd), Nothing}(nothing), Runt
imeGeneratedFunctions.RuntimeGeneratedFunction{(:__argₛᵧₘ838521770058248311
7, :___mtkunknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188)
, MethodOfLines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x0e3e
8cb7, 0xd3d69138, 0xc3fb1d88, 0x97c2ea72, 0xbc60eab3), Nothing}(nothing)), 
LinearAlgebra.UniformScaling{Bool}(true), MethodOfLines.var"#generate_funct
ion_from_gridlocs##12#generate_function_from_gridlocs##13"{Vector{MethodOfL
ines.var"#generate_function_from_gridlocs##8#generate_function_from_gridloc
s##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(
Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF
_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0
xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}}}(MethodOfLines.var"#generate
_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float
64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964
805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Modeling
ToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37
cd9, 0x8fc0538e), Nothing}}[MethodOfLines.var"#generate_function_from_gridl
ocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGenerate
dFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :
t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RG
F_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), No
thing}}([0.9827586206896551], RuntimeGeneratedFunctions.RuntimeGeneratedFun
ction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.va
r"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13fa
f7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLine
s.var"#generate_function_from_gridlocs##8#generate_function_from_gridlocs##
9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Sym
bol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_Mo
dTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7
683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.9482758620689655], RuntimeGen
eratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296
"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var
"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e
), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##
8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunc
tions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x
), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_Mod
Tag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing
}}([0.9137931034482759], RuntimeGeneratedFunctions.RuntimeGeneratedFunction
{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_R
GF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7,
 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var
"#generate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Ve
ctor{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("
##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag"
, ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb768318
3, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.8793103448275862], RuntimeGenerate
dFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :
t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RG
F_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), No
thing}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##8#gen
erate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions
.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mo
delingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag",
 (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0
.8448275862068966], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Sym
bol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_Mo
dTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7
683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#gen
erate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{
Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg
#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Mod
elingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0x
f2d37cd9, 0x8fc0538e), Nothing}}([0.8103448275862069], RuntimeGeneratedFunc
tions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x
), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_Mod
Tag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing
}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##8#generate
_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.Runt
imeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modelin
gToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xe
aed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.7758
620689655172], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("
##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag"
, ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb768318
3, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate
_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float
64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964
805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Modeling
ToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37
cd9, 0x8fc0538e), Nothing}}([0.7413793103448276], RuntimeGeneratedFunctions
.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mo
delingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag",
 (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(not
hing)), MethodOfLines.var"#generate_function_from_gridlocs##8#generate_func
tion_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGe
neratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingTool
kitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8a
f7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.706896551
7241379], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg
#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Mod
elingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0x
f2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_func
tion_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, 
RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#596480516
0111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolk
itBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 
0x8fc0538e), Nothing}}([0.6724137931034483], RuntimeGeneratedFunctions.Runt
imeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modelin
gToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xe
aed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)
)  …  MethodOfLines.var"#generate_function_from_gridlocs##8#generate_functi
on_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGene
ratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolki
tBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7
, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.32758620689
65517], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5
964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Model
ingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2
d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_functi
on_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, Ru
ntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601
11424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkit
Base.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x
8fc0538e), Nothing}}([0.29310344827586204], RuntimeGeneratedFunctions.Runti
meGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modeling
ToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xea
ed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing))
, MethodOfLines.var"#generate_function_from_gridlocs##8#generate_function_f
rom_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGenerate
dFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBas
e.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x
13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.258620689655172
43], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964
805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Modeling
ToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37
cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_
from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, Runti
meGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601114
24296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBas
e.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc
0538e), Nothing}}([0.22413793103448276], RuntimeGeneratedFunctions.RuntimeG
eneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToo
lkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8
af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), M
ethodOfLines.var"#generate_function_from_gridlocs##8#generate_function_from
_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFu
nction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.v
ar"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13f
af7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.1896551724137931],
 RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051
60111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingTool
kitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9,
 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from
_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGe
neratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#596480516011142429
6"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.va
r"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538
e), Nothing}}([0.15517241379310345], RuntimeGeneratedFunctions.RuntimeGener
atedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkit
Base.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7,
 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), Metho
dOfLines.var"#generate_function_from_gridlocs##8#generate_function_from_gri
dlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFuncti
on{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#
_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b
7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.1206896551724138], Run
timeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#596480516011
1424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitB
ase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8
fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_gri
dlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGenera
tedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"),
 :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_
RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), 
Nothing}}([0.08620689655172414], RuntimeGeneratedFunctions.RuntimeGenerated
Function{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase
.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x1
3faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfL
ines.var"#generate_function_from_gridlocs##8#generate_function_from_gridloc
s##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(
Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF
_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0
xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.05172413793103448], Runtim
eGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#596480516011142
4296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase
.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0
538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_gridlo
cs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGenerated
Functions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t
, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF
_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Not
hing}}([0.017241379310344827], RuntimeGeneratedFunctions.RuntimeGeneratedFu
nction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.v
ar"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13f
af7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing))]), nothing, 
nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, not
hing, nothing, ModelingToolkitBase.ObservedFunctionCache{ModelingToolkitBas
e.System, Nothing}(Model pdesys2:
Equations (29):
  29 standard: see equations(pdesys2)
Unknowns (29): see unknowns(pdesys2)
  (u(t))[30]
  (u(t))[29]
  (u(t))[28]
  (u(t))[27]
  ⋮
Observed (3): see observed(pdesys2), Dict{Any, Any}(), false, false, Method
OfLines, false, nothing), nothing, Model pdesys2:
Equations (29):
  29 standard: see equations(pdesys2)
Unknowns (29): see unknowns(pdesys2)
  (u(t))[30]
  (u(t))[29]
  (u(t))[28]
  (u(t))[27]
  ⋮
Observed (3): see observed(pdesys2), nothing, nothing), [0.9827586206896551
, 0.9482758620689655, 0.9137931034482759, 0.8793103448275862, 0.84482758620
68966, 0.8103448275862069, 0.7758620689655172, 0.7413793103448276, 0.706896
5517241379, 0.6724137931034483  …  0.3275862068965517, 0.29310344827586204,
 0.25862068965517243, 0.22413793103448276, 0.1896551724137931, 0.1551724137
9310345, 0.1206896551724138, 0.08620689655172414, 0.05172413793103448, 0.01
7241379310344827], (0.0, 20.0), ModelingToolkitBase.MTKParameters{StaticArr
aysCore.SVector{0, Float64}, Vector{Float64}, Tuple{}, Tuple{}, Tuple{}, Tu
ple{}}(Float64[], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0  …  0.0
, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], (), (), (), ()), Base.Pairs
{Symbol, Union{}, Nothing, @NamedTuple{}}(), SciMLBase.StandardODEProblem()
)
 SciMLBase.ODEProblem{Vector{Float64}, Tuple{Float64, Float64}, true, Model
ingToolkitBase.MTKParameters{StaticArraysCore.SVector{0, Float64}, Vector{F
loat64}, Tuple{}, Tuple{}, Tuple{}, Tuple{}}, SciMLBase.ODEFunction{true, S
ciMLBase.AutoDespecialize, ModelingToolkitBase.GeneratedFunctionWrapper{Tup
le{2, 3, true}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(:___mtk
unknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOf
Lines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0xe4119c86, 0x04
981a16, 0xbb803d4d, 0xb319ada3, 0x426bbdac), Nothing}, RuntimeGeneratedFunc
tions.RuntimeGeneratedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunknow
ns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.
var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0xde4532d8, 0xc1a72f55
, 0x41c7422f, 0x6847a96e, 0x28278adc), Nothing}}, LinearAlgebra.UniformScal
ing{Bool}, MethodOfLines.var"#generate_function_from_gridlocs##12#generate_
function_from_gridlocs##13"{Vector{MethodOfLines.var"#generate_function_fro
m_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeG
eneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601114242
96"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.v
ar"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc053
8e), Nothing}}}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, Nothing, Nothing, ModelingToolkitBase.ObservedFunct
ionCache{ModelingToolkitBase.System, Nothing}, Nothing, ModelingToolkitBase
.System, Union{Nothing, SciMLBase.OverrideInitData}, Union{Nothing, SciMLBa
se.ODENLStepData}}, Base.Pairs{Symbol, Union{}, Nothing, @NamedTuple{}}, Sc
iMLBase.StandardODEProblem}(SciMLBase.ODEFunction{true, SciMLBase.AutoDespe
cialize, ModelingToolkitBase.GeneratedFunctionWrapper{Tuple{2, 3, true}, Ru
ntimeGeneratedFunctions.RuntimeGeneratedFunction{(:___mtkunknowns___, :___m
tkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_Mo
dTag", MethodOfLines.var"#_RGF_ModTag", (0xe4119c86, 0x04981a16, 0xbb803d4d
, 0xb319ada3, 0x426bbdac), Nothing}, RuntimeGeneratedFunctions.RuntimeGener
atedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunknowns___, :___mtkpara
meters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag",
 MethodOfLines.var"#_RGF_ModTag", (0xde4532d8, 0xc1a72f55, 0x41c7422f, 0x68
47a96e, 0x28278adc), Nothing}}, LinearAlgebra.UniformScaling{Bool}, MethodO
fLines.var"#generate_function_from_gridlocs##12#generate_function_from_grid
locs##13"{Vector{MethodOfLines.var"#generate_function_from_gridlocs##8#gene
rate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.
RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mod
elingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", 
(0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}}}, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, ModelingToolkitBase.ObservedFunctionCache{ModelingT
oolkitBase.System, Nothing}, Nothing, ModelingToolkitBase.System, Union{Not
hing, SciMLBase.OverrideInitData}, Union{Nothing, SciMLBase.ODENLStepData}}
(ModelingToolkitBase.GeneratedFunctionWrapper{Tuple{2, 3, true}, RuntimeGen
eratedFunctions.RuntimeGeneratedFunction{(:___mtkunknowns___, :___mtkparame
ters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag", M
ethodOfLines.var"#_RGF_ModTag", (0xe4119c86, 0x04981a16, 0xbb803d4d, 0xb319
ada3, 0x426bbdac), Nothing}, RuntimeGeneratedFunctions.RuntimeGeneratedFunc
tion{(:__argₛᵧₘ8385217700582483117, :___mtkunknowns___, :___mtkparameters__
_, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag", MethodO
fLines.var"#_RGF_ModTag", (0xde4532d8, 0xc1a72f55, 0x41c7422f, 0x6847a96e, 
0x28278adc), Nothing}}(RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(
:___mtkunknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), M
ethodOfLines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0xe4119c8
6, 0x04981a16, 0xbb803d4d, 0xb319ada3, 0x426bbdac), Nothing}(nothing), Runt
imeGeneratedFunctions.RuntimeGeneratedFunction{(:__argₛᵧₘ838521770058248311
7, :___mtkunknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188)
, MethodOfLines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0xde45
32d8, 0xc1a72f55, 0x41c7422f, 0x6847a96e, 0x28278adc), Nothing}(nothing)), 
LinearAlgebra.UniformScaling{Bool}(true), MethodOfLines.var"#generate_funct
ion_from_gridlocs##12#generate_function_from_gridlocs##13"{Vector{MethodOfL
ines.var"#generate_function_from_gridlocs##8#generate_function_from_gridloc
s##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(
Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF
_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0
xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}}}(MethodOfLines.var"#generate
_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float
64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964
805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Modeling
ToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37
cd9, 0x8fc0538e), Nothing}}[MethodOfLines.var"#generate_function_from_gridl
ocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGenerate
dFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :
t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RG
F_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), No
thing}}([0.9938441702975689], RuntimeGeneratedFunctions.RuntimeGeneratedFun
ction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.va
r"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13fa
f7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLine
s.var"#generate_function_from_gridlocs##8#generate_function_from_gridlocs##
9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Sym
bol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_Mo
dTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7
683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.9829629131445341], RuntimeGen
eratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296
"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var
"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e
), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##
8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunc
tions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x
), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_Mod
Tag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing
}}([0.9667902132486008], RuntimeGeneratedFunctions.RuntimeGeneratedFunction
{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_R
GF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7,
 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var
"#generate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Ve
ctor{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("
##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag"
, ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb768318
3, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.9455032620941839], RuntimeGenerate
dFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :
t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RG
F_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), No
thing}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##8#gen
erate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions
.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mo
delingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag",
 (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0
.919335283972712], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symb
ol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_Mod
Tag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb76
83183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#gene
rate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{F
loat64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#
5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Mode
lingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf
2d37cd9, 0x8fc0538e), Nothing}}([0.8885729807284855], RuntimeGeneratedFunct
ions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x)
, ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModT
ag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}
(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##8#generate_
function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.Runti
meGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modeling
ToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xea
ed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.85355
33905932737], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("#
#arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag",
 ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183
, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_
function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float6
4}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648
05160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingT
oolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37c
d9, 0x8fc0538e), Nothing}}([0.8146601955249188], RuntimeGeneratedFunctions.
RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mod
elingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", 
(0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(noth
ing)), MethodOfLines.var"#generate_function_from_gridlocs##8#generate_funct
ion_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGen
eratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolk
itBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af
7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.7723195175
075135], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#
5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Mode
lingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf
2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_funct
ion_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, R
untimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160
111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolki
tBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0
x8fc0538e), Nothing}}([0.7269952498697734], RuntimeGeneratedFunctions.Runti
meGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modeling
ToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xea
ed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing))
  …  MethodOfLines.var"#generate_function_from_gridlocs##8#generate_functio
n_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGener
atedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkit
Base.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7,
 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.273004750130
22657], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5
964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Model
ingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2
d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_functi
on_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, Ru
ntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601
11424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkit
Base.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x
8fc0538e), Nothing}}([0.22768048249248646], RuntimeGeneratedFunctions.Runti
meGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modeling
ToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xea
ed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing))
, MethodOfLines.var"#generate_function_from_gridlocs##8#generate_function_f
rom_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGenerate
dFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBas
e.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x
13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.185339804475081
25], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964
805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Modeling
ToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37
cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_
from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, Runti
meGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601114
24296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBas
e.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc
0538e), Nothing}}([0.1464466094067262], RuntimeGeneratedFunctions.RuntimeGe
neratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingTool
kitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8a
f7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), Me
thodOfLines.var"#generate_function_from_gridlocs##8#generate_function_from_
gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFun
ction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.va
r"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13fa
f7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.11142701927151455],
 RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051
60111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingTool
kitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9,
 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from
_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGe
neratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#596480516011142429
6"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.va
r"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538
e), Nothing}}([0.08066471602728797], RuntimeGeneratedFunctions.RuntimeGener
atedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkit
Base.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7,
 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), Metho
dOfLines.var"#generate_function_from_gridlocs##8#generate_function_from_gri
dlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFuncti
on{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#
_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b
7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.054496737905816106], R
untimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160
111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolki
tBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0
x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_g
ridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGene
ratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"
), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"
#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e)
, Nothing}}([0.03320978675139913], RuntimeGeneratedFunctions.RuntimeGenerat
edFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBa
se.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0
x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodO
fLines.var"#generate_function_from_gridlocs##8#generate_function_from_gridl
ocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction
{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_R
GF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7,
 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.017037086855465844], Run
timeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#596480516011
1424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitB
ase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8
fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_gri
dlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGenera
tedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"),
 :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_
RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), 
Nothing}}([0.00615582970243117], RuntimeGeneratedFunctions.RuntimeGenerated
Function{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase
.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x1
3faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing))]), nothing
, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, n
othing, nothing, ModelingToolkitBase.ObservedFunctionCache{ModelingToolkitB
ase.System, Nothing}(Model pdesys2:
Equations (28):
  28 standard: see equations(pdesys2)
Unknowns (28): see unknowns(pdesys2)
  (u(t))[29]
  (u(t))[28]
  (u(t))[27]
  (u(t))[26]
  ⋮
Observed (3): see observed(pdesys2), Dict{Any, Any}(), false, false, Method
OfLines, false, nothing), nothing, Model pdesys2:
Equations (28):
  28 standard: see equations(pdesys2)
Unknowns (28): see unknowns(pdesys2)
  (u(t))[29]
  (u(t))[28]
  (u(t))[27]
  (u(t))[26]
  ⋮
Observed (3): see observed(pdesys2), nothing, nothing), [0.9938441702975689
, 0.9829629131445341, 0.9667902132486008, 0.9455032620941839, 0.91933528397
2712, 0.8885729807284855, 0.8535533905932737, 0.8146601955249188, 0.7723195
175075135, 0.7269952498697734  …  0.27300475013022657, 0.22768048249248646,
 0.18533980447508125, 0.1464466094067262, 0.11142701927151455, 0.0806647160
2728797, 0.054496737905816106, 0.03320978675139913, 0.017037086855465844, 0
.00615582970243117], (0.0, 20.0), ModelingToolkitBase.MTKParameters{StaticA
rraysCore.SVector{0, Float64}, Vector{Float64}, Tuple{}, Tuple{}, Tuple{}, 
Tuple{}}(Float64[], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0  …  0
.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], (), (), (), ()), Base.Pai
rs{Symbol, Union{}, Nothing, @NamedTuple{}}(), SciMLBase.StandardODEProblem
())
 SciMLBase.ODEProblem{Vector{Float64}, Tuple{Float64, Float64}, true, Model
ingToolkitBase.MTKParameters{StaticArraysCore.SVector{0, Float64}, Vector{F
loat64}, Tuple{}, Tuple{}, Tuple{}, Tuple{}}, SciMLBase.ODEFunction{true, S
ciMLBase.AutoDespecialize, ModelingToolkitBase.GeneratedFunctionWrapper{Tup
le{2, 3, true}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(:___mtk
unknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOf
Lines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x64dc3c84, 0x97
2278ad, 0x236c03b2, 0xb5a87d04, 0xbea76ad0), Nothing}, RuntimeGeneratedFunc
tions.RuntimeGeneratedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunknow
ns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.
var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x1224588a, 0xed4286a9
, 0x26a438a5, 0x5c7e9a46, 0x77374c53), Nothing}}, LinearAlgebra.UniformScal
ing{Bool}, MethodOfLines.var"#generate_function_from_gridlocs##12#generate_
function_from_gridlocs##13"{Vector{MethodOfLines.var"#generate_function_fro
m_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeG
eneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601114242
96"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.v
ar"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc053
8e), Nothing}}}}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, Nothing, Nothing, ModelingToolkitBase.ObservedFunct
ionCache{ModelingToolkitBase.System, Nothing}, Nothing, ModelingToolkitBase
.System, Union{Nothing, SciMLBase.OverrideInitData}, Union{Nothing, SciMLBa
se.ODENLStepData}}, Base.Pairs{Symbol, Union{}, Nothing, @NamedTuple{}}, Sc
iMLBase.StandardODEProblem}(SciMLBase.ODEFunction{true, SciMLBase.AutoDespe
cialize, ModelingToolkitBase.GeneratedFunctionWrapper{Tuple{2, 3, true}, Ru
ntimeGeneratedFunctions.RuntimeGeneratedFunction{(:___mtkunknowns___, :___m
tkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_Mo
dTag", MethodOfLines.var"#_RGF_ModTag", (0x64dc3c84, 0x972278ad, 0x236c03b2
, 0xb5a87d04, 0xbea76ad0), Nothing}, RuntimeGeneratedFunctions.RuntimeGener
atedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunknowns___, :___mtkpara
meters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag",
 MethodOfLines.var"#_RGF_ModTag", (0x1224588a, 0xed4286a9, 0x26a438a5, 0x5c
7e9a46, 0x77374c53), Nothing}}, LinearAlgebra.UniformScaling{Bool}, MethodO
fLines.var"#generate_function_from_gridlocs##12#generate_function_from_grid
locs##13"{Vector{MethodOfLines.var"#generate_function_from_gridlocs##8#gene
rate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.
RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mod
elingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", 
(0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}}}, 
Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Not
hing, Nothing, Nothing, ModelingToolkitBase.ObservedFunctionCache{ModelingT
oolkitBase.System, Nothing}, Nothing, ModelingToolkitBase.System, Union{Not
hing, SciMLBase.OverrideInitData}, Union{Nothing, SciMLBase.ODENLStepData}}
(ModelingToolkitBase.GeneratedFunctionWrapper{Tuple{2, 3, true}, RuntimeGen
eratedFunctions.RuntimeGeneratedFunction{(:___mtkunknowns___, :___mtkparame
ters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag", M
ethodOfLines.var"#_RGF_ModTag", (0x64dc3c84, 0x972278ad, 0x236c03b2, 0xb5a8
7d04, 0xbea76ad0), Nothing}, RuntimeGeneratedFunctions.RuntimeGeneratedFunc
tion{(:__argₛᵧₘ8385217700582483117, :___mtkunknowns___, :___mtkparameters__
_, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag", MethodO
fLines.var"#_RGF_ModTag", (0x1224588a, 0xed4286a9, 0x26a438a5, 0x5c7e9a46, 
0x77374c53), Nothing}}(RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(
:___mtkunknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), M
ethodOfLines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x64dc3c8
4, 0x972278ad, 0x236c03b2, 0xb5a87d04, 0xbea76ad0), Nothing}(nothing), Runt
imeGeneratedFunctions.RuntimeGeneratedFunction{(:__argₛᵧₘ838521770058248311
7, :___mtkunknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188)
, MethodOfLines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x1224
588a, 0xed4286a9, 0x26a438a5, 0x5c7e9a46, 0x77374c53), Nothing}(nothing)), 
LinearAlgebra.UniformScaling{Bool}(true), MethodOfLines.var"#generate_funct
ion_from_gridlocs##12#generate_function_from_gridlocs##13"{Vector{MethodOfL
ines.var"#generate_function_from_gridlocs##8#generate_function_from_gridloc
s##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(
Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF
_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0
xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}}}(MethodOfLines.var"#generate
_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float
64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964
805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Modeling
ToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37
cd9, 0x8fc0538e), Nothing}}[MethodOfLines.var"#generate_function_from_gridl
ocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGenerate
dFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :
t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RG
F_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), No
thing}}([0.9967066306353816], RuntimeGeneratedFunctions.RuntimeGeneratedFun
ction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.va
r"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13fa
f7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLine
s.var"#generate_function_from_gridlocs##8#generate_function_from_gridlocs##
9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Sym
bol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_Mo
dTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7
683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.9875941287651873], RuntimeGen
eratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296
"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var
"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e
), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##
8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunc
tions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x
), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_Mod
Tag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing
}}([0.9731316780840036], RuntimeGeneratedFunctions.RuntimeGeneratedFunction
{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_R
GF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7,
 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var
"#generate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Ve
ctor{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("
##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag"
, ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb768318
3, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.9531221910657036], RuntimeGenerate
dFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :
t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RG
F_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), No
thing}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##8#gen
erate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions
.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mo
delingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag",
 (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0
.9278002606507284], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Sym
bol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_Mo
dTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7
683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#gen
erate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{
Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg
#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Mod
elingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0x
f2d37cd9, 0x8fc0538e), Nothing}}([0.8974627633211318], RuntimeGeneratedFunc
tions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x
), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_Mod
Tag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing
}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##8#generate
_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.Runt
imeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modelin
gToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xe
aed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.8624
65378495265], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("#
#arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag",
 ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183
, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_
function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float6
4}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648
05160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingT
oolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37c
d9, 0x8fc0538e), Nothing}}([0.8232184185117971], RuntimeGeneratedFunctions.
RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mod
elingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", 
(0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(noth
ing)), MethodOfLines.var"#generate_function_from_gridlocs##8#generate_funct
ion_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGen
eratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolk
itBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af
7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.7801820180
926968], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#
5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Mode
lingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf
2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_funct
ion_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, R
untimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160
111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolki
tBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0
x8fc0538e), Nothing}}([0.7338607396843215], RuntimeGeneratedFunctions.Runti
meGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modeling
ToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xea
ed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing))
  …  MethodOfLines.var"#generate_function_from_gridlocs##8#generate_functio
n_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGener
atedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkit
Base.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7,
 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.266139260315
67836], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5
964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Model
ingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2
d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_functi
on_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, Ru
ntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601
11424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkit
Base.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x
8fc0538e), Nothing}}([0.21981798190730328], RuntimeGeneratedFunctions.Runti
meGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modeling
ToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xea
ed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing))
, MethodOfLines.var"#generate_function_from_gridlocs##8#generate_function_f
rom_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGenerate
dFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBas
e.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x
13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.176781581488202
86], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964
805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Modeling
ToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37
cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_
from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, Runti
meGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601114
24296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBas
e.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc
0538e), Nothing}}([0.13753462150473503], RuntimeGeneratedFunctions.RuntimeG
eneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToo
lkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8
af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), M
ethodOfLines.var"#generate_function_from_gridlocs##8#generate_function_from
_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFu
nction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.v
ar"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13f
af7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.10253723667886827]
, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805
160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToo
lkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9
, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_fro
m_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeG
eneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601114242
96"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.v
ar"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc053
8e), Nothing}}([0.07219973934927165], RuntimeGeneratedFunctions.RuntimeGene
ratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolki
tBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7
, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), Meth
odOfLines.var"#generate_function_from_gridlocs##8#generate_function_from_gr
idlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunct
ion{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"
#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7
b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.04687780893429641], R
untimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160
111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolki
tBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0
x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_g
ridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGene
ratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"
), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"
#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e)
, Nothing}}([0.02686832191599639], RuntimeGeneratedFunctions.RuntimeGenerat
edFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBa
se.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0
x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodO
fLines.var"#generate_function_from_gridlocs##8#generate_function_from_gridl
ocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction
{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_R
GF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7,
 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.01240587123481271], Runt
imeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111
424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBa
se.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8f
c0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_grid
locs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGenerat
edFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), 
:t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_R
GF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), N
othing}}([0.0032933693646184647], RuntimeGeneratedFunctions.RuntimeGenerate
dFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBas
e.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x
13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing))]), nothin
g, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, 
nothing, nothing, ModelingToolkitBase.ObservedFunctionCache{ModelingToolkit
Base.System, Nothing}(Model pdesys2:
Equations (28):
  28 standard: see equations(pdesys2)
Unknowns (28): see unknowns(pdesys2)
  (u(t))[29]
  (u(t))[28]
  (u(t))[27]
  (u(t))[26]
  ⋮
Observed (3): see observed(pdesys2), Dict{Any, Any}(), false, false, Method
OfLines, false, nothing), nothing, Model pdesys2:
Equations (28):
  28 standard: see equations(pdesys2)
Unknowns (28): see unknowns(pdesys2)
  (u(t))[29]
  (u(t))[28]
  (u(t))[27]
  (u(t))[26]
  ⋮
Observed (3): see observed(pdesys2), nothing, nothing), [0.9967066306353816
, 0.9875941287651873, 0.9731316780840036, 0.9531221910657036, 0.92780026065
07284, 0.8974627633211318, 0.862465378495265, 0.8232184185117971, 0.7801820
180926968, 0.7338607396843215  …  0.26613926031567836, 0.21981798190730328,
 0.17678158148820286, 0.13753462150473503, 0.10253723667886827, 0.072199739
34927165, 0.04687780893429641, 0.02686832191599639, 0.01240587123481271, 0.
0032933693646184647], (0.0, 20.0), ModelingToolkitBase.MTKParameters{Static
ArraysCore.SVector{0, Float64}, Vector{Float64}, Tuple{}, Tuple{}, Tuple{},
 Tuple{}}(Float64[], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0  …  
0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], (), (), (), ()), Base.Pa
irs{Symbol, Union{}, Nothing, @NamedTuple{}}(), SciMLBase.StandardODEProble
m())
 SciMLBase.ODEProblem{Vector{Float64}, Tuple{Float64, Float64}, true, Model
ingToolkitBase.MTKParameters{StaticArraysCore.SVector{0, Float64}, Vector{F
loat64}, Tuple{}, Tuple{}, Tuple{}, Tuple{}}, SciMLBase.ODEFunction{true, S
ciMLBase.AutoDespecialize, ModelingToolkitBase.GeneratedFunctionWrapper{Tup
le{2, 3, true}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(:___mtk
unknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOf
Lines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0xc9b7671b, 0x47
18680a, 0x5d63c223, 0xc5d0b2f4, 0xe7345d14), Nothing}, RuntimeGeneratedFunc
tions.RuntimeGeneratedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunknow
ns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.
var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x0e4d010f, 0x7f40f309
, 0x2f131ce3, 0xa2a1b6aa, 0x7153a616), Nothing}}, LinearAlgebra.Diagonal{Fl
oat64, Vector{Float64}}, MethodOfLines.var"#generate_function_from_gridlocs
##12#generate_function_from_gridlocs##13"{Vector{MethodOfLines.var"#generat
e_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Floa
t64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#596
4805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Modelin
gToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d3
7cd9, 0x8fc0538e), Nothing}}}}, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, ModelingToolkitBase
.ObservedFunctionCache{ModelingToolkitBase.System, Nothing}, Nothing, Model
ingToolkitBase.System, Union{Nothing, SciMLBase.OverrideInitData}, Union{No
thing, SciMLBase.ODENLStepData}}, Base.Pairs{Symbol, Union{}, Nothing, @Nam
edTuple{}}, SciMLBase.StandardODEProblem}(SciMLBase.ODEFunction{true, SciML
Base.AutoDespecialize, ModelingToolkitBase.GeneratedFunctionWrapper{Tuple{2
, 3, true}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(:___mtkunkn
owns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLine
s.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0xc9b7671b, 0x471868
0a, 0x5d63c223, 0xc5d0b2f4, 0xe7345d14), Nothing}, RuntimeGeneratedFunction
s.RuntimeGeneratedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunknowns__
_, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"
#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x0e4d010f, 0x7f40f309, 0x
2f131ce3, 0xa2a1b6aa, 0x7153a616), Nothing}}, LinearAlgebra.Diagonal{Float6
4, Vector{Float64}}, MethodOfLines.var"#generate_function_from_gridlocs##12
#generate_function_from_gridlocs##13"{Vector{MethodOfLines.var"#generate_fu
nction_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}
, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805
160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToo
lkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9
, 0x8fc0538e), Nothing}}}}, Nothing, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, Nothing, Nothing, Nothing, Nothing, ModelingToolkitBase.Obs
ervedFunctionCache{ModelingToolkitBase.System, Nothing}, Nothing, ModelingT
oolkitBase.System, Union{Nothing, SciMLBase.OverrideInitData}, Union{Nothin
g, SciMLBase.ODENLStepData}}(ModelingToolkitBase.GeneratedFunctionWrapper{T
uple{2, 3, true}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(:___m
tkunknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), Method
OfLines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0xc9b7671b, 0x
4718680a, 0x5d63c223, 0xc5d0b2f4, 0xe7345d14), Nothing}, RuntimeGeneratedFu
nctions.RuntimeGeneratedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunkn
owns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLine
s.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x0e4d010f, 0x7f40f3
09, 0x2f131ce3, 0xa2a1b6aa, 0x7153a616), Nothing}}(RuntimeGeneratedFunction
s.RuntimeGeneratedFunction{(:___mtkunknowns___, :___mtkparameters___, :__ar
gₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag", MethodOfLines.v
ar"#_RGF_ModTag", (0xc9b7671b, 0x4718680a, 0x5d63c223, 0xc5d0b2f4, 0xe7345d
14), Nothing}(nothing), RuntimeGeneratedFunctions.RuntimeGeneratedFunction{
(:__argₛᵧₘ8385217700582483117, :___mtkunknowns___, :___mtkparameters___, :_
_argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag", MethodOfLine
s.var"#_RGF_ModTag", (0x0e4d010f, 0x7f40f309, 0x2f131ce3, 0xa2a1b6aa, 0x715
3a616), Nothing}(nothing)), Diagonal([1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.
0, 1.0, 1.0  …  1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]), MethodO
fLines.var"#generate_function_from_gridlocs##12#generate_function_from_grid
locs##13"{Vector{MethodOfLines.var"#generate_function_from_gridlocs##8#gene
rate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.
RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mod
elingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", 
(0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}}}(M
ethodOfLines.var"#generate_function_from_gridlocs##8#generate_function_from
_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFu
nction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.v
ar"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13f
af7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}[MethodOfLines.var"#ge
nerate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector
{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##ar
g#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Mo
delingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0
xf2d37cd9, 0x8fc0538e), Nothing}}([0.9310344827586207], RuntimeGeneratedFun
ctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :
x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_Mo
dTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothin
g}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##8#generat
e_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.Run
timeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modeli
ngToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0x
eaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.896
551724137931], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("
##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag"
, ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb768318
3, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate
_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float
64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964
805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Modeling
ToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37
cd9, 0x8fc0538e), Nothing}}([0.8620689655172413], RuntimeGeneratedFunctions
.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mo
delingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag",
 (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(not
hing)), MethodOfLines.var"#generate_function_from_gridlocs##8#generate_func
tion_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGe
neratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingTool
kitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8a
f7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.827586206
8965517], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg
#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Mod
elingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0x
f2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_func
tion_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, 
RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#596480516
0111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolk
itBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 
0x8fc0538e), Nothing}}([0.9655172413793104], RuntimeGeneratedFunctions.Runt
imeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modelin
gToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xe
aed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)
), MethodOfLines.var"#generate_function_from_gridlocs##8#generate_function_
from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGenerat
edFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBa
se.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0
x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.79310344827586
21], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964
805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Modeling
ToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37
cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_
from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, Runti
meGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601114
24296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBas
e.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc
0538e), Nothing}}([0.7586206896551724], RuntimeGeneratedFunctions.RuntimeGe
neratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingTool
kitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8a
f7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), Me
thodOfLines.var"#generate_function_from_gridlocs##8#generate_function_from_
gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFun
ction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.va
r"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13fa
f7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.7241379310344828], 
RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#596480516
0111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolk
itBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 
0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_
gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGen
eratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296
"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var
"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e
), Nothing}}([0.6896551724137931], RuntimeGeneratedFunctions.RuntimeGenerat
edFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBa
se.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0
x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodO
fLines.var"#generate_function_from_gridlocs##8#generate_function_from_gridl
ocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction
{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_R
GF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7,
 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.6551724137931034], Runti
meGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601114
24296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBas
e.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc
0538e), Nothing}(nothing))  …  MethodOfLines.var"#generate_function_from_gr
idlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGener
atedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296")
, :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#
_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e),
 Nothing}}([0.3448275862068966], RuntimeGeneratedFunctions.RuntimeGenerated
Function{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase
.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x1
3faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfL
ines.var"#generate_function_from_gridlocs##8#generate_function_from_gridloc
s##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(
Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF
_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0
xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.3103448275862069], Runtime
GeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424
296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.
var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc05
38e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_gridloc
s##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedF
unctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t,
 :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_
ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Noth
ing}}([0.27586206896551724], RuntimeGeneratedFunctions.RuntimeGeneratedFunc
tion{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var
"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf
7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines
.var"#generate_function_from_gridlocs##8#generate_function_from_gridlocs##9
"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symb
ol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_Mod
Tag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb76
83183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.2413793103448276], RuntimeGene
ratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"
), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"
#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e)
, Nothing}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##8
#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunct
ions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x)
, ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModT
ag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}
}([0.20689655172413793], RuntimeGeneratedFunctions.RuntimeGeneratedFunction
{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_R
GF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7,
 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var
"#generate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Ve
ctor{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("
##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag"
, ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb768318
3, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.1724137931034483], RuntimeGenerate
dFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :
t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RG
F_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), No
thing}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##8#gen
erate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions
.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mo
delingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag",
 (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0
.13793103448275862], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Sy
mbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_M
odTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb
7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#ge
nerate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector
{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##ar
g#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Mo
delingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0
xf2d37cd9, 0x8fc0538e), Nothing}}([0.10344827586206896], RuntimeGeneratedFu
nctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, 
:x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_M
odTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothi
ng}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##8#genera
te_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.Ru
ntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Model
ingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0
xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.06
896551724137931], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbo
l("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModT
ag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb768
3183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#gener
ate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Fl
oat64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5
964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Model
ingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2
d37cd9, 0x8fc0538e), Nothing}}([0.0], RuntimeGeneratedFunctions.RuntimeGene
ratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolki
tBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7
, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing))]), no
thing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothi
ng, nothing, nothing, ModelingToolkitBase.ObservedFunctionCache{ModelingToo
lkitBase.System, Nothing}(Model pdesys2:
Equations (28):
  28 standard: see equations(pdesys2)
Unknowns (28): see unknowns(pdesys2)
  (u(t))[28]
  (u(t))[27]
  (u(t))[26]
  (u(t))[25]
  ⋮
Observed (3): see observed(pdesys2), Dict{Any, Any}(), false, false, Method
OfLines, false, nothing), nothing, Model pdesys2:
Equations (28):
  28 standard: see equations(pdesys2)
Unknowns (28): see unknowns(pdesys2)
  (u(t))[28]
  (u(t))[27]
  (u(t))[26]
  (u(t))[25]
  ⋮
Observed (3): see observed(pdesys2), nothing, nothing), [0.9310344827586207
, 0.896551724137931, 0.8620689655172413, 0.8275862068965517, 0.965517241379
3102, 0.7931034482758621, 0.7586206896551724, 0.7241379310344828, 0.6896551
724137931, 0.6551724137931034  …  0.3448275862068966, 0.3103448275862069, 0
.27586206896551724, 0.2413793103448276, 0.20689655172413793, 0.172413793103
4483, 0.13793103448275862, 0.10344827586206896, 0.06896551724137931, -1.392
129184482955e-17], (0.0, 20.0), ModelingToolkitBase.MTKParameters{StaticArr
aysCore.SVector{0, Float64}, Vector{Float64}, Tuple{}, Tuple{}, Tuple{}, Tu
ple{}}(Float64[], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0  …  0.0
, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], (), (), (), ()), Base.Pairs
{Symbol, Union{}, Nothing, @NamedTuple{}}(), SciMLBase.StandardODEProblem()
)
 SciMLBase.ODEProblem{Vector{Float64}, Tuple{Float64, Float64}, true, Model
ingToolkitBase.MTKParameters{StaticArraysCore.SVector{0, Float64}, Vector{F
loat64}, Tuple{}, Tuple{}, Tuple{}, Tuple{}}, SciMLBase.ODEFunction{true, S
ciMLBase.AutoDespecialize, ModelingToolkitBase.GeneratedFunctionWrapper{Tup
le{2, 3, true}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(:___mtk
unknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOf
Lines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0xda562351, 0xa1
8d27d8, 0x71ef2a5a, 0x05be9551, 0x8230dcf9), Nothing}, RuntimeGeneratedFunc
tions.RuntimeGeneratedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunknow
ns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.
var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x102ba1aa, 0xffba1786
, 0x1aeb93ae, 0xf924fb90, 0x06bd40f1), Nothing}}, LinearAlgebra.Diagonal{Fl
oat64, Vector{Float64}}, MethodOfLines.var"#generate_function_from_gridlocs
##12#generate_function_from_gridlocs##13"{Vector{MethodOfLines.var"#generat
e_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Floa
t64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#596
4805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Modelin
gToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d3
7cd9, 0x8fc0538e), Nothing}}}}, Nothing, Nothing, Nothing, Nothing, Nothing
, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, ModelingToolkitBase
.ObservedFunctionCache{ModelingToolkitBase.System, Nothing}, Nothing, Model
ingToolkitBase.System, Union{Nothing, SciMLBase.OverrideInitData}, Union{No
thing, SciMLBase.ODENLStepData}}, Base.Pairs{Symbol, Union{}, Nothing, @Nam
edTuple{}}, SciMLBase.StandardODEProblem}(SciMLBase.ODEFunction{true, SciML
Base.AutoDespecialize, ModelingToolkitBase.GeneratedFunctionWrapper{Tuple{2
, 3, true}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(:___mtkunkn
owns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLine
s.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0xda562351, 0xa18d27
d8, 0x71ef2a5a, 0x05be9551, 0x8230dcf9), Nothing}, RuntimeGeneratedFunction
s.RuntimeGeneratedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunknowns__
_, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLines.var"
#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x102ba1aa, 0xffba1786, 0x
1aeb93ae, 0xf924fb90, 0x06bd40f1), Nothing}}, LinearAlgebra.Diagonal{Float6
4, Vector{Float64}}, MethodOfLines.var"#generate_function_from_gridlocs##12
#generate_function_from_gridlocs##13"{Vector{MethodOfLines.var"#generate_fu
nction_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}
, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805
160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToo
lkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9
, 0x8fc0538e), Nothing}}}}, Nothing, Nothing, Nothing, Nothing, Nothing, No
thing, Nothing, Nothing, Nothing, Nothing, Nothing, ModelingToolkitBase.Obs
ervedFunctionCache{ModelingToolkitBase.System, Nothing}, Nothing, ModelingT
oolkitBase.System, Union{Nothing, SciMLBase.OverrideInitData}, Union{Nothin
g, SciMLBase.ODENLStepData}}(ModelingToolkitBase.GeneratedFunctionWrapper{T
uple{2, 3, true}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(:___m
tkunknowns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), Method
OfLines.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0xda562351, 0x
a18d27d8, 0x71ef2a5a, 0x05be9551, 0x8230dcf9), Nothing}, RuntimeGeneratedFu
nctions.RuntimeGeneratedFunction{(:__argₛᵧₘ8385217700582483117, :___mtkunkn
owns___, :___mtkparameters___, :__argₛᵧₘ11094091058616676188), MethodOfLine
s.var"#_RGF_ModTag", MethodOfLines.var"#_RGF_ModTag", (0x102ba1aa, 0xffba17
86, 0x1aeb93ae, 0xf924fb90, 0x06bd40f1), Nothing}}(RuntimeGeneratedFunction
s.RuntimeGeneratedFunction{(:___mtkunknowns___, :___mtkparameters___, :__ar
gₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag", MethodOfLines.v
ar"#_RGF_ModTag", (0xda562351, 0xa18d27d8, 0x71ef2a5a, 0x05be9551, 0x8230dc
f9), Nothing}(nothing), RuntimeGeneratedFunctions.RuntimeGeneratedFunction{
(:__argₛᵧₘ8385217700582483117, :___mtkunknowns___, :___mtkparameters___, :_
_argₛᵧₘ11094091058616676188), MethodOfLines.var"#_RGF_ModTag", MethodOfLine
s.var"#_RGF_ModTag", (0x102ba1aa, 0xffba1786, 0x1aeb93ae, 0xf924fb90, 0x06b
d40f1), Nothing}(nothing)), Diagonal([1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.
0, 1.0, 1.0  …  1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]), MethodO
fLines.var"#generate_function_from_gridlocs##12#generate_function_from_grid
locs##13"{Vector{MethodOfLines.var"#generate_function_from_gridlocs##8#gene
rate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.
RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mod
elingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", 
(0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}}}(M
ethodOfLines.var"#generate_function_from_gridlocs##8#generate_function_from
_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFu
nction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.v
ar"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13f
af7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}[MethodOfLines.var"#ge
nerate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector
{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##ar
g#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Mo
delingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0
xf2d37cd9, 0x8fc0538e), Nothing}}([0.9482758620689655], RuntimeGeneratedFun
ctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :
x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_Mo
dTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothin
g}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##8#generat
e_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.Run
timeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modeli
ngToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0x
eaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.913
7931034482759], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol(
"##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag
", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb76831
83, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generat
e_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Floa
t64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#596
4805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Modelin
gToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d3
7cd9, 0x8fc0538e), Nothing}}([0.8793103448275862], RuntimeGeneratedFunction
s.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), M
odelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag"
, (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(no
thing)), MethodOfLines.var"#generate_function_from_gridlocs##8#generate_fun
ction_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeG
eneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToo
lkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8
af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.84482758
62068966], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##ar
g#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Mo
delingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0
xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_fun
ction_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64},
 RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051
60111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingTool
kitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9,
 0x8fc0538e), Nothing}}([0.9827586206896551], RuntimeGeneratedFunctions.Run
timeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Modeli
ngToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0x
eaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing
)), MethodOfLines.var"#generate_function_from_gridlocs##8#generate_function
_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGenera
tedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitB
ase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 
0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.8103448275862
069], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#596
4805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Modelin
gToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d3
7cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function
_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, Runt
imeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111
424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBa
se.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8f
c0538e), Nothing}}([0.7758620689655172], RuntimeGeneratedFunctions.RuntimeG
eneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToo
lkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8
af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), M
ethodOfLines.var"#generate_function_from_gridlocs##8#generate_function_from
_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFu
nction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.v
ar"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13f
af7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.7413793103448276],
 RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051
60111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingTool
kitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9,
 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from
_gridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGe
neratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#596480516011142429
6"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.va
r"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538
e), Nothing}}([0.7068965517241379], RuntimeGeneratedFunctions.RuntimeGenera
tedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitB
ase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 
0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), Method
OfLines.var"#generate_function_from_gridlocs##8#generate_function_from_grid
locs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunctio
n{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_
RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7
, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.6724137931034483], Runt
imeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111
424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBa
se.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8f
c0538e), Nothing}(nothing))  …  MethodOfLines.var"#generate_function_from_g
ridlocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGene
ratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"
), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"
#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e)
, Nothing}}([0.3275862068965517], RuntimeGeneratedFunctions.RuntimeGenerate
dFunction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBas
e.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x
13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOf
Lines.var"#generate_function_from_gridlocs##8#generate_function_from_gridlo
cs##9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{
(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RG
F_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 
0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.29310344827586204], Runti
meGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601114
24296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBas
e.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc
0538e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_gridl
ocs##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGenerate
dFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :
t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RG
F_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), No
thing}}([0.25862068965517243], RuntimeGeneratedFunctions.RuntimeGeneratedFu
nction{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.v
ar"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13f
af7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLin
es.var"#generate_function_from_gridlocs##8#generate_function_from_gridlocs#
#9"{Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Sy
mbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_M
odTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb
7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.22413793103448276], RuntimeG
eneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#59648051601114242
96"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.v
ar"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc053
8e), Nothing}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs
##8#generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFu
nctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, 
:x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_M
odTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothi
ng}}([0.1896551724137931], RuntimeGeneratedFunctions.RuntimeGeneratedFuncti
on{(Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#
_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b
7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.v
ar"#generate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{
Vector{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol
("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTa
g", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683
183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.15517241379310345], RuntimeGener
atedFunctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296")
, :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#
_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e),
 Nothing}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##8#
generate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFuncti
ons.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x),
 ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTa
g", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}
([0.1206896551724138], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(
Symbol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF
_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0
xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#
generate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vect
or{Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##
arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", 
ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183,
 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.08620689655172414], RuntimeGenerated
Functions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t
, :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF
_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Not
hing}(nothing)), MethodOfLines.var"#generate_function_from_gridlocs##8#gene
rate_function_from_gridlocs##9"{Vector{Float64}, RuntimeGeneratedFunctions.
RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t, :x), Mod
elingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_ModTag", 
(0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Nothing}}([0.
05172413793103448], RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Sym
bol("##arg#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_Mo
dTag", ModelingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7
683183, 0xf2d37cd9, 0x8fc0538e), Nothing}(nothing)), MethodOfLines.var"#gen
erate_function_from_gridlocs##8#generate_function_from_gridlocs##9"{Vector{
Float64}, RuntimeGeneratedFunctions.RuntimeGeneratedFunction{(Symbol("##arg
#5964805160111424296"), :t, :x), ModelingToolkitBase.var"#_RGF_ModTag", Mod
elingToolkitBase.var"#_RGF_ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0x
f2d37cd9, 0x8fc0538e), Nothing}}([-0.017241379310344827], RuntimeGeneratedF
unctions.RuntimeGeneratedFunction{(Symbol("##arg#5964805160111424296"), :t,
 :x), ModelingToolkitBase.var"#_RGF_ModTag", ModelingToolkitBase.var"#_RGF_
ModTag", (0xeaed8af7, 0x13faf7b7, 0xb7683183, 0xf2d37cd9, 0x8fc0538e), Noth
ing}(nothing))]), nothing, nothing, nothing, nothing, nothing, nothing, not
hing, nothing, nothing, nothing, nothing, ModelingToolkitBase.ObservedFunct
ionCache{ModelingToolkitBase.System, Nothing}(Model pdesys2:
Equations (29):
  29 standard: see equations(pdesys2)
Unknowns (29): see unknowns(pdesys2)
  (u(t))[29]
  (u(t))[28]
  (u(t))[27]
  (u(t))[26]
  ⋮
Observed (3): see observed(pdesys2), Dict{Any, Any}(), false, false, Method
OfLines, false, nothing), nothing, Model pdesys2:
Equations (29):
  29 standard: see equations(pdesys2)
Unknowns (29): see unknowns(pdesys2)
  (u(t))[29]
  (u(t))[28]
  (u(t))[27]
  (u(t))[26]
  ⋮
Observed (3): see observed(pdesys2), nothing, nothing), [0.9482758620689655
, 0.9137931034482759, 0.8793103448275862, 0.8448275862068966, 0.98275862068
96549, 0.8103448275862069, 0.7758620689655172, 0.7413793103448276, 0.706896
5517241379, 0.6724137931034483  …  0.3275862068965517, 0.29310344827586204,
 0.25862068965517243, 0.22413793103448276, 0.1896551724137931, 0.1551724137
9310345, 0.1206896551724138, 0.08620689655172414, 0.05172413793103448, -0.0
17241379310344845], (0.0, 20.0), ModelingToolkitBase.MTKParameters{StaticAr
raysCore.SVector{0, Float64}, Vector{Float64}, Tuple{}, Tuple{}, Tuple{}, T
uple{}}(Float64[], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0  …  0.
0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], (), (), (), ()), Base.Pair
s{Symbol, Union{}, Nothing, @NamedTuple{}}(), SciMLBase.StandardODEProblem(
))
```





## Work-Precision Plot for Burgers Equation, Neumann BCs

```julia
abstols = 1.0 ./ 10.0 .^ (5:8)
reltols = 1.0 ./ 10.0 .^ (1:4);
setups = [Dict(:alg => solver, :prob_choice => 1),
    Dict(:alg => solver, :prob_choice => 2),
    Dict(:alg => solver, :prob_choice => 3),
    Dict(:alg => solver, :prob_choice => 4),
    Dict(:alg => solver, :prob_choice => 5),
    Dict(:alg => solver, :prob_choice => 6)]
names = ["Uniform Upwind, center_align", "Uniform Upwind, edge_align",
    "Nonuniform Upwind, center_align",
    "Nonuniform Upwind, edge_align", "WENO, center_align", "WENO, edge_align"];

dummy_appxsol = [nothing for i in 1:length(probs2)]
wp = WorkPrecisionSet(probs2, abstols, reltols, setups; names = names,
    save_everystep = false, appxsol = dummy_appxsol, maxiters = Int(1e5),
    numruns = 10, wrap = Val(false))
plot(wp)
```

![](figures/MOL_fdm_11_1.png)

```julia
wp_verdict(wp)
```

```
Summary computed from the final errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: Uniform Upwind, edge_align (2.88e-6) ≈ Uniform Upwind, center_align (3.01e-6) ≈ Nonuniform Upwind, center_align (3.05e-6) ≈ Nonuniform Upwind, edge_align (3.1e-6) < WENO, edge_align (5.72e-6) ≈ WENO, center_align (6.66e-6)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    Uniform Upwind, edge_align: 4 of 4 usable runs: 2.88e-6 (0.000185 s), 3.02e-5 (0.000141 s), 0.000115 (0.000119 s), 0.000356 (9.69e-5 s)
    Uniform Upwind, center_align: 4 of 4 usable runs: 3.01e-6 (0.000184 s), 3.1e-5 (0.000141 s), 0.000115 (0.00012 s), 0.000486 (8.44e-5 s)
    Nonuniform Upwind, center_align: 4 of 4 usable runs: 3.05e-6 (0.000195 s), 2.97e-5 (0.000145 s), 0.000114 (0.00012 s), 0.000478 (8.53e-5 s)
    Nonuniform Upwind, edge_align: 4 of 4 usable runs: 3.1e-6 (0.000189 s), 2.99e-5 (0.000141 s), 0.000113 (0.000119 s), 0.000483 (8.58e-5 s)
    WENO, center_align: none of 4 usable runs (every run is beaten)
    WENO, edge_align: none of 4 usable runs (every run is beaten)
```




## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/MethodOfLinesPDE","MOL_fdm.jmd")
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
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/MethodOfLinesPDE/Project.toml`
⌃ [f3b72e0c] DiffEqDevTools v5.0.0
⌅ [5b8099bc] DomainSets v0.7.18
⌃ [7ed4a6bd] LinearSolve v5.21.0
⌃ [94925ecb] MethodOfLines v1.9.18
⌃ [961ee093] ModelingToolkit v11.48.0
⌃ [1dea7af3] OrdinaryDiffEq v7.8.2
⌃ [d14f9848] PDESystemLibrary v0.1.13
  [91a5bcdd] Plots v1.41.11
  [f2c3362d] RecursiveFactorization v0.2.30
⌃ [31c91b34] SciMLBenchmarks v0.2.2
⌃ [c3572dad] Sundials v6.10.0
Info Packages marked with ⌃ and ⌅ have new versions available. Those with ⌃ may be upgradable, but those with ⌅ are restricted by compatibility constraints from upgrading. To see why use `status --outdated`
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/MethodOfLinesPDE/Manifest.toml`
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
  [13072b0f] AxisAlgorithms v1.1.0
  [aae01518] BandedMatrices v1.15.0
  [e2ed5e7c] Bijections v0.2.2
⌃ [b2a6c25c] BinaryHeaps v1.1.0
⌃ [caf10ac8] BipartiteGraphs v0.1.15
  [62783981] BitTwiddlingConvenienceFunctions v0.1.6
  [8e7c35d0] BlockArrays v1.11.0
⌃ [70df07ce] BracketingNonlinearSolve v1.15.0
⌅ [fa961155] CEnum v0.5.0
  [2a0fbf3d] CPUSummary v0.2.7
⌃ [d360d2e6] ChainRulesCore v1.27.0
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
⌃ [31c24e10] Distributions v0.25.136
⌅ [ffbed154] DocStringExtensions v0.9.5
⌅ [5b8099bc] DomainSets v0.7.18
  [7c1d4256] DynamicPolynomials v0.7.1
  [4e289a0a] EnumX v1.0.7
⌃ [f151be2c] EnzymeCore v0.8.29
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [55351af7] ExproniconLite v0.10.16
  [c87230d0] FFMPEG v0.4.6
⌅ [7034ab61] FastBroadcast v1.5.2
  [9aa1b823] FastClosures v0.3.2
⌃ [a4df4552] FastPower v1.5.2
  [1a297f60] FillArrays v1.19.0
⌃ [64ca27bc] FindFirstFunctions v3.4.1
⌃ [6a86dc24] FiniteDiff v2.33.0
⌃ [53c48c17] FixedPointNumbers v0.8.6
  [1fa38f19] Format v1.3.7
  [f6369f11] ForwardDiff v1.5.1
  [a85aefff] FunctionMaps v0.1.2
  [069b7b12] FunctionWrappers v1.1.3
⌃ [77dc65aa] FunctionWrappersWrappers v1.13.0
  [46192b85] GPUArraysCore v0.2.2
⌃ [28b8d3ca] GR v0.73.30
  [a0844989] Gamma v1.2.2
  [86223c79] Graphs v1.15.0
⌅ [eafb193a] Highlights v0.5.3
  [3e5b6fbb] HostCPUFeatures v0.1.18
  [34004b35] HypergeometricFunctions v0.3.31
  [615f187c] IfElse v0.1.1
  [3263718b] ImplicitDiscreteSolve v2.3.1
  [d25df0c9] Inflate v0.1.5
  [842dd82b] InlineStrings v2.0.1
  [18e54dd8] IntegerMathUtils v0.1.4
  [a98d9a8b] Interpolations v0.16.3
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
⌃ [94925ecb] MethodOfLines v1.9.18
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
  [6fe1bfb0] OffsetArrays v1.18.0
  [bac558e1] OrderedCollections v2.0.3
⌃ [1dea7af3] OrdinaryDiffEq v7.8.2
  [6ad6398a] OrdinaryDiffEqBDF v2.8.3
⌃ [bbf590c4] OrdinaryDiffEqCore v4.22.0
⌃ [50262376] OrdinaryDiffEqDefault v2.6.3
⌃ [4302a76b] OrdinaryDiffEqDifferentiation v3.13.1
⌃ [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.10.0
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.7.5
⌃ [b4bd8bb3] OrdinaryDiffEqRosenbrockTableaus v2.4.2
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.9.11
⌃ [b1df2697] OrdinaryDiffEqTsit5 v2.1.6
⌃ [79d7bb75] OrdinaryDiffEqVerner v2.4.3
⌃ [a7812802] PDEBase v0.1.47
⌃ [d14f9848] PDESystemLibrary v0.1.13
  [90014a1f] PDMats v0.11.41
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
  [c84ed2f1] Ratios v0.4.5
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
  [d30d5f5c] WeakCacheSets v0.1.1
  [44d3d7a6] Weave v0.10.12
  [efce3f68] WoodburyMatrices v1.1.0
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
⌅ [e9f186c6] Libffi_jll v3.4.7+0
  [7e76a0d4] Libglvnd_jll v1.7.2+0
⌃ [94ce4f54] Libiconv_jll v1.18.1
  [4b2f31a3] Libmount_jll v2.42.4+0
  [89763e89] Libtiff_jll v4.7.3+0
  [38a345b3] Libuuid_jll v2.42.4+0
  [856f044c] MKL_jll v2025.2.0+0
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

