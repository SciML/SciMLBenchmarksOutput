---
author: "Vaibhav Dixit, Chris Rackauckas"
title: "Lotka-Volterra Bayesian Parameter Estimation Benchmarks"
---


## Parameter Estimation of Lotka-Volterra Equation using DiffEqBayes.jl

```julia
using DiffEqBayes, StanSample, DynamicHMC, Turing
using Distributions, BenchmarkTools, StaticArrays
using OrdinaryDiffEq, RecursiveArrayTools, ParameterizedFunctions
using Plots, LinearAlgebra
```


```julia
"""Print elapsed sampling time and the Turing chain."""
function display_ess_per_sec(chain, elapsed)
    println("Elapsed time: $(round(elapsed; digits=2)) seconds")
    display(chain)
end

# Distributions requires a vector mean; sol[:, i] can be a scalar after ODE 7.
_mvn(u, σ) = MvNormal(
    let n = length(σ)
        μ = u isa AbstractVector ? collect(float.(u)) : [float(u)]
        length(μ) == n ? μ : fill(μ[1], n)
    end,
    Diagonal(σ .^ 2),
)

"""Extract and display Stan's internal timing from its CSV output files."""
function display_stan_timing(stan_result)
    sample_files = stan_result.model.sample_file
    for (chain_idx, f) in enumerate(sample_files)
        isfile(f) || continue
        lines = readlines(f)
        println("Chain $chain_idx timing (from Stan CSV):")
        for line in lines
            if startswith(line, "#") && occursin("Elapsed Time", line)
                println("  ", strip(line[2:end]))
            elseif startswith(line, "#") && occursin("seconds", line)
                println("  ", strip(line[2:end]))
            end
        end
    end
end
```

```
Main.var"##WeaveSandBox#277".display_stan_timing
```



```julia
gr(fmt = :png)
```

```
Plots.GRBackend()
```





#### Initializing the problem

```julia
f = @ode_def LotkaVolterraTest begin
    dx = a*x - b*x*y
    dy = -c*y + d*x*y
end a b c d
```

```
Main.var"##WeaveSandBox#277".LotkaVolterraTest{Main.var"##WeaveSandBox#277"
.var"###ParameterizedDiffEqFunction#279", Main.var"##WeaveSandBox#277".var"
###ParameterizedTGradFunction#280", Main.var"##WeaveSandBox#277".var"###Par
ameterizedJacobianFunction#281", Nothing, Nothing, ModelingToolkitBase.Syst
em}(Main.var"##WeaveSandBox#277".var"##ParameterizedDiffEqFunction#279", Li
nearAlgebra.UniformScaling{Bool}(true), nothing, Main.var"##WeaveSandBox#27
7".var"##ParameterizedTGradFunction#280", Main.var"##WeaveSandBox#277".var"
##ParameterizedJacobianFunction#281", nothing, nothing, nothing, nothing, n
othing, nothing, nothing, [:x, :y], :t, nothing, Model ##Parameterized#278:
Equations (2):
  2 standard: see equations(##Parameterized#278)
Unknowns (2): see unknowns(##Parameterized#278)
  x(t)
  y(t)
Parameters (4): see parameters(##Parameterized#278)
  a
  b
  c
  d, nothing, nothing)
```



```julia
u0 = [1.0, 1.0]
tspan = (0.0, 10.0)
p = [1.5, 1.0, 3.0, 1.0]
```

```
4-element Vector{Float64}:
 1.5
 1.0
 3.0
 1.0
```



```julia
prob = ODEProblem(f, u0, tspan, p)
sol = solve(prob, Tsit5())
```

```
retcode: Success
Interpolation: specialized 4th order "free" interpolation
t: 34-element Vector{Float64}:
  0.0
  0.0776084743154256
  0.2326451370670694
  0.42911851563726466
  0.679082199936808
  0.9444046279774128
  1.2674601918628516
  1.6192914009389499
  1.986975548170207
  2.264090367998161
  ⋮
  7.584862444271911
  7.978067891667024
  8.483164641366129
  8.7192476918825
  8.949206449510495
  9.200184762926096
  9.438028551201107
  9.711807820573462
 10.0
u: 34-element Vector{Vector{Float64}}:
 [1.0, 1.0]
 [1.0454942346944578, 0.8576684823217127]
 [1.1758715885890039, 0.6394595702308833]
 [1.4196809580265155, 0.456996261440507]
 [1.8767193976262218, 0.32473342884607387]
 [2.5882501035146124, 0.2633625540395728]
 [3.8607090847970063, 0.27944581878759]
 [5.750813064347339, 0.5220073551361035]
 [6.814978696356646, 1.9177834056716205]
 [4.392997771045291, 4.194671543390717]
 ⋮
 [2.614251082502616, 0.26416954350041577]
 [4.2410706480576446, 0.30512326533051237]
 [6.791121825691586, 1.1345253835487248]
 [6.265374940295264, 2.741688595595107]
 [3.78076881205237, 4.431164521488251]
 [1.8164214705303867, 4.0640579919587445]
 [1.1465028256357912, 2.791173034824023]
 [0.955798652853088, 1.6235633163408216]
 [1.0337581330572352, 0.9063703732075975]
```



```julia
su0 = SA[1.0, 1.0]
sp = SA[1.5, 1.0, 3.0, 1.0]
sprob = ODEProblem{false, SciMLBase.FullSpecialize}(f, su0, tspan, sp)
sol = solve(sprob, Tsit5())
```

```
retcode: Success
Interpolation: specialized 4th order "free" interpolation
t: 34-element Vector{Float64}:
  0.0
  0.0776084743154256
  0.2326451370670694
  0.42911851563726466
  0.679082199936808
  0.9444046279774128
  1.2674601918628516
  1.6192914009389499
  1.986975548170207
  2.264090367998161
  ⋮
  7.584862444271911
  7.978067891667024
  8.483164641366129
  8.7192476918825
  8.949206449510495
  9.200184762926096
  9.438028551201107
  9.711807820573462
 10.0
u: 34-element Vector{StaticArraysCore.SVector{2, Float64}}:
 [1.0, 1.0]
 [1.0454942346944578, 0.8576684823217127]
 [1.1758715885890039, 0.6394595702308833]
 [1.4196809580265155, 0.456996261440507]
 [1.8767193976262218, 0.32473342884607387]
 [2.5882501035146124, 0.2633625540395728]
 [3.8607090847970063, 0.27944581878759]
 [5.750813064347339, 0.5220073551361035]
 [6.814978696356646, 1.9177834056716205]
 [4.392997771045291, 4.194671543390717]
 ⋮
 [2.614251082502616, 0.26416954350041577]
 [4.2410706480576446, 0.30512326533051237]
 [6.791121825691586, 1.1345253835487248]
 [6.265374940295264, 2.741688595595107]
 [3.78076881205237, 4.431164521488251]
 [1.8164214705303867, 4.0640579919587445]
 [1.1465028256357912, 2.791173034824023]
 [0.955798652853088, 1.6235633163408216]
 [1.0337581330572352, 0.9063703732075975]
```





#### We take the solution data obtained and add noise to it to obtain data for using in the Bayesian Inference of the parameters

```julia
t = collect(range(1, stop = 10, length = 10))
sig = 0.49
data = convert(Array, VectorOfArray([(sol(t[i]) + sig*randn(2)) for i in 1:length(t)]))
```

```
2×10 Matrix{Float64}:
 3.80931  6.61954  0.926626   1.00379     …  5.06154   2.51836  0.885583
 1.49859  1.98443  1.74343   -0.00312109     0.888719  4.13413  1.25052
```





#### Plots of the actual data and generated data

```julia
scatter(t, data[1, :], lab = "#prey (data)")
scatter!(t, data[2, :], lab = "#predator (data)")
plot!(sol)
```

![](figures/DiffEqBayesLotkaVolterra_9_1.png)

```julia
priors = [truncated(Normal(1.5, 0.5), 0.5, 2.5), truncated(Normal(1.2, 0.5), 0, 2),
    truncated(Normal(3.0, 0.5), 1, 4), truncated(Normal(1.0, 0.5), 0, 2)]
```

```
4-element Vector{Distributions.Truncated{Distributions.Normal{Float64}, Dis
tributions.Continuous, Float64, Float64, Float64}}:
 truncated(Normal(1.5, 0.5), 0.5, 2.5)
 truncated(Normal(1.2, 0.5), 0.0, 2.0)
 truncated(Normal(3.0, 0.5), 1.0, 4.0)
 truncated(Normal(1.0, 0.5), 0.0, 2.0)
```





### Stan.jl backend

Truncated normal priors are used to prevent Stan from stepping into negative values.

We use `adapt_delta = 0.85` (slightly above Stan's default of 0.8) consistently across the Stan and Turing backends for a fair comparison.
Stan infers a separate noise parameter (`sigma`) per data dimension via the `vars` specification.

```julia
elapsed_stan = @elapsed bayesian_result_stan = stan_inference(
    prob, :rk45, t, data, priors; print_summary = false,
    sample_kwargs = Dict(:delta => 0.85, :num_samples => 10_000),
    vars = (DiffEqBayes.StanODEData(), InverseGamma(2, 3)))
```

```
18.611671 seconds (4.93 M allocations: 241.246 MiB, 0.11% gc time, 7.53% c
ompilation time)
30.297892122
```





Stan's internal timing (excluding data serialization and CSV parsing):

```julia
display_stan_timing(bayesian_result_stan)
```

```
Chain 1 timing (from Stan CSV):
  Elapsed Time: 1.586 seconds (Warm-up)
  15.621 seconds (Sampling)
  17.207 seconds (Total)
```





### Direct Turing.jl

We use a per-dimension noise model (matching Stan) with `InverseGamma(2, 3)` priors on each `σ`.

```julia
@model function fitlv(data, prob)
    # Prior distributions.
    σ ~ filldist(InverseGamma(2, 3), 2)
    α ~ truncated(Normal(1.5, 0.5), 0.5, 2.5)
    β ~ truncated(Normal(1.2, 0.5), 0, 2)
    γ ~ truncated(Normal(3.0, 0.5), 1, 4)
    δ ~ truncated(Normal(1.0, 0.5), 0, 2)

    # Simulate Lotka-Volterra model.
    p = SA[α, β, γ, δ]
    _prob = remake(prob, p = p)
    predicted = solve(_prob, Tsit5(); saveat = t)

    # Observations.
    for i in axes(data, 2)
        data[:, i] ~ _mvn(predicted(t[i]), σ)
    end

    return nothing
end

model = fitlv(data, sprob)

# Warmup run to compile all code paths before timing
sample(model, Turing.NUTS(0.85), 10; progress = false)

elapsed_turing_direct = @elapsed chain = sample(model, Turing.NUTS(0.85), 10_000; progress = false)
chain
```

```
╭─FlexiChain (10000 iterations, 1 chain) ──────────────────────────────────
────╮
│ ↓ iter  = 1001:11000                                                     
    │
│ → chain = 1:1                                                            
    │
│                                                                          
    │
│ Parameters (5) ── AbstractPPL.VarName                                    
    │
│  Vector{Float64}  σ (2,)                                                 
    │
│  Float64          α, β, γ, δ                                             
    │
│                                                                          
    │
│ Extras (14)                                                              
    │
│  Int64    n_steps, tree_depth                                            
    │
│  Bool     is_accept, numerical_error                                     
    │
│  Float64  acceptance_rate, log_density, hamiltonian_energy               
    │
│           hamiltonian_energy_error, max_hamiltonian_energy_error, step_si
ze  │
│           nom_step_size, logprior, loglikelihood, logjoint               
    │
╰──────────────────────────────────────────────────────────────────────────
────╯
```



```julia
display_ess_per_sec(chain, elapsed_turing_direct)
```

```
Elapsed time: 15.07 seconds
╭─FlexiChain (10000 iterations, 1 chain) ──────────────────────────────────
────╮
│ ↓ iter  = 1001:11000                                                     
    │
│ → chain = 1:1                                                            
    │
│                                                                          
    │
│ Parameters (5) ── AbstractPPL.VarName                                    
    │
│  Vector{Float64}  σ (2,)                                                 
    │
│  Float64          α, β, γ, δ                                             
    │
│                                                                          
    │
│ Extras (14)                                                              
    │
│  Int64    n_steps, tree_depth                                            
    │
│  Bool     is_accept, numerical_error                                     
    │
│  Float64  acceptance_rate, log_density, hamiltonian_energy               
    │
│           hamiltonian_energy_error, max_hamiltonian_energy_error, step_si
ze  │
│           nom_step_size, logprior, loglikelihood, logjoint               
    │
╰──────────────────────────────────────────────────────────────────────────
────╯
```





### Turing.jl backend

```julia
@btime bayesian_result_turing = turing_inference(
    prob, Tsit5(), t, data, priors;
    syms = [:a, :b, :c, :d],
    sample_args = (sampler = Turing.NUTS(0.85), num_samples = 10_000),
    likelihood = (u, p, t, σ) -> _mvn(u, σ),
    likelihood_dist_priors = [InverseGamma(2, 3), InverseGamma(2, 3)])
```

```
16.130 s (353553910 allocations: 21.53 GiB)
╭─FlexiChain (10000 iterations, 1 chain) ──────────────────────────────────
────╮
│ ↓ iter  = 1001:11000                                                     
    │
│ → chain = 1:1                                                            
    │
│                                                                          
    │
│ Parameters (5) ── AbstractPPL.VarName                                    
    │
│  Float64          a, b, c, d                                             
    │
│  Vector{Float64}  σ (2,)                                                 
    │
│                                                                          
    │
│ Extras (14)                                                              
    │
│  Int64    n_steps, tree_depth                                            
    │
│  Bool     is_accept, numerical_error                                     
    │
│  Float64  acceptance_rate, log_density, hamiltonian_energy               
    │
│           hamiltonian_energy_error, max_hamiltonian_energy_error, step_si
ze  │
│           nom_step_size, logprior, loglikelihood, logjoint               
    │
╰──────────────────────────────────────────────────────────────────────────
────╯
```





### DynamicHMC.jl backend

```julia
@btime bayesian_result_dynamichmc = dynamichmc_inference(
    prob, Tsit5(), t, data, priors; num_samples = 10_000)
```

```
6.206 s (87018580 allocations: 7.45 GiB)
(posterior = [(parameters = [1.5115372205687387, 1.2168403753397594, 2.9524
35263090261, 1.0043063773518701], σ = [0.6793183110613866, 0.85343625424297
08]), (parameters = [1.4701481707560737, 1.2210045202151343, 3.255580798258
0527, 1.1022692346788185], σ = [0.5241835239369452, 1.0750506966089266]), (
parameters = [1.4561974831342506, 1.2093915873979826, 3.3378013321449567, 1
.1257668047573985], σ = [0.5278740537078112, 0.8761236118146962]), (paramet
ers = [1.470176068080093, 1.2089888692762678, 3.2413681773913794, 1.0791818
325036469], σ = [1.1124421144313144, 0.7399909539439951]), (parameters = [1
.4920699372056563, 1.1490245062257354, 3.157524680214311, 1.055090335976797
1], σ = [0.7553629103337925, 0.7050661323806466]), (parameters = [1.6238619
982101117, 1.1479518916863178, 2.710480749435554, 0.8984751307400556], σ = 
[0.7535162851327156, 0.49032797148451573]), (parameters = [1.47902462690912
6, 0.9604474665455808, 3.0188188472017963, 1.0314189091616923], σ = [0.6150
02278537118, 0.4939610450048911]), (parameters = [1.4909616085824342, 1.046
3542080555166, 2.994064924897431, 1.0310633496757], σ = [0.5120687843848123
, 0.5210064597638335]), (parameters = [1.5185303131436334, 1.23259756196366
27, 3.075862742173149, 0.964201225299003], σ = [0.9774182633598045, 0.73216
63152283667]), (parameters = [1.4796456584284927, 0.9390622607049725, 3.059
2769265830704, 1.041553916657084], σ = [0.6840960161164035, 0.5529147626643
434])  …  (parameters = [1.5857340897739949, 1.0659769442627434, 2.62598742
4749395, 0.9631383995073233], σ = [0.6682983931183585, 0.4985991089205574])
, (parameters = [1.580083196418155, 1.1123844546393369, 2.8902691931573163,
 0.9450738216937936], σ = [0.8284622048253412, 0.8219459020121862]), (param
eters = [1.6139455055707204, 1.1697753156058184, 2.651521534924704, 0.93347
1192137273], σ = [1.1549294546367082, 0.393423963112588]), (parameters = [1
.5555921098408028, 0.975929287920553, 2.836142960456428, 0.9418768517283453
], σ = [0.7065428533429806, 0.4506133241691522]), (parameters = [1.56791649
75140139, 1.073640288154965, 2.8559220830557788, 0.9646369814513782], σ = [
0.7168842762042131, 0.44890386885615674]), (parameters = [1.645449250460334
6, 1.1136795199499179, 2.595434167830786, 0.8511446850391323], σ = [0.95562
71443636064, 0.42913021208166113]), (parameters = [1.6331180681656754, 1.11
19175815918563, 2.5919008654428715, 0.852782828123194], σ = [0.937378271244
8625, 0.43804307609651133]), (parameters = [1.5914647244802789, 1.085379961
6728679, 2.878888662127035, 0.9536961881395721], σ = [0.6032983958441362, 0
.6530486672641651]), (parameters = [1.576973683452188, 1.0446203581209026, 
2.836194796800854, 0.9105956225561579], σ = [0.5680866491054504, 0.63647850
74249573]), (parameters = [1.6229316174212678, 0.9524108694584432, 2.590884
446831233, 0.9237908051276835], σ = [0.6673096819927024, 0.5992876327836705
])], posterior_matrix = [0.41312715985561554 0.385363192143729 … 0.45550762
011318024 0.48423415420135774; 0.19625764298687404 0.199673897181612 … 0.04
365352574543585 -0.04875875173144237; … ; -0.38666546736813334 -0.645913419
4587004 … -0.565481320653753 -0.4045010499725251; -0.15848442700851165 0.07
236782010385633 … -0.45180462836553803 -0.5120136078335938], tree_statistic
s = DynamicHMC.TreeStatisticsNUTS[DynamicHMC.TreeStatisticsNUTS(-26.2177641
51859683, 5, turning at positions 0:31, 0.8219625649010994, 31, DynamicHMC.
Directions(0xb74277bf)), DynamicHMC.TreeStatisticsNUTS(-27.076603469850607,
 5, turning at positions -24:7, 0.9970456788813096, 31, DynamicHMC.Directio
ns(0xc8222887)), DynamicHMC.TreeStatisticsNUTS(-28.492992145154695, 4, turn
ing at positions 22:29, 0.9435579230736656, 31, DynamicHMC.Directions(0x453
deffd)), DynamicHMC.TreeStatisticsNUTS(-30.688930849871333, 5, turning at p
ositions -16:15, 0.83915507592878, 31, DynamicHMC.Directions(0xd979488f)), 
DynamicHMC.TreeStatisticsNUTS(-26.643436436853182, 4, turning at positions 
-5:10, 0.9966828031795001, 15, DynamicHMC.Directions(0x3523283a)), DynamicH
MC.TreeStatisticsNUTS(-27.12154475464886, 6, turning at positions -61:2, 0.
9883118943658759, 63, DynamicHMC.Directions(0xa4cb3042)), DynamicHMC.TreeSt
atisticsNUTS(-23.093716565698337, 5, turning at positions -30:-45, 0.953684
1326211521, 47, DynamicHMC.Directions(0x8a6e3682)), DynamicHMC.TreeStatisti
csNUTS(-21.750124365360026, 5, turning at positions 0:31, 0.997152779736129
, 31, DynamicHMC.Directions(0xf2caffbf)), DynamicHMC.TreeStatisticsNUTS(-27
.230534682427212, 5, turning at positions -29:2, 0.8535230965096914, 31, Dy
namicHMC.Directions(0x08e67a82)), DynamicHMC.TreeStatisticsNUTS(-26.0797798
37559755, 5, turning at positions -7:24, 0.9803725559130105, 31, DynamicHMC
.Directions(0x9086a858))  …  DynamicHMC.TreeStatisticsNUTS(-27.811016934428
23, 4, turning at positions -9:-24, 0.788308417716069, 31, DynamicHMC.Direc
tions(0x1c350627)), DynamicHMC.TreeStatisticsNUTS(-25.948274034026777, 4, t
urning at positions -15:-22, 1.0, 23, DynamicHMC.Directions(0x37d3a1c1)), D
ynamicHMC.TreeStatisticsNUTS(-29.414157913519585, 4, turning at positions 1
3:28, 0.9899571016581585, 31, DynamicHMC.Directions(0xd07b055c)), DynamicHM
C.TreeStatisticsNUTS(-26.892936585552732, 5, turning at positions -7:24, 0.
9785029678722316, 31, DynamicHMC.Directions(0x34e547b8)), DynamicHMC.TreeSt
atisticsNUTS(-23.86539944743319, 4, turning at positions -2:13, 0.951074114
4988989, 15, DynamicHMC.Directions(0x60f6212d)), DynamicHMC.TreeStatisticsN
UTS(-24.818518652799867, 5, turning at positions -7:24, 0.9453012529859515,
 31, DynamicHMC.Directions(0x97a3bd78)), DynamicHMC.TreeStatisticsNUTS(-26.
12133090245008, 2, turning at positions -2:-5, 0.8754314289849665, 7, Dynam
icHMC.Directions(0x98e44152)), DynamicHMC.TreeStatisticsNUTS(-25.3973602331
8371, 5, turning at positions -3:-6, 0.985549269424995, 35, DynamicHMC.Dire
ctions(0x5073ac1d)), DynamicHMC.TreeStatisticsNUTS(-26.185677159004165, 4, 
turning at positions 7:22, 0.989986578524958, 31, DynamicHMC.Directions(0xb
40b9876)), DynamicHMC.TreeStatisticsNUTS(-25.021686661433186, 4, turning at
 positions -15:0, 0.9995554664110974, 15, DynamicHMC.Directions(0xcb2d7760)
)], logdensities = [-24.36093487179255, -26.174447211830035, -26.7181550082
62478, -26.354949579594955, -23.474424129096093, -21.41952864117503, -21.40
6956109838614, -21.223110386519355, -25.117545958264152, -21.47211967074439
4  …  -23.67688712921159, -23.381703063604775, -25.569049726729915, -22.174
492700908374, -21.205963710445843, -23.82602580673613, -25.202770508150262,
 -22.277563241211876, -22.13013290554024, -24.356553842915503], κ = Gaussia
n kinetic energy (Diagonal), √diag(M⁻¹): [0.0751451380329277, 0.11289106427
66775, 0.10293464891643647, 0.11909523279507261, 0.2915363287195186, 0.2569
6287146135605], ϵ = 0.09541181127874718)
```





## Conclusion

The Lotka-Volterra equation is a "predator-prey" model: it models the populations of two species, one of which is the predator (wolf) and the other the prey (rabbit).
Its solutions are periodic. This page runs each backend at a single ODE solver tolerance, so it does not measure how the estimate depends on the tolerance.


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/BayesianInference","DiffEqBayesLotkaVolterra.jmd")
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
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/BayesianInference/Project.toml`
  [6e4b80f9] BenchmarkTools v1.8.0
  [ebbdde9d] DiffEqBayes v3.17.1
  [459566f4] DiffEqCallbacks v4.20.1
  [31c24e10] Distributions v0.25.136
  [bbc10e6e] DynamicHMC v3.6.2
  [1dea7af3] OrdinaryDiffEq v7.8.4
  [65888b18] ParameterizedFunctions v5.27.3
  [91a5bcdd] Plots v1.41.11
  [731186ca] RecursiveArrayTools v4.8.0
  [31c91b34] SciMLBenchmarks v0.2.3
  [c1514b29] StanSample v7.14.0
  [90137ffa] StaticArrays v1.9.26
  [fce5fe82] Turing v0.49.1
  [37e2e46d] LinearAlgebra v1.12.0
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/BayesianInference/Manifest.toml`
  [47edcb42] ADTypes v1.25.1
  [14f7f29c] AMD v0.5.4
  [621f4979] AbstractFFTs v1.5.0
  [80f14c24] AbstractMCMC v5.22.0
  [7a57a42e] AbstractPPL v0.15.7
  [6e696c72] AbstractPlutoDingetjes v1.4.1
  [1520ce14] AbstractTrees v0.4.5
  [7d9f7c33] Accessors v0.1.46
  [79e6a3ab] Adapt v4.8.1
⌅ [0bf59076] AdvancedHMC v0.8.8
⌅ [5b7e9947] AdvancedMH v0.8.10
  [b5ca4192] AdvancedVI v0.7.1
  [66dad0bd] AliasTables v1.1.3
  [dce04be8] ArgCheck v2.5.0
  [ec485272] ArnoldiMethod v0.4.0
  [4fba245c] ArrayInterface v7.31.0
  [4c555306] ArrayLayouts v1.16.2
  [aae01518] BandedMatrices v1.15.0
  [198e06fe] BangBang v0.4.9
  [6e4b80f9] BenchmarkTools v1.8.0
  [e2ed5e7c] Bijections v0.2.2
  [76274a88] Bijectors v0.16.6
  [b2a6c25c] BinaryHeaps v1.1.0
  [caf10ac8] BipartiteGraphs v0.1.16
  [8e7c35d0] BlockArrays v1.11.0
  [70df07ce] BracketingNonlinearSolve v1.17.0
⌃ [336ed68f] CSV v0.10.17
  [d360d2e6] ChainRulesCore v1.27.1
  [0ca39b1e] Chairmarks v1.3.1
  [9e997f8a] ChangesOfVariables v0.1.11
  [944b1d66] CodecZlib v0.7.9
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
⌅ [b429d917] DensityInterface v0.4.0
  [2b5f629d] DiffEqBase v7.23.3
  [ebbdde9d] DiffEqBayes v3.17.1
  [459566f4] DiffEqCallbacks v4.20.1
  [163ba53b] DiffResults v1.1.0
  [b552c78f] DiffRules v1.18.1
  [a0c0ee7d] DifferentiationInterface v0.7.22
  [0703355e] DimensionalData v0.30.3
  [b4f34e82] Distances v0.10.12
  [31c24e10] Distributions v0.25.136
⌅ [ffbed154] DocStringExtensions v0.9.5
  [5b8099bc] DomainSets v0.8.3
  [bbc10e6e] DynamicHMC v3.6.2
  [366bfd00] DynamicPPL v0.42.20
  [7c1d4256] DynamicPolynomials v0.7.1
  [cad2338a] EllipticalSliceSampling v2.0.0
  [4e289a0a] EnumX v1.0.7
  [f151be2c] EnzymeCore v0.8.31
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [55351af7] ExproniconLite v0.10.16
  [411431e0] Extents v0.1.6
  [c87230d0] FFMPEG v0.4.6
  [7034ab61] FastBroadcast v2.0.0
  [9aa1b823] FastClosures v0.3.2
  [a4df4552] FastPower v1.5.3
  [48062228] FilePathsBase v0.9.25
  [1a297f60] FillArrays v1.19.0
  [64ca27bc] FindFirstFunctions v3.4.2
  [6a86dc24] FiniteDiff v2.33.1
  [53c48c17] FixedPointNumbers v0.9.4
⌅ [4a37a8b9] FlexiChains v0.6.46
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
  [3263718b] ImplicitDiscreteSolve v2.3.1
  [d25df0c9] Inflate v0.1.5
  [22cec73e] InitialValues v0.3.1
⌅ [842dd82b] InlineStrings v1.4.6
  [18e54dd8] IntegerMathUtils v0.1.4
  [85a1e053] Interfaces v0.3.2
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
  [ba0b0d4f] Krylov v0.10.14
  [2faa5264] LHLFactorization v2.6.0
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.18
  [21706172] LazyJLLWrappers v1.2.7
  [1fad7336] LazyStack v0.1.3
  [1d6d02ad] LeftChildRightSiblingTrees v0.3.0
  [6f1fad26] Libtask v0.9.19
⌃ [87fe0de2] LineSearch v0.1.22
  [d3d80556] LineSearches v7.8.2
  [7ed4a6bd] LinearSolve v5.26.1
  [6fdf6af0] LogDensityProblems v2.2.1
  [996a588d] LogDensityProblemsAD v1.13.2
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [be115224] MCMCDiagnosticTools v0.3.20
  [1914dd2f] MacroTools v0.5.17
  [dbb5928d] MappedArrays v0.4.3
  [a3da1e36] MatchMaker v1.3.3
  [bb5d69b7] MaybeInplace v0.1.9
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
  [dbe65cb8] MistyClosures v2.1.0
  [961ee093] ModelingToolkit v11.49.1
⌃ [7771a370] ModelingToolkitBase v1.86.0
  [6bb917b9] ModelingToolkitTearing v1.20.10
  [2e0e35c7] Moshi v0.3.13
  [46d2c3a1] MuladdMacro v0.2.8
  [102ac46a] MultivariatePolynomials v0.6.7
  [ffc61752] Mustache v1.1.0
  [d8a4904e] MutableArithmetics v1.9.5
  [d41bc354] NLSolversBase v8.0.1
  [77ba4419] NaNMath v1.2.0
  [d9ec5142] NamedTupleTools v0.14.3
  [8913a72c] NonlinearSolve v4.34.1
⌃ [be0214bd] NonlinearSolveBase v2.59.0
  [5959db7a] NonlinearSolveFirstOrder v2.11.3
  [9a2c21bd] NonlinearSolveQuasiNewton v1.17.2
  [26075421] NonlinearSolveSpectralMethods v1.9.1
  [6fe1bfb0] OffsetArrays v1.18.0
  [429524aa] Optim v2.3.2
  [3bd65402] Optimisers v0.4.14
  [7f7a1694] Optimization v5.9.3
  [bca83a33] OptimizationBase v5.11.2
  [36348300] OptimizationOptimJL v0.4.27
  [bac558e1] OrderedCollections v2.0.3
  [1dea7af3] OrdinaryDiffEq v7.8.4
  [6ad6398a] OrdinaryDiffEqBDF v2.7.1
⌃ [bbf590c4] OrdinaryDiffEqCore v4.23.4
  [50262376] OrdinaryDiffEqDefault v2.6.4
  [4302a76b] OrdinaryDiffEqDifferentiation v3.16.3
  [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.13.1
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.9.4
  [b4bd8bb3] OrdinaryDiffEqRosenbrockTableaus v2.4.2
  [2d112036] OrdinaryDiffEqSDIRK v2.11.3
  [b1df2697] OrdinaryDiffEqTsit5 v2.2.1
  [79d7bb75] OrdinaryDiffEqVerner v2.5.4
  [90014a1f] PDMats v0.11.41
  [65888b18] ParameterizedFunctions v5.27.3
  [d96e819e] Parameters v0.13.1
⌅ [69de0a69] Parsers v2.8.11
  [569bd051] PartitionedDistributions v0.1.2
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
  [74087812] Random123 v1.7.1
  [e6cf234a] RandomNumbers v1.6.0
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
  [727e6d20] SimpleNonlinearSolve v2.15.2
  [699a6c99] SimpleTraits v0.9.6
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
  [a57abbd0] SparseColumnPivotedQR v2.2.1
  [9f842d2f] SparseConnectivityTracer v1.2.5
  [0a514795] SparseMatrixColorings v0.4.30
  [276daf66] SpecialFunctions v2.9.2
  [d9f839d0] SpecializedDeepcopy v0.3.1
⌃ [d0ee94f6] StanBase v4.14.0
  [c1514b29] StanSample v7.14.0
  [0c0c59c1] StarAlgebras v0.4.7
  [64909d44] StateSelection v1.11.1
  [90137ffa] StaticArrays v1.9.26
  [1e83bf80] StaticArraysCore v1.4.5
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
  [2913bbd2] StatsBase v0.34.14
  [4c63d2b9] StatsFuns v2.3.1
  [5e0ebb24] Strided v2.7.3
  [4db3bf67] StridedViews v0.5.8
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
  [2efcf032] SymbolicIndexingInterface v0.3.59
  [19f23fe9] SymbolicLimits v1.3.6
⌃ [d1185830] SymbolicUtils v4.58.3
  [0c5d862f] Symbolics v7.55.1
  [ab02a1b2] TableOperations v1.3.0
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [02d47bb6] TensorCast v0.4.9
  [62fd8b95] TensorCore v0.1.1
  [8ea1fca8] TermInterface v2.0.1
  [5d786b92] TerminalLoggers v0.1.8
  [a759f4b9] TimerOutputs v1.2.3
  [3bb67fe8] TranscodingStreams v0.11.3
  [84d833dd] TransformVariables v0.8.30
  [f9bc47f6] TransformedLogDensities v1.1.1
  [24ddb15e] TransmuteDims v0.1.17
  [781d530d] TruncatedStacktraces v1.4.0
  [9d95972d] TupleTools v1.6.2
  [fce5fe82] Turing v0.49.1
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
  [41fe7b60] Unzip v0.2.0
  [d30d5f5c] WeakCacheSets v0.1.1
⌅ [ea10d353] WeakRefStrings v1.4.3
  [44d3d7a6] Weave v0.10.12
  [76eceee3] WorkerUtilities v1.6.1
  [ddb6d928] YAML v0.4.18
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

