---
author: "Vaibhav Dixit, Chris Rackauckas"
title: "Lorenz Bayesian Parameter Estimation Benchmarks"
---


## Parameter estimation of Lorenz Equation using DiffEqBayes.jl

```julia
using DiffEqBayes
using DiffEqCallbacks, StaticArrays
using Distributions, StanSample, DynamicHMC, Turing
using OrdinaryDiffEq, RecursiveArrayTools, ParameterizedFunctions, DiffEqCallbacks
using Plots, LinearAlgebra
```


```julia
"""Print elapsed sampling time, allocated bytes, and the Turing chain."""
function display_ess_per_sec(chain, timed)
    println("Elapsed time: $(round(timed.time; digits=2)) seconds")
    println("Allocated: $(round(timed.bytes / 2^30; digits=3)) GiB ($(timed.bytes) bytes)")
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
g1 = @ode_def LorenzExample begin
    dx = σ*(y-x)
    dy = x*(ρ-z) - y
    dz = x*y - β*z
end σ ρ β
```

```
Main.var"##WeaveSandBox#277".LorenzExample{Main.var"##WeaveSandBox#277".var
"###ParameterizedDiffEqFunction#279", Main.var"##WeaveSandBox#277".var"###P
arameterizedTGradFunction#280", Main.var"##WeaveSandBox#277".var"###Paramet
erizedJacobianFunction#281", Nothing, Nothing, ModelingToolkitBase.System}(
Main.var"##WeaveSandBox#277".var"##ParameterizedDiffEqFunction#279", Linear
Algebra.UniformScaling{Bool}(true), nothing, Main.var"##WeaveSandBox#277".v
ar"##ParameterizedTGradFunction#280", Main.var"##WeaveSandBox#277".var"##Pa
rameterizedJacobianFunction#281", nothing, nothing, nothing, nothing, nothi
ng, nothing, nothing, [:x, :y, :z], :t, nothing, Model ##Parameterized#278:
Equations (3):
  3 standard: see equations(##Parameterized#278)
Unknowns (3): see unknowns(##Parameterized#278)
  x(t)
  y(t)
  z(t)
Parameters (3): see parameters(##Parameterized#278)
  σ
  ρ
  β, nothing, nothing)
```



```julia
r0 = [1.0; 0.0; 0.0]
tspan = (0.0, 30.0)
p = [10.0, 28.0, 2.66]
```

```
3-element Vector{Float64}:
 10.0
 28.0
  2.66
```



```julia
prob = ODEProblem(g1, r0, tspan, p)
sol = solve(prob, Tsit5())
```

```
retcode: Success
Interpolation: specialized 4th order "free" interpolation
t: 364-element Vector{Float64}:
  0.0
  3.5678604836301404e-5
  0.0011574260051710587
  0.005405095833270574
  0.01214106034537999
  0.020876928125863524
  0.03292477173073332
  0.0485317093926232
  0.06877405101922185
  0.09442447614750488
  ⋮
 29.511920897334736
 29.591078208121246
 29.663970123528035
 29.72931148055473
 29.789230625469727
 29.8485619808039
 29.915123991015587
 29.985337289203805
 30.0
u: 364-element Vector{Vector{Float64}}:
 [1.0, 0.0, 0.0]
 [0.9996434557625105, 0.0009988049817849054, 1.7814349300524496e-8]
 [0.9886785058957208, 0.032204431321533396, 1.85153755068939e-5]
 [0.9513250201902371, 0.14712397451336104, 0.0003860645094758697]
 [0.9046974540581714, 0.32033438524753954, 0.0018274640639723697]
 [0.8649007261955263, 0.5325522463639134, 0.005041072708505225]
 [0.8434262277539093, 0.8114884520234666, 0.011674201316627738]
 [0.8651359412551674, 1.1672401875501848, 0.02407762844660424]
 [0.9658199660078175, 1.6533217027941867, 0.048140838941492174]
 [1.203255847467135, 2.3716023465261054, 0.09876625737773014]
 ⋮
 [7.205934757736707, 13.334809365488345, 11.559464677346016]
 [13.135714213585466, 21.08454105008175, 22.43279600673866]
 [16.58370951547727, 15.96762191479641, 38.85133250585032]
 [12.577367264592544, 2.3599707126822347, 40.882962820171684]
 [6.284853001776383, -3.2797321042618686, 34.4032283085869]
 [1.7570225985541275, -3.945813204468602, 28.605297899043194]
 [-0.9462779754968406, -3.7309586307430447, 23.912595244037586]
 [-2.4474820334842096, -4.228004116051015, 20.287097684796063]
 [-2.7064945657227133, -4.467745609761166, 19.67221588151316]
```



```julia
sr0 = SA[1.0; 0.0; 0.0]
tspan = (0.0, 30.0)
sp = SA[10.0, 28.0, 2.66]
sprob = ODEProblem{false, SciMLBase.FullSpecialize}(g1, sr0, tspan, sp)
sol = solve(sprob, Tsit5())
```

```
retcode: Success
Interpolation: specialized 4th order "free" interpolation
t: 364-element Vector{Float64}:
  0.0
  3.5678604836301404e-5
  0.0011574260051710587
  0.005405095833270574
  0.01214106034537999
  0.020876928125863524
  0.03292477173073332
  0.0485317093926232
  0.06877405101922185
  0.09442447614750488
  ⋮
 29.511920897334736
 29.591078208121246
 29.663970123528035
 29.72931148055473
 29.789230625469727
 29.8485619808039
 29.915123991015587
 29.985337289203805
 30.0
u: 364-element Vector{StaticArraysCore.SVector{3, Float64}}:
 [1.0, 0.0, 0.0]
 [0.9996434557625105, 0.0009988049817849054, 1.7814349300524496e-8]
 [0.9886785058957208, 0.032204431321533396, 1.85153755068939e-5]
 [0.9513250201902371, 0.14712397451336104, 0.0003860645094758697]
 [0.9046974540581714, 0.32033438524753954, 0.0018274640639723697]
 [0.8649007261955263, 0.5325522463639134, 0.005041072708505225]
 [0.8434262277539093, 0.8114884520234666, 0.011674201316627738]
 [0.8651359412551674, 1.1672401875501848, 0.02407762844660424]
 [0.9658199660078175, 1.6533217027941867, 0.048140838941492174]
 [1.203255847467135, 2.3716023465261054, 0.09876625737773014]
 ⋮
 [7.205934757736707, 13.334809365488345, 11.559464677346016]
 [13.135714213585466, 21.08454105008175, 22.43279600673866]
 [16.58370951547727, 15.96762191479641, 38.85133250585032]
 [12.577367264592544, 2.3599707126822347, 40.882962820171684]
 [6.284853001776383, -3.2797321042618686, 34.4032283085869]
 [1.7570225985541275, -3.945813204468602, 28.605297899043194]
 [-0.9462779754968406, -3.7309586307430447, 23.912595244037586]
 [-2.4474820334842096, -4.228004116051015, 20.287097684796063]
 [-2.7064945657227133, -4.467745609761166, 19.67221588151316]
```





#### Generating data for bayesian estimation of parameters from the obtained solutions using the `Tsit5` algorithm by adding random noise to it.

```julia
t = collect(range(1, stop = 30, length = 30))
sig = 0.49
data = convert(Array, VectorOfArray([(sol(t[i]) + sig*randn(3)) for i in 1:length(t)]))
```

```
3×30 Matrix{Float64}:
 -9.22895  -7.90992  -7.62157   -9.40279  …  14.2803  -2.04154  -3.0877
 -8.61496  -8.9242   -7.94721  -11.0493      19.4398   1.5978   -4.47139
 28.9578   25.4304   28.4083    27.2604      30.7011  27.2198   19.7793
```





#### Plots of the generated data and the actual data.

```julia
Plots.scatter(t, data[1, :], markersize = 4, color = :purple)
Plots.scatter!(t, data[2, :], markersize = 4, color = :yellow)
Plots.scatter!(t, data[3, :], markersize = 4, color = :black)
plot!(sol)
```

![](figures/DiffEqBayesLorenz_9_1.png)



#### Uncertainty Quantification plot is used to decide the tolerance for the differential equation.

```julia
cb = AdaptiveProbIntsUncertainty(5)
monte_prob = EnsembleProblem(prob)
sim = solve(
    monte_prob, Tsit5(), trajectories = 100, callback = cb, reltol = 1e-5, abstol = 1e-5)
plot(sim, vars = (0, 1), linealpha = 0.4)
```

![](figures/DiffEqBayesLorenz_10_1.png)

```julia
cb = AdaptiveProbIntsUncertainty(5)
monte_prob = EnsembleProblem(prob)
sim = solve(
    monte_prob, Tsit5(), trajectories = 100, callback = cb, reltol = 1e-6, abstol = 1e-6)
plot(sim, vars = (0, 1), linealpha = 0.4)
```

![](figures/DiffEqBayesLorenz_11_1.png)

```julia
cb = AdaptiveProbIntsUncertainty(5)
monte_prob = EnsembleProblem(prob)
sim = solve(
    monte_prob, Tsit5(), trajectories = 100, callback = cb, reltol = 1e-8, abstol = 1e-8)
plot(sim, vars = (0, 1), linealpha = 0.4)
```

![](figures/DiffEqBayesLorenz_12_1.png)

```julia
priors = [truncated(Normal(10, 2), 1, 15), truncated(Normal(30, 5), 1, 45),
    truncated(Normal(2.5, 0.5), 1, 4)]
```

```
3-element Vector{Distributions.Truncated{Distributions.Normal{Float64}, Dis
tributions.Continuous, Float64, Float64, Float64}}:
 truncated(Normal(10.0, 2.0), 1.0, 15.0)
 truncated(Normal(30.0, 5.0), 1.0, 45.0)
 truncated(Normal(2.5, 0.5), 1.0, 4.0)
```





## Using Stan.jl backend

Lorenz equation is a chaotic system hence requires very low tolerance to be estimated in a reasonable way, we use 1e-8 obtained from the uncertainty plots. Use of truncated priors is necessary to prevent Stan from stepping into negative and other improbable areas.

We use `adapt_delta = 0.85` (slightly above Stan's default of 0.8) consistently across the Stan and Turing backends for a fair comparison.
Stan infers a separate noise parameter per data dimension (3 for the 3D Lorenz system).

```julia
@time bayesian_result_stan = stan_inference(
    prob, :rk45, t, data, priors;
    solve_kwargs = Dict(:reltol => 1e-8, :abstol => 1e-8),
    sample_kwargs = Dict(:delta => 0.85),
    vars = (DiffEqBayes.StanODEData(), InverseGamma(2, 3)))
```

```
1428.904008 seconds (4.93 M allocations: 241.285 MiB, 0.00% gc time, 0.09% 
compilation time)
1439.447368 seconds (17.57 M allocations: 872.235 MiB, 0.00% gc time, 0.32%
 compilation time: 3% of which was recompilation)
1000×6 DataFrame
  Row │ sigma1.1  sigma1.2  sigma1.3  theta_1   theta_2  theta_3
      │ Float64   Float64   Float64   Float64   Float64  Float64
──────┼──────────────────────────────────────────────────────────
    1 │  5.91761   8.44993   6.40435   9.3615   23.0066  2.35208
    2 │  7.09866   7.08881   6.995     8.46383  23.093   2.42647
    3 │  8.64904   8.48526   6.38839   8.66556  23.102   2.40174
    4 │  8.6064    8.40139   6.4897   10.3375   22.8184  2.30061
    5 │  5.93382   8.2549    6.63528   8.89424  23.0268  2.37357
    6 │  7.04826   7.72985   6.88049  10.5627   22.8395  2.28768
    7 │  7.04084   7.72347   6.88963  10.471    22.9451  2.28496
    8 │  7.09572   7.93104   7.17576   9.96349  22.6004  2.31333
  ⋮   │    ⋮         ⋮         ⋮         ⋮         ⋮        ⋮
  994 │  6.25237   9.70337   7.69962   8.90371  22.8472  2.37009
  995 │  8.72203   6.8543    5.6079   10.2806   22.803   2.30257
  996 │  8.36959   7.16337   5.70039   8.62072  23.0956  2.39853
  997 │  8.26629   7.04903   5.1123    8.75584  23.0995  2.3768
  998 │  7.79407   7.6882    6.93642  10.0557   22.7605  2.29899
  999 │  8.73724   8.41358   5.94802   8.64639  23.0185  2.40157
 1000 │  5.66433   7.60182   7.86243   9.24418  22.8679  2.36749
                                                 985 rows omitted
```





Stan's internal timing (excluding data serialization and CSV parsing):

```julia
display_stan_timing(bayesian_result_stan)
```

```
Chain 1 timing (from Stan CSV):
  Elapsed Time: 583.252 seconds (Warm-up)
  844.26 seconds (Sampling)
  1427.51 seconds (Total)
```





### Direct Turing.jl

We use per-dimension noise parameters (matching Stan) with `InverseGamma(2, 3)` priors on each `σ`.
The model solves the same static-array problem `sprob` with `Vern9` at `reltol = abstol = 1e-8` that the
DiffEqBayes Turing backend below is given, so the two runs differ only in how the Turing model is written.

```julia
@model function fitlorenz(data, prob)
    # Prior distributions.
    σ ~ filldist(InverseGamma(2, 3), 3)
    σ_param ~ truncated(Normal(10, 2), 1, 15)
    ρ ~ truncated(Normal(30, 5), 1, 45)
    β ~ truncated(Normal(2.5, 0.5), 1, 4)

    # Simulate Lorenz model.
    p = SA[σ_param, ρ, β]
    _prob = remake(prob, p = p)
    predicted = solve(_prob, Vern9(); saveat = t, reltol = 1e-8, abstol = 1e-8)

    # Observations.
    for i in axes(data, 2)
        data[:, i] ~ _mvn(predicted(t[i]), σ)
    end

    return nothing
end

model = fitlorenz(data, sprob)

# Warmup run to compile all code paths before timing
sample(model, Turing.NUTS(0.85), 10; progress = false)

timed_turing_direct = @timed chain = sample(model, Turing.NUTS(0.85), 10_000; progress = false)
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
│ Parameters (4) ── AbstractPPL.VarName                                    
    │
│  Vector{Float64}  σ (3,)                                                 
    │
│  Float64          σ_param, ρ, β                                          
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
display_ess_per_sec(chain, timed_turing_direct)
```

```
Elapsed time: 826.56 seconds
Allocated: 247.162 GiB (265387797600 bytes)
╭─FlexiChain (10000 iterations, 1 chain) ──────────────────────────────────
────╮
│ ↓ iter  = 1001:11000                                                     
    │
│ → chain = 1:1                                                            
    │
│                                                                          
    │
│ Parameters (4) ── AbstractPPL.VarName                                    
    │
│  Vector{Float64}  σ (3,)                                                 
    │
│  Float64          σ_param, ρ, β                                          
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





### Using Turing.jl backend

```julia
# DiffEqBayes captures `likelihood` inside its Turing model, so both calls below
# must pass the same callable for the warmup to compile the timed specialization.
lorenz_likelihood(u, p, t, σ) = _mvn(u, σ)

# Warmup run to compile all code paths before timing, matching the direct model above
turing_inference(
    sprob, Vern9(), t, data, priors;
    syms = [:σ_param, :ρ, :β],
    sample_args = (sampler = Turing.NUTS(0.85), num_samples = 10),
    solve_kwargs = Dict(:reltol => 1e-8, :abstol => 1e-8),
    likelihood = lorenz_likelihood,
    likelihood_dist_priors = [InverseGamma(2, 3), InverseGamma(2, 3), InverseGamma(2, 3)])

timed_turing_backend = @timed bayesian_result_turing = turing_inference(
    sprob, Vern9(), t, data, priors;
    syms = [:σ_param, :ρ, :β],
    sample_args = (sampler = Turing.NUTS(0.85), num_samples = 10_000),
    solve_kwargs = Dict(:reltol => 1e-8, :abstol => 1e-8),
    likelihood = lorenz_likelihood,
    likelihood_dist_priors = [InverseGamma(2, 3), InverseGamma(2, 3), InverseGamma(2, 3)])
bayesian_result_turing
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
│ Parameters (4) ── AbstractPPL.VarName                                    
    │
│  Float64          σ_param, ρ, β                                          
    │
│  Vector{Float64}  σ (3,)                                                 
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





The direct model above and this backend solve the same problem with the same sampler settings, and each
timed run follows a 10-draw warmup that compiles its sampling path. The divergent-transition counts printed
below show whether the two samplers took similar paths through the posterior; on this chaotic problem the
counts can differ by orders of magnitude, in which case the wall times are not like-for-like measurements
of the same trajectory:

```julia
println("Direct Turing model: $(round(timed_turing_direct.time; digits=2)) s, ",
    "$(round(timed_turing_direct.bytes / 2^30; digits=3)) GiB allocated, ",
    sum(chain[:numerical_error]), " divergent transitions")
println("DiffEqBayes backend: $(round(timed_turing_backend.time; digits=2)) s, ",
    "$(round(timed_turing_backend.bytes / 2^30; digits=3)) GiB allocated, ",
    sum(bayesian_result_turing[:numerical_error]), " divergent transitions")
println("Backend / direct: $(round(timed_turing_backend.time / timed_turing_direct.time; sigdigits=2))x time, ",
    "$(round(timed_turing_backend.bytes / timed_turing_direct.bytes; sigdigits=2))x allocated")
```

```
Direct Turing model: 826.56 s, 247.162 GiB allocated, 4095 divergent transi
tions
DiffEqBayes backend: 2456.08 s, 1144.968 GiB allocated, 47 divergent transi
tions
Backend / direct: 3.0x time, 4.6x allocated
```





### Using DynamicHMC.jl backend

```julia
@time bayesian_result_dynamichmc = dynamichmc_inference(
    prob, Tsit5(), t, data, priors; solve_kwargs = (reltol = 1e-8, abstol = 1e-8))
```

```
191.914986 seconds (206.81 M allocations: 20.569 GiB, 1.00% gc time, 2.10% 
compilation time)
(posterior = [(parameters = [5.85861430747863, 20.660301561577445, 1.436107
2712500735], σ = [6.359610187394621, 5.600967526243873, 8.061286366821179])
, (parameters = [5.902503845333398, 20.663855641102113, 1.4427155180636715]
, σ = [6.4854189932406685, 6.151779200816014, 7.9991322451127935]), (parame
ters = [5.840350262318792, 20.723832149934342, 1.43855698787703], σ = [6.82
7438505023601, 6.145335775928797, 8.30809644131582]), (parameters = [5.8537
46309746151, 20.792340377271955, 1.4450362967396886], σ = [6.45705868107440
75, 6.193783125251297, 8.191021110346421]), (parameters = [5.87298849117431
1, 20.702454226440178, 1.4409142819498837], σ = [5.506228279054337, 6.87112
8575120796, 7.991806904649732]), (parameters = [5.872233078683914, 20.69708
312350067, 1.440461066575657], σ = [5.506427219883639, 6.868093212928947, 7
.996627436447945]), (parameters = [5.761141373843016, 20.90663634204822, 1.
440913109592437], σ = [6.186604586494172, 7.070421915332176, 8.285275920884
619]), (parameters = [5.724568783252761, 20.862045641098355, 1.433561680236
8765], σ = [5.744867402155332, 7.15442855929737, 8.486964459509279]), (para
meters = [5.7565030543831135, 21.01175017150321, 1.4479828724309725], σ = [
5.714085488937762, 6.67634521144848, 8.24139198548861]), (parameters = [5.7
83876810192211, 20.72865827830325, 1.4310325571851341], σ = [5.707430498846
409, 6.4378927988088686, 8.452532116957157])  …  (parameters = [5.437387204
3204265, 21.53413701945358, 1.4493899611634034], σ = [4.573594872074257, 5.
707090927948061, 7.699778524491993]), (parameters = [5.437690167778609, 21.
534999153940838, 1.4494613306919275], σ = [4.573606203794781, 5.70500138056
553, 7.699726124139438]), (parameters = [5.4411511319232275, 21.53387283817
8997, 1.4494733699984417], σ = [4.570534335404315, 5.6998838426242475, 7.70
0284606318176]), (parameters = [5.440718542086506, 21.532486254712474, 1.44
93858891247053], σ = [4.570782481563904, 5.700873191622047, 7.7006262704162
71]), (parameters = [5.439411335769352, 21.533658905689304, 1.4493468527036
19], σ = [4.570247212577805, 5.7028320907867025, 7.700941485368603]), (para
meters = [5.438770504656701, 21.53402208954966, 1.4494419049240508], σ = [4
.569402180926801, 5.7027680177298565, 7.7002754524126935]), (parameters = [
5.438836256551946, 21.535183767808473, 1.4494644650185124], σ = [4.57098419
9476173, 5.704043851325389, 7.7005456590330414]), (parameters = [5.44644314
2024631, 21.532711397637737, 1.4497780268571592], σ = [4.569788282509471, 5
.704779181171386, 7.695668385828441]), (parameters = [5.442254633861699, 21
.526787666313123, 1.4498183492819556], σ = [4.574771700904485, 5.7132500527
072185, 7.680702901034275]), (parameters = [5.43567008823659, 21.5351887642
3246, 1.4496768448035935], σ = [4.5726272532433585, 5.719356758521383, 7.69
0124485762492])], posterior_matrix = [1.7679131093257823 1.7753766414526932
 … 1.6941934297591918 1.692982804277305; 3.0282140599827128 3.0283860697597
54 … 3.0692980975650728 3.0696882839300423; … ; 1.7229393553611954 1.816741
3409246704 … 1.742788047856292 1.743856344264237; 2.087073142645182 2.07933
30664357086 … 2.0387110665437254 2.039936971392054], tree_statistics = Dyna
micHMC.TreeStatisticsNUTS[DynamicHMC.TreeStatisticsNUTS(-313.70222676965847
, 10, reached maximum depth without divergence or turning, 0.99988406928673
92, 1023, DynamicHMC.Directions(0x109b751e)), DynamicHMC.TreeStatisticsNUTS
(-311.68640813667463, 10, reached maximum depth without divergence or turni
ng, 0.9997034004349286, 1023, DynamicHMC.Directions(0x5eb5c274)), DynamicHM
C.TreeStatisticsNUTS(-310.2730745939608, 10, reached maximum depth without 
divergence or turning, 0.9983569388803942, 1023, DynamicHMC.Directions(0x15
7c2e5e)), DynamicHMC.TreeStatisticsNUTS(-311.5360337364104, 10, reached max
imum depth without divergence or turning, 0.9989669602066353, 1023, Dynamic
HMC.Directions(0xa767b1ee)), DynamicHMC.TreeStatisticsNUTS(-313.41572120894
88, 10, reached maximum depth without divergence or turning, 0.990197192849
1163, 1023, DynamicHMC.Directions(0xf1e8e4d7)), DynamicHMC.TreeStatisticsNU
TS(-310.0766160579709, 7, turning at positions 87:102, 0.9970042541385421, 
175, DynamicHMC.Directions(0x51b987b6)), DynamicHMC.TreeStatisticsNUTS(-309
.6671354879397, 10, reached maximum depth without divergence or turning, 0.
9996743848214826, 1023, DynamicHMC.Directions(0x0b28ec67)), DynamicHMC.Tree
StatisticsNUTS(-310.6978148750204, 10, reached maximum depth without diverg
ence or turning, 0.9968101710416516, 1023, DynamicHMC.Directions(0xb8725f4f
)), DynamicHMC.TreeStatisticsNUTS(-313.94287363727767, 10, reached maximum 
depth without divergence or turning, 0.9945497605132939, 1023, DynamicHMC.D
irections(0xdaf9bec4)), DynamicHMC.TreeStatisticsNUTS(-312.1560164231162, 1
0, reached maximum depth without divergence or turning, 0.9982029311669846,
 1023, DynamicHMC.Directions(0x49c77b67))  …  DynamicHMC.TreeStatisticsNUTS
(-304.4072920548376, 9, divergence at position 516, 0.9167401715575475, 543
, DynamicHMC.Directions(0x3f688fe4)), DynamicHMC.TreeStatisticsNUTS(-303.51
25989525165, 5, divergence at position 37, 0.19010921928488048, 51, Dynamic
HMC.Directions(0x0fde6af1)), DynamicHMC.TreeStatisticsNUTS(-306.96274158358
693, 4, turning at positions -9:6, 0.6640751324694217, 15, DynamicHMC.Direc
tions(0x409c4256)), DynamicHMC.TreeStatisticsNUTS(-304.23905684079836, 5, t
urning at positions 46:61, 0.1276349323414171, 63, DynamicHMC.Directions(0x
bcd0fe7d)), DynamicHMC.TreeStatisticsNUTS(-307.26397826384783, 2, divergenc
e at position -4, 0.7138858283839433, 7, DynamicHMC.Directions(0x29fe704b))
, DynamicHMC.TreeStatisticsNUTS(-303.1653782122355, 4, turning at positions
 -6:9, 0.6687362883726403, 15, DynamicHMC.Directions(0xfef7d319)), DynamicH
MC.TreeStatisticsNUTS(-304.5918670542528, 5, turning at positions 30:45, 0.
11802942356681194, 47, DynamicHMC.Directions(0x0c2b29bd)), DynamicHMC.TreeS
tatisticsNUTS(-306.13315755226955, 7, turning at positions -54:73, 0.275121
9259754383, 127, DynamicHMC.Directions(0xd2193249)), DynamicHMC.TreeStatist
icsNUTS(-305.66741512667676, 5, divergence at position -35, 0.3426680180020
309, 35, DynamicHMC.Directions(0xcf694000)), DynamicHMC.TreeStatisticsNUTS(
-305.54456345447534, 5, turning at positions 29:32, 0.7691384354040285, 39,
 DynamicHMC.Directions(0xb2e23878))], logdensities = [-308.9875526639562, -
308.57176799733617, -309.0709738936047, -308.52943594333817, -307.858471271
1916, -307.8333925608579, -308.1265167042903, -308.7168747531687, -309.7018
743860896, -309.4289500165114  …  -301.8481861678926, -301.97162785397694, 
-302.68893332214617, -302.3051978543386, -302.5105556529987, -302.023206167
4087, -302.42805998292187, -302.8145399859586, -303.74176846079746, -303.59
987470288655], κ = Gaussian kinetic energy (Diagonal), √diag(M⁻¹): [0.04877
062566450739, 0.01694847391253529, 0.012557739322743606, 0.1164638199870286
2, 0.08181289790000433, 0.07688318304849993], ϵ = 0.0012271546697444457)
```





## Conclusion

Due to the chaotic nature of Lorenz Equation, it is a very hard problem to estimate as it has the property of exponentially increasing errors.
Its uncertainty plot demonstrates chaotic behavior and exhibits instability for different tolerance values. We use 1e-8 as the tolerance as it makes its uncertainty small enough to be trusted in the `(0,30)` time span.


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/BayesianInference","DiffEqBayesLorenz.jmd")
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

