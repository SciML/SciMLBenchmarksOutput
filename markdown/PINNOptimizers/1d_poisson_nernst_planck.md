---
author: "Kirill Zubov, Zoe McCarthy, Yingbo Ma, Francesco Calisto, Valerio Pagliarino, Simone Azeglio, Luca Bottero, Emmanuel Luján, Valentin Sulzer, Ashutosh Bharambe, Nand Vinchhi, Kaushik Balakrishnan, Devesh Upadhyay, Chris Rackauckas"
title: "Nernst-Planck Equation Physics-Informed Neural Network (PINN) Optimizer Benchmarks"
---


Adapted from [NeuralPDE: Automating Physics-Informed Neural Networks (PINNs) with Error Approximations](https://arxiv.org/abs/2107.09443).
Uses the [NeuralPDE.jl](https://docs.sciml.ai/NeuralPDE/stable/) library from the
[SciML Scientific Machine Learning Open Source Organization](https://sciml.ai/)
for the implementation of physics-informed neural networks (PINNs) and other
science-guided AI techniques.

## Setup

```julia
using NeuralPDE, Integrals, ModelingToolkit, Optimization, OptimizationOptimJL
using Lux, Plots, OptimizationOptimisers
import DomainSets: Interval, infimum, supremum
import Zygote
using ADTypes: AutoZygote
using SymbolicIndexingInterface: getp
using CUDA, LuxCUDA

@assert CUDA.functional() "This benchmark requires a functional CUDA GPU"
println("GPU: ", CUDA.name(CUDA.device()))
# Plain `gpu_device()` converts to Float32, which ruins the finite-difference derivatives
const gpud = gpu_device(Float64)

# Move the network parameters, collocation points and quadrature weights to the GPU
function to_gpu(prob)
    data = Pair[]
    for block in pinn_metadata(prob).blocks, key in (block.xs, block.w)
        key === nothing || push!(data, key => gpud(getp(prob, key)(prob)))
    end
    return remake(prob; u0 = gpud(prob.u0), p = data)
end
```

```
GPU: NVIDIA GeForce RTX 5080
to_gpu (generic function with 1 method)
```



```julia
t_ref = 1.0       # s
x_ref = 0.38      # dm
C_ref = 0.16      # mol/dm^3
Phi_ref = 1.0     # V

epsilon = 78.5    # K
F = 96485.3415    # A s mol^-1
R = 831.0         # kg dm^2 s^-2 K^-1 mol^-1
T = 298.0         # K

z_Na = 1.0        # non-dim
z_Cl = -1.0       # non-dim

D_Na = 0.89e-7    # dm^2 s^−1
D_Cl = 1.36e-7    # dm^2 s^−1

u_Na = D_Na * abs(z_Na) * F / (R * T)
u_Cl = D_Cl * abs(z_Cl) * F / (R * T)

t_max = 0.01 / t_ref    # non-dim
x_max = 0.38 / x_ref    # non-dim
Na_0 = 0.16 / C_ref     # non-dim
Cl_0 = 0.16 / C_ref     # non-dim
Phi_0 = 4.0 / Phi_ref   # non-dim

Na_anode = 0.0            # non-dim
Na_cathode = 2.0 * Na_0   # non-dim
Cl_anode = 1.37 * Cl_0    # non-dim
Cl_cathode = 0.0          # non-dim

Pe_Na = x_ref^2 / (t_ref * D_Na)  # non-dim
Pe_Cl = x_ref^2 / (t_ref * D_Cl)  # non-dim

M_Na = x_ref^2 / (t_ref * Phi_ref * u_Na)  # non-dim
M_Cl = x_ref^2 / (t_ref * Phi_ref * u_Cl)  # non-dim

Po_1 = (epsilon * Phi_ref) / (F * x_ref * C_ref)  # non-dim

dx = 0.01 # non-dim
```

```
0.01
```



```julia
function solve(opt)
    strategy = QuadratureTraining(quadrature_alg = GaussLegendre(n = 20))

    @parameters t, x
    @variables Phi(..), Na(..), Cl(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dxx = Differential(x)^2

    eqs = [
        (Dxx(Phi(t, x)) ~ (1.0 / Po_1) *
                          (z_Na * Na(t, x) + z_Cl * Cl(t, x))),
        (Dt(Na(t, x)) ~
         (1.0 / Pe_Na) * Dxx(Na(t, x))
         +
         z_Na / (abs(z_Na) * M_Na)
         *
         (Dx(Na(t, x)) * Dx(Phi(t, x)) + Na(t, x) * Dxx(Phi(t, x)))),
        (Dt(Cl(t, x)) ~
         (1.0 / Pe_Cl) * Dxx(Cl(t, x))
         +
         z_Cl / (abs(z_Cl) * M_Cl)
         *
         (Dx(Cl(t, x)) * Dx(Phi(t, x)) + Cl(t, x) * Dxx(Phi(t, x))))
    ]

    bcs = [
        Phi(t, 0.0) ~ Phi_0,
        Phi(t, x_max) ~ 0.0,
        Na(0.0, x) ~ Na_0,
        Na(t, 0.0) ~ Na_anode,
        Na(t, x_max) ~ Na_cathode,
        Cl(0.0, x) ~ Cl_0,
        Cl(t, 0.0) ~ Cl_anode,
        Cl(t, x_max) ~ Cl_cathode
    ]

    # Space and time domains ###################################################

    domains = [
        t ∈ Interval(0.0, t_max),
        x ∈ Interval(0.0, x_max)
    ]

    # Neural network, Discretization ###########################################

    dim = length(domains)
    output = length(eqs)
    neurons = 16
    chain1 = Lux.Chain(Lux.Dense(dim, neurons, tanh),
        Lux.Dense(neurons, neurons, tanh),
        Lux.Dense(neurons, neurons, tanh),
        Lux.Dense(neurons, 1))
    chain2 = Lux.Chain(Lux.Dense(dim, neurons, tanh),
        Lux.Dense(neurons, neurons, tanh),
        Lux.Dense(neurons, neurons, tanh),
        Lux.Dense(neurons, 1))
    chain3 = Lux.Chain(Lux.Dense(dim, neurons, tanh),
        Lux.Dense(neurons, neurons, tanh),
        Lux.Dense(neurons, neurons, tanh),
        Lux.Dense(neurons, 1))

    discretization = PhysicsInformedNN([chain1, chain2, chain3], strategy)

    indvars = [t, x]   #physically independent variables
    depvars = [Phi(t, x), Na(t, x), Cl(t, x)]       #dependent (target) variable

    @named pde_system = PDESystem(eqs, bcs, domains, indvars, depvars)
    prob = to_gpu(discretize(pde_system, discretization; adtype = AutoZygote()))

    loss = []
    times = Float64[]
    callback_ns = Ref(UInt64(0))
    start_ns = time_ns()

    cb = function (_, l)
        sample_ns = time_ns()
        push!(times, (sample_ns - start_ns - callback_ns[]) / 1e9)
        #println("Current loss for $opt is: $l")
        push!(loss, l)
        callback_ns[] += time_ns() - sample_ns
        return false
    end

    if opt == "both"
        res = Optimization.solve(prob, ADAM(); callback = cb, maxiters = 50)
        prob = remake(prob, u0 = res.original_sol.u)
        res = Optimization.solve(prob, BFGS(); callback = cb, maxiters = 150)
    else
        res = Optimization.solve(prob, opt; callback = cb, maxiters = 200)
    end

    return loss, times #add numeric solution
end
```

```
solve (generic function with 1 method)
```



```julia
opt1 = Optimisers.ADAM()
opt2 = Optimisers.ADAM(0.005)
opt3 = Optimisers.ADAM(0.05)
opt4 = Optimisers.RMSProp()
opt5 = Optimisers.RMSProp(0.005)
opt6 = Optimisers.RMSProp(0.05)
opt7 = OptimizationOptimJL.BFGS()
opt8 = OptimizationOptimJL.LBFGS()
```

```
Optim.LBFGS{Nothing, LineSearches.InitialStatic{Float64}, LineSearches.Hage
rZhang{Float64, Base.RefValue{Bool}}, Returns{Nothing}}(10, LineSearches.In
itialStatic{Float64}(1.0, false), LineSearches.HagerZhang{Float64, Base.Ref
Value{Bool}}(0.1, 0.9, Inf, 5.0, 1.0e-6, 0.6666666666666666, 50, 0.1, 0, Ba
se.RefValue{Bool}(false), nothing, false), nothing, Returns{Nothing}(nothin
g), Optim.Flat(), true)
```





## Solve

```julia
loss_1, times_1 = solve(opt1)
loss_2, times_2 = solve(opt2)
loss_3, times_3 = solve(opt3)
loss_4, times_4 = solve(opt4)
loss_5, times_5 = solve(opt5)
loss_6, times_6 = solve(opt6)
loss_7, times_7 = solve(opt7)
loss_8, times_8 = solve(opt8)
loss_9, times_9 = solve("both")
```

```
(Any[414.35211279467524, 148.29827268074337, 44.61264791524464, 63.59925792
478567, 118.66646631424364, 141.51957770566008, 122.99389090454783, 84.2484
1708046736, 48.97615625775162, 32.07615444518507  …  0.992259658322793, 0.9
605846970769454, 0.9312449829675484, 0.8838739609909264, 0.8021519647664519
, 0.7823475396245865, 0.7385921530624303, 0.7084102922287497, 0.68650349237
46957, 0.6747351609719618], [0.030834478, 0.061124213, 0.090117762, 0.11912
2749, 0.148839509, 0.362482402, 0.391378382, 0.430244247, 0.470774843, 0.51
0312476  …  45.934669032, 46.050977663, 46.165913821, 46.281976626, 46.3705
55949, 46.487120275, 46.660942021, 46.777675539, 46.881466172, 46.984446371
])
```





## Results

Elapsed time covers optimizer setup and all work up to each loss sample, excluding
time spent recording samples in the callback. Nonpositive elapsed times are omitted
from the logarithmic time plot.

```julia
plot_times = [map(t -> t <= 0 ? NaN : t, times) for times in
    (times_1, times_2, times_3, times_4, times_5, times_6, times_7, times_8, times_9)]
p = plot(plot_times,
    [loss_1, loss_2, loss_3, loss_4, loss_5, loss_6, loss_7, loss_8, loss_9],
    xlabel = "time (s)",
    ylabel = "loss",
    xscale = :log10,
    yscale = :log10,
    labels = ["ADAM(0.001)" "ADAM(0.005)" "ADAM(0.05)" "RMSProp(0.001)" "RMSProp(0.005)" "RMSProp(0.05)" "BFGS()" "LBFGS()" "ADAM + BFGS"],
    legend = :bottomleft,
    linecolor = ["#2660A4" "#4CD0F4" "#FEC32F" "#F763CD" "#44BD79" "#831894" "#A6ED18" "#980000" "#FF912B"])
```

![](figures/1d_poisson_nernst_planck_6_1.png)

```julia
p = plot([loss_1, loss_2, loss_3, loss_4, loss_5, loss_6, loss_7, loss_8, loss_9[2:end]],
    xlabel = "iterations",
    ylabel = "loss",
    yscale = :log10,
    labels = ["ADAM(0.001)" "ADAM(0.005)" "ADAM(0.05)" "RMSProp(0.001)" "RMSProp(0.005)" "RMSProp(0.05)" "BFGS()" "LBFGS()" "ADAM + BFGS"],
    legend = :bottomleft,
    linecolor = ["#2660A4" "#4CD0F4" "#FEC32F" "#F763CD" "#44BD79" "#831894" "#A6ED18" "#980000" "#FF912B"])
```

![](figures/1d_poisson_nernst_planck_7_1.png)

```julia
@show loss_1[end], loss_2[end], loss_3[end], loss_4[end], loss_5[end],
loss_6[end], loss_7[end], loss_8[end], loss_9[end]
```

```
(loss_1[end], loss_2[end], loss_3[end], loss_4[end], loss_5[end], loss_6[en
d], loss_7[end], loss_8[end], loss_9[end]) = (14.24285685013923, 8.84071296
5663478, 8.256644664436525, 13.145683011394167, 21.333354470718874, 11.7451
48620293271, 0.18241197393656688, 2.590692464630364, 0.6747351609719618)
(14.24285685013923, 8.840712965663478, 8.256644664436525, 13.14568301139416
7, 21.333354470718874, 11.745148620293271, 0.18241197393656688, 2.590692464
630364, 0.6747351609719618)
```




## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/PINNOptimizers","1d_poisson_nernst_planck.jmd")
```

Computer Information:

```
Julia Version 1.11.9
Commit 53a02c0720c (2026-02-06 00:27 UTC)
Build Info:
  Official https://julialang.org/ release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 10 × AMD Ryzen 5 9600X 6-Core Processor
  WORD_SIZE: 64
  LLVM: libLLVM-16.0.6 (ORCJIT, generic)
Threads: 10 default, 0 interactive, 5 GC (on 10 virtual cores)
Environment:
  JULIA_NUM_THREADS = auto

```

Package Information:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/PINNOptimizers/Project.toml`
⌃ [47edcb42] ADTypes v1.25.0
⌃ [052768ef] CUDA v6.2.2
⌅ [5b8099bc] DomainSets v0.7.18
⌃ [de52edbc] Integrals v5.6.0
⌃ [b2108857] Lux v1.31.6
⌃ [d0bbae9a] LuxCUDA v0.3.6
⌃ [7e8f7934] MLDataDevices v1.18.0
⌃ [961ee093] ModelingToolkit v11.48.0
⌃ [315f7962] NeuralPDE v7.7.1
⌃ [7f7a1694] Optimization v5.9.1
⌃ [36348300] OptimizationOptimJL v0.4.24
⌃ [42dfb2eb] OptimizationOptimisers v0.3.27
  [91a5bcdd] Plots v1.41.11
⌃ [31c91b34] SciMLBenchmarks v0.2.2
⌃ [2efcf032] SymbolicIndexingInterface v0.3.57
⌃ [e88e6eb3] Zygote v0.7.22
Info Packages marked with ⌃ and ⌅ have new versions available. Those with ⌃ may be upgradable, but those with ⌅ are restricted by compatibility constraints from upgrading. To see why use `status --outdated`
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/PINNOptimizers/Manifest.toml`
⌃ [47edcb42] ADTypes v1.25.0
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
⌃ [a9b6321e] Atomix v1.2.1
⌃ [ab4f0b2a] BFloat16s v0.6.5
  [aae01518] BandedMatrices v1.15.0
  [e2ed5e7c] Bijections v0.2.2
  [b2a6c25c] BinaryHeaps v1.1.0
⌃ [caf10ac8] BipartiteGraphs v0.1.15
  [62783981] BitTwiddlingConvenienceFunctions v0.1.6
  [8e7c35d0] BlockArrays v1.11.0
⌃ [70df07ce] BracketingNonlinearSolve v1.14.1
⌅ [fa961155] CEnum v0.5.0
  [2a0fbf3d] CPUSummary v0.2.7
⌃ [052768ef] CUDA v6.2.2
⌅ [bd0ed864] CUDACore v6.2.2
⌅ [9ec180c6] CUDATools v6.2.2
  [1af6417a] CUDA_Runtime_Discovery v2.1.2
⌅ [9e67e8f6] CUPTI v6.2.2
⌃ [082447d4] ChainRules v1.74.15
⌃ [d360d2e6] ChainRulesCore v1.27.0
  [35d6a980] ColorSchemes v3.32.0
⌃ [3da002f7] ColorTypes v0.12.5
  [c3611d14] ColorVectorSpace v0.11.3
⌃ [5ae59095] Colors v0.13.4
⌅ [861a8166] Combinatorics v1.0.2
⌃ [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
⌃ [f70d9fcc] CommonWorldInvalidations v1.2.2
  [34da2185] Compat v4.18.1
⌃ [b0b7db55] ComponentArrays v0.15.51
  [b152e2b5] CompositeTypes v0.1.4
  [a33af91c] CompositionsBase v0.1.2
⌃ [2569d6c7] ConcreteStructs v0.2.8
  [88cd18e8] ConsoleProgressMonitor v0.1.2
  [187b0558] ConstructionBase v1.6.1
  [d38c429a] Contour v0.6.3
  [adafc99b] CpuId v0.3.3
  [a8cc5b0e] Crayons v4.2.0
  [667455a9] Cubature v1.5.1
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [8bb1440f] DelimitedFiles v1.9.1
⌃ [2b5f629d] DiffEqBase v7.23.1
⌃ [459566f4] DiffEqCallbacks v4.20.0
  [163ba53b] DiffResults v1.1.0
  [b552c78f] DiffRules v1.18.1
  [a0c0ee7d] DifferentiationInterface v0.7.22
⌃ [8d63f2c5] DispatchDoctor v0.4.29
⌃ [31c24e10] Distributions v0.25.136
⌅ [ffbed154] DocStringExtensions v0.9.5
⌅ [5b8099bc] DomainSets v0.7.18
⌅ [7c1d4256] DynamicPolynomials v0.6.8
  [4e289a0a] EnumX v1.0.7
⌃ [7da242da] Enzyme v0.13.220
⌃ [f151be2c] EnzymeCore v0.8.29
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
  [d9f16b24] Functors v0.5.5
⌅ [0c68f7d7] GPUArrays v11.5.16
⌅ [46192b85] GPUArraysCore v0.2.1
⌅ [61eb1bfa] GPUCompiler v1.23.0
⌃ [096a3bc2] GPUToolbox v3.10.0
  [28b8d3ca] GR v0.73.30
  [a0844989] Gamma v1.2.2
  [c145ed77] GenericSchur v0.6.0
  [86223c79] Graphs v1.15.0
  [19dc6840] HCubature v1.8.0
  [076d061b] HashArrayMappedTries v0.2.0
⌅ [eafb193a] Highlights v0.5.3
  [3e5b6fbb] HostCPUFeatures v0.1.18
  [34004b35] HypergeometricFunctions v0.3.31
⌃ [7869d1d1] IRTools v0.4.25
  [615f187c] IfElse v0.1.1
  [3263718b] ImplicitDiscreteSolve v2.3.1
  [d25df0c9] Inflate v0.1.5
  [842dd82b] InlineStrings v2.0.1
  [18e54dd8] IntegerMathUtils v0.1.4
⌃ [de52edbc] Integrals v5.6.0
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
⌅ [63c18a36] KernelAbstractions v0.9.48
⌃ [ba0b0d4f] Krylov v0.10.13
⌃ [2faa5264] LHLFactorization v2.2.3
⌅ [929cbde3] LLVM v9.13.2
  [8b046642] LLVMLoopInfo v1.0.0
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.18
  [73f95e8e] LatticeRules v0.0.3
  [10f19ff3] LayoutPointers v0.1.17
  [21706172] LazyJLLWrappers v1.2.7
  [1d6d02ad] LeftChildRightSiblingTrees v0.3.0
⌃ [87fe0de2] LineSearch v0.1.21
  [d3d80556] LineSearches v7.8.2
⌃ [7ed4a6bd] LinearSolve v5.20.0
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
⌃ [b2108857] Lux v1.31.6
⌃ [d0bbae9a] LuxCUDA v0.3.6
  [bb33d45b] LuxCore v1.5.5
⌃ [82251201] LuxLib v1.15.10
⌃ [7e8f7934] MLDataDevices v1.18.0
  [1914dd2f] MacroTools v0.5.17
  [d125e4d3] ManualMemory v0.1.8
⌃ [a3da1e36] MatchMaker v1.3.2
  [a3b82374] MatrixFactorizations v3.2.1
⌃ [bb5d69b7] MaybeInplace v0.1.8
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
⌃ [961ee093] ModelingToolkit v11.48.0
⌃ [7771a370] ModelingToolkitBase v1.84.0
⌅ [f162e290] ModelingToolkitNeuralNets v2.8.1
  [6bb917b9] ModelingToolkitTearing v1.20.10
⌅ [4886b29c] MonteCarloIntegration v0.3.3
  [0987c9cc] MonteCarloMeasurements v1.5.5
  [2e0e35c7] Moshi v0.3.13
⌃ [46d2c3a1] MuladdMacro v0.2.7
⌅ [102ac46a] MultivariatePolynomials v0.5.20
  [ffc61752] Mustache v1.1.0
  [d8a4904e] MutableArithmetics v1.9.5
  [d41bc354] NLSolversBase v8.0.1
⌃ [872c559c] NNlib v0.9.45
⌅ [611af6d1] NVML v6.2.2
  [5da4648a] NVTX v1.0.3
  [77ba4419] NaNMath v1.2.0
⌃ [ea5c82af] NeuralOperators v0.7.4
⌃ [315f7962] NeuralPDE v7.7.1
⌃ [be0214bd] NonlinearSolveBase v2.56.0
⌃ [5959db7a] NonlinearSolveFirstOrder v2.10.0
⌅ [d8793406] ObjectFile v0.5.1
  [6fe1bfb0] OffsetArrays v1.18.0
  [429524aa] Optim v2.3.2
⌃ [3bd65402] Optimisers v0.4.13
⌃ [7f7a1694] Optimization v5.9.1
⌃ [bca83a33] OptimizationBase v5.10.3
⌃ [36348300] OptimizationOptimJL v0.4.24
⌃ [42dfb2eb] OptimizationOptimisers v0.3.27
  [bac558e1] OrderedCollections v2.0.3
⌃ [bbf590c4] OrdinaryDiffEqCore v4.20.0
⌃ [a7812802] PDEBase v0.1.45
  [90014a1f] PDMats v0.11.41
⌅ [69de0a69] Parsers v2.8.11
  [ccf2f8ad] PlotThemes v3.3.0
⌅ [995b91a9] PlotUtils v1.5.1
  [91a5bcdd] Plots v1.41.11
⌃ [e409e4f3] PoissonRandom v0.4.15
  [2dfb63ee] PooledArrays v1.4.3
  [85a6dd25] PositiveFactorizations v0.2.4
⌃ [d236fae5] PreallocationTools v1.7.1
⌅ [aea7be01] PrecompileTools v1.2.1
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [27ebfcd6] Primes v0.5.7
  [33c8b6b6] ProgressLogging v0.1.6
  [92933f4c] ProgressMeter v1.13.0
  [43287f4e] PtrArrays v1.4.0
⌃ [0c0d3e7f] PureKLU v1.7.0
  [1fd47b50] QuadGK v2.11.3
⌃ [8a4e6c94] QuasiMonteCarlo v0.5.1
  [74087812] Random123 v1.7.1
  [e6cf234a] RandomNumbers v1.6.0
⌃ [a3311ec8] ReactantCore v0.1.28
  [988b38a3] ReadOnlyArrays v0.2.0
  [795d4caa] ReadOnlyDicts v1.0.1
  [c1ae055f] RealDot v0.1.0
⌅ [3cdcf5f2] RecipesBase v1.3.4
  [01d81517] RecipesPipeline v0.6.12
⌃ [731186ca] RecursiveArrayTools v4.6.2
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
⌃ [9fe22ead] RespecializeParams v1.3.0
  [79098fc4] Rmath v0.9.0
⌃ [f2b01f46] Roots v3.0.16
⌃ [7e49a35a] RuntimeGeneratedFunctions v0.5.27
⌃ [9dfe8606] SCCNonlinearSolve v1.16.0
  [94e857df] SIMDTypes v0.1.0
  [476501e8] SLEEFPirates v0.6.46
⌃ [0bca4576] SciMLBase v3.59.1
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
⌃ [727e6d20] SimpleNonlinearSolve v2.14.6
  [699a6c99] SimpleTraits v0.9.6
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
⌃ [a57abbd0] SparseColumnPivotedQR v2.2.0
  [9f842d2f] SparseConnectivityTracer v1.2.5
  [dc90abb0] SparseInverseSubset v0.1.3
  [0a514795] SparseMatrixColorings v0.4.30
  [276daf66] SpecialFunctions v2.9.2
⌅ [d9f839d0] SpecializedDeepcopy v0.2.2
⌅ [0c0c59c1] StarAlgebras v0.3.1
  [64909d44] StateSelection v1.11.1
⌃ [aedffcd0] Static v1.4.6
  [0d7ed370] StaticArrayInterface v1.10.0
⌃ [90137ffa] StaticArrays v1.9.26
  [1e83bf80] StaticArraysCore v1.4.5
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
  [2913bbd2] StatsBase v0.34.14
  [4c63d2b9] StatsFuns v2.3.1
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
  [09ab397b] StructArrays v0.7.5
  [53d494c1] StructIO v0.3.1
⌃ [2efcf032] SymbolicIndexingInterface v0.3.57
⌃ [19f23fe9] SymbolicLimits v1.2.3
⌃ [d1185830] SymbolicUtils v4.57.0
⌃ [0c5d862f] Symbolics v7.53.1
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [62fd8b95] TensorCore v0.1.1
  [8ea1fca8] TermInterface v2.0.1
  [5d786b92] TerminalLoggers v0.1.8
  [a759f4b9] TimerOutputs v1.2.3
  [e689c965] Tracy v0.1.6
  [781d530d] TruncatedStacktraces v1.4.0
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
⌅ [013be700] UnsafeAtomics v0.3.2
  [41fe7b60] Unzip v0.2.0
  [3d5dd08c] VectorizationBase v0.21.74
  [d30d5f5c] WeakCacheSets v0.1.1
  [44d3d7a6] Weave v0.10.12
⌃ [d49dbf32] WeightInitializers v1.3.5
  [ddb6d928] YAML v0.4.18
⌃ [e88e6eb3] Zygote v0.7.22
  [700de1a5] ZygoteRules v0.2.8
⌅ [182d3088] cuBLAS v6.2.2
⌃ [02a925ec] cuDNN v6.2.2
⌅ [533571aa] cuFFT v6.2.2
⌅ [20fd9a0b] cuRAND v6.2.2
⌅ [887afef0] cuSOLVER v6.2.2
⌅ [b26da814] cuSPARSE v6.2.2
⌃ [6e34b625] Bzip2_jll v1.0.10
⌅ [d1e2174e] CUDA_Compiler_jll v0.4.4+1
⌅ [4ee394cb] CUDA_Driver_jll v13.3.1+0
⌅ [76a88914] CUDA_Runtime_jll v0.23.0+1
⌃ [62b44479] CUDNN_jll v9.28.0+0
  [83423d85] Cairo_jll v1.18.8+1
  [7bc98958] Cubature_jll v1.0.5+0
  [ee1fde0b] Dbus_jll v1.16.2+0
⌅ [7cc45869] Enzyme_jll v0.0.310+0
  [2702e6a9] EpollShim_jll v0.0.20230411+1
  [2e619515] Expat_jll v2.11.0+0
  [b22a6f82] FFMPEG_jll v9.1.0+0
  [f5851436] FFTW_jll v3.3.12+0
⌃ [a3f928ae] Fontconfig_jll v2.18.4+0
  [d7e528f0] FreeType2_jll v2.15.0+0
  [559328eb] FriBidi_jll v1.0.19+0
  [0656b61e] GLFW_jll v3.5.1+0
  [d2c73de3] GR_jll v0.73.30+0
⌅ [b0724c58] GettextRuntime_jll v0.22.4+0
  [61579ee1] Ghostscript_jll v10.8.0+0
⌃ [7746bdde] Glib_jll v2.90.2+0
  [3b182d85] Graphite2_jll v1.3.16+0
  [2e76f6c2] HarfBuzz_jll v100.15002.0+0
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
⌃ [aacddb02] JpegTurbo_jll v3.2.1+0
⌃ [9c1d0b0a] JuliaNVTXCallbacks_jll v0.2.1+0
  [c1c5ebd0] LAME_jll v4.1.0
  [88015f11] LERC_jll v4.3.1
⌅ [dad2f222] LLVMExtra_jll v0.0.47+0
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
  [ad6e5548] LibTracyClient_jll v0.13.1+0
⌅ [e9f186c6] Libffi_jll v3.4.7+0
  [7e76a0d4] Libglvnd_jll v1.7.2+0
⌃ [94ce4f54] Libiconv_jll v1.18.1
  [4b2f31a3] Libmount_jll v2.42.4+0
  [89763e89] Libtiff_jll v4.7.3+0
  [38a345b3] Libuuid_jll v2.42.4+0
  [856f044c] MKL_jll v2025.2.0+0
⌅ [ef6e0fe3] NVPTX_LLVM_Backend_jll v22.1.7+1
  [e98f9f5b] NVTX_jll v3.2.2+0
  [e7412a2a] Ogg_jll v1.3.6+0
  [458c3c95] OpenSSL_jll v3.5.1001+0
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
⌃ [a65dc6b1] Xorg_libpciaccess_jll v0.19.0+0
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
  [1e29f10c] demumble_jll v1.3.0+0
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
  [f43a241f] Downloads v1.6.0
  [7b1f6079] FileWatching v1.11.0
  [9fa8497b] Future v1.11.0
  [b77e0a4c] InteractiveUtils v1.11.0
  [4af54fe1] LazyArtifacts v1.11.0
  [b27032c2] LibCURL v0.6.4
  [76f85450] LibGit2 v1.11.0
  [8f399da3] Libdl v1.11.0
  [37e2e46d] LinearAlgebra v1.11.0
  [56ddb016] Logging v1.11.0
  [d6f4376e] Markdown v1.11.0
  [a63ad114] Mmap v1.11.0
  [ca575930] NetworkOptions v1.2.0
  [44cfe95a] Pkg v1.11.0
  [de0858da] Printf v1.11.0
  [3fa0cd96] REPL v1.11.0
  [9a3f8284] Random v1.11.0
  [ea8e919c] SHA v0.7.0
  [9e88b42a] Serialization v1.11.0
  [6462fe0b] Sockets v1.11.0
  [2f01184e] SparseArrays v1.11.0
  [f489334b] StyledStrings v1.11.0
  [4607b0f0] SuiteSparse
  [fa267f1f] TOML v1.0.3
  [a4e569a6] Tar v1.10.0
  [8dfed614] Test v1.11.0
  [cf7118a7] UUIDs v1.11.0
  [4ec0a83e] Unicode v1.11.0
  [e66e0078] CompilerSupportLibraries_jll v1.1.1+0
  [deac9b47] LibCURL_jll v8.6.0+0
  [e37daf67] LibGit2_jll v1.7.2+0
  [29816b5a] LibSSH2_jll v1.11.0+1
  [c8ffd9c3] MbedTLS_jll v2.28.6+0
  [14a3606d] MozillaCACerts_jll v2023.12.12
  [4536629a] OpenBLAS_jll v0.3.27+1
  [05823500] OpenLibm_jll v0.8.5+0
  [efcefdf7] PCRE2_jll v10.42.0+1
  [bea87d4a] SuiteSparse_jll v7.7.0+0
  [83775a58] Zlib_jll v1.2.13+1
  [8e850b90] libblastrampoline_jll v5.11.0+0
  [8e850ede] nghttp2_jll v1.59.0+0
  [3f19e933] p7zip_jll v17.4.0+2
Info Packages marked with ⌃ and ⌅ have new versions available. Those with ⌃ may be upgradable, but those with ⌅ are restricted by compatibility constraints from upgrading. To see why use `status --outdated -m`
```

