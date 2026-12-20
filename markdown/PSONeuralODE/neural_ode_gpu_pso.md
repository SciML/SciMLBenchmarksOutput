---
author: "Aditya Pandey"
title: "Neural ODE Parameter Estimation with GPU-PSO"
---


A 12-parameter SimpleChains network is fit to spiral ODE data (30 points on (0, 1.5)) so
that the neural ODE `du/dt = NN(u, θ)` reproduces the data. The problem is the neural ODE
experiment (Section 3.2) of the ParallelParticleSwarms.jl workshop paper
([ParallelParticleSwarms.jl#76](https://github.com/SciML/ParallelParticleSwarms.jl/pull/76)),
extended with the library's other PSO variants and compared at equal wall-clock time.

Nine optimizers:

- **Gradient-based**: `Adam` and `LBFGS`, trained through the ODE solve with
  `QuadratureAdjoint`.
- **CPU global**: BlackBoxOptim's adaptive DE and NLopt's `GN_CRS2_LM`, on the same loss and
  box, stopped by their own `maxtime`.
- **PSO**: `SerialPSO` on the CPU; GPU-PSO through `parameter_estim_ode!` (all particles'
  ODEs solved as one GPU ensemble); `SyncPSOKernel` and `HybridPSO-LBFGS` on a fixed-step
  RK4 loss that runs inside the GPU kernels. The last two share loss and swarm, so their
  difference isolates the L-BFGS polish. `HybridPSO (restarts)` uses the same swarm and loss
  as short, repeated runs (100 swarm iterations, then 10 L-BFGS iterations) until the budget
  runs out, keeping the best.

## Protocol

Every optimizer gets the same wall-clock budget, `BUDGET` seconds, enforced against the
clock: Adam and L-BFGS stop through a callback, the CPU global methods through their own
`maxtime`, the GPU swarms are advanced in chunks with the best cost read back between
chunks, `HybridPSO` reserves its measured polish time out of the budget, and
`HybridPSO (restarts)` starts a restart only if its measured duration still fits.
`SerialPSO` has no resumable cache, so its iteration count is calibrated from a timed run
instead. An optimizer that converges early keeps its early result.

Each optimizer runs from `length(SEEDS)` fresh starts. The table reports, per optimizer:

- **Common loss** (median, best, worst over seeds): the returned parameters re-evaluated
  under one reference loss, `Tsit5` in `Float64` at `abstol = reltol = 1e-10`. This is the
  only column that ranks optimizers.
- **Own objective** of the median run: the optimizer's own solver at the parameters it
  returned. Every optimizer scores candidates with some ODE solver, and a swarm will
  exploit that solver's error if it can. The gap to the common loss is checked after the
  runs.
- **Iterations** completed and **evaluations** (ODE solves) performed, and the **median
  time**.

All GPU swarms use 10,000 particles; `SerialPSO` uses 512. `HybridPSO` is built on the same
`SyncPSOKernel` swarm, so its row is that swarm plus an L-BFGS polish of every particle, and
the difference between the two rows is what the polish adds.

## Setup

```julia
using Random; Random.seed!(0)
using SimpleChains, StaticArrays, OrdinaryDiffEq, SciMLSensitivity
using Optimization, OptimizationOptimisers, OptimizationOptimJL, Optimisers
using OptimizationBBO, OptimizationNLopt
using ParallelParticleSwarms, DiffEqGPU, CUDA, KernelAbstractions, Adapt
using Statistics, Printf, CairoMakie
CairoMakie.activate!()

const SciMLBase = Optimization.SciMLBase
const BACKEND = CUDABackend()
CUDA.allowscalar(false)
println("GPU: ", CUDA.name(CUDA.device()))

const NPARAMS = 12
const DATASIZE = 30
const BOX = 10.0f0
const BUDGET = 60.0           # seconds per optimizer per run
const SEEDS = 1:10

const NPART_GPU = 10_000     # GPU-PSO, SyncPSOKernel, HybridPSO-LBFGS
const NPART_CPU = 512        # SerialPSO
const CHUNK_KERNEL = 50         # kernel-PSO iterations between clock checks
const CHUNK_GPUPSO = 1          # GPU-PSO iterations between clock checks
const CAL_ITERS = 10         # SerialPSO calibration run
const LOCAL_MAXITERS = 10       # Hybrid L-BFGS iterations per particle
```

```
GPU: Tesla V100-PCIE-32GB
10
```





## Problem

```julia
const U0 = @SVector Float32[2.0, 0.0]
const TSPAN = (0.0f0, 1.5f0)
tsteps = range(TSPAN[1], TSPAN[2], length = DATASIZE)

trueODE(u, p, t) = (((u .^ 3)' * @SMatrix Float32[-0.1 2.0; -2.0 -0.1])')
data = Array(solve(ODEProblem(trueODE, U0, TSPAN), Tsit5(), saveat = tsteps))

sc = SimpleChain(
    static(2), Activation(x -> x .^ 3),
    TurboDense{true}(tanh, static(2)), TurboDense{true}(identity, static(2))
)
p_nn = Vector{Float32}(SimpleChains.init_params(sc; rng = Random.default_rng()))
p_static = SVector{NPARAMS, Float32}(p_nn...)

# Hand-written forward for the GPU paths and the reference: SimpleChains emits CPU
# intrinsics that do not lower to PTX.
function mlp(u, θ)
    v = u .^ 3
    h1 = tanh(θ[1] * v[1] + θ[3] * v[2] + θ[5])
    h2 = tanh(θ[2] * v[1] + θ[4] * v[2] + θ[6])
    return typeof(v)(θ[7] * h1 + θ[9] * h2 + θ[11], θ[8] * h1 + θ[10] * h2 + θ[12])
end
for _ in 1:8
    u = @SVector rand(Float32, 2)
    @assert sc(u, p_static) ≈ mlp(u, p_static)
end

# Training loss (Adam, L-BFGS, SerialPSO): adaptive Tsit5 in Float32, same tolerances as GPU-PSO.
nn_ode(u, p, t) = convert(typeof(u), sc(u, p))
sprob_nn = ODEProblem(nn_ode, U0, TSPAN)
function loss_tsit5(p)
    sol = solve(
        sprob_nn, Tsit5(); p, saveat = tsteps, abstol = 1.0f-6, reltol = 1.0f-5,
        sensealg = QuadratureAdjoint(autojacvec = ZygoteVJP())
    )
    SciMLBase.successful_retcode(sol) || return Inf32
    return sum(abs2, data .- Array(sol))
end

asvec(u) = u isa AbstractVector ? u : u[]

# Reference loss: Float64, tight tolerances. Scores only; nothing trains on it.
const DATA64 = Float64.(data)
const TSTEPS64 = Float64.(tsteps)
ref_ode(u, p, t) = mlp(u, p)
ref_prob = ODEProblem{false}(ref_ode, Float64.(U0), Float64.(TSPAN), SVector{NPARAMS, Float64}(p_nn...))
function ref_solve(u)
    p = SVector{NPARAMS, Float64}(Float64.(asvec(u))...)
    return Array(solve(ref_prob, Tsit5(); p, saveat = TSTEPS64, abstol = 1.0e-10, reltol = 1.0e-10))
end
common(u) = sum(abs2, DATA64 .- ref_solve(u))

lb_s = @SVector fill(-BOX, NPARAMS)
ub_s = @SVector fill(BOX, NPARAMS)

@printf "Training loss at start: %.4f   Reference loss at start: %.4f\n" loss_tsit5(p_static) common(p_static)
```

```
Training loss at start: 164.2580   Reference loss at start: 164.2580
```





## Optimizers

Every runner takes a deadline and returns `(; u, own, iters, evals)`.

### Gradient-based

```julia
optf = OptimizationFunction((x, p) -> loss_tsit5(x), Optimization.AutoZygote())
optprob = OptimizationProblem(optf, p_nn)
moptprob = OptimizationProblem(optf, MArray{Tuple{NPARAMS}}(p_nn...))

function run_gradient(prob, opt, deadline; evals)
    n = Ref(0)
    cb = (state, l) -> (n[] += 1; time() >= deadline)
    sol = solve(prob, opt; maxiters = 10^7, callback = cb)
    u = asvec(sol.u)
    return (; u, own = Float64(loss_tsit5(u)), iters = n[], evals = evals(sol, n[]))
end
run_adam(deadline) = run_gradient(optprob, Adam(0.05), deadline; evals = (sol, n) -> n)
run_lbfgs(deadline) = run_gradient(moptprob, LBFGS(), deadline; evals = (sol, n) -> sol.original.f_calls)
```

```
run_lbfgs (generic function with 1 method)
```





### SerialPSO

```julia
const NEVALS = Ref(0)
counted_loss(x, p) = (NEVALS[] += 1; loss_tsit5(x))
s_prob = OptimizationProblem{false}(
    OptimizationFunction{false}(counted_loss, SciMLBase.NoAD()),
    p_static, nothing; lb = lb_s, ub = ub_s
)

serial_solve(m) = solve(s_prob, ParallelParticleSwarms.SerialPSO(NPART_CPU); maxiters = m)

const SERIAL_ITERS = Ref(1)                     # set in warm-up
function run_serial(deadline)
    NEVALS[] = 0
    sol = serial_solve(SERIAL_ITERS[])
    return (; u = asvec(sol.u), own = Float64(first(sol.objective)), iters = SERIAL_ITERS[], evals = NEVALS[])
end
```

```
run_serial (generic function with 1 method)
```





### CPU global baselines

Same training loss and box as `SerialPSO`; both stop on `maxtime`. The problem is in
`Float64` because NLopt works in `Float64`; candidates are converted back to `Float32`, so
the loss is exactly the one Adam and L-BFGS train on.

```julia
box_prob = OptimizationProblem(
    OptimizationFunction((x, p) -> (NEVALS[] += 1; Float64(loss_tsit5(Float32.(x))))),
    Float64.(p_nn); lb = fill(Float64(-BOX), NPARAMS), ub = fill(Float64(BOX), NPARAMS)
)
function run_global(opt, deadline)
    NEVALS[] = 0
    sol = solve(box_prob, opt; maxtime = deadline - time(), maxiters = 10^7)
    return (; u = Float32.(sol.u), own = Float64(sol.objective), iters = missing, evals = NEVALS[])
end
run_de(deadline) = run_global(BBO_adaptive_de_rand_1_bin_radiuslimited(), deadline)
run_crs2(deadline) = run_global(NLopt.GN_CRS2_LM(), deadline)
```

```
run_crs2 (generic function with 1 method)
```





### GPU-PSO through `parameter_estim_ode!` (the paper's method)

Each iteration solves all particles' ODEs as one GPU ensemble (adaptive `GPUTsit5`) and
reduces the loss on device.

```julia
nn_fn(u, p, t) = mlp(u, p)
prob_nn = ODEProblem{false}(nn_fn, U0, TSPAN, p_static)
soptprob = OptimizationProblem((u, p) -> eltype(u)(Inf), p_static, nothing; lb = lb_s, ub = ub_s)  # box only
gpu_data = adapt(BACKEND, [SVector{2, Float32}(@view data[:, i]) for i in 1:DATASIZE])
improb = DiffEqGPU.make_prob_compatible(prob_nn)
prob_func(prob, particle) = remake(prob, p = particle.position)

function make_cache()
    gbest, particles = ParallelParticleSwarms.init_particles(
        soptprob, ParallelParticleSwarms.ParallelPSOKernel(NPART_GPU), typeof(p_static)
    )
    return (;
        losses = adapt(BACKEND, ones(Float32, NPART_GPU)), gpu_particles = adapt(BACKEND, particles),
        gpu_data, gbest, probs = adapt(BACKEND, fill(improb, NPART_GPU)),
    )
end

function run_gpupso(deadline)
    cache, iters = make_cache(), 0
    gbest = cache.gbest
    while time() < deadline
        gbest = ParallelParticleSwarms.parameter_estim_ode!(
            prob_nn, cache, lb_s, ub_s, Val(true);
            saveat = tsteps, dt = 0.01f0, abstol = 1.0f-6, reltol = 1.0f-5, maxiters = CHUNK_GPUPSO, prob_func
        )
        cache = (; cache..., gbest)
        iters += CHUNK_GPUPSO
    end
    return (; u = gbest.position, own = Float64(gbest.cost), iters, evals = iters * NPART_GPU)
end
```

```
run_gpupso (generic function with 1 method)
```





### `SyncPSOKernel` and `HybridPSO-LBFGS` on a kernel-compatible loss

These evaluate the objective inside GPU kernels, so the ODE solve is a fixed-step RK4 with
`NSUB` substeps per data interval. Fixed-step error grows with |θ| and a swarm will exploit
it, so `NSUB` is set high and the agreement check after the runs validates it. `HybridPSO`
polishes every particle with L-BFGS after the swarm.

```julia
@inline function rk4(u, θ, h)
    k1 = mlp(u, θ);                k2 = mlp(u .+ h / 2 .* k1, θ)
    k3 = mlp(u .+ h / 2 .* k2, θ); k4 = mlp(u .+ h .* k3, θ)
    return u .+ h / 6 .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
end

const NSUB = 32

struct RK4Loss{U, D, T}   # constants live here; `p = nothing` is required by the in-kernel L-BFGS
    u0::U; data::D; h::T
end
function (l::RK4Loss)(θ, p)
    u = SVector{2, eltype(θ)}(l.u0)
    loss = sum(abs2, u .- l.data[1])
    for i in 2:DATASIZE
        for _ in 1:NSUB
            u = rk4(u, θ, l.h)
        end
        loss += sum(abs2, u .- l.data[i])
    end
    return loss
end

loss_rk4 = RK4Loss(U0, ntuple(i -> SVector{2, Float32}(data[:, i]), DATASIZE), Float32(step(tsteps)) / NSUB)
k_prob = OptimizationProblem{false}(
    OptimizationFunction{false}(loss_rk4, SciMLBase.NoAD()),
    p_static, nothing; lb = lb_s, ub = ub_s
)

sync_opt = ParallelParticleSwarms.ParallelSyncPSOKernel(NPART_GPU; backend = BACKEND)
hybrid_opt = ParallelParticleSwarms.HybridPSO(; backend = BACKEND, pso = sync_opt)

function chunked!(cache, deadline)            # advance a kernel-PSO cache until the deadline
    iters, sol = 0, nothing
    while sol === nothing || time() < deadline
        sol = SciMLBase.solve!(cache; maxiters = CHUNK_KERNEL)
        cache.gbest = ParallelParticleSwarms.SPSOGBest(sol.u, first(sol.objective))
        iters += CHUNK_KERNEL
    end
    return sol, iters
end
result(sol, iters, evals) = (; u = asvec(sol.u), own = Float64(first(sol.objective)), iters, evals)

function run_sync(deadline)
    sol, iters = chunked!(SciMLBase.init(k_prob, sync_opt), deadline)
    return result(sol, iters, iters * NPART_GPU)
end

polish(cache) = SciMLBase.solve!(cache; maxiters = 0, local_maxiters = LOCAL_MAXITERS, abstol = 1.0f-8, reltol = 1.0f-8)
const POLISH_TIME = Ref(0.0)                  # set in warm-up
function run_hybrid(deadline)
    cache = SciMLBase.init(k_prob, hybrid_opt)
    _, iters = chunked!(cache.pso_cache, deadline - POLISH_TIME[])
    return result(polish(cache), iters, missing)
end

const RESTART_SWARM_ITERS = 100
one_restart() = solve(
    k_prob, hybrid_opt; maxiters = RESTART_SWARM_ITERS,
    local_maxiters = LOCAL_MAXITERS, abstol = 1.0f-8, reltol = 1.0f-8
)
const RESTART_TIME = Ref(0.0)                 # set in warm-up
function run_hybrid_restarts(deadline)        # fresh swarm each restart; keep the best
    best, n = nothing, 0
    while time() + RESTART_TIME[] < deadline
        sol = one_restart(); n += 1
        (best === nothing || first(sol.objective) < first(best.objective)) && (best = sol)
    end
    return result(best, n * RESTART_SWARM_ITERS, missing)
end
```

```
run_hybrid_restarts (generic function with 1 method)
```





## Runs

One warm-up per optimizer absorbs compilation; for `HybridPSO` it runs a full-budget swarm
and times the polish on it, for `HybridPSO (restarts)` it times one restart, and for
`SerialPSO` it calibrates the iteration count. Each seed then gets one run against the
budget; the recorded solution is the median-loss run.

```julia
results = Dict{String, Any}()

function warmup!(name, run)
    Random.seed!(0)
    return if name == "HybridPSO-LBFGS"
        cache = SciMLBase.init(k_prob, hybrid_opt)
        chunked!(cache.pso_cache, time() + BUDGET)    # full-length swarm, as in the real runs
        polish(cache)
        POLISH_TIME[] = @elapsed polish(cache)
        @assert POLISH_TIME[] < BUDGET "HybridPSO polish takes $(POLISH_TIME[]) s, over the $BUDGET s budget"
    elseif name == "HybridPSO (restarts)"
        one_restart()
        RESTART_TIME[] = @elapsed one_restart()
        @assert RESTART_TIME[] < BUDGET "one HybridPSO restart takes $(RESTART_TIME[]) s, over the $BUDGET s budget"
    elseif name == "SerialPSO"
        serial_solve(CAL_ITERS)
        t = @elapsed serial_solve(CAL_ITERS)
        m = max(1, round(Int, BUDGET / (t / CAL_ITERS)))
        t = @elapsed serial_solve(m)
        SERIAL_ITERS[] = max(1, round(Int, m * BUDGET / t))
    else
        run(time() + 2.0)
    end
end

function record!(name, run)
    warmup!(name, run)
    rs, losses, times = [], Float64[], Float64[]
    for s in SEEDS
        Random.seed!(s)
        t = @elapsed r = run(time() + BUDGET)
        push!(rs, r); push!(losses, common(r.u)); push!(times, t)
    end
    i = sortperm(losses)[(length(losses) + 1) ÷ 2]
    return results[name] = (; rs[i]..., losses, time = median(times))
end

record!("Adam", run_adam)
record!("L-BFGS", run_lbfgs)
record!("BBO adaptive DE", run_de)
record!("NLopt CRS2", run_crs2)
record!("SerialPSO", run_serial)
record!("GPU-PSO", run_gpupso)
record!("SyncPSOKernel", run_sync)
record!("HybridPSO-LBFGS", run_hybrid)
record!("HybridPSO (restarts)", run_hybrid_restarts)
nothing
```




## Results

```julia
const ORDER = [
    "Adam", "L-BFGS", "BBO adaptive DE", "NLopt CRS2", "SerialPSO", "GPU-PSO",
    "SyncPSOKernel", "HybridPSO-LBFGS", "HybridPSO (restarts)",
]

@printf "budget per run: %.0f s, %d seeds; particles: GPU %d, Serial %d\n\n" BUDGET length(SEEDS) NPART_GPU NPART_CPU
println(
    rpad("optimizer", 22), lpad("median", 9), lpad("best", 9), lpad("worst", 9),
    lpad("own", 9), lpad("iters", 7), lpad("evals", 10), lpad("time(s)", 8)
)
for name in ORDER
    r = results[name]
    na(x) = ismissing(x) ? "n/a" : string(x)
    @printf "%-22s%9.4f%9.4f%9.4f%9.4f%7s%10s%8.1f\n" name median(r.losses) minimum(r.losses) maximum(r.losses) r.own na(r.iters) na(r.evals) r.time
end
```

```
budget per run: 60 s, 10 seeds; particles: GPU 10000, Serial 512

optimizer                median     best    worst      own  iters     evals
 time(s)
Adam                     4.7834   4.7598   4.7986   4.7775   1428      1428
    60.0
L-BFGS                  14.4367  14.4367  14.4367  14.4346    139       270
    24.6
BBO adaptive DE          1.4350   0.5493   1.8744   1.4068    n/a     44557
    59.7
NLopt CRS2               1.4433   0.0817  32.9990   1.3586    n/a     74392
    60.0
SerialPSO                2.3959   1.4854   5.3417   2.1887    118     60931
    57.9
GPU-PSO                  1.3631   1.0549   2.0261   1.0732    123   1230000
    60.2
SyncPSOKernel            1.4266   0.5845   1.5386   1.4266  60200 602000000
    60.0
HybridPSO-LBFGS          1.0056   0.5842   1.5203   0.5846  56700       n/a
    63.3
HybridPSO (restarts)     1.0504   0.9736   1.4288   1.0449   1000       n/a
    58.0
```





### Integrator agreement

Own objective vs. reference loss at the median run's returned parameters. A gap above 10%
means the optimizer was minimizing solver error rather than the ODE fit.

```julia
const GAP_TOL = 0.1
println(rpad("optimizer", 22), lpad("own", 12), lpad("reference", 12), lpad("rel. gap", 10))
for name in ORDER
    r = results[name]
    ref = common(r.u)
    gap = abs(r.own - ref) / ref
    @printf "%-22s%12.4f%12.4f%9.1f%%%s\n" name r.own ref 100gap (gap > GAP_TOL ? "   <-- exceeds tolerance" : "")
end
```

```
optimizer                      own   reference  rel. gap
Adam                        4.7775      4.7775      0.0%
L-BFGS                     14.4346     14.4367      0.0%
BBO adaptive DE             1.4068      1.4325      1.8%
NLopt CRS2                  1.3586      1.4417      5.8%
SerialPSO                   2.1887      2.1889      0.0%
GPU-PSO                     1.0732      1.2782     16.0%   <-- exceeds tole
rance
SyncPSOKernel               1.4266      1.4266      0.0%
HybridPSO-LBFGS             0.5846      0.5846      0.0%
HybridPSO (restarts)        1.0449      1.0449      0.0%
```





### Fitted trajectories

```julia
fig = Figure(size = (1000, 480))
ax = Axis(fig[1, 1]; xlabel = "t", ylabel = "u₁(t)", title = @sprintf("Fit after %.0f s of wall clock", BUDGET))
scatter!(ax, tsteps, data[1, :]; label = "data", color = :black, markersize = 12)
markers = [:circle, :rect, :utriangle, :diamond, :star5, :xcross, :hexagon, :cross, :ltriangle]
for (i, name) in enumerate(ORDER)
    scatterlines!(
        ax, tsteps, ref_solve(results[name].u)[1, :]; label = name,
        marker = markers[i], markersize = 8, linewidth = 1.5
    )
end
Legend(fig[1, 2], ax; framevisible = false)
fig
```

![](figures/neural_ode_gpu_pso_11_1.png)



### Common loss across seeds

```julia
fig = Figure(size = (800, 480))
ax = Axis(
    fig[1, 1]; yscale = log10, ylabel = "Common loss (reference Tsit5, Float64)",
    xticks = (1:length(ORDER), ORDER), xticklabelrotation = pi / 6
)
for (i, name) in enumerate(ORDER)
    l = results[name].losses
    scatter!(ax, fill(i, length(l)), max.(l, 1.0e-8); marker = markers[i], markersize = 14)
end
fig
```

![](figures/neural_ode_gpu_pso_12_1.png)


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/PSONeuralODE","neural_ode_gpu_pso.jmd")
```

Computer Information:

```
Julia Version 1.12.7
Commit 6d172b025e4 (2026-08-15 08:05 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 128 × AMD EPYC 9354 32-Core Processor
  WORD_SIZE: 64
  LLVM: libLLVM-18.1.7 (ORCJIT, znver4)
  GC: Built with stock GC
Threads: 58 default, 1 interactive, 58 GC (on 58 virtual cores)
Environment:
  JULIA_CPU_THREADS = 58
  JULIA_NUM_PRECOMPILE_TASKS = 58
  JULIA_PKG_SERVER = http://pkg-cache.pkg-cache.svc.cluster.local
  JULIA_NUM_THREADS = auto

```

Package Information:

```
Status `~/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/PSONeuralODE/Project.toml`
⌃ [79e6a3ab] Adapt v4.7.0
⌃ [052768ef] CUDA v6.2.2
⌃ [13f3f980] CairoMakie v0.15.14
⌃ [071ae1c0] DiffEqGPU v3.21.1
⌅ [63c18a36] KernelAbstractions v0.9.42
⌃ [3bd65402] Optimisers v0.4.9
⌃ [7f7a1694] Optimization v5.9.1
⌃ [3e6eede4] OptimizationBBO v0.4.12
⌃ [4e6fcdb7] OptimizationNLopt v0.3.18
⌃ [36348300] OptimizationOptimJL v0.4.21
⌃ [42dfb2eb] OptimizationOptimisers v0.3.24
⌃ [1dea7af3] OrdinaryDiffEq v7.8.1
⌃ [ab63da0c] ParallelParticleSwarms v1.6.4
⌃ [31c91b34] SciMLBenchmarks v0.2.1
⌃ [1ed8b502] SciMLSensitivity v7.119.7
⌅ [de6bee2f] SimpleChains v0.4.8
⌃ [90137ffa] StaticArrays v1.9.20
  [44d3d7a6] Weave v0.10.12
Info Packages marked with ⌃ and ⌅ have new versions available. Those with ⌃ may be upgradable, but those with ⌅ are restricted by compatibility constraints from upgrading. To see why use `status --outdated`
```

And the full manifest:

```
Status `~/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/PSONeuralODE/Manifest.toml`
⌃ [47edcb42] ADTypes v1.24.0
  [14f7f29c] AMD v0.5.4
  [621f4979] AbstractFFTs v1.5.0
  [1520ce14] AbstractTrees v0.4.5
⌃ [7d9f7c33] Accessors v0.1.45
⌃ [79e6a3ab] Adapt v4.7.0
  [35492f91] AdaptivePredicates v1.2.0
  [66dad0bd] AliasTables v1.1.3
  [27a7e980] Animations v0.4.2
⌃ [4fba245c] ArrayInterface v7.30.2
⌃ [a9b6321e] Atomix v1.2.1
  [67c07d97] Automa v1.2.0
  [13072b0f] AxisAlgorithms v1.1.0
  [39de3d68] AxisArrays v0.4.8
⌃ [ab4f0b2a] BFloat16s v0.6.2
  [18cc8868] BaseDirs v1.4.0
  [b2a6c25c] BinaryHeaps v1.1.0
  [62783981] BitTwiddlingConvenienceFunctions v0.1.6
⌃ [a134a8b2] BlackBoxOptim v0.6.12
⌃ [70df07ce] BracketingNonlinearSolve v1.12.8
⌅ [fa961155] CEnum v0.5.0
  [2a0fbf3d] CPUSummary v0.2.7
⌃ [96374032] CRlibm v1.0.2
⌃ [052768ef] CUDA v6.2.2
⌅ [bd0ed864] CUDACore v6.2.2
⌅ [9ec180c6] CUDATools v6.2.2
⌃ [1af6417a] CUDA_Runtime_Discovery v2.1.1
⌅ [9e67e8f6] CUPTI v6.2.2
  [159f3aea] Cairo v1.1.1
⌃ [13f3f980] CairoMakie v0.15.14
⌃ [082447d4] ChainRules v1.73.0
⌃ [d360d2e6] ChainRulesCore v1.26.1
  [fb6a15b2] CloseOpenIntervals v0.1.13
  [6b39b394] CodecZstd v0.8.7
  [a2cac450] ColorBrewer v0.4.2
⌃ [35d6a980] ColorSchemes v3.31.0
⌃ [3da002f7] ColorTypes v0.12.3
⌃ [c3611d14] ColorVectorSpace v0.11.0
⌃ [5ae59095] Colors v0.13.2
  [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
  [f70d9fcc] CommonWorldInvalidations v1.2.2
  [34da2185] Compat v4.18.1
  [a33af91c] CompositionsBase v0.1.2
⌃ [95dc2771] ComputePipeline v0.1.8
⌃ [2569d6c7] ConcreteStructs v0.2.8
  [88cd18e8] ConsoleProgressMonitor v0.1.2
⌃ [187b0558] ConstructionBase v1.6.0
  [d38c429a] Contour v0.6.3
  [b7a15901] CoreMath v0.1.0
⌃ [adafc99b] CpuId v0.3.1
  [a8cc5b0e] Crayons v4.2.0
  [9a962f9c] DataAPI v1.16.0
⌃ [a93c6f00] DataFrames v1.8.2
⌃ [864edb3b] DataStructures v0.19.6
  [e2d170a0] DataValueInterfaces v1.0.0
⌃ [927a84f5] DelaunayTriangulation v1.6.7
  [8bb1440f] DelimitedFiles v1.9.1
⌃ [2b5f629d] DiffEqBase v7.21.3
⌃ [459566f4] DiffEqCallbacks v4.19.4
⌃ [071ae1c0] DiffEqGPU v3.21.1
⌃ [77a26b50] DiffEqNoiseProcess v5.36.4
  [163ba53b] DiffResults v1.1.0
⌃ [b552c78f] DiffRules v1.16.0
⌃ [a0c0ee7d] DifferentiationInterface v0.7.21
⌃ [31c24e10] Distributions v0.25.131
⌅ [ffbed154] DocStringExtensions v0.9.5
  [4e289a0a] EnumX v1.0.7
⌃ [7da242da] Enzyme v0.13.209
⌅ [f151be2c] EnzymeCore v0.8.22
⌃ [429591f6] ExactPredicates v2.2.9
  [e2ba6199] ExprTools v0.1.11
⌃ [b86e33f2] FFTA v0.3.1
⌃ [7034ab61] FastBroadcast v1.4.0
  [9aa1b823] FastClosures v0.3.2
⌃ [a4df4552] FastPower v1.5.0
  [5789e2e9] FileIO v1.20.0
  [8fc22ac5] FilePaths v0.9.0
⌃ [48062228] FilePathsBase v0.9.24
⌃ [1a297f60] FillArrays v1.17.1
⌃ [64ca27bc] FindFirstFunctions v3.4.0
  [6a86dc24] FiniteDiff v2.33.0
⌅ [53c48c17] FixedPointNumbers v0.8.6
  [1fa38f19] Format v1.3.7
⌃ [f6369f11] ForwardDiff v1.4.6
  [b38be410] FreeType v4.1.1
  [663a7486] FreeTypeAbstraction v0.10.8
⌃ [f62d2435] FunctionProperties v1.2.0
  [069b7b12] FunctionWrappers v1.1.3
⌃ [77dc65aa] FunctionWrappersWrappers v1.13.0
⌃ [d9f16b24] Functors v0.5.3
⌅ [0c68f7d7] GPUArrays v11.5.16
⌅ [46192b85] GPUArraysCore v0.2.1
⌅ [61eb1bfa] GPUCompiler v1.23.0
⌃ [096a3bc2] GPUToolbox v3.3.3
⌃ [a0844989] Gamma v1.1.0
  [5c1252a2] GeometryBasics v0.5.13
  [a2bd30eb] Graphics v1.1.3
  [3955a311] GridLayoutBase v0.11.3
  [076d061b] HashArrayMappedTries v0.2.0
⌅ [eafb193a] Highlights v0.5.3
  [3e5b6fbb] HostCPUFeatures v0.1.18
⌃ [34004b35] HypergeometricFunctions v0.3.30
⌃ [7869d1d1] IRTools v0.4.20
  [615f187c] IfElse v0.1.1
  [2803e5a7] ImageAxes v0.6.12
  [c817782e] ImageBase v0.1.7
  [a09fc81d] ImageCore v0.10.5
  [82e4d734] ImageIO v0.6.10
  [bc367c6b] ImageMetadata v0.9.10
  [9b13fd28] IndirectArrays v1.0.0
  [d25df0c9] Inflate v0.1.5
⌅ [842dd82b] InlineStrings v1.4.6
  [18e54dd8] IntegerMathUtils v0.1.4
  [a98d9a8b] Interpolations v0.16.3
⌃ [d1acc4aa] IntervalArithmetic v1.0.12
  [8197267c] IntervalSets v0.7.15
⌃ [3587e190] InverseFunctions v0.1.17
  [41ab1584] InvertedIndices v1.3.1
⌃ [92d709cd] IrrationalConstants v0.2.6
  [f1662d9f] Isoband v0.1.1
⌃ [c8e1da08] IterTools v1.10.0
  [82899510] IteratorInterfaceExtensions v1.0.0
  [692b3bcd] JLLWrappers v1.8.0
⌅ [682c06a0] JSON v0.21.4
  [b835a17e] JpegTurbo v0.1.6
⌅ [63c18a36] KernelAbstractions v0.9.42
⌃ [5ab0869b] KernelDensity v0.6.12
⌃ [ba0b0d4f] Krylov v0.10.10
⌃ [2faa5264] LHLFactorization v2.2.2
⌅ [929cbde3] LLVM v9.13.2
  [8b046642] LLVMLoopInfo v1.0.0
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [73f95e8e] LatticeRules v0.0.2
  [10f19ff3] LayoutPointers v0.1.17
  [8cdb02fc] LazyModules v0.3.1
  [1d6d02ad] LeftChildRightSiblingTrees v0.3.0
⌃ [87fe0de2] LineSearch v0.1.19
  [d3d80556] LineSearches v7.8.2
⌃ [7ed4a6bd] LinearSolve v5.18.2
⌃ [2ab3a3ac] LogExpFunctions v0.3.29
⌃ [e6f89c97] LoggingExtras v1.2.0
⌃ [bdcacae8] LoopVectorization v0.12.174
⌃ [1914dd2f] MacroTools v0.5.16
⌅ [ee78f7c6] Makie v0.24.14
  [d125e4d3] ManualMemory v0.1.8
  [dbb5928d] MappedArrays v0.4.3
  [0a4f8689] MathTeXEngine v0.6.9
  [bb5d69b7] MaybeInplace v0.1.8
⌃ [e1d29d7a] Missings v1.2.0
  [e94cdb99] MosaicViews v0.3.4
⌃ [46d2c3a1] MuladdMacro v0.2.7
  [ffc61752] Mustache v1.1.0
  [d41bc354] NLSolversBase v8.0.1
⌃ [76087f3c] NLopt v1.2.1
⌃ [872c559c] NNlib v0.9.45
⌅ [611af6d1] NVML v6.2.2
  [5da4648a] NVTX v1.0.3
⌃ [77ba4419] NaNMath v1.1.4
  [f09324ee] Netpbm v1.1.1
⌃ [8913a72c] NonlinearSolve v4.32.0
⌃ [be0214bd] NonlinearSolveBase v2.54.1
⌃ [5959db7a] NonlinearSolveFirstOrder v2.10.0
⌃ [9a2c21bd] NonlinearSolveQuasiNewton v1.15.3
⌃ [26075421] NonlinearSolveSpectralMethods v1.8.3
⌅ [d8793406] ObjectFile v0.5.1
⌃ [510215fc] Observables v0.5.5
⌃ [6fe1bfb0] OffsetArrays v1.17.0
  [52e1d378] OpenEXR v0.3.3
  [429524aa] Optim v2.3.2
⌃ [3bd65402] Optimisers v0.4.9
⌃ [7f7a1694] Optimization v5.9.1
⌃ [3e6eede4] OptimizationBBO v0.4.12
⌃ [bca83a33] OptimizationBase v5.7.0
⌃ [4e6fcdb7] OptimizationNLopt v0.3.18
⌃ [36348300] OptimizationOptimJL v0.4.21
⌃ [42dfb2eb] OptimizationOptimisers v0.3.24
⌃ [bac558e1] OrderedCollections v2.0.2
⌃ [1dea7af3] OrdinaryDiffEq v7.8.1
⌃ [6ad6398a] OrdinaryDiffEqBDF v2.4.12
⌃ [bbf590c4] OrdinaryDiffEqCore v4.18.1
⌃ [50262376] OrdinaryDiffEqDefault v2.6.2
⌃ [4302a76b] OrdinaryDiffEqDifferentiation v3.12.4
⌃ [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.9.9
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.7.5
  [b4bd8bb3] OrdinaryDiffEqRosenbrockTableaus v2.4.2
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.9.7
⌃ [b1df2697] OrdinaryDiffEqTsit5 v2.1.5
⌃ [79d7bb75] OrdinaryDiffEqVerner v2.4.2
  [90014a1f] PDMats v0.11.41
  [f57f5aa1] PNGFiles v0.4.5
  [19eb6ba3] Packing v0.5.1
  [5432bcbf] PaddedViews v0.5.12
⌃ [ab63da0c] ParallelParticleSwarms v1.6.4
  [d96e819e] Parameters v0.13.1
⌅ [69de0a69] Parsers v2.8.8
⌃ [eebad327] PkgVersion v0.3.3
⌃ [995b91a9] PlotUtils v1.5.0
⌃ [e409e4f3] PoissonRandom v0.4.13
  [f517fe37] Polyester v0.7.19
  [1d0040c9] PolyesterWeave v0.2.2
  [647866c9] PolygonOps v0.1.2
  [2dfb63ee] PooledArrays v1.4.3
  [85a6dd25] PositiveFactorizations v0.2.4
⌃ [d236fae5] PreallocationTools v1.7.1
⌃ [aea7be01] PrecompileTools v1.3.4
⌃ [21216c6a] Preferences v1.6.0
⌃ [08abe8d2] PrettyTables v3.5.0
  [27ebfcd6] Primes v0.5.7
  [33c8b6b6] ProgressLogging v0.1.6
⌃ [92933f4c] ProgressMeter v1.11.0
  [43287f4e] PtrArrays v1.4.0
⌃ [0c0d3e7f] PureKLU v1.6.0
⌃ [4b34888f] QOI v1.0.2
  [1fd47b50] QuadGK v2.11.3
⌅ [8a4e6c94] QuasiMonteCarlo v0.4.4
  [74087812] Random123 v1.7.1
  [e6cf234a] RandomNumbers v1.6.0
  [b3c3ace0] RangeArrays v0.3.2
  [c84ed2f1] Ratios v0.4.5
  [c1ae055f] RealDot v0.1.0
  [3cdcf5f2] RecipesBase v1.4.0
⌃ [731186ca] RecursiveArrayTools v4.5.3
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
⌃ [ae5879a3] ResettableStacks v1.4.0
⌃ [9fe22ead] RespecializeParams v1.3.0
⌃ [37e2e3b7] ReverseDiff v1.17.3
  [79098fc4] Rmath v0.9.0
⌃ [f2b01f46] Roots v3.0.9
  [5eaf0fd0] RoundingEmulator v0.2.1
  [7e49a35a] RuntimeGeneratedFunctions v0.5.27
⌃ [fdea26ae] SIMD v3.7.2
  [94e857df] SIMDTypes v0.1.0
  [476501e8] SLEEFPirates v0.6.46
⌃ [0bca4576] SciMLBase v3.57.0
⌃ [31c91b34] SciMLBenchmarks v0.2.1
⌃ [19f34311] SciMLJacobianOperators v0.1.19
⌃ [a6db7da4] SciMLLogging v2.1.0
⌃ [c0aeaf25] SciMLOperators v1.30.2
⌃ [431bcebd] SciMLPublic v1.3.0
⌃ [1ed8b502] SciMLSensitivity v7.119.7
⌃ [53ae85a6] SciMLStructures v1.10.5
  [7e506255] ScopedValues v1.6.2
  [6c6a2e73] Scratch v1.3.0
⌃ [91c51154] SentinelArrays v1.4.10
⌃ [efcf1570] Setfield v1.1.2
⌃ [65257c39] ShaderAbstractions v0.5.1
  [73760f76] SignedDistanceFields v0.4.1
⌅ [de6bee2f] SimpleChains v0.4.8
⌃ [05bca326] SimpleDiffEq v1.18.0
⌃ [727e6d20] SimpleNonlinearSolve v2.14.6
⌃ [510db2f7] SimpleOptimization v2.0.1
  [699a6c99] SimpleTraits v0.9.6
⌃ [45858cf5] Sixel v0.1.6
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
⌃ [a57abbd0] SparseColumnPivotedQR v2.1.8
⌃ [9f842d2f] SparseConnectivityTracer v1.2.3
  [dc90abb0] SparseInverseSubset v0.1.3
⌃ [0a514795] SparseMatrixColorings v0.4.28
⌃ [276daf66] SpecialFunctions v2.9.0
  [cae243ae] StackViews v0.1.2
⌃ [aedffcd0] Static v1.4.6
  [0d7ed370] StaticArrayInterface v1.10.0
⌃ [90137ffa] StaticArrays v1.9.20
⌃ [1e83bf80] StaticArraysCore v1.4.4
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
⌃ [2913bbd2] StatsBase v0.34.13
⌃ [4c63d2b9] StatsFuns v2.2.1
  [7792a7ef] StrideArraysCore v0.5.9
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
⌃ [09ab397b] StructArrays v0.7.3
  [53d494c1] StructIO v0.3.1
⌃ [2efcf032] SymbolicIndexingInterface v0.3.55
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [62fd8b95] TensorCore v0.1.1
  [5d786b92] TerminalLoggers v0.1.8
⌃ [8290d209] ThreadingUtilities v0.5.6
⌃ [731e570b] TiffImages v0.11.9
⌃ [a759f4b9] TimerOutputs v1.2.2
  [9f7883ad] Tracker v0.2.39
  [e689c965] Tracy v0.1.6
  [3bb67fe8] TranscodingStreams v0.11.3
  [981d1d27] TriplotBase v0.1.0
  [781d530d] TruncatedStacktraces v1.4.0
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
  [1986cc42] Unitful v1.29.0
⌅ [013be700] UnsafeAtomics v0.3.2
  [3d5dd08c] VectorizationBase v0.21.74
  [33b4df10] VectorizedRNG v0.2.26
  [44d3d7a6] Weave v0.10.12
  [e3aaa7dc] WebP v0.1.3
  [efce3f68] WoodburyMatrices v1.1.0
⌃ [ddb6d928] YAML v0.4.17
⌃ [e88e6eb3] Zygote v0.7.13
  [700de1a5] ZygoteRules v0.2.8
⌅ [182d3088] cuBLAS v6.2.2
⌅ [533571aa] cuFFT v6.2.2
⌅ [20fd9a0b] cuRAND v6.2.2
⌅ [887afef0] cuSOLVER v6.2.2
⌅ [b26da814] cuSPARSE v6.2.2
⌃ [6e34b625] Bzip2_jll v1.0.9+0
⌃ [4e9b3aee] CRlibm_jll v1.0.1+0
⌅ [d1e2174e] CUDA_Compiler_jll v0.4.4+1
⌅ [4ee394cb] CUDA_Driver_jll v13.3.1+0
⌅ [76a88914] CUDA_Runtime_jll v0.23.0+1
⌃ [83423d85] Cairo_jll v1.18.8+0
  [a38c48d9] CoreMath_jll v0.1.0+0
⌅ [5ae413db] EarCut_jll v2.2.4+0
⌅ [7cc45869] Enzyme_jll v0.0.301+0
⌃ [2e619515] Expat_jll v2.8.4+0
⌅ [b22a6f82] FFMPEG_jll v8.1.2+0
⌃ [a3f928ae] Fontconfig_jll v2.17.1+0
⌃ [d7e528f0] FreeType2_jll v2.14.3+1
⌃ [559328eb] FriBidi_jll v1.0.17+0
⌅ [b0724c58] GettextRuntime_jll v0.22.4+0
  [59f7168a] Giflib_jll v6.1.3+0
⌃ [7746bdde] Glib_jll v2.88.3+0
  [3b182d85] Graphite2_jll v1.3.16+0
⌃ [2e76f6c2] HarfBuzz_jll v100.14004.0+0
  [905a6f67] Imath_jll v3.2.2+0
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
⌃ [aacddb02] JpegTurbo_jll v3.2.0+1
⌃ [9c1d0b0a] JuliaNVTXCallbacks_jll v0.2.1+0
⌃ [c1c5ebd0] LAME_jll v3.100.3+0
⌃ [88015f11] LERC_jll v4.2.0+0
⌅ [dad2f222] LLVMExtra_jll v0.0.47+0
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
  [ad6e5548] LibTracyClient_jll v0.13.1+0
⌅ [e9f186c6] Libffi_jll v3.4.7+0
⌃ [7e76a0d4] Libglvnd_jll v1.7.1+1
⌃ [94ce4f54] Libiconv_jll v1.18.0+0
⌃ [4b2f31a3] Libmount_jll v2.42.0+0
  [89763e89] Libtiff_jll v4.7.3+0
⌃ [38a345b3] Libuuid_jll v2.42.0+0
  [856f044c] MKL_jll v2025.2.0+0
  [079eb43e] NLopt_jll v2.11.0+0
⌅ [ef6e0fe3] NVPTX_LLVM_Backend_jll v22.1.7+1
  [e98f9f5b] NVTX_jll v3.2.2+0
  [e7412a2a] Ogg_jll v1.3.6+0
  [6cdc7f73] OpenBLASConsistentFPCSR_jll v0.3.34+0
⌃ [18a262bb] OpenEXR_jll v3.4.15+0
  [efe28fd5] OpenSpecFun_jll v0.5.6+0
  [91d4177d] Opus_jll v1.6.1+0
⌃ [36c8627f] Pango_jll v1.58.2+0
  [30392449] Pixman_jll v0.46.4+0
  [f50d1b31] Rmath_jll v0.5.2+0
⌃ [ffd25f8a] XZ_jll v5.8.4+0
⌃ [4f6342f7] Xorg_libX11_jll v1.8.13+0
  [0c0b7dd1] Xorg_libXau_jll v1.0.13+0
  [a3789734] Xorg_libXdmcp_jll v1.1.6+0
  [1082639a] Xorg_libXext_jll v1.3.8+0
  [d091e8ba] Xorg_libXfixes_jll v6.0.2+0
⌃ [ea2f1a96] Xorg_libXrender_jll v0.9.12+0
⌃ [a65dc6b1] Xorg_libpciaccess_jll v0.19.0+0
  [c7cfdc94] Xorg_libxcb_jll v1.17.1+0
  [c5fb5394] Xorg_xtrans_jll v1.6.0+0
⌃ [3161d3a3] Zstd_jll v1.5.7+1
  [1e29f10c] demumble_jll v1.3.0+0
⌃ [9a68df92] isoband_jll v0.2.3+0
⌃ [a4ae2306] libaom_jll v3.15.1+0
  [0ac62f75] libass_jll v0.17.5+0
  [8e53e030] libdrm_jll v2.4.134+0
⌅ [f638f0a6] libfdk_aac_jll v2.0.4+0
⌃ [b53b4c65] libpng_jll v1.6.59+0
  [075b6546] libsixel_jll v1.80.702+0
⌃ [9a156e7d] libva_jll v2.23.0+0
  [f27f6e37] libvorbis_jll v1.3.8+0
  [c5f90fcd] libwebp_jll v1.6.1+0
⌃ [1317d2d5] oneTBB_jll v2022.3.0+0
⌅ [1270edf5] x264_jll v10164.0.1+0
⌅ [dfaa095f] x265_jll v4.1.0+0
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

