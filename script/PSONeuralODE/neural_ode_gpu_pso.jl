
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

# Reference loss: Float64, tight tolerances. GPU-PSO uses it for candidate selection.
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

function run_gpupso(deadline; maxiters = typemax(Int))
    cache, iters = make_cache(), 0
    gbest = cache.gbest
    best = (; u = nothing, own = NaN, ref = Inf)
    while iters < maxiters && time() < deadline
        previous = (gbest.position, gbest.cost)
        gbest = ParallelParticleSwarms.parameter_estim_ode!(
            prob_nn, cache, lb_s, ub_s, Val(true);
            saveat = tsteps, dt = 0.01f0, abstol = 1.0f-6, reltol = 1.0f-5, maxiters = CHUNK_GPUPSO, prob_func
        )
        cache = (; cache..., gbest)
        iters += CHUNK_GPUPSO
        if time() < deadline && !isequal((gbest.position, gbest.cost), previous)
            ref = common(gbest.position)
            if isfinite(ref) && ref < best.ref
                best = (; u = copy(gbest.position), own = Float64(gbest.cost), ref)
            end
        end
    end
    return (; best..., iters, evals = iters * NPART_GPU)
end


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
    elseif run === run_gpupso
        run(Inf; maxiters = CHUNK_GPUPSO)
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
        push!(rs, r)
        push!(losses, haskey(r, :ref) ? r.ref : common(r.u))
        push!(times, t)
    end
    i = sortperm(losses)[(length(losses) + 1) ÷ 2]
    return results[name] = (; rs[i]..., losses, owns = [r.own for r in rs], times, time = median(times))
end

record!("Adam", run_adam)
record!("L-BFGS", run_lbfgs)
record!("BBO adaptive DE", run_de)
record!("NLopt CRS2", run_crs2)
record!("SerialPSO", run_serial)
record!("GPU-PSO + common", run_gpupso)
record!("SyncPSOKernel", run_sync)
record!("HybridPSO-LBFGS", run_hybrid)
record!("HybridPSO (restarts)", run_hybrid_restarts)
nothing


const ORDER = [
    "Adam", "L-BFGS", "BBO adaptive DE", "NLopt CRS2", "SerialPSO", "GPU-PSO + common",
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


const GAP_TOL = 0.1
function relative_gap(own, ref)
    isfinite(own) && isfinite(ref) || return missing
    iszero(ref) && return iszero(own) ? 0.0 : Inf
    return abs(own - ref) / ref
end

println(
    rpad("optimizer", 22), lpad("seed", 5), lpad("own", 12), lpad("reference", 12),
    lpad("rel. gap", 10), lpad("time(s)", 9)
)
for name in ORDER
    r = results[name]
    for (seed, own, ref, elapsed) in zip(SEEDS, r.owns, r.losses, r.times)
        gap = relative_gap(own, ref)
        percent = ismissing(gap) ? "n/a" : @sprintf("%.1f%%", 100gap)
        flag = !ismissing(gap) && gap > GAP_TOL ? "   <-- exceeds tolerance" : ""
        @printf "%-22s%5d%12.4f%12.4f%10s%9.3f%s\n" name seed own ref percent elapsed flag
    end
end


fig = Figure(size = (1000, 480))
ax = Axis(fig[1, 1]; xlabel = "t", ylabel = "u₁(t)", title = @sprintf("Fits with a %.0f s budget", BUDGET))
scatter!(ax, tsteps, data[1, :]; label = "data", color = :black, markersize = 12)
markers = [:circle, :rect, :utriangle, :diamond, :star5, :xcross, :hexagon, :cross, :ltriangle]
for (i, name) in enumerate(ORDER)
    u = results[name].u
    u === nothing && continue
    scatterlines!(
        ax, tsteps, ref_solve(u)[1, :]; label = name,
        marker = markers[i], markersize = 8, linewidth = 1.5
    )
end
Legend(fig[1, 2], ax; framevisible = false)
fig


fig = Figure(size = (800, 480))
ax = Axis(
    fig[1, 1]; yscale = log10, ylabel = "Common loss (reference Tsit5, Float64)",
    xticks = (1:length(ORDER), ORDER), xticklabelrotation = pi / 6
)
for (i, name) in enumerate(ORDER)
    l = filter(isfinite, results[name].losses)
    isempty(l) && continue
    scatter!(ax, fill(i, length(l)), max.(l, 1.0e-8); marker = markers[i], markersize = 14)
end
fig


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])

