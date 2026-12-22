using Printf
using CUDA
using DiffEqGPU, OrdinaryDiffEq, OrdinaryDiffEqLowOrderRK, StaticArrays
using SciMLBase: successful_retcode
using LinearAlgebra: norm
using Plots
using PythonCall, CondaPkg

@assert CUDA.functional() "This benchmark requires a functional CUDA GPU"
println("GPU: ", CUDA.name(CUDA.device()))

const BACKEND = CUDA.CUDABackend()
const KERNEL = EnsembleGPUKernel(BACKEND, 0.0)
const ARRAY = EnsembleGPUArray(BACKEND, 0.0)

gr()


function lorenz(u, p, t)
    T = eltype(u)
    du1 = T(10) * (u[2] - u[1])
    du2 = p[1] * u[1] - u[2] - u[1] * u[3]
    du3 = u[1] * u[2] - T(2.666) * u[3]
    return SVector{3, T}(du1, du2, du3)
end

function lorenz_parameters(n, T)
    plist = range(zero(T), T(21); length = max(n, 2))[1:n]
    return plist
end

function make_ensemble(n; T::Type = Float32)
    u0 = SVector{3, T}(1, 0, 0)
    tspan = (zero(T), one(T))
    p = SVector{1, T}(21)
    rhos = lorenz_parameters(n, T)
    prob = ODEProblem{false}(lorenz, u0, tspan, p)
    prob_func = (prob, ctx) -> remake(prob, p = SVector{1, T}(rhos[ctx.sim_id]))
    return EnsembleProblem(prob, prob_func = prob_func, safetycopy = false)
end

function min_seconds(f; warmup = 1, samples = 5)
    for _ in 1:warmup
        f()
    end
    ts = Vector{Float64}(undef, samples)
    for i in 1:samples
        ts[i] = @elapsed f()
    end
    return minimum(ts)
end

function time_julia(n, ensemblealg, alg; adaptive, T = Float32, dt = T(0.001))
    ens = make_ensemble(n; T)
    kwargs = (
        trajectories = n,
        save_everystep = false,
        dense = false,
        dt = dt,
        adaptive = adaptive,
    )
    if adaptive
        kwargs = (; kwargs..., reltol = T(1.0e-8), abstol = T(1.0e-8))
    end
    run = if ensemblealg isa EnsembleThreads
        () -> (solve(ens, alg, ensemblealg; kwargs...); nothing)
    else
        () -> (CUDA.@sync solve(ens, alg, ensemblealg; kwargs...); nothing)
    end
    return min_seconds(run)
end

function kernel_runner(n; adaptive, T = Float32)
    ens = make_ensemble(n; T)
    probs = CuArray(
        [
            DiffEqGPU.make_prob_compatible(remake(ens.prob; p = SVector(rho)))
                for rho in lorenz_parameters(n, T)
        ]
    )
    return if adaptive
        () -> CUDA.@sync DiffEqGPU.vectorized_asolve(
            probs, ens.prob, GPUTsit5(); dt = T(0.001),
            save_everystep = false, reltol = T(1.0e-8), abstol = T(1.0e-8)
        )
    else
        () -> CUDA.@sync DiffEqGPU.vectorized_solve(
            probs, ens.prob, GPUTsit5(); dt = T(0.001), save_everystep = false
        )
    end
end

time_kernel(n; adaptive) = min_seconds(kernel_runner(n; adaptive))


sys = pyimport("sys")
sys.path.insert(0, @__DIR__)
eu = pyimport("ensemble_utils")
jax = pyimport("jax")
torch = pyimport("torch")
jax_devs = jax.devices("gpu")
@assert pyconvert(Int, pyimport("builtins").len(jax_devs)) > 0 "JAX did not see a GPU"
println("JAX ", jax.__version__, " devices: ", jax_devs)
@assert pyconvert(Bool, torch.cuda.is_available()) "PyTorch did not see a CUDA GPU"
println("PyTorch ", torch.__version__, " CUDA ", torch.version.cuda, ": ", torch.cuda.get_device_name(0))
torch.zeros(1; device = "cuda", dtype = torch.float32)
torch.cuda.synchronize()
jax.device_put(jax.numpy.zeros((1,)), jax_devs[0]).block_until_ready()

time_diffrax(n; adaptive) = pyconvert(Float64, eu.time_diffrax(pylist(lorenz_parameters(n, Float32)), adaptive))
time_torch(n) = pyconvert(Float64, eu.time_torch_rk4(pylist(lorenz_parameters(n, Float32))))


const TRAJ_KERNEL = [8, 32, 128, 512, 2048, 8192, 32768, 131072, 524288, 2097152, 8388608]
const TRAJ_ARRAY = [8, 32, 128, 512, 2048, 8192, 32768, 131072, 524288, 2097152]
const TRAJ_CPU = [8, 32, 128, 512, 2048, 8192, 32768, 131072, 524288]
const TRAJ_JAX = [8, 32, 128, 512, 2048, 8192, 32768, 131072, 524288, 2097152]
const TRAJ_TORCH = [8, 32, 128, 512, 2048, 8192, 32768, 131072, 524288]


let
    ens = make_ensemble(2)
    sol_gpu = solve(
        ens, GPUTsit5(), KERNEL; trajectories = 2,
        save_everystep = false, adaptive = false, dt = 0.001f0
    )
    sol_cpu = solve(
        ens, Tsit5(), EnsembleSerial(); trajectories = 2,
        save_everystep = false, adaptive = false, dt = 0.001f0
    )
    err = maximum(i -> maximum(abs.(sol_gpu.u[i].u[end] .- sol_cpu.u[i].u[end])), 1:2)
    println("kernel vs CPU |Δu|∞ at t=1: ", err)
    @assert err < 1.0f-2
    for adaptive in (false, true)
        ts, us = kernel_runner(2; adaptive)()
        high = solve(
            ens, GPUTsit5(), KERNEL; trajectories = 2,
            save_everystep = false, adaptive, dt = 0.001f0,
            reltol = 1.0f-8, abstol = 1.0f-8
        )
        host_ts, host_us = Array(ts), Array(us)
        @assert size(host_ts) == size(host_us) == (2, 2)
        for i in 1:2
            @assert host_ts[:, i] == high.u[i].t
            @assert host_us[:, i] == high.u[i].u
        end
    end
end


let
    rhos = collect(lorenz_parameters(3, Float32))
    state = SVector(1.5f0, -2.0f0, 3.0f0)
    rho = 7.125f0
    checks = eu.checked_outputs(pylist(rhos), pylist(state), rho)
    expected_rhs = lorenz(state, SVector(rho), 0.0f0)
    for library in ("JAX", "PyTorch")
        @assert pyconvert(Vector{Float32}, checks["$library parameters"]) == rhos
        rhs = pyconvert(Vector{Float32}, checks["$library RHS"])
        @assert isapprox(rhs, expected_rhs; rtol = 8eps(Float32), atol = 8eps(Float32))
    end
    refs = map(rhos) do rho
        prob = ODEProblem{false}(
            lorenz, SVector(1.0, 0.0, 0.0), (0.0, 1.0), SVector(Float64(rho))
        )
        sol = solve(prob, Tsit5(); abstol = 1.0e-12, reltol = 1.0e-12, save_everystep = false)
        @assert successful_retcode(sol) && sol.t[end] == 1.0
        sol.u[end]
    end
    for method in ("Diffrax fixed", "Diffrax adaptive", "PyTorch RK4")
        states = pyconvert(Array{Float32, 3}, checks[method])
        @assert size(states) == (length(rhos), 2, 3)
        @assert all(i -> states[i, 1, :] == Float32[1, 0, 0], eachindex(rhos))
        error = maximum(eachindex(rhos)) do i
            norm(Float64.(states[i, 2, :]) - refs[i]) / max(norm(refs[i]), 1)
        end
        println(method, " sampled relative endpoint error: ", error)
        @assert error <= 4000eps(Float32)
    end
end


t_kernel_fix = Float64[]
t_device_fix = Float64[]
t_array_fix = Float64[]
t_cpu_fix = Float64[]
t_jax_fix = Float64[]
t_torch_fix = Float64[]

for n in TRAJ_KERNEL
    @info "fixed kernel" n
    push!(t_kernel_fix, time_julia(n, KERNEL, GPUTsit5(); adaptive = false))
    push!(t_device_fix, time_kernel(n; adaptive = false))
end
for n in TRAJ_ARRAY
    @info "fixed array" n
    push!(t_array_fix, time_julia(n, ARRAY, RK4(); adaptive = false))
end
for n in TRAJ_CPU
    @info "fixed cpu" n
    push!(
        t_cpu_fix, time_julia(
            n, EnsembleThreads(), Tsit5(); adaptive = false, T = Float64,
            dt = 0.001
        )
    )
end
for n in TRAJ_JAX
    @info "fixed jax" n
    push!(t_jax_fix, time_diffrax(n; adaptive = false))
end
for n in TRAJ_TORCH
    @info "fixed torch" n
    push!(t_torch_fix, time_torch(n))
end


p_fix = plot(
    TRAJ_KERNEL, t_kernel_fix .* 1.0e3; xscale = :log10, yscale = :log10,
    xlabel = "trajectories", ylabel = "time (ms)", label = "EnsembleGPUKernel (high-level)",
    marker = :circle, legend = :topleft, title = "Lorenz ensemble, fixed dt = 0.001"
)
plot!(p_fix, TRAJ_KERNEL, t_device_fix .* 1.0e3; label = "vectorized_solve (device-resident)", marker = :star5)
plot!(p_fix, TRAJ_ARRAY, t_array_fix .* 1.0e3; label = "EnsembleGPUArray", marker = :square)
plot!(p_fix, TRAJ_CPU, t_cpu_fix .* 1.0e3; label = "EnsembleThreads", marker = :utriangle)
plot!(p_fix, TRAJ_JAX, t_jax_fix .* 1.0e3; label = "Diffrax (JAX)", marker = :diamond)
plot!(p_fix, TRAJ_TORCH, t_torch_fix .* 1.0e3; label = "PyTorch RK4", marker = :hexagon)
p_fix


println("Fixed step (ms)")
@printf("%10s %12s %12s %12s %12s %12s %12s\n", "N", "Kernel", "Kernel-only", "Array", "CPU", "JAX", "PyTorch")
for n in TRAJ_KERNEL
    tk = t_kernel_fix[findfirst(==(n), TRAJ_KERNEL)] * 1.0e3
    td = t_device_fix[findfirst(==(n), TRAJ_KERNEL)] * 1.0e3
    ta = (i = findfirst(==(n), TRAJ_ARRAY); i === nothing ? NaN : t_array_fix[i] * 1.0e3)
    tc = (i = findfirst(==(n), TRAJ_CPU); i === nothing ? NaN : t_cpu_fix[i] * 1.0e3)
    tj = (i = findfirst(==(n), TRAJ_JAX); i === nothing ? NaN : t_jax_fix[i] * 1.0e3)
    tt = (i = findfirst(==(n), TRAJ_TORCH); i === nothing ? NaN : t_torch_fix[i] * 1.0e3)
    @printf("%10d %12.3f %12.3f %12.3f %12.3f %12.3f %12.3f\n", n, tk, td, ta, tc, tj, tt)
end


t_kernel_ad = Float64[]
t_device_ad = Float64[]
t_array_ad = Float64[]
t_cpu_ad = Float64[]
t_jax_ad = Float64[]

for n in TRAJ_KERNEL
    @info "adaptive kernel" n
    push!(t_kernel_ad, time_julia(n, KERNEL, GPUTsit5(); adaptive = true))
    push!(t_device_ad, time_kernel(n; adaptive = true))
end
for n in TRAJ_ARRAY
    @info "adaptive array" n
    push!(t_array_ad, time_julia(n, ARRAY, Tsit5(); adaptive = true))
end
for n in TRAJ_CPU
    @info "adaptive cpu" n
    push!(
        t_cpu_ad, time_julia(
            n, EnsembleThreads(), Tsit5(); adaptive = true, T = Float64,
            dt = 0.001
        )
    )
end
for n in TRAJ_JAX
    @info "adaptive jax" n
    push!(t_jax_ad, time_diffrax(n; adaptive = true))
end


p_ad = plot(
    TRAJ_KERNEL, t_kernel_ad .* 1.0e3; xscale = :log10, yscale = :log10,
    xlabel = "trajectories", ylabel = "time (ms)", label = "EnsembleGPUKernel (high-level)",
    marker = :circle, legend = :topleft, title = "Lorenz ensemble, adaptive 1e-8"
)
plot!(p_ad, TRAJ_KERNEL, t_device_ad .* 1.0e3; label = "vectorized_asolve (device-resident)", marker = :star5)
plot!(p_ad, TRAJ_ARRAY, t_array_ad .* 1.0e3; label = "EnsembleGPUArray", marker = :square)
plot!(p_ad, TRAJ_CPU, t_cpu_ad .* 1.0e3; label = "EnsembleThreads", marker = :utriangle)
plot!(p_ad, TRAJ_JAX, t_jax_ad .* 1.0e3; label = "Diffrax (JAX)", marker = :diamond)
p_ad


println("Adaptive (ms)")
@printf("%10s %12s %12s %12s %12s %12s\n", "N", "Kernel", "Kernel-only", "Array", "CPU", "JAX")
for n in TRAJ_KERNEL
    tk = t_kernel_ad[findfirst(==(n), TRAJ_KERNEL)] * 1.0e3
    td = t_device_ad[findfirst(==(n), TRAJ_KERNEL)] * 1.0e3
    ta = (i = findfirst(==(n), TRAJ_ARRAY); i === nothing ? NaN : t_array_ad[i] * 1.0e3)
    tc = (i = findfirst(==(n), TRAJ_CPU); i === nothing ? NaN : t_cpu_ad[i] * 1.0e3)
    tj = (i = findfirst(==(n), TRAJ_JAX); i === nothing ? NaN : t_jax_ad[i] * 1.0e3)
    @printf("%10d %12.3f %12.3f %12.3f %12.3f %12.3f\n", n, tk, td, ta, tc, tj)
end


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])
