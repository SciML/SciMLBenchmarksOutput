---
author: "Chris Rackauckas"
title: "Lorenz — DiffEqGPU PI/I controllers and GRADSOLVE"
---


This compares DiffEqGPU's adaptive `GPUTsit5` with
[GRADSOLVE](https://arxiv.org/abs/2609.02876) and Diffrax on the Lorenz ensemble
from the GRADSOLVE paper. `GPUTsit5` uses a PI step-size controller;
`GPUTsit5IController` is the same method with an I controller, which is the
controller GRADSOLVE uses. Generally prefer PI control: the I controller has
less stable step-size selection, and on simple nonstiff systems such as Lorenz
it can look faster at equal tolerances partly because achieved accuracy is
lower. The work-precision plots below expose that difference. The Lorenz RHS
uses `@muladd`.

All implementations solve the same system: $\sigma=10$, $\beta=8/3$,
$\rho\in[0,21]$, $u(0)=(1,0,0)$, and $t\in[0,1]$. Each comparison uses the
same explicitly typed parameter array in Float32 or Float64. DiffEqGPU and
Diffrax start at `dt=0.01`, matching GRADSOLVE's initial `t_end/100` step.
All use `abstol=reltol/1000`, save only the endpoint, and include rejected steps
in elapsed time. Controller histories and floating-point implementations still
differ; equal tolerance does not imply equal error.

These are **host-to-host public-API timings**, including transfers, solver
setup, endpoint materialization, and output checks, with compilation excluded
by a warmup. GRADSOLVE's public `solve` returns host arrays; this is not a
reproduction of the paper's device-resident kernel-only timings. Python calls
are timed inside Python, excluding the Julia/Python bridge. We report the
minimum of five synchronized runs. No CPU offloading is used.

```julia
# GRADSOLVE reads its UTF-8 CUDA templates with the locale encoding; CI runners default to ASCII,
# and Python fixes its encoding when PythonCall starts it.
ENV["LC_ALL"] = "C.UTF-8"
using CUDA, DiffEqGPU, OrdinaryDiffEqVerner, StaticArrays, SciMLBase, CondaPkg
using PythonCall, Plots, Printf, LinearAlgebra, MuladdMacro

@assert CUDA.functional() "This benchmark requires a functional CUDA GPU"
CUDA.versioninfo()
println("Julia ", VERSION, "; DiffEqGPU ", pkgversion(DiffEqGPU))
const KERNEL = EnsembleGPUKernel(CUDA.CUDABackend(), 0.0)
const METHODS = (
    "GPUTsit5 (PI)", "GPUTsit5 (I)", "GPUTsit5 (PI, vectorized_asolve)",
    "GPUTsit5 (PI, SoA)", "GPUTsit5 (I, SoA)", "GRADSOLVE", "Diffrax",
)

ENV["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
ENV["GRADSOLVE_CUDA_CACHE"] = joinpath(@__DIR__, ".gradsolve_cuda")
ENV["PATH"] = joinpath(CondaPkg.envdir(), "bin") * ":" * ENV["PATH"]
sys = pyimport("sys")
sys.path.insert(0, @__DIR__)
gu = pyimport("gradsolve_utils")
println("JAX devices: ", pyimport("jax").devices())
metadata = pyimport("importlib.metadata")
for package in ("gradsolve", "jax", "jaxlib", "diffrax")
    println(package, " ", metadata.version(package))
end
gr()
```

```
CUDA toolchain: 
- runtime 13.3.0, artifact installation
- driver 610.88.0 for 13.3
- compiler 13.3.33, artifact installation

CUDA libraries: 
- cuBLAS: 13.6.0
- cuSPARSE: 12.8.2
- cuSOLVER: 12.2.6
- cuFFT: 12.3.0
- cuRAND: 10.4.3
- CUPTI: 2026.2.1 (API 13.3.1)
- NVML: 13.0.0+610.57.1

Julia packages: 
- CUDACore: 6.2.2
- GPUArrays: 11.5.16
- GPUCompiler: 1.23.0
- KernelAbstractions: 0.9.48
- CUDA_Driver_jll: 13.3.1+0
- CUDA_Compiler_jll: 0.4.4+1
- CUDA_Runtime_jll: 0.23.0+1
- NVPTX_LLVM_Backend_jll: 22.1.7+1

Toolchain:
- Julia: 1.12.7
- LLVM: 18.1.7

1 device:
  0: NVIDIA GeForce RTX 5080 (sm_120, 15.524 GiB / 15.921 GiB available)
     compiles to sm_120a / PTX 9.3 (LLVM: sm_120a / PTX 9.0)
Julia 1.12.7; DiffEqGPU 3.24.0
JAX devices: [CudaDevice(id=0)]
gradsolve 0.2.1
jax 0.12.2
jaxlib 0.12.2
diffrax 0.7.2
Plots.GRBackend()
```



```julia
@muladd function lorenz_wp(u, p, t)
    T = eltype(u)
    return SVector(
        T(10) * (u[2] - u[1]),
        p[1] * u[1] - u[2] - u[1] * u[3],
        u[1] * u[2] - T(8 / 3) * u[3]
    )
end

# Concatenating SVectors with hcat builds an SMatrix, which is catastrophic to compile at ensemble sizes.
endpoint_matrix(u::AbstractVector{<:SVector{3}}) = [u[i][j] for i in eachindex(u), j in 1:3]

function julia_runner(rhos::Vector{T}, method, tol) where {T}
    prob = ODEProblem{false}(lorenz_wp, SVector{3, T}(1, 0, 0), (zero(T), one(T)), SVector(rhos[1]))
    ens = EnsembleProblem(
        prob; safetycopy = false,
        prob_func = (prob, ctx) -> remake(prob; p = SVector(rhos[ctx.sim_id]))
    )
    alg = method == "GPUTsit5 (PI)" ? GPUTsit5() : GPUTsit5IController()
    return function ()
        sol = CUDA.@sync solve(
            ens, alg, KERNEL; trajectories = length(rhos),
            adaptive = true, dt = T(0.01), reltol = T(tol), abstol = T(tol / 1000),
            save_everystep = false, save_start = false, dense = false
        )
        states = endpoint_matrix([s.u[end] for s in sol.u])
        @assert size(states) == (length(rhos), 3)
        @assert all(isfinite, states)
        return states
    end
end

function measure_julia(run)
    run()
    return minimum([@elapsed(run()) for _ in 1:5])
end

function reference(rhos)
    return map(rhos) do rho
        prob = ODEProblem{false}(lorenz_wp, SVector(1.0, 0.0, 0.0), (0.0, 1.0), SVector(Float64(rho)))
        sol = solve(prob, Vern9(); abstol = 1.0e-14, reltol = 1.0e-14, save_everystep = false)
        @assert SciMLBase.successful_retcode(sol)
        sol.u[end]
    end
end

function julia_kernel_runner(rhos::Vector{T}, method, tol) where {T}
    prob = ODEProblem{false}(lorenz_wp, SVector{3, T}(1, 0, 0), (zero(T), one(T)), SVector(rhos[1]))
    probs = CuArray([DiffEqGPU.make_prob_compatible(remake(prob; p = SVector(rho))) for rho in rhos])
    alg = method == "GPUTsit5 (PI)" ? GPUTsit5() : GPUTsit5IController()
    call() = CUDA.@sync DiffEqGPU.vectorized_asolve(
        probs, prob, alg; dt = T(0.01), reltol = T(tol), abstol = T(tol / 1000),
        save_everystep = false, save_start = false
    )
    function host()
        _, us = call()
        states = endpoint_matrix(Array(us)[end, :])
        @assert size(states) == (length(rhos), 3)
        @assert eltype(states) === T
        @assert all(isfinite, states)
        return states
    end
    return call, host
end

# Host-to-host arm through the low-level API: problem construction, upload,
# solve, download, and result materialization are all inside the timed closure.
function julia_lowlevel_runner(rhos::Vector{T}, tol) where {T}
    prob = ODEProblem{false}(lorenz_wp, SVector{3, T}(1, 0, 0), (zero(T), one(T)), SVector(rhos[1]))
    return function ()
        probs = CuArray([DiffEqGPU.make_prob_compatible(remake(prob; p = SVector(rho))) for rho in rhos])
        _, us = CUDA.@sync DiffEqGPU.vectorized_asolve(
            probs, prob, GPUTsit5(); dt = T(0.01), reltol = T(tol), abstol = T(tol / 1000),
            save_everystep = false, save_start = false
        )
        states = endpoint_matrix(Array(us)[end, :])
        @assert size(states) == (length(rhos), 3)
        @assert eltype(states) === T
        @assert all(isfinite, states)
        return states
    end
end

function julia_soa_kernel_runner(rhos::Vector{T}, method, tol) where {T}
    prob = ODEProblem{false}(lorenz_wp, SVector{3, T}(1, 0, 0), (zero(T), one(T)), SVector(rhos[1]))
    ps = CuArray(rhos)
    alg = method == "GPUTsit5 (PI, SoA)" ? GPUTsit5() : GPUTsit5IController()
    call() = CUDA.@sync DiffEqGPU.vectorized_asolve(
        prob, alg; ps, dt = T(0.01), reltol = T(tol), abstol = T(tol / 1000),
        save_everystep = false, save_start = false
    )
    function host()
        _, us = call()
        states = Array(us)
        @assert size(states) == (length(rhos), 3)
        @assert eltype(states) === T
        @assert all(isfinite, states)
        return states
    end
    return call, host
end

function julia_soa_runner(rhos::Vector{T}, method, tol) where {T}
    prob = ODEProblem{false}(lorenz_wp, SVector{3, T}(1, 0, 0), (zero(T), one(T)), SVector(rhos[1]))
    alg = method == "GPUTsit5 (PI, SoA)" ? GPUTsit5() : GPUTsit5IController()
    return function ()
        ps = CuArray(rhos)
        _, us = CUDA.@sync DiffEqGPU.vectorized_asolve(
            prob, alg; ps, dt = T(0.01), reltol = T(tol), abstol = T(tol / 1000),
            save_everystep = false, save_start = false
        )
        states = Array(us)
        @assert size(states) == (length(rhos), 3)
        @assert eltype(states) === T
        @assert all(isfinite, states)
        return states
    end
end

function measurement(rhos::Vector{T}, method, tol, indices, refs; kernel = false) where {T}
    @info "measurement" T method tol n = length(rhos) kernel
    if method == "GPUTsit5 (PI, vectorized_asolve)"
        @assert !kernel "the low-level host-to-host arm is not a kernel-only method"
        run = julia_lowlevel_runner(rhos, tol)
        seconds = measure_julia(run)
        states = run()
    elseif method in ("GPUTsit5 (PI, SoA)", "GPUTsit5 (I, SoA)")
        call, run = kernel ? julia_soa_kernel_runner(rhos, method, tol) :
            (r -> (r, r))(julia_soa_runner(rhos, method, tol))
        seconds = measure_julia(call)
        states = run()
    elseif method in ("GPUTsit5 (PI)", "GPUTsit5 (I)")
        call, run = kernel ? julia_kernel_runner(rhos, method, tol) :
            (r -> (r, r))(julia_runner(rhos, method, tol))
        seconds = measure_julia(call)
        states = run()
    else
        precision = lowercase(string(T))
        call, run = kernel ? gu.prepare_kernel(pylist(rhos), precision, tol) :
            (r -> (r, r))(gu.prepare(pylist(rhos), precision, tol, method))
        seconds = pyconvert(Float64, gu.measure(call))
        states = pyconvert(Matrix{T}, run())
    end
    error = maximum(enumerate(indices)) do (j, i)
        norm(Float64.(states[i, :]) - refs[j]) / max(norm(refs[j]), 1)
    end
    @assert isfinite(error)
    return (; method, precision = string(T), n = length(rhos), tol, seconds, error, kernel)
end
```

```
measurement (generic function with 1 method)
```





## Work versus achieved accuracy

Each solve contains 8192 trajectories. Error is the maximum relative endpoint
2-norm over 257 evenly spaced members, normalized by `max(norm(reference),1)`.
References use Float64 `Vern9` at `1e-14` tolerances and the exact rounded input
parameters of each precision. This sampled endpoint metric does not certify
all trajectories or dense-output accuracy. The reference is recomputed at
`5e-15` below to check that reference uncertainty is below the plotted scale.

```julia
wp = NamedTuple[]
for T in (Float32, Float64)
    rhos = collect(range(zero(T), T(21); length = 8192))
    indices = unique(round.(Int, range(1, length(rhos); length = 257)))
    refs = reference(rhos[indices])
    for (rho, ref) in zip(rhos[indices], refs)
        prob = ODEProblem{false}(lorenz_wp, SVector(1.0, 0.0, 0.0), (0.0, 1.0), SVector(Float64(rho)))
        tighter = solve(prob, Vern9(); abstol = 5.0e-15, reltol = 5.0e-15, save_everystep = false)
        @assert norm(tighter.u[end] - ref) / max(norm(ref), 1) < 1.0e-11
    end
    tolerances = T === Float32 ? 10.0 .^ (-3:-1:-7) : 10.0 .^ (-3:-1:-10)
    for method in METHODS, tol in tolerances
        row = measurement(rhos, method, tol, indices, refs)
        push!(wp, row)
        @printf("%s %s rtol=%.1e error=%.3e time=%.3f ms\n", row.precision, method, tol, row.error, 1000row.seconds)
    end
end
```

```
Float32 GPUTsit5 (PI) rtol=1.0e-03 error=1.790e-03 time=2.433 ms
Float32 GPUTsit5 (PI) rtol=1.0e-04 error=2.187e-04 time=0.958 ms
Float32 GPUTsit5 (PI) rtol=1.0e-05 error=1.417e-05 time=2.142 ms
Float32 GPUTsit5 (PI) rtol=1.0e-06 error=2.011e-06 time=2.365 ms
Float32 GPUTsit5 (PI) rtol=1.0e-07 error=1.333e-06 time=1.158 ms
Float32 GPUTsit5 (I) rtol=1.0e-03 error=9.698e-03 time=1.086 ms
Float32 GPUTsit5 (I) rtol=1.0e-04 error=6.344e-04 time=1.111 ms
Float32 GPUTsit5 (I) rtol=1.0e-05 error=3.517e-05 time=1.004 ms
Float32 GPUTsit5 (I) rtol=1.0e-06 error=2.552e-06 time=1.071 ms
Float32 GPUTsit5 (I) rtol=1.0e-07 error=1.206e-06 time=0.904 ms
Float32 GPUTsit5 (PI, vectorized_asolve) rtol=1.0e-03 error=1.790e-03 time=
0.506 ms
Float32 GPUTsit5 (PI, vectorized_asolve) rtol=1.0e-04 error=2.187e-04 time=
0.569 ms
Float32 GPUTsit5 (PI, vectorized_asolve) rtol=1.0e-05 error=1.417e-05 time=
0.562 ms
Float32 GPUTsit5 (PI, vectorized_asolve) rtol=1.0e-06 error=2.011e-06 time=
0.578 ms
Float32 GPUTsit5 (PI, vectorized_asolve) rtol=1.0e-07 error=1.333e-06 time=
0.612 ms
Float32 GPUTsit5 (PI, SoA) rtol=1.0e-03 error=1.790e-03 time=0.289 ms
Float32 GPUTsit5 (PI, SoA) rtol=1.0e-04 error=2.187e-04 time=0.316 ms
Float32 GPUTsit5 (PI, SoA) rtol=1.0e-05 error=1.417e-05 time=0.282 ms
Float32 GPUTsit5 (PI, SoA) rtol=1.0e-06 error=2.011e-06 time=0.314 ms
Float32 GPUTsit5 (PI, SoA) rtol=1.0e-07 error=1.333e-06 time=0.402 ms
Float32 GPUTsit5 (I, SoA) rtol=1.0e-03 error=9.698e-03 time=0.315 ms
Float32 GPUTsit5 (I, SoA) rtol=1.0e-04 error=6.344e-04 time=0.314 ms
Float32 GPUTsit5 (I, SoA) rtol=1.0e-05 error=3.517e-05 time=0.314 ms
Float32 GPUTsit5 (I, SoA) rtol=1.0e-06 error=2.552e-06 time=0.315 ms
Float32 GPUTsit5 (I, SoA) rtol=1.0e-07 error=1.206e-06 time=0.347 ms
Float32 GRADSOLVE rtol=1.0e-03 error=8.468e-03 time=4.355 ms
Float32 GRADSOLVE rtol=1.0e-04 error=6.356e-04 time=4.399 ms
Float32 GRADSOLVE rtol=1.0e-05 error=3.842e-05 time=4.350 ms
Float32 GRADSOLVE rtol=1.0e-06 error=3.796e-06 time=4.370 ms
Float32 GRADSOLVE rtol=1.0e-07 error=1.431e-06 time=4.317 ms
Float32 Diffrax rtol=1.0e-03 error=5.804e-03 time=15.292 ms
Float32 Diffrax rtol=1.0e-04 error=6.420e-04 time=22.407 ms
Float32 Diffrax rtol=1.0e-05 error=5.465e-05 time=29.249 ms
Float32 Diffrax rtol=1.0e-06 error=3.219e-06 time=42.381 ms
Float32 Diffrax rtol=1.0e-07 error=1.663e-06 time=137.322 ms
Float64 GPUTsit5 (PI) rtol=1.0e-03 error=1.768e-03 time=1.099 ms
Float64 GPUTsit5 (PI) rtol=1.0e-04 error=2.167e-04 time=1.198 ms
Float64 GPUTsit5 (PI) rtol=1.0e-05 error=1.308e-05 time=1.279 ms
Float64 GPUTsit5 (PI) rtol=1.0e-06 error=6.060e-07 time=1.567 ms
Float64 GPUTsit5 (PI) rtol=1.0e-07 error=2.120e-08 time=4.305 ms
Float64 GPUTsit5 (PI) rtol=1.0e-08 error=4.383e-10 time=2.284 ms
Float64 GPUTsit5 (PI) rtol=1.0e-09 error=6.895e-11 time=2.745 ms
Float64 GPUTsit5 (PI) rtol=1.0e-10 error=9.938e-12 time=3.716 ms
Float64 GPUTsit5 (I) rtol=1.0e-03 error=9.781e-03 time=1.283 ms
Float64 GPUTsit5 (I) rtol=1.0e-04 error=6.330e-04 time=1.283 ms
Float64 GPUTsit5 (I) rtol=1.0e-05 error=3.601e-05 time=1.267 ms
Float64 GPUTsit5 (I) rtol=1.0e-06 error=1.419e-06 time=1.476 ms
Float64 GPUTsit5 (I) rtol=1.0e-07 error=7.502e-08 time=1.658 ms
Float64 GPUTsit5 (I) rtol=1.0e-08 error=2.039e-09 time=1.799 ms
Float64 GPUTsit5 (I) rtol=1.0e-09 error=1.918e-10 time=2.355 ms
Float64 GPUTsit5 (I) rtol=1.0e-10 error=2.988e-11 time=3.193 ms
Float64 GPUTsit5 (PI, vectorized_asolve) rtol=1.0e-03 error=1.768e-03 time=
0.731 ms
Float64 GPUTsit5 (PI, vectorized_asolve) rtol=1.0e-04 error=2.167e-04 time=
0.767 ms
Float64 GPUTsit5 (PI, vectorized_asolve) rtol=1.0e-05 error=1.308e-05 time=
0.855 ms
Float64 GPUTsit5 (PI, vectorized_asolve) rtol=1.0e-06 error=6.060e-07 time=
1.128 ms
Float64 GPUTsit5 (PI, vectorized_asolve) rtol=1.0e-07 error=2.120e-08 time=
1.459 ms
Float64 GPUTsit5 (PI, vectorized_asolve) rtol=1.0e-08 error=4.383e-10 time=
1.627 ms
Float64 GPUTsit5 (PI, vectorized_asolve) rtol=1.0e-09 error=6.895e-11 time=
2.212 ms
Float64 GPUTsit5 (PI, vectorized_asolve) rtol=1.0e-10 error=9.938e-12 time=
3.464 ms
Float64 GPUTsit5 (PI, SoA) rtol=1.0e-03 error=1.768e-03 time=0.447 ms
Float64 GPUTsit5 (PI, SoA) rtol=1.0e-04 error=2.167e-04 time=0.543 ms
Float64 GPUTsit5 (PI, SoA) rtol=1.0e-05 error=1.308e-05 time=0.674 ms
Float64 GPUTsit5 (PI, SoA) rtol=1.0e-06 error=6.060e-07 time=0.826 ms
Float64 GPUTsit5 (PI, SoA) rtol=1.0e-07 error=2.120e-08 time=1.290 ms
Float64 GPUTsit5 (PI, SoA) rtol=1.0e-08 error=4.383e-10 time=1.677 ms
Float64 GPUTsit5 (PI, SoA) rtol=1.0e-09 error=6.895e-11 time=2.213 ms
Float64 GPUTsit5 (PI, SoA) rtol=1.0e-10 error=9.938e-12 time=3.090 ms
Float64 GPUTsit5 (I, SoA) rtol=1.0e-03 error=9.781e-03 time=0.606 ms
Float64 GPUTsit5 (I, SoA) rtol=1.0e-04 error=6.330e-04 time=0.508 ms
Float64 GPUTsit5 (I, SoA) rtol=1.0e-05 error=3.601e-05 time=0.581 ms
Float64 GPUTsit5 (I, SoA) rtol=1.0e-06 error=1.419e-06 time=0.802 ms
Float64 GPUTsit5 (I, SoA) rtol=1.0e-07 error=7.502e-08 time=1.040 ms
Float64 GPUTsit5 (I, SoA) rtol=1.0e-08 error=2.039e-09 time=1.322 ms
Float64 GPUTsit5 (I, SoA) rtol=1.0e-09 error=1.918e-10 time=1.621 ms
Float64 GPUTsit5 (I, SoA) rtol=1.0e-10 error=2.988e-11 time=2.460 ms
Float64 GRADSOLVE rtol=1.0e-03 error=9.780e-03 time=4.319 ms
Float64 GRADSOLVE rtol=1.0e-04 error=6.330e-04 time=4.326 ms
Float64 GRADSOLVE rtol=1.0e-05 error=3.601e-05 time=4.324 ms
Float64 GRADSOLVE rtol=1.0e-06 error=1.419e-06 time=4.410 ms
Float64 GRADSOLVE rtol=1.0e-07 error=7.501e-08 time=3.537 ms
Float64 GRADSOLVE rtol=1.0e-08 error=2.038e-09 time=4.533 ms
Float64 GRADSOLVE rtol=1.0e-09 error=1.918e-10 time=5.524 ms
Float64 GRADSOLVE rtol=1.0e-10 error=2.988e-11 time=6.560 ms
Float64 Diffrax rtol=1.0e-03 error=5.713e-03 time=16.378 ms
Float64 Diffrax rtol=1.0e-04 error=6.330e-04 time=20.384 ms
Float64 Diffrax rtol=1.0e-05 error=4.249e-05 time=32.702 ms
Float64 Diffrax rtol=1.0e-06 error=1.889e-06 time=45.631 ms
Float64 Diffrax rtol=1.0e-07 error=6.394e-08 time=66.566 ms
Float64 Diffrax rtol=1.0e-08 error=2.189e-09 time=431.445 ms
Float64 Diffrax rtol=1.0e-09 error=2.840e-10 time=135.613 ms
Float64 Diffrax rtol=1.0e-10 error=4.100e-11 time=216.309 ms
```



```julia
panels = map(("Float32", "Float64")) do precision
    p = plot(;
        xscale = :log10, yscale = :log10, xlabel = "achieved endpoint error",
        ylabel = "host-to-host time (ms)", title = precision, legend = :topleft
    )
    for method in METHODS
        rows = filter(r -> r.method == method && r.precision == precision, wp)
        plot!(
            p, getproperty.(rows, :error), 1000 .* getproperty.(rows, :seconds);
            label = method, marker = :circle
        )
    end
    p
end
plot(panels...; layout = (1, 2), size = (1100, 450))
```

![](figures/lorenz_workprecision_4_1.png)



## Kernel-only timings at the paper's setting

The GRADSOLVE paper reports a forward-only speedup over DiffEqGPU 3.15.3 of
2.8x in Float64 and 1.95x in Float32 for this Lorenz ensemble with about
`2^20` trajectories, `reltol=1e-6`, and `abstol=1e-9`, timed at the kernel with
inputs and outputs resident on the device. This section uses that boundary:
DiffEqGPU through its public low-level `vectorized_asolve` on problems already
on the GPU, and GRADSOLVE through the device-resident FFI runner that its own
paper harness (`benchmarks/forward_vs_diffeqgpu.py`) times. GRADSOLVE has no
public kernel-only entry point, so that runner is a non-public GRADSOLVE
internal pinned to the commit above. Diffrax has no comparable kernel boundary
and is omitted here. Copying the endpoint back to the host and the accuracy
check happen outside the timed call. Timings are the minimum of five
synchronized runs after a warmup.

Tolerances are swept so the comparison can be read at matched achieved error,
not only at the paper's nominal `reltol=1e-6`.

```julia
kernel_n = 2^20
kernel_methods = ("GPUTsit5 (PI)", "GPUTsit5 (I)", "GPUTsit5 (PI, SoA)", "GPUTsit5 (I, SoA)", "GRADSOLVE")
kernel_wp = NamedTuple[]
for T in (Float32, Float64)
    rhos = collect(range(zero(T), T(21); length = kernel_n))
    indices = unique(round.(Int, range(1, kernel_n; length = 257)))
    refs = reference(rhos[indices])
    tolerances = T === Float32 ? 10.0 .^ (-3:-1:-7) : 10.0 .^ (-4:-1:-9)
    for method in kernel_methods, tol in tolerances
        row = measurement(rhos, method, tol, indices, refs; kernel = true)
        push!(kernel_wp, row)
        @printf("%s %s rtol=%.1e error=%.3e kernel time=%.3f ms\n", row.precision, method, tol, row.error, 1000row.seconds)
    end
end

for T in ("Float32", "Float64")
    at_paper = filter(r -> r.precision == T && r.tol == 1.0e-6, kernel_wp)
    gs = only(filter(r -> r.method == "GRADSOLVE", at_paper))
    for m in ("GPUTsit5 (PI)", "GPUTsit5 (PI, SoA)", "GPUTsit5 (I, SoA)")
        row = only(filter(r -> r.method == m, at_paper))
        @printf("%s at reltol=1e-6: GRADSOLVE/%s time ratio %.2f, error ratio %.2f\n", T, m, gs.seconds / row.seconds, gs.error / row.error)
    end
end
```

```
Float32 GPUTsit5 (PI) rtol=1.0e-03 error=1.780e-03 kernel time=0.509 ms
Float32 GPUTsit5 (PI) rtol=1.0e-04 error=2.185e-04 kernel time=0.621 ms
Float32 GPUTsit5 (PI) rtol=1.0e-05 error=1.458e-05 kernel time=1.138 ms
Float32 GPUTsit5 (PI) rtol=1.0e-06 error=1.611e-06 kernel time=0.991 ms
Float32 GPUTsit5 (PI) rtol=1.0e-07 error=1.063e-06 kernel time=1.358 ms
Float32 GPUTsit5 (I) rtol=1.0e-03 error=9.878e-03 kernel time=0.440 ms
Float32 GPUTsit5 (I) rtol=1.0e-04 error=6.392e-04 kernel time=0.783 ms
Float32 GPUTsit5 (I) rtol=1.0e-05 error=3.620e-05 kernel time=0.496 ms
Float32 GPUTsit5 (I) rtol=1.0e-06 error=2.464e-06 kernel time=0.625 ms
Float32 GPUTsit5 (I) rtol=1.0e-07 error=1.272e-06 kernel time=0.877 ms
Float32 GPUTsit5 (PI, SoA) rtol=1.0e-03 error=1.780e-03 kernel time=0.461 m
s
Float32 GPUTsit5 (PI, SoA) rtol=1.0e-04 error=2.185e-04 kernel time=0.471 m
s
Float32 GPUTsit5 (PI, SoA) rtol=1.0e-05 error=1.458e-05 kernel time=0.612 m
s
Float32 GPUTsit5 (PI, SoA) rtol=1.0e-06 error=1.611e-06 kernel time=0.870 m
s
Float32 GPUTsit5 (PI, SoA) rtol=1.0e-07 error=1.063e-06 kernel time=1.329 m
s
Float32 GPUTsit5 (I, SoA) rtol=1.0e-03 error=9.878e-03 kernel time=0.278 ms
Float32 GPUTsit5 (I, SoA) rtol=1.0e-04 error=6.392e-04 kernel time=0.347 ms
Float32 GPUTsit5 (I, SoA) rtol=1.0e-05 error=3.620e-05 kernel time=0.452 ms
Float32 GPUTsit5 (I, SoA) rtol=1.0e-06 error=2.464e-06 kernel time=0.606 ms
Float32 GPUTsit5 (I, SoA) rtol=1.0e-07 error=1.272e-06 kernel time=0.906 ms
Float32 GRADSOLVE rtol=1.0e-03 error=9.879e-03 kernel time=1.345 ms
Float32 GRADSOLVE rtol=1.0e-04 error=6.368e-04 kernel time=1.465 ms
Float32 GRADSOLVE rtol=1.0e-05 error=3.531e-05 kernel time=1.377 ms
Float32 GRADSOLVE rtol=1.0e-06 error=2.190e-06 kernel time=1.320 ms
Float32 GRADSOLVE rtol=1.0e-07 error=9.175e-07 kernel time=1.408 ms
Float64 GPUTsit5 (PI) rtol=1.0e-04 error=2.167e-04 kernel time=15.932 ms
Float64 GPUTsit5 (PI) rtol=1.0e-05 error=1.308e-05 kernel time=21.846 ms
Float64 GPUTsit5 (PI) rtol=1.0e-06 error=6.060e-07 kernel time=32.143 ms
Float64 GPUTsit5 (PI) rtol=1.0e-07 error=2.120e-08 kernel time=49.372 ms
Float64 GPUTsit5 (PI) rtol=1.0e-08 error=4.383e-10 kernel time=76.291 ms
Float64 GPUTsit5 (PI) rtol=1.0e-09 error=6.895e-11 kernel time=117.956 ms
Float64 GPUTsit5 (I) rtol=1.0e-04 error=6.330e-04 kernel time=11.271 ms
Float64 GPUTsit5 (I) rtol=1.0e-05 error=3.601e-05 kernel time=16.125 ms
Float64 GPUTsit5 (I) rtol=1.0e-06 error=1.419e-06 kernel time=24.480 ms
Float64 GPUTsit5 (I) rtol=1.0e-07 error=7.502e-08 kernel time=37.052 ms
Float64 GPUTsit5 (I) rtol=1.0e-08 error=2.039e-09 kernel time=56.891 ms
Float64 GPUTsit5 (I) rtol=1.0e-09 error=1.918e-10 kernel time=88.268 ms
Float64 GPUTsit5 (PI, SoA) rtol=1.0e-04 error=2.167e-04 kernel time=15.805 
ms
Float64 GPUTsit5 (PI, SoA) rtol=1.0e-05 error=1.308e-05 kernel time=22.039 
ms
Float64 GPUTsit5 (PI, SoA) rtol=1.0e-06 error=6.060e-07 kernel time=32.321 
ms
Float64 GPUTsit5 (PI, SoA) rtol=1.0e-07 error=2.120e-08 kernel time=49.664 
ms
Float64 GPUTsit5 (PI, SoA) rtol=1.0e-08 error=4.383e-10 kernel time=76.285 
ms
Float64 GPUTsit5 (PI, SoA) rtol=1.0e-09 error=6.895e-11 kernel time=118.244
 ms
Float64 GPUTsit5 (I, SoA) rtol=1.0e-04 error=6.330e-04 kernel time=11.239 m
s
Float64 GPUTsit5 (I, SoA) rtol=1.0e-05 error=3.601e-05 kernel time=16.115 m
s
Float64 GPUTsit5 (I, SoA) rtol=1.0e-06 error=1.419e-06 kernel time=25.193 m
s
Float64 GPUTsit5 (I, SoA) rtol=1.0e-07 error=7.502e-08 kernel time=37.227 m
s
Float64 GPUTsit5 (I, SoA) rtol=1.0e-08 error=2.039e-09 kernel time=56.939 m
s
Float64 GPUTsit5 (I, SoA) rtol=1.0e-09 error=1.918e-10 kernel time=88.272 m
s
Float64 GRADSOLVE rtol=1.0e-04 error=6.330e-04 kernel time=13.265 ms
Float64 GRADSOLVE rtol=1.0e-05 error=3.601e-05 kernel time=19.666 ms
Float64 GRADSOLVE rtol=1.0e-06 error=1.419e-06 kernel time=28.360 ms
Float64 GRADSOLVE rtol=1.0e-07 error=7.501e-08 kernel time=43.210 ms
Float64 GRADSOLVE rtol=1.0e-08 error=2.038e-09 kernel time=66.062 ms
Float64 GRADSOLVE rtol=1.0e-09 error=1.918e-10 kernel time=100.882 ms
Float32 at reltol=1e-6: GRADSOLVE/GPUTsit5 (PI) time ratio 1.33, error rati
o 1.36
Float32 at reltol=1e-6: GRADSOLVE/GPUTsit5 (PI, SoA) time ratio 1.52, error
 ratio 1.36
Float32 at reltol=1e-6: GRADSOLVE/GPUTsit5 (I, SoA) time ratio 2.18, error 
ratio 0.89
Float64 at reltol=1e-6: GRADSOLVE/GPUTsit5 (PI) time ratio 0.88, error rati
o 2.34
Float64 at reltol=1e-6: GRADSOLVE/GPUTsit5 (PI, SoA) time ratio 0.88, error
 ratio 2.34
Float64 at reltol=1e-6: GRADSOLVE/GPUTsit5 (I, SoA) time ratio 1.13, error 
ratio 1.00
```



```julia
panels = map(("Float32", "Float64")) do precision
    p = plot(;
        xscale = :log10, yscale = :log10, xlabel = "achieved endpoint error",
        ylabel = "kernel time (ms)", title = "$precision, N = 2^20", legend = :topleft
    )
    for method in kernel_methods
        rows = filter(r -> r.method == method && r.precision == precision, kernel_wp)
        plot!(
            p, getproperty.(rows, :error), 1000 .* getproperty.(rows, :seconds);
            label = method, marker = :circle
        )
    end
    p
end
plot(panels...; layout = (1, 2), size = (1100, 450))
```

![](figures/lorenz_workprecision_6_1.png)



## Ensemble scaling at common error ceilings

For each size we try three tolerances around the best measured work-precision
setting and choose the fastest run that meets the error ceiling. Every candidate
is checked again against references at that size; nominal tolerance alone is
never used as the accuracy match. An unavailable target is an error, not an
omitted curve. This is a finite tolerance search, not a claim of globally optimal
tuning. The ceilings are `1e-4` for Float32 and `1e-7` for Float64.
The `vectorized_asolve` arm and the stage breakdown below show how much of the
high-level solve's time at large N is host-side problem setup and solution
construction rather than the kernel itself.

```julia
scaling = NamedTuple[]
for T in (Float32, Float64)
    ceiling = T === Float32 ? 1.0e-4 : 1.0e-7
    for n in 2 .^ (11:2:21)
        rhos = collect(range(zero(T), T(21); length = n))
        indices = unique(round.(Int, range(1, n; length = 257)))
        refs = reference(rhos[indices])
        for method in METHODS
            eligible = filter(r -> r.method == method && r.precision == string(T) && r.error <= ceiling, wp)
            @assert !isempty(eligible) "No tolerance meets the requested accuracy for $method, $T"
            seed = eligible[argmin(getproperty.(eligible, :seconds))].tol
            candidates = [measurement(rhos, method, seed * factor, indices, refs) for factor in (0.1, 1.0, 10.0)]
            valid = filter(r -> r.error <= ceiling, candidates)
            @assert !isempty(valid) "Accuracy target missed at N=$n for $method, $T"
            best = valid[argmin(getproperty.(valid, :seconds))]
            push!(scaling, best)
            @printf("%s %s N=%d rtol=%.1e error=%.3e time=%.3f ms\n", best.precision, method, n, best.tol, best.error, 1000best.seconds)
        end
    end
end
```

```
Float32 GPUTsit5 (PI) N=2048 rtol=1.0e-06 error=1.286e-06 time=0.260 ms
Float32 GPUTsit5 (I) N=2048 rtol=1.0e-06 error=2.245e-06 time=0.225 ms
Float32 GPUTsit5 (PI, vectorized_asolve) N=2048 rtol=1.0e-06 error=1.286e-0
6 time=0.121 ms
Float32 GPUTsit5 (PI, SoA) N=2048 rtol=1.0e-05 error=1.500e-05 time=0.099 m
s
Float32 GPUTsit5 (I, SoA) N=2048 rtol=1.0e-05 error=3.585e-05 time=0.075 ms
Float32 GRADSOLVE N=2048 rtol=1.0e-06 error=3.264e-06 time=1.440 ms
Float32 Diffrax N=2048 rtol=1.0e-05 error=5.506e-05 time=26.879 ms
Float32 GPUTsit5 (PI) N=8192 rtol=1.0e-07 error=1.333e-06 time=0.972 ms
Float32 GPUTsit5 (I) N=8192 rtol=1.0e-06 error=2.552e-06 time=0.782 ms
Float32 GPUTsit5 (PI, vectorized_asolve) N=8192 rtol=1.0e-05 error=1.417e-0
5 time=0.291 ms
Float32 GPUTsit5 (PI, SoA) N=8192 rtol=1.0e-06 error=2.011e-06 time=0.134 m
s
Float32 GPUTsit5 (I, SoA) N=8192 rtol=1.0e-05 error=3.517e-05 time=0.108 ms
Float32 GRADSOLVE N=8192 rtol=1.0e-06 error=3.796e-06 time=2.587 ms
Float32 Diffrax N=8192 rtol=1.0e-05 error=5.465e-05 time=32.095 ms
Float32 GPUTsit5 (PI) N=32768 rtol=1.0e-06 error=1.739e-06 time=1.469 ms
Float32 GPUTsit5 (I) N=32768 rtol=1.0e-07 error=1.040e-06 time=1.441 ms
Float32 GPUTsit5 (PI, vectorized_asolve) N=32768 rtol=1.0e-06 error=1.739e-
06 time=0.657 ms
Float32 GPUTsit5 (PI, SoA) N=32768 rtol=1.0e-05 error=1.385e-05 time=0.276 
ms
Float32 GPUTsit5 (I, SoA) N=32768 rtol=1.0e-06 error=2.462e-06 time=0.290 m
s
Float32 GRADSOLVE N=32768 rtol=1.0e-06 error=2.580e-06 time=3.872 ms
Float32 Diffrax N=32768 rtol=1.0e-05 error=4.669e-05 time=29.901 ms
Float32 GPUTsit5 (PI) N=131072 rtol=1.0e-06 error=1.922e-06 time=4.722 ms
Float32 GPUTsit5 (I) N=131072 rtol=1.0e-06 error=2.328e-06 time=4.834 ms
Float32 GPUTsit5 (PI, vectorized_asolve) N=131072 rtol=1.0e-05 error=1.408e
-05 time=1.488 ms
Float32 GPUTsit5 (PI, SoA) N=131072 rtol=1.0e-05 error=1.408e-05 time=0.493
 ms
Float32 GPUTsit5 (I, SoA) N=131072 rtol=1.0e-05 error=3.775e-05 time=0.443 
ms
Float32 GRADSOLVE N=131072 rtol=1.0e-06 error=2.723e-06 time=5.262 ms
Float32 Diffrax N=131072 rtol=1.0e-05 error=5.345e-05 time=30.190 ms
Float32 GPUTsit5 (PI) N=524288 rtol=1.0e-06 error=1.313e-06 time=51.385 ms
Float32 GPUTsit5 (I) N=524288 rtol=1.0e-08 error=1.654e-06 time=52.412 ms
Float32 GPUTsit5 (PI, vectorized_asolve) N=524288 rtol=1.0e-06 error=1.313e
-06 time=10.070 ms
Float32 GPUTsit5 (PI, SoA) N=524288 rtol=1.0e-05 error=1.452e-05 time=3.389
 ms
Float32 GPUTsit5 (I, SoA) N=524288 rtol=1.0e-06 error=1.921e-06 time=3.404 
ms
Float32 GRADSOLVE N=524288 rtol=1.0e-06 error=3.205e-06 time=8.091 ms
Float32 Diffrax N=524288 rtol=1.0e-05 error=5.232e-05 time=95.043 ms
Float32 GPUTsit5 (PI) N=2097152 rtol=1.0e-06 error=1.405e-06 time=270.955 m
s
Float32 GPUTsit5 (I) N=2097152 rtol=1.0e-08 error=1.550e-06 time=278.217 ms
Float32 GPUTsit5 (PI, vectorized_asolve) N=2097152 rtol=1.0e-05 error=1.458
e-05 time=42.037 ms
Float32 GPUTsit5 (PI, SoA) N=2097152 rtol=1.0e-05 error=1.458e-05 time=13.5
90 ms
Float32 GPUTsit5 (I, SoA) N=2097152 rtol=1.0e-06 error=3.071e-06 time=12.49
8 ms
Float32 GRADSOLVE N=2097152 rtol=1.0e-07 error=1.138e-06 time=41.038 ms
Float32 Diffrax N=2097152 rtol=1.0e-05 error=5.223e-05 time=395.293 ms
Float64 GPUTsit5 (PI) N=2048 rtol=1.0e-07 error=2.120e-08 time=1.454 ms
Float64 GPUTsit5 (I) N=2048 rtol=1.0e-07 error=7.502e-08 time=1.193 ms
Float64 GPUTsit5 (PI, vectorized_asolve) N=2048 rtol=1.0e-07 error=2.120e-0
8 time=0.993 ms
Float64 GPUTsit5 (PI, SoA) N=2048 rtol=1.0e-07 error=2.120e-08 time=0.897 m
s
Float64 GPUTsit5 (I, SoA) N=2048 rtol=1.0e-07 error=7.502e-08 time=0.668 ms
Float64 GRADSOLVE N=2048 rtol=1.0e-08 error=2.038e-09 time=2.624 ms
Float64 Diffrax N=2048 rtol=1.0e-07 error=6.394e-08 time=77.031 ms
Float64 GPUTsit5 (PI) N=8192 rtol=1.0e-07 error=2.120e-08 time=2.658 ms
Float64 GPUTsit5 (I) N=8192 rtol=1.0e-08 error=2.039e-09 time=2.763 ms
Float64 GPUTsit5 (PI, vectorized_asolve) N=8192 rtol=1.0e-07 error=2.120e-0
8 time=1.812 ms
Float64 GPUTsit5 (PI, SoA) N=8192 rtol=1.0e-07 error=2.120e-08 time=1.115 m
s
Float64 GPUTsit5 (I, SoA) N=8192 rtol=1.0e-07 error=7.502e-08 time=0.812 ms
Float64 GRADSOLVE N=8192 rtol=1.0e-08 error=2.038e-09 time=3.612 ms
Float64 Diffrax N=8192 rtol=1.0e-07 error=6.394e-08 time=71.277 ms
Float64 GPUTsit5 (PI) N=32768 rtol=1.0e-07 error=2.120e-08 time=4.045 ms
Float64 GPUTsit5 (I) N=32768 rtol=1.0e-07 error=7.502e-08 time=3.559 ms
Float64 GPUTsit5 (PI, vectorized_asolve) N=32768 rtol=1.0e-07 error=2.120e-
08 time=3.144 ms
Float64 GPUTsit5 (PI, SoA) N=32768 rtol=1.0e-07 error=2.120e-08 time=2.553 
ms
Float64 GPUTsit5 (I, SoA) N=32768 rtol=1.0e-07 error=7.502e-08 time=1.923 m
s
Float64 GRADSOLVE N=32768 rtol=1.0e-07 error=7.501e-08 time=5.080 ms
Float64 Diffrax N=32768 rtol=1.0e-07 error=6.394e-08 time=65.244 ms
Float64 GPUTsit5 (PI) N=131072 rtol=1.0e-07 error=2.120e-08 time=14.246 ms
Float64 GPUTsit5 (I) N=131072 rtol=1.0e-07 error=7.502e-08 time=12.034 ms
Float64 GPUTsit5 (PI, vectorized_asolve) N=131072 rtol=1.0e-07 error=2.120e
-08 time=10.185 ms
Float64 GPUTsit5 (PI, SoA) N=131072 rtol=1.0e-07 error=2.120e-08 time=8.842
 ms
Float64 GPUTsit5 (I, SoA) N=131072 rtol=1.0e-07 error=7.502e-08 time=6.716 
ms
Float64 GRADSOLVE N=131072 rtol=1.0e-07 error=7.501e-08 time=11.247 ms
Float64 Diffrax N=131072 rtol=1.0e-07 error=6.394e-08 time=78.306 ms
Float64 GPUTsit5 (PI) N=524288 rtol=1.0e-08 error=4.383e-10 time=106.907 ms
Float64 GPUTsit5 (I) N=524288 rtol=1.0e-07 error=7.502e-08 time=77.545 ms
Float64 GPUTsit5 (PI, vectorized_asolve) N=524288 rtol=1.0e-07 error=2.120e
-08 time=34.003 ms
Float64 GPUTsit5 (PI, SoA) N=524288 rtol=1.0e-07 error=2.120e-08 time=28.19
4 ms
Float64 GPUTsit5 (I, SoA) N=524288 rtol=1.0e-07 error=7.502e-08 time=21.487
 ms
Float64 GRADSOLVE N=524288 rtol=1.0e-07 error=7.501e-08 time=31.308 ms
Float64 Diffrax N=524288 rtol=1.0e-07 error=6.394e-08 time=348.215 ms
Float64 GPUTsit5 (PI) N=2097152 rtol=1.0e-07 error=2.120e-08 time=527.947 m
s
Float64 GPUTsit5 (I) N=2097152 rtol=1.0e-07 error=7.502e-08 time=440.782 ms
Float64 GPUTsit5 (PI, vectorized_asolve) N=2097152 rtol=1.0e-07 error=2.120
e-08 time=190.395 ms
Float64 GPUTsit5 (PI, SoA) N=2097152 rtol=1.0e-07 error=2.120e-08 time=117.
034 ms
Float64 GPUTsit5 (I, SoA) N=2097152 rtol=1.0e-07 error=7.502e-08 time=77.90
6 ms
Float64 GRADSOLVE N=2097152 rtol=1.0e-07 error=7.501e-08 time=139.588 ms
Float64 Diffrax N=2097152 rtol=1.0e-07 error=6.394e-08 time=1461.707 ms
```



```julia
panels = map(("Float32", "Float64")) do precision
    p = plot(;
        xscale = :log10, yscale = :log10, xlabel = "trajectories",
        ylabel = "host-to-host time (ms)", title = precision, legend = :topleft
    )
    for method in METHODS
        rows = filter(r -> r.method == method && r.precision == precision, scaling)
        plot!(
            p, getproperty.(rows, :n), 1000 .* getproperty.(rows, :seconds);
            label = method, marker = :circle
        )
    end
    p
end
plot(panels...; layout = (1, 2), size = (1100, 450))
```

![](figures/lorenz_workprecision_8_1.png)

```julia
let T = Float64, n = 2^21, tol = 1.0e-7
    rhos = collect(range(zero(T), T(21); length = n))
    prob = ODEProblem{false}(lorenz_wp, SVector{3, T}(1, 0, 0), (zero(T), one(T)), SVector(rhos[1]))
    construct() = [DiffEqGPU.make_prob_compatible(remake(prob; p = SVector(rho))) for rho in rhos]
    cpu_probs = construct()
    t_construct = minimum(@elapsed(construct()) for _ in 1:5)
    probs = CuArray(cpu_probs)
    t_upload = minimum(@elapsed(CUDA.@sync(CuArray(cpu_probs))) for _ in 1:5)
    asolve() = DiffEqGPU.vectorized_asolve(
        probs, prob, GPUTsit5(); dt = T(0.01), reltol = T(tol), abstol = T(tol / 1000),
        save_everystep = false, save_start = false
    )
    _, us = CUDA.@sync asolve()
    t_solve = minimum(@elapsed(CUDA.@sync asolve()) for _ in 1:5)
    download() = endpoint_matrix(Array(us)[end, :])
    download()
    t_download = minimum(@elapsed(download()) for _ in 1:5)
    t_highlevel = measure_julia(julia_runner(rhos, "GPUTsit5 (PI)", tol))
    ps_soa = CuArray(rhos)
    t_soa_upload = minimum(@elapsed(CUDA.@sync(CuArray(rhos))) for _ in 1:5)
    asolve_soa() = DiffEqGPU.vectorized_asolve(
        prob, GPUTsit5(); ps = ps_soa, dt = T(0.01), reltol = T(tol), abstol = T(tol / 1000),
        save_everystep = false, save_start = false
    )
    _, us_soa = CUDA.@sync asolve_soa()
    t_soa_solve = minimum(@elapsed(CUDA.@sync asolve_soa()) for _ in 1:5)
    Array(us_soa)
    t_soa_download = minimum(@elapsed(Array(us_soa)) for _ in 1:5)
    t_soa_pi_h2h = measure_julia(julia_soa_runner(rhos, "GPUTsit5 (PI, SoA)", tol))
    t_soa_i_h2h = measure_julia(julia_soa_runner(rhos, "GPUTsit5 (I, SoA)", tol))
    @printf("N = 2^21, Float64, reltol = 1e-7 stage times (min of 5):\n")
    @printf("  CPU problem construction      %.3f ms\n", 1000t_construct)
    @printf("  CuArray upload                %.3f ms\n", 1000t_upload)
    @printf("  vectorized_asolve (synced)    %.3f ms\n", 1000t_solve)
    @printf("  endpoint download + matrix    %.3f ms\n", 1000t_download)
    @printf("  high-level solve total        %.3f ms\n", 1000t_highlevel)
    @printf("  SoA ps CuArray upload         %.3f ms\n", 1000t_soa_upload)
    @printf("  SoA vectorized_asolve (PI)    %.3f ms\n", 1000t_soa_solve)
    @printf("  SoA endpoint download         %.3f ms\n", 1000t_soa_download)
    @printf("  SoA host-to-host total (PI)   %.3f ms\n", 1000t_soa_pi_h2h)
    @printf("  SoA host-to-host total (I)    %.3f ms\n", 1000t_soa_i_h2h)
end
```

```
N = 2^21, Float64, reltol = 1e-7 stage times (min of 5):
  CPU problem construction      37.671 ms
  CuArray upload                6.809 ms
  vectorized_asolve (synced)    95.717 ms
  endpoint download + matrix    46.906 ms
  high-level solve total        545.783 ms
  SoA ps CuArray upload         1.634 ms
  SoA vectorized_asolve (PI)    95.748 ms
  SoA endpoint download         3.179 ms
  SoA host-to-host total (PI)   101.311 ms
  SoA host-to-host total (I)    77.643 ms
```





GRADSOLVE's `cuda_tsit5` engine is forward-only. Its gradient engine records and
replays a frozen accepted mesh, whereas Enzyme differentiates the DiffEqGPU solve;
these forward timings make no claim about gradient performance or equivalence.
