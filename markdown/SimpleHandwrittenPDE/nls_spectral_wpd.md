---
author: "Chris Rackauckas"
title: "Nonlinear Schrödinger Equation Pseudospectral Methods Work-Precision Diagrams"
---
```julia
using OrdinaryDiffEq
using OrdinaryDiffEqBDF, OrdinaryDiffEqExponentialRK, OrdinaryDiffEqFIRK, OrdinaryDiffEqHighOrderRK, OrdinaryDiffEqIMEXMultistep, OrdinaryDiffEqRosenbrock
using DiffEqDevTools
using SciMLOperators
using LinearSolve
using LinearAlgebra
using SparseArrays
using Sundials
using SummationByPartsOperators
const SBP = SummationByPartsOperators
using SummationByPartsOperators: FFTW
using Plots
gr()
```

```
Plots.GRBackend()
```





## Problem Description

The focusing cubic nonlinear Schrödinger (NLS) equation is solved on the domain $[-L, L] \times [0, T] \in \mathbb R \times \mathbb R,~L = 16,~T = 1$, with periodic boundary conditions:
```math
\begin{align}
    i\partial_t \psi(t,x) + \alpha\partial_x^2 \psi(t,x) + 2|\psi(t,x)|^2 \psi(t,x) &= 0, \\
    \psi(0,x) &= \cos\left(\frac{\pi x}{L}\right), \\
    \psi(t,-L) &= \psi(t,L).
\end{align}
```

Splitting into real and imaginary parts $\psi = u + iv$:
```math
\begin{align}
    \partial_t u &= -\alpha\partial_x^2 v - 2(u^2 + v^2)v, \\
    \partial_t v &= \alpha\partial_x^2 u + 2(u^2 + v^2)u.
\end{align}
```

The spatial derivative operators are represented via Fourier pseudospectral approximations. The linear operator $\alpha\begin{bmatrix} 0 & -D_x^2 \\ D_x^2 & 0 \end{bmatrix}$ has purely imaginary eigenvalues, reflecting the dispersive (not dissipative) nature of the NLS equation.

Note: Unlike the FDM version, the spectral differentiation matrix $D_x^2$ is dense, so the Jacobian is also dense. Sparse Jacobian techniques do not apply here. For sparse Jacobian stiff method comparisons, see the FDM benchmark.

### Implementation

```julia
function nls_nonlinear!(du, w, p, t)
    N = p.N
    u = @view w[1:N]
    v = @view w[N+1:2*N]
    du_u = @view du[1:N]
    du_v = @view du[N+1:2*N]
    @. du_u = -2 * (u^2 + v^2) * v
    @. du_v =  2 * (u^2 + v^2) * u
end

function nonlinear_schrodinger(N, L, alpha)
    D1 = fourier_derivative_operator(xmin = -L, xmax = L, N = N)
    D2 = D1^2  # Second derivative via squaring first derivative
    x = SBP.grid(D1)

    D2_mat = Matrix(D2)
    Z = zeros(N, N)
    A = alpha * [Z -D2_mat;
                 D2_mat Z]

    u0 = @. cos(π * x / L)
    v0 = zeros(N)
    w0 = [u0; v0]

    # Circulant eigenvalues and in-place FFT plans let unitary split-step baselines
    # evaluate exp(i * alpha * tau * D2) in O(N log N) without altering p.N for matrix solvers.
    lambda_d2 = real.(FFTW.fft(D2_mat[:, 1]))
    psi_plan_buf = zeros(ComplexF64, N)
    fft_plan = FFTW.plan_fft!(psi_plan_buf)
    bfft_plan = FFTW.plan_bfft!(psi_plan_buf)

    p = (; N, alpha, lambda_d2, fft_plan, bfft_plan)
    tspan = (0.0, 1.0)
    prob = SplitODEProblem(MatrixOperator(A), nls_nonlinear!, w0, tspan, p)

    return x, prob
end;
```




### Unitary Split-Step Fourier Integrators

Because `A` comes from a periodic Fourier pseudospectral discretization, the linear propagator $\exp(i\alpha\tau D_x^2)$ is diagonal in Fourier space while the focusing Kerr step $\exp(2i|\psi|^2\tau)$ is diagonal in physical space. Composing these exact unitary flows symmetrically (Strang 2nd-order, Yoshida 4th-order, and Yoshida 6th-order Solution A) avoids dense $(2N)\times(2N)$ linear algebra, fuses adjacent linear FFT half-steps, and preserves the discrete $L^2$ norm to machine precision.

```julia
abstract type AbstractSplitStepFourier <: SciMLBase.AbstractODEAlgorithm end
struct StrangSplitStep <: AbstractSplitStepFourier end
struct Yoshida4SplitStep <: AbstractSplitStepFourier end
struct Yoshida6SplitStep <: AbstractSplitStepFourier end

SciMLBase.isadaptive(::AbstractSplitStepFourier) = false

_split_weights(::StrangSplitStep) = (1.0,)
function _split_weights(::Yoshida4SplitStep)
    w1 = 1.0 / (2.0 - cbrt(2.0))
    w0 = 1.0 - 2.0 * w1
    return (w1, w0, w1)
end
function _split_weights(::Yoshida6SplitStep)
    # Yoshida (1990), Phys. Lett. A 150, Table 1 Solution A
    w1 = 0.7845136104775598
    w2 = 0.2355732133593581
    w3 = -1.1776799841788710
    w0 = 1.0 - 2.0 * (w1 + w2 + w3)
    return (w1, w2, w3, w0, w3, w2, w1)
end

function _apply_linear_phase!(psi::Vector{ComplexF64}, fft_plan, bfft_plan,
        phase::Vector{ComplexF64})
    fft_plan * psi
    @. psi *= phase
    bfft_plan * psi
    return psi
end

function _apply_kerr_phase!(psi::Vector{ComplexF64}, two_tau::Float64)
    @inbounds @simd for i in eachindex(psi)
        z = psi[i]
        psi[i] = z * cis(two_tau * abs2(z))
    end
    return psi
end

function _extract_split_state(psi::Vector{ComplexF64})
    N = length(psi)
    w = Vector{Float64}(undef, 2 * N)
    @inbounds for i in 1:N
        w[i] = real(psi[i])
        w[N + i] = imag(psi[i])
    end
    return w
end

function _run_split_step(
        u0::AbstractVector{Float64},
        t0::Float64,
        tf::Float64,
        nsteps::Int,
        alpha::Float64,
        lambda_d2::Vector{Float64},
        fft_plan,
        bfft_plan,
        weights::NTuple{S, Float64},
        save_everystep::Bool
) where {S}
    N = length(lambda_d2)
    h = (tf - t0) / nsteps
    invN = 1.0 / N

    psi = Vector{ComplexF64}(undef, N)
    @inbounds for i in 1:N
        psi[i] = ComplexF64(u0[i], u0[N + i])
    end

    first_lin = [invN * cis(alpha * lambda_d2[k] * (0.5 * weights[1] * h)) for k in 1:N]
    last_lin = [invN * cis(alpha * lambda_d2[k] * (0.5 * weights[S] * h)) for k in 1:N]
    inner_lin = Vector{ComplexF64}[
        [invN * cis(alpha * lambda_d2[k] * (0.5 * (weights[j] + weights[j + 1]) * h))
         for k in 1:N] for j in 1:(S - 1)
    ]
    nl_two_tau = ntuple(j -> 2.0 * weights[j] * h, S)

    if !save_everystep
        between_lin = [
            invN * cis(alpha * lambda_d2[k] * (0.5 * (weights[S] + weights[1]) * h))
            for k in 1:N
        ]
        _apply_linear_phase!(psi, fft_plan, bfft_plan, first_lin)
        for step in 1:nsteps
            for j in 1:S
                _apply_kerr_phase!(psi, nl_two_tau[j])
                if j < S
                    _apply_linear_phase!(psi, fft_plan, bfft_plan, inner_lin[j])
                elseif step < nsteps
                    _apply_linear_phase!(psi, fft_plan, bfft_plan, between_lin)
                end
            end
        end
        _apply_linear_phase!(psi, fft_plan, bfft_plan, last_lin)
        return [t0, tf], [Vector{Float64}(u0), _extract_split_state(psi)]
    else
        ts = Vector{Float64}(undef, nsteps + 1)
        us = Vector{Vector{Float64}}(undef, nsteps + 1)
        ts[1] = t0
        us[1] = Vector{Float64}(u0)
        for step in 1:nsteps
            _apply_linear_phase!(psi, fft_plan, bfft_plan, first_lin)
            for j in 1:S
                _apply_kerr_phase!(psi, nl_two_tau[j])
                if j < S
                    _apply_linear_phase!(psi, fft_plan, bfft_plan, inner_lin[j])
                end
            end
            _apply_linear_phase!(psi, fft_plan, bfft_plan, last_lin)
            ts[step + 1] = step == nsteps ? tf : t0 + step * h
            us[step + 1] = _extract_split_state(psi)
        end
        return ts, us
    end
end

function SciMLBase.__solve(
        prob::SciMLBase.AbstractODEProblem,
        alg::AbstractSplitStepFourier,
        timeseries_init = (),
        ts_init = (),
        ks_init = ();
        dt = nothing,
        save_everystep::Bool = true,
        kwargs...
)
    dt === nothing && throw(ArgumentError("Split-step Fourier solvers require a positive dt"))
    dt_req = Float64(dt)
    dt_req > 0 || throw(ArgumentError("dt must be positive, got $dt_req"))

    p = prob.p
    t0 = Float64(prob.tspan[1])
    tf = Float64(prob.tspan[2])
    nsteps = max(1, round(Int, (tf - t0) / dt_req))
    weights = _split_weights(alg)

    ts, us = _run_split_step(
        prob.u0, t0, tf, nsteps, Float64(p.alpha), p.lambda_d2::Vector{Float64},
        p.fft_plan, p.bfft_plan, weights, save_everystep
    )

    stats = SciMLBase.DEStats(0)
    stats.naccept = nsteps
    stats.nf = nsteps * length(weights)
    return SciMLBase.build_solution(
        prob, alg, ts, us;
        interp = SciMLBase.LinearInterpolation(ts, us),
        dense = false,
        calculate_error = false,
        retcode = SciMLBase.ReturnCode.Success,
        stats = stats
    )
end;
```




### Reference Solution

Using an adaptive timestepping method to solve the system of ordinary differential equations with high precision.

```julia
L = 16.0 # Domain half-length
n = 256 # Number of grid points
alpha = 5.0 # Dispersive coefficient
xs, prob = nonlinear_schrodinger(n, L, alpha)

@time sol = solve(prob, AutoVern7(Rodas5P(autodiff=AutoFiniteDiff()));
                  dt = 1e-4, reltol = 1e-12, abstol = 1e-12);

test_sol = TestSolution(sol) # Reference solution for error estimation

tslices = LinRange(prob.tspan..., 50)
ys_u = mapreduce(t -> sol(t)[1:n], hcat, tslices)
plt = heatmap(xs, tslices, ys_u', xlabel = "x", ylabel = "t", title="Re(ψ)")
```

```
13.259547 seconds (12.89 M allocations: 709.228 MiB, 1.81% gc time, 34.54%
 compilation time)
```


![](figures/nls_spectral_wpd_4_1.png)



## Work-Precision Diagrams

### Non-Stiff Explicit Methods

Unlike diffusive PDEs (Burgers, Allen-Cahn, Kuramoto-Sivashinsky), the NLS is dispersive with purely imaginary eigenvalues. Explicit adaptive methods can take large steps on smooth initial conditions without instability, since errors manifest as phase drift rather than exponential blowup.

```julia
abstols = 0.1 .^ (5:8)
reltols = 0.1 .^ (2:5)
setups = [
    Dict(:alg => Tsit5()),
    Dict(:alg => Vern7()),
    Dict(:alg => Vern9()),
    Dict(:alg => DP8()),
]
labels = hcat(
    "Tsit5",
    "Vern7",
    "Vern9",
    "DP8",
)
@time wp = WorkPrecisionSet(prob, abstols, reltols, setups;
    print_names=true, names=labels, numruns=5, error_estimate=:l2,
    save_everystep=false, appxsol=test_sol, maxiters=Int(1e7));

plot(wp, label=labels, markershape=:auto, title="Explicit Methods")
```

```
Tsit5
Vern7
Vern9
DP8
 45.935517 seconds (37.67 M allocations: 2.012 GiB, 1.00% gc time, 24.86% c
ompilation time)
```


![](figures/nls_spectral_wpd_5_1.png)



### High Tolerances

#### Implicit-Explicit Methods

```julia
abstols = 0.1 .^ (5:8) # all fixed dt methods so these don't matter much
reltols = 0.1 .^ (1:4)
multipliers = 0.5 .^ (0:3)
setups = [
    Dict(:alg => IMEXEuler(), :dts => 1e-3 * multipliers),
    Dict(:alg => CNAB2(), :dts => 1e-3 * multipliers),
    Dict(:alg => CNLF2(), :dts => 1e-3 * multipliers),
    Dict(:alg => SBDF2(), :dts => 1e-3 * multipliers),
]
labels = hcat(
    "IMEXEuler",
    "CNAB2",
    "CNLF2",
    "SBDF2",
)
@time wp = WorkPrecisionSet(prob, abstols, reltols, setups;
    print_names=true, names=labels, numruns=5, error_estimate=:l2,
    save_everystep=false, appxsol=test_sol, maxiters=Int(1e5));

plot(wp, label=labels, markershape=:auto, title="IMEX Methods, High Tolerance")
```

```
IMEXEuler
CNAB2
CNLF2
SBDF2
999.457137 seconds (53.70 M allocations: 3.535 GiB, 0.11% gc time, 1.31% co
mpilation time)
```


![](figures/nls_spectral_wpd_6_1.png)



#### Exponential Integrators

```julia
abstols = 0.1 .^ (5:8) # all fixed dt methods so these don't matter much
reltols = 0.1 .^ (1:4)
multipliers = 0.5 .^ (0:3)
setups = [
    Dict(:alg => NorsettEuler(krylov=true, m=5), :dts => 1e-3 * multipliers),
    Dict(:alg => NorsettEuler(krylov=true, m=20), :dts => 1e-3 * multipliers),
    Dict(:alg => ETDRK2(krylov=true, m=5), :dts => 1e-3 * multipliers),
    Dict(:alg => ETDRK2(krylov=true, m=20), :dts => 1e-3 * multipliers),
]
labels = hcat(
    "NorsettEuler (m=5)",
    "NorsettEuler (m=20)",
    "ETDRK2 (m=5)",
    "ETDRK2 (m=20)",
)
@time wp = WorkPrecisionSet(prob, abstols, reltols, setups;
    print_names=true, names=labels, numruns=5, error_estimate=:l2,
    save_everystep=false, appxsol=test_sol, maxiters=Int(1e5));

plot(wp, label=labels, markershape=:auto, title="ExpRK Methods, High Tolerance")
```

```
NorsettEuler (m=5)
NorsettEuler (m=20)
ETDRK2 (m=5)
ETDRK2 (m=20)
138.411660 seconds (30.46 M allocations: 1.612 GiB, 0.34% gc time, 4.90% co
mpilation time)
```


![](figures/nls_spectral_wpd_7_1.png)




#### Unitary Split-Step Fourier Methods

```julia
abstols = 0.1 .^ (5:8)
reltols = 0.1 .^ (1:4)
multipliers = 0.5 .^ (0:3)
setups = [
    Dict(:alg => StrangSplitStep(), :dts => 1.0e-2 * multipliers),
    Dict(:alg => Yoshida4SplitStep(), :dts => 2.5e-2 * multipliers),
    Dict(:alg => Yoshida6SplitStep(), :dts => 5.0e-2 * multipliers),
]
labels = hcat(
    "StrangSplitStep",
    "Yoshida4SplitStep",
    "Yoshida6SplitStep",
)
@time wp = WorkPrecisionSet(prob, abstols, reltols, setups;
    print_names=true, names=labels, numruns=5, error_estimate=:l2,
    save_everystep=false, appxsol=test_sol, maxiters=Int(1e5));

plot(wp, label=labels, markershape=:auto, title="Split-Step Fourier Methods, High Tolerance")
```

```
StrangSplitStep
Yoshida4SplitStep
Yoshida6SplitStep
  2.709611 seconds (8.57 M allocations: 485.059 MiB, 3.64% gc time, 94.20% 
compilation time)
```


![](figures/nls_spectral_wpd_8_1.png)



#### Comparisons Between Families

```julia
abstols = 0.1 .^ (5:8)
reltols = 0.1 .^ (1:4)
multipliers = 0.5 .^ (0:3)
setups = [
    Dict(:alg => Vern7()),
    Dict(:alg => CNAB2(), :dts => 1e-3 * multipliers),
    Dict(:alg => CNAB2(linsolve=KrylovJL_GMRES()), :dts => 1e-3 * multipliers),
    Dict(:alg => ETDRK2(krylov=true, m=20), :dts => 1e-3 * multipliers),
    Dict(:alg => StrangSplitStep(), :dts => 1.0e-2 * multipliers),
    Dict(:alg => Yoshida4SplitStep(), :dts => 2.5e-2 * multipliers),
]
labels = hcat(
    "Vern7",
    "CNAB2 (dense linsolve)",
    "CNAB2 (Krylov linsolve)",
    "ETDRK2 (Krylov, m=20)",
    "StrangSplitStep",
    "Yoshida4SplitStep",
)
@time wp = WorkPrecisionSet(prob, abstols, reltols, setups;
    print_names=true, names=labels, numruns=5, error_estimate=:l2,
    save_everystep=false, appxsol=test_sol, maxiters=Int(1e7));

plot(wp, label=labels, markershape=:auto, title="Between Families, High Tolerances")
```

```
Vern7
CNAB2 (dense linsolve)
CNAB2 (Krylov linsolve)
ETDRK2 (Krylov, m=20)
StrangSplitStep
Yoshida4SplitStep
344.280989 seconds (9.33 M allocations: 1.354 GiB, 0.12% gc time, 0.74% com
pilation time)
```


![](figures/nls_spectral_wpd_9_1.png)



### Low Tolerances

#### Non-Stiff vs IMEX

Note: `KenCarp3`/`KenCarp4`/`KenCarp5` were tested but stall at several seconds per solve due to expensive dense linear solves on the $(2N) \times (2N)$ system. They are excluded. ARKODE with dense linear solver is used as the adaptive IMEX representative.

```julia
abstols = 0.1 .^ (8:11)
reltols = 0.1 .^ (5:8)
setups = [
    Dict(:alg => Vern7()),
    Dict(:alg => Vern9()),
    Dict(:alg => ARKODE(Sundials.Implicit(), order=3, linear_solver=:Dense)),
    Dict(:alg => ARKODE(Sundials.Implicit(), order=4, linear_solver=:Dense)),
    Dict(:alg => ARKODE(Sundials.Implicit(), order=5, linear_solver=:Dense)),
]
labels = hcat(
    "Vern7",
    "Vern9",
    "ARKODE3",
    "ARKODE4",
    "ARKODE5",
)
@time wp = WorkPrecisionSet(prob, abstols, reltols, setups;
    print_names=true, names=labels, numruns=5, error_estimate=:l2,
    save_everystep=false, appxsol=test_sol, maxiters=Int(1e7));

plot(wp, label=labels, markershape=:auto, title="Non-Stiff vs IMEX, Low Tolerances")
```

```
Vern7
Vern9
ARKODE3
ARKODE4
ARKODE5
134.137577 seconds (17.10 M allocations: 656.767 MiB, 0.22% gc time, 1.81% 
compilation time: <1% of which was recompilation)
```


![](figures/nls_spectral_wpd_10_1.png)



#### Exponential Integrators

```julia
abstols = 0.1 .^ (7:11) # all fixed dt methods so these don't matter much
reltols = 0.1 .^ (4:8)
multipliers = 0.5 .^ (0:4)
setups = [
    Dict(:alg => ETDRK3(krylov=true, m=20), :dts => 1e-3 * multipliers),
    Dict(:alg => ETDRK4(krylov=true, m=20), :dts => 1e-3 * multipliers),
    Dict(:alg => HochOst4(krylov=true, m=20), :dts => 1e-3 * multipliers),
]
labels = hcat(
    "ETDRK3 (m=20)",
    "ETDRK4 (m=20)",
    "HochOst4 (m=20)",
)
@time wp = WorkPrecisionSet(prob, abstols, reltols, setups;
    print_names=true, names=labels, numruns=5, error_estimate=:l2,
    save_everystep=false, appxsol=test_sol, maxiters=Int(1e5));

plot(wp, label=labels, markershape=:auto, title="ExpRK Methods, Low Tolerances")
```

```
ETDRK3 (m=20)
ETDRK4 (m=20)
HochOst4 (m=20)
719.258058 seconds (31.37 M allocations: 1.678 GiB, 0.08% gc time, 1.03% co
mpilation time)
```


![](figures/nls_spectral_wpd_11_1.png)



#### Unitary Split-Step Fourier Methods

```julia
abstols = 0.1 .^ (7:11)
reltols = 0.1 .^ (4:8)
multipliers = 0.5 .^ (0:4)
setups = [
    Dict(:alg => Yoshida4SplitStep(), :dts => 5.0e-3 * multipliers),
    Dict(:alg => Yoshida6SplitStep(), :dts => 2.0e-2 * multipliers),
]
labels = hcat(
    "Yoshida4SplitStep",
    "Yoshida6SplitStep",
)
@time wp = WorkPrecisionSet(prob, abstols, reltols, setups;
    print_names=true, names=labels, numruns=5, error_estimate=:l2,
    save_everystep=false, appxsol=test_sol, maxiters=Int(1e5));

plot(wp, label=labels, markershape=:auto, title="Split-Step Fourier Methods, Low Tolerances")
```

```
Yoshida4SplitStep
Yoshida6SplitStep
  0.488505 seconds (22.19 k allocations: 48.214 MiB, 4.15% gc time)
```


![](figures/nls_spectral_wpd_12_1.png)



#### Comparisons Between Families

```julia
abstols = 0.1 .^ (7:11)
reltols = 0.1 .^ (4:8)
multipliers = 0.5 .^ (0:4)
setups = [
    Dict(:alg => Vern7()),
    Dict(:alg => Vern9()),
    Dict(:alg => ARKODE(Sundials.Implicit(), order=5, linear_solver=:Dense)),
    Dict(:alg => ETDRK3(krylov=true, m=20), :dts => 1e-3 * multipliers),
    Dict(:alg => ETDRK4(krylov=true, m=20), :dts => 1e-3 * multipliers),
    Dict(:alg => Yoshida4SplitStep(), :dts => 5.0e-3 * multipliers),
    Dict(:alg => Yoshida6SplitStep(), :dts => 2.0e-2 * multipliers),
]
labels = hcat(
    "Vern7",
    "Vern9",
    "ARKODE5",
    "ETDRK3 (m=20)",
    "ETDRK4 (m=20)",
    "Yoshida4SplitStep",
    "Yoshida6SplitStep",
)
@time wp = WorkPrecisionSet(prob, abstols, reltols, setups;
    print_names=true, names=labels, numruns=5, error_estimate=:l2,
    save_everystep=false, appxsol=test_sol, maxiters=Int(1e7));

plot(wp, label=labels, markershape=:auto, title="Between Families, Low Tolerances")
```

```
Vern7
Vern9
ARKODE5
ETDRK3 (m=20)
ETDRK4 (m=20)
Yoshida4SplitStep
Yoshida6SplitStep
490.283086 seconds (2.89 M allocations: 247.659 MiB, 0.01% gc time)
```


![](figures/nls_spectral_wpd_13_1.png)


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/SimpleHandwrittenPDE","nls_spectral_wpd.jmd")
```

Computer Information:

```
Julia Version 1.12.7
Commit 6d172b025e4 (2026-08-15 08:05 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 10 × 12th Gen Intel(R) Core(TM) i5-12600
  WORD_SIZE: 64
  LLVM: libLLVM-18.1.7 (ORCJIT, alderlake)
  GC: Built with stock GC
Threads: 10 default, 1 interactive, 10 GC (on 10 virtual cores)
Environment:
  JULIA_NUM_THREADS = auto

```

Package Information:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/SimpleHandwrittenPDE/Project.toml`
⌃ [47edcb42] ADTypes v1.25.0
  [2169fc97] AlgebraicMultigrid v2.0.2
  [b30e2e7b] ClassicalOrthogonalPolynomials v0.15.32
  [f3b72e0c] DiffEqDevTools v5.0.0
  [40713840] IncompleteLU v0.2.1
  [7f56f5a3] LSODA v1.2.0
⌃ [7ed4a6bd] LinearSolve v5.21.0
⌃ [1dea7af3] OrdinaryDiffEq v7.8.2
⌃ [6ad6398a] OrdinaryDiffEqBDF v2.7.1
⌃ [bbf590c4] OrdinaryDiffEqCore v4.22.0
⌃ [e0540318] OrdinaryDiffEqExponentialRK v2.4.0
⌃ [5960d6e9] OrdinaryDiffEqFIRK v2.8.9
⌃ [d28bc4f8] OrdinaryDiffEqHighOrderRK v2.2.3
⌃ [9f002381] OrdinaryDiffEqIMEXMultistep v2.3.1
⌅ [d4b830b4] OrdinaryDiffEqMultirate v2.7.0
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.7.5
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.9.11
⌃ [358294b1] OrdinaryDiffEqStabilizedRK v2.7.2
  [91a5bcdd] Plots v1.41.11
⌃ [31c91b34] SciMLBenchmarks v0.2.2
⌃ [c0aeaf25] SciMLOperators v1.30.5
  [9f842d2f] SparseConnectivityTracer v1.2.5
  [0a514795] SparseMatrixColorings v0.4.30
  [9f78cca6] SummationByPartsOperators v0.5.105
⌃ [c3572dad] Sundials v6.10.0
  [37e2e46d] LinearAlgebra v1.12.0
  [2f01184e] SparseArrays v1.12.0
Info Packages marked with ⌃ and ⌅ have new versions available. Those with ⌃ may be upgradable, but those with ⌅ are restricted by compatibility constraints from upgrading. To see why use `status --outdated`
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/SimpleHandwrittenPDE/Manifest.toml`
⌃ [47edcb42] ADTypes v1.25.0
  [14f7f29c] AMD v0.5.4
  [621f4979] AbstractFFTs v1.5.0
  [7d9f7c33] Accessors v0.1.46
  [79e6a3ab] Adapt v4.8.1
  [2169fc97] AlgebraicMultigrid v2.0.2
  [66dad0bd] AliasTables v1.1.3
  [dce04be8] ArgCheck v2.5.0
  [4fba245c] ArrayInterface v7.31.0
  [4c555306] ArrayLayouts v1.16.2
  [15f4f7f2] AutoHashEquals v2.3.0
  [aae01518] BandedMatrices v1.15.0
  [0e736298] Bessels v0.2.8
  [b2a6c25c] BinaryHeaps v1.1.0
  [62783981] BitTwiddlingConvenienceFunctions v0.1.6
  [8e7c35d0] BlockArrays v1.11.0
  [ffab5731] BlockBandedMatrices v0.13.12
⌃ [70df07ce] BracketingNonlinearSolve v1.15.0
⌅ [fa961155] CEnum v0.5.0
  [2a0fbf3d] CPUSummary v0.2.7
  [b30e2e7b] ClassicalOrthogonalPolynomials v0.15.32
  [fb6a15b2] CloseOpenIntervals v0.1.13
  [35d6a980] ColorSchemes v3.32.0
  [3da002f7] ColorTypes v0.12.5
  [c3611d14] ColorVectorSpace v0.11.3
  [5ae59095] Colors v0.13.4
  [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
⌃ [f70d9fcc] CommonWorldInvalidations v1.2.2
  [34da2185] Compat v4.18.1
  [b152e2b5] CompositeTypes v0.1.4
  [a33af91c] CompositionsBase v0.1.2
⌃ [2569d6c7] ConcreteStructs v0.2.8
  [187b0558] ConstructionBase v1.6.1
  [7ae1f121] ContinuumArrays v0.21.15
  [d38c429a] Contour v0.6.3
  [adafc99b] CpuId v0.3.3
  [a8cc5b0e] Crayons v4.2.0
  [717857b8] DSP v0.8.7
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [8bb1440f] DelimitedFiles v1.9.1
⌃ [2b5f629d] DiffEqBase v7.23.2
  [f3b72e0c] DiffEqDevTools v5.0.0
⌃ [77a26b50] DiffEqNoiseProcess v5.36.6
  [163ba53b] DiffResults v1.1.0
  [b552c78f] DiffRules v1.18.1
  [a0c0ee7d] DifferentiationInterface v0.7.22
⌃ [31c24e10] Distributions v0.25.136
⌅ [ffbed154] DocStringExtensions v0.9.5
  [5b8099bc] DomainSets v0.8.3
  [4e289a0a] EnumX v1.0.7
⌃ [f151be2c] EnzymeCore v0.8.29
⌃ [d4d017d3] ExponentialUtilities v1.38.2
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [c87230d0] FFMPEG v0.4.6
  [7a1cc6ca] FFTW v1.10.0
⌅ [7034ab61] FastBroadcast v1.5.2
  [9aa1b823] FastClosures v0.3.2
  [442a2c76] FastGaussQuadrature v1.3.0
⌃ [a4df4552] FastPower v1.5.2
  [057dd010] FastTransforms v0.17.7
  [1a297f60] FillArrays v1.19.0
⌃ [64ca27bc] FindFirstFunctions v3.4.1
⌃ [6a86dc24] FiniteDiff v2.33.0
  [53c48c17] FixedPointNumbers v0.9.4
  [1fa38f19] Format v1.3.7
  [f6369f11] ForwardDiff v1.5.1
  [a85aefff] FunctionMaps v0.1.2
  [069b7b12] FunctionWrappers v1.1.3
⌃ [77dc65aa] FunctionWrappersWrappers v1.13.0
  [46192b85] GPUArraysCore v0.2.2
  [28b8d3ca] GR v0.73.30
  [a0844989] Gamma v1.2.2
  [a8297547] GenericFFT v0.1.7
  [c145ed77] GenericSchur v0.6.0
⌅ [eafb193a] Highlights v0.5.3
  [3e5b6fbb] HostCPUFeatures v0.1.18
  [34004b35] HypergeometricFunctions v0.3.31
  [615f187c] IfElse v0.1.1
  [40713840] IncompleteLU v0.2.1
  [4858937d] InfiniteArrays v0.15.26
  [cde9dba0] InfiniteLinearAlgebra v0.10.6
  [e1ba4f0e] Infinities v0.1.13
  [842dd82b] InlineStrings v2.0.1
  [8197267c] IntervalSets v0.7.15
  [3587e190] InverseFunctions v0.1.18
  [41ab1584] InvertedIndices v1.3.1
  [92d709cd] IrrationalConstants v0.2.7
  [c8e1da08] IterTools v1.11.0
  [82899510] IteratorInterfaceExtensions v1.0.0
  [1019f520] JLFzf v0.1.11
  [692b3bcd] JLLWrappers v1.8.0
⌅ [682c06a0] JSON v0.21.4
⌃ [ba0b0d4f] Krylov v0.10.13
⌃ [2faa5264] LHLFactorization v2.2.3
  [7f56f5a3] LSODA v1.2.0
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.18
  [10f19ff3] LayoutPointers v0.1.17
  [5078a376] LazyArrays v2.14.14
  [d7e5e226] LazyBandedMatrices v0.11.20
  [21706172] LazyJLLWrappers v1.2.7
⌃ [87fe0de2] LineSearch v0.1.21
⌃ [7ed4a6bd] LinearSolve v5.21.0
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [bdcacae8] LoopVectorization v0.12.178
  [1914dd2f] MacroTools v0.5.17
  [d125e4d3] ManualMemory v0.1.8
  [a3b82374] MatrixFactorizations v3.2.1
⌃ [bb5d69b7] MaybeInplace v0.1.8
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
⌃ [46d2c3a1] MuladdMacro v0.2.7
  [ffc61752] Mustache v1.1.0
  [77ba4419] NaNMath v1.2.0
⌃ [8913a72c] NonlinearSolve v4.33.0
⌃ [be0214bd] NonlinearSolveBase v2.56.0
⌃ [5959db7a] NonlinearSolveFirstOrder v2.10.0
⌃ [9a2c21bd] NonlinearSolveQuasiNewton v1.16.1
⌃ [26075421] NonlinearSolveSpectralMethods v1.9.0
  [6fe1bfb0] OffsetArrays v1.18.0
⌅ [bac558e1] OrderedCollections v1.8.2
⌃ [1dea7af3] OrdinaryDiffEq v7.8.2
⌃ [6ad6398a] OrdinaryDiffEqBDF v2.7.1
⌃ [bbf590c4] OrdinaryDiffEqCore v4.22.0
⌃ [50262376] OrdinaryDiffEqDefault v2.6.3
⌃ [4302a76b] OrdinaryDiffEqDifferentiation v3.13.1
⌃ [e0540318] OrdinaryDiffEqExponentialRK v2.4.0
⌃ [5960d6e9] OrdinaryDiffEqFIRK v2.8.9
⌃ [d28bc4f8] OrdinaryDiffEqHighOrderRK v2.2.3
⌃ [9f002381] OrdinaryDiffEqIMEXMultistep v2.3.1
⌃ [1344f307] OrdinaryDiffEqLowOrderRK v2.2.8
⌅ [d4b830b4] OrdinaryDiffEqMultirate v2.7.0
⌃ [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.10.0
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.7.5
  [b4bd8bb3] OrdinaryDiffEqRosenbrockTableaus v2.4.2
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.9.11
⌃ [358294b1] OrdinaryDiffEqStabilizedRK v2.7.2
⌃ [b1df2697] OrdinaryDiffEqTsit5 v2.1.6
⌃ [79d7bb75] OrdinaryDiffEqVerner v2.4.3
  [90014a1f] PDMats v0.11.41
⌅ [d96e819e] Parameters v0.12.3
⌅ [69de0a69] Parsers v2.8.11
  [ccf2f8ad] PlotThemes v3.3.0
⌃ [995b91a9] PlotUtils v1.5.1
  [91a5bcdd] Plots v1.41.11
⌃ [e409e4f3] PoissonRandom v0.4.15
  [f517fe37] Polyester v0.7.19
  [1d0040c9] PolyesterWeave v0.2.2
  [c74db56a] PolynomialBases v0.4.28
  [f27b6e38] Polynomials v4.1.6
  [2dfb63ee] PooledArrays v1.4.3
⌃ [d236fae5] PreallocationTools v1.7.2
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [43287f4e] PtrArrays v1.4.0
⌃ [78ab2635] PureGebal v1.1.1
⌃ [0c0d3e7f] PureKLU v1.7.0
  [1fd47b50] QuadGK v2.11.3
  [c4ea9172] QuasiArrays v0.13.18
  [a3311ec8] ReactantCore v0.1.28
  [3cdcf5f2] RecipesBase v1.4.0
  [01d81517] RecipesPipeline v0.6.12
  [b889d2dc] RecurrenceRelationshipArrays v0.1.6
  [807425ed] RecurrenceRelationships v0.2.1
⌃ [731186ca] RecursiveArrayTools v4.6.2
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
⌃ [ae5879a3] ResettableStacks v1.4.0
⌃ [9fe22ead] RespecializeParams v1.3.0
  [79098fc4] Rmath v0.9.0
⌃ [47965b36] RootedTrees v2.27.0
⌃ [f2b01f46] Roots v3.0.17
⌃ [7e49a35a] RuntimeGeneratedFunctions v0.5.27
  [94e857df] SIMDTypes v0.1.0
  [476501e8] SLEEFPirates v0.6.46
⌃ [0bca4576] SciMLBase v3.61.1
  [b3e5b1b7] SciMLBenchmarkTools v1.2.0
⌃ [31c91b34] SciMLBenchmarks v0.2.2
⌃ [19f34311] SciMLJacobianOperators v0.1.20
⌃ [a6db7da4] SciMLLogging v2.1.0
⌃ [c0aeaf25] SciMLOperators v1.30.5
⌃ [431bcebd] SciMLPublic v1.3.0
⌃ [53ae85a6] SciMLStructures v1.10.6
  [6c6a2e73] Scratch v1.3.0
  [f8ebbe35] SemiseparableMatrices v0.4.1
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [992d4aef] Showoff v1.1.1
⌃ [727e6d20] SimpleNonlinearSolve v2.15.0
  [ce78b400] SimpleUnPack v1.1.0
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
⌃ [a57abbd0] SparseColumnPivotedQR v2.2.0
  [9f842d2f] SparseConnectivityTracer v1.2.5
  [0a514795] SparseMatrixColorings v0.4.30
  [276daf66] SpecialFunctions v2.9.2
⌅ [d9f839d0] SpecializedDeepcopy v0.2.2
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
  [9f78cca6] SummationByPartsOperators v0.5.105
⌃ [c3572dad] Sundials v6.10.0
⌃ [2efcf032] SymbolicIndexingInterface v0.3.57
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [62fd8b95] TensorCore v0.1.1
⌃ [8290d209] ThreadingUtilities v0.5.7
  [a759f4b9] TimerOutputs v1.2.3
  [c751599d] ToeplitzMatrices v0.8.5
  [781d530d] TruncatedStacktraces v1.4.0
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
  [9602ed7d] Unrolled v0.1.5
  [41fe7b60] Unzip v0.2.0
  [3d5dd08c] VectorizationBase v0.21.74
  [44d3d7a6] Weave v0.10.12
  [ddb6d928] YAML v0.4.18
⌃ [6e34b625] Bzip2_jll v1.0.10
  [83423d85] Cairo_jll v1.18.8+1
  [ee1fde0b] Dbus_jll v1.16.2+0
  [2702e6a9] EpollShim_jll v0.0.20230411+1
  [2e619515] Expat_jll v2.11.0+0
  [b22a6f82] FFMPEG_jll v9.1.0+0
  [f5851436] FFTW_jll v3.3.12+0
  [34b6f7d7] FastTransforms_jll v0.6.4+0
  [a3f928ae] Fontconfig_jll v2.18.4+0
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
  [c1c5ebd0] LAME_jll v4.1.0
  [88015f11] LERC_jll v4.3.1
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
  [aae0fff6] LSODA_jll v0.1.3+0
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
  [781609d7] GMP_jll v6.3.0+2
  [deac9b47] LibCURL_jll v8.15.0+0
  [e37daf67] LibGit2_jll v1.9.0+0
  [29816b5a] LibSSH2_jll v1.11.3+1
  [3a97d323] MPFR_jll v4.2.2+0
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

