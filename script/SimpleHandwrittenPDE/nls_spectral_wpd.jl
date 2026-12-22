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


function nls_nonlinear!(du, w, p, t)
    N = p.N
    u = @view w[1:N]
    v = @view w[(N + 1):(2 * N)]
    du_u = @view du[1:N]
    du_v = @view du[(N + 1):(2 * N)]
    @. du_u = -2 * (u^2 + v^2) * v
    return @. du_v = 2 * (u^2 + v^2) * u
end

function nonlinear_schrodinger(N, L, alpha)
    D1 = fourier_derivative_operator(xmin = -L, xmax = L, N = N)
    D2 = D1^2  # Second derivative via squaring first derivative
    x = SBP.grid(D1)

    D2_mat = Matrix(D2)
    Z = zeros(N, N)
    A = alpha * [
        Z -D2_mat;
        D2_mat Z
    ]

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
    w3 = -1.177679984178871
    w0 = 1.0 - 2.0 * (w1 + w2 + w3)
    return (w1, w2, w3, w0, w3, w2, w1)
end

function _apply_linear_phase!(
        psi::Vector{ComplexF64}, fft_plan, bfft_plan,
        phase::Vector{ComplexF64}
    )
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
        [
            invN * cis(alpha * lambda_d2[k] * (0.5 * (weights[j] + weights[j + 1]) * h))
                for k in 1:N
        ] for j in 1:(S - 1)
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


L = 16.0 # Domain half-length
n = 256 # Number of grid points
alpha = 5.0 # Dispersive coefficient
xs, prob = nonlinear_schrodinger(n, L, alpha)

@time sol = solve(
    prob, AutoVern7(Rodas5P(autodiff = AutoFiniteDiff()));
    dt = 1.0e-4, reltol = 1.0e-12, abstol = 1.0e-12
);

test_sol = TestSolution(sol) # Reference solution for error estimation

tslices = LinRange(prob.tspan..., 50)
ys_u = mapreduce(t -> sol(t)[1:n], hcat, tslices)
plt = heatmap(xs, tslices, ys_u', xlabel = "x", ylabel = "t", title = "Re(ψ)")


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
@time wp = WorkPrecisionSet(
    prob, abstols, reltols, setups;
    print_names = true, names = labels, numruns = 5, error_estimate = :l2,
    save_everystep = false, appxsol = test_sol, maxiters = Int(1.0e7)
);

plot(wp, label = labels, markershape = :auto, title = "Explicit Methods")


abstols = 0.1 .^ (5:8) # all fixed dt methods so these don't matter much
reltols = 0.1 .^ (1:4)
multipliers = 0.5 .^ (0:3)
setups = [
    Dict(:alg => IMEXEuler(), :dts => 1.0e-3 * multipliers),
    Dict(:alg => CNAB2(), :dts => 1.0e-3 * multipliers),
    Dict(:alg => CNLF2(), :dts => 1.0e-3 * multipliers),
    Dict(:alg => SBDF2(), :dts => 1.0e-3 * multipliers),
]
labels = hcat(
    "IMEXEuler",
    "CNAB2",
    "CNLF2",
    "SBDF2",
)
@time wp = WorkPrecisionSet(
    prob, abstols, reltols, setups;
    print_names = true, names = labels, numruns = 5, error_estimate = :l2,
    save_everystep = false, appxsol = test_sol, maxiters = Int(1.0e5)
);

plot(wp, label = labels, markershape = :auto, title = "IMEX Methods, High Tolerance")


abstols = 0.1 .^ (5:8) # all fixed dt methods so these don't matter much
reltols = 0.1 .^ (1:4)
multipliers = 0.5 .^ (0:3)
setups = [
    Dict(:alg => NorsettEuler(krylov = true, m = 5), :dts => 1.0e-3 * multipliers),
    Dict(:alg => NorsettEuler(krylov = true, m = 20), :dts => 1.0e-3 * multipliers),
    Dict(:alg => ETDRK2(krylov = true, m = 5), :dts => 1.0e-3 * multipliers),
    Dict(:alg => ETDRK2(krylov = true, m = 20), :dts => 1.0e-3 * multipliers),
]
labels = hcat(
    "NorsettEuler (m=5)",
    "NorsettEuler (m=20)",
    "ETDRK2 (m=5)",
    "ETDRK2 (m=20)",
)
@time wp = WorkPrecisionSet(
    prob, abstols, reltols, setups;
    print_names = true, names = labels, numruns = 5, error_estimate = :l2,
    save_everystep = false, appxsol = test_sol, maxiters = Int(1.0e5)
);

plot(wp, label = labels, markershape = :auto, title = "ExpRK Methods, High Tolerance")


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
@time wp = WorkPrecisionSet(
    prob, abstols, reltols, setups;
    print_names = true, names = labels, numruns = 5, error_estimate = :l2,
    save_everystep = false, appxsol = test_sol, maxiters = Int(1.0e5)
);

plot(wp, label = labels, markershape = :auto, title = "Split-Step Fourier Methods, High Tolerance")


abstols = 0.1 .^ (5:8)
reltols = 0.1 .^ (1:4)
multipliers = 0.5 .^ (0:3)
setups = [
    Dict(:alg => Vern7()),
    Dict(:alg => CNAB2(), :dts => 1.0e-3 * multipliers),
    Dict(:alg => CNAB2(linsolve = KrylovJL_GMRES()), :dts => 1.0e-3 * multipliers),
    Dict(:alg => ETDRK2(krylov = true, m = 20), :dts => 1.0e-3 * multipliers),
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
@time wp = WorkPrecisionSet(
    prob, abstols, reltols, setups;
    print_names = true, names = labels, numruns = 5, error_estimate = :l2,
    save_everystep = false, appxsol = test_sol, maxiters = Int(1.0e7)
);

plot(wp, label = labels, markershape = :auto, title = "Between Families, High Tolerances")


abstols = 0.1 .^ (8:11)
reltols = 0.1 .^ (5:8)
setups = [
    Dict(:alg => Vern7()),
    Dict(:alg => Vern9()),
    Dict(:alg => ARKODE(Sundials.Implicit(), order = 3, linear_solver = :Dense)),
    Dict(:alg => ARKODE(Sundials.Implicit(), order = 4, linear_solver = :Dense)),
    Dict(:alg => ARKODE(Sundials.Implicit(), order = 5, linear_solver = :Dense)),
]
labels = hcat(
    "Vern7",
    "Vern9",
    "ARKODE3",
    "ARKODE4",
    "ARKODE5",
)
@time wp = WorkPrecisionSet(
    prob, abstols, reltols, setups;
    print_names = true, names = labels, numruns = 5, error_estimate = :l2,
    save_everystep = false, appxsol = test_sol, maxiters = Int(1.0e7)
);

plot(wp, label = labels, markershape = :auto, title = "Non-Stiff vs IMEX, Low Tolerances")


abstols = 0.1 .^ (7:11) # all fixed dt methods so these don't matter much
reltols = 0.1 .^ (4:8)
multipliers = 0.5 .^ (0:4)
setups = [
    Dict(:alg => ETDRK3(krylov = true, m = 20), :dts => 1.0e-3 * multipliers),
    Dict(:alg => ETDRK4(krylov = true, m = 20), :dts => 1.0e-3 * multipliers),
    Dict(:alg => HochOst4(krylov = true, m = 20), :dts => 1.0e-3 * multipliers),
]
labels = hcat(
    "ETDRK3 (m=20)",
    "ETDRK4 (m=20)",
    "HochOst4 (m=20)",
)
@time wp = WorkPrecisionSet(
    prob, abstols, reltols, setups;
    print_names = true, names = labels, numruns = 5, error_estimate = :l2,
    save_everystep = false, appxsol = test_sol, maxiters = Int(1.0e5)
);

plot(wp, label = labels, markershape = :auto, title = "ExpRK Methods, Low Tolerances")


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
@time wp = WorkPrecisionSet(
    prob, abstols, reltols, setups;
    print_names = true, names = labels, numruns = 5, error_estimate = :l2,
    save_everystep = false, appxsol = test_sol, maxiters = Int(1.0e5)
);

plot(wp, label = labels, markershape = :auto, title = "Split-Step Fourier Methods, Low Tolerances")


abstols = 0.1 .^ (7:11)
reltols = 0.1 .^ (4:8)
multipliers = 0.5 .^ (0:4)
setups = [
    Dict(:alg => Vern7()),
    Dict(:alg => Vern9()),
    Dict(:alg => ARKODE(Sundials.Implicit(), order = 5, linear_solver = :Dense)),
    Dict(:alg => ETDRK3(krylov = true, m = 20), :dts => 1.0e-3 * multipliers),
    Dict(:alg => ETDRK4(krylov = true, m = 20), :dts => 1.0e-3 * multipliers),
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
@time wp = WorkPrecisionSet(
    prob, abstols, reltols, setups;
    print_names = true, names = labels, numruns = 5, error_estimate = :l2,
    save_everystep = false, appxsol = test_sol, maxiters = Int(1.0e7)
);

plot(wp, label = labels, markershape = :auto, title = "Between Families, Low Tolerances")


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])
