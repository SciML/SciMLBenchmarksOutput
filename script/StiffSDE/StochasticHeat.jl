using StochasticDiffEq, DiffEqNoiseProcess, LinearAlgebra, Statistics, SciMLBase

function generate_stiff_stoch_heat(D = 1, k = 1; N = 100, t_end = 3.0, adaptivealg = :RSwM3)
    A = Array(Tridiagonal([1.0 for i in 1:(N - 1)], [-2.0 for i in 1:N], [1.0 for i in 1:(N - 1)]))
    dx = 1 / N
    A = D / (dx^2) * A
    function f(du, u, p, t)
        return mul!(du, A, u)
    end
    #=
    function f(::Type{Val{:analytic}},u0,p,t,W)
        exp((A-k/2)*t+W*I)*u0 # no -k/2 for Strat
    end
    =#
    function g(du, u, p, t)
        return @. du = k * u
    end
    return SDEProblem(f, g, ones(N), (0.0, t_end), noise = WienerProcess(0.0, 0.0, 0.0, rswm = RSWM(adaptivealg = adaptivealg)))
end

N = 100
D = 1; k = 1
A = Array(Tridiagonal([1.0 for i in 1:(N - 1)], [-2.0 for i in 1:N], [1.0 for i in 1:(N - 1)]))
dx = 1 / N
A = D / (dx^2) * A;


prob = generate_stiff_stoch_heat(1.0, 1.0)
heat_stability = NamedTuple{(:method, :dt, :stable), Tuple{String, Float64, Bool}}[]
@time sol = solve(prob, SRIW1(), progress = true, abstol = 1.0e-6, reltol = 1.0e-6);


@time sol = solve(generate_stiff_stoch_heat(1.0, 1.0), SRIW1());


@time sol = solve(generate_stiff_stoch_heat(1.0, 1.0), SRIW1(), progress = true, adaptive = false, dt = 0.00005);
push!(heat_stability, (method = "SRIW1", dt = 0.00005, stable = SciMLBase.successful_retcode(sol) && sol.t[end] == sol.prob.tspan[2] && all(isfinite, sol.u[end])))


@time sol = solve(generate_stiff_stoch_heat(1.0, 1.0), EM(), progress = true, adaptive = false, dt = 0.00005);
push!(heat_stability, (method = "EM", dt = 0.00005, stable = SciMLBase.successful_retcode(sol) && sol.t[end] == sol.prob.tspan[2] && all(isfinite, sol.u[end])))


@time sol = solve(generate_stiff_stoch_heat(1.0, 1.0), ImplicitRKMil(), progress = true, adaptive = false, dt = 0.1);
push!(heat_stability, (method = "ImplicitRKMil", dt = 0.1, stable = SciMLBase.successful_retcode(sol) && sol.t[end] == sol.prob.tspan[2] && all(isfinite, sol.u[end])))


@time sol = solve(generate_stiff_stoch_heat(1.0, 1.0), ImplicitRKMil(), progress = true, adaptive = false, dt = 0.01);
push!(heat_stability, (method = "ImplicitRKMil", dt = 0.01, stable = SciMLBase.successful_retcode(sol) && sol.t[end] == sol.prob.tspan[2] && all(isfinite, sol.u[end])))


@time sol = solve(generate_stiff_stoch_heat(1.0, 1.0), ImplicitRKMil(), progress = true, adaptive = false, dt = 0.001);
push!(heat_stability, (method = "ImplicitRKMil", dt = 0.001, stable = SciMLBase.successful_retcode(sol) && sol.t[end] == sol.prob.tspan[2] && all(isfinite, sol.u[end])))


@time sol = solve(generate_stiff_stoch_heat(1.0, 1.0), ImplicitEM(), progress = true, adaptive = false, dt = 0.001);
push!(heat_stability, (method = "ImplicitEM", dt = 0.001, stable = SciMLBase.successful_retcode(sol) && sol.t[end] == sol.prob.tspan[2] && all(isfinite, sol.u[end])))


function simple_error(alg; kwargs...)
    sol = solve(generate_stiff_stoch_heat(1.0, 1.0, t_end = 0.25), alg; kwargs...)
    W_end = sol.W.u[end]
    return sum(abs2, sol.u[end] .- exp(A * sol.t[end] + W_end * I) * prob.u0)
end
heat_errors = Dict{String, Vector{Pair{Float64, Float64}}}()


heat_errors["EulerHeun"] = [0.00005 => mean(simple_error(EulerHeun(), dt = 0.00005) for i in 1:400)]


heat_errors["ImplicitRKMil"] = [0.1 => mean(simple_error(ImplicitRKMil(interpretation = SciMLBase.AlgorithmInterpretation.Stratonovich), adaptive = false, dt = 0.1) for i in 1:400)]


push!(heat_errors["ImplicitRKMil"], 0.01 => mean(simple_error(ImplicitRKMil(interpretation = SciMLBase.AlgorithmInterpretation.Stratonovich), adaptive = false, dt = 0.01) for i in 1:400))


push!(heat_errors["ImplicitRKMil"], 0.001 => mean(simple_error(ImplicitRKMil(interpretation = SciMLBase.AlgorithmInterpretation.Stratonovich), adaptive = false, dt = 0.001) for i in 1:400))


heat_errors["ImplicitEulerHeun"] = [0.001 => mean(simple_error(ImplicitEulerHeun(), adaptive = false, dt = 0.001) for i in 1:400)]


push!(heat_errors["ImplicitEulerHeun"], 0.01 => mean(simple_error(ImplicitEulerHeun(), adaptive = false, dt = 0.01) for i in 1:400))


push!(heat_errors["ImplicitEulerHeun"], 0.1 => mean(simple_error(ImplicitEulerHeun(), adaptive = false, dt = 0.1) for i in 1:400))


sol = solve(generate_stiff_stoch_heat(1.0, 1.0, adaptivealg = :RSwM1), SRIW1());
push!(heat_stability, (method = "SRIW1 (RSwM1 noise process)", dt = NaN, stable = SciMLBase.successful_retcode(sol) && sol.t[end] == sol.prob.tspan[2] && all(isfinite, sol.u[end])))


println("Stochastic heat results computed from the solves above:")
for run in heat_stability
    step = isnan(run.dt) ? "adaptive stepping" : "dt = $(run.dt)"
    println("  $(run.method) with $step: $(run.stable ? "stable" : "unstable")")
end
for method in ("EulerHeun", "ImplicitRKMil", "ImplicitEulerHeun")
    measurements = sort(heat_errors[method]; by = first, rev = true)
    for (dt, err) in measurements
        println("  $method squared error at dt = $dt: $(round(err; sigdigits = 4))")
    end
    for i in 1:(length(measurements) - 1)
        coarse_dt, coarse_error = measurements[i]
        fine_dt, fine_error = measurements[i + 1]
        println("  $method error ratio, dt = $coarse_dt to $fine_dt: $(round(coarse_error / fine_error; sigdigits = 3))")
    end
end


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])
