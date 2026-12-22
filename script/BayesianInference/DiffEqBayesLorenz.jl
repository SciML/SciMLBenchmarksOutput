using DiffEqBayes
using DiffEqCallbacks, StaticArrays
using Distributions, StanSample, DynamicHMC, Turing
using OrdinaryDiffEq, RecursiveArrayTools, ParameterizedFunctions, DiffEqCallbacks
using Plots, LinearAlgebra


"""Print elapsed sampling time, allocated bytes, and the Turing chain."""
function display_ess_per_sec(chain, timed)
    println("Elapsed time: $(round(timed.time; digits = 2)) seconds")
    println("Allocated: $(round(timed.bytes / 2^30; digits = 3)) GiB ($(timed.bytes) bytes)")
    return display(chain)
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
    return
end


gr(fmt = :png)


g1 = @ode_def LorenzExample begin
    dx = σ * (y - x)
    dy = x * (ρ - z) - y
    dz = x * y - β * z
end σ ρ β


r0 = [1.0; 0.0; 0.0]
tspan = (0.0, 30.0)
p = [10.0, 28.0, 2.66]


prob = ODEProblem(g1, r0, tspan, p)
sol = solve(prob, Tsit5())


sr0 = SA[1.0; 0.0; 0.0]
tspan = (0.0, 30.0)
sp = SA[10.0, 28.0, 2.66]
sprob = ODEProblem{false, SciMLBase.FullSpecialize}(g1, sr0, tspan, sp)
sol = solve(sprob, Tsit5())


t = collect(range(1, stop = 30, length = 30))
sig = 0.49
data = convert(Array, VectorOfArray([(sol(t[i]) + sig * randn(3)) for i in 1:length(t)]))


Plots.scatter(t, data[1, :], markersize = 4, color = :purple)
Plots.scatter!(t, data[2, :], markersize = 4, color = :yellow)
Plots.scatter!(t, data[3, :], markersize = 4, color = :black)
plot!(sol)


cb = AdaptiveProbIntsUncertainty(5)
monte_prob = EnsembleProblem(prob)
sim = solve(
    monte_prob, Tsit5(), trajectories = 100, callback = cb, reltol = 1.0e-5, abstol = 1.0e-5
)
plot(sim, vars = (0, 1), linealpha = 0.4)


cb = AdaptiveProbIntsUncertainty(5)
monte_prob = EnsembleProblem(prob)
sim = solve(
    monte_prob, Tsit5(), trajectories = 100, callback = cb, reltol = 1.0e-6, abstol = 1.0e-6
)
plot(sim, vars = (0, 1), linealpha = 0.4)


cb = AdaptiveProbIntsUncertainty(5)
monte_prob = EnsembleProblem(prob)
sim = solve(
    monte_prob, Tsit5(), trajectories = 100, callback = cb, reltol = 1.0e-8, abstol = 1.0e-8
)
plot(sim, vars = (0, 1), linealpha = 0.4)


priors = [
    truncated(Normal(10, 2), 1, 15), truncated(Normal(30, 5), 1, 45),
    truncated(Normal(2.5, 0.5), 1, 4),
]


@time bayesian_result_stan = stan_inference(
    prob, :rk45, t, data, priors;
    solve_kwargs = Dict(:reltol => 1.0e-8, :abstol => 1.0e-8),
    sample_kwargs = Dict(:delta => 0.85),
    vars = (DiffEqBayes.StanODEData(), InverseGamma(2, 3))
)


display_stan_timing(bayesian_result_stan)


@model function fitlorenz(data, prob)
    # Prior distributions.
    σ ~ filldist(InverseGamma(2, 3), 3)
    σ_param ~ truncated(Normal(10, 2), 1, 15)
    ρ ~ truncated(Normal(30, 5), 1, 45)
    β ~ truncated(Normal(2.5, 0.5), 1, 4)

    # Simulate Lorenz model.
    p = SA[σ_param, ρ, β]
    _prob = remake(prob, p = p)
    predicted = solve(_prob, Vern9(); saveat = t, reltol = 1.0e-8, abstol = 1.0e-8)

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


display_ess_per_sec(chain, timed_turing_direct)


# DiffEqBayes captures `likelihood` inside its Turing model, so both calls below
# must pass the same callable for the warmup to compile the timed specialization.
lorenz_likelihood(u, p, t, σ) = _mvn(u, σ)

# Warmup run to compile all code paths before timing, matching the direct model above
turing_inference(
    sprob, Vern9(), t, data, priors;
    sample_args = (sampler = Turing.NUTS(0.85), num_samples = 10),
    solve_kwargs = Dict(:reltol => 1.0e-8, :abstol => 1.0e-8),
    likelihood = lorenz_likelihood,
    likelihood_dist_priors = [InverseGamma(2, 3), InverseGamma(2, 3), InverseGamma(2, 3)]
)

timed_turing_backend = @timed bayesian_result_turing = turing_inference(
    sprob, Vern9(), t, data, priors;
    sample_args = (sampler = Turing.NUTS(0.85), num_samples = 10_000),
    solve_kwargs = Dict(:reltol => 1.0e-8, :abstol => 1.0e-8),
    likelihood = lorenz_likelihood,
    likelihood_dist_priors = [InverseGamma(2, 3), InverseGamma(2, 3), InverseGamma(2, 3)]
)
bayesian_result_turing


println(
    "Direct Turing model: $(round(timed_turing_direct.time; digits = 2)) s, ",
    "$(round(timed_turing_direct.bytes / 2^30; digits = 3)) GiB allocated, ",
    sum(chain[:numerical_error]), " divergent transitions"
)
println(
    "DiffEqBayes backend: $(round(timed_turing_backend.time; digits = 2)) s, ",
    "$(round(timed_turing_backend.bytes / 2^30; digits = 3)) GiB allocated, ",
    sum(bayesian_result_turing[:numerical_error]), " divergent transitions"
)
println(
    "Backend / direct: $(round(timed_turing_backend.time / timed_turing_direct.time; sigdigits = 2))x time, ",
    "$(round(timed_turing_backend.bytes / timed_turing_direct.bytes; sigdigits = 2))x allocated"
)


@time bayesian_result_dynamichmc = dynamichmc_inference(
    prob, Tsit5(), t, data, priors; solve_kwargs = (reltol = 1.0e-8, abstol = 1.0e-8)
)


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])
