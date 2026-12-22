using NeuralPDE, Lux, ModelingToolkit, Optimization, OptimizationOptimJL, DomainSets
using OrdinaryDiffEq, Plots, BenchmarkTools
using OrdinaryDiffEqRosenbrock: Rodas5
using OrdinaryDiffEqTsit5: Tsit5
using Random
using Integrals: GaussLegendre
Random.seed!(42)

@parameters t
@variables i(..)
Di = Differential(t)
Ii = Integral(t in DomainSets.ClosedInterval(0, t))

eq = Di(i(t)) + 2 * i(t) + 5 * Ii(i(t)) ~ 1
bcs = [i(0.0) ~ 0.0]
domains = [t in DomainSets.Interval(0.0, 2.0)]

analytic(τ) = 0.5 * exp(-τ) * sin(2τ)
ts = 0.0:0.01:2.0
u_real = analytic.(ts)

# Evaluate a trained PINN solution at a numeric time τ.
# `t` is the symbolic variable, so the numeric argument is called τ.
function pinn_eval(sol, τ)
    v = sol(τ; dv = i(t))
    return v isa Number ? v : first(v)
end


chains = [
    ("Small (8)", Lux.Chain(Lux.Dense(1, 8, Lux.σ), Lux.Dense(8, 1))),
    ("Medium (15)", Lux.Chain(Lux.Dense(1, 15, Lux.σ), Lux.Dense(15, 1))),
]

pinn_results = []
for (name, chain) in chains
    strategy_ = QuadratureTraining(quadrature_alg = GaussLegendre(n = 5))
    discretization = PhysicsInformedNN(chain, strategy_)
    @named pde_system = PDESystem(eq, bcs, domains, [t], [i(t)])
    prob = NeuralPDE.discretize(pde_system, discretization)

    # Warmup (compile) then time a single training run
    Optimization.solve(prob, BFGS(); maxiters = 5)
    t_elapsed = @elapsed res = Optimization.solve(prob, BFGS(); maxiters = 50)

    u_pinn = [pinn_eval(res, τ) for τ in ts]
    l2 = sqrt(sum((u_real .- u_pinn) .^ 2) / length(ts))

    push!(pinn_results, (name, t_elapsed, l2, res))
    println("$name: Time=$(round(t_elapsed, digits = 1))s, L2=$l2")
end


function ide_ode!(du, u, p, τ)
    du[1] = u[2]
    return du[2] = -2 * u[2] - 5 * u[1]
end

prob_ode = ODEProblem(ide_ode!, [0.0, 1.0], (0.0, 2.0))

sol_tsit5 = solve(prob_ode, Tsit5(), saveat = 0.01)
sol_rodas = solve(prob_ode, Rodas5(), saveat = 0.01)

l2_tsit5 = sqrt(sum((u_real .- sol_tsit5[1, :]) .^ 2) / length(ts))
l2_rodas = sqrt(sum((u_real .- sol_rodas[1, :]) .^ 2) / length(ts))

# Minimum time over repeated runs (what @belapsed reports)
t_ode_tsit5 = @belapsed solve($prob_ode, Tsit5(), saveat = 0.01)
t_ode_rodas = @belapsed solve($prob_ode, Rodas5(), saveat = 0.01)

println("ODE Tsit5: Time=$(t_ode_tsit5)s, L2=$l2_tsit5")
println("ODE Rodas5: Time=$(t_ode_rodas)s, L2=$l2_rodas")


p1 = plot(ts, u_real, label = "Analytical", linewidth = 3, color = :black)
u_pinn_med = [pinn_eval(pinn_results[2][4], τ) for τ in ts]
plot!(p1, ts, u_pinn_med, label = "PINN (15 neurons)", linestyle = :dash, color = :blue)
plot!(p1, ts, sol_tsit5[1, :], label = "ODE Tsit5", linestyle = :dot, color = :red)
title!(p1, "Volterra IDE Solution Comparison")
xlabel!(p1, "t")
ylabel!(p1, "u(t)")


p2 = bar(
    ["PINN Small", "PINN Medium", "ODE Tsit5", "ODE Rodas5"],
    [pinn_results[1][3], pinn_results[2][3], l2_tsit5, l2_rodas],
    yscale = :log10, legend = false, color = [:blue, :blue, :red, :red]
)
title!(p2, "L2 Error Comparison (log scale)")
ylabel!(p2, "L2 Error")


p3 = bar(
    ["PINN Small", "PINN Medium", "ODE Tsit5", "ODE Rodas5"],
    [pinn_results[1][2], pinn_results[2][2], t_ode_tsit5, t_ode_rodas],
    yscale = :log10, legend = false, color = [:blue, :blue, :red, :red]
)
title!(p3, "Solve Time (log scale, seconds): PINN single run, ODE minimum of repeats")
ylabel!(p3, "Time (seconds)")


plot(p1, p2, p3, layout = (3, 1), size = (800, 900))


println("| Method | Time (s) | L2 Error |")
println("|--------|----------|----------|")
for (name, t_pinn, l2, _) in pinn_results
    println("| PINN $name | $(round(t_pinn, digits = 1)) | $(round(l2, sigdigits = 3)) |")
end
println("| ODE Tsit5 | $(round(t_ode_tsit5, sigdigits = 2)) | $(round(l2_tsit5, sigdigits = 3)) |")
println("| ODE Rodas5 | $(round(t_ode_rodas, sigdigits = 2)) | $(round(l2_rodas, sigdigits = 3)) |")


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])
