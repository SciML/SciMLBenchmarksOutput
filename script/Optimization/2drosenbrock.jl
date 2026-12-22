# Define the problem to solve
using Optimization, ForwardDiff, Zygote, BenchmarkTools

rosenbrock(x, p) = (p[1] - x[1])^2 + p[2] * (x[2] - x[1]^2)^2
x0 = zeros(2)
_p = [1.0, 100.0]

f = OptimizationFunction(rosenbrock, Optimization.AutoForwardDiff())
l1 = rosenbrock(x0, _p)
prob = OptimizationProblem(f, x0, _p)


using OptimizationOptimJL


@btime sol = solve(prob, SimulatedAnnealing())


prob = OptimizationProblem(f, x0, _p, lb = [-1.0, -1.0], ub = [0.8, 0.8])
@btime sol = solve(prob, SAMIN())


l1 = rosenbrock(x0, _p)
prob = OptimizationProblem(rosenbrock, x0, _p)
@btime sol = solve(prob, NelderMead())


optf = OptimizationFunction(rosenbrock, Optimization.AutoForwardDiff())
prob = OptimizationProblem(optf, x0, _p)
@btime sol = solve(prob, BFGS())


@btime sol = solve(prob, Newton())


@btime sol = solve(prob, Optim.KrylovTrustRegion())


cons = (res, x, p) -> res .= [x[1]^2 + x[2]^2]
optf = OptimizationFunction(rosenbrock, Optimization.AutoForwardDiff(); cons = cons)

prob = OptimizationProblem(optf, x0, _p, lcons = [-Inf], ucons = [Inf])
@btime sol = solve(prob, IPNewton()) # Note that -Inf < x[1]^2 + x[2]^2 < Inf is always true


prob = OptimizationProblem(optf, x0, _p, lcons = [-5.0], ucons = [10.0])
@btime sol = solve(prob, IPNewton()) # Again, -5.0 < x[1]^2 + x[2]^2 < 10.0


prob = OptimizationProblem(
    optf, x0, _p, lcons = [-Inf], ucons = [Inf],
    lb = [-500.0, -500.0], ub = [50.0, 50.0]
)
@btime sol = solve(prob, IPNewton())


prob = OptimizationProblem(
    optf, x0, _p, lcons = [0.5], ucons = [0.5],
    lb = [-500.0, -500.0], ub = [50.0, 50.0]
)
@btime sol = solve(prob, IPNewton()) # Notice now that x[1]^2 + x[2]^2 ≈ 0.5:
# cons(sol.u, _p) = 0.49999999999999994

function con_c(res, x, p)
    return res .= [x[1]^2 + x[2]^2]
end

optf = OptimizationFunction(rosenbrock, Optimization.AutoForwardDiff(); cons = con_c)
prob = OptimizationProblem(optf, x0, _p, lcons = [-Inf], ucons = [0.25^2])
@btime sol = solve(prob, IPNewton()) # -Inf < con_c(sol.u, _p) = 0.25^2


function con2_c(res, x, p)
    return res .= [x[1]^2 + x[2]^2, x[2] * sin(x[1]) - x[1]]
end

optf = OptimizationFunction(rosenbrock, Optimization.AutoForwardDiff(); cons = con2_c)
prob = OptimizationProblem(optf, x0, _p, lcons = [-Inf, -Inf], ucons = [Inf, Inf])
@btime sol = solve(prob, IPNewton())


using OptimizationOptimisers
optf = OptimizationFunction(rosenbrock, Optimization.AutoZygote())
prob = OptimizationProblem(optf, x0, _p)
@btime sol = solve(prob, OptimizationOptimisers.Adam(0.05), maxiters = 1000, progress = false)


using OptimizationCMAEvolutionStrategy
@btime sol = solve(prob, CMAEvolutionStrategyOpt())


using OptimizationNLopt, ModelingToolkit
optf = OptimizationFunction(rosenbrock, Optimization.AutoSymbolics())
prob = OptimizationProblem(optf, x0, _p)

@btime sol = solve(prob, Opt(:LN_BOBYQA, 2))


@btime sol = solve(prob, Opt(:LD_LBFGS, 2))


prob = OptimizationProblem(optf, x0, _p, lb = [-1.0, -1.0], ub = [0.8, 0.8])
@btime sol = solve(prob, Opt(:LD_LBFGS, 2))


using OptimizationEvolutionary
@btime sol = solve(prob, CMAES(μ = 40, λ = 100), abstol = 1.0e-15) # -1.0 ≤ x[1], x[2] ≤ 0.8


using OptimizationBBO
prob = Optimization.OptimizationProblem(
    rosenbrock, x0, _p, lb = [-1.0, -1.0],
    ub = [0.8, 0.43]
)
@btime sol = solve(prob, BBO_adaptive_de_rand_1_bin()) # -1.0 ≤ x[1] ≤ 0.8, 0.2 ≤ x[2] ≤ 0.43


using SimpleOptimization: SimpleBFGS
using Printf: @printf, @sprintf

function measure_rosenbrock_bfgs(start, p, solver, options, tol, minimum_value)
    maxiters = 1000
    ad = Optimization.AutoForwardDiff()
    prob = OptimizationProblem(OptimizationFunction(rosenbrock, ad), copy(start), p)
    sol = solve(prob, solver; maxiters, options...)
    trial = @benchmark solve(sample_prob, $solver; maxiters = $maxiters, $options...) setup = (
        sample_prob = remake($prob; u0 = copy($start))
    ) evals = 1 seconds = 0.25
    timing = BenchmarkTools.median(trial)

    objective_evals, gradient_evals = Ref(0), Ref(0)
    function counted_objective(x, p)
        objective_evals[] += 1
        if eltype(x) <: ForwardDiff.Dual
            gradient_evals[] += 1
        end
        return rosenbrock(x, p)
    end
    counted_f = OptimizationFunction(counted_objective, ad)
    counted_prob = OptimizationProblem(counted_f, copy(start), p)
    counted_sol = solve(counted_prob, solver; maxiters, options...)
    @assert isequal(sol.u, counted_sol.u) && sol.retcode == counted_sol.retcode

    iterations = solver isa SimpleBFGS ? gradient_evals[] - 1 : sol.stats.iterations
    value = rosenbrock(sol.u, p)
    gradient_norm = maximum(abs, ForwardDiff.gradient(x -> rosenbrock(x, p), sol.u))
    return (;
        start = Tuple(start), tol, solver = nameof(typeof(solver)), sol.retcode,
        meets_target = abs(value - minimum_value) <= tol && gradient_norm <= tol,
        iterations, objective_evals = objective_evals[], gradient_evals = gradient_evals[],
        value, gradient_norm, time_us = timing.time / 1000, timing.allocs, timing.memory,
    )
end

rosenbrock_minimizer = [1.0, 1.0]
rosenbrock_minimum = 0.0
@assert rosenbrock(rosenbrock_minimizer, _p) == rosenbrock_minimum

bfgs_starts = (x0, [-1.2, 1.0], [0.8, 0.64], [1.2, 1.2])
bfgs_cases = [(; start, tol) for start in bfgs_starts for tol in (1.0e-6, 1.0e-10)]
bfgs_results = [
    measure_rosenbrock_bfgs(start, _p, solver, options, tol, rosenbrock_minimum)
        for (; start, tol) in bfgs_cases for (solver, options) in (
            (SimpleBFGS(), (; abstol = tol)),
            (Optim.BFGS(), (; g_abstol = tol, x_abstol = NaN, x_reltol = NaN, f_abstol = NaN, f_reltol = NaN)),
        )
]

@printf(
    "%11s %6s %10s %8s %4s %10s %10s\n",
    "Start", "Target", "Solver", "Retcode", "Met?", "f(x)", "‖∇f‖∞"
)
for row in bfgs_results
    @printf(
        "%11s %6.0e %10s %8s %4s %10.3e %10.3e\n",
        string(row.start), row.tol, row.solver, row.retcode, row.meets_target ? "yes" : "no",
        row.value, row.gradient_norm
    )
end

println()
@printf(
    "%11s %6s %10s %5s %6s %7s %9s %6s %6s\n",
    "Start", "Target", "Solver", "Iters", "f eval", "∇f eval", "Median μs", "Allocs", "Bytes"
)
for row in bfgs_results
    @printf(
        "%11s %6.0e %10s %5d %6d %7d %9.3f %6d %6d\n",
        string(row.start), row.tol, row.solver, row.iterations, row.objective_evals, row.gradient_evals,
        row.time_us, row.allocs, row.memory
    )
end


using Plots: Plots, scatter, scatter!

case_positions = 1:length(bfgs_cases)
case_labels = [@sprintf("%s\n%.0e", string(Tuple(start)), tol) for (; start, tol) in bfgs_cases]
time_plot = scatter(;
    xticks = (case_positions, case_labels), xlabel = "Starting point and tolerance",
    ylabel = "Median solve time (μs)", yscale = :log10, size = (820, 380), legend = :topright,
    left_margin = 5Plots.mm, bottom_margin = 5Plots.mm,
)
for (solver, offset, marker) in ((:SimpleBFGS, -0.08, :circle), (:BFGS, 0.08, :diamond))
    times = [row.time_us for row in bfgs_results if row.solver == solver]
    scatter!(time_plot, case_positions .+ offset, times; label = string(solver), markershape = marker)
end
time_plot


Threads.nthreads()


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])
