using OrdinaryDiffEq, OrdinaryDiffEqCore, Sundials, DiffEqDevTools, Plots,
    ODEInterfaceDiffEq, LSODA
using OrdinaryDiffEqAdamsBashforthMoulton, OrdinaryDiffEqExtrapolation,
    OrdinaryDiffEqHighOrderRK, OrdinaryDiffEqLowOrderRK, OrdinaryDiffEqVerner
using Polyester
using SciMLLogging
using Random
Random.seed!(123)
gr()

function f(du, u, p, t)
    return @inbounds for i in eachindex(u)
        du[i] = 1.01 * u[i]
    end
end
function f_analytic(u₀, p, t)
    return u₀ * exp(1.01 * t)
end
tspan = (0.0, 10.0)
prob = ODEProblem(
    ODEFunction{true, SciMLBase.FullSpecialize}(f, analytic = f_analytic),
    rand(100, 100), tspan,
)

abstols = 1.0 ./ 10.0 .^ (3:13)
reltols = 1.0 ./ 10.0 .^ (0:10)
dense_sol = TestSolution(solve(prob, Vern9(), abstol = 1 / 10^14, reltol = 1 / 10^14));


dts = [1, 1 / 2, 1 / 4, 1 / 10, 1 / 20, 1 / 40, 1 / 60, 1 / 80, 1 / 100, 1 / 140, 1 / 240]
profile = NonstiffODE(
    coverage = :comprehensive,
    outputs = (:endpoint, :dense),
    external = :available,
    include_static = false,
    include_simd = false,
    abstols = abstols,
    reltols = reltols,
    maxiters = 10000,
    numruns = 20,
    extra_setups = [
        Dict(
            :alg => RK4(),
            :dts => dts,
            :name => "RK4 (fixed dt)",
            :tags => [:explicit_rk],
            :lanes => [:endpoint],
        ),
    ],
)
report = autobenchmark(
    prob, profile;
    dense_reference = dense_sol,
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "Linear100x100",
    verbose = SciMLLogging.None(),
)


for view in plot_views(report; lanes = (:endpoint,))
    display(plot(view))
end


for view in plot_views(report; lanes = (:dense_output,))
    display(plot(view))
end


Base.Text(report_summary_markdown(report; error_floor = 1.0e-14))


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])
