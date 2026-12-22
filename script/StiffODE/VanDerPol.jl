using OrdinaryDiffEq, DiffEqDevTools, Sundials, ParameterizedFunctions, Plots, ODEInterfaceDiffEq, LSODA
using OrdinaryDiffEqBDF, OrdinaryDiffEqExponentialRK, OrdinaryDiffEqExtrapolation, OrdinaryDiffEqFIRK, OrdinaryDiffEqRosenbrock, OrdinaryDiffEqSDIRK, OrdinaryDiffEqStabilizedRK
using SciMLLogging
gr()
using LinearAlgebra, StaticArrays, RecursiveFactorization, Polyester, OrdinaryDiffEqCore

van = @ode_def begin
    dy = μ * ((1 - x^2) * y - x)
    dx = 1 * y
end μ

abstols = 1.0 ./ 10.0 .^ (5:9)
reltols = 1.0 ./ 10.0 .^ (2:6)

prob = ODEProblem{true, SciMLBase.FullSpecialize}(van, [1.0;1.0], (0.0, 6.3), 1.0e6)
probstatic = ODEProblem{false}(van, SA[0;2.0], (0.0, 6.3), 1.0e6)

sol = solve(prob, CVODE_BDF(), abstol = 1 / 10^14, reltol = 1 / 10^14)
sol2 = solve(probstatic, Rodas5P(), abstol = 1 / 10^14, reltol = 1 / 10^14)
probs = [prob, probstatic]
test_sol = [sol, sol2];


plot(sol, ylim = [-4;4])


plot(sol)


profile = StiffODE(
    coverage = :comprehensive,
    outputs = (:endpoint,),
    external = :available,
    include_static = true,
    reference_ids = (:rodas5p, :fbdf),
    abstols = abstols,
    reltols = reltols,
    maxiters = Int(1.0e5),
    numruns = 10,
    timeout = 60.0,
)
report = autobenchmark(
    prob, profile;
    static_prob = probstatic,
    reference = test_sol,
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "VanDerPol",
    verbose = SciMLLogging.None(),
)


for view in plot_views(report; lanes = (:endpoint,))
    display(plot(view))
end


Base.Text(report_summary_markdown(report; error_floor = 1.0e-13))


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])
