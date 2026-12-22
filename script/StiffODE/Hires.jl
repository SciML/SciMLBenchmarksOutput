using OrdinaryDiffEq, ParameterizedFunctions, Plots, ODEInterfaceDiffEq, LSODA,
    DiffEqDevTools, Sundials
using OrdinaryDiffEqBDF, OrdinaryDiffEqExponentialRK, OrdinaryDiffEqExtrapolation, OrdinaryDiffEqFIRK, OrdinaryDiffEqRosenbrock, OrdinaryDiffEqSDIRK, OrdinaryDiffEqStabilizedRK
using SciMLLogging
using LinearAlgebra, StaticArrays, RecursiveFactorization, Polyester, OrdinaryDiffEqCore

gr() #gr(fmt=:png)

f = @ode_def Hires begin
    dy1 = -1.71 * y1 + 0.43 * y2 + 8.32 * y3 + 0.0007
    dy2 = 1.71 * y1 - 8.75 * y2
    dy3 = -10.03 * y3 + 0.43 * y4 + 0.035 * y5
    dy4 = 8.32 * y2 + 1.71 * y3 - 1.12 * y4
    dy5 = -1.745 * y5 + 0.43 * y6 + 0.43 * y7
    dy6 = -280.0 * y6 * y8 + 0.69 * y4 + 1.71 * y5 -
        0.43 * y6 + 0.69 * y7
    dy7 = 280.0 * y6 * y8 - 1.81 * y7
    dy8 = -280.0 * y6 * y8 + 1.81 * y7
end

u0 = zeros(8)
u0[1] = 1
u0[8] = 0.0057

prob = ODEProblem{true, SciMLBase.FullSpecialize}(f, u0, (0.0, 321.8122))
probstatic = ODEProblem{false}(f, SVector{8}(u0), (0.0, 321.8122))

sol = solve(prob, CVODE_BDF(), abstol = 1 / 10^14, reltol = 1 / 10^14)
sol2 = solve(probstatic, Rodas5P(), abstol = 1 / 10^14, reltol = 1 / 10^14)
probs = [prob, probstatic]
test_sol = [sol, sol2];

abstols = 1.0 ./ 10.0 .^ (4:11)
reltols = 1.0 ./ 10.0 .^ (1:8);


plot(sol)


plot(sol, tspan = (0.0, 5.0))


profile = StiffODE(
    coverage = :comprehensive,
    outputs = (:endpoint, :dense),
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
    problem_name = "Hires",
    verbose = SciMLLogging.None(),
)


for view in plot_views(report; lanes = (:endpoint,))
    display(plot(view))
end


for view in plot_views(report; lanes = (:dense_output,))
    display(plot(view))
end


Base.Text(report_summary_markdown(report; error_floor = 1.0e-13))


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])
