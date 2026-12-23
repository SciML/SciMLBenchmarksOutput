
using DelayDiffEq, DiffEqDevTools, DDEProblemLibrary, Plots, SciMLLogging
using OrdinaryDiffEqCore: IController
using OrdinaryDiffEqHighOrderRK, OrdinaryDiffEqLowOrderRK, OrdinaryDiffEqRosenbrock,
    OrdinaryDiffEqSDIRK, OrdinaryDiffEqTsit5, OrdinaryDiffEqVerner
import DDEProblemLibrary: prob_dde_RADAR5_robertson
gr()


prob = remake(prob_dde_RADAR5_robertson; tspan = (0.0, 1.0), dt = 1e-6)


sol = solve(prob, MethodOfSteps(Rodas5P());
    reltol = 1e-14, abstol = [1e-14, 1e-20, 1e-14], dt = 1e-6)
plot(sol; title = "Robertson DDE Solution (t ∈ [0, 1])")


abstols = 1.0 ./ 10.0 .^ (4:11)
reltols = 1.0 ./ 10.0 .^ (1:8)

profile = StiffDDE(
    coverage = :comprehensive,
    outputs = (:endpoint, :dense),
    include_explicit = true,
    abstols = abstols,
    reltols = reltols,
    numruns = 10,
    maxiters = Int(1e5),
    timeout = 60.0,
)
report = autobenchmark(
    prob, profile;
    reference = sol,
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "Robertson",
    verbose = SciMLLogging.None(),
)


for view in plot_views(report; lanes = (:endpoint,))
    display(plot(view))
end


for view in plot_views(report; lanes = (:dense_output,))
    display(plot(view))
end


Base.Text(report_summary_markdown(report; error_floor = 1e-13))


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])

