
using DelayDiffEq, DiffEqDevTools, DDEProblemLibrary, Plots, SciMLLogging
using OrdinaryDiffEqHighOrderRK, OrdinaryDiffEqLowOrderRK, OrdinaryDiffEqRosenbrock,
    OrdinaryDiffEqSDIRK, OrdinaryDiffEqTsit5, OrdinaryDiffEqVerner
import DDEProblemLibrary: prob_dde_RADAR5_oregonator
gr()


sol = solve(prob_dde_RADAR5_oregonator, MethodOfSteps(Rodas5P());
    reltol = 1e-14, abstol = 1e-21)
plot(sol; title = "RADAR5 Oregonator Solution")


abstols = 1.0 ./ 10.0 .^ (10:17)
reltols = 1.0 ./ 10.0 .^ (1:8)

profile = StiffDDE(
    coverage = :comprehensive,
    outputs = (:endpoint, :dense),
    include_explicit = true,
    abstols = abstols,
    reltols = reltols,
    numruns = 10,
    maxiters = Int(1e6),
    timeout = 60.0,
)
report = autobenchmark(
    prob_dde_RADAR5_oregonator, profile;
    reference = sol,
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "Oregonator",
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

