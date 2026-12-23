
using DelayDiffEq, DiffEqDevTools, Plots, SciMLLogging
using OrdinaryDiffEqLowOrderRK, OrdinaryDiffEqTsit5, OrdinaryDiffEqVerner
using OrdinaryDiffEqNonlinearSolve: NLFunctional
using DDEProblemLibrary: prob_dde_DDETST_A2
gr()

prob = remake(prob_dde_DDETST_A2; calck = true)

sol = solve(prob, MethodOfSteps(Vern9(); fpsolve = NLFunctional(; max_iter = 1000));
    reltol = 1e-14, abstol = 1e-14)
plot(sol)


abstols = 1.0 ./ 10.0 .^ (4:11)
reltols = 1.0 ./ 10.0 .^ (1:8)

profile = NonstiffDDE(
    coverage = :comprehensive,
    outputs = (:endpoint, :dense),
    fpsolve = NLFunctional(; max_iter = 1000),
    exclude = [:bs5],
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
    problem_name = "WheldonKirkFinlay",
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

