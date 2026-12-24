
using StochasticDiffEq, Plots, DiffEqDevTools, SDEProblemLibrary
using SciMLLogging
import SDEProblemLibrary: prob_sde_additivesystem,
                          prob_sde_additive, prob_sde_2Dlinear, prob_sde_linear,
                          prob_sde_wave
gr()
const N = 1000
const RELTOLS = 1.0 ./ 10.0 .^ (1:5)
const ABSTOLS = RELTOLS
const DTS = 1.0 ./ 5.0 .^ ((1:length(RELTOLS)) .+ 1)


prob_add_sys = remake(prob_sde_additivesystem, tspan = (0.0, 1.0))

profile_add_sys = NonstiffSDE(
    coverage = :comprehensive,
    error_mode = :strong,
    noise_type = :additive,
    abstols = ABSTOLS,
    reltols = RELTOLS,
    dts = DTS,
    numruns = 20,
    numruns_error = N,
    parallel_type = :threads,
    maxiters = Int(1e7),
    timeout = 60.0,
)
report_add_sys = autobenchmark(
    prob_add_sys, profile_add_sys;
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "Additive Noise System SDE",
    verbose = SciMLLogging.None(),
)
for view in plot_views(report_add_sys; lanes = (:strong,))
    display(plot(view))
end


Base.Text(report_summary_markdown(report_add_sys))


prob_add = remake(prob_sde_additive, tspan = (0.0, 1.0))

profile_add = NonstiffSDE(
    coverage = :comprehensive,
    error_mode = :strong,
    noise_type = :additive,
    abstols = ABSTOLS,
    reltols = RELTOLS,
    dts = DTS,
    numruns = 20,
    numruns_error = N,
    parallel_type = :threads,
    maxiters = Int(1e7),
    timeout = 60.0,
)
report_add = autobenchmark(
    prob_add, profile_add;
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "Additive Noise Scalar SDE",
    verbose = SciMLLogging.None(),
)
for view in plot_views(report_add; lanes = (:strong,))
    display(plot(view))
end


Base.Text(report_summary_markdown(report_add))


prob_2dlin = remake(prob_sde_2Dlinear, tspan = (0.0, 1.0))

profile_2dlin = NonstiffSDE(
    coverage = :comprehensive,
    error_mode = :strong,
    noise_type = :diagonal,
    abstols = ABSTOLS,
    reltols = RELTOLS,
    dts = DTS,
    numruns = 20,
    numruns_error = N,
    parallel_type = :threads,
    maxiters = Int(1e7),
    timeout = 60.0,
)
report_2dlin = autobenchmark(
    prob_2dlin, profile_2dlin;
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "2D Linear Diagonal SDE",
    verbose = SciMLLogging.None(),
)
for view in plot_views(report_2dlin; lanes = (:strong,))
    display(plot(view))
end


Base.Text(report_summary_markdown(report_2dlin))


prob_lin = remake(prob_sde_linear, tspan = (0.0, 1.0))

profile_lin = NonstiffSDE(
    coverage = :comprehensive,
    error_mode = :strong,
    noise_type = :diagonal,
    abstols = ABSTOLS,
    reltols = RELTOLS,
    dts = DTS,
    numruns = 20,
    numruns_error = N,
    parallel_type = :threads,
    maxiters = Int(1e7),
    timeout = 60.0,
)
report_lin = autobenchmark(
    prob_lin, profile_lin;
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "Linear Scalar SDE",
    verbose = SciMLLogging.None(),
)
for view in plot_views(report_lin; lanes = (:strong,))
    display(plot(view))
end


Base.Text(report_summary_markdown(report_lin))


prob_wave = remake(prob_sde_wave, tspan = (0.0, 1.0))

profile_wave = NonstiffSDE(
    coverage = :comprehensive,
    error_mode = :strong,
    noise_type = :diagonal,
    abstols = ABSTOLS,
    reltols = RELTOLS,
    dts = DTS,
    numruns = 20,
    numruns_error = N,
    parallel_type = :threads,
    maxiters = Int(1e7),
    timeout = 60.0,
)
report_wave = autobenchmark(
    prob_wave, profile_wave;
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "Wave Scalar SDE",
    verbose = SciMLLogging.None(),
)
for view in plot_views(report_wave; lanes = (:strong,))
    display(plot(view))
end


Base.Text(report_summary_markdown(report_wave))


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])

