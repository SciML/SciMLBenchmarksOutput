
using StochasticDiffEq, DiffEqDevTools, ParameterizedFunctions, SDEProblemLibrary
using SciMLLogging
using Plots
gr()
import SDEProblemLibrary: prob_sde_additive,
                          prob_sde_linear, prob_sde_wave
const N = 1000
const RELTOLS = 1.0 ./ 10.0 .^ (1:5)
const ABSTOLS = RELTOLS
const DTS = 1.0 ./ 5.0 .^ ((1:length(RELTOLS)) .+ 1)
const SAMPLE_SIZE = Int[10; 1e2; 1e3; 1e4]
weak_results = NamedTuple[]
function record_weak_results!(problem, wp_set, se)
    methods = [
        (
            name = wp.name,
            errors = Float64.(getproperty(wp.errors, wp_set.error_estimate)),
            times = Float64.(wp.times),
        ) for wp in wp_set.wps
    ]
    push!(weak_results, (problem = problem, line = Float64(se[3]), methods = methods))
end
function plot_weak_views(report, se_line)
    for view in plot_views(report; lanes = (:weak,))
        p = plot(view)
        wp_set = last(view)
        finite_times = [t for wp in wp_set.wps for t in wp.times if isfinite(t) && t > 0]
        if !isempty(finite_times) && isfinite(se_line) && se_line > 0
            plot!(p, [se_line; se_line], [minimum(finite_times), maximum(finite_times)];
                color = :red, linestyle = :dash, label = "95% sampling half-width (N = $N)", lw = 3)
        end
        display(p)
    end
end


prob_add = prob_sde_additive
expected_add = (prob_add.u0 + prob_add.p[2] * prob_add.tspan[2]) / sqrt(1 + prob_add.tspan[2])

profile_add = NonstiffSDE(
    coverage = :comprehensive,
    error_mode = :weak,
    noise_type = :additive,
    abstols = ABSTOLS,
    reltols = RELTOLS,
    dts = DTS,
    expected_value = expected_add,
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
    problem_name = "Additive Noise Weak SDE",
    verbose = SciMLLogging.None(),
)
se_add = get_sample_errors(prob_add, Dict(:alg => SRIW1()), numruns = SAMPLE_SIZE,
    save_everystep = false, parallel_type = :threads,
    sample_error_runs = 100_000, solution_runs = 100)
record_weak_results!("Additive noise", report_add.lanes[:weak], se_add)
plot_weak_views(report_add, se_add[3])


Base.Text(report_summary_markdown(report_add))


prob_lin = prob_sde_linear
expected_lin = prob_lin.u0 * exp(1.01 * prob_lin.tspan[2])

profile_lin = NonstiffSDE(
    coverage = :comprehensive,
    error_mode = :weak,
    noise_type = :diagonal,
    # RI5 diverges to NaN slowly on linear multiplicative noise.
    exclude = [:ri5],
    abstols = ABSTOLS,
    reltols = RELTOLS,
    dts = DTS,
    expected_value = expected_lin,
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
    problem_name = "Linear Scalar Noise Weak SDE",
    verbose = SciMLLogging.None(),
)
se_lin = get_sample_errors(prob_lin, Dict(:alg => SRIW1()), numruns = SAMPLE_SIZE,
    save_everystep = false, parallel_type = :threads,
    sample_error_runs = 100_000, solution_runs = 100)
record_weak_results!("Linear scalar noise", report_lin.lanes[:weak], se_lin)
plot_weak_views(report_lin, se_lin[3])


Base.Text(report_summary_markdown(report_lin))


prob_wave = prob_sde_wave

profile_wave = NonstiffSDE(
    coverage = :comprehensive,
    error_mode = :weak,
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
    problem_name = "Scalar Wave Weak SDE",
    verbose = SciMLLogging.None(),
)
se_wave = get_sample_errors(prob_wave, Dict(:alg => SRIW1()), numruns = SAMPLE_SIZE,
    save_everystep = false, parallel_type = :threads,
    sample_error_runs = 100_000, solution_runs = 100)
record_weak_results!("Scalar wave", report_wave.lanes[:weak], se_wave)
plot_weak_views(report_wave, se_wave[3])


Base.Text(report_summary_markdown(report_wave))


println("Weak work-precision results computed from the curves above:")
for result in weak_results
    reaching = NamedTuple{(:name, :time), Tuple{String, Float64}}[]
    not_reached = String[]
    for method in result.methods
        qualifying_times = [time for (error, time) in zip(method.errors, method.times) if isfinite(error) && error <= result.line && isfinite(time) && time >= 0]
        if isempty(qualifying_times)
            push!(not_reached, method.name)
        else
            push!(reaching, (name = method.name, time = minimum(qualifying_times)))
        end
    end
    sort!(reaching; by = r -> r.time)
    ordered = isempty(reaching) ? "none" : join(["$(r.name) ($(round(r.time; sigdigits = 3)) s)" for r in reaching], " < ")
    not_reaching = isempty(not_reached) ? "none" : join(not_reached, ", ")
    println("  $(result.problem), sample-error line = $(round(result.line; sigdigits = 4)): reaching, cheapest first: $ordered; not reaching: $not_reaching")
end


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])

