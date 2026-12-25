
ENV["GKSwstype"] = "100"

using CUTEst
using DataFrames
using Plots
using StatsPlots
using StatsBase: countmap
using Statistics
using Printf

include(joinpath(isdefined(Main, :WEAVE_ARGS) ? WEAVE_ARGS[:folder] : @__DIR__,
    "cutest_benchmark_utils.jl"))


println("MAX_PROBLEMS_PER_CATEGORY = ", MAX_PROBLEMS_PER_CATEGORY)
println("MAX_NVAR = ", MAX_NVAR)
println("SOLVE_MAXITERS = ", SOLVE_MAXITERS)
println("SOLVE_TIMEOUT_SECONDS = ", SOLVE_TIMEOUT_SECONDS)
println("KNOWN_BAD_PROBLEMS = ", join(sort(collect(keys(KNOWN_BAD_PROBLEMS))), ", "))

box_bounded_candidates = collect(
    CUTEst.select_sif_problems(
        max_con = 0,
        max_var = MAX_NVAR,
        custom_filter = p -> p["variables"]["free"] < p["variables"]["number"],
    ),
)
box_bounded_problems = select_safe_problems(
    box_bounded_candidates;
    max_var = MAX_NVAR,
    max_con = 0,
)

println("Selected box-bounded problems: ", length(box_bounded_problems))
println(join(box_bounded_problems, ", "))

_, box_size_buckets = classification_buckets(MAX_NVAR, 0, NVAR_BUCKET_EDGES)
selected_size_buckets = zeros(Int, length(NVAR_BUCKET_EDGES) + 1)
for name in box_bounded_problems
    bucket = get(box_size_buckets, uppercase(name), 0)
    @assert bucket > 0 "selected problem $name is absent from CUTEst variable-count filters"
    selected_size_buckets[bucket] += 1
end
@assert all(>(0), selected_size_buckets) "box-bounded selection must cover every variable-size bucket"
@assert select_safe_problems(reverse(box_bounded_candidates); max_var = MAX_NVAR, max_con = 0) ==
    box_bounded_problems "selection must not depend on CUTEst candidate order"


box_bounded_solvers = discover_solvers(
    WARMUP_BOX_BOUNDED_PROBLEM;
    coverage = :recommended,
    include_derivative_free = true,
)


# Worst case: 30 problems x ~13 solvers x 30 s = 11,700 s.
box_bounded_timeout_seconds = 30.0

box_results = run_benchmarks(
    "box bounded",
    box_bounded_problems,
    box_bounded_solvers;
    maxtime = box_bounded_timeout_seconds,
)

display(box_results)


box_summary = summarize_results(box_results)

plot_solve_times(box_results, "CUTEst box-bounded Optimization.jl solve time")
plot_success_rates(box_summary, "CUTEst box-bounded Optimization.jl success rate")
plot_compile_times(box_results, "CUTEst box-bounded Optimization.jl compile time")
plot_performance_profile(box_results,
    "CUTEst box-bounded Optimization.jl performance profile")
plot_work_precision(box_results, "CUTEst box-bounded Optimization.jl work-precision";
    metric = :grad_norm)


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])

