
using DelayDiffEq, DiffEqDevTools, Plots, SciMLLogging
using OrdinaryDiffEqHighOrderRK, OrdinaryDiffEqLowOrderRK, OrdinaryDiffEqRosenbrock,
    OrdinaryDiffEqSDIRK, OrdinaryDiffEqTsit5, OrdinaryDiffEqVerner
gr()


function f_enzyme!(du, u, h, p, t)
    τ, K1 = p
    y4_delayed = h(p, t - τ; idxs = 4)
    U = 1.0 / (1.0 + K1 * y4_delayed^3)
    du[1] = 10.5 - u[1] * U
    du[2] = u[1] * U - u[2]
    du[3] = u[2] - u[3]
    du[4] = u[3] - 0.5 * u[4]
    nothing
end

function h_enzyme(p, t; idxs::Union{Nothing, Int} = nothing)
    if idxs === nothing
        [60.0, 10.0, 10.0, 20.0]
    elseif idxs == 1
        60.0
    elseif idxs == 2
        10.0
    elseif idxs == 3
        10.0
    elseif idxs == 4
        20.0
    else
        error("index must be between 1 and 4")
    end
end

τ = 4.0
K1 = 0.0005
prob = DDEProblem(f_enzyme!, h_enzyme, (0.0, 160.0), (τ, K1); constant_lags = [τ])


sol = solve(prob, MethodOfSteps(Rodas5P()); reltol = 1e-14, abstol = 1e-14)
plot(sol; title = "Enzyme Kinetics Solution")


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
    problem_name = "Enzyme",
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

