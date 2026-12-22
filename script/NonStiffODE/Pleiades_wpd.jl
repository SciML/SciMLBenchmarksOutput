using OrdinaryDiffEq, ODEInterfaceDiffEq, LSODA, Sundials, DiffEqDevTools, IRKGaussLegendre
using OrdinaryDiffEqAdamsBashforthMoulton, OrdinaryDiffEqExtrapolation, OrdinaryDiffEqHighOrderRK, OrdinaryDiffEqLowOrderRK, OrdinaryDiffEqSDC
using SciMLLogging

f = (du, u, p, t) -> begin
    @inbounds begin
        x = view(u, 1:7)   # x
        y = view(u, 8:14)  # y
        v = view(u, 15:21) # x′
        w = view(u, 22:28) # y′
        du[1:7] .= v
        du[8:14] .= w
        for i in 15:28
            du[i] = zero(u[1])
        end
        for i in 1:7, j in 1:7

            if i != j
                r = ((x[i] - x[j])^2 + (y[i] - y[j])^2)^(3 / 2)
                du[14 + i] += j * (x[j] - x[i]) / r
                du[21 + i] += j * (y[j] - y[i]) / r
            end
        end
    end
end

prob = ODEProblem{true, SciMLBase.FullSpecialize}(
    f,
    [
        3.0, 3.0, -1.0, -3.0, 2.0, -2.0, 2.0, 3.0, -3.0, 2.0, 0, 0,
        -4.0, 4.0, 0, 0, 0, 0, 0, 1.75, -1.5, 0, 0, 0, -1.25, 1, 0, 0,
    ],
    (0.0, 3.0)
)

abstols = 1.0 ./ 10.0 .^ (6:9)
reltols = 1.0 ./ 10.0 .^ (3:6);

using Plots;
gr()


sol = solve(prob, Vern8(), abstol = 1 / 10^12, reltol = 1 / 10^10, maxiters = 1000000)
test_sol = TestSolution(sol);
plot(sol)


profile = NonstiffODE(
    coverage = :comprehensive,
    outputs = (:endpoint, :dense),
    external = :available,
    include_sdc = true,
    include_simd = true,
    abstols = abstols,
    reltols = reltols,
    numruns = 100,
    maxiters = 10000,
)
report = autobenchmark(
    prob, profile;
    reference = test_sol,
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "Pleiades",
    verbose = SciMLLogging.None(),
)


for view in plot_views(report; lanes = (:endpoint,))
    display(plot(view))
end


for view in plot_views(report; lanes = (:dense_output,))
    display(plot(view))
end


Base.Text(report_summary_markdown(report; error_floor = 1.0e-9))


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])
