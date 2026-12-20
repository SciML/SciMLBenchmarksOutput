
using OrdinaryDiffEq, ParameterizedFunctions, ODEInterfaceDiffEq, LSODA,
      Sundials, DiffEqDevTools, StaticArrays, OrdinaryDiffEqSIMDRK, IRKGaussLegendre
using OrdinaryDiffEqAdamsBashforthMoulton, OrdinaryDiffEqExtrapolation, OrdinaryDiffEqHighOrderRK, OrdinaryDiffEqLowOrderRK
using SciMLLogging

f = @ode_def LotkaVolterra begin
    dx = a*x - b*x*y
    dy = -c*y + d*x*y
end a b c d

p = SA[1.5, 1.0, 3.0, 1.0]
prob = ODEProblem{true, SciMLBase.FullSpecialize}(f, [1.0; 1.0], (0.0, 10.0), p)
probstatic = ODEProblem{false}(f, SA[1.0; 1.0], (0.0, 10.0), p)

abstols = 1.0 ./ 10.0 .^ (6:13)
reltols = 1.0 ./ 10.0 .^ (3:10);
sol = solve(prob, Vern7(), abstol = 1/10^14, reltol = 1/10^14)
sol2 = solve(probstatic, Vern7(), abstol = 1/10^14, reltol = 1/10^14)
test_sol = [sol, sol2];
using Plots;
gr()


plot(sol)


profile = NonstiffODE(
    coverage = :comprehensive,
    outputs = (:endpoint, :dense),
    external = :available,
    include_static = true,
    include_simd = true,
    abstols = abstols,
    reltols = reltols,
    maxiters = 10000,
    numruns = 100,
)
report = autobenchmark(
    prob, profile;
    static_prob = probstatic,
    reference = test_sol,
    env = @__MODULE__,
    problem_name = "LotkaVolterra",
    verbose = SciMLLogging.None(),
)


for (spec, subset) in plot_views(report; lanes = (:endpoint,))
    display(plot(subset; title = spec.title))
end


for (spec, subset) in plot_views(report; lanes = (:dense_output,))
    display(plot(subset; title = spec.title))
end


Base.Text(report_summary_markdown(report; error_floor = 1e-14))


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])

