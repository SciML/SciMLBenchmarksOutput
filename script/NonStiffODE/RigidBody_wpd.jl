
using OrdinaryDiffEq, ParameterizedFunctions, ODEInterfaceDiffEq, LSODA,
      Sundials, DiffEqDevTools, StaticArrays, OrdinaryDiffEqSIMDRK, IRKGaussLegendre
using OrdinaryDiffEqAdamsBashforthMoulton, OrdinaryDiffEqExtrapolation,
      OrdinaryDiffEqHighOrderRK, OrdinaryDiffEqLowOrderRK
using SciMLLogging

k(t) = 0.25 * sin(t)^2

g = @ode_def RigidBody begin
    dy1 = I₁ * y2 * y3
    dy2 = I₂ * y1 * y3
    dy3 = I₃ * y1 * y2 + k(t)
end I₁ I₂ I₃

p = SA[-2.0, 1.25, -0.5]
prob = ODEProblem{true, SciMLBase.FullSpecialize}(g, [1.0; 0.0; 0.9], (0.0, 10.0), p)
probstatic = ODEProblem{false}(g, SA[1.0; 0.0; 0.9], (0.0, 10.0), p)

abstols = 1.0 ./ 10.0 .^ (6:13)
reltols = 1.0 ./ 10.0 .^ (3:10);
sol = solve(prob, Vern7(), abstol = 1 / 10^14, reltol = 1 / 10^14)
sol2 = solve(probstatic, Vern7(), abstol = 1 / 10^14, reltol = 1 / 10^14)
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
    exclude = [:mer5v2, :mer6v2, :rk6v4], # OrdinaryDiffEqSIMDRK hits VectorizationBase.Mask error on sin(t)^2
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
    best_ranking = :pareto,
    problem_name = "RigidBody",
    verbose = SciMLLogging.None(),
)


for view in plot_views(report; lanes = (:endpoint,))
    display(plot(view))
end


for view in plot_views(report; lanes = (:dense_output,))
    display(plot(view))
end


Base.Text(report_summary_markdown(report; error_floor = 1e-14))


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])

