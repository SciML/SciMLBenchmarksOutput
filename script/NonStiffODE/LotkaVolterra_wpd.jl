
using OrdinaryDiffEq, ParameterizedFunctions, ODEInterfaceDiffEq, LSODA,
      Sundials, DiffEqDevTools, StaticArrays, OrdinaryDiffEqSIMDRK, IRKGaussLegendre
using OrdinaryDiffEqAdamsBashforthMoulton, OrdinaryDiffEqExtrapolation, OrdinaryDiffEqHighOrderRK, OrdinaryDiffEqLowOrderRK
using PETScDiffEq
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
test_sol = [sol, sol2]
probs = [prob, probstatic];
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
    best_ranking = :pareto,
    problem_name = "LotkaVolterra",
    verbose = SciMLLogging.None(),
)


for view in plot_views(report; lanes = (:endpoint,))
    display(plot(view))
end


for view in plot_views(report; lanes = (:dense_output,))
    display(plot(view))
end


Base.Text(report_summary_markdown(report; error_floor = 1e-14))


setups = [Dict(:alg=>TSRK("3bs"))
          Dict(:alg=>BS3())
          Dict(:alg=>TSRK("5dp"))
          Dict(:alg=>DP5())
          Dict(:alg=>TSRK("7vr"))
          Dict(:alg=>Vern7())
          Dict(:alg=>TSRK("8vr"))
          Dict(:alg=>Vern8())
          Dict(:alg=>Tsit5())]
solnames = ["TSRK 3bs", "BS3", "TSRK 5dp", "DP5", "TSRK 7vr", "Vern7", "TSRK 8vr", "Vern8", "Tsit5"]
wp = WorkPrecisionSet(probs, abstols, reltols, setups; appxsol = test_sol, names = solnames,
    save_everystep = false, verbose = SciMLLogging.None(), maxiters = 100000, numruns = 100)
plot(wp)


short = remake(prob, tspan = (0.0, 1e-6))
for (name, alg) in [("TSRK 5dp", TSRK("5dp")), ("DP5", DP5())]
    local sol = solve(short, alg, save_everystep = false)
    tmin = minimum(@elapsed(solve(short, alg, save_everystep = false)) for _ in 1:100)
    println(rpad(name, 10), round(1e6 * tmin, sigdigits = 3), " µs, ", sol.stats.naccept, " steps")
end


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])

