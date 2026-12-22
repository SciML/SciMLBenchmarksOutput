using OrdinaryDiffEq, ODEInterfaceDiffEq, LSODA, Sundials, DiffEqDevTools, StaticArrays,
    OrdinaryDiffEqSIMDRK, IRKGaussLegendre
using OrdinaryDiffEqAdamsBashforthMoulton, OrdinaryDiffEqExtrapolation,
    OrdinaryDiffEqFIRK, OrdinaryDiffEqHighOrderRK, OrdinaryDiffEqLowOrderRK,
    OrdinaryDiffEqVerner
using SciMLLogging
using Plots;
gr()

## Define the ThreeBody Problem
const threebody_μ = parse(Float64, "0.012277471")
const threebody_μ′ = 1 - threebody_μ

function f(du, u, p, t)
    return @inbounds begin
        # 1 = y₁
        # 2 = y₂
        # 3 = y₁'
        # 4 = y₂'
        D₁ = ((u[1] + threebody_μ)^2 + u[2]^2)^(3 / 2)
        D₂ = ((u[1] - threebody_μ′)^2 + u[2]^2)^(3 / 2)
        du[1] = u[3]
        du[2] = u[4]
        du[3] = u[1] + 2u[4] - threebody_μ′ * (u[1] + threebody_μ) / D₁ -
            threebody_μ * (u[1] - threebody_μ′) / D₂
        du[4] = u[2] - 2u[3] - threebody_μ′ * u[2] / D₁ - threebody_μ * u[2] / D₂
    end
end

function f(u, p, t)
    @inbounds begin
        # 1 = y₁
        # 2 = y₂
        # 3 = y₁'
        # 4 = y₂'
        D₁ = ((u[1] + threebody_μ)^2 + u[2]^2)^(3 / 2)
        D₂ = ((u[1] - threebody_μ′)^2 + u[2]^2)^(3 / 2)
        du1 = u[3]
        du2 = u[4]
        du3 = u[1] + 2u[4] - threebody_μ′ * (u[1] + threebody_μ) / D₁ -
            threebody_μ * (u[1] - threebody_μ′) / D₂
        du4 = u[2] - 2u[3] - threebody_μ′ * u[2] / D₁ - threebody_μ * u[2] / D₂
    end
    return SA[du1, du2, du3, du4]
end

t₀ = 0.0;
T = parse(Float64, "17.0652165601579625588917206249")
tspan = (t₀, 2T)

prob = ODEProblem{true, SciMLBase.FullSpecialize}(
    f, [0.994, 0.0, 0.0, parse(Float64, "-2.00158510637908252240537862224")], tspan
)
probstatic = ODEProblem{false}(
    f, SA[0.994, 0.0, 0.0, parse(Float64, "-2.00158510637908252240537862224")], tspan
)

sol = solve(prob, Vern7(), abstol = 1 / 10^14, reltol = 1 / 10^14)
sol2 = solve(probstatic, Vern7(), abstol = 1 / 10^14, reltol = 1 / 10^14)
test_sol = [sol, sol2];

abstols = 1.0 ./ 10.0 .^ (3:13);
reltols = 1.0 ./ 10.0 .^ (0:10);


sol = solve(prob, Vern9(), abstol = 1.0e-14, reltol = 1.0e-14)
@show sol.u[1] - sol.u[end]
@show sol.u[end] - prob.u0;


profile = NonstiffODE(
    coverage = :comprehensive,
    outputs = (:endpoint, :dense),
    external = :available,
    include_static = true,
    include_simd = true,
    abstols = abstols,
    reltols = reltols,
    maxiters = 100000,
    numruns = 100,
)
report = autobenchmark(
    prob, profile;
    static_prob = probstatic,
    reference = test_sol,
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "ThreeBody",
    verbose = SciMLLogging.None(),
)


for view in plot_views(report; lanes = (:endpoint,))
    display(plot(view))
end


for view in plot_views(report; lanes = (:dense_output,))
    display(plot(view))
end


Base.Text(report_summary_markdown(report; error_floor = 1.0e-14))


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])
