
using OrdinaryDiffEq, DiffEqDevTools, Sundials, ModelingToolkit, ODEInterfaceDiffEq,
      Plots, DASSL, DASKR, SciMLLogging
using OrdinaryDiffEqBDF, OrdinaryDiffEqFIRK, OrdinaryDiffEqRosenbrock, OrdinaryDiffEqSDIRK
using LinearAlgebra
using ModelingToolkit: t_nounits as t, D_nounits as D

@variables y₁(t)=1.0 y₂(t)=0.0 y₃(t)=0.0
@parameters k₁=0.04 k₂=3e7 k₃=1e4

eqs = [D(y₁) ~ -k₁*y₁ + k₃*y₂*y₃
       D(y₂) ~ k₁*y₁ - k₃*y₂*y₃ - k₂*y₂^2
       0 ~ y₁ + y₂ + y₃ - 1]
@mtkcompile sys = System(eqs, t)
mtkprob = ODEProblem(sys, [], (0.0, 1e5))
daeprob = DAEProblem(sys, [D(y₁)=>-0.04,
        D(y₂)=>0.04], (0.0, 1e5))
odaeprob = ODEProblem(sys, [], (0.0, 1e5))

ref_sol = solve(daeprob, IDA(), abstol = 1/10^14, reltol = 1/10^14);
ode_ref_sol = solve(odaeprob, CVODE_BDF(), abstol = 1/10^14, reltol = 1/10^14);

function rober(du, u, p, t)
    y₁, y₂, y₃ = u
    k₁, k₂, k₃ = p
    du[1] = -k₁ * y₁ + k₃ * y₂ * y₃
    du[2] = k₁ * y₁ - k₃ * y₂ * y₃ - k₂ * y₂^2
    du[3] = y₁ + y₂ + y₃ - 1
    nothing
end
M = [1.0 0 0
     0 1.0 0
     0 0 0]
mmf = ODEFunction(rober, mass_matrix = M)
mmprob = ODEProblem(mmf, [1.0, 0.0, 0.0], (0.0, 1e5), (0.04, 3e7, 1e4))
mm_refsol = solve(mmprob, Rodas5(), reltol = 1e-12, abstol = 1e-12)


plot(ode_ref_sol, idxs = [y₁, y₂, y₃])


abstols = 1.0 ./ 10.0 .^ (5:12)
reltols = 1.0 ./ 10.0 .^ (1:8)

profile = DAE(
    coverage = :comprehensive,
    outputs = (:endpoint, :dense),
    external = :available,
    abstols = abstols,
    reltols = reltols,
    numruns = 10,
    maxiters = Int(1e5),
    timeout = 60.0,
)
report = autobenchmark(
    mmprob, profile;
    dae_prob = daeprob,
    reference = [mm_refsol, ref_sol],
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "ROBERDAE",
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

