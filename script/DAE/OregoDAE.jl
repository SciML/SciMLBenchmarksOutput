
using OrdinaryDiffEq, DiffEqDevTools, Sundials, ModelingToolkit, ODEInterfaceDiffEq,
      Plots, DASSL, DASKR, SciMLLogging
using OrdinaryDiffEqBDF, OrdinaryDiffEqFIRK, OrdinaryDiffEqRosenbrock, OrdinaryDiffEqSDIRK
using LinearAlgebra
using ModelingToolkit: t_nounits as t, D_nounits as D

@variables y1(t)=1.0 y2(t)=2.0 y3(t)=3.0
@parameters p1=77.27 p2=8.375e-6 p3=0.161

eqs = [D(y1) ~ p1*(y2+y1*(1-p2*y1-y2))
       D(y2) ~ (y3-(1+y1)*y2)/p1
       D(y3) ~ p3*(y1-y3)]
@mtkcompile sys = System(eqs, t)
mtkprob = ODEProblem(sys, [], (0.0, 30.0); warn_initialize_determined = false)
daeprob = DAEProblem(
    sys, [D(y1)=>77.26935286375,
        D(y2)=>-0.012941633234114146,
        D(y3)=>-0.322], (0.0, 30.0); warn_initialize_determined = false)
odaeprob = ODEProblem(sys, [], (0.0, 30.0); warn_initialize_determined = false)

ode_ref_sol = solve(odaeprob, CVODE_BDF(), abstol = 1/10^14, reltol = 1/10^14)


try
    ida_sol = solve(daeprob, IDA(), abstol = 1/10^14, reltol = 1/10^14)
    println("IDA retcode: ", ida_sol.retcode,
            ", t_final: ", ida_sol.t[end], " (tspan ends at 30.0)")
catch e
    println("IDA solve failed: ", e)
end


plot(ode_ref_sol)


abstols = 1.0 ./ 10.0 .^ (6:12)
reltols = 1.0 ./ 10.0 .^ (2:8)

profile = DAE(
    coverage = :comprehensive,
    outputs = (:endpoint, :dense),
    external = :available,
    reference_ids = (:rodas5p, :fbdf, :nordsieckbdf, :dfbdf, :dnordsieckbdf, :ida),
    abstols = abstols,
    reltols = reltols,
    numruns = 10,
    maxiters = Int(1e5),
    timeout = 60.0,
)
report = autobenchmark(
    mtkprob, profile;
    dae_prob = daeprob,
    reference = [ode_ref_sol, ode_ref_sol],
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "OregoDAE",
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

