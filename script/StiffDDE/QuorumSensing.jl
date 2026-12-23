
using DelayDiffEq, DiffEqDevTools, DDEProblemLibrary, Plots, SciMLLogging
using OrdinaryDiffEqHighOrderRK, OrdinaryDiffEqLowOrderRK, OrdinaryDiffEqRosenbrock, OrdinaryDiffEqSDIRK,
    OrdinaryDiffEqTsit5, OrdinaryDiffEqVerner
import DDEProblemLibrary: prob_dde_qs
gr()

sol = solve(prob_dde_qs, MethodOfSteps(Vern9()); reltol = 1e-14, abstol = 1e-14)
plot(sol)


ref_sol = solve(prob_dde_qs, MethodOfSteps(Vern9()); reltol = 1e-14, abstol = 1e-14,
    save_idxs = 3)
plot(ref_sol)


sol = solve(prob_dde_qs, MethodOfSteps(BS3()); reltol = 1e-3, abstol = 1e-6, save_idxs = 3)
p = plot(sol);
scatter!(p, sol.t, sol.u)
p


sol = solve(
    prob_dde_qs, MethodOfSteps(Tsit5()); reltol = 1e-3, abstol = 1e-6, save_idxs = 3)
p = plot(sol);
scatter!(p, sol.t, sol.u)
p


sol = solve(prob_dde_qs, MethodOfSteps(RK4()); reltol = 1e-3, abstol = 1e-6, save_idxs = 3)
p = plot(sol);
scatter!(p, sol.t, sol.u)
p


sol = solve(prob_dde_qs, MethodOfSteps(DP5()); reltol = 1e-3, abstol = 1e-6, save_idxs = 3)
p = plot(sol);
scatter!(p, sol.t, sol.u)
p


sol = solve(prob_dde_qs, MethodOfSteps(DP8()); reltol = 1e-3, abstol = 1e-6, save_idxs = 3)
p = plot(sol);
scatter!(p, sol.t, sol.u)
p


sol = solve(
    prob_dde_qs, MethodOfSteps(OwrenZen3()); reltol = 1e-3, abstol = 1e-6, save_idxs = 3)
p = plot(sol);
scatter!(p, sol.t, sol.u)
p


sol = solve(
    prob_dde_qs, MethodOfSteps(OwrenZen4()); reltol = 1e-3, abstol = 1e-6, save_idxs = 3)
p = plot(sol);
scatter!(p, sol.t, sol.u)
p


sol = solve(
    prob_dde_qs, MethodOfSteps(OwrenZen5()); reltol = 1e-3, abstol = 1e-6, save_idxs = 3)
p = plot(sol);
scatter!(p, sol.t, sol.u)
p


sol = solve(
    prob_dde_qs, MethodOfSteps(Rosenbrock23()); reltol = 1e-3, abstol = 1e-6, save_idxs = 3)
p = plot(sol);
scatter!(p, sol.t, sol.u)
p


sol = solve(
    prob_dde_qs, MethodOfSteps(Rosenbrock32()); reltol = 1e-3, abstol = 1e-6, save_idxs = 3)
p = plot(sol);
scatter!(p, sol.t, sol.u)
p


sol = solve(
    prob_dde_qs, MethodOfSteps(Rodas4()); reltol = 1e-3, abstol = 1e-6, save_idxs = 3)
p = plot(sol);
scatter!(p, sol.t, sol.u)
p


sol = solve(
    prob_dde_qs, MethodOfSteps(Rodas5()); reltol = 1e-4, abstol = 1e-6, save_idxs = 3)
p = plot(sol);
scatter!(p, sol.t, sol.u)
p


sol = solve(
    prob_dde_qs, MethodOfSteps(Vern7()); reltol = 1e-3, abstol = 1e-6, save_idxs = 3)
p = plot(sol);
scatter!(p, sol.t, sol.u)
p


sol = solve(
    prob_dde_qs, MethodOfSteps(Vern9()); reltol = 1e-3, abstol = 1e-6, save_idxs = 3)
p = plot(sol);
scatter!(p, sol.t, sol.u)
p


prob_u3 = remake(prob_dde_qs; save_idxs = 3)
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
    prob_u3, profile;
    reference = ref_sol,
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "QuorumSensing",
    verbose = SciMLLogging.None(),
)


for view in plot_views(report; lanes = (:endpoint,))
    display(plot(view))
end


for view in plot_views(report; lanes = (:dense_output,))
    display(plot(view))
end


println("Largest |u₃| in the reference solution: ", round(maximum(abs, ref_sol.u); sigdigits = 3))
for (label, alg) in (("Tsit5", MethodOfSteps(Tsit5())), ("Tsit5, constrained", MethodOfSteps(Tsit5(); constrained = true)))
    dsol = solve(prob_dde_qs, alg; abstol = abstols[1], reltol = reltols[1], maxiters = Int(1.0e5))
    u3 = dsol[3, :]
    k = argmin(u3)
    largest = maximum(abs, u3)
    println(
        "$label at abstol = $(abstols[1]), reltol = $(reltols[1]): retcode $(dsol.retcode), ",
        "smallest u₃ = $(round(u3[k]; sigdigits = 3)) at t = $(round(dsol.t[k]; sigdigits = 4)), ",
        "largest |u₃| = $(round(largest; sigdigits = 3))"
    )
end


Base.Text(report_summary_markdown(report))


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])

