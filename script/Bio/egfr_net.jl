using DiffEqBase, OrdinaryDiffEq, Catalyst, ReactionNetworkImporters,
    Sundials, Plots, DiffEqDevTools, ODEInterface, ODEInterfaceDiffEq,
    LSODA, TimerOutputs, LinearAlgebra, ModelingToolkit, BenchmarkTools,
    LinearSolve, RecursiveFactorization
using OrdinaryDiffEqAdamsBashforthMoulton, OrdinaryDiffEqBDF, OrdinaryDiffEqRosenbrock, OrdinaryDiffEqSDIRK, OrdinaryDiffEqStabilizedRK, OrdinaryDiffEqVerner, OrdinaryDiffEqLowOrderRK

gr()
const to = TimerOutput()
tf = 10.0

# generate ModelingToolkit ODEs
@timeit to "Parse Network" prnbng = loadrxnetwork(BNGNetwork(), joinpath(@__DIR__, "Models/egfr_net.net"))
show(to)
rn = complete(prnbng)
obs = [eq.lhs for eq in observed(rn)]

@timeit to "Create ODESys" osys = complete(Catalyst.ode_model(rn))
show(to)

tspan = (0.0, tf)
@timeit to "ODEProb No Jac" oprob = ODEProblem{true, SciMLBase.FullSpecialize}(
    osys, Float64[], tspan, Float64[]
)
show(to);


function wp_verdict(wp; estimate = wp.error_estimate, margin = 1.2)
    fmt(x) = string(round(x; sigdigits = 3))
    println("Summary computed from the $estimate errors and times above:")
    if !all(w -> hasproperty(w.errors, estimate), wp.wps)
        println("  No $estimate errors were recorded, so nothing is compared.")
        return nothing
    end
    runs = map(wp.wps) do w
        errors = getproperty(w.errors, estimate)
        bad = [i for i in eachindex(w.times) if !(isfinite(errors[i]) && isfinite(w.times[i]))]
        good = setdiff(eachindex(w.times), bad)
        steps = w.dts === nothing ? ("abstol", w.abstols) : ("dt", w.dts)
        (; name = w.name, errors = errors[good], times = w.times[good], bad = steps[2][bad], label = steps[1])
    end
    allunique(r.name for r in runs) ||
        println("  Note: several setups share a legend name, so their lines below cannot be told apart.")
    failed = [r for r in runs if !isempty(r.bad)]
    println(
        "  Runs without a finite error and time (failed, timed out or diverged): ",
        isempty(failed) ? "none" :
            join(("$(r.name) at $(r.label) $(join(fmt.(r.bad), ", "))" for r in failed), "; ")
    )
    ok = [r for r in runs if !isempty(r.errors)]
    if length(ok) < 2
        who = isempty(ok) ? "No method" : "Only $(only(ok).name)"
        println("  $who produced a usable run, so nothing is compared.")
        return nothing
    end
    best = sort!([(r.name, minimum(r.errors)) for r in ok]; by = last)
    parts = String[]
    for (i, (name, e)) in enumerate(best)
        i > 1 && push!(parts, e <= margin * best[i - 1][2] ? "≈" : "<")
        push!(parts, "$name ($(fmt(e)))")
    end
    println("  Smallest error reached, most accurate first: ", join(parts, " "))
    points = [(e, t) for r in ok for (e, t) in zip(r.errors, r.times)]
    shown(x) = round(x; sigdigits = 3)
    beaten(e, t) = any(p -> shown(p[1]) <= shown(e) && margin * p[2] < t, points)
    front = map(ok) do r
        kept = sort!([(e, t) for (e, t) in zip(r.errors, r.times) if !beaten(e, t)]; by = first)
        (; r.name, kept, n = length(r.errors))
    end
    sort!(front; by = f -> isempty(f.kept) ? Inf : first(f.kept[1]))
    println(
        "  Unbeaten runs by method, as error (time); a run is beaten when another run",
        " is at least as accurate (as printed) and more than $(margin)x faster:"
    )
    for f in front
        runs_of = "of $(f.n) usable $(f.n == 1 ? "run" : "runs")"
        println(
            "    $(f.name): ",
            isempty(f.kept) ? "none $runs_of (every run is beaten)" :
                "$(length(f.kept)) $runs_of: " * join(("$(fmt(e)) ($(fmt(t)) s)" for (e, t) in f.kept), ", ")
        )
    end
    return nothing
end


@timeit to "ODEProb SparseJac" sparsejacprob = ODEProblem{true, SciMLBase.FullSpecialize}(
    osys, Float64[], tspan, Float64[], jac = true, sparse = true
)
show(to)


@show numspecies(rn) # Number of ODEs
@show numreactions(rn) # Approx. number of terms in the ODE
@show length(parameters(rn)); # Number of Parameters


u = oprob.u0
du = copy(u)
p = oprob.p
@timeit to "ODE rhs Eval1" oprob.f(du, u, p, 0.0)
@timeit to "ODE rhs Eval2" oprob.f(du, u, p, 0.0)
sparsejacprob.f(du, u, p, 0.0)


@btime oprob.f($du, $u, $p, 0.0)


sol = solve(oprob, CVODE_BDF(), saveat = tf / 1000.0, reltol = 1.0e-5, abstol = 1.0e-5)
plot(sol; idxs = obs, legend = false, fmt = :png)


@time sol = solve(oprob, CVODE_BDF(), abstol = 1 / 10^14, reltol = 1 / 10^14)
test_sol = TestSolution(sol);


default(legendfontsize = 7, framestyle = :box, gridalpha = 0.3, gridlinewidth = 2.5)


abstols = 1.0 ./ 10.0 .^ (6:10)
reltols = 1.0 ./ 10.0 .^ (6:10);


setups = [
    Dict(:alg => lsoda()),
    Dict(:alg => CVODE_BDF()),
    Dict(:alg => CVODE_BDF(linear_solver = :LapackDense)),
    Dict(:alg => CVODE_Adams()),
    Dict(:alg => TRBDF2()),
    Dict(:alg => QNDF()),
    Dict(:alg => FBDF()),
    Dict(:alg => NordsieckBDF()),
    Dict(:alg => KenCarp4()),
    Dict(:alg => Rosenbrock23()),
    Dict(:alg => Rodas4()),
    Dict(:alg => Rodas5P()),
];


wp = WorkPrecisionSet(
    oprob, abstols, reltols, setups; error_estimate = :l2,
    saveat = tf / 10000.0, appxsol = test_sol, maxiters = Int(1.0e9), numruns = 100
)

names = ["lsoda" "CVODE_BDF" "CVODE_BDF (Lapack Dense)" "CVODE_Adams" "TRBDF2" "QNDF" "FBDF" "NordsieckBDF" "KenCarp4" "Rosenbrock23" "Rodas4" "Rodas5P"]
plot(wp; label = names)


foreach((w, n) -> w.name = n, wp.wps, names)
wp_verdict(wp)


setups = [
    Dict(:alg => lsoda()),
    Dict(:alg => CVODE_BDF(linear_solver = :GMRES)),
    Dict(:alg => TRBDF2(linsolve = KrylovJL_GMRES())),
    Dict(:alg => QNDF(linsolve = KrylovJL_GMRES())),
    Dict(:alg => FBDF(linsolve = KrylovJL_GMRES())),
    Dict(:alg => NordsieckBDF(linsolve = KrylovJL_GMRES())),
    Dict(:alg => KenCarp4(linsolve = KrylovJL_GMRES())),
    Dict(:alg => Rosenbrock23(linsolve = KrylovJL_GMRES())),
    Dict(:alg => Rodas4(linsolve = KrylovJL_GMRES())),
    Dict(:alg => Rodas5P(linsolve = KrylovJL_GMRES())),
];


wp = WorkPrecisionSet(
    oprob, abstols, reltols, setups; error_estimate = :l2,
    saveat = tf / 10000.0, appxsol = test_sol, maxiters = Int(1.0e9), numruns = 100
)

names = ["lsoda" "CVODE_BDF (GMRES)" "TRBDF2 (GMRES)" "QNDF (GMRES)" "FBDF (GMRES)" "NordsieckBDF (GMRES)" "KenCarp4 (GMRES)" "Rosenbrock23 (GMRES)" "Rodas4 (GMRES)" "Rodas5P (GMRES)"]
plot(wp; label = names)


foreach((w, n) -> w.name = n, wp.wps, names)
wp_verdict(wp)


setups = [
    Dict(:alg => CVODE_BDF(linear_solver = :KLU)),
    Dict(:alg => TRBDF2(linsolve = KLUFactorization())),
    Dict(:alg => QNDF(linsolve = KLUFactorization())),
    Dict(:alg => FBDF(linsolve = KLUFactorization())),
    Dict(:alg => NordsieckBDF(linsolve = KLUFactorization())),
    Dict(:alg => KenCarp4(linsolve = KLUFactorization())),
    Dict(:alg => Rosenbrock23(linsolve = KLUFactorization())),
    Dict(:alg => Rodas4(linsolve = KLUFactorization())),
    Dict(:alg => Rodas5P(linsolve = KLUFactorization())),
];


wp = WorkPrecisionSet(
    sparsejacprob, abstols, reltols, setups; error_estimate = :l2,
    saveat = tf / 10000.0, appxsol = test_sol, maxiters = Int(1.0e9), numruns = 100
)

names = ["CVODE_BDF (KLU, sparse jac)" "TRBDF2 (KLU, sparse jac)" "QNDF (KLU, sparse jac)" "FBDF (KLU, sparse jac)" "NordsieckBDF (KLU, sparse jac)" "KenCarp4 (KLU, sparse jac)" "Rosenbrock23 (KLU, sparse jac)" "Rodas4 (KLU, sparse jac)" "Rodas5P (KLU, sparse jac)"]
plot(wp; label = names)


foreach((w, n) -> w.name = n, wp.wps, names)
wp_verdict(wp)


setups = [
    Dict(:alg => lsoda()),
    Dict(:alg => CVODE_Adams()),
    Dict(:alg => Tsit5()),
    Dict(:alg => BS5()),
    Dict(:alg => VCABM()),
    Dict(:alg => Vern6()),
    Dict(:alg => Vern7()),
    Dict(:alg => Vern8()),
    Dict(:alg => Vern9()),
    Dict(:alg => ROCK4()),
];


wp = WorkPrecisionSet(
    oprob, abstols, reltols, setups; error_estimate = :l2,
    saveat = tf / 10000.0, appxsol = test_sol, maxiters = Int(1.0e9), numruns = 200
)

names = ["lsoda" "CVODE_Adams" "Tsit5" "BS5" "VCABM" "Vern6" "Vern7" "Vern8" "Vern9" "ROCK4"]
plot(wp; label = names)


foreach((w, n) -> w.name = n, wp.wps, names)
wp_verdict(wp)


const _loser_tol = 1.0e-6
const _loser_maxiters = Int(1.0e7)
_solve_kwargs = (;
    abstol = _loser_tol, reltol = _loser_tol, maxiters = _loser_maxiters,
    save_everystep = false,
)
const _loser_runs = 5

loser_labels = String[]
loser_elapsed = Float64[]
loser_retcodes = Any[]

function _time_loser!(label, alg)
    println("--- $label ---")
    sol = solve(oprob, alg; _solve_kwargs...)
    t = minimum(@elapsed(solve(oprob, alg; _solve_kwargs...)) for _ in 1:_loser_runs)
    @show sol.retcode
    println("elapsed = ", t, " s")
    push!(loser_labels, label)
    push!(loser_elapsed, t)
    push!(loser_retcodes, sol.retcode)
    return sol
end

_time_loser!("Vern6 (reference)", Vern6())
_time_loser!("ROCK2", ROCK2())


ref_t = loser_elapsed[1]
bar(
    loser_labels, loser_elapsed ./ ref_t; legend = false,
    ylabel = "wall time / Vern6 reference",
    title = "egfr_net ROCK2 isolation (tol=$_loser_tol, best of $_loser_runs after warm-up)",
    size = (600, 400)
)


ref = loser_elapsed[1]
println("Summary computed from the timings above (tolerance $_loser_tol, best of $_loser_runs solves after an untimed one):")
for (label, t, rc) in zip(loser_labels, loser_elapsed, loser_retcodes)
    println("  $label: $(round(t; sigdigits = 3)) s, $(round(t / ref; sigdigits = 3))x the reference, retcode $rc")
end


setups = [
    Dict(:alg => lsoda(), :prob_choice => 1),
    Dict(:alg => CVODE_BDF(linear_solver = :GMRES), :prob_choice => 1),
    Dict(:alg => QNDF(linsolve = KrylovJL_GMRES()), :prob_choice => 2),
    Dict(:alg => NordsieckBDF(linsolve = KrylovJL_GMRES()), :prob_choice => 2),
    Dict(:alg => QNDF(linsolve = KLUFactorization()), :prob_choice => 2),
    Dict(:alg => NordsieckBDF(linsolve = KLUFactorization()), :prob_choice => 2),
    Dict(:alg => BS5(), :prob_choice => 1),
    Dict(:alg => Vern6(), :prob_choice => 1),
    Dict(:alg => ROCK4(), :prob_choice => 1),
];


wp = WorkPrecisionSet(
    [oprob, sparsejacprob], abstols, reltols, setups; error_estimate = :l2,
    saveat = tf / 10000.0, appxsol = [test_sol, test_sol], maxiters = Int(1.0e9), numruns = 200
)

names = ["lsoda" "CVODE_BDF (GMRES)" "QNDF (GMRES)" "NordsieckBDF (GMRES)" "QNDF (KLU)" "NordsieckBDF (KLU)" "BS5" "Vern6" "ROCK4"]
colors = [:seagreen1 :darkgreen :deepskyblue1 :mediumorchid :deepskyblue4 :orchid :thistle2 :lightslateblue :purple4]
markershapes = [:star4 :rect :hexagon :diamond :octagon :dtriangle :star8 :rtriangle :square]
plot(
    wp; label = names, left_margin = 10Plots.mm, right_margin = 10Plots.mm,
    xticks = [1.0e-9, 1.0e-8, 1.0e-7, 1.0e-6, 1.0e-5, 1.0e-4, 1.0e-3, 1.0e-2], yticks = [1.0e-2, 1.0e-1],
    color = colors, markershape = markershapes, legendfontsize = 15,
    tickfontsize = 15, guidefontsize = 15, legend = :topright, lw = 20,
    la = 0.8, markersize = 20, markerstrokealpha = 1.0, markerstrokewidth = 1.5,
    gridalpha = 0.3, gridlinewidth = 7.5, size = (1100, 1000)
)


foreach((w, n) -> w.name = n, wp.wps, names)
wp_verdict(wp)


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])
