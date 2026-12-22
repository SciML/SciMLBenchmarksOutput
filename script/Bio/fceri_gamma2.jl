using DiffEqBase, OrdinaryDiffEq, Catalyst, ReactionNetworkImporters,
    Sundials, Plots, DiffEqDevTools, ODEInterface, ODEInterfaceDiffEq,
    LSODA, TimerOutputs, LinearAlgebra, ModelingToolkit, BenchmarkTools,
    LinearSolve, RecursiveFactorization
using OrdinaryDiffEqAdamsBashforthMoulton, OrdinaryDiffEqBDF, OrdinaryDiffEqSDIRK, OrdinaryDiffEqVerner, OrdinaryDiffEqLowOrderRK

gr()
const to = TimerOutput()
tf = 150.0

# generate ModelingToolkit ODEs
@timeit to "Parse Network" prnbng = loadrxnetwork(BNGNetwork(), joinpath(@__DIR__, "Models/fceri_gamma2.net"))
show(to)
rn = complete(prnbng)
obs = [eq.lhs for eq in observed(rn)]

@timeit to "Create ODESys" osys = complete(Catalyst.ode_model(rn))
show(to)

tspan = (0.0, tf)
@timeit to "ODEProb SparseJac" sparsejacprob = ODEProblem{true, SciMLBase.FullSpecialize}(
    osys, Float64[], tspan, Float64[], jac = true, sparse = true
)
show(to)
@timeit to "ODEProb No Jac" oprob = ODEProblem{true, SciMLBase.FullSpecialize}(
    osys, Float64[], tspan, Float64[]
)
show(to)
oprob_sparse = ODEProblem{true, SciMLBase.FullSpecialize}(
    osys, Float64[], tspan, Float64[]; sparse = true
);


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


@show numspecies(rn) # Number of ODEs
@show numreactions(rn) # Approx. number of terms in the ODE
@show length(parameters(rn)); # Number of Parameters


u = oprob.u0
du = copy(u)
p = oprob.p
@timeit to "ODE rhs Eval1" sparsejacprob.f(du, u, p, 0.0)
sparsejacprob.f(du, u, p, 0.0)


@btime sparsejacprob.f($du, $u, $p, 0.0)


sol = solve(oprob, CVODE_BDF(), saveat = tf / 1000.0, reltol = 1.0e-5, abstol = 1.0e-5)
plot(sol; idxs = obs, legend = false, fmt = :png)


@time sol = solve(sparsejacprob, CVODE_BDF(linear_solver = :GMRES), reltol = 1.0e-15, abstol = 1.0e-15)
test_sol = TestSolution(sol);


default(legendfontsize = 7, framestyle = :box, gridalpha = 0.3, gridlinewidth = 2.5)


using IncompleteLU, LinearAlgebra

# Reuse the in-place Jacobian for setup and preconditioner updates.
jaccache = similar(sparsejacprob.f.jac_prototype)
sparsejacprob.f.jac(jaccache, oprob.u0, oprob.p, 0.0)
W = I - 1.0 * jaccache
prectmp = ilu(W, τ = 50.0)
preccache = Ref(prectmp)

const τ1 = 5
function psetupilu(p, t, u, du, jok, jcurPtr, gamma)
    return if !jok
        sparsejacprob.f.jac(jaccache, u, p, t)
        jcurPtr[] = true

        # W = I - gamma*J
        @. W = -gamma * jaccache
        idxs = diagind(W)
        @. @view(W[idxs]) = @view(W[idxs]) + 1

        # Build preconditioner on W
        preccache[] = ilu(W, τ = τ1)
    end
end
function precilu(z, r, p, t, y, fy, gamma, delta, lr)
    return ldiv!(z, preccache[], r)
end

const τ2 = 5
function incompletelu(A, p)
    Pl = ilu(convert(AbstractMatrix, A); τ = τ2)
    return Pl, I
end;


abstols = 1.0 ./ 10.0 .^ (5:7)
reltols = 1.0 ./ 10.0 .^ (5:7);


setups = [
    Dict(:alg => CVODE_BDF(linear_solver = :LapackDense), :prob_choice => 1),
    Dict(:alg => CVODE_BDF(linear_solver = :GMRES), :prob_choice => 1),
    Dict(
        :alg => CVODE_BDF(linear_solver = :GMRES, prec = precilu, psetup = psetupilu, prec_side = 1),
        :prob_choice => 2
    ),
    Dict(:alg => CVODE_BDF(linear_solver = :KLU), :prob_choice => 3),
];


wp = WorkPrecisionSet(
    [oprob, oprob_sparse, sparsejacprob], abstols, reltols, setups; error_estimate = :l2,
    saveat = tf / 1000.0, appxsol = [test_sol, test_sol, test_sol], maxiters = Int(1.0e6), numruns = 10
)

names = ["CVODE_BDF (LapackDense)" "CVODE_BDF (GMRES)" "CVODE_BDF (GMRES, iLU)" "CVODE_BDF (KLU, sparse jac)"]
plot(wp; label = names)


foreach((w, n) -> w.name = n, wp.wps, names)
wp_verdict(wp)


setups = [
    Dict(:alg => QNDF(autodiff = AutoFiniteDiff())),
    Dict(:alg => FBDF(autodiff = AutoFiniteDiff())),
    Dict(:alg => NordsieckBDF(autodiff = AutoFiniteDiff())),
    Dict(:alg => KenCarp4(autodiff = AutoFiniteDiff())),
];


wp = WorkPrecisionSet(
    oprob, abstols, reltols, setups; error_estimate = :l2,
    saveat = tf / 1000.0, appxsol = test_sol, maxiters = Int(1.0e6), numruns = 10
)

names = ["QNDF" "FBDF" "NordsieckBDF" "KenCarp4"]
plot(wp; label = names)


foreach((w, n) -> w.name = n, wp.wps, names)
wp_verdict(wp)


setups = [
    Dict(:alg => QNDF(linsolve = KrylovJL_GMRES(), autodiff = AutoFiniteDiff())),
    Dict(:alg => FBDF(linsolve = KrylovJL_GMRES(), autodiff = AutoFiniteDiff())),
    Dict(:alg => NordsieckBDF(linsolve = KrylovJL_GMRES(), autodiff = AutoFiniteDiff())),
    Dict(:alg => KenCarp4(linsolve = KrylovJL_GMRES(), autodiff = AutoFiniteDiff())),
];


wp = WorkPrecisionSet(
    oprob, abstols, reltols, setups; error_estimate = :l2,
    saveat = tf / 1000.0, appxsol = test_sol, maxiters = Int(1.0e6), numruns = 10
)

names = ["QNDF (GMRES)" "FBDF (GMRES)" "NordsieckBDF (GMRES)" "KenCarp4 (GMRES)"]
plot(wp; label = names)


foreach((w, n) -> w.name = n, wp.wps, names)
wp_verdict(wp)


setups = [
    Dict(:alg => QNDF(linsolve = KrylovJL_GMRES(; precs = incompletelu), autodiff = AutoFiniteDiff(), concrete_jac = true)),
    Dict(:alg => FBDF(linsolve = KrylovJL_GMRES(; precs = incompletelu), autodiff = AutoFiniteDiff(), concrete_jac = true)),
    Dict(:alg => NordsieckBDF(linsolve = KrylovJL_GMRES(; precs = incompletelu), autodiff = AutoFiniteDiff(), concrete_jac = true)),
    Dict(
        :alg => KenCarp4(
            linsolve = KrylovJL_GMRES(; precs = incompletelu), autodiff = AutoFiniteDiff(), concrete_jac = true
        )
    ),
];


wp = WorkPrecisionSet(
    sparsejacprob, abstols, reltols, setups; error_estimate = :l2,
    saveat = tf / 1000.0, appxsol = test_sol, maxiters = Int(1.0e6), numruns = 10
)

names = ["QNDF (GMRES, iLU)" "FBDF (GMRES, iLU)" "NordsieckBDF (GMRES, iLU)" "KenCarp4 (GMRES, iLU)"]
plot(wp; label = names)


foreach((w, n) -> w.name = n, wp.wps, names)
wp_verdict(wp)


setups = [
    Dict(:alg => QNDF(linsolve = KLUFactorization(), autodiff = AutoFiniteDiff())),
    Dict(:alg => FBDF(linsolve = KLUFactorization(), autodiff = AutoFiniteDiff())),
    Dict(:alg => NordsieckBDF(linsolve = KLUFactorization(), autodiff = AutoFiniteDiff())),
    Dict(:alg => KenCarp4(linsolve = KLUFactorization(), autodiff = AutoFiniteDiff())),
];


wp = WorkPrecisionSet(
    sparsejacprob, abstols, reltols, setups; error_estimate = :l2,
    saveat = tf / 1000.0, appxsol = test_sol, maxiters = Int(1.0e6), numruns = 10
)

names = ["QNDF (KLU, sparse jac)" "FBDF (KLU, sparse jac)" "NordsieckBDF (KLU, sparse jac)" "KenCarp4 (KLU, sparse jac)"]
plot(wp; label = names)


foreach((w, n) -> w.name = n, wp.wps, names)
wp_verdict(wp)


const _loser_tol = 1.0e-6
const _loser_cap = 300.0   # seconds of wall clock per isolated solve

loser_labels = String[]
loser_elapsed = Float64[]
loser_retcodes = Any[]
loser_capped = Bool[]

# LSODA.jl does not support callbacks, so `lsoda` is the one entry that has to
# run to completion; everything else is stopped by the wall-clock callback.
function _time_loser!(label, prob, alg; cap = true)
    println("--- $label ---")
    tstart = time()
    kw = if cap
        capcb = DiscreteCallback(
            (u, t, integrator) -> time() - tstart > _loser_cap,
            integrator -> terminate!(integrator); save_positions = (false, false)
        )
        (; callback = capcb)
    else
        (;)
    end
    t = @elapsed sol = solve(
        prob, alg; abstol = _loser_tol, reltol = _loser_tol,
        maxiters = Int(1.0e6), save_everystep = false, kw...
    )
    hit_cap = cap && t >= _loser_cap
    @show sol.retcode
    println("elapsed = ", t, " s", hit_cap ? " (hit the $(_loser_cap) s cap)" : "")
    push!(loser_labels, hit_cap ? label * " (>cap)" : label)
    push!(loser_elapsed, t)
    push!(loser_retcodes, sol.retcode)
    push!(loser_capped, hit_cap)
    return sol
end

# Competitive reference (preconditioned Krylov CVODE)
_time_loser!(
    "CVODE_BDF GMRES+iLU (reference)", oprob_sparse,
    CVODE_BDF(linear_solver = :GMRES, prec = precilu, psetup = psetupilu, prec_side = 1)
)

# Dense direct solves
_time_loser!("lsoda", oprob, lsoda(); cap = false)
_time_loser!("CVODE_BDF (dense)", oprob, CVODE_BDF())

_time_loser!(
    "TRBDF2 (KLU, sparse jac)", sparsejacprob,
    TRBDF2(linsolve = KLUFactorization(), autodiff = AutoFiniteDiff())
)


ref_t = loser_elapsed[1]
bar(
    loser_labels, loser_elapsed ./ ref_t; xrotation = 20, legend = false,
    ylabel = "wall time / (CVODE_BDF GMRES+iLU reference)",
    title = "fceri_gamma2 isolation (tol=$_loser_tol, one solve each)",
    size = (900, 500), left_margin = 5Plots.mm, bottom_margin = 15Plots.mm
)


ref = loser_elapsed[1]
println("Summary computed from the timings above (tolerance $_loser_tol, one solve each, $(_loser_cap) s cap):")
loser_capped[1] && println("  The reference hit the cap, so no ratios are reported.")
for (label, t, rc, capped) in zip(loser_labels, loser_elapsed, loser_retcodes, loser_capped)
    bound = capped ? "≥ " : ""
    ratio = loser_capped[1] ? "" : ", $(bound)$(round(t / ref; sigdigits = 3))x the reference"
    println("  $label: $(bound)$(round(t; sigdigits = 3)) s$ratio, retcode $rc")
end


setups = [
    Dict(:alg => CVODE_Adams()),
    Dict(:alg => Tsit5()),
    Dict(:alg => BS5()),
    Dict(:alg => VCABM()),
    Dict(:alg => Vern6()),
    Dict(:alg => Vern9()),
];


wp = WorkPrecisionSet(
    oprob, abstols, reltols, setups; error_estimate = :l2,
    saveat = tf / 1000.0, appxsol = test_sol, maxiters = Int(1.0e6), numruns = 10
)

names = ["CVODE_Adams" "Tsit5" "BS5" "VCABM" "Vern6" "Vern9"]
plot(wp; label = names)


foreach((w, n) -> w.name = n, wp.wps, names)
wp_verdict(wp)


setups = [
    Dict(:alg => CVODE_BDF(linear_solver = :GMRES), :prob_choice => 1),
    Dict(
        :alg => CVODE_BDF(linear_solver = :GMRES, prec = precilu, psetup = psetupilu, prec_side = 1),
        :prob_choice => 2
    ),
    Dict(
        :alg => QNDF(linsolve = KrylovJL_GMRES(; precs = incompletelu), autodiff = AutoFiniteDiff(), concrete_jac = true),
        :prob_choice => 3
    ),
    Dict(
        :alg => FBDF(linsolve = KrylovJL_GMRES(; precs = incompletelu), autodiff = AutoFiniteDiff(), concrete_jac = true),
        :prob_choice => 3
    ),
    Dict(
        :alg => NordsieckBDF(linsolve = KrylovJL_GMRES(; precs = incompletelu), autodiff = AutoFiniteDiff(), concrete_jac = true),
        :prob_choice => 3
    ),
    Dict(:alg => Tsit5()),
];


wp = WorkPrecisionSet(
    [oprob, oprob_sparse, sparsejacprob], abstols, reltols, setups; error_estimate = :l2,
    saveat = tf / 1000.0, appxsol = [test_sol, test_sol, test_sol], maxiters = Int(1.0e6), numruns = 200
)

names = ["CVODE_BDF (GMRES)" "CVODE_BDF (GMRES, iLU)" "QNDF (GMRES, iLU)" "FBDF (GMRES, iLU)" "NordsieckBDF (GMRES, iLU)" "Tsit5"]
colors = [:darkgreen :green :deepskyblue1 :dodgerblue2 :mediumorchid :orchid2]
markershapes = [:rect :octagon :hexagon :rtriangle :diamond :ltriangle]
plot(
    wp; label = names, left_margin = 10Plots.mm, right_margin = 10Plots.mm,
    xticks = [1.0e-9, 1.0e-8, 1.0e-7, 1.0e-6, 1.0e-5, 1.0e-4, 1.0e-3, 1.0e-2, 1.0e-1],
    yticks = [1.0e-1, 1.0e0, 1.0e1, 1.0e2], color = colors, markershape = markershapes,
    legendfontsize = 15, tickfontsize = 15, guidefontsize = 15, legend = :topright,
    lw = 20, la = 0.8, markersize = 20, markerstrokealpha = 1.0,
    markerstrokewidth = 1.5, gridalpha = 0.3, gridlinewidth = 7.5, size = (1100, 1000)
)


foreach((w, n) -> w.name = n, wp.wps, names)
wp_verdict(wp)


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])
