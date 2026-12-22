using StochasticDiffEq, SDEProblemLibrary, Random, Base.Threads
import OrdinaryDiffEqCore: PIController
using SciMLLogging
prob = SDEProblemLibrary.oval2ModelExample(largeFluctuations = true, useBigs = false)
prob_func(prob, ctx) = remake(prob, seed = ctx.sim_id)
prob = EnsembleProblem(remake(prob, tspan = (0.0, 1.0)), prob_func = prob_func)
js = 16:21
dts = 1.0 ./ 2.0 .^ (js)
trajectories = 1000
fails = fill(-1, length(dts), 3)
times = fill(NaN, length(dts), 3)
adaptive_runs = NamedTuple{(:label, :time, :numfails), Tuple{String, Float64, Int}}[]
function time_adaptive!(label, alg; abstol, reltol)
    solve(prob, alg, EnsembleThreads(), abstol = abstol, reltol = reltol, maxiters = Int(1.0e11), controller = PIController(alg; qmax = 1.125), save_everystep = false, trajectories = Threads.nthreads())
    adaptive_time = @elapsed sol = solve(prob, alg, EnsembleThreads(), abstol = abstol, reltol = reltol, maxiters = Int(1.0e11), controller = PIController(alg; qmax = 1.125), save_everystep = false, trajectories = trajectories)
    numfails = sum([Int(any(isnan, sol.u[i]) || sol.u[i].t[end] != 1) for i in 1:trajectories])
    push!(adaptive_runs, (; label, time = adaptive_time, numfails))
    return println("The number of Adaptive Fails is $numfails. Elapsed time was $adaptive_time")
end


time_adaptive!("SRIW1 (abstol = 2^-13, reltol = 2^-7)", SRIW1(); abstol = 2.0^(-13), reltol = 2.0^(-7))


time_adaptive!("SRI(error_terms = 2) (abstol = 2^-13, reltol = 2^-7)", SRI(error_terms = 2); abstol = 2.0^(-13), reltol = 2.0^(-7))


time_adaptive!("SRI (abstol = 2^-14, reltol = 2^-18)", SRI(); abstol = 2.0^(-14), reltol = 2.0^(-18))


time_adaptive!("SRI(tableau = constructSRIOpt1()) (abstol = 2^-7, reltol = 2^-4)", SRI(tableau = StochasticDiffEq.constructSRIOpt1()); abstol = 2.0^(-7), reltol = 2.0^(-4))


time_adaptive!("SOSRI (abstol = 2^-7, reltol = 2^-4)", SOSRI(); abstol = 2.0^(-7), reltol = 2.0^(-4))


time_adaptive!("SOSRI (abstol = 2^-7, reltol = 2^-6)", SOSRI(); abstol = 2.0^(-7), reltol = 2.0^(-6))


time_adaptive!("SOSRI (abstol = 2^-12, reltol = 2^-15)", SOSRI(); abstol = 2.0^(-12), reltol = 2.0^(-15))


time_adaptive!("SOSRI (abstol = 2^-13, reltol = 2^-7)", SOSRI(); abstol = 2.0^(-13), reltol = 2.0^(-7))


time_adaptive!("SOSRI (abstol = 2^-12, reltol = 2^-15)", SOSRI(); abstol = 2.0^(-12), reltol = 2.0^(-15))


time_adaptive!("SOSRI2 (abstol = 2^-12, reltol = 2^-15)", SOSRI2(); abstol = 2.0^(-12), reltol = 2.0^(-15))


time_adaptive!("SOSRI2 (abstol = 2^-13, reltol = 2^-11)", SOSRI2(); abstol = 2.0^(-13), reltol = 2.0^(-11))


time_adaptive!("SOSRI2 (abstol = 2^-13, reltol = 2^-11)", SOSRI2(); abstol = 2.0^(-13), reltol = 2.0^(-11))


for j in eachindex(js)
    println("j = $j")
    sol = solve(prob, EM(), EnsembleThreads(), dt = dts[j], maxiters = Int(1.0e11), save_everystep = false, verbose = SciMLLogging.None(), trajectories = Threads.nthreads())
    t1 = @elapsed sol = solve(prob, EM(), EnsembleThreads(), dt = dts[j], maxiters = Int(1.0e11), save_everystep = false, verbose = SciMLLogging.None(), trajectories = trajectories)
    numfails = sum([Int(any(isnan, sol.u[i]) || sol.u[i].t[end] != 1) for i in 1:trajectories])
    println("The number of Euler-Maruyama Fails is $numfails. Elapsed time was $t1")
    fails[j, 1] = numfails
    times[j, 1] = t1
end


for j in 1:4
    println("j = $j")
    sol = solve(prob, SRIW1(), EnsembleThreads(), dt = dts[j], adaptive = false, maxiters = Int(1.0e11), save_everystep = false, verbose = SciMLLogging.None(), trajectories = Threads.nthreads())
    t1 = @elapsed sol = solve(prob, SRIW1(), EnsembleThreads(), dt = dts[j], adaptive = false, maxiters = Int(1.0e11), save_everystep = false, verbose = SciMLLogging.None(), trajectories = trajectories)
    numfails = sum([Int(any(isnan, sol.u[i]) || sol.u[i].t[end] != 1) for i in 1:trajectories])
    println("The number of SRIW1 Fails is $numfails. Elapsed time was $t1")
    fails[j, 3] = numfails
    times[j, 3] = t1
end


js_imp = 17:21
dts_imp = 1.0 ./ 2.0 .^ (js_imp)
fails_imp = fill(-1, length(dts_imp), 2)
times_imp = fill(NaN, length(dts_imp), 2)
for j in eachindex(dts_imp)
    println("j = $j")
    sol = solve(prob, ImplicitEM(), EnsembleThreads(), dt = dts_imp[j], adaptive = false, maxiters = Int(1.0e11), save_everystep = false, verbose = SciMLLogging.None(), trajectories = Threads.nthreads())
    t1 = @elapsed sol = solve(prob, ImplicitEM(), EnsembleThreads(), dt = dts_imp[j], adaptive = false, maxiters = Int(1.0e11), save_everystep = false, verbose = SciMLLogging.None(), trajectories = trajectories)
    numfails = sum([Int(any(isnan, sol.u[i]) || sol.u[i].t[end] != 1) for i in 1:trajectories])
    println("The number of Implicit-EM Fails is $numfails. Elapsed time was $t1")
    fails_imp[j, 1] = numfails
    times_imp[j, 1] = t1
end


for j in eachindex(dts_imp)
    println("j = $j")
    sol = solve(prob, ImplicitRKMil(), EnsembleThreads(), dt = dts_imp[j], adaptive = false, maxiters = Int(1.0e11), save_everystep = false, verbose = SciMLLogging.None(), trajectories = Threads.nthreads())
    t1 = @elapsed sol = solve(prob, ImplicitRKMil(), EnsembleThreads(), dt = dts_imp[j], adaptive = false, maxiters = Int(1.0e11), save_everystep = false, verbose = SciMLLogging.None(), trajectories = trajectories)
    numfails = sum([Int(any(isnan, sol.u[i]) || sol.u[i].t[end] != 1) for i in 1:trajectories])
    println("The number of Implicit-RKMil Fails is $numfails. Elapsed time was $t1")
    fails_imp[j, 2] = numfails
    times_imp[j, 2] = t1
end


for j in eachindex(dts)
    println("j = $j")
    sol = solve(prob, RKMil(), EnsembleThreads(), dt = dts[j], adaptive = false, maxiters = Int(1.0e11), save_everystep = false, verbose = SciMLLogging.None(), trajectories = Threads.nthreads())
    t1 = @elapsed sol = solve(prob, RKMil(), EnsembleThreads(), dt = dts[j], adaptive = false, maxiters = Int(1.0e11), save_everystep = false, verbose = SciMLLogging.None(), trajectories = trajectories)
    numfails = sum([Int(any(isnan, sol.u[i]) || sol.u[i].t[end] != 1) for i in 1:trajectories])
    println("The number of RKMil Fails is $numfails. Elapsed time was $t1")
    fails[j, 2] = numfails
    times[j, 2] = t1
end


using Plots, LaTeXStrings
best_adaptive_time, best_adaptive_idx = findmin(r -> r.numfails == 0 ? r.time : Inf, adaptive_runs)
best_adaptive_run = isfinite(best_adaptive_time) ? adaptive_runs[best_adaptive_idx].label : "no failure-free adaptive run"
lw = 3
p2 = plot(dts, times, xscale = :log2, yscale = :log2, guidefont = font(16), tickfont = font(14), yguide = "Elapsed Time (s)", xguide = L"Chosen $\Delta t$", linewidth = lw, lab = ["Euler-Maruyama" "RK-Mil" "RosslerSRI"], legendfont = font(14))
plot!(dts, fill(best_adaptive_time, length(dts)), linewidth = lw, line = :dash, lab = best_adaptive_run)
stable = map(1:3) do i
    ok = findall(==(0), fails[:, i])
    isempty(ok) ? nothing : ok[argmax(dts[ok])]
end
stable_idxs = [(j, i) for (i, j) in enumerate(stable) if j !== nothing]
scatter!(Float64[dts[j] for (j, i) in stable_idxs], Float64[times[j, i] for (j, i) in stable_idxs], markersize = 20, c = :red, lab = "")
plot(p2, size = (800, 800))


method_names = ["Euler-Maruyama", "RKMil", "SRIW1"]
imp_names = ["ImplicitEM", "ImplicitRKMil"]
fmt_dt(dt) = "2^-$(round(Int, -log2(dt)))"
println("Verdict computed from the stored failure and timing data:")
for i in 1:3
    tested = [j for j in eachindex(dts) if fails[j, i] != -1]
    passing = [j for j in tested if fails[j, i] == 0]
    if isempty(passing)
        println("  $(method_names[i]): failed trajectories at every tested Δt")
    else
        jcoarse = passing[argmax(dts[passing])]
        failing = [j for j in tested if fails[j, i] > 0]
        largest_failing = isempty(failing) ? "none" : fmt_dt(maximum(dts[failing]))
        println("  $(method_names[i]): failures on $(length(failing)) of $(length(tested)) tested Δt (largest failing Δt = $largest_failing); coarsest failure-free Δt = $(fmt_dt(dts[jcoarse])) ($(round(times[jcoarse, i]; sigdigits = 3)) s)")
    end
end
for i in 1:2
    clean_imp = [j for j in eachindex(dts_imp) if fails_imp[j, i] == 0]
    fastest = isempty(clean_imp) ? "none" : "$(round(minimum(times_imp[clean_imp, i]); sigdigits = 3)) s"
    println("  $(imp_names[i]): $(sum(fails_imp[:, i])) failed trajectories over all $(length(dts_imp)) tested Δt; fastest failure-free run = $fastest")
end
fixed_successes = NamedTuple{(:label, :dt, :time), Tuple{String, Float64, Float64}}[]
for i in 1:3, j in eachindex(dts)
    fails[j, i] == 0 && push!(fixed_successes, (; label = method_names[i], dt = dts[j], time = times[j, i]))
end
for i in 1:2, j in eachindex(dts_imp)
    fails_imp[j, i] == 0 && push!(fixed_successes, (; label = imp_names[i], dt = dts_imp[j], time = times_imp[j, i]))
end
cheapest = isempty(fixed_successes) ? nothing : argmin(r -> r.time, fixed_successes)
if cheapest === nothing
    println("  No failure-free fixed-step run exists among the tested methods and step sizes")
else
    println("  Cheapest failure-free fixed-step run: $(cheapest.label) at Δt = $(fmt_dt(cheapest.dt)) ($(round(cheapest.time; sigdigits = 3)) s)")
end
if isfinite(best_adaptive_time)
    println("  Fastest adaptive run without failures: $best_adaptive_run ($(round(best_adaptive_time; sigdigits = 3)) s)")
    if cheapest === nothing
        println("  No failure-free fixed-step baseline exists, so no fixed-step/adaptive ratio is reported")
    else
        ratio = cheapest.time / best_adaptive_time
        magnitude_note = ratio > 10 ? " (more than an order of magnitude faster)" : ""
        println("  Ratio of cheapest failure-free fixed-step to fastest adaptive: $(round(ratio; sigdigits = 3))$magnitude_note")
    end
else
    println("  No adaptive run completed without failures")
end


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])
