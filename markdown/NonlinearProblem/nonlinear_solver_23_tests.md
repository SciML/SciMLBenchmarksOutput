---
author: "Torkel Loman & Avik Pal"
title: "Nonlinear Solver 23 Test Problems"
---


These benchmarks compare the runtime and error of a range of nonlinear solvers. The problems are a standard set of problems as described [here](https://people.sc.fsu.edu/%7Ejburkardt/m_src/test_nonlin/test_nonlin.html). The problems are implemented in [NonlinearProblemLibrary.jl](https://github.com/SciML/DiffEqProblemLibrary.jl/blob/master/lib/NonlinearProblemLibrary/src/NonlinearProblemLibrary.jl), where you can find the problem function declarations. For each problem we test the following solvers:

  - NonlinearSolve.jl's default polyalgorithm.
  - NonlinearSolve.jl's [Newton Raphson](https://docs.sciml.ai/NonlinearSolve/stable/api/nonlinearsolve/#NonlinearSolve.NewtonRaphson) method (`NewtonRaphson()`).
  - NonlinearSolve.jl's [Trust Region](https://docs.sciml.ai/NonlinearSolve/stable/api/nonlinearsolve/#NonlinearSolve.TrustRegion) method (`TrustRegion()`).
  - NonlinearSolve.jl's Levenberg-Marquardt method (`LevenbergMarquardt()`).
  - NonlinearSolve.jl's pseudo-transient method (`PseudoTransient()`).
  - MINPACK's [Modified Powell](https://docs.sciml.ai/NonlinearSolve/stable/api/minpack/#NonlinearSolveMINPACK.CMINPACK) method (`CMINPACK(method=:hybr)`).
  - MINPACK's [Levenberg-Marquardt](https://docs.sciml.ai/NonlinearSolve/stable/api/minpack/#NonlinearSolveMINPACK.CMINPACK) method (`CMINPACK(method=:lm)`).
  - NLsolveJL's [Newton Raphson](https://docs.sciml.ai/NonlinearSolve/stable/api/nlsolve/#Solver-API) (`NLsolveJL(method=:newton)`).
  - NLsolveJL's [Trust Region](https://docs.sciml.ai/NonlinearSolve/stable/api/nlsolve/#Solver-API) (`NLsolveJL()`).
  - Sundials's [KINSOL](https://docs.sciml.ai/NonlinearSolve/stable/api/sundials/#Solver-API) Newton Raphson method (`KINSOL()`), with and without a line search.

Furthermore, for NonlinearSolve.jl's Newton Raphson method we try the following Line Search options (in addition to the default):

  - `HagerZhang`
  - `MoreThuente`
  - `BackTracking`

and for NonlinearSolve.jl's Trust Region we try the following Radius Update schemes (in addition to the default):

  - `NLsolve`
  - `NocedalWright`
  - `Hei`
  - `Yuan`
  - `Bastin`
  - `Fan`

and finally for NonlinearSolve.jl's Levenberg-Marquardt method we try the default `α_geodesic` value (`0.75`), a modified value (`0.5`), and no geodesic acceleration, each with and without setting the `CholeskyFactorization` linear solver.

For each benchmarked problem, the second, third, and fourth plots compare the performance of NonlinearSolve's Newton Raphson, Trust Region, and Levenberg-Marquardt methods, respectively. The first plot compares the best methods from each of these categories to the various methods available from other packages. At the end of the benchmarks, we print a summary table of which solvers succeeded for which problems.

# Setup

Fetch required packages.

```julia
using NonlinearSolve, LinearSolve, StaticArrays, Sundials, Setfield,
      BenchmarkTools, LinearAlgebra, DiffEqDevTools, NonlinearProblemLibrary, CairoMakie,
      RecursiveFactorization, Enzyme
import PolyesterForwardDiff, MINPACK, NLsolve, LineSearches

const RUS = RadiusUpdateSchemes;
```




Declare the benchmarked solvers (and their names and plotting options).

```julia
HagerZhang() = LineSearchesJL(; method = LineSearches.HagerZhang())
MoreThuente() = LineSearchesJL(; method = LineSearches.MoreThuente())

solvers_all = [
    (; pkg = :nonlinearsolve, type = :general, name = "Default PolyAlg.",
        solver = Dict(:alg => FastShortcutNonlinearPolyalg(; u0_len = 10, linsolve = \))),
    (; pkg = :nonlinearsolve, type = :NR, name = "Newton Raphson",
        solver = Dict(:alg => NewtonRaphson(; linsolve = \))),
    (; pkg = :nonlinearsolve, type = :NR, name = "NR (HagerZhang)",
        solver = Dict(:alg => NewtonRaphson(; linsolve = \, linesearch = HagerZhang()))),
    (; pkg = :nonlinearsolve, type = :NR, name = "NR (MoreThuente)",
        solver = Dict(:alg => NewtonRaphson(; linsolve = \, linesearch = MoreThuente()))),
    (; pkg = :nonlinearsolve, type = :NR, name = "NR (BackTracking)",
        solver = Dict(:alg => NewtonRaphson(; linsolve = \, linesearch = BackTracking()))),
    (; pkg = :nonlinearsolve, type = :TR, name = "Trust Region",
        solver = Dict(:alg => TrustRegion(; linsolve = \))),
    (; pkg = :nonlinearsolve,
        type = :TR,
        name = "TR (NLsolve Update)",
        solver = Dict(:alg => TrustRegion(; linsolve = \, radius_update_scheme = RUS.NLsolve))),
    (; pkg = :nonlinearsolve,
        type = :TR,
        name = "TR (Nocedal Wright)",
        solver = Dict(:alg => TrustRegion(; linsolve = \, radius_update_scheme = RUS.NocedalWright))),
    (; pkg = :nonlinearsolve,
        type = :TR,
        name = "TR (Hei)",
        solver = Dict(:alg => TrustRegion(; linsolve = \, radius_update_scheme = RUS.Hei))),
    (; pkg = :nonlinearsolve,
        type = :TR,
        name = "TR (Yuan)",
        solver = Dict(:alg => TrustRegion(; linsolve = \, radius_update_scheme = RUS.Yuan))),
    (; pkg = :nonlinearsolve,
        type = :TR,
        name = "TR (Bastin)",
        solver = Dict(:alg => TrustRegion(; linsolve = \, radius_update_scheme = RUS.Bastin))),
    (; pkg = :nonlinearsolve,
        type = :TR,
        name = "TR (Fan)",
        solver = Dict(:alg => TrustRegion(; linsolve = \, radius_update_scheme = RUS.Fan))),
    (; pkg = :nonlinearsolve, type = :LM, name = "Levenberg-Marquardt",
        solver = Dict(:alg => LevenbergMarquardt(; linsolve = QRFactorization()))),
    (; pkg = :nonlinearsolve, type = :LM, name = "LM with Cholesky",
        solver = Dict(:alg => LevenbergMarquardt(; linsolve = CholeskyFactorization()))),
    (; pkg = :nonlinearsolve,
        type = :LM,
        name = "LM (α_geodesic=0.5)",
        solver = Dict(:alg => LevenbergMarquardt(; linsolve = QRFactorization(), α_geodesic = 0.5))),
    (; pkg = :nonlinearsolve,
        type = :LM,
        name = "LM (α_geodesic=0.5) Chol.",
        solver = Dict(:alg => LevenbergMarquardt(; linsolve = CholeskyFactorization(), α_geodesic = 0.5))),
    (; pkg = :nonlinearsolve,
        type = :LM,
        name = "LM (no Accln.)",
        solver = Dict(:alg => LevenbergMarquardt(; linsolve = QRFactorization(), disable_geodesic = Val(true)))),
    (; pkg = :nonlinearsolve,
        type = :LM,
        name = "LM (no Accln.) Chol.",
        solver = Dict(:alg => LevenbergMarquardt(;
            linsolve = CholeskyFactorization(), disable_geodesic = Val(true)))),
    (; pkg = :nonlinearsolve, type = :general, name = "Pseudo Transient",
        solver = Dict(:alg => PseudoTransient(; linsolve = \, alpha_initial = 10.0))),
    (; pkg = :wrapper, type = :general, name = "Powell [MINPACK]",
        solver = Dict(:alg => CMINPACK(; method = :hybr))),
    (; pkg = :wrapper, type = :LM, name = "LM [MINPACK]",
        solver = Dict(:alg => CMINPACK(; method = :lm))),
    (; pkg = :wrapper, type = :NR, name = "NR [NLsolve.jl]",
        solver = Dict(:alg => NLsolveJL(; method = :newton))),
    (; pkg = :wrapper, type = :TR, name = "TR [NLsolve.jl]",
        solver = Dict(:alg => NLsolveJL())),
    (; pkg = :wrapper, type = :NR, name = "NR [Sundials]",
        solver = Dict(:alg => KINSOL(; linear_solver = :LapackDense, maxsetupcalls = 1))),
    (; pkg = :wrapper,
        type = :NR,
        name = "NR LineSearch [Sundials]",
        solver = Dict(:alg => KINSOL(;
            linear_solver = :LapackDense, globalization_strategy = :LineSearch, maxsetupcalls = 1)))
];

solver_tracker = [];
wp_general_tracker = [];
```




Set the tolerances.

```julia
abstols = 1.0 ./ 10.0 .^ (4:12)
reltols = 1.0 ./ 10.0 .^ (4:12);
```




Prepare various helper functions for benchmarking a specific problem.

```julia
function set_ad_chunksize(solvers, u0)
    ck = NonlinearSolve.pickchunksize(u0)
    for i in eachindex(solvers)
        @set! solvers[i].solver[:alg] = __set_ad_chunksize(solvers[i].solver[:alg], ck, length(u0))
    end
    return solvers
end

function __set_ad_chunksize(solver::GeneralizedFirstOrderAlgorithm, ck, N)
    if N > ck
        ad = AutoPolyesterForwardDiff(; chunksize = ck)
    else
        ad = AutoForwardDiff(; chunksize = ck)
    end
    return GeneralizedFirstOrderAlgorithm(; solver.descent, solver.linesearch,
        solver.trustregion, jvp_autodiff = ad, solver.max_shrink_times, solver.vjp_autodiff,
        concrete_jac = solver.concrete_jac, name = solver.name, autodiff = ad)
end
function __set_ad_chunksize(solver::NonlinearSolvePolyAlgorithm, ck, N)
    algs = [__set_ad_chunksize(alg, ck, N) for alg in solver.algs]
    return NonlinearSolvePolyAlgorithm(algs; solver.start_index)
end
__set_ad_chunksize(solver, ck, N) = solver

# Benchmarks a specific problem, checks which solvers can solve it and their performance
function benchmark_problem!(prob_name; solver_tracker = solver_tracker)
    # Finds the problem and the true solution.
    prob = nlprob_23_testcases[prob_name]

    # Finds the solvers that can solve the problem
    solvers_concrete = set_ad_chunksize(solvers_all, prob.prob.u0);
    successful_solvers = filter(solver -> check_solver(prob, solver), solvers_concrete);
    push!(solver_tracker, prob_name => successful_solvers);

    # Handles the non-general cases.
    solvers_NR = filter(s -> s.type==:NR, successful_solvers)
    solvers_TR = filter(s -> s.type==:TR, successful_solvers)
    solvers_LM = filter(s -> s.type==:LM, successful_solvers)
    wp_NR = WorkPrecisionSet(prob.prob, abstols, reltols, getfield.(solvers_NR, :solver);
        names = getfield.(solvers_NR, :name), numruns = 100, error_estimate = :l∞,
        maxiters = 1000,
        termination_condition = AbsNormTerminationMode(Base.Fix1(maximum, abs)))
    wp_TR = WorkPrecisionSet(prob.prob, abstols, reltols, getfield.(solvers_TR, :solver);
        names = getfield.(solvers_TR, :name), numruns = 100, error_estimate = :l∞,
        maxiters = 1000,
        termination_condition = AbsNormTerminationMode(Base.Fix1(maximum, abs)))
    wp_LM = WorkPrecisionSet(prob.prob, abstols, reltols, getfield.(solvers_LM, :solver);
        names = getfield.(solvers_LM, :name), numruns = 100, error_estimate = :l∞,
        maxiters = 1000,
        termination_condition = AbsNormTerminationMode(Base.Fix1(maximum, abs)))

    # Handles the general case
    solvers_general = filter(s -> s.type==:general, successful_solvers)
    add_solver!(solvers_general, nothing, solvers_TR, wp_TR)
    add_solver!(solvers_general, nothing, solvers_LM, wp_LM)
    add_solver!(solvers_general, nothing, solvers_NR, wp_NR)

    wp_general = WorkPrecisionSet(prob.prob, abstols, reltols,
        getfield.(solvers_general, :solver); names = getfield.(solvers_general, :name),
        numruns = 100, error_estimate = :l∞, maxiters = 1000,
        termination_condition = AbsNormTerminationMode(Base.Fix1(maximum, abs)))

    push!(wp_general_tracker, prob_name => wp_general)

    fig = plot_collective_benchmark(prob_name, wp_general, wp_NR, wp_TR, wp_LM)

    save(replace(lowercase(prob_name), " " => "_") * "_wpd.svg", fig)

    return fig
end

# Checks if a solver can successfully solve a given problem.
function check_solver(prob, solver)
    try
        sol = solve(prob.prob, solver.solver[:alg]; abstol = 1e-8, reltol = 1e-8,
            maxiters = 1000000,
            termination_condition = AbsNormTerminationMode(Base.Fix1(maximum, abs)))
        if norm(sol.resid, Inf) < 1e-6
            Base.printstyled(
                "[Info] Solver $(solver.name) returned retcode $(sol.retcode) \
   with an residual norm = $(norm(sol.resid, Inf)).\n";
                color = :green)
            return true
        else
            Base.printstyled(
                "[Warn] Solver $(solver.name) had a very large residual \
   (norm = $(norm(sol.resid, Inf))).\n"; color = :red)
            return false
        end
        WorkPrecisionSet(prob.prob, [1e-4, 1e-12], [1e-4, 1e-12], [solver.solver];
            names = [solver.name], numruns = 5, error_estimate = :l∞, maxiters = 1000)
    catch e
        Base.printstyled("[Warn] Solver $(solver.name) threw an error: $e.\n"; color = :red)
        return false
    end
    return true
end

# Adds an additional, selected, solver to the general solver set.
function add_solver!(solvers_general, selected_solver_name, additional_solver_set, wp)
    if isnothing(selected_solver_name)
        isempty(wp.wps) && return
        selected_idx = argmin(median.(getfield.(wp.wps, :times)))
    else
        selected_idx = findfirst(s -> s.name==selected_solver_name, additional_solver_set)
        isnothing(selected_solver) && error("The $(selected_solver_name) was designated to \
            be added to the general solver set, however, it seemed to fail on this \
            problem.")
    end
    isnothing(selected_idx) ||
        pushfirst!(solvers_general, additional_solver_set[selected_idx])
end;
```




Plotting related helper functions.

```julia
__log10_zero(x) = ifelse(iszero(x), -100, log10(x))
Makie.inverse_transform(::typeof(__log10_zero)) = exp10
Makie.defaultlimits(::typeof(__log10_zero)) = Makie.defaultlimits(log10)
Makie.defined_interval(::typeof(__log10_zero)) = 0.0..Inf

# Skip minor ticks for __log10_zero scale
function Makie.get_minor_tickvalues(i::IntervalsBetween, scale::typeof(__log10_zero),
        tickvalues, vmin, vmax)
    return []
end

tickformatter(values) =
    map(values) do v
        e = log10(v)
        if isinteger(e) && e == -100
            return rich("10", superscript("-∞"))
        end
        sup = isinteger(e) ? Int(e) : round(e; digits = 2)
        return rich("10", superscript(string(sup)))
    end

function __filter_nearzero((ticks, ticklabels))
    if first(ticks) ≈ 1e-100
        idxs = findall(x -> x ≈ 1e-100 || x ≥ 10^-40, ticks)
        return ticks[idxs], ticklabels[idxs]
    end
    return ticks, ticklabels
end

# Plots a work-precision diagram.
function plot_collective_benchmark(prob_name, wp_general, wp_NR, wp_TR, wp_LM)
    LINESTYLES = Dict(:nonlinearsolve => :solid, :simplenonlinearsolve => :dash,
        :wrapper => :dot)
    ASPECT_RATIO = 0.7
    WIDTH = 1400
    HEIGHT = round(Int, WIDTH * ASPECT_RATIO)
    STROKEWIDTH = 2.5

    colors = cgrad(:tableau_20, length(solvers_all); categorical = true)
    cycle = Cycle([:marker], covary = true)
    plot_theme = Theme(Lines = (; cycle), Scatter = (; cycle))

    fig = with_theme(plot_theme) do
        fig = Figure(; size = (WIDTH, HEIGHT))
        axs = []

        xmin, xmax, ymin, ymax = Inf, -Inf, Inf, -Inf

        for i in 1:2, j in 1:2

            wp = (wp_general, wp_NR, wp_TR, wp_LM)[2 * (i - 1) + j]

            ax = Axis(fig[i + 1, j], ylabel = j == 1 ? L"Time $\mathbf{(s)}$" : "",
                xlabelsize = 22, ylabelsize = 22,
                xlabel = i == 2 ? L"Error: $\mathbf{||f(u^\ast)||_\infty}$" : "",
                xscale = __log10_zero, yscale = __log10_zero,
                xtickwidth = STROKEWIDTH,
                ytickwidth = STROKEWIDTH, spinewidth = STROKEWIDTH,
                xticklabelsize = 20, yticklabelsize = 20,
                xticklabelsvisible = i == 2, yticklabelsvisible = j == 1,
                xticksvisible = i == 2, yticksvisible = j == 1)
            push!(axs, ax)

            ls = []
            scs = []

            for wpᵢ in wp.wps
                idx = findfirst(s -> s.name == wpᵢ.name, solvers_all)
                errs = getindex.(wpᵢ.errors, :l∞)
                times = wpᵢ.times

                emin, emax = extrema(errs)
                tmin, tmax = extrema(times)
                emin < xmin && (xmin = emin)
                emax > xmax && (xmax = emax)
                tmin < ymin && (ymin = tmin)
                tmax > ymax && (ymax = tmax)

                l = lines!(ax, errs, times; color = colors[idx], linewidth = 5,
                    linestyle = LINESTYLES[solvers_all[idx].pkg], alpha = 0.8,
                    label = wpᵢ.name)
                sc = scatter!(ax, errs, times; color = colors[idx], markersize = 16,
                    strokewidth = 2, marker = Cycled(idx), alpha = 0.8, label = wpᵢ.name)
                push!(ls, l)
                push!(scs, sc)
            end

            legend_title = ("", "Newton Raphson", "Trust Region", "Levenberg-Marquardt")[2 * (i - 1) + j]

            Legend(fig[ifelse(i == 1, 1, 4), j], [[l, sc] for (l, sc) in zip(ls, scs)],
                [wpᵢ.name for wpᵢ in wp.wps], legend_title;
                framevisible = true, framewidth = STROKEWIDTH,
                nbanks = 3, labelsize = 16, titlesize = 16,
                tellheight = true, tellwidth = false, patchsize = (40.0f0, 20.0f0))
        end

        linkaxes!(axs...)

        xmin = max(xmin, 10^-100)

        xticks = __filter_nearzero(Makie.get_ticks(LogTicks(WilkinsonTicks(10; k_min = 5)),
            __log10_zero, tickformatter, xmin, xmax))
        yticks = __filter_nearzero(Makie.get_ticks(LogTicks(WilkinsonTicks(10; k_min = 5)),
            __log10_zero, tickformatter, ymin, ymax))

        foreach(axs) do ax
            ax.xticks = xticks
            ax.yticks = yticks
        end

        fig[0, :] = Label(fig, "Work-Precision Diagram for $(prob_name)",
            fontsize = 24, tellwidth = false, font = :bold)

        fig
    end

    return fig
end
```

```
plot_collective_benchmark (generic function with 1 method)
```





# Benchmarks

We here run benchmarks for each of the 23 models.

### Problem 1 (Generalized Rosenbrock function)

```julia
benchmark_problem!("Generalized Rosenbrock function")
```

```
[Info] Solver Default PolyAlg. returned retcode Success with an residual no
rm = 0.0.
[Info] Solver Newton Raphson returned retcode Success with an residual norm
 = 0.0.
[Info] Solver NR (HagerZhang) returned retcode Success with an residual nor
m = 7.161240489494958e-9.
[Info] Solver NR (MoreThuente) returned retcode Success with an residual no
rm = 9.462239880519974e-9.
[Info] Solver NR (BackTracking) returned retcode Success with an residual n
orm = 1.554312234475219e-14.
[Info] Solver Trust Region returned retcode Success with an residual norm =
 1.9984014443252818e-14.
[Info] Solver TR (NLsolve Update) returned retcode Success with an residual
 norm = 0.0.
[Info] Solver TR (Nocedal Wright) returned retcode Success with an residual
 norm = 4.905956751954932e-9.
[Info] Solver TR (Hei) returned retcode Success with an residual norm = 1.1
102230246251565e-15.
[Info] Solver TR (Yuan) returned retcode Success with an residual norm = 0.
0.
[Info] Solver TR (Bastin) returned retcode Success with an residual norm = 
1.1102230246251565e-15.
[Info] Solver TR (Fan) returned retcode Success with an residual norm = 4.4
40892098500626e-15.
[Info] Solver Levenberg-Marquardt returned retcode Success with an residual
 norm = 5.613462694675775e-9.
[Info] Solver LM with Cholesky returned retcode Success with an residual no
rm = 5.613456810493744e-9.
[Info] Solver LM (α_geodesic=0.5) returned retcode Success with an residual
 norm = 1.3598844272877386e-10.
[Info] Solver LM (α_geodesic=0.5) Chol. returned retcode Success with an re
sidual norm = 1.359913293086379e-10.
[Info] Solver LM (no Accln.) returned retcode Success with an residual norm
 = 1.4369949674630789e-10.
[Info] Solver LM (no Accln.) Chol. returned retcode Success with an residua
l norm = 1.4369949674630789e-10.
[Warn] Solver Pseudo Transient had a very large residual (norm = 2.63808362
8039608e10).
[Warn] Solver Powell [MINPACK] had a very large residual (norm = 4.39999999
99999995).
[Warn] Solver LM [MINPACK] had a very large residual (norm = 0.000852391008
632214).
[Warn] Solver NR [NLsolve.jl] had a very large residual (norm = 1.813491901
0169324e72).
[Info] Solver TR [NLsolve.jl] returned retcode Success with an residual nor
m = 4.36956026916846e-10.
[Warn] Solver NR [Sundials] had a very large residual (norm = 3.83838631427
93607e6).
[Info] Solver NR LineSearch [Sundials] returned retcode Success with an res
idual norm = 9.992007221626409e-15.
```


![](figures/nonlinear_solver_23_tests_6_1.png)



### Problem 2 (Powell singular function)

```julia
benchmark_problem!("Powell singular function")
```

```
[Info] Solver Default PolyAlg. returned retcode Success with an residual no
rm = 2.945100572117028e-9.
[Info] Solver Newton Raphson returned retcode Success with an residual norm
 = 2.945100572117028e-9.
[Info] Solver NR (HagerZhang) returned retcode Success with an residual nor
m = 2.945100572117028e-9.
[Info] Solver NR (MoreThuente) returned retcode Success with an residual no
rm = 2.945100572117028e-9.
[Info] Solver NR (BackTracking) returned retcode Success with an residual n
orm = 2.945100572117028e-9.
[Info] Solver Trust Region returned retcode Success with an residual norm =
 2.945100572117029e-9.
[Info] Solver TR (NLsolve Update) returned retcode Success with an residual
 norm = 2.945100572117029e-9.
[Info] Solver TR (Nocedal Wright) returned retcode Success with an residual
 norm = 3.0614531182712135e-9.
[Info] Solver TR (Hei) returned retcode Success with an residual norm = 3.3
999583802568774e-9.
[Info] Solver TR (Yuan) returned retcode Success with an residual norm = 3.
3629077087338593e-9.
[Info] Solver TR (Bastin) returned retcode Success with an residual norm = 
4.567445916311751e-9.
[Info] Solver TR (Fan) returned retcode Success with an residual norm = 3.0
37677075636042e-9.
[Info] Solver Levenberg-Marquardt returned retcode Success with an residual
 norm = 7.887593900975011e-9.
[Info] Solver LM with Cholesky returned retcode Success with an residual no
rm = 7.887593866725585e-9.
[Info] Solver LM (α_geodesic=0.5) returned retcode Success with an residual
 norm = 9.888757034011156e-9.
[Info] Solver LM (α_geodesic=0.5) Chol. returned retcode Success with an re
sidual norm = 9.888757023494699e-9.
[Info] Solver LM (no Accln.) returned retcode Success with an residual norm
 = 5.00414635180306e-9.
[Info] Solver LM (no Accln.) Chol. returned retcode Success with an residua
l norm = 5.004146355111214e-9.
[Info] Solver Pseudo Transient returned retcode Success with an residual no
rm = 2.9904543725837263e-9.
[Info] Solver Powell [MINPACK] returned retcode Success with an residual no
rm = 2.112388311092462e-35.
[Info] Solver LM [MINPACK] returned retcode Success with an residual norm =
 2.052303855981701e-20.
[Info] Solver NR [NLsolve.jl] returned retcode Success with an residual nor
m = 2.9451005722314578e-9.
[Info] Solver TR [NLsolve.jl] returned retcode Success with an residual nor
m = 2.9451005722314578e-9.
[Info] Solver NR [Sundials] returned retcode Success with an residual norm 
= 2.9470866826953975e-9.
[Info] Solver NR LineSearch [Sundials] returned retcode Success with an res
idual norm = 2.9470866826953975e-9.
```


![](figures/nonlinear_solver_23_tests_7_1.png)



### Problem 3 (Powell badly scaled function)

```julia
benchmark_problem!("Powell badly scaled function")
```

```
[Info] Solver Default PolyAlg. returned retcode Success with an residual no
rm = 1.5733414571172943e-11.
[Info] Solver Newton Raphson returned retcode Success with an residual norm
 = 1.5733414571172943e-11.
[Info] Solver NR (HagerZhang) returned retcode Success with an residual nor
m = 6.235634453233274e-9.
[Info] Solver NR (MoreThuente) returned retcode Success with an residual no
rm = 8.11542533174503e-9.
[Info] Solver NR (BackTracking) returned retcode Success with an residual n
orm = 6.226019699795415e-12.
[Info] Solver Trust Region returned retcode Success with an residual norm =
 1.3630097051020584e-11.
[Info] Solver TR (NLsolve Update) returned retcode Success with an residual
 norm = 1.3630097051020584e-11.
[Info] Solver TR (Nocedal Wright) returned retcode Success with an residual
 norm = 3.1642466424841587e-12.
[Info] Solver TR (Hei) returned retcode Success with an residual norm = 6.3
95994844865527e-13.
[Info] Solver TR (Yuan) returned retcode Success with an residual norm = 2.
741740168232809e-11.
[Info] Solver TR (Bastin) returned retcode Success with an residual norm = 
1.3252288155740644e-11.
[Info] Solver TR (Fan) returned retcode Success with an residual norm = 1.3
488543615380877e-11.
[Info] Solver Levenberg-Marquardt returned retcode Success with an residual
 norm = 4.4873949001100755e-10.
[Info] Solver LM with Cholesky returned retcode Success with an residual no
rm = 4.4874393090310605e-10.
[Info] Solver LM (α_geodesic=0.5) returned retcode Success with an residual
 norm = 2.687781108789977e-10.
[Info] Solver LM (α_geodesic=0.5) Chol. returned retcode Success with an re
sidual norm = 2.687672306933564e-10.
[Info] Solver LM (no Accln.) returned retcode Success with an residual norm
 = 3.112532453997119e-11.
[Info] Solver LM (no Accln.) Chol. returned retcode Success with an residua
l norm = 3.112532453997119e-11.
[Info] Solver Pseudo Transient returned retcode Success with an residual no
rm = 1.5247237916682366e-9.
[Info] Solver Powell [MINPACK] returned retcode Success with an residual no
rm = 1.7124214268804394e-9.
[Info] Solver LM [MINPACK] returned retcode Success with an residual norm =
 0.0.
[Info] Solver NR [NLsolve.jl] returned retcode Success with an residual nor
m = 1.5733192526568018e-11.
[Info] Solver TR [NLsolve.jl] returned retcode Success with an residual nor
m = 7.051692563209144e-12.
[Info] Solver NR [Sundials] returned retcode Success with an residual norm 
= 1.5767498418028936e-11.
[Info] Solver NR LineSearch [Sundials] returned retcode Success with an res
idual norm = 6.249223361010081e-12.
```


![](figures/nonlinear_solver_23_tests_8_1.png)



### Problem 4 (Wood function)

```julia
benchmark_problem!("Wood function")
```

```
[Info] Solver Default PolyAlg. returned retcode Success with an residual no
rm = 4.884981308350689e-14.
[Info] Solver Newton Raphson returned retcode Success with an residual norm
 = 4.884981308350689e-14.
[Info] Solver NR (HagerZhang) returned retcode Success with an residual nor
m = 9.746905504925962e-9.
[Info] Solver NR (MoreThuente) returned retcode Success with an residual no
rm = 8.272279083954004e-9.
[Info] Solver NR (BackTracking) returned retcode Success with an residual n
orm = 2.327027459614328e-13.
[Info] Solver Trust Region returned retcode Success with an residual norm =
 8.892753200484549e-11.
[Info] Solver TR (NLsolve Update) returned retcode Success with an residual
 norm = 2.156082867799114e-9.
[Info] Solver TR (Nocedal Wright) returned retcode Success with an residual
 norm = 3.219646771412954e-14.
[Info] Solver TR (Hei) returned retcode Success with an residual norm = 1.6
181267437076485e-10.
[Info] Solver TR (Yuan) returned retcode Success with an residual norm = 7.
991607375856802e-12.
[Info] Solver TR (Bastin) returned retcode Success with an residual norm = 
5.7206239745255516e-11.
[Info] Solver TR (Fan) returned retcode Success with an residual norm = 2.5
66391543723512e-12.
[Info] Solver Levenberg-Marquardt returned retcode Success with an residual
 norm = 5.511275658065529e-9.
[Info] Solver LM with Cholesky returned retcode Success with an residual no
rm = 5.511484157949553e-9.
[Info] Solver LM (α_geodesic=0.5) returned retcode Success with an residual
 norm = 5.511275658065529e-9.
[Info] Solver LM (α_geodesic=0.5) Chol. returned retcode Success with an re
sidual norm = 5.511484157949553e-9.
[Info] Solver LM (no Accln.) returned retcode Success with an residual norm
 = 4.594769009713673e-11.
[Info] Solver LM (no Accln.) Chol. returned retcode Success with an residua
l norm = 4.5968340245394756e-11.
[Info] Solver Pseudo Transient returned retcode Success with an residual no
rm = 1.4233059175694507e-13.
[Info] Solver Powell [MINPACK] returned retcode Success with an residual no
rm = 3.374256429822253e-11.
[Info] Solver LM [MINPACK] returned retcode Success with an residual norm =
 2.375877272697835e-14.
[Info] Solver NR [NLsolve.jl] returned retcode Success with an residual nor
m = 4.241051954068098e-14.
[Info] Solver TR [NLsolve.jl] returned retcode Success with an residual nor
m = 1.1522571785604896e-10.
[Info] Solver NR [Sundials] returned retcode Success with an residual norm 
= 1.829647544582258e-13.
[Info] Solver NR LineSearch [Sundials] returned retcode Success with an res
idual norm = 4.951594689828198e-13.
```


![](figures/nonlinear_solver_23_tests_9_1.png)



### Problem 5 (Helical valley function)

```julia
benchmark_problem!("Helical valley function")
```

```
[Info] Solver Default PolyAlg. returned retcode Success with an residual no
rm = 1.145684605114055e-14.
[Info] Solver Newton Raphson returned retcode Success with an residual norm
 = 1.145684605114055e-14.
[Info] Solver NR (HagerZhang) returned retcode Success with an residual nor
m = 9.571892167770102e-9.
[Info] Solver NR (MoreThuente) returned retcode Success with an residual no
rm = 9.361802444374234e-9.
[Info] Solver NR (BackTracking) returned retcode Success with an residual n
orm = 3.62004078339879e-11.
[Info] Solver Trust Region returned retcode Success with an residual norm =
 1.0050953050392779e-9.
[Info] Solver TR (NLsolve Update) returned retcode Success with an residual
 norm = 1.0050953050392779e-9.
[Info] Solver TR (Nocedal Wright) returned retcode Success with an residual
 norm = 3.1587597833503508e-12.
[Info] Solver TR (Hei) returned retcode Success with an residual norm = 4.7
675109801107367e-14.
[Info] Solver TR (Yuan) returned retcode Success with an residual norm = 4.
49358894017872e-9.
[Info] Solver TR (Bastin) returned retcode Success with an residual norm = 
4.272320322235155e-13.
[Info] Solver TR (Fan) returned retcode Success with an residual norm = 4.5
65581081375626e-12.
[Info] Solver Levenberg-Marquardt returned retcode Success with an residual
 norm = 1.2944894081552981e-11.
[Info] Solver LM with Cholesky returned retcode Success with an residual no
rm = 1.2944894080968992e-11.
[Info] Solver LM (α_geodesic=0.5) returned retcode Success with an residual
 norm = 1.0641488059557103e-9.
[Info] Solver LM (α_geodesic=0.5) Chol. returned retcode Success with an re
sidual norm = 1.0641488059518986e-9.
[Info] Solver LM (no Accln.) returned retcode Success with an residual norm
 = 9.266229008643821e-9.
[Info] Solver LM (no Accln.) Chol. returned retcode Success with an residua
l norm = 9.266229008689984e-9.
[Info] Solver Pseudo Transient returned retcode Success with an residual no
rm = 4.539462534003996e-14.
[Info] Solver Powell [MINPACK] returned retcode Success with an residual no
rm = 2.565741632453209e-13.
[Info] Solver LM [MINPACK] returned retcode Success with an residual norm =
 7.418578548726161e-16.
[Info] Solver NR [NLsolve.jl] returned retcode Success with an residual nor
m = 1.146398379185431e-14.
[Info] Solver TR [NLsolve.jl] returned retcode Success with an residual nor
m = 1.1102230246251565e-14.
[Info] Solver NR [Sundials] returned retcode Success with an residual norm 
= 1.1459236707701688e-14.
[Info] Solver NR LineSearch [Sundials] returned retcode Success with an res
idual norm = 3.619962451002043e-11.
```


![](figures/nonlinear_solver_23_tests_10_1.png)



### Problem 6 (Watson function)

```julia
benchmark_problem!("Watson function")
```

```
[Info] Solver Default PolyAlg. returned retcode Success with an residual no
rm = 4.2077452633293433e-13.
[Info] Solver Newton Raphson returned retcode Success with an residual norm
 = 4.2077452633293433e-13.
[Info] Solver NR (HagerZhang) returned retcode Success with an residual nor
m = 9.32197019576364e-9.
[Info] Solver NR (MoreThuente) returned retcode Success with an residual no
rm = 8.76844874486693e-9.
[Info] Solver NR (BackTracking) returned retcode Success with an residual n
orm = 8.439615672983791e-11.
[Info] Solver Trust Region returned retcode Success with an residual norm =
 1.0547118733938987e-14.
[Info] Solver TR (NLsolve Update) returned retcode Success with an residual
 norm = 1.0547118733938987e-14.
[Info] Solver TR (Nocedal Wright) returned retcode Success with an residual
 norm = 1.2156942119645464e-13.
[Info] Solver TR (Hei) returned retcode Success with an residual norm = 4.8
80540416252188e-13.
[Info] Solver TR (Yuan) returned retcode Success with an residual norm = 3.
219646771412954e-15.
[Info] Solver TR (Bastin) returned retcode Success with an residual norm = 
2.1094237467877974e-15.
[Info] Solver TR (Fan) returned retcode Success with an residual norm = 6.9
863004270587226e-12.
[Info] Solver Levenberg-Marquardt returned retcode Success with an residual
 norm = 5.692691873449007e-10.
[Info] Solver LM with Cholesky returned retcode Success with an residual no
rm = 5.693838733833445e-10.
[Info] Solver LM (α_geodesic=0.5) returned retcode Success with an residual
 norm = 4.2001624400711535e-11.
[Info] Solver LM (α_geodesic=0.5) Chol. returned retcode Success with an re
sidual norm = 4.193045910483306e-11.
[Info] Solver LM (no Accln.) returned retcode Success with an residual norm
 = 9.953426971520685e-11.
[Info] Solver LM (no Accln.) Chol. returned retcode Success with an residua
l norm = 9.953426971520685e-11.
[Info] Solver Pseudo Transient returned retcode Success with an residual no
rm = 5.898654675817738e-9.
[Info] Solver Powell [MINPACK] returned retcode Success with an residual no
rm = 2.2196688931330755e-12.
[Info] Solver LM [MINPACK] returned retcode Success with an residual norm =
 3.219646771412954e-15.
[Info] Solver NR [NLsolve.jl] returned retcode Success with an residual nor
m = 4.2077452633293433e-13.
[Info] Solver TR [NLsolve.jl] returned retcode Success with an residual nor
m = 7.24632798210223e-10.
[Info] Solver NR [Sundials] returned retcode Success with an residual norm 
= 4.107825191113079e-15.
[Info] Solver NR LineSearch [Sundials] returned retcode Success with an res
idual norm = 4.107825191113079e-15.
```


![](figures/nonlinear_solver_23_tests_11_1.png)



### Problem 7 (Chebyquad function)

```julia
benchmark_problem!("Chebyquad function")
```

```
[Info] Solver Default PolyAlg. returned retcode Success with an residual no
rm = 3.685329819091976e-12.
[Info] Solver Newton Raphson returned retcode Success with an residual norm
 = 3.685329819091976e-12.
[Info] Solver NR (HagerZhang) returned retcode Success with an residual nor
m = 6.427286480814587e-9.
[Info] Solver NR (MoreThuente) returned retcode Success with an residual no
rm = 7.237587085207053e-9.
[Info] Solver NR (BackTracking) returned retcode Success with an residual n
orm = 1.9505604353931005e-9.
[Info] Solver Trust Region returned retcode Success with an residual norm =
 1.6653345369377348e-16.
[Info] Solver TR (NLsolve Update) returned retcode Success with an residual
 norm = 1.6653345369377348e-16.
[Info] Solver TR (Nocedal Wright) returned retcode Success with an residual
 norm = 3.497202527569243e-15.
[Info] Solver TR (Hei) returned retcode Success with an residual norm = 2.3
48121697082206e-14.
[Info] Solver TR (Yuan) returned retcode Success with an residual norm = 2.
39419595260415e-13.
[Info] Solver TR (Bastin) returned retcode Success with an residual norm = 
9.183012850133565e-9.
[Info] Solver TR (Fan) returned retcode Success with an residual norm = 5.0
51514762044462e-15.
[Info] Solver Levenberg-Marquardt returned retcode Success with an residual
 norm = 6.712307820677665e-9.
[Info] Solver LM with Cholesky returned retcode Success with an residual no
rm = 6.712307765166514e-9.
[Info] Solver LM (α_geodesic=0.5) returned retcode Success with an residual
 norm = 6.500716631663295e-11.
[Info] Solver LM (α_geodesic=0.5) Chol. returned retcode Success with an re
sidual norm = 6.500056048963643e-11.
[Info] Solver LM (no Accln.) returned retcode Success with an residual norm
 = 2.0931367750165464e-11.
[Info] Solver LM (no Accln.) Chol. returned retcode Success with an residua
l norm = 2.0931367750165464e-11.
[Info] Solver Pseudo Transient returned retcode Success with an residual no
rm = 1.0070833056374795e-11.
[Info] Solver Powell [MINPACK] returned retcode Success with an residual no
rm = 1.6653345369377348e-16.
[Info] Solver LM [MINPACK] returned retcode Success with an residual norm =
 5.551115123125783e-17.
[Info] Solver NR [NLsolve.jl] returned retcode Success with an residual nor
m = 3.685329819091976e-12.
[Info] Solver TR [NLsolve.jl] returned retcode Success with an residual nor
m = 9.43689570931383e-16.
[Info] Solver NR [Sundials] returned retcode Success with an residual norm 
= 3.7223002458119936e-12.
[Info] Solver NR LineSearch [Sundials] returned retcode Success with an res
idual norm = 4.052314039881821e-15.
```


![](figures/nonlinear_solver_23_tests_12_1.png)



### Problem 8 (Brown almost linear function)

```julia
benchmark_problem!("Brown almost linear function")
```

```
[Info] Solver Default PolyAlg. returned retcode Success with an residual no
rm = 9.544809387307396e-12.
[Info] Solver Newton Raphson returned retcode Success with an residual norm
 = 9.544809387307396e-12.
[Info] Solver NR (HagerZhang) returned retcode Success with an residual nor
m = 6.281532738405815e-9.
[Info] Solver NR (MoreThuente) returned retcode Success with an residual no
rm = 9.866944594705274e-9.
[Info] Solver NR (BackTracking) returned retcode Success with an residual n
orm = 3.1521896204367295e-11.
[Info] Solver Trust Region returned retcode Success with an residual norm =
 1.8023690318003105e-9.
[Info] Solver TR (NLsolve Update) returned retcode Success with an residual
 norm = 1.8023690318003105e-9.
[Info] Solver TR (Nocedal Wright) returned retcode Success with an residual
 norm = 1.1879386363489175e-14.
[Info] Solver TR (Hei) returned retcode Success with an residual norm = 2.2
481205785851444e-10.
[Warn] Solver TR (Yuan) had a very large residual (norm = 5.5).
[Info] Solver TR (Bastin) returned retcode Success with an residual norm = 
5.700991012602685e-9.
[Info] Solver TR (Fan) returned retcode Success with an residual norm = 1.8
889823039103248e-10.
[Info] Solver Levenberg-Marquardt returned retcode Success with an residual
 norm = 1.4030865358449773e-10.
[Info] Solver LM with Cholesky returned retcode Success with an residual no
rm = 1.4029444272978253e-10.
[Info] Solver LM (α_geodesic=0.5) returned retcode Success with an residual
 norm = 3.0260240979629316e-9.
[Info] Solver LM (α_geodesic=0.5) Chol. returned retcode Success with an re
sidual norm = 3.026058514876695e-9.
[Info] Solver LM (no Accln.) returned retcode Success with an residual norm
 = 7.025180437381096e-11.
[Info] Solver LM (no Accln.) Chol. returned retcode Success with an residua
l norm = 7.025280357453312e-11.
[Warn] Solver Pseudo Transient had a very large residual (norm = 1.35899023
74321883e19).
[Info] Solver Powell [MINPACK] returned retcode Success with an residual no
rm = 6.106226635438361e-15.
[Warn] Solver LM [MINPACK] had a very large residual (norm = 1.000000000050
5507).
[Info] Solver NR [NLsolve.jl] returned retcode Success with an residual nor
m = 9.546030632634483e-12.
[Info] Solver TR [NLsolve.jl] returned retcode Success with an residual nor
m = 3.3823295275681176e-9.
[Info] Solver NR [Sundials] returned retcode Success with an residual norm 
= 3.0393909611348136e-11.
[Info] Solver NR LineSearch [Sundials] returned retcode Success with an res
idual norm = 7.4291431895190385e-9.
```


![](figures/nonlinear_solver_23_tests_13_1.png)



### Problem 9 (Discrete boundary value function)

```julia
benchmark_problem!("Discrete boundary value function")
```

```
[Info] Solver Default PolyAlg. returned retcode Success with an residual no
rm = 2.7755575615628914e-16.
[Info] Solver Newton Raphson returned retcode Success with an residual norm
 = 2.7755575615628914e-16.
[Info] Solver NR (HagerZhang) returned retcode Success with an residual nor
m = 2.7755575615628914e-16.
[Info] Solver NR (MoreThuente) returned retcode Success with an residual no
rm = 2.7755575615628914e-16.
[Info] Solver NR (BackTracking) returned retcode Success with an residual n
orm = 2.7755575615628914e-16.
[Info] Solver Trust Region returned retcode Success with an residual norm =
 3.0531133177191805e-16.
[Info] Solver TR (NLsolve Update) returned retcode Success with an residual
 norm = 3.0531133177191805e-16.
[Info] Solver TR (Nocedal Wright) returned retcode Success with an residual
 norm = 7.315323347079072e-11.
[Info] Solver TR (Hei) returned retcode Success with an residual norm = 3.0
531133177191805e-16.
[Info] Solver TR (Yuan) returned retcode Success with an residual norm = 4.
5615178301261494e-12.
[Info] Solver TR (Bastin) returned retcode Success with an residual norm = 
3.0531133177191805e-16.
[Info] Solver TR (Fan) returned retcode Success with an residual norm = 9.7
88298116486516e-9.
[Info] Solver Levenberg-Marquardt returned retcode Success with an residual
 norm = 9.328525341079086e-9.
[Info] Solver LM with Cholesky returned retcode Success with an residual no
rm = 9.328519068318997e-9.
[Info] Solver LM (α_geodesic=0.5) returned retcode Success with an residual
 norm = 9.328525341079086e-9.
[Info] Solver LM (α_geodesic=0.5) Chol. returned retcode Success with an re
sidual norm = 9.328519068318997e-9.
[Info] Solver LM (no Accln.) returned retcode Success with an residual norm
 = 9.166054304454718e-9.
[Info] Solver LM (no Accln.) Chol. returned retcode Success with an residua
l norm = 9.166054304454718e-9.
[Info] Solver Pseudo Transient returned retcode Success with an residual no
rm = 4.091729732813576e-11.
[Info] Solver Powell [MINPACK] returned retcode Success with an residual no
rm = 1.582067810090848e-15.
[Info] Solver LM [MINPACK] returned retcode Success with an residual norm =
 1.3877787807814457e-17.
[Info] Solver NR [NLsolve.jl] returned retcode Success with an residual nor
m = 3.0531133177191805e-16.
[Info] Solver TR [NLsolve.jl] returned retcode Success with an residual nor
m = 3.0531133177191805e-16.
[Info] Solver NR [Sundials] returned retcode Success with an residual norm 
= 4.996003610813204e-16.
[Info] Solver NR LineSearch [Sundials] returned retcode Success with an res
idual norm = 4.996003610813204e-16.
```


![](figures/nonlinear_solver_23_tests_14_1.png)



### Problem 10 (Discrete integral equation function)

```julia
benchmark_problem!("Discrete integral equation function")
```

```
[Info] Solver Default PolyAlg. returned retcode Success with an residual no
rm = 1.304512053934559e-15.
[Info] Solver Newton Raphson returned retcode Success with an residual norm
 = 1.304512053934559e-15.
[Info] Solver NR (HagerZhang) returned retcode Success with an residual nor
m = 1.304512053934559e-15.
[Info] Solver NR (MoreThuente) returned retcode Success with an residual no
rm = 1.304512053934559e-15.
[Info] Solver NR (BackTracking) returned retcode Success with an residual n
orm = 1.304512053934559e-15.
[Info] Solver Trust Region returned retcode Success with an residual norm =
 1.304512053934559e-15.
[Info] Solver TR (NLsolve Update) returned retcode Success with an residual
 norm = 1.304512053934559e-15.
[Info] Solver TR (Nocedal Wright) returned retcode Success with an residual
 norm = 2.389107800482293e-10.
[Info] Solver TR (Hei) returned retcode Success with an residual norm = 1.3
04512053934559e-15.
[Info] Solver TR (Yuan) returned retcode Success with an residual norm = 1.
304512053934559e-15.
[Info] Solver TR (Bastin) returned retcode Success with an residual norm = 
1.304512053934559e-15.
[Info] Solver TR (Fan) returned retcode Success with an residual norm = 4.7
18447854656915e-16.
[Info] Solver Levenberg-Marquardt returned retcode Success with an residual
 norm = 8.828827668949657e-10.
[Info] Solver LM with Cholesky returned retcode Success with an residual no
rm = 8.828898723223233e-10.
[Info] Solver LM (α_geodesic=0.5) returned retcode Success with an residual
 norm = 8.828827668949657e-10.
[Info] Solver LM (α_geodesic=0.5) Chol. returned retcode Success with an re
sidual norm = 8.828898723223233e-10.
[Info] Solver LM (no Accln.) returned retcode Success with an residual norm
 = 8.640628212930324e-10.
[Info] Solver LM (no Accln.) Chol. returned retcode Success with an residua
l norm = 8.640628212930324e-10.
[Info] Solver Pseudo Transient returned retcode Success with an residual no
rm = 7.702256749064773e-10.
[Info] Solver Powell [MINPACK] returned retcode Success with an residual no
rm = 4.1661118999059e-14.
[Info] Solver LM [MINPACK] returned retcode Success with an residual norm =
 1.3877787807814457e-17.
[Info] Solver NR [NLsolve.jl] returned retcode Success with an residual nor
m = 1.304512053934559e-15.
[Info] Solver TR [NLsolve.jl] returned retcode Success with an residual nor
m = 1.304512053934559e-15.
[Info] Solver NR [Sundials] returned retcode Success with an residual norm 
= 1.0130785099704553e-15.
[Info] Solver NR LineSearch [Sundials] returned retcode Success with an res
idual norm = 1.0130785099704553e-15.
```


![](figures/nonlinear_solver_23_tests_15_1.png)



### Problem 11 (Trigonometric function)

```julia
benchmark_problem!("Trigonometric function")
```

```
[Info] Solver Default PolyAlg. returned retcode Success with an residual no
rm = 6.942141306254257e-12.
[Info] Solver Newton Raphson returned retcode Success with an residual norm
 = 6.942141306254257e-12.
[Warn] Solver NR (HagerZhang) threw an error: LineSearches.LineSearchExcept
ion{Float64}("Initial step length must exceed machine epsilon.", 1.33754141
42275583e-16).
[Info] Solver NR (MoreThuente) returned retcode Success with an residual no
rm = 6.442048269827971e-9.
[Info] Solver NR (BackTracking) returned retcode Success with an residual n
orm = 7.077671781985373e-15.
[Warn] Solver Trust Region had a very large residual (norm = 0.004295416666
940222).
[Warn] Solver TR (NLsolve Update) had a very large residual (norm = 0.00429
5416776595742).
[Warn] Solver TR (Nocedal Wright) had a very large residual (norm = 0.00429
5416997356971).
[Warn] Solver TR (Hei) had a very large residual (norm = 0.0042954168276728
85).
[Warn] Solver TR (Yuan) had a very large residual (norm = 0.004295416900885
0435).
[Warn] Solver TR (Bastin) had a very large residual (norm = 0.0042954168006
39565).
[Warn] Solver TR (Fan) had a very large residual (norm = 0.0042954164754834
13).
[Warn] Solver Levenberg-Marquardt threw an error: ArgumentError("cannot set
 off-diagonal entry (2, 1) to a nonzero value (NaN)").
[Warn] Solver LM with Cholesky threw an error: ArgumentError("cannot set of
f-diagonal entry (2, 1) to a nonzero value (NaN)").
[Warn] Solver LM (α_geodesic=0.5) threw an error: ArgumentError("cannot set
 off-diagonal entry (2, 1) to a nonzero value (NaN)").
[Warn] Solver LM (α_geodesic=0.5) Chol. threw an error: ArgumentError("cann
ot set off-diagonal entry (2, 1) to a nonzero value (NaN)").
[Warn] Solver LM (no Accln.) threw an error: ArgumentError("cannot set off-
diagonal entry (2, 1) to a nonzero value (NaN)").
[Warn] Solver LM (no Accln.) Chol. threw an error: ArgumentError("cannot se
t off-diagonal entry (2, 1) to a nonzero value (NaN)").
[Warn] Solver Pseudo Transient had a very large residual (norm = 31.0772041
8891476).
[Warn] Solver Powell [MINPACK] had a very large residual (norm = 0.00440555
5421797214).
[Warn] Solver LM [MINPACK] had a very large residual (norm = 0.004295514477
982321).
[Info] Solver NR [NLsolve.jl] returned retcode Success with an residual nor
m = 6.938394303546147e-12.
[Info] Solver TR [NLsolve.jl] returned retcode Success with an residual nor
m = 1.2043231689684575e-10.
[Info] Solver NR [Sundials] returned retcode Success with an residual norm 
= 6.954242737222671e-12.
[Info] Solver NR LineSearch [Sundials] returned retcode Success with an res
idual norm = 4.210128079495945e-11.
```


![](figures/nonlinear_solver_23_tests_16_1.png)



### Problem 12 (Variably dimensioned function)

```julia
benchmark_problem!("Variably dimensioned function")
```

```
[Info] Solver Default PolyAlg. returned retcode Success with an residual no
rm = 1.3234968676556491e-12.
[Info] Solver Newton Raphson returned retcode Success with an residual norm
 = 1.3234968676556491e-12.
[Info] Solver NR (HagerZhang) returned retcode Success with an residual nor
m = 1.3234968676556491e-12.
[Info] Solver NR (MoreThuente) returned retcode Success with an residual no
rm = 1.3234968676556491e-12.
[Info] Solver NR (BackTracking) returned retcode Success with an residual n
orm = 1.3234968676556491e-12.
[Info] Solver Trust Region returned retcode Success with an residual norm =
 1.3234968676556491e-12.
[Info] Solver TR (NLsolve Update) returned retcode Success with an residual
 norm = 1.3234968676556491e-12.
[Info] Solver TR (Nocedal Wright) returned retcode Success with an residual
 norm = 1.3234968676556491e-12.
[Info] Solver TR (Hei) returned retcode Success with an residual norm = 1.3
234968676556491e-12.
[Info] Solver TR (Yuan) returned retcode Success with an residual norm = 1.
3234968676556491e-12.
[Info] Solver TR (Bastin) returned retcode Success with an residual norm = 
1.3234968676556491e-12.
[Info] Solver TR (Fan) returned retcode Success with an residual norm = 1.3
234968676556491e-12.
[Info] Solver Levenberg-Marquardt returned retcode Success with an residual
 norm = 5.197098307263559e-11.
[Info] Solver LM with Cholesky returned retcode Success with an residual no
rm = 5.2210791245954624e-11.
[Info] Solver LM (α_geodesic=0.5) returned retcode Success with an residual
 norm = 8.205796042659586e-10.
[Info] Solver LM (α_geodesic=0.5) Chol. returned retcode Success with an re
sidual norm = 8.180903732224465e-10.
[Info] Solver LM (no Accln.) returned retcode Success with an residual norm
 = 5.9344907876734965e-9.
[Info] Solver LM (no Accln.) Chol. returned retcode Success with an residua
l norm = 5.934479574420948e-9.
[Info] Solver Pseudo Transient returned retcode Success with an residual no
rm = 1.3234968676556491e-12.
[Info] Solver Powell [MINPACK] returned retcode Success with an residual no
rm = 5.636824340626845e-12.
[Info] Solver LM [MINPACK] returned retcode Success with an residual norm =
 0.0.
[Info] Solver NR [NLsolve.jl] returned retcode Success with an residual nor
m = 2.868483228724017e-12.
[Info] Solver TR [NLsolve.jl] returned retcode Success with an residual nor
m = 2.868483228724017e-12.
[Info] Solver NR [Sundials] returned retcode Success with an residual norm 
= 1.3057332992616466e-12.
[Info] Solver NR LineSearch [Sundials] returned retcode Success with an res
idual norm = 1.3057332992616466e-12.
```


![](figures/nonlinear_solver_23_tests_17_1.png)



### Problem 13 (Broyden tridiagonal function)

```julia
benchmark_problem!("Broyden tridiagonal function")
```

```
[Info] Solver Default PolyAlg. returned retcode Success with an residual no
rm = 7.54840412398039e-10.
[Info] Solver Newton Raphson returned retcode Success with an residual norm
 = 7.54840412398039e-10.
[Info] Solver NR (HagerZhang) returned retcode Success with an residual nor
m = 7.54840412398039e-10.
[Info] Solver NR (MoreThuente) returned retcode Success with an residual no
rm = 7.54840412398039e-10.
[Info] Solver NR (BackTracking) returned retcode Success with an residual n
orm = 7.54840412398039e-10.
[Info] Solver Trust Region returned retcode Success with an residual norm =
 7.548405234203415e-10.
[Info] Solver TR (NLsolve Update) returned retcode Success with an residual
 norm = 7.548405234203415e-10.
[Info] Solver TR (Nocedal Wright) returned retcode Success with an residual
 norm = 1.8208767826877192e-12.
[Info] Solver TR (Hei) returned retcode Success with an residual norm = 7.5
48405234203415e-10.
[Info] Solver TR (Yuan) returned retcode Success with an residual norm = 7.
548405234203415e-10.
[Info] Solver TR (Bastin) returned retcode Success with an residual norm = 
7.548405234203415e-10.
[Info] Solver TR (Fan) returned retcode Success with an residual norm = 9.4
38005932338456e-13.
[Info] Solver Levenberg-Marquardt returned retcode Success with an residual
 norm = 2.720891512097978e-9.
[Info] Solver LM with Cholesky returned retcode Success with an residual no
rm = 2.720909275666372e-9.
[Info] Solver LM (α_geodesic=0.5) returned retcode Success with an residual
 norm = 2.720891512097978e-9.
[Info] Solver LM (α_geodesic=0.5) Chol. returned retcode Success with an re
sidual norm = 2.720909275666372e-9.
[Info] Solver LM (no Accln.) returned retcode Success with an residual norm
 = 3.778735546688949e-9.
[Info] Solver LM (no Accln.) Chol. returned retcode Success with an residua
l norm = 3.778735546688949e-9.
[Info] Solver Pseudo Transient returned retcode Success with an residual no
rm = 2.12066397775601e-9.
[Info] Solver Powell [MINPACK] returned retcode Success with an residual no
rm = 2.377050778434864e-10.
[Info] Solver LM [MINPACK] returned retcode Success with an residual norm =
 8.881784197001252e-16.
[Info] Solver NR [NLsolve.jl] returned retcode Success with an residual nor
m = 7.548405234203415e-10.
[Info] Solver TR [NLsolve.jl] returned retcode Success with an residual nor
m = 7.548405234203415e-10.
[Info] Solver NR [Sundials] returned retcode Success with an residual norm 
= 7.556142378462027e-10.
[Info] Solver NR LineSearch [Sundials] returned retcode Success with an res
idual norm = 7.556142378462027e-10.
```


![](figures/nonlinear_solver_23_tests_18_1.png)



### Problem 14 (Broyden banded function)

```julia
benchmark_problem!("Broyden banded function")
```

```
[Info] Solver Default PolyAlg. returned retcode Success with an residual no
rm = 9.359466091041213e-9.
[Info] Solver Newton Raphson returned retcode Success with an residual norm
 = 9.359466091041213e-9.
[Info] Solver NR (HagerZhang) returned retcode Success with an residual nor
m = 9.359466091041213e-9.
[Info] Solver NR (MoreThuente) returned retcode Success with an residual no
rm = 9.359466091041213e-9.
[Info] Solver NR (BackTracking) returned retcode Success with an residual n
orm = 9.359466091041213e-9.
[Info] Solver Trust Region returned retcode Success with an residual norm =
 9.359466091041213e-9.
[Info] Solver TR (NLsolve Update) returned retcode Success with an residual
 norm = 9.359466091041213e-9.
[Info] Solver TR (Nocedal Wright) returned retcode Success with an residual
 norm = 9.359466091041213e-9.
[Info] Solver TR (Hei) returned retcode Success with an residual norm = 9.3
59466091041213e-9.
[Info] Solver TR (Yuan) returned retcode Success with an residual norm = 9.
359466091041213e-9.
[Info] Solver TR (Bastin) returned retcode Success with an residual norm = 
9.359466091041213e-9.
[Info] Solver TR (Fan) returned retcode Success with an residual norm = 9.3
59466091041213e-9.
[Info] Solver Levenberg-Marquardt returned retcode Success with an residual
 norm = 1.6732734642310731e-10.
[Info] Solver LM with Cholesky returned retcode Success with an residual no
rm = 1.6734733043755057e-10.
[Info] Solver LM (α_geodesic=0.5) returned retcode Success with an residual
 norm = 1.6732734642310731e-10.
[Info] Solver LM (α_geodesic=0.5) Chol. returned retcode Success with an re
sidual norm = 1.6734733043755057e-10.
[Info] Solver LM (no Accln.) returned retcode Success with an residual norm
 = 3.2234254154772657e-10.
[Info] Solver LM (no Accln.) Chol. returned retcode Success with an residua
l norm = 3.2234254154772657e-10.
[Info] Solver Pseudo Transient returned retcode Success with an residual no
rm = 4.440892098500626e-16.
[Info] Solver Powell [MINPACK] returned retcode Success with an residual no
rm = 1.406736505060735e-9.
[Info] Solver LM [MINPACK] returned retcode Success with an residual norm =
 4.440892098500626e-16.
[Info] Solver NR [NLsolve.jl] returned retcode Success with an residual nor
m = 9.35947180868979e-9.
[Info] Solver TR [NLsolve.jl] returned retcode Success with an residual nor
m = 9.35947180868979e-9.
[Info] Solver NR [Sundials] returned retcode Success with an residual norm 
= 9.36354249692073e-9.
[Info] Solver NR LineSearch [Sundials] returned retcode Success with an res
idual norm = 9.36354249692073e-9.
```


![](figures/nonlinear_solver_23_tests_19_1.png)



### Problem 15 (Hammarling 2 by 2 matrix square root problem)

```julia
benchmark_problem!("Hammarling 2 by 2 matrix square root problem")
```

```
[Info] Solver Default PolyAlg. returned retcode Success with an residual no
rm = 1.1102230246251565e-16.
[Info] Solver Newton Raphson returned retcode Success with an residual norm
 = 1.1102230246251565e-16.
[Info] Solver NR (HagerZhang) returned retcode Success with an residual nor
m = 5.258668833718616e-9.
[Info] Solver NR (MoreThuente) returned retcode Success with an residual no
rm = 5.146420845036914e-9.
[Info] Solver NR (BackTracking) returned retcode Success with an residual n
orm = 1.1102230246251565e-16.
[Info] Solver Trust Region returned retcode Success with an residual norm =
 9.997711917795393e-9.
[Info] Solver TR (NLsolve Update) returned retcode Success with an residual
 norm = 9.999226966283922e-9.
[Info] Solver TR (Nocedal Wright) returned retcode Success with an residual
 norm = 9.997796202352173e-9.
[Info] Solver TR (Hei) returned retcode Success with an residual norm = 9.9
98806868472936e-9.
[Info] Solver TR (Yuan) returned retcode MaxIters with an residual norm = 1
.5738343717511e-7.
[Info] Solver TR (Bastin) returned retcode Success with an residual norm = 
1.2034817586936697e-13.
[Info] Solver TR (Fan) returned retcode Success with an residual norm = 9.9
98866649924499e-9.
[Info] Solver Levenberg-Marquardt returned retcode Success with an residual
 norm = 1.6792858215097795e-9.
[Info] Solver LM with Cholesky returned retcode Success with an residual no
rm = 1.5574467271406434e-9.
[Info] Solver LM (α_geodesic=0.5) returned retcode Success with an residual
 norm = 2.119859843219274e-12.
[Info] Solver LM (α_geodesic=0.5) Chol. returned retcode Success with an re
sidual norm = 2.154942890797429e-12.
[Info] Solver LM (no Accln.) returned retcode Success with an residual norm
 = 2.391302489357372e-9.
[Info] Solver LM (no Accln.) Chol. returned retcode Success with an residua
l norm = 2.1891115586925025e-9.
[Info] Solver Pseudo Transient returned retcode Success with an residual no
rm = 8.378686633392363e-11.
[Warn] Solver Powell [MINPACK] had a very large residual (norm = 1.67183241
95308773e-5).
[Warn] Solver LM [MINPACK] had a very large residual (norm = 1.606211426157
26e-5).
[Info] Solver NR [NLsolve.jl] returned retcode Success with an residual nor
m = 1.1102230246251565e-16.
[Info] Solver TR [NLsolve.jl] returned retcode Success with an residual nor
m = 1.1102230246251565e-16.
[Info] Solver NR [Sundials] returned retcode Success with an residual norm 
= 3.3306690738754696e-16.
[Info] Solver NR LineSearch [Sundials] returned retcode Success with an res
idual norm = 3.3306690738754696e-16.
```


![](figures/nonlinear_solver_23_tests_20_1.png)



### Problem 16 (Hammarling 3 by 3 matrix square root problem)

```julia
benchmark_problem!("Hammarling 3 by 3 matrix square root problem")
```

```
[Info] Solver Default PolyAlg. returned retcode Success with an residual no
rm = 1.1102230246251565e-16.
[Info] Solver Newton Raphson returned retcode Success with an residual norm
 = 1.1102230246251565e-16.
[Info] Solver NR (HagerZhang) returned retcode Success with an residual nor
m = 5.077537501563256e-9.
[Info] Solver NR (MoreThuente) returned retcode Success with an residual no
rm = 5.009677117584488e-9.
[Info] Solver NR (BackTracking) returned retcode Success with an residual n
orm = 1.1102230246251565e-16.
[Info] Solver Trust Region returned retcode Success with an residual norm =
 9.998698565618874e-9.
[Info] Solver TR (NLsolve Update) returned retcode Success with an residual
 norm = 9.999736463431644e-9.
[Info] Solver TR (Nocedal Wright) returned retcode Success with an residual
 norm = 9.998048450057035e-9.
[Info] Solver TR (Hei) returned retcode Success with an residual norm = 9.9
99713385257775e-9.
[Info] Solver TR (Yuan) returned retcode MaxIters with an residual norm = 1
.580489868646069e-7.
[Info] Solver TR (Bastin) returned retcode Success with an residual norm = 
3.056666031397981e-12.
[Info] Solver TR (Fan) returned retcode Success with an residual norm = 9.9
98866650136179e-9.
[Info] Solver Levenberg-Marquardt returned retcode Success with an residual
 norm = 1.6792649493169165e-9.
[Info] Solver LM with Cholesky returned retcode Success with an residual no
rm = 1.0188805354971464e-9.
[Info] Solver LM (α_geodesic=0.5) returned retcode Success with an residual
 norm = 7.458966777562637e-11.
[Info] Solver LM (α_geodesic=0.5) Chol. returned retcode Success with an re
sidual norm = 5.413958170663591e-11.
[Info] Solver LM (no Accln.) returned retcode Success with an residual norm
 = 2.3913026003796745e-9.
[Info] Solver LM (no Accln.) Chol. returned retcode Success with an residua
l norm = 1.8238627275124486e-9.
[Info] Solver Pseudo Transient returned retcode Success with an residual no
rm = 9.636735853746359e-14.
[Warn] Solver Powell [MINPACK] had a very large residual (norm = 4.24408542
72881635e-6).
[Warn] Solver LM [MINPACK] had a very large residual (norm = 1.593107358411
434e-5).
[Info] Solver NR [NLsolve.jl] returned retcode Success with an residual nor
m = 1.1102230246251565e-16.
[Info] Solver TR [NLsolve.jl] returned retcode Success with an residual nor
m = 1.1102230246251565e-16.
[Info] Solver NR [Sundials] returned retcode Success with an residual norm 
= 3.3306690738754696e-16.
[Info] Solver NR LineSearch [Sundials] returned retcode Success with an res
idual norm = 3.3306690738754696e-16.
```


![](figures/nonlinear_solver_23_tests_21_1.png)



### Problem 17 (Dennis and Schnabel 2 by 2 example)

```julia
benchmark_problem!("Dennis and Schnabel 2 by 2 example")
```

```
[Info] Solver Default PolyAlg. returned retcode Success with an residual no
rm = 1.0977885267493548e-11.
[Info] Solver Newton Raphson returned retcode Success with an residual norm
 = 1.0977885267493548e-11.
[Info] Solver NR (HagerZhang) returned retcode Success with an residual nor
m = 1.0977885267493548e-11.
[Info] Solver NR (MoreThuente) returned retcode Success with an residual no
rm = 1.0977885267493548e-11.
[Info] Solver NR (BackTracking) returned retcode Success with an residual n
orm = 1.0977885267493548e-11.
[Info] Solver Trust Region returned retcode Success with an residual norm =
 1.0977885267493548e-11.
[Info] Solver TR (NLsolve Update) returned retcode Success with an residual
 norm = 1.0977885267493548e-11.
[Info] Solver TR (Nocedal Wright) returned retcode Success with an residual
 norm = 2.0397905586833076e-11.
[Info] Solver TR (Hei) returned retcode Success with an residual norm = 0.0
.
[Info] Solver TR (Yuan) returned retcode Success with an residual norm = 1.
0977885267493548e-11.
[Info] Solver TR (Bastin) returned retcode Success with an residual norm = 
0.0.
[Info] Solver TR (Fan) returned retcode Success with an residual norm = 1.5
45430450278218e-13.
[Info] Solver Levenberg-Marquardt returned retcode Success with an residual
 norm = 1.2820273731506404e-9.
[Info] Solver LM with Cholesky returned retcode Success with an residual no
rm = 1.2819492134497068e-9.
[Info] Solver LM (α_geodesic=0.5) returned retcode Success with an residual
 norm = 1.2147705064080583e-10.
[Info] Solver LM (α_geodesic=0.5) Chol. returned retcode Success with an re
sidual norm = 1.2148948513868163e-10.
[Info] Solver LM (no Accln.) returned retcode Success with an residual norm
 = 1.5793144569897777e-11.
[Info] Solver LM (no Accln.) Chol. returned retcode Success with an residua
l norm = 1.5793588659107627e-11.
[Info] Solver Pseudo Transient returned retcode Success with an residual no
rm = 3.97371024973836e-12.
[Info] Solver Powell [MINPACK] returned retcode Success with an residual no
rm = 4.440892098500626e-16.
[Info] Solver LM [MINPACK] returned retcode Success with an residual norm =
 2.711222357731913e-10.
[Info] Solver NR [NLsolve.jl] returned retcode Success with an residual nor
m = 1.0977885267493548e-11.
[Info] Solver TR [NLsolve.jl] returned retcode Success with an residual nor
m = 1.0977885267493548e-11.
[Info] Solver NR [Sundials] returned retcode Success with an residual norm 
= 1.1375789199519204e-11.
[Info] Solver NR LineSearch [Sundials] returned retcode Success with an res
idual norm = 1.1375789199519204e-11.
```


![](figures/nonlinear_solver_23_tests_22_1.png)



### Problem 18 (Sample problem 18)

```julia
benchmark_problem!("Sample problem 18")
```

```
[Info] Solver Default PolyAlg. returned retcode Success with an residual no
rm = 8.167142468502523e-9.
[Info] Solver Newton Raphson returned retcode Success with an residual norm
 = 8.167142468502523e-9.
[Info] Solver NR (HagerZhang) returned retcode Success with an residual nor
m = 8.167142468502523e-9.
[Info] Solver NR (MoreThuente) returned retcode Success with an residual no
rm = 7.5089600404133e-9.
[Info] Solver NR (BackTracking) returned retcode Success with an residual n
orm = 8.167142468502523e-9.
[Info] Solver Trust Region returned retcode Success with an residual norm =
 1.176492845721379e-10.
[Info] Solver TR (NLsolve Update) returned retcode Success with an residual
 norm = 1.176492845721379e-10.
[Info] Solver TR (Nocedal Wright) returned retcode Success with an residual
 norm = 1.749004516957864e-9.
[Info] Solver TR (Hei) returned retcode Success with an residual norm = 1.0
063149213848242e-11.
[Info] Solver TR (Yuan) returned retcode Success with an residual norm = 8.
167142834949311e-9.
[Info] Solver TR (Bastin) returned retcode Success with an residual norm = 
5.24607232350402e-12.
[Info] Solver TR (Fan) returned retcode Success with an residual norm = 5.8
90469397484966e-13.
[Info] Solver Levenberg-Marquardt returned retcode Success with an residual
 norm = 2.1796735005100467e-9.
[Info] Solver LM with Cholesky returned retcode Success with an residual no
rm = 2.1800429261231863e-9.
[Info] Solver LM (α_geodesic=0.5) returned retcode Success with an residual
 norm = 4.932293153744398e-9.
[Info] Solver LM (α_geodesic=0.5) Chol. returned retcode Success with an re
sidual norm = 4.341118081139623e-9.
[Info] Solver LM (no Accln.) returned retcode Success with an residual norm
 = 4.107327837016885e-10.
[Info] Solver LM (no Accln.) Chol. returned retcode Success with an residua
l norm = 4.1073277435940563e-10.
[Info] Solver Pseudo Transient returned retcode Success with an residual no
rm = 9.569919043081391e-12.
[Info] Solver Powell [MINPACK] returned retcode Success with an residual no
rm = 1.060183858689003e-19.
[Info] Solver LM [MINPACK] returned retcode Success with an residual norm =
 2.534326130054281e-27.
[Info] Solver NR [NLsolve.jl] returned retcode Success with an residual nor
m = 8.166545633181853e-9.
[Info] Solver TR [NLsolve.jl] returned retcode Success with an residual nor
m = 1.890631918127139e-13.
[Info] Solver NR [Sundials] returned retcode Success with an residual norm 
= 7.971648853188235e-9.
[Info] Solver NR LineSearch [Sundials] returned retcode Success with an res
idual norm = 7.971648853188235e-9.
```


![](figures/nonlinear_solver_23_tests_23_1.png)



### Problem 19 (Sample problem 19)

```julia
benchmark_problem!("Sample problem 19")
```

```
[Info] Solver Default PolyAlg. returned retcode Success with an residual no
rm = 4.956692686961647e-9.
[Info] Solver Newton Raphson returned retcode Success with an residual norm
 = 4.956692686961647e-9.
[Info] Solver NR (HagerZhang) returned retcode Success with an residual nor
m = 4.956692686961647e-9.
[Info] Solver NR (MoreThuente) returned retcode Success with an residual no
rm = 4.956692686961647e-9.
[Info] Solver NR (BackTracking) returned retcode Success with an residual n
orm = 4.956692686961647e-9.
[Info] Solver Trust Region returned retcode Success with an residual norm =
 4.956692686961651e-9.
[Info] Solver TR (NLsolve Update) returned retcode Success with an residual
 norm = 4.956692686961651e-9.
[Info] Solver TR (Nocedal Wright) returned retcode Success with an residual
 norm = 4.956692686961651e-9.
[Info] Solver TR (Hei) returned retcode Success with an residual norm = 7.4
68845853882788e-9.
[Info] Solver TR (Yuan) returned retcode Success with an residual norm = 3.
99524085857633e-9.
[Info] Solver TR (Bastin) returned retcode Success with an residual norm = 
8.338921423533195e-9.
[Info] Solver TR (Fan) returned retcode Success with an residual norm = 4.9
56692686961651e-9.
[Info] Solver Levenberg-Marquardt returned retcode Success with an residual
 norm = 5.040837698179729e-9.
[Info] Solver LM with Cholesky returned retcode Success with an residual no
rm = 5.040837698179819e-9.
[Info] Solver LM (α_geodesic=0.5) returned retcode Success with an residual
 norm = 7.160098265449655e-9.
[Info] Solver LM (α_geodesic=0.5) Chol. returned retcode Success with an re
sidual norm = 7.160098265449658e-9.
[Info] Solver LM (no Accln.) returned retcode Success with an residual norm
 = 6.758031521862519e-9.
[Info] Solver LM (no Accln.) Chol. returned retcode Success with an residua
l norm = 6.758031521862518e-9.
[Info] Solver Pseudo Transient returned retcode Success with an residual no
rm = 4.998140661041174e-9.
[Info] Solver Powell [MINPACK] returned retcode Success with an residual no
rm = 9.470216925475172e-203.
[Info] Solver LM [MINPACK] returned retcode Success with an residual norm =
 1.1957479192951021e-104.
[Info] Solver NR [NLsolve.jl] returned retcode Success with an residual nor
m = 4.956712536099437e-9.
[Info] Solver TR [NLsolve.jl] returned retcode Success with an residual nor
m = 4.956712536099437e-9.
[Info] Solver NR [Sundials] returned retcode Success with an residual norm 
= 4.9568018688545355e-9.
[Info] Solver NR LineSearch [Sundials] returned retcode Success with an res
idual norm = 4.9568018688545355e-9.
```


![](figures/nonlinear_solver_23_tests_24_1.png)



### Problem 20 (Scalar problem f(x) = x(x - 5)^2)

```julia
benchmark_problem!("Scalar problem f(x) = x(x - 5)^2")
```

```
[Info] Solver Default PolyAlg. returned retcode Success with an residual no
rm = 1.939490713125329e-15.
[Info] Solver Newton Raphson returned retcode Success with an residual norm
 = 1.939490713125329e-15.
[Info] Solver NR (HagerZhang) returned retcode Success with an residual nor
m = 9.12443986895139e-9.
[Info] Solver NR (MoreThuente) returned retcode Success with an residual no
rm = 4.851357739850789e-9.
[Info] Solver NR (BackTracking) returned retcode Success with an residual n
orm = 2.912771141841026e-14.
[Info] Solver Trust Region returned retcode Success with an residual norm =
 5.551115123125783e-15.
[Info] Solver TR (NLsolve Update) returned retcode Success with an residual
 norm = 5.551115123125783e-15.
[Info] Solver TR (Nocedal Wright) returned retcode Success with an residual
 norm = 1.1090502985101545e-11.
[Info] Solver TR (Hei) returned retcode Success with an residual norm = 5.5
51115123125783e-15.
[Info] Solver TR (Yuan) returned retcode Success with an residual norm = 6.
671729349424579e-13.
[Info] Solver TR (Bastin) returned retcode Success with an residual norm = 
5.551115123125783e-15.
[Info] Solver TR (Fan) returned retcode Success with an residual norm = 1.3
176112414471956e-16.
[Info] Solver Levenberg-Marquardt returned retcode Success with an residual
 norm = 1.8009382137169453e-9.
[Info] Solver LM with Cholesky returned retcode Success with an residual no
rm = 1.800938213712313e-9.
[Info] Solver LM (α_geodesic=0.5) returned retcode Success with an residual
 norm = 1.8009382137169453e-9.
[Info] Solver LM (α_geodesic=0.5) Chol. returned retcode Success with an re
sidual norm = 1.800938213712313e-9.
[Info] Solver LM (no Accln.) returned retcode Success with an residual norm
 = 1.1102230246251565e-14.
[Info] Solver LM (no Accln.) Chol. returned retcode Success with an residua
l norm = 5.551115123125783e-15.
[Info] Solver Pseudo Transient returned retcode Success with an residual no
rm = 1.633059876766743e-15.
[Info] Solver Powell [MINPACK] returned retcode Success with an residual no
rm = 0.0.
[Info] Solver LM [MINPACK] returned retcode Success with an residual norm =
 0.0.
[Info] Solver NR [NLsolve.jl] returned retcode Success with an residual nor
m = 1.9400014971535805e-15.
[Info] Solver TR [NLsolve.jl] returned retcode Success with an residual nor
m = 0.0.
[Info] Solver NR [Sundials] returned retcode Success with an residual norm 
= 4.015195242953235e-15.
[Info] Solver NR LineSearch [Sundials] returned retcode Success with an res
idual norm = 9.437966645577242e-17.
```


![](figures/nonlinear_solver_23_tests_25_1.png)



### Problem 21 (Freudenstein-Roth function)

```julia
benchmark_problem!("Freudenstein-Roth function")
```

```
[Info] Solver Default PolyAlg. returned retcode Success with an residual no
rm = 4.964704203302972e-10.
[Info] Solver Newton Raphson returned retcode Success with an residual norm
 = 4.964704203302972e-10.
[Warn] Solver NR (HagerZhang) threw an error: LineSearches.LineSearchExcept
ion{Float64}("Initial step length must exceed machine epsilon.", 1.13937973
13164588e-17).
[Warn] Solver NR (MoreThuente) threw an error: LineSearches.LineSearchExcep
tion{Float64}("MoreThuente: rounding errors prevent further progress; toler
ances may be too small.", 0.0).
[Warn] Solver NR (BackTracking) had a very large residual (norm = 7.0644467
61442078).
[Warn] Solver Trust Region had a very large residual (norm = 4.948952108505
651).
[Warn] Solver TR (NLsolve Update) had a very large residual (norm = 4.94895
21401350025).
[Warn] Solver TR (Nocedal Wright) had a very large residual (norm = 4.94895
2132677146).
[Warn] Solver TR (Hei) had a very large residual (norm = 4.948952133088071)
.
[Warn] Solver TR (Yuan) had a very large residual (norm = 4.948952297373943
).
[Warn] Solver TR (Bastin) had a very large residual (norm = 4.9489521387652
82).
[Warn] Solver TR (Fan) had a very large residual (norm = 4.948952131662676)
.
[Warn] Solver Levenberg-Marquardt threw an error: ArgumentError("cannot set
 off-diagonal entry (2, 1) to a nonzero value (NaN)").
[Warn] Solver LM with Cholesky threw an error: ArgumentError("cannot set of
f-diagonal entry (2, 1) to a nonzero value (NaN)").
[Warn] Solver LM (α_geodesic=0.5) threw an error: ArgumentError("cannot set
 off-diagonal entry (2, 1) to a nonzero value (NaN)").
[Warn] Solver LM (α_geodesic=0.5) Chol. threw an error: ArgumentError("cann
ot set off-diagonal entry (2, 1) to a nonzero value (NaN)").
[Warn] Solver LM (no Accln.) had a very large residual (norm = 4.9489520951
02559).
[Warn] Solver LM (no Accln.) Chol. threw an error: ArgumentError("cannot se
t off-diagonal entry (2, 1) to a nonzero value (NaN)").
[Info] Solver Pseudo Transient returned retcode Success with an residual no
rm = 0.0.
[Warn] Solver Powell [MINPACK] had a very large residual (norm = 4.95655173
5862394).
[Warn] Solver LM [MINPACK] had a very large residual (norm = 4.948960804424
9565).
[Info] Solver NR [NLsolve.jl] returned retcode Success with an residual nor
m = 3.4426292927491886e-9.
[Warn] Solver TR [NLsolve.jl] had a very large residual (norm = 4.948952141
537315).
[Info] Solver NR [Sundials] returned retcode Success with an residual norm 
= 7.58859641791787e-12.
[Warn] Solver NR LineSearch [Sundials] had a very large residual (norm = 7.
06444669790249).
```


![](figures/nonlinear_solver_23_tests_26_1.png)



### Problem 22 (Boggs function)

```julia
benchmark_problem!("Boggs function")
```

```
[Info] Solver Default PolyAlg. returned retcode Success with an residual no
rm = 0.0.
[Info] Solver Newton Raphson returned retcode Success with an residual norm
 = 0.0.
[Info] Solver NR (HagerZhang) returned retcode Success with an residual nor
m = 8.578454946395198e-9.
[Info] Solver NR (MoreThuente) returned retcode Success with an residual no
rm = 6.991878187534439e-9.
[Info] Solver NR (BackTracking) returned retcode Success with an residual n
orm = 1.7763568394002505e-14.
[Info] Solver Trust Region returned retcode Success with an residual norm =
 3.2848945785701744e-11.
[Info] Solver TR (NLsolve Update) returned retcode Success with an residual
 norm = 3.2848945785701744e-11.
[Info] Solver TR (Nocedal Wright) returned retcode Success with an residual
 norm = 8.776473658933526e-9.
[Info] Solver TR (Hei) returned retcode Success with an residual norm = 3.2
848945785701744e-11.
[Info] Solver TR (Yuan) returned retcode Success with an residual norm = 2.
347665395419085e-10.
[Info] Solver TR (Bastin) returned retcode Success with an residual norm = 
3.2848945785701744e-11.
[Info] Solver TR (Fan) returned retcode Success with an residual norm = 5.0
4453145921957e-11.
[Info] Solver Levenberg-Marquardt returned retcode Success with an residual
 norm = 2.3191071285566522e-10.
[Info] Solver LM with Cholesky returned retcode Success with an residual no
rm = 2.319096026326406e-10.
[Info] Solver LM (α_geodesic=0.5) returned retcode Success with an residual
 norm = 2.0236479159052578e-11.
[Info] Solver LM (α_geodesic=0.5) Chol. returned retcode Success with an re
sidual norm = 2.0236479159052578e-11.
[Info] Solver LM (no Accln.) returned retcode Success with an residual norm
 = 5.869227326371629e-10.
[Info] Solver LM (no Accln.) Chol. returned retcode Success with an residua
l norm = 5.869227326371629e-10.
[Info] Solver Pseudo Transient returned retcode Success with an residual no
rm = 3.186340080674199e-14.
[Info] Solver Powell [MINPACK] returned retcode Success with an residual no
rm = 6.772360450213455e-12.
[Info] Solver LM [MINPACK] returned retcode Success with an residual norm =
 1.232595164407831e-32.
[Info] Solver NR [NLsolve.jl] returned retcode Success with an residual nor
m = 6.661338147750939e-16.
[Info] Solver TR [NLsolve.jl] returned retcode Success with an residual nor
m = 2.5139568204934903e-10.
[Info] Solver NR [Sundials] returned retcode Success with an residual norm 
= 4.5099168843876214e-10.
[Info] Solver NR LineSearch [Sundials] returned retcode Success with an res
idual norm = 1.9984014443252818e-14.
```


![](figures/nonlinear_solver_23_tests_27_1.png)



### Problem 23 (Chandrasekhar function)

```julia
benchmark_problem!("Chandrasekhar function")
```

```
[Info] Solver Default PolyAlg. returned retcode Success with an residual no
rm = 2.9976021664879227e-14.
[Info] Solver Newton Raphson returned retcode Success with an residual norm
 = 2.9976021664879227e-14.
[Info] Solver NR (HagerZhang) returned retcode Success with an residual nor
m = 2.9976021664879227e-14.
[Info] Solver NR (MoreThuente) returned retcode Success with an residual no
rm = 2.9976021664879227e-14.
[Info] Solver NR (BackTracking) returned retcode Success with an residual n
orm = 2.9976021664879227e-14.
[Info] Solver Trust Region returned retcode Success with an residual norm =
 2.930988785010413e-14.
[Info] Solver TR (NLsolve Update) returned retcode Success with an residual
 norm = 2.930988785010413e-14.
[Info] Solver TR (Nocedal Wright) returned retcode Success with an residual
 norm = 7.064136831047563e-9.
[Info] Solver TR (Hei) returned retcode Success with an residual norm = 2.2
60060583125778e-9.
[Info] Solver TR (Yuan) returned retcode Success with an residual norm = 2.
2500667995473123e-11.
[Info] Solver TR (Bastin) returned retcode Success with an residual norm = 
2.260060583125778e-9.
[Info] Solver TR (Fan) returned retcode Success with an residual norm = 2.0
942447775951223e-10.
[Info] Solver Levenberg-Marquardt returned retcode Success with an residual
 norm = 5.7264415431745874e-11.
[Info] Solver LM with Cholesky returned retcode Success with an residual no
rm = 5.72513148000553e-11.
[Info] Solver LM (α_geodesic=0.5) returned retcode Success with an residual
 norm = 5.7264415431745874e-11.
[Info] Solver LM (α_geodesic=0.5) Chol. returned retcode Success with an re
sidual norm = 5.72513148000553e-11.
[Info] Solver LM (no Accln.) returned retcode Success with an residual norm
 = 7.449818539839725e-11.
[Info] Solver LM (no Accln.) Chol. returned retcode Success with an residua
l norm = 7.449818539839725e-11.
[Info] Solver Pseudo Transient returned retcode Success with an residual no
rm = 1.9410728580027126e-9.
[Info] Solver Powell [MINPACK] returned retcode Success with an residual no
rm = 3.0351055002597604e-11.
[Info] Solver LM [MINPACK] returned retcode Success with an residual norm =
 2.220446049250313e-16.
[Info] Solver NR [NLsolve.jl] returned retcode Success with an residual nor
m = 2.9531932455029164e-14.
[Info] Solver TR [NLsolve.jl] returned retcode Success with an residual nor
m = 2.9531932455029164e-14.
[Info] Solver NR [Sundials] returned retcode Success with an residual norm 
= 3.752553823233029e-14.
[Info] Solver NR LineSearch [Sundials] returned retcode Success with an res
idual norm = 3.752553823233029e-14.
```


![](figures/nonlinear_solver_23_tests_28_1.png)



## Summary of successful solvers

Finally, we print a summary of which solvers successfully solved which problems.

```julia
solver_successes = [(solver.name in getfield.(prob[2], :name)) ? "O" : "X"
                    for prob in solver_tracker, solver in solvers_all]
total_successes = [sum(solver_successes[:, i] .== "O") for i in 1:length(solvers_all)]
solver_outcomes = vcat(total_successes', solver_successes);
```


```julia
using PrettyTables
io = IOBuffer()
println(io, "```@raw html")
pretty_table(io, solver_outcomes; backend = :html,
    column_labels = getfield.(solvers_all, :name), alignment = :c)
println(io, "```")
Base.Text(String(take!(io)))
```

```@raw html
<table>
  <thead>
    <tr class = "columnLabelRow">
      <th style = "font-weight: bold; text-align: center;">Default PolyAlg.</th>
      <th style = "font-weight: bold; text-align: center;">Newton Raphson</th>
      <th style = "font-weight: bold; text-align: center;">NR (HagerZhang)</th>
      <th style = "font-weight: bold; text-align: center;">NR (MoreThuente)</th>
      <th style = "font-weight: bold; text-align: center;">NR (BackTracking)</th>
      <th style = "font-weight: bold; text-align: center;">Trust Region</th>
      <th style = "font-weight: bold; text-align: center;">TR (NLsolve Update)</th>
      <th style = "font-weight: bold; text-align: center;">TR (Nocedal Wright)</th>
      <th style = "font-weight: bold; text-align: center;">TR (Hei)</th>
      <th style = "font-weight: bold; text-align: center;">TR (Yuan)</th>
      <th style = "font-weight: bold; text-align: center;">TR (Bastin)</th>
      <th style = "font-weight: bold; text-align: center;">TR (Fan)</th>
      <th style = "font-weight: bold; text-align: center;">Levenberg-Marquardt</th>
      <th style = "font-weight: bold; text-align: center;">LM with Cholesky</th>
      <th style = "font-weight: bold; text-align: center;">LM (α_geodesic=0.5)</th>
      <th style = "font-weight: bold; text-align: center;">LM (α_geodesic=0.5) Chol.</th>
      <th style = "font-weight: bold; text-align: center;">LM (no Accln.)</th>
      <th style = "font-weight: bold; text-align: center;">LM (no Accln.) Chol.</th>
      <th style = "font-weight: bold; text-align: center;">Pseudo Transient</th>
      <th style = "font-weight: bold; text-align: center;">Powell [MINPACK]</th>
      <th style = "font-weight: bold; text-align: center;">LM [MINPACK]</th>
      <th style = "font-weight: bold; text-align: center;">NR [NLsolve.jl]</th>
      <th style = "font-weight: bold; text-align: center;">TR [NLsolve.jl]</th>
      <th style = "font-weight: bold; text-align: center;">NR [Sundials]</th>
      <th style = "font-weight: bold; text-align: center;">NR LineSearch [Sundials]</th>
    </tr>
  </thead>
  <tbody>
    <tr class = "dataRow">
      <td style = "text-align: center;">23</td>
      <td style = "text-align: center;">23</td>
      <td style = "text-align: center;">21</td>
      <td style = "text-align: center;">22</td>
      <td style = "text-align: center;">22</td>
      <td style = "text-align: center;">21</td>
      <td style = "text-align: center;">21</td>
      <td style = "text-align: center;">21</td>
      <td style = "text-align: center;">21</td>
      <td style = "text-align: center;">20</td>
      <td style = "text-align: center;">21</td>
      <td style = "text-align: center;">21</td>
      <td style = "text-align: center;">21</td>
      <td style = "text-align: center;">21</td>
      <td style = "text-align: center;">21</td>
      <td style = "text-align: center;">21</td>
      <td style = "text-align: center;">21</td>
      <td style = "text-align: center;">21</td>
      <td style = "text-align: center;">20</td>
      <td style = "text-align: center;">18</td>
      <td style = "text-align: center;">17</td>
      <td style = "text-align: center;">22</td>
      <td style = "text-align: center;">22</td>
      <td style = "text-align: center;">22</td>
      <td style = "text-align: center;">22</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">O</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">X</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">X</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
    </tr>
    <tr class = "dataRow">
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
      <td style = "text-align: center;">O</td>
    </tr>
  </tbody>
</table>
```





## Summary of General Solver Performance on All Problems

```julia
fig = begin
    LINESTYLES = Dict(:nonlinearsolve => :solid, :simplenonlinearsolve => :dash,
        :wrapper => :dot)
    ASPECT_RATIO = 1
    WIDTH = 1800
    HEIGHT = round(Int, WIDTH * ASPECT_RATIO)
    STROKEWIDTH = 2.5

    colors = cgrad(:tableau_20, length(solvers_all); categorical = true)
    cycle = Cycle([:marker], covary = true)
    plot_theme = Theme(Lines = (; cycle), Scatter = (; cycle))

    with_theme(plot_theme) do
        fig = Figure(; size = (WIDTH, HEIGHT))

        axs = Matrix{Any}(undef, 5, 5)

        ls = []
        scs = []
        labels = []
        solver_times = []

        for i in 1:5, j in 1:5

            idx = 5 * (i - 1) + j

            idx > length(wp_general_tracker) && break

            prob_name, wp = wp_general_tracker[idx]

            ax = Axis(fig[i, j],
                xscale = __log10_zero, yscale = __log10_zero,
                xtickwidth = STROKEWIDTH,
                ytickwidth = STROKEWIDTH, spinewidth = STROKEWIDTH,
                title = prob_name, titlegap = 10,
                xticklabelsize = 16, yticklabelsize = 16)

            xmin, xmax, ymin, ymax = Inf, -Inf, Inf, -Inf

            for wpᵢ in wp.wps
                idx = findfirst(s -> s.name == wpᵢ.name, solvers_all)
                errs = getindex.(wpᵢ.errors, :l∞)
                times = wpᵢ.times

                emin, emax = extrema(errs)
                tmin, tmax = extrema(times)
                emin < xmin && (xmin = emin)
                emax > xmax && (xmax = emax)
                tmin < ymin && (ymin = tmin)
                tmax > ymax && (ymax = tmax)

                l = lines!(ax, errs, times; color = colors[idx], linewidth = 5,
                    linestyle = LINESTYLES[solvers_all[idx].pkg], alpha = 0.8,
                    label = wpᵢ.name)
                sc = scatter!(ax, errs, times; color = colors[idx], markersize = 16,
                    strokewidth = 2, marker = Cycled(idx), alpha = 0.8, label = wpᵢ.name)

                if wpᵢ.name ∉ labels
                    push!(ls, l)
                    push!(scs, sc)
                    push!(labels, wpᵢ.name)
                end

                if wpᵢ.name ∈ first.(solver_times)
                    idxi = findfirst(x -> first(x) == wpᵢ.name, solver_times)
                    push!(solver_times[idxi][2], median(times) / length(wp.prob.u0))
                else
                    push!(solver_times, wpᵢ.name => [median(times) / length(wp.prob.u0)])
                end
            end

            xmin = max(xmin, 10^-100)

            xticks = __filter_nearzero(Makie.get_ticks(
                LogTicks(WilkinsonTicks(5; k_min = 3)),
                __log10_zero, tickformatter, xmin, xmax))
            yticks = __filter_nearzero(Makie.get_ticks(
                LogTicks(WilkinsonTicks(5; k_min = 3)),
                __log10_zero, tickformatter, ymin, ymax))

            ax.xticks = xticks
            ax.yticks = yticks
        end

        ordering = sortperm(median.(last.(solver_times)))

        fig[0, :] = Label(fig, "Work-Precision Diagram for 23 Test Problems",
            fontsize = 24, tellwidth = false, font = :bold)

        fig[:, 0] = Label(fig, "Time (s)", fontsize = 20, tellheight = false, font = :bold,
            rotation = π / 2)
        fig[end + 1, :] = Label(fig,
            L"Error: $\mathbf{||f(u^\ast)||_\infty}$",
            fontsize = 20, tellwidth = false, font = :bold)

        Legend(fig[5, 4:5], [[l, sc] for (l, sc) in zip(ls[ordering], scs[ordering])],
            labels[ordering], "Solvers";
            framevisible = true, framewidth = STROKEWIDTH, orientation = :horizontal,
            titlesize = 20, nbanks = 9, labelsize = 20, halign = :center,
            tellheight = false, tellwidth = false, patchsize = (40.0f0, 20.0f0))

        return fig
    end
end
```

![](figures/nonlinear_solver_23_tests_31_1.png)

```julia
save("summary_wp_23test_problems.svg", fig)
```

```
CairoMakie.Screen{SVG}
```




## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/NonlinearProblem","nonlinear_solver_23_tests.jmd")
```

Computer Information:

```
Julia Version 1.12.7
Commit 6d172b025e4 (2026-08-15 08:05 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 28 × AMD Ryzen 9 5950X 16-Core Processor
  WORD_SIZE: 64
  LLVM: libLLVM-18.1.7 (ORCJIT, znver3)
  GC: Built with stock GC
Threads: 28 default, 1 interactive, 28 GC (on 28 virtual cores)
Environment:
  JULIA_NUM_THREADS = auto

```

Package Information:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/NonlinearProblem/Project.toml`
⌃ [47edcb42] ADTypes v1.25.0
  [2169fc97] AlgebraicMultigrid v2.0.2
  [6e4b80f9] BenchmarkTools v1.8.0
  [13f3f980] CairoMakie v0.15.17
⌃ [2b5f629d] DiffEqBase v7.23.2
⌃ [f3b72e0c] DiffEqDevTools v3.7.0
  [a0c0ee7d] DifferentiationInterface v0.7.22
⌃ [7da242da] Enzyme v0.13.225
  [f6369f11] ForwardDiff v1.5.1
  [40713840] IncompleteLU v0.2.1
  [b964fa9f] LaTeXStrings v1.4.1
  [d3d80556] LineSearches v7.8.2
⌃ [7ed4a6bd] LinearSolve v5.21.0
  [4854310b] MINPACK v1.3.0
  [2774e3e8] NLsolve v5.0.2
⌃ [b7050fa9] NonlinearProblemLibrary v0.1.8
⌃ [8913a72c] NonlinearSolve v4.33.0
  [be0214bd] NonlinearSolveBase v2.59.0
  [5959db7a] NonlinearSolveFirstOrder v2.11.3
⌅ [ace2c81b] PETSc v0.4.14
  [91a5bcdd] Plots v1.41.11
  [98d1487c] PolyesterForwardDiff v0.1.5
  [08abe8d2] PrettyTables v3.5.1
  [f2c3362d] RecursiveFactorization v0.2.30
⌃ [0bca4576] SciMLBase v3.61.1
  [b3e5b1b7] SciMLBenchmarkTools v1.0.0 `https://github.com/SciML/SciMLBenchmarkTools.jl#41c45c7`
⌃ [31c91b34] SciMLBenchmarks v0.2.2
⌃ [a6db7da4] SciMLLogging v2.1.0
  [efcf1570] Setfield v1.2.0
  [727e6d20] SimpleNonlinearSolve v2.15.2
  [9f842d2f] SparseConnectivityTracer v1.2.5
  [0a514795] SparseMatrixColorings v0.4.30
  [f1835b91] SpeedMapping v0.4.1
  [860ef19b] StableRNGs v1.1.0
  [90137ffa] StaticArrays v1.9.26
  [10745b16] Statistics v1.11.5
⌃ [c3572dad] Sundials v6.10.0
⌃ [0c5d862f] Symbolics v7.53.4
  [37e2e46d] LinearAlgebra v1.12.0
  [2f01184e] SparseArrays v1.12.0
  [8dfed614] Test v1.11.0
Info Packages marked with ⌃ and ⌅ have new versions available. Those with ⌃ may be upgradable, but those with ⌅ are restricted by compatibility constraints from upgrading. To see why use `status --outdated`
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/NonlinearProblem/Manifest.toml`
⌃ [47edcb42] ADTypes v1.25.0
  [14f7f29c] AMD v0.5.4
  [621f4979] AbstractFFTs v1.5.0
  [6e696c72] AbstractPlutoDingetjes v1.4.1
  [1520ce14] AbstractTrees v0.4.5
  [7d9f7c33] Accessors v0.1.46
  [79e6a3ab] Adapt v4.8.1
  [4f381ef7] AdaptiveArrayPools v0.3.12
  [35492f91] AdaptivePredicates v1.2.0
  [2169fc97] AlgebraicMultigrid v2.0.2
  [66dad0bd] AliasTables v1.1.3
  [27a7e980] Animations v0.4.2
  [ec485272] ArnoldiMethod v0.4.0
  [4fba245c] ArrayInterface v7.31.0
  [67c07d97] Automa v1.2.0
  [13072b0f] AxisAlgorithms v1.1.0
  [39de3d68] AxisArrays v0.4.8
  [18cc8868] BaseDirs v1.4.0
  [6e4b80f9] BenchmarkTools v1.8.0
  [e2ed5e7c] Bijections v0.2.2
  [62783981] BitTwiddlingConvenienceFunctions v0.1.6
  [70df07ce] BracketingNonlinearSolve v1.16.0
⌅ [fa961155] CEnum v0.5.0
  [2a0fbf3d] CPUSummary v0.2.7
  [96374032] CRlibm v1.2.0
  [159f3aea] Cairo v1.1.1
  [13f3f980] CairoMakie v0.15.17
⌃ [d360d2e6] ChainRulesCore v1.27.0
  [fb6a15b2] CloseOpenIntervals v0.1.13
  [6b39b394] CodecZstd v0.8.7
  [a2cac450] ColorBrewer v0.4.2
  [35d6a980] ColorSchemes v3.32.0
  [3da002f7] ColorTypes v0.12.5
  [c3611d14] ColorVectorSpace v0.11.3
  [5ae59095] Colors v0.13.4
⌅ [861a8166] Combinatorics v1.0.2
  [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
⌃ [f70d9fcc] CommonWorldInvalidations v1.2.2
  [34da2185] Compat v4.18.1
  [b152e2b5] CompositeTypes v0.1.4
  [a33af91c] CompositionsBase v0.1.2
  [95dc2771] ComputePipeline v0.1.9
⌃ [2569d6c7] ConcreteStructs v0.2.8
  [187b0558] ConstructionBase v1.6.1
  [d38c429a] Contour v0.6.3
  [b7a15901] CoreMath v0.1.0
  [adafc99b] CpuId v0.3.3
  [a8cc5b0e] Crayons v4.2.0
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [927a84f5] DelaunayTriangulation v1.7.0
  [8bb1440f] DelimitedFiles v1.9.1
⌃ [2b5f629d] DiffEqBase v7.23.2
⌃ [f3b72e0c] DiffEqDevTools v3.7.0
⌃ [77a26b50] DiffEqNoiseProcess v5.36.6
  [163ba53b] DiffResults v1.1.0
  [b552c78f] DiffRules v1.18.1
  [a0c0ee7d] DifferentiationInterface v0.7.22
  [b4f34e82] Distances v0.10.12
  [31c24e10] Distributions v0.25.136
⌅ [ffbed154] DocStringExtensions v0.9.5
  [5b8099bc] DomainSets v0.8.3
  [7c1d4256] DynamicPolynomials v0.7.1
  [4e289a0a] EnumX v1.0.7
⌃ [7da242da] Enzyme v0.13.225
⌃ [f151be2c] EnzymeCore v0.8.29
  [429591f6] ExactPredicates v2.3.0
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [55351af7] ExproniconLite v0.10.16
  [c87230d0] FFMPEG v0.4.6
  [b86e33f2] FFTA v0.3.3
⌅ [7034ab61] FastBroadcast v1.5.2
  [9aa1b823] FastClosures v0.3.2
  [9ea80cae] FastInterpolations v0.4.20
⌃ [a4df4552] FastPower v1.5.2
  [5789e2e9] FileIO v1.20.0
  [8fc22ac5] FilePaths v0.9.0
⌃ [48062228] FilePathsBase v0.9.24
  [1a297f60] FillArrays v1.19.0
⌃ [64ca27bc] FindFirstFunctions v3.4.1
⌃ [6a86dc24] FiniteDiff v2.33.0
⌅ [53c48c17] FixedPointNumbers v0.8.6
  [1fa38f19] Format v1.3.7
  [f6369f11] ForwardDiff v1.5.1
  [b38be410] FreeType v4.1.1
  [663a7486] FreeTypeAbstraction v0.10.8
  [a85aefff] FunctionMaps v0.1.2
  [069b7b12] FunctionWrappers v1.1.3
⌃ [77dc65aa] FunctionWrappersWrappers v1.13.0
  [46192b85] GPUArraysCore v0.2.2
⌃ [61eb1bfa] GPUCompiler v1.23.1
  [28b8d3ca] GR v0.73.30
  [a0844989] Gamma v1.2.2
  [5c1252a2] GeometryBasics v0.5.13
  [a2bd30eb] Graphics v1.1.3
  [86223c79] Graphs v1.15.0
  [3955a311] GridLayoutBase v0.11.3
  [076d061b] HashArrayMappedTries v0.2.0
  [5880b2e8] HelpPlots v1.1.1
⌅ [eafb193a] Highlights v0.5.3
  [3e5b6fbb] HostCPUFeatures v0.1.18
  [34004b35] HypergeometricFunctions v0.3.31
  [615f187c] IfElse v0.1.1
  [2803e5a7] ImageAxes v0.6.12
  [c817782e] ImageBase v0.1.7
  [a09fc81d] ImageCore v0.10.5
  [82e4d734] ImageIO v0.6.10
  [bc367c6b] ImageMetadata v0.9.10
  [40713840] IncompleteLU v0.2.1
  [9b13fd28] IndirectArrays v1.0.0
  [d25df0c9] Inflate v0.1.5
  [842dd82b] InlineStrings v2.0.1
  [18e54dd8] IntegerMathUtils v0.1.4
  [a98d9a8b] Interpolations v0.16.3
⌃ [d1acc4aa] IntervalArithmetic v1.0.15
  [8197267c] IntervalSets v0.7.15
  [3587e190] InverseFunctions v0.1.18
  [41ab1584] InvertedIndices v1.3.1
  [92d709cd] IrrationalConstants v0.2.7
  [f1662d9f] Isoband v0.1.1
  [c8e1da08] IterTools v1.11.0
  [82899510] IteratorInterfaceExtensions v1.0.0
  [1019f520] JLFzf v0.1.11
  [692b3bcd] JLLWrappers v1.8.0
⌅ [682c06a0] JSON v0.21.4
  [ae98c720] Jieko v0.2.1
  [b835a17e] JpegTurbo v0.1.6
  [5ab0869b] KernelDensity v0.6.13
⌃ [ba0b0d4f] Krylov v0.10.13
⌃ [2faa5264] LHLFactorization v2.2.3
⌃ [929cbde3] LLVM v10.12.0
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.18
  [10f19ff3] LayoutPointers v0.1.17
  [21706172] LazyJLLWrappers v1.2.7
  [8cdb02fc] LazyModules v0.3.1
⌃ [87fe0de2] LineSearch v0.1.21
  [d3d80556] LineSearches v7.8.2
⌃ [7ed4a6bd] LinearSolve v5.21.0
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [bdcacae8] LoopVectorization v0.12.178
  [4854310b] MINPACK v1.3.0
  [da04e1cc] MPI v0.20.29
  [3da0fdf6] MPIPreferences v0.1.12
  [1914dd2f] MacroTools v0.5.17
  [ee78f7c6] Makie v0.24.17
  [d125e4d3] ManualMemory v0.1.8
  [dbb5928d] MappedArrays v0.4.3
  [299715c1] MarchingCubes v0.1.11
  [a3da1e36] MatchMaker v1.3.3
  [0a4f8689] MathTeXEngine v0.6.9
⌃ [bb5d69b7] MaybeInplace v0.1.8
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
  [e94cdb99] MosaicViews v0.3.4
  [2e0e35c7] Moshi v0.3.13
⌃ [46d2c3a1] MuladdMacro v0.2.7
⌃ [102ac46a] MultivariatePolynomials v0.6.6
  [ffc61752] Mustache v1.1.0
  [d8a4904e] MutableArithmetics v1.9.5
  [d41bc354] NLSolversBase v8.0.1
  [2774e3e8] NLsolve v5.0.2
  [77ba4419] NaNMath v1.2.0
  [f09324ee] Netpbm v1.1.1
⌃ [b7050fa9] NonlinearProblemLibrary v0.1.8
⌃ [8913a72c] NonlinearSolve v4.33.0
  [be0214bd] NonlinearSolveBase v2.59.0
  [5959db7a] NonlinearSolveFirstOrder v2.11.3
⌃ [9a2c21bd] NonlinearSolveQuasiNewton v1.16.1
⌃ [26075421] NonlinearSolveSpectralMethods v1.9.0
⌅ [d8793406] ObjectFile v0.5.1
  [510215fc] Observables v0.5.7
  [6fe1bfb0] OffsetArrays v1.18.0
  [52e1d378] OpenEXR v0.3.3
  [bac558e1] OrderedCollections v2.0.3
  [90014a1f] PDMats v0.11.41
⌅ [ace2c81b] PETSc v0.4.14
  [f57f5aa1] PNGFiles v0.4.5
  [19eb6ba3] Packing v0.5.1
  [5432bcbf] PaddedViews v0.5.12
⌅ [69de0a69] Parsers v2.8.11
  [eebad327] PkgVersion v0.3.4
  [ccf2f8ad] PlotThemes v3.3.0
  [995b91a9] PlotUtils v1.5.1
  [91a5bcdd] Plots v1.41.11
⌃ [e409e4f3] PoissonRandom v0.4.15
  [f517fe37] Polyester v0.7.19
  [98d1487c] PolyesterForwardDiff v0.1.5
  [1d0040c9] PolyesterWeave v0.2.2
  [647866c9] PolygonOps v0.1.2
  [2dfb63ee] PooledArrays v1.4.3
⌃ [d236fae5] PreallocationTools v1.7.2
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [27ebfcd6] Primes v0.5.7
  [92933f4c] ProgressMeter v1.13.0
  [43287f4e] PtrArrays v1.4.0
⌃ [0c0d3e7f] PureKLU v1.7.0
  [4b34888f] QOI v1.0.3
  [1fd47b50] QuadGK v2.11.3
  [b3c3ace0] RangeArrays v0.3.2
  [c84ed2f1] Ratios v0.4.5
  [a3311ec8] ReactantCore v0.1.28
  [988b38a3] ReadOnlyArrays v0.2.0
  [3cdcf5f2] RecipesBase v1.4.0
  [01d81517] RecipesPipeline v0.6.12
⌃ [731186ca] RecursiveArrayTools v4.6.2
  [f2c3362d] RecursiveFactorization v0.2.30
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
⌃ [ae5879a3] ResettableStacks v1.4.0
⌃ [9fe22ead] RespecializeParams v1.3.0
  [79098fc4] Rmath v0.9.0
⌃ [47965b36] RootedTrees v2.27.0
⌃ [f2b01f46] Roots v3.0.17
⌃ [5eaf0fd0] RoundingEmulator v0.2.1
⌃ [7e49a35a] RuntimeGeneratedFunctions v0.5.27
  [fdea26ae] SIMD v3.10.1
  [94e857df] SIMDTypes v0.1.0
  [476501e8] SLEEFPirates v0.6.46
⌃ [0bca4576] SciMLBase v3.61.1
  [b3e5b1b7] SciMLBenchmarkTools v1.0.0 `https://github.com/SciML/SciMLBenchmarkTools.jl#41c45c7`
⌃ [31c91b34] SciMLBenchmarks v0.2.2
⌃ [19f34311] SciMLJacobianOperators v0.1.20
⌃ [a6db7da4] SciMLLogging v2.1.0
⌃ [c0aeaf25] SciMLOperators v1.30.5
⌃ [431bcebd] SciMLPublic v1.3.0
⌃ [53ae85a6] SciMLStructures v1.10.6
  [7e506255] ScopedValues v1.6.2
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [65257c39] ShaderAbstractions v0.5.2
  [992d4aef] Showoff v1.1.1
  [73760f76] SignedDistanceFields v0.4.1
  [727e6d20] SimpleNonlinearSolve v2.15.2
  [699a6c99] SimpleTraits v0.9.6
  [45858cf5] Sixel v0.1.7
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
⌃ [bd59d7e1] SparseBandedMatrices v1.4.1
⌃ [a57abbd0] SparseColumnPivotedQR v2.2.0
  [9f842d2f] SparseConnectivityTracer v1.2.5
  [0a514795] SparseMatrixColorings v0.4.30
  [276daf66] SpecialFunctions v2.9.2
⌅ [d9f839d0] SpecializedDeepcopy v0.2.2
  [f1835b91] SpeedMapping v0.4.1
  [860ef19b] StableRNGs v1.1.0
  [cae243ae] StackViews v0.1.2
⌃ [0c0c59c1] StarAlgebras v0.4.6
⌃ [aedffcd0] Static v1.4.6
  [0d7ed370] StaticArrayInterface v1.10.0
  [90137ffa] StaticArrays v1.9.26
  [1e83bf80] StaticArraysCore v1.4.5
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
  [2913bbd2] StatsBase v0.34.14
  [4c63d2b9] StatsFuns v2.3.1
  [7792a7ef] StrideArraysCore v0.5.9
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
  [09ab397b] StructArrays v0.7.5
  [53d494c1] StructIO v0.3.1
⌃ [c3572dad] Sundials v6.10.0
⌃ [2efcf032] SymbolicIndexingInterface v0.3.57
⌃ [19f23fe9] SymbolicLimits v1.2.3
⌃ [d1185830] SymbolicUtils v4.57.2
⌃ [0c5d862f] Symbolics v7.53.4
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [62fd8b95] TensorCore v0.1.1
  [8ea1fca8] TermInterface v2.0.1
⌃ [8290d209] ThreadingUtilities v0.5.7
  [731e570b] TiffImages v0.11.10
  [a759f4b9] TimerOutputs v1.2.3
  [e689c965] Tracy v0.1.6
  [3bb67fe8] TranscodingStreams v0.11.3
  [d5829a12] TriangularSolve v0.2.6
  [981d1d27] TriplotBase v0.1.0
  [781d530d] TruncatedStacktraces v1.4.0
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
  [b8865327] UnicodePlots v3.9.0
  [1986cc42] Unitful v1.29.0
  [41fe7b60] Unzip v0.2.0
  [3d5dd08c] VectorizationBase v0.21.74
  [33b4df10] VectorizedRNG v0.2.26
  [d30d5f5c] WeakCacheSets v0.1.1
  [44d3d7a6] Weave v0.10.12
  [e3aaa7dc] WebP v0.1.3
  [efce3f68] WoodburyMatrices v1.1.0
  [ddb6d928] YAML v0.4.18
⌃ [6e34b625] Bzip2_jll v1.0.10
  [4e9b3aee] CRlibm_jll v1.0.3+0
  [83423d85] Cairo_jll v1.18.8+1
  [a38c48d9] CoreMath_jll v0.1.0+0
  [ee1fde0b] Dbus_jll v1.16.2+0
⌅ [5ae413db] EarCut_jll v2.2.4+0
⌅ [7cc45869] Enzyme_jll v0.0.318+0
  [2702e6a9] EpollShim_jll v0.0.20230411+1
  [2e619515] Expat_jll v2.11.0+0
  [b22a6f82] FFMPEG_jll v9.1.0+0
  [a3f928ae] Fontconfig_jll v2.18.4+0
⌅ [d7e528f0] FreeType2_jll v2.14.3+1
  [559328eb] FriBidi_jll v1.0.19+0
  [0656b61e] GLFW_jll v3.5.1+0
  [d2c73de3] GR_jll v0.73.30+0
⌅ [b0724c58] GettextRuntime_jll v0.22.4+0
  [61579ee1] Ghostscript_jll v10.8.0+0
  [59f7168a] Giflib_jll v6.1.3+0
⌃ [7746bdde] Glib_jll v2.90.2+0
  [3b182d85] Graphite2_jll v1.3.16+0
  [0234f1f7] HDF5_jll v2.3.0+0
⌅ [5bee2580] HYPRE64_jll v3.1.0+3
⌅ [0a602bbd] HYPRE_jll v3.1.2+0
  [2e76f6c2] HarfBuzz_jll v100.15002.0+0
  [e33a78d0] Hwloc_jll v2.16.0+0
  [905a6f67] Imath_jll v3.2.2+0
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
  [83cbd138] Jansson_jll v2.14.1+0
⌃ [aacddb02] JpegTurbo_jll v3.2.1+0
  [c1c5ebd0] LAME_jll v4.1.0
  [88015f11] LERC_jll v4.3.1
  [dad2f222] LLVMExtra_jll v0.0.62+0
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
  [ad6e5548] LibTracyClient_jll v0.13.1+0
⌅ [e9f186c6] Libffi_jll v3.4.7+0
  [7e76a0d4] Libglvnd_jll v1.7.2+0
⌃ [94ce4f54] Libiconv_jll v1.18.1
  [4b2f31a3] Libmount_jll v2.42.4+0
  [89763e89] Libtiff_jll v4.7.3+0
  [38a345b3] Libuuid_jll v2.42.4+0
  [d00139f3] METIS_jll v5.1.4+1
  [856f044c] MKL_jll v2025.2.0+0
⌃ [b5ada748] MPIABI_jll v1.0.1+0
⌃ [7cb0a576] MPICH_jll v5.0.3+0
  [f1f71cc9] MPItrampoline_jll v5.5.7+0
  [ca64183c] MUMPS_jll v5.9.6+0
  [9237b28f] MicrosoftMPI_jll v10.1.5+0
  [e7412a2a] Ogg_jll v1.3.6+0
  [656ef2d0] OpenBLAS32_jll v0.3.34+2
  [6cdc7f73] OpenBLASConsistentFPCSR_jll v0.3.34+0
  [18a262bb] OpenEXR_jll v3.5.5+0
⌅ [95196869] OpenJPH_jll v0.32.0+0
  [fe0851c0] OpenMPI_jll v5.0.14+0
  [efe28fd5] OpenSpecFun_jll v0.5.6+0
  [91d4177d] Opus_jll v1.6.1+0
  [6b5a15aa] P4est_jll v2.8.10+0
  [b247a4be] PARMETIS_jll v4.0.9+0
  [8fa3689e] PETSc_jll v3.25.8+0
  [36c8627f] Pango_jll v1.58.3+0
  [30392449] Pixman_jll v0.46.4+0
  [c0090381] Qt6Base_jll v6.10.2+2
  [629bc702] Qt6Declarative_jll v6.10.2+2
  [ce943373] Qt6ShaderTools_jll v6.10.2+1
  [6de9746b] Qt6Svg_jll v6.10.2+0
  [e99dba38] Qt6Wayland_jll v6.10.2+1
  [f50d1b31] Rmath_jll v0.5.2+0
  [aabda75e] SCALAPACK32_jll v2.2.302+0
  [a8d0f55d] SCOTCH_jll v7.0.11+0
  [fb77eaff] Sundials_jll v7.9.0+0
  [9a1356b0] SuperLU_DIST_jll v9.3.2+0
⌃ [b47fdcd6] TetGen_jll v1.6.2+0
  [5639c1d2] Triangle_jll v1.6.3+2
  [a44049a8] Vulkan_Loader_jll v1.3.243+0
  [a2964d1f] Wayland_jll v1.24.0+0
⌃ [02c8fc9c] XML2_jll v2.15.6
  [ffd25f8a] XZ_jll v5.8.5+0
  [f67eecfb] Xorg_libICE_jll v1.1.2+0
  [c834827a] Xorg_libSM_jll v1.2.6+0
  [4f6342f7] Xorg_libX11_jll v1.8.14+1
  [0c0b7dd1] Xorg_libXau_jll v1.0.13+0
  [935fb764] Xorg_libXcursor_jll v1.2.4+1
  [a3789734] Xorg_libXdmcp_jll v1.1.6+0
  [1082639a] Xorg_libXext_jll v1.3.8+0
  [d091e8ba] Xorg_libXfixes_jll v6.0.2+0
  [a51aa0fd] Xorg_libXi_jll v1.8.5+0
  [d1454406] Xorg_libXinerama_jll v1.1.7+0
  [ec84b674] Xorg_libXrandr_jll v1.5.6+0
  [ea2f1a96] Xorg_libXrender_jll v0.9.13+0
  [a65dc6b1] Xorg_libpciaccess_jll v0.19.1+0
  [c7cfdc94] Xorg_libxcb_jll v1.17.1+0
  [cc61e674] Xorg_libxkbfile_jll v1.2.0+0
  [e920d4aa] Xorg_xcb_util_cursor_jll v0.1.6+0
  [12413925] Xorg_xcb_util_image_jll v0.4.1+0
  [2def613f] Xorg_xcb_util_jll v0.4.1+0
  [975044d2] Xorg_xcb_util_keysyms_jll v0.4.1+0
  [0d47668e] Xorg_xcb_util_renderutil_jll v0.3.10+0
  [c22f9ab0] Xorg_xcb_util_wm_jll v0.4.2+0
  [35661453] Xorg_xkbcomp_jll v1.5.0+0
  [33bec58e] Xorg_xkeyboard_config_jll v2.48.0+0
  [c5fb5394] Xorg_xtrans_jll v1.6.0+0
  [3161d3a3] Zstd_jll v1.6.0+1
  [2b3700d1] aws_c_auth_jll v1.0.1+0
  [70f11efc] aws_c_cal_jll v1.0.0+0
  [73048d1d] aws_c_common_jll v1.0.3+1
  [73a04cd5] aws_c_compression_jll v1.0.0+1
⌅ [3254fc65] aws_c_http_jll v1.0.0+0
⌅ [13c41daa] aws_c_io_jll v1.0.0+0
  [bd1f34fb] aws_c_s3_jll v1.3.1+0
  [1282aa60] aws_c_sdkutils_jll v1.0.0+0
  [b2a88e68] aws_checksums_jll v1.0.1+1
  [b792d7bf] cminpack_jll v1.3.12+0
  [c4b69c83] dlfcn_win32_jll v1.4.3
  [35ca27e7] eudev_jll v3.2.14+0
⌅ [214eeab7] fzf_jll v0.61.1+0
  [9a68df92] isoband_jll v0.2.4+0
  [477f73a3] libaec_jll v1.1.8+0
  [a4ae2306] libaom_jll v3.15.3+0
  [0ac62f75] libass_jll v0.17.5+0
  [1183f4f0] libdecor_jll v0.2.2+0
  [46979653] libdeflate_jll v1.27.0+0
  [8e53e030] libdrm_jll v2.4.134+0
  [2db6ffa8] libevdev_jll v1.13.4+0
  [f638f0a6] libfdk_aac_jll v3.0.0+0
  [36db933b] libinput_jll v1.30.4+0
  [b53b4c65] libpng_jll v1.6.59+1
  [075b6546] libsixel_jll v1.80.702+0
  [9a156e7d] libva_jll v2.24.1+0
  [f27f6e37] libvorbis_jll v1.3.8+0
  [c5f90fcd] libwebp_jll v1.6.1+0
  [3205ef68] mpg123_jll v1.34.0
  [9aeb927a] mpif_jll v1.0.1+0
  [009596ad] mtdev_jll v1.1.7+0
  [1317d2d5] oneTBB_jll v2023.1.0+0
  [cddc5d3d] s2n_tls_jll v1.7.12+0
  [1270edf5] x264_jll v10165.0.0+0
  [dfaa095f] x265_jll v4.2.0+0
  [d8fb68d0] xkbcommon_jll v1.13.0+0
  [0dad84c5] ArgTools v1.1.2
  [56f22d72] Artifacts v1.11.0
  [2a0f44e3] Base64 v1.11.0
  [8bf52ea8] CRC32c v1.11.0
  [ade2ca70] Dates v1.11.0
  [8ba89e20] Distributed v1.11.0
  [f43a241f] Downloads v1.7.0
  [7b1f6079] FileWatching v1.11.0
  [9fa8497b] Future v1.11.0
  [b77e0a4c] InteractiveUtils v1.11.0
  [ac6e5ff7] JuliaSyntaxHighlighting v1.12.0
  [4af54fe1] LazyArtifacts v1.11.0
  [b27032c2] LibCURL v0.6.4
  [76f85450] LibGit2 v1.11.0
  [8f399da3] Libdl v1.11.0
  [37e2e46d] LinearAlgebra v1.12.0
  [56ddb016] Logging v1.11.0
  [d6f4376e] Markdown v1.11.0
  [a63ad114] Mmap v1.11.0
  [ca575930] NetworkOptions v1.3.0
  [44cfe95a] Pkg v1.12.1
  [de0858da] Printf v1.11.0
  [9abbd945] Profile v1.11.0
  [3fa0cd96] REPL v1.11.0
  [9a3f8284] Random v1.11.0
  [ea8e919c] SHA v0.7.0
  [9e88b42a] Serialization v1.11.0
  [1a1011a3] SharedArrays v1.11.0
  [6462fe0b] Sockets v1.11.0
  [2f01184e] SparseArrays v1.12.0
  [f489334b] StyledStrings v1.11.0
  [4607b0f0] SuiteSparse
  [fa267f1f] TOML v1.0.3
  [a4e569a6] Tar v1.10.0
  [8dfed614] Test v1.11.0
  [cf7118a7] UUIDs v1.11.0
  [4ec0a83e] Unicode v1.11.0
  [e66e0078] CompilerSupportLibraries_jll v1.3.0+1
  [deac9b47] LibCURL_jll v8.15.0+0
  [e37daf67] LibGit2_jll v1.9.0+0
  [29816b5a] LibSSH2_jll v1.11.3+1
  [14a3606d] MozillaCACerts_jll v2025.11.4
  [4536629a] OpenBLAS_jll v0.3.29+0
  [05823500] OpenLibm_jll v0.8.7+0
  [458c3c95] OpenSSL_jll v3.5.4+0
  [efcefdf7] PCRE2_jll v10.44.0+1
  [bea87d4a] SuiteSparse_jll v7.8.3+2
  [83775a58] Zlib_jll v1.3.1+2
  [8e850b90] libblastrampoline_jll v5.15.0+0
  [8e850ede] nghttp2_jll v1.64.0+1
  [3f19e933] p7zip_jll v17.7.0+0
Info Packages marked with ⌃ and ⌅ have new versions available. Those with ⌃ may be upgradable, but those with ⌅ are restricted by compatibility constraints from upgrading. To see why use `status --outdated -m`
```

