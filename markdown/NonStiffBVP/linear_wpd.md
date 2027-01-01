---
author: "Qingyu Qu"
title: "Linear BVP Benchmarks"
---


This benchmark compares the runtime and error of BVP solvers, including MIRK solvers, FIRK solvers, Shooting solvers and FORTRAN BVP solvers on linear boundary value problems.
The testing BVPs are a set of standard BVP test problems as described [here](https://archimede.uniba.it/%7Ebvpsolvers/testsetbvpsolvers/?page_id=29).
The problems are implemented in [BVProblemLibrary.jl](https://github.com/SciML/DiffEqProblemLibrary.jl/blob/master/lib/BVProblemLibrary/src/BVProblemLibrary.jl), where you can find the problem function declarations.
For each problem, we test the following solvers:

  - BoundaryValueDiffEq.jl's MIRK methods (including `MIRK4`, `MIRK5`, `MIRK6`).
  - BoundaryValueDiffEq.jl's Shooting methods (including `Shooting`, `MultipleShooting`).
  - BoundaryValueDiffEq.jl's FIRK methods (including `RadauIIa3`, `RadauIIa5`, `RadauIIa7`, `LobattoIIIa4`, `LobattoIIIa5`, `LobattoIIIb4`, `LobattoIIIb5`, `LobattoIIIc4`, `LobattoIIIc5`).
  - SimpleBoundaryValueDiffEq.jl's MIRK methods (including `SimpleMIRK4`, `SimpleMIRK5`, `SimpleMIRK6`).
  - FORTRAN BVP solvers from ODEInterface.jl (including `BVPM2` and `COLNEW`).

# Setup

Fetch required packages.

```julia
using BoundaryValueDiffEq, SimpleBoundaryValueDiffEq, OrdinaryDiffEq, ODEInterface,
      DiffEqDevTools, BenchmarkTools,
      BVProblemLibrary, CairoMakie, NonlinearSolveFirstOrder
```




Set up the benchmarked solvers.

```julia
solvers_all = [
    (; pkg = :boundaryvaluediffeq, type = :mirk, name = "MIRK4",
        solver = Dict(:alg => MIRK4(), :dts=>1.0 ./ 10.0 .^ (1:4))),
    (; pkg = :boundaryvaluediffeq, type = :mirk, name = "MIRK5",
        solver = Dict(:alg => MIRK5(), :dts=>1.0 ./ 10.0 .^ (1:4))),
    (; pkg = :boundaryvaluediffeq, type = :mirk, name = "MIRK6",
        solver = Dict(:alg => MIRK6(), :dts=>1.0 ./ 10.0 .^ (1:4))),
    (; pkg = :boundaryvaluediffeq, type = :firk, name = "RadauIIa3",
        solver = Dict(:alg => RadauIIa3(), :dts=>1.0 ./ 10.0 .^ (1:4))),
    (; pkg = :boundaryvaluediffeq, type = :firk, name = "RadauIIa5",
        solver = Dict(:alg => RadauIIa5(), :dts=>1.0 ./ 10.0 .^ (1:4))),
    (; pkg = :boundaryvaluediffeq, type = :firk, name = "RadauIIa7",
        solver = Dict(:alg => RadauIIa7(), :dts=>1.0 ./ 10.0 .^ (1:4))),
    (; pkg = :boundaryvaluediffeq, type = :firk, name = "LobattoIIIa4",
        solver = Dict(:alg => LobattoIIIa4(), :dts=>1.0 ./ 10.0 .^ (1:4))),
    (; pkg = :boundaryvaluediffeq, type = :firk, name = "LobattoIIIa5",
        solver = Dict(:alg => LobattoIIIa5(), :dts=>1.0 ./ 10.0 .^ (1:4))),
    (; pkg = :boundaryvaluediffeq, type = :firk, name = "LobattoIIIb4",
        solver = Dict(:alg => LobattoIIIb4(), :dts=>1.0 ./ 10.0 .^ (1:4))),
    (; pkg = :boundaryvaluediffeq, type = :firk, name = "LobattoIIIb5",
        solver = Dict(:alg => LobattoIIIb5(), :dts=>1.0 ./ 10.0 .^ (1:4))),
    (; pkg = :boundaryvaluediffeq, type = :firk, name = "LobattoIIIc4",
        solver = Dict(:alg => LobattoIIIc4(), :dts=>1.0 ./ 10.0 .^ (1:4))),
    (; pkg = :boundaryvaluediffeq, type = :firk, name = "LobattoIIIc5",
        solver = Dict(:alg => LobattoIIIc5(), :dts=>1.0 ./ 10.0 .^ (1:4))),
    (; pkg = :boundaryvaluediffeq,
        type = :shooting,
        name = "Single Shooting",
        solver = Dict(:alg => Shooting(Tsit5(), NewtonRaphson()), :dts=>1.0 ./
                                                                        10.0 .^ (1:4))),
    (; pkg = :boundaryvaluediffeq, type = :shooting, name = "Multiple Shooting",
        solver = Dict(:alg => MultipleShooting(10, Tsit5()), :dts=>1.0 ./ 10.0 .^ (1:4))),
    (; pkg = :simpleboundaryvaluediffeq, type = :simplemirk, name = "SimpleMIRK4",
        solver = Dict(:alg => SimpleMIRK4(), :dts=>1.0 ./ 10.0 .^ (1:4))),
    (; pkg = :simpleboundaryvaluediffeq, type = :simplemirk, name = "SimpleMIRK5",
        solver = Dict(:alg => SimpleMIRK5(), :dts=>1.0 ./ 10.0 .^ (1:4))),
    (; pkg = :simpleboundaryvaluediffeq, type = :simplemirk, name = "SimpleMIRK6",
        solver = Dict(:alg => SimpleMIRK6(), :dts=>1.0 ./ 10.0 .^ (1:4))),
    (; pkg = :wrapper, type = :general, name = "BVPM2",
        solver = Dict(:alg => BVPM2(), :dts=>1.0 ./ 10.0 .^ (1:4))),
    (; pkg = :wrapper, type = :general, name = "COLNEW",
        solver = Dict(:alg => COLNEW(), :dts=>1.0 ./ 10.0 .^ (1:4)))
];

solver_tracker = [];
wp_general_tracker = [];
```




Set tolerances.

```julia
abstols = 1.0 ./ 10.0 .^ (1:3)
reltols = 1.0 ./ 10.0 .^ (1:3);
```




Prepare a helper function for benchmarking a specific problem.

```julia
function benchmark(prob)
    sol = solve(prob, Shooting(Vern7()), abstol = 1e-14, reltol = 1e-14)
    testsol = TestSolution(sol)
    wps = WorkPrecisionSet(prob, abstols, reltols, getfield.(solvers_all, :solver);
        names = getfield.(solvers_all, :name), appxsol = testsol, maxiters = Int(1e4))
    push!(wp_general_tracker, wps)
    return wps
end

function plot_wpd(wp_set)
    fig = begin
        LINESTYLES = Dict(:boundaryvaluediffeq => :solid, :simpleboundaryvaluediffeq => :dash, :wrapper => :dot)
        ASPECT_RATIO = 0.7
        WIDTH = 1200
        HEIGHT = round(Int, WIDTH * ASPECT_RATIO)
        STROKEWIDTH = 2.5

        colors = cgrad(:seaborn_bright, length(solvers_all); categorical = true)
        cycle = Cycle([:marker], covary = true)
        plot_theme = Theme(Lines = (; cycle), Scatter = (; cycle))

        with_theme(plot_theme) do
            fig = Figure(; size = (WIDTH, HEIGHT))
            ax = Axis(fig[1, 1], ylabel = L"Time $\mathbf{(s)}$",
                xlabelsize = 22, ylabelsize = 22,
                xlabel = L"Error: $\mathbf{||f(u^\ast)||_\infty}$",
                xscale = log10, yscale = log10, xtickwidth = STROKEWIDTH,
                ytickwidth = STROKEWIDTH, spinewidth = STROKEWIDTH,
                xticklabelsize = 20, yticklabelsize = 20)

            idxs = sortperm(median.(getfield.(wp_set.wps, :times)))

            ls, scs = [], []

            for (i, (wp, solver)) in enumerate(zip(wp_set.wps[idxs], solvers_all[idxs]))
                (; name, times, errors) = wp
                errors = [err.l∞ for err in errors]
                l = lines!(
                    ax, errors, times; linestyle = LINESTYLES[solver.pkg], label = name,
                    linewidth = 5, color = colors[i])
                sc = scatter!(
                    ax, errors, times; label = name, markersize = 16, strokewidth = 2,
                    color = colors[i])
                push!(ls, l)
                push!(scs, sc)
            end

            xlims!(ax; high = 1)
            ylims!(ax; low = 5e-6)

            axislegend(ax, [[l, sc] for (l, sc) in zip(ls, scs)],
                [solver.name for solver in solvers_all[idxs]], "BVP Solvers";
                framevisible = true, framewidth = STROKEWIDTH, position = :rb,
                titlesize = 20, labelsize = 16, patchsize = (40.0f0, 20.0f0))

            fig[0, :] = Label(fig, "Linear BVP Benchmark",
                fontsize = 24, tellwidth = false, font = :bold)
            fig
        end
    end
end
```

```
plot_wpd (generic function with 1 method)
```





Each diagram is followed by a summary computed from its runs. It lists the tolerances at which a method produced no finite error and time (the solve failed, timed out or diverged), the smallest error each method reached, and each method's unbeaten runs with their errors and times. A run is beaten when another run on the same diagram is at least as accurate, comparing errors as printed to 3 significant digits, and more than 1.2× faster; the factor keeps timing noise from deciding a comparison, so two methods within it of each other both keep their runs. In the smallest-error list, ≈ marks an error within 1.2× of the one listed before it and < one further away.

```julia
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
```

```
wp_verdict (generic function with 1 method)
```





# Benchmarks

Here we run benchmarks for each of the 18 test problems.

### Linear BVP 1

```julia
prob_1 = BVProblemLibrary.prob_bvp_linear_1
wps = benchmark(prob_1)
plot_wpd(wps)
```

![](figures/linear_wpd_6_1.png)

```julia
wp_verdict(wps; estimate = :l∞)
```

```
Summary computed from the l∞ errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: LobattoIIIc4 (1.06e-11) ≈ SimpleMIRK4 (1.14e-11) ≈ BVPM2 (1.14e-11) ≈ MIRK4 (1.14e-11) < COLNEW (1.74e-11) ≈ LobattoIIIa5 (1.75e-11) ≈ RadauIIa3 (1.75e-11) ≈ MIRK6 (1.75e-11) ≈ SimpleMIRK5 (1.75e-11) ≈ MIRK5 (1.75e-11) ≈ LobattoIIIa4 (1.75e-11) ≈ LobattoIIIb5 (1.75e-11) ≈ RadauIIa7 (1.76e-11) ≈ LobattoIIIb4 (1.76e-11) ≈ SimpleMIRK6 (1.76e-11) ≈ LobattoIIIc5 (1.76e-11) ≈ RadauIIa5 (1.76e-11) < Single Shooting (8.68e-7) ≈ Multiple Shooting (8.68e-7)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    LobattoIIIc4: 1 of 3 usable runs: 1.06e-11 (0.000342 s)
    LobattoIIIc5: 1 of 3 usable runs: 1.76e-11 (0.00039 s)
    MIRK6: 1 of 3 usable runs: 2.86e-11 (0.00015 s)
    MIRK5: 1 of 3 usable runs: 2.28e-9 (0.00015 s)
    MIRK4: 1 of 3 usable runs: 1.55e-7 (9.43e-5 s)
    Single Shooting: 3 of 3 usable runs: 8.68e-7 (3.21e-5 s), 5.76e-6 (3.01e-5 s), 9.93e-6 (2.91e-5 s)
    RadauIIa3: none of 3 usable runs (every run is beaten)
    RadauIIa5: none of 3 usable runs (every run is beaten)
    RadauIIa7: none of 3 usable runs (every run is beaten)
    LobattoIIIa4: none of 3 usable runs (every run is beaten)
    LobattoIIIa5: none of 3 usable runs (every run is beaten)
    LobattoIIIb4: none of 3 usable runs (every run is beaten)
    LobattoIIIb5: none of 3 usable runs (every run is beaten)
    Multiple Shooting: none of 3 usable runs (every run is beaten)
    SimpleMIRK4: none of 3 usable runs (every run is beaten)
    SimpleMIRK5: none of 3 usable runs (every run is beaten)
    SimpleMIRK6: none of 3 usable runs (every run is beaten)
    BVPM2: none of 3 usable runs (every run is beaten)
    COLNEW: none of 3 usable runs (every run is beaten)
```





### Linear BVP 2

```julia
prob_2 = BVProblemLibrary.prob_bvp_linear_2
wps = benchmark(prob_2)
plot_wpd(wps)
```

![](figures/linear_wpd_8_1.png)

```julia
wp_verdict(wps; estimate = :l∞)
```

```
Summary computed from the l∞ errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: LobattoIIIa4 (1.15e-11) ≈ SimpleMIRK6 (1.15e-11) ≈ LobattoIIIb4 (1.15e-11) ≈ MIRK6 (1.15e-11) < MIRK5 (2.16e-11) ≈ SimpleMIRK5 (2.16e-11) ≈ LobattoIIIa5 (2.16e-11) ≈ RadauIIa3 (2.16e-11) ≈ LobattoIIIc4 (2.16e-11) ≈ LobattoIIIb5 (2.16e-11) ≈ RadauIIa7 (2.16e-11) ≈ RadauIIa5 (2.16e-11) ≈ LobattoIIIc5 (2.16e-11) ≈ SimpleMIRK4 (2.16e-11) ≈ BVPM2 (2.16e-11) ≈ MIRK4 (2.17e-11) ≈ COLNEW (2.18e-11) < Single Shooting (2.22e-7) ≈ Multiple Shooting (2.22e-7)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    MIRK6: 1 of 3 usable runs: 1.15e-11 (0.00015 s)
    MIRK5: 1 of 3 usable runs: 2.94e-9 (8.85e-5 s)
    MIRK4: 1 of 3 usable runs: 1.45e-7 (8.28e-5 s)
    Single Shooting: 3 of 3 usable runs: 2.22e-7 (3.15e-5 s), 3.23e-6 (3.23e-5 s), 5.95e-6 (3.12e-5 s)
    RadauIIa3: none of 3 usable runs (every run is beaten)
    RadauIIa5: none of 3 usable runs (every run is beaten)
    RadauIIa7: none of 3 usable runs (every run is beaten)
    LobattoIIIa4: none of 3 usable runs (every run is beaten)
    LobattoIIIa5: none of 3 usable runs (every run is beaten)
    LobattoIIIb4: none of 3 usable runs (every run is beaten)
    LobattoIIIb5: none of 3 usable runs (every run is beaten)
    LobattoIIIc4: none of 3 usable runs (every run is beaten)
    LobattoIIIc5: none of 3 usable runs (every run is beaten)
    Multiple Shooting: none of 3 usable runs (every run is beaten)
    SimpleMIRK4: none of 3 usable runs (every run is beaten)
    SimpleMIRK5: none of 3 usable runs (every run is beaten)
    SimpleMIRK6: none of 3 usable runs (every run is beaten)
    BVPM2: none of 3 usable runs (every run is beaten)
    COLNEW: none of 3 usable runs (every run is beaten)
```





### Linear BVP 3

```julia
prob_3 = BVProblemLibrary.prob_bvp_linear_3
wps = benchmark(prob_3)
plot_wpd(wps)
```

![](figures/linear_wpd_10_1.png)

```julia
wp_verdict(wps; estimate = :l∞)
```

```
Summary computed from the l∞ errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: COLNEW (2.94e-9) ≈ RadauIIa7 (2.94e-9) ≈ RadauIIa5 (2.94e-9) ≈ LobattoIIIa5 (2.94e-9) ≈ LobattoIIIb5 (2.94e-9) ≈ LobattoIIIc5 (2.95e-9) ≈ MIRK5 (3.26e-9) ≈ SimpleMIRK5 (3.26e-9) ≈ RadauIIa3 (3.27e-9) ≈ LobattoIIIb4 (3.27e-9) ≈ LobattoIIIc4 (3.27e-9) ≈ MIRK6 (3.27e-9) ≈ SimpleMIRK6 (3.27e-9) ≈ LobattoIIIa4 (3.27e-9) ≈ MIRK4 (3.27e-9) ≈ SimpleMIRK4 (3.27e-9) ≈ BVPM2 (3.27e-9) < Single Shooting (7.88e-5) ≈ Multiple Shooting (7.88e-5)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    COLNEW: 2 of 3 usable runs: 2.94e-9 (0.000629 s), 3.27e-9 (0.000718 s)
    LobattoIIIa4: 1 of 3 usable runs: 3.17e-8 (0.000615 s)
    LobattoIIIc4: 1 of 3 usable runs: 4.48e-8 (0.000611 s)
    MIRK6: 1 of 3 usable runs: 4.81e-8 (0.000313 s)
    MIRK5: 1 of 3 usable runs: 1.33e-6 (0.000198 s)
    MIRK4: 1 of 3 usable runs: 3.45e-5 (0.000184 s)
    Single Shooting: 3 of 3 usable runs: 7.88e-5 (0.000115 s), 0.00034 (9.49e-5 s), 0.00356 (7.94e-5 s)
    RadauIIa3: none of 3 usable runs (every run is beaten)
    RadauIIa5: none of 3 usable runs (every run is beaten)
    RadauIIa7: none of 3 usable runs (every run is beaten)
    LobattoIIIa5: none of 3 usable runs (every run is beaten)
    LobattoIIIb4: none of 3 usable runs (every run is beaten)
    LobattoIIIb5: none of 3 usable runs (every run is beaten)
    LobattoIIIc5: none of 3 usable runs (every run is beaten)
    Multiple Shooting: none of 3 usable runs (every run is beaten)
    SimpleMIRK4: none of 3 usable runs (every run is beaten)
    SimpleMIRK5: none of 3 usable runs (every run is beaten)
    SimpleMIRK6: none of 3 usable runs (every run is beaten)
    BVPM2: none of 3 usable runs (every run is beaten)
```





### Linear BVP 4

```julia
prob_4 = BVProblemLibrary.prob_bvp_linear_4
wps = benchmark(prob_4)
plot_wpd(wps)
```

![](figures/linear_wpd_12_1.png)

```julia
wp_verdict(wps; estimate = :l∞)
```

```
Summary computed from the l∞ errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: SimpleMIRK4 (3.33e-10) ≈ BVPM2 (3.33e-10) ≈ MIRK4 (3.33e-10) ≈ LobattoIIIa5 (3.83e-10) ≈ LobattoIIIb5 (3.83e-10) ≈ RadauIIa5 (3.83e-10) ≈ RadauIIa7 (3.83e-10) ≈ COLNEW (3.84e-10) ≈ LobattoIIIc5 (3.84e-10) ≈ SimpleMIRK5 (3.84e-10) ≈ MIRK5 (3.84e-10) ≈ RadauIIa3 (3.84e-10) ≈ LobattoIIIc4 (3.84e-10) ≈ SimpleMIRK6 (3.84e-10) ≈ MIRK6 (3.84e-10) ≈ LobattoIIIa4 (3.84e-10) ≈ LobattoIIIb4 (3.84e-10) < Single Shooting (3.2e-5) ≈ Multiple Shooting (3.2e-5)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    MIRK4: 2 of 3 usable runs: 3.33e-10 (0.00112 s), 1.62e-6 (0.000133 s)
    LobattoIIIa5: 1 of 3 usable runs: 3.83e-10 (0.000708 s)
    LobattoIIIb5: 1 of 3 usable runs: 3.83e-10 (0.000668 s)
    RadauIIa5: 1 of 3 usable runs: 3.83e-10 (0.000687 s)
    COLNEW: 2 of 3 usable runs: 3.84e-10 (0.000623 s), 3.84e-10 (0.000629 s)
    LobattoIIIc4: 1 of 3 usable runs: 5.34e-10 (0.000522 s)
    MIRK6: 1 of 3 usable runs: 5.55e-10 (0.000207 s)
    MIRK5: 1 of 3 usable runs: 6.6e-8 (0.000133 s)
    Single Shooting: 3 of 3 usable runs: 3.2e-5 (4.05e-5 s), 8.53e-5 (3.81e-5 s), 0.000641 (3.6e-5 s)
    RadauIIa3: none of 3 usable runs (every run is beaten)
    RadauIIa7: none of 3 usable runs (every run is beaten)
    LobattoIIIa4: none of 3 usable runs (every run is beaten)
    LobattoIIIb4: none of 3 usable runs (every run is beaten)
    LobattoIIIc5: none of 3 usable runs (every run is beaten)
    Multiple Shooting: none of 3 usable runs (every run is beaten)
    SimpleMIRK4: none of 3 usable runs (every run is beaten)
    SimpleMIRK5: none of 3 usable runs (every run is beaten)
    SimpleMIRK6: none of 3 usable runs (every run is beaten)
    BVPM2: none of 3 usable runs (every run is beaten)
```





### Linear BVP 5

```julia
prob_5 = BVProblemLibrary.prob_bvp_linear_5
wps = benchmark(prob_5)
plot_wpd(wps)
```

![](figures/linear_wpd_14_1.png)

```julia
wp_verdict(wps; estimate = :l∞)
```

```
Summary computed from the l∞ errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: COLNEW (3.87e-9) ≈ RadauIIa5 (3.88e-9) ≈ RadauIIa7 (3.88e-9) ≈ LobattoIIIc5 (3.88e-9) ≈ LobattoIIIb5 (3.88e-9) ≈ LobattoIIIa5 (3.88e-9) ≈ MIRK5 (4.13e-9) ≈ SimpleMIRK5 (4.13e-9) ≈ RadauIIa3 (4.13e-9) ≈ LobattoIIIc4 (4.13e-9) ≈ MIRK6 (4.13e-9) ≈ LobattoIIIa4 (4.13e-9) ≈ SimpleMIRK6 (4.13e-9) ≈ LobattoIIIb4 (4.13e-9) ≈ SimpleMIRK4 (4.13e-9) ≈ MIRK4 (4.13e-9) < BVPM2 (7.37e-9) < Single Shooting (1.54e-5) ≈ Multiple Shooting (1.54e-5)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    COLNEW: 2 of 3 usable runs: 3.87e-9 (0.000693 s), 4.18e-9 (0.000779 s)
    RadauIIa5: 1 of 3 usable runs: 3.88e-9 (0.000691 s)
    LobattoIIIc5: 1 of 3 usable runs: 3.88e-9 (0.000791 s)
    LobattoIIIb5: 1 of 3 usable runs: 3.88e-9 (0.000693 s)
    LobattoIIIa5: 1 of 3 usable runs: 3.88e-9 (0.000735 s)
    LobattoIIIa4: 1 of 3 usable runs: 6.21e-9 (0.000616 s)
    LobattoIIIb4: 1 of 3 usable runs: 6.33e-9 (0.000557 s)
    LobattoIIIc4: 1 of 3 usable runs: 6.56e-9 (0.000559 s)
    MIRK6: 1 of 3 usable runs: 1.37e-8 (0.000253 s)
    MIRK5: 1 of 3 usable runs: 2.93e-7 (0.000155 s)
    Single Shooting: 3 of 3 usable runs: 1.54e-5 (4.76e-5 s), 0.000285 (4.25e-5 s), 0.000489 (4.06e-5 s)
    MIRK4: none of 3 usable runs (every run is beaten)
    RadauIIa3: none of 3 usable runs (every run is beaten)
    RadauIIa7: none of 3 usable runs (every run is beaten)
    Multiple Shooting: none of 3 usable runs (every run is beaten)
    SimpleMIRK4: none of 3 usable runs (every run is beaten)
    SimpleMIRK5: none of 3 usable runs (every run is beaten)
    SimpleMIRK6: none of 3 usable runs (every run is beaten)
    BVPM2: none of 3 usable runs (every run is beaten)
```





### Linear BVP 6

```julia
prob_6 = BVProblemLibrary.prob_bvp_linear_6
wps = benchmark(prob_6)
plot_wpd(wps)
```

![](figures/linear_wpd_16_1.png)

```julia
wp_verdict(wps; estimate = :l∞)
```

```
Summary computed from the l∞ errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: COLNEW (1.65e-9) ≈ RadauIIa5 (1.65e-9) ≈ RadauIIa7 (1.65e-9) ≈ LobattoIIIb5 (1.65e-9) ≈ LobattoIIIa5 (1.65e-9) ≈ LobattoIIIc5 (1.65e-9) ≈ SimpleMIRK5 (1.65e-9) ≈ MIRK5 (1.65e-9) ≈ RadauIIa3 (1.65e-9) ≈ LobattoIIIc4 (1.66e-9) ≈ SimpleMIRK6 (1.66e-9) ≈ LobattoIIIb4 (1.66e-9) ≈ MIRK6 (1.66e-9) ≈ LobattoIIIa4 (1.66e-9) ≈ SimpleMIRK4 (1.67e-9) ≈ MIRK4 (1.67e-9) ≈ BVPM2 (1.68e-9) < Single Shooting (1.06e-5) ≈ Multiple Shooting (1.06e-5)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    COLNEW: 2 of 3 usable runs: 1.65e-9 (0.000541 s), 1.65e-9 (0.000628 s)
    LobattoIIIb4: 1 of 3 usable runs: 3.24e-9 (0.00054 s)
    MIRK6: 1 of 3 usable runs: 3.88e-9 (0.000299 s)
    MIRK5: 1 of 3 usable runs: 5.57e-7 (0.00015 s)
    Single Shooting: 3 of 3 usable runs: 1.06e-5 (6.3e-5 s), 4.92e-5 (5.81e-5 s), 0.000838 (5.48e-5 s)
    MIRK4: none of 3 usable runs (every run is beaten)
    RadauIIa3: none of 3 usable runs (every run is beaten)
    RadauIIa5: none of 3 usable runs (every run is beaten)
    RadauIIa7: none of 3 usable runs (every run is beaten)
    LobattoIIIa4: none of 3 usable runs (every run is beaten)
    LobattoIIIa5: none of 3 usable runs (every run is beaten)
    LobattoIIIb5: none of 3 usable runs (every run is beaten)
    LobattoIIIc4: none of 3 usable runs (every run is beaten)
    LobattoIIIc5: none of 3 usable runs (every run is beaten)
    Multiple Shooting: none of 3 usable runs (every run is beaten)
    SimpleMIRK4: none of 3 usable runs (every run is beaten)
    SimpleMIRK5: none of 3 usable runs (every run is beaten)
    SimpleMIRK6: none of 3 usable runs (every run is beaten)
    BVPM2: none of 3 usable runs (every run is beaten)
```





### Linear BVP 7

```julia
prob_7 = BVProblemLibrary.prob_bvp_linear_7
wps = benchmark(prob_7)
plot_wpd(wps)
```

![](figures/linear_wpd_18_1.png)

```julia
wp_verdict(wps; estimate = :l∞)
```

```
Summary computed from the l∞ errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: SimpleMIRK4 (3.19e-9) ≈ MIRK4 (3.19e-9) < COLNEW (3.92e-9) ≈ RadauIIa7 (3.92e-9) ≈ RadauIIa5 (3.92e-9) ≈ LobattoIIIa5 (3.93e-9) ≈ LobattoIIIb5 (3.93e-9) ≈ LobattoIIIc5 (3.93e-9) ≈ SimpleMIRK5 (4.18e-9) ≈ MIRK5 (4.18e-9) ≈ RadauIIa3 (4.18e-9) ≈ LobattoIIIb4 (4.18e-9) ≈ SimpleMIRK6 (4.18e-9) ≈ MIRK6 (4.18e-9) ≈ LobattoIIIa4 (4.18e-9) ≈ LobattoIIIc4 (4.18e-9) ≈ BVPM2 (4.19e-9) < Single Shooting (4.26e-5) ≈ Multiple Shooting (4.26e-5)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    MIRK4: 2 of 3 usable runs: 3.19e-9 (0.00116 s), 2.4e-5 (0.000132 s)
    COLNEW: 1 of 3 usable runs: 3.92e-9 (0.000547 s)
    MIRK6: 1 of 3 usable runs: 7.28e-9 (0.00024 s)
    MIRK5: 1 of 3 usable runs: 7.25e-7 (0.000145 s)
    Single Shooting: 3 of 3 usable runs: 4.26e-5 (4.69e-5 s), 0.0003 (4.47e-5 s), 0.000398 (4.2e-5 s)
    RadauIIa3: none of 3 usable runs (every run is beaten)
    RadauIIa5: none of 3 usable runs (every run is beaten)
    RadauIIa7: none of 3 usable runs (every run is beaten)
    LobattoIIIa4: none of 3 usable runs (every run is beaten)
    LobattoIIIa5: none of 3 usable runs (every run is beaten)
    LobattoIIIb4: none of 3 usable runs (every run is beaten)
    LobattoIIIb5: none of 3 usable runs (every run is beaten)
    LobattoIIIc4: none of 3 usable runs (every run is beaten)
    LobattoIIIc5: none of 3 usable runs (every run is beaten)
    Multiple Shooting: none of 3 usable runs (every run is beaten)
    SimpleMIRK4: none of 3 usable runs (every run is beaten)
    SimpleMIRK5: none of 3 usable runs (every run is beaten)
    SimpleMIRK6: none of 3 usable runs (every run is beaten)
    BVPM2: none of 3 usable runs (every run is beaten)
```





### Linear BVP 8

```julia
prob_8 = BVProblemLibrary.prob_bvp_linear_8
wps = benchmark(prob_8)
plot_wpd(wps)
```

![](figures/linear_wpd_20_1.png)

```julia
wp_verdict(wps; estimate = :l∞)
```

```
Summary computed from the l∞ errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: MIRK4 (9.28e-12) ≈ SimpleMIRK4 (9.28e-12) ≈ BVPM2 (9.28e-12) ≈ LobattoIIIc4 (1.02e-11) < COLNEW (2.19e-11) ≈ RadauIIa7 (2.2e-11) ≈ RadauIIa5 (2.2e-11) ≈ LobattoIIIb5 (2.2e-11) ≈ LobattoIIIa5 (2.2e-11) ≈ LobattoIIIc5 (2.2e-11) ≈ SimpleMIRK5 (2.21e-11) ≈ MIRK5 (2.21e-11) ≈ LobattoIIIa4 (2.21e-11) ≈ RadauIIa3 (2.21e-11) ≈ MIRK6 (2.21e-11) ≈ SimpleMIRK6 (2.21e-11) ≈ LobattoIIIb4 (2.21e-11) < Single Shooting (7.91e-7) ≈ Multiple Shooting (7.91e-7)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    MIRK4: 2 of 3 usable runs: 9.28e-12 (0.000456 s), 1.45e-7 (8.11e-5 s)
    LobattoIIIc4: 1 of 3 usable runs: 1.02e-11 (0.000399 s)
    RadauIIa5: 1 of 3 usable runs: 2.2e-11 (0.000453 s)
    LobattoIIIb5: 1 of 3 usable runs: 2.2e-11 (0.000463 s)
    LobattoIIIa5: 1 of 3 usable runs: 2.2e-11 (0.000443 s)
    LobattoIIIc5: 1 of 3 usable runs: 2.2e-11 (0.000478 s)
    MIRK5: 2 of 3 usable runs: 2.21e-11 (0.000478 s), 2.81e-9 (8.96e-5 s)
    MIRK6: 1 of 3 usable runs: 3.11e-11 (0.000182 s)
    Single Shooting: 3 of 3 usable runs: 7.91e-7 (3.6e-5 s), 5.64e-6 (3.5e-5 s), 1.39e-5 (3.37e-5 s)
    RadauIIa3: none of 3 usable runs (every run is beaten)
    RadauIIa7: none of 3 usable runs (every run is beaten)
    LobattoIIIa4: none of 3 usable runs (every run is beaten)
    LobattoIIIb4: none of 3 usable runs (every run is beaten)
    Multiple Shooting: none of 3 usable runs (every run is beaten)
    SimpleMIRK4: none of 3 usable runs (every run is beaten)
    SimpleMIRK5: none of 3 usable runs (every run is beaten)
    SimpleMIRK6: none of 3 usable runs (every run is beaten)
    BVPM2: none of 3 usable runs (every run is beaten)
    COLNEW: none of 3 usable runs (every run is beaten)
```





### Linear BVP 9

```julia
prob_9 = BVProblemLibrary.prob_bvp_linear_9
wps = benchmark(prob_9)
plot_wpd(wps)
```

![](figures/linear_wpd_22_1.png)

```julia
wp_verdict(wps; estimate = :l∞)
```

```
Summary computed from the l∞ errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: COLNEW (1.84e-9) ≈ LobattoIIIb5 (1.95e-9) ≈ LobattoIIIb4 (1.95e-9) ≈ LobattoIIIc5 (1.95e-9) ≈ LobattoIIIa5 (1.95e-9) ≈ RadauIIa5 (1.95e-9) ≈ LobattoIIIc4 (1.95e-9) ≈ RadauIIa7 (1.95e-9) < LobattoIIIa4 (3.16e-9) ≈ MIRK5 (3.69e-9) ≈ SimpleMIRK5 (3.69e-9) ≈ MIRK6 (3.69e-9) ≈ SimpleMIRK6 (3.69e-9) ≈ RadauIIa3 (3.69e-9) ≈ MIRK4 (3.7e-9) ≈ SimpleMIRK4 (3.7e-9) ≈ BVPM2 (3.89e-9) < Single Shooting (4.35e-6) ≈ Multiple Shooting (4.35e-6)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    COLNEW: 2 of 3 usable runs: 1.84e-9 (0.00364 s), 3.82e-9 (0.000637 s)
    LobattoIIIb4: 1 of 3 usable runs: 1.95e-9 (0.000544 s)
    MIRK6: 1 of 3 usable runs: 5.42e-9 (0.000218 s)
    MIRK5: 1 of 3 usable runs: 1.28e-7 (0.000137 s)
    MIRK4: 1 of 3 usable runs: 3.67e-6 (0.000127 s)
    Single Shooting: 3 of 3 usable runs: 4.35e-6 (4.15e-5 s), 7.28e-6 (3.98e-5 s), 0.0002 (3.7e-5 s)
    RadauIIa3: none of 3 usable runs (every run is beaten)
    RadauIIa5: none of 3 usable runs (every run is beaten)
    RadauIIa7: none of 3 usable runs (every run is beaten)
    LobattoIIIa4: none of 3 usable runs (every run is beaten)
    LobattoIIIa5: none of 3 usable runs (every run is beaten)
    LobattoIIIb5: none of 3 usable runs (every run is beaten)
    LobattoIIIc4: none of 3 usable runs (every run is beaten)
    LobattoIIIc5: none of 3 usable runs (every run is beaten)
    Multiple Shooting: none of 3 usable runs (every run is beaten)
    SimpleMIRK4: none of 3 usable runs (every run is beaten)
    SimpleMIRK5: none of 3 usable runs (every run is beaten)
    SimpleMIRK6: none of 3 usable runs (every run is beaten)
    BVPM2: none of 3 usable runs (every run is beaten)
```





### Linear BVP 10

```julia
prob_10 = BVProblemLibrary.prob_bvp_linear_10
wps = benchmark(prob_10)
plot_wpd(wps)
```

![](figures/linear_wpd_24_1.png)

```julia
wp_verdict(wps; estimate = :l∞)
```

```
Summary computed from the l∞ errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: LobattoIIIb4 (3.24e-10) < SimpleMIRK6 (4.21e-10) ≈ MIRK6 (4.21e-10) ≈ MIRK4 (4.38e-10) ≈ SimpleMIRK4 (4.38e-10) ≈ BVPM2 (4.38e-10) ≈ COLNEW (4.42e-10) ≈ LobattoIIIa5 (4.42e-10) ≈ RadauIIa7 (4.42e-10) ≈ RadauIIa5 (4.42e-10) ≈ LobattoIIIb5 (4.42e-10) ≈ LobattoIIIc5 (4.42e-10) ≈ LobattoIIIc4 (4.5e-10) ≈ MIRK5 (4.53e-10) ≈ SimpleMIRK5 (4.53e-10) ≈ RadauIIa3 (4.53e-10) ≈ LobattoIIIa4 (4.53e-10) < Single Shooting (1.82e-5) ≈ Multiple Shooting (1.82e-5)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    LobattoIIIb4: 1 of 3 usable runs: 3.24e-10 (0.000547 s)
    MIRK6: 1 of 3 usable runs: 4.21e-10 (0.00024 s)
    MIRK5: 1 of 3 usable runs: 4.39e-9 (0.000135 s)
    MIRK4: 1 of 3 usable runs: 2.61e-7 (0.00014 s)
    Single Shooting: 3 of 3 usable runs: 1.82e-5 (5.21e-5 s), 3.75e-5 (5.09e-5 s), 9.36e-5 (5.07e-5 s)
    RadauIIa3: none of 3 usable runs (every run is beaten)
    RadauIIa5: none of 3 usable runs (every run is beaten)
    RadauIIa7: none of 3 usable runs (every run is beaten)
    LobattoIIIa4: none of 3 usable runs (every run is beaten)
    LobattoIIIa5: none of 3 usable runs (every run is beaten)
    LobattoIIIb5: none of 3 usable runs (every run is beaten)
    LobattoIIIc4: none of 3 usable runs (every run is beaten)
    LobattoIIIc5: none of 3 usable runs (every run is beaten)
    Multiple Shooting: none of 3 usable runs (every run is beaten)
    SimpleMIRK4: none of 3 usable runs (every run is beaten)
    SimpleMIRK5: none of 3 usable runs (every run is beaten)
    SimpleMIRK6: none of 3 usable runs (every run is beaten)
    BVPM2: none of 3 usable runs (every run is beaten)
    COLNEW: none of 3 usable runs (every run is beaten)
```





### Linear BVP 11

```julia
prob_11 = BVProblemLibrary.prob_bvp_linear_11
wps = benchmark(prob_11)
plot_wpd(wps)
```

![](figures/linear_wpd_26_1.png)

```julia
wp_verdict(wps; estimate = :l∞)
```

```
Summary computed from the l∞ errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: MIRK5 (1.56e-9) ≈ SimpleMIRK5 (1.56e-9) ≈ LobattoIIIa5 (1.56e-9) ≈ COLNEW (1.56e-9) ≈ LobattoIIIb5 (1.56e-9) ≈ LobattoIIIc5 (1.56e-9) ≈ RadauIIa7 (1.56e-9) ≈ RadauIIa5 (1.56e-9) ≈ LobattoIIIa4 (1.57e-9) ≈ MIRK6 (1.57e-9) ≈ RadauIIa3 (1.57e-9) ≈ MIRK4 (1.57e-9) ≈ BVPM2 (1.57e-9) ≈ SimpleMIRK4 (1.57e-9) ≈ LobattoIIIb4 (1.57e-9) ≈ SimpleMIRK6 (1.57e-9) ≈ LobattoIIIc4 (1.57e-9) < Single Shooting (1.43e-5) ≈ Multiple Shooting (1.43e-5)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    COLNEW: 2 of 3 usable runs: 1.56e-9 (0.000594 s), 1.58e-9 (0.00063 s)
    LobattoIIIc4: 1 of 3 usable runs: 5.04e-9 (0.000671 s)
    MIRK6: 1 of 3 usable runs: 6.94e-9 (0.000272 s)
    MIRK5: 1 of 3 usable runs: 2.79e-7 (0.000162 s)
    Single Shooting: 3 of 3 usable runs: 1.43e-5 (5.7e-5 s), 8.11e-5 (5.17e-5 s), 0.00041 (4.87e-5 s)
    MIRK4: none of 3 usable runs (every run is beaten)
    RadauIIa3: none of 3 usable runs (every run is beaten)
    RadauIIa5: none of 3 usable runs (every run is beaten)
    RadauIIa7: none of 3 usable runs (every run is beaten)
    LobattoIIIa4: none of 3 usable runs (every run is beaten)
    LobattoIIIa5: none of 3 usable runs (every run is beaten)
    LobattoIIIb4: none of 3 usable runs (every run is beaten)
    LobattoIIIb5: none of 3 usable runs (every run is beaten)
    LobattoIIIc5: none of 3 usable runs (every run is beaten)
    Multiple Shooting: none of 3 usable runs (every run is beaten)
    SimpleMIRK4: none of 3 usable runs (every run is beaten)
    SimpleMIRK5: none of 3 usable runs (every run is beaten)
    SimpleMIRK6: none of 3 usable runs (every run is beaten)
    BVPM2: none of 3 usable runs (every run is beaten)
```





### Linear BVP 12

```julia
prob_12 = BVProblemLibrary.prob_bvp_linear_12
wps = benchmark(prob_12)
plot_wpd(wps)
```

![](figures/linear_wpd_28_1.png)

```julia
wp_verdict(wps; estimate = :l∞)
```

```
Summary computed from the l∞ errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: MIRK5 (1.56e-9) ≈ SimpleMIRK5 (1.56e-9) ≈ LobattoIIIa5 (1.56e-9) ≈ LobattoIIIb5 (1.56e-9) ≈ COLNEW (1.56e-9) ≈ LobattoIIIc5 (1.56e-9) ≈ RadauIIa5 (1.56e-9) ≈ RadauIIa7 (1.56e-9) ≈ LobattoIIIa4 (1.57e-9) ≈ RadauIIa3 (1.57e-9) ≈ MIRK4 (1.57e-9) ≈ BVPM2 (1.57e-9) ≈ SimpleMIRK4 (1.57e-9) ≈ LobattoIIIb4 (1.57e-9) ≈ MIRK6 (1.57e-9) ≈ SimpleMIRK6 (1.57e-9) ≈ LobattoIIIc4 (1.57e-9) < Single Shooting (1.23e-5) ≈ Multiple Shooting (1.23e-5)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    LobattoIIIa5: 1 of 3 usable runs: 1.56e-9 (0.000776 s)
    LobattoIIIb5: 1 of 3 usable runs: 1.56e-9 (0.000872 s)
    COLNEW: 2 of 3 usable runs: 1.56e-9 (0.00089 s), 1.58e-9 (0.000892 s)
    LobattoIIIc5: 1 of 3 usable runs: 1.56e-9 (0.00092 s)
    RadauIIa5: 1 of 3 usable runs: 1.56e-9 (0.000898 s)
    LobattoIIIb4: 1 of 3 usable runs: 4.36e-9 (0.000687 s)
    MIRK6: 1 of 3 usable runs: 6.93e-9 (0.000378 s)
    MIRK5: 1 of 3 usable runs: 2.81e-7 (0.000215 s)
    Single Shooting: 3 of 3 usable runs: 1.23e-5 (0.000147 s), 7.99e-5 (0.000146 s), 0.000386 (0.000143 s)
    MIRK4: 1 of 3 usable runs: 2.12e-5 (0.000153 s)
    RadauIIa3: none of 3 usable runs (every run is beaten)
    RadauIIa7: none of 3 usable runs (every run is beaten)
    LobattoIIIa4: none of 3 usable runs (every run is beaten)
    LobattoIIIc4: none of 3 usable runs (every run is beaten)
    Multiple Shooting: none of 3 usable runs (every run is beaten)
    SimpleMIRK4: none of 3 usable runs (every run is beaten)
    SimpleMIRK5: none of 3 usable runs (every run is beaten)
    SimpleMIRK6: none of 3 usable runs (every run is beaten)
    BVPM2: none of 3 usable runs (every run is beaten)
```





### Linear BVP 13

```julia
prob_13 = BVProblemLibrary.prob_bvp_linear_13
wps = benchmark(prob_13)
plot_wpd(wps)
```

![](figures/linear_wpd_30_1.png)

```julia
wp_verdict(wps; estimate = :l∞)
```

```
Summary computed from the l∞ errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: MIRK5 (1.56e-9) ≈ SimpleMIRK5 (1.56e-9) ≈ COLNEW (1.56e-9) ≈ LobattoIIIa5 (1.56e-9) ≈ LobattoIIIb5 (1.56e-9) ≈ LobattoIIIc5 (1.56e-9) ≈ RadauIIa5 (1.56e-9) ≈ RadauIIa7 (1.56e-9) ≈ LobattoIIIa4 (1.57e-9) ≈ LobattoIIIb4 (1.57e-9) ≈ SimpleMIRK6 (1.57e-9) ≈ MIRK6 (1.57e-9) ≈ LobattoIIIc4 (1.57e-9) ≈ RadauIIa3 (1.57e-9) ≈ BVPM2 (1.57e-9) ≈ SimpleMIRK4 (1.57e-9) ≈ MIRK4 (1.57e-9) < Single Shooting (1.4e-5) ≈ Multiple Shooting (1.4e-5)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    COLNEW: 2 of 3 usable runs: 1.56e-9 (0.00055 s), 1.58e-9 (0.000622 s)
    LobattoIIIb4: 1 of 3 usable runs: 4.35e-9 (0.000536 s)
    LobattoIIIc4: 1 of 3 usable runs: 5.04e-9 (0.000564 s)
    MIRK6: 1 of 3 usable runs: 6.93e-9 (0.000367 s)
    MIRK5: 1 of 3 usable runs: 2.8e-7 (0.000127 s)
    Single Shooting: 3 of 3 usable runs: 1.4e-5 (6.15e-5 s), 8.02e-5 (5.62e-5 s), 0.000406 (5.22e-5 s)
    MIRK4: none of 3 usable runs (every run is beaten)
    RadauIIa3: none of 3 usable runs (every run is beaten)
    RadauIIa5: none of 3 usable runs (every run is beaten)
    RadauIIa7: none of 3 usable runs (every run is beaten)
    LobattoIIIa4: none of 3 usable runs (every run is beaten)
    LobattoIIIa5: none of 3 usable runs (every run is beaten)
    LobattoIIIb5: none of 3 usable runs (every run is beaten)
    LobattoIIIc5: none of 3 usable runs (every run is beaten)
    Multiple Shooting: none of 3 usable runs (every run is beaten)
    SimpleMIRK4: none of 3 usable runs (every run is beaten)
    SimpleMIRK5: none of 3 usable runs (every run is beaten)
    SimpleMIRK6: none of 3 usable runs (every run is beaten)
    BVPM2: none of 3 usable runs (every run is beaten)
```





### Linear BVP 14

```julia
prob_14 = BVProblemLibrary.prob_bvp_linear_14
wps = benchmark(prob_14)
plot_wpd(wps)
```

![](figures/linear_wpd_32_1.png)

```julia
wp_verdict(wps; estimate = :l∞)
```

```
Summary computed from the l∞ errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: MIRK5 (1.56e-9) ≈ SimpleMIRK5 (1.56e-9) ≈ COLNEW (1.56e-9) ≈ LobattoIIIa5 (1.56e-9) ≈ LobattoIIIb5 (1.56e-9) ≈ LobattoIIIc5 (1.56e-9) ≈ RadauIIa7 (1.56e-9) ≈ RadauIIa5 (1.56e-9) ≈ LobattoIIIa4 (1.57e-9) ≈ RadauIIa3 (1.57e-9) ≈ LobattoIIIb4 (1.57e-9) ≈ MIRK6 (1.57e-9) ≈ SimpleMIRK6 (1.57e-9) ≈ LobattoIIIc4 (1.57e-9) ≈ MIRK4 (1.57e-9) ≈ BVPM2 (1.57e-9) ≈ SimpleMIRK4 (1.57e-9) < Single Shooting (1.29e-5) ≈ Multiple Shooting (1.29e-5)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    COLNEW: 2 of 3 usable runs: 1.56e-9 (0.000547 s), 1.58e-9 (0.000574 s)
    LobattoIIIb4: 1 of 3 usable runs: 4.35e-9 (0.000559 s)
    MIRK6: 1 of 3 usable runs: 6.93e-9 (0.000212 s)
    MIRK5: 1 of 3 usable runs: 2.81e-7 (0.00013 s)
    Single Shooting: 3 of 3 usable runs: 1.29e-5 (5.31e-5 s), 0.000104 (4.87e-5 s), 0.000352 (4.45e-5 s)
    MIRK4: none of 3 usable runs (every run is beaten)
    RadauIIa3: none of 3 usable runs (every run is beaten)
    RadauIIa5: none of 3 usable runs (every run is beaten)
    RadauIIa7: none of 3 usable runs (every run is beaten)
    LobattoIIIa4: none of 3 usable runs (every run is beaten)
    LobattoIIIa5: none of 3 usable runs (every run is beaten)
    LobattoIIIb5: none of 3 usable runs (every run is beaten)
    LobattoIIIc4: none of 3 usable runs (every run is beaten)
    LobattoIIIc5: none of 3 usable runs (every run is beaten)
    Multiple Shooting: none of 3 usable runs (every run is beaten)
    SimpleMIRK4: none of 3 usable runs (every run is beaten)
    SimpleMIRK5: none of 3 usable runs (every run is beaten)
    SimpleMIRK6: none of 3 usable runs (every run is beaten)
    BVPM2: none of 3 usable runs (every run is beaten)
```





### Linear BVP 15

```julia
prob_15 = BVProblemLibrary.prob_bvp_linear_15
wps = benchmark(prob_15)
plot_wpd(wps)
```

![](figures/linear_wpd_34_1.png)

```julia
wp_verdict(wps; estimate = :l∞)
```

```
Summary computed from the l∞ errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: LobattoIIIc4 (1.28e-9) ≈ LobattoIIIb4 (1.3e-9) ≈ MIRK4 (1.31e-9) ≈ SimpleMIRK4 (1.31e-9) ≈ BVPM2 (1.31e-9) ≈ RadauIIa3 (1.32e-9) ≈ SimpleMIRK5 (1.32e-9) ≈ MIRK5 (1.32e-9) ≈ RadauIIa5 (1.32e-9) ≈ LobattoIIIc5 (1.32e-9) ≈ LobattoIIIb5 (1.32e-9) ≈ RadauIIa7 (1.32e-9) ≈ LobattoIIIa5 (1.32e-9) ≈ MIRK6 (1.32e-9) ≈ SimpleMIRK6 (1.32e-9) ≈ LobattoIIIa4 (1.32e-9) ≈ COLNEW (1.32e-9) < Single Shooting (1.27e-6) ≈ Multiple Shooting (1.27e-6)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    LobattoIIIc4: 1 of 3 usable runs: 1.28e-9 (0.000504 s)
    LobattoIIIb4: 1 of 3 usable runs: 1.3e-9 (0.00051 s)
    COLNEW: 2 of 3 usable runs: 1.32e-9 (0.000562 s), 1.32e-9 (0.00054 s)
    LobattoIIIa4: 1 of 3 usable runs: 1.32e-9 (0.000507 s)
    MIRK6: 1 of 3 usable runs: 1.35e-9 (0.000208 s)
    MIRK5: 1 of 3 usable runs: 3.95e-9 (0.000117 s)
    MIRK4: 1 of 3 usable runs: 2.08e-7 (0.000136 s)
    Single Shooting: 3 of 3 usable runs: 1.27e-6 (3.52e-5 s), 6.19e-6 (3.18e-5 s), 7.34e-5 (3.27e-5 s)
    RadauIIa3: none of 3 usable runs (every run is beaten)
    RadauIIa5: none of 3 usable runs (every run is beaten)
    RadauIIa7: none of 3 usable runs (every run is beaten)
    LobattoIIIa5: none of 3 usable runs (every run is beaten)
    LobattoIIIb5: none of 3 usable runs (every run is beaten)
    LobattoIIIc5: none of 3 usable runs (every run is beaten)
    Multiple Shooting: none of 3 usable runs (every run is beaten)
    SimpleMIRK4: none of 3 usable runs (every run is beaten)
    SimpleMIRK5: none of 3 usable runs (every run is beaten)
    SimpleMIRK6: none of 3 usable runs (every run is beaten)
    BVPM2: none of 3 usable runs (every run is beaten)
```





### Linear BVP 16

```julia
prob_16 = BVProblemLibrary.prob_bvp_linear_16
wps = benchmark(prob_16)
plot_wpd(wps)
```

![](figures/linear_wpd_36_1.png)

```julia
wp_verdict(wps; estimate = :l∞)
```

```
Summary computed from the l∞ errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: LobattoIIIb5 (2.07e-10) ≈ MIRK4 (2.07e-10) ≈ LobattoIIIc5 (2.07e-10) ≈ LobattoIIIa5 (2.07e-10) ≈ MIRK6 (2.07e-10) ≈ RadauIIa5 (2.07e-10) ≈ RadauIIa7 (2.07e-10) ≈ SimpleMIRK4 (2.07e-10) ≈ SimpleMIRK5 (2.07e-10) ≈ SimpleMIRK6 (2.07e-10) ≈ BVPM2 (2.07e-10) ≈ LobattoIIIc4 (2.07e-10) ≈ LobattoIIIa4 (2.07e-10) ≈ COLNEW (2.07e-10) ≈ MIRK5 (2.07e-10) ≈ LobattoIIIb4 (2.07e-10) ≈ RadauIIa3 (2.08e-10) < Single Shooting (1.86e-6) ≈ Multiple Shooting (1.86e-6)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    LobattoIIIb5: 1 of 3 usable runs: 2.07e-10 (0.000523 s)
    RadauIIa5: 1 of 3 usable runs: 2.07e-10 (0.000474 s)
    LobattoIIIa5: 1 of 3 usable runs: 2.07e-10 (0.000527 s)
    LobattoIIIc5: 1 of 3 usable runs: 2.07e-10 (0.000482 s)
    MIRK4: 1 of 3 usable runs: 2.09e-10 (0.0005 s)
    MIRK6: 1 of 3 usable runs: 3.34e-10 (0.000213 s)
    MIRK5: 1 of 3 usable runs: 6.56e-8 (0.000122 s)
    Single Shooting: 3 of 3 usable runs: 1.86e-6 (4.31e-5 s), 2.12e-5 (4.18e-5 s), 2.73e-5 (4.12e-5 s)
    RadauIIa3: none of 3 usable runs (every run is beaten)
    RadauIIa7: none of 3 usable runs (every run is beaten)
    LobattoIIIa4: none of 3 usable runs (every run is beaten)
    LobattoIIIb4: none of 3 usable runs (every run is beaten)
    LobattoIIIc4: none of 3 usable runs (every run is beaten)
    Multiple Shooting: none of 3 usable runs (every run is beaten)
    SimpleMIRK4: none of 3 usable runs (every run is beaten)
    SimpleMIRK5: none of 3 usable runs (every run is beaten)
    SimpleMIRK6: none of 3 usable runs (every run is beaten)
    BVPM2: none of 3 usable runs (every run is beaten)
    COLNEW: none of 3 usable runs (every run is beaten)
```





### Linear BVP 17

```julia
prob_17 = BVProblemLibrary.prob_bvp_linear_17
wps = benchmark(prob_17)
plot_wpd(wps)
```

![](figures/linear_wpd_38_1.png)

```julia
wp_verdict(wps; estimate = :l∞)
```

```
Summary computed from the l∞ errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: LobattoIIIb5 (1.2e-11) ≈ LobattoIIIa5 (1.2e-11) ≈ LobattoIIIc5 (1.38e-11) < COLNEW (1.8e-11) ≈ LobattoIIIb4 (1.8e-11) ≈ BVPM2 (1.8e-11) ≈ MIRK4 (1.8e-11) ≈ RadauIIa3 (1.81e-11) ≈ LobattoIIIa4 (1.81e-11) ≈ LobattoIIIc4 (1.81e-11) ≈ RadauIIa5 (1.81e-11) ≈ MIRK6 (1.81e-11) ≈ RadauIIa7 (1.81e-11) ≈ MIRK5 (1.81e-11) < SimpleMIRK6 (3.07e-9) < Single Shooting (2.24e-8) ≈ Multiple Shooting (2.24e-8) < SimpleMIRK5 (3.56e-8) < SimpleMIRK4 (6.02e-6)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    LobattoIIIb5: 1 of 3 usable runs: 1.2e-11 (0.000267 s)
    LobattoIIIa5: 1 of 3 usable runs: 1.2e-11 (0.000254 s)
    LobattoIIIc5: 1 of 3 usable runs: 1.38e-11 (0.000246 s)
    MIRK6: 2 of 3 usable runs: 1.81e-11 (0.000226 s), 3.07e-9 (0.000125 s)
    RadauIIa5: 1 of 3 usable runs: 1.81e-11 (0.000248 s)
    MIRK5: 1 of 3 usable runs: 1.83e-11 (0.000182 s)
    MIRK4: 1 of 3 usable runs: 4.87e-10 (0.000123 s)
    SimpleMIRK6: 1 of 3 usable runs: 3.07e-9 (0.000111 s)
    Single Shooting: 3 of 3 usable runs: 2.24e-8 (3.89e-5 s), 3.65e-8 (3.74e-5 s), 1.35e-7 (3.76e-5 s)
    RadauIIa3: none of 3 usable runs (every run is beaten)
    RadauIIa7: none of 3 usable runs (every run is beaten)
    LobattoIIIa4: none of 3 usable runs (every run is beaten)
    LobattoIIIb4: none of 3 usable runs (every run is beaten)
    LobattoIIIc4: none of 3 usable runs (every run is beaten)
    Multiple Shooting: none of 3 usable runs (every run is beaten)
    SimpleMIRK4: none of 3 usable runs (every run is beaten)
    SimpleMIRK5: none of 3 usable runs (every run is beaten)
    BVPM2: none of 3 usable runs (every run is beaten)
    COLNEW: none of 3 usable runs (every run is beaten)
```





### Linear BVP 18

```julia
prob_18 = BVProblemLibrary.prob_bvp_linear_18
wps = benchmark(prob_18)
plot_wpd(wps)
```

![](figures/linear_wpd_40_1.png)

```julia
wp_verdict(wps; estimate = :l∞)
```

```
Summary computed from the l∞ errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: MIRK4 (5.57e-12) ≈ SimpleMIRK4 (5.57e-12) ≈ BVPM2 (5.57e-12) ≈ LobattoIIIc4 (5.85e-12) < COLNEW (1.38e-11) ≈ LobattoIIIa5 (1.38e-11) ≈ LobattoIIIc5 (1.38e-11) ≈ RadauIIa7 (1.38e-11) ≈ RadauIIa5 (1.38e-11) ≈ LobattoIIIb5 (1.38e-11) ≈ SimpleMIRK5 (1.43e-11) ≈ MIRK5 (1.43e-11) ≈ RadauIIa3 (1.43e-11) ≈ MIRK6 (1.43e-11) ≈ LobattoIIIa4 (1.43e-11) ≈ SimpleMIRK6 (1.43e-11) ≈ LobattoIIIb4 (1.43e-11) < Single Shooting (5.0e-7) ≈ Multiple Shooting (5.0e-7)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    MIRK4: 2 of 3 usable runs: 5.57e-12 (0.000483 s), 9.15e-8 (8.75e-5 s)
    LobattoIIIc4: 1 of 3 usable runs: 5.85e-12 (0.000352 s)
    LobattoIIIb5: 1 of 3 usable runs: 1.38e-11 (0.000421 s)
    MIRK6: 1 of 3 usable runs: 2.0e-11 (0.000163 s)
    MIRK5: 1 of 3 usable runs: 1.78e-9 (8.16e-5 s)
    Single Shooting: 3 of 3 usable runs: 5.0e-7 (3.81e-5 s), 3.57e-6 (3.73e-5 s), 8.78e-6 (3.72e-5 s)
    RadauIIa3: none of 3 usable runs (every run is beaten)
    RadauIIa5: none of 3 usable runs (every run is beaten)
    RadauIIa7: none of 3 usable runs (every run is beaten)
    LobattoIIIa4: none of 3 usable runs (every run is beaten)
    LobattoIIIa5: none of 3 usable runs (every run is beaten)
    LobattoIIIb4: none of 3 usable runs (every run is beaten)
    LobattoIIIc5: none of 3 usable runs (every run is beaten)
    Multiple Shooting: none of 3 usable runs (every run is beaten)
    SimpleMIRK4: none of 3 usable runs (every run is beaten)
    SimpleMIRK5: none of 3 usable runs (every run is beaten)
    SimpleMIRK6: none of 3 usable runs (every run is beaten)
    BVPM2: none of 3 usable runs (every run is beaten)
    COLNEW: none of 3 usable runs (every run is beaten)
```





# Summary of General Solvers Performance on All Problems

```julia
fig = begin
    LINESTYLES = Dict(:boundaryvaluediffeq => :solid, :simpleboundaryvaluediffeq => :dash, :wrapper => :dot)
    ASPECT_RATIO = 0.7
    WIDTH = 1800
    HEIGHT = round(Int, WIDTH * ASPECT_RATIO)
    STROKEWIDTH = 2.5

    colors = cgrad(:seaborn_bright, length(solvers_all); categorical = true)
    cycle = Cycle([:marker], covary = true)
    plot_theme = Theme(Lines = (; cycle), Scatter = (; cycle))

    with_theme(plot_theme) do
        fig = Figure(; size = (WIDTH, HEIGHT))

        axs = Matrix{Any}(undef, 5, 5)

        ls = []
        scs = []
        labels = []
        solver_times = []

        for i in 1:4, j in 1:5

            idx = 5 * (i - 1) + j

            idx > length(wp_general_tracker) && break

            wp = wp_general_tracker[idx]

            ax = Axis(fig[i, j],
                xscale = log10, yscale = log10,
                xtickwidth = STROKEWIDTH,
                ytickwidth = STROKEWIDTH, spinewidth = STROKEWIDTH,
                title = "No. $(idx) Linear BVP benchmarking", titlegap = 10,
                xticklabelsize = 16, yticklabelsize = 16)

            for wpᵢ in wp.wps
                idx = findfirst(s -> s.name == wpᵢ.name, solvers_all)
                errs = getindex.(wpᵢ.errors, :l∞)
                times = wpᵢ.times

                l = lines!(ax, errs, times; color = colors[idx], linewidth = 3,
                    linestyle = LINESTYLES[solvers_all[idx].pkg], alpha = 0.8,
                    label = wpᵢ.name)
                sc = scatter!(ax, errs, times; color = colors[idx], markersize = 16,
                    strokewidth = 2, marker = Cycled(idx), alpha = 0.8, label = wpᵢ.name)

                if wpᵢ.name ∉ labels
                    push!(ls, l)
                    push!(scs, sc)
                    push!(labels, wpᵢ.name)
                end
            end
        end

        fig[0, :] = Label(fig, "Work-Precision Diagram for 18 Test Problems",
            fontsize = 24, tellwidth = false, font = :bold)

        fig[:, 0] = Label(fig, "Time (s)", fontsize = 20, tellheight = false, font = :bold,
            rotation = π / 2)
        fig[end + 1, :] = Label(fig,
            L"Error: $\mathbf{||f(u^\ast)||_\infty}$",
            fontsize = 20, tellwidth = false, font = :bold)

        Legend(fig[4, 4:5], [[l, sc] for (l, sc) in zip(ls, scs)],
            labels, "BVP Solvers";
            framevisible = true, framewidth = STROKEWIDTH, orientation = :horizontal,
            titlesize = 20, nbanks = 9, labelsize = 20, halign = :center,
            tellheight = false, tellwidth = false, patchsize = (40.0f0, 20.0f0))

        return fig
    end
end
```

![](figures/linear_wpd_42_1.png)

```julia
save("summary_wp_18test_problems.svg", fig)
```

```
CairoMakie.Screen{SVG}
```




## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/NonStiffBVP","linear_wpd.jmd")
```

Computer Information:

```
Julia Version 1.12.7
Commit 6d172b025e4 (2026-08-15 08:05 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 10 × Intel(R) Core(TM) i7-8700 CPU @ 3.20GHz
  WORD_SIZE: 64
  LLVM: libLLVM-18.1.7 (ORCJIT, skylake)
  GC: Built with stock GC
Threads: 10 default, 1 interactive, 10 GC (on 10 virtual cores)
Environment:
  JULIA_NUM_THREADS = auto

```

Package Information:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/NonStiffBVP/Project.toml`
⌃ [ded0fc24] BVProblemLibrary v0.1.13
  [6e4b80f9] BenchmarkTools v1.8.0
  [764a87c0] BoundaryValueDiffEq v5.25.4
  [13f3f980] CairoMakie v0.15.17
⌃ [f3b72e0c] DiffEqDevTools v5.0.0
⌃ [5959db7a] NonlinearSolveFirstOrder v2.10.0
  [54ca160b] ODEInterface v0.5.2
⌃ [1dea7af3] OrdinaryDiffEq v7.8.1
⌃ [1344f307] OrdinaryDiffEqLowOrderRK v2.2.6
⌃ [91a5bcdd] Plots v1.41.8
⌃ [0bca4576] SciMLBase v3.63.8
⌃ [31c91b34] SciMLBenchmarks v0.2.1
⌃ [be0294bd] SimpleBoundaryValueDiffEq v1.6.0
Info Packages marked with ⌃ have new versions available and may be upgradable.
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/NonStiffBVP/Manifest.toml`
⌃ [47edcb42] ADTypes v1.24.0
  [14f7f29c] AMD v0.5.4
  [621f4979] AbstractFFTs v1.5.0
  [1520ce14] AbstractTrees v0.4.5
  [7d9f7c33] Accessors v0.1.46
⌃ [79e6a3ab] Adapt v4.8.0
  [4f381ef7] AdaptiveArrayPools v0.3.12
  [35492f91] AdaptivePredicates v1.2.0
  [66dad0bd] AliasTables v1.1.3
  [a95523ee] AlmostBlockDiagonals v0.1.10
  [27a7e980] Animations v0.4.2
⌃ [4fba245c] ArrayInterface v7.30.2
⌃ [4c555306] ArrayLayouts v1.16.1
  [a9b6321e] Atomix v1.7.0
  [67c07d97] Automa v1.2.0
  [13072b0f] AxisAlgorithms v1.1.0
  [39de3d68] AxisArrays v0.4.8
⌃ [ded0fc24] BVProblemLibrary v0.1.13
⌃ [aae01518] BandedMatrices v1.14.0
  [18cc8868] BaseDirs v1.4.0
  [6e4b80f9] BenchmarkTools v1.8.0
⌃ [b2a6c25c] BinaryHeaps v1.1.0
  [764a87c0] BoundaryValueDiffEq v5.25.4
⌃ [7227322d] BoundaryValueDiffEqAscher v1.18.1
⌃ [56b672f2] BoundaryValueDiffEqCore v2.8.5
⌃ [85d9eb09] BoundaryValueDiffEqFIRK v1.20.1
⌃ [1a22d4ce] BoundaryValueDiffEqMIRK v1.19.3
⌃ [9255f1d6] BoundaryValueDiffEqMIRKN v1.18.0
⌃ [ed55bfe0] BoundaryValueDiffEqShooting v1.19.0
⌃ [70df07ce] BracketingNonlinearSolve v1.12.8
⌅ [fa961155] CEnum v0.5.0
  [96374032] CRlibm v1.2.0
  [159f3aea] Cairo v1.1.1
  [13f3f980] CairoMakie v0.15.17
⌃ [d360d2e6] ChainRulesCore v1.26.8
  [6b39b394] CodecZstd v0.8.7
  [a2cac450] ColorBrewer v0.4.2
  [35d6a980] ColorSchemes v3.32.0
⌃ [3da002f7] ColorTypes v0.12.5
  [c3611d14] ColorVectorSpace v0.11.3
⌃ [5ae59095] Colors v0.13.4
  [861a8166] Combinatorics v1.1.0
⌃ [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
  [34da2185] Compat v4.18.1
  [a33af91c] CompositionsBase v0.1.2
  [95dc2771] ComputePipeline v0.1.9
⌃ [2569d6c7] ConcreteStructs v0.2.8
  [187b0558] ConstructionBase v1.6.1
  [d38c429a] Contour v0.6.3
  [b7a15901] CoreMath v0.1.0
  [a8cc5b0e] Crayons v4.2.0
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [927a84f5] DelaunayTriangulation v1.7.0
  [8bb1440f] DelimitedFiles v1.9.1
⌃ [2b5f629d] DiffEqBase v7.21.6
⌃ [f3b72e0c] DiffEqDevTools v5.0.0
⌃ [77a26b50] DiffEqNoiseProcess v5.36.5
  [163ba53b] DiffResults v1.1.0
⌃ [b552c78f] DiffRules v1.18.0
  [a0c0ee7d] DifferentiationInterface v0.7.22
⌃ [31c24e10] Distributions v0.25.135
⌅ [ffbed154] DocStringExtensions v0.9.5
  [4e289a0a] EnumX v1.0.7
⌃ [f151be2c] EnzymeCore v0.8.28
⌃ [429591f6] ExactPredicates v2.2.9
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [c87230d0] FFMPEG v0.4.6
  [b86e33f2] FFTA v0.3.3
⌃ [9d29842c] FastAlmostBandedMatrices v0.1.14
⌅ [7034ab61] FastBroadcast v1.5.1
  [9aa1b823] FastClosures v0.3.2
  [9ea80cae] FastInterpolations v0.4.20
⌃ [a4df4552] FastPower v1.5.1
  [5789e2e9] FileIO v1.20.0
  [8fc22ac5] FilePaths v0.9.0
⌃ [48062228] FilePathsBase v0.9.24
  [1a297f60] FillArrays v1.19.0
⌃ [64ca27bc] FindFirstFunctions v3.4.1
⌃ [6a86dc24] FiniteDiff v2.33.0
⌅ [53c48c17] FixedPointNumbers v0.8.6
  [1fa38f19] Format v1.3.7
⌃ [f6369f11] ForwardDiff v1.5.0
  [b38be410] FreeType v4.1.1
  [663a7486] FreeTypeAbstraction v0.10.8
  [069b7b12] FunctionWrappers v1.1.3
⌃ [77dc65aa] FunctionWrappersWrappers v1.13.0
  [46192b85] GPUArraysCore v0.2.2
⌃ [28b8d3ca] GR v0.73.27
⌃ [a0844989] Gamma v1.2.1
  [5c1252a2] GeometryBasics v0.5.13
  [a2bd30eb] Graphics v1.1.3
  [3955a311] GridLayoutBase v0.11.3
  [19dc6840] HCubature v1.8.0
  [076d061b] HashArrayMappedTries v0.2.0
  [5880b2e8] HelpPlots v1.1.1
⌅ [eafb193a] Highlights v0.5.3
  [34004b35] HypergeometricFunctions v0.3.31
  [2803e5a7] ImageAxes v0.6.12
  [c817782e] ImageBase v0.1.7
  [a09fc81d] ImageCore v0.10.5
  [82e4d734] ImageIO v0.6.10
  [bc367c6b] ImageMetadata v0.9.10
  [9b13fd28] IndirectArrays v1.0.0
  [d25df0c9] Inflate v0.1.5
  [842dd82b] InlineStrings v2.0.1
  [18e54dd8] IntegerMathUtils v0.1.4
⌃ [de52edbc] Integrals v5.5.4
  [a98d9a8b] Interpolations v0.16.3
⌃ [d1acc4aa] IntervalArithmetic v1.0.14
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
  [b835a17e] JpegTurbo v0.1.6
⌅ [63c18a36] KernelAbstractions v0.9.48
  [5ab0869b] KernelDensity v0.6.13
⌃ [ba0b0d4f] Krylov v0.10.12
⌃ [2faa5264] LHLFactorization v2.2.2
⌃ [929cbde3] LLVM v10.7.0
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.12
⌅ [73f95e8e] LatticeRules v0.0.2
⌃ [5078a376] LazyArrays v2.14.9
⌃ [21706172] LazyJLLWrappers v1.2.7
  [8cdb02fc] LazyModules v0.3.1
⌃ [87fe0de2] LineSearch v0.1.20
⌃ [7ed4a6bd] LinearSolve v5.18.3
  [2ab3a3ac] LogExpFunctions v1.0.6
⌃ [e6f89c97] LoggingExtras v1.2.0
⌃ [1914dd2f] MacroTools v0.5.16
  [ee78f7c6] Makie v0.24.17
  [dbb5928d] MappedArrays v0.4.3
  [0a4f8689] MathTeXEngine v0.6.9
⌃ [a3b82374] MatrixFactorizations v3.2.0
⌃ [bb5d69b7] MaybeInplace v0.1.8
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
⌅ [4886b29c] MonteCarloIntegration v0.3.1
  [e94cdb99] MosaicViews v0.3.4
⌃ [46d2c3a1] MuladdMacro v0.2.7
  [ffc61752] Mustache v1.1.0
⌃ [77ba4419] NaNMath v1.1.5
  [f09324ee] Netpbm v1.1.1
⌃ [8913a72c] NonlinearSolve v4.32.0
⌃ [be0214bd] NonlinearSolveBase v2.55.1
⌃ [5959db7a] NonlinearSolveFirstOrder v2.10.0
⌃ [9a2c21bd] NonlinearSolveQuasiNewton v1.15.3
⌃ [26075421] NonlinearSolveSpectralMethods v1.8.3
  [54ca160b] ODEInterface v0.5.2
⌃ [510215fc] Observables v0.5.5
  [6fe1bfb0] OffsetArrays v1.18.0
  [52e1d378] OpenEXR v0.3.3
⌃ [bca83a33] OptimizationBase v5.10.1
  [bac558e1] OrderedCollections v2.0.3
⌃ [1dea7af3] OrdinaryDiffEq v7.8.1
⌃ [6ad6398a] OrdinaryDiffEqBDF v2.4.14
⌃ [bbf590c4] OrdinaryDiffEqCore v4.19.1
⌃ [50262376] OrdinaryDiffEqDefault v2.6.2
⌃ [4302a76b] OrdinaryDiffEqDifferentiation v3.12.5
⌃ [1344f307] OrdinaryDiffEqLowOrderRK v2.2.6
⌃ [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.9.10
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.7.5
⌃ [b4bd8bb3] OrdinaryDiffEqRosenbrockTableaus v2.4.2
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.9.8
⌃ [b1df2697] OrdinaryDiffEqTsit5 v2.1.5
⌃ [79d7bb75] OrdinaryDiffEqVerner v2.4.2
  [90014a1f] PDMats v0.11.41
  [f57f5aa1] PNGFiles v0.4.5
  [19eb6ba3] Packing v0.5.1
  [5432bcbf] PaddedViews v0.5.12
⌅ [69de0a69] Parsers v2.8.11
⌃ [eebad327] PkgVersion v0.3.3
  [ccf2f8ad] PlotThemes v3.3.0
⌅ [995b91a9] PlotUtils v1.5.1
⌃ [91a5bcdd] Plots v1.41.8
⌃ [e409e4f3] PoissonRandom v0.4.14
  [647866c9] PolygonOps v0.1.2
  [2dfb63ee] PooledArrays v1.4.3
⌃ [d236fae5] PreallocationTools v1.7.1
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [27ebfcd6] Primes v0.5.7
  [92933f4c] ProgressMeter v1.13.0
  [43287f4e] PtrArrays v1.4.0
⌃ [0c0d3e7f] PureKLU v1.6.0
  [4b34888f] QOI v1.0.3
⌃ [1fd47b50] QuadGK v2.11.3
⌅ [8a4e6c94] QuasiMonteCarlo v0.4.4
  [b3c3ace0] RangeArrays v0.3.2
  [c84ed2f1] Ratios v0.4.5
⌃ [a3311ec8] ReactantCore v0.1.27
  [3cdcf5f2] RecipesBase v1.4.0
  [01d81517] RecipesPipeline v0.6.12
⌃ [731186ca] RecursiveArrayTools v4.5.6
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
⌃ [ae5879a3] ResettableStacks v1.4.0
⌃ [9fe22ead] RespecializeParams v1.3.0
  [79098fc4] Rmath v0.9.0
⌃ [47965b36] RootedTrees v2.27.0
⌃ [f2b01f46] Roots v3.0.15
⌃ [5eaf0fd0] RoundingEmulator v0.2.1
⌃ [7e49a35a] RuntimeGeneratedFunctions v0.5.27
⌃ [fdea26ae] SIMD v3.8.2
⌃ [0bca4576] SciMLBase v3.63.8
⌃ [b3e5b1b7] SciMLBenchmarkTools v1.2.0
⌃ [31c91b34] SciMLBenchmarks v0.2.1
⌃ [19f34311] SciMLJacobianOperators v0.1.20
⌃ [a6db7da4] SciMLLogging v2.1.0
⌃ [c0aeaf25] SciMLOperators v1.30.4
⌃ [431bcebd] SciMLPublic v1.3.0
⌃ [53ae85a6] SciMLStructures v1.10.6
  [7e506255] ScopedValues v1.6.2
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
⌃ [65257c39] ShaderAbstractions v0.5.1
  [992d4aef] Showoff v1.1.1
  [73760f76] SignedDistanceFields v0.4.1
⌃ [be0294bd] SimpleBoundaryValueDiffEq v1.6.0
⌃ [727e6d20] SimpleNonlinearSolve v2.14.6
  [699a6c99] SimpleTraits v0.9.6
⌃ [45858cf5] Sixel v0.1.6
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
⌃ [a57abbd0] SparseColumnPivotedQR v2.1.8
  [9f842d2f] SparseConnectivityTracer v1.2.5
⌃ [0a514795] SparseMatrixColorings v0.4.29
  [276daf66] SpecialFunctions v2.9.2
  [cae243ae] StackViews v0.1.2
⌃ [90137ffa] StaticArrays v1.9.25
  [1e83bf80] StaticArraysCore v1.4.5
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
  [2913bbd2] StatsBase v0.34.14
  [4c63d2b9] StatsFuns v2.3.1
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
⌃ [09ab397b] StructArrays v0.7.4
⌃ [2efcf032] SymbolicIndexingInterface v0.3.56
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [62fd8b95] TensorCore v0.1.1
  [731e570b] TiffImages v0.11.10
  [a759f4b9] TimerOutputs v1.2.3
  [3bb67fe8] TranscodingStreams v0.11.3
  [981d1d27] TriplotBase v0.1.0
  [781d530d] TruncatedStacktraces v1.4.0
  [1cfade01] UnicodeFun v0.4.1
⌃ [1986cc42] Unitful v1.29.0
  [013be700] UnsafeAtomics v0.4.0
  [41fe7b60] Unzip v0.2.0
  [44d3d7a6] Weave v0.10.12
  [e3aaa7dc] WebP v0.1.3
  [efce3f68] WoodburyMatrices v1.1.0
  [ddb6d928] YAML v0.4.18
⌃ [6e34b625] Bzip2_jll v1.0.9+0
  [4e9b3aee] CRlibm_jll v1.0.3+0
  [83423d85] Cairo_jll v1.18.8+1
  [a38c48d9] CoreMath_jll v0.1.0+0
  [ee1fde0b] Dbus_jll v1.16.2+0
⌅ [5ae413db] EarCut_jll v2.2.4+0
  [2702e6a9] EpollShim_jll v0.0.20230411+1
⌃ [2e619515] Expat_jll v2.10.0+0
⌃ [b22a6f82] FFMPEG_jll v9.0.2+0
⌃ [a3f928ae] Fontconfig_jll v2.18.4+0
⌅ [d7e528f0] FreeType2_jll v2.14.3+1
  [559328eb] FriBidi_jll v1.0.19+0
  [0656b61e] GLFW_jll v3.5.1+0
⌅ [d2c73de3] GR_jll v0.73.27+0
⌅ [b0724c58] GettextRuntime_jll v0.22.4+0
⌅ [61579ee1] Ghostscript_jll v9.55.1+0
  [59f7168a] Giflib_jll v6.1.3+0
⌃ [7746bdde] Glib_jll v2.90.1+0
  [3b182d85] Graphite2_jll v1.3.16+0
⌃ [2e76f6c2] HarfBuzz_jll v100.15001.0+0
  [905a6f67] Imath_jll v3.2.2+0
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
⌃ [aacddb02] JpegTurbo_jll v3.2.1+0
⌃ [c1c5ebd0] LAME_jll v3.100.3+0
⌃ [88015f11] LERC_jll v4.3.0+0
⌅ [dad2f222] LLVMExtra_jll v0.0.60+0
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
⌅ [e9f186c6] Libffi_jll v3.4.7+0
⌃ [7e76a0d4] Libglvnd_jll v1.7.1+1
⌃ [94ce4f54] Libiconv_jll v1.18.1
  [4b2f31a3] Libmount_jll v2.42.4+0
  [89763e89] Libtiff_jll v4.7.3+0
  [38a345b3] Libuuid_jll v2.42.4+0
  [856f044c] MKL_jll v2025.2.0+0
  [c771fb93] ODEInterface_jll v0.0.2+2
  [e7412a2a] Ogg_jll v1.3.6+0
  [6cdc7f73] OpenBLASConsistentFPCSR_jll v0.3.34+0
⌃ [18a262bb] OpenEXR_jll v3.5.4+0
⌅ [95196869] OpenJPH_jll v0.32.0+0
  [efe28fd5] OpenSpecFun_jll v0.5.6+0
  [91d4177d] Opus_jll v1.6.1+0
⌃ [36c8627f] Pango_jll v1.58.2+0
  [30392449] Pixman_jll v0.46.4+0
  [c0090381] Qt6Base_jll v6.10.2+2
  [629bc702] Qt6Declarative_jll v6.10.2+2
  [ce943373] Qt6ShaderTools_jll v6.10.2+1
  [6de9746b] Qt6Svg_jll v6.10.2+0
  [e99dba38] Qt6Wayland_jll v6.10.2+1
  [f50d1b31] Rmath_jll v0.5.2+0
  [a44049a8] Vulkan_Loader_jll v1.3.243+0
  [a2964d1f] Wayland_jll v1.24.0+0
⌃ [ffd25f8a] XZ_jll v5.8.4+0
  [f67eecfb] Xorg_libICE_jll v1.1.2+0
  [c834827a] Xorg_libSM_jll v1.2.6+0
⌃ [4f6342f7] Xorg_libX11_jll v1.8.14+0
  [0c0b7dd1] Xorg_libXau_jll v1.0.13+0
⌃ [935fb764] Xorg_libXcursor_jll v1.2.4+0
  [a3789734] Xorg_libXdmcp_jll v1.1.6+0
  [1082639a] Xorg_libXext_jll v1.3.8+0
  [d091e8ba] Xorg_libXfixes_jll v6.0.2+0
  [a51aa0fd] Xorg_libXi_jll v1.8.5+0
  [d1454406] Xorg_libXinerama_jll v1.1.7+0
  [ec84b674] Xorg_libXrandr_jll v1.5.6+0
  [ea2f1a96] Xorg_libXrender_jll v0.9.13+0
⌃ [a65dc6b1] Xorg_libpciaccess_jll v0.19.0+0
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
⌃ [3161d3a3] Zstd_jll v1.5.7+2
  [35ca27e7] eudev_jll v3.2.14+0
⌅ [214eeab7] fzf_jll v0.61.1+0
  [9a68df92] isoband_jll v0.2.4+0
  [a4ae2306] libaom_jll v3.15.3+0
  [0ac62f75] libass_jll v0.17.5+0
  [1183f4f0] libdecor_jll v0.2.2+0
⌃ [46979653] libdeflate_jll v1.26.0+1
  [8e53e030] libdrm_jll v2.4.134+0
  [2db6ffa8] libevdev_jll v1.13.4+0
⌅ [f638f0a6] libfdk_aac_jll v2.0.4+0
⌃ [36db933b] libinput_jll v1.28.1+0
  [b53b4c65] libpng_jll v1.6.59+1
  [075b6546] libsixel_jll v1.80.702+0
  [9a156e7d] libva_jll v2.24.1+0
  [f27f6e37] libvorbis_jll v1.3.8+0
  [c5f90fcd] libwebp_jll v1.6.1+0
  [009596ad] mtdev_jll v1.1.7+0
  [1317d2d5] oneTBB_jll v2023.1.0+0
⌅ [1270edf5] x264_jll v10164.0.1+0
⌅ [dfaa095f] x265_jll v4.1.0+0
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

