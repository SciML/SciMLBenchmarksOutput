---
author: "Chris Rackauckas"
title: "Bounded Nonlinear Solver Benchmarks"
---


This benchmark measures local solvers for box-constrained nonlinear roots and
nonlinear least squares: `NonlinearProblem` and `NonlinearLeastSquaresProblem`
with `lb`/`ub` set, which NonlinearSolve.jl handles natively through
`FastShortcutBoundedPolyalg` and the individual bounded algorithms
(`BoundedTrustRegion`, `BoundedGaussNewton`, `BoundedLevenbergMarquardt`,
`TrustRegionReflective`, `Dogbox`). It covers 79 problem/start/representation
combinations across 12 families. The boxes and starts are adaptations for this
comparison, not a claim to reproduce a canonical bounded benchmark suite.

The development cases cover Rosenbrock, Powell singular, Beale, Brown badly
scaled, exponential curve fitting, rank-deficient and underdetermined linear
systems, fixed variables, and nonlinear diffusion. The remaining cases cover
Freudenstein–Roth, Wood, Bard, Kowalik–Osborne, and automatic-Jacobian versions
of selected development cases. Diffusion sizes are 64, 256, and 1,024, with
sparse and matrix-free representations, interior roots and manufactured
active-bound stationary points, and two starts.

The classical residual definitions and data can be checked against the
[MINPACK least-squares test functions](https://www.netlib.org/minpack/ex/file17).
The two nonzero fitting reference costs were independently computed with
[SciPy least_squares](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html);
the remaining reference costs follow from exact roots, orthogonal projection
for fixed variables, or the manufactured diffusion stationarity equations.

# Setup

```julia
using NonlinearSolve, SciMLBase, LinearAlgebra, SparseArrays
using BenchmarkTools, LinearSolve, ADTypes, Statistics
using PrettyTables, CairoMakie, ForwardDiff, Test

BLAS.set_num_threads(1)
```




# Problems

Each case wraps a `NonlinearFunction` with its analytic Jacobian, optional
sparse `jac_prototype`, and JVP/VJP callbacks for matrix-free solves, in either
a `NonlinearProblem` (exact root) or a `NonlinearLeastSquaresProblem` (nonzero
residual), together with the independently computed reference cost used by the
acceptance check.

```julia
struct BoundedBenchmarkCase{P, J}
    name::String
    family::String
    representation::Symbol
    prob::P
    reference_cost::Float64
    jacobian::J
end

function bounded_case(
        name, family, f!, jac!, u0, p, lb, ub;
        root = false, representation = :dense, prototype = nothing,
        jvp = nothing, vjp = nothing, reference_cost = 0.0, analytic = true
    )
    resid_prototype = prototype === nothing ? nothing : zeros(size(prototype, 1))
    nf = NonlinearFunction{true}(
        f!; jac = analytic ? jac! : nothing,
        jac_prototype = prototype, resid_prototype, jvp, vjp
    )
    constructor = root ? NonlinearProblem : NonlinearLeastSquaresProblem
    prob = constructor(nf, copy(u0), p; lb, ub)
    return BoundedBenchmarkCase(name, family, representation, prob, reference_cost, jac!)
end
```

```
bounded_case (generic function with 1 method)
```



```julia
function bounded_rosenbrock!(r, u, p)
    for i in 1:2:length(u)
        r[i] = 10 * (u[i + 1] - u[i]^2)
        r[i + 1] = 1 - u[i]
    end
    return nothing
end

function bounded_rosenbrock_jac!(J, u, p)
    fill!(J, 0)
    for i in 1:2:length(u)
        J[i, i] = -20 * u[i]
        J[i, i + 1] = 10
        J[i + 1, i] = -1
    end
    return nothing
end

function bounded_powell!(r, u, p)
    r[1] = u[1] + 10 * u[2]
    r[2] = sqrt(5) * (u[3] - u[4])
    r[3] = (u[2] - 2 * u[3])^2
    r[4] = sqrt(10) * (u[1] - u[4])^2
    return nothing
end

function bounded_powell_jac!(J, u, p)
    fill!(J, 0)
    J[1, 1], J[1, 2] = 1, 10
    J[2, 3], J[2, 4] = sqrt(5), -sqrt(5)
    J[3, 2], J[3, 3] = 2 * (u[2] - 2 * u[3]), -4 * (u[2] - 2 * u[3])
    J[4, 1], J[4, 4] = 2 * sqrt(10) * (u[1] - u[4]), -2 * sqrt(10) * (u[1] - u[4])
    return nothing
end

function bounded_beale!(r, u, p)
    for (i, a) in enumerate((1.5, 2.25, 2.625))
        r[i] = a - u[1] * (1 - u[2]^i)
    end
    return nothing
end

function bounded_beale_jac!(J, u, p)
    for i in 1:3
        J[i, 1] = u[2]^i - 1
        J[i, 2] = i * u[1] * u[2]^(i - 1)
    end
    return nothing
end

function bounded_brown!(r, u, p)
    r[1] = u[1] - 1.0e6
    r[2] = u[2] - 2.0e-6
    r[3] = u[1] * u[2] - 2
    return nothing
end

function bounded_brown_jac!(J, u, p)
    fill!(J, 0)
    J[1, 1], J[2, 2], J[3, 1], J[3, 2] = 1, 1, u[2], u[1]
    return nothing
end

function bounded_exponential!(r, u, p)
    @. r = u[1] * exp(u[2] * p.t) + u[3] - p.y
    return nothing
end

function bounded_exponential_jac!(J, u, p)
    for i in eachindex(p.t)
        e = exp(u[2] * p.t[i])
        J[i, 1], J[i, 2], J[i, 3] = e, u[1] * p.t[i] * e, 1
    end
    return nothing
end

function bounded_linear!(r, u, p)
    mul!(r, p.A, u)
    r .-= p.b
    return nothing
end

bounded_linear_jac!(J, u, p) = copyto!(J, p.A)

function bounded_diffusion!(r, u, p)
    mul!(r, p.A, u)
    @. r += p.gamma * u^3 - p.b
    return nothing
end

function bounded_diffusion_jac!(J, u, p)
    copyto!(J, p.A)
    for i in eachindex(u)
        J[i, i] += 3 * p.gamma * u[i]^2
    end
    return nothing
end

function bounded_diffusion_jvp!(out, v, u, p)
    mul!(out, p.A, v)
    @. out += 3 * p.gamma * u^2 * v
    return nothing
end

function bounded_freudenstein_roth!(r, u, p)
    x, y = u
    r[1] = -13 + x + ((5 - y) * y - 2) * y
    r[2] = -29 + x + ((y + 1) * y - 14) * y
    return nothing
end

function bounded_freudenstein_roth_jac!(J, u, p)
    J[:, 1] .= 1
    J[1, 2] = -3 * u[2]^2 + 10 * u[2] - 2
    J[2, 2] = 3 * u[2]^2 + 2 * u[2] - 14
    return nothing
end

function bounded_wood!(r, u, p)
    r[1] = 10 * (u[2] - u[1]^2)
    r[2] = 1 - u[1]
    r[3] = sqrt(90) * (u[4] - u[3]^2)
    r[4] = 1 - u[3]
    r[5] = sqrt(10) * (u[2] + u[4] - 2)
    r[6] = (u[2] - u[4]) / sqrt(10)
    return nothing
end

function bounded_wood_jac!(J, u, p)
    fill!(J, 0)
    J[1, 1], J[1, 2], J[2, 1] = -20 * u[1], 10, -1
    J[3, 3], J[3, 4], J[4, 3] = -2 * sqrt(90) * u[3], sqrt(90), -1
    J[5, 2], J[5, 4] = sqrt(10), sqrt(10)
    J[6, 2], J[6, 4] = 1 / sqrt(10), -1 / sqrt(10)
    return nothing
end

function bounded_bard!(r, u, p)
    for i in eachindex(p)
        r[i] = p[i] - u[1] - i / (u[2] * (16 - i) + u[3] * min(i, 16 - i))
    end
    return nothing
end

function bounded_bard_jac!(J, u, p)
    for i in eachindex(p)
        v, w = 16 - i, min(i, 16 - i)
        d = u[2] * v + u[3] * w
        J[i, 1], J[i, 2], J[i, 3] = -1, i * v / d^2, i * w / d^2
    end
    return nothing
end

function bounded_kowalik!(r, u, p)
    @. r = p.y - u[1] * (p.x^2 + u[2] * p.x) / (p.x^2 + u[3] * p.x + u[4])
    return nothing
end

function bounded_kowalik_jac!(J, u, p)
    for (i, x) in enumerate(p.x)
        a, b = x^2 + u[2] * x, x^2 + u[3] * x + u[4]
        J[i, 1], J[i, 2] = -a / b, -u[1] * x / b
        J[i, 3], J[i, 4] = u[1] * a * x / b^2, u[1] * a / b^2
    end
    return nothing
end
```

```
bounded_kowalik_jac! (generic function with 1 method)
```





The case list combines these residuals with box bounds, starts, and
representations:

```julia
function bounded_benchmark_cases()
    cases = BoundedBenchmarkCase[]
    for n in (2, 20, 100), active in (false, true), start in (1, 2)
        lb, ub = fill(-2.0, n), fill(3.0, n)
        active && (ub[1:2:end] .= 0.5)
        u0 = repeat(start == 1 ? [-1.2, 1.0] : [0.0, 0.0], n ÷ 2)
        push!(
            cases, bounded_case(
                "rosenbrock_$(n)_$(active)_$(start)", "rosenbrock",
                bounded_rosenbrock!, bounded_rosenbrock_jac!, u0, nothing, lb, ub;
                root = !active, reference_cost = active ? n / 16 : 0.0
            )
        )
    end
    for (i, u0) in enumerate(([0.9, -0.8, 0.5, 0.8], [0.1, 0.1, 0.1, 0.1], [-1.0, 1.0, -1.0, 1.0]))
        push!(
            cases, bounded_case(
                "powell_$(i)", "singular", bounded_powell!,
                bounded_powell_jac!, u0, nothing, fill(-1.0, 4), ones(4); root = true
            )
        )
    end
    for (i, u0) in enumerate(([1.0, 0.1], [4.0, 1.0], [0.1, 0.9]))
        push!(
            cases, bounded_case(
                "beale_$(i)", "small_dense", bounded_beale!,
                bounded_beale_jac!, u0, nothing, zeros(2), [4.0, 1.0]; prototype = zeros(3, 2)
            )
        )
    end
    for (i, u0) in enumerate(([1.0, 1.0], [1.0e5, 0.1], [1.5e6, 1.0e-5]))
        push!(
            cases, bounded_case(
                "brown_$(i)", "badly_scaled", bounded_brown!,
                bounded_brown_jac!, u0, nothing, zeros(2), [2.0e6, 2.0]; prototype = zeros(3, 2)
            )
        )
    end
    for span in (0.2, 3.0), (i, u0) in enumerate(([1.0, -1.0, 0.5], [5.0, 0.0, 0.0], [0.1, -1.9, 0.9]))
        t = collect(range(0, span; length = 40))
        p = (; t, y = @. 2 * exp(-0.5 * t) + 0.1)
        push!(
            cases, bounded_case(
                "exponential_$(span)_$(i)", "curve_fit",
                bounded_exponential!, bounded_exponential_jac!, u0, p,
                [0.0, -2.0, 0.0], [5.0, 0.0, 1.0]; prototype = zeros(40, 3)
            )
        )
    end
    for (m, n, rank) in ((12, 8, 4), (4, 8, 4)), start in (0.1, 0.9)
        L = [sin(i * j) for i in 1:m, j in 1:rank]
        R = [cos(i * j) for i in 1:rank, j in 1:n]
        A = L * R
        p = (; A, b = A * collect(range(0.2, 0.8; length = n)))
        push!(
            cases, bounded_case(
                "linear_$(m)_$(n)_$(start)", "rank_deficient",
                bounded_linear!, bounded_linear_jac!, fill(start, n), p, zeros(n), ones(n);
                prototype = zeros(m, n)
            )
        )
    end
    for start in (0.1, 0.9)
        n = 20
        A = Matrix{Float64}(I, n, n)
        lb, ub = zeros(n), ones(n)
        lb[1:3:end] .= 0.4
        ub[1:3:end] .= 0.4
        target = clamp.(collect(range(-0.5, 1.5; length = n)), lb, ub)
        p = (; A, b = collect(range(-0.5, 1.5; length = n)))
        push!(
            cases, bounded_case(
                "fixed_$(start)", "fixed_variables",
                bounded_linear!, bounded_linear_jac!, clamp.(fill(start, n), lb, ub), p, lb, ub;
                reference_cost = sum(abs2, target - p.b) / 2
            )
        )
    end
    for n in (64, 256, 1024), active in (false, true), representation in (:sparse, :operator)
        A = spdiagm(-1 => fill(-1.0, n - 1), 0 => fill(3.0, n), 1 => fill(-1.0, n - 1))
        gamma = 0.1
        target = [0.5 + 0.25 * sin(i / n * pi) for i in 1:n]
        q = zeros(n)
        if active
            target[1:5:end] .= 1
            q[1:5:end] .= 0.1
            target[3:7:end] .= 0
            q[3:7:end] .= -0.1
        end
        J = A + spdiagm(0 => @. 3 * gamma * target^2)
        residual = -(J' \ q)
        p = (; A, gamma, b = A * target + gamma * target .^ 3 - residual)
        for start in (0.1, 0.9)
            push!(
                cases, bounded_case(
                    "diffusion_$(n)_$(active)_$(representation)_$(start)",
                    "diffusion", bounded_diffusion!, bounded_diffusion_jac!, fill(start, n), p,
                    zeros(n), ones(n); root = !active, representation, prototype = copy(A),
                    jvp = bounded_diffusion_jvp!, vjp = bounded_diffusion_jvp!,
                    reference_cost = sum(abs2, residual) / 2
                )
            )
        end
    end
    return cases
end

function bounded_validation_cases()
    cases = BoundedBenchmarkCase[]
    for (i, u0) in enumerate(([0.5, -2.0], [10.0, -1.0], [1.0, 1.0], [4.0, 3.0]))
        push!(
            cases, bounded_case(
                "freudenstein_roth_$(i)", "nonconvex_root",
                bounded_freudenstein_roth!, bounded_freudenstein_roth_jac!, u0, nothing,
                [-5.0, -5.0], [20.0, 5.0]; root = true
            )
        )
    end
    for (i, u0) in enumerate(([-3.0, -1.0, -3.0, -1.0], [-1.2, 1.0, -1.2, 1.0], [2.0, 3.0, 2.0, 3.0], [0.0, 0.5, 0.0, 0.5]))
        push!(
            cases, bounded_case(
                "wood_$(i)", "wood", bounded_wood!, bounded_wood_jac!,
                u0, nothing, [-3.0, -1.0, -3.0, -1.0], [3.0, 4.0, 3.0, 4.0]; prototype = zeros(6, 4)
            )
        )
    end
    y_bard = [0.14, 0.18, 0.22, 0.25, 0.29, 0.32, 0.35, 0.39, 0.37, 0.58, 0.73, 0.96, 1.34, 2.1, 4.39]
    for (i, u0) in enumerate(([1.0, 1.0, 1.0], [0.1, 5.0, 5.0], [0.0, 0.1, 0.1], [4.0, 9.0, 0.1]))
        push!(
            cases, bounded_case(
                "bard_$(i)", "nonzero_residual_fit", bounded_bard!,
                bounded_bard_jac!, u0, y_bard, [0.0, 0.01, 0.01], [5.0, 10.0, 10.0];
                prototype = zeros(15, 3), reference_cost = 0.00410743865328949
            )
        )
    end
    p = (;
        x = [4.0, 2.0, 1.0, 0.5, 0.25, 0.167, 0.125, 0.1, 0.0833, 0.0714, 0.0625],
        y = [0.1957, 0.1947, 0.1735, 0.16, 0.0844, 0.0627, 0.0456, 0.0342, 0.0323, 0.0235, 0.0246],
    )
    for (i, u0) in enumerate(([0.25, 0.39, 0.415, 0.39], [1.0, 1.0, 1.0, 1.0], [0.01, 4.0, 4.0, 0.01], [0.5, 0.01, 0.01, 4.0]))
        push!(
            cases, bounded_case(
                "kowalik_$(i)", "nonzero_residual_fit", bounded_kowalik!,
                bounded_kowalik_jac!, u0, p, fill(0.001, 4), fill(5.0, 4);
                prototype = zeros(11, 4), reference_cost = 0.00015375280192461965
            )
        )
    end
    ad_cases = (
        "rosenbrock_2_false_1", "rosenbrock_20_false_1", "rosenbrock_100_false_1",
        "rosenbrock_2_true_2", "exponential_3.0_1", "exponential_0.2_3",
    )
    for case in bounded_benchmark_cases()
        case.name in ad_cases || continue
        prob = case.prob
        push!(
            cases, bounded_case(
                "ad_$(case.name)", "automatic_jacobian", prob.f.f,
                case.jacobian, prob.u0, prob.p, prob.lb, prob.ub; root = prob isa NonlinearProblem,
                prototype = prob.f.jac_prototype, reference_cost = case.reference_cost, analytic = false
            )
        )
    end
    return cases
end
```

```
bounded_validation_cases (generic function with 1 method)
```





# Acceptance criteria

A successful return code alone is insufficient. Acceptance additionally
requires every coordinate to be feasible, plus:

- Root problems: maximum absolute residual at most `1e-6`.
- Least squares: infinity norm of `u - clamp(u - J'r, lb, ub)` at most `1e-5`,
  and `sum(abs2, r)/2` no more than `reference_cost + 1e-8 * max(1, reference_cost)`.

Residuals and analytic Jacobians are recomputed outside the timed solve:

```julia
function bounded_benchmark_metrics(case, sol)
    prob = case.prob
    u = sol.u
    r = similar(sol.resid)
    prob.f(r, u, prob.p)
    J = prob.f.jac_prototype === nothing ? zeros(length(r), length(u)) : copy(prob.f.jac_prototype)
    case.jacobian(J, u, prob.p)
    gradient = J' * r
    projected = u .- clamp.(u .- gradient, prob.lb, prob.ub)
    cost = sum(abs2, r) / 2
    feasible = all(prob.lb .<= u .<= prob.ub)
    root = prob isa NonlinearProblem
    accurate = root ? maximum(abs, r) <= 1.0e-6 :
        maximum(abs, projected) <= 1.0e-5 && cost <= case.reference_cost + 1.0e-8 * max(1, case.reference_cost)
    return (;
        passed = SciMLBase.successful_retcode(sol) && feasible && accurate,
        feasible, cost, residual = maximum(abs, r), stationarity = maximum(abs, projected),
    )
end
```

```
bounded_benchmark_metrics (generic function with 1 method)
```





# Solver configurations

Each case is solved by the bounded default `FastShortcutBoundedPolyalg`, the
seven individual native bounded configurations, two transformed baselines
(`LevenbergMarquardt` and `TrustRegion` through the automatic variable
transformation), and the previous unbounded default polyalgorithm. Matrix-free
cases use `KrylovJL_LSMR()` with analytic JVP/VJP callbacks; other cases use
the default linear solver, with a sparse Jacobian prototype where supplied.
All solves use `maxiters = 1000` and `abstol = reltol = 1e-9`; for
polyalgorithms the iteration budget applies to each attempted stage.

Each configuration is solved once before timing. BenchmarkTools then records
the median of up to five single-evaluation samples with a 60-second sampling
budget. Compilation is excluded, and Julia and BLAS each use one thread.

```julia
function bounded_benchmark_algorithms(case)
    linsolve = case.representation == :operator ? KrylovJL_LSMR() : nothing
    kwargs = (; linsolve, autodiff = AutoForwardDiff())
    legacy = case.prob isa NonlinearProblem ?
        FastShortcutNonlinearPolyalg(; kwargs..., must_use_jacobian = Val(SciMLBase.has_jac(case.prob.f)), u0_len = length(case.prob.u0)) :
        FastShortcutNLLSPolyalg(; kwargs...)
    return [
        "bounded_default" => FastShortcutBoundedPolyalg(; kwargs...),
        "bounded_trust_region" => BoundedTrustRegion(; kwargs...),
        "reflective" => TrustRegionReflective(; kwargs...),
        "bounded_lm" => BoundedLevenbergMarquardt(; kwargs...),
        "dogbox" => Dogbox(; kwargs...),
        "gn_linesearch" => BoundedGaussNewton(; kwargs...),
        "gn_trustregion" => BoundedGaussNewton(; kwargs..., globalization = :trustregion),
        "gn_hybrid" => BoundedGaussNewton(; kwargs..., globalization = :trustregion_linesearch),
        "transformed_lm" => LevenbergMarquardt(; kwargs...),
        "transformed_trust_region" => TrustRegion(; kwargs...),
        "legacy_default" => legacy,
    ]
end

const SOLVE_KWARGS = (abstol = 1.0e-9, reltol = 1.0e-9, maxiters = 1000)

function result_prefix(case, name)
    prob = case.prob
    return (;
        case = case.name, family = case.family, representation = case.representation,
        kind = prob isa NonlinearProblem ? :root : :least_squares,
        n = length(prob.u0),
        m = prob.f.resid_prototype === nothing ? length(prob.u0) : length(prob.f.resid_prototype),
        algorithm = name,
    )
end

function result_row(case, name, sol, metrics, trial)
    estimate = median(trial)
    return (;
        result_prefix(case, name)..., passed = metrics.passed, retcode = Symbol(string(sol.retcode)),
        time_ns = estimate.time, memory = estimate.memory, allocs = estimate.allocs,
        cost = metrics.cost, residual = metrics.residual, stationarity = metrics.stationarity,
        feasible = metrics.feasible, error = "", samples = length(trial.times),
    )
end

function error_row(case, name, err)
    return (;
        result_prefix(case, name)..., passed = false, retcode = :Exception,
        time_ns = Inf, memory = 0, allocs = 0, cost = Inf, residual = Inf,
        stationarity = Inf, feasible = false, error = sprint(showerror, err), samples = 0,
    )
end

function benchmark_row(case, name, alg; samples)
    prob = case.prob
    try
        sol = solve(prob, alg; SOLVE_KWARGS...)
        metrics = bounded_benchmark_metrics(case, sol)
        trial = @benchmark solve($prob, $alg; abstol = 1.0e-9, reltol = 1.0e-9, maxiters = 1000) samples = samples evals = 1 seconds = 60
        return result_row(case, name, sol, metrics, trial)
    catch err
        return error_row(case, name, err)
    end
end

function benchmark_cases(cases; samples, algorithm_pattern = "")
    rows = mapreduce(vcat, cases) do case
        selected = filter(bounded_benchmark_algorithms(case)) do (name, _)
            if algorithm_pattern == "native"
                name in (
                    "bounded_trust_region", "reflective", "bounded_lm", "dogbox",
                    "gn_linesearch", "gn_trustregion", "gn_hybrid",
                )
            elseif algorithm_pattern == "baseline"
                name in ("transformed_lm", "transformed_trust_region", "legacy_default")
            else
                occursin(algorithm_pattern, name)
            end
        end
        map(selected) do (name, alg)
            row = benchmark_row(case, name, alg; samples)
            println(case.name, " / ", name, ": ", row.passed ? "pass" : "FAIL", " (", row.retcode, ")")
            row
        end
    end
    return rows
end
```

```
benchmark_cases (generic function with 1 method)
```





# Benchmark

```julia
cases = vcat(bounded_benchmark_cases(), bounded_validation_cases())
println(length(cases), " cases")
```

```
79 cases
```





Every analytic benchmark Jacobian is checked against ForwardDiff:

```julia
@testset "Benchmark analytic Jacobians" begin
    for case in cases
        prob = case.prob
        f = function (u)
            r = prob.f.resid_prototype === nothing ? similar(u) : similar(u, length(prob.f.resid_prototype))
            prob.f(r, u, prob.p)
            return r
        end
        expected = ForwardDiff.jacobian(f, prob.u0)
        actual = zero(expected)
        case.jacobian(actual, prob.u0, prob.p)
        @test all(isapprox.(actual, expected; atol = 1.0e-10, rtol = 1.0e-10))
    end
end
```

```
Test Summary:                | Pass  Total  Time
Benchmark analytic Jacobians |   79     79  7.8s
Test.DefaultTestSet("Benchmark analytic Jacobians", Any[], 79, false, false
, true, 1.798134075567891e9, 1.798134083365788e9, false, "/home/fleet/.loca
l/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmar
ks.jl/benchmarks/NonlinearProblem/bounded_solvers.jmd", Random.Xoshiro(0x59
afe7554cd78f29, 0xf31443d908bcf415, 0x40e639f226502843, 0xc661c8b50238c4b4,
 0xe418518e362c95a3))
```



```julia
rows = benchmark_cases(cases; samples = 5)
```

```
rosenbrock_2_false_1 / bounded_default: pass (Success)
rosenbrock_2_false_1 / bounded_trust_region: pass (Success)
rosenbrock_2_false_1 / reflective: pass (Success)
rosenbrock_2_false_1 / bounded_lm: pass (Success)
rosenbrock_2_false_1 / dogbox: pass (Success)
rosenbrock_2_false_1 / gn_linesearch: pass (Success)
rosenbrock_2_false_1 / gn_trustregion: pass (Success)
rosenbrock_2_false_1 / gn_hybrid: pass (Success)
rosenbrock_2_false_1 / transformed_lm: pass (Success)
rosenbrock_2_false_1 / transformed_trust_region: pass (Success)
rosenbrock_2_false_1 / legacy_default: pass (Success)
rosenbrock_2_false_2 / bounded_default: pass (Success)
rosenbrock_2_false_2 / bounded_trust_region: pass (Success)
rosenbrock_2_false_2 / reflective: pass (Success)
rosenbrock_2_false_2 / bounded_lm: pass (Success)
rosenbrock_2_false_2 / dogbox: pass (Success)
rosenbrock_2_false_2 / gn_linesearch: pass (Success)
rosenbrock_2_false_2 / gn_trustregion: pass (Success)
rosenbrock_2_false_2 / gn_hybrid: pass (Success)
rosenbrock_2_false_2 / transformed_lm: pass (Success)
rosenbrock_2_false_2 / transformed_trust_region: pass (Success)
rosenbrock_2_false_2 / legacy_default: pass (Success)
rosenbrock_2_true_1 / bounded_default: pass (Success)
rosenbrock_2_true_1 / bounded_trust_region: pass (Success)
rosenbrock_2_true_1 / reflective: pass (Success)
rosenbrock_2_true_1 / bounded_lm: pass (Success)
rosenbrock_2_true_1 / dogbox: pass (Success)
rosenbrock_2_true_1 / gn_linesearch: pass (Success)
rosenbrock_2_true_1 / gn_trustregion: pass (Success)
rosenbrock_2_true_1 / gn_hybrid: pass (Success)
rosenbrock_2_true_1 / transformed_lm: pass (StalledSuccess)
rosenbrock_2_true_1 / transformed_trust_region: pass (StalledSuccess)
rosenbrock_2_true_1 / legacy_default: FAIL (MaxIters)
rosenbrock_2_true_2 / bounded_default: pass (Success)
rosenbrock_2_true_2 / bounded_trust_region: pass (Success)
rosenbrock_2_true_2 / reflective: pass (Success)
rosenbrock_2_true_2 / bounded_lm: pass (Success)
rosenbrock_2_true_2 / dogbox: pass (Success)
rosenbrock_2_true_2 / gn_linesearch: pass (Success)
rosenbrock_2_true_2 / gn_trustregion: pass (Success)
rosenbrock_2_true_2 / gn_hybrid: pass (Success)
rosenbrock_2_true_2 / transformed_lm: pass (StalledSuccess)
rosenbrock_2_true_2 / transformed_trust_region: pass (StalledSuccess)
rosenbrock_2_true_2 / legacy_default: pass (StalledSuccess)
rosenbrock_20_false_1 / bounded_default: pass (Success)
rosenbrock_20_false_1 / bounded_trust_region: pass (Success)
rosenbrock_20_false_1 / reflective: pass (Success)
rosenbrock_20_false_1 / bounded_lm: pass (Success)
rosenbrock_20_false_1 / dogbox: pass (Success)
rosenbrock_20_false_1 / gn_linesearch: pass (Success)
rosenbrock_20_false_1 / gn_trustregion: pass (Success)
rosenbrock_20_false_1 / gn_hybrid: pass (Success)
rosenbrock_20_false_1 / transformed_lm: pass (Success)
rosenbrock_20_false_1 / transformed_trust_region: pass (Success)
rosenbrock_20_false_1 / legacy_default: pass (Success)
rosenbrock_20_false_2 / bounded_default: pass (Success)
rosenbrock_20_false_2 / bounded_trust_region: pass (Success)
rosenbrock_20_false_2 / reflective: pass (Success)
rosenbrock_20_false_2 / bounded_lm: pass (Success)
rosenbrock_20_false_2 / dogbox: pass (Success)
rosenbrock_20_false_2 / gn_linesearch: pass (Success)
rosenbrock_20_false_2 / gn_trustregion: pass (Success)
rosenbrock_20_false_2 / gn_hybrid: pass (Success)
rosenbrock_20_false_2 / transformed_lm: pass (Success)
rosenbrock_20_false_2 / transformed_trust_region: pass (Success)
rosenbrock_20_false_2 / legacy_default: pass (Success)
rosenbrock_20_true_1 / bounded_default: pass (Success)
rosenbrock_20_true_1 / bounded_trust_region: pass (Success)
rosenbrock_20_true_1 / reflective: pass (Success)
rosenbrock_20_true_1 / bounded_lm: pass (Success)
rosenbrock_20_true_1 / dogbox: pass (Success)
rosenbrock_20_true_1 / gn_linesearch: pass (Success)
rosenbrock_20_true_1 / gn_trustregion: pass (Success)
rosenbrock_20_true_1 / gn_hybrid: pass (Success)
rosenbrock_20_true_1 / transformed_lm: FAIL (MaxIters)
rosenbrock_20_true_1 / transformed_trust_region: pass (StalledSuccess)
rosenbrock_20_true_1 / legacy_default: FAIL (MaxIters)
rosenbrock_20_true_2 / bounded_default: pass (Success)
rosenbrock_20_true_2 / bounded_trust_region: pass (Success)
rosenbrock_20_true_2 / reflective: pass (Success)
rosenbrock_20_true_2 / bounded_lm: pass (Success)
rosenbrock_20_true_2 / dogbox: pass (Success)
rosenbrock_20_true_2 / gn_linesearch: pass (Success)
rosenbrock_20_true_2 / gn_trustregion: pass (Success)
rosenbrock_20_true_2 / gn_hybrid: pass (Success)
rosenbrock_20_true_2 / transformed_lm: FAIL (MaxIters)
rosenbrock_20_true_2 / transformed_trust_region: pass (StalledSuccess)
rosenbrock_20_true_2 / legacy_default: pass (StalledSuccess)
rosenbrock_100_false_1 / bounded_default: pass (Success)
rosenbrock_100_false_1 / bounded_trust_region: pass (Success)
rosenbrock_100_false_1 / reflective: pass (Success)
rosenbrock_100_false_1 / bounded_lm: pass (Success)
rosenbrock_100_false_1 / dogbox: pass (Success)
rosenbrock_100_false_1 / gn_linesearch: pass (Success)
rosenbrock_100_false_1 / gn_trustregion: pass (Success)
rosenbrock_100_false_1 / gn_hybrid: pass (Success)
rosenbrock_100_false_1 / transformed_lm: pass (Success)
rosenbrock_100_false_1 / transformed_trust_region: pass (Success)
rosenbrock_100_false_1 / legacy_default: pass (Success)
rosenbrock_100_false_2 / bounded_default: pass (Success)
rosenbrock_100_false_2 / bounded_trust_region: pass (Success)
rosenbrock_100_false_2 / reflective: pass (Success)
rosenbrock_100_false_2 / bounded_lm: pass (Success)
rosenbrock_100_false_2 / dogbox: pass (Success)
rosenbrock_100_false_2 / gn_linesearch: pass (Success)
rosenbrock_100_false_2 / gn_trustregion: pass (Success)
rosenbrock_100_false_2 / gn_hybrid: pass (Success)
rosenbrock_100_false_2 / transformed_lm: pass (Success)
rosenbrock_100_false_2 / transformed_trust_region: pass (Success)
rosenbrock_100_false_2 / legacy_default: pass (Success)
rosenbrock_100_true_1 / bounded_default: pass (Success)
rosenbrock_100_true_1 / bounded_trust_region: pass (Success)
rosenbrock_100_true_1 / reflective: pass (Success)
rosenbrock_100_true_1 / bounded_lm: FAIL (Stalled)
rosenbrock_100_true_1 / dogbox: pass (Success)
rosenbrock_100_true_1 / gn_linesearch: pass (Success)
rosenbrock_100_true_1 / gn_trustregion: pass (Success)
rosenbrock_100_true_1 / gn_hybrid: pass (Success)
rosenbrock_100_true_1 / transformed_lm: FAIL (MaxIters)
rosenbrock_100_true_1 / transformed_trust_region: pass (StalledSuccess)
rosenbrock_100_true_1 / legacy_default: FAIL (MaxIters)
rosenbrock_100_true_2 / bounded_default: pass (Success)
rosenbrock_100_true_2 / bounded_trust_region: pass (Success)
rosenbrock_100_true_2 / reflective: pass (Success)
rosenbrock_100_true_2 / bounded_lm: FAIL (Stalled)
rosenbrock_100_true_2 / dogbox: pass (Success)
rosenbrock_100_true_2 / gn_linesearch: pass (Success)
rosenbrock_100_true_2 / gn_trustregion: pass (Success)
rosenbrock_100_true_2 / gn_hybrid: pass (Success)
rosenbrock_100_true_2 / transformed_lm: FAIL (MaxIters)
rosenbrock_100_true_2 / transformed_trust_region: pass (StalledSuccess)
rosenbrock_100_true_2 / legacy_default: pass (StalledSuccess)
powell_1 / bounded_default: pass (Success)
powell_1 / bounded_trust_region: pass (Success)
powell_1 / reflective: pass (Success)
powell_1 / bounded_lm: pass (Success)
powell_1 / dogbox: pass (Success)
powell_1 / gn_linesearch: pass (Success)
powell_1 / gn_trustregion: pass (Success)
powell_1 / gn_hybrid: pass (Success)
powell_1 / transformed_lm: pass (Success)
powell_1 / transformed_trust_region: pass (Success)
powell_1 / legacy_default: pass (Success)
powell_2 / bounded_default: pass (Success)
powell_2 / bounded_trust_region: pass (Success)
powell_2 / reflective: pass (Success)
powell_2 / bounded_lm: pass (Success)
powell_2 / dogbox: pass (Success)
powell_2 / gn_linesearch: pass (Success)
powell_2 / gn_trustregion: pass (Success)
powell_2 / gn_hybrid: pass (Success)
powell_2 / transformed_lm: pass (Success)
powell_2 / transformed_trust_region: pass (Success)
powell_2 / legacy_default: pass (Success)
powell_3 / bounded_default: pass (Success)
powell_3 / bounded_trust_region: pass (Success)
powell_3 / reflective: pass (Success)
powell_3 / bounded_lm: pass (Success)
powell_3 / dogbox: pass (Success)
powell_3 / gn_linesearch: pass (Success)
powell_3 / gn_trustregion: pass (Success)
powell_3 / gn_hybrid: pass (Success)
powell_3 / transformed_lm: FAIL (Stalled)
powell_3 / transformed_trust_region: pass (Success)
powell_3 / legacy_default: pass (Success)
beale_1 / bounded_default: pass (Success)
beale_1 / bounded_trust_region: pass (Success)
beale_1 / reflective: pass (Success)
beale_1 / bounded_lm: pass (Success)
beale_1 / dogbox: pass (Success)
beale_1 / gn_linesearch: pass (Success)
beale_1 / gn_trustregion: pass (Success)
beale_1 / gn_hybrid: pass (Success)
beale_1 / transformed_lm: pass (Success)
beale_1 / transformed_trust_region: pass (Success)
beale_1 / legacy_default: pass (Success)
beale_2 / bounded_default: pass (Success)
beale_2 / bounded_trust_region: pass (Success)
beale_2 / reflective: pass (Success)
beale_2 / bounded_lm: pass (Success)
beale_2 / dogbox: pass (Success)
beale_2 / gn_linesearch: pass (Success)
beale_2 / gn_trustregion: pass (Success)
beale_2 / gn_hybrid: pass (Success)
beale_2 / transformed_lm: FAIL (StalledSuccess)
beale_2 / transformed_trust_region: pass (Success)
beale_2 / legacy_default: pass (Success)
beale_3 / bounded_default: pass (Success)
beale_3 / bounded_trust_region: pass (Success)
beale_3 / reflective: pass (Success)
beale_3 / bounded_lm: pass (Success)
beale_3 / dogbox: pass (Success)
beale_3 / gn_linesearch: pass (Success)
beale_3 / gn_trustregion: pass (Success)
beale_3 / gn_hybrid: pass (Success)
beale_3 / transformed_lm: pass (Success)
beale_3 / transformed_trust_region: pass (Success)
beale_3 / legacy_default: pass (Success)
brown_1 / bounded_default: pass (Success)
brown_1 / bounded_trust_region: pass (Success)
brown_1 / reflective: pass (Success)
brown_1 / bounded_lm: pass (Success)
brown_1 / dogbox: pass (Success)
brown_1 / gn_linesearch: pass (Success)
brown_1 / gn_trustregion: pass (Success)
brown_1 / gn_hybrid: pass (Success)
brown_1 / transformed_lm: pass (Success)
brown_1 / transformed_trust_region: pass (Success)
brown_1 / legacy_default: pass (Success)
brown_2 / bounded_default: pass (Success)
brown_2 / bounded_trust_region: pass (Success)
brown_2 / reflective: pass (Success)
brown_2 / bounded_lm: pass (Success)
brown_2 / dogbox: pass (Success)
brown_2 / gn_linesearch: pass (Success)
brown_2 / gn_trustregion: pass (Success)
brown_2 / gn_hybrid: pass (Success)
brown_2 / transformed_lm: pass (StalledSuccess)
brown_2 / transformed_trust_region: pass (Success)
brown_2 / legacy_default: pass (Success)
brown_3 / bounded_default: pass (Success)
brown_3 / bounded_trust_region: pass (Success)
brown_3 / reflective: pass (Success)
brown_3 / bounded_lm: pass (Success)
brown_3 / dogbox: pass (Success)
brown_3 / gn_linesearch: pass (Success)
brown_3 / gn_trustregion: pass (Success)
brown_3 / gn_hybrid: pass (Success)
brown_3 / transformed_lm: pass (Success)
brown_3 / transformed_trust_region: pass (Success)
brown_3 / legacy_default: pass (Success)
exponential_0.2_1 / bounded_default: pass (Success)
exponential_0.2_1 / bounded_trust_region: pass (Success)
exponential_0.2_1 / reflective: pass (Success)
exponential_0.2_1 / bounded_lm: pass (Success)
exponential_0.2_1 / dogbox: pass (Success)
exponential_0.2_1 / gn_linesearch: pass (Success)
exponential_0.2_1 / gn_trustregion: pass (Success)
exponential_0.2_1 / gn_hybrid: pass (Success)
exponential_0.2_1 / transformed_lm: pass (Success)
exponential_0.2_1 / transformed_trust_region: pass (Success)
exponential_0.2_1 / legacy_default: pass (Success)
exponential_0.2_2 / bounded_default: pass (Success)
exponential_0.2_2 / bounded_trust_region: pass (Success)
exponential_0.2_2 / reflective: pass (Success)
exponential_0.2_2 / bounded_lm: pass (Success)
exponential_0.2_2 / dogbox: pass (Success)
exponential_0.2_2 / gn_linesearch: pass (Success)
exponential_0.2_2 / gn_trustregion: pass (Success)
exponential_0.2_2 / gn_hybrid: pass (Success)
exponential_0.2_2 / transformed_lm: FAIL (StalledSuccess)
exponential_0.2_2 / transformed_trust_region: FAIL (StalledSuccess)
exponential_0.2_2 / legacy_default: FAIL (StalledSuccess)
exponential_0.2_3 / bounded_default: pass (Success)
exponential_0.2_3 / bounded_trust_region: pass (Success)
exponential_0.2_3 / reflective: pass (Success)
exponential_0.2_3 / bounded_lm: pass (Success)
exponential_0.2_3 / dogbox: pass (Success)
exponential_0.2_3 / gn_linesearch: pass (Success)
exponential_0.2_3 / gn_trustregion: pass (Success)
exponential_0.2_3 / gn_hybrid: pass (Success)
exponential_0.2_3 / transformed_lm: pass (Success)
exponential_0.2_3 / transformed_trust_region: FAIL (StalledSuccess)
exponential_0.2_3 / legacy_default: pass (Success)
exponential_3.0_1 / bounded_default: pass (Success)
exponential_3.0_1 / bounded_trust_region: pass (Success)
exponential_3.0_1 / reflective: pass (Success)
exponential_3.0_1 / bounded_lm: pass (Success)
exponential_3.0_1 / dogbox: pass (Success)
exponential_3.0_1 / gn_linesearch: pass (Success)
exponential_3.0_1 / gn_trustregion: pass (Success)
exponential_3.0_1 / gn_hybrid: pass (Success)
exponential_3.0_1 / transformed_lm: pass (Success)
exponential_3.0_1 / transformed_trust_region: pass (Success)
exponential_3.0_1 / legacy_default: pass (Success)
exponential_3.0_2 / bounded_default: pass (Success)
exponential_3.0_2 / bounded_trust_region: pass (Success)
exponential_3.0_2 / reflective: pass (Success)
exponential_3.0_2 / bounded_lm: pass (Success)
exponential_3.0_2 / dogbox: pass (Success)
exponential_3.0_2 / gn_linesearch: pass (Success)
exponential_3.0_2 / gn_trustregion: pass (Success)
exponential_3.0_2 / gn_hybrid: pass (Success)
exponential_3.0_2 / transformed_lm: FAIL (StalledSuccess)
exponential_3.0_2 / transformed_trust_region: pass (Success)
exponential_3.0_2 / legacy_default: pass (Success)
exponential_3.0_3 / bounded_default: pass (Success)
exponential_3.0_3 / bounded_trust_region: pass (Success)
exponential_3.0_3 / reflective: pass (Success)
exponential_3.0_3 / bounded_lm: pass (Success)
exponential_3.0_3 / dogbox: pass (Success)
exponential_3.0_3 / gn_linesearch: pass (Success)
exponential_3.0_3 / gn_trustregion: pass (Success)
exponential_3.0_3 / gn_hybrid: pass (Success)
exponential_3.0_3 / transformed_lm: pass (Success)
exponential_3.0_3 / transformed_trust_region: pass (Success)
exponential_3.0_3 / legacy_default: pass (Success)
linear_12_8_0.1 / bounded_default: pass (Success)
linear_12_8_0.1 / bounded_trust_region: pass (Success)
linear_12_8_0.1 / reflective: pass (Success)
linear_12_8_0.1 / bounded_lm: pass (Success)
linear_12_8_0.1 / dogbox: pass (Success)
linear_12_8_0.1 / gn_linesearch: pass (Success)
linear_12_8_0.1 / gn_trustregion: pass (Success)
linear_12_8_0.1 / gn_hybrid: pass (Success)
linear_12_8_0.1 / transformed_lm: pass (Success)
linear_12_8_0.1 / transformed_trust_region: pass (Success)
linear_12_8_0.1 / legacy_default: pass (Success)
linear_12_8_0.9 / bounded_default: pass (Success)
linear_12_8_0.9 / bounded_trust_region: pass (Success)
linear_12_8_0.9 / reflective: pass (Success)
linear_12_8_0.9 / bounded_lm: pass (Success)
linear_12_8_0.9 / dogbox: pass (Success)
linear_12_8_0.9 / gn_linesearch: pass (Success)
linear_12_8_0.9 / gn_trustregion: pass (Success)
linear_12_8_0.9 / gn_hybrid: pass (Success)
linear_12_8_0.9 / transformed_lm: pass (Success)
linear_12_8_0.9 / transformed_trust_region: pass (Success)
linear_12_8_0.9 / legacy_default: pass (Success)
linear_4_8_0.1 / bounded_default: pass (Success)
linear_4_8_0.1 / bounded_trust_region: pass (Success)
linear_4_8_0.1 / reflective: pass (Success)
linear_4_8_0.1 / bounded_lm: pass (Success)
linear_4_8_0.1 / dogbox: pass (Success)
linear_4_8_0.1 / gn_linesearch: pass (Success)
linear_4_8_0.1 / gn_trustregion: pass (Success)
linear_4_8_0.1 / gn_hybrid: pass (Success)
linear_4_8_0.1 / transformed_lm: pass (Success)
linear_4_8_0.1 / transformed_trust_region: pass (Success)
linear_4_8_0.1 / legacy_default: pass (Success)
linear_4_8_0.9 / bounded_default: pass (Success)
linear_4_8_0.9 / bounded_trust_region: FAIL (MaxIters)
linear_4_8_0.9 / reflective: pass (Success)
linear_4_8_0.9 / bounded_lm: pass (Success)
linear_4_8_0.9 / dogbox: pass (Success)
linear_4_8_0.9 / gn_linesearch: pass (Success)
linear_4_8_0.9 / gn_trustregion: pass (Success)
linear_4_8_0.9 / gn_hybrid: pass (Success)
linear_4_8_0.9 / transformed_lm: pass (Success)
linear_4_8_0.9 / transformed_trust_region: pass (Success)
linear_4_8_0.9 / legacy_default: pass (Success)
fixed_0.1 / bounded_default: pass (Success)
fixed_0.1 / bounded_trust_region: pass (Success)
fixed_0.1 / reflective: pass (Success)
fixed_0.1 / bounded_lm: pass (Success)
fixed_0.1 / dogbox: pass (Success)
fixed_0.1 / gn_linesearch: pass (Success)
fixed_0.1 / gn_trustregion: pass (Success)
fixed_0.1 / gn_hybrid: pass (Success)
fixed_0.1 / transformed_lm: FAIL (MaxIters)
fixed_0.1 / transformed_trust_region: FAIL (InternalLinearSolveFailed)
fixed_0.1 / legacy_default: FAIL (InternalLinearSolveFailed)
fixed_0.9 / bounded_default: pass (Success)
fixed_0.9 / bounded_trust_region: pass (Success)
fixed_0.9 / reflective: pass (Success)
fixed_0.9 / bounded_lm: pass (Success)
fixed_0.9 / dogbox: pass (Success)
fixed_0.9 / gn_linesearch: pass (Success)
fixed_0.9 / gn_trustregion: pass (Success)
fixed_0.9 / gn_hybrid: pass (Success)
fixed_0.9 / transformed_lm: FAIL (MaxIters)
fixed_0.9 / transformed_trust_region: FAIL (InternalLinearSolveFailed)
fixed_0.9 / legacy_default: FAIL (InternalLinearSolveFailed)
diffusion_64_false_sparse_0.1 / bounded_default: pass (Success)
diffusion_64_false_sparse_0.1 / bounded_trust_region: pass (Success)
diffusion_64_false_sparse_0.1 / reflective: pass (Success)
diffusion_64_false_sparse_0.1 / bounded_lm: pass (Success)
diffusion_64_false_sparse_0.1 / dogbox: pass (Success)
diffusion_64_false_sparse_0.1 / gn_linesearch: pass (Success)
diffusion_64_false_sparse_0.1 / gn_trustregion: pass (Success)
diffusion_64_false_sparse_0.1 / gn_hybrid: pass (Success)
diffusion_64_false_sparse_0.1 / transformed_lm: pass (Success)
diffusion_64_false_sparse_0.1 / transformed_trust_region: pass (Success)
diffusion_64_false_sparse_0.1 / legacy_default: pass (Success)
diffusion_64_false_sparse_0.9 / bounded_default: pass (Success)
diffusion_64_false_sparse_0.9 / bounded_trust_region: pass (Success)
diffusion_64_false_sparse_0.9 / reflective: pass (Success)
diffusion_64_false_sparse_0.9 / bounded_lm: pass (Success)
diffusion_64_false_sparse_0.9 / dogbox: pass (Success)
diffusion_64_false_sparse_0.9 / gn_linesearch: pass (Success)
diffusion_64_false_sparse_0.9 / gn_trustregion: pass (Success)
diffusion_64_false_sparse_0.9 / gn_hybrid: pass (Success)
diffusion_64_false_sparse_0.9 / transformed_lm: pass (Success)
diffusion_64_false_sparse_0.9 / transformed_trust_region: pass (Success)
diffusion_64_false_sparse_0.9 / legacy_default: pass (Success)
diffusion_64_false_operator_0.1 / bounded_default: pass (Success)
diffusion_64_false_operator_0.1 / bounded_trust_region: pass (Success)
diffusion_64_false_operator_0.1 / reflective: pass (Success)
diffusion_64_false_operator_0.1 / bounded_lm: pass (Success)
diffusion_64_false_operator_0.1 / dogbox: pass (Success)
diffusion_64_false_operator_0.1 / gn_linesearch: pass (Success)
diffusion_64_false_operator_0.1 / gn_trustregion: pass (Success)
diffusion_64_false_operator_0.1 / gn_hybrid: pass (Success)
diffusion_64_false_operator_0.1 / transformed_lm: pass (Success)
diffusion_64_false_operator_0.1 / transformed_trust_region: pass (Success)
diffusion_64_false_operator_0.1 / legacy_default: pass (Success)
diffusion_64_false_operator_0.9 / bounded_default: pass (Success)
diffusion_64_false_operator_0.9 / bounded_trust_region: pass (Success)
diffusion_64_false_operator_0.9 / reflective: pass (Success)
diffusion_64_false_operator_0.9 / bounded_lm: pass (Success)
diffusion_64_false_operator_0.9 / dogbox: FAIL (Stalled)
diffusion_64_false_operator_0.9 / gn_linesearch: pass (Success)
diffusion_64_false_operator_0.9 / gn_trustregion: pass (Success)
diffusion_64_false_operator_0.9 / gn_hybrid: pass (Success)
diffusion_64_false_operator_0.9 / transformed_lm: pass (Success)
diffusion_64_false_operator_0.9 / transformed_trust_region: FAIL (Stalled)
diffusion_64_false_operator_0.9 / legacy_default: pass (Success)
diffusion_64_true_sparse_0.1 / bounded_default: pass (Success)
diffusion_64_true_sparse_0.1 / bounded_trust_region: pass (Success)
diffusion_64_true_sparse_0.1 / reflective: pass (Success)
diffusion_64_true_sparse_0.1 / bounded_lm: pass (Success)
diffusion_64_true_sparse_0.1 / dogbox: pass (Success)
diffusion_64_true_sparse_0.1 / gn_linesearch: pass (Success)
diffusion_64_true_sparse_0.1 / gn_trustregion: pass (Success)
diffusion_64_true_sparse_0.1 / gn_hybrid: pass (Success)
diffusion_64_true_sparse_0.1 / transformed_lm: FAIL (MaxIters)
diffusion_64_true_sparse_0.1 / transformed_trust_region: pass (StalledSucce
ss)
diffusion_64_true_sparse_0.1 / legacy_default: pass (StalledSuccess)
diffusion_64_true_sparse_0.9 / bounded_default: pass (Success)
diffusion_64_true_sparse_0.9 / bounded_trust_region: pass (Success)
diffusion_64_true_sparse_0.9 / reflective: pass (Success)
diffusion_64_true_sparse_0.9 / bounded_lm: pass (Success)
diffusion_64_true_sparse_0.9 / dogbox: pass (Success)
diffusion_64_true_sparse_0.9 / gn_linesearch: pass (Success)
diffusion_64_true_sparse_0.9 / gn_trustregion: pass (Success)
diffusion_64_true_sparse_0.9 / gn_hybrid: pass (Success)
diffusion_64_true_sparse_0.9 / transformed_lm: FAIL (MaxIters)
diffusion_64_true_sparse_0.9 / transformed_trust_region: pass (StalledSucce
ss)
diffusion_64_true_sparse_0.9 / legacy_default: pass (StalledSuccess)
diffusion_64_true_operator_0.1 / bounded_default: pass (Success)
diffusion_64_true_operator_0.1 / bounded_trust_region: pass (Success)
diffusion_64_true_operator_0.1 / reflective: pass (Success)
diffusion_64_true_operator_0.1 / bounded_lm: pass (Success)
diffusion_64_true_operator_0.1 / dogbox: pass (Success)
diffusion_64_true_operator_0.1 / gn_linesearch: pass (Success)
diffusion_64_true_operator_0.1 / gn_trustregion: pass (Success)
diffusion_64_true_operator_0.1 / gn_hybrid: pass (Success)
diffusion_64_true_operator_0.1 / transformed_lm: FAIL (MaxIters)
diffusion_64_true_operator_0.1 / transformed_trust_region: FAIL (MaxIters)
diffusion_64_true_operator_0.1 / legacy_default: pass (StalledSuccess)
diffusion_64_true_operator_0.9 / bounded_default: pass (Success)
diffusion_64_true_operator_0.9 / bounded_trust_region: pass (Success)
diffusion_64_true_operator_0.9 / reflective: pass (Success)
diffusion_64_true_operator_0.9 / bounded_lm: pass (Success)
diffusion_64_true_operator_0.9 / dogbox: pass (Success)
diffusion_64_true_operator_0.9 / gn_linesearch: pass (Success)
diffusion_64_true_operator_0.9 / gn_trustregion: pass (Success)
diffusion_64_true_operator_0.9 / gn_hybrid: pass (Success)
diffusion_64_true_operator_0.9 / transformed_lm: FAIL (MaxIters)
diffusion_64_true_operator_0.9 / transformed_trust_region: FAIL (MaxIters)
diffusion_64_true_operator_0.9 / legacy_default: pass (StalledSuccess)
diffusion_256_false_sparse_0.1 / bounded_default: pass (Success)
diffusion_256_false_sparse_0.1 / bounded_trust_region: pass (Success)
diffusion_256_false_sparse_0.1 / reflective: pass (Success)
diffusion_256_false_sparse_0.1 / bounded_lm: pass (Success)
diffusion_256_false_sparse_0.1 / dogbox: pass (Success)
diffusion_256_false_sparse_0.1 / gn_linesearch: pass (Success)
diffusion_256_false_sparse_0.1 / gn_trustregion: pass (Success)
diffusion_256_false_sparse_0.1 / gn_hybrid: pass (Success)
diffusion_256_false_sparse_0.1 / transformed_lm: pass (Success)
diffusion_256_false_sparse_0.1 / transformed_trust_region: pass (Success)
diffusion_256_false_sparse_0.1 / legacy_default: pass (Success)
diffusion_256_false_sparse_0.9 / bounded_default: pass (Success)
diffusion_256_false_sparse_0.9 / bounded_trust_region: pass (Success)
diffusion_256_false_sparse_0.9 / reflective: pass (Success)
diffusion_256_false_sparse_0.9 / bounded_lm: pass (Success)
diffusion_256_false_sparse_0.9 / dogbox: pass (Success)
diffusion_256_false_sparse_0.9 / gn_linesearch: pass (Success)
diffusion_256_false_sparse_0.9 / gn_trustregion: pass (Success)
diffusion_256_false_sparse_0.9 / gn_hybrid: pass (Success)
diffusion_256_false_sparse_0.9 / transformed_lm: pass (Success)
diffusion_256_false_sparse_0.9 / transformed_trust_region: pass (Success)
diffusion_256_false_sparse_0.9 / legacy_default: pass (Success)
diffusion_256_false_operator_0.1 / bounded_default: pass (Success)
diffusion_256_false_operator_0.1 / bounded_trust_region: pass (Success)
diffusion_256_false_operator_0.1 / reflective: pass (Success)
diffusion_256_false_operator_0.1 / bounded_lm: pass (Success)
diffusion_256_false_operator_0.1 / dogbox: pass (Success)
diffusion_256_false_operator_0.1 / gn_linesearch: pass (Success)
diffusion_256_false_operator_0.1 / gn_trustregion: pass (Success)
diffusion_256_false_operator_0.1 / gn_hybrid: pass (Success)
diffusion_256_false_operator_0.1 / transformed_lm: pass (Success)
diffusion_256_false_operator_0.1 / transformed_trust_region: pass (Success)
diffusion_256_false_operator_0.1 / legacy_default: pass (Success)
diffusion_256_false_operator_0.9 / bounded_default: pass (Success)
diffusion_256_false_operator_0.9 / bounded_trust_region: pass (Success)
diffusion_256_false_operator_0.9 / reflective: pass (Success)
diffusion_256_false_operator_0.9 / bounded_lm: pass (Success)
diffusion_256_false_operator_0.9 / dogbox: FAIL (Stalled)
diffusion_256_false_operator_0.9 / gn_linesearch: pass (Success)
diffusion_256_false_operator_0.9 / gn_trustregion: pass (Success)
diffusion_256_false_operator_0.9 / gn_hybrid: pass (Success)
diffusion_256_false_operator_0.9 / transformed_lm: pass (Success)
diffusion_256_false_operator_0.9 / transformed_trust_region: FAIL (Stalled)
diffusion_256_false_operator_0.9 / legacy_default: pass (Success)
diffusion_256_true_sparse_0.1 / bounded_default: pass (Success)
diffusion_256_true_sparse_0.1 / bounded_trust_region: pass (Success)
diffusion_256_true_sparse_0.1 / reflective: pass (Success)
diffusion_256_true_sparse_0.1 / bounded_lm: pass (Success)
diffusion_256_true_sparse_0.1 / dogbox: pass (Success)
diffusion_256_true_sparse_0.1 / gn_linesearch: pass (Success)
diffusion_256_true_sparse_0.1 / gn_trustregion: pass (Success)
diffusion_256_true_sparse_0.1 / gn_hybrid: pass (Success)
diffusion_256_true_sparse_0.1 / transformed_lm: FAIL (MaxIters)
diffusion_256_true_sparse_0.1 / transformed_trust_region: pass (StalledSucc
ess)
diffusion_256_true_sparse_0.1 / legacy_default: FAIL (MaxIters)
diffusion_256_true_sparse_0.9 / bounded_default: pass (Success)
diffusion_256_true_sparse_0.9 / bounded_trust_region: pass (Success)
diffusion_256_true_sparse_0.9 / reflective: pass (Success)
diffusion_256_true_sparse_0.9 / bounded_lm: pass (Success)
diffusion_256_true_sparse_0.9 / dogbox: pass (Success)
diffusion_256_true_sparse_0.9 / gn_linesearch: pass (Success)
diffusion_256_true_sparse_0.9 / gn_trustregion: pass (Success)
diffusion_256_true_sparse_0.9 / gn_hybrid: pass (Success)
diffusion_256_true_sparse_0.9 / transformed_lm: FAIL (MaxIters)
diffusion_256_true_sparse_0.9 / transformed_trust_region: pass (StalledSucc
ess)
diffusion_256_true_sparse_0.9 / legacy_default: FAIL (MaxIters)
diffusion_256_true_operator_0.1 / bounded_default: pass (Success)
diffusion_256_true_operator_0.1 / bounded_trust_region: pass (Success)
diffusion_256_true_operator_0.1 / reflective: pass (Success)
diffusion_256_true_operator_0.1 / bounded_lm: pass (Success)
diffusion_256_true_operator_0.1 / dogbox: pass (Success)
diffusion_256_true_operator_0.1 / gn_linesearch: pass (Success)
diffusion_256_true_operator_0.1 / gn_trustregion: pass (Success)
diffusion_256_true_operator_0.1 / gn_hybrid: pass (Success)
diffusion_256_true_operator_0.1 / transformed_lm: FAIL (MaxIters)
diffusion_256_true_operator_0.1 / transformed_trust_region: FAIL (MaxIters)
diffusion_256_true_operator_0.1 / legacy_default: pass (StalledSuccess)
diffusion_256_true_operator_0.9 / bounded_default: pass (Success)
diffusion_256_true_operator_0.9 / bounded_trust_region: pass (Success)
diffusion_256_true_operator_0.9 / reflective: pass (Success)
diffusion_256_true_operator_0.9 / bounded_lm: pass (Success)
diffusion_256_true_operator_0.9 / dogbox: pass (Success)
diffusion_256_true_operator_0.9 / gn_linesearch: pass (Success)
diffusion_256_true_operator_0.9 / gn_trustregion: pass (Success)
diffusion_256_true_operator_0.9 / gn_hybrid: pass (Success)
diffusion_256_true_operator_0.9 / transformed_lm: FAIL (MaxIters)
diffusion_256_true_operator_0.9 / transformed_trust_region: FAIL (MaxIters)
diffusion_256_true_operator_0.9 / legacy_default: pass (StalledSuccess)
diffusion_1024_false_sparse_0.1 / bounded_default: pass (Success)
diffusion_1024_false_sparse_0.1 / bounded_trust_region: pass (Success)
diffusion_1024_false_sparse_0.1 / reflective: pass (Success)
diffusion_1024_false_sparse_0.1 / bounded_lm: pass (Success)
diffusion_1024_false_sparse_0.1 / dogbox: pass (Success)
diffusion_1024_false_sparse_0.1 / gn_linesearch: pass (Success)
diffusion_1024_false_sparse_0.1 / gn_trustregion: pass (Success)
diffusion_1024_false_sparse_0.1 / gn_hybrid: pass (Success)
diffusion_1024_false_sparse_0.1 / transformed_lm: pass (Success)
diffusion_1024_false_sparse_0.1 / transformed_trust_region: pass (Success)
diffusion_1024_false_sparse_0.1 / legacy_default: pass (Success)
diffusion_1024_false_sparse_0.9 / bounded_default: pass (Success)
diffusion_1024_false_sparse_0.9 / bounded_trust_region: pass (Success)
diffusion_1024_false_sparse_0.9 / reflective: pass (Success)
diffusion_1024_false_sparse_0.9 / bounded_lm: pass (Success)
diffusion_1024_false_sparse_0.9 / dogbox: pass (Success)
diffusion_1024_false_sparse_0.9 / gn_linesearch: pass (Success)
diffusion_1024_false_sparse_0.9 / gn_trustregion: pass (Success)
diffusion_1024_false_sparse_0.9 / gn_hybrid: pass (Success)
diffusion_1024_false_sparse_0.9 / transformed_lm: pass (Success)
diffusion_1024_false_sparse_0.9 / transformed_trust_region: pass (Success)
diffusion_1024_false_sparse_0.9 / legacy_default: pass (Success)
diffusion_1024_false_operator_0.1 / bounded_default: pass (Success)
diffusion_1024_false_operator_0.1 / bounded_trust_region: pass (Success)
diffusion_1024_false_operator_0.1 / reflective: pass (Success)
diffusion_1024_false_operator_0.1 / bounded_lm: pass (Success)
diffusion_1024_false_operator_0.1 / dogbox: pass (Success)
diffusion_1024_false_operator_0.1 / gn_linesearch: pass (Success)
diffusion_1024_false_operator_0.1 / gn_trustregion: pass (Success)
diffusion_1024_false_operator_0.1 / gn_hybrid: pass (Success)
diffusion_1024_false_operator_0.1 / transformed_lm: pass (Success)
diffusion_1024_false_operator_0.1 / transformed_trust_region: pass (Success
)
diffusion_1024_false_operator_0.1 / legacy_default: pass (Success)
diffusion_1024_false_operator_0.9 / bounded_default: pass (Success)
diffusion_1024_false_operator_0.9 / bounded_trust_region: pass (Success)
diffusion_1024_false_operator_0.9 / reflective: pass (Success)
diffusion_1024_false_operator_0.9 / bounded_lm: pass (Success)
diffusion_1024_false_operator_0.9 / dogbox: pass (Success)
diffusion_1024_false_operator_0.9 / gn_linesearch: pass (Success)
diffusion_1024_false_operator_0.9 / gn_trustregion: pass (Success)
diffusion_1024_false_operator_0.9 / gn_hybrid: pass (Success)
diffusion_1024_false_operator_0.9 / transformed_lm: pass (Success)
diffusion_1024_false_operator_0.9 / transformed_trust_region: FAIL (Stalled
)
diffusion_1024_false_operator_0.9 / legacy_default: pass (Success)
diffusion_1024_true_sparse_0.1 / bounded_default: pass (Success)
diffusion_1024_true_sparse_0.1 / bounded_trust_region: pass (Success)
diffusion_1024_true_sparse_0.1 / reflective: pass (Success)
diffusion_1024_true_sparse_0.1 / bounded_lm: pass (Success)
diffusion_1024_true_sparse_0.1 / dogbox: pass (Success)
diffusion_1024_true_sparse_0.1 / gn_linesearch: pass (Success)
diffusion_1024_true_sparse_0.1 / gn_trustregion: pass (Success)
diffusion_1024_true_sparse_0.1 / gn_hybrid: pass (Success)
diffusion_1024_true_sparse_0.1 / transformed_lm: FAIL (MaxIters)
diffusion_1024_true_sparse_0.1 / transformed_trust_region: pass (StalledSuc
cess)
diffusion_1024_true_sparse_0.1 / legacy_default: FAIL (MaxIters)
diffusion_1024_true_sparse_0.9 / bounded_default: pass (Success)
diffusion_1024_true_sparse_0.9 / bounded_trust_region: pass (Success)
diffusion_1024_true_sparse_0.9 / reflective: pass (Success)
diffusion_1024_true_sparse_0.9 / bounded_lm: pass (Success)
diffusion_1024_true_sparse_0.9 / dogbox: pass (Success)
diffusion_1024_true_sparse_0.9 / gn_linesearch: pass (Success)
diffusion_1024_true_sparse_0.9 / gn_trustregion: pass (Success)
diffusion_1024_true_sparse_0.9 / gn_hybrid: pass (Success)
diffusion_1024_true_sparse_0.9 / transformed_lm: FAIL (MaxIters)
diffusion_1024_true_sparse_0.9 / transformed_trust_region: FAIL (ShrinkThre
sholdExceeded)
diffusion_1024_true_sparse_0.9 / legacy_default: FAIL (MaxIters)
diffusion_1024_true_operator_0.1 / bounded_default: pass (Success)
diffusion_1024_true_operator_0.1 / bounded_trust_region: pass (Success)
diffusion_1024_true_operator_0.1 / reflective: pass (Success)
diffusion_1024_true_operator_0.1 / bounded_lm: pass (Success)
diffusion_1024_true_operator_0.1 / dogbox: pass (Success)
diffusion_1024_true_operator_0.1 / gn_linesearch: pass (Success)
diffusion_1024_true_operator_0.1 / gn_trustregion: pass (Success)
diffusion_1024_true_operator_0.1 / gn_hybrid: pass (Success)
diffusion_1024_true_operator_0.1 / transformed_lm: FAIL (MaxIters)
diffusion_1024_true_operator_0.1 / transformed_trust_region: FAIL (MaxIters
)
diffusion_1024_true_operator_0.1 / legacy_default: pass (StalledSuccess)
diffusion_1024_true_operator_0.9 / bounded_default: pass (Success)
diffusion_1024_true_operator_0.9 / bounded_trust_region: pass (Success)
diffusion_1024_true_operator_0.9 / reflective: pass (Success)
diffusion_1024_true_operator_0.9 / bounded_lm: pass (Success)
diffusion_1024_true_operator_0.9 / dogbox: pass (Success)
diffusion_1024_true_operator_0.9 / gn_linesearch: pass (Success)
diffusion_1024_true_operator_0.9 / gn_trustregion: pass (Success)
diffusion_1024_true_operator_0.9 / gn_hybrid: pass (Success)
diffusion_1024_true_operator_0.9 / transformed_lm: FAIL (MaxIters)
diffusion_1024_true_operator_0.9 / transformed_trust_region: FAIL (MaxIters
)
diffusion_1024_true_operator_0.9 / legacy_default: pass (StalledSuccess)
freudenstein_roth_1 / bounded_default: FAIL (Stalled)
freudenstein_roth_1 / bounded_trust_region: FAIL (Stalled)
freudenstein_roth_1 / reflective: FAIL (Stalled)
freudenstein_roth_1 / bounded_lm: FAIL (Stalled)
freudenstein_roth_1 / dogbox: FAIL (Stalled)
freudenstein_roth_1 / gn_linesearch: FAIL (Stalled)
freudenstein_roth_1 / gn_trustregion: FAIL (Stalled)
freudenstein_roth_1 / gn_hybrid: FAIL (Stalled)
freudenstein_roth_1 / transformed_lm: FAIL (Stalled)
freudenstein_roth_1 / transformed_trust_region: FAIL (Stalled)
freudenstein_roth_1 / legacy_default: FAIL (Stalled)
freudenstein_roth_2 / bounded_default: FAIL (Stalled)
freudenstein_roth_2 / bounded_trust_region: FAIL (Stalled)
freudenstein_roth_2 / reflective: FAIL (Stalled)
freudenstein_roth_2 / bounded_lm: FAIL (Stalled)
freudenstein_roth_2 / dogbox: FAIL (Stalled)
freudenstein_roth_2 / gn_linesearch: FAIL (Stalled)
freudenstein_roth_2 / gn_trustregion: FAIL (Stalled)
freudenstein_roth_2 / gn_hybrid: FAIL (Stalled)
freudenstein_roth_2 / transformed_lm: FAIL (Stalled)
freudenstein_roth_2 / transformed_trust_region: FAIL (Stalled)
freudenstein_roth_2 / legacy_default: FAIL (Stalled)
freudenstein_roth_3 / bounded_default: FAIL (Stalled)
freudenstein_roth_3 / bounded_trust_region: FAIL (Stalled)
freudenstein_roth_3 / reflective: FAIL (Stalled)
freudenstein_roth_3 / bounded_lm: FAIL (Stalled)
freudenstein_roth_3 / dogbox: FAIL (Stalled)
freudenstein_roth_3 / gn_linesearch: FAIL (Stalled)
freudenstein_roth_3 / gn_trustregion: FAIL (Stalled)
freudenstein_roth_3 / gn_hybrid: FAIL (Stalled)
freudenstein_roth_3 / transformed_lm: FAIL (Stalled)
freudenstein_roth_3 / transformed_trust_region: FAIL (Stalled)
freudenstein_roth_3 / legacy_default: FAIL (Stalled)
freudenstein_roth_4 / bounded_default: pass (Success)
freudenstein_roth_4 / bounded_trust_region: pass (Success)
freudenstein_roth_4 / reflective: pass (Success)
freudenstein_roth_4 / bounded_lm: pass (Success)
freudenstein_roth_4 / dogbox: pass (Success)
freudenstein_roth_4 / gn_linesearch: pass (Success)
freudenstein_roth_4 / gn_trustregion: pass (Success)
freudenstein_roth_4 / gn_hybrid: pass (Success)
freudenstein_roth_4 / transformed_lm: pass (Success)
freudenstein_roth_4 / transformed_trust_region: pass (Success)
freudenstein_roth_4 / legacy_default: pass (Success)
wood_1 / bounded_default: pass (Success)
wood_1 / bounded_trust_region: pass (Success)
wood_1 / reflective: pass (Success)
wood_1 / bounded_lm: pass (Success)
wood_1 / dogbox: pass (Success)
wood_1 / gn_linesearch: pass (Success)
wood_1 / gn_trustregion: pass (Success)
wood_1 / gn_hybrid: pass (Success)
wood_1 / transformed_lm: FAIL (StalledSuccess)
wood_1 / transformed_trust_region: FAIL (StalledSuccess)
wood_1 / legacy_default: FAIL (StalledSuccess)
wood_2 / bounded_default: pass (Success)
wood_2 / bounded_trust_region: pass (Success)
wood_2 / reflective: pass (Success)
wood_2 / bounded_lm: pass (Success)
wood_2 / dogbox: pass (Success)
wood_2 / gn_linesearch: pass (Success)
wood_2 / gn_trustregion: pass (Success)
wood_2 / gn_hybrid: pass (Success)
wood_2 / transformed_lm: pass (Success)
wood_2 / transformed_trust_region: pass (Success)
wood_2 / legacy_default: pass (Success)
wood_3 / bounded_default: pass (Success)
wood_3 / bounded_trust_region: pass (Success)
wood_3 / reflective: pass (Success)
wood_3 / bounded_lm: pass (Success)
wood_3 / dogbox: pass (Success)
wood_3 / gn_linesearch: pass (Success)
wood_3 / gn_trustregion: pass (Success)
wood_3 / gn_hybrid: pass (Success)
wood_3 / transformed_lm: pass (Success)
wood_3 / transformed_trust_region: pass (Success)
wood_3 / legacy_default: pass (Success)
wood_4 / bounded_default: pass (Success)
wood_4 / bounded_trust_region: pass (Success)
wood_4 / reflective: pass (Success)
wood_4 / bounded_lm: pass (Success)
wood_4 / dogbox: pass (Success)
wood_4 / gn_linesearch: pass (Success)
wood_4 / gn_trustregion: pass (Success)
wood_4 / gn_hybrid: pass (Success)
wood_4 / transformed_lm: pass (Success)
wood_4 / transformed_trust_region: pass (Success)
wood_4 / legacy_default: pass (Success)
bard_1 / bounded_default: pass (Success)
bard_1 / bounded_trust_region: pass (Success)
bard_1 / reflective: pass (Success)
bard_1 / bounded_lm: pass (Success)
bard_1 / dogbox: pass (Success)
bard_1 / gn_linesearch: pass (Success)
bard_1 / gn_trustregion: pass (Success)
bard_1 / gn_hybrid: pass (Success)
bard_1 / transformed_lm: pass (StalledSuccess)
bard_1 / transformed_trust_region: pass (StalledSuccess)
bard_1 / legacy_default: pass (StalledSuccess)
bard_2 / bounded_default: pass (Success)
bard_2 / bounded_trust_region: pass (Success)
bard_2 / reflective: pass (Success)
bard_2 / bounded_lm: pass (Success)
bard_2 / dogbox: pass (Success)
bard_2 / gn_linesearch: pass (Success)
bard_2 / gn_trustregion: pass (Success)
bard_2 / gn_hybrid: pass (Success)
bard_2 / transformed_lm: pass (StalledSuccess)
bard_2 / transformed_trust_region: pass (StalledSuccess)
bard_2 / legacy_default: pass (StalledSuccess)
bard_3 / bounded_default: pass (Success)
bard_3 / bounded_trust_region: pass (Success)
bard_3 / reflective: pass (Success)
bard_3 / bounded_lm: pass (Success)
bard_3 / dogbox: pass (Success)
bard_3 / gn_linesearch: pass (Success)
bard_3 / gn_trustregion: pass (Success)
bard_3 / gn_hybrid: pass (Success)
bard_3 / transformed_lm: pass (StalledSuccess)
bard_3 / transformed_trust_region: pass (StalledSuccess)
bard_3 / legacy_default: pass (StalledSuccess)
bard_4 / bounded_default: pass (Success)
bard_4 / bounded_trust_region: pass (Success)
bard_4 / reflective: pass (Success)
bard_4 / bounded_lm: pass (Success)
bard_4 / dogbox: pass (Success)
bard_4 / gn_linesearch: pass (Success)
bard_4 / gn_trustregion: pass (Success)
bard_4 / gn_hybrid: pass (Success)
bard_4 / transformed_lm: pass (StalledSuccess)
bard_4 / transformed_trust_region: pass (StalledSuccess)
bard_4 / legacy_default: pass (StalledSuccess)
kowalik_1 / bounded_default: pass (Success)
kowalik_1 / bounded_trust_region: pass (Success)
kowalik_1 / reflective: pass (Success)
kowalik_1 / bounded_lm: pass (Success)
kowalik_1 / dogbox: pass (Success)
kowalik_1 / gn_linesearch: pass (Success)
kowalik_1 / gn_trustregion: pass (Success)
kowalik_1 / gn_hybrid: FAIL (MaxIters)
kowalik_1 / transformed_lm: pass (StalledSuccess)
kowalik_1 / transformed_trust_region: pass (StalledSuccess)
kowalik_1 / legacy_default: pass (StalledSuccess)
kowalik_2 / bounded_default: pass (Success)
kowalik_2 / bounded_trust_region: pass (Success)
kowalik_2 / reflective: pass (Success)
kowalik_2 / bounded_lm: pass (Success)
kowalik_2 / dogbox: pass (Success)
kowalik_2 / gn_linesearch: pass (Success)
kowalik_2 / gn_trustregion: pass (Success)
kowalik_2 / gn_hybrid: pass (Success)
kowalik_2 / transformed_lm: pass (StalledSuccess)
kowalik_2 / transformed_trust_region: pass (StalledSuccess)
kowalik_2 / legacy_default: pass (StalledSuccess)
kowalik_3 / bounded_default: pass (Success)
kowalik_3 / bounded_trust_region: pass (Success)
kowalik_3 / reflective: pass (Success)
kowalik_3 / bounded_lm: pass (Success)
kowalik_3 / dogbox: pass (Success)
kowalik_3 / gn_linesearch: pass (Success)
kowalik_3 / gn_trustregion: FAIL (MaxIters)
kowalik_3 / gn_hybrid: FAIL (MaxIters)
kowalik_3 / transformed_lm: pass (StalledSuccess)
kowalik_3 / transformed_trust_region: pass (StalledSuccess)
kowalik_3 / legacy_default: pass (StalledSuccess)
kowalik_4 / bounded_default: pass (Success)
kowalik_4 / bounded_trust_region: pass (Success)
kowalik_4 / reflective: pass (Success)
kowalik_4 / bounded_lm: pass (Success)
kowalik_4 / dogbox: pass (Success)
kowalik_4 / gn_linesearch: pass (Success)
kowalik_4 / gn_trustregion: pass (Success)
kowalik_4 / gn_hybrid: pass (Success)
kowalik_4 / transformed_lm: pass (StalledSuccess)
kowalik_4 / transformed_trust_region: pass (StalledSuccess)
kowalik_4 / legacy_default: pass (StalledSuccess)
ad_rosenbrock_2_false_1 / bounded_default: pass (Success)
ad_rosenbrock_2_false_1 / bounded_trust_region: pass (Success)
ad_rosenbrock_2_false_1 / reflective: pass (Success)
ad_rosenbrock_2_false_1 / bounded_lm: pass (Success)
ad_rosenbrock_2_false_1 / dogbox: pass (Success)
ad_rosenbrock_2_false_1 / gn_linesearch: pass (Success)
ad_rosenbrock_2_false_1 / gn_trustregion: pass (Success)
ad_rosenbrock_2_false_1 / gn_hybrid: pass (Success)
ad_rosenbrock_2_false_1 / transformed_lm: pass (Success)
ad_rosenbrock_2_false_1 / transformed_trust_region: pass (Success)
ad_rosenbrock_2_false_1 / legacy_default: pass (Success)
ad_rosenbrock_2_true_2 / bounded_default: pass (Success)
ad_rosenbrock_2_true_2 / bounded_trust_region: pass (Success)
ad_rosenbrock_2_true_2 / reflective: pass (Success)
ad_rosenbrock_2_true_2 / bounded_lm: pass (Success)
ad_rosenbrock_2_true_2 / dogbox: pass (Success)
ad_rosenbrock_2_true_2 / gn_linesearch: pass (Success)
ad_rosenbrock_2_true_2 / gn_trustregion: pass (Success)
ad_rosenbrock_2_true_2 / gn_hybrid: pass (Success)
ad_rosenbrock_2_true_2 / transformed_lm: pass (StalledSuccess)
ad_rosenbrock_2_true_2 / transformed_trust_region: pass (StalledSuccess)
ad_rosenbrock_2_true_2 / legacy_default: pass (StalledSuccess)
ad_rosenbrock_20_false_1 / bounded_default: pass (Success)
ad_rosenbrock_20_false_1 / bounded_trust_region: pass (Success)
ad_rosenbrock_20_false_1 / reflective: pass (Success)
ad_rosenbrock_20_false_1 / bounded_lm: pass (Success)
ad_rosenbrock_20_false_1 / dogbox: pass (Success)
ad_rosenbrock_20_false_1 / gn_linesearch: pass (Success)
ad_rosenbrock_20_false_1 / gn_trustregion: pass (Success)
ad_rosenbrock_20_false_1 / gn_hybrid: pass (Success)
ad_rosenbrock_20_false_1 / transformed_lm: pass (Success)
ad_rosenbrock_20_false_1 / transformed_trust_region: pass (Success)
ad_rosenbrock_20_false_1 / legacy_default: pass (Success)
ad_rosenbrock_100_false_1 / bounded_default: pass (Success)
ad_rosenbrock_100_false_1 / bounded_trust_region: pass (Success)
ad_rosenbrock_100_false_1 / reflective: pass (Success)
ad_rosenbrock_100_false_1 / bounded_lm: pass (Success)
ad_rosenbrock_100_false_1 / dogbox: pass (Success)
ad_rosenbrock_100_false_1 / gn_linesearch: pass (Success)
ad_rosenbrock_100_false_1 / gn_trustregion: pass (Success)
ad_rosenbrock_100_false_1 / gn_hybrid: pass (Success)
ad_rosenbrock_100_false_1 / transformed_lm: pass (Success)
ad_rosenbrock_100_false_1 / transformed_trust_region: pass (Success)
ad_rosenbrock_100_false_1 / legacy_default: pass (Success)
ad_exponential_0.2_3 / bounded_default: pass (Success)
ad_exponential_0.2_3 / bounded_trust_region: pass (Success)
ad_exponential_0.2_3 / reflective: pass (Success)
ad_exponential_0.2_3 / bounded_lm: pass (Success)
ad_exponential_0.2_3 / dogbox: pass (Success)
ad_exponential_0.2_3 / gn_linesearch: pass (Success)
ad_exponential_0.2_3 / gn_trustregion: pass (Success)
ad_exponential_0.2_3 / gn_hybrid: pass (Success)
ad_exponential_0.2_3 / transformed_lm: pass (Success)
ad_exponential_0.2_3 / transformed_trust_region: FAIL (StalledSuccess)
ad_exponential_0.2_3 / legacy_default: pass (Success)
ad_exponential_3.0_1 / bounded_default: pass (Success)
ad_exponential_3.0_1 / bounded_trust_region: pass (Success)
ad_exponential_3.0_1 / reflective: pass (Success)
ad_exponential_3.0_1 / bounded_lm: pass (Success)
ad_exponential_3.0_1 / dogbox: pass (Success)
ad_exponential_3.0_1 / gn_linesearch: pass (Success)
ad_exponential_3.0_1 / gn_trustregion: pass (Success)
ad_exponential_3.0_1 / gn_hybrid: pass (Success)
ad_exponential_3.0_1 / transformed_lm: pass (Success)
ad_exponential_3.0_1 / transformed_trust_region: pass (Success)
ad_exponential_3.0_1 / legacy_default: pass (Success)
869-element Vector{@NamedTuple{case::String, family::String, representation
::Symbol, kind::Symbol, n::Int64, m::Int64, algorithm::String, passed::Bool
, retcode::Symbol, time_ns::Float64, memory::Int64, allocs::Int64, cost::Fl
oat64, residual::Float64, stationarity::Float64, feasible::Bool, error::Str
ing, samples::Int64}}:
 (case = "rosenbrock_2_false_1", family = "rosenbrock", representation = :d
ense, kind = :root, n = 2, m = 2, algorithm = "bounded_default", passed = 1
, retcode = :Success, time_ns = 12253.0, memory = 7904, allocs = 153, cost 
= 0.0, residual = 0.0, stationarity = 0.0, feasible = 1, error = "", sample
s = 5)
 (case = "rosenbrock_2_false_1", family = "rosenbrock", representation = :d
ense, kind = :root, n = 2, m = 2, algorithm = "bounded_trust_region", passe
d = 1, retcode = :Success, time_ns = 12043.0, memory = 7824, allocs = 151, 
cost = 0.0, residual = 0.0, stationarity = 0.0, feasible = 1, error = "", s
amples = 5)
 (case = "rosenbrock_2_false_1", family = "rosenbrock", representation = :d
ense, kind = :root, n = 2, m = 2, algorithm = "reflective", passed = 1, ret
code = :Success, time_ns = 187687.0, memory = 391552, allocs = 12596, cost 
= 1.0921158312970838e-24, residual = 1.3911094498553211e-12, stationarity =
 2.7323143747537415e-11, feasible = 1, error = "", samples = 5)
 (case = "rosenbrock_2_false_1", family = "rosenbrock", representation = :d
ense, kind = :root, n = 2, m = 2, algorithm = "bounded_lm", passed = 1, ret
code = :Success, time_ns = 63410.0, memory = 84464, allocs = 2257, cost = 6
.224605580259546e-31, residual = 1.1102230246251565e-15, stationarity = 2.2
315482794965646e-14, feasible = 1, error = "", samples = 5)
 (case = "rosenbrock_2_false_1", family = "rosenbrock", representation = :d
ense, kind = :root, n = 2, m = 2, algorithm = "dogbox", passed = 1, retcode
 = :Success, time_ns = 41920.0, memory = 70592, allocs = 1782, cost = 0.0, 
residual = 0.0, stationarity = 0.0, feasible = 1, error = "", samples = 5)
 (case = "rosenbrock_2_false_1", family = "rosenbrock", representation = :d
ense, kind = :root, n = 2, m = 2, algorithm = "gn_linesearch", passed = 1, 
retcode = :Success, time_ns = 22963.0, memory = 34192, allocs = 819, cost =
 0.0, residual = 0.0, stationarity = 0.0, feasible = 1, error = "", samples
 = 5)
 (case = "rosenbrock_2_false_1", family = "rosenbrock", representation = :d
ense, kind = :root, n = 2, m = 2, algorithm = "gn_trustregion", passed = 1,
 retcode = :Success, time_ns = 139114.0, memory = 359968, allocs = 12020, c
ost = 0.0, residual = 0.0, stationarity = 0.0, feasible = 1, error = "", sa
mples = 5)
 (case = "rosenbrock_2_false_1", family = "rosenbrock", representation = :d
ense, kind = :root, n = 2, m = 2, algorithm = "gn_hybrid", passed = 1, retc
ode = :Success, time_ns = 126511.0, memory = 331504, allocs = 11023, cost =
 0.0, residual = 0.0, stationarity = 0.0, feasible = 1, error = "", samples
 = 5)
 (case = "rosenbrock_2_false_1", family = "rosenbrock", representation = :d
ense, kind = :root, n = 2, m = 2, algorithm = "transformed_lm", passed = 1,
 retcode = :Success, time_ns = 59563.0, memory = 29568, allocs = 580, cost 
= 4.986184624932932e-19, residual = 9.982921156392877e-10, stationarity = 4
.884777027314158e-10, feasible = 1, error = "", samples = 5)
 (case = "rosenbrock_2_false_1", family = "rosenbrock", representation = :d
ense, kind = :root, n = 2, m = 2, algorithm = "transformed_trust_region", p
assed = 1, retcode = :Success, time_ns = 16010.0, memory = 13200, allocs = 
243, cost = 4.909390646665203e-22, residual = 3.133493464702042e-11, statio
narity = 6.266986929404084e-10, feasible = 1, error = "", samples = 5)
 ⋮
 (case = "ad_exponential_3.0_1", family = "automatic_jacobian", representat
ion = :dense, kind = :least_squares, n = 3, m = 40, algorithm = "reflective
", passed = 1, retcode = :Success, time_ns = 197986.0, memory = 190240, all
ocs = 2795, cost = 1.194801593078565e-19, residual = 1.7242163252717546e-10
, stationarity = 6.361389193187961e-10, feasible = 1, error = "", samples =
 5)
 (case = "ad_exponential_3.0_1", family = "automatic_jacobian", representat
ion = :dense, kind = :least_squares, n = 3, m = 40, algorithm = "bounded_lm
", passed = 1, retcode = :Success, time_ns = 126321.0, memory = 83024, allo
cs = 1069, cost = 6.633539980169639e-26, residual = 8.548717289613705e-14, 
stationarity = 2.1611046285840985e-12, feasible = 1, error = "", samples = 
5)
 (case = "ad_exponential_3.0_1", family = "automatic_jacobian", representat
ion = :dense, kind = :least_squares, n = 3, m = 40, algorithm = "dogbox", p
assed = 1, retcode = :Success, time_ns = 42070.0, memory = 71616, allocs = 
834, cost = 1.1915588523996833e-19, residual = 9.923706301151469e-11, stati
onarity = 3.788763747181179e-9, feasible = 1, error = "", samples = 5)
 (case = "ad_exponential_3.0_1", family = "automatic_jacobian", representat
ion = :dense, kind = :least_squares, n = 3, m = 40, algorithm = "gn_linesea
rch", passed = 1, retcode = :Success, time_ns = 33083.0, memory = 58400, al
locs = 628, cost = 2.60526305959655e-26, residual = 5.417888360170764e-14, 
stationarity = 1.1885492590124613e-12, feasible = 1, error = "", samples = 
5)
 (case = "ad_exponential_3.0_1", family = "automatic_jacobian", representat
ion = :dense, kind = :least_squares, n = 3, m = 40, algorithm = "gn_trustre
gion", passed = 1, retcode = :Success, time_ns = 153692.0, memory = 193024,
 allocs = 4415, cost = 1.5044600413629457e-22, residual = 3.626099420728223
8e-12, stationarity = 1.3432871481811048e-10, feasible = 1, error = "", sam
ples = 5)
 (case = "ad_exponential_3.0_1", family = "automatic_jacobian", representat
ion = :dense, kind = :least_squares, n = 3, m = 40, algorithm = "gn_hybrid"
, passed = 1, retcode = :Success, time_ns = 125098.0, memory = 168688, allo
cs = 3587, cost = 9.560624392729341e-29, residual = 2.886579864025407e-15, 
stationarity = 1.0436096431476471e-13, feasible = 1, error = "", samples = 
5)
 (case = "ad_exponential_3.0_1", family = "automatic_jacobian", representat
ion = :dense, kind = :least_squares, n = 3, m = 40, algorithm = "transforme
d_lm", passed = 1, retcode = :Success, time_ns = 127733.0, memory = 49456, 
allocs = 492, cost = 6.072686828483365e-23, residual = 3.628986000592249e-1
2, stationarity = 5.004885395010206e-12, feasible = 1, error = "", samples 
= 5)
 (case = "ad_exponential_3.0_1", family = "automatic_jacobian", representat
ion = :dense, kind = :least_squares, n = 3, m = 40, algorithm = "transforme
d_trust_region", passed = 1, retcode = :Success, time_ns = 69362.0, memory 
= 31312, allocs = 330, cost = 1.4312824496650747e-21, residual = 8.45967740
3038768e-12, stationarity = 3.9456615752442303e-10, feasible = 1, error = "
", samples = 5)
 (case = "ad_exponential_3.0_1", family = "automatic_jacobian", representat
ion = :dense, kind = :least_squares, n = 3, m = 40, algorithm = "legacy_def
ault", passed = 1, retcode = :Success, time_ns = 43944.0, memory = 38672, a
llocs = 370, cost = 1.6126608396327374e-20, residual = 2.839617430083763e-1
1, stationarity = 1.324425791260353e-9, feasible = 1, error = "", samples =
 5)
```





Exceptions remain explicit failed rows. Three Freudenstein–Roth starts lead all
tested native methods to a non-root local minimum; they remain failures in the
reported counts.

# Coverage and timing

The summary scores every ordered two-, three-, and four-stage combination of
the seven native configurations. Fallback follows solver return codes,
including escalation of `StalledSuccess`, rather than an accuracy oracle. A
stage that reports success but fails independent validation stops the sequence
and counts as a failed solve. Exceptions abort the sequence. If all stages stop
without acceptance, the lowest residual infinity norm (roots) or 2-norm (least
squares) determines the returned stage. Each family has equal aggregate weight,
so the diffusion size and representation sweep does not dominate selection.
Timing ratios use the fastest verified native method for each case; coverage is
reported separately from speed among successes.

```julia
const NATIVE = (
    "bounded_trust_region", "reflective", "bounded_lm", "dogbox",
    "gn_linesearch", "gn_trustregion", "gn_hybrid",
)

const SUCCESS_RETCODES = (
    :Success, :Terminated, :ExactSolutionLeft, :ExactSolutionRight, :FloatingPointLimit,
)

function permutations(pool, k)
    items = collect(pool)
    k == 0 && return [eltype(items)[]]
    return [vcat(x, p) for (i, x) in enumerate(items) for p in permutations(items[1:end .!= i], k - 1)]
end

function evaluate_order(rows, case, order)
    elapsed = 0.0
    attempted = eltype(rows)[]
    for name in order
        row = only(filter(r -> r.case == case && r.algorithm == name, rows))
        elapsed += row.time_ns
        push!(attempted, row)
        row.retcode == :Exception && return false, elapsed
        row.retcode in SUCCESS_RETCODES && return row.passed, elapsed
    end
    key = first(attempted).kind == :root ? :residual : :cost
    best = argmin(r -> getfield(r, key), attempted)
    return best.passed, elapsed
end

function bounded_summary(rows)
    cases = sort!(unique(r.case for r in rows if all(n -> any(s -> s.case == r.case && s.algorithm == n, rows), NATIVE)))
    family_of = Dict(case => first(r.family for r in rows if r.case == case) for case in cases)
    families = Dict{String, Int}()
    for case in cases
        families[family_of[case]] = get(families, family_of[case], 0) + 1
    end
    weight = Dict(case => 1 / (length(families) * families[family_of[case]]) for case in cases)
    fastest = Dict(
        case => minimum((r.time_ns for r in rows if r.case == case && r.algorithm in NATIVE && r.passed); init = Inf)
            for case in cases
    )
    function score(order)
        outcomes = Dict(case => evaluate_order(rows, case, order) for case in cases)
        successes = filter(case -> first(outcomes[case]), cases)
        coverage = sum(weight[case] for case in successes; init = 0.0)
        logs = sum(
            weight[case] * log(outcomes[case][2] / fastest[case])
                for case in successes if isfinite(fastest[case]); init = 0.0
        )
        speed = coverage > 0 ? exp(logs / coverage) : Inf
        profile = Dict(
            tau => sum(weight[case] for case in successes if outcomes[case][2] <= tau * fastest[case]; init = 0.0)
                for tau in (1, 2, 5, 10, 100)
        )
        return (;
            order = Tuple(order), passed = length(successes), cases = length(cases),
            family_weighted_coverage = coverage, geometric_time_ratio = speed, profile,
        )
    end
    individual = [score((name,)) for name in NATIVE]
    for name in sort!(unique(r.algorithm for r in rows))
        name in NATIVE && continue
        all(case -> any(r -> r.case == case && r.algorithm == name, rows), cases) || continue
        push!(individual, score((name,)))
    end
    candidates = mapreduce(vcat, 2:4) do k
        ranked = [score(order) for order in permutations(NATIVE, k)]
        sort!(ranked; by = r -> (-round(r.family_weighted_coverage; digits = 12), r.geometric_time_ratio))
        ranked[1:min(10, end)]
    end
    return (; cases = length(cases), families, individual, candidates)
end

summary = bounded_summary(rows)
```

```
(cases = 79, families = Dict("nonconvex_root" => 4, "singular" => 3, "autom
atic_jacobian" => 6, "rank_deficient" => 4, "wood" => 4, "diffusion" => 24,
 "small_dense" => 3, "fixed_variables" => 2, "curve_fit" => 6, "rosenbrock"
 => 12…), individual = [(order = ("bounded_trust_region",), passed = 75, ca
ses = 79, family_weighted_coverage = 0.9166666666666664, geometric_time_rat
io = 1.4268038659513842, profile = Dict(5 => 0.8124999999999998, 2 => 0.739
5833333333331, 10 => 0.8819444444444442, 1 => 0.6631944444444443, 100 => 0.
9166666666666664)), (order = ("reflective",), passed = 76, cases = 79, fami
ly_weighted_coverage = 0.9374999999999998, geometric_time_ratio = 6.1917607
04175106, profile = Dict(5 => 0.45833333333333304, 2 => 0.08333333333333333
, 10 => 0.6458333333333331, 1 => 0.0, 100 => 0.9374999999999998)), (order =
 ("bounded_lm",), passed = 74, cases = 79, family_weighted_coverage = 0.923
6111111111109, geometric_time_ratio = 4.564045007768178, profile = Dict(5 =
> 0.49652777777777757, 2 => 0.12499999999999999, 10 => 0.8125, 1 => 0.0, 10
0 => 0.9131944444444443)), (order = ("dogbox",), passed = 74, cases = 79, f
amily_weighted_coverage = 0.9305555555555554, geometric_time_ratio = 3.0719
364365442536, profile = Dict(5 => 0.6388888888888887, 2 => 0.36458333333333
326, 10 => 0.8090277777777777, 1 => 0.05208333333333333, 100 => 0.923611111
1111109)), (order = ("gn_linesearch",), passed = 76, cases = 79, family_wei
ghted_coverage = 0.9374999999999998, geometric_time_ratio = 1.6790548663104
927, profile = Dict(5 => 0.909722222222222, 2 => 0.6493055555555556, 10 => 
0.9374999999999998, 1 => 0.17708333333333337, 100 => 0.9374999999999998)), 
(order = ("gn_trustregion",), passed = 75, cases = 79, family_weighted_cove
rage = 0.9270833333333331, geometric_time_ratio = 4.442782455767982, profil
e = Dict(5 => 0.5868055555555554, 2 => 0.17013888888888892, 10 => 0.7499999
999999999, 1 => 0.020833333333333332, 100 => 0.9270833333333331)), (order =
 ("gn_hybrid",), passed = 74, cases = 79, family_weighted_coverage = 0.9166
666666666665, geometric_time_ratio = 4.3647139240189174, profile = Dict(5 =
> 0.5868055555555554, 2 => 0.1527777777777778, 10 => 0.7604166666666665, 1 
=> 0.024305555555555552, 100 => 0.9166666666666665)), (order = ("bounded_de
fault",), passed = 76, cases = 79, family_weighted_coverage = 0.93749999999
99998, geometric_time_ratio = 1.565872579141953, profile = Dict(5 => 0.8124
999999999998, 2 => 0.7499999999999999, 10 => 0.8611111111111108, 1 => 0.302
0833333333332, 100 => 0.9166666666666664)), (order = ("legacy_default",), p
assed = 65, cases = 79, family_weighted_coverage = 0.7847222222222222, geom
etric_time_ratio = 8.020710792840983, profile = Dict(5 => 0.350694444444444
3, 2 => 0.26736111111111116, 10 => 0.5173611111111109, 1 => 0.0486111111111
11105, 100 => 0.6874999999999999)), (order = ("transformed_lm",), passed = 
53, cases = 79, family_weighted_coverage = 0.6805555555555555, geometric_ti
me_ratio = 6.2068577780019965, profile = Dict(5 => 0.37847222222222204, 2 =
> 0.041666666666666664, 10 => 0.5520833333333333, 1 => 0.0, 100 => 0.642361
111111111)), (order = ("transformed_trust_region",), passed = 60, cases = 7
9, family_weighted_coverage = 0.7569444444444443, geometric_time_ratio = 1.
7612296014942173, profile = Dict(5 => 0.6979166666666666, 2 => 0.4756944444
4444436, 10 => 0.7326388888888888, 1 => 0.13194444444444442, 100 => 0.75694
44444444443))], candidates = NamedTuple{(:order, :passed, :cases, :family_w
eighted_coverage, :geometric_time_ratio, :profile)}[(order = ("bounded_trus
t_region", "gn_linesearch"), passed = 76, cases = 79, family_weighted_cover
age = 0.9374999999999998, geometric_time_ratio = 1.5827701849553695, profil
e = Dict(5 => 0.8124999999999998, 2 => 0.7395833333333331, 10 => 0.88194444
44444442, 1 => 0.6631944444444443, 100 => 0.9166666666666664)), (order = ("
bounded_trust_region", "dogbox"), passed = 76, cases = 79, family_weighted_
coverage = 0.9374999999999998, geometric_time_ratio = 1.5827759860333004, p
rofile = Dict(5 => 0.8124999999999998, 2 => 0.7395833333333331, 10 => 0.881
9444444444442, 1 => 0.6631944444444443, 100 => 0.9166666666666664)), (order
 = ("bounded_trust_region", "reflective"), passed = 76, cases = 79, family_
weighted_coverage = 0.9374999999999998, geometric_time_ratio = 1.5829476093
682142, profile = Dict(5 => 0.8124999999999998, 2 => 0.7395833333333331, 10
 => 0.8819444444444442, 1 => 0.6631944444444443, 100 => 0.9166666666666664)
), (order = ("bounded_trust_region", "bounded_lm"), passed = 76, cases = 79
, family_weighted_coverage = 0.9374999999999998, geometric_time_ratio = 1.5
829510710854504, profile = Dict(5 => 0.8124999999999998, 2 => 0.73958333333
33331, 10 => 0.8819444444444442, 1 => 0.6631944444444443, 100 => 0.91666666
66666664)), (order = ("bounded_trust_region", "gn_hybrid"), passed = 76, ca
ses = 79, family_weighted_coverage = 0.9374999999999998, geometric_time_rat
io = 1.5832359449303333, profile = Dict(5 => 0.8124999999999998, 2 => 0.739
5833333333331, 10 => 0.8819444444444442, 1 => 0.6631944444444443, 100 => 0.
9166666666666664)), (order = ("bounded_trust_region", "gn_trustregion"), pa
ssed = 76, cases = 79, family_weighted_coverage = 0.9374999999999998, geome
tric_time_ratio = 1.5834248268492706, profile = Dict(5 => 0.812499999999999
8, 2 => 0.7395833333333331, 10 => 0.8819444444444442, 1 => 0.66319444444444
43, 100 => 0.9166666666666664)), (order = ("gn_linesearch", "bounded_trust_
region"), passed = 76, cases = 79, family_weighted_coverage = 0.93749999999
99998, geometric_time_ratio = 1.6790548663104927, profile = Dict(5 => 0.909
722222222222, 2 => 0.6493055555555556, 10 => 0.9374999999999998, 1 => 0.177
08333333333337, 100 => 0.9374999999999998)), (order = ("gn_linesearch", "re
flective"), passed = 76, cases = 79, family_weighted_coverage = 0.937499999
9999998, geometric_time_ratio = 1.6790548663104927, profile = Dict(5 => 0.9
09722222222222, 2 => 0.6493055555555556, 10 => 0.9374999999999998, 1 => 0.1
7708333333333337, 100 => 0.9374999999999998)), (order = ("gn_linesearch", "
bounded_lm"), passed = 76, cases = 79, family_weighted_coverage = 0.9374999
999999998, geometric_time_ratio = 1.6790548663104927, profile = Dict(5 => 0
.909722222222222, 2 => 0.6493055555555556, 10 => 0.9374999999999998, 1 => 0
.17708333333333337, 100 => 0.9374999999999998)), (order = ("gn_linesearch",
 "dogbox"), passed = 76, cases = 79, family_weighted_coverage = 0.937499999
9999998, geometric_time_ratio = 1.6790548663104927, profile = Dict(5 => 0.9
09722222222222, 2 => 0.6493055555555556, 10 => 0.9374999999999998, 1 => 0.1
7708333333333337, 100 => 0.9374999999999998))  …  (order = ("bounded_trust_
region", "gn_linesearch", "reflective", "bounded_lm"), passed = 76, cases =
 79, family_weighted_coverage = 0.9374999999999998, geometric_time_ratio = 
1.5827701849553695, profile = Dict(5 => 0.8124999999999998, 2 => 0.73958333
33333331, 10 => 0.8819444444444442, 1 => 0.6631944444444443, 100 => 0.91666
66666666664)), (order = ("bounded_trust_region", "gn_linesearch", "reflecti
ve", "dogbox"), passed = 76, cases = 79, family_weighted_coverage = 0.93749
99999999998, geometric_time_ratio = 1.5827701849553695, profile = Dict(5 =>
 0.8124999999999998, 2 => 0.7395833333333331, 10 => 0.8819444444444442, 1 =
> 0.6631944444444443, 100 => 0.9166666666666664)), (order = ("bounded_trust
_region", "gn_linesearch", "reflective", "gn_trustregion"), passed = 76, ca
ses = 79, family_weighted_coverage = 0.9374999999999998, geometric_time_rat
io = 1.5827701849553695, profile = Dict(5 => 0.8124999999999998, 2 => 0.739
5833333333331, 10 => 0.8819444444444442, 1 => 0.6631944444444443, 100 => 0.
9166666666666664)), (order = ("bounded_trust_region", "gn_linesearch", "ref
lective", "gn_hybrid"), passed = 76, cases = 79, family_weighted_coverage =
 0.9374999999999998, geometric_time_ratio = 1.5827701849553695, profile = D
ict(5 => 0.8124999999999998, 2 => 0.7395833333333331, 10 => 0.8819444444444
442, 1 => 0.6631944444444443, 100 => 0.9166666666666664)), (order = ("bound
ed_trust_region", "gn_linesearch", "bounded_lm", "reflective"), passed = 76
, cases = 79, family_weighted_coverage = 0.9374999999999998, geometric_time
_ratio = 1.5827701849553695, profile = Dict(5 => 0.8124999999999998, 2 => 0
.7395833333333331, 10 => 0.8819444444444442, 1 => 0.6631944444444443, 100 =
> 0.9166666666666664)), (order = ("bounded_trust_region", "gn_linesearch", 
"bounded_lm", "dogbox"), passed = 76, cases = 79, family_weighted_coverage 
= 0.9374999999999998, geometric_time_ratio = 1.5827701849553695, profile = 
Dict(5 => 0.8124999999999998, 2 => 0.7395833333333331, 10 => 0.881944444444
4442, 1 => 0.6631944444444443, 100 => 0.9166666666666664)), (order = ("boun
ded_trust_region", "gn_linesearch", "bounded_lm", "gn_trustregion"), passed
 = 76, cases = 79, family_weighted_coverage = 0.9374999999999998, geometric
_time_ratio = 1.5827701849553695, profile = Dict(5 => 0.8124999999999998, 2
 => 0.7395833333333331, 10 => 0.8819444444444442, 1 => 0.6631944444444443, 
100 => 0.9166666666666664)), (order = ("bounded_trust_region", "gn_linesear
ch", "bounded_lm", "gn_hybrid"), passed = 76, cases = 79, family_weighted_c
overage = 0.9374999999999998, geometric_time_ratio = 1.5827701849553695, pr
ofile = Dict(5 => 0.8124999999999998, 2 => 0.7395833333333331, 10 => 0.8819
444444444442, 1 => 0.6631944444444443, 100 => 0.9166666666666664)), (order 
= ("bounded_trust_region", "gn_linesearch", "dogbox", "reflective"), passed
 = 76, cases = 79, family_weighted_coverage = 0.9374999999999998, geometric
_time_ratio = 1.5827701849553695, profile = Dict(5 => 0.8124999999999998, 2
 => 0.7395833333333331, 10 => 0.8819444444444442, 1 => 0.6631944444444443, 
100 => 0.9166666666666664)), (order = ("bounded_trust_region", "gn_linesear
ch", "dogbox", "bounded_lm"), passed = 76, cases = 79, family_weighted_cove
rage = 0.9374999999999998, geometric_time_ratio = 1.5827701849553695, profi
le = Dict(5 => 0.8124999999999998, 2 => 0.7395833333333331, 10 => 0.8819444
444444442, 1 => 0.6631944444444443, 100 => 0.9166666666666664))])
```



```julia
display(summary.families)
config_labels = Dict(
    "bounded_default" => "Bounded default",
    "bounded_trust_region" => "Bounded trust region",
    "gn_linesearch" => "Projected Gauss–Newton",
    "gn_trustregion" => "Gauss–Newton (trust region)",
    "gn_hybrid" => "Gauss–Newton (hybrid)",
    "reflective" => "Reflective trust region",
    "bounded_lm" => "Bounded Levenberg–Marquardt",
    "dogbox" => "Dogbox",
    "transformed_lm" => "Transformed Levenberg–Marquardt",
    "transformed_trust_region" => "Transformed trust region",
    "legacy_default" => "Previous default (transformed)",
)
table = map(summary.individual) do row
    (;
        Configuration = get(config_labels, only(row.order), only(row.order)),
        Accepted = "$(row.passed)/$(row.cases)",
        Coverage = round(row.family_weighted_coverage; digits = 3),
        TimeRatio = round(row.geometric_time_ratio; digits = 2),
    )
end
pretty_table(table)
```

```
Dict{String, Int64} with 12 entries:
  "nonconvex_root"       => 4
  "singular"             => 3
  "automatic_jacobian"   => 6
  "rank_deficient"       => 4
  "wood"                 => 4
  "diffusion"            => 24
  "small_dense"          => 3
  "fixed_variables"      => 2
  "curve_fit"            => 6
  "rosenbrock"           => 12
  "badly_scaled"         => 3
  "nonzero_residual_fit" => 8
┌─────────────────────────────────┬──────────┬──────────┬───────────┐
│                   Configuration │ Accepted │ Coverage │ TimeRatio │
│                          String │   String │  Float64 │   Float64 │
├─────────────────────────────────┼──────────┼──────────┼───────────┤
│            Bounded trust region │    75/79 │    0.917 │      1.43 │
│         Reflective trust region │    76/79 │    0.937 │      6.19 │
│     Bounded Levenberg–Marquardt │    74/79 │    0.924 │      4.56 │
│                          Dogbox │    74/79 │    0.931 │      3.07 │
│          Projected Gauss–Newton │    76/79 │    0.937 │      1.68 │
│     Gauss–Newton (trust region) │    75/79 │    0.927 │      4.44 │
│           Gauss–Newton (hybrid) │    74/79 │    0.917 │      4.36 │
│                 Bounded default │    76/79 │    0.937 │      1.57 │
│  Previous default (transformed) │    65/79 │    0.785 │      8.02 │
│ Transformed Levenberg–Marquardt │    53/79 │    0.681 │      6.21 │
│        Transformed trust region │    60/79 │    0.757 │      1.76 │
└─────────────────────────────────┴──────────┴──────────┴───────────┘
```





The read on this table: the time ratio averages each configuration's
successful subset, so the columns do not establish speedups between methods
with different coverage. The ten best orders at each sequence length:

```julia
orders = map(summary.candidates) do row
    (;
        Order = join(get.(Ref(config_labels), row.order, row.order), " → "),
        Accepted = "$(row.passed)/$(row.cases)",
        Coverage = round(row.family_weighted_coverage; digits = 3),
        TimeRatio = round(row.geometric_time_ratio; digits = 2),
    )
end
pretty_table(unique(orders))
```

```
┌──────────────────────────────────────────────────────────────────────────
─────
│                                                                       Ord
er  ⋯
│                                                                      Stri
ng  ⋯
├──────────────────────────────────────────────────────────────────────────
─────
│                               Bounded trust region → Projected Gauss–Newt
on  ⋯
│                                               Bounded trust region → Dogb
ox  ⋯
│                              Bounded trust region → Reflective trust regi
on  ⋯
│                          Bounded trust region → Bounded Levenberg–Marquar
dt  ⋯
│                                Bounded trust region → Gauss–Newton (hybri
d)  ⋯
│                          Bounded trust region → Gauss–Newton (trust regio
n)  ⋯
│                               Projected Gauss–Newton → Bounded trust regi
on  ⋯
│                            Projected Gauss–Newton → Reflective trust regi
on  ⋯
│                        Projected Gauss–Newton → Bounded Levenberg–Marquar
dt  ⋯
│                                             Projected Gauss–Newton → Dogb
ox  ⋯
│     Bounded trust region → Projected Gauss–Newton → Reflective trust regi
on  ⋯
│ Bounded trust region → Projected Gauss–Newton → Bounded Levenberg–Marquar
dt  ⋯
│                      Bounded trust region → Projected Gauss–Newton → Dogb
ox  ⋯
│ Bounded trust region → Projected Gauss–Newton → Gauss–Newton (trust regio
n)  ⋯
│       Bounded trust region → Projected Gauss–Newton → Gauss–Newton (hybri
d)  ⋯
│                                                                          
 ⋮  ⋱
└──────────────────────────────────────────────────────────────────────────
─────
                                                   3 columns and 15 rows om
itted
```





# Performance profile

The performance profile plots, for each configuration, the family-weighted
fraction of cases solved within a factor τ of the fastest verified native
method on that case:

```julia
profile_configs = [
    "bounded_default" => "Bounded default",
    "bounded_trust_region" => "Bounded trust region",
    "gn_linesearch" => "Projected Gauss–Newton",
    "reflective" => "Reflective trust region",
    "legacy_default" => "Previous default (transformed)",
]
by = Dict((r.case, r.algorithm) => r for r in rows)
pcases = sort!(unique(
    r.case for r in rows if all(n -> haskey(by, (r.case, n)), first.(profile_configs))
))
families = Dict{String, Int}()
for case in pcases
    family = by[case, first(first(profile_configs))].family
    families[family] = get(families, family, 0) + 1
end
weights = Dict(
    case => 1 / (length(families) * families[by[case, first(first(profile_configs))].family])
    for case in pcases
)
fastest = Dict(
    case => minimum(
        (r.time_ns for r in rows if r.case == case && r.algorithm in NATIVE && r.passed);
        init = Inf,
    ) for case in pcases
)

fig = Figure(; size = (800, 450))
ax = Axis(
    fig[1, 1]; xscale = log10, limits = ((1, 1000), (0, 1)),
    xlabel = "Time / fastest verified native method",
    ylabel = "Fraction of cases (equal family weights)",
    title = "Bounded solves: $(length(pcases)) cases, $(length(families)) families",
)
thresholds = exp10.(range(0, 3; length = 500))
for (name, label) in profile_configs
    fractions = [
        sum(
            weights[case] for case in pcases if by[case, name].passed &&
            by[case, name].time_ns <= tau * fastest[case]; init = 0.0,
        ) for tau in thresholds
    ]
    lines!(ax, thresholds, fractions; label, linewidth = name == "bounded_default" ? 2.5 : 1.6)
end
axislegend(ax; position = :rb, framealpha = 0.95, fontsize = 9)
fig
```

![](figures/bounded_solvers_13_1.png)



# Paired trust region versus Gauss–Newton

The two leading native configurations are re-measured under a paired protocol:
both are warmed before either is timed, their measurement order alternates
between cases, and each requests 15 samples. This checks whether the ordering
observed in the single-shot sweep is stable.

```julia
paired_rows = mapreduce(vcat, enumerate(cases)) do (index, case)
    prob = case.prob
    pair = filter(
        p -> first(p) in ("bounded_trust_region", "gn_linesearch"),
        bounded_benchmark_algorithms(case),
    )
    results = map(pair) do (_, alg)
        sol = solve(prob, alg; SOLVE_KWARGS...)
        (sol, bounded_benchmark_metrics(case, sol))
    end
    collect(
        map(isodd(index) ? (1, 2) : (2, 1)) do k
            name, alg = pair[k]
            sol, metrics = results[k]
            trial = @benchmark solve($prob, $alg; abstol = 1.0e-9, reltol = 1.0e-9, maxiters = 1000) samples = 15 evals = 1 seconds = 60
            println(case.name, " / ", name)
            result_row(case, name, sol, metrics, trial)
        end
    )
end
```

```
rosenbrock_2_false_1 / bounded_trust_region
rosenbrock_2_false_1 / gn_linesearch
rosenbrock_2_false_2 / gn_linesearch
rosenbrock_2_false_2 / bounded_trust_region
rosenbrock_2_true_1 / bounded_trust_region
rosenbrock_2_true_1 / gn_linesearch
rosenbrock_2_true_2 / gn_linesearch
rosenbrock_2_true_2 / bounded_trust_region
rosenbrock_20_false_1 / bounded_trust_region
rosenbrock_20_false_1 / gn_linesearch
rosenbrock_20_false_2 / gn_linesearch
rosenbrock_20_false_2 / bounded_trust_region
rosenbrock_20_true_1 / bounded_trust_region
rosenbrock_20_true_1 / gn_linesearch
rosenbrock_20_true_2 / gn_linesearch
rosenbrock_20_true_2 / bounded_trust_region
rosenbrock_100_false_1 / bounded_trust_region
rosenbrock_100_false_1 / gn_linesearch
rosenbrock_100_false_2 / gn_linesearch
rosenbrock_100_false_2 / bounded_trust_region
rosenbrock_100_true_1 / bounded_trust_region
rosenbrock_100_true_1 / gn_linesearch
rosenbrock_100_true_2 / gn_linesearch
rosenbrock_100_true_2 / bounded_trust_region
powell_1 / bounded_trust_region
powell_1 / gn_linesearch
powell_2 / gn_linesearch
powell_2 / bounded_trust_region
powell_3 / bounded_trust_region
powell_3 / gn_linesearch
beale_1 / gn_linesearch
beale_1 / bounded_trust_region
beale_2 / bounded_trust_region
beale_2 / gn_linesearch
beale_3 / gn_linesearch
beale_3 / bounded_trust_region
brown_1 / bounded_trust_region
brown_1 / gn_linesearch
brown_2 / gn_linesearch
brown_2 / bounded_trust_region
brown_3 / bounded_trust_region
brown_3 / gn_linesearch
exponential_0.2_1 / gn_linesearch
exponential_0.2_1 / bounded_trust_region
exponential_0.2_2 / bounded_trust_region
exponential_0.2_2 / gn_linesearch
exponential_0.2_3 / gn_linesearch
exponential_0.2_3 / bounded_trust_region
exponential_3.0_1 / bounded_trust_region
exponential_3.0_1 / gn_linesearch
exponential_3.0_2 / gn_linesearch
exponential_3.0_2 / bounded_trust_region
exponential_3.0_3 / bounded_trust_region
exponential_3.0_3 / gn_linesearch
linear_12_8_0.1 / gn_linesearch
linear_12_8_0.1 / bounded_trust_region
linear_12_8_0.9 / bounded_trust_region
linear_12_8_0.9 / gn_linesearch
linear_4_8_0.1 / gn_linesearch
linear_4_8_0.1 / bounded_trust_region
linear_4_8_0.9 / bounded_trust_region
linear_4_8_0.9 / gn_linesearch
fixed_0.1 / gn_linesearch
fixed_0.1 / bounded_trust_region
fixed_0.9 / bounded_trust_region
fixed_0.9 / gn_linesearch
diffusion_64_false_sparse_0.1 / gn_linesearch
diffusion_64_false_sparse_0.1 / bounded_trust_region
diffusion_64_false_sparse_0.9 / bounded_trust_region
diffusion_64_false_sparse_0.9 / gn_linesearch
diffusion_64_false_operator_0.1 / gn_linesearch
diffusion_64_false_operator_0.1 / bounded_trust_region
diffusion_64_false_operator_0.9 / bounded_trust_region
diffusion_64_false_operator_0.9 / gn_linesearch
diffusion_64_true_sparse_0.1 / gn_linesearch
diffusion_64_true_sparse_0.1 / bounded_trust_region
diffusion_64_true_sparse_0.9 / bounded_trust_region
diffusion_64_true_sparse_0.9 / gn_linesearch
diffusion_64_true_operator_0.1 / gn_linesearch
diffusion_64_true_operator_0.1 / bounded_trust_region
diffusion_64_true_operator_0.9 / bounded_trust_region
diffusion_64_true_operator_0.9 / gn_linesearch
diffusion_256_false_sparse_0.1 / gn_linesearch
diffusion_256_false_sparse_0.1 / bounded_trust_region
diffusion_256_false_sparse_0.9 / bounded_trust_region
diffusion_256_false_sparse_0.9 / gn_linesearch
diffusion_256_false_operator_0.1 / gn_linesearch
diffusion_256_false_operator_0.1 / bounded_trust_region
diffusion_256_false_operator_0.9 / bounded_trust_region
diffusion_256_false_operator_0.9 / gn_linesearch
diffusion_256_true_sparse_0.1 / gn_linesearch
diffusion_256_true_sparse_0.1 / bounded_trust_region
diffusion_256_true_sparse_0.9 / bounded_trust_region
diffusion_256_true_sparse_0.9 / gn_linesearch
diffusion_256_true_operator_0.1 / gn_linesearch
diffusion_256_true_operator_0.1 / bounded_trust_region
diffusion_256_true_operator_0.9 / bounded_trust_region
diffusion_256_true_operator_0.9 / gn_linesearch
diffusion_1024_false_sparse_0.1 / gn_linesearch
diffusion_1024_false_sparse_0.1 / bounded_trust_region
diffusion_1024_false_sparse_0.9 / bounded_trust_region
diffusion_1024_false_sparse_0.9 / gn_linesearch
diffusion_1024_false_operator_0.1 / gn_linesearch
diffusion_1024_false_operator_0.1 / bounded_trust_region
diffusion_1024_false_operator_0.9 / bounded_trust_region
diffusion_1024_false_operator_0.9 / gn_linesearch
diffusion_1024_true_sparse_0.1 / gn_linesearch
diffusion_1024_true_sparse_0.1 / bounded_trust_region
diffusion_1024_true_sparse_0.9 / bounded_trust_region
diffusion_1024_true_sparse_0.9 / gn_linesearch
diffusion_1024_true_operator_0.1 / gn_linesearch
diffusion_1024_true_operator_0.1 / bounded_trust_region
diffusion_1024_true_operator_0.9 / bounded_trust_region
diffusion_1024_true_operator_0.9 / gn_linesearch
freudenstein_roth_1 / gn_linesearch
freudenstein_roth_1 / bounded_trust_region
freudenstein_roth_2 / bounded_trust_region
freudenstein_roth_2 / gn_linesearch
freudenstein_roth_3 / gn_linesearch
freudenstein_roth_3 / bounded_trust_region
freudenstein_roth_4 / bounded_trust_region
freudenstein_roth_4 / gn_linesearch
wood_1 / gn_linesearch
wood_1 / bounded_trust_region
wood_2 / bounded_trust_region
wood_2 / gn_linesearch
wood_3 / gn_linesearch
wood_3 / bounded_trust_region
wood_4 / bounded_trust_region
wood_4 / gn_linesearch
bard_1 / gn_linesearch
bard_1 / bounded_trust_region
bard_2 / bounded_trust_region
bard_2 / gn_linesearch
bard_3 / gn_linesearch
bard_3 / bounded_trust_region
bard_4 / bounded_trust_region
bard_4 / gn_linesearch
kowalik_1 / gn_linesearch
kowalik_1 / bounded_trust_region
kowalik_2 / bounded_trust_region
kowalik_2 / gn_linesearch
kowalik_3 / gn_linesearch
kowalik_3 / bounded_trust_region
kowalik_4 / bounded_trust_region
kowalik_4 / gn_linesearch
ad_rosenbrock_2_false_1 / gn_linesearch
ad_rosenbrock_2_false_1 / bounded_trust_region
ad_rosenbrock_2_true_2 / bounded_trust_region
ad_rosenbrock_2_true_2 / gn_linesearch
ad_rosenbrock_20_false_1 / gn_linesearch
ad_rosenbrock_20_false_1 / bounded_trust_region
ad_rosenbrock_100_false_1 / bounded_trust_region
ad_rosenbrock_100_false_1 / gn_linesearch
ad_exponential_0.2_3 / gn_linesearch
ad_exponential_0.2_3 / bounded_trust_region
ad_exponential_3.0_1 / bounded_trust_region
ad_exponential_3.0_1 / gn_linesearch
158-element Vector{@NamedTuple{case::String, family::String, representation
::Symbol, kind::Symbol, n::Int64, m::Int64, algorithm::String, passed::Bool
, retcode::Symbol, time_ns::Float64, memory::Int64, allocs::Int64, cost::Fl
oat64, residual::Float64, stationarity::Float64, feasible::Bool, error::Str
ing, samples::Int64}}:
 (case = "rosenbrock_2_false_1", family = "rosenbrock", representation = :d
ense, kind = :root, n = 2, m = 2, algorithm = "bounded_trust_region", passe
d = 1, retcode = :Success, time_ns = 12364.0, memory = 7824, allocs = 151, 
cost = 0.0, residual = 0.0, stationarity = 0.0, feasible = 1, error = "", s
amples = 15)
 (case = "rosenbrock_2_false_1", family = "rosenbrock", representation = :d
ense, kind = :root, n = 2, m = 2, algorithm = "gn_linesearch", passed = 1, 
retcode = :Success, time_ns = 23295.0, memory = 34192, allocs = 819, cost =
 0.0, residual = 0.0, stationarity = 0.0, feasible = 1, error = "", samples
 = 15)
 (case = "rosenbrock_2_false_2", family = "rosenbrock", representation = :d
ense, kind = :root, n = 2, m = 2, algorithm = "gn_linesearch", passed = 1, 
retcode = :Success, time_ns = 16682.0, memory = 26224, allocs = 627, cost =
 0.0, residual = 0.0, stationarity = 0.0, feasible = 1, error = "", samples
 = 15)
 (case = "rosenbrock_2_false_2", family = "rosenbrock", representation = :d
ense, kind = :root, n = 2, m = 2, algorithm = "bounded_trust_region", passe
d = 1, retcode = :Success, time_ns = 8176.0, memory = 7824, allocs = 151, c
ost = 0.0, residual = 0.0, stationarity = 0.0, feasible = 1, error = "", sa
mples = 15)
 (case = "rosenbrock_2_true_1", family = "rosenbrock", representation = :de
nse, kind = :least_squares, n = 2, m = 2, algorithm = "bounded_trust_region
", passed = 1, retcode = :Success, time_ns = 11712.0, memory = 7824, allocs
 = 149, cost = 0.125, residual = 0.5, stationarity = 0.0, feasible = 1, err
or = "", samples = 15)
 (case = "rosenbrock_2_true_1", family = "rosenbrock", representation = :de
nse, kind = :least_squares, n = 2, m = 2, algorithm = "gn_linesearch", pass
ed = 1, retcode = :Success, time_ns = 21140.0, memory = 32272, allocs = 764
, cost = 0.125, residual = 0.5, stationarity = 0.0, feasible = 1, error = "
", samples = 15)
 (case = "rosenbrock_2_true_2", family = "rosenbrock", representation = :de
nse, kind = :least_squares, n = 2, m = 2, algorithm = "gn_linesearch", pass
ed = 1, retcode = :Success, time_ns = 11893.0, memory = 18992, allocs = 444
, cost = 0.125, residual = 0.5, stationarity = 0.0, feasible = 1, error = "
", samples = 15)
 (case = "rosenbrock_2_true_2", family = "rosenbrock", representation = :de
nse, kind = :least_squares, n = 2, m = 2, algorithm = "bounded_trust_region
", passed = 1, retcode = :Success, time_ns = 9909.0, memory = 7824, allocs 
= 149, cost = 0.125, residual = 0.5, stationarity = 0.0, feasible = 1, erro
r = "", samples = 15)
 (case = "rosenbrock_20_false_1", family = "rosenbrock", representation = :
dense, kind = :root, n = 20, m = 20, algorithm = "bounded_trust_region", pa
ssed = 1, retcode = :Success, time_ns = 46659.0, memory = 21176, allocs = 1
54, cost = 0.0, residual = 0.0, stationarity = 0.0, feasible = 1, error = "
", samples = 15)
 (case = "rosenbrock_20_false_1", family = "rosenbrock", representation = :
dense, kind = :root, n = 20, m = 20, algorithm = "gn_linesearch", passed = 
1, retcode = :Success, time_ns = 160085.0, memory = 261096, allocs = 864, c
ost = 0.0, residual = 0.0, stationarity = 0.0, feasible = 1, error = "", sa
mples = 15)
 ⋮
 (case = "ad_rosenbrock_2_true_2", family = "automatic_jacobian", represent
ation = :dense, kind = :least_squares, n = 2, m = 2, algorithm = "gn_linese
arch", passed = 1, retcode = :Success, time_ns = 8646.0, memory = 17360, al
locs = 398, cost = 0.125, residual = 0.5, stationarity = 0.0, feasible = 1,
 error = "", samples = 15)
 (case = "ad_rosenbrock_20_false_1", family = "automatic_jacobian", represe
ntation = :dense, kind = :root, n = 20, m = 20, algorithm = "gn_linesearch"
, passed = 1, retcode = :Success, time_ns = 171425.0, memory = 260536, allo
cs = 819, cost = 0.0, residual = 0.0, stationarity = 0.0, feasible = 1, err
or = "", samples = 15)
 (case = "ad_rosenbrock_20_false_1", family = "automatic_jacobian", represe
ntation = :dense, kind = :root, n = 20, m = 20, algorithm = "bounded_trust_
region", passed = 1, retcode = :Success, time_ns = 64223.0, memory = 21064,
 allocs = 119, cost = 0.0, residual = 0.0, stationarity = 0.0, feasible = 1
, error = "", samples = 15)
 (case = "ad_rosenbrock_100_false_1", family = "automatic_jacobian", repres
entation = :dense, kind = :root, n = 100, m = 100, algorithm = "bounded_tru
st_region", passed = 1, retcode = :Success, time_ns = 950056.0, memory = 27
9328, allocs = 121, cost = 0.0, residual = 0.0, stationarity = 0.0, feasibl
e = 1, error = "", samples = 15)
 (case = "ad_rosenbrock_100_false_1", family = "automatic_jacobian", repres
entation = :dense, kind = :root, n = 100, m = 100, algorithm = "gn_linesear
ch", passed = 1, retcode = :Success, time_ns = 1.534197e6, memory = 3908768
, allocs = 821, cost = 0.0, residual = 0.0, stationarity = 0.0, feasible = 
1, error = "", samples = 15)
 (case = "ad_exponential_0.2_3", family = "automatic_jacobian", representat
ion = :dense, kind = :least_squares, n = 3, m = 40, algorithm = "gn_linesea
rch", passed = 1, retcode = :Success, time_ns = 236830.0, memory = 363936, 
allocs = 3085, cost = 1.2572470676959876e-30, residual = 4.440892098500626e
-16, stationarity = 7.771561172376096e-16, feasible = 1, error = "", sample
s = 15)
 (case = "ad_exponential_0.2_3", family = "automatic_jacobian", representat
ion = :dense, kind = :least_squares, n = 3, m = 40, algorithm = "bounded_tr
ust_region", passed = 1, retcode = :Success, time_ns = 96263.0, memory = 17
1232, allocs = 393, cost = 1.1093356479670479e-30, residual = 4.44089209850
0626e-16, stationarity = 5.551115123125783e-15, feasible = 1, error = "", s
amples = 15)
 (case = "ad_exponential_3.0_1", family = "automatic_jacobian", representat
ion = :dense, kind = :least_squares, n = 3, m = 40, algorithm = "bounded_tr
ust_region", passed = 1, retcode = :Success, time_ns = 32912.0, memory = 32
208, allocs = 344, cost = 3.107742188021464e-28, residual = 5.2180482157382
36e-15, stationarity = 1.9267920592369592e-13, feasible = 1, error = "", sa
mples = 15)
 (case = "ad_exponential_3.0_1", family = "automatic_jacobian", representat
ion = :dense, kind = :least_squares, n = 3, m = 40, algorithm = "gn_linesea
rch", passed = 1, retcode = :Success, time_ns = 34235.0, memory = 58400, al
locs = 628, cost = 2.60526305959655e-26, residual = 5.417888360170764e-14, 
stationarity = 1.1885492590124613e-12, feasible = 1, error = "", samples = 
15)
```





On the cases both methods solve, the table reports how often trust region was
faster, the family-weighted geometric mean of the Gauss–Newton/trust-region
time ratio, and the unweighted ratio on the operator cases:

```julia
pby = Dict((r.case, r.algorithm) => r for r in paired_rows)
common = sort!(unique(
    r.case for r in paired_rows if pby[r.case, "bounded_trust_region"].passed &&
    pby[r.case, "gn_linesearch"].passed
))
pfamilies = Dict{String, Int}()
for case in common
    pfamilies[pby[case, "bounded_trust_region"].family] =
        get(pfamilies, pby[case, "bounded_trust_region"].family, 0) + 1
end
pweights = Dict(
    case => 1 / (length(pfamilies) * pfamilies[pby[case, "bounded_trust_region"].family])
    for case in common
)
ratios = Dict(
    case => pby[case, "gn_linesearch"].time_ns / pby[case, "bounded_trust_region"].time_ns
    for case in common
)
tr_faster = count(
    case -> pby[case, "bounded_trust_region"].time_ns < pby[case, "gn_linesearch"].time_ns,
    common,
)
weighted_ratio = exp(
    sum(pweights[case] * log(ratios[case]) for case in common) /
    sum(pweights[case] for case in common),
)
operator = filter(
    case -> pby[case, "bounded_trust_region"].representation == :operator, common,
)
operator_ratio = exp(mean(log(ratios[case]) for case in operator))

pretty_table([
    (; Metric = "Cases solved by both", Value = length(common)),
    (; Metric = "Cases where trust region was faster", Value = "$(tr_faster)/$(length(common))"),
    (; Metric = "Family-weighted GN/TR time ratio", Value = round(weighted_ratio; digits = 3)),
    (; Metric = "Operator cases", Value = length(operator)),
    (; Metric = "Operator GN/TR time ratio", Value = round(operator_ratio; digits = 3)),
])
```

```
┌─────────────────────────────────────┬───────┐
│                              Metric │ Value │
├─────────────────────────────────────┼───────┤
│                Cases solved by both │    75 │
│ Cases where trust region was faster │ 55/75 │
│    Family-weighted GN/TR time ratio │ 1.198 │
│                      Operator cases │    12 │
│           Operator GN/TR time ratio │ 0.494 │
└─────────────────────────────────────┴───────┘
```





# Limits

These are local optimization results, not guarantees of global convergence.
The suite does not cover GPU execution, distributed problems, noisy residuals,
arbitrary precision, or every AD backend and preconditioner. Dense small
problems and one sparse PDE family cannot establish a universal ordering. The
transformed baselines must use the corrected analytic derivative chain rule;
results obtained before that fix are unsuitable for solver recommendations.


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/NonlinearProblem","bounded_solvers.jmd")
```

Computer Information:

```
Julia Version 1.12.7
Commit 6d172b025e4 (2026-08-15 08:05 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 10 × AMD Ryzen 5 9600X 6-Core Processor
  WORD_SIZE: 64
  LLVM: libLLVM-18.1.7 (ORCJIT, znver5)
  GC: Built with stock GC
Threads: 10 default, 1 interactive, 10 GC (on 10 virtual cores)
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
  [d360d2e6] ChainRulesCore v1.27.0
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

