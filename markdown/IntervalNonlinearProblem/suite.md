---
author: "Fabian Gittins"
title: "Interval Rootfinding Test Suite"
---


In this benchmark, we will examine how the interval root-finding algorithms
provided in `BracketingNonlinearSolve.jl` and `SimpleNonlinearSolve.jl` fare against one another for a selection of
challenging test functions from the literature.

## `Roots.jl` baseline

To give us a sensible measure to compare with, we will use the `Roots.jl` package
as a baseline,

```julia
using BenchmarkTools
using Roots
```




and search for the roots of the function

```julia
f(u, p) = u * sin(u) - p;
```




To get a good idea of the performance of the algorithms, we will use a large
number of random `p` values and determine the roots with all of them.
Specifically, we will draw `N = 100_000` random values (which we seed for
reproducibility),

```julia
using Random

Random.seed!(42)

const N = 100_000
ps = 1.5 .* rand(N)

function g!(out, ps, uspan)
    for i in 1:N
        out[i] = find_zero(f, uspan, ps[i])
    end
    out
end;
```




Now, we can run the benchmark for `Roots.jl`:

```julia
out = zeros(N)
uspan = (0.0, 2.0)

@btime g!(out, ps, uspan);
```

```
121.971 ms (0 allocations: 0 bytes)
```





However, speed is not the only thing we care about. We also want the algorithms
to be accurate. We will use the mean of the absolute errors to measure the
accuracy,

```julia
println("Mean absolute error: $(mean(abs.(f.(out, ps))))")
```

```
Mean absolute error: 3.850522738114634e-17
```





For simplicity, we will assume the default tolerances of the methods, while
noting that these can be set.

## `BracketingNonlinearSolve.jl` algorithms

With the preliminaries out of the way, let's see how the `BracketingNonlinearSolve.jl`
solvers perform! We define a (non-allocating) function to benchmark,

```julia
using BracketingNonlinearSolve
using BracketingNonlinearSolve: Bisection # Roots also exports Bisection leading to a name conflict

function h!(out, ps, uspan, alg)
    for i in 1:N
        prob = IntervalNonlinearProblem{false}(IntervalNonlinearFunction{false}(f), uspan, ps[i])
        sol = solve(prob, alg)
        out[i] = sol.u
    end
    out
end;
```




and loop through the methods,

```julia
for alg in (Alefeld, Bisection, Brent, Falsi,
    ITP, Muller, Ridder, ModAB)
    println("Benchmark of $alg:")
    @btime h!($out, $ps, $uspan, $(alg()))
    println("Mean absolute error: $(mean(abs.(f.(out, ps))))\n")
end
```

```
Benchmark of BracketingNonlinearSolve.Alefeld:
  77.069 ms (0 allocations: 0 bytes)
Mean absolute error: 8.182679480589277e-15

Benchmark of BracketingNonlinearSolve.Bisection:
  62.135 ms (0 allocations: 0 bytes)
Mean absolute error: 1.3280442898291502e-13

Benchmark of BracketingNonlinearSolve.Brent:
  19.778 ms (0 allocations: 0 bytes)
Mean absolute error: 1.4358601046743815e-14

Benchmark of BracketingNonlinearSolve.Falsi:
  61.311 ms (0 allocations: 0 bytes)
Mean absolute error: 2.2704001668921334e-12

Benchmark of BracketingNonlinearSolve.ITP:
  23.602 ms (0 allocations: 0 bytes)
Mean absolute error: 1.6533434955381716e-16

Benchmark of BracketingNonlinearSolve.Muller:
  14.017 ms (0 allocations: 0 bytes)
Mean absolute error: 2.0138978308733098e-14

Benchmark of BracketingNonlinearSolve.Ridder:
  19.791 ms (0 allocations: 0 bytes)
Mean absolute error: 8.267108511975618e-15

Benchmark of BracketingNonlinearSolve.ModAB:
  15.631 ms (0 allocations: 0 bytes)
Mean absolute error: 4.557814981551514e-17
```





Although each method finds the roots with different accuracies, we can see that
all the `BracketingNonlinearSolve.jl` algorithms are performant and non-allocating.

## A different function

At this point, we will consider a separate function to solve. We will now
search for the root of

```julia
g(u) = exp(u) - 1e-15;
```




The root of this particular function is analytic and given by
`u = - 15 * log(10)`. Due to the nature of the function, it can be difficult to
numerically resolve the root.

Since we do not adjust the value of `p` here, we will just solve this same
function `N` times. As before, we start with `Roots.jl`,

```julia
function i!(out, uspan)
    for i in 1:N
        out[i] = find_zero(g, uspan)
    end
    out
end

uspan = (-100.0, 0.0)

@btime i!(out, uspan)
println("Mean absolute error: $(mean(abs.(g.(out))))")
```

```
83.824 ms (0 allocations: 0 bytes)
Mean absolute error: 1.1832913578315177e-30
```





So, how do the `BracketingNonlinearSolve.jl` methods fare?

```julia
g(u, p) = g(u)

function j!(out, uspan, alg)
    N = length(out)
    for i in 1:N
        prob = IntervalNonlinearProblem{false}(IntervalNonlinearFunction{false}(g), uspan)
        sol = solve(prob, alg)
        out[i] = sol.u
    end
    out
end

for alg in (Alefeld, Bisection, Brent, Falsi,
    ITP, Muller, Ridder, ModAB)
    println("Benchmark of $alg:")
    @btime j!($out, $uspan, $(alg()))
    println("Mean absolute error: $(mean(abs.(g.(out))))\n")
end
```

```
Benchmark of BracketingNonlinearSolve.Alefeld:
  114.671 ms (0 allocations: 0 bytes)
Mean absolute error: 5.9164567891575885e-30

Benchmark of BracketingNonlinearSolve.Bisection:
  27.431 ms (0 allocations: 0 bytes)
Mean absolute error: 3.4512664603419266e-29

Benchmark of BracketingNonlinearSolve.Brent:
  37.854 ms (0 allocations: 0 bytes)
Mean absolute error: 1.1832913578315177e-30

Benchmark of BracketingNonlinearSolve.Falsi:
  30.111 ms (0 allocations: 0 bytes)
Mean absolute error: 3.4512664603419266e-29

Benchmark of BracketingNonlinearSolve.ITP:
  63.909 ms (0 allocations: 0 bytes)
Mean absolute error: 1.1832913578315177e-30

Benchmark of BracketingNonlinearSolve.Muller:
  3.126 ms (0 allocations: 0 bytes)
Mean absolute error: 9.999998071250149e-16

Benchmark of BracketingNonlinearSolve.Ridder:
  42.096 ms (0 allocations: 0 bytes)
Mean absolute error: 1.1832913578315177e-30

Benchmark of BracketingNonlinearSolve.ModAB:
  17.426 ms (0 allocations: 0 bytes)
Mean absolute error: 1.1832913578315177e-30
```





Again, we see that the `BracketingNonlinearSolve.jl` root-finding algorithms are fast.
However, it is notable that some are able to resolve the root more accurately
than others. This is entirely to be expected as some of the algorithms, like
`Bisection`, bracket the root and thus will reliably converge to high accuracy.
Others, like `Muller`, are not bracketing methods, but can be extremely fast.

## Extended Test Suite with Challenging Functions

Now we'll test the algorithms on a comprehensive suite of challenging test functions
commonly used in the interval rootfinding literature. These functions exhibit various
difficulties such as multiple roots, nearly flat regions, discontinuities, and
extreme sensitivity.

```julia
using Statistics

# Define challenging test functions
test_functions = [
    # Function 1: Polynomial with multiple roots  
    (name = "Wilkinson-like polynomial",
        f = (u, p) -> (u - 1) * (u - 2) * (u - 3) * (u - 4) * (u - 5) - p,
        interval = (0.5, 5.5),
        p = 0.05),

    # Function 2: Trigonometric with multiple roots
    (name = "sin(x) - 0.5x",
        f = (u, p) -> sin(u) - 0.5*u - p,
        interval = (-10.0, 10.0),
        p = 0.3),

    # Function 3: Exponential function (sensitive near zero)
    (name = "exp(x) - 1 - x - x²/2",
        f = (u, p) -> exp(u) - 1 - u - u^2/2 - p,
        interval = (-2.0, 2.0),
        p = 0.005),

    # Function 4: Rational function with pole
    (name = "1/(x-0.5) - 2",
        f = (u, p) -> 1/(u - 0.5) - 2 - p,
        interval = (0.6, 2.0),
        p = 0.05),

    # Function 5: Logarithmic function
    (name = "log(x) - x + 2",
        f = (u, p) -> log(u) - u + 2 - p,
        interval = (0.1, 3.0),
        p = 0.05),

    # Function 6: High oscillation function
    (name = "sin(20x) + sin(x) + x",
        f = (u, p) -> sin(20*u) + sin(u) + u - p,
        interval = (-5.0, 5.0),
        p = 2.0),

    # Function 7: Function with very flat region
    (name = "x³ - 2x² + x",
        f = (u, p) -> u^3 - 2*u^2 + u - p,
        interval = (-1.0, 2.0),
        p = 0.025),

    # Function 8: Bessel-like function
    (name = "x·sin(1/x) - 0.1",
        f = (u, p) -> u * sin(1/u) - 0.1 - p,
        interval = (0.01, 1.0),
        p = 0.01)
]

# Add SimpleNonlinearSolve algorithms  
using SimpleNonlinearSolve

# Combined algorithm list from both packages
all_algorithms = [
    (name = "Alefeld (BNS)", alg = () -> Alefeld(), package = "BracketingNonlinearSolve"),
    (name = "Bisection (BNS)", alg = () -> Bisection(), package = "BracketingNonlinearSolve"),
    (name = "Brent (BNS)", alg = () -> Brent(), package = "BracketingNonlinearSolve"),
    (name = "Falsi (BNS)", alg = () -> Falsi(), package = "BracketingNonlinearSolve"),
    (name = "ITP (BNS)", alg = () -> ITP(), package = "BracketingNonlinearSolve"),
    (name = "Ridder (BNS)", alg = () -> Ridder(), package = "BracketingNonlinearSolve"),
    (name = "ModAB (BNS)", alg = () -> ModAB(), package = "BracketingNonlinearSolve"),
    (name = "Bisection (SNS)", alg = () -> SimpleNonlinearSolve.Bisection(),
        package = "SimpleNonlinearSolve"),
    (name = "Brent (SNS)", alg = () -> SimpleNonlinearSolve.Brent(),
        package = "SimpleNonlinearSolve"),
    (name = "Falsi (SNS)", alg = () -> SimpleNonlinearSolve.Falsi(),
        package = "SimpleNonlinearSolve"),
    (name = "Ridders (SNS)", alg = () -> SimpleNonlinearSolve.Ridder(),
        package = "SimpleNonlinearSolve")
]

# Benchmark function for testing all algorithms on a given function
function benchmark_function(test_func, N_samples = 10000)
    println("\n=== Testing: $(test_func.name) ===")
    println("Interval: $(test_func.interval)")
    println("Parameter: $(test_func.p)")

    results = []

    # Test Roots.jl baseline
    try
        # Cache the function for Roots.jl
        roots_func = u -> test_func.f(u, test_func.p)

        # Warmup run to exclude compilation time
        find_zero(roots_func, test_func.interval)

        # Actual timing
        time_roots = @elapsed begin
            for i in 1:N_samples
                root = find_zero(roots_func, test_func.interval)
            end
        end

        # Calculate error using one solve
        final_root = find_zero(roots_func, test_func.interval)
        error_roots = abs(test_func.f(final_root, test_func.p))

        println("Roots.jl: $(round(time_roots*1000, digits=2)) ms, Error: $(round(error_roots, sigdigits=3))")
        push!(results, (
            name = "Roots.jl", time = time_roots, error = error_roots, success = true))
    catch e
        println("Roots.jl: FAILED - $e")
        push!(results, (name = "Roots.jl", time = Inf, error = Inf, success = false))
    end

    # Test all algorithms
    for alg_info in all_algorithms
        try
            # Warmup run to exclude compilation time
            prob_warmup = IntervalNonlinearProblem{false}(
                IntervalNonlinearFunction{false}(test_func.f),
                test_func.interval, test_func.p)
            solve(prob_warmup, alg_info.alg())

            # Actual timing
            time_taken = @elapsed begin
                for i in 1:N_samples
                    prob = IntervalNonlinearProblem{false}(
                        IntervalNonlinearFunction{false}(test_func.f),
                        test_func.interval, test_func.p)
                    sol = solve(prob, alg_info.alg())
                end
            end

            # Calculate error using one solve
            prob_final = IntervalNonlinearProblem{false}(
                IntervalNonlinearFunction{false}(test_func.f),
                test_func.interval, test_func.p)
            sol_final = solve(prob_final, alg_info.alg())
            error_val = abs(test_func.f(sol_final.u, test_func.p))

            println("$(alg_info.name): $(round(time_taken*1000, digits=2)) ms, Error: $(round(error_val, sigdigits=3))")
            push!(results, (
                name = alg_info.name, time = time_taken, error = error_val, success = true))
        catch e
            println("$(alg_info.name): FAILED - $e")
            push!(results, (name = alg_info.name, time = Inf, error = Inf, success = false))
        end
    end

    return results
end

# Run benchmarks on all test functions
all_results = []
for test_func in test_functions
    results = benchmark_function(test_func, 10000)  # Increased N since we're using fixed parameters
    push!(all_results, (func_name = test_func.name, results = results))
end
```

```
=== Testing: Wilkinson-like polynomial ===
Interval: (0.5, 5.5)
Parameter: 0.05
Roots.jl: 6.35 ms, Error: 1.87e-15
Alefeld (BNS): 5.83 ms, Error: 7.79e-15
Bisection (BNS): 1.85 ms, Error: 4.53e-12
Brent (BNS): 1.95 ms, Error: 1.12e-14
Falsi (BNS): 25.33 ms, Error: 2.79e-13
ITP (BNS): 2.35 ms, Error: 1.22e-15
Ridder (BNS): 2.61 ms, Error: 6.59e-16
ModAB (BNS): 1.66 ms, Error: 1.22e-15
Bisection (SNS): 1.95 ms, Error: 4.53e-12
Brent (SNS): 2.02 ms, Error: 1.12e-14
Falsi (SNS): 26.03 ms, Error: 2.79e-13
Ridders (SNS): 3.21 ms, Error: 6.59e-16

=== Testing: sin(x) - 0.5x ===
Interval: (-10.0, 10.0)
Parameter: 0.3
Roots.jl: 10.35 ms, Error: 5.55e-17
Alefeld (BNS): 13.1 ms, Error: 5.55e-17
Bisection (BNS): 4.77 ms, Error: 1.09e-13
Brent (BNS): 4.25 ms, Error: 1.74e-14
Falsi (BNS): 8.42 ms, Error: 9.63e-14
ITP (BNS): 3.65 ms, Error: 5.55e-17
Ridder (BNS): 3.28 ms, Error: 9.44e-16
ModAB (BNS): 2.47 ms, Error: 5.55e-17
Bisection (SNS): 3.83 ms, Error: 1.09e-13
Brent (SNS): 3.15 ms, Error: 1.74e-14
Falsi (SNS): 8.42 ms, Error: 9.63e-14
Ridders (SNS): 3.15 ms, Error: 9.44e-16

=== Testing: exp(x) - 1 - x - x²/2 ===
Interval: (-2.0, 2.0)
Parameter: 0.005
Roots.jl: 9.83 ms, Error: 5.12e-17
Alefeld (BNS): 18.19 ms, Error: 7.89e-17
Bisection (BNS): 3.46 ms, Error: 9.59e-15
Brent (BNS): 4.58 ms, Error: 1.82e-17
Falsi (BNS): 333.26 ms, Error: 2.98e-13
ITP (BNS): 3.88 ms, Error: 3.21e-17
Ridder (BNS): 3.66 ms, Error: 6.68e-17
ModAB (BNS): 2.84 ms, Error: 1.01e-16
Bisection (SNS): 3.47 ms, Error: 9.59e-15
Brent (SNS): 4.68 ms, Error: 1.82e-17
Falsi (SNS): 334.37 ms, Error: 2.98e-13
Ridders (SNS): 3.66 ms, Error: 6.68e-17

=== Testing: 1/(x-0.5) - 2 ===
Interval: (0.6, 2.0)
Parameter: 0.05
Roots.jl: 6.13 ms, Error: 2.64e-16
Alefeld (BNS): 3.6 ms, Error: 6.25e-16
Bisection (BNS): 1.72 ms, Error: 2.4e-13
Brent (BNS): 2.89 ms, Error: 2.64e-16
Falsi (BNS): 48.81 ms, Error: 4.65e-13
ITP (BNS): 3.3 ms, Error: 2.64e-16
Ridder (BNS): 2.05 ms, Error: 2.64e-16
ModAB (BNS): 1.5 ms, Error: 2.64e-16
Bisection (SNS): 1.65 ms, Error: 2.4e-13
Brent (SNS): 2.93 ms, Error: 2.64e-16
Falsi (SNS): 48.86 ms, Error: 4.65e-13
Ridders (SNS): 2.0 ms, Error: 2.64e-16

=== Testing: log(x) - x + 2 ===
Interval: (0.1, 3.0)
Parameter: 0.05
Roots.jl: 9.57 ms, Error: 4.16e-17
Alefeld (BNS): 12.77 ms, Error: 4.16e-17
Bisection (BNS): 4.76 ms, Error: 6.88e-13
Brent (BNS): 3.9 ms, Error: 4.16e-17
Falsi (BNS): 15.88 ms, Error: 1.01e-12
ITP (BNS): 4.63 ms, Error: 4.16e-17
Ridder (BNS): 3.96 ms, Error: 2.7e-14
ModAB (BNS): 2.97 ms, Error: 4.16e-17
Bisection (SNS): 4.79 ms, Error: 6.88e-13
Brent (SNS): 3.87 ms, Error: 4.16e-17
Falsi (SNS): 15.75 ms, Error: 1.01e-12
Ridders (SNS): 3.85 ms, Error: 2.7e-14

=== Testing: sin(20x) + sin(x) + x ===
Interval: (-5.0, 5.0)
Parameter: 2.0
Roots.jl: 12.98 ms, Error: 4.44e-16
Alefeld (BNS): 39.95 ms, Error: 8.88e-16
Bisection (BNS): 6.29 ms, Error: 1.73e-12
Brent (BNS): 4.94 ms, Error: 2.66e-15
Falsi (BNS): 11.83 ms, Error: 2.43e-13
ITP (BNS): 4.5 ms, Error: 2.66e-15
Ridder (BNS): 8.7 ms, Error: 3.11e-15
ModAB (BNS): 3.92 ms, Error: 0.0
Bisection (SNS): 6.37 ms, Error: 1.73e-12
Brent (SNS): 4.96 ms, Error: 2.66e-15
Falsi (SNS): 12.2 ms, Error: 2.43e-13
Ridders (SNS): 8.66 ms, Error: 3.11e-15

=== Testing: x³ - 2x² + x ===
Interval: (-1.0, 2.0)
Parameter: 0.025
Roots.jl: 6.82 ms, Error: 0.0
Alefeld (BNS): 4.18 ms, Error: 9.02e-17
Bisection (BNS): 1.68 ms, Error: 1.88e-14
Brent (BNS): 3.14 ms, Error: 3.12e-16
Falsi (BNS): 54.18 ms, Error: 2.98e-13
ITP (BNS): 2.67 ms, Error: 3.47e-18
Ridder (BNS): 2.01 ms, Error: 0.0
ModAB (BNS): 1.53 ms, Error: 0.0
Bisection (SNS): 1.61 ms, Error: 1.88e-14
Brent (SNS): 3.21 ms, Error: 3.12e-16
Falsi (SNS): 53.82 ms, Error: 2.98e-13
Ridders (SNS): 2.0 ms, Error: 0.0

=== Testing: x·sin(1/x) - 0.1 ===
Interval: (0.01, 1.0)
Parameter: 0.01
Roots.jl: 9.8 ms, Error: 8.67e-18
Alefeld (BNS): 17.51 ms, Error: 8.67e-18
Bisection (BNS): 4.15 ms, Error: 3.57e-13
Brent (BNS): 3.83 ms, Error: 1.61e-16
Falsi (BNS): 8.71 ms, Error: 5.3e-13
ITP (BNS): 3.69 ms, Error: 8.67e-18
Ridder (BNS): 2.82 ms, Error: 2.86e-16
ModAB (BNS): 3.35 ms, Error: 6.42e-17
Bisection (SNS): 4.11 ms, Error: 3.57e-13
Brent (SNS): 3.81 ms, Error: 1.61e-16
Falsi (SNS): 8.6 ms, Error: 5.3e-13
Ridders (SNS): 2.81 ms, Error: 2.86e-16
```





## Performance Summary

Let's create a summary table of the results:

```julia
using Printf

function print_summary_table(all_results)
    println("\n" * "="^80)
    println("COMPREHENSIVE BENCHMARK SUMMARY")
    println("="^80)

    # Get all algorithm names
    alg_names = unique([r.name for func_results in all_results
                        for r in func_results.results])

    # Print header
    @printf "%-25s" "Function"
    for alg in alg_names
        @printf "%-15s" alg[1:min(14, length(alg))]
    end
    println()
    println("-"^(25 + 15*length(alg_names)))

    # Print results for each function
    for func_result in all_results
        @printf "%-25s" func_result.func_name[1:min(24, length(func_result.func_name))]

        for alg in alg_names
            # Find result for this algorithm
            alg_result = findfirst(r -> r.name == alg, func_result.results)
            if alg_result !== nothing
                result = func_result.results[alg_result]
                if result.success && result.time < 1.0  # Reasonable time limit
                    @printf "%-15s" "$(round(result.time*1000, digits=1))ms"
                else
                    @printf "%-15s" "FAIL"
                end
            else
                @printf "%-15s" "N/A"
            end
        end
        println()
    end

    println("\n" * "="^80)
    println("Notes:")
    println("- Times shown in milliseconds for 10000 function evaluations")
    println("- BNS = BracketingNonlinearSolve.jl, SNS = SimpleNonlinearSolve.jl")
    println("- FAIL indicates algorithm failed or took excessive time")
    println("- Compilation time excluded via warmup runs")
    println("="^80)
end

print_summary_table(all_results)
```

```
===========================================================================
=====
COMPREHENSIVE BENCHMARK SUMMARY
===========================================================================
=====
Function                 Roots.jl       Alefeld (BNS)  Bisection (BNS Brent
 (BNS)    Falsi (BNS)    ITP (BNS)      Ridder (BNS)   ModAB (BNS)    Bisec
tion (SNS Brent (SNS)    Falsi (SNS)    Ridders (SNS)  
---------------------------------------------------------------------------
---------------------------------------------------------------------------
-------------------------------------------------------
Wilkinson-like polynomia 6.3ms          5.8ms          1.9ms          1.9ms
          25.3ms         2.4ms          2.6ms          1.7ms          2.0ms
          2.0ms          26.0ms         3.2ms          
sin(x) - 0.5x            10.3ms         13.1ms         4.8ms          4.3ms
          8.4ms          3.6ms          3.3ms          2.5ms          3.8ms
          3.1ms          8.4ms          3.1ms          
exp(x) - 1 - x - x²/     9.8ms          18.2ms         3.5ms          4.6ms
          333.3ms        3.9ms          3.7ms          2.8ms          3.5ms
          4.7ms          334.4ms        3.7ms          
1/(x-0.5) - 2            6.1ms          3.6ms          1.7ms          2.9ms
          48.8ms         3.3ms          2.1ms          1.5ms          1.6ms
          2.9ms          48.9ms         2.0ms          
log(x) - x + 2           9.6ms          12.8ms         4.8ms          3.9ms
          15.9ms         4.6ms          4.0ms          3.0ms          4.8ms
          3.9ms          15.7ms         3.9ms          
sin(20x) + sin(x) + x    13.0ms         40.0ms         6.3ms          4.9ms
          11.8ms         4.5ms          8.7ms          3.9ms          6.4ms
          5.0ms          12.2ms         8.7ms          
x³ - 2x² +               6.8ms          4.2ms          1.7ms          3.1ms
          54.2ms         2.7ms          2.0ms          1.5ms          1.6ms
          3.2ms          53.8ms         2.0ms          
x·sin(1/x) - 0.          9.8ms          17.5ms         4.2ms          3.8ms
          8.7ms          3.7ms          2.8ms          3.4ms          4.1ms
          3.8ms          8.6ms          2.8ms          

===========================================================================
=====
Notes:
- Times shown in milliseconds for 10000 function evaluations
- BNS = BracketingNonlinearSolve.jl, SNS = SimpleNonlinearSolve.jl
- FAIL indicates algorithm failed or took excessive time
- Compilation time excluded via warmup runs
===========================================================================
=====
```





## Accuracy Analysis

Now let's examine the accuracy of each method:

```julia
function print_accuracy_table(all_results)
    println("\n" * "="^80)
    println("ACCURACY ANALYSIS (Absolute Error)")
    println("="^80)

    alg_names = unique([r.name for func_results in all_results
                        for r in func_results.results])

    # Print header
    @printf "%-25s" "Function"
    for alg in alg_names
        @printf "%-15s" alg[1:min(14, length(alg))]
    end
    println()
    println("-"^(25 + 15*length(alg_names)))

    # Print results for each function
    for func_result in all_results
        @printf "%-25s" func_result.func_name[1:min(24, length(func_result.func_name))]

        for alg in alg_names
            alg_result = findfirst(r -> r.name == alg, func_result.results)
            if alg_result !== nothing
                result = func_result.results[alg_result]
                if result.success && result.error < 1e10
                    @printf "%-15s" "$(round(result.error, sigdigits=2))"
                else
                    @printf "%-15s" "FAIL"
                end
            else
                @printf "%-15s" "N/A"
            end
        end
        println()
    end

    println("="^80)
end

print_accuracy_table(all_results)
```

```
===========================================================================
=====
ACCURACY ANALYSIS (Absolute Error)
===========================================================================
=====
Function                 Roots.jl       Alefeld (BNS)  Bisection (BNS Brent
 (BNS)    Falsi (BNS)    ITP (BNS)      Ridder (BNS)   ModAB (BNS)    Bisec
tion (SNS Brent (SNS)    Falsi (SNS)    Ridders (SNS)  
---------------------------------------------------------------------------
---------------------------------------------------------------------------
-------------------------------------------------------
Wilkinson-like polynomia 1.9e-15        7.8e-15        4.5e-12        1.1e-
14        2.8e-13        1.2e-15        6.6e-16        1.2e-15        4.5e-
12        1.1e-14        2.8e-13        6.6e-16        
sin(x) - 0.5x            5.6e-17        5.6e-17        1.1e-13        1.7e-
14        9.6e-14        5.6e-17        9.4e-16        5.6e-17        1.1e-
13        1.7e-14        9.6e-14        9.4e-16        
exp(x) - 1 - x - x²/     5.1e-17        7.9e-17        9.6e-15        1.8e-
17        3.0e-13        3.2e-17        6.7e-17        1.0e-16        9.6e-
15        1.8e-17        3.0e-13        6.7e-17        
1/(x-0.5) - 2            2.6e-16        6.2e-16        2.4e-13        2.6e-
16        4.6e-13        2.6e-16        2.6e-16        2.6e-16        2.4e-
13        2.6e-16        4.6e-13        2.6e-16        
log(x) - x + 2           4.2e-17        4.2e-17        6.9e-13        4.2e-
17        1.0e-12        4.2e-17        2.7e-14        4.2e-17        6.9e-
13        4.2e-17        1.0e-12        2.7e-14        
sin(20x) + sin(x) + x    4.4e-16        8.9e-16        1.7e-12        2.7e-
15        2.4e-13        2.7e-15        3.1e-15        0.0            1.7e-
12        2.7e-15        2.4e-13        3.1e-15        
x³ - 2x² +               0.0            9.0e-17        1.9e-14        3.1e-
16        3.0e-13        3.5e-18        0.0            0.0            1.9e-
14        3.1e-16        3.0e-13        0.0            
x·sin(1/x) - 0.          8.7e-18        8.7e-18        3.6e-13        1.6e-
16        5.3e-13        8.7e-18        2.9e-16        6.4e-17        3.6e-
13        1.6e-16        5.3e-13        2.9e-16        
===========================================================================
=====
```





## Algorithm Rankings

Finally, let's rank the algorithms by overall performance. Each of the three terms is
scaled to lie in ``[0, 1]`` before weighting, so the stated weights are the actual
weights:

  - **success**: the fraction of the test functions whose solve returned without throwing;
  - **speed**: per function, the time of the fastest successful method divided by this
    method's time (1 for the fastest method, 0 for a failure), averaged over functions;
  - **accuracy**: per function, ``\log_{10}(\text{error}) / \log_{10}(\epsilon)`` clamped
    to ``[0, 1]``, i.e. how many of the roughly 16 decimal orders of magnitude between 1
    and machine precision the residual has dropped (1 at machine precision or an exact
    zero, 0 for an error of 1 or more, and for a failure), averaged over functions.

```julia
accuracy_digits(err) = isfinite(err) ?
                       clamp(log10(max(err, eps())) / log10(eps()), 0.0, 1.0) : 0.0

function rank_algorithms(all_results)
    println("\n" * "="^78)
    println("ALGORITHM RANKINGS")
    println("="^78)

    alg_names = unique([r.name for func_results in all_results
                        for r in func_results.results])
    nfuncs = length(all_results)
    scores = Dict(alg => Dict(:success => 0.0, :speed => 0.0, :accuracy => 0.0)
    for alg in alg_names)

    for func_result in all_results
        successful = filter(r -> r.success, func_result.results)
        isempty(successful) && continue
        t_best = minimum(r.time for r in successful)
        for r in successful
            scores[r.name][:success] += 1 / nfuncs
            scores[r.name][:speed] += (t_best / r.time) / nfuncs
            scores[r.name][:accuracy] += accuracy_digits(r.error) / nfuncs
        end
    end

    algorithm_rankings = [(name = alg, success = s[:success], speed = s[:speed],
                              accuracy = s[:accuracy],
                              combined = 0.4 * s[:success] + 0.3 * s[:speed] +
                                         0.3 * s[:accuracy])
                          for (alg, s) in scores]
    sort!(algorithm_rankings, by = x -> x.combined, rev = true)

    println("Rank | Algorithm          | Success | Speed | Accuracy | Combined")
    println("-"^78)
    for (i, alg) in enumerate(algorithm_rankings)
        @printf "%-4d | %-18s | %6.1f%% | %5.3f | %8.3f | %8.3f\n" i alg.name[1:min(18, length(alg.name))] (alg.success*100) alg.speed alg.accuracy alg.combined
    end

    println("="^78)
    println("Combined = 0.4 × success + 0.3 × speed + 0.3 × accuracy (each term in [0, 1])")
    return algorithm_rankings
end

algorithm_rankings = rank_algorithms(all_results)
nothing
```

```
===========================================================================
===
ALGORITHM RANKINGS
===========================================================================
===
Rank | Algorithm          | Success | Speed | Accuracy | Combined
---------------------------------------------------------------------------
---
1    | ModAB (BNS)        |  100.0% | 0.980 |    0.993 |    0.992
2    | Ridder (BNS)       |  100.0% | 0.732 |    0.964 |    0.909
3    | Ridders (SNS)      |  100.0% | 0.727 |    0.964 |    0.907
4    | ITP (BNS)          |  100.0% | 0.677 |    0.985 |    0.899
5    | Brent (SNS)        |  100.0% | 0.687 |    0.961 |    0.894
6    | Brent (BNS)        |  100.0% | 0.669 |    0.961 |    0.889
7    | Bisection (SNS)    |  100.0% | 0.762 |    0.807 |    0.871
8    | Bisection (BNS)    |  100.0% | 0.743 |    0.807 |    0.865
9    | Roots.jl           |  100.0% | 0.270 |    0.990 |    0.778
10   | Alefeld (BNS)      |  100.0% | 0.238 |    0.979 |    0.765
11   | Falsi (BNS)        |  100.0% | 0.158 |    0.797 |    0.687
12   | Falsi (SNS)        |  100.0% | 0.158 |    0.797 |    0.686
===========================================================================
===
Combined = 0.4 × success + 0.3 × speed + 0.3 × accuracy (each term in [0, 1
])
```





## Conclusion

This extended benchmark suite measures the performance and accuracy of interval rootfinding algorithms on eight challenging test functions:

 1. a **Wilkinson-like polynomial** with several roots in the bracket,
 2. `sin(x) - 0.5x`, a **trigonometric function** with several roots,
 3. `exp(x) - 1 - x - x²/2`, an **exponential function** that is very flat near zero,
 4. `1/(x-0.5) - 2`, a **rational function** with a pole just outside the bracket,
 5. `log(x) - x + 2`, a **logarithmic function**,
 6. `sin(20x) + sin(x) + x`, a **highly oscillatory function**,
 7. `x³ - 2x² + x`, a **polynomial with a flat region** around its double root at `x = 1`,
 8. `x·sin(1/x) - 0.1`, which **oscillates increasingly fast** toward the left end of the bracket.

The benchmark compares algorithms from both `BracketingNonlinearSolve.jl` and `SimpleNonlinearSolve.jl`, providing insights into:

  - **Robustness**: Which algorithms handle challenging functions
  - **Speed**: Computational efficiency across different problem types
  - **Accuracy**: Precision of the found roots
  - **Reliability**: Success rates across diverse test cases

The verdict for this run, computed from the results above (absolute timings and the middle
of the ranking depend on the machine, because speed carries a 30% weight):

```julia
failures = [(r.name, f.func_name) for f in all_results for r in f.results if !r.success]
if isempty(failures)
    println("All methods returned without throwing on all eight cases. ",
        "See the accuracy table for residuals.")
else
    for (alg, func) in failures
        println("$alg threw on $func")
    end
end
ranked = [r.name for r in algorithm_rankings]
println("Top three: ", join(ranked[1:3], ", "))
println("Bottom three: ", join(ranked[(end - 2):end], ", "))
```

```
All methods returned without throwing on all eight cases. See the accuracy 
table for residuals.
Top three: ModAB (BNS), Ridder (BNS), Ridders (SNS)
Bottom three: Alefeld (BNS), Falsi (BNS), Falsi (SNS)
```




## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/IntervalNonlinearProblem","suite.jmd")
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
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/IntervalNonlinearProblem/Project.toml`
  [6e4b80f9] BenchmarkTools v1.8.0
⌃ [70df07ce] BracketingNonlinearSolve v1.12.8
  [f2b01f46] Roots v3.0.15
⌃ [31c91b34] SciMLBenchmarks v0.2.1
  [727e6d20] SimpleNonlinearSolve v2.14.6
  [10745b16] Statistics v1.11.5
  [de0858da] Printf v1.11.0
  [9a3f8284] Random v1.11.0
Info Packages marked with ⌃ have new versions available and may be upgradable.
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/IntervalNonlinearProblem/Manifest.toml`
  [47edcb42] ADTypes v1.24.0
  [7d9f7c33] Accessors v0.1.46
⌃ [79e6a3ab] Adapt v4.8.0
⌃ [4fba245c] ArrayInterface v7.30.2
  [6e4b80f9] BenchmarkTools v1.8.0
⌃ [70df07ce] BracketingNonlinearSolve v1.12.8
  [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
  [34da2185] Compat v4.18.1
  [a33af91c] CompositionsBase v0.1.2
  [2569d6c7] ConcreteStructs v0.2.8
  [187b0558] ConstructionBase v1.6.1
  [a8cc5b0e] Crayons v4.2.0
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [163ba53b] DiffResults v1.1.0
  [b552c78f] DiffRules v1.18.0
  [a0c0ee7d] DifferentiationInterface v0.7.22
⌅ [ffbed154] DocStringExtensions v0.9.5
  [4e289a0a] EnumX v1.0.7
  [f151be2c] EnzymeCore v0.8.28
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [9aa1b823] FastClosures v0.3.2
  [64ca27bc] FindFirstFunctions v3.4.1
  [6a86dc24] FiniteDiff v2.33.0
  [f6369f11] ForwardDiff v1.5.0
  [069b7b12] FunctionWrappers v1.1.3
  [77dc65aa] FunctionWrappersWrappers v1.13.0
  [46192b85] GPUArraysCore v0.2.2
⌅ [eafb193a] Highlights v0.5.3
  [842dd82b] InlineStrings v2.0.1
  [3587e190] InverseFunctions v0.1.18
  [41ab1584] InvertedIndices v1.3.1
  [92d709cd] IrrationalConstants v0.2.7
  [82899510] IteratorInterfaceExtensions v1.0.0
  [692b3bcd] JLLWrappers v1.8.0
⌅ [682c06a0] JSON v0.21.4
  [b964fa9f] LaTeXStrings v1.4.1
  [21706172] LazyJLLWrappers v1.2.7
  [87fe0de2] LineSearch v0.1.20
  [2ab3a3ac] LogExpFunctions v1.0.6
⌃ [e6f89c97] LoggingExtras v1.2.0
⌃ [1914dd2f] MacroTools v0.5.16
  [bb5d69b7] MaybeInplace v0.1.8
  [e1d29d7a] Missings v1.2.1
  [ffc61752] Mustache v1.1.0
  [77ba4419] NaNMath v1.1.5
⌃ [be0214bd] NonlinearSolveBase v2.55.1
  [bac558e1] OrderedCollections v2.0.3
⌅ [69de0a69] Parsers v2.8.11
  [2dfb63ee] PooledArrays v1.4.3
  [d236fae5] PreallocationTools v1.7.1
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
⌃ [a3311ec8] ReactantCore v0.1.27
  [3cdcf5f2] RecipesBase v1.4.0
  [731186ca] RecursiveArrayTools v4.5.6
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
  [9fe22ead] RespecializeParams v1.3.0
  [f2b01f46] Roots v3.0.15
  [7e49a35a] RuntimeGeneratedFunctions v0.5.27
  [0bca4576] SciMLBase v3.58.0
⌃ [31c91b34] SciMLBenchmarks v0.2.1
  [19f34311] SciMLJacobianOperators v0.1.20
  [a6db7da4] SciMLLogging v2.1.0
  [c0aeaf25] SciMLOperators v1.30.4
  [431bcebd] SciMLPublic v1.3.0
  [53ae85a6] SciMLStructures v1.10.6
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [727e6d20] SimpleNonlinearSolve v2.14.6
  [a2af1166] SortingAlgorithms v1.2.3
  [276daf66] SpecialFunctions v2.9.2
  [1e83bf80] StaticArraysCore v1.4.5
  [10745b16] Statistics v1.11.5
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
  [2efcf032] SymbolicIndexingInterface v0.3.56
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [a759f4b9] TimerOutputs v1.2.3
  [44d3d7a6] Weave v0.10.12
  [ddb6d928] YAML v0.4.18
  [94ce4f54] Libiconv_jll v1.18.1
  [efe28fd5] OpenSpecFun_jll v0.5.6+0
  [0dad84c5] ArgTools v1.1.2
  [56f22d72] Artifacts v1.11.0
  [2a0f44e3] Base64 v1.11.0
  [ade2ca70] Dates v1.11.0
  [8ba89e20] Distributed v1.11.0
  [f43a241f] Downloads v1.7.0
  [7b1f6079] FileWatching v1.11.0
  [9fa8497b] Future v1.11.0
  [b77e0a4c] InteractiveUtils v1.11.0
  [ac6e5ff7] JuliaSyntaxHighlighting v1.12.0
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
  [6462fe0b] Sockets v1.11.0
  [f489334b] StyledStrings v1.11.0
  [fa267f1f] TOML v1.0.3
  [a4e569a6] Tar v1.10.0
  [cf7118a7] UUIDs v1.11.0
  [4ec0a83e] Unicode v1.11.0
  [e66e0078] CompilerSupportLibraries_jll v1.3.1+2
  [deac9b47] LibCURL_jll v8.15.0+0
  [e37daf67] LibGit2_jll v1.9.0+0
  [29816b5a] LibSSH2_jll v1.11.3+1
  [14a3606d] MozillaCACerts_jll v2025.11.4
  [4536629a] OpenBLAS_jll v0.3.29+0
  [05823500] OpenLibm_jll v0.8.7+0
  [458c3c95] OpenSSL_jll v3.5.6+0
  [83775a58] Zlib_jll v1.3.1+2
  [8e850b90] libblastrampoline_jll v5.15.0+0
  [8e850ede] nghttp2_jll v1.64.0+1
  [3f19e933] p7zip_jll v17.7.0+0
Info Packages marked with ⌃ and ⌅ have new versions available. Those with ⌃ may be upgradable, but those with ⌅ are restricted by compatibility constraints from upgrading. To see why use `status --outdated -m`
```

