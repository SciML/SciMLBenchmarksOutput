---
author: "Gen Kuroki (黒木玄), Chris Rackauckas"
title: "Single Pendulum Comparison"
---


# Solving single pendulums by DifferentialEquations.jl

In this notebook, we shall solve the single pendulum equation:

```math
\ddot q = -\sin q,
```
where $q$ means the angle.

Hamiltonian:

```math
H(q,p) = \frac{1}{2}p^2 - \cos q + 1.
```
Canonical equation:

```math
\dot q = p, \quad \dot p = - \sin q.
```
Initial condition:

```math
q(0) = 0, \quad p(0) = 2k.
```
Exact solution:

```math
q(t) = 2\arcsin(k\,\mathrm{sn}(t,k)).
```
Maximum of $q(t)$:

```math
\sin(q_{\max}/2) = k, \quad q_{\max} = \max\{q(t)\}.
```
Define $y(t)$ by

```math
y(t) = \sin(q(t)/2) = k\,\mathrm{sn}(t,k), \quad y_{\max} = k.
```

For each run, the "Energy" panel reports the standard deviation of $H$ along the trajectory,
and the "Comparison" panel overlays the numerical $y(t)$ on the exact $k\,\mathrm{sn}(t - t_0, k)$,
where $t_0$ is the start of the integration, and reports the maximum absolute difference.
```julia
# Single pendulums shall be solved numerically.
#
using OrdinaryDiffEq, Elliptic, Printf, DiffEqPhysics, Statistics
using OrdinaryDiffEqSymplecticRK

# `HamiltonianProblem(H, p0, q0, tspan)` stores the state as `ArrayPartition(p, q)`:
# the first half of `u` is the momentum and the second half is the position.
sol2p(sol) = [sol.u[i][j] for i in 1:length(sol.u), j in 1:(length(sol.u[1]) ÷ 2)]
function sol2q(sol)
    [sol.u[i][j] for i in 1:length(sol.u), j in (length(sol.u[1]) ÷ 2 + 1):length(sol.u[1])]
end
sol2tqp(sol) = (sol.t, sol2q(sol), sol2p(sol))

# The exact solutions of single pendulums can be expressed by the Jacobian elliptic functions.
#
sn(u, k) = Jacobi.sn(u, k^2) # the Jacobian sn function

# Use Plot.
#
using Plots

# Define the color list
colorlist = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"
]
cc(k) = colorlist[mod1(k, length(colorlist))]

# Function to plot the solution of a Hamiltonian problem
function plotsol(sol::ODESolution)
    local t, q, p
    t, q, p = sol2tqp(sol)
    local d = size(q)[2]
    p1 = plot(title = "Solution", xlabel = "t", grid = :on)
    for j in 1:d
        j_str = d > 1 ? "[$j]" : ""
        plot!(p1, t, q[:, j], color = cc(2j-1), label = "q$(j_str)", linewidth = 1)
        plot!(p1, t, p[:, j], color = cc(2j), label = "p$(j_str)",
            linewidth = 1, linestyle = :dash)
    end
    return p1
end

# Function to plot the solution on the 2D phase space
function plotsol2(sol::ODESolution)
    local t, q, p
    t, q, p = sol2tqp(sol)
    local d = size(q)[2]
    p2 = plot(title = "Phase Space", xlabel = "q", ylabel = "p", grid = :on)
    for j in 1:d
        j_str = d > 1 ? "[$j]" : ""
        plot!(p2, q[:, j], p[:, j], color = cc(j),
            label = "(q$(j_str), p$(j_str))", linewidth = 1)
    end
    return p2
end

# Function to plot the energy of a Hamiltonian problem
function plotenergy(H, sol::ODESolution)
    local t, q, p
    t, q, p = sol2tqp(sol)
    local energy = [H(p[i, :], q[i, :], nothing) for i in 1:size(q)[1]]
    p3 = plot(t, energy, label = "energy", color = "red", linewidth = 1,
        xlabel = "t", title = "Energy", grid = :on)
    stdenergy_str = @sprintf("%.3e", std(energy))
    title!("std(energy) = $stdenergy_str", fontsize = 10)
    return p3
end

# Function to compare the numerical and exact solutions of a single pendulum
function plotcomparison(k, sol::ODESolution)
    local t, q, p
    t, q, p = sol2tqp(sol)
    local y = sin.(q / 2)
    local y_exact = k * sn.(t .- t[1], k) # exact solution with q(t[1]) = 0, p(t[1]) = 2k

    p4 = plot(t, y, label = "numerical", linewidth = 1, grid = :on,
        xlabel = "t", ylabel = "y = sin(q(t)/2)", title = "Comparison")
    plot!(p4, t, y_exact, label = "exact", linewidth = 1, linestyle = :dash)
    error_str = @sprintf("%.3e", maximum(abs.(y - y_exact)))
    title!("max|y - y_exact| = $error_str", fontsize = 10)
    return p4
end

# Plot solution and energy
function plotsolenergy(H, integrator, Δt, sol::ODESolution)
    integrator_str = replace("$integrator", r"^[^.]*\." => "")

    p1 = plotsol(sol)
    p2 = plotsol2(sol)
    p3 = plotenergy(H, sol)

    suptitle = "===== $integrator_str, Δt = $Δt ====="
    plot(p1, p2, p3, layout = (3, 1), plot_title = suptitle, size = (900, 700))
end

# Solve a single pendulum
function singlependulum(k, integrator, Δt; t0 = 0.0, t1 = 100.0)
    H(p, q, params) = p[1]^2 / 2 - cos(q[1]) + 1
    q0 = [0.0]
    p0 = [2k]
    prob = HamiltonianProblem(H, p0, q0, (t0, t1))

    integrator_str = replace("$integrator", r"^[^.]*\." => "")
    @printf("%-25s", "$integrator_str:")
    sol = solve(prob, integrator, dt = Δt)
    @time sol = solve(prob, integrator, dt = Δt)

    sleep(0.1)

    t, q, p = sol2tqp(sol)
    energy = [H(p[i, :], q[i, :], nothing) for i in 1:length(t)]
    y_error = maximum(abs.(sin.(q[:, 1] / 2) .- k * sn.(t .- t[1], k)))
    @printf("%-25s std(energy) = %.3e, max|y - y_exact| = %.3e\n", "", std(energy), y_error)

    p1 = plotsol(sol)
    p2 = plotsol2(sol)
    p3 = plotenergy(H, sol)
    p4 = plotcomparison(k, sol)

    suptitle = "===== $integrator_str, Δt = $Δt ====="
    plot(p1, p2, p3, p4, layout = (2, 2), plot_title = suptitle, size = (900, 700))
end
```

```
singlependulum (generic function with 1 method)
```





## Tests

```julia
# Single pendulum
k = rand()
integrator = VelocityVerlet()
Δt = 0.1
singlependulum(k, integrator, Δt, t0 = -20.0, t1 = 20.0)
```

```
VelocityVerlet():          0.000178 seconds (7.69 k allocations: 260.648 Ki
B)
                          std(energy) = 9.077e-04, max|y - y_exact| = 1.687
e-02
```


![](figures/single_pendulums_2_1.png)

```julia
# Two single pendulums
H(p, q, param) = sum(p .^ 2 / 2 .- cos.(q) .+ 1)
q0 = pi * rand(2)
p0 = zeros(2)
t0, t1 = -20.0, 20.0
prob = HamiltonianProblem(H, p0, q0, (t0, t1))

integrator = McAte4()
Δt = 0.1
sol = solve(prob, integrator, dt = Δt)
@time sol = solve(prob, integrator, dt = Δt)

sleep(0.1)
plotsolenergy(H, integrator, Δt, sol)
```

```
0.000924 seconds (45.31 k allocations: 1.929 MiB)
```


![](figures/single_pendulums_3_1.png)



## Comparison of symplectic integrators

```julia
SymplecticIntegrators = [
    SymplecticEuler(),
    VelocityVerlet(),
    VerletLeapfrog(),
    PseudoVerletLeapfrog(),
    McAte2(),
    Ruth3(),
    McAte3(),
    CandyRoz4(),
    McAte4(),
    CalvoSanz4(),
    McAte42(),
    McAte5(),
    Yoshida6(),
    KahanLi6(),
    McAte8(),
    KahanLi8(),
    SofSpa10()
]

k = 0.999
Δt = 0.1
for integrator in SymplecticIntegrators
    display(singlependulum(k, integrator, Δt))
end
```

```
SymplecticEuler():         0.000612 seconds (24.09 k allocations: 785.773 K
iB)
                          std(energy) = 3.181e-02, max|y - y_exact| = 1.999
e+00
VelocityVerlet():          0.000292 seconds (19.09 k allocations: 645.023 K
iB)
                          std(energy) = 8.649e-04, max|y - y_exact| = 1.999
e+00
VerletLeapfrog():          0.000449 seconds (14.09 k allocations: 441.898 K
iB)
                          std(energy) = 8.649e-04, max|y - y_exact| = 1.999
e+00
PseudoVerletLeapfrog():    0.000881 seconds (34.09 k allocations: 1.042 MiB
)
                          std(energy) = 5.602e-04, max|y - y_exact| = 1.911
e+00
McAte2():                  0.001043 seconds (39.09 k allocations: 1.179 MiB
)
                          std(energy) = 1.144e-04, max|y - y_exact| = 1.059
e+00
Ruth3():                   0.001457 seconds (49.09 k allocations: 1.454 MiB
)
                          std(energy) = 1.219e-05, max|y - y_exact| = 1.233
e-03
McAte3():                  0.001353 seconds (49.09 k allocations: 1.454 MiB
)
                          std(energy) = 1.328e-05, max|y - y_exact| = 3.788
e-04
CandyRoz4():               0.001698 seconds (59.09 k allocations: 1.729 MiB
)
                          std(energy) = 3.914e-06, max|y - y_exact| = 3.575
e-02
McAte4():                  0.001739 seconds (59.09 k allocations: 1.729 MiB
)
                          std(energy) = 3.046e-06, max|y - y_exact| = 6.558
e-04
CalvoSanz4():              0.002010 seconds (64.09 k allocations: 1.866 MiB
)
                          std(energy) = 2.069e-06, max|y - y_exact| = 3.761
e-04
McAte42():                 0.002058 seconds (69.09 k allocations: 2.003 MiB
)
                          std(energy) = 6.314e-03, max|y - y_exact| = 1.981
e+00
McAte5():                  0.002388 seconds (79.09 k allocations: 2.278 MiB
)
                          std(energy) = 2.105e-06, max|y - y_exact| = 2.277
e-04
Yoshida6():                0.003004 seconds (94.09 k allocations: 2.690 MiB
)
                          std(energy) = 1.836e-09, max|y - y_exact| = 1.746
e-05
KahanLi6():                0.003845 seconds (114.09 k allocations: 3.240 Mi
B)
                          std(energy) = 2.471e-10, max|y - y_exact| = 1.150
e-06
McAte8():                  0.005877 seconds (174.09 k allocations: 4.888 Mi
B)
                          std(energy) = 3.564e-13, max|y - y_exact| = 4.270
e-09
KahanLi8():                0.006868 seconds (194.09 k allocations: 5.437 Mi
B)
                          std(energy) = 7.959e-14, max|y - y_exact| = 1.082
e-09
SofSpa10():                0.012961 seconds (374.09 k allocations: 10.382 M
iB)
                          std(energy) = 5.586e-15, max|y - y_exact| = 1.631
e-11
```


![](figures/single_pendulums_4_1.png)
![](figures/single_pendulums_4_2.png)
![](figures/single_pendulums_4_3.png)
![](figures/single_pendulums_4_4.png)
![](figures/single_pendulums_4_5.png)
![](figures/single_pendulums_4_6.png)
![](figures/single_pendulums_4_7.png)
![](figures/single_pendulums_4_8.png)
![](figures/single_pendulums_4_9.png)
![](figures/single_pendulums_4_10.png)
![](figures/single_pendulums_4_11.png)
![](figures/single_pendulums_4_12.png)
![](figures/single_pendulums_4_13.png)
![](figures/single_pendulums_4_14.png)
![](figures/single_pendulums_4_15.png)
![](figures/single_pendulums_4_16.png)
![](figures/single_pendulums_4_17.png)

```julia
k = 0.999
Δt = 0.01
for integrator in SymplecticIntegrators[1:4]
    display(singlependulum(k, integrator, Δt))
end
```

```
SymplecticEuler():         0.005030 seconds (240.09 k allocations: 7.634 Mi
B)
                          std(energy) = 3.477e-03, max|y - y_exact| = 9.171
e-02
VelocityVerlet():          0.003160 seconds (190.09 k allocations: 6.260 Mi
B)
                          std(energy) = 9.419e-06, max|y - y_exact| = 9.171
e-02
VerletLeapfrog():          0.004805 seconds (140.09 k allocations: 4.277 Mi
B)
                          std(energy) = 9.419e-06, max|y - y_exact| = 9.171
e-02
PseudoVerletLeapfrog():    0.008715 seconds (340.09 k allocations: 10.380 M
iB)
                          std(energy) = 5.562e-06, max|y - y_exact| = 4.525
e-02
```


![](figures/single_pendulums_5_1.png)
![](figures/single_pendulums_5_2.png)
![](figures/single_pendulums_5_3.png)
![](figures/single_pendulums_5_4.png)

```julia
k = 0.999
Δt = 0.001
singlependulum(k, SymplecticEuler(), Δt)
```

```
SymplecticEuler():         0.067275 seconds (2.40 M allocations: 76.298 MiB
, 21.00% gc time)
                          std(energy) = 3.481e-04, max|y - y_exact| = 9.140
e-04
```


![](figures/single_pendulums_6_1.png)

```julia
k = 0.999
Δt = 0.0001
singlependulum(k, SymplecticEuler(), Δt)
```

```
SymplecticEuler():         1.019029 seconds (24.00 M allocations: 762.944 M
iB, 23.41% gc time)
                          std(energy) = 3.481e-05, max|y - y_exact| = 9.141
e-06
```


![](figures/single_pendulums_7_1.png)

```julia
# Observed convergence orders: halve Δt and compare the endpoint (p, q) of each
# run with the exact solution. This measures the order of each component
# separately, since the momentum and position need not converge at the same rate.
k = 0.999
Δts = (0.04, 0.02, 0.01, 0.005)
H_conv(p, q, params) = p[1]^2 / 2 - cos(q[1]) + 1
prob_conv = HamiltonianProblem(H_conv, [2k], [0.0], (0.0, 1.0))
for integrator in (SymplecticEuler(), VelocityVerlet(), McAte4(), McAte42())
    p_errs = Float64[]
    q_errs = Float64[]
    for Δt in Δts
        sol_conv = solve(prob_conv, integrator, dt = Δt)
        p_end, q_end = sol_conv.u[end]
        push!(p_errs, abs(p_end - 2k * Jacobi.cn(1.0, k^2)))
        push!(q_errs, abs(q_end - 2asin(k * sn(1.0, k))))
    end
    p_orders = log2.(p_errs[1:end-1] ./ p_errs[2:end])
    q_orders = log2.(q_errs[1:end-1] ./ q_errs[2:end])
    integrator_str = replace("$integrator", r"^[^.]*\." => "")
    @printf("%-16s observed orders:  p = %s   q = %s\n", integrator_str,
        join([@sprintf("%.2f", o) for o in p_orders], ", "),
        join([@sprintf("%.2f", o) for o in q_orders], ", "))
end
```

```
SymplecticEuler() observed orders:  p = 0.99, 1.00, 1.00   q = 2.00, 2.00, 
2.00
VelocityVerlet() observed orders:  p = 2.00, 2.00, 2.00   q = 2.00, 2.00, 2
.00
McAte4()         observed orders:  p = 3.00, 3.00, 3.00   q = 2.99, 2.99, 3
.00
McAte42()        observed orders:  p = 0.98, 0.99, 1.00   q = 2.01, 2.00, 2
.00
```





## Results

With $k = 0.999$ the pendulum starts close to the separatrix. The last run above measures
endpoint convergence orders directly: `SymplecticEuler` is first order in the momentum while
its position converges at second order, `VelocityVerlet` is second order in both components,
and `McAte4` shows about third order. `McAte42`, nominally fourth order, is first order in
the momentum and second order in the position — a known bug
([OrdinaryDiffEq.jl#85](https://github.com/SciML/OrdinaryDiffEq.jl/issues/85)).

Over $t \in [0, 100]$ with $\Delta t = 0.1$ the lowest-order methods (`SymplecticEuler`,
`VelocityVerlet`, `VerletLeapfrog`, `PseudoVerletLeapfrog`, `McAte2`) accumulate enough phase
error that the maximum difference to the exact $y(t)$ is of order 1, even though their energy
error stays bounded (standard deviation between about 1e-4 and 3e-2). The methods of nominal
order three to five (`Ruth3`, `McAte3`, `CandyRoz4`, `McAte4`, `CalvoSanz4`, `McAte5`) reach
phase errors between about 1e-4 and 4e-2, the sixth-order `Yoshida6` and `KahanLi6` reach
1e-5 to 1e-6, and the eighth- and tenth-order `McAte8`, `KahanLi8` and `SofSpa10` reach
1e-9 to 1e-11 with energy fluctuations near machine precision. `McAte42`'s first-order
momentum error puts it with the low-order methods here: its energy standard deviation of
about 6e-3 and phase error of order 1 match theirs. Because the comparison measures the
position-like observable $y = \sin(q/2)$, its errors follow the position component: with
$\Delta t = 0.01$ the low-order methods reach phase errors of about 5e-2 to 9e-2, and
`SymplecticEuler` reaches about 9e-4 at $\Delta t = 0.001$ and 9e-6 at $\Delta t = 0.0001$ —
the second-order scaling of its position error even though its momentum error is first order.


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/DynamicalODE","single_pendulums.jmd")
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
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/DynamicalODE/Project.toml`
⌃ [459566f4] DiffEqCallbacks v4.19.6
  [055956cb] DiffEqPhysics v3.22.0
  [b305315f] Elliptic v1.0.1
  [1dea7af3] OrdinaryDiffEq v7.8.1
⌃ [af6ede74] OrdinaryDiffEqRKN v2.3.0
⌃ [fa646aed] OrdinaryDiffEqSymplecticRK v2.3.0
  [9c7f1690] OrdinaryDiffEqTaylorSeries v2.4.0
  [65888b18] ParameterizedFunctions v5.27.2
⌃ [91a5bcdd] Plots v1.41.8
⌃ [31c91b34] SciMLBenchmarks v0.2.1
⌃ [90137ffa] StaticArrays v1.9.25
  [10745b16] Statistics v1.11.5
  [92b13dbe] TaylorIntegration v0.18.20
  [37e2e46d] LinearAlgebra v1.12.0
  [de0858da] Printf v1.11.0
Info Packages marked with ⌃ have new versions available and may be upgradable.
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/DynamicalODE/Manifest.toml`
⌃ [47edcb42] ADTypes v1.24.0
  [14f7f29c] AMD v0.5.4
  [6e696c72] AbstractPlutoDingetjes v1.4.1
  [1520ce14] AbstractTrees v0.4.5
  [7d9f7c33] Accessors v0.1.46
⌃ [79e6a3ab] Adapt v4.8.0
  [66dad0bd] AliasTables v1.1.3
  [ec485272] ArnoldiMethod v0.4.0
⌃ [4fba245c] ArrayInterface v7.30.2
⌃ [4c555306] ArrayLayouts v1.16.1
  [15f4f7f2] AutoHashEquals v2.3.0
⌃ [aae01518] BandedMatrices v1.14.0
  [e2ed5e7c] Bijections v0.2.2
  [b2a6c25c] BinaryHeaps v1.1.0
  [caf10ac8] BipartiteGraphs v0.1.15
  [8e7c35d0] BlockArrays v1.11.0
⌃ [70df07ce] BracketingNonlinearSolve v1.12.8
⌃ [082447d4] ChainRules v1.74.14
⌃ [d360d2e6] ChainRulesCore v1.26.8
  [1b2cc9da] CheckedSizeProduct v1.0.1
  [0b6fb165] ChunkCodecCore v1.0.2
  [4c0bbee4] ChunkCodecLibZlib v1.1.0
  [55437552] ChunkCodecLibZstd v1.0.0
  [08986516] Collects v1.1.0
  [35d6a980] ColorSchemes v3.32.0
  [3da002f7] ColorTypes v0.12.5
  [c3611d14] ColorVectorSpace v0.11.3
  [5ae59095] Colors v0.13.4
⌅ [861a8166] Combinatorics v1.0.2
  [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
  [f70d9fcc] CommonWorldInvalidations v1.2.2
  [34da2185] Compat v4.18.1
  [b152e2b5] CompositeTypes v0.1.4
  [a33af91c] CompositionsBase v0.1.2
  [2569d6c7] ConcreteStructs v0.2.8
  [187b0558] ConstructionBase v1.6.1
  [d38c429a] Contour v0.6.3
  [a8cc5b0e] Crayons v4.2.0
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [8bb1440f] DelimitedFiles v1.9.1
⌃ [2b5f629d] DiffEqBase v7.21.6
⌃ [459566f4] DiffEqCallbacks v4.19.6
  [055956cb] DiffEqPhysics v3.22.0
  [163ba53b] DiffResults v1.1.0
⌃ [b552c78f] DiffRules v1.18.0
  [a0c0ee7d] DifferentiationInterface v0.7.22
⌅ [ffbed154] DocStringExtensions v0.9.5
  [5b8099bc] DomainSets v0.8.3
⌅ [7c1d4256] DynamicPolynomials v0.6.8
  [b305315f] Elliptic v1.0.1
  [4e289a0a] EnumX v1.0.7
⌃ [f151be2c] EnzymeCore v0.8.28
  [6912e4f1] Espresso v0.6.4
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [55351af7] ExproniconLite v0.10.16
  [c87230d0] FFMPEG v0.4.6
⌃ [7034ab61] FastBroadcast v1.5.1
  [9aa1b823] FastClosures v0.3.2
⌃ [a4df4552] FastPower v1.5.1
  [5789e2e9] FileIO v1.20.0
  [1a297f60] FillArrays v1.19.0
  [64ca27bc] FindFirstFunctions v3.4.1
  [6a86dc24] FiniteDiff v2.33.0
⌃ [53c48c17] FixedPointNumbers v0.8.6
  [3821ddf9] FixedSizeArrays v1.5.2
  [1fa38f19] Format v1.3.7
⌃ [f6369f11] ForwardDiff v1.5.0
  [a85aefff] FunctionMaps v0.1.2
  [069b7b12] FunctionWrappers v1.1.3
  [77dc65aa] FunctionWrappersWrappers v1.13.0
  [46192b85] GPUArraysCore v0.2.2
⌃ [28b8d3ca] GR v0.73.27
  [86223c79] Graphs v1.15.0
  [076d061b] HashArrayMappedTries v0.2.0
⌅ [eafb193a] Highlights v0.5.3
  [3263718b] ImplicitDiscreteSolve v2.3.0
  [d25df0c9] Inflate v0.1.5
  [842dd82b] InlineStrings v2.0.1
  [18e54dd8] IntegerMathUtils v0.1.4
  [8197267c] IntervalSets v0.7.15
  [3587e190] InverseFunctions v0.1.18
  [41ab1584] InvertedIndices v1.3.1
  [92d709cd] IrrationalConstants v0.2.7
  [82899510] IteratorInterfaceExtensions v1.0.0
  [033835bb] JLD2 v0.6.7
  [1019f520] JLFzf v0.1.11
  [692b3bcd] JLLWrappers v1.8.0
⌅ [682c06a0] JSON v0.21.4
  [ae98c720] Jieko v0.2.1
  [ccbc3e58] JumpProcesses v10.2.0
  [ba0b0d4f] Krylov v0.10.12
⌃ [2faa5264] LHLFactorization v2.2.2
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.12
  [21706172] LazyJLLWrappers v1.2.7
  [e21c612c] LightBoundsErrors v1.1.0
⌃ [87fe0de2] LineSearch v0.1.20
⌃ [7ed4a6bd] LinearSolve v5.18.3
  [2ab3a3ac] LogExpFunctions v1.0.6
⌃ [e6f89c97] LoggingExtras v1.2.0
⌃ [1914dd2f] MacroTools v0.5.16
  [bb5d69b7] MaybeInplace v0.1.8
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
⌃ [961ee093] ModelingToolkit v11.46.1
⌃ [7771a370] ModelingToolkitBase v1.81.0
⌃ [6bb917b9] ModelingToolkitTearing v1.20.9
  [2e0e35c7] Moshi v0.3.13
  [46d2c3a1] MuladdMacro v0.2.7
⌅ [102ac46a] MultivariatePolynomials v0.5.20
  [ffc61752] Mustache v1.1.0
  [d8a4904e] MutableArithmetics v1.9.5
  [77ba4419] NaNMath v1.1.5
  [8913a72c] NonlinearSolve v4.32.0
⌃ [be0214bd] NonlinearSolveBase v2.55.1
  [5959db7a] NonlinearSolveFirstOrder v2.10.0
⌃ [9a2c21bd] NonlinearSolveQuasiNewton v1.15.3
⌃ [26075421] NonlinearSolveSpectralMethods v1.8.3
  [6fe1bfb0] OffsetArrays v1.18.0
  [bac558e1] OrderedCollections v2.0.3
  [1dea7af3] OrdinaryDiffEq v7.8.1
⌃ [6ad6398a] OrdinaryDiffEqBDF v2.4.14
⌃ [bbf590c4] OrdinaryDiffEqCore v4.19.1
⌃ [50262376] OrdinaryDiffEqDefault v2.6.2
⌃ [4302a76b] OrdinaryDiffEqDifferentiation v3.12.5
⌃ [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.9.10
⌃ [af6ede74] OrdinaryDiffEqRKN v2.3.0
  [43230ef6] OrdinaryDiffEqRosenbrock v2.7.5
  [b4bd8bb3] OrdinaryDiffEqRosenbrockTableaus v2.4.2
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.9.8
⌃ [fa646aed] OrdinaryDiffEqSymplecticRK v2.3.0
  [9c7f1690] OrdinaryDiffEqTaylorSeries v2.4.0
⌃ [b1df2697] OrdinaryDiffEqTsit5 v2.1.5
  [79d7bb75] OrdinaryDiffEqVerner v2.4.2
  [65888b18] ParameterizedFunctions v5.27.2
  [d96e819e] Parameters v0.13.1
⌅ [69de0a69] Parsers v2.8.11
  [ccf2f8ad] PlotThemes v3.3.0
  [995b91a9] PlotUtils v1.5.1
⌃ [91a5bcdd] Plots v1.41.8
⌃ [e409e4f3] PoissonRandom v0.4.14
  [2dfb63ee] PooledArrays v1.4.3
  [d236fae5] PreallocationTools v1.7.1
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [27ebfcd6] Primes v0.5.7
  [43287f4e] PtrArrays v1.4.0
⌃ [0c0d3e7f] PureKLU v1.6.0
⌃ [a3311ec8] ReactantCore v0.1.27
  [988b38a3] ReadOnlyArrays v0.2.0
  [795d4caa] ReadOnlyDicts v1.0.1
  [c1ae055f] RealDot v0.1.0
  [3cdcf5f2] RecipesBase v1.4.0
  [01d81517] RecipesPipeline v0.6.12
⌃ [731186ca] RecursiveArrayTools v4.5.6
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
  [9fe22ead] RespecializeParams v1.3.0
  [7e49a35a] RuntimeGeneratedFunctions v0.5.27
  [9dfe8606] SCCNonlinearSolve v1.16.0
⌃ [0bca4576] SciMLBase v3.58.0
⌃ [31c91b34] SciMLBenchmarks v0.2.1
  [19f34311] SciMLJacobianOperators v0.1.20
  [a6db7da4] SciMLLogging v2.1.0
⌃ [c0aeaf25] SciMLOperators v1.30.4
  [431bcebd] SciMLPublic v1.3.0
  [53ae85a6] SciMLStructures v1.10.6
  [7e506255] ScopedValues v1.6.2
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [992d4aef] Showoff v1.1.1
  [727e6d20] SimpleNonlinearSolve v2.14.6
  [699a6c99] SimpleTraits v0.9.6
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
⌃ [a57abbd0] SparseColumnPivotedQR v2.1.8
  [dc90abb0] SparseInverseSubset v0.1.3
⌃ [0a514795] SparseMatrixColorings v0.4.29
  [276daf66] SpecialFunctions v2.9.2
⌅ [0c0c59c1] StarAlgebras v0.3.1
  [64909d44] StateSelection v1.11.1
⌃ [90137ffa] StaticArrays v1.9.25
  [1e83bf80] StaticArraysCore v1.4.5
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
  [2913bbd2] StatsBase v0.34.14
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
⌃ [09ab397b] StructArrays v0.7.4
  [2efcf032] SymbolicIndexingInterface v0.3.56
⌃ [19f23fe9] SymbolicLimits v1.2.2
  [d1185830] SymbolicUtils v4.56.4
⌃ [0c5d862f] Symbolics v7.49.0
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [b36ab563] TaylorDiff v0.3.6
  [92b13dbe] TaylorIntegration v0.18.20
  [6aa5eb33] TaylorSeries v0.23.5
  [62fd8b95] TensorCore v0.1.1
  [8ea1fca8] TermInterface v2.0.1
  [a759f4b9] TimerOutputs v1.2.3
  [781d530d] TruncatedStacktraces v1.4.0
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
  [41fe7b60] Unzip v0.2.0
  [d30d5f5c] WeakCacheSets v0.1.0
  [44d3d7a6] Weave v0.10.12
  [ddb6d928] YAML v0.4.18
⌃ [6e34b625] Bzip2_jll v1.0.9+0
  [83423d85] Cairo_jll v1.18.8+1
  [ee1fde0b] Dbus_jll v1.16.2+0
  [2702e6a9] EpollShim_jll v0.0.20230411+1
⌃ [2e619515] Expat_jll v2.10.0+0
⌃ [b22a6f82] FFMPEG_jll v9.0.2+0
  [a3f928ae] Fontconfig_jll v2.18.4+0
  [d7e528f0] FreeType2_jll v2.15.0+0
  [559328eb] FriBidi_jll v1.0.19+0
  [0656b61e] GLFW_jll v3.5.1+0
⌅ [d2c73de3] GR_jll v0.73.27+0
⌅ [b0724c58] GettextRuntime_jll v0.22.4+0
⌅ [61579ee1] Ghostscript_jll v9.55.1+0
⌃ [7746bdde] Glib_jll v2.90.1+0
  [3b182d85] Graphite2_jll v1.3.16+0
⌃ [2e76f6c2] HarfBuzz_jll v100.15001.0+0
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
  [aacddb02] JpegTurbo_jll v3.2.1+0
⌃ [c1c5ebd0] LAME_jll v3.100.3+0
⌃ [88015f11] LERC_jll v4.3.0+0
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
⌅ [e9f186c6] Libffi_jll v3.4.7+0
  [7e76a0d4] Libglvnd_jll v1.7.1+1
  [94ce4f54] Libiconv_jll v1.18.1
  [4b2f31a3] Libmount_jll v2.42.4+0
  [89763e89] Libtiff_jll v4.7.3+0
  [38a345b3] Libuuid_jll v2.42.4+0
  [856f044c] MKL_jll v2025.2.0+0
  [e7412a2a] Ogg_jll v1.3.6+0
  [efe28fd5] OpenSpecFun_jll v0.5.6+0
  [91d4177d] Opus_jll v1.6.1+0
⌃ [36c8627f] Pango_jll v1.58.2+0
  [30392449] Pixman_jll v0.46.4+0
  [c0090381] Qt6Base_jll v6.10.2+2
  [629bc702] Qt6Declarative_jll v6.10.2+2
  [ce943373] Qt6ShaderTools_jll v6.10.2+1
  [6de9746b] Qt6Svg_jll v6.10.2+0
  [e99dba38] Qt6Wayland_jll v6.10.2+1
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
  [a65dc6b1] Xorg_libpciaccess_jll v0.19.0+0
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
  [a4ae2306] libaom_jll v3.15.3+0
  [0ac62f75] libass_jll v0.17.5+0
  [1183f4f0] libdecor_jll v0.2.2+0
  [8e53e030] libdrm_jll v2.4.134+0
  [2db6ffa8] libevdev_jll v1.13.4+0
⌅ [f638f0a6] libfdk_aac_jll v2.0.4+0
⌃ [36db933b] libinput_jll v1.28.1+0
  [b53b4c65] libpng_jll v1.6.59+1
  [9a156e7d] libva_jll v2.24.1+0
  [f27f6e37] libvorbis_jll v1.3.8+0
  [009596ad] mtdev_jll v1.1.7+0
  [1317d2d5] oneTBB_jll v2023.1.0+0
⌅ [1270edf5] x264_jll v10164.0.1+0
⌅ [dfaa095f] x265_jll v4.1.0+0
  [d8fb68d0] xkbcommon_jll v1.13.0+0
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
  [3fa0cd96] REPL v1.11.0
  [9a3f8284] Random v1.11.0
  [ea8e919c] SHA v0.7.0
  [9e88b42a] Serialization v1.11.0
  [6462fe0b] Sockets v1.11.0
  [2f01184e] SparseArrays v1.12.0
  [f489334b] StyledStrings v1.11.0
  [4607b0f0] SuiteSparse
  [fa267f1f] TOML v1.0.3
  [a4e569a6] Tar v1.10.0
  [8dfed614] Test v1.11.0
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
  [efcefdf7] PCRE2_jll v10.44.0+1
  [bea87d4a] SuiteSparse_jll v7.8.3+2
  [83775a58] Zlib_jll v1.3.1+2
  [8e850b90] libblastrampoline_jll v5.15.0+0
  [8e850ede] nghttp2_jll v1.64.0+1
  [3f19e933] p7zip_jll v17.7.0+0
Info Packages marked with ⌃ and ⌅ have new versions available. Those with ⌃ may be upgradable, but those with ⌅ are restricted by compatibility constraints from upgrading. To see why use `status --outdated -m`
```

