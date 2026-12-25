---
author: "Harsh Singh"
title: "RODE Solvers on Biological Models"
---


Chapter 15 of Han and Kloeden, *Random Ordinary Differential Equations and Their Numerical
Solution* ([Springer 2017](https://doi.org/10.1007/978-981-10-6265-0)), tests RODE schemes on
four models from the life sciences. This page solves three of them with three RODE solvers of
StochasticDiffEq.jl, `RandomEM`, `RandomHeun` and `RandomTaylor15`, and for contrast with the
classical `Euler`, `Tsit5` and `Vern9` on the same paths. The fourth model, the sea shell
pattern model of Section 15.4, is a system of partial differential equations and is omitted.

The noise is of a different kind in each model: an Ornstein-Uhlenbeck process inside a cosine,
two compound Poisson processes added to the activation terms, and a Wiener process inside a
bounded rational function. For each model the page measures the strong convergence of every
solver, and at the end the error against time for one path.

```julia
using StochasticDiffEqRODE, DiffEqNoiseProcess, OrdinaryDiffEqLowOrderRK, OrdinaryDiffEqTsit5,
      OrdinaryDiffEqVerner, BenchmarkTools, Plots, Random, Statistics, Printf
gr()

const SEED = 20261004
const FINE = 2^17
const NSAVE = 2^14
const STEPS = [32, 64, 128, 256, 512, 1024, 2048]
const WP_STEPS = [64, 256, 1024, 4096, 16384]
const PATHS = 256
```

```
256
```





## Noise paths and reference solution

Each noise path is generated once on a grid of $2^{17}$ cells from the exact transition of its
process, so the stored values are samples of the process itself: Gaussian increments for the
Wiener process, the Gaussian transition of the Ornstein-Uhlenbeck process with the variance
derived in Section 14.3 of the book, and exponential waiting times with uniform jump sizes for
the compound Poisson process of Section 14.5.

Every solver sees a stored path as the piecewise linear function through its points. The RODE
solvers read it from a `NoiseGrid`, which interpolates linearly, and the ODE solvers call the
interpolant `make_W` from their right-hand side. A jump of a compound Poisson process therefore
appears as a ramp one cell wide.

```julia
function ou_path(rng, tend; th1 = 0.0, th2 = 4.0, th3 = 0.1)
    decay = exp(-th2 * tend / FINE); sd = th3 * sqrt((1 - decay^2) / (2 * th2))
    Y = zeros(FINE + 1); Y[1] = th1 / th2 + th3 / sqrt(2 * th2) * randn(rng)
    for k in 1:FINE
        Y[k + 1] = th1 / th2 + decay * (Y[k] - th1 / th2) + sd * randn(rng)
    end
    return Y
end

function wiener_path(rng, tend)
    W = zeros(FINE + 1)
    W[2:end] .= cumsum(sqrt(tend / FINE) .* randn(rng, FINE))
    return W
end

function poisson_path(rng, tend; rate = 5.0, jump = 0.5)
    P = zeros(FINE + 1); t = randexp(rng) / rate
    while t < tend
        P[(ceil(Int, t * FINE / tend) + 1):end] .+= jump * rand(rng)
        t += randexp(rng) / rate
    end
    return P
end
poisson_pair(rng, tend) = collect.(zip(poisson_path(rng, tend), poisson_path(rng, tend)))

lerp(a::Number, b::Number, theta) = (1 - theta) * a + theta * b
lerp(a, b, theta) = (lerp(a[1], b[1], theta), lerp(a[2], b[2], theta))

function make_W(path, tend)
    return function (t)
        s = t * FINE / tend
        i = clamp(floor(Int, s), 0, FINE - 1)
        return lerp(path[i + 1], path[i + 2], s - i)
    end
end
```

```
make_W (generic function with 1 method)
```





The numerical reference is the classical fourth order
Runge-Kutta method with one step per grid cell. The path is linear inside a cell, so the noise
at the midpoint of the cell is the average of its two end values. To check the reference it is
computed a second time with two steps per cell on the same path. The largest difference between
the two is printed with every study below, and an error is reported only if it is more than 20
times that difference.

The reference is kept at $2^{14} + 1$ equally spaced times, which include the step times of
every solve below. The error of a solve is the largest absolute difference to the reference
over the saved steps and the components of the state. The strong error is the root mean square
of that over 256 independent paths.

```julia
function reference(m, path, sub = 1)
    n = FINE * sub; h = m.tend / n; every = n ÷ NSAVE
    u = copy(m.u0); k1, k2, k3, k4, tmp = ntuple(_ -> similar(u), 5)
    out = [copy(u)]
    for j in 1:n
        c = (j - 1) ÷ sub; s = (j - 1) % sub
        wa = lerp(path[c + 1], path[c + 2], s / sub)
        wb = lerp(path[c + 1], path[c + 2], (s + 1) / sub); wm = lerp(wa, wb, 0.5)
        t = (j - 1) * h
        m.f!(k1, u, m.p, t, wa)
        @. tmp = u + h / 2 * k1
        m.f!(k2, tmp, m.p, t + h / 2, wm)
        @. tmp = u + h / 2 * k2
        m.f!(k3, tmp, m.p, t + h / 2, wm)
        @. tmp = u + h * k3
        m.f!(k4, tmp, m.p, t + h, wb)
        @. u += h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        j % every == 0 && push!(out, copy(u))
    end
    return out
end

gap(a, b) = maximum(i -> maximum(abs, a[i] .- b[i]), eachindex(a, b))

function fitted_slope(ns, errs)
    x = log2.(1 ./ ns); y = log2.(errs); n = length(x)
    return (n * sum(x .* y) - sum(x) * sum(y)) / (n * sum(x .^ 2) - sum(x)^2)
end

model(name, f!, p, u0, tend, noise, taylor) = (; name, f!, p, u0, tend, noise, taylor,
    grid = collect(range(0.0, tend; length = FINE + 1)))

const ODE_ALGS = ["Euler" => Euler(), "Tsit5" => Tsit5(), "Vern9" => Vern9()]
rode_algs(m) = vcat(["RandomEM" => RandomEM(), "RandomHeun" => RandomHeun()],
    m.taylor ? ["RandomTaylor15" => RandomTaylor15()] : [])
method_names(m) = vcat(first.(rode_algs(m)), first.(ODE_ALGS))

function setups(m, path)
    rode = RODEProblem{true}(m.f!, copy(m.u0), (0.0, m.tend), m.p,
        noise = NoiseGrid(m.grid, path))
    Wf = make_W(path, m.tend)
    ode = ODEProblem{true}((du, u, p, t) -> m.f!(du, u, p, t, Wf(t)), copy(m.u0),
        (0.0, m.tend), m.p)
    return vcat([name => (rode, alg) for (name, alg) in rode_algs(m)],
        [name => (ode, alg) for (name, alg) in ODE_ALGS])
end

run_fixed(prob, alg, dt) = solve(prob, alg, dt = dt, adaptive = false, save_everystep = true).u

function strong_study(m)
    rng = MersenneTwister(SEED)
    E = Dict(name => zeros(PATHS, length(STEPS)) for name in method_names(m))
    changes = zeros(PATHS); lo = Inf; hi = -Inf
    for i in 1:PATHS
        path = m.noise(rng, m.tend)
        lo, hi = min(lo, minimum(minimum, path)), max(hi, maximum(maximum, path))
        ref = reference(m, path)
        changes[i] = gap(ref, reference(m, path, 2))
        for (name, (prob, alg)) in setups(m, path), (j, n) in enumerate(STEPS)
            E[name][i, j] = gap(run_fixed(prob, alg, m.tend / n), ref[1:(NSAVE ÷ n):end])
        end
    end
    change = maximum(changes); limit = 20 * change
    errs = Dict(name => sqrt.(vec(mean(E[name] .^ 2, dims = 1))) for name in method_names(m))
    slopes = Dict(name => fitted_slope(STEPS[e .> limit], e[e .> limit])
    for (name, e) in errs)
    return (; errs, slopes, change, limit, lo, hi)
end

row(m, head, cells) = println(rpad(head, 7),
    join(rpad.(cells, max.(10, length.(method_names(m)) .+ 1))))
shown(e, limit) = e > limit ? @sprintf("%.3g", e) : "-"

function print_strong(m, res)
    names = method_names(m)
    @printf("%s: %d paths, T = %g, initial state %s\n", m.name, PATHS, m.tend,
        round.(m.u0, digits = 1))
    @printf("noise between %.3g and %.3g\n", res.lo, res.hi)
    @printf("two steps per cell change the reference by at most %.3g\n", res.change)
    @printf("errors below %.3g are not reported\n\n", res.limit)
    row(m, "n", names)
    for (j, n) in enumerate(STEPS)
        row(m, n, [shown(res.errs[name][j], res.limit) for name in names])
    end
    row(m, "slope", [@sprintf("%.2f", res.slopes[name]) for name in names])
end

function series!(plt, name, x, y)
    ode = name in first.(ODE_ALGS)
    return plot!(plt, x, y, label = name, linestyle = ode ? :dash : :solid,
        marker = ode ? :square : name == "RandomTaylor15" ? :diamond : :circle)
end

function convergence_plot(m, res)
    dts = m.tend ./ STEPS
    plt = plot(xscale = :log10, yscale = :log10, xlabel = "dt", ylabel = "strong error",
        title = m.name, legend = :outerright, size = (760, 420))
    for name in method_names(m)
        ok = res.errs[name] .> res.limit
        series!(plt, name, dts[ok], res.errs[name][ok])
    end
    plot!(plt, dts, dts .* (res.errs["RandomEM"][end] / dts[end]),
        linestyle = :dot, color = :black, label = "slope 1")
    if m.taylor
        ok = res.errs["RandomTaylor15"] .> res.limit; j = findlast(ok)
        plot!(plt, dts[ok], res.errs["RandomTaylor15"][j] .* (dts[ok] ./ dts[j]) .^ 1.5,
            linestyle = :dashdot, color = :black, label = "slope 1.5")
    end
    return plt
end
```

```
convergence_plot (generic function with 1 method)
```





## Population dynamics

Section 15.2 of the book randomises a logistic growth model by an Ornstein-Uhlenbeck process
$Y$ inside a cosine,

$$\frac{dX}{dt} = r X (k - X) \cos(Y_t), \qquad
dY_t = (\theta_1 - \theta_2 Y_t)\,dt + \theta_3\,dW_t,$$

with $X(0) = 0.5$, $r = 5$, $k = 3$, $\theta_1 = 0$, $\theta_2 = 4$ and $\theta_3 = 0.1$. Two
things are choices of this page: the end time $T = 1$, and the start of the noise, where $Y(0)$
is drawn from the stationary distribution of the process.

```julia
function population!(du, u, p, t, Y)
    du[1] = p.r * u[1] * (p.k - u[1]) * cos(Y)
    return nothing
end

population = model("Population dynamics", population!, (r = 5.0, k = 3.0), [0.5], 1.0,
    ou_path, true)
population_res = strong_study(population)
print_strong(population, population_res)
```

```
Population dynamics: 256 paths, T = 1, initial state [0.5]
noise between -0.138 and 0.132
two steps per cell change the reference by at most 6.75e-14
errors below 1.35e-12 are not reported

n      RandomEM  RandomHeun RandomTaylor15 Euler     Tsit5     Vern9     
32     0.107     0.0189     0.0189         0.107     0.000255  3.83e-05  
64     0.0527    0.00477    0.00477        0.0527    0.000129  2.02e-05  
128    0.0261    0.00121    0.00121        0.0261    6.21e-05  1.09e-05  
256    0.013     0.000308   0.000305       0.013     3.67e-05  5.52e-06  
512    0.00647   7.8e-05    7.68e-05       0.00647   1.78e-05  2.82e-06  
1024   0.00323   2.08e-05   1.93e-05       0.00323   8.33e-06  1.28e-06  
2048   0.00161   5.72e-06   4.82e-06       0.00161   4.07e-06  6.98e-07  
slope  1.01      1.95       1.99           1.01      0.99      0.97
```





The printed range of the noise shows that $\cos(Y)$ stays within one percent of 1 on these
paths. On the tested grids `RandomHeun` and `RandomTaylor15` have fitted slopes near 2.
The slope 1.5 guide shows the nominal order of `RandomTaylor15`.
`Tsit5` and `Vern9` start with smaller errors but their fitted slopes are near 1.

```julia
convergence_plot(population, population_res)
```

![](figures/rode_biology_5_1.png)



## Toggle switch

Section 15.3 takes two genes whose protein concentrations $x$ and $y$ activate themselves and
repress each other,

$$\frac{dx}{dt} = \left(\alpha_x(t) + \frac{x^4}{a^4 + x^4}\right)\frac{b^4}{b^4 + y^4}
- \lambda_x x, \qquad
\frac{dy}{dt} = \left(\alpha_y(t) + \frac{y^4}{c^4 + y^4}\right)\frac{d^4}{d^4 + x^4}
- \lambda_y y,$$

with thresholds $a = c = 0.25$ and $b = d = 0.4$, decay rates $\lambda_x = \lambda_y = 1.25$
and $x(0) = y(0) = 10$. The external activations $\alpha_x$ and $\alpha_y$ are two independent
compound Poisson processes that start at zero, with rate 5 and jump sizes uniform on
$[0, 0.5]$. The end time $T = 4$ is a choice of this page. `RandomTaylor15` takes a scalar
noise grid and the noise here has two components, so it is left out for this model.

```julia
function toggle!(du, u, p, t, alpha)
    x4 = u[1]^4; y4 = u[2]^4
    du[1] = (alpha[1] + x4 / (p.a^4 + x4)) * p.b^4 / (p.b^4 + y4) - p.lx * u[1]
    du[2] = (alpha[2] + y4 / (p.c^4 + y4)) * p.d^4 / (p.d^4 + x4) - p.ly * u[2]
    return nothing
end

toggle = model("Toggle switch", toggle!,
    (a = 0.25, b = 0.4, c = 0.25, d = 0.4, lx = 1.25, ly = 1.25), [10.0, 10.0], 4.0,
    poisson_pair, false)
toggle_res = strong_study(toggle)
print_strong(toggle, toggle_res)
```

```
Toggle switch: 256 paths, T = 4, initial state [10.0, 10.0]
noise between 0 and 9.22
two steps per cell change the reference by at most 6.6e-12
errors below 1.32e-10 are not reported

n      RandomEM  RandomHeun Euler     Tsit5     Vern9     
32     0.478     0.104      0.478     0.143     0.0212    
64     0.25      0.043      0.25      0.0677    0.00944   
128    0.125     0.0212     0.125     0.0487    0.00628   
256    0.063     0.0127     0.063     0.0197    0.00336   
512    0.0317    0.00664    0.0317    0.0095    0.00143   
1024   0.0157    0.003      0.0157    0.0048    0.000801  
2048   0.00794   0.00128    0.00794   0.00202   0.000371  
slope  0.99      1.01       0.99      1.02      0.96
```





Every method has a fitted slope close to 1 on these paths with jumps. At every tested step
count `Vern9` has the smallest strong error, and `RandomHeun` is below `Tsit5`.

```julia
convergence_plot(toggle, toggle_res)
```

![](figures/rode_biology_7_1.png)



## Tumor inhibition

Section 15.1 uses a model of cancer cells $C$, promoters of their growth $P$ and inhibitors
$I$. The constant input of inhibitor is replaced by a bounded function of a Wiener process $W$:

$$\frac{dC}{dt} = \frac{rC}{\varepsilon C + 1}\,\frac{P}{I + 1} - \mu C, \qquad
\frac{dP}{dt} = a_P C - b_P P, \qquad
\frac{dI}{dt} = \zeta(W_t) + a_I C - b_I I,$$

$$\zeta(w) = \zeta_0 \left(1 - \frac{2 \nu w}{1 + w^2}\right).$$

The parameters are $r = 1$, $\mu = 0.1$, $a_P = 4.5$, $b_P = 0.11$, $a_I = 0.2$, $b_I = 0.01$,
$\varepsilon = 0.34$, $\zeta_0 = 4$ and $\nu = 1$. The initial state is $C(0) = 35$ with
$P(0) = a_P C(0) / b_P$ and $I(0) = (\zeta_0 + a_I C(0)) / b_I$, the values at which the last
two equations are at rest for $\zeta = \zeta_0$. The end time $T = 20$ is a choice of this page.

```julia
function tumor!(du, u, p, t, W)
    C, P, I = u
    du[1] = p.r * C / (p.eps * C + 1) * P / (I + 1) - p.mu * C
    du[2] = p.aP * C - p.bP * P
    du[3] = p.zeta0 * (1 - 2 * p.nu * W / (1 + W^2)) + p.aI * C - p.bI * I
    return nothing
end

tp = (r = 1.0, mu = 0.1, aP = 4.5, bP = 0.11, aI = 0.2, bI = 0.01, eps = 0.34, zeta0 = 4.0,
    nu = 1.0)
tumor = model("Tumor inhibition", tumor!, tp,
    [35.0, tp.aP / tp.bP * 35.0, (tp.zeta0 + tp.aI * 35.0) / tp.bI], 20.0, wiener_path, true)
tumor_res = strong_study(tumor)
print_strong(tumor, tumor_res)
```

```
Tumor inhibition: 256 paths, T = 20, initial state [35.0, 1431.8, 1100.0]
noise between -16 and 14.5
two steps per cell change the reference by at most 9.35e-09
errors below 1.87e-07 are not reported

n      RandomEM  RandomHeun RandomTaylor15 Euler     Tsit5     Vern9     
32     3.21      2.61       1.5            3.21      4.04      0.757     
64     1.68      1.35       0.506          1.68      2.02      0.351     
128    0.853     0.7        0.172          0.853     1.1       0.184     
256    0.41      0.33       0.0524         0.41      0.534     0.096     
512    0.214     0.177      0.0145         0.214     0.292     0.0427    
1024   0.109     0.0909     0.00389        0.109     0.131     0.0222    
2048   0.0565    0.0472     0.00101        0.0565    0.0687    0.0101    
slope  0.98      0.97       1.76           0.98      0.98      1.03
```





The errors are absolute, and the printed initial state shows the size of the components. The
five methods that read the path only at points measure order 1, and `Tsit5` is above `Euler`
at every step count. `RandomTaylor15` measures about 1.75, and from `n = 128` on its error is
below that of every other method on the convergence grid.

```julia
convergence_plot(tumor, tumor_res)
```

![](figures/rode_biology_9_1.png)



## Work-precision

This section measures error against time for the first path of each model. Each problem is
built once, outside the timer. The time is the minimum over BenchmarkTools samples and
includes solver initialization, stepping and saving the solution, but not path or reference generation.

`RandomTaylor15` integrates over the stored path inside each step, so even its coarsest solve
must traverse the fine grid. For the scalar paths the tables also compare this coarse solve
time with the `RandomEM` times as its step count increases.

```julia
function timed_study(m)
    path = m.noise(MersenneTwister(SEED), m.tend)
    ref = reference(m, path)
    change = gap(ref, reference(m, path, 2))
    errs = Dict(name => zeros(length(WP_STEPS)) for name in method_names(m))
    times = Dict(name => zeros(length(WP_STEPS)) for name in method_names(m))
    for (name, (prob, alg)) in setups(m, path), (j, n) in enumerate(WP_STEPS)
        dt = m.tend / n
        errs[name][j] = gap(run_fixed(prob, alg, dt), ref[1:(NSAVE ÷ n):end])
        times[name][j] = @belapsed run_fixed($prob, $alg, $dt) seconds = 0.5 evals = 1
    end
    return (; errs, times, change, limit = 20 * change)
end

function print_timed(m, wp)
    names = method_names(m)
    @printf("%s, one path\n", m.name)
    @printf("two steps per cell change the reference by %.3g\n", wp.change)
    @printf("errors below %.3g are not reported\n\ntime in seconds\n", wp.limit)
    row(m, "n", names)
    for (j, n) in enumerate(WP_STEPS)
        row(m, n, [@sprintf("%.3g", wp.times[name][j]) for name in names])
    end
    println("\nerror")
    row(m, "n", names)
    for (j, n) in enumerate(WP_STEPS)
        row(m, n, [shown(wp.errs[name][j], wp.limit) for name in names])
    end
    if m.taylor
        base = wp.times["RandomTaylor15"][1]; j = findfirst(>(base), wp.times["RandomEM"])
        @printf("\nRandomTaylor15 at n=%d takes %.0f times as long as RandomEM at n=%d\n",
            WP_STEPS[1], base / wp.times["RandomEM"][1], WP_STEPS[1])
        println("RandomEM takes longer than that ",
            j === nothing ? "at no step count run here" : "from n=$(WP_STEPS[j])")
    end
end

function wp_plot(m, wp)
    plt = plot(xscale = :log10, yscale = :log10, xlabel = "time (s)", ylabel = "error",
        title = m.name * ", single path", legend = :outerright, size = (760, 420))
    for name in method_names(m)
        ok = wp.errs[name] .> wp.limit
        series!(plt, name, wp.times[name][ok], wp.errs[name][ok])
    end
    return plt
end

population_wp = timed_study(population)
print_timed(population, population_wp)
```

```
Population dynamics, one path
two steps per cell change the reference by 3.42e-14
errors below 6.84e-13 are not reported

time in seconds
n      RandomEM  RandomHeun RandomTaylor15 Euler     Tsit5     Vern9     
64     5.61e-06  6.11e-06   0.000126       7.07e-06  1.73e-05  3.45e-05  
256    1.75e-05  1.95e-05   0.000148       2.46e-05  6.4e-05   0.000137  
1024   6.48e-05  7.36e-05   0.000235       9.27e-05  0.000251  0.000506  
4096   0.0003    0.000332   0.000801       0.000363  0.000979  0.00205   
16384  0.00132   0.00147    0.00295        0.00151   0.00399   0.00828   

error
n      RandomEM  RandomHeun RandomTaylor15 Euler     Tsit5     Vern9     
64     0.0528    0.00477    0.00477        0.0528    0.000135  1.46e-05  
256    0.013     0.000308   0.000306       0.013     1.59e-05  2.96e-06  
1024   0.00323   2.19e-05   1.93e-05       0.00323   2.14e-06  6.42e-07  
4096   0.000807  1.41e-06   1.21e-06       0.000807  1.08e-06  1.3e-07   
16384  0.000202  2.41e-07   7.55e-08       0.000202  1.52e-07  2.85e-08  

RandomTaylor15 at n=64 takes 22 times as long as RandomEM at n=64
RandomEM takes longer than that from n=4096
```



```julia
wp_plot(population, population_wp)
```

![](figures/rode_biology_11_1.png)

```julia
toggle_wp = timed_study(toggle)
print_timed(toggle, toggle_wp)
```

```
Toggle switch, one path
two steps per cell change the reference by 4.68e-13
errors below 9.36e-12 are not reported

time in seconds
n      RandomEM  RandomHeun Euler     Tsit5     Vern9     
64     8.13e-06  9.61e-06   8.01e-06  2.18e-05  4.59e-05  
256    2.7e-05   3.24e-05   2.77e-05  8.62e-05  0.000239  
1024   0.000116  0.000134   0.000112  0.000397  0.000819  
4096   0.000464  0.000554   0.000445  0.00134   0.00264   
16384  0.00179   0.00215    0.00175   0.00494   0.0104    

error
n      RandomEM  RandomHeun Euler     Tsit5     Vern9     
64     0.149     0.00873    0.149     0.029     0.012     
256    0.0362    0.00203    0.0362    0.000679  0.000505  
1024   0.009     0.00095    0.009     0.000349  3.76e-05  
4096   0.00225   7.06e-05   0.00225   3.78e-05  4.43e-05  
16384  0.000561  5.19e-05   0.000561  2.17e-05  2.52e-06
```



```julia
wp_plot(toggle, toggle_wp)
```

![](figures/rode_biology_13_1.png)

```julia
tumor_wp = timed_study(tumor)
print_timed(tumor, tumor_wp)
```

```
Tumor inhibition, one path
two steps per cell change the reference by 2.59e-09
errors below 5.17e-08 are not reported

time in seconds
n      RandomEM  RandomHeun RandomTaylor15 Euler     Tsit5     Vern9     
64     5.73e-06  6.63e-06   0.000125       7.39e-06  1.79e-05  3.6e-05   
256    1.77e-05  2.15e-05   0.00015        2.48e-05  6.66e-05  0.000148  
1024   6.77e-05  8.08e-05   0.000243       9.42e-05  0.000262  0.000528  
4096   0.000319  0.000369   0.000839       0.000369  0.00104   0.00216   
16384  0.00138   0.00157    0.00306        0.00155   0.0042    0.00871   

error
n      RandomEM  RandomHeun RandomTaylor15 Euler     Tsit5     Vern9     
64     2.12      1.63       0.286          2.12      2.56      0.506     
256    0.449     0.331      0.0251         0.449     0.59      0.154     
1024   0.0973    0.114      0.00362        0.0973    0.0628    0.0209    
4096   0.0464    0.0475     0.000139       0.0464    0.0207    0.00431   
16384  0.0053    0.00599    1.16e-05       0.0053    0.00283   0.000478  

RandomTaylor15 at n=64 takes 22 times as long as RandomEM at n=64
RandomEM takes longer than that from n=4096
```



```julia
wp_plot(tumor, tumor_wp)
```

![](figures/rode_biology_15_1.png)



On the population path `Vern9` has the lowest error at every tested step count.
At the coarsest step count `RandomHeun` matches the printed error of `RandomTaylor15` in less time.

On the toggle switch no method is ahead at every step count on this one path. `RandomHeun` is
below `RandomEM` throughout, and `Vern9` takes the longest.

On the tumor path `RandomTaylor15` has the lowest error at every tested step count.
It takes less time than `Vern9` at the finest step count. At the coarsest step count
`Vern9` is faster but less accurate.

`Euler` on the interpolated path prints the same errors as `RandomEM` in every table.

## Comparisons to add after release

- Add `RandomTaylor25` on the scalar population and tumor paths ([#4768](https://github.com/SciML/OrdinaryDiffEq.jl/pull/4768)).
- Add `RandomAffineHeun` on the toggle switch: its right-hand side is affine in both noise inputs ([#4840](https://github.com/SciML/OrdinaryDiffEq.jl/pull/4840)).
- Include `RandomTaylor15` on the toggle switch once its vector-noise support is registered ([#4772](https://github.com/SciML/OrdinaryDiffEq.jl/pull/4772)).


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/RODE","rode_biology.jmd")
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
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/RODE/Project.toml`
  [6e4b80f9] BenchmarkTools v1.8.0
  [77a26b50] DiffEqNoiseProcess v5.36.7
  [1344f307] OrdinaryDiffEqLowOrderRK v2.5.1
  [b1df2697] OrdinaryDiffEqTsit5 v2.2.1
  [79d7bb75] OrdinaryDiffEqVerner v2.5.4
  [91a5bcdd] Plots v1.41.11
  [31c91b34] SciMLBenchmarks v0.2.3
  [10745b16] Statistics v1.11.5
  [789caeaf] StochasticDiffEq v7.2.1
  [49714585] StochasticDiffEqRODE v2.2.3
  [de0858da] Printf v1.11.0
  [9a3f8284] Random v1.11.0
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/RODE/Manifest.toml`
  [47edcb42] ADTypes v1.25.1
  [14f7f29c] AMD v0.5.4
  [7d9f7c33] Accessors v0.1.46
  [79e6a3ab] Adapt v4.8.1
  [66dad0bd] AliasTables v1.1.3
  [ec485272] ArnoldiMethod v0.4.0
  [4fba245c] ArrayInterface v7.31.0
  [6e4b80f9] BenchmarkTools v1.8.0
  [b2a6c25c] BinaryHeaps v1.1.0
  [70df07ce] BracketingNonlinearSolve v1.17.0
  [35d6a980] ColorSchemes v3.32.0
  [3da002f7] ColorTypes v0.12.5
  [c3611d14] ColorVectorSpace v0.11.3
  [5ae59095] Colors v0.13.4
  [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
  [34da2185] Compat v4.18.1
  [a33af91c] CompositionsBase v0.1.2
  [2569d6c7] ConcreteStructs v0.2.10
  [187b0558] ConstructionBase v1.6.1
  [d38c429a] Contour v0.6.3
  [a8cc5b0e] Crayons v4.2.0
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [8bb1440f] DelimitedFiles v1.9.1
  [2b5f629d] DiffEqBase v7.23.3
  [77a26b50] DiffEqNoiseProcess v5.36.7
  [163ba53b] DiffResults v1.1.0
  [b552c78f] DiffRules v1.18.1
  [a0c0ee7d] DifferentiationInterface v0.7.22
  [31c24e10] Distributions v0.25.136
⌅ [ffbed154] DocStringExtensions v0.9.5
  [4e289a0a] EnumX v1.0.7
  [f151be2c] EnzymeCore v0.8.31
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [c87230d0] FFMPEG v0.4.6
  [7034ab61] FastBroadcast v2.0.0
  [9aa1b823] FastClosures v0.3.2
  [a4df4552] FastPower v1.5.3
  [1a297f60] FillArrays v1.19.0
  [64ca27bc] FindFirstFunctions v3.4.2
  [6a86dc24] FiniteDiff v2.33.1
  [53c48c17] FixedPointNumbers v0.9.4
  [1fa38f19] Format v1.3.7
  [f6369f11] ForwardDiff v1.5.1
  [069b7b12] FunctionWrappers v1.1.3
  [77dc65aa] FunctionWrappersWrappers v1.13.1
  [46192b85] GPUArraysCore v0.2.2
  [28b8d3ca] GR v0.73.30
  [a0844989] Gamma v1.2.2
  [86223c79] Graphs v1.15.0
⌅ [eafb193a] Highlights v0.5.3
  [34004b35] HypergeometricFunctions v0.3.31
  [d25df0c9] Inflate v0.1.5
  [842dd82b] InlineStrings v2.0.1
  [3587e190] InverseFunctions v0.1.18
  [41ab1584] InvertedIndices v1.3.1
  [92d709cd] IrrationalConstants v0.2.7
  [82899510] IteratorInterfaceExtensions v1.0.0
  [1019f520] JLFzf v0.1.11
  [692b3bcd] JLLWrappers v1.8.0
⌅ [682c06a0] JSON v0.21.4
  [ccbc3e58] JumpProcesses v10.3.0
  [ba0b0d4f] Krylov v0.10.14
  [2faa5264] LHLFactorization v2.6.0
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.18
  [21706172] LazyJLLWrappers v1.2.7
  [87fe0de2] LineSearch v0.1.22
  [7ed4a6bd] LinearSolve v5.26.1
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [1914dd2f] MacroTools v0.5.17
  [bb5d69b7] MaybeInplace v0.1.9
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
  [46d2c3a1] MuladdMacro v0.2.8
  [ffc61752] Mustache v1.1.0
  [77ba4419] NaNMath v1.2.0
  [8913a72c] NonlinearSolve v4.34.1
⌃ [be0214bd] NonlinearSolveBase v2.59.0
  [5959db7a] NonlinearSolveFirstOrder v2.11.3
  [9a2c21bd] NonlinearSolveQuasiNewton v1.17.2
  [26075421] NonlinearSolveSpectralMethods v1.9.1
  [bac558e1] OrderedCollections v2.0.3
  [bbf590c4] OrdinaryDiffEqCore v4.23.4
  [4302a76b] OrdinaryDiffEqDifferentiation v3.16.3
  [1344f307] OrdinaryDiffEqLowOrderRK v2.5.1
  [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.13.1
  [b1df2697] OrdinaryDiffEqTsit5 v2.2.1
  [79d7bb75] OrdinaryDiffEqVerner v2.5.4
  [90014a1f] PDMats v0.11.41
⌅ [69de0a69] Parsers v2.8.11
  [ccf2f8ad] PlotThemes v3.3.0
  [995b91a9] PlotUtils v1.5.1
  [91a5bcdd] Plots v1.41.11
  [e409e4f3] PoissonRandom v0.4.16
  [2dfb63ee] PooledArrays v1.4.3
  [d236fae5] PreallocationTools v1.7.3
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [43287f4e] PtrArrays v1.4.0
  [0c0d3e7f] PureKLU v1.8.0
  [1fd47b50] QuadGK v2.11.3
  [a3311ec8] ReactantCore v0.1.28
  [3cdcf5f2] RecipesBase v1.4.0
  [01d81517] RecipesPipeline v0.6.12
  [731186ca] RecursiveArrayTools v4.8.0
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
  [ae5879a3] ResettableStacks v1.4.1
  [9fe22ead] RespecializeParams v1.3.1
  [79098fc4] Rmath v0.9.0
  [f2b01f46] Roots v3.0.18
  [7e49a35a] RuntimeGeneratedFunctions v0.5.28
⌃ [0bca4576] SciMLBase v3.63.5
  [31c91b34] SciMLBenchmarks v0.2.3
  [19f34311] SciMLJacobianOperators v0.1.21
  [a6db7da4] SciMLLogging v2.1.1
  [c0aeaf25] SciMLOperators v1.31.0
  [431bcebd] SciMLPublic v1.3.1
  [53ae85a6] SciMLStructures v1.10.7
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [992d4aef] Showoff v1.1.1
  [727e6d20] SimpleNonlinearSolve v2.15.2
  [699a6c99] SimpleTraits v0.9.6
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
  [a57abbd0] SparseColumnPivotedQR v2.2.1
  [0a514795] SparseMatrixColorings v0.4.30
  [276daf66] SpecialFunctions v2.9.2
  [d9f839d0] SpecializedDeepcopy v0.3.1
  [90137ffa] StaticArrays v1.9.26
  [1e83bf80] StaticArraysCore v1.4.5
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
  [2913bbd2] StatsBase v0.34.14
  [4c63d2b9] StatsFuns v2.3.1
  [789caeaf] StochasticDiffEq v7.2.1
  [19c5a474] StochasticDiffEqCore v2.2.8
  [0520c28c] StochasticDiffEqHighOrder v2.3.0
  [ebf54054] StochasticDiffEqIIF v2.1.2
  [5080b986] StochasticDiffEqImplicit v2.4.0
  [aefaaa88] StochasticDiffEqLeaping v2.1.2
  [90dbc90e] StochasticDiffEqLevyArea v2.1.1
  [d15fe365] StochasticDiffEqLowOrder v2.1.0
  [8c95a807] StochasticDiffEqMilstein v2.2.0
  [db241ea8] StochasticDiffEqROCK v2.2.0
  [49714585] StochasticDiffEqRODE v2.2.3
  [af2a2fcd] StochasticDiffEqWeak v2.3.1
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
  [2efcf032] SymbolicIndexingInterface v0.3.59
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [62fd8b95] TensorCore v0.1.1
  [a759f4b9] TimerOutputs v1.2.3
  [781d530d] TruncatedStacktraces v1.4.0
  [1cfade01] UnicodeFun v0.4.1
  [41fe7b60] Unzip v0.2.0
  [44d3d7a6] Weave v0.10.12
  [ddb6d928] YAML v0.4.18
  [6e34b625] Bzip2_jll v1.0.11
  [83423d85] Cairo_jll v1.18.8+1
  [ee1fde0b] Dbus_jll v1.16.2+0
  [2702e6a9] EpollShim_jll v0.0.20230411+1
  [2e619515] Expat_jll v2.11.0+0
  [b22a6f82] FFMPEG_jll v9.1.0+0
  [a3f928ae] Fontconfig_jll v2.18.4+0
  [d7e528f0] FreeType2_jll v2.15.0+0
  [559328eb] FriBidi_jll v1.0.19+0
  [0656b61e] GLFW_jll v3.5.1+0
  [d2c73de3] GR_jll v0.73.30+0
⌅ [b0724c58] GettextRuntime_jll v0.22.4+0
  [61579ee1] Ghostscript_jll v10.8.0+0
  [7746bdde] Glib_jll v2.90.3+0
  [3b182d85] Graphite2_jll v1.3.16+0
  [2e76f6c2] HarfBuzz_jll v100.15002.0+0
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
  [aacddb02] JpegTurbo_jll v3.2.2
  [c1c5ebd0] LAME_jll v4.1.0
  [88015f11] LERC_jll v4.3.1
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
⌅ [e9f186c6] Libffi_jll v3.4.7+0
  [7e76a0d4] Libglvnd_jll v1.7.2+0
  [94ce4f54] Libiconv_jll v1.18.2
  [4b2f31a3] Libmount_jll v2.42.4+0
  [89763e89] Libtiff_jll v4.7.3+0
  [38a345b3] Libuuid_jll v2.42.4+0
  [856f044c] MKL_jll v2025.2.0+0
  [e7412a2a] Ogg_jll v1.3.6+0
  [efe28fd5] OpenSpecFun_jll v0.5.6+0
  [91d4177d] Opus_jll v1.6.1+0
  [36c8627f] Pango_jll v1.58.3+0
  [30392449] Pixman_jll v0.46.4+0
  [c0090381] Qt6Base_jll v6.10.2+2
  [629bc702] Qt6Declarative_jll v6.10.2+2
  [ce943373] Qt6ShaderTools_jll v6.10.2+1
  [6de9746b] Qt6Svg_jll v6.10.2+0
  [e99dba38] Qt6Wayland_jll v6.10.2+1
  [f50d1b31] Rmath_jll v0.5.2+0
  [a44049a8] Vulkan_Loader_jll v1.3.243+0
  [a2964d1f] Wayland_jll v1.24.0+0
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
  [35ca27e7] eudev_jll v3.2.14+0
⌅ [214eeab7] fzf_jll v0.61.1+0
  [a4ae2306] libaom_jll v3.15.3+0
  [0ac62f75] libass_jll v0.17.5+0
  [1183f4f0] libdecor_jll v0.2.2+0
  [8e53e030] libdrm_jll v2.4.134+0
  [2db6ffa8] libevdev_jll v1.13.4+0
  [f638f0a6] libfdk_aac_jll v3.0.0+0
  [36db933b] libinput_jll v1.30.4+0
  [b53b4c65] libpng_jll v1.6.59+1
  [9a156e7d] libva_jll v2.24.1+0
  [f27f6e37] libvorbis_jll v1.3.8+0
  [3205ef68] mpg123_jll v1.34.0
  [009596ad] mtdev_jll v1.1.7+0
  [1317d2d5] oneTBB_jll v2023.1.0+0
  [1270edf5] x264_jll v10165.0.0+0
  [dfaa095f] x265_jll v4.2.0+0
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
  [9abbd945] Profile v1.11.0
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

