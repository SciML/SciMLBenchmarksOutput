---
author: "Chris Rackauckas and Yingbo Ma"
title: "Brusselator Scaling PDE Differentiation Benchmarks"
---


From the paper [A Comparison of Automatic Differentiation and Continuous Sensitivity Analysis for Derivatives of Differential Equation Solutions](https://ieeexplore.ieee.org/abstract/document/9622796)

```julia
using OrdinaryDiffEq, ReverseDiff, ForwardDiff, FiniteDiff, SciMLSensitivity
using OrdinaryDiffEqRosenbrock
using LinearAlgebra, Tracker, Mooncake, Plots
```


```julia
function makebrusselator(N = 8)
    xyd_brusselator = range(0, stop = 1, length = N)
    function limit(a, N)
        if a == N+1
            return 1
        elseif a == 0
            return N
        else
            return a
        end
    end
    brusselator_f(x, y, t) = ifelse(
        (((x-0.3)^2 + (y-0.6)^2) <= 0.1^2) &&
        (t >= 1.1), 5.0, 0.0)
    brusselator_2d_loop = let N=N, xyd=xyd_brusselator, dx=step(xyd_brusselator)
        function brusselator_2d_loop(du, u, p, t)
            @inbounds begin
                ii1 = N^2
                ii2 = ii1+N^2
                ii3 = ii2+2(N^2)
                A = @view p[1:ii1]
                B = @view p[(ii1 + 1):ii2]
                α = @view p[(ii2 + 1):ii3]
                II = LinearIndices((N, N, 2))
                for I in CartesianIndices((N, N))
                    x = xyd[I[1]]
                    y = xyd[I[2]]
                    i = I[1]
                    j = I[2]
                    ip1 = limit(i+1, N);
                    im1 = limit(i-1, N)
                    jp1 = limit(j+1, N);
                    jm1 = limit(j-1, N)
                    du[II[i, j, 1]] = α[II[
                                          i, j, 1]]*(u[II[im1, j, 1]] + u[II[ip1, j, 1]] +
                                                     u[II[i, jp1, 1]] + u[II[i, jm1, 1]] -
                                                     4u[II[i, j, 1]])/dx^2 +
                                      B[II[i, j, 1]] + u[II[i, j, 1]]^2*u[II[i, j, 2]] -
                                      (A[II[i, j, 1]] + 1)*u[II[i, j, 1]] +
                                      brusselator_f(x, y, t)
                end
                for I in CartesianIndices((N, N))
                    i = I[1]
                    j = I[2]
                    ip1 = limit(i+1, N)
                    im1 = limit(i-1, N)
                    jp1 = limit(j+1, N)
                    jm1 = limit(j-1, N)
                    du[II[i, j, 2]] = α[II[
                        i, j, 2]]*(u[II[im1, j, 2]] + u[II[ip1, j, 2]] + u[II[i, jp1, 2]] +
                                   u[II[i, jm1, 2]] - 4u[II[i, j, 2]])/dx^2 +
                                      A[II[i, j, 1]]*u[II[i, j, 1]] -
                                      u[II[i, j, 1]]^2*u[II[i, j, 2]]
                end
                return nothing
            end
        end
    end
    function init_brusselator_2d(xyd)
        N = length(xyd)
        u = zeros(N, N, 2)
        for I in CartesianIndices((N, N))
            x = xyd[I[1]]
            y = xyd[I[2]]
            u[I, 1] = 22*(y*(1-y))^(3/2)
            u[I, 2] = 27*(x*(1-x))^(3/2)
        end
        vec(u)
    end
    dx = step(xyd_brusselator)
    e1 = ones(N-1)
    off = N-1
    e4 = ones(N-off)
    T = diagm(0=>-2ones(N), -1=>e1, 1=>e1, off=>e4, -off=>e4) ./ dx^2
    Ie = Matrix{Float64}(I, N, N)
    # A + df/du
    Op = kron(Ie, T) + kron(T, Ie)
    brusselator_jac = let N=N
        (J, a, p, t) -> begin
            ii1 = N^2
            ii2 = ii1+N^2
            ii3 = ii2+2(N^2)
            A = @view p[1:ii1]
            B = @view p[(ii1 + 1):ii2]
            α = @view p[(ii2 + 1):ii3]
            u = @view a[1:(end ÷ 2)]
            v = @view a[(end ÷ 2 + 1):end]
            N2 = length(a)÷2
            α1 = @view α[1:(end ÷ 2)]
            α2 = @view α[(end ÷ 2 + 1):end]
            fill!(J, 0)

            J[1:N2, 1:N2] .= α1 .* Op
            J[(N2 + 1):end, (N2 + 1):end] .= α2 .* Op

            J1 = @view J[1:N2, 1:N2]
            J2 = @view J[(N2 + 1):end, 1:N2]
            J3 = @view J[1:N2, (N2 + 1):end]
            J4 = @view J[(N2 + 1):end, (N2 + 1):end]
            J1[diagind(J1)] .+= @. 2u*v-(A+1)
            J2[diagind(J2)] .= @. A-2u*v
            J3[diagind(J3)] .= @. u^2
            J4[diagind(J4)] .+= @. -u^2
            nothing
        end
    end
    Jmat = zeros(2N*N, 2N*N)
    dp = zeros(2N*N, 4N*N)
    brusselator_comp = let N=N, xyd=xyd_brusselator, dx=step(xyd_brusselator), Jmat=Jmat,
        dp=dp, brusselator_jac=brusselator_jac

        function brusselator_comp(dus, us, p, t)
            @inbounds begin
                ii1 = N^2
                ii2 = ii1+N^2
                ii3 = ii2+2(N^2)
                @views u, s = us[1:ii2], us[(ii2 + 1):end]
                du = @view dus[1:ii2]
                ds = @view dus[(ii2 + 1):end]
                fill!(dp, 0)
                A = @view p[1:ii1]
                B = @view p[(ii1 + 1):ii2]
                α = @view p[(ii2 + 1):ii3]
                dfdα = @view dp[:, (ii2 + 1):ii3]
                diagind(dfdα)
                for i in 1:ii1
                    dp[i, ii1 + i] = 1
                end
                II = LinearIndices((N, N, 2))
                uu = @view u[1:(end ÷ 2)]
                for i in eachindex(uu)
                    dp[i, i] = -uu[i]
                    dp[i + ii1, i] = uu[i]
                end
                for I in CartesianIndices((N, N))
                    x = xyd[I[1]]
                    y = xyd[I[2]]
                    i = I[1]
                    j = I[2]
                    ip1 = limit(i+1, N);
                    im1 = limit(i-1, N)
                    jp1 = limit(j+1, N);
                    jm1 = limit(j-1, N)
                    au = dfdα[II[i, j, 1], II[i, j, 1]] = (u[II[im1, j, 1]] +
                                                           u[II[ip1, j, 1]] +
                                                           u[II[i, jp1, 1]] +
                                                           u[II[i, jm1, 1]] -
                                                           4u[II[i, j, 1]])/dx^2
                    du[II[i, j, 1]] = α[II[i, j, 1]]*(au) + B[II[i, j, 1]] +
                                      u[II[i, j, 1]]^2*u[II[i, j, 2]] -
                                      (A[II[i, j, 1]] + 1)*u[II[i, j, 1]] +
                                      brusselator_f(x, y, t)
                end
                for I in CartesianIndices((N, N))
                    i = I[1]
                    j = I[2]
                    ip1 = limit(i+1, N)
                    im1 = limit(i-1, N)
                    jp1 = limit(j+1, N)
                    jm1 = limit(j-1, N)
                    av = dfdα[II[i, j, 2], II[i, j, 2]] = (u[II[im1, j, 2]] +
                                                           u[II[ip1, j, 2]] +
                                                           u[II[i, jp1, 2]] +
                                                           u[II[i, jm1, 2]] -
                                                           4u[II[i, j, 2]])/dx^2
                    du[II[i, j, 2]] = α[II[i, j, 2]]*(av) + A[II[i, j, 1]]*u[II[i, j, 1]] -
                                      u[II[i, j, 1]]^2*u[II[i, j, 2]]
                end
                brusselator_jac(Jmat, u, p, t)
                BLAS.gemm!('N', 'N', 1.0, Jmat, reshape(s, 2N*N, 4N*N), 1.0, dp)
                copyto!(ds, vec(dp))
                return nothing
            end
        end
    end
    u0 = init_brusselator_2d(xyd_brusselator)
    p = [fill(3.4, N^2); fill(1.0, N^2); fill(10.0, 2*N^2)]
    brusselator_2d_loop, u0,
    p,
    brusselator_jac,
    ODEProblem(brusselator_comp, copy([u0; zeros((N^2*2)*(N^2*4))]), (0.0, 10.0), p)
end

Base.eps(::Type{Tracker.TrackedReal{T}}) where {T} = eps(T)
Base.vec(v::Adjoint{<:Real, <:AbstractVector}) = vec(v') # bad bad hack
```




## Setup AutoDiff

```julia
bt = 0:0.1:1
tspan = (0.0, 1.0)
forwarddiffn = vcat(2:10, 12, 15)
reversediffn = 2:10
numdiffn = vcat(2:10, 12)
csan = vcat(2:10, 12, 15, 17)
#csaseedn = 2:10
tols = (abstol = 1e-5, reltol = 1e-7)

@isdefined(PROBS) || (const PROBS = Dict{Int, Any}())
makebrusselator!(dict, n) = get!(()->makebrusselator(n), dict, n)

_adjoint_methods_iq = ntuple(2) do ii
    Alg = (InterpolatingAdjoint, QuadratureAdjoint)[ii]
    (
        user = Alg(autodiff = false, autojacvec = false), # user Jacobian
        adjc = Alg(autodiff = true, autojacvec = false), # AD Jacobian
        advj = Alg(autodiff = true, autojacvec = EnzymeVJP()) # AD vJ
    )
end |> NamedTuple{(:interp, :quad)}
# GaussAdjoint/GaussKronrodAdjoint do not support user-provided Jacobians (autodiff=false)
_adjoint_methods_g = ntuple(2) do ii
    Alg = (GaussAdjoint, GaussKronrodAdjoint)[ii]
    (
        adjc = Alg(autodiff = true, autojacvec = false), # AD Jacobian
        advj = Alg(autodiff = true, autojacvec = EnzymeVJP()) # AD vJ
    )
end |> NamedTuple{(:gauss, :gausskronrod)}
@isdefined(ADJOINT_METHODS_IQ) ||
    (const ADJOINT_METHODS_IQ = mapreduce(collect, vcat, _adjoint_methods_iq))
@isdefined(ADJOINT_METHODS_G) ||
    (const ADJOINT_METHODS_G = mapreduce(collect, vcat, _adjoint_methods_g))

function auto_sen_l2(
        f, u0, tspan, p, t, alg = Tsit5(); diffalg = ReverseDiff.gradient, kwargs...)
    test_f(p) = begin
        prob = ODEProblem{true, SciMLBase.FullSpecialize}(f, convert.(eltype(p), u0), tspan, p)
        sol = solve(prob, alg, saveat = t; kwargs...)
        sum(sol.u) do x
            sum(z->(1-z)^2/2, x)
        end
    end
    diffalg(test_f, p)
end
@inline function diffeq_sen_l2(df, u0, tspan, p, t, alg = Tsit5();
        abstol = 1e-5, reltol = 1e-7, iabstol = abstol, ireltol = reltol,
        sensalg = SensitivityAlg(), kwargs...)
    prob = ODEProblem{true, SciMLBase.FullSpecialize}(df, u0, tspan, p)
    saveat = tspan[1] != t[1] && tspan[end] != t[end] ? vcat(tspan[1], t, tspan[end]) : t
    sol = solve(prob, alg, abstol = abstol, reltol = reltol, saveat = saveat; kwargs...)
    dg(out, u, p, t, i) = (out.=u .- 1.0)
    adjoint_sensitivities(sol, alg; t, abstol = abstol, dgdu_discrete = dg,
        reltol = reltol, sensealg = sensalg)
end
```

```
diffeq_sen_l2 (generic function with 2 methods)
```





## AD Choice Benchmarks

```julia
forwarddiff = map(forwarddiffn) do n
    bfun, b_u0, b_p, brusselator_jac, brusselator_comp = makebrusselator!(PROBS, n)
    @elapsed auto_sen_l2(
        bfun, b_u0, tspan, b_p, bt, (Rodas5()); diffalg = (ForwardDiff.gradient), tols...)
    t = @elapsed auto_sen_l2(
        bfun, b_u0, tspan, b_p, bt, (Rodas5()); diffalg = (ForwardDiff.gradient), tols...)
    @show n, t
    t
end
```

```
(n, t) = (2, 0.000440876)
(n, t) = (3, 0.003927328)
(n, t) = (4, 0.016308789)
(n, t) = (5, 0.056938133)
(n, t) = (6, 0.15056643)
(n, t) = (7, 0.388246308)
(n, t) = (8, 0.980557318)
(n, t) = (9, 1.674558215)
(n, t) = (10, 3.343842774)
(n, t) = (12, 10.594913328)
(n, t) = (15, 46.920677111)
11-element Vector{Float64}:
  0.000440876
  0.003927328
  0.016308789
  0.056938133
  0.15056643
  0.388246308
  0.980557318
  1.674558215
  3.343842774
 10.594913328
 46.920677111
```



```julia
#=
reversediff = map(reversediffn) do n
  bfun, b_u0, b_p, brusselator_jac, brusselator_comp = makebrusselator!(PROBS, n)
  @elapsed auto_sen_l2(bfun, b_u0, tspan, b_p, bt, (Rodas5(autodiff=AutoFiniteDiff())); diffalg=(ReverseDiff.gradient), tols...)
  t = @elapsed auto_sen_l2(bfun, b_u0, tspan, b_p, bt, (Rodas5(autodiff=AutoFiniteDiff())); diffalg=(ReverseDiff.gradient), tols...)
  @show n,t
  t
end
=#
```


```julia
numdiff = map(numdiffn) do n
    bfun, b_u0, b_p, brusselator_jac, brusselator_comp = makebrusselator!(PROBS, n)
    @elapsed auto_sen_l2(bfun, b_u0, tspan, b_p, bt, (Rodas5());
        diffalg = (FiniteDiff.finite_difference_gradient), tols...)
    t = @elapsed auto_sen_l2(bfun, b_u0, tspan, b_p, bt, (Rodas5());
        diffalg = (FiniteDiff.finite_difference_gradient), tols...)
    @show n, t
    t
end
```

```
(n, t) = (2, 0.001234191)
(n, t) = (3, 0.011067799)
(n, t) = (4, 0.040133293)
(n, t) = (5, 0.121697553)
(n, t) = (6, 0.314639038)
(n, t) = (7, 0.886849546)
(n, t) = (8, 1.649324363)
(n, t) = (9, 3.967164496)
(n, t) = (10, 7.083288602)
(n, t) = (12, 19.357610107)
10-element Vector{Float64}:
  0.001234191
  0.011067799
  0.040133293
  0.121697553
  0.314639038
  0.886849546
  1.649324363
  3.967164496
  7.083288602
 19.357610107
```





Warmup: run each adjoint method once at the smallest size to ensure all compilation
is complete before we start timing.

```julia
let n = first(csan)
    bfun, b_u0, b_p, brusselator_jac, brusselator_comp = makebrusselator!(PROBS, n)
    solver = Rodas5(autodiff = AutoFiniteDiff())
    for alg in ADJOINT_METHODS_IQ
        f = SciMLSensitivity.alg_autodiff(alg) ? bfun :
            ODEFunction(bfun, jac = brusselator_jac)
        diffeq_sen_l2(f, b_u0, tspan, b_p, bt, solver; sensalg = alg, tols...)
    end
    for alg in ADJOINT_METHODS_G
        diffeq_sen_l2(bfun, b_u0, tspan, b_p, bt, solver; sensalg = alg, tols...)
    end
end
```


```julia
csa_iq = map(csan) do n
    bfun, b_u0, b_p, brusselator_jac, brusselator_comp = makebrusselator!(PROBS, n)
    @time ts = map(ADJOINT_METHODS_IQ) do alg
        @info "Running $alg"
        f = SciMLSensitivity.alg_autodiff(alg) ? bfun :
            ODEFunction(bfun, jac = brusselator_jac)
        solver = Rodas5(autodiff = AutoFiniteDiff())
        @time diffeq_sen_l2(f, b_u0, tspan, b_p, bt, solver; sensalg = alg, tols...)
        t = @elapsed diffeq_sen_l2(f, b_u0, tspan, b_p, bt, solver; sensalg = alg, tols...)
        return t
    end
    @show n, ts
    ts
end
```

```
0.002380 seconds (9.69 k allocations: 1.127 MiB)
  0.001450 seconds (6.40 k allocations: 2.068 MiB)
  0.001824 seconds (7.77 k allocations: 601.648 KiB)
  0.000764 seconds (4.61 k allocations: 309.508 KiB)
  0.000758 seconds (2.32 k allocations: 240.523 KiB)
  0.001285 seconds (7.92 k allocations: 505.797 KiB)
  0.382716 seconds (1.21 M allocations: 69.770 MiB, 4.04% gc time, 94.02% c
ompilation time: 9% of which was recompilation)
(n, ts) = (2, [0.002343685, 0.001215795, 0.001474648, 0.000555213, 0.000482
275, 0.001026586])
  0.009731 seconds (14.82 k allocations: 2.068 MiB)
  3.589186 seconds (8.57 M allocations: 415.203 MiB, 0.90% gc time, 99.83% 
compilation time)
  0.004463 seconds (11.05 k allocations: 1004.125 KiB)
  0.001520 seconds (5.63 k allocations: 555.992 KiB)
  3.753955 seconds (7.48 M allocations: 358.619 MiB, 0.82% gc time, 99.93% 
compilation time)
  0.002527 seconds (9.12 k allocations: 700.953 KiB)
  7.390847 seconds (16.14 M allocations: 784.412 MiB, 0.85% gc time, 99.24%
 compilation time)
(n, ts) = (3, [0.009489386, 0.005195814, 0.004234631, 0.001419993, 0.001626
757, 0.002305894])
  0.036244 seconds (22.95 k allocations: 4.013 MiB)
  3.645065 seconds (8.58 M allocations: 416.334 MiB, 0.91% gc time, 99.34% 
compilation time)
  0.009205 seconds (16.85 k allocations: 1.767 MiB)
  0.003150 seconds (7.46 k allocations: 1.062 MiB)
  3.862952 seconds (7.48 M allocations: 358.992 MiB, 4.33% gc time, 99.87% 
compilation time)
  0.004359 seconds (11.41 k allocations: 1011.672 KiB)
  7.644520 seconds (16.19 M allocations: 793.932 MiB, 2.62% gc time, 97.83%
 compilation time)
(n, ts) = (4, [0.035601127, 0.0230422, 0.009054261, 0.003047981, 0.00400853
2, 0.004145823])
  0.117834 seconds (32.80 k allocations: 6.989 MiB)
  3.434919 seconds (7.60 M allocations: 369.988 MiB, 0.59% gc time, 97.55% 
compilation time)
  0.019354 seconds (23.88 k allocations: 3.024 MiB)
  0.006792 seconds (9.88 k allocations: 1.943 MiB)
  3.708923 seconds (7.47 M allocations: 359.037 MiB, 0.47% gc time, 99.60% 
compilation time)
  0.008699 seconds (14.43 k allocations: 1.452 MiB)
  7.551002 seconds (15.25 M allocations: 760.329 MiB, 0.50% gc time, 93.30%
 compilation time)
(n, ts) = (5, [0.116619348, 0.084591247, 0.018994915, 0.0067333, 0.01411176
4, 0.00877418])
  0.330554 seconds (44.87 k allocations: 12.115 MiB, 4.02% gc time)
  3.660621 seconds (7.62 M allocations: 372.496 MiB, 0.85% gc time, 93.36% 
compilation time)
  0.036506 seconds (32.51 k allocations: 5.009 MiB)
  0.012719 seconds (12.62 k allocations: 3.544 MiB)
  3.769712 seconds (7.47 M allocations: 359.728 MiB, 0.84% gc time, 98.95% 
compilation time)
  0.014300 seconds (17.84 k allocations: 2.009 MiB)
  8.493844 seconds (15.33 M allocations: 784.828 MiB, 0.90% gc time, 84.15%
 compilation time)
(n, ts) = (6, [0.322241384, 0.240665122, 0.036146232, 0.012599305, 0.038088
117, 0.013971117])
  0.788998 seconds (61.38 k allocations: 19.871 MiB)
  3.502326 seconds (6.54 M allocations: 323.708 MiB, 0.43% gc time, 88.35% 
compilation time)
  0.063687 seconds (44.32 k allocations: 7.973 MiB)
  0.025971 seconds (15.84 k allocations: 5.745 MiB)
  0.758384 seconds (798.44 k allocations: 41.470 MiB, 92.64% compilation ti
me)
  0.022797 seconds (21.87 k allocations: 2.699 MiB)
  6.564429 seconds (7.65 M allocations: 448.825 MiB, 0.75% gc time, 57.84% 
compilation time)
(n, ts) = (7, [0.795567042, 0.413613225, 0.073387776, 0.024516117, 0.066889
174, 0.022317428])
  1.619257 seconds (78.41 k allocations: 30.024 MiB)
  1.316245 seconds (24.26 k allocations: 11.839 MiB)
  0.094720 seconds (56.48 k allocations: 12.104 MiB)
  0.084038 seconds (20.64 k allocations: 9.058 MiB, 50.90% gc time)
  0.192863 seconds (7.29 k allocations: 4.438 MiB)
  0.036378 seconds (27.74 k allocations: 3.642 MiB)
  6.669090 seconds (431.74 k allocations: 143.078 MiB, 0.88% gc time)
(n, ts) = (8, [1.632780939, 1.31978015, 0.097814347, 0.041056525, 0.1918621
02, 0.035769909])
  3.303163 seconds (101.17 k allocations: 45.370 MiB, 3.51% gc time)
  2.749198 seconds (30.76 k allocations: 18.222 MiB)
  0.163061 seconds (77.71 k allocations: 18.331 MiB)
  0.074794 seconds (24.99 k allocations: 13.637 MiB, 6.45% gc time)
  0.378156 seconds (8.38 k allocations: 6.514 MiB)
  0.056808 seconds (33.18 k allocations: 4.799 MiB)
 13.412882 seconds (554.49 k allocations: 214.613 MiB, 0.94% gc time)
(n, ts) = (9, [3.242920304, 2.771616599, 0.163350611, 0.069480004, 0.377500
949, 0.056543651])
  6.024351 seconds (123.47 k allocations: 67.514 MiB, 0.17% gc time)
  5.132664 seconds (37.14 k allocations: 26.805 MiB, 0.09% gc time)
  0.226870 seconds (88.67 k allocations: 25.629 MiB)
  0.114467 seconds (29.86 k allocations: 20.842 MiB, 4.21% gc time)
  0.705659 seconds (9.60 k allocations: 9.240 MiB)
  0.080680 seconds (39.26 k allocations: 6.163 MiB)
 24.596692 seconds (658.10 k allocations: 313.255 MiB, 0.32% gc time)
(n, ts) = (10, [6.023621963, 5.117839685, 0.230392667, 0.108730997, 0.74405
7249, 0.080299734])
 18.217009 seconds (182.00 k allocations: 130.722 MiB, 0.75% gc time)
 16.196637 seconds (56.12 k allocations: 53.349 MiB, 0.02% gc time)
  0.555337 seconds (130.70 k allocations: 48.705 MiB, 7.75% gc time)
  0.245072 seconds (41.41 k allocations: 40.373 MiB, 3.61% gc time)
  2.011685 seconds (12.71 k allocations: 17.474 MiB, 0.09% gc time)
  0.151084 seconds (53.63 k allocations: 9.892 MiB)
 74.456031 seconds (955.25 k allocations: 601.898 MiB, 0.46% gc time)
(n, ts) = (12, [17.972506255, 16.099345541, 0.595425073, 0.237662186, 2.016
420022, 0.150637213])
 79.275754 seconds (318.81 k allocations: 330.212 MiB, 0.22% gc time)
 61.724066 seconds (85.30 k allocations: 125.502 MiB, 0.02% gc time)
  1.326023 seconds (208.00 k allocations: 109.810 MiB, 9.20% gc time)
  1.078311 seconds (62.16 k allocations: 96.884 MiB, 15.79% gc time)
  7.638862 seconds (17.89 k allocations: 39.448 MiB, 0.04% gc time)
  0.356081 seconds (79.55 k allocations: 18.627 MiB)
302.290176 seconds (1.55 M allocations: 1.408 GiB, 0.24% gc time)
(n, ts) = (15, [79.12065954, 61.642919755, 1.209481001, 0.9273489, 7.627233
557, 0.355651051])
164.736398 seconds (491.58 k allocations: 489.047 MiB, 0.24% gc time)
139.660694 seconds (108.36 k allocations: 203.992 MiB, 0.14% gc time)
  2.145606 seconds (248.17 k allocations: 173.700 MiB, 6.26% gc time)
  1.967540 seconds (116.42 k allocations: 149.916 MiB, 2.64% gc time)
 16.104221 seconds (21.99 k allocations: 63.019 MiB, 0.02% gc time)
  0.608009 seconds (100.04 k allocations: 27.206 MiB, 0.89% gc time)
656.795806 seconds (2.18 M allocations: 2.163 GiB, 0.22% gc time)
(n, ts) = (17, [170.385904705, 140.199956242, 2.174504088, 1.97749791, 16.2
44458982, 0.582861152])
12-element Vector{Vector{Float64}}:
 [0.002343685, 0.001215795, 0.001474648, 0.000555213, 0.000482275, 0.001026
586]
 [0.009489386, 0.005195814, 0.004234631, 0.001419993, 0.001626757, 0.002305
894]
 [0.035601127, 0.0230422, 0.009054261, 0.003047981, 0.004008532, 0.00414582
3]
 [0.116619348, 0.084591247, 0.018994915, 0.0067333, 0.014111764, 0.00877418
]
 [0.322241384, 0.240665122, 0.036146232, 0.012599305, 0.038088117, 0.013971
117]
 [0.795567042, 0.413613225, 0.073387776, 0.024516117, 0.066889174, 0.022317
428]
 [1.632780939, 1.31978015, 0.097814347, 0.041056525, 0.191862102, 0.0357699
09]
 [3.242920304, 2.771616599, 0.163350611, 0.069480004, 0.377500949, 0.056543
651]
 [6.023621963, 5.117839685, 0.230392667, 0.108730997, 0.744057249, 0.080299
734]
 [17.972506255, 16.099345541, 0.595425073, 0.237662186, 2.016420022, 0.1506
37213]
 [79.12065954, 61.642919755, 1.209481001, 0.9273489, 7.627233557, 0.3556510
51]
 [170.385904705, 140.199956242, 2.174504088, 1.97749791, 16.244458982, 0.58
2861152]
```



```julia
csa_g = map(csan) do n
    bfun, b_u0, b_p, brusselator_jac, brusselator_comp = makebrusselator!(PROBS, n)
    @time ts = map(ADJOINT_METHODS_G) do alg
        @info "Running $alg"
        solver = Rodas5(autodiff = AutoFiniteDiff())
        @time diffeq_sen_l2(bfun, b_u0, tspan, b_p, bt, solver; sensalg = alg, tols...)
        t = @elapsed diffeq_sen_l2(bfun, b_u0, tspan, b_p, bt, solver; sensalg = alg, tols...)
        return t
    end
    @show n, ts
    ts
end
```

```
0.000815 seconds (2.62 k allocations: 303.117 KiB)
  0.001393 seconds (6.26 k allocations: 498.234 KiB)
  0.000746 seconds (2.88 k allocations: 321.914 KiB)
  0.001537 seconds (7.05 k allocations: 554.156 KiB)
  0.189240 seconds (438.82 k allocations: 24.566 MiB, 93.61% compilation ti
me)
(n, ts) = (2, [0.000544453, 0.001161443, 0.000521609, 0.001234972])
  3.302939 seconds (8.12 M allocations: 407.266 MiB, 2.35% gc time, 99.91% 
compilation time)
  0.002501 seconds (7.27 k allocations: 691.484 KiB)
  3.432984 seconds (8.24 M allocations: 413.579 MiB, 3.91% gc time, 99.89% 
compilation time)
  0.002979 seconds (9.56 k allocations: 874.562 KiB)
  6.754351 seconds (16.40 M allocations: 825.581 MiB, 3.13% gc time, 99.63%
 compilation time)
(n, ts) = (3, [0.001682492, 0.002364324, 0.00257351, 0.002779521])
  3.261913 seconds (8.12 M allocations: 407.511 MiB, 0.96% gc time, 99.81% 
compilation time)
  0.004499 seconds (9.34 k allocations: 1.076 MiB)
  3.381067 seconds (8.24 M allocations: 413.525 MiB, 1.25% gc time, 99.71% 
compilation time)
  0.005352 seconds (12.81 k allocations: 1.390 MiB)
  6.678999 seconds (16.41 M allocations: 828.545 MiB, 1.10% gc time, 99.22%
 compilation time)
(n, ts) = (4, [0.004897397, 0.004302469, 0.008514197, 0.005107797])
  3.154258 seconds (6.36 M allocations: 308.196 MiB, 1.02% gc time, 99.49% 
compilation time)
  0.008729 seconds (11.82 k allocations: 1.752 MiB)
  3.181607 seconds (6.65 M allocations: 322.629 MiB, 2.12% gc time, 99.17% 
compilation time)
  0.009671 seconds (15.79 k allocations: 2.196 MiB)
  6.416388 seconds (13.07 M allocations: 642.786 MiB, 1.55% gc time, 98.08%
 compilation time)
(n, ts) = (5, [0.015030244, 0.008423254, 0.02543092, 0.009497331])
  3.128029 seconds (6.36 M allocations: 309.456 MiB, 3.81% gc time, 99.17% 
compilation time)
  0.014911 seconds (14.84 k allocations: 2.851 MiB)
  3.153000 seconds (6.65 M allocations: 324.182 MiB, 1.01% gc time, 98.49% 
compilation time)
  0.016172 seconds (19.22 k allocations: 3.435 MiB)
  6.418901 seconds (13.09 M allocations: 653.059 MiB, 2.35% gc time, 96.70%
 compilation time)
(n, ts) = (6, [0.025172258, 0.014646005, 0.047296427, 0.016038928])
  3.053431 seconds (6.15 M allocations: 301.175 MiB, 1.03% gc time, 97.20% 
compilation time)
  0.023643 seconds (18.31 k allocations: 4.441 MiB)
  3.137828 seconds (6.44 M allocations: 316.083 MiB, 0.93% gc time, 95.66% 
compilation time)
  0.026355 seconds (24.02 k allocations: 5.329 MiB)
  6.527885 seconds (12.69 M allocations: 647.613 MiB, 1.12% gc time, 91.45%
 compilation time)
(n, ts) = (7, [0.08326428, 0.023153851, 0.135915044, 0.040568308])
  0.118483 seconds (6.68 k allocations: 7.847 MiB)
  0.036492 seconds (22.37 k allocations: 6.775 MiB)
  0.236789 seconds (9.42 k allocations: 8.803 MiB, 4.96% gc time)
  0.040303 seconds (29.68 k allocations: 8.027 MiB)
  0.852516 seconds (137.64 k allocations: 63.485 MiB, 1.38% gc time)
(n, ts) = (8, [0.116893599, 0.035803402, 0.223994544, 0.039653102])
  0.233011 seconds (7.60 k allocations: 12.132 MiB, 2.22% gc time)
  0.059312 seconds (26.96 k allocations: 10.094 MiB)
  0.417408 seconds (10.59 k allocations: 13.440 MiB)
  0.068366 seconds (35.59 k allocations: 11.846 MiB, 7.05% gc time)
  1.554951 seconds (162.83 k allocations: 95.604 MiB, 0.95% gc time)
(n, ts) = (9, [0.229336597, 0.062974502, 0.417286491, 0.06289988])
  0.410978 seconds (8.63 k allocations: 17.904 MiB, 1.29% gc time)
  0.088654 seconds (34.24 k allocations: 14.590 MiB)
  0.718670 seconds (11.95 k allocations: 19.640 MiB)
  0.094114 seconds (43.36 k allocations: 16.735 MiB)
  2.788915 seconds (197.71 k allocations: 138.318 MiB, 6.05% gc time)
(n, ts) = (10, [0.405406461, 0.131373319, 0.841530268, 0.093434277])
  1.265991 seconds (12.38 k allocations: 35.778 MiB, 0.34% gc time)
  0.158677 seconds (46.26 k allocations: 27.769 MiB, 1.89% gc time)
  2.120125 seconds (16.77 k allocations: 39.009 MiB, 0.14% gc time)
  0.169256 seconds (57.55 k allocations: 31.298 MiB, 1.67% gc time)
  7.492599 seconds (267.27 k allocations: 268.290 MiB, 0.38% gc time)
(n, ts) = (12, [1.278517108, 0.160459551, 2.126338845, 0.20841282])
  5.052226 seconds (17.57 k allocations: 84.743 MiB, 0.91% gc time)
  0.472842 seconds (92.09 k allocations: 64.771 MiB, 0.62% gc time)
  7.145315 seconds (22.38 k allocations: 90.209 MiB, 0.13% gc time)
  0.489811 seconds (105.84 k allocations: 71.092 MiB, 0.93% gc time)
 26.458826 seconds (477.11 k allocations: 622.210 MiB, 1.35% gc time)
(n, ts) = (15, [5.022488328, 0.475392099, 7.306585202, 0.488802039])
 10.254632 seconds (20.83 k allocations: 138.076 MiB, 0.50% gc time)
  0.693087 seconds (89.86 k allocations: 101.694 MiB, 7.01% gc time)
 14.185919 seconds (26.27 k allocations: 145.934 MiB, 0.08% gc time)
  0.698504 seconds (105.49 k allocations: 110.599 MiB, 2.66% gc time)
 52.680132 seconds (486.27 k allocations: 993.190 MiB, 1.34% gc time)
(n, ts) = (17, [10.442851761, 0.757956327, 14.809547851, 0.831589139])
12-element Vector{Vector{Float64}}:
 [0.000544453, 0.001161443, 0.000521609, 0.001234972]
 [0.001682492, 0.002364324, 0.00257351, 0.002779521]
 [0.004897397, 0.004302469, 0.008514197, 0.005107797]
 [0.015030244, 0.008423254, 0.02543092, 0.009497331]
 [0.025172258, 0.014646005, 0.047296427, 0.016038928]
 [0.08326428, 0.023153851, 0.135915044, 0.040568308]
 [0.116893599, 0.035803402, 0.223994544, 0.039653102]
 [0.229336597, 0.062974502, 0.417286491, 0.06289988]
 [0.405406461, 0.131373319, 0.841530268, 0.093434277]
 [1.278517108, 0.160459551, 2.126338845, 0.20841282]
 [5.022488328, 0.475392099, 7.306585202, 0.488802039]
 [10.442851761, 0.757956327, 14.809547851, 0.831589139]
```



```julia
n_to_param(n) = 4n^2

lw = 2
ms = 0.5
plt1 = plot(title = "Sensitivity Scaling on Brusselator");
plot!(plt1, n_to_param.(forwarddiffn), forwarddiff, lab = "Forward-Mode DSAAD",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
#plot!(plt1, n_to_param.(reversediffn), reversediff, lab="Reverse-Mode DSAAD", lw=lw, marksize=ms, linestyle=:auto, marker=:auto);
csadata_iq = [[csa_iq[j][i] for j in eachindex(csa_iq)] for i in eachindex(csa_iq[1])]
csadata_g = [[csa_g[j][i] for j in eachindex(csa_g)] for i in eachindex(csa_g[1])]
plot!(plt1, n_to_param.(csan), csadata_iq[1], lab = "Interpolating CASA user-Jacobian",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
plot!(plt1, n_to_param.(csan), csadata_iq[2], lab = "Interpolating CASA AD-Jacobian",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
plot!(
    plt1, n_to_param.(csan), csadata_iq[3], lab = raw"Interpolating CASA AD-$v^{T}J$ seeding",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
plot!(plt1, n_to_param.(csan), csadata_iq[1 + 3], lab = "Quadrature CASA user-Jacobian",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
plot!(plt1, n_to_param.(csan), csadata_iq[2 + 3], lab = "Quadrature CASA AD-Jacobian",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
plot!(
    plt1, n_to_param.(csan), csadata_iq[3 + 3], lab = raw"Quadrature CASA AD-$v^{T}J$ seeding",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
plot!(plt1, n_to_param.(csan), csadata_g[1], lab = "Gauss CASA AD-Jacobian",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
plot!(
    plt1, n_to_param.(csan), csadata_g[2], lab = raw"Gauss CASA AD-$v^{T}J$ seeding",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
plot!(plt1, n_to_param.(csan), csadata_g[1 + 2], lab = "GaussKronrod CASA AD-Jacobian",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
plot!(
    plt1, n_to_param.(csan), csadata_g[2 + 2], lab = raw"GaussKronrod CASA AD-$v^{T}J$ seeding",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
plot!(plt1, n_to_param.(numdiffn), numdiff, lab = "Numerical Differentiation",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
xaxis!(plt1, "Number of Parameters", :log10);
yaxis!(plt1, "Runtime (s)", :log10);
plot!(plt1, legend = :outertopleft, size = (1200, 600))
```

![](figures/BrussScaling_10_1.png)



## VJP Choice Benchmarks

```julia
bt = 0:0.1:1
tspan = (0.0, 1.0)
csan = vcat(2:10, 12, 15, 17)
tols = (abstol = 1e-5, reltol = 1e-7)

_adjoint_methods = ntuple(4) do ii
    Alg = (InterpolatingAdjoint, QuadratureAdjoint, GaussAdjoint, GaussKronrodAdjoint)[ii]
    (
        advj1 = Alg(autodiff = true, autojacvec = EnzymeVJP()), # AD vJ (Enzyme)
        advj2 = Alg(autodiff = true, autojacvec = ReverseDiffVJP(false)), # AD vJ (ReverseDiff)
        advj3 = Alg(autodiff = true, autojacvec = ReverseDiffVJP(true)), # AD vJ (Compiled ReverseDiff)
        advj4 = Alg(autodiff = true, autojacvec = SciMLSensitivity.MooncakeVJP()) # AD vJ (Mooncake)
    )
end |> NamedTuple{(:interp, :quad, :gauss, :gausskronrod)}
adjoint_methods = mapreduce(collect, vcat, _adjoint_methods)
```

```
16-element Vector{SciMLBase.AbstractAdjointSensitivityAlgorithm{0, true, Va
l{:central}}}:
 SciMLSensitivity.InterpolatingAdjoint{0, true, Val{:central}, SciMLSensiti
vity.EnzymeVJP{EnzymeCore.ReverseMode{false, false, false, EnzymeCore.FFIAB
I, false, false}}}(SciMLSensitivity.EnzymeVJP{EnzymeCore.ReverseMode{false,
 false, false, EnzymeCore.FFIABI, false, false}}(0, EnzymeCore.ReverseMode{
false, false, false, EnzymeCore.FFIABI, false, false}()), false, false)
 SciMLSensitivity.InterpolatingAdjoint{0, true, Val{:central}, SciMLSensiti
vity.ReverseDiffVJP{false}}(SciMLSensitivity.ReverseDiffVJP{false}(), false
, false)
 SciMLSensitivity.InterpolatingAdjoint{0, true, Val{:central}, SciMLSensiti
vity.ReverseDiffVJP{true}}(SciMLSensitivity.ReverseDiffVJP{true}(), false, 
false)
 SciMLSensitivity.InterpolatingAdjoint{0, true, Val{:central}, SciMLSensiti
vity.MooncakeVJP}(SciMLSensitivity.MooncakeVJP(), false, false)
 SciMLSensitivity.QuadratureAdjoint{0, true, Val{:central}, SciMLSensitivit
y.EnzymeVJP{EnzymeCore.ReverseMode{false, false, false, EnzymeCore.FFIABI, 
false, false}}, Val{true}}(SciMLSensitivity.EnzymeVJP{EnzymeCore.ReverseMod
e{false, false, false, EnzymeCore.FFIABI, false, false}}(0, EnzymeCore.Reve
rseMode{false, false, false, EnzymeCore.FFIABI, false, false}()), 1.0e-6, 0
.001, Val{true}())
 SciMLSensitivity.QuadratureAdjoint{0, true, Val{:central}, SciMLSensitivit
y.ReverseDiffVJP{false}, Val{true}}(SciMLSensitivity.ReverseDiffVJP{false}(
), 1.0e-6, 0.001, Val{true}())
 SciMLSensitivity.QuadratureAdjoint{0, true, Val{:central}, SciMLSensitivit
y.ReverseDiffVJP{true}, Val{true}}(SciMLSensitivity.ReverseDiffVJP{true}(),
 1.0e-6, 0.001, Val{true}())
 SciMLSensitivity.QuadratureAdjoint{0, true, Val{:central}, SciMLSensitivit
y.MooncakeVJP, Val{true}}(SciMLSensitivity.MooncakeVJP(), 1.0e-6, 0.001, Va
l{true}())
 SciMLSensitivity.GaussAdjoint{0, true, Val{:central}, SciMLSensitivity.Enz
ymeVJP{EnzymeCore.ReverseMode{false, false, false, EnzymeCore.FFIABI, false
, false}}, Val{true}}(SciMLSensitivity.EnzymeVJP{EnzymeCore.ReverseMode{fal
se, false, false, EnzymeCore.FFIABI, false, false}}(0, EnzymeCore.ReverseMo
de{false, false, false, EnzymeCore.FFIABI, false, false}()), false, Val{tru
e}())
 SciMLSensitivity.GaussAdjoint{0, true, Val{:central}, SciMLSensitivity.Rev
erseDiffVJP{false}, Val{true}}(SciMLSensitivity.ReverseDiffVJP{false}(), fa
lse, Val{true}())
 SciMLSensitivity.GaussAdjoint{0, true, Val{:central}, SciMLSensitivity.Rev
erseDiffVJP{true}, Val{true}}(SciMLSensitivity.ReverseDiffVJP{true}(), fals
e, Val{true}())
 SciMLSensitivity.GaussAdjoint{0, true, Val{:central}, SciMLSensitivity.Moo
ncakeVJP, Val{true}}(SciMLSensitivity.MooncakeVJP(), false, Val{true}())
 SciMLSensitivity.GaussKronrodAdjoint{0, true, Val{:central}, SciMLSensitiv
ity.EnzymeVJP{EnzymeCore.ReverseMode{false, false, false, EnzymeCore.FFIABI
, false, false}}}(SciMLSensitivity.EnzymeVJP{EnzymeCore.ReverseMode{false, 
false, false, EnzymeCore.FFIABI, false, false}}(0, EnzymeCore.ReverseMode{f
alse, false, false, EnzymeCore.FFIABI, false, false}()), false)
 SciMLSensitivity.GaussKronrodAdjoint{0, true, Val{:central}, SciMLSensitiv
ity.ReverseDiffVJP{false}}(SciMLSensitivity.ReverseDiffVJP{false}(), false)
 SciMLSensitivity.GaussKronrodAdjoint{0, true, Val{:central}, SciMLSensitiv
ity.ReverseDiffVJP{true}}(SciMLSensitivity.ReverseDiffVJP{true}(), false)
 SciMLSensitivity.GaussKronrodAdjoint{0, true, Val{:central}, SciMLSensitiv
ity.MooncakeVJP}(SciMLSensitivity.MooncakeVJP(), false)
```





Warmup: compile all VJP backends before benchmarking.

```julia
let n = first(csan)
    bfun, b_u0, b_p, brusselator_jac, brusselator_comp = makebrusselator!(PROBS, n)
    solver = Rodas5(autodiff = AutoFiniteDiff())
    for alg in adjoint_methods
        f = SciMLSensitivity.alg_autodiff(alg) ? bfun :
            ODEFunction(bfun, jac = brusselator_jac)
        diffeq_sen_l2(f, b_u0, tspan, b_p, bt, solver; sensalg = alg, tols...)
    end
end
```


```julia
csavjp = map(csan) do n
    bfun, b_u0, b_p, brusselator_jac, brusselator_comp = makebrusselator!(PROBS, n)
    @time ts = map(adjoint_methods) do alg
        @info "Running $alg"
        f = SciMLSensitivity.alg_autodiff(alg) ? bfun :
            ODEFunction(bfun, jac = brusselator_jac)
        solver = Rodas5(autodiff = AutoFiniteDiff())
        @time diffeq_sen_l2(f, b_u0, tspan, b_p, bt, solver; sensalg = alg, tols...)
        t = @elapsed diffeq_sen_l2(f, b_u0, tspan, b_p, bt, solver; sensalg = alg, tols...)
        return t
    end
    @show n, ts
    ts
end
```

```
0.001845 seconds (7.77 k allocations: 601.648 KiB)
  0.028319 seconds (731.12 k allocations: 29.436 MiB)
  0.003355 seconds (3.72 k allocations: 304.711 KiB)
  0.385935 seconds (2.76 M allocations: 126.308 MiB, 68.87% compilation tim
e: <1% of which was recompilation)
  0.001303 seconds (7.92 k allocations: 505.797 KiB)
  0.019734 seconds (542.11 k allocations: 21.820 MiB)
  0.002415 seconds (4.28 k allocations: 289.703 KiB)
  0.000982 seconds (2.45 k allocations: 238.438 KiB)
  0.001245 seconds (6.26 k allocations: 498.234 KiB)
  0.020097 seconds (507.76 k allocations: 20.479 MiB)
  0.002358 seconds (4.82 k allocations: 351.016 KiB)
  0.001066 seconds (2.95 k allocations: 303.797 KiB)
  0.001335 seconds (7.05 k allocations: 554.156 KiB)
  0.022108 seconds (599.37 k allocations: 24.151 MiB)
  0.002691 seconds (4.96 k allocations: 363.625 KiB)
  0.001177 seconds (3.08 k allocations: 316.406 KiB)
  1.241302 seconds (8.88 M allocations: 393.814 MiB, 4.04% gc time, 69.12% 
compilation time: <1% of which was recompilation)
(n, ts) = (2, [0.001631654, 0.042665453, 0.003030327, 0.001115986, 0.001063
727, 0.035016674, 0.002134588, 0.000668658, 0.000991911, 0.018756713, 0.002
118637, 0.00076473, 0.001095298, 0.022183452, 0.002524257, 0.0008282])
  0.004278 seconds (11.05 k allocations: 1004.125 KiB)
  0.093466 seconds (2.55 M allocations: 106.424 MiB)
  0.010084 seconds (5.18 k allocations: 563.648 KiB)
  0.003108 seconds (2.83 k allocations: 481.008 KiB)
  0.002683 seconds (9.12 k allocations: 700.953 KiB)
  0.071232 seconds (1.56 M allocations: 65.225 MiB, 19.60% gc time)
  0.006003 seconds (7.07 k allocations: 534.281 KiB)
  0.001799 seconds (2.42 k allocations: 358.172 KiB)
  0.002859 seconds (7.27 k allocations: 691.484 KiB)
  0.058491 seconds (1.37 M allocations: 57.289 MiB, 13.92% gc time)
  0.005672 seconds (7.81 k allocations: 618.625 KiB)
  0.001894 seconds (3.12 k allocations: 446.562 KiB)
  0.003298 seconds (9.56 k allocations: 874.562 KiB)
  0.078905 seconds (1.95 M allocations: 81.629 MiB, 9.91% gc time)
  0.007905 seconds (8.17 k allocations: 675.703 KiB)
  0.002363 seconds (3.48 k allocations: 503.641 KiB)
  0.706552 seconds (15.03 M allocations: 638.008 MiB, 7.50% gc time)
(n, ts) = (3, [0.004103794, 0.108047003, 0.009750251, 0.002863159, 0.002320
662, 0.056560288, 0.005801342, 0.001577642, 0.002416843, 0.049917748, 0.005
489691, 0.001698591, 0.002784931, 0.077692034, 0.008134326, 0.0021725])
  0.009332 seconds (16.85 k allocations: 1.767 MiB)
  0.288069 seconds (7.58 M allocations: 304.288 MiB, 5.54% gc time)
  0.027807 seconds (7.17 k allocations: 1.049 MiB)
  0.007512 seconds (2.89 k allocations: 932.062 KiB)
  0.004386 seconds (11.41 k allocations: 1011.672 KiB)
  0.149459 seconds (3.97 M allocations: 159.384 MiB, 5.22% gc time)
  0.014665 seconds (11.01 k allocations: 865.328 KiB)
  0.003527 seconds (2.50 k allocations: 571.094 KiB)
  0.004645 seconds (9.34 k allocations: 1.076 MiB)
  0.132858 seconds (3.51 M allocations: 140.954 MiB, 5.74% gc time)
  0.013621 seconds (11.76 k allocations: 1.040 MiB)
  0.003792 seconds (3.21 k allocations: 774.406 KiB)
  0.005412 seconds (12.81 k allocations: 1.390 MiB)
  0.195683 seconds (5.07 M allocations: 203.633 MiB, 7.89% gc time)
  0.019142 seconds (12.31 k allocations: 1.167 MiB)
  0.004833 seconds (3.76 k allocations: 904.578 KiB)
  1.791652 seconds (40.46 M allocations: 1.605 GiB, 6.05% gc time)
(n, ts) = (4, [0.008721029, 0.294399444, 0.027583904, 0.007244569, 0.003991
049, 0.15789998, 0.014302215, 0.003327821, 0.004137848, 0.132723823, 0.0131
58356, 0.003574869, 0.004947364, 0.196030576, 0.01875546, 0.004799792])
  0.019268 seconds (23.88 k allocations: 3.024 MiB)
  0.682819 seconds (17.63 M allocations: 739.715 MiB, 7.66% gc time)
  0.063904 seconds (9.71 k allocations: 1.973 MiB)
  0.016687 seconds (2.90 k allocations: 1.718 MiB)
  0.008306 seconds (14.43 k allocations: 1.452 MiB)
  0.340616 seconds (8.68 M allocations: 363.899 MiB, 8.60% gc time)
  0.031460 seconds (16.08 k allocations: 1.352 MiB)
  0.007065 seconds (2.51 k allocations: 851.484 KiB)
  0.008336 seconds (11.82 k allocations: 1.752 MiB)
  0.289716 seconds (7.51 M allocations: 315.403 MiB, 7.64% gc time)
  0.029108 seconds (16.83 k allocations: 1.792 MiB)
  0.007336 seconds (3.22 k allocations: 1.276 MiB)
  0.009699 seconds (15.79 k allocations: 2.196 MiB)
  0.392488 seconds (10.23 M allocations: 429.553 MiB, 7.54% gc time)
  0.038288 seconds (17.45 k allocations: 2.018 MiB)
  0.009257 seconds (3.84 k allocations: 1.502 MiB)
  3.903602 seconds (88.38 M allocations: 3.654 GiB, 6.48% gc time)
(n, ts) = (5, [0.018768185, 0.675157219, 0.064062094, 0.016447954, 0.007904
29, 0.33502421, 0.030716967, 0.007401396, 0.008000212, 0.289632454, 0.02912
4275, 0.007286458, 0.009204837, 0.391482423, 0.037997972, 0.009121488])
  0.036043 seconds (32.51 k allocations: 5.009 MiB)
  1.528308 seconds (35.58 M allocations: 1.417 GiB, 16.51% gc time)
  0.130201 seconds (12.84 k allocations: 3.539 MiB)
  0.033104 seconds (3.01 k allocations: 3.254 MiB)
  0.014387 seconds (17.84 k allocations: 2.009 MiB)
  0.638764 seconds (16.54 M allocations: 673.918 MiB, 7.07% gc time)
  0.057949 seconds (22.27 k allocations: 1.952 MiB)
  0.012878 seconds (2.65 k allocations: 1.371 MiB)
  0.014724 seconds (14.84 k allocations: 2.851 MiB)
  0.556077 seconds (14.33 M allocations: 585.208 MiB, 8.19% gc time)
  0.059344 seconds (23.06 k allocations: 2.963 MiB)
  0.013940 seconds (3.40 k allocations: 2.386 MiB)
  0.017059 seconds (19.22 k allocations: 3.435 MiB)
  0.729915 seconds (18.74 M allocations: 765.022 MiB, 7.36% gc time)
  0.067412 seconds (23.75 k allocations: 3.311 MiB)
  0.016349 seconds (4.10 k allocations: 2.734 MiB)
  7.835959 seconds (170.75 M allocations: 6.857 GiB, 8.35% gc time)
(n, ts) = (6, [0.035862153, 1.520445136, 0.129456922, 0.032783742, 0.013795
623, 0.638852392, 0.057725946, 0.012798051, 0.014180863, 0.548607383, 0.062
21011, 0.01464344, 0.01743304, 0.71250373, 0.067146261, 0.016178171])
  0.067387 seconds (44.32 k allocations: 7.973 MiB, 10.73% gc time)
  2.635459 seconds (67.44 M allocations: 2.828 GiB, 7.35% gc time)
  0.254646 seconds (16.57 k allocations: 5.928 MiB, 2.80% gc time)
  0.058184 seconds (3.08 k allocations: 5.466 MiB)
  0.023287 seconds (21.87 k allocations: 2.699 MiB)
  1.137208 seconds (29.03 M allocations: 1.216 GiB, 7.29% gc time)
  0.104884 seconds (29.58 k allocations: 2.739 MiB)
  0.022397 seconds (2.65 k allocations: 1.805 MiB)
  0.023657 seconds (18.31 k allocations: 4.441 MiB)
  0.977333 seconds (25.12 M allocations: 1.055 GiB, 7.72% gc time)
  0.097190 seconds (30.37 k allocations: 4.686 MiB)
  0.023058 seconds (3.40 k allocations: 3.756 MiB)
  0.026610 seconds (24.02 k allocations: 5.329 MiB)
  1.271001 seconds (32.71 M allocations: 1.373 GiB, 7.58% gc time)
  0.121893 seconds (31.25 k allocations: 5.250 MiB)
  0.028292 seconds (4.32 k allocations: 4.344 MiB)
 13.736317 seconds (309.05 M allocations: 13.051 GiB, 6.72% gc time)
(n, ts) = (7, [0.058290627, 2.637389935, 0.247213535, 0.05822886, 0.0222271
52, 1.140953769, 0.103822247, 0.021866743, 0.022945379, 0.974678322, 0.1007
74345, 0.02290453, 0.025750247, 1.266602795, 0.118077862, 0.028065607])
  0.094686 seconds (56.48 k allocations: 12.104 MiB)
  4.446988 seconds (113.76 M allocations: 4.643 GiB, 7.35% gc time)
  0.441125 seconds (20.80 k allocations: 9.457 MiB)
  0.097193 seconds (3.10 k allocations: 8.818 MiB)
  0.041717 seconds (27.74 k allocations: 3.642 MiB, 13.44% gc time)
  2.194300 seconds (49.29 M allocations: 2.010 GiB, 14.25% gc time)
  0.176960 seconds (38.49 k allocations: 3.694 MiB)
  0.037162 seconds (3.14 k allocations: 2.405 MiB)
  0.036442 seconds (22.37 k allocations: 6.775 MiB)
  1.615221 seconds (41.36 M allocations: 1.691 GiB, 7.66% gc time)
  0.152440 seconds (38.82 k allocations: 7.118 MiB)
  0.037622 seconds (3.42 k allocations: 5.833 MiB)
  0.039887 seconds (29.68 k allocations: 8.027 MiB)
  2.122414 seconds (54.68 M allocations: 2.234 GiB, 7.59% gc time)
  0.214018 seconds (40.46 k allocations: 8.070 MiB)
  0.046747 seconds (5.04 k allocations: 6.775 MiB)
 23.361352 seconds (518.78 M allocations: 21.321 GiB, 7.35% gc time)
(n, ts) = (8, [0.100285259, 4.444566153, 0.444470311, 0.096548976, 0.035428
791, 1.939854333, 0.177008745, 0.03678889, 0.035847022, 1.612127917, 0.1530
86357, 0.037269421, 0.045340429, 2.127756831, 0.2159715, 0.045767238])
  0.181046 seconds (77.71 k allocations: 18.331 MiB, 3.51% gc time)
  7.575416 seconds (194.11 M allocations: 7.775 GiB, 7.52% gc time)
  0.727246 seconds (25.57 k allocations: 14.525 MiB, 1.08% gc time)
  0.167224 seconds (3.10 k allocations: 13.697 MiB)
  0.056099 seconds (33.18 k allocations: 4.799 MiB)
  3.023074 seconds (76.92 M allocations: 3.079 GiB, 7.32% gc time)
  0.278121 seconds (48.05 k allocations: 4.906 MiB)
  0.058871 seconds (3.14 k allocations: 3.241 MiB)
  0.065383 seconds (26.96 k allocations: 10.094 MiB, 11.15% gc time)
  2.527143 seconds (64.61 M allocations: 2.592 GiB, 7.56% gc time)
  0.248068 seconds (48.37 k allocations: 10.547 MiB)
  0.060186 seconds (3.42 k allocations: 8.885 MiB)
  0.062680 seconds (35.59 k allocations: 11.846 MiB)
  3.199167 seconds (82.58 M allocations: 3.312 GiB, 7.74% gc time)
  0.324991 seconds (50.12 k allocations: 11.834 MiB)
  0.071679 seconds (5.17 k allocations: 10.172 MiB)
 37.582186 seconds (837.17 M allocations: 33.758 GiB, 7.12% gc time)
(n, ts) = (9, [0.159975263, 7.884748685, 0.722109279, 0.170579463, 0.055664
057, 3.048942545, 0.278892994, 0.058496657, 0.057309084, 2.513876814, 0.251
190144, 0.066403198, 0.062406229, 3.203603574, 0.325944244, 0.077900367])
  0.226066 seconds (88.67 k allocations: 25.629 MiB)
 11.748701 seconds (283.94 M allocations: 11.217 GiB, 8.85% gc time)
  1.150690 seconds (30.92 k allocations: 21.346 MiB)
  0.260389 seconds (3.11 k allocations: 20.294 MiB)
  0.082403 seconds (39.26 k allocations: 6.163 MiB)
  4.929147 seconds (115.02 M allocations: 4.540 GiB, 10.48% gc time)
  0.479442 seconds (58.72 k allocations: 6.333 MiB)
  0.087271 seconds (3.14 k allocations: 4.219 MiB)
  0.087560 seconds (34.24 k allocations: 14.590 MiB)
  4.200372 seconds (107.31 M allocations: 4.244 GiB, 7.60% gc time)
  0.450473 seconds (59.06 k allocations: 15.028 MiB)
  0.100583 seconds (3.43 k allocations: 12.918 MiB, 6.00% gc time)
  0.093170 seconds (43.36 k allocations: 16.735 MiB)
  5.430182 seconds (131.30 M allocations: 5.192 GiB, 10.60% gc time)
  0.482248 seconds (60.95 k allocations: 16.717 MiB)
  0.110303 seconds (5.43 k allocations: 14.695 MiB)
 58.685874 seconds (1.28 G allocations: 50.729 GiB, 7.48% gc time)
(n, ts) = (10, [0.229786967, 11.131754944, 1.170937571, 0.25898757, 0.08167
073, 4.548374715, 0.467637457, 0.086778945, 0.094369643, 4.243757554, 0.503
319491, 0.094458641, 0.098656501, 5.131430132, 0.495764155, 0.109827316])
  0.483002 seconds (130.70 k allocations: 48.705 MiB, 1.81% gc time)
 24.579044 seconds (605.46 M allocations: 24.723 GiB, 9.12% gc time)
  2.306848 seconds (43.98 k allocations: 42.344 MiB, 0.36% gc time)
  0.522251 seconds (3.88 k allocations: 41.093 MiB, 0.65% gc time)
  0.154070 seconds (53.63 k allocations: 9.892 MiB, 2.07% gc time)
  9.595925 seconds (232.58 M allocations: 9.488 GiB, 9.62% gc time)
  0.882079 seconds (83.75 k allocations: 10.304 MiB)
  0.177050 seconds (3.58 k allocations: 7.791 MiB, 4.43% gc time)
  0.159728 seconds (46.26 k allocations: 27.769 MiB, 2.32% gc time)
  8.339699 seconds (202.92 M allocations: 8.297 GiB, 9.95% gc time)
  0.881163 seconds (84.56 k allocations: 28.632 MiB)
  0.179253 seconds (4.34 k allocations: 26.123 MiB, 1.87% gc time)
  0.222440 seconds (57.55 k allocations: 31.298 MiB, 20.44% gc time)
  9.925467 seconds (248.25 M allocations: 10.148 GiB, 8.09% gc time)
  0.970070 seconds (87.03 k allocations: 31.767 MiB, 0.90% gc time)
  0.227312 seconds (6.91 k allocations: 29.370 MiB, 1.46% gc time)
118.697956 seconds (2.58 G allocations: 105.970 GiB, 7.98% gc time)
(n, ts) = (12, [0.485659893, 24.355929964, 2.360567136, 0.521606199, 0.1500
94669, 9.297942116, 0.882750023, 0.172322737, 0.155052643, 8.052863018, 0.8
60060137, 0.204606371, 0.304274701, 10.107981656, 0.957322693, 0.20295248])
  1.215305 seconds (208.00 k allocations: 109.810 MiB, 0.97% gc time)
 71.338092 seconds (1.77 G allocations: 70.051 GiB, 8.54% gc time)
  8.021298 seconds (66.77 k allocations: 99.456 MiB, 0.09% gc time)
  1.480511 seconds (3.91 k allocations: 97.275 MiB)
  0.365063 seconds (79.55 k allocations: 18.627 MiB)
 22.767912 seconds (555.84 M allocations: 21.948 GiB, 9.20% gc time)
  2.112990 seconds (129.27 k allocations: 19.305 MiB)
  0.409466 seconds (3.58 k allocations: 14.931 MiB)
  0.468636 seconds (92.09 k allocations: 64.771 MiB, 0.70% gc time)
 21.817888 seconds (537.18 M allocations: 21.255 GiB, 9.34% gc time)
  2.108206 seconds (130.11 k allocations: 64.624 MiB, 0.42% gc time)
  0.480113 seconds (4.38 k allocations: 60.255 MiB, 1.27% gc time)
  0.664741 seconds (105.84 k allocations: 71.092 MiB, 26.37% gc time)
 24.921366 seconds (620.90 M allocations: 24.564 GiB, 8.75% gc time)
  2.452495 seconds (133.03 k allocations: 70.394 MiB, 0.34% gc time)
  0.527142 seconds (7.34 k allocations: 66.108 MiB)
322.450408 seconds (6.98 G allocations: 277.116 GiB, 7.91% gc time)
(n, ts) = (15, [1.385601915, 71.838884068, 7.406058223, 1.501455088, 0.3539
4714, 22.416060269, 2.24460316, 0.414894697, 0.475653266, 21.754192868, 2.1
59444904, 0.474336133, 0.485627047, 25.02910592, 2.801402939, 0.537497922])
  2.013591 seconds (248.17 k allocations: 173.700 MiB, 0.19% gc time)
 95.764518 seconds (2.34 G allocations: 96.002 GiB, 9.24% gc time)
 11.277533 seconds (84.77 k allocations: 161.634 MiB, 0.09% gc time)
  2.235999 seconds (3.92 k allocations: 158.595 MiB, 0.29% gc time)
  0.582510 seconds (100.04 k allocations: 27.206 MiB)
 37.622507 seconds (909.30 M allocations: 37.346 GiB, 9.48% gc time)
  3.521550 seconds (165.25 k allocations: 28.298 MiB, 0.26% gc time)
  0.672718 seconds (3.59 k allocations: 22.209 MiB)
  0.645538 seconds (89.86 k allocations: 101.694 MiB, 1.55% gc time)
 33.831487 seconds (822.71 M allocations: 33.865 GiB, 10.12% gc time)
  3.273682 seconds (166.09 k allocations: 103.419 MiB, 0.40% gc time)
  0.899753 seconds (4.39 k allocations: 97.333 MiB, 19.81% gc time)
  0.698400 seconds (105.49 k allocations: 110.599 MiB, 0.85% gc time)
 39.329107 seconds (945.20 M allocations: 38.901 GiB, 9.77% gc time)
  4.569936 seconds (169.42 k allocations: 111.798 MiB, 0.28% gc time)
  0.893452 seconds (7.72 k allocations: 105.712 MiB)
474.704326 seconds (10.03 G allocations: 414.577 GiB, 8.41% gc time)
(n, ts) = (17, [2.059031772, 96.245583218, 10.034930753, 2.407736583, 0.584
076833, 37.427810889, 3.872758407, 0.677768482, 0.681278299, 33.606066106, 
3.599989163, 0.736158281, 0.661627599, 39.0905255, 4.303568011, 0.862504102
])
12-element Vector{Vector{Float64}}:
 [0.001631654, 0.042665453, 0.003030327, 0.001115986, 0.001063727, 0.035016
674, 0.002134588, 0.000668658, 0.000991911, 0.018756713, 0.002118637, 0.000
76473, 0.001095298, 0.022183452, 0.002524257, 0.0008282]
 [0.004103794, 0.108047003, 0.009750251, 0.002863159, 0.002320662, 0.056560
288, 0.005801342, 0.001577642, 0.002416843, 0.049917748, 0.005489691, 0.001
698591, 0.002784931, 0.077692034, 0.008134326, 0.0021725]
 [0.008721029, 0.294399444, 0.027583904, 0.007244569, 0.003991049, 0.157899
98, 0.014302215, 0.003327821, 0.004137848, 0.132723823, 0.013158356, 0.0035
74869, 0.004947364, 0.196030576, 0.01875546, 0.004799792]
 [0.018768185, 0.675157219, 0.064062094, 0.016447954, 0.00790429, 0.3350242
1, 0.030716967, 0.007401396, 0.008000212, 0.289632454, 0.029124275, 0.00728
6458, 0.009204837, 0.391482423, 0.037997972, 0.009121488]
 [0.035862153, 1.520445136, 0.129456922, 0.032783742, 0.013795623, 0.638852
392, 0.057725946, 0.012798051, 0.014180863, 0.548607383, 0.06221011, 0.0146
4344, 0.01743304, 0.71250373, 0.067146261, 0.016178171]
 [0.058290627, 2.637389935, 0.247213535, 0.05822886, 0.022227152, 1.1409537
69, 0.103822247, 0.021866743, 0.022945379, 0.974678322, 0.100774345, 0.0229
0453, 0.025750247, 1.266602795, 0.118077862, 0.028065607]
 [0.100285259, 4.444566153, 0.444470311, 0.096548976, 0.035428791, 1.939854
333, 0.177008745, 0.03678889, 0.035847022, 1.612127917, 0.153086357, 0.0372
69421, 0.045340429, 2.127756831, 0.2159715, 0.045767238]
 [0.159975263, 7.884748685, 0.722109279, 0.170579463, 0.055664057, 3.048942
545, 0.278892994, 0.058496657, 0.057309084, 2.513876814, 0.251190144, 0.066
403198, 0.062406229, 3.203603574, 0.325944244, 0.077900367]
 [0.229786967, 11.131754944, 1.170937571, 0.25898757, 0.08167073, 4.5483747
15, 0.467637457, 0.086778945, 0.094369643, 4.243757554, 0.503319491, 0.0944
58641, 0.098656501, 5.131430132, 0.495764155, 0.109827316]
 [0.485659893, 24.355929964, 2.360567136, 0.521606199, 0.150094669, 9.29794
2116, 0.882750023, 0.172322737, 0.155052643, 8.052863018, 0.860060137, 0.20
4606371, 0.304274701, 10.107981656, 0.957322693, 0.20295248]
 [1.385601915, 71.838884068, 7.406058223, 1.501455088, 0.35394714, 22.41606
0269, 2.24460316, 0.414894697, 0.475653266, 21.754192868, 2.159444904, 0.47
4336133, 0.485627047, 25.02910592, 2.801402939, 0.537497922]
 [2.059031772, 96.245583218, 10.034930753, 2.407736583, 0.584076833, 37.427
810889, 3.872758407, 0.677768482, 0.681278299, 33.606066106, 3.599989163, 0
.736158281, 0.661627599, 39.0905255, 4.303568011, 0.862504102]
```



```julia
csacompare = [[csavjp[j][i] for j in eachindex(csavjp)] for i in eachindex(csavjp[1])]

plt_interp = plot(title = "Brusselator interpolating adjoint VJP scaling");
plot!(plt_interp, n_to_param.(csan), csadata_iq[2], lab = "AD-Jacobian",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
plot!(plt_interp, n_to_param.(csan), csacompare[1], lab = raw"EnzymeVJP",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
plot!(plt_interp, n_to_param.(csan), csacompare[2], lab = raw"ReverseDiffVJP",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
plot!(plt_interp, n_to_param.(csan), csacompare[3], lab = raw"Compiled ReverseDiffVJP",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
plot!(plt_interp, n_to_param.(csan), csacompare[4], lab = raw"MooncakeVJP",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
xaxis!(plt_interp, "Number of Parameters", :log10);
yaxis!(plt_interp, "Runtime (s)", :log10);
plot!(plt_interp, legend = :outertopleft, size = (1200, 600))
```

![](figures/BrussScaling_14_1.png)

```julia
plt2 = plot(title = "Brusselator quadrature adjoint VJP scaling");
plot!(plt2, n_to_param.(csan), csadata_iq[2 + 3], lab = "AD-Jacobian",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
plot!(plt2, n_to_param.(csan), csacompare[1 + 4], lab = raw"EnzymeVJP",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
plot!(plt2, n_to_param.(csan), csacompare[2 + 4], lab = raw"ReverseDiffVJP",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
plot!(plt2, n_to_param.(csan), csacompare[3 + 4], lab = raw"Compiled ReverseDiffVJP",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
plot!(plt2, n_to_param.(csan), csacompare[4 + 4], lab = raw"MooncakeVJP",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
xaxis!(plt2, "Number of Parameters", :log10);
yaxis!(plt2, "Runtime (s)", :log10);
plot!(plt2, legend = :outertopleft, size = (1200, 600))
```

![](figures/BrussScaling_15_1.png)

```julia
plt_gauss = plot(title = "Brusselator Gauss adjoint VJP scaling");
plot!(plt_gauss, n_to_param.(csan), csadata_g[1], lab = "AD-Jacobian",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
plot!(plt_gauss, n_to_param.(csan), csacompare[1 + 8], lab = raw"EnzymeVJP",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
plot!(plt_gauss, n_to_param.(csan), csacompare[2 + 8], lab = raw"ReverseDiffVJP",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
plot!(plt_gauss, n_to_param.(csan), csacompare[3 + 8], lab = raw"Compiled ReverseDiffVJP",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
plot!(plt_gauss, n_to_param.(csan), csacompare[4 + 8], lab = raw"MooncakeVJP",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
xaxis!(plt_gauss, "Number of Parameters", :log10);
yaxis!(plt_gauss, "Runtime (s)", :log10);
plot!(plt_gauss, legend = :outertopleft, size = (1200, 600))
```

![](figures/BrussScaling_16_1.png)

```julia
plt_gk = plot(title = "Brusselator GaussKronrod adjoint VJP scaling");
plot!(plt_gk, n_to_param.(csan), csadata_g[1 + 2], lab = "AD-Jacobian",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
plot!(plt_gk, n_to_param.(csan), csacompare[1 + 12], lab = raw"EnzymeVJP",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
plot!(plt_gk, n_to_param.(csan), csacompare[2 + 12], lab = raw"ReverseDiffVJP",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
plot!(plt_gk, n_to_param.(csan), csacompare[3 + 12], lab = raw"Compiled ReverseDiffVJP",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
plot!(plt_gk, n_to_param.(csan), csacompare[4 + 12], lab = raw"MooncakeVJP",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
xaxis!(plt_gk, "Number of Parameters", :log10);
yaxis!(plt_gk, "Runtime (s)", :log10);
plot!(plt_gk, legend = :outertopleft, size = (1200, 600))
```

![](figures/BrussScaling_17_1.png)



## SUNDIALS CVODES C Adjoint Benchmarks

`SundialsAdjoint` uses the SUNDIALS CVODES C adjoint interface
(`CVodeAdjInit`/`CVodeF`/`CVodeB`): the forward pass is re-integrated by CVODES
with checkpointing, and both the backward (adjoint) pass and the
parameter-gradient quadrature are integrated by CVODES itself. The
vector-Jacobian products inside the backward pass use the same `autojacvec`
machinery as the native Julia adjoints, so comparing against `GaussAdjoint`
with the same vjp choice measures the difference of the surrounding
ODE-integration and checkpointing machinery (CVODES in C vs the native Julia
adjoints). Note that `SundialsAdjoint` requires `CVODE_BDF`/`CVODE_Adams` as
the solver, while the native adjoint rows above use `Rodas5`, so the forward
solver differs as well.

```julia
using Sundials

sundials_configs = [
    ("CVODES Dense EnzymeVJP", CVODE_BDF(),
        SundialsAdjoint(autojacvec = EnzymeVJP())),
    ("CVODES Dense Compiled ReverseDiffVJP", CVODE_BDF(),
        SundialsAdjoint(autojacvec = ReverseDiffVJP(true))),
    ("CVODES GMRES EnzymeVJP", CVODE_BDF(linear_solver = :GMRES),
        SundialsAdjoint(autojacvec = EnzymeVJP())),
    ("CVODES GMRES Compiled ReverseDiffVJP", CVODE_BDF(linear_solver = :GMRES),
        SundialsAdjoint(autojacvec = ReverseDiffVJP(true))),
]
```

```
4-element Vector{Tuple{String, Sundials.CVODE_BDF{:Newton, LinearSolver, No
thing, Nothing} where LinearSolver, SciMLSensitivity.SundialsAdjoint{0, tru
e, Val{:central}}}}:
 ("CVODES Dense EnzymeVJP", Sundials.CVODE_BDF{:Newton, :Dense, Nothing, No
thing}(0, 0, 0, false, 10, 5, 7, 3, 10, nothing, nothing, 0), SciMLSensitiv
ity.SundialsAdjoint{0, true, Val{:central}, SciMLSensitivity.EnzymeVJP{Enzy
meCore.ReverseMode{false, false, false, EnzymeCore.FFIABI, false, false}}}(
SciMLSensitivity.EnzymeVJP{EnzymeCore.ReverseMode{false, false, false, Enzy
meCore.FFIABI, false, false}}(0, EnzymeCore.ReverseMode{false, false, false
, EnzymeCore.FFIABI, false, false}()), 150, :hermite, true))
 ("CVODES Dense Compiled ReverseDiffVJP", Sundials.CVODE_BDF{:Newton, :Dens
e, Nothing, Nothing}(0, 0, 0, false, 10, 5, 7, 3, 10, nothing, nothing, 0),
 SciMLSensitivity.SundialsAdjoint{0, true, Val{:central}, SciMLSensitivity.
ReverseDiffVJP{true}}(SciMLSensitivity.ReverseDiffVJP{true}(), 150, :hermit
e, true))
 ("CVODES GMRES EnzymeVJP", Sundials.CVODE_BDF{:Newton, :GMRES, Nothing, No
thing}(0, 0, 0, false, 10, 5, 7, 3, 10, nothing, nothing, 0), SciMLSensitiv
ity.SundialsAdjoint{0, true, Val{:central}, SciMLSensitivity.EnzymeVJP{Enzy
meCore.ReverseMode{false, false, false, EnzymeCore.FFIABI, false, false}}}(
SciMLSensitivity.EnzymeVJP{EnzymeCore.ReverseMode{false, false, false, Enzy
meCore.FFIABI, false, false}}(0, EnzymeCore.ReverseMode{false, false, false
, EnzymeCore.FFIABI, false, false}()), 150, :hermite, true))
 ("CVODES GMRES Compiled ReverseDiffVJP", Sundials.CVODE_BDF{:Newton, :GMRE
S, Nothing, Nothing}(0, 0, 0, false, 10, 5, 7, 3, 10, nothing, nothing, 0),
 SciMLSensitivity.SundialsAdjoint{0, true, Val{:central}, SciMLSensitivity.
ReverseDiffVJP{true}}(SciMLSensitivity.ReverseDiffVJP{true}(), 150, :hermit
e, true))
```





Check that the CVODES C adjoint returns the same gradient as the native
`GaussAdjoint` before timing it:

```julia
let n = first(csan)
    bfun, b_u0, b_p, brusselator_jac, brusselator_comp = makebrusselator!(PROBS, n)
    solver = Rodas5(autodiff = AutoFiniteDiff())
    gauss = GaussAdjoint(autodiff = true, autojacvec = EnzymeVJP())
    du0_ref, dp_ref = diffeq_sen_l2(
        bfun, b_u0, tspan, b_p, bt, solver; sensalg = gauss, tols...)
    for (name, alg, sensealg) in sundials_configs
        du0, dp = diffeq_sen_l2(
            bfun, b_u0, tspan, b_p, bt, alg; sensalg = sensealg, tols...)
        err_du0 = norm(du0 - du0_ref) / norm(du0_ref)
        err_dp = norm(vec(dp) - vec(dp_ref)) / norm(vec(dp_ref))
        @show name, err_du0, err_dp
    end
end
```

```
(name, err_du0, err_dp) = ("CVODES Dense EnzymeVJP", 1.5767826657845206e-6,
 1.1362604396382708e-5)
(name, err_du0, err_dp) = ("CVODES Dense Compiled ReverseDiffVJP", 1.576782
5386544338e-6, 1.1362604006569016e-5)
(name, err_du0, err_dp) = ("CVODES GMRES EnzymeVJP", 1.4695943169726981e-6,
 1.0806024553316587e-5)
(name, err_du0, err_dp) = ("CVODES GMRES Compiled ReverseDiffVJP", 1.469594
1893887484e-6, 1.080602434285408e-5)
```



```julia
csa_sundials = map(csan) do n
    bfun, b_u0, b_p, brusselator_jac, brusselator_comp = makebrusselator!(PROBS, n)
    @time ts = map(sundials_configs) do (name, alg, sensealg)
        @info "Running $name"
        @time diffeq_sen_l2(bfun, b_u0, tspan, b_p, bt, alg; sensalg = sensealg, tols...)
        t = @elapsed diffeq_sen_l2(
            bfun, b_u0, tspan, b_p, bt, alg; sensalg = sensealg, tols...)
        return t
    end
    @show n, ts
    ts
end
```

```
0.001020 seconds (7.28 k allocations: 319.312 KiB)
  0.001880 seconds (6.97 k allocations: 247.094 KiB)
  0.000985 seconds (9.43 k allocations: 405.562 KiB)
  0.002206 seconds (8.32 k allocations: 284.125 KiB)
  0.120563 seconds (514.70 k allocations: 25.257 MiB, 90.01% compilation ti
me)
(n, ts) = (2, [0.000710317, 0.001682671, 0.00081739, 0.002018087])
  0.001784 seconds (11.21 k allocations: 475.344 KiB)
  0.004769 seconds (12.46 k allocations: 453.969 KiB)
  0.002116 seconds (15.21 k allocations: 618.906 KiB)
  0.005797 seconds (15.56 k allocations: 538.469 KiB)
  0.028963 seconds (109.44 k allocations: 4.118 MiB)
(n, ts) = (3, [0.001741222, 0.004682871, 0.002077931, 0.005653251])
  0.003008 seconds (13.55 k allocations: 577.656 KiB)
  0.010054 seconds (17.89 k allocations: 671.438 KiB)
  0.002856 seconds (16.26 k allocations: 667.281 KiB)
  0.010381 seconds (20.04 k allocations: 728.656 KiB)
  0.052600 seconds (136.04 k allocations: 5.209 MiB)
(n, ts) = (4, [0.00289479, 0.010005977, 0.002803878, 0.010291959])
  0.005121 seconds (15.82 k allocations: 674.000 KiB)
  0.017837 seconds (24.53 k allocations: 962.938 KiB)
  0.004130 seconds (18.01 k allocations: 728.969 KiB)
  0.017321 seconds (26.79 k allocations: 1021.594 KiB)
  0.089104 seconds (170.85 k allocations: 6.659 MiB)
(n, ts) = (5, [0.005026113, 0.018368915, 0.004061664, 0.016940918])
  0.009251 seconds (19.61 k allocations: 842.484 KiB)
  0.033242 seconds (33.08 k allocations: 1.275 MiB)
  0.006597 seconds (21.76 k allocations: 869.672 KiB)
  0.029288 seconds (35.91 k allocations: 1.344 MiB)
  0.156721 seconds (221.27 k allocations: 8.626 MiB)
(n, ts) = (6, [0.009131488, 0.033058284, 0.006476132, 0.029376704])
  0.014121 seconds (22.45 k allocations: 964.422 KiB)
  0.053902 seconds (42.32 k allocations: 1.692 MiB)
  0.008203 seconds (22.60 k allocations: 907.047 KiB)
  0.042233 seconds (44.08 k allocations: 1.731 MiB)
  0.237739 seconds (263.46 k allocations: 10.545 MiB)
(n, ts) = (7, [0.013923497, 0.054482385, 0.008008578, 0.042572708])
  0.024094 seconds (28.34 k allocations: 1.193 MiB)
  0.090094 seconds (54.51 k allocations: 2.163 MiB)
  0.013059 seconds (35.38 k allocations: 1.257 MiB)
  0.066731 seconds (64.20 k allocations: 2.399 MiB)
  0.394399 seconds (365.41 k allocations: 14.068 MiB)
(n, ts) = (8, [0.02381194, 0.095669436, 0.013000015, 0.0675031])
  0.038909 seconds (34.60 k allocations: 1.443 MiB)
  0.138625 seconds (68.48 k allocations: 2.699 MiB)
  0.017372 seconds (36.66 k allocations: 1.325 MiB)
  0.085142 seconds (74.45 k allocations: 2.834 MiB)
  0.561756 seconds (428.94 k allocations: 16.644 MiB)
(n, ts) = (9, [0.041075779, 0.136754133, 0.017143434, 0.086175401])
  0.059041 seconds (39.46 k allocations: 1.668 MiB)
  0.201554 seconds (81.91 k allocations: 3.240 MiB)
  0.021073 seconds (32.61 k allocations: 1.296 MiB)
  0.115282 seconds (79.65 k allocations: 3.164 MiB)
  0.791838 seconds (467.81 k allocations: 18.777 MiB)
(n, ts) = (10, [0.058886306, 0.197732139, 0.020859319, 0.116751239])
  0.135572 seconds (53.48 k allocations: 2.261 MiB)
  0.410688 seconds (115.78 k allocations: 4.666 MiB)
  0.043844 seconds (50.52 k allocations: 1.957 MiB)
  0.259724 seconds (119.00 k allocations: 4.729 MiB)
  1.702669 seconds (678.10 k allocations: 27.269 MiB)
(n, ts) = (12, [0.135343428, 0.413094303, 0.043799716, 0.259850625])
  0.414580 seconds (78.77 k allocations: 3.339 MiB)
  1.067982 seconds (177.69 k allocations: 7.100 MiB)
  0.079183 seconds (61.42 k allocations: 2.428 MiB)
  0.505646 seconds (172.20 k allocations: 6.918 MiB)
  4.121596 seconds (980.73 k allocations: 39.612 MiB)
(n, ts) = (15, [0.412724017, 1.058848643, 0.078938647, 0.502901872])
  0.737772 seconds (98.57 k allocations: 4.185 MiB)
  1.822241 seconds (226.44 k allocations: 9.223 MiB, 0.96% gc time)
  0.101142 seconds (61.78 k allocations: 2.495 MiB)
  0.782017 seconds (207.07 k allocations: 8.658 MiB)
  6.986894 seconds (1.19 M allocations: 49.164 MiB, 0.25% gc time)
(n, ts) = (17, [0.737965017, 1.952405615, 0.101308022, 0.751189961])
12-element Vector{Vector{Float64}}:
 [0.000710317, 0.001682671, 0.00081739, 0.002018087]
 [0.001741222, 0.004682871, 0.002077931, 0.005653251]
 [0.00289479, 0.010005977, 0.002803878, 0.010291959]
 [0.005026113, 0.018368915, 0.004061664, 0.016940918]
 [0.009131488, 0.033058284, 0.006476132, 0.029376704]
 [0.013923497, 0.054482385, 0.008008578, 0.042572708]
 [0.02381194, 0.095669436, 0.013000015, 0.0675031]
 [0.041075779, 0.136754133, 0.017143434, 0.086175401]
 [0.058886306, 0.197732139, 0.020859319, 0.116751239]
 [0.135343428, 0.413094303, 0.043799716, 0.259850625]
 [0.412724017, 1.058848643, 0.078938647, 0.502901872]
 [0.737965017, 1.952405615, 0.101308022, 0.751189961]
```



```julia
csadata_sundials = [[csa_sundials[j][i] for j in eachindex(csa_sundials)]
                    for i in eachindex(csa_sundials[1])]

plt_sundials = plot(title = "Brusselator CVODES C adjoint vs native adjoints");
plot!(plt_sundials, n_to_param.(csan), csadata_g[2],
    lab = raw"GaussAdjoint EnzymeVJP (Rodas5)",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
plot!(plt_sundials, n_to_param.(csan), csacompare[3 + 8],
    lab = raw"GaussAdjoint Compiled ReverseDiffVJP (Rodas5)",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
plot!(plt_sundials, n_to_param.(csan), csacompare[1],
    lab = raw"InterpolatingAdjoint EnzymeVJP (Rodas5)",
    lw = lw, marksize = ms, linestyle = :auto, marker = :auto);
for (i, (name, _, _)) in enumerate(sundials_configs)
    plot!(plt_sundials, n_to_param.(csan), csadata_sundials[i], lab = name,
        lw = lw, marksize = ms, linestyle = :auto, marker = :auto)
end
xaxis!(plt_sundials, "Number of Parameters", :log10);
yaxis!(plt_sundials, "Runtime (s)", :log10);
plot!(plt_sundials, legend = :outertopleft, size = (1200, 600))
```

![](figures/BrussScaling_21_1.png)



### Same-solver adjoint comparison

The plot above conflates the forward solver choice with the adjoint method. To
isolate the adjoint machinery itself, compare the CVODES C adjoint against the
native `GaussAdjoint` with the **same** ODE solver: `CVODE_BDF` with dense and
GMRES linear solvers, using `EnzymeVJP` for both adjoints. `FBDF` (the native
Julia fixed-leading-coefficient BDF analogue of CVODE) with `GaussAdjoint` is
included as the all-Julia BDF counterpart, with dense LU and matrix-free
`KrylovJL_GMRES` linear solvers.

`GaussAdjoint` with a Sundials solver currently requires a dense forward
solution (with `saveat` the checkpointing path errors on the interpolation
type), so the `GaussAdjoint` rows use `dense = true` forward solves while the
`SundialsAdjoint` rows use the `saveat` forward solve plus the internal
checkpointed `CVodeF` re-integration; each method is measured in its natural
mode of use.

```julia
using LinearSolve

function diffeq_sen_l2_dense(df, u0, tspan, p, t, alg;
        abstol = 1e-5, reltol = 1e-7, sensalg, kwargs...)
    prob = ODEProblem{true, SciMLBase.FullSpecialize}(df, u0, tspan, p)
    sol = solve(prob, alg, abstol = abstol, reltol = reltol, dense = true; kwargs...)
    dg(out, u, p, t, i) = (out.=u .- 1.0)
    adjoint_sensitivities(sol, alg; t, abstol = abstol, dgdu_discrete = dg,
        reltol = reltol, sensealg = sensalg)
end

gauss_enz = GaussAdjoint(autodiff = true, autojacvec = EnzymeVJP())
sundials_enz = SundialsAdjoint(autojacvec = EnzymeVJP())

same_solver_configs = [
    ("CVODE_BDF Dense + SundialsAdjoint", CVODE_BDF(), sundials_enz, false),
    ("CVODE_BDF Dense + GaussAdjoint", CVODE_BDF(), gauss_enz, true),
    ("CVODE_BDF GMRES + SundialsAdjoint",
        CVODE_BDF(linear_solver = :GMRES), sundials_enz, false),
    ("CVODE_BDF GMRES + GaussAdjoint",
        CVODE_BDF(linear_solver = :GMRES), gauss_enz, true),
    ("FBDF + GaussAdjoint", FBDF(autodiff = AutoFiniteDiff()), gauss_enz, true),
    ("FBDF GMRES + GaussAdjoint",
        FBDF(linsolve = KrylovJL_GMRES(), autodiff = AutoFiniteDiff()), gauss_enz, true),
]

function run_same_solver(bfun, b_u0, b_p, alg, sensealg, dense_forward)
    return dense_forward ?
        diffeq_sen_l2_dense(bfun, b_u0, tspan, b_p, bt, alg; sensalg = sensealg, tols...) :
        diffeq_sen_l2(bfun, b_u0, tspan, b_p, bt, alg; sensalg = sensealg, tols...)
end
```

```
run_same_solver (generic function with 1 method)
```



```julia
let n = first(csan)
    bfun, b_u0, b_p, brusselator_jac, brusselator_comp = makebrusselator!(PROBS, n)
    solver = Rodas5(autodiff = AutoFiniteDiff())
    du0_ref, dp_ref = diffeq_sen_l2(
        bfun, b_u0, tspan, b_p, bt, solver; sensalg = gauss_enz, tols...)
    for (name, alg, sensealg, dense_forward) in same_solver_configs
        du0, dp = run_same_solver(bfun, b_u0, b_p, alg, sensealg, dense_forward)
        err_du0 = norm(du0 - du0_ref) / norm(du0_ref)
        err_dp = norm(vec(dp) - vec(dp_ref)) / norm(vec(dp_ref))
        @show name, err_du0, err_dp
    end
end
```

```
(name, err_du0, err_dp) = ("CVODE_BDF Dense + SundialsAdjoint", 1.576782665
7845206e-6, 1.1362604396382708e-5)
(name, err_du0, err_dp) = ("CVODE_BDF Dense + GaussAdjoint", 1.572622846635
5371e-6, 1.8830376703428875e-5)
(name, err_du0, err_dp) = ("CVODE_BDF GMRES + SundialsAdjoint", 1.469594316
9726981e-6, 1.0806024553316587e-5)
(name, err_du0, err_dp) = ("CVODE_BDF GMRES + GaussAdjoint", 1.579360183856
7793e-6, 1.889217786369342e-5)
(name, err_du0, err_dp) = ("FBDF + GaussAdjoint", 4.1614476199704013e-7, 2.
3283527894412927e-5)
(name, err_du0, err_dp) = ("FBDF GMRES + GaussAdjoint", 9.610705564324073e-
7, 2.3875947960802328e-5)
```



```julia
csa_same_solver = map(csan) do n
    bfun, b_u0, b_p, brusselator_jac, brusselator_comp = makebrusselator!(PROBS, n)
    @time ts = map(same_solver_configs) do (name, alg, sensealg, dense_forward)
        @info "Running $name"
        @time run_same_solver(bfun, b_u0, b_p, alg, sensealg, dense_forward)
        t = @elapsed run_same_solver(bfun, b_u0, b_p, alg, sensealg, dense_forward)
        return t
    end
    @show n, ts
    ts
end
```

```
0.000986 seconds (7.28 k allocations: 319.312 KiB)
  0.001191 seconds (7.57 k allocations: 431.719 KiB)
  0.000913 seconds (9.43 k allocations: 405.562 KiB)
  0.001227 seconds (9.23 k allocations: 500.547 KiB)
  0.000974 seconds (4.20 k allocations: 340.203 KiB)
  0.002620 seconds (12.29 k allocations: 859.484 KiB)
  0.149941 seconds (777.18 k allocations: 39.436 MiB, 89.43% compilation ti
me)
(n, ts) = (2, [0.000771073, 0.000992332, 0.000836527, 0.001255582, 0.000782
384, 0.002412085])
  0.002047 seconds (11.21 k allocations: 475.344 KiB)
  0.002466 seconds (11.08 k allocations: 622.289 KiB)
  0.002450 seconds (15.21 k allocations: 618.906 KiB)
  0.003004 seconds (14.04 k allocations: 738.133 KiB)
  0.001950 seconds (5.87 k allocations: 528.719 KiB)
  0.006178 seconds (17.58 k allocations: 1.310 MiB)
  0.036386 seconds (150.79 k allocations: 8.512 MiB)
(n, ts) = (3, [0.001928527, 0.002523065, 0.002335219, 0.002923745, 0.001933
888, 0.006155565])
  0.003234 seconds (13.55 k allocations: 577.656 KiB)
  0.003580 seconds (12.58 k allocations: 719.195 KiB)
  0.003293 seconds (16.26 k allocations: 667.281 KiB)
  0.003596 seconds (14.59 k allocations: 798.555 KiB)
  0.002439 seconds (5.96 k allocations: 656.812 KiB)
  0.008483 seconds (19.81 k allocations: 1.638 MiB)
  0.049192 seconds (166.31 k allocations: 10.019 MiB)
(n, ts) = (4, [0.003192915, 0.003592974, 0.003223573, 0.003555533, 0.002376
727, 0.008150337])
  0.005494 seconds (15.82 k allocations: 674.000 KiB)
  0.005503 seconds (14.86 k allocations: 878.914 KiB)
  0.004261 seconds (18.01 k allocations: 728.969 KiB)
  0.004770 seconds (15.91 k allocations: 905.945 KiB)
  0.003581 seconds (6.06 k allocations: 873.594 KiB)
  0.011897 seconds (21.37 k allocations: 2.023 MiB)
  0.072273 seconds (184.90 k allocations: 12.042 MiB)
(n, ts) = (5, [0.005343885, 0.00692363, 0.004197049, 0.004635851, 0.0035539
7, 0.011679048])
  0.009357 seconds (19.61 k allocations: 842.484 KiB)
  0.008925 seconds (17.34 k allocations: 1.014 MiB)
  0.006611 seconds (21.76 k allocations: 869.672 KiB)
  0.006796 seconds (18.20 k allocations: 1.056 MiB)
  0.005411 seconds (6.28 k allocations: 1.170 MiB)
  0.017925 seconds (23.74 k allocations: 2.472 MiB)
  0.110171 seconds (214.68 k allocations: 14.832 MiB)
(n, ts) = (6, [0.009020177, 0.00894833, 0.00655928, 0.006823891, 0.00546530
4, 0.017885829])
  0.014150 seconds (22.45 k allocations: 964.422 KiB)
  0.013859 seconds (20.43 k allocations: 1.205 MiB)
  0.007910 seconds (22.60 k allocations: 907.047 KiB)
  0.008637 seconds (19.19 k allocations: 1.184 MiB)
  0.009358 seconds (6.69 k allocations: 1.632 MiB)
  0.023635 seconds (25.23 k allocations: 2.881 MiB)
  0.155711 seconds (234.01 k allocations: 17.523 MiB)
(n, ts) = (7, [0.014000443, 0.014049374, 0.007805123, 0.008951346, 0.009305
568, 0.023615117])
  0.023691 seconds (28.34 k allocations: 1.193 MiB)
  0.022468 seconds (24.21 k allocations: 1.466 MiB)
  0.012838 seconds (35.38 k allocations: 1.257 MiB)
  0.011485 seconds (23.20 k allocations: 1.532 MiB)
  0.012846 seconds (6.53 k allocations: 2.099 MiB)
  0.032276 seconds (27.65 k allocations: 3.521 MiB)
  0.232310 seconds (291.43 k allocations: 22.199 MiB)
(n, ts) = (8, [0.023858448, 0.022099022, 0.012763375, 0.011533613, 0.012859
047, 0.033138146])
  0.039079 seconds (34.60 k allocations: 1.443 MiB)
  0.035457 seconds (29.32 k allocations: 1.767 MiB)
  0.017593 seconds (36.66 k allocations: 1.325 MiB)
  0.015687 seconds (24.51 k allocations: 1.756 MiB)
  0.023984 seconds (6.75 k allocations: 2.812 MiB)
  0.043451 seconds (28.99 k allocations: 4.115 MiB)
  0.350670 seconds (322.50 k allocations: 26.499 MiB)
(n, ts) = (9, [0.03882451, 0.035464967, 0.017355914, 0.015864717, 0.0239970
89, 0.04343856])
  0.059598 seconds (39.46 k allocations: 1.668 MiB)
  0.053628 seconds (32.80 k allocations: 1.979 MiB)
  0.021677 seconds (32.61 k allocations: 1.296 MiB)
  0.019662 seconds (24.71 k allocations: 1.836 MiB)
  0.033621 seconds (6.90 k allocations: 3.714 MiB)
  0.056558 seconds (31.60 k allocations: 4.678 MiB)
  0.489438 seconds (337.00 k allocations: 30.407 MiB)
(n, ts) = (10, [0.059165296, 0.053586927, 0.021286769, 0.019649825, 0.03351
4701, 0.056777168])
  0.136788 seconds (53.48 k allocations: 2.261 MiB)
  0.117704 seconds (44.00 k allocations: 2.711 MiB)
  0.044117 seconds (50.52 k allocations: 1.957 MiB)
  0.043733 seconds (38.96 k allocations: 2.897 MiB)
  0.042552 seconds (8.14 k allocations: 6.319 MiB)
  0.119348 seconds (37.24 k allocations: 6.043 MiB, 20.61% gc time)
  0.976529 seconds (465.50 k allocations: 44.439 MiB, 2.52% gc time)
(n, ts) = (12, [0.134412923, 0.118489543, 0.044020536, 0.044387451, 0.04234
3225, 0.087900262])
  0.414846 seconds (78.77 k allocations: 3.339 MiB)
  0.355830 seconds (63.87 k allocations: 4.032 MiB)
  0.078404 seconds (61.42 k allocations: 2.428 MiB)
  0.077116 seconds (48.44 k allocations: 4.223 MiB)
  0.127618 seconds (9.11 k allocations: 13.119 MiB)
  0.158250 seconds (43.74 k allocations: 8.799 MiB)
  2.461525 seconds (611.54 k allocations: 71.945 MiB)
(n, ts) = (15, [0.412948254, 0.355708769, 0.077896941, 0.077294057, 0.13955
9594, 0.184967554])
  0.824709 seconds (98.57 k allocations: 4.185 MiB)
  0.643584 seconds (79.33 k allocations: 4.987 MiB)
  0.102189 seconds (61.78 k allocations: 2.495 MiB)
  0.097333 seconds (48.09 k allocations: 4.933 MiB)
  0.203572 seconds (9.85 k allocations: 20.181 MiB, 8.77% gc time)
  0.220123 seconds (47.57 k allocations: 11.249 MiB)
  4.085770 seconds (691.21 k allocations: 96.123 MiB, 0.59% gc time)
(n, ts) = (17, [0.743432095, 0.645416725, 0.101704944, 0.099057163, 0.17903
8769, 0.224428641])
12-element Vector{Vector{Float64}}:
 [0.000771073, 0.000992332, 0.000836527, 0.001255582, 0.000782384, 0.002412
085]
 [0.001928527, 0.002523065, 0.002335219, 0.002923745, 0.001933888, 0.006155
565]
 [0.003192915, 0.003592974, 0.003223573, 0.003555533, 0.002376727, 0.008150
337]
 [0.005343885, 0.00692363, 0.004197049, 0.004635851, 0.00355397, 0.01167904
8]
 [0.009020177, 0.00894833, 0.00655928, 0.006823891, 0.005465304, 0.01788582
9]
 [0.014000443, 0.014049374, 0.007805123, 0.008951346, 0.009305568, 0.023615
117]
 [0.023858448, 0.022099022, 0.012763375, 0.011533613, 0.012859047, 0.033138
146]
 [0.03882451, 0.035464967, 0.017355914, 0.015864717, 0.023997089, 0.0434385
6]
 [0.059165296, 0.053586927, 0.021286769, 0.019649825, 0.033514701, 0.056777
168]
 [0.134412923, 0.118489543, 0.044020536, 0.044387451, 0.042343225, 0.087900
262]
 [0.412948254, 0.355708769, 0.077896941, 0.077294057, 0.139559594, 0.184967
554]
 [0.743432095, 0.645416725, 0.101704944, 0.099057163, 0.179038769, 0.224428
641]
```



```julia
csadata_same_solver = [[csa_same_solver[j][i] for j in eachindex(csa_same_solver)]
                       for i in eachindex(csa_same_solver[1])]

plt_same = plot(title = "Brusselator same-solver adjoint comparison (EnzymeVJP)");
for (i, (name, _, _, _)) in enumerate(same_solver_configs)
    plot!(plt_same, n_to_param.(csan), csadata_same_solver[i], lab = name,
        lw = lw, marksize = ms, linestyle = :auto, marker = :auto)
end
xaxis!(plt_same, "Number of Parameters", :log10);
yaxis!(plt_same, "Runtime (s)", :log10);
plot!(plt_same, legend = :outertopleft, size = (1200, 600))
```

![](figures/BrussScaling_25_1.png)



### Gradient accuracy scaling

The Brusselator's stiffness grows with grid refinement because the diffusion rate scales as `1/dx^2 ∝ N^2`. This measures gradient accuracy at the benchmark tolerances against a tight (`abstol = reltol = 1e-12`) reference. The reference is computed with both the CVODES C adjoint and the native `GaussAdjoint`. Their printed `agreement` is the relative difference between the two.

```julia
accuracy_configs = vcat(
    same_solver_configs,
    [("Rodas5 + GaussAdjoint", Rodas5(autodiff = AutoFiniteDiff()), gauss_enz, false)],
)

relerr(a, b) = norm(vec(a) .- vec(b)) / norm(vec(b))

csa_accuracy = map(csan) do n
    bfun, b_u0, b_p, brusselator_jac, brusselator_comp = makebrusselator!(PROBS, n)
    prob = ODEProblem{true, SciMLBase.FullSpecialize}(bfun, b_u0, tspan, b_p)
    dg(out, u, p, t, i) = (out .= u .- 1.0)

    ref_sol = solve(prob, CVODE_BDF(linear_solver = :GMRES),
        abstol = 1e-12, reltol = 1e-12, dense = true)
    du0_ref, dp_ref = adjoint_sensitivities(
        ref_sol, CVODE_BDF(linear_solver = :GMRES); t = collect(bt),
        dgdu_discrete = dg, abstol = 1e-12, reltol = 1e-12, sensealg = gauss_enz)

    ref_sol2 = solve(prob, CVODE_BDF(linear_solver = :GMRES),
        abstol = 1e-12, reltol = 1e-12, saveat = bt)
    du0_ref2, dp_ref2 = adjoint_sensitivities(
        ref_sol2, CVODE_BDF(linear_solver = :GMRES); t = collect(bt),
        dgdu_discrete = dg, abstol = 1e-12, reltol = 1e-12,
        sensealg = SundialsAdjoint(autojacvec = EnzymeVJP()))
    agreement = max(relerr(dp_ref2, dp_ref), relerr(du0_ref2, du0_ref))

    errs = map(accuracy_configs) do (name, alg, sensealg, dense_forward)
        du0, dp = run_same_solver(bfun, b_u0, b_p, alg, sensealg, dense_forward)
        relerr(dp, dp_ref)
    end
    @show n, agreement, errs
    errs
end
```

```
(n, agreement, errs) = (2, 2.1963974702304678e-11, [1.1360036542730342e-5, 
1.8833104332738728e-5, 1.0803476551076878e-5, 1.8894905218340053e-5, 2.3286
30557159915e-5, 2.387872549091141e-5, 2.777779539230798e-9])
(n, agreement, errs) = (3, 3.010588434012082e-10, [0.00028737837337994515, 
2.80086857116937e-5, 0.00023912428713242524, 3.714568563653635e-5, 0.001505
4790948712319, 0.001480416448831113, 4.121495637610553e-5])
(n, agreement, errs) = (4, 1.947292936038399e-10, [0.0001687926610456094, 1
.874971527376774e-5, 0.00015883934120616695, 3.691915020869242e-5, 0.001018
098652800611, 0.0010587913420648464, 1.581341556396604e-5])
(n, agreement, errs) = (5, 1.1458770411972532e-10, [0.0001286144761912013, 
2.1358797849170186e-5, 0.0001396832080491769, 1.557457662926764e-5, 0.00077
82200024643233, 0.000797952503127409, 1.1333797270547702e-5])
(n, agreement, errs) = (6, 1.1084599668766109e-10, [0.00010956844524867612,
 2.0269472136113163e-5, 0.00010943230107359006, 2.3143298643346274e-5, 0.00
06166055369487624, 0.0006496247936908917, 7.981035303971283e-6])
(n, agreement, errs) = (7, 9.654055405509207e-11, [9.417453384377894e-5, 1.
687308097167604e-5, 9.234561714067367e-5, 1.3570524356883152e-5, 0.00053707
1254187425, 0.0005447216636618145, 5.0742137320608575e-6])
(n, agreement, errs) = (8, 9.794632556352656e-11, [8.831634072154492e-5, 1.
6851933957859684e-5, 8.557186511651593e-5, 9.322418419792044e-6, 0.00055795
04032763557, 0.0005556370086233713, 3.526771031654016e-6])
(n, agreement, errs) = (9, 8.892003424263953e-11, [8.565053270513868e-5, 1.
462096461377351e-5, 8.083127239464406e-5, 4.795229093526824e-6, 0.000464143
9221752157, 0.00046110847905457027, 2.96989515695419e-6])
(n, agreement, errs) = (10, 9.066173619606881e-11, [7.682476620291043e-5, 1
.8437614241217117e-5, 8.89644356071134e-5, 3.104678797113946e-5, 0.00047806
827144690847, 0.0004783618484296187, 2.7975869483769858e-6])
(n, agreement, errs) = (12, 7.67140688387645e-11, [7.411141828954412e-5, 2.
2215058788081397e-5, 6.526502659179764e-5, 1.2430558885657634e-5, 0.0004238
7593939126935, 0.00042744902379589304, 2.7325126274285934e-6])
(n, agreement, errs) = (15, 6.721550799574158e-11, [7.380143188028388e-5, 9
.487618540479116e-6, 9.757134118760023e-5, 4.2975043005992174e-5, 0.0004413
870321079248, 0.0004439265445207571, 0.00014212563599806275])
(n, agreement, errs) = (17, 7.560204826518651e-11, [6.830653284894401e-5, 1
.078711592733828e-5, 0.00011159410457927283, 7.272612520132917e-5, 0.000414
3268714971414, 0.00041593686806631555, 3.899030865024135e-6])
12-element Vector{Vector{Float64}}:
 [1.1360036542730342e-5, 1.8833104332738728e-5, 1.0803476551076878e-5, 1.88
94905218340053e-5, 2.328630557159915e-5, 2.387872549091141e-5, 2.7777795392
30798e-9]
 [0.00028737837337994515, 2.80086857116937e-5, 0.00023912428713242524, 3.71
4568563653635e-5, 0.0015054790948712319, 0.001480416448831113, 4.1214956376
10553e-5]
 [0.0001687926610456094, 1.874971527376774e-5, 0.00015883934120616695, 3.69
1915020869242e-5, 0.001018098652800611, 0.0010587913420648464, 1.5813415563
96604e-5]
 [0.0001286144761912013, 2.1358797849170186e-5, 0.0001396832080491769, 1.55
7457662926764e-5, 0.0007782200024643233, 0.000797952503127409, 1.1333797270
547702e-5]
 [0.00010956844524867612, 2.0269472136113163e-5, 0.00010943230107359006, 2.
3143298643346274e-5, 0.0006166055369487624, 0.0006496247936908917, 7.981035
303971283e-6]
 [9.417453384377894e-5, 1.687308097167604e-5, 9.234561714067367e-5, 1.35705
24356883152e-5, 0.000537071254187425, 0.0005447216636618145, 5.074213732060
8575e-6]
 [8.831634072154492e-5, 1.6851933957859684e-5, 8.557186511651593e-5, 9.3224
18419792044e-6, 0.0005579504032763557, 0.0005556370086233713, 3.52677103165
4016e-6]
 [8.565053270513868e-5, 1.462096461377351e-5, 8.083127239464406e-5, 4.79522
9093526824e-6, 0.0004641439221752157, 0.00046110847905457027, 2.96989515695
419e-6]
 [7.682476620291043e-5, 1.8437614241217117e-5, 8.89644356071134e-5, 3.10467
8797113946e-5, 0.00047806827144690847, 0.0004783618484296187, 2.79758694837
69858e-6]
 [7.411141828954412e-5, 2.2215058788081397e-5, 6.526502659179764e-5, 1.2430
558885657634e-5, 0.00042387593939126935, 0.00042744902379589304, 2.73251262
74285934e-6]
 [7.380143188028388e-5, 9.487618540479116e-6, 9.757134118760023e-5, 4.29750
43005992174e-5, 0.0004413870321079248, 0.0004439265445207571, 0.00014212563
599806275]
 [6.830653284894401e-5, 1.078711592733828e-5, 0.00011159410457927283, 7.272
612520132917e-5, 0.0004143268714971414, 0.00041593686806631555, 3.899030865
024135e-6]
```



```julia
csadata_accuracy = [[csa_accuracy[j][i] for j in eachindex(csa_accuracy)]
                    for i in eachindex(csa_accuracy[1])]

plt_acc = plot(title = "Brusselator adjoint gradient accuracy scaling");
for (i, (name, _, _, _)) in enumerate(accuracy_configs)
    plot!(plt_acc, n_to_param.(csan), csadata_accuracy[i], lab = name,
        lw = lw, marksize = ms, linestyle = :auto, marker = :auto)
end
xaxis!(plt_acc, "Number of Parameters", :log10);
yaxis!(plt_acc, "Relative L2 error of dG/dp", :log10);
plot!(plt_acc, legend = :outertopleft, size = (1200, 600))
```

![](figures/BrussScaling_27_1.png)



## Change in Resident Memory

Each configuration runs in a separate subprocess. After loading packages and building
the problem, the subprocess runs garbage collection twice and samples its resident set
size (RSS) from `/proc/self/statm`. It then sets up the sensitivity method, runs one
warm-up call and one timed call, and samples RSS again after two more garbage collections.

The plot shows the signed change in process RSS (final minus baseline) in MiB. This
change can include memory retained by JIT compilation and the allocator. Peak RSS and
solver allocation counts require separate measurements.

```julia
const CHILD_PREAMBLE = raw"""
using OrdinaryDiffEq, OrdinaryDiffEqRosenbrock, ReverseDiff, ForwardDiff, FiniteDiff,
      SciMLSensitivity
using LinearAlgebra, Mooncake

function get_rss_mib()
    statm = read("/proc/self/statm", String)
    resident_pages = parse(Int, split(statm)[2])
    return resident_pages * 4096 / (1024^2)
end

function makebrusselator(N = 8)
    xyd_brusselator = range(0, stop = 1, length = N)
    function limit(a, N)
        if a == N+1
            return 1
        elseif a == 0
            return N
        else
            return a
        end
    end
    brusselator_f(x, y, t) = ifelse(
        (((x-0.3)^2 + (y-0.6)^2) <= 0.1^2) &&
        (t >= 1.1), 5.0, 0.0)
    brusselator_2d_loop = let N=N, xyd=xyd_brusselator, dx=step(xyd_brusselator)
        function brusselator_2d_loop(du, u, p, t)
            @inbounds begin
                ii1 = N^2
                ii2 = ii1+N^2
                ii3 = ii2+2(N^2)
                A = @view p[1:ii1]
                B = @view p[(ii1 + 1):ii2]
                α = @view p[(ii2 + 1):ii3]
                II = LinearIndices((N, N, 2))
                for I in CartesianIndices((N, N))
                    x = xyd[I[1]]
                    y = xyd[I[2]]
                    i = I[1]
                    j = I[2]
                    ip1 = limit(i+1, N);
                    im1 = limit(i-1, N)
                    jp1 = limit(j+1, N);
                    jm1 = limit(j-1, N)
                    du[II[i, j, 1]] = α[II[
                                          i, j, 1]]*(u[II[im1, j, 1]] + u[II[ip1, j, 1]] +
                                                     u[II[i, jp1, 1]] + u[II[i, jm1, 1]] -
                                                     4u[II[i, j, 1]])/dx^2 +
                                      B[II[i, j, 1]] + u[II[i, j, 1]]^2*u[II[i, j, 2]] -
                                      (A[II[i, j, 1]] + 1)*u[II[i, j, 1]] +
                                      brusselator_f(x, y, t)
                end
                for I in CartesianIndices((N, N))
                    i = I[1]
                    j = I[2]
                    ip1 = limit(i+1, N)
                    im1 = limit(i-1, N)
                    jp1 = limit(j+1, N)
                    jm1 = limit(j-1, N)
                    du[II[i, j, 2]] = α[II[
                        i, j, 2]]*(u[II[im1, j, 2]] + u[II[ip1, j, 2]] + u[II[i, jp1, 2]] +
                                   u[II[i, jm1, 2]] - 4u[II[i, j, 2]])/dx^2 +
                                      A[II[i, j, 1]]*u[II[i, j, 1]] -
                                      u[II[i, j, 1]]^2*u[II[i, j, 2]]
                end
                return nothing
            end
        end
    end
    function init_brusselator_2d(xyd)
        N = length(xyd)
        u = zeros(N, N, 2)
        for I in CartesianIndices((N, N))
            x = xyd[I[1]]
            y = xyd[I[2]]
            u[I, 1] = 22*(y*(1-y))^(3/2)
            u[I, 2] = 27*(x*(1-x))^(3/2)
        end
        vec(u)
    end
    dx = step(xyd_brusselator)
    e1 = ones(N-1)
    off = N-1
    e4 = ones(N-off)
    T = diagm(0=>-2ones(N), -1=>e1, 1=>e1, off=>e4, -off=>e4) ./ dx^2
    Ie = Matrix{Float64}(I, N, N)
    Op = kron(Ie, T) + kron(T, Ie)
    brusselator_jac = let N=N
        (J, a, p, t) -> begin
            ii1 = N^2
            ii2 = ii1+N^2
            ii3 = ii2+2(N^2)
            A = @view p[1:ii1]
            B = @view p[(ii1 + 1):ii2]
            α = @view p[(ii2 + 1):ii3]
            u = @view a[1:(end ÷ 2)]
            v = @view a[(end ÷ 2 + 1):end]
            N2 = length(a)÷2
            α1 = @view α[1:(end ÷ 2)]
            α2 = @view α[(end ÷ 2 + 1):end]
            fill!(J, 0)
            J[1:N2, 1:N2] .= α1 .* Op
            J[(N2 + 1):end, (N2 + 1):end] .= α2 .* Op
            J1 = @view J[1:N2, 1:N2]
            J2 = @view J[(N2 + 1):end, 1:N2]
            J3 = @view J[1:N2, (N2 + 1):end]
            J4 = @view J[(N2 + 1):end, (N2 + 1):end]
            J1[diagind(J1)] .+= @. 2u*v-(A+1)
            J2[diagind(J2)] .= @. A-2u*v
            J3[diagind(J3)] .= @. u^2
            J4[diagind(J4)] .+= @. -u^2
            nothing
        end
    end
    u0 = init_brusselator_2d(xyd_brusselator)
    p = [fill(3.4, N^2); fill(1.0, N^2); fill(10.0, 2*N^2)]
    brusselator_2d_loop, u0, p, brusselator_jac
end

Base.vec(v::Adjoint{<:Real, <:AbstractVector}) = vec(v')

bt = 0:0.1:1
tspan = (0.0, 1.0)
tols = (abstol = 1e-5, reltol = 1e-7)

function auto_sen_l2(
        f, u0, tspan, p, t, alg = Tsit5(); diffalg = ReverseDiff.gradient, kwargs...)
    test_f(p) = begin
        prob = ODEProblem{true, SciMLBase.FullSpecialize}(f, convert.(eltype(p), u0), tspan, p)
        sol = solve(prob, alg, saveat = t; kwargs...)
        sum(sol.u) do x
            sum(z->(1-z)^2/2, x)
        end
    end
    diffalg(test_f, p)
end

@inline function diffeq_sen_l2(df, u0, tspan, p, t, alg = Tsit5();
        abstol = 1e-5, reltol = 1e-7, iabstol = abstol, ireltol = reltol,
        sensalg = SensitivityAlg(), kwargs...)
    prob = ODEProblem{true, SciMLBase.FullSpecialize}(df, u0, tspan, p)
    saveat = tspan[1] != t[1] && tspan[end] != t[end] ? vcat(tspan[1], t, tspan[end]) : t
    sol = solve(prob, alg, abstol = abstol, reltol = reltol, saveat = saveat; kwargs...)
    dg(out, u, p, t, i) = (out.=u .- 1.0)
    adjoint_sensitivities(sol, alg; t, abstol = abstol, dgdu_discrete = dg,
        reltol = reltol, sensealg = sensalg)
end
"""

const PROJECT_DIR = @__DIR__

function run_memory_benchmark(n::Int, method_setup::String)
    child_script = CHILD_PREAMBLE * """

    n = $(n)
    bfun, b_u0, b_p, brusselator_jac = makebrusselator(n)

    GC.gc(); GC.gc()
    rss_before = get_rss_mib()

    """ * method_setup * """

    GC.gc(); GC.gc()
    rss_after = get_rss_mib()

    println("BRUSSMEM_TIMING:", t)
    println("BRUSSMEM_RSS_BEFORE:", rss_before)
    println("BRUSSMEM_RSS_AFTER:", rss_after)
    """

    try
        output = read(
            `$(Base.julia_cmd()) --project=$(PROJECT_DIR) -e $(child_script)`, String)
        time_m = match(r"BRUSSMEM_TIMING:([\d.eE+-]+)", output)
        before_m = match(r"BRUSSMEM_RSS_BEFORE:([\d.eE+-]+)", output)
        after_m = match(r"BRUSSMEM_RSS_AFTER:([\d.eE+-]+)", output)
        if time_m === nothing || before_m === nothing || after_m === nothing
            @warn "Failed to parse subprocess output" n output
            return (; rss_before = NaN, rss_after = NaN, delta_mib = NaN, timing = NaN)
        end
        timing = parse(Float64, time_m.captures[1])
        rss_before = parse(Float64, before_m.captures[1])
        rss_after = parse(Float64, after_m.captures[1])
        delta_mib = rss_after - rss_before
        return (; rss_before, rss_after, delta_mib, timing)
    catch e
        @warn "Subprocess failed" n exception = (e, catch_backtrace())
        return (; rss_before = NaN, rss_after = NaN, delta_mib = NaN, timing = NaN)
    end
end

mem_sizes = [2, 4, 6, 8, 10, 12]
```

```
6-element Vector{Int64}:
  2
  4
  6
  8
 10
 12
```



```julia
forwarddiff_mem = map(mem_sizes) do n
    result = run_memory_benchmark(n, """
    auto_sen_l2(bfun, b_u0, tspan, b_p, bt, Rodas5();
        diffalg = ForwardDiff.gradient, tols...)
    t = @elapsed auto_sen_l2(bfun, b_u0, tspan, b_p, bt, Rodas5();
        diffalg = ForwardDiff.gradient, tols...)
    """)
    @show n, result
    result
end
```

```
(n, result) = (2, (rss_before = 1199.859375, rss_after = 1375.66796875, del
ta_mib = 175.80859375, timing = 0.000478367))
(n, result) = (4, (rss_before = 1184.1796875, rss_after = 1376.46484375, de
lta_mib = 192.28515625, timing = 0.016676818))
(n, result) = (6, (rss_before = 1201.1953125, rss_after = 1395.58203125, de
lta_mib = 194.38671875, timing = 0.157352348))
(n, result) = (8, (rss_before = 1194.3359375, rss_after = 1385.0, delta_mib
 = 190.6640625, timing = 0.851550922))
(n, result) = (10, (rss_before = 1188.5078125, rss_after = 1408.64453125, d
elta_mib = 220.13671875, timing = 3.351767893))
(n, result) = (12, (rss_before = 1189.81640625, rss_after = 1402.71875, del
ta_mib = 212.90234375, timing = 11.190319465))
6-element Vector{@NamedTuple{rss_before::Float64, rss_after::Float64, delta
_mib::Float64, timing::Float64}}:
 (rss_before = 1199.859375, rss_after = 1375.66796875, delta_mib = 175.8085
9375, timing = 0.000478367)
 (rss_before = 1184.1796875, rss_after = 1376.46484375, delta_mib = 192.285
15625, timing = 0.016676818)
 (rss_before = 1201.1953125, rss_after = 1395.58203125, delta_mib = 194.386
71875, timing = 0.157352348)
 (rss_before = 1194.3359375, rss_after = 1385.0, delta_mib = 190.6640625, t
iming = 0.851550922)
 (rss_before = 1188.5078125, rss_after = 1408.64453125, delta_mib = 220.136
71875, timing = 3.351767893)
 (rss_before = 1189.81640625, rss_after = 1402.71875, delta_mib = 212.90234
375, timing = 11.190319465)
```



```julia
numdiff_mem = map(mem_sizes) do n
    result = run_memory_benchmark(n, """
    auto_sen_l2(bfun, b_u0, tspan, b_p, bt, Rodas5();
        diffalg = FiniteDiff.finite_difference_gradient, tols...)
    t = @elapsed auto_sen_l2(bfun, b_u0, tspan, b_p, bt, Rodas5();
        diffalg = FiniteDiff.finite_difference_gradient, tols...)
    """)
    @show n, result
    result
end
```

```
(n, result) = (2, (rss_before = 1183.78125, rss_after = 1330.40625, delta_m
ib = 146.625, timing = 0.001256483))
(n, result) = (4, (rss_before = 1185.953125, rss_after = 1330.1875, delta_m
ib = 144.234375, timing = 0.119395448))
(n, result) = (6, (rss_before = 1190.53515625, rss_after = 1331.50390625, d
elta_mib = 140.96875, timing = 0.314817454))
(n, result) = (8, (rss_before = 1200.29296875, rss_after = 1330.32421875, d
elta_mib = 130.03125, timing = 1.645827623))
(n, result) = (10, (rss_before = 1186.51953125, rss_after = 1328.9453125, d
elta_mib = 142.42578125, timing = 7.251134624))
(n, result) = (12, (rss_before = 1186.9140625, rss_after = 1348.86328125, d
elta_mib = 161.94921875, timing = 17.843210097))
6-element Vector{@NamedTuple{rss_before::Float64, rss_after::Float64, delta
_mib::Float64, timing::Float64}}:
 (rss_before = 1183.78125, rss_after = 1330.40625, delta_mib = 146.625, tim
ing = 0.001256483)
 (rss_before = 1185.953125, rss_after = 1330.1875, delta_mib = 144.234375, 
timing = 0.119395448)
 (rss_before = 1190.53515625, rss_after = 1331.50390625, delta_mib = 140.96
875, timing = 0.314817454)
 (rss_before = 1200.29296875, rss_after = 1330.32421875, delta_mib = 130.03
125, timing = 1.645827623)
 (rss_before = 1186.51953125, rss_after = 1328.9453125, delta_mib = 142.425
78125, timing = 7.251134624)
 (rss_before = 1186.9140625, rss_after = 1348.86328125, delta_mib = 161.949
21875, timing = 17.843210097)
```



```julia
adjoint_ad_configs = [
    ("Interp user-Jacobian",
     "InterpolatingAdjoint(autodiff = false, autojacvec = false)", true),
    ("Interp AD-Jacobian",
     "InterpolatingAdjoint(autodiff = true, autojacvec = false)", false),
    ("Quad user-Jacobian",
     "QuadratureAdjoint(autodiff = false, autojacvec = false)", true),
    ("Quad AD-Jacobian",
     "QuadratureAdjoint(autodiff = true, autojacvec = false)", false),
    ("Gauss AD-Jacobian",
     "GaussAdjoint(autodiff = true, autojacvec = false)", false),
    ("GaussKronrod AD-Jacobian",
     "GaussKronrodAdjoint(autodiff = true, autojacvec = false)", false),
]

adjoint_ad_mem = map(adjoint_ad_configs) do (name, sensalg_str, needs_jac)
    results = map(mem_sizes) do n
        f_expr = needs_jac ? "ODEFunction(bfun, jac = brusselator_jac)" : "bfun"
        result = run_memory_benchmark(n, """
        sensalg = $(sensalg_str)
        f = $(f_expr)
        solver = Rodas5(autodiff = AutoFiniteDiff())
        diffeq_sen_l2(f, b_u0, tspan, b_p, bt, solver; sensalg = sensalg, tols...)
        t = @elapsed diffeq_sen_l2(f, b_u0, tspan, b_p, bt, solver;
            sensalg = sensalg, tols...)
        """)
        @show name, n, result
        result
    end
    (name = name, results = results)
end
```

```
(name, n, result) = ("Interp user-Jacobian", 2, (rss_before = 1183.3125, rs
s_after = 1422.2734375, delta_mib = 238.9609375, timing = 0.002380134))
(name, n, result) = ("Interp user-Jacobian", 4, (rss_before = 1188.79296875
, rss_after = 1438.8671875, delta_mib = 250.07421875, timing = 0.035561863)
)
(name, n, result) = ("Interp user-Jacobian", 6, (rss_before = 1217.7578125,
 rss_after = 1438.7734375, delta_mib = 221.015625, timing = 0.324580887))
(name, n, result) = ("Interp user-Jacobian", 8, (rss_before = 1185.6484375,
 rss_after = 1423.7109375, delta_mib = 238.0625, timing = 1.633191606))
(name, n, result) = ("Interp user-Jacobian", 10, (rss_before = 1196.859375,
 rss_after = 1423.6171875, delta_mib = 226.7578125, timing = 6.098562109))
(name, n, result) = ("Interp user-Jacobian", 12, (rss_before = 1202.8125, r
ss_after = 1466.02734375, delta_mib = 263.21484375, timing = 18.058724853))
(name, n, result) = ("Interp AD-Jacobian", 2, (rss_before = 1198.8671875, r
ss_after = 1430.890625, delta_mib = 232.0234375, timing = 0.001452545))
(name, n, result) = ("Interp AD-Jacobian", 4, (rss_before = 1187.02734375, 
rss_after = 1418.42578125, delta_mib = 231.3984375, timing = 0.016704681))
(name, n, result) = ("Interp AD-Jacobian", 6, (rss_before = 1196.80078125, 
rss_after = 1413.68359375, delta_mib = 216.8828125, timing = 0.173484724))
(name, n, result) = ("Interp AD-Jacobian", 8, (rss_before = 1199.453125, rs
s_after = 1436.859375, delta_mib = 237.40625, timing = 0.968568539))
(name, n, result) = ("Interp AD-Jacobian", 10, (rss_before = 1222.84375, rs
s_after = 1451.921875, delta_mib = 229.078125, timing = 4.366279479))
(name, n, result) = ("Interp AD-Jacobian", 12, (rss_before = 1225.16796875,
 rss_after = 1459.42578125, delta_mib = 234.2578125, timing = 16.240772268)
)
(name, n, result) = ("Quad user-Jacobian", 2, (rss_before = 1190.125, rss_a
fter = 1465.5546875, delta_mib = 275.4296875, timing = 0.000855262))
(name, n, result) = ("Quad user-Jacobian", 4, (rss_before = 1194.953125, rs
s_after = 1436.97265625, delta_mib = 242.01953125, timing = 0.003236258))
(name, n, result) = ("Quad user-Jacobian", 6, (rss_before = 1188.3125, rss_
after = 1470.23828125, delta_mib = 281.92578125, timing = 0.012756594))
(name, n, result) = ("Quad user-Jacobian", 8, (rss_before = 1187.9765625, r
ss_after = 1447.6484375, delta_mib = 259.671875, timing = 0.040418754))
(name, n, result) = ("Quad user-Jacobian", 10, (rss_before = 1185.97265625,
 rss_after = 1504.45703125, delta_mib = 318.484375, timing = 0.19555268))
(name, n, result) = ("Quad user-Jacobian", 12, (rss_before = 1186.3203125, 
rss_after = 1479.52734375, delta_mib = 293.20703125, timing = 0.249744461))
(name, n, result) = ("Quad AD-Jacobian", 2, (rss_before = 1187.73828125, rs
s_after = 1447.91796875, delta_mib = 260.1796875, timing = 0.000704937))
(name, n, result) = ("Quad AD-Jacobian", 4, (rss_before = 1199.01953125, rs
s_after = 1499.1953125, delta_mib = 300.17578125, timing = 0.005747871))
(name, n, result) = ("Quad AD-Jacobian", 6, (rss_before = 1181.34765625, rs
s_after = 1451.8515625, delta_mib = 270.50390625, timing = 0.029795368))
(name, n, result) = ("Quad AD-Jacobian", 8, (rss_before = 1188.140625, rss_
after = 1442.34765625, delta_mib = 254.20703125, timing = 0.216157643))
(name, n, result) = ("Quad AD-Jacobian", 10, (rss_before = 1193.83203125, r
ss_after = 1455.140625, delta_mib = 261.30859375, timing = 0.494428441))
(name, n, result) = ("Quad AD-Jacobian", 12, (rss_before = 1179.5234375, rs
s_after = 1500.21484375, delta_mib = 320.69140625, timing = 2.230731774))
(name, n, result) = ("Gauss AD-Jacobian", 2, (rss_before = 1190.53125, rss_
after = 1425.01171875, delta_mib = 234.48046875, timing = 0.000807321))
(name, n, result) = ("Gauss AD-Jacobian", 4, (rss_before = 1197.91796875, r
ss_after = 1428.7421875, delta_mib = 230.82421875, timing = 0.004751682))
(name, n, result) = ("Gauss AD-Jacobian", 6, (rss_before = 1189.1171875, rs
s_after = 1421.56640625, delta_mib = 232.44921875, timing = 0.038543147))
(name, n, result) = ("Gauss AD-Jacobian", 8, (rss_before = 1183.0078125, rs
s_after = 1423.84375, delta_mib = 240.8359375, timing = 0.127436649))
(name, n, result) = ("Gauss AD-Jacobian", 10, (rss_before = 1188.453125, rs
s_after = 1435.62890625, delta_mib = 247.17578125, timing = 0.668179321))
(name, n, result) = ("Gauss AD-Jacobian", 12, (rss_before = 1195.92578125, 
rss_after = 1446.85546875, delta_mib = 250.9296875, timing = 1.366163262))
(name, n, result) = ("GaussKronrod AD-Jacobian", 2, (rss_before = 1208.8125
, rss_after = 1434.71484375, delta_mib = 225.90234375, timing = 0.00098614)
)
(name, n, result) = ("GaussKronrod AD-Jacobian", 4, (rss_before = 1186.6835
9375, rss_after = 1429.04296875, delta_mib = 242.359375, timing = 0.0088524
88))
(name, n, result) = ("GaussKronrod AD-Jacobian", 6, (rss_before = 1197.4414
0625, rss_after = 1424.16015625, delta_mib = 226.71875, timing = 0.04858044
2))
(name, n, result) = ("GaussKronrod AD-Jacobian", 8, (rss_before = 1197.3125
, rss_after = 1452.71875, delta_mib = 255.40625, timing = 0.247649565))
(name, n, result) = ("GaussKronrod AD-Jacobian", 10, (rss_before = 1193.941
40625, rss_after = 1437.1640625, delta_mib = 243.22265625, timing = 0.76197
3773))
(name, n, result) = ("GaussKronrod AD-Jacobian", 12, (rss_before = 1189.605
46875, rss_after = 1467.078125, delta_mib = 277.47265625, timing = 2.200877
857))
6-element Vector{@NamedTuple{name::String, results::Vector{@NamedTuple{rss_
before::Float64, rss_after::Float64, delta_mib::Float64, timing::Float64}}}
}:
 (name = "Interp user-Jacobian", results = [(rss_before = 1183.3125, rss_af
ter = 1422.2734375, delta_mib = 238.9609375, timing = 0.002380134), (rss_be
fore = 1188.79296875, rss_after = 1438.8671875, delta_mib = 250.07421875, t
iming = 0.035561863), (rss_before = 1217.7578125, rss_after = 1438.7734375,
 delta_mib = 221.015625, timing = 0.324580887), (rss_before = 1185.6484375,
 rss_after = 1423.7109375, delta_mib = 238.0625, timing = 1.633191606), (rs
s_before = 1196.859375, rss_after = 1423.6171875, delta_mib = 226.7578125, 
timing = 6.098562109), (rss_before = 1202.8125, rss_after = 1466.02734375, 
delta_mib = 263.21484375, timing = 18.058724853)])
 (name = "Interp AD-Jacobian", results = [(rss_before = 1198.8671875, rss_a
fter = 1430.890625, delta_mib = 232.0234375, timing = 0.001452545), (rss_be
fore = 1187.02734375, rss_after = 1418.42578125, delta_mib = 231.3984375, t
iming = 0.016704681), (rss_before = 1196.80078125, rss_after = 1413.6835937
5, delta_mib = 216.8828125, timing = 0.173484724), (rss_before = 1199.45312
5, rss_after = 1436.859375, delta_mib = 237.40625, timing = 0.968568539), (
rss_before = 1222.84375, rss_after = 1451.921875, delta_mib = 229.078125, t
iming = 4.366279479), (rss_before = 1225.16796875, rss_after = 1459.4257812
5, delta_mib = 234.2578125, timing = 16.240772268)])
 (name = "Quad user-Jacobian", results = [(rss_before = 1190.125, rss_after
 = 1465.5546875, delta_mib = 275.4296875, timing = 0.000855262), (rss_befor
e = 1194.953125, rss_after = 1436.97265625, delta_mib = 242.01953125, timin
g = 0.003236258), (rss_before = 1188.3125, rss_after = 1470.23828125, delta
_mib = 281.92578125, timing = 0.012756594), (rss_before = 1187.9765625, rss
_after = 1447.6484375, delta_mib = 259.671875, timing = 0.040418754), (rss_
before = 1185.97265625, rss_after = 1504.45703125, delta_mib = 318.484375, 
timing = 0.19555268), (rss_before = 1186.3203125, rss_after = 1479.52734375
, delta_mib = 293.20703125, timing = 0.249744461)])
 (name = "Quad AD-Jacobian", results = [(rss_before = 1187.73828125, rss_af
ter = 1447.91796875, delta_mib = 260.1796875, timing = 0.000704937), (rss_b
efore = 1199.01953125, rss_after = 1499.1953125, delta_mib = 300.17578125, 
timing = 0.005747871), (rss_before = 1181.34765625, rss_after = 1451.851562
5, delta_mib = 270.50390625, timing = 0.029795368), (rss_before = 1188.1406
25, rss_after = 1442.34765625, delta_mib = 254.20703125, timing = 0.2161576
43), (rss_before = 1193.83203125, rss_after = 1455.140625, delta_mib = 261.
30859375, timing = 0.494428441), (rss_before = 1179.5234375, rss_after = 15
00.21484375, delta_mib = 320.69140625, timing = 2.230731774)])
 (name = "Gauss AD-Jacobian", results = [(rss_before = 1190.53125, rss_afte
r = 1425.01171875, delta_mib = 234.48046875, timing = 0.000807321), (rss_be
fore = 1197.91796875, rss_after = 1428.7421875, delta_mib = 230.82421875, t
iming = 0.004751682), (rss_before = 1189.1171875, rss_after = 1421.56640625
, delta_mib = 232.44921875, timing = 0.038543147), (rss_before = 1183.00781
25, rss_after = 1423.84375, delta_mib = 240.8359375, timing = 0.127436649),
 (rss_before = 1188.453125, rss_after = 1435.62890625, delta_mib = 247.1757
8125, timing = 0.668179321), (rss_before = 1195.92578125, rss_after = 1446.
85546875, delta_mib = 250.9296875, timing = 1.366163262)])
 (name = "GaussKronrod AD-Jacobian", results = [(rss_before = 1208.8125, rs
s_after = 1434.71484375, delta_mib = 225.90234375, timing = 0.00098614), (r
ss_before = 1186.68359375, rss_after = 1429.04296875, delta_mib = 242.35937
5, timing = 0.008852488), (rss_before = 1197.44140625, rss_after = 1424.160
15625, delta_mib = 226.71875, timing = 0.048580442), (rss_before = 1197.312
5, rss_after = 1452.71875, delta_mib = 255.40625, timing = 0.247649565), (r
ss_before = 1193.94140625, rss_after = 1437.1640625, delta_mib = 243.222656
25, timing = 0.761973773), (rss_before = 1189.60546875, rss_after = 1467.07
8125, delta_mib = 277.47265625, timing = 2.200877857)])
```



```julia
mem_params = n_to_param.(mem_sizes)

plt_mem1 = plot(title = "Change in Process RSS for Brusselator Sensitivities");
plot!(plt_mem1, mem_params, [r.delta_mib for r in forwarddiff_mem],
    lab = "Forward-Mode DSAAD", lw = lw, marksize = ms,
    linestyle = :auto, marker = :auto);
plot!(plt_mem1, mem_params, [r.delta_mib for r in numdiff_mem],
    lab = "Numerical Differentiation", lw = lw, marksize = ms,
    linestyle = :auto, marker = :auto);
for entry in adjoint_ad_mem
    plot!(plt_mem1, mem_params, [r.delta_mib for r in entry.results],
        lab = entry.name, lw = lw, marksize = ms,
        linestyle = :auto, marker = :auto)
end
xaxis!(plt_mem1, "Number of Parameters", :log10);
yaxis!(plt_mem1, "Post-GC RSS Change (MiB)");
plot!(plt_mem1, legend = :outertopleft, size = (1200, 600))
```

![](figures/BrussScaling_32_1.png)



## Appendix


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/AutomaticDifferentiation","BrussScaling.jmd")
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
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/AutomaticDifferentiation/Project.toml`
  [6e4b80f9] BenchmarkTools v1.8.0
  [0ca39b1e] Chairmarks v1.3.1
  [a93c6f00] DataFrames v1.8.3
  [1313f7d8] DataFramesMeta v0.15.7
  [a0c0ee7d] DifferentiationInterface v0.7.22
  [a82114a7] DifferentiationInterfaceTest v0.11.0
⌃ [7da242da] Enzyme v0.13.233
  [6a86dc24] FiniteDiff v2.33.1
  [f6369f11] ForwardDiff v1.5.1
⌃ [7ed4a6bd] LinearSolve v5.26.1
⌃ [da2b9cff] Mooncake v0.5.81
  [1dea7af3] OrdinaryDiffEq v7.8.4
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.9.4
⌃ [65888b18] ParameterizedFunctions v5.27.3
  [91a5bcdd] Plots v1.41.11
  [08abe8d2] PrettyTables v3.5.1
  [37e2e3b7] ReverseDiff v1.18.16
⌃ [31c91b34] SciMLBenchmarks v0.2.3
⌃ [1ed8b502] SciMLSensitivity v7.119.18
⌃ [90137ffa] StaticArrays v1.9.26
⌃ [c3572dad] Sundials v6.12.1
  [9f7883ad] Tracker v0.2.39
⌃ [e88e6eb3] Zygote v0.7.24
  [37e2e46d] LinearAlgebra v1.12.0
  [d6f4376e] Markdown v1.11.0
  [de0858da] Printf v1.11.0
  [8dfed614] Test v1.11.0
Info Packages marked with ⌃ have new versions available and may be upgradable.
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/AutomaticDifferentiation/Manifest.toml`
⌃ [47edcb42] ADTypes v1.25.1
  [14f7f29c] AMD v0.5.4
  [621f4979] AbstractFFTs v1.5.0
  [6e696c72] AbstractPlutoDingetjes v1.4.1
  [1520ce14] AbstractTrees v0.4.5
  [7d9f7c33] Accessors v0.1.46
  [79e6a3ab] Adapt v4.8.1
  [66dad0bd] AliasTables v1.1.3
  [9b6a8646] AllocCheck v0.2.8
  [ec485272] ArnoldiMethod v0.4.0
  [4fba245c] ArrayInterface v7.31.0
  [4c555306] ArrayLayouts v1.16.2
⌃ [a9b6321e] Atomix v1.2.1
⌃ [ab4f0b2a] BFloat16s v0.6.5
  [aae01518] BandedMatrices v1.15.0
  [6e4b80f9] BenchmarkTools v1.8.0
  [e2ed5e7c] Bijections v0.2.2
⌃ [b2a6c25c] BinaryHeaps v1.1.0
⌃ [caf10ac8] BipartiteGraphs v0.1.16
  [8e7c35d0] BlockArrays v1.11.0
  [70df07ce] BracketingNonlinearSolve v1.17.0
  [fa961155] CEnum v1.0.0
  [8be319e6] Chain v1.0.0
⌃ [082447d4] ChainRules v1.74.15
  [d360d2e6] ChainRulesCore v1.27.1
  [0ca39b1e] Chairmarks v1.3.1
  [35d6a980] ColorSchemes v3.32.0
⌃ [3da002f7] ColorTypes v0.12.5
  [c3611d14] ColorVectorSpace v0.11.3
⌃ [5ae59095] Colors v0.13.4
⌅ [861a8166] Combinatorics v1.0.2
⌃ [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
⌃ [f70d9fcc] CommonWorldInvalidations v1.2.3
  [34da2185] Compat v4.18.1
  [b152e2b5] CompositeTypes v0.1.4
  [a33af91c] CompositionsBase v0.1.2
⌃ [2569d6c7] ConcreteStructs v0.2.10
  [187b0558] ConstructionBase v1.6.1
  [d38c429a] Contour v0.6.3
  [a8cc5b0e] Crayons v4.2.0
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [1313f7d8] DataFramesMeta v0.15.7
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [8bb1440f] DelimitedFiles v1.9.1
⌃ [2b5f629d] DiffEqBase v7.23.3
⌃ [459566f4] DiffEqCallbacks v4.20.1
⌃ [77a26b50] DiffEqNoiseProcess v5.36.7
  [163ba53b] DiffResults v1.1.0
  [b552c78f] DiffRules v1.18.1
  [a0c0ee7d] DifferentiationInterface v0.7.22
  [a82114a7] DifferentiationInterfaceTest v0.11.0
⌃ [8d63f2c5] DispatchDoctor v0.4.30
⌃ [31c24e10] Distributions v0.25.136
⌅ [ffbed154] DocStringExtensions v0.9.5
  [5b8099bc] DomainSets v0.8.3
  [7c1d4256] DynamicPolynomials v0.7.1
  [4e289a0a] EnumX v1.0.7
⌃ [7da242da] Enzyme v0.13.233
  [f151be2c] EnzymeCore v0.8.31
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [55351af7] ExproniconLite v0.10.16
  [c87230d0] FFMPEG v0.4.6
⌃ [7034ab61] FastBroadcast v2.0.0
  [9aa1b823] FastClosures v0.3.2
  [a4df4552] FastPower v1.5.3
  [1a297f60] FillArrays v1.19.0
⌃ [64ca27bc] FindFirstFunctions v3.4.2
  [6a86dc24] FiniteDiff v2.33.1
  [53c48c17] FixedPointNumbers v0.9.4
  [1fa38f19] Format v1.3.7
  [f6369f11] ForwardDiff v1.5.1
  [a85aefff] FunctionMaps v0.1.2
⌃ [f62d2435] FunctionProperties v1.2.1
  [069b7b12] FunctionWrappers v1.1.3
⌃ [77dc65aa] FunctionWrappersWrappers v1.13.1
  [d9f16b24] Functors v0.5.5
  [46192b85] GPUArraysCore v0.2.2
⌃ [61eb1bfa] GPUCompiler v1.23.1
⌃ [28b8d3ca] GR v0.73.30
  [a0844989] Gamma v1.2.2
  [86223c79] Graphs v1.15.0
  [076d061b] HashArrayMappedTries v0.2.0
⌅ [eafb193a] Highlights v0.5.3
  [34004b35] HypergeometricFunctions v0.3.31
  [7869d1d1] IRTools v0.4.27
  [3263718b] ImplicitDiscreteSolve v2.3.1
  [d25df0c9] Inflate v0.1.5
  [842dd82b] InlineStrings v2.0.1
  [18e54dd8] IntegerMathUtils v0.1.4
  [8197267c] IntervalSets v0.7.15
  [3587e190] InverseFunctions v0.1.18
  [41ab1584] InvertedIndices v1.3.1
  [92d709cd] IrrationalConstants v0.2.7
  [82899510] IteratorInterfaceExtensions v1.0.0
  [1019f520] JLFzf v0.1.11
  [692b3bcd] JLLWrappers v1.8.0
⌅ [682c06a0] JSON v0.21.4
  [ae98c720] Jieko v0.2.1
  [ccbc3e58] JumpProcesses v10.3.0
⌃ [63c18a36] KernelAbstractions v0.9.48
  [ba0b0d4f] Krylov v0.10.14
⌃ [2faa5264] LHLFactorization v2.6.0
⌃ [929cbde3] LLVM v10.14.1
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.18
⌃ [21706172] LazyJLLWrappers v1.2.7
⌃ [87fe0de2] LineSearch v0.1.22
⌃ [7ed4a6bd] LinearSolve v5.26.1
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [1914dd2f] MacroTools v0.5.17
⌃ [a3da1e36] MatchMaker v1.3.3
⌃ [bb5d69b7] MaybeInplace v0.1.9
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
  [dbe65cb8] MistyClosures v2.1.0
⌃ [961ee093] ModelingToolkit v11.49.1
⌃ [7771a370] ModelingToolkitBase v1.86.0
  [6bb917b9] ModelingToolkitTearing v1.20.10
⌃ [da2b9cff] Mooncake v0.5.81
  [2e0e35c7] Moshi v0.3.13
⌃ [46d2c3a1] MuladdMacro v0.2.8
  [102ac46a] MultivariatePolynomials v0.6.7
  [ffc61752] Mustache v1.1.0
  [d8a4904e] MutableArithmetics v1.9.5
  [872c559c] NNlib v0.9.62
  [77ba4419] NaNMath v1.2.0
⌃ [8913a72c] NonlinearSolve v4.34.1
⌃ [be0214bd] NonlinearSolveBase v2.59.0
⌃ [5959db7a] NonlinearSolveFirstOrder v2.11.3
⌃ [9a2c21bd] NonlinearSolveQuasiNewton v1.17.2
  [26075421] NonlinearSolveSpectralMethods v1.9.1
  [d8793406] ObjectFile v0.6.5
  [6fe1bfb0] OffsetArrays v1.18.0
  [3bd65402] Optimisers v0.4.14
  [bac558e1] OrderedCollections v2.0.3
  [1dea7af3] OrdinaryDiffEq v7.8.4
⌃ [6ad6398a] OrdinaryDiffEqBDF v2.7.1
⌃ [bbf590c4] OrdinaryDiffEqCore v4.23.4
  [50262376] OrdinaryDiffEqDefault v2.6.4
⌃ [4302a76b] OrdinaryDiffEqDifferentiation v3.16.3
⌃ [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.13.1
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.9.4
⌃ [b4bd8bb3] OrdinaryDiffEqRosenbrockTableaus v2.4.2
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.11.3
  [b1df2697] OrdinaryDiffEqTsit5 v2.2.1
  [79d7bb75] OrdinaryDiffEqVerner v2.5.4
  [90014a1f] PDMats v0.11.41
⌃ [65888b18] ParameterizedFunctions v5.27.3
⌅ [69de0a69] Parsers v2.8.11
  [ccf2f8ad] PlotThemes v3.3.0
⌅ [995b91a9] PlotUtils v1.5.1
  [91a5bcdd] Plots v1.41.11
⌃ [e409e4f3] PoissonRandom v0.4.16
  [2dfb63ee] PooledArrays v1.4.3
⌃ [d236fae5] PreallocationTools v1.7.3
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [27ebfcd6] Primes v0.5.7
  [92933f4c] ProgressMeter v1.13.0
  [43287f4e] PtrArrays v1.4.0
⌃ [0c0d3e7f] PureKLU v1.8.0
  [1fd47b50] QuadGK v2.11.3
  [e6cf234a] RandomNumbers v1.6.0
⌃ [a3311ec8] ReactantCore v0.1.28
  [988b38a3] ReadOnlyArrays v0.2.0
  [795d4caa] ReadOnlyDicts v1.0.1
  [c1ae055f] RealDot v0.1.0
  [3cdcf5f2] RecipesBase v1.4.0
  [01d81517] RecipesPipeline v0.6.12
⌃ [731186ca] RecursiveArrayTools v4.8.0
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
⌃ [ae5879a3] ResettableStacks v1.4.1
  [9fe22ead] RespecializeParams v1.3.1
  [37e2e3b7] ReverseDiff v1.18.16
  [79098fc4] Rmath v0.9.0
  [f2b01f46] Roots v3.0.18
⌃ [7e49a35a] RuntimeGeneratedFunctions v0.5.28
⌃ [9dfe8606] SCCNonlinearSolve v1.17.2
⌃ [0bca4576] SciMLBase v3.63.5
⌃ [31c91b34] SciMLBenchmarks v0.2.3
  [19f34311] SciMLJacobianOperators v0.1.21
⌃ [a6db7da4] SciMLLogging v2.1.1
⌃ [c0aeaf25] SciMLOperators v1.31.0
⌃ [431bcebd] SciMLPublic v1.3.1
⌃ [1ed8b502] SciMLSensitivity v7.119.18
  [53ae85a6] SciMLStructures v1.10.7
  [7e506255] ScopedValues v1.6.2
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [992d4aef] Showoff v1.1.1
⌃ [727e6d20] SimpleNonlinearSolve v2.15.2
  [699a6c99] SimpleTraits v0.9.6
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
⌃ [a57abbd0] SparseColumnPivotedQR v2.2.1
  [dc90abb0] SparseInverseSubset v0.1.3
  [0a514795] SparseMatrixColorings v0.4.30
  [276daf66] SpecialFunctions v2.9.2
  [d9f839d0] SpecializedDeepcopy v0.3.1
  [0c0c59c1] StarAlgebras v0.4.7
⌃ [64909d44] StateSelection v1.11.1
⌃ [90137ffa] StaticArrays v1.9.26
  [1e83bf80] StaticArraysCore v1.4.5
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
  [2913bbd2] StatsBase v0.34.14
  [4c63d2b9] StatsFuns v2.3.1
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
  [09ab397b] StructArrays v0.7.5
  [53d494c1] StructIO v0.3.1
⌃ [c3572dad] Sundials v6.12.1
⌃ [2efcf032] SymbolicIndexingInterface v0.3.59
⌃ [19f23fe9] SymbolicLimits v1.3.6
⌃ [d1185830] SymbolicUtils v4.58.3
⌃ [0c5d862f] Symbolics v7.55.1
  [9ce81f87] TableMetadataTools v0.1.0
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [62fd8b95] TensorCore v0.1.1
⌃ [8ea1fca8] TermInterface v2.0.1
  [a759f4b9] TimerOutputs v1.2.3
  [9f7883ad] Tracker v0.2.39
  [e689c965] Tracy v0.1.6
  [781d530d] TruncatedStacktraces v1.4.0
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
⌃ [1986cc42] Unitful v1.29.0
⌅ [013be700] UnsafeAtomics v0.3.4
  [41fe7b60] Unzip v0.2.0
  [d30d5f5c] WeakCacheSets v0.1.1
  [44d3d7a6] Weave v0.10.12
  [ddb6d928] YAML v0.4.18
⌃ [e88e6eb3] Zygote v0.7.24
  [700de1a5] ZygoteRules v0.2.8
  [6e34b625] Bzip2_jll v1.0.11
  [83423d85] Cairo_jll v1.18.8+1
  [ee1fde0b] Dbus_jll v1.16.2+0
⌅ [7cc45869] Enzyme_jll v0.0.320+0
  [2702e6a9] EpollShim_jll v0.0.20230411+1
  [2e619515] Expat_jll v2.11.0+0
  [b22a6f82] FFMPEG_jll v9.1.0+0
⌃ [a3f928ae] Fontconfig_jll v2.18.4+0
  [d7e528f0] FreeType2_jll v2.15.0+0
  [559328eb] FriBidi_jll v1.0.19+0
  [0656b61e] GLFW_jll v3.5.1+0
⌅ [d2c73de3] GR_jll v0.73.30+0
⌅ [b0724c58] GettextRuntime_jll v0.22.4+0
  [61579ee1] Ghostscript_jll v10.8.0+0
  [7746bdde] Glib_jll v2.90.3+0
  [3b182d85] Graphite2_jll v1.3.16+0
  [2e76f6c2] HarfBuzz_jll v100.15002.0+0
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
  [aacddb02] JpegTurbo_jll v3.2.2
  [c1c5ebd0] LAME_jll v4.1.0
  [88015f11] LERC_jll v4.3.1
  [dad2f222] LLVMExtra_jll v0.0.62+0
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
  [ad6e5548] LibTracyClient_jll v0.13.1+0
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
  [fb77eaff] Sundials_jll v7.9.0+0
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

