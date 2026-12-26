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
(n, t) = (2, 0.000439345)
(n, t) = (3, 0.003894376)
(n, t) = (4, 0.016572219)
(n, t) = (5, 0.057121758)
(n, t) = (6, 0.14955681)
(n, t) = (7, 0.388663934)
(n, t) = (8, 0.866324219)
(n, t) = (9, 1.853910914)
(n, t) = (10, 3.388790915)
(n, t) = (12, 10.881175474)
(n, t) = (15, 49.374895527)
11-element Vector{Float64}:
  0.000439345
  0.003894376
  0.016572219
  0.057121758
  0.14955681
  0.388663934
  0.866324219
  1.853910914
  3.388790915
 10.881175474
 49.374895527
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
(n, t) = (2, 0.001261499)
(n, t) = (3, 0.010900075)
(n, t) = (4, 0.054212405)
(n, t) = (5, 0.122173097)
(n, t) = (6, 0.310916467)
(n, t) = (7, 0.886203651)
(n, t) = (8, 1.660534236)
(n, t) = (9, 3.864641495)
(n, t) = (10, 7.266717999)
(n, t) = (12, 18.235820034)
10-element Vector{Float64}:
  0.001261499
  0.010900075
  0.054212405
  0.122173097
  0.310916467
  0.886203651
  1.660534236
  3.864641495
  7.266717999
 18.235820034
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
0.002292 seconds (9.69 k allocations: 1.127 MiB)
  0.001581 seconds (6.40 k allocations: 2.068 MiB)
  0.002056 seconds (7.77 k allocations: 601.648 KiB)
  0.000803 seconds (4.61 k allocations: 309.508 KiB)
  0.000646 seconds (2.32 k allocations: 240.523 KiB)
  0.001492 seconds (7.92 k allocations: 505.797 KiB)
  0.366138 seconds (1.21 M allocations: 69.783 MiB, 93.50% compilation time
: 5% of which was recompilation)
(n, ts) = (2, [0.00229281, 0.001234398, 0.001887389, 0.000661778, 0.0004745
52, 0.001208137])
  0.009591 seconds (14.82 k allocations: 2.068 MiB)
  3.838919 seconds (8.57 M allocations: 415.177 MiB, 4.59% gc time, 99.84% 
compilation time)
  0.004773 seconds (11.05 k allocations: 1004.125 KiB)
  0.001521 seconds (5.63 k allocations: 555.992 KiB)
  3.772728 seconds (7.48 M allocations: 358.637 MiB, 0.69% gc time, 99.93% 
compilation time)
  0.002810 seconds (9.12 k allocations: 700.953 KiB)
  7.660464 seconds (16.14 M allocations: 784.404 MiB, 2.64% gc time, 99.25%
 compilation time)
(n, ts) = (3, [0.009350929, 0.005236868, 0.00447022, 0.001403579, 0.0017391
06, 0.002691158])
  0.035952 seconds (22.95 k allocations: 4.013 MiB)
  3.665502 seconds (8.58 M allocations: 416.341 MiB, 0.58% gc time, 99.35% 
compilation time)
  0.010527 seconds (16.85 k allocations: 1.767 MiB)
  0.003177 seconds (7.46 k allocations: 1.062 MiB)
  3.809898 seconds (7.48 M allocations: 358.978 MiB, 0.94% gc time, 99.87% 
compilation time)
  0.004511 seconds (11.41 k allocations: 1011.672 KiB)
  7.614885 seconds (16.19 M allocations: 793.925 MiB, 0.75% gc time, 97.79%
 compilation time)
(n, ts) = (4, [0.035541217, 0.023415923, 0.010164296, 0.003141853, 0.004017
369, 0.004345223])
  0.117374 seconds (32.80 k allocations: 6.989 MiB)
  3.541268 seconds (7.60 M allocations: 370.004 MiB, 1.00% gc time, 97.61% 
compilation time)
  0.020021 seconds (23.88 k allocations: 3.024 MiB)
  0.006847 seconds (9.88 k allocations: 1.943 MiB)
  3.764283 seconds (7.47 M allocations: 358.950 MiB, 0.94% gc time, 99.59% 
compilation time)
  0.008448 seconds (14.43 k allocations: 1.452 MiB)
  7.713039 seconds (15.25 M allocations: 760.258 MiB, 0.92% gc time, 93.42%
 compilation time)
(n, ts) = (5, [0.117011345, 0.083525343, 0.019536796, 0.00673151, 0.0146676
37, 0.008290514])
  0.315172 seconds (44.87 k allocations: 12.115 MiB)
  3.884016 seconds (7.62 M allocations: 372.490 MiB, 4.60% gc time, 93.74% 
compilation time)
  0.037363 seconds (32.51 k allocations: 5.009 MiB)
  0.012666 seconds (12.62 k allocations: 3.544 MiB)
  3.816821 seconds (7.47 M allocations: 359.729 MiB, 0.59% gc time, 98.93% 
compilation time)
  0.015727 seconds (17.84 k allocations: 2.009 MiB)
  8.750670 seconds (15.33 M allocations: 784.821 MiB, 2.30% gc time, 84.76%
 compilation time)
(n, ts) = (6, [0.31472998, 0.241516617, 0.036482137, 0.012567936, 0.0422789
78, 0.015137533])
  0.792002 seconds (61.38 k allocations: 19.871 MiB)
  3.601154 seconds (6.54 M allocations: 323.711 MiB, 0.51% gc time, 88.75% 
compilation time)
  0.060745 seconds (44.32 k allocations: 7.973 MiB)
  0.024945 seconds (15.84 k allocations: 5.745 MiB)
  0.768049 seconds (798.44 k allocations: 41.470 MiB, 92.51% compilation ti
me)
  0.022995 seconds (21.87 k allocations: 2.699 MiB)
  6.658989 seconds (7.65 M allocations: 448.828 MiB, 0.66% gc time, 58.67% 
compilation time)
(n, ts) = (7, [0.806486709, 0.400776249, 0.060451392, 0.03519506, 0.0569978
46, 0.022699472])
  1.632098 seconds (78.41 k allocations: 30.024 MiB, 0.77% gc time)
  1.341867 seconds (24.26 k allocations: 11.839 MiB, 0.92% gc time)
  0.094465 seconds (56.48 k allocations: 12.104 MiB)
  0.040657 seconds (20.64 k allocations: 9.058 MiB)
  0.197265 seconds (7.29 k allocations: 4.438 MiB)
  0.036603 seconds (27.74 k allocations: 3.642 MiB)
  6.676466 seconds (431.75 k allocations: 143.078 MiB, 0.52% gc time)
(n, ts) = (8, [1.623898363, 1.32481, 0.098521236, 0.040252671, 0.198103781,
 0.041946933])
  3.207862 seconds (101.17 k allocations: 45.370 MiB, 0.16% gc time)
  2.750677 seconds (30.76 k allocations: 18.222 MiB)
  0.166063 seconds (77.71 k allocations: 18.331 MiB)
  0.070275 seconds (24.99 k allocations: 13.637 MiB)
  0.385591 seconds (8.38 k allocations: 6.514 MiB)
  0.056694 seconds (33.18 k allocations: 4.799 MiB)
 13.280061 seconds (554.48 k allocations: 214.612 MiB, 0.18% gc time)
(n, ts) = (9, [3.181925903, 2.755223967, 0.180637637, 0.074681345, 0.386808
42, 0.056340453])
  6.073389 seconds (123.47 k allocations: 67.514 MiB, 0.85% gc time)
  5.151121 seconds (37.14 k allocations: 26.805 MiB)
  0.228059 seconds (88.67 k allocations: 25.629 MiB)
  0.110052 seconds (29.86 k allocations: 20.842 MiB)
  0.714954 seconds (9.60 k allocations: 9.240 MiB)
  0.081490 seconds (39.26 k allocations: 6.163 MiB)
 24.815377 seconds (658.09 k allocations: 313.254 MiB, 0.79% gc time)
(n, ts) = (10, [6.17134079, 5.135155005, 0.235030711, 0.11499132, 0.7054971
74, 0.086709251])
 18.072428 seconds (182.00 k allocations: 130.722 MiB, 0.07% gc time)
 16.176912 seconds (56.12 k allocations: 53.349 MiB)
  0.495644 seconds (130.70 k allocations: 48.705 MiB, 1.06% gc time)
  0.242822 seconds (41.41 k allocations: 40.373 MiB, 1.89% gc time)
  2.190467 seconds (12.71 k allocations: 17.474 MiB, 5.77% gc time)
  0.177054 seconds (53.63 k allocations: 9.892 MiB)
 74.781740 seconds (955.25 k allocations: 601.897 MiB, 0.51% gc time)
(n, ts) = (12, [18.243834349, 16.193044479, 0.489724204, 0.285998011, 2.037
062119, 0.168788726])
 80.680610 seconds (318.81 k allocations: 330.212 MiB, 0.10% gc time)
 62.061756 seconds (85.30 k allocations: 125.502 MiB, 0.25% gc time)
  1.350974 seconds (208.00 k allocations: 109.810 MiB, 9.76% gc time)
  1.139449 seconds (62.16 k allocations: 96.884 MiB, 15.06% gc time)
  7.676398 seconds (17.89 k allocations: 39.448 MiB, 0.08% gc time)
  0.596184 seconds (79.55 k allocations: 18.627 MiB)
305.608002 seconds (1.55 M allocations: 1.408 GiB, 0.29% gc time)
(n, ts) = (15, [79.271057297, 61.960307251, 1.243274649, 0.929840005, 7.864
935792, 0.824278293])
169.633602 seconds (491.58 k allocations: 489.047 MiB, 0.28% gc time)
141.242251 seconds (108.36 k allocations: 203.992 MiB, 0.15% gc time)
  2.200672 seconds (248.17 k allocations: 173.700 MiB, 6.61% gc time)
  1.962907 seconds (116.42 k allocations: 149.916 MiB, 2.87% gc time)
 17.262414 seconds (21.99 k allocations: 63.019 MiB, 0.02% gc time)
  0.609168 seconds (100.04 k allocations: 27.206 MiB, 1.17% gc time)
652.502355 seconds (2.18 M allocations: 2.163 GiB, 0.24% gc time)
(n, ts) = (17, [162.336014733, 136.256573405, 2.205805275, 1.986816065, 16.
210675453, 0.586152358])
12-element Vector{Vector{Float64}}:
 [0.00229281, 0.001234398, 0.001887389, 0.000661778, 0.000474552, 0.0012081
37]
 [0.009350929, 0.005236868, 0.00447022, 0.001403579, 0.001739106, 0.0026911
58]
 [0.035541217, 0.023415923, 0.010164296, 0.003141853, 0.004017369, 0.004345
223]
 [0.117011345, 0.083525343, 0.019536796, 0.00673151, 0.014667637, 0.0082905
14]
 [0.31472998, 0.241516617, 0.036482137, 0.012567936, 0.042278978, 0.0151375
33]
 [0.806486709, 0.400776249, 0.060451392, 0.03519506, 0.056997846, 0.0226994
72]
 [1.623898363, 1.32481, 0.098521236, 0.040252671, 0.198103781, 0.041946933]
 [3.181925903, 2.755223967, 0.180637637, 0.074681345, 0.38680842, 0.0563404
53]
 [6.17134079, 5.135155005, 0.235030711, 0.11499132, 0.705497174, 0.08670925
1]
 [18.243834349, 16.193044479, 0.489724204, 0.285998011, 2.037062119, 0.1687
88726]
 [79.271057297, 61.960307251, 1.243274649, 0.929840005, 7.864935792, 0.8242
78293]
 [162.336014733, 136.256573405, 2.205805275, 1.986816065, 16.210675453, 0.5
86152358]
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
0.000818 seconds (2.62 k allocations: 303.117 KiB)
  0.001467 seconds (6.26 k allocations: 498.234 KiB)
  0.000780 seconds (2.88 k allocations: 321.914 KiB)
  0.001520 seconds (7.05 k allocations: 554.156 KiB)
  0.195267 seconds (438.81 k allocations: 24.551 MiB, 93.44% compilation ti
me)
(n, ts) = (2, [0.000513376, 0.001162741, 0.000528285, 0.001411884])
  3.386344 seconds (8.12 M allocations: 407.270 MiB, 2.39% gc time, 99.91% 
compilation time)
  0.002601 seconds (7.27 k allocations: 691.484 KiB)
  3.530626 seconds (8.24 M allocations: 413.589 MiB, 4.06% gc time, 99.89% 
compilation time)
  0.003027 seconds (9.56 k allocations: 874.562 KiB)
  6.935733 seconds (16.40 M allocations: 825.595 MiB, 3.23% gc time, 99.63%
 compilation time)
(n, ts) = (3, [0.001741081, 0.002300684, 0.002605763, 0.002829279])
  3.354845 seconds (8.12 M allocations: 407.583 MiB, 1.04% gc time, 99.82% 
compilation time)
  0.004450 seconds (9.34 k allocations: 1.076 MiB)
  3.423877 seconds (8.24 M allocations: 413.606 MiB, 1.34% gc time, 99.71% 
compilation time)
  0.005363 seconds (12.81 k allocations: 1.390 MiB)
  6.814988 seconds (16.41 M allocations: 828.698 MiB, 1.19% gc time, 99.23%
 compilation time)
(n, ts) = (4, [0.004918248, 0.004244459, 0.008527215, 0.005256486])
  3.088235 seconds (6.36 M allocations: 308.110 MiB, 0.58% gc time, 99.47% 
compilation time)
  0.008622 seconds (11.82 k allocations: 1.752 MiB)
  3.125067 seconds (6.65 M allocations: 322.625 MiB, 0.98% gc time, 99.15% 
compilation time)
  0.009813 seconds (15.79 k allocations: 2.196 MiB)
  6.294303 seconds (13.07 M allocations: 642.696 MiB, 0.77% gc time, 98.03%
 compilation time)
(n, ts) = (5, [0.015290091, 0.008449957, 0.025475718, 0.009567049])
  3.085461 seconds (6.36 M allocations: 309.512 MiB, 0.99% gc time, 99.15% 
compilation time)
  0.014697 seconds (14.84 k allocations: 2.851 MiB)
  3.388342 seconds (6.65 M allocations: 324.173 MiB, 5.29% gc time, 98.60% 
compilation time)
  0.016413 seconds (19.22 k allocations: 3.435 MiB)
  6.611604 seconds (13.09 M allocations: 653.107 MiB, 3.17% gc time, 96.80%
 compilation time)
(n, ts) = (6, [0.025782589, 0.014391372, 0.046677258, 0.016147872])
  3.063310 seconds (6.15 M allocations: 301.172 MiB, 0.65% gc time, 97.25% 
compilation time)
  0.024684 seconds (18.31 k allocations: 4.441 MiB)
  3.238200 seconds (6.44 M allocations: 316.069 MiB, 0.91% gc time, 95.80% 
compilation time)
  0.038041 seconds (24.02 k allocations: 5.329 MiB, 27.89% gc time)
  6.636788 seconds (12.69 M allocations: 647.597 MiB, 0.90% gc time, 91.63%
 compilation time)
(n, ts) = (7, [0.083370965, 0.024010974, 0.135253135, 0.026176719])
  0.117370 seconds (6.68 k allocations: 7.847 MiB)
  0.036303 seconds (22.37 k allocations: 6.775 MiB)
  0.235964 seconds (9.42 k allocations: 8.803 MiB, 5.10% gc time)
  0.040298 seconds (29.68 k allocations: 8.027 MiB)
  0.852024 seconds (137.64 k allocations: 63.485 MiB, 1.41% gc time)
(n, ts) = (8, [0.11650515, 0.036871302, 0.224863159, 0.04034103])
  0.233787 seconds (7.60 k allocations: 12.132 MiB, 2.26% gc time)
  0.059838 seconds (26.96 k allocations: 10.094 MiB)
  0.414040 seconds (10.59 k allocations: 13.440 MiB)
  0.069032 seconds (35.59 k allocations: 11.846 MiB, 7.50% gc time)
  1.554276 seconds (162.83 k allocations: 95.604 MiB, 1.02% gc time)
(n, ts) = (9, [0.230423832, 0.063721102, 0.416284768, 0.062766577])
  0.406407 seconds (8.63 k allocations: 17.904 MiB)
  0.089541 seconds (34.24 k allocations: 14.590 MiB)
  0.719888 seconds (11.95 k allocations: 19.640 MiB)
  0.094874 seconds (43.36 k allocations: 16.735 MiB)
  2.652464 seconds (197.71 k allocations: 138.318 MiB, 0.81% gc time)
(n, ts) = (10, [0.415204483, 0.093409028, 0.728474618, 0.099731445])
  1.253189 seconds (12.38 k allocations: 35.778 MiB, 0.43% gc time)
  0.218231 seconds (46.26 k allocations: 27.769 MiB, 21.21% gc time)
  2.108359 seconds (16.77 k allocations: 39.009 MiB)
  0.168013 seconds (57.55 k allocations: 31.298 MiB)
  7.600471 seconds (267.26 k allocations: 268.290 MiB, 2.58% gc time)
(n, ts) = (12, [1.257974859, 0.302595118, 2.11515445, 0.171712461])
  4.902650 seconds (17.57 k allocations: 84.743 MiB, 0.23% gc time)
  0.656379 seconds (92.09 k allocations: 64.771 MiB, 25.74% gc time)
  7.160026 seconds (22.38 k allocations: 90.209 MiB, 0.10% gc time)
  0.658031 seconds (105.84 k allocations: 71.092 MiB, 25.52% gc time)
 26.431696 seconds (477.11 k allocations: 622.210 MiB, 1.43% gc time)
(n, ts) = (15, [4.866776884, 0.473859367, 7.187219349, 0.521566075])
 10.215103 seconds (20.83 k allocations: 138.074 MiB, 0.54% gc time)
  0.698272 seconds (89.86 k allocations: 101.694 MiB, 7.54% gc time)
 14.381954 seconds (26.27 k allocations: 145.934 MiB, 0.38% gc time)
  0.889716 seconds (105.49 k allocations: 110.599 MiB, 21.09% gc time)
 52.410884 seconds (486.27 k allocations: 993.188 MiB, 1.48% gc time)
(n, ts) = (17, [10.359990029, 0.773545974, 14.420564582, 0.665643834])
12-element Vector{Vector{Float64}}:
 [0.000513376, 0.001162741, 0.000528285, 0.001411884]
 [0.001741081, 0.002300684, 0.002605763, 0.002829279]
 [0.004918248, 0.004244459, 0.008527215, 0.005256486]
 [0.015290091, 0.008449957, 0.025475718, 0.009567049]
 [0.025782589, 0.014391372, 0.046677258, 0.016147872]
 [0.083370965, 0.024010974, 0.135253135, 0.026176719]
 [0.11650515, 0.036871302, 0.224863159, 0.04034103]
 [0.230423832, 0.063721102, 0.416284768, 0.062766577]
 [0.415204483, 0.093409028, 0.728474618, 0.099731445]
 [1.257974859, 0.302595118, 2.11515445, 0.171712461]
 [4.866776884, 0.473859367, 7.187219349, 0.521566075]
 [10.359990029, 0.773545974, 14.420564582, 0.665643834]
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
0.002001 seconds (7.77 k allocations: 601.648 KiB)
  0.028580 seconds (731.12 k allocations: 29.436 MiB)
  0.003317 seconds (3.72 k allocations: 304.711 KiB)
  0.412088 seconds (2.76 M allocations: 126.308 MiB, 5.43% gc time, 64.98% 
compilation time: <1% of which was recompilation)
  0.001205 seconds (7.92 k allocations: 505.797 KiB)
  0.020115 seconds (542.11 k allocations: 21.820 MiB)
  0.002387 seconds (4.28 k allocations: 289.703 KiB)
  0.000939 seconds (2.45 k allocations: 238.438 KiB)
  0.001268 seconds (6.26 k allocations: 498.234 KiB)
  0.019165 seconds (507.76 k allocations: 20.479 MiB)
  0.002558 seconds (4.82 k allocations: 351.016 KiB)
  0.001061 seconds (2.95 k allocations: 303.797 KiB)
  0.001369 seconds (7.05 k allocations: 554.156 KiB)
  0.022465 seconds (599.37 k allocations: 24.151 MiB)
  0.002906 seconds (4.96 k allocations: 363.625 KiB)
  0.001195 seconds (3.08 k allocations: 316.406 KiB)
  1.222176 seconds (8.88 M allocations: 393.818 MiB, 1.83% gc time, 69.00% 
compilation time: <1% of which was recompilation)
(n, ts) = (2, [0.001829278, 0.026635083, 0.003235321, 0.001114329, 0.001008
888, 0.020995942, 0.002160578, 0.000726482, 0.001056869, 0.01836319, 0.0023
52522, 0.000785964, 0.001145107, 0.02221895, 0.002633436, 0.000854294])
  0.004295 seconds (11.05 k allocations: 1004.125 KiB)
  0.117027 seconds (2.55 M allocations: 106.424 MiB, 15.89% gc time)
  0.010059 seconds (5.18 k allocations: 563.648 KiB)
  0.003071 seconds (2.83 k allocations: 481.008 KiB)
  0.002662 seconds (9.12 k allocations: 700.953 KiB)
  0.057777 seconds (1.56 M allocations: 65.225 MiB)
  0.006023 seconds (7.07 k allocations: 534.281 KiB)
  0.001798 seconds (2.42 k allocations: 358.172 KiB)
  0.002780 seconds (7.27 k allocations: 691.484 KiB)
  0.051471 seconds (1.37 M allocations: 57.289 MiB)
  0.005586 seconds (7.81 k allocations: 618.625 KiB)
  0.001879 seconds (3.12 k allocations: 446.562 KiB)
  0.003332 seconds (9.56 k allocations: 874.562 KiB)
  0.081124 seconds (1.95 M allocations: 81.629 MiB, 11.24% gc time)
  0.007861 seconds (8.17 k allocations: 675.703 KiB)
  0.002410 seconds (3.48 k allocations: 503.641 KiB)
  0.723613 seconds (15.03 M allocations: 638.007 MiB, 8.61% gc time)
(n, ts) = (3, [0.004133528, 0.109310992, 0.009954807, 0.002842975, 0.002229
648, 0.065184295, 0.005893465, 0.001586286, 0.00232507, 0.050544732, 0.0054
4417, 0.001667791, 0.002914811, 0.079245897, 0.007585721, 0.002191807])
  0.009142 seconds (16.85 k allocations: 1.767 MiB)
  0.293063 seconds (7.58 M allocations: 304.288 MiB, 6.03% gc time)
  0.027898 seconds (7.17 k allocations: 1.049 MiB)
  0.007346 seconds (2.89 k allocations: 932.062 KiB)
  0.004521 seconds (11.41 k allocations: 1011.672 KiB)
  0.150730 seconds (3.97 M allocations: 159.384 MiB, 6.10% gc time)
  0.014553 seconds (11.01 k allocations: 865.328 KiB)
  0.003586 seconds (2.50 k allocations: 571.094 KiB)
  0.004643 seconds (9.34 k allocations: 1.076 MiB)
  0.134419 seconds (3.51 M allocations: 140.954 MiB, 6.35% gc time)
  0.013849 seconds (11.76 k allocations: 1.040 MiB)
  0.003746 seconds (3.21 k allocations: 774.406 KiB)
  0.005514 seconds (12.81 k allocations: 1.390 MiB)
  0.191046 seconds (5.07 M allocations: 203.633 MiB, 4.50% gc time)
  0.019227 seconds (12.31 k allocations: 1.167 MiB)
  0.004844 seconds (3.76 k allocations: 904.578 KiB)
  1.803994 seconds (40.46 M allocations: 1.605 GiB, 5.85% gc time)
(n, ts) = (4, [0.008712223, 0.290825928, 0.028538454, 0.007191953, 0.004048
577, 0.160458773, 0.014269678, 0.00342961, 0.004095236, 0.137265761, 0.0134
60329, 0.003533849, 0.005031746, 0.199603522, 0.018810199, 0.004752395])
  0.019482 seconds (23.88 k allocations: 3.024 MiB)
  0.686183 seconds (17.63 M allocations: 739.715 MiB, 7.62% gc time)
  0.064150 seconds (9.71 k allocations: 1.973 MiB)
  0.016608 seconds (2.90 k allocations: 1.718 MiB)
  0.008394 seconds (14.43 k allocations: 1.452 MiB)
  0.329982 seconds (8.68 M allocations: 363.899 MiB, 5.19% gc time)
  0.030363 seconds (16.08 k allocations: 1.352 MiB)
  0.007097 seconds (2.51 k allocations: 851.484 KiB)
  0.008564 seconds (11.82 k allocations: 1.752 MiB)
  0.296340 seconds (7.51 M allocations: 315.403 MiB, 8.73% gc time)
  0.027762 seconds (16.83 k allocations: 1.792 MiB)
  0.007256 seconds (3.22 k allocations: 1.276 MiB)
  0.009876 seconds (15.79 k allocations: 2.196 MiB)
  0.400702 seconds (10.23 M allocations: 429.553 MiB, 8.42% gc time)
  0.037835 seconds (17.45 k allocations: 2.018 MiB)
  0.009403 seconds (3.84 k allocations: 1.502 MiB)
  3.920796 seconds (88.38 M allocations: 3.654 GiB, 6.34% gc time)
(n, ts) = (5, [0.018902737, 0.676878704, 0.063942403, 0.024708474, 0.007791
985, 0.337101534, 0.030316807, 0.00699078, 0.007977417, 0.288876095, 0.0279
20286, 0.007064019, 0.009421845, 0.394326119, 0.03712097, 0.008953224])
  0.036395 seconds (32.51 k allocations: 5.009 MiB)
  1.371244 seconds (35.58 M allocations: 1.417 GiB, 6.90% gc time)
  0.129470 seconds (12.84 k allocations: 3.539 MiB)
  0.032521 seconds (3.01 k allocations: 3.254 MiB)
  0.014446 seconds (17.84 k allocations: 2.009 MiB)
  0.643251 seconds (16.54 M allocations: 673.918 MiB, 7.93% gc time)
  0.061345 seconds (22.27 k allocations: 1.952 MiB)
  0.012975 seconds (2.65 k allocations: 1.371 MiB)
  0.014916 seconds (14.84 k allocations: 2.851 MiB)
  0.550835 seconds (14.33 M allocations: 585.208 MiB, 6.38% gc time)
  0.053699 seconds (23.06 k allocations: 2.963 MiB)
  0.013345 seconds (3.40 k allocations: 2.386 MiB)
  0.016636 seconds (19.22 k allocations: 3.435 MiB)
  0.724442 seconds (18.74 M allocations: 765.022 MiB, 7.04% gc time)
  0.070954 seconds (23.75 k allocations: 3.311 MiB)
  0.016252 seconds (4.10 k allocations: 2.734 MiB)
  7.533888 seconds (170.75 M allocations: 6.857 GiB, 6.17% gc time)
(n, ts) = (6, [0.035688566, 1.369824156, 0.12943829, 0.032496397, 0.0138902
5, 0.632592314, 0.061536666, 0.012880822, 0.014315981, 0.560732635, 0.05366
4677, 0.013101411, 0.01600369, 0.726384106, 0.069120434, 0.016048644])
  0.060205 seconds (44.32 k allocations: 7.973 MiB)
  2.638059 seconds (67.44 M allocations: 2.828 GiB, 7.29% gc time)
  0.247194 seconds (16.57 k allocations: 5.928 MiB)
  0.057564 seconds (3.08 k allocations: 5.466 MiB)
  0.023419 seconds (21.87 k allocations: 2.699 MiB)
  1.126696 seconds (29.03 M allocations: 1.216 GiB, 7.42% gc time)
  0.103899 seconds (29.58 k allocations: 2.739 MiB)
  0.022409 seconds (2.65 k allocations: 1.805 MiB)
  0.023916 seconds (18.31 k allocations: 4.441 MiB)
  0.984767 seconds (25.12 M allocations: 1.055 GiB, 7.53% gc time)
  0.091523 seconds (30.37 k allocations: 4.686 MiB)
  0.022830 seconds (3.40 k allocations: 3.756 MiB)
  0.035255 seconds (24.02 k allocations: 5.329 MiB, 22.26% gc time)
  1.276388 seconds (32.71 M allocations: 1.373 GiB, 7.25% gc time)
  0.118958 seconds (31.25 k allocations: 5.250 MiB)
  0.036607 seconds (4.32 k allocations: 4.344 MiB, 22.41% gc time)
 13.726701 seconds (309.05 M allocations: 13.051 GiB, 6.59% gc time)
(n, ts) = (7, [0.05940394, 2.640875891, 0.247576857, 0.057211064, 0.0223442
1, 1.128505132, 0.105296175, 0.022235748, 0.023262231, 0.97529965, 0.091205
593, 0.022593529, 0.026105324, 1.274519129, 0.118670376, 0.02778965])
  0.094084 seconds (56.48 k allocations: 12.104 MiB)
  4.505783 seconds (113.76 M allocations: 4.643 GiB, 8.18% gc time)
  0.463448 seconds (20.80 k allocations: 9.457 MiB)
  0.095869 seconds (3.10 k allocations: 8.818 MiB)
  0.038850 seconds (27.74 k allocations: 3.642 MiB)
  1.929772 seconds (49.29 M allocations: 2.010 GiB, 7.35% gc time)
  0.181614 seconds (38.49 k allocations: 3.694 MiB)
  0.037737 seconds (3.14 k allocations: 2.405 MiB)
  0.037012 seconds (22.37 k allocations: 6.775 MiB)
  1.654662 seconds (41.36 M allocations: 1.691 GiB, 7.45% gc time)
  0.170443 seconds (38.82 k allocations: 7.118 MiB)
  0.037267 seconds (3.42 k allocations: 5.833 MiB)
  0.040389 seconds (29.68 k allocations: 8.027 MiB)
  2.133718 seconds (54.68 M allocations: 2.234 GiB, 7.36% gc time)
  0.199986 seconds (40.46 k allocations: 8.070 MiB)
  0.045603 seconds (5.04 k allocations: 6.775 MiB)
 23.563943 seconds (518.78 M allocations: 21.321 GiB, 7.29% gc time)
(n, ts) = (8, [0.093501311, 4.737224827, 0.459691812, 0.113745283, 0.035605
108, 1.917336051, 0.179212357, 0.037422745, 0.036114949, 1.623307615, 0.165
144422, 0.036989963, 0.048070998, 2.141226043, 0.209245037, 0.046305698])
  0.164810 seconds (77.71 k allocations: 18.331 MiB)
  7.566814 seconds (194.11 M allocations: 7.775 GiB, 7.20% gc time)
  0.749095 seconds (25.57 k allocations: 14.525 MiB, 1.16% gc time)
  0.169071 seconds (3.10 k allocations: 13.697 MiB, 2.79% gc time)
  0.056931 seconds (33.18 k allocations: 4.799 MiB)
  3.013477 seconds (76.92 M allocations: 3.079 GiB, 7.17% gc time)
  0.287132 seconds (48.05 k allocations: 4.906 MiB)
  0.059191 seconds (3.14 k allocations: 3.241 MiB)
  0.058126 seconds (26.96 k allocations: 10.094 MiB)
  2.532128 seconds (64.61 M allocations: 2.592 GiB, 7.41% gc time)
  0.256516 seconds (48.37 k allocations: 10.547 MiB)
  0.060215 seconds (3.42 k allocations: 8.885 MiB)
  0.063428 seconds (35.59 k allocations: 11.846 MiB)
  3.233233 seconds (82.58 M allocations: 3.312 GiB, 7.39% gc time)
  0.328610 seconds (50.12 k allocations: 11.834 MiB, 5.66% gc time)
  0.070713 seconds (5.17 k allocations: 10.172 MiB)
 38.427918 seconds (837.17 M allocations: 33.758 GiB, 7.35% gc time)
(n, ts) = (9, [0.169503064, 8.345710908, 0.758352133, 0.16436346, 0.0562909
28, 3.002289208, 0.285036107, 0.059013866, 0.057529604, 2.554458868, 0.2512
20076, 0.067632993, 0.062679837, 3.527404997, 0.306662267, 0.070850069])
  0.227246 seconds (88.67 k allocations: 25.629 MiB)
 12.346384 seconds (283.94 M allocations: 11.217 GiB, 6.78% gc time)
  1.074447 seconds (30.92 k allocations: 21.346 MiB)
  0.245475 seconds (3.11 k allocations: 20.294 MiB)
  0.081732 seconds (39.26 k allocations: 6.163 MiB)
  4.849375 seconds (115.02 M allocations: 4.540 GiB, 10.75% gc time)
  0.421440 seconds (58.72 k allocations: 6.333 MiB)
  0.088370 seconds (3.14 k allocations: 4.219 MiB)
  0.087723 seconds (34.24 k allocations: 14.590 MiB)
  4.214197 seconds (107.31 M allocations: 4.244 GiB, 7.38% gc time)
  0.428985 seconds (59.06 k allocations: 15.028 MiB)
  0.101603 seconds (3.43 k allocations: 12.918 MiB, 7.30% gc time)
  0.094581 seconds (43.36 k allocations: 16.735 MiB)
  5.146414 seconds (131.30 M allocations: 5.192 GiB, 7.32% gc time)
  0.509991 seconds (60.95 k allocations: 16.717 MiB)
  0.116514 seconds (5.43 k allocations: 14.695 MiB, 5.59% gc time)
 58.863425 seconds (1.28 G allocations: 50.729 GiB, 6.99% gc time)
(n, ts) = (10, [0.228913931, 11.111087751, 1.075483726, 0.246000818, 0.0800
48148, 4.504945936, 0.426878861, 0.087802644, 0.087249524, 4.248758537, 0.4
2545172, 0.093199847, 0.100312174, 5.467843511, 0.515728002, 0.109222564])
  0.476638 seconds (130.70 k allocations: 48.705 MiB, 0.70% gc time)
 24.322616 seconds (605.46 M allocations: 24.723 GiB, 8.38% gc time)
  2.346764 seconds (43.98 k allocations: 42.344 MiB, 0.37% gc time)
  0.566511 seconds (3.88 k allocations: 41.093 MiB, 8.73% gc time)
  0.152700 seconds (53.63 k allocations: 9.892 MiB)
  9.314653 seconds (232.58 M allocations: 9.488 GiB, 7.86% gc time)
  0.867169 seconds (83.75 k allocations: 10.304 MiB)
  0.181849 seconds (3.58 k allocations: 7.791 MiB, 4.81% gc time)
  0.160129 seconds (46.26 k allocations: 27.769 MiB, 2.48% gc time)
  8.369436 seconds (202.92 M allocations: 8.297 GiB, 9.85% gc time)
  0.798281 seconds (84.56 k allocations: 28.632 MiB, 1.16% gc time)
  0.228812 seconds (4.34 k allocations: 26.123 MiB, 21.51% gc time)
  0.312135 seconds (57.55 k allocations: 31.298 MiB, 46.82% gc time)
  9.975560 seconds (248.25 M allocations: 10.148 GiB, 7.91% gc time)
  0.981656 seconds (87.03 k allocations: 31.767 MiB)
  0.207897 seconds (6.91 k allocations: 29.370 MiB, 2.83% gc time)
118.461277 seconds (2.58 G allocations: 105.970 GiB, 7.79% gc time)
(n, ts) = (12, [0.506148031, 24.452231158, 2.341323227, 0.645482547, 0.1511
28421, 9.263342521, 0.867598866, 0.169775296, 0.15566708, 8.122277493, 0.79
4816997, 0.171936964, 0.166860103, 10.208524703, 0.95335781, 0.207091066])
  1.208515 seconds (208.00 k allocations: 109.810 MiB, 0.77% gc time)
 71.300854 seconds (1.77 G allocations: 70.051 GiB, 8.47% gc time)
  7.031443 seconds (66.77 k allocations: 99.456 MiB, 0.19% gc time)
  1.619281 seconds (3.91 k allocations: 97.275 MiB, 9.22% gc time)
  0.355107 seconds (79.55 k allocations: 18.627 MiB, 1.01% gc time)
 22.292491 seconds (555.84 M allocations: 21.948 GiB, 8.47% gc time)
  2.159641 seconds (129.27 k allocations: 19.305 MiB)
  0.425994 seconds (3.58 k allocations: 14.931 MiB, 1.85% gc time)
  0.477636 seconds (92.09 k allocations: 64.771 MiB, 1.97% gc time)
 21.886713 seconds (537.18 M allocations: 21.255 GiB, 9.30% gc time)
  2.174823 seconds (130.11 k allocations: 64.624 MiB, 0.32% gc time)
  0.682829 seconds (4.38 k allocations: 60.255 MiB, 28.65% gc time)
  0.500314 seconds (105.84 k allocations: 71.092 MiB)
 24.995023 seconds (620.90 M allocations: 24.564 GiB, 8.54% gc time)
  2.392495 seconds (133.03 k allocations: 70.394 MiB, 0.59% gc time)
  0.531830 seconds (7.34 k allocations: 66.108 MiB, 1.32% gc time)
322.037142 seconds (6.98 G allocations: 277.116 GiB, 7.78% gc time)
(n, ts) = (15, [1.283911855, 73.111041058, 7.08825727, 1.492715527, 0.36636
8544, 22.302639268, 2.185323177, 0.417789692, 0.470495755, 21.629684637, 2.
161366057, 0.485496309, 0.509056717, 25.283434045, 2.476579344, 0.716804824
])
  2.042489 seconds (248.17 k allocations: 173.700 MiB)
 95.591473 seconds (2.34 G allocations: 96.002 GiB, 8.97% gc time)
 10.162776 seconds (84.77 k allocations: 161.634 MiB, 0.12% gc time)
  2.227087 seconds (3.92 k allocations: 158.595 MiB, 0.32% gc time)
  0.578544 seconds (100.04 k allocations: 27.206 MiB)
 37.241054 seconds (909.30 M allocations: 37.346 GiB, 9.55% gc time)
  3.552564 seconds (165.25 k allocations: 28.298 MiB, 0.29% gc time)
  0.687170 seconds (3.59 k allocations: 22.209 MiB, 0.79% gc time)
  0.685012 seconds (89.86 k allocations: 101.694 MiB, 8.34% gc time)
 33.897462 seconds (822.71 M allocations: 33.865 GiB, 9.63% gc time)
  3.247792 seconds (166.09 k allocations: 103.419 MiB, 0.46% gc time)
  0.709949 seconds (4.39 k allocations: 97.333 MiB)
  0.659631 seconds (105.49 k allocations: 110.599 MiB, 0.92% gc time)
 40.348833 seconds (945.20 M allocations: 38.901 GiB, 9.20% gc time)
  3.936748 seconds (169.42 k allocations: 111.798 MiB, 1.54% gc time)
  0.813089 seconds (7.72 k allocations: 105.712 MiB, 0.71% gc time)
472.243666 seconds (10.03 G allocations: 414.577 GiB, 8.24% gc time)
(n, ts) = (17, [2.00756337, 96.734187956, 9.898478982, 2.439091896, 0.58209
9531, 36.890750395, 3.521268082, 0.686094195, 0.774315284, 33.671470995, 3.
482466811, 0.728811338, 0.670889488, 38.984224821, 3.970678745, 0.797605502
])
12-element Vector{Vector{Float64}}:
 [0.001829278, 0.026635083, 0.003235321, 0.001114329, 0.001008888, 0.020995
942, 0.002160578, 0.000726482, 0.001056869, 0.01836319, 0.002352522, 0.0007
85964, 0.001145107, 0.02221895, 0.002633436, 0.000854294]
 [0.004133528, 0.109310992, 0.009954807, 0.002842975, 0.002229648, 0.065184
295, 0.005893465, 0.001586286, 0.00232507, 0.050544732, 0.00544417, 0.00166
7791, 0.002914811, 0.079245897, 0.007585721, 0.002191807]
 [0.008712223, 0.290825928, 0.028538454, 0.007191953, 0.004048577, 0.160458
773, 0.014269678, 0.00342961, 0.004095236, 0.137265761, 0.013460329, 0.0035
33849, 0.005031746, 0.199603522, 0.018810199, 0.004752395]
 [0.018902737, 0.676878704, 0.063942403, 0.024708474, 0.007791985, 0.337101
534, 0.030316807, 0.00699078, 0.007977417, 0.288876095, 0.027920286, 0.0070
64019, 0.009421845, 0.394326119, 0.03712097, 0.008953224]
 [0.035688566, 1.369824156, 0.12943829, 0.032496397, 0.01389025, 0.63259231
4, 0.061536666, 0.012880822, 0.014315981, 0.560732635, 0.053664677, 0.01310
1411, 0.01600369, 0.726384106, 0.069120434, 0.016048644]
 [0.05940394, 2.640875891, 0.247576857, 0.057211064, 0.02234421, 1.12850513
2, 0.105296175, 0.022235748, 0.023262231, 0.97529965, 0.091205593, 0.022593
529, 0.026105324, 1.274519129, 0.118670376, 0.02778965]
 [0.093501311, 4.737224827, 0.459691812, 0.113745283, 0.035605108, 1.917336
051, 0.179212357, 0.037422745, 0.036114949, 1.623307615, 0.165144422, 0.036
989963, 0.048070998, 2.141226043, 0.209245037, 0.046305698]
 [0.169503064, 8.345710908, 0.758352133, 0.16436346, 0.056290928, 3.0022892
08, 0.285036107, 0.059013866, 0.057529604, 2.554458868, 0.251220076, 0.0676
32993, 0.062679837, 3.527404997, 0.306662267, 0.070850069]
 [0.228913931, 11.111087751, 1.075483726, 0.246000818, 0.080048148, 4.50494
5936, 0.426878861, 0.087802644, 0.087249524, 4.248758537, 0.42545172, 0.093
199847, 0.100312174, 5.467843511, 0.515728002, 0.109222564]
 [0.506148031, 24.452231158, 2.341323227, 0.645482547, 0.151128421, 9.26334
2521, 0.867598866, 0.169775296, 0.15566708, 8.122277493, 0.794816997, 0.171
936964, 0.166860103, 10.208524703, 0.95335781, 0.207091066]
 [1.283911855, 73.111041058, 7.08825727, 1.492715527, 0.366368544, 22.30263
9268, 2.185323177, 0.417789692, 0.470495755, 21.629684637, 2.161366057, 0.4
85496309, 0.509056717, 25.283434045, 2.476579344, 0.716804824]
 [2.00756337, 96.734187956, 9.898478982, 2.439091896, 0.582099531, 36.89075
0395, 3.521268082, 0.686094195, 0.774315284, 33.671470995, 3.482466811, 0.7
28811338, 0.670889488, 38.984224821, 3.970678745, 0.797605502]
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
0.001005 seconds (7.28 k allocations: 319.312 KiB)
  0.001834 seconds (6.97 k allocations: 247.094 KiB)
  0.000988 seconds (9.43 k allocations: 405.562 KiB)
  0.002201 seconds (8.32 k allocations: 284.125 KiB)
  0.122585 seconds (515.11 k allocations: 25.294 MiB, 90.16% compilation ti
me)
(n, ts) = (2, [0.000703347, 0.00166705, 0.000837192, 0.002041411])
  0.001867 seconds (11.21 k allocations: 475.344 KiB)
  0.004752 seconds (12.46 k allocations: 453.969 KiB)
  0.002092 seconds (15.21 k allocations: 618.906 KiB)
  0.005639 seconds (15.56 k allocations: 538.469 KiB)
  0.029050 seconds (109.44 k allocations: 4.119 MiB)
(n, ts) = (3, [0.001784023, 0.0048079, 0.002112567, 0.005639222])
  0.002926 seconds (13.55 k allocations: 577.656 KiB)
  0.010197 seconds (17.89 k allocations: 671.438 KiB)
  0.002809 seconds (16.26 k allocations: 667.281 KiB)
  0.010290 seconds (20.04 k allocations: 728.656 KiB)
  0.052800 seconds (136.04 k allocations: 5.209 MiB)
(n, ts) = (4, [0.002908901, 0.01031809, 0.002755409, 0.010301446])
  0.005034 seconds (15.82 k allocations: 674.000 KiB)
  0.018068 seconds (24.53 k allocations: 962.938 KiB)
  0.004049 seconds (18.01 k allocations: 728.969 KiB)
  0.017712 seconds (26.79 k allocations: 1021.594 KiB)
  0.089399 seconds (170.85 k allocations: 6.659 MiB)
(n, ts) = (5, [0.004937078, 0.018066651, 0.003993203, 0.017246733])
  0.009097 seconds (19.61 k allocations: 842.484 KiB)
  0.033093 seconds (33.08 k allocations: 1.275 MiB)
  0.006417 seconds (21.76 k allocations: 869.672 KiB)
  0.028028 seconds (35.91 k allocations: 1.344 MiB)
  0.152591 seconds (221.27 k allocations: 8.626 MiB)
(n, ts) = (6, [0.008954086, 0.032811195, 0.006245567, 0.02764356])
  0.013971 seconds (22.45 k allocations: 964.422 KiB)
  0.053283 seconds (42.32 k allocations: 1.692 MiB)
  0.008069 seconds (22.60 k allocations: 907.047 KiB)
  0.041394 seconds (44.08 k allocations: 1.731 MiB)
  0.235084 seconds (263.46 k allocations: 10.545 MiB)
(n, ts) = (7, [0.014008364, 0.053880877, 0.008007235, 0.042111086])
  0.024051 seconds (28.34 k allocations: 1.193 MiB)
  0.089518 seconds (54.51 k allocations: 2.163 MiB)
  0.013020 seconds (35.38 k allocations: 1.257 MiB)
  0.062436 seconds (64.20 k allocations: 2.399 MiB)
  0.381897 seconds (365.41 k allocations: 14.068 MiB)
(n, ts) = (8, [0.023993901, 0.09180781, 0.01278536, 0.063952377])
  0.038485 seconds (34.60 k allocations: 1.443 MiB)
  0.160909 seconds (68.48 k allocations: 2.699 MiB)
  0.016703 seconds (36.66 k allocations: 1.325 MiB)
  0.090431 seconds (74.45 k allocations: 2.834 MiB)
  0.604665 seconds (428.94 k allocations: 16.645 MiB)
(n, ts) = (9, [0.037992666, 0.154706463, 0.016787861, 0.088255529])
  0.058447 seconds (39.46 k allocations: 1.668 MiB)
  0.216158 seconds (81.91 k allocations: 3.240 MiB)
  0.021115 seconds (32.61 k allocations: 1.296 MiB)
  0.121084 seconds (79.65 k allocations: 3.164 MiB)
  0.830543 seconds (467.81 k allocations: 18.777 MiB)
(n, ts) = (10, [0.0581056, 0.213605762, 0.021044643, 0.120578305])
  0.134665 seconds (53.48 k allocations: 2.261 MiB)
  0.429398 seconds (115.78 k allocations: 4.666 MiB)
  0.043851 seconds (50.52 k allocations: 1.957 MiB)
  0.264694 seconds (119.00 k allocations: 4.729 MiB)
  1.742481 seconds (678.11 k allocations: 27.269 MiB)
(n, ts) = (12, [0.133997238, 0.435467394, 0.043465084, 0.256324107])
  0.413622 seconds (78.77 k allocations: 3.339 MiB)
  1.092869 seconds (177.69 k allocations: 7.100 MiB)
  0.079840 seconds (61.42 k allocations: 2.428 MiB)
  0.508213 seconds (172.20 k allocations: 6.918 MiB)
  4.201428 seconds (980.73 k allocations: 39.612 MiB)
(n, ts) = (15, [0.413027989, 1.106566302, 0.079043813, 0.507419183])
  0.736329 seconds (98.57 k allocations: 4.185 MiB)
  1.859537 seconds (226.44 k allocations: 9.223 MiB)
  0.101572 seconds (61.78 k allocations: 2.495 MiB)
  0.646494 seconds (207.07 k allocations: 8.658 MiB, 2.91% gc time)
  6.693570 seconds (1.19 M allocations: 49.165 MiB, 0.28% gc time)
(n, ts) = (17, [0.73724224, 1.844294087, 0.101089158, 0.666206837])
12-element Vector{Vector{Float64}}:
 [0.000703347, 0.00166705, 0.000837192, 0.002041411]
 [0.001784023, 0.0048079, 0.002112567, 0.005639222]
 [0.002908901, 0.01031809, 0.002755409, 0.010301446]
 [0.004937078, 0.018066651, 0.003993203, 0.017246733]
 [0.008954086, 0.032811195, 0.006245567, 0.02764356]
 [0.014008364, 0.053880877, 0.008007235, 0.042111086]
 [0.023993901, 0.09180781, 0.01278536, 0.063952377]
 [0.037992666, 0.154706463, 0.016787861, 0.088255529]
 [0.0581056, 0.213605762, 0.021044643, 0.120578305]
 [0.133997238, 0.435467394, 0.043465084, 0.256324107]
 [0.413027989, 1.106566302, 0.079043813, 0.507419183]
 [0.73724224, 1.844294087, 0.101089158, 0.666206837]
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
0.001147 seconds (7.28 k allocations: 319.312 KiB)
  0.001417 seconds (7.57 k allocations: 431.719 KiB)
  0.001060 seconds (9.43 k allocations: 405.562 KiB)
  0.001328 seconds (9.23 k allocations: 500.547 KiB)
  0.001033 seconds (4.20 k allocations: 340.203 KiB)
  0.002472 seconds (12.29 k allocations: 859.484 KiB)
  0.151893 seconds (777.34 k allocations: 39.125 MiB, 88.92% compilation ti
me)
(n, ts) = (2, [0.000995583, 0.001122063, 0.000909529, 0.001193339, 0.000858
151, 0.002352793])
  0.001944 seconds (11.21 k allocations: 475.344 KiB)
  0.002330 seconds (11.08 k allocations: 622.289 KiB)
  0.002297 seconds (15.21 k allocations: 618.906 KiB)
  0.002617 seconds (14.04 k allocations: 738.133 KiB)
  0.001859 seconds (5.87 k allocations: 528.719 KiB)
  0.005534 seconds (17.58 k allocations: 1.310 MiB)
  0.033023 seconds (150.79 k allocations: 8.512 MiB)
(n, ts) = (3, [0.001818547, 0.002257332, 0.002206526, 0.002624711, 0.001672
18, 0.005373005])
  0.003177 seconds (13.55 k allocations: 577.656 KiB)
  0.003375 seconds (12.58 k allocations: 719.195 KiB)
  0.003440 seconds (16.26 k allocations: 667.281 KiB)
  0.003553 seconds (14.59 k allocations: 798.555 KiB)
  0.002383 seconds (5.96 k allocations: 656.812 KiB)
  0.007989 seconds (19.81 k allocations: 1.638 MiB)
  0.047657 seconds (166.31 k allocations: 10.019 MiB)
(n, ts) = (4, [0.003013651, 0.003292188, 0.003196658, 0.003488183, 0.002335
561, 0.007980115])
  0.005483 seconds (15.82 k allocations: 674.000 KiB)
  0.005622 seconds (14.86 k allocations: 878.914 KiB)
  0.004422 seconds (18.01 k allocations: 728.969 KiB)
  0.004818 seconds (15.91 k allocations: 905.945 KiB)
  0.003608 seconds (6.06 k allocations: 873.594 KiB)
  0.012035 seconds (21.37 k allocations: 2.023 MiB)
  0.072019 seconds (184.90 k allocations: 12.043 MiB)
(n, ts) = (5, [0.005408642, 0.005587094, 0.004274899, 0.004783594, 0.003576
981, 0.01196961])
  0.009879 seconds (19.61 k allocations: 842.484 KiB)
  0.009131 seconds (17.34 k allocations: 1.014 MiB)
  0.006601 seconds (21.76 k allocations: 869.672 KiB)
  0.007027 seconds (18.20 k allocations: 1.056 MiB)
  0.005482 seconds (6.28 k allocations: 1.170 MiB)
  0.017972 seconds (23.74 k allocations: 2.472 MiB)
  0.112724 seconds (214.69 k allocations: 14.833 MiB)
(n, ts) = (6, [0.009580037, 0.009278973, 0.006639653, 0.006793317, 0.005378
177, 0.018538939])
  0.014309 seconds (22.45 k allocations: 964.422 KiB)
  0.014389 seconds (20.43 k allocations: 1.205 MiB)
  0.008232 seconds (22.60 k allocations: 907.047 KiB)
  0.008813 seconds (19.19 k allocations: 1.184 MiB)
  0.009698 seconds (6.69 k allocations: 1.632 MiB)
  0.023975 seconds (25.23 k allocations: 2.881 MiB)
  0.191589 seconds (234.01 k allocations: 17.523 MiB, 14.42% gc time)
(n, ts) = (7, [0.014101502, 0.014061996, 0.008156107, 0.041963286, 0.009377
368, 0.023910082])
  0.023238 seconds (28.34 k allocations: 1.193 MiB)
  0.021345 seconds (24.21 k allocations: 1.466 MiB)
  0.012829 seconds (35.38 k allocations: 1.257 MiB)
  0.011483 seconds (23.20 k allocations: 1.532 MiB)
  0.012925 seconds (6.53 k allocations: 2.099 MiB)
  0.032045 seconds (27.65 k allocations: 3.521 MiB)
  0.228034 seconds (291.43 k allocations: 22.200 MiB)
(n, ts) = (8, [0.02317806, 0.021329125, 0.012662638, 0.01157628, 0.01290235
, 0.032004974])
  0.038308 seconds (34.60 k allocations: 1.443 MiB)
  0.034575 seconds (29.32 k allocations: 1.767 MiB)
  0.016765 seconds (36.66 k allocations: 1.325 MiB)
  0.015234 seconds (24.51 k allocations: 1.756 MiB)
  0.023449 seconds (6.75 k allocations: 2.812 MiB)
  0.042673 seconds (28.99 k allocations: 4.115 MiB)
  0.341138 seconds (322.50 k allocations: 26.499 MiB)
(n, ts) = (9, [0.038074894, 0.034339892, 0.016643896, 0.01514132, 0.0232986
39, 0.042160222])
  0.058880 seconds (39.46 k allocations: 1.668 MiB)
  0.052734 seconds (32.80 k allocations: 1.979 MiB)
  0.021855 seconds (32.61 k allocations: 1.296 MiB)
  0.019255 seconds (24.71 k allocations: 1.836 MiB)
  0.032877 seconds (6.90 k allocations: 3.714 MiB)
  0.055679 seconds (31.60 k allocations: 4.678 MiB)
  0.483065 seconds (337.00 k allocations: 30.406 MiB)
(n, ts) = (10, [0.058761237, 0.052918568, 0.021604518, 0.01939651, 0.032963
655, 0.055659708])
  0.135307 seconds (53.48 k allocations: 2.261 MiB)
  0.116680 seconds (44.00 k allocations: 2.711 MiB)
  0.043979 seconds (50.52 k allocations: 1.957 MiB)
  0.043206 seconds (38.96 k allocations: 2.897 MiB)
  0.042865 seconds (8.14 k allocations: 6.319 MiB)
  0.112088 seconds (37.24 k allocations: 6.043 MiB, 17.48% gc time)
  0.962468 seconds (465.50 k allocations: 44.439 MiB, 2.04% gc time)
(n, ts) = (12, [0.133758414, 0.116230506, 0.043871806, 0.043571075, 0.04270
8333, 0.087628114])
  0.413480 seconds (78.77 k allocations: 3.339 MiB)
  0.354956 seconds (63.87 k allocations: 4.032 MiB)
  0.078942 seconds (61.42 k allocations: 2.428 MiB)
  0.077538 seconds (48.44 k allocations: 4.223 MiB)
  0.106152 seconds (9.11 k allocations: 13.119 MiB)
  0.157231 seconds (43.74 k allocations: 8.799 MiB)
  2.387004 seconds (611.54 k allocations: 71.946 MiB, 0.40% gc time)
(n, ts) = (15, [0.412372349, 0.355227729, 0.078245451, 0.077742485, 0.10613
0359, 0.168035984])
  0.741506 seconds (98.57 k allocations: 4.185 MiB)
  0.646690 seconds (79.33 k allocations: 4.987 MiB)
  0.101590 seconds (61.78 k allocations: 2.495 MiB)
  0.097722 seconds (48.09 k allocations: 4.933 MiB)
  0.171958 seconds (9.85 k allocations: 20.181 MiB)
  0.220658 seconds (47.57 k allocations: 11.249 MiB)
  3.963593 seconds (691.20 k allocations: 96.123 MiB, 0.18% gc time)
(n, ts) = (17, [0.736539896, 0.644319611, 0.101341345, 0.097595193, 0.18180
7708, 0.220729021])
12-element Vector{Vector{Float64}}:
 [0.000995583, 0.001122063, 0.000909529, 0.001193339, 0.000858151, 0.002352
793]
 [0.001818547, 0.002257332, 0.002206526, 0.002624711, 0.00167218, 0.0053730
05]
 [0.003013651, 0.003292188, 0.003196658, 0.003488183, 0.002335561, 0.007980
115]
 [0.005408642, 0.005587094, 0.004274899, 0.004783594, 0.003576981, 0.011969
61]
 [0.009580037, 0.009278973, 0.006639653, 0.006793317, 0.005378177, 0.018538
939]
 [0.014101502, 0.014061996, 0.008156107, 0.041963286, 0.009377368, 0.023910
082]
 [0.02317806, 0.021329125, 0.012662638, 0.01157628, 0.01290235, 0.032004974
]
 [0.038074894, 0.034339892, 0.016643896, 0.01514132, 0.023298639, 0.0421602
22]
 [0.058761237, 0.052918568, 0.021604518, 0.01939651, 0.032963655, 0.0556597
08]
 [0.133758414, 0.116230506, 0.043871806, 0.043571075, 0.042708333, 0.087628
114]
 [0.412372349, 0.355227729, 0.078245451, 0.077742485, 0.106130359, 0.168035
984]
 [0.736539896, 0.644319611, 0.101341345, 0.097595193, 0.181807708, 0.220729
021]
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

The Brusselator's stiffness grows with the grid refinement (the diffusion rate
scales as `1/dx^2 ∝ N^2`), so sweeping the size also sweeps the stiffness. This
measures the gradient accuracy of each adjoint configuration at the benchmark
tolerances against a tight (`abstol = reltol = 1e-12`) reference. The reference
is cross-validated at every size by computing it with two completely
independent implementations (the CVODES C adjoint and the native
`GaussAdjoint`); the printed `agreement` is their relative difference, which
was at most ~3e-10 at every size in the latest run.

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



## Peak Memory Benchmarks

Measures the memory consumed by each sensitivity computation. Each configuration runs
in a separate subprocess. We measure current RSS (from `/proc/self/statm`) before and
after the computation to isolate the memory used by the sensitivity solve from the
large fixed cost of package loading.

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
(n, result) = (2, (rss_before = 1210.80859375, rss_after = 1371.73828125, d
elta_mib = 160.9296875, timing = 0.000497126))
(n, result) = (4, (rss_before = 1210.60546875, rss_after = 1375.7734375, de
lta_mib = 165.16796875, timing = 0.016443494))
(n, result) = (6, (rss_before = 1219.265625, rss_after = 1387.21484375, del
ta_mib = 167.94921875, timing = 0.169504371))
(n, result) = (8, (rss_before = 1227.29296875, rss_after = 1386.7109375, de
lta_mib = 159.41796875, timing = 0.843435102))
(n, result) = (10, (rss_before = 1213.484375, rss_after = 1390.6796875, del
ta_mib = 177.1953125, timing = 3.184165815))
(n, result) = (12, (rss_before = 1221.0546875, rss_after = 1425.2265625, de
lta_mib = 204.171875, timing = 11.149074671))
6-element Vector{@NamedTuple{rss_before::Float64, rss_after::Float64, delta
_mib::Float64, timing::Float64}}:
 (rss_before = 1210.80859375, rss_after = 1371.73828125, delta_mib = 160.92
96875, timing = 0.000497126)
 (rss_before = 1210.60546875, rss_after = 1375.7734375, delta_mib = 165.167
96875, timing = 0.016443494)
 (rss_before = 1219.265625, rss_after = 1387.21484375, delta_mib = 167.9492
1875, timing = 0.169504371)
 (rss_before = 1227.29296875, rss_after = 1386.7109375, delta_mib = 159.417
96875, timing = 0.843435102)
 (rss_before = 1213.484375, rss_after = 1390.6796875, delta_mib = 177.19531
25, timing = 3.184165815)
 (rss_before = 1221.0546875, rss_after = 1425.2265625, delta_mib = 204.1718
75, timing = 11.149074671)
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
(n, result) = (2, (rss_before = 1225.63671875, rss_after = 1328.0234375, de
lta_mib = 102.38671875, timing = 0.001407056))
(n, result) = (4, (rss_before = 1215.484375, rss_after = 1330.328125, delta
_mib = 114.84375, timing = 0.075038026))
(n, result) = (6, (rss_before = 1206.5, rss_after = 1335.95703125, delta_mi
b = 129.45703125, timing = 0.630293491))
(n, result) = (8, (rss_before = 1198.71875, rss_after = 1319.87109375, delt
a_mib = 121.15234375, timing = 1.656746312))
(n, result) = (10, (rss_before = 1187.30078125, rss_after = 1304.8203125, d
elta_mib = 117.51953125, timing = 7.309175646))
(n, result) = (12, (rss_before = 1205.58203125, rss_after = 1340.2734375, d
elta_mib = 134.69140625, timing = 19.833771933))
6-element Vector{@NamedTuple{rss_before::Float64, rss_after::Float64, delta
_mib::Float64, timing::Float64}}:
 (rss_before = 1225.63671875, rss_after = 1328.0234375, delta_mib = 102.386
71875, timing = 0.001407056)
 (rss_before = 1215.484375, rss_after = 1330.328125, delta_mib = 114.84375,
 timing = 0.075038026)
 (rss_before = 1206.5, rss_after = 1335.95703125, delta_mib = 129.45703125,
 timing = 0.630293491)
 (rss_before = 1198.71875, rss_after = 1319.87109375, delta_mib = 121.15234
375, timing = 1.656746312)
 (rss_before = 1187.30078125, rss_after = 1304.8203125, delta_mib = 117.519
53125, timing = 7.309175646)
 (rss_before = 1205.58203125, rss_after = 1340.2734375, delta_mib = 134.691
40625, timing = 19.833771933)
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
(name, n, result) = ("Interp user-Jacobian", 2, (rss_before = 1198.03125, r
ss_after = 1417.203125, delta_mib = 219.171875, timing = 0.002386719))
(name, n, result) = ("Interp user-Jacobian", 4, (rss_before = 1218.87890625
, rss_after = 1435.80859375, delta_mib = 216.9296875, timing = 0.123460535)
)
(name, n, result) = ("Interp user-Jacobian", 6, (rss_before = 1224.7734375,
 rss_after = 1423.9453125, delta_mib = 199.171875, timing = 0.322719566))
(name, n, result) = ("Interp user-Jacobian", 8, (rss_before = 1213.02734375
, rss_after = 1425.03515625, delta_mib = 212.0078125, timing = 1.649498072)
)
(name, n, result) = ("Interp user-Jacobian", 10, (rss_before = 1215.2851562
5, rss_after = 1434.828125, delta_mib = 219.54296875, timing = 6.14248994))
(name, n, result) = ("Interp user-Jacobian", 12, (rss_before = 1220.0664062
5, rss_after = 1445.921875, delta_mib = 225.85546875, timing = 18.299445231
))
(name, n, result) = ("Interp AD-Jacobian", 2, (rss_before = 1213.6953125, r
ss_after = 1438.4609375, delta_mib = 224.765625, timing = 0.001376187))
(name, n, result) = ("Interp AD-Jacobian", 4, (rss_before = 1217.8671875, r
ss_after = 1406.09375, delta_mib = 188.2265625, timing = 0.016821263))
(name, n, result) = ("Interp AD-Jacobian", 6, (rss_before = 1222.53125, rss
_after = 1395.2421875, delta_mib = 172.7109375, timing = 0.346304428))
(name, n, result) = ("Interp AD-Jacobian", 8, (rss_before = 1213.99609375, 
rss_after = 1448.6953125, delta_mib = 234.69921875, timing = 0.903630228))
(name, n, result) = ("Interp AD-Jacobian", 10, (rss_before = 1224.66796875,
 rss_after = 1451.140625, delta_mib = 226.47265625, timing = 3.379998629))
(name, n, result) = ("Interp AD-Jacobian", 12, (rss_before = 1223.046875, r
ss_after = 1442.51953125, delta_mib = 219.47265625, timing = 10.779522276))
(name, n, result) = ("Quad user-Jacobian", 2, (rss_before = 1185.890625, rs
s_after = 1445.35546875, delta_mib = 259.46484375, timing = 0.000806453))
(name, n, result) = ("Quad user-Jacobian", 4, (rss_before = 1211.234375, rs
s_after = 1452.13671875, delta_mib = 240.90234375, timing = 0.003308632))
(name, n, result) = ("Quad user-Jacobian", 6, (rss_before = 1213.7265625, r
ss_after = 1452.91796875, delta_mib = 239.19140625, timing = 0.012607954))
(name, n, result) = ("Quad user-Jacobian", 8, (rss_before = 1213.00390625, 
rss_after = 1446.9296875, delta_mib = 233.92578125, timing = 0.040253125))
(name, n, result) = ("Quad user-Jacobian", 10, (rss_before = 1198.5234375, 
rss_after = 1490.9375, delta_mib = 292.4140625, timing = 0.10893283))
(name, n, result) = ("Quad user-Jacobian", 12, (rss_before = 1211.38671875,
 rss_after = 1473.9296875, delta_mib = 262.54296875, timing = 0.250494851))
(name, n, result) = ("Quad AD-Jacobian", 2, (rss_before = 1209.95703125, rs
s_after = 1495.48046875, delta_mib = 285.5234375, timing = 0.000681847))
(name, n, result) = ("Quad AD-Jacobian", 4, (rss_before = 1206.921875, rss_
after = 1459.9296875, delta_mib = 253.0078125, timing = 0.005092042))
(name, n, result) = ("Quad AD-Jacobian", 6, (rss_before = 1187.6328125, rss
_after = 1481.44140625, delta_mib = 293.80859375, timing = 0.032005155))
(name, n, result) = ("Quad AD-Jacobian", 8, (rss_before = 1194.55859375, rs
s_after = 1448.64453125, delta_mib = 254.0859375, timing = 0.198167048))
(name, n, result) = ("Quad AD-Jacobian", 10, (rss_before = 1186.59375, rss_
after = 1489.9921875, delta_mib = 303.3984375, timing = 0.768985037))
(name, n, result) = ("Quad AD-Jacobian", 12, (rss_before = 1214.58203125, r
ss_after = 1480.0, delta_mib = 265.41796875, timing = 1.577965483))
(name, n, result) = ("Gauss AD-Jacobian", 2, (rss_before = 1193.5859375, rs
s_after = 1420.33203125, delta_mib = 226.74609375, timing = 0.000814328))
(name, n, result) = ("Gauss AD-Jacobian", 4, (rss_before = 1214.0390625, rs
s_after = 1412.3359375, delta_mib = 198.296875, timing = 0.004021006))
(name, n, result) = ("Gauss AD-Jacobian", 6, (rss_before = 1189.37109375, r
ss_after = 1403.6640625, delta_mib = 214.29296875, timing = 0.03847914))
(name, n, result) = ("Gauss AD-Jacobian", 8, (rss_before = 1213.61328125, r
ss_after = 1390.609375, delta_mib = 176.99609375, timing = 0.126023211))
(name, n, result) = ("Gauss AD-Jacobian", 10, (rss_before = 1213.703125, rs
s_after = 1421.18359375, delta_mib = 207.48046875, timing = 0.656060279))
(name, n, result) = ("Gauss AD-Jacobian", 12, (rss_before = 1214.17578125, 
rss_after = 1442.98828125, delta_mib = 228.8125, timing = 1.33999678))
(name, n, result) = ("GaussKronrod AD-Jacobian", 2, (rss_before = 1212.9218
75, rss_after = 1403.109375, delta_mib = 190.1875, timing = 0.000817243))
(name, n, result) = ("GaussKronrod AD-Jacobian", 4, (rss_before = 1219.1562
5, rss_after = 1371.0234375, delta_mib = 151.8671875, timing = 0.00865685))
(name, n, result) = ("GaussKronrod AD-Jacobian", 6, (rss_before = 1213.4804
6875, rss_after = 1411.9453125, delta_mib = 198.46484375, timing = 0.068454
248))
(name, n, result) = ("GaussKronrod AD-Jacobian", 8, (rss_before = 1221.8554
6875, rss_after = 1419.734375, delta_mib = 197.87890625, timing = 0.3026809
26))
(name, n, result) = ("GaussKronrod AD-Jacobian", 10, (rss_before = 1212.675
78125, rss_after = 1429.30859375, delta_mib = 216.6328125, timing = 0.74718
622))
(name, n, result) = ("GaussKronrod AD-Jacobian", 12, (rss_before = 1213.570
3125, rss_after = 1458.33203125, delta_mib = 244.76171875, timing = 2.11295
6443))
6-element Vector{@NamedTuple{name::String, results::Vector{@NamedTuple{rss_
before::Float64, rss_after::Float64, delta_mib::Float64, timing::Float64}}}
}:
 (name = "Interp user-Jacobian", results = [(rss_before = 1198.03125, rss_a
fter = 1417.203125, delta_mib = 219.171875, timing = 0.002386719), (rss_bef
ore = 1218.87890625, rss_after = 1435.80859375, delta_mib = 216.9296875, ti
ming = 0.123460535), (rss_before = 1224.7734375, rss_after = 1423.9453125, 
delta_mib = 199.171875, timing = 0.322719566), (rss_before = 1213.02734375,
 rss_after = 1425.03515625, delta_mib = 212.0078125, timing = 1.649498072),
 (rss_before = 1215.28515625, rss_after = 1434.828125, delta_mib = 219.5429
6875, timing = 6.14248994), (rss_before = 1220.06640625, rss_after = 1445.9
21875, delta_mib = 225.85546875, timing = 18.299445231)])
 (name = "Interp AD-Jacobian", results = [(rss_before = 1213.6953125, rss_a
fter = 1438.4609375, delta_mib = 224.765625, timing = 0.001376187), (rss_be
fore = 1217.8671875, rss_after = 1406.09375, delta_mib = 188.2265625, timin
g = 0.016821263), (rss_before = 1222.53125, rss_after = 1395.2421875, delta
_mib = 172.7109375, timing = 0.346304428), (rss_before = 1213.99609375, rss
_after = 1448.6953125, delta_mib = 234.69921875, timing = 0.903630228), (rs
s_before = 1224.66796875, rss_after = 1451.140625, delta_mib = 226.47265625
, timing = 3.379998629), (rss_before = 1223.046875, rss_after = 1442.519531
25, delta_mib = 219.47265625, timing = 10.779522276)])
 (name = "Quad user-Jacobian", results = [(rss_before = 1185.890625, rss_af
ter = 1445.35546875, delta_mib = 259.46484375, timing = 0.000806453), (rss_
before = 1211.234375, rss_after = 1452.13671875, delta_mib = 240.90234375, 
timing = 0.003308632), (rss_before = 1213.7265625, rss_after = 1452.9179687
5, delta_mib = 239.19140625, timing = 0.012607954), (rss_before = 1213.0039
0625, rss_after = 1446.9296875, delta_mib = 233.92578125, timing = 0.040253
125), (rss_before = 1198.5234375, rss_after = 1490.9375, delta_mib = 292.41
40625, timing = 0.10893283), (rss_before = 1211.38671875, rss_after = 1473.
9296875, delta_mib = 262.54296875, timing = 0.250494851)])
 (name = "Quad AD-Jacobian", results = [(rss_before = 1209.95703125, rss_af
ter = 1495.48046875, delta_mib = 285.5234375, timing = 0.000681847), (rss_b
efore = 1206.921875, rss_after = 1459.9296875, delta_mib = 253.0078125, tim
ing = 0.005092042), (rss_before = 1187.6328125, rss_after = 1481.44140625, 
delta_mib = 293.80859375, timing = 0.032005155), (rss_before = 1194.5585937
5, rss_after = 1448.64453125, delta_mib = 254.0859375, timing = 0.198167048
), (rss_before = 1186.59375, rss_after = 1489.9921875, delta_mib = 303.3984
375, timing = 0.768985037), (rss_before = 1214.58203125, rss_after = 1480.0
, delta_mib = 265.41796875, timing = 1.577965483)])
 (name = "Gauss AD-Jacobian", results = [(rss_before = 1193.5859375, rss_af
ter = 1420.33203125, delta_mib = 226.74609375, timing = 0.000814328), (rss_
before = 1214.0390625, rss_after = 1412.3359375, delta_mib = 198.296875, ti
ming = 0.004021006), (rss_before = 1189.37109375, rss_after = 1403.6640625,
 delta_mib = 214.29296875, timing = 0.03847914), (rss_before = 1213.6132812
5, rss_after = 1390.609375, delta_mib = 176.99609375, timing = 0.126023211)
, (rss_before = 1213.703125, rss_after = 1421.18359375, delta_mib = 207.480
46875, timing = 0.656060279), (rss_before = 1214.17578125, rss_after = 1442
.98828125, delta_mib = 228.8125, timing = 1.33999678)])
 (name = "GaussKronrod AD-Jacobian", results = [(rss_before = 1212.921875, 
rss_after = 1403.109375, delta_mib = 190.1875, timing = 0.000817243), (rss_
before = 1219.15625, rss_after = 1371.0234375, delta_mib = 151.8671875, tim
ing = 0.00865685), (rss_before = 1213.48046875, rss_after = 1411.9453125, d
elta_mib = 198.46484375, timing = 0.068454248), (rss_before = 1221.85546875
, rss_after = 1419.734375, delta_mib = 197.87890625, timing = 0.302680926),
 (rss_before = 1212.67578125, rss_after = 1429.30859375, delta_mib = 216.63
28125, timing = 0.74718622), (rss_before = 1213.5703125, rss_after = 1458.3
3203125, delta_mib = 244.76171875, timing = 2.112956443)])
```



```julia
mem_params = n_to_param.(mem_sizes)

plt_mem1 = plot(title = "Brusselator Sensitivity Memory Scaling");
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
yaxis!(plt_mem1, "Memory (MiB)");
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
  [7da242da] Enzyme v0.13.233
  [6a86dc24] FiniteDiff v2.33.1
  [f6369f11] ForwardDiff v1.5.1
  [7ed4a6bd] LinearSolve v5.26.1
  [da2b9cff] Mooncake v0.5.81
  [1dea7af3] OrdinaryDiffEq v7.8.4
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.9.4
  [65888b18] ParameterizedFunctions v5.27.3
  [91a5bcdd] Plots v1.41.11
  [08abe8d2] PrettyTables v3.5.1
  [37e2e3b7] ReverseDiff v1.18.16
  [31c91b34] SciMLBenchmarks v0.2.3
  [1ed8b502] SciMLSensitivity v7.119.18
  [90137ffa] StaticArrays v1.9.26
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
  [47edcb42] ADTypes v1.25.1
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
  [ab4f0b2a] BFloat16s v0.6.5
  [aae01518] BandedMatrices v1.15.0
  [6e4b80f9] BenchmarkTools v1.8.0
  [e2ed5e7c] Bijections v0.2.2
  [b2a6c25c] BinaryHeaps v1.1.0
  [caf10ac8] BipartiteGraphs v0.1.16
  [8e7c35d0] BlockArrays v1.11.0
  [70df07ce] BracketingNonlinearSolve v1.17.0
  [fa961155] CEnum v1.0.0
  [8be319e6] Chain v1.0.0
  [082447d4] ChainRules v1.74.15
  [d360d2e6] ChainRulesCore v1.27.1
  [0ca39b1e] Chairmarks v1.3.1
  [35d6a980] ColorSchemes v3.32.0
  [3da002f7] ColorTypes v0.12.5
  [c3611d14] ColorVectorSpace v0.11.3
  [5ae59095] Colors v0.13.4
⌅ [861a8166] Combinatorics v1.0.2
  [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
  [f70d9fcc] CommonWorldInvalidations v1.2.3
  [34da2185] Compat v4.18.1
  [b152e2b5] CompositeTypes v0.1.4
  [a33af91c] CompositionsBase v0.1.2
  [2569d6c7] ConcreteStructs v0.2.10
  [187b0558] ConstructionBase v1.6.1
  [d38c429a] Contour v0.6.3
  [a8cc5b0e] Crayons v4.2.0
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [1313f7d8] DataFramesMeta v0.15.7
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [8bb1440f] DelimitedFiles v1.9.1
  [2b5f629d] DiffEqBase v7.23.3
  [459566f4] DiffEqCallbacks v4.20.1
  [77a26b50] DiffEqNoiseProcess v5.36.7
  [163ba53b] DiffResults v1.1.0
  [b552c78f] DiffRules v1.18.1
  [a0c0ee7d] DifferentiationInterface v0.7.22
  [a82114a7] DifferentiationInterfaceTest v0.11.0
  [8d63f2c5] DispatchDoctor v0.4.30
  [31c24e10] Distributions v0.25.136
⌅ [ffbed154] DocStringExtensions v0.9.5
  [5b8099bc] DomainSets v0.8.3
  [7c1d4256] DynamicPolynomials v0.7.1
  [4e289a0a] EnumX v1.0.7
  [7da242da] Enzyme v0.13.233
  [f151be2c] EnzymeCore v0.8.31
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [55351af7] ExproniconLite v0.10.16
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
  [a85aefff] FunctionMaps v0.1.2
  [f62d2435] FunctionProperties v1.2.1
  [069b7b12] FunctionWrappers v1.1.3
  [77dc65aa] FunctionWrappersWrappers v1.13.1
  [d9f16b24] Functors v0.5.5
  [46192b85] GPUArraysCore v0.2.2
⌃ [61eb1bfa] GPUCompiler v1.23.1
  [28b8d3ca] GR v0.73.30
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
  [2faa5264] LHLFactorization v2.6.0
  [929cbde3] LLVM v10.14.1
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.18
  [21706172] LazyJLLWrappers v1.2.7
⌃ [87fe0de2] LineSearch v0.1.22
  [7ed4a6bd] LinearSolve v5.26.1
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [1914dd2f] MacroTools v0.5.17
  [a3da1e36] MatchMaker v1.3.3
  [bb5d69b7] MaybeInplace v0.1.9
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
  [dbe65cb8] MistyClosures v2.1.0
  [961ee093] ModelingToolkit v11.49.1
⌃ [7771a370] ModelingToolkitBase v1.86.0
  [6bb917b9] ModelingToolkitTearing v1.20.10
  [da2b9cff] Mooncake v0.5.81
  [2e0e35c7] Moshi v0.3.13
  [46d2c3a1] MuladdMacro v0.2.8
  [102ac46a] MultivariatePolynomials v0.6.7
  [ffc61752] Mustache v1.1.0
  [d8a4904e] MutableArithmetics v1.9.5
  [872c559c] NNlib v0.9.62
  [77ba4419] NaNMath v1.2.0
  [8913a72c] NonlinearSolve v4.34.1
⌃ [be0214bd] NonlinearSolveBase v2.59.0
  [5959db7a] NonlinearSolveFirstOrder v2.11.3
  [9a2c21bd] NonlinearSolveQuasiNewton v1.17.2
  [26075421] NonlinearSolveSpectralMethods v1.9.1
  [d8793406] ObjectFile v0.6.5
  [6fe1bfb0] OffsetArrays v1.18.0
  [3bd65402] Optimisers v0.4.14
  [bac558e1] OrderedCollections v2.0.3
  [1dea7af3] OrdinaryDiffEq v7.8.4
  [6ad6398a] OrdinaryDiffEqBDF v2.7.1
⌃ [bbf590c4] OrdinaryDiffEqCore v4.23.4
  [50262376] OrdinaryDiffEqDefault v2.6.4
  [4302a76b] OrdinaryDiffEqDifferentiation v3.16.3
  [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.13.1
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.9.4
  [b4bd8bb3] OrdinaryDiffEqRosenbrockTableaus v2.4.2
  [2d112036] OrdinaryDiffEqSDIRK v2.11.3
  [b1df2697] OrdinaryDiffEqTsit5 v2.2.1
  [79d7bb75] OrdinaryDiffEqVerner v2.5.4
  [90014a1f] PDMats v0.11.41
  [65888b18] ParameterizedFunctions v5.27.3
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
  [27ebfcd6] Primes v0.5.7
  [92933f4c] ProgressMeter v1.13.0
  [43287f4e] PtrArrays v1.4.0
  [0c0d3e7f] PureKLU v1.8.0
  [1fd47b50] QuadGK v2.11.3
  [e6cf234a] RandomNumbers v1.6.0
  [a3311ec8] ReactantCore v0.1.28
  [988b38a3] ReadOnlyArrays v0.2.0
  [795d4caa] ReadOnlyDicts v1.0.1
  [c1ae055f] RealDot v0.1.0
  [3cdcf5f2] RecipesBase v1.4.0
  [01d81517] RecipesPipeline v0.6.12
  [731186ca] RecursiveArrayTools v4.8.0
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
  [ae5879a3] ResettableStacks v1.4.1
  [9fe22ead] RespecializeParams v1.3.1
  [37e2e3b7] ReverseDiff v1.18.16
  [79098fc4] Rmath v0.9.0
  [f2b01f46] Roots v3.0.18
  [7e49a35a] RuntimeGeneratedFunctions v0.5.28
  [9dfe8606] SCCNonlinearSolve v1.17.2
⌃ [0bca4576] SciMLBase v3.63.5
  [31c91b34] SciMLBenchmarks v0.2.3
  [19f34311] SciMLJacobianOperators v0.1.21
  [a6db7da4] SciMLLogging v2.1.1
  [c0aeaf25] SciMLOperators v1.31.0
  [431bcebd] SciMLPublic v1.3.1
  [1ed8b502] SciMLSensitivity v7.119.18
  [53ae85a6] SciMLStructures v1.10.7
  [7e506255] ScopedValues v1.6.2
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [992d4aef] Showoff v1.1.1
  [727e6d20] SimpleNonlinearSolve v2.15.2
  [699a6c99] SimpleTraits v0.9.6
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
  [a57abbd0] SparseColumnPivotedQR v2.2.1
  [dc90abb0] SparseInverseSubset v0.1.3
  [0a514795] SparseMatrixColorings v0.4.30
  [276daf66] SpecialFunctions v2.9.2
  [d9f839d0] SpecializedDeepcopy v0.3.1
  [0c0c59c1] StarAlgebras v0.4.7
  [64909d44] StateSelection v1.11.1
  [90137ffa] StaticArrays v1.9.26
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
  [2efcf032] SymbolicIndexingInterface v0.3.59
  [19f23fe9] SymbolicLimits v1.3.6
⌃ [d1185830] SymbolicUtils v4.58.3
⌃ [0c5d862f] Symbolics v7.55.1
  [9ce81f87] TableMetadataTools v0.1.0
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [62fd8b95] TensorCore v0.1.1
  [8ea1fca8] TermInterface v2.0.1
  [a759f4b9] TimerOutputs v1.2.3
  [9f7883ad] Tracker v0.2.39
  [e689c965] Tracy v0.1.6
  [781d530d] TruncatedStacktraces v1.4.0
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
  [1986cc42] Unitful v1.29.0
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
  [7cc45869] Enzyme_jll v0.0.320+0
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

