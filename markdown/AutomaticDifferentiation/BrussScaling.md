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
(n, t) = (2, 0.000476344)
(n, t) = (3, 0.003939021)
(n, t) = (4, 0.016408057)
(n, t) = (5, 0.057151517)
(n, t) = (6, 0.159848015)
(n, t) = (7, 0.42843562)
(n, t) = (8, 0.835749914)
(n, t) = (9, 1.818287971)
(n, t) = (10, 3.264387377)
(n, t) = (12, 11.273762208)
(n, t) = (15, 49.590521673)
11-element Vector{Float64}:
  0.000476344
  0.003939021
  0.016408057
  0.057151517
  0.159848015
  0.42843562
  0.835749914
  1.818287971
  3.264387377
 11.273762208
 49.590521673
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
(n, t) = (2, 0.001263977)
(n, t) = (3, 0.010916212)
(n, t) = (4, 0.040442261)
(n, t) = (5, 0.122775443)
(n, t) = (6, 0.314615093)
(n, t) = (7, 1.070897046)
(n, t) = (8, 1.647606952)
(n, t) = (9, 3.860387566)
(n, t) = (10, 7.087226301)
(n, t) = (12, 18.671487485)
10-element Vector{Float64}:
  0.001263977
  0.010916212
  0.040442261
  0.122775443
  0.314615093
  1.070897046
  1.647606952
  3.860387566
  7.087226301
 18.671487485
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
0.002349 seconds (9.69 k allocations: 1.127 MiB)
  0.001473 seconds (6.40 k allocations: 2.068 MiB)
  0.001836 seconds (7.77 k allocations: 601.648 KiB)
  0.000766 seconds (4.61 k allocations: 309.508 KiB)
  0.000631 seconds (2.32 k allocations: 240.523 KiB)
  0.001600 seconds (7.92 k allocations: 505.797 KiB)
  0.352347 seconds (1.21 M allocations: 69.770 MiB, 93.62% compilation time
: 5% of which was recompilation)
(n, ts) = (2, [0.002260286, 0.001200617, 0.001673303, 0.000588957, 0.000463
97, 0.001169318])
  0.009672 seconds (14.82 k allocations: 2.068 MiB)
  3.623719 seconds (8.57 M allocations: 415.272 MiB, 0.99% gc time, 99.83% 
compilation time)
  0.004535 seconds (11.05 k allocations: 1004.125 KiB)
  0.001505 seconds (5.63 k allocations: 555.992 KiB)
  3.699428 seconds (7.48 M allocations: 358.677 MiB, 0.85% gc time, 99.93% 
compilation time)
  0.002547 seconds (9.12 k allocations: 700.953 KiB)
  7.370697 seconds (16.14 M allocations: 784.539 MiB, 0.91% gc time, 99.24%
 compilation time)
(n, ts) = (3, [0.009402942, 0.005232313, 0.004288262, 0.001442276, 0.001701
988, 0.002404249])
  0.035805 seconds (22.95 k allocations: 4.013 MiB)
  3.699776 seconds (8.58 M allocations: 416.349 MiB, 1.76% gc time, 99.36% 
compilation time)
  0.009478 seconds (16.85 k allocations: 1.767 MiB)
  0.003134 seconds (7.46 k allocations: 1.062 MiB)
  3.756666 seconds (7.48 M allocations: 358.930 MiB, 3.05% gc time, 99.84% 
compilation time)
  0.004834 seconds (11.41 k allocations: 1011.672 KiB)
  7.594545 seconds (16.19 M allocations: 793.886 MiB, 2.37% gc time, 97.79%
 compilation time)
(n, ts) = (4, [0.03553397, 0.022766946, 0.009130749, 0.003039234, 0.0052737
02, 0.004619751])
  0.117254 seconds (32.80 k allocations: 6.989 MiB)
  3.440078 seconds (7.60 M allocations: 369.986 MiB, 0.54% gc time, 97.55% 
compilation time)
  0.019813 seconds (23.88 k allocations: 3.024 MiB)
  0.006748 seconds (9.88 k allocations: 1.943 MiB)
  3.689098 seconds (7.47 M allocations: 358.991 MiB, 0.45% gc time, 99.58% 
compilation time)
  0.008719 seconds (14.43 k allocations: 1.452 MiB)
  7.563463 seconds (15.25 M allocations: 760.282 MiB, 0.81% gc time, 92.94%
 compilation time)
(n, ts) = (5, [0.11614768, 0.100031546, 0.01929214, 0.006700527, 0.01456850
1, 0.007976907])
  0.314057 seconds (44.87 k allocations: 12.115 MiB)
  3.705682 seconds (7.62 M allocations: 372.502 MiB, 0.75% gc time, 93.46% 
compilation time)
  0.037282 seconds (32.51 k allocations: 5.009 MiB)
  0.012673 seconds (12.62 k allocations: 3.544 MiB)
  3.955061 seconds (7.47 M allocations: 359.730 MiB, 0.78% gc time, 98.95% 
compilation time)
  0.014780 seconds (17.84 k allocations: 2.009 MiB)
  8.716351 seconds (15.33 M allocations: 784.834 MiB, 0.67% gc time, 84.63%
 compilation time)
(n, ts) = (6, [0.322736664, 0.243936059, 0.036799301, 0.012699244, 0.040105
979, 0.014492845])
  0.829144 seconds (61.38 k allocations: 19.871 MiB, 1.59% gc time)
  3.516504 seconds (6.54 M allocations: 323.710 MiB, 0.70% gc time, 88.45% 
compilation time)
  0.110513 seconds (44.32 k allocations: 7.973 MiB, 44.92% gc time)
  0.024715 seconds (15.84 k allocations: 5.745 MiB)
  0.765207 seconds (798.44 k allocations: 41.469 MiB, 92.36% compilation ti
me)
  0.023494 seconds (21.87 k allocations: 2.699 MiB)
  6.634893 seconds (7.65 M allocations: 448.828 MiB, 1.32% gc time, 57.53% 
compilation time)
(n, ts) = (7, [0.789981626, 0.404536748, 0.059542712, 0.024705883, 0.057375
181, 0.023014425])
  1.734694 seconds (78.41 k allocations: 30.024 MiB, 6.48% gc time)
  1.326108 seconds (24.26 k allocations: 11.839 MiB)
  0.095089 seconds (56.48 k allocations: 12.104 MiB)
  0.052261 seconds (20.64 k allocations: 9.058 MiB, 21.77% gc time)
  0.198382 seconds (7.29 k allocations: 4.438 MiB)
  0.036067 seconds (27.74 k allocations: 3.642 MiB)
  6.758488 seconds (431.75 k allocations: 143.078 MiB, 1.83% gc time)
(n, ts) = (8, [1.620907657, 1.321023187, 0.093832039, 0.040330525, 0.198108
051, 0.035587129])
  3.194429 seconds (101.17 k allocations: 45.370 MiB, 0.17% gc time)
  2.756252 seconds (30.76 k allocations: 18.222 MiB)
  0.164741 seconds (77.71 k allocations: 18.331 MiB)
  0.070352 seconds (24.99 k allocations: 13.637 MiB)
  0.391572 seconds (8.38 k allocations: 6.514 MiB)
  0.056557 seconds (33.18 k allocations: 4.799 MiB)
 13.301366 seconds (554.48 k allocations: 214.612 MiB, 0.19% gc time)
(n, ts) = (9, [3.19741541, 2.7733444, 0.167545465, 0.074455184, 0.39171449,
 0.056347817])
  6.021356 seconds (123.47 k allocations: 67.514 MiB, 0.16% gc time)
  5.108743 seconds (37.14 k allocations: 26.805 MiB, 0.09% gc time)
  0.231282 seconds (88.67 k allocations: 25.629 MiB, 2.08% gc time)
  0.111837 seconds (29.86 k allocations: 20.842 MiB)
  0.711665 seconds (9.60 k allocations: 9.240 MiB)
  0.080937 seconds (39.26 k allocations: 6.163 MiB)
 24.709043 seconds (658.10 k allocations: 313.255 MiB, 0.74% gc time)
(n, ts) = (10, [6.029381187, 5.100190574, 0.288109367, 0.225264151, 0.70956
1553, 0.083840004])
 18.010336 seconds (182.00 k allocations: 130.722 MiB, 0.08% gc time)
 16.521796 seconds (56.12 k allocations: 53.349 MiB, 0.04% gc time)
  0.893939 seconds (130.70 k allocations: 48.705 MiB, 14.78% gc time)
  0.258028 seconds (41.41 k allocations: 40.373 MiB, 4.83% gc time)
  2.061355 seconds (12.71 k allocations: 17.474 MiB)
  0.172216 seconds (53.63 k allocations: 9.892 MiB)
 75.233615 seconds (955.25 k allocations: 601.897 MiB, 0.31% gc time)
(n, ts) = (12, [17.978744761, 16.17477064, 0.595392968, 0.334814213, 2.0439
36985, 0.180776007])
 78.899867 seconds (318.81 k allocations: 330.212 MiB, 0.24% gc time)
 61.589298 seconds (85.30 k allocations: 125.502 MiB, 0.01% gc time)
  1.200571 seconds (208.00 k allocations: 109.810 MiB, 0.65% gc time)
  1.034100 seconds (62.16 k allocations: 96.884 MiB, 11.87% gc time)
  7.703012 seconds (17.89 k allocations: 39.448 MiB, 0.07% gc time)
  0.353624 seconds (79.55 k allocations: 18.627 MiB)
302.369931 seconds (1.55 M allocations: 1.408 GiB, 0.26% gc time)
(n, ts) = (15, [78.827307732, 62.133383402, 1.246910453, 0.920397515, 8.051
478046, 0.402341018])
166.561631 seconds (491.58 k allocations: 489.048 MiB, 0.21% gc time)
139.202417 seconds (108.36 k allocations: 203.993 MiB, 0.14% gc time)
  2.156701 seconds (248.17 k allocations: 173.700 MiB, 6.47% gc time)
  1.994540 seconds (116.42 k allocations: 149.915 MiB, 2.60% gc time)
 16.360766 seconds (21.99 k allocations: 63.019 MiB, 0.02% gc time)
  0.613122 seconds (100.04 k allocations: 27.206 MiB, 0.90% gc time)
654.373187 seconds (2.18 M allocations: 2.163 GiB, 0.21% gc time)
(n, ts) = (17, [169.60019128, 136.751956463, 2.236090848, 1.992934881, 16.3
10579483, 0.584476967])
12-element Vector{Vector{Float64}}:
 [0.002260286, 0.001200617, 0.001673303, 0.000588957, 0.00046397, 0.0011693
18]
 [0.009402942, 0.005232313, 0.004288262, 0.001442276, 0.001701988, 0.002404
249]
 [0.03553397, 0.022766946, 0.009130749, 0.003039234, 0.005273702, 0.0046197
51]
 [0.11614768, 0.100031546, 0.01929214, 0.006700527, 0.014568501, 0.00797690
7]
 [0.322736664, 0.243936059, 0.036799301, 0.012699244, 0.040105979, 0.014492
845]
 [0.789981626, 0.404536748, 0.059542712, 0.024705883, 0.057375181, 0.023014
425]
 [1.620907657, 1.321023187, 0.093832039, 0.040330525, 0.198108051, 0.035587
129]
 [3.19741541, 2.7733444, 0.167545465, 0.074455184, 0.39171449, 0.056347817]
 [6.029381187, 5.100190574, 0.288109367, 0.225264151, 0.709561553, 0.083840
004]
 [17.978744761, 16.17477064, 0.595392968, 0.334814213, 2.043936985, 0.18077
6007]
 [78.827307732, 62.133383402, 1.246910453, 0.920397515, 8.051478046, 0.4023
41018]
 [169.60019128, 136.751956463, 2.236090848, 1.992934881, 16.310579483, 0.58
4476967]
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
0.000787 seconds (2.62 k allocations: 303.117 KiB)
  0.001535 seconds (6.26 k allocations: 498.234 KiB)
  0.000925 seconds (2.88 k allocations: 321.914 KiB)
  0.001998 seconds (7.05 k allocations: 554.156 KiB)
  0.194069 seconds (438.81 k allocations: 24.551 MiB, 92.92% compilation ti
me)
(n, ts) = (2, [0.000524345, 0.001170099, 0.000592313, 0.001459498])
  3.319482 seconds (8.12 M allocations: 407.268 MiB, 2.34% gc time, 99.91% 
compilation time)
  0.002520 seconds (7.27 k allocations: 691.484 KiB)
  3.484964 seconds (8.24 M allocations: 413.579 MiB, 3.78% gc time, 99.89% 
compilation time)
  0.003007 seconds (9.56 k allocations: 874.562 KiB)
  6.823822 seconds (16.40 M allocations: 825.583 MiB, 3.07% gc time, 99.62%
 compilation time)
(n, ts) = (3, [0.001719201, 0.002413747, 0.002530028, 0.002940256])
  3.256398 seconds (8.12 M allocations: 407.584 MiB, 1.35% gc time, 99.83% 
compilation time)
  0.004355 seconds (9.34 k allocations: 1.076 MiB)
  3.337282 seconds (8.24 M allocations: 413.527 MiB, 0.92% gc time, 99.74% 
compilation time)
  0.005343 seconds (12.81 k allocations: 1.390 MiB)
  6.627838 seconds (16.41 M allocations: 828.620 MiB, 1.13% gc time, 99.27%
 compilation time)
(n, ts) = (4, [0.00418753, 0.004180979, 0.007580105, 0.005151239])
  3.252864 seconds (6.36 M allocations: 308.193 MiB, 1.02% gc time, 99.57% 
compilation time)
  0.008458 seconds (11.82 k allocations: 1.752 MiB)
  3.190056 seconds (6.65 M allocations: 322.630 MiB, 2.10% gc time, 98.95% 
compilation time)
  0.009854 seconds (15.79 k allocations: 2.196 MiB)
  6.528483 seconds (13.07 M allocations: 642.783 MiB, 1.54% gc time, 97.96%
 compilation time)
(n, ts) = (5, [0.013283371, 0.008156928, 0.032622062, 0.009627518])
  3.257477 seconds (6.36 M allocations: 309.451 MiB, 3.66% gc time, 98.77% 
compilation time)
  0.015143 seconds (14.84 k allocations: 2.851 MiB)
  3.193783 seconds (6.65 M allocations: 324.136 MiB, 0.94% gc time, 98.09% 
compilation time)
  0.016358 seconds (19.22 k allocations: 3.435 MiB)
  6.616234 seconds (13.09 M allocations: 653.008 MiB, 2.26% gc time, 95.98%
 compilation time)
(n, ts) = (6, [0.038602443, 0.015012949, 0.060115013, 0.016147893])
  3.023842 seconds (6.15 M allocations: 301.173 MiB, 0.99% gc time, 97.75% 
compilation time)
  0.023968 seconds (18.31 k allocations: 4.441 MiB)
  3.087368 seconds (6.44 M allocations: 316.133 MiB, 0.89% gc time, 96.11% 
compilation time)
  0.026703 seconds (24.02 k allocations: 5.329 MiB)
  6.397202 seconds (12.69 M allocations: 647.661 MiB, 1.06% gc time, 92.59%
 compilation time)
(n, ts) = (7, [0.066272711, 0.023523311, 0.115817466, 0.025964888])
  0.185622 seconds (6.68 k allocations: 7.847 MiB)
  0.036231 seconds (22.37 k allocations: 6.775 MiB)
  0.294791 seconds (9.42 k allocations: 8.803 MiB)
  0.040473 seconds (29.68 k allocations: 8.027 MiB)
  1.132165 seconds (137.64 k allocations: 63.484 MiB, 1.02% gc time)
(n, ts) = (8, [0.187079579, 0.048131476, 0.296675872, 0.039688132])
  0.370240 seconds (7.60 k allocations: 12.132 MiB, 1.31% gc time)
  0.058447 seconds (26.96 k allocations: 10.094 MiB)
  0.550141 seconds (10.59 k allocations: 13.440 MiB)
  0.063581 seconds (35.59 k allocations: 11.846 MiB)
  2.099594 seconds (162.83 k allocations: 95.604 MiB, 0.69% gc time)
(n, ts) = (9, [0.368758044, 0.062550474, 0.558633385, 0.063037549])
  0.667258 seconds (8.63 k allocations: 17.904 MiB, 0.75% gc time)
  0.092705 seconds (34.24 k allocations: 14.590 MiB, 4.89% gc time)
  0.993592 seconds (11.95 k allocations: 19.640 MiB, 0.53% gc time)
  0.138456 seconds (43.36 k allocations: 16.735 MiB, 31.10% gc time)
  3.724274 seconds (197.73 k allocations: 138.319 MiB, 1.55% gc time)
(n, ts) = (10, [0.662728744, 0.086979124, 0.984194715, 0.093888677])
  2.161091 seconds (12.38 k allocations: 35.778 MiB, 6.19% gc time)
  0.157853 seconds (46.26 k allocations: 27.769 MiB, 1.88% gc time)
  2.940515 seconds (16.77 k allocations: 39.009 MiB, 0.10% gc time)
  0.215654 seconds (57.55 k allocations: 31.298 MiB, 1.42% gc time)
 10.842797 seconds (267.27 k allocations: 268.290 MiB, 1.42% gc time)
(n, ts) = (12, [2.073206184, 0.158936991, 2.947688524, 0.182954569])
  7.907974 seconds (17.57 k allocations: 84.743 MiB, 0.12% gc time)
  0.471157 seconds (92.09 k allocations: 64.771 MiB, 1.03% gc time)
 10.429293 seconds (22.38 k allocations: 90.209 MiB, 0.43% gc time)
  0.546494 seconds (105.84 k allocations: 71.092 MiB, 1.37% gc time)
 38.869043 seconds (477.11 k allocations: 622.210 MiB, 0.94% gc time)
(n, ts) = (15, [7.992152816, 0.476388716, 10.545567371, 0.494991498])
 16.023068 seconds (20.83 k allocations: 138.076 MiB, 0.98% gc time)
  0.657468 seconds (89.86 k allocations: 101.694 MiB, 0.73% gc time)
 20.841703 seconds (26.27 k allocations: 145.936 MiB, 0.79% gc time)
  0.824487 seconds (105.49 k allocations: 110.599 MiB, 17.13% gc time)
 76.606193 seconds (486.27 k allocations: 993.191 MiB, 0.92% gc time)
(n, ts) = (17, [16.186359979, 0.640219368, 20.751337201, 0.676397898])
12-element Vector{Vector{Float64}}:
 [0.000524345, 0.001170099, 0.000592313, 0.001459498]
 [0.001719201, 0.002413747, 0.002530028, 0.002940256]
 [0.00418753, 0.004180979, 0.007580105, 0.005151239]
 [0.013283371, 0.008156928, 0.032622062, 0.009627518]
 [0.038602443, 0.015012949, 0.060115013, 0.016147893]
 [0.066272711, 0.023523311, 0.115817466, 0.025964888]
 [0.187079579, 0.048131476, 0.296675872, 0.039688132]
 [0.368758044, 0.062550474, 0.558633385, 0.063037549]
 [0.662728744, 0.086979124, 0.984194715, 0.093888677]
 [2.073206184, 0.158936991, 2.947688524, 0.182954569]
 [7.992152816, 0.476388716, 10.545567371, 0.494991498]
 [16.186359979, 0.640219368, 20.751337201, 0.676397898]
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
0.001960 seconds (7.77 k allocations: 601.648 KiB)
  0.029197 seconds (731.12 k allocations: 29.436 MiB)
  0.003897 seconds (3.72 k allocations: 304.711 KiB)
  0.391350 seconds (2.76 M allocations: 126.308 MiB, 68.76% compilation tim
e: <1% of which was recompilation)
  0.001415 seconds (7.92 k allocations: 505.797 KiB)
  0.025979 seconds (542.11 k allocations: 21.820 MiB)
  0.002415 seconds (4.28 k allocations: 289.703 KiB)
  0.000979 seconds (2.45 k allocations: 238.438 KiB)
  0.001230 seconds (6.26 k allocations: 498.234 KiB)
  0.019143 seconds (507.76 k allocations: 20.479 MiB)
  0.002408 seconds (4.82 k allocations: 351.016 KiB)
  0.001016 seconds (2.95 k allocations: 303.797 KiB)
  0.001258 seconds (7.05 k allocations: 554.156 KiB)
  0.022062 seconds (599.37 k allocations: 24.151 MiB)
  0.002693 seconds (4.96 k allocations: 363.625 KiB)
  0.001151 seconds (3.08 k allocations: 316.406 KiB)
  1.381201 seconds (8.88 M allocations: 393.810 MiB, 12.93% gc time, 60.75%
 compilation time: <1% of which was recompilation)
(n, ts) = (2, [0.00170309, 0.080177573, 0.003524704, 0.001109374, 0.0011043
85, 0.146861136, 0.002160647, 0.000721698, 0.00097577, 0.019698898, 0.00216
183, 0.00076429, 0.001160831, 0.022243835, 0.002475505, 0.000913473])
  0.004301 seconds (11.05 k allocations: 1004.125 KiB)
  0.108402 seconds (2.55 M allocations: 106.424 MiB)
  0.009943 seconds (5.18 k allocations: 563.648 KiB)
  0.003026 seconds (2.83 k allocations: 481.008 KiB)
  0.002723 seconds (9.12 k allocations: 700.953 KiB)
  0.056907 seconds (1.56 M allocations: 65.225 MiB)
  0.006415 seconds (7.07 k allocations: 534.281 KiB)
  0.001758 seconds (2.42 k allocations: 358.172 KiB)
  0.002753 seconds (7.27 k allocations: 691.484 KiB)
  0.049389 seconds (1.37 M allocations: 57.289 MiB)
  0.006124 seconds (7.81 k allocations: 618.625 KiB)
  0.001876 seconds (3.12 k allocations: 446.562 KiB)
  0.003161 seconds (9.56 k allocations: 874.562 KiB)
  0.070282 seconds (1.95 M allocations: 81.629 MiB)
  0.007868 seconds (8.17 k allocations: 675.703 KiB)
  0.002355 seconds (3.48 k allocations: 503.641 KiB)
  0.731212 seconds (15.03 M allocations: 638.006 MiB, 8.03% gc time)
(n, ts) = (3, [0.004156703, 0.119003348, 0.009817529, 0.002882086, 0.002542
492, 0.073592171, 0.00596809, 0.00156091, 0.002304821, 0.06040706, 0.005790
872, 0.001679645, 0.00271595, 0.080601779, 0.007648064, 0.002099712])
  0.009253 seconds (16.85 k allocations: 1.767 MiB)
  0.285063 seconds (7.58 M allocations: 304.288 MiB, 5.78% gc time)
  0.028674 seconds (7.17 k allocations: 1.049 MiB)
  0.007308 seconds (2.89 k allocations: 932.062 KiB)
  0.004498 seconds (11.41 k allocations: 1011.672 KiB)
  0.149121 seconds (3.97 M allocations: 159.384 MiB, 5.63% gc time)
  0.014209 seconds (11.01 k allocations: 865.328 KiB)
  0.003552 seconds (2.50 k allocations: 571.094 KiB)
  0.004668 seconds (9.34 k allocations: 1.076 MiB)
  0.141600 seconds (3.51 M allocations: 140.954 MiB, 11.67% gc time)
  0.013889 seconds (11.76 k allocations: 1.040 MiB)
  0.003697 seconds (3.21 k allocations: 774.406 KiB)
  0.005458 seconds (12.81 k allocations: 1.390 MiB)
  0.188263 seconds (5.07 M allocations: 203.633 MiB, 4.28% gc time)
  0.019277 seconds (12.31 k allocations: 1.167 MiB)
  0.004957 seconds (3.76 k allocations: 904.578 KiB)
  1.789042 seconds (40.46 M allocations: 1.605 GiB, 5.98% gc time)
(n, ts) = (4, [0.008715148, 0.29469219, 0.032760945, 0.007418949, 0.0040043
74, 0.148276943, 0.014070594, 0.003336007, 0.004160229, 0.132817113, 0.0136
83432, 0.003595339, 0.004950909, 0.198298517, 0.018988, 0.004651301])
  0.019549 seconds (23.88 k allocations: 3.024 MiB)
  0.671684 seconds (17.63 M allocations: 739.715 MiB, 7.10% gc time)
  0.065076 seconds (9.71 k allocations: 1.973 MiB)
  0.016680 seconds (2.90 k allocations: 1.718 MiB)
  0.008476 seconds (14.43 k allocations: 1.452 MiB)
  0.329317 seconds (8.68 M allocations: 363.899 MiB, 7.24% gc time)
  0.030239 seconds (16.08 k allocations: 1.352 MiB)
  0.006997 seconds (2.51 k allocations: 851.484 KiB)
  0.008591 seconds (11.82 k allocations: 1.752 MiB)
  0.290509 seconds (7.51 M allocations: 315.403 MiB, 8.06% gc time)
  0.029140 seconds (16.83 k allocations: 1.792 MiB)
  0.007275 seconds (3.22 k allocations: 1.276 MiB)
  0.009691 seconds (15.79 k allocations: 2.196 MiB)
  0.386676 seconds (10.23 M allocations: 429.553 MiB, 6.05% gc time)
  0.038967 seconds (17.45 k allocations: 2.018 MiB)
  0.009214 seconds (3.84 k allocations: 1.502 MiB)
  3.879944 seconds (88.38 M allocations: 3.654 GiB, 6.29% gc time)
(n, ts) = (5, [0.018926844, 0.676798694, 0.065300902, 0.016425601, 0.007843
836, 0.334552078, 0.029993974, 0.006894284, 0.008107736, 0.289513368, 0.029
044451, 0.007100366, 0.009258859, 0.393748934, 0.038209104, 0.008986362])
  0.036399 seconds (32.51 k allocations: 5.009 MiB)
  1.355107 seconds (35.58 M allocations: 1.417 GiB, 7.09% gc time)
  0.134318 seconds (12.84 k allocations: 3.539 MiB)
  0.032913 seconds (3.01 k allocations: 3.254 MiB)
  0.014404 seconds (17.84 k allocations: 2.009 MiB)
  0.620814 seconds (16.54 M allocations: 673.918 MiB, 6.32% gc time)
  0.058069 seconds (22.27 k allocations: 1.952 MiB)
  0.012881 seconds (2.65 k allocations: 1.371 MiB)
  0.014699 seconds (14.84 k allocations: 2.851 MiB)
  0.551318 seconds (14.33 M allocations: 585.208 MiB, 7.14% gc time)
  0.061988 seconds (23.06 k allocations: 2.963 MiB, 12.60% gc time)
  0.013269 seconds (3.40 k allocations: 2.386 MiB)
  0.016297 seconds (19.22 k allocations: 3.435 MiB)
  0.710136 seconds (18.74 M allocations: 765.022 MiB, 6.60% gc time)
  0.067947 seconds (23.75 k allocations: 3.311 MiB)
  0.016267 seconds (4.10 k allocations: 2.734 MiB)
  7.446348 seconds (170.75 M allocations: 6.857 GiB, 6.10% gc time)
(n, ts) = (6, [0.036003941, 1.35586793, 0.1399882, 0.032799703, 0.013671908
, 0.628822624, 0.061080958, 0.012559068, 0.014173231, 0.54051615, 0.0532832
09, 0.013034489, 0.015762603, 0.71603417, 0.067546579, 0.015953615])
  0.060051 seconds (44.32 k allocations: 7.973 MiB)
  2.606605 seconds (67.44 M allocations: 2.828 GiB, 7.15% gc time)
  0.252515 seconds (16.57 k allocations: 5.928 MiB)
  0.077609 seconds (3.08 k allocations: 5.466 MiB, 9.75% gc time)
  0.024227 seconds (21.87 k allocations: 2.699 MiB)
  1.122040 seconds (29.03 M allocations: 1.216 GiB, 6.85% gc time)
  0.111000 seconds (29.58 k allocations: 2.739 MiB)
  0.022099 seconds (2.65 k allocations: 1.805 MiB)
  0.024202 seconds (18.31 k allocations: 4.441 MiB)
  0.963250 seconds (25.12 M allocations: 1.055 GiB, 7.22% gc time)
  0.102244 seconds (30.37 k allocations: 4.686 MiB, 7.85% gc time)
  0.023871 seconds (3.40 k allocations: 3.756 MiB)
  0.027287 seconds (24.02 k allocations: 5.329 MiB)
  1.282822 seconds (32.71 M allocations: 1.373 GiB, 7.20% gc time)
  0.124411 seconds (31.25 k allocations: 5.250 MiB)
  0.029234 seconds (4.32 k allocations: 4.344 MiB)
 13.712201 seconds (309.05 M allocations: 13.051 GiB, 6.47% gc time)
(n, ts) = (7, [0.068102565, 2.596905042, 0.258784668, 0.071518513, 0.022301
905, 1.118466926, 0.111888042, 0.021810182, 0.02348019, 0.967071884, 0.0987
52371, 0.023440875, 0.026660071, 1.280973771, 0.123938115, 0.028929163])
  0.104253 seconds (56.48 k allocations: 12.104 MiB)
  4.718863 seconds (113.76 M allocations: 4.643 GiB, 10.76% gc time)
  0.435862 seconds (20.80 k allocations: 9.457 MiB)
  0.097856 seconds (3.10 k allocations: 8.818 MiB)
  0.035858 seconds (27.74 k allocations: 3.642 MiB)
  1.880958 seconds (49.29 M allocations: 2.010 GiB, 7.24% gc time)
  0.172056 seconds (38.49 k allocations: 3.694 MiB)
  0.044883 seconds (3.14 k allocations: 2.405 MiB, 17.24% gc time)
  0.035963 seconds (22.37 k allocations: 6.775 MiB)
  1.583969 seconds (41.36 M allocations: 1.691 GiB, 6.99% gc time)
  0.153759 seconds (38.82 k allocations: 7.118 MiB)
  0.037205 seconds (3.42 k allocations: 5.833 MiB)
  0.047807 seconds (29.68 k allocations: 8.027 MiB, 14.27% gc time)
  2.092551 seconds (54.68 M allocations: 2.234 GiB, 7.19% gc time)
  0.208598 seconds (40.46 k allocations: 8.070 MiB, 3.78% gc time)
  0.045941 seconds (5.04 k allocations: 6.775 MiB)
 23.048362 seconds (518.78 M allocations: 21.321 GiB, 7.21% gc time)
(n, ts) = (8, [0.107261134, 4.37145911, 0.435892201, 0.10554839, 0.03545886
7, 1.87561455, 0.170824536, 0.036986054, 0.035474486, 1.592830042, 0.155452
633, 0.037315028, 0.03939965, 2.090146479, 0.199756293, 0.045797112])
  0.167964 seconds (77.71 k allocations: 18.331 MiB, 3.25% gc time)
  7.770321 seconds (194.11 M allocations: 7.775 GiB, 9.27% gc time)
  0.739801 seconds (25.57 k allocations: 14.525 MiB, 1.07% gc time)
  0.167214 seconds (3.10 k allocations: 13.697 MiB, 1.96% gc time)
  0.056286 seconds (33.18 k allocations: 4.799 MiB)
  2.938688 seconds (76.92 M allocations: 3.079 GiB, 7.15% gc time)
  0.270369 seconds (48.05 k allocations: 4.906 MiB)
  0.067610 seconds (3.14 k allocations: 3.241 MiB, 12.44% gc time)
  0.059876 seconds (26.96 k allocations: 10.094 MiB)
  2.486561 seconds (64.61 M allocations: 2.592 GiB, 7.09% gc time)
  0.245618 seconds (48.37 k allocations: 10.547 MiB)
  0.061448 seconds (3.42 k allocations: 8.885 MiB)
  0.063263 seconds (35.59 k allocations: 11.846 MiB)
  3.469434 seconds (82.58 M allocations: 3.312 GiB, 11.69% gc time)
  0.306301 seconds (50.12 k allocations: 11.834 MiB)
  0.071739 seconds (5.17 k allocations: 10.172 MiB)
 37.251347 seconds (837.17 M allocations: 33.758 GiB, 7.24% gc time)
(n, ts) = (9, [0.163045732, 7.440070889, 0.729960029, 0.163858515, 0.056688
269, 2.932255766, 0.269042915, 0.058505745, 0.056790462, 2.480280457, 0.255
472498, 0.059753712, 0.068251327, 3.168467948, 0.316885948, 0.07144782])
  0.228389 seconds (88.67 k allocations: 25.629 MiB, 1.44% gc time)
 10.929606 seconds (283.94 M allocations: 11.217 GiB, 7.26% gc time)
  1.146746 seconds (30.92 k allocations: 21.346 MiB)
  0.247603 seconds (3.11 k allocations: 20.294 MiB)
  0.080193 seconds (39.26 k allocations: 6.163 MiB)
  4.463101 seconds (115.02 M allocations: 4.540 GiB, 7.33% gc time)
  0.412144 seconds (58.72 k allocations: 6.333 MiB)
  0.095057 seconds (3.14 k allocations: 4.219 MiB, 8.28% gc time)
  0.086925 seconds (34.24 k allocations: 14.590 MiB)
  4.426778 seconds (107.31 M allocations: 4.244 GiB, 11.00% gc time)
  0.405862 seconds (59.06 k allocations: 15.028 MiB)
  0.099412 seconds (3.43 k allocations: 12.918 MiB, 5.71% gc time)
  0.093497 seconds (43.36 k allocations: 16.735 MiB)
  5.058651 seconds (131.30 M allocations: 5.192 GiB, 7.41% gc time)
  0.514333 seconds (60.95 k allocations: 16.717 MiB)
  0.116607 seconds (5.43 k allocations: 14.695 MiB, 5.12% gc time)
 57.005349 seconds (1.28 G allocations: 50.729 GiB, 7.01% gc time)
(n, ts) = (10, [0.223811454, 11.273118397, 1.148968256, 0.246293012, 0.0797
49007, 4.40915087, 0.409039698, 0.086656245, 0.086670708, 4.163590399, 0.41
9031234, 0.093538174, 0.09876147, 5.193209682, 0.538739764, 0.11139407])
  0.480981 seconds (130.70 k allocations: 48.705 MiB, 0.69% gc time)
 24.308021 seconds (605.46 M allocations: 24.723 GiB, 8.84% gc time)
  2.343078 seconds (43.98 k allocations: 42.344 MiB, 0.35% gc time)
  0.530249 seconds (3.88 k allocations: 41.093 MiB, 0.67% gc time)
  0.150527 seconds (53.63 k allocations: 9.892 MiB)
  9.324457 seconds (232.58 M allocations: 9.488 GiB, 9.45% gc time)
  0.901526 seconds (83.75 k allocations: 10.304 MiB)
  0.170063 seconds (3.58 k allocations: 7.791 MiB)
  0.167619 seconds (46.26 k allocations: 27.769 MiB, 3.96% gc time)
  8.214844 seconds (202.92 M allocations: 8.297 GiB, 9.74% gc time)
  0.858663 seconds (84.56 k allocations: 28.632 MiB)
  0.172221 seconds (4.34 k allocations: 26.123 MiB)
  0.226534 seconds (57.55 k allocations: 31.298 MiB, 19.76% gc time)
  9.873608 seconds (248.25 M allocations: 10.148 GiB, 7.89% gc time)
  1.298934 seconds (87.03 k allocations: 31.767 MiB)
  0.211493 seconds (6.91 k allocations: 29.370 MiB, 2.50% gc time)
117.753444 seconds (2.58 G allocations: 105.970 GiB, 7.75% gc time)
(n, ts) = (12, [0.481275647, 23.955088881, 2.394719879, 0.523820067, 0.1503
62831, 9.060775158, 1.062757921, 0.166584218, 0.159523616, 7.955533164, 0.9
046083, 0.186187012, 0.307684716, 10.030116943, 0.955734784, 0.206323433])
  1.208468 seconds (208.00 k allocations: 109.810 MiB, 0.74% gc time)
 71.461836 seconds (1.77 G allocations: 70.051 GiB, 8.47% gc time)
  7.038801 seconds (66.77 k allocations: 99.456 MiB, 0.18% gc time)
  1.625091 seconds (3.91 k allocations: 97.275 MiB, 8.08% gc time)
  0.353075 seconds (79.55 k allocations: 18.627 MiB)
 22.016967 seconds (555.84 M allocations: 21.948 GiB, 8.69% gc time)
  2.313037 seconds (129.27 k allocations: 19.305 MiB)
  0.539357 seconds (3.58 k allocations: 14.931 MiB, 23.68% gc time)
  0.475746 seconds (92.09 k allocations: 64.771 MiB)
 21.440067 seconds (537.18 M allocations: 21.255 GiB, 8.68% gc time)
  2.124294 seconds (130.11 k allocations: 64.624 MiB, 0.46% gc time)
  0.485055 seconds (4.38 k allocations: 60.255 MiB, 0.66% gc time)
  0.672627 seconds (105.84 k allocations: 71.092 MiB, 26.58% gc time)
 24.757948 seconds (620.90 M allocations: 24.564 GiB, 8.59% gc time)
  2.585527 seconds (133.03 k allocations: 70.394 MiB, 0.28% gc time)
  0.652619 seconds (7.34 k allocations: 66.108 MiB, 19.08% gc time)
319.411288 seconds (6.98 G allocations: 277.116 GiB, 7.84% gc time)
(n, ts) = (15, [1.254330662, 70.499271421, 7.417553381, 1.480022066, 0.3630
1706, 22.188878626, 2.43025292, 0.425111363, 0.485348024, 21.57345887, 2.14
9248074, 0.483536187, 0.487790775, 25.377849336, 2.487943336, 0.536909628])
  1.982184 seconds (248.17 k allocations: 173.700 MiB, 0.21% gc time)
 94.966767 seconds (2.34 G allocations: 96.002 GiB, 9.07% gc time)
 10.498008 seconds (84.77 k allocations: 161.634 MiB, 0.10% gc time)
  2.304202 seconds (3.92 k allocations: 158.595 MiB, 0.30% gc time)
  0.602415 seconds (100.04 k allocations: 27.206 MiB)
 36.639100 seconds (909.30 M allocations: 37.346 GiB, 9.51% gc time)
  3.398406 seconds (165.25 k allocations: 28.298 MiB)
  0.664916 seconds (3.59 k allocations: 22.209 MiB)
  0.660602 seconds (89.86 k allocations: 101.694 MiB)
 33.760287 seconds (822.71 M allocations: 33.865 GiB, 9.59% gc time)
  3.557910 seconds (166.09 k allocations: 103.419 MiB, 0.26% gc time)
  0.895052 seconds (4.39 k allocations: 97.333 MiB, 18.87% gc time)
  0.682536 seconds (105.49 k allocations: 110.599 MiB, 0.84% gc time)
 38.177886 seconds (945.20 M allocations: 38.901 GiB, 9.46% gc time)
  4.120003 seconds (169.42 k allocations: 111.798 MiB, 1.36% gc time)
  0.821765 seconds (7.72 k allocations: 105.712 MiB)
466.196272 seconds (10.03 G allocations: 414.577 GiB, 8.32% gc time)
(n, ts) = (17, [2.048363474, 94.51386099, 9.696854058, 2.414286689, 0.59304
8439, 36.838584493, 3.537234793, 0.67264801, 0.656435224, 33.386854727, 3.4
44648303, 0.722186725, 0.665337409, 38.205303784, 4.183853315, 0.864495696]
)
12-element Vector{Vector{Float64}}:
 [0.00170309, 0.080177573, 0.003524704, 0.001109374, 0.001104385, 0.1468611
36, 0.002160647, 0.000721698, 0.00097577, 0.019698898, 0.00216183, 0.000764
29, 0.001160831, 0.022243835, 0.002475505, 0.000913473]
 [0.004156703, 0.119003348, 0.009817529, 0.002882086, 0.002542492, 0.073592
171, 0.00596809, 0.00156091, 0.002304821, 0.06040706, 0.005790872, 0.001679
645, 0.00271595, 0.080601779, 0.007648064, 0.002099712]
 [0.008715148, 0.29469219, 0.032760945, 0.007418949, 0.004004374, 0.1482769
43, 0.014070594, 0.003336007, 0.004160229, 0.132817113, 0.013683432, 0.0035
95339, 0.004950909, 0.198298517, 0.018988, 0.004651301]
 [0.018926844, 0.676798694, 0.065300902, 0.016425601, 0.007843836, 0.334552
078, 0.029993974, 0.006894284, 0.008107736, 0.289513368, 0.029044451, 0.007
100366, 0.009258859, 0.393748934, 0.038209104, 0.008986362]
 [0.036003941, 1.35586793, 0.1399882, 0.032799703, 0.013671908, 0.628822624
, 0.061080958, 0.012559068, 0.014173231, 0.54051615, 0.053283209, 0.0130344
89, 0.015762603, 0.71603417, 0.067546579, 0.015953615]
 [0.068102565, 2.596905042, 0.258784668, 0.071518513, 0.022301905, 1.118466
926, 0.111888042, 0.021810182, 0.02348019, 0.967071884, 0.098752371, 0.0234
40875, 0.026660071, 1.280973771, 0.123938115, 0.028929163]
 [0.107261134, 4.37145911, 0.435892201, 0.10554839, 0.035458867, 1.87561455
, 0.170824536, 0.036986054, 0.035474486, 1.592830042, 0.155452633, 0.037315
028, 0.03939965, 2.090146479, 0.199756293, 0.045797112]
 [0.163045732, 7.440070889, 0.729960029, 0.163858515, 0.056688269, 2.932255
766, 0.269042915, 0.058505745, 0.056790462, 2.480280457, 0.255472498, 0.059
753712, 0.068251327, 3.168467948, 0.316885948, 0.07144782]
 [0.223811454, 11.273118397, 1.148968256, 0.246293012, 0.079749007, 4.40915
087, 0.409039698, 0.086656245, 0.086670708, 4.163590399, 0.419031234, 0.093
538174, 0.09876147, 5.193209682, 0.538739764, 0.11139407]
 [0.481275647, 23.955088881, 2.394719879, 0.523820067, 0.150362831, 9.06077
5158, 1.062757921, 0.166584218, 0.159523616, 7.955533164, 0.9046083, 0.1861
87012, 0.307684716, 10.030116943, 0.955734784, 0.206323433]
 [1.254330662, 70.499271421, 7.417553381, 1.480022066, 0.36301706, 22.18887
8626, 2.43025292, 0.425111363, 0.485348024, 21.57345887, 2.149248074, 0.483
536187, 0.487790775, 25.377849336, 2.487943336, 0.536909628]
 [2.048363474, 94.51386099, 9.696854058, 2.414286689, 0.593048439, 36.83858
4493, 3.537234793, 0.67264801, 0.656435224, 33.386854727, 3.444648303, 0.72
2186725, 0.665337409, 38.205303784, 4.183853315, 0.864495696]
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
0.000987 seconds (7.28 k allocations: 319.312 KiB)
  0.001852 seconds (6.97 k allocations: 247.094 KiB)
  0.000986 seconds (9.43 k allocations: 405.562 KiB)
  0.002143 seconds (8.32 k allocations: 284.125 KiB)
  0.120648 seconds (514.70 k allocations: 25.507 MiB, 90.06% compilation ti
me)
(n, ts) = (2, [0.000809215, 0.00167679, 0.000815216, 0.002032685])
  0.001843 seconds (11.21 k allocations: 475.344 KiB)
  0.004664 seconds (12.46 k allocations: 453.969 KiB)
  0.002053 seconds (15.21 k allocations: 618.906 KiB)
  0.005626 seconds (15.56 k allocations: 538.469 KiB)
  0.028622 seconds (109.44 k allocations: 4.118 MiB)
(n, ts) = (3, [0.001739539, 0.004626665, 0.002068102, 0.005666536])
  0.002888 seconds (13.55 k allocations: 577.656 KiB)
  0.009860 seconds (17.89 k allocations: 671.438 KiB)
  0.002794 seconds (16.26 k allocations: 667.281 KiB)
  0.010202 seconds (20.04 k allocations: 728.656 KiB)
  0.051570 seconds (136.04 k allocations: 5.209 MiB)
(n, ts) = (4, [0.002829016, 0.009768425, 0.00270486, 0.010236573])
  0.004960 seconds (15.82 k allocations: 674.000 KiB)
  0.017699 seconds (24.53 k allocations: 962.938 KiB)
  0.003979 seconds (18.01 k allocations: 728.969 KiB)
  0.016885 seconds (26.79 k allocations: 1021.594 KiB)
  0.087125 seconds (170.85 k allocations: 6.659 MiB)
(n, ts) = (5, [0.004908078, 0.017638532, 0.003917109, 0.016856229])
  0.008988 seconds (19.61 k allocations: 842.484 KiB)
  0.032264 seconds (33.08 k allocations: 1.275 MiB)
  0.006352 seconds (21.76 k allocations: 869.672 KiB)
  0.028384 seconds (35.91 k allocations: 1.344 MiB)
  0.151610 seconds (221.27 k allocations: 8.626 MiB)
(n, ts) = (6, [0.008814175, 0.032388726, 0.006236467, 0.027894912])
  0.014055 seconds (22.45 k allocations: 964.422 KiB)
  0.052198 seconds (42.32 k allocations: 1.692 MiB)
  0.007992 seconds (22.60 k allocations: 907.047 KiB)
  0.041138 seconds (44.08 k allocations: 1.731 MiB)
  0.229707 seconds (263.46 k allocations: 10.545 MiB)
(n, ts) = (7, [0.013765048, 0.052115817, 0.007983983, 0.04016849])
  0.024017 seconds (28.34 k allocations: 1.193 MiB)
  0.089388 seconds (54.51 k allocations: 2.163 MiB)
  0.012869 seconds (35.38 k allocations: 1.257 MiB)
  0.066090 seconds (64.20 k allocations: 2.399 MiB)
  0.383556 seconds (365.41 k allocations: 14.068 MiB)
(n, ts) = (8, [0.023666685, 0.08819751, 0.012752595, 0.066234023])
  0.038617 seconds (34.60 k allocations: 1.443 MiB)
  0.135736 seconds (68.48 k allocations: 2.699 MiB)
  0.017108 seconds (36.66 k allocations: 1.325 MiB)
  0.084882 seconds (74.45 k allocations: 2.834 MiB)
  0.570657 seconds (428.94 k allocations: 16.644 MiB)
(n, ts) = (9, [0.03811676, 0.152371352, 0.016927943, 0.086563629])
  0.059012 seconds (39.46 k allocations: 1.668 MiB)
  0.206470 seconds (81.91 k allocations: 3.240 MiB)
  0.021099 seconds (32.61 k allocations: 1.296 MiB)
  0.122441 seconds (79.65 k allocations: 3.164 MiB)
  0.816757 seconds (467.81 k allocations: 18.777 MiB)
(n, ts) = (10, [0.058092284, 0.210693869, 0.021066362, 0.117400921])
  0.135634 seconds (53.48 k allocations: 2.261 MiB)
  0.410605 seconds (115.78 k allocations: 4.666 MiB)
  0.043566 seconds (50.52 k allocations: 1.957 MiB)
  0.253712 seconds (119.00 k allocations: 4.729 MiB)
  1.683188 seconds (678.10 k allocations: 27.269 MiB)
(n, ts) = (12, [0.133516663, 0.410322396, 0.043303076, 0.252017712])
  0.412672 seconds (78.77 k allocations: 3.339 MiB)
  1.053344 seconds (177.69 k allocations: 7.100 MiB)
  0.078457 seconds (61.42 k allocations: 2.428 MiB)
  0.495881 seconds (172.20 k allocations: 6.918 MiB)
  4.069629 seconds (980.73 k allocations: 39.612 MiB)
(n, ts) = (15, [0.411417473, 1.050598216, 0.07805222, 0.488463243])
  0.737066 seconds (98.57 k allocations: 4.185 MiB)
  1.798732 seconds (226.44 k allocations: 9.223 MiB, 1.02% gc time)
  0.101927 seconds (61.78 k allocations: 2.495 MiB)
  0.787231 seconds (207.07 k allocations: 8.658 MiB)
  6.899143 seconds (1.19 M allocations: 49.164 MiB, 0.27% gc time)
(n, ts) = (17, [0.731799913, 1.899813564, 0.100896172, 0.740901023])
12-element Vector{Vector{Float64}}:
 [0.000809215, 0.00167679, 0.000815216, 0.002032685]
 [0.001739539, 0.004626665, 0.002068102, 0.005666536]
 [0.002829016, 0.009768425, 0.00270486, 0.010236573]
 [0.004908078, 0.017638532, 0.003917109, 0.016856229]
 [0.008814175, 0.032388726, 0.006236467, 0.027894912]
 [0.013765048, 0.052115817, 0.007983983, 0.04016849]
 [0.023666685, 0.08819751, 0.012752595, 0.066234023]
 [0.03811676, 0.152371352, 0.016927943, 0.086563629]
 [0.058092284, 0.210693869, 0.021066362, 0.117400921]
 [0.133516663, 0.410322396, 0.043303076, 0.252017712]
 [0.411417473, 1.050598216, 0.07805222, 0.488463243]
 [0.731799913, 1.899813564, 0.100896172, 0.740901023]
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
0.001041 seconds (7.28 k allocations: 319.312 KiB)
  0.001247 seconds (7.57 k allocations: 431.719 KiB)
  0.000967 seconds (9.43 k allocations: 405.562 KiB)
  0.001191 seconds (9.23 k allocations: 500.547 KiB)
  0.000982 seconds (4.20 k allocations: 340.203 KiB)
  0.002513 seconds (12.29 k allocations: 859.484 KiB)
  0.151414 seconds (777.18 k allocations: 39.451 MiB, 89.42% compilation ti
me)
(n, ts) = (2, [0.000872014, 0.001035103, 0.000847748, 0.001247386, 0.000870
261, 0.00231982])
  0.001930 seconds (11.21 k allocations: 475.344 KiB)
  0.002418 seconds (11.08 k allocations: 622.289 KiB)
  0.002392 seconds (15.21 k allocations: 618.906 KiB)
  0.002817 seconds (14.04 k allocations: 738.133 KiB)
  0.001888 seconds (5.87 k allocations: 528.719 KiB)
  0.005746 seconds (17.58 k allocations: 1.310 MiB)
  0.034694 seconds (150.79 k allocations: 8.512 MiB)
(n, ts) = (3, [0.001864186, 0.00239932, 0.002355897, 0.00286863, 0.00179323
1, 0.005709758])
  0.003148 seconds (13.55 k allocations: 577.656 KiB)
  0.003376 seconds (12.58 k allocations: 719.195 KiB)
  0.003011 seconds (16.26 k allocations: 667.281 KiB)
  0.003347 seconds (14.59 k allocations: 798.555 KiB)
  0.002323 seconds (5.96 k allocations: 656.812 KiB)
  0.007994 seconds (19.81 k allocations: 1.638 MiB)
  0.046383 seconds (166.31 k allocations: 10.019 MiB)
(n, ts) = (4, [0.003123213, 0.003338652, 0.002890922, 0.003303607, 0.002292
888, 0.007779102])
  0.005378 seconds (15.82 k allocations: 674.000 KiB)
  0.005515 seconds (14.86 k allocations: 878.914 KiB)
  0.004228 seconds (18.01 k allocations: 728.969 KiB)
  0.004584 seconds (15.91 k allocations: 905.945 KiB)
  0.003542 seconds (6.06 k allocations: 873.594 KiB)
  0.011770 seconds (21.37 k allocations: 2.023 MiB)
  0.070079 seconds (184.90 k allocations: 12.042 MiB)
(n, ts) = (5, [0.005206153, 0.005496476, 0.004113481, 0.004541794, 0.003550
664, 0.011713214])
  0.009279 seconds (19.61 k allocations: 842.484 KiB)
  0.008959 seconds (17.34 k allocations: 1.014 MiB)
  0.006933 seconds (21.76 k allocations: 869.672 KiB)
  0.006747 seconds (18.20 k allocations: 1.056 MiB)
  0.005384 seconds (6.28 k allocations: 1.170 MiB)
  0.042537 seconds (23.74 k allocations: 2.472 MiB, 46.44% gc time)
  0.135583 seconds (214.69 k allocations: 14.833 MiB, 14.57% gc time)
(n, ts) = (6, [0.009110189, 0.008851456, 0.0066229, 0.006808802, 0.00541234
5, 0.018455111])
  0.013774 seconds (22.45 k allocations: 964.422 KiB)
  0.013470 seconds (20.43 k allocations: 1.205 MiB)
  0.008049 seconds (22.60 k allocations: 907.047 KiB)
  0.008463 seconds (19.19 k allocations: 1.184 MiB)
  0.009365 seconds (6.69 k allocations: 1.632 MiB)
  0.023636 seconds (25.23 k allocations: 2.881 MiB)
  0.154271 seconds (234.01 k allocations: 17.523 MiB)
(n, ts) = (7, [0.013594104, 0.01364136, 0.0080311, 0.008608546, 0.00916493,
 0.023909193])
  0.023535 seconds (28.34 k allocations: 1.193 MiB)
  0.022158 seconds (24.21 k allocations: 1.466 MiB)
  0.013120 seconds (35.38 k allocations: 1.257 MiB)
  0.011504 seconds (23.20 k allocations: 1.532 MiB)
  0.012836 seconds (6.53 k allocations: 2.099 MiB)
  0.032336 seconds (27.65 k allocations: 3.521 MiB)
  0.230581 seconds (291.43 k allocations: 22.199 MiB)
(n, ts) = (8, [0.023404758, 0.021741766, 0.012715524, 0.011492696, 0.013016
927, 0.032248311])
  0.038283 seconds (34.60 k allocations: 1.443 MiB)
  0.034653 seconds (29.32 k allocations: 1.767 MiB)
  0.017704 seconds (36.66 k allocations: 1.325 MiB)
  0.015399 seconds (24.51 k allocations: 1.756 MiB)
  0.023641 seconds (6.75 k allocations: 2.812 MiB)
  0.043276 seconds (28.99 k allocations: 4.115 MiB)
  0.346795 seconds (322.50 k allocations: 26.499 MiB)
(n, ts) = (9, [0.038199695, 0.034869569, 0.017748823, 0.015663956, 0.023427
52, 0.043466745])
  0.059764 seconds (39.46 k allocations: 1.668 MiB)
  0.052952 seconds (32.80 k allocations: 1.979 MiB)
  0.021870 seconds (32.61 k allocations: 1.296 MiB)
  0.019086 seconds (24.71 k allocations: 1.836 MiB)
  0.033460 seconds (6.90 k allocations: 3.714 MiB)
  0.055738 seconds (31.60 k allocations: 4.678 MiB)
  0.484565 seconds (337.00 k allocations: 30.406 MiB)
(n, ts) = (10, [0.058877422, 0.053093012, 0.02155087, 0.019015204, 0.033471
09, 0.055212632])
  0.135645 seconds (53.48 k allocations: 2.261 MiB)
  0.136362 seconds (44.00 k allocations: 2.711 MiB, 11.95% gc time)
  0.043343 seconds (50.52 k allocations: 1.957 MiB)
  0.042320 seconds (38.96 k allocations: 2.897 MiB)
  0.043522 seconds (8.14 k allocations: 6.319 MiB)
  0.087416 seconds (37.24 k allocations: 6.043 MiB)
  0.957241 seconds (465.50 k allocations: 44.439 MiB, 1.70% gc time)
(n, ts) = (12, [0.135190395, 0.116510632, 0.042888569, 0.042147695, 0.04343
6329, 0.087658854])
  0.414558 seconds (78.77 k allocations: 3.339 MiB)
  0.356452 seconds (63.87 k allocations: 4.032 MiB)
  0.079762 seconds (61.42 k allocations: 2.428 MiB)
  0.077394 seconds (48.44 k allocations: 4.223 MiB)
  0.106310 seconds (9.11 k allocations: 13.119 MiB)
  0.157919 seconds (43.74 k allocations: 8.799 MiB)
  2.395087 seconds (611.54 k allocations: 71.946 MiB, 0.32% gc time)
(n, ts) = (15, [0.413265596, 0.354036978, 0.079128958, 0.077763368, 0.11958
4043, 0.157994767])
  0.733101 seconds (98.57 k allocations: 4.185 MiB)
  0.640775 seconds (79.33 k allocations: 4.987 MiB)
  0.102249 seconds (61.78 k allocations: 2.495 MiB)
  0.098070 seconds (48.09 k allocations: 4.933 MiB)
  0.180854 seconds (9.85 k allocations: 20.181 MiB, 4.46% gc time)
  0.220936 seconds (47.57 k allocations: 11.249 MiB)
  3.944030 seconds (691.21 k allocations: 96.123 MiB, 0.29% gc time)
(n, ts) = (17, [0.731005218, 0.639075083, 0.101882422, 0.098266621, 0.17636
592, 0.220335146])
12-element Vector{Vector{Float64}}:
 [0.000872014, 0.001035103, 0.000847748, 0.001247386, 0.000870261, 0.002319
82]
 [0.001864186, 0.00239932, 0.002355897, 0.00286863, 0.001793231, 0.00570975
8]
 [0.003123213, 0.003338652, 0.002890922, 0.003303607, 0.002292888, 0.007779
102]
 [0.005206153, 0.005496476, 0.004113481, 0.004541794, 0.003550664, 0.011713
214]
 [0.009110189, 0.008851456, 0.0066229, 0.006808802, 0.005412345, 0.01845511
1]
 [0.013594104, 0.01364136, 0.0080311, 0.008608546, 0.00916493, 0.023909193]
 [0.023404758, 0.021741766, 0.012715524, 0.011492696, 0.013016927, 0.032248
311]
 [0.038199695, 0.034869569, 0.017748823, 0.015663956, 0.02342752, 0.0434667
45]
 [0.058877422, 0.053093012, 0.02155087, 0.019015204, 0.03347109, 0.05521263
2]
 [0.135190395, 0.116510632, 0.042888569, 0.042147695, 0.043436329, 0.087658
854]
 [0.413265596, 0.354036978, 0.079128958, 0.077763368, 0.119584043, 0.157994
767]
 [0.731005218, 0.639075083, 0.101882422, 0.098266621, 0.17636592, 0.2203351
46]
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
(n, result) = (2, (rss_before = 1193.19140625, rss_after = 1370.5, delta_mi
b = 177.30859375, timing = 0.000478658))
(n, result) = (4, (rss_before = 1187.2109375, rss_after = 1374.31640625, de
lta_mib = 187.10546875, timing = 0.0165358))
(n, result) = (6, (rss_before = 1193.578125, rss_after = 1383.5546875, delt
a_mib = 189.9765625, timing = 0.167843304))
(n, result) = (8, (rss_before = 1194.24609375, rss_after = 1397.3671875, de
lta_mib = 203.12109375, timing = 0.873065948))
(n, result) = (10, (rss_before = 1193.60546875, rss_after = 1390.99609375, 
delta_mib = 197.390625, timing = 3.314696902))
(n, result) = (12, (rss_before = 1195.8359375, rss_after = 1417.80859375, d
elta_mib = 221.97265625, timing = 12.191337674))
6-element Vector{@NamedTuple{rss_before::Float64, rss_after::Float64, delta
_mib::Float64, timing::Float64}}:
 (rss_before = 1193.19140625, rss_after = 1370.5, delta_mib = 177.30859375,
 timing = 0.000478658)
 (rss_before = 1187.2109375, rss_after = 1374.31640625, delta_mib = 187.105
46875, timing = 0.0165358)
 (rss_before = 1193.578125, rss_after = 1383.5546875, delta_mib = 189.97656
25, timing = 0.167843304)
 (rss_before = 1194.24609375, rss_after = 1397.3671875, delta_mib = 203.121
09375, timing = 0.873065948)
 (rss_before = 1193.60546875, rss_after = 1390.99609375, delta_mib = 197.39
0625, timing = 3.314696902)
 (rss_before = 1195.8359375, rss_after = 1417.80859375, delta_mib = 221.972
65625, timing = 12.191337674)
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
(n, result) = (2, (rss_before = 1201.234375, rss_after = 1335.3671875, delt
a_mib = 134.1328125, timing = 0.001351022))
(n, result) = (4, (rss_before = 1192.18359375, rss_after = 1330.875, delta_
mib = 138.69140625, timing = 0.040085624))
(n, result) = (6, (rss_before = 1196.2734375, rss_after = 1326.5078125, del
ta_mib = 130.234375, timing = 0.311121249))
(n, result) = (8, (rss_before = 1186.9296875, rss_after = 1329.59375, delta
_mib = 142.6640625, timing = 1.640783968))
(n, result) = (10, (rss_before = 1185.34765625, rss_after = 1326.58984375, 
delta_mib = 141.2421875, timing = 7.163142526))
(n, result) = (12, (rss_before = 1198.1640625, rss_after = 1339.91796875, d
elta_mib = 141.75390625, timing = 18.235183793))
6-element Vector{@NamedTuple{rss_before::Float64, rss_after::Float64, delta
_mib::Float64, timing::Float64}}:
 (rss_before = 1201.234375, rss_after = 1335.3671875, delta_mib = 134.13281
25, timing = 0.001351022)
 (rss_before = 1192.18359375, rss_after = 1330.875, delta_mib = 138.6914062
5, timing = 0.040085624)
 (rss_before = 1196.2734375, rss_after = 1326.5078125, delta_mib = 130.2343
75, timing = 0.311121249)
 (rss_before = 1186.9296875, rss_after = 1329.59375, delta_mib = 142.664062
5, timing = 1.640783968)
 (rss_before = 1185.34765625, rss_after = 1326.58984375, delta_mib = 141.24
21875, timing = 7.163142526)
 (rss_before = 1198.1640625, rss_after = 1339.91796875, delta_mib = 141.753
90625, timing = 18.235183793)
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
(name, n, result) = ("Interp user-Jacobian", 2, (rss_before = 1196.61328125
, rss_after = 1434.5625, delta_mib = 237.94921875, timing = 0.002244116))
(name, n, result) = ("Interp user-Jacobian", 4, (rss_before = 1196.7265625,
 rss_after = 1437.71484375, delta_mib = 240.98828125, timing = 0.037528303)
)
(name, n, result) = ("Interp user-Jacobian", 6, (rss_before = 1188.67578125
, rss_after = 1446.94921875, delta_mib = 258.2734375, timing = 0.311927025)
)
(name, n, result) = ("Interp user-Jacobian", 8, (rss_before = 1189.71875, r
ss_after = 1423.01953125, delta_mib = 233.30078125, timing = 1.624613652))
(name, n, result) = ("Interp user-Jacobian", 10, (rss_before = 1182.0234375
, rss_after = 1455.203125, delta_mib = 273.1796875, timing = 6.138045741))
(name, n, result) = ("Interp user-Jacobian", 12, (rss_before = 1189.1328125
, rss_after = 1456.0390625, delta_mib = 266.90625, timing = 18.308138432))
(name, n, result) = ("Interp AD-Jacobian", 2, (rss_before = 1214.46875, rss
_after = 1398.36328125, delta_mib = 183.89453125, timing = 0.001328068))
(name, n, result) = ("Interp AD-Jacobian", 4, (rss_before = 1186.16015625, 
rss_after = 1424.296875, delta_mib = 238.13671875, timing = 0.016608678))
(name, n, result) = ("Interp AD-Jacobian", 6, (rss_before = 1180.62109375, 
rss_after = 1410.08203125, delta_mib = 229.4609375, timing = 0.623684033))
(name, n, result) = ("Interp AD-Jacobian", 8, (rss_before = 1180.82421875, 
rss_after = 1443.7265625, delta_mib = 262.90234375, timing = 1.485292843))
(name, n, result) = ("Interp AD-Jacobian", 10, (rss_before = 1187.2890625, 
rss_after = 1434.19921875, delta_mib = 246.91015625, timing = 5.69251386))
(name, n, result) = ("Interp AD-Jacobian", 12, (rss_before = 1185.68359375,
 rss_after = 1448.390625, delta_mib = 262.70703125, timing = 10.714046919))
(name, n, result) = ("Quad user-Jacobian", 2, (rss_before = 1202.99609375, 
rss_after = 1463.22265625, delta_mib = 260.2265625, timing = 0.000773486))
(name, n, result) = ("Quad user-Jacobian", 4, (rss_before = 1189.2109375, r
ss_after = 1492.69921875, delta_mib = 303.48828125, timing = 0.003282014))
(name, n, result) = ("Quad user-Jacobian", 6, (rss_before = 1196.609375, rs
s_after = 1494.11328125, delta_mib = 297.50390625, timing = 0.012751987))
(name, n, result) = ("Quad user-Jacobian", 8, (rss_before = 1185.4921875, r
ss_after = 1472.28125, delta_mib = 286.7890625, timing = 0.039975493))
(name, n, result) = ("Quad user-Jacobian", 10, (rss_before = 1215.2578125, 
rss_after = 1463.015625, delta_mib = 247.7578125, timing = 0.112804716))
(name, n, result) = ("Quad user-Jacobian", 12, (rss_before = 1185.9921875, 
rss_after = 1512.08203125, delta_mib = 326.08984375, timing = 0.262730065))
(name, n, result) = ("Quad AD-Jacobian", 2, (rss_before = 1214.296875, rss_
after = 1484.46484375, delta_mib = 270.16796875, timing = 0.000654571))
(name, n, result) = ("Quad AD-Jacobian", 4, (rss_before = 1198.296875, rss_
after = 1491.3828125, delta_mib = 293.0859375, timing = 0.005717714))
(name, n, result) = ("Quad AD-Jacobian", 6, (rss_before = 1185.9765625, rss
_after = 1462.1015625, delta_mib = 276.125, timing = 0.040341776))
(name, n, result) = ("Quad AD-Jacobian", 8, (rss_before = 1190.16015625, rs
s_after = 1494.03515625, delta_mib = 303.875, timing = 0.145289508))
(name, n, result) = ("Quad AD-Jacobian", 10, (rss_before = 1190.37109375, r
ss_after = 1509.73828125, delta_mib = 319.3671875, timing = 0.702252349))
(name, n, result) = ("Quad AD-Jacobian", 12, (rss_before = 1189.6015625, rs
s_after = 1476.69140625, delta_mib = 287.08984375, timing = 2.136559188))
(name, n, result) = ("Gauss AD-Jacobian", 2, (rss_before = 1196.41796875, r
ss_after = 1414.0703125, delta_mib = 217.65234375, timing = 0.000761935))
(name, n, result) = ("Gauss AD-Jacobian", 4, (rss_before = 1196.16015625, r
ss_after = 1407.46484375, delta_mib = 211.3046875, timing = 0.004880245))
(name, n, result) = ("Gauss AD-Jacobian", 6, (rss_before = 1198.375, rss_af
ter = 1425.30859375, delta_mib = 226.93359375, timing = 0.039029918))
(name, n, result) = ("Gauss AD-Jacobian", 8, (rss_before = 1198.07421875, r
ss_after = 1393.94140625, delta_mib = 195.8671875, timing = 0.184384141))
(name, n, result) = ("Gauss AD-Jacobian", 10, (rss_before = 1185.22265625, 
rss_after = 1428.14453125, delta_mib = 242.921875, timing = 0.442443105))
(name, n, result) = ("Gauss AD-Jacobian", 12, (rss_before = 1185.73828125, 
rss_after = 1436.33203125, delta_mib = 250.59375, timing = 1.880524693))
(name, n, result) = ("GaussKronrod AD-Jacobian", 2, (rss_before = 1200.0039
0625, rss_after = 1416.17578125, delta_mib = 216.171875, timing = 0.0007914
71))
(name, n, result) = ("GaussKronrod AD-Jacobian", 4, (rss_before = 1186.6601
5625, rss_after = 1425.33984375, delta_mib = 238.6796875, timing = 0.008418
866))
(name, n, result) = ("GaussKronrod AD-Jacobian", 6, (rss_before = 1184.1132
8125, rss_after = 1426.96875, delta_mib = 242.85546875, timing = 0.04673944
1))
(name, n, result) = ("GaussKronrod AD-Jacobian", 8, (rss_before = 1178.0468
75, rss_after = 1441.953125, delta_mib = 263.90625, timing = 0.232629754))
(name, n, result) = ("GaussKronrod AD-Jacobian", 10, (rss_before = 1192.613
28125, rss_after = 1441.94921875, delta_mib = 249.3359375, timing = 0.81550
8152))
(name, n, result) = ("GaussKronrod AD-Jacobian", 12, (rss_before = 1184.226
5625, rss_after = 1464.375, delta_mib = 280.1484375, timing = 2.128322855))
6-element Vector{@NamedTuple{name::String, results::Vector{@NamedTuple{rss_
before::Float64, rss_after::Float64, delta_mib::Float64, timing::Float64}}}
}:
 (name = "Interp user-Jacobian", results = [(rss_before = 1196.61328125, rs
s_after = 1434.5625, delta_mib = 237.94921875, timing = 0.002244116), (rss_
before = 1196.7265625, rss_after = 1437.71484375, delta_mib = 240.98828125,
 timing = 0.037528303), (rss_before = 1188.67578125, rss_after = 1446.94921
875, delta_mib = 258.2734375, timing = 0.311927025), (rss_before = 1189.718
75, rss_after = 1423.01953125, delta_mib = 233.30078125, timing = 1.6246136
52), (rss_before = 1182.0234375, rss_after = 1455.203125, delta_mib = 273.1
796875, timing = 6.138045741), (rss_before = 1189.1328125, rss_after = 1456
.0390625, delta_mib = 266.90625, timing = 18.308138432)])
 (name = "Interp AD-Jacobian", results = [(rss_before = 1214.46875, rss_aft
er = 1398.36328125, delta_mib = 183.89453125, timing = 0.001328068), (rss_b
efore = 1186.16015625, rss_after = 1424.296875, delta_mib = 238.13671875, t
iming = 0.016608678), (rss_before = 1180.62109375, rss_after = 1410.0820312
5, delta_mib = 229.4609375, timing = 0.623684033), (rss_before = 1180.82421
875, rss_after = 1443.7265625, delta_mib = 262.90234375, timing = 1.4852928
43), (rss_before = 1187.2890625, rss_after = 1434.19921875, delta_mib = 246
.91015625, timing = 5.69251386), (rss_before = 1185.68359375, rss_after = 1
448.390625, delta_mib = 262.70703125, timing = 10.714046919)])
 (name = "Quad user-Jacobian", results = [(rss_before = 1202.99609375, rss_
after = 1463.22265625, delta_mib = 260.2265625, timing = 0.000773486), (rss
_before = 1189.2109375, rss_after = 1492.69921875, delta_mib = 303.48828125
, timing = 0.003282014), (rss_before = 1196.609375, rss_after = 1494.113281
25, delta_mib = 297.50390625, timing = 0.012751987), (rss_before = 1185.492
1875, rss_after = 1472.28125, delta_mib = 286.7890625, timing = 0.039975493
), (rss_before = 1215.2578125, rss_after = 1463.015625, delta_mib = 247.757
8125, timing = 0.112804716), (rss_before = 1185.9921875, rss_after = 1512.0
8203125, delta_mib = 326.08984375, timing = 0.262730065)])
 (name = "Quad AD-Jacobian", results = [(rss_before = 1214.296875, rss_afte
r = 1484.46484375, delta_mib = 270.16796875, timing = 0.000654571), (rss_be
fore = 1198.296875, rss_after = 1491.3828125, delta_mib = 293.0859375, timi
ng = 0.005717714), (rss_before = 1185.9765625, rss_after = 1462.1015625, de
lta_mib = 276.125, timing = 0.040341776), (rss_before = 1190.16015625, rss_
after = 1494.03515625, delta_mib = 303.875, timing = 0.145289508), (rss_bef
ore = 1190.37109375, rss_after = 1509.73828125, delta_mib = 319.3671875, ti
ming = 0.702252349), (rss_before = 1189.6015625, rss_after = 1476.69140625,
 delta_mib = 287.08984375, timing = 2.136559188)])
 (name = "Gauss AD-Jacobian", results = [(rss_before = 1196.41796875, rss_a
fter = 1414.0703125, delta_mib = 217.65234375, timing = 0.000761935), (rss_
before = 1196.16015625, rss_after = 1407.46484375, delta_mib = 211.3046875,
 timing = 0.004880245), (rss_before = 1198.375, rss_after = 1425.30859375, 
delta_mib = 226.93359375, timing = 0.039029918), (rss_before = 1198.0742187
5, rss_after = 1393.94140625, delta_mib = 195.8671875, timing = 0.184384141
), (rss_before = 1185.22265625, rss_after = 1428.14453125, delta_mib = 242.
921875, timing = 0.442443105), (rss_before = 1185.73828125, rss_after = 143
6.33203125, delta_mib = 250.59375, timing = 1.880524693)])
 (name = "GaussKronrod AD-Jacobian", results = [(rss_before = 1200.00390625
, rss_after = 1416.17578125, delta_mib = 216.171875, timing = 0.000791471),
 (rss_before = 1186.66015625, rss_after = 1425.33984375, delta_mib = 238.67
96875, timing = 0.008418866), (rss_before = 1184.11328125, rss_after = 1426
.96875, delta_mib = 242.85546875, timing = 0.046739441), (rss_before = 1178
.046875, rss_after = 1441.953125, delta_mib = 263.90625, timing = 0.2326297
54), (rss_before = 1192.61328125, rss_after = 1441.94921875, delta_mib = 24
9.3359375, timing = 0.815508152), (rss_before = 1184.2265625, rss_after = 1
464.375, delta_mib = 280.1484375, timing = 2.128322855)])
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
  [da2b9cff] Mooncake v0.5.81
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
⌃ [ab4f0b2a] BFloat16s v0.6.5
  [aae01518] BandedMatrices v1.15.0
  [6e4b80f9] BenchmarkTools v1.8.0
  [e2ed5e7c] Bijections v0.2.2
  [b2a6c25c] BinaryHeaps v1.1.0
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
  [5ae59095] Colors v0.13.4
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
⌃ [929cbde3] LLVM v10.14.1
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.18
  [21706172] LazyJLLWrappers v1.2.7
⌃ [87fe0de2] LineSearch v0.1.22
⌃ [7ed4a6bd] LinearSolve v5.26.1
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [1914dd2f] MacroTools v0.5.17
  [a3da1e36] MatchMaker v1.3.3
  [bb5d69b7] MaybeInplace v0.1.9
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
  [dbe65cb8] MistyClosures v2.1.0
⌃ [961ee093] ModelingToolkit v11.49.1
⌃ [7771a370] ModelingToolkitBase v1.86.0
  [6bb917b9] ModelingToolkitTearing v1.20.10
  [da2b9cff] Mooncake v0.5.81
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
  [9a2c21bd] NonlinearSolveQuasiNewton v1.17.2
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
  [b4bd8bb3] OrdinaryDiffEqRosenbrockTableaus v2.4.2
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.11.3
  [b1df2697] OrdinaryDiffEqTsit5 v2.2.1
  [79d7bb75] OrdinaryDiffEqVerner v2.5.4
  [90014a1f] PDMats v0.11.41
⌃ [65888b18] ParameterizedFunctions v5.27.3
⌅ [69de0a69] Parsers v2.8.11
  [ccf2f8ad] PlotThemes v3.3.0
⌅ [995b91a9] PlotUtils v1.5.1
  [91a5bcdd] Plots v1.41.11
  [e409e4f3] PoissonRandom v0.4.16
  [2dfb63ee] PooledArrays v1.4.3
⌃ [d236fae5] PreallocationTools v1.7.3
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [27ebfcd6] Primes v0.5.7
  [92933f4c] ProgressMeter v1.13.0
  [43287f4e] PtrArrays v1.4.0
  [0c0d3e7f] PureKLU v1.8.0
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
  [ae5879a3] ResettableStacks v1.4.1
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
  [431bcebd] SciMLPublic v1.3.1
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
  [a57abbd0] SparseColumnPivotedQR v2.2.1
  [dc90abb0] SparseInverseSubset v0.1.3
  [0a514795] SparseMatrixColorings v0.4.30
  [276daf66] SpecialFunctions v2.9.2
  [d9f839d0] SpecializedDeepcopy v0.3.1
  [0c0c59c1] StarAlgebras v0.4.7
  [64909d44] StateSelection v1.11.1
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
⌅ [7cc45869] Enzyme_jll v0.0.320+0
  [2702e6a9] EpollShim_jll v0.0.20230411+1
  [2e619515] Expat_jll v2.11.0+0
  [b22a6f82] FFMPEG_jll v9.1.0+0
⌃ [a3f928ae] Fontconfig_jll v2.18.4+0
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

