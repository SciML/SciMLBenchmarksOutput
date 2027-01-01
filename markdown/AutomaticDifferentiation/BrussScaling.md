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
(n, t) = (2, 0.000449184)
(n, t) = (3, 0.004075776)
(n, t) = (4, 0.016346884)
(n, t) = (5, 0.104861688)
(n, t) = (6, 0.263251267)
(n, t) = (7, 0.411870031)
(n, t) = (8, 0.922866141)
(n, t) = (9, 1.778150665)
(n, t) = (10, 3.380633349)
(n, t) = (12, 11.835610319)
(n, t) = (15, 52.509843936)
11-element Vector{Float64}:
  0.000449184
  0.004075776
  0.016346884
  0.104861688
  0.263251267
  0.411870031
  0.922866141
  1.778150665
  3.380633349
 11.835610319
 52.509843936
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
(n, t) = (2, 0.001348193)
(n, t) = (3, 0.010945478)
(n, t) = (4, 0.040689235)
(n, t) = (5, 0.122021029)
(n, t) = (6, 0.315263626)
(n, t) = (7, 0.888197453)
(n, t) = (8, 1.643900904)
(n, t) = (9, 3.861942502)
(n, t) = (10, 7.063294983)
(n, t) = (12, 19.681905423)
10-element Vector{Float64}:
  0.001348193
  0.010945478
  0.040689235
  0.122021029
  0.315263626
  0.888197453
  1.643900904
  3.861942502
  7.063294983
 19.681905423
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
0.002359 seconds (9.69 k allocations: 1.127 MiB)
  0.001435 seconds (6.40 k allocations: 2.068 MiB)
  0.001698 seconds (7.77 k allocations: 601.648 KiB)
  0.000712 seconds (4.61 k allocations: 309.508 KiB)
  0.000653 seconds (2.32 k allocations: 240.523 KiB)
  0.001252 seconds (7.92 k allocations: 505.797 KiB)
  0.383973 seconds (1.21 M allocations: 69.784 MiB, 5.34% gc time, 94.29% c
ompilation time: 11% of which was recompilation)
(n, ts) = (2, [0.002244596, 0.001223136, 0.001402195, 0.000525239, 0.000483
679, 0.001025069])
  0.009706 seconds (14.82 k allocations: 2.068 MiB)
  3.570428 seconds (8.57 M allocations: 415.238 MiB, 0.52% gc time, 99.83% 
compilation time)
  0.004926 seconds (11.05 k allocations: 1004.125 KiB)
  0.001564 seconds (5.63 k allocations: 555.992 KiB)
  3.737925 seconds (7.48 M allocations: 358.702 MiB, 0.89% gc time, 99.93% 
compilation time)
  0.002599 seconds (9.12 k allocations: 700.953 KiB)
  7.357175 seconds (16.14 M allocations: 784.530 MiB, 0.70% gc time, 99.22%
 compilation time)
(n, ts) = (3, [0.009388153, 0.005331192, 0.00475041, 0.001465305, 0.0015871
58, 0.002371568])
  0.035881 seconds (22.95 k allocations: 4.013 MiB)
  3.773210 seconds (8.58 M allocations: 416.334 MiB, 0.90% gc time, 99.37% 
compilation time)
  0.009490 seconds (16.85 k allocations: 1.767 MiB)
  0.003185 seconds (7.46 k allocations: 1.062 MiB)
  3.714900 seconds (7.48 M allocations: 358.924 MiB, 0.92% gc time, 99.88% 
compilation time)
  0.004421 seconds (11.41 k allocations: 1011.672 KiB)
  7.624428 seconds (16.19 M allocations: 793.865 MiB, 0.90% gc time, 97.84%
 compilation time)
(n, ts) = (4, [0.035794541, 0.022848463, 0.009162214, 0.003141963, 0.003588
231, 0.004157261])
  0.116951 seconds (32.80 k allocations: 6.989 MiB)
  3.587926 seconds (7.60 M allocations: 369.986 MiB, 4.71% gc time, 97.64% 
compilation time)
  0.019556 seconds (23.88 k allocations: 3.024 MiB)
  0.006803 seconds (9.88 k allocations: 1.943 MiB)
  3.721255 seconds (7.47 M allocations: 358.953 MiB, 0.59% gc time, 99.61% 
compilation time)
  0.008425 seconds (14.43 k allocations: 1.452 MiB)
  7.714539 seconds (15.25 M allocations: 760.243 MiB, 2.47% gc time, 93.46%
 compilation time)
(n, ts) = (5, [0.116611321, 0.084094312, 0.019455553, 0.006717108, 0.013937
032, 0.008040474])
  0.314764 seconds (44.87 k allocations: 12.115 MiB)
  3.624970 seconds (7.62 M allocations: 372.503 MiB, 0.95% gc time, 93.33% 
compilation time)
  0.036372 seconds (32.51 k allocations: 5.009 MiB)
  0.012521 seconds (12.62 k allocations: 3.544 MiB)
  3.801910 seconds (7.47 M allocations: 359.739 MiB, 0.87% gc time, 98.97% 
compilation time)
  0.014540 seconds (17.84 k allocations: 2.009 MiB)
  8.468701 seconds (15.33 M allocations: 784.845 MiB, 0.80% gc time, 84.38%
 compilation time)
(n, ts) = (6, [0.315904374, 0.240623248, 0.03636814, 0.012727854, 0.0382751
54, 0.014054755])
  0.786350 seconds (61.38 k allocations: 19.871 MiB)
  3.530898 seconds (6.54 M allocations: 323.777 MiB, 0.46% gc time, 88.57% 
compilation time)
  0.059630 seconds (44.32 k allocations: 7.973 MiB)
  0.024744 seconds (15.84 k allocations: 5.745 MiB)
  0.761597 seconds (798.44 k allocations: 41.470 MiB, 92.77% compilation ti
me)
  0.022688 seconds (21.87 k allocations: 2.699 MiB)
  6.572854 seconds (7.65 M allocations: 448.894 MiB, 0.76% gc time, 58.33% 
compilation time)
(n, ts) = (7, [0.7961642, 0.413092373, 0.05904697, 0.02443007, 0.066060421,
 0.022177979])
  1.611859 seconds (78.41 k allocations: 30.024 MiB)
  1.315330 seconds (24.26 k allocations: 11.839 MiB)
  0.093253 seconds (56.48 k allocations: 12.104 MiB)
  0.040540 seconds (20.64 k allocations: 9.058 MiB)
  0.192739 seconds (7.29 k allocations: 4.438 MiB)
  0.036360 seconds (27.74 k allocations: 3.642 MiB)
  6.641756 seconds (431.74 k allocations: 143.077 MiB, 0.91% gc time)
(n, ts) = (8, [1.622993048, 1.317300631, 0.093422893, 0.084334239, 0.191636
673, 0.035665756])
  3.296059 seconds (101.17 k allocations: 45.370 MiB, 3.63% gc time)
  2.751436 seconds (30.76 k allocations: 18.222 MiB)
  0.165425 seconds (77.71 k allocations: 18.331 MiB)
  0.075195 seconds (24.99 k allocations: 13.637 MiB, 6.79% gc time)
  0.380486 seconds (8.38 k allocations: 6.514 MiB)
  0.056850 seconds (33.18 k allocations: 4.799 MiB)
 13.354844 seconds (554.49 k allocations: 214.613 MiB, 0.97% gc time)
(n, ts) = (9, [3.196079678, 2.758236789, 0.162527667, 0.069695659, 0.380042
373, 0.056400956])
  6.053182 seconds (123.47 k allocations: 67.514 MiB, 0.16% gc time)
  5.110013 seconds (37.14 k allocations: 26.805 MiB, 0.09% gc time)
  0.226734 seconds (88.67 k allocations: 25.629 MiB)
  0.223683 seconds (29.86 k allocations: 20.842 MiB, 51.15% gc time)
  0.698863 seconds (9.60 k allocations: 9.240 MiB)
  0.081091 seconds (39.26 k allocations: 6.163 MiB)
 24.663659 seconds (658.10 k allocations: 313.255 MiB, 0.75% gc time)
(n, ts) = (10, [6.00814482, 5.100886057, 0.270835675, 0.109549267, 0.693276
284, 0.080353997])
 18.620545 seconds (182.00 k allocations: 130.722 MiB, 0.08% gc time)
 16.118148 seconds (56.12 k allocations: 53.349 MiB, 0.04% gc time)
  0.602808 seconds (130.70 k allocations: 48.705 MiB, 20.36% gc time)
  0.246338 seconds (41.41 k allocations: 40.373 MiB, 4.79% gc time)
  2.016893 seconds (12.71 k allocations: 17.474 MiB)
  0.151325 seconds (53.63 k allocations: 9.892 MiB)
 75.153707 seconds (955.25 k allocations: 601.897 MiB, 0.30% gc time)
(n, ts) = (12, [18.272956893, 16.222114878, 0.477568029, 0.243985772, 2.023
96078, 0.149914804])
 79.360342 seconds (318.81 k allocations: 330.212 MiB, 0.23% gc time)
 61.924269 seconds (85.30 k allocations: 125.502 MiB, 0.02% gc time)
  1.371514 seconds (208.00 k allocations: 109.810 MiB, 9.31% gc time)
  1.073471 seconds (62.16 k allocations: 96.884 MiB, 15.22% gc time)
  7.781347 seconds (17.89 k allocations: 39.448 MiB, 0.03% gc time)
  0.376657 seconds (79.55 k allocations: 18.627 MiB)
305.983965 seconds (1.55 M allocations: 1.408 GiB, 0.24% gc time)
(n, ts) = (15, [79.263593716, 64.550339333, 1.274701797, 0.940325233, 7.674
584431, 0.384888952])
163.894332 seconds (491.58 k allocations: 489.044 MiB, 0.22% gc time)
138.316958 seconds (108.36 k allocations: 203.992 MiB, 0.14% gc time)
  2.153247 seconds (248.17 k allocations: 173.700 MiB, 6.31% gc time)
  2.051696 seconds (116.42 k allocations: 149.915 MiB, 2.60% gc time)
 16.039187 seconds (21.99 k allocations: 63.019 MiB, 0.02% gc time)
  0.602848 seconds (100.04 k allocations: 27.206 MiB, 0.89% gc time)
643.757775 seconds (2.18 M allocations: 2.163 GiB, 0.21% gc time)
(n, ts) = (17, [162.649893964, 137.058880421, 2.151556739, 2.181738247, 16.
067859183, 0.580737456])
12-element Vector{Vector{Float64}}:
 [0.002244596, 0.001223136, 0.001402195, 0.000525239, 0.000483679, 0.001025
069]
 [0.009388153, 0.005331192, 0.00475041, 0.001465305, 0.001587158, 0.0023715
68]
 [0.035794541, 0.022848463, 0.009162214, 0.003141963, 0.003588231, 0.004157
261]
 [0.116611321, 0.084094312, 0.019455553, 0.006717108, 0.013937032, 0.008040
474]
 [0.315904374, 0.240623248, 0.03636814, 0.012727854, 0.038275154, 0.0140547
55]
 [0.7961642, 0.413092373, 0.05904697, 0.02443007, 0.066060421, 0.022177979]
 [1.622993048, 1.317300631, 0.093422893, 0.084334239, 0.191636673, 0.035665
756]
 [3.196079678, 2.758236789, 0.162527667, 0.069695659, 0.380042373, 0.056400
956]
 [6.00814482, 5.100886057, 0.270835675, 0.109549267, 0.693276284, 0.0803539
97]
 [18.272956893, 16.222114878, 0.477568029, 0.243985772, 2.02396078, 0.14991
4804]
 [79.263593716, 64.550339333, 1.274701797, 0.940325233, 7.674584431, 0.3848
88952]
 [162.649893964, 137.058880421, 2.151556739, 2.181738247, 16.067859183, 0.5
80737456]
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
0.000786 seconds (2.62 k allocations: 303.117 KiB)
  0.001525 seconds (6.26 k allocations: 498.234 KiB)
  0.000915 seconds (2.88 k allocations: 321.914 KiB)
  0.001666 seconds (7.05 k allocations: 554.156 KiB)
  0.196359 seconds (438.82 k allocations: 24.554 MiB, 93.24% compilation ti
me)
(n, ts) = (2, [0.000560946, 0.001109128, 0.000635718, 0.00137274])
  3.359043 seconds (8.12 M allocations: 407.260 MiB, 2.38% gc time, 99.91% 
compilation time)
  0.002525 seconds (7.27 k allocations: 691.484 KiB)
  3.469523 seconds (8.24 M allocations: 413.581 MiB, 3.81% gc time, 99.89% 
compilation time)
  0.003027 seconds (9.56 k allocations: 874.562 KiB)
  6.847784 seconds (16.40 M allocations: 825.577 MiB, 3.10% gc time, 99.62%
 compilation time)
(n, ts) = (3, [0.001700673, 0.002343455, 0.002592968, 0.002811675])
  3.294849 seconds (8.12 M allocations: 407.584 MiB, 1.37% gc time, 99.82% 
compilation time)
  0.004300 seconds (9.34 k allocations: 1.076 MiB)
  3.393426 seconds (8.24 M allocations: 413.533 MiB, 0.91% gc time, 99.71% 
compilation time)
  0.005198 seconds (12.81 k allocations: 1.390 MiB)
  6.723757 seconds (16.41 M allocations: 828.626 MiB, 1.13% gc time, 99.24%
 compilation time)
(n, ts) = (4, [0.004847504, 0.004120583, 0.008530423, 0.005027085])
  3.075518 seconds (6.36 M allocations: 308.114 MiB, 1.05% gc time, 99.00% 
compilation time)
  0.008270 seconds (11.82 k allocations: 1.752 MiB)
  3.156156 seconds (6.65 M allocations: 322.632 MiB, 2.14% gc time, 99.16% 
compilation time)
  0.009615 seconds (15.79 k allocations: 2.196 MiB)
  6.326268 seconds (13.07 M allocations: 642.707 MiB, 1.57% gc time, 97.60%
 compilation time)
(n, ts) = (5, [0.030198203, 0.008068649, 0.025520851, 0.009386883])
  3.154722 seconds (6.36 M allocations: 309.468 MiB, 3.85% gc time, 99.17% 
compilation time)
  0.015210 seconds (14.84 k allocations: 2.851 MiB)
  3.186538 seconds (6.65 M allocations: 324.109 MiB, 1.01% gc time, 98.52% 
compilation time)
  0.016191 seconds (19.22 k allocations: 3.435 MiB)
  6.478463 seconds (13.09 M allocations: 652.998 MiB, 2.37% gc time, 96.75%
 compilation time)
(n, ts) = (6, [0.025122372, 0.01478223, 0.04648567, 0.015937565])
  3.029591 seconds (6.15 M allocations: 301.176 MiB, 0.99% gc time, 97.24% 
compilation time)
  0.023588 seconds (18.31 k allocations: 4.441 MiB)
  3.123043 seconds (6.44 M allocations: 316.070 MiB, 0.53% gc time, 95.57% 
compilation time)
  0.026125 seconds (24.02 k allocations: 5.329 MiB)
  6.497545 seconds (12.69 M allocations: 647.602 MiB, 1.07% gc time, 91.28%
 compilation time)
(n, ts) = (7, [0.083197072, 0.034929786, 0.147144711, 0.02556622])
  0.116533 seconds (6.68 k allocations: 7.847 MiB)
  0.036328 seconds (22.37 k allocations: 6.775 MiB)
  0.221987 seconds (9.42 k allocations: 8.803 MiB)
  0.040035 seconds (29.68 k allocations: 8.027 MiB)
  0.851363 seconds (137.64 k allocations: 63.484 MiB, 1.97% gc time)
(n, ts) = (8, [0.115904243, 0.048747939, 0.223773553, 0.044025308])
  0.228624 seconds (7.60 k allocations: 12.132 MiB)
  0.062862 seconds (26.96 k allocations: 10.094 MiB, 7.70% gc time)
  0.413663 seconds (10.59 k allocations: 13.440 MiB)
  0.063318 seconds (35.59 k allocations: 11.846 MiB)
  1.545545 seconds (162.83 k allocations: 95.604 MiB, 0.61% gc time)
(n, ts) = (9, [0.233322172, 0.057055174, 0.419821176, 0.062740061])
  0.412803 seconds (8.63 k allocations: 17.904 MiB, 1.23% gc time)
  0.092305 seconds (34.24 k allocations: 14.590 MiB, 5.10% gc time)
  0.741474 seconds (11.95 k allocations: 19.640 MiB, 0.68% gc time)
  0.098674 seconds (43.36 k allocations: 16.735 MiB, 4.94% gc time)
  2.670732 seconds (197.73 k allocations: 138.319 MiB, 0.74% gc time)
(n, ts) = (10, [0.4075303, 0.086707821, 0.733291665, 0.093359654])
  1.237725 seconds (12.38 k allocations: 35.778 MiB, 0.64% gc time)
  0.293867 seconds (46.26 k allocations: 27.769 MiB, 46.73% gc time)
  2.105594 seconds (16.77 k allocations: 39.009 MiB)
  0.168757 seconds (57.55 k allocations: 31.298 MiB, 1.70% gc time)
  7.536348 seconds (267.26 k allocations: 268.290 MiB, 2.67% gc time)
(n, ts) = (12, [1.286815507, 0.175568065, 2.093274524, 0.169468533])
  4.814077 seconds (17.57 k allocations: 84.743 MiB, 0.20% gc time)
  0.623168 seconds (92.09 k allocations: 64.771 MiB, 24.43% gc time)
  7.170006 seconds (22.38 k allocations: 90.209 MiB, 0.08% gc time)
  0.648473 seconds (105.84 k allocations: 71.092 MiB, 25.17% gc time)
 26.203505 seconds (477.11 k allocations: 622.210 MiB, 1.34% gc time)
(n, ts) = (15, [4.848161052, 0.472596649, 7.13417947, 0.487851102])
 10.408941 seconds (20.83 k allocations: 138.074 MiB, 0.51% gc time)
  0.691667 seconds (89.86 k allocations: 101.694 MiB, 7.42% gc time)
 14.329611 seconds (26.27 k allocations: 145.936 MiB, 0.35% gc time)
  0.870967 seconds (105.49 k allocations: 110.599 MiB, 18.95% gc time)
 52.671105 seconds (486.27 k allocations: 993.190 MiB, 1.39% gc time)
(n, ts) = (17, [10.545591347, 0.765352851, 14.372595265, 0.680988291])
12-element Vector{Vector{Float64}}:
 [0.000560946, 0.001109128, 0.000635718, 0.00137274]
 [0.001700673, 0.002343455, 0.002592968, 0.002811675]
 [0.004847504, 0.004120583, 0.008530423, 0.005027085]
 [0.030198203, 0.008068649, 0.025520851, 0.009386883]
 [0.025122372, 0.01478223, 0.04648567, 0.015937565]
 [0.083197072, 0.034929786, 0.147144711, 0.02556622]
 [0.115904243, 0.048747939, 0.223773553, 0.044025308]
 [0.233322172, 0.057055174, 0.419821176, 0.062740061]
 [0.4075303, 0.086707821, 0.733291665, 0.093359654]
 [1.286815507, 0.175568065, 2.093274524, 0.169468533]
 [4.848161052, 0.472596649, 7.13417947, 0.487851102]
 [10.545591347, 0.765352851, 14.372595265, 0.680988291]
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
0.002004 seconds (7.77 k allocations: 601.648 KiB)
  0.081358 seconds (731.12 k allocations: 29.436 MiB, 63.71% gc time)
  0.003406 seconds (3.72 k allocations: 304.711 KiB)
  0.388968 seconds (2.76 M allocations: 126.792 MiB, 68.70% compilation tim
e: <1% of which was recompilation)
  0.001420 seconds (7.92 k allocations: 505.797 KiB)
  0.154292 seconds (542.11 k allocations: 21.820 MiB, 86.69% gc time)
  0.002426 seconds (4.28 k allocations: 289.703 KiB)
  0.000988 seconds (2.45 k allocations: 238.438 KiB)
  0.001250 seconds (6.26 k allocations: 498.234 KiB)
  0.019526 seconds (507.76 k allocations: 20.479 MiB)
  0.002556 seconds (4.82 k allocations: 351.016 KiB)
  0.001070 seconds (2.95 k allocations: 303.797 KiB)
  0.001451 seconds (7.05 k allocations: 554.156 KiB)
  0.023135 seconds (599.37 k allocations: 24.151 MiB)
  0.002858 seconds (4.96 k allocations: 363.625 KiB)
  0.001155 seconds (3.08 k allocations: 316.406 KiB)
  1.396812 seconds (8.88 M allocations: 394.312 MiB, 13.29% gc time, 60.57%
 compilation time: <1% of which was recompilation)
(n, ts) = (2, [0.001721652, 0.028896078, 0.003120713, 0.001144034, 0.001238
344, 0.021056396, 0.002288471, 0.000685363, 0.001009569, 0.019079297, 0.002
387478, 0.000791895, 0.00110989, 0.025880951, 0.002637053, 0.000875554])
  0.004385 seconds (11.05 k allocations: 1004.125 KiB)
  0.116168 seconds (2.55 M allocations: 106.424 MiB)
  0.010127 seconds (5.18 k allocations: 563.648 KiB)
  0.003081 seconds (2.83 k allocations: 481.008 KiB)
  0.002678 seconds (9.12 k allocations: 700.953 KiB)
  0.058940 seconds (1.56 M allocations: 65.225 MiB)
  0.006138 seconds (7.07 k allocations: 534.281 KiB)
  0.001828 seconds (2.42 k allocations: 358.172 KiB)
  0.002698 seconds (7.27 k allocations: 691.484 KiB)
  0.050930 seconds (1.37 M allocations: 57.289 MiB)
  0.005712 seconds (7.81 k allocations: 618.625 KiB)
  0.001929 seconds (3.12 k allocations: 446.562 KiB)
  0.003233 seconds (9.56 k allocations: 874.562 KiB)
  0.074541 seconds (1.95 M allocations: 81.629 MiB)
  0.007812 seconds (8.17 k allocations: 675.703 KiB)
  0.002344 seconds (3.48 k allocations: 503.641 KiB)
  0.758149 seconds (15.03 M allocations: 638.007 MiB, 8.07% gc time)
(n, ts) = (3, [0.004276229, 0.123971449, 0.009897478, 0.002918358, 0.002343
595, 0.076262733, 0.005992472, 0.001572008, 0.002291436, 0.063051266, 0.005
510737, 0.001689652, 0.002696807, 0.081944966, 0.007586543, 0.002142873])
  0.009149 seconds (16.85 k allocations: 1.767 MiB)
  0.295021 seconds (7.58 M allocations: 304.288 MiB, 5.60% gc time)
  0.028870 seconds (7.17 k allocations: 1.049 MiB)
  0.007301 seconds (2.89 k allocations: 932.062 KiB)
  0.004446 seconds (11.41 k allocations: 1011.672 KiB)
  0.155925 seconds (3.97 M allocations: 159.384 MiB, 5.36% gc time)
  0.014897 seconds (11.01 k allocations: 865.328 KiB)
  0.003609 seconds (2.50 k allocations: 571.094 KiB)
  0.004582 seconds (9.34 k allocations: 1.076 MiB)
  0.137216 seconds (3.51 M allocations: 140.954 MiB, 5.86% gc time)
  0.013558 seconds (11.76 k allocations: 1.040 MiB)
  0.003705 seconds (3.21 k allocations: 774.406 KiB)
  0.005303 seconds (12.81 k allocations: 1.390 MiB)
  0.195665 seconds (5.07 M allocations: 203.633 MiB, 4.27% gc time)
  0.023162 seconds (12.31 k allocations: 1.167 MiB)
  0.004787 seconds (3.76 k allocations: 904.578 KiB)
  1.843798 seconds (40.46 M allocations: 1.605 GiB, 5.74% gc time)
(n, ts) = (4, [0.008684049, 0.305719261, 0.028556147, 0.007108394, 0.003988
272, 0.154648571, 0.014585949, 0.003391007, 0.004158636, 0.146066577, 0.013
31868, 0.003567412, 0.004947155, 0.201798079, 0.019421141, 0.004824963])
  0.019291 seconds (23.88 k allocations: 3.024 MiB)
  0.698808 seconds (17.63 M allocations: 739.715 MiB, 6.87% gc time)
  0.067031 seconds (9.71 k allocations: 1.973 MiB)
  0.016384 seconds (2.90 k allocations: 1.718 MiB)
  0.008293 seconds (14.43 k allocations: 1.452 MiB)
  0.343083 seconds (8.68 M allocations: 363.899 MiB, 6.98% gc time)
  0.032875 seconds (16.08 k allocations: 1.352 MiB)
  0.007063 seconds (2.51 k allocations: 851.484 KiB)
  0.008413 seconds (11.82 k allocations: 1.752 MiB)
  0.301786 seconds (7.51 M allocations: 315.403 MiB, 7.93% gc time)
  0.027794 seconds (16.83 k allocations: 1.792 MiB)
  0.007320 seconds (3.22 k allocations: 1.276 MiB)
  0.009820 seconds (15.79 k allocations: 2.196 MiB)
  0.408827 seconds (10.23 M allocations: 429.553 MiB, 7.82% gc time)
  0.037565 seconds (17.45 k allocations: 2.018 MiB)
  0.009123 seconds (3.84 k allocations: 1.502 MiB)
  4.013415 seconds (88.38 M allocations: 3.654 GiB, 6.16% gc time)
(n, ts) = (5, [0.018763992, 0.695961827, 0.065708677, 0.016340987, 0.007859
181, 0.349716393, 0.031383264, 0.006947337, 0.007945194, 0.292987678, 0.027
685873, 0.007116709, 0.009257339, 0.409062012, 0.042796673, 0.009073299])
  0.036309 seconds (32.51 k allocations: 5.009 MiB)
  1.402388 seconds (35.58 M allocations: 1.417 GiB, 6.29% gc time)
  0.131402 seconds (12.84 k allocations: 3.539 MiB)
  0.033098 seconds (3.01 k allocations: 3.254 MiB)
  0.014367 seconds (17.84 k allocations: 2.009 MiB)
  0.655440 seconds (16.54 M allocations: 673.918 MiB, 7.21% gc time)
  0.060169 seconds (22.27 k allocations: 1.952 MiB)
  0.012917 seconds (2.65 k allocations: 1.371 MiB)
  0.014842 seconds (14.84 k allocations: 2.851 MiB)
  0.571075 seconds (14.33 M allocations: 585.208 MiB, 7.17% gc time)
  0.054269 seconds (23.06 k allocations: 2.963 MiB)
  0.013234 seconds (3.40 k allocations: 2.386 MiB)
  0.021716 seconds (19.22 k allocations: 3.435 MiB)
  0.735033 seconds (18.74 M allocations: 765.022 MiB, 6.61% gc time)
  0.070255 seconds (23.75 k allocations: 3.311 MiB)
  0.016070 seconds (4.10 k allocations: 2.734 MiB)
  7.705188 seconds (170.75 M allocations: 6.857 GiB, 5.95% gc time)
(n, ts) = (6, [0.035590761, 1.41500574, 0.131913878, 0.032220331, 0.0137586
06, 0.651480614, 0.062006996, 0.012683392, 0.014240592, 0.569407756, 0.0532
11012, 0.012962873, 0.015762766, 0.746992615, 0.067859323, 0.01594336])
  0.061744 seconds (44.32 k allocations: 7.973 MiB)
  2.710181 seconds (67.44 M allocations: 2.828 GiB, 6.88% gc time)
  0.262804 seconds (16.57 k allocations: 5.928 MiB)
  0.058716 seconds (3.08 k allocations: 5.466 MiB)
  0.024215 seconds (21.87 k allocations: 2.699 MiB)
  1.154905 seconds (29.03 M allocations: 1.216 GiB, 6.77% gc time)
  0.116107 seconds (29.58 k allocations: 2.739 MiB)
  0.022648 seconds (2.65 k allocations: 1.805 MiB)
  0.023865 seconds (18.31 k allocations: 4.441 MiB)
  1.023941 seconds (25.12 M allocations: 1.055 GiB, 6.88% gc time)
  0.092323 seconds (30.37 k allocations: 4.686 MiB)
  0.022950 seconds (3.40 k allocations: 3.756 MiB)
  0.026499 seconds (24.02 k allocations: 5.329 MiB)
  1.307503 seconds (32.71 M allocations: 1.373 GiB, 7.10% gc time)
  0.119440 seconds (31.25 k allocations: 5.250 MiB)
  0.027989 seconds (4.32 k allocations: 4.344 MiB)
 14.131163 seconds (309.05 M allocations: 13.051 GiB, 6.23% gc time)
(n, ts) = (7, [0.072775505, 2.721726083, 0.262149769, 0.059206865, 0.022381
475, 1.160321088, 0.109340973, 0.022127703, 0.023538859, 1.004372483, 0.092
483085, 0.030568393, 0.025941147, 1.298634974, 0.126991587, 0.027791443])
  0.094997 seconds (56.48 k allocations: 12.104 MiB)
  4.546556 seconds (113.76 M allocations: 4.643 GiB, 7.01% gc time)
  0.427156 seconds (20.80 k allocations: 9.457 MiB)
  0.103462 seconds (3.10 k allocations: 8.818 MiB, 7.01% gc time)
  0.035794 seconds (27.74 k allocations: 3.642 MiB)
  1.962850 seconds (49.29 M allocations: 2.010 GiB, 6.85% gc time)
  0.178721 seconds (38.49 k allocations: 3.694 MiB)
  0.037137 seconds (3.14 k allocations: 2.405 MiB)
  0.035984 seconds (22.37 k allocations: 6.775 MiB)
  1.653436 seconds (41.36 M allocations: 1.691 GiB, 6.72% gc time)
  0.155937 seconds (38.82 k allocations: 7.118 MiB)
  0.037052 seconds (3.42 k allocations: 5.833 MiB)
  0.040268 seconds (29.68 k allocations: 8.027 MiB)
  2.174876 seconds (54.68 M allocations: 2.234 GiB, 6.92% gc time)
  0.198620 seconds (40.46 k allocations: 8.070 MiB)
  0.045668 seconds (5.04 k allocations: 6.775 MiB)
 23.813115 seconds (518.78 M allocations: 21.321 GiB, 6.94% gc time)
(n, ts) = (8, [0.095981816, 4.8505959, 0.424822842, 0.097327533, 0.03529602
, 1.974677017, 0.178203928, 0.044965852, 0.03546785, 1.661786182, 0.1559500
18, 0.036813729, 0.046586106, 2.17575474, 0.208242195, 0.045617689])
  0.167955 seconds (77.71 k allocations: 18.331 MiB)
  7.780982 seconds (194.11 M allocations: 7.775 GiB, 6.87% gc time)
  0.723978 seconds (25.57 k allocations: 14.525 MiB)
  0.167357 seconds (3.10 k allocations: 13.697 MiB)
  0.056294 seconds (33.18 k allocations: 4.799 MiB)
  3.074336 seconds (76.92 M allocations: 3.079 GiB, 7.16% gc time)
  0.299725 seconds (48.05 k allocations: 4.906 MiB)
  0.059396 seconds (3.14 k allocations: 3.241 MiB)
  0.057605 seconds (26.96 k allocations: 10.094 MiB)
  2.597106 seconds (64.61 M allocations: 2.592 GiB, 7.18% gc time)
  0.246562 seconds (48.37 k allocations: 10.547 MiB)
  0.071278 seconds (3.42 k allocations: 8.885 MiB, 9.96% gc time)
  0.062672 seconds (35.59 k allocations: 11.846 MiB)
  3.290786 seconds (82.58 M allocations: 3.312 GiB, 6.94% gc time)
  0.304298 seconds (50.12 k allocations: 11.834 MiB)
  0.070920 seconds (5.17 k allocations: 10.172 MiB)
 38.670150 seconds (837.17 M allocations: 33.758 GiB, 7.09% gc time)
(n, ts) = (9, [0.176588861, 8.061013108, 0.732433823, 0.166635987, 0.055322
034, 3.06196166, 0.318388827, 0.058815908, 0.057079902, 2.5867962, 0.245575
589, 0.060372888, 0.068582413, 3.584939785, 0.314696947, 0.07096566])
  0.226096 seconds (88.67 k allocations: 25.629 MiB)
 11.379327 seconds (283.94 M allocations: 11.217 GiB, 6.87% gc time)
  1.099979 seconds (30.92 k allocations: 21.346 MiB)
  0.242143 seconds (3.11 k allocations: 20.294 MiB)
  0.080009 seconds (39.26 k allocations: 6.163 MiB)
  4.615759 seconds (115.02 M allocations: 4.540 GiB, 7.10% gc time)
  0.428520 seconds (58.72 k allocations: 6.333 MiB)
  0.096078 seconds (3.14 k allocations: 4.219 MiB, 8.35% gc time)
  0.086829 seconds (34.24 k allocations: 14.590 MiB)
  4.312053 seconds (107.31 M allocations: 4.244 GiB, 7.13% gc time)
  0.412205 seconds (59.06 k allocations: 15.028 MiB)
  0.102558 seconds (3.43 k allocations: 12.918 MiB, 7.80% gc time)
  0.093288 seconds (43.36 k allocations: 16.735 MiB)
  5.294198 seconds (131.30 M allocations: 5.192 GiB, 7.02% gc time)
  0.491253 seconds (60.95 k allocations: 16.717 MiB)
  0.116452 seconds (5.43 k allocations: 14.695 MiB, 6.08% gc time)
 58.755484 seconds (1.28 G allocations: 50.729 GiB, 6.83% gc time)
(n, ts) = (10, [0.231916097, 11.685391473, 1.115698752, 0.243030464, 0.0794
14717, 4.592193056, 0.430179248, 0.087625503, 0.086336212, 4.612071201, 0.4
13927929, 0.093257719, 0.098399264, 5.284487736, 0.495667727, 0.109553736])
  0.477012 seconds (130.70 k allocations: 48.705 MiB, 0.62% gc time)
 24.852000 seconds (605.46 M allocations: 24.723 GiB, 8.05% gc time)
  2.342233 seconds (43.98 k allocations: 42.344 MiB, 0.26% gc time)
  0.526845 seconds (3.88 k allocations: 41.093 MiB, 0.61% gc time)
  0.150371 seconds (53.63 k allocations: 9.892 MiB)
  9.699691 seconds (232.58 M allocations: 9.488 GiB, 9.16% gc time)
  0.910384 seconds (83.75 k allocations: 10.304 MiB)
  0.179683 seconds (3.58 k allocations: 7.791 MiB, 4.64% gc time)
  0.160974 seconds (46.26 k allocations: 27.769 MiB, 2.18% gc time)
  8.572951 seconds (202.92 M allocations: 8.297 GiB, 9.48% gc time)
  0.892833 seconds (84.56 k allocations: 28.632 MiB)
  0.175582 seconds (4.34 k allocations: 26.123 MiB, 1.91% gc time)
  0.228121 seconds (57.55 k allocations: 31.298 MiB, 20.21% gc time)
 10.168138 seconds (248.25 M allocations: 10.148 GiB, 7.68% gc time)
  0.959455 seconds (87.03 k allocations: 31.767 MiB)
  0.207194 seconds (6.91 k allocations: 29.370 MiB, 1.75% gc time)
121.334722 seconds (2.58 G allocations: 105.970 GiB, 7.62% gc time)
(n, ts) = (12, [0.483544386, 25.147750487, 2.405566641, 0.521901256, 0.1514
65503, 9.474870205, 0.911908206, 0.172044292, 0.185111171, 8.269522152, 0.9
65943092, 0.204633473, 0.304590242, 10.418967896, 0.989317093, 0.203562655]
)
  1.206174 seconds (208.00 k allocations: 109.810 MiB, 1.13% gc time)
 78.463065 seconds (1.77 G allocations: 70.051 GiB, 7.98% gc time)
  7.717703 seconds (66.77 k allocations: 99.456 MiB, 0.09% gc time)
  1.469023 seconds (3.91 k allocations: 97.275 MiB)
  0.401200 seconds (79.55 k allocations: 18.627 MiB)
 23.049614 seconds (555.84 M allocations: 21.948 GiB, 9.11% gc time)
  2.194788 seconds (129.27 k allocations: 19.305 MiB)
  0.414911 seconds (3.58 k allocations: 14.931 MiB)
  0.468229 seconds (92.09 k allocations: 64.771 MiB, 0.69% gc time)
 22.377602 seconds (537.18 M allocations: 21.255 GiB, 8.98% gc time)
  2.189036 seconds (130.11 k allocations: 64.624 MiB, 0.69% gc time)
  0.600363 seconds (4.38 k allocations: 60.255 MiB, 22.28% gc time)
  0.506617 seconds (105.84 k allocations: 71.092 MiB, 1.14% gc time)
 25.473800 seconds (620.90 M allocations: 24.564 GiB, 8.35% gc time)
  2.470030 seconds (133.03 k allocations: 70.394 MiB, 0.27% gc time)
  0.571923 seconds (7.34 k allocations: 66.108 MiB, 8.63% gc time)
335.514465 seconds (6.98 G allocations: 277.116 GiB, 7.59% gc time)
(n, ts) = (15, [1.373535863, 73.700375011, 7.432096769, 1.555944788, 0.3540
16084, 22.83600484, 2.191439772, 0.420307409, 0.476353084, 22.038654061, 2.
408311327, 0.47270805, 0.496492157, 26.814646918, 2.689027576, 0.659298726]
)
  2.031584 seconds (248.17 k allocations: 173.700 MiB, 0.30% gc time)
 97.457011 seconds (2.34 G allocations: 96.002 GiB, 8.86% gc time)
 10.864450 seconds (84.77 k allocations: 161.634 MiB, 0.10% gc time)
  2.215263 seconds (3.92 k allocations: 158.595 MiB, 0.46% gc time)
  0.578844 seconds (100.04 k allocations: 27.206 MiB)
 37.728143 seconds (909.30 M allocations: 37.346 GiB, 8.82% gc time)
  4.413136 seconds (165.25 k allocations: 28.298 MiB)
  0.680894 seconds (3.59 k allocations: 22.209 MiB)
  0.708005 seconds (89.86 k allocations: 101.694 MiB, 8.08% gc time)
 34.506537 seconds (822.71 M allocations: 33.865 GiB, 9.30% gc time)
  4.147175 seconds (166.09 k allocations: 103.419 MiB, 0.30% gc time)
  0.903263 seconds (4.39 k allocations: 97.333 MiB, 19.49% gc time)
  0.670859 seconds (105.49 k allocations: 110.599 MiB, 0.53% gc time)
 39.597938 seconds (945.20 M allocations: 38.901 GiB, 9.58% gc time)
  4.097930 seconds (169.42 k allocations: 111.798 MiB, 0.35% gc time)
  0.927444 seconds (7.72 k allocations: 105.712 MiB, 14.95% gc time)
481.970874 seconds (10.03 G allocations: 414.577 GiB, 8.08% gc time)
(n, ts) = (17, [2.008194265, 97.600446273, 9.743507811, 2.395716013, 0.5828
14201, 39.151610941, 3.917748146, 0.695440947, 0.752534985, 34.469369922, 3
.372037032, 0.712792961, 0.674158874, 39.670601236, 3.877400994, 0.79721680
3])
12-element Vector{Vector{Float64}}:
 [0.001721652, 0.028896078, 0.003120713, 0.001144034, 0.001238344, 0.021056
396, 0.002288471, 0.000685363, 0.001009569, 0.019079297, 0.002387478, 0.000
791895, 0.00110989, 0.025880951, 0.002637053, 0.000875554]
 [0.004276229, 0.123971449, 0.009897478, 0.002918358, 0.002343595, 0.076262
733, 0.005992472, 0.001572008, 0.002291436, 0.063051266, 0.005510737, 0.001
689652, 0.002696807, 0.081944966, 0.007586543, 0.002142873]
 [0.008684049, 0.305719261, 0.028556147, 0.007108394, 0.003988272, 0.154648
571, 0.014585949, 0.003391007, 0.004158636, 0.146066577, 0.01331868, 0.0035
67412, 0.004947155, 0.201798079, 0.019421141, 0.004824963]
 [0.018763992, 0.695961827, 0.065708677, 0.016340987, 0.007859181, 0.349716
393, 0.031383264, 0.006947337, 0.007945194, 0.292987678, 0.027685873, 0.007
116709, 0.009257339, 0.409062012, 0.042796673, 0.009073299]
 [0.035590761, 1.41500574, 0.131913878, 0.032220331, 0.013758606, 0.6514806
14, 0.062006996, 0.012683392, 0.014240592, 0.569407756, 0.053211012, 0.0129
62873, 0.015762766, 0.746992615, 0.067859323, 0.01594336]
 [0.072775505, 2.721726083, 0.262149769, 0.059206865, 0.022381475, 1.160321
088, 0.109340973, 0.022127703, 0.023538859, 1.004372483, 0.092483085, 0.030
568393, 0.025941147, 1.298634974, 0.126991587, 0.027791443]
 [0.095981816, 4.8505959, 0.424822842, 0.097327533, 0.03529602, 1.974677017
, 0.178203928, 0.044965852, 0.03546785, 1.661786182, 0.155950018, 0.0368137
29, 0.046586106, 2.17575474, 0.208242195, 0.045617689]
 [0.176588861, 8.061013108, 0.732433823, 0.166635987, 0.055322034, 3.061961
66, 0.318388827, 0.058815908, 0.057079902, 2.5867962, 0.245575589, 0.060372
888, 0.068582413, 3.584939785, 0.314696947, 0.07096566]
 [0.231916097, 11.685391473, 1.115698752, 0.243030464, 0.079414717, 4.59219
3056, 0.430179248, 0.087625503, 0.086336212, 4.612071201, 0.413927929, 0.09
3257719, 0.098399264, 5.284487736, 0.495667727, 0.109553736]
 [0.483544386, 25.147750487, 2.405566641, 0.521901256, 0.151465503, 9.47487
0205, 0.911908206, 0.172044292, 0.185111171, 8.269522152, 0.965943092, 0.20
4633473, 0.304590242, 10.418967896, 0.989317093, 0.203562655]
 [1.373535863, 73.700375011, 7.432096769, 1.555944788, 0.354016084, 22.8360
0484, 2.191439772, 0.420307409, 0.476353084, 22.038654061, 2.408311327, 0.4
7270805, 0.496492157, 26.814646918, 2.689027576, 0.659298726]
 [2.008194265, 97.600446273, 9.743507811, 2.395716013, 0.582814201, 39.1516
10941, 3.917748146, 0.695440947, 0.752534985, 34.469369922, 3.372037032, 0.
712792961, 0.674158874, 39.670601236, 3.877400994, 0.797216803]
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
0.000919 seconds (7.26 k allocations: 318.828 KiB)
  0.001855 seconds (6.95 k allocations: 246.609 KiB)
  0.001011 seconds (9.41 k allocations: 405.078 KiB)
  0.002209 seconds (8.30 k allocations: 283.641 KiB)
  0.121072 seconds (514.54 k allocations: 25.272 MiB, 90.01% compilation ti
me)
(n, ts) = (2, [0.000714579, 0.001652031, 0.000864474, 0.002120862])
  0.001799 seconds (11.19 k allocations: 474.859 KiB)
  0.004880 seconds (12.44 k allocations: 453.484 KiB)
  0.002023 seconds (15.19 k allocations: 618.422 KiB)
  0.006035 seconds (15.54 k allocations: 537.984 KiB)
  0.029464 seconds (109.27 k allocations: 4.115 MiB)
(n, ts) = (3, [0.001685444, 0.004749297, 0.001996996, 0.005945823])
  0.002901 seconds (13.53 k allocations: 577.172 KiB)
  0.010095 seconds (17.87 k allocations: 670.953 KiB)
  0.002744 seconds (16.24 k allocations: 666.797 KiB)
  0.010830 seconds (20.02 k allocations: 728.172 KiB)
  0.053263 seconds (135.87 k allocations: 5.205 MiB)
(n, ts) = (4, [0.002826011, 0.010051777, 0.002683942, 0.010827609])
  0.004982 seconds (15.80 k allocations: 673.516 KiB)
  0.018218 seconds (24.51 k allocations: 962.453 KiB)
  0.003971 seconds (17.99 k allocations: 728.484 KiB)
  0.017898 seconds (26.77 k allocations: 1021.109 KiB)
  0.090470 seconds (170.68 k allocations: 6.655 MiB)
(n, ts) = (5, [0.00487101, 0.018192593, 0.003907158, 0.01814424])
  0.008951 seconds (19.59 k allocations: 842.000 KiB)
  0.033714 seconds (33.06 k allocations: 1.275 MiB)
  0.006204 seconds (21.74 k allocations: 869.188 KiB)
  0.031004 seconds (35.88 k allocations: 1.344 MiB)
  0.160067 seconds (221.10 k allocations: 8.622 MiB)
(n, ts) = (6, [0.008877715, 0.034398209, 0.006196438, 0.030436618])
  0.013892 seconds (22.43 k allocations: 963.938 KiB)
  0.054060 seconds (42.30 k allocations: 1.691 MiB)
  0.007901 seconds (22.58 k allocations: 906.562 KiB)
  0.044165 seconds (44.05 k allocations: 1.731 MiB)
  0.239544 seconds (263.29 k allocations: 10.541 MiB)
(n, ts) = (7, [0.013605472, 0.054012653, 0.007888813, 0.043730316])
  0.023328 seconds (28.32 k allocations: 1.193 MiB)
  0.091625 seconds (54.48 k allocations: 2.163 MiB)
  0.012869 seconds (35.36 k allocations: 1.257 MiB)
  0.066629 seconds (64.18 k allocations: 2.398 MiB)
  0.391156 seconds (365.24 k allocations: 14.064 MiB)
(n, ts) = (8, [0.023530718, 0.091952951, 0.012738143, 0.068185832])
  0.038511 seconds (34.58 k allocations: 1.442 MiB)
  0.151342 seconds (68.46 k allocations: 2.698 MiB)
  0.016863 seconds (36.64 k allocations: 1.325 MiB)
  0.090718 seconds (74.43 k allocations: 2.834 MiB)
  0.594555 seconds (428.77 k allocations: 16.640 MiB)
(n, ts) = (9, [0.038179736, 0.150791717, 0.016737987, 0.091074912])
  0.059275 seconds (39.44 k allocations: 1.667 MiB)
  0.247139 seconds (81.89 k allocations: 3.240 MiB)
  0.021048 seconds (32.59 k allocations: 1.295 MiB)
  0.135196 seconds (79.63 k allocations: 3.163 MiB)
  0.896094 seconds (467.64 k allocations: 18.773 MiB)
(n, ts) = (10, [0.058148845, 0.219759135, 0.020893745, 0.134135054])
  0.134544 seconds (53.45 k allocations: 2.260 MiB)
  0.454991 seconds (115.76 k allocations: 4.666 MiB)
  0.043327 seconds (50.50 k allocations: 1.957 MiB)
  0.283870 seconds (118.98 k allocations: 4.728 MiB)
  1.829610 seconds (677.94 k allocations: 27.265 MiB)
(n, ts) = (12, [0.13401754, 0.453636874, 0.043584308, 0.280993374])
  0.410759 seconds (78.75 k allocations: 3.339 MiB)
  1.110074 seconds (177.67 k allocations: 7.100 MiB)
  0.078711 seconds (61.40 k allocations: 2.427 MiB)
  0.541455 seconds (172.18 k allocations: 6.917 MiB)
  4.294508 seconds (980.56 k allocations: 39.608 MiB)
(n, ts) = (15, [0.410107955, 1.11625572, 0.078226713, 0.548183939])
  0.735538 seconds (98.55 k allocations: 4.184 MiB)
  1.867174 seconds (226.42 k allocations: 9.223 MiB)
  0.101394 seconds (61.76 k allocations: 2.494 MiB)
  0.718247 seconds (207.05 k allocations: 8.657 MiB, 2.47% gc time)
  6.850663 seconds (1.19 M allocations: 49.161 MiB, 0.26% gc time)
(n, ts) = (17, [0.732888465, 1.850304318, 0.10100116, 0.743323254])
12-element Vector{Vector{Float64}}:
 [0.000714579, 0.001652031, 0.000864474, 0.002120862]
 [0.001685444, 0.004749297, 0.001996996, 0.005945823]
 [0.002826011, 0.010051777, 0.002683942, 0.010827609]
 [0.00487101, 0.018192593, 0.003907158, 0.01814424]
 [0.008877715, 0.034398209, 0.006196438, 0.030436618]
 [0.013605472, 0.054012653, 0.007888813, 0.043730316]
 [0.023530718, 0.091952951, 0.012738143, 0.068185832]
 [0.038179736, 0.150791717, 0.016737987, 0.091074912]
 [0.058148845, 0.219759135, 0.020893745, 0.134135054]
 [0.13401754, 0.453636874, 0.043584308, 0.280993374]
 [0.410107955, 1.11625572, 0.078226713, 0.548183939]
 [0.732888465, 1.850304318, 0.10100116, 0.743323254]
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
0.001031 seconds (7.26 k allocations: 318.828 KiB)
  0.001307 seconds (7.01 k allocations: 412.188 KiB)
  0.001071 seconds (9.41 k allocations: 405.078 KiB)
  0.001460 seconds (8.67 k allocations: 481.016 KiB)
  0.001113 seconds (4.20 k allocations: 340.203 KiB)
  0.002995 seconds (12.29 k allocations: 859.484 KiB)
  0.159320 seconds (774.88 k allocations: 39.077 MiB, 88.69% compilation ti
me)
(n, ts) = (2, [0.000771978, 0.001124828, 0.000964954, 0.001396004, 0.001044
255, 0.002824187])
  0.002077 seconds (11.19 k allocations: 474.859 KiB)
  0.002631 seconds (10.22 k allocations: 582.914 KiB)
  0.002252 seconds (15.19 k allocations: 618.422 KiB)
  0.002822 seconds (13.16 k allocations: 697.352 KiB)
  0.002048 seconds (5.87 k allocations: 528.719 KiB)
  0.006464 seconds (17.58 k allocations: 1.310 MiB)
  0.036429 seconds (147.24 k allocations: 8.353 MiB)
(n, ts) = (3, [0.001937073, 0.002545648, 0.00222592, 0.002767972, 0.0019794
93, 0.006171409])
  0.003105 seconds (13.53 k allocations: 577.172 KiB)
  0.003330 seconds (11.74 k allocations: 671.133 KiB)
  0.002843 seconds (16.24 k allocations: 666.797 KiB)
  0.003337 seconds (13.73 k allocations: 747.492 KiB)
  0.002463 seconds (5.96 k allocations: 656.812 KiB)
  0.008197 seconds (19.81 k allocations: 1.638 MiB)
  0.046793 seconds (162.83 k allocations: 9.824 MiB)
(n, ts) = (4, [0.002958324, 0.003268543, 0.002830089, 0.003202518, 0.002411
925, 0.008375981])
  0.005098 seconds (15.80 k allocations: 673.516 KiB)
  0.005849 seconds (14.00 k allocations: 811.289 KiB)
  0.004139 seconds (17.99 k allocations: 728.484 KiB)
  0.004744 seconds (15.04 k allocations: 837.820 KiB)
  0.003758 seconds (6.06 k allocations: 873.594 KiB)
  0.012472 seconds (21.37 k allocations: 2.023 MiB)
  0.071916 seconds (181.35 k allocations: 11.776 MiB)
(n, ts) = (5, [0.004872282, 0.005892772, 0.003969416, 0.004555498, 0.003675
116, 0.012444223])
  0.008968 seconds (19.59 k allocations: 842.000 KiB)
  0.008842 seconds (16.50 k allocations: 957.445 KiB)
  0.006231 seconds (21.74 k allocations: 869.188 KiB)
  0.006559 seconds (17.28 k allocations: 984.289 KiB)
  0.005592 seconds (6.28 k allocations: 1.170 MiB)
  0.018352 seconds (23.74 k allocations: 2.472 MiB)
  0.109672 seconds (211.08 k allocations: 14.483 MiB)
(n, ts) = (6, [0.008818193, 0.009056226, 0.006237606, 0.006817669, 0.005532
588, 0.018224412])
  0.013877 seconds (22.43 k allocations: 963.938 KiB)
  0.013718 seconds (19.59 k allocations: 1.108 MiB)
  0.007933 seconds (22.58 k allocations: 906.562 KiB)
  0.008371 seconds (18.26 k allocations: 1.063 MiB)
  0.009434 seconds (6.69 k allocations: 1.632 MiB)
  0.024194 seconds (25.23 k allocations: 2.881 MiB)
  0.155092 seconds (230.39 k allocations: 17.086 MiB)
(n, ts) = (7, [0.013928699, 0.01381498, 0.007857175, 0.008368479, 0.0093325
, 0.023820159])
  0.023499 seconds (28.32 k allocations: 1.193 MiB)
  0.021912 seconds (23.35 k allocations: 1.339 MiB)
  0.012624 seconds (35.36 k allocations: 1.257 MiB)
  0.011216 seconds (22.16 k allocations: 1.342 MiB)
  0.013031 seconds (6.53 k allocations: 2.099 MiB)
  0.085341 seconds (27.65 k allocations: 3.521 MiB, 60.34% gc time)
  0.283465 seconds (287.56 k allocations: 21.565 MiB, 18.17% gc time)
(n, ts) = (8, [0.023400112, 0.021637649, 0.012494851, 0.011333784, 0.013167
648, 0.03328892])
  0.038047 seconds (34.58 k allocations: 1.442 MiB)
  0.034881 seconds (28.46 k allocations: 1.610 MiB)
  0.016462 seconds (36.64 k allocations: 1.325 MiB)
  0.015262 seconds (23.45 k allocations: 1.514 MiB)
  0.023861 seconds (6.75 k allocations: 2.812 MiB)
  0.043466 seconds (28.99 k allocations: 4.115 MiB)
  0.343316 seconds (318.55 k allocations: 25.701 MiB)
(n, ts) = (9, [0.037584685, 0.034501885, 0.016500844, 0.014909058, 0.023721
904, 0.043441388])
  0.058178 seconds (39.44 k allocations: 1.667 MiB)
  0.053039 seconds (31.98 k allocations: 1.812 MiB)
  0.020613 seconds (32.59 k allocations: 1.295 MiB)
  0.018575 seconds (23.67 k allocations: 1.585 MiB)
  0.033491 seconds (6.90 k allocations: 3.714 MiB)
  0.056380 seconds (31.60 k allocations: 4.678 MiB)
  0.480644 seconds (333.17 k allocations: 29.567 MiB)
(n, ts) = (10, [0.058010382, 0.052566853, 0.020327278, 0.018461934, 0.03427
866, 0.056186192])
  0.133810 seconds (53.45 k allocations: 2.260 MiB)
  0.116816 seconds (43.05 k allocations: 2.462 MiB)
  0.043213 seconds (50.50 k allocations: 1.957 MiB)
  0.043882 seconds (37.39 k allocations: 2.494 MiB)
  0.186118 seconds (8.14 k allocations: 6.319 MiB, 75.48% gc time)
  0.090512 seconds (37.24 k allocations: 6.043 MiB)
  1.099266 seconds (460.37 k allocations: 43.135 MiB, 12.78% gc time)
(n, ts) = (12, [0.133364758, 0.117081927, 0.043238812, 0.043799809, 0.05783
3624, 0.088840423])
  0.415183 seconds (78.75 k allocations: 3.339 MiB)
  0.357135 seconds (62.90 k allocations: 3.644 MiB)
  0.079837 seconds (61.40 k allocations: 2.427 MiB)
  0.078654 seconds (46.65 k allocations: 3.529 MiB)
  0.106577 seconds (9.11 k allocations: 13.119 MiB)
  0.158995 seconds (43.74 k allocations: 8.799 MiB)
  2.387999 seconds (605.95 k allocations: 69.778 MiB)
(n, ts) = (15, [0.41260272, 0.35711927, 0.079382326, 0.078587826, 0.1055204
1, 0.157523495])
  0.734318 seconds (98.55 k allocations: 4.184 MiB)
  0.639409 seconds (78.38 k allocations: 4.515 MiB)
  0.101972 seconds (61.76 k allocations: 2.494 MiB)
  0.097754 seconds (46.30 k allocations: 4.018 MiB)
  0.173466 seconds (9.85 k allocations: 20.181 MiB)
  0.220062 seconds (47.57 k allocations: 11.249 MiB)
  3.948412 seconds (685.63 k allocations: 93.347 MiB)
(n, ts) = (17, [0.733151823, 0.643437446, 0.101251889, 0.097704585, 0.18739
4889, 0.217401958])
12-element Vector{Vector{Float64}}:
 [0.000771978, 0.001124828, 0.000964954, 0.001396004, 0.001044255, 0.002824
187]
 [0.001937073, 0.002545648, 0.00222592, 0.002767972, 0.001979493, 0.0061714
09]
 [0.002958324, 0.003268543, 0.002830089, 0.003202518, 0.002411925, 0.008375
981]
 [0.004872282, 0.005892772, 0.003969416, 0.004555498, 0.003675116, 0.012444
223]
 [0.008818193, 0.009056226, 0.006237606, 0.006817669, 0.005532588, 0.018224
412]
 [0.013928699, 0.01381498, 0.007857175, 0.008368479, 0.0093325, 0.023820159
]
 [0.023400112, 0.021637649, 0.012494851, 0.011333784, 0.013167648, 0.033288
92]
 [0.037584685, 0.034501885, 0.016500844, 0.014909058, 0.023721904, 0.043441
388]
 [0.058010382, 0.052566853, 0.020327278, 0.018461934, 0.03427866, 0.0561861
92]
 [0.133364758, 0.117081927, 0.043238812, 0.043799809, 0.057833624, 0.088840
423]
 [0.41260272, 0.35711927, 0.079382326, 0.078587826, 0.10552041, 0.157523495
]
 [0.733151823, 0.643437446, 0.101251889, 0.097704585, 0.187394889, 0.217401
958]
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
(n, result) = (2, (rss_before = 1187.8359375, rss_after = 1372.2734375, del
ta_mib = 184.4375, timing = 0.000501223))
(n, result) = (4, (rss_before = 1194.23046875, rss_after = 1389.59765625, d
elta_mib = 195.3671875, timing = 0.016271924))
(n, result) = (6, (rss_before = 1203.1796875, rss_after = 1396.87890625, de
lta_mib = 193.69921875, timing = 0.17088403))
(n, result) = (8, (rss_before = 1183.66015625, rss_after = 1385.09765625, d
elta_mib = 201.4375, timing = 0.999301902))
(n, result) = (10, (rss_before = 1187.8671875, rss_after = 1391.328125, del
ta_mib = 203.4609375, timing = 3.454937629))
(n, result) = (12, (rss_before = 1187.6875, rss_after = 1394.21875, delta_m
ib = 206.53125, timing = 11.265181683))
6-element Vector{@NamedTuple{rss_before::Float64, rss_after::Float64, delta
_mib::Float64, timing::Float64}}:
 (rss_before = 1187.8359375, rss_after = 1372.2734375, delta_mib = 184.4375
, timing = 0.000501223)
 (rss_before = 1194.23046875, rss_after = 1389.59765625, delta_mib = 195.36
71875, timing = 0.016271924)
 (rss_before = 1203.1796875, rss_after = 1396.87890625, delta_mib = 193.699
21875, timing = 0.17088403)
 (rss_before = 1183.66015625, rss_after = 1385.09765625, delta_mib = 201.43
75, timing = 0.999301902)
 (rss_before = 1187.8671875, rss_after = 1391.328125, delta_mib = 203.46093
75, timing = 3.454937629)
 (rss_before = 1187.6875, rss_after = 1394.21875, delta_mib = 206.53125, ti
ming = 11.265181683)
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
(n, result) = (2, (rss_before = 1182.6796875, rss_after = 1327.125, delta_m
ib = 144.4453125, timing = 0.001445307))
(n, result) = (4, (rss_before = 1180.078125, rss_after = 1331.5625, delta_m
ib = 151.484375, timing = 0.039968774))
(n, result) = (6, (rss_before = 1187.46875, rss_after = 1332.1640625, delta
_mib = 144.6953125, timing = 0.311209104))
(n, result) = (8, (rss_before = 1189.1328125, rss_after = 1329.48828125, de
lta_mib = 140.35546875, timing = 1.641910039))
(n, result) = (10, (rss_before = 1199.421875, rss_after = 1330.47265625, de
lta_mib = 131.05078125, timing = 7.182308578))
(n, result) = (12, (rss_before = 1182.71875, rss_after = 1345.64453125, del
ta_mib = 162.92578125, timing = 18.919443898))
6-element Vector{@NamedTuple{rss_before::Float64, rss_after::Float64, delta
_mib::Float64, timing::Float64}}:
 (rss_before = 1182.6796875, rss_after = 1327.125, delta_mib = 144.4453125,
 timing = 0.001445307)
 (rss_before = 1180.078125, rss_after = 1331.5625, delta_mib = 151.484375, 
timing = 0.039968774)
 (rss_before = 1187.46875, rss_after = 1332.1640625, delta_mib = 144.695312
5, timing = 0.311209104)
 (rss_before = 1189.1328125, rss_after = 1329.48828125, delta_mib = 140.355
46875, timing = 1.641910039)
 (rss_before = 1199.421875, rss_after = 1330.47265625, delta_mib = 131.0507
8125, timing = 7.182308578)
 (rss_before = 1182.71875, rss_after = 1345.64453125, delta_mib = 162.92578
125, timing = 18.919443898)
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
(name, n, result) = ("Interp user-Jacobian", 2, (rss_before = 1188.87109375
, rss_after = 1431.53515625, delta_mib = 242.6640625, timing = 0.002254305)
)
(name, n, result) = ("Interp user-Jacobian", 4, (rss_before = 1191.34765625
, rss_after = 1426.38671875, delta_mib = 235.0390625, timing = 0.037653386)
)
(name, n, result) = ("Interp user-Jacobian", 6, (rss_before = 1194.42578125
, rss_after = 1429.03515625, delta_mib = 234.609375, timing = 0.31622353))
(name, n, result) = ("Interp user-Jacobian", 8, (rss_before = 1188.28125, r
ss_after = 1455.16015625, delta_mib = 266.87890625, timing = 1.629411274))
(name, n, result) = ("Interp user-Jacobian", 10, (rss_before = 1189.796875,
 rss_after = 1460.32421875, delta_mib = 270.52734375, timing = 6.462307895)
)
(name, n, result) = ("Interp user-Jacobian", 12, (rss_before = 1191.8867187
5, rss_after = 1433.25, delta_mib = 241.36328125, timing = 18.168923181))
(name, n, result) = ("Interp AD-Jacobian", 2, (rss_before = 1186.98046875, 
rss_after = 1418.12109375, delta_mib = 231.140625, timing = 0.00144666))
(name, n, result) = ("Interp AD-Jacobian", 4, (rss_before = 1191.39453125, 
rss_after = 1425.296875, delta_mib = 233.90234375, timing = 0.024012304))
(name, n, result) = ("Interp AD-Jacobian", 6, (rss_before = 1203.47265625, 
rss_after = 1416.625, delta_mib = 213.15234375, timing = 0.185588705))
(name, n, result) = ("Interp AD-Jacobian", 8, (rss_before = 1190.15625, rss
_after = 1425.8203125, delta_mib = 235.6640625, timing = 0.983375707))
(name, n, result) = ("Interp AD-Jacobian", 10, (rss_before = 1201.62109375,
 rss_after = 1432.95703125, delta_mib = 231.3359375, timing = 3.604732878))
(name, n, result) = ("Interp AD-Jacobian", 12, (rss_before = 1180.8828125, 
rss_after = 1442.3125, delta_mib = 261.4296875, timing = 17.71420163))
(name, n, result) = ("Quad user-Jacobian", 2, (rss_before = 1181.51953125, 
rss_after = 1466.03515625, delta_mib = 284.515625, timing = 0.000766166))
(name, n, result) = ("Quad user-Jacobian", 4, (rss_before = 1188.50390625, 
rss_after = 1457.22265625, delta_mib = 268.71875, timing = 0.003321755))
(name, n, result) = ("Quad user-Jacobian", 6, (rss_before = 1195.22265625, 
rss_after = 1478.0, delta_mib = 282.77734375, timing = 0.012697356))
(name, n, result) = ("Quad user-Jacobian", 8, (rss_before = 1194.1484375, r
ss_after = 1457.20703125, delta_mib = 263.05859375, timing = 0.040011365))
(name, n, result) = ("Quad user-Jacobian", 10, (rss_before = 1200.07421875,
 rss_after = 1462.4140625, delta_mib = 262.33984375, timing = 0.221057729))
(name, n, result) = ("Quad user-Jacobian", 12, (rss_before = 1196.81640625,
 rss_after = 1462.62109375, delta_mib = 265.8046875, timing = 0.255978463))
(name, n, result) = ("Quad AD-Jacobian", 2, (rss_before = 1187.40234375, rs
s_after = 1457.3828125, delta_mib = 269.98046875, timing = 0.000725039))
(name, n, result) = ("Quad AD-Jacobian", 4, (rss_before = 1192.02734375, rs
s_after = 1476.57421875, delta_mib = 284.546875, timing = 0.003972773))
(name, n, result) = ("Quad AD-Jacobian", 6, (rss_before = 1186.75, rss_afte
r = 1445.625, delta_mib = 258.875, timing = 0.03215507))
(name, n, result) = ("Quad AD-Jacobian", 8, (rss_before = 1190.90625, rss_a
fter = 1482.60546875, delta_mib = 291.69921875, timing = 0.197571663))
(name, n, result) = ("Quad AD-Jacobian", 10, (rss_before = 1191.546875, rss
_after = 1444.28515625, delta_mib = 252.73828125, timing = 0.525841597))
(name, n, result) = ("Quad AD-Jacobian", 12, (rss_before = 1195.4453125, rs
s_after = 1522.8046875, delta_mib = 327.359375, timing = 1.473590147))
(name, n, result) = ("Gauss AD-Jacobian", 2, (rss_before = 1196.9609375, rs
s_after = 1424.5078125, delta_mib = 227.546875, timing = 0.000772669))
(name, n, result) = ("Gauss AD-Jacobian", 4, (rss_before = 1186.265625, rss
_after = 1428.8046875, delta_mib = 242.5390625, timing = 0.005967424))
(name, n, result) = ("Gauss AD-Jacobian", 6, (rss_before = 1184.06640625, r
ss_after = 1411.57421875, delta_mib = 227.5078125, timing = 0.026375316))
(name, n, result) = ("Gauss AD-Jacobian", 8, (rss_before = 1187.1875, rss_a
fter = 1432.87890625, delta_mib = 245.69140625, timing = 0.186774504))
(name, n, result) = ("Gauss AD-Jacobian", 10, (rss_before = 1198.01171875, 
rss_after = 1408.34375, delta_mib = 210.33203125, timing = 0.618152533))
(name, n, result) = ("Gauss AD-Jacobian", 12, (rss_before = 1199.140625, rs
s_after = 1446.60546875, delta_mib = 247.46484375, timing = 2.035777785))
(name, n, result) = ("GaussKronrod AD-Jacobian", 2, (rss_before = 1191.0117
1875, rss_after = 1411.2265625, delta_mib = 220.21484375, timing = 0.000806
984))
(name, n, result) = ("GaussKronrod AD-Jacobian", 4, (rss_before = 1184.5390
625, rss_after = 1426.69140625, delta_mib = 242.15234375, timing = 0.007949
31))
(name, n, result) = ("GaussKronrod AD-Jacobian", 6, (rss_before = 1184.5664
0625, rss_after = 1415.328125, delta_mib = 230.76171875, timing = 0.0591158
83))
(name, n, result) = ("GaussKronrod AD-Jacobian", 8, (rss_before = 1194.2734
375, rss_after = 1441.3359375, delta_mib = 247.0625, timing = 0.304000281))
(name, n, result) = ("GaussKronrod AD-Jacobian", 10, (rss_before = 1184.609
375, rss_after = 1448.796875, delta_mib = 264.1875, timing = 0.842994811))
(name, n, result) = ("GaussKronrod AD-Jacobian", 12, (rss_before = 1196.332
03125, rss_after = 1453.91796875, delta_mib = 257.5859375, timing = 5.71337
4423))
6-element Vector{@NamedTuple{name::String, results::Vector{@NamedTuple{rss_
before::Float64, rss_after::Float64, delta_mib::Float64, timing::Float64}}}
}:
 (name = "Interp user-Jacobian", results = [(rss_before = 1188.87109375, rs
s_after = 1431.53515625, delta_mib = 242.6640625, timing = 0.002254305), (r
ss_before = 1191.34765625, rss_after = 1426.38671875, delta_mib = 235.03906
25, timing = 0.037653386), (rss_before = 1194.42578125, rss_after = 1429.03
515625, delta_mib = 234.609375, timing = 0.31622353), (rss_before = 1188.28
125, rss_after = 1455.16015625, delta_mib = 266.87890625, timing = 1.629411
274), (rss_before = 1189.796875, rss_after = 1460.32421875, delta_mib = 270
.52734375, timing = 6.462307895), (rss_before = 1191.88671875, rss_after = 
1433.25, delta_mib = 241.36328125, timing = 18.168923181)])
 (name = "Interp AD-Jacobian", results = [(rss_before = 1186.98046875, rss_
after = 1418.12109375, delta_mib = 231.140625, timing = 0.00144666), (rss_b
efore = 1191.39453125, rss_after = 1425.296875, delta_mib = 233.90234375, t
iming = 0.024012304), (rss_before = 1203.47265625, rss_after = 1416.625, de
lta_mib = 213.15234375, timing = 0.185588705), (rss_before = 1190.15625, rs
s_after = 1425.8203125, delta_mib = 235.6640625, timing = 0.983375707), (rs
s_before = 1201.62109375, rss_after = 1432.95703125, delta_mib = 231.335937
5, timing = 3.604732878), (rss_before = 1180.8828125, rss_after = 1442.3125
, delta_mib = 261.4296875, timing = 17.71420163)])
 (name = "Quad user-Jacobian", results = [(rss_before = 1181.51953125, rss_
after = 1466.03515625, delta_mib = 284.515625, timing = 0.000766166), (rss_
before = 1188.50390625, rss_after = 1457.22265625, delta_mib = 268.71875, t
iming = 0.003321755), (rss_before = 1195.22265625, rss_after = 1478.0, delt
a_mib = 282.77734375, timing = 0.012697356), (rss_before = 1194.1484375, rs
s_after = 1457.20703125, delta_mib = 263.05859375, timing = 0.040011365), (
rss_before = 1200.07421875, rss_after = 1462.4140625, delta_mib = 262.33984
375, timing = 0.221057729), (rss_before = 1196.81640625, rss_after = 1462.6
2109375, delta_mib = 265.8046875, timing = 0.255978463)])
 (name = "Quad AD-Jacobian", results = [(rss_before = 1187.40234375, rss_af
ter = 1457.3828125, delta_mib = 269.98046875, timing = 0.000725039), (rss_b
efore = 1192.02734375, rss_after = 1476.57421875, delta_mib = 284.546875, t
iming = 0.003972773), (rss_before = 1186.75, rss_after = 1445.625, delta_mi
b = 258.875, timing = 0.03215507), (rss_before = 1190.90625, rss_after = 14
82.60546875, delta_mib = 291.69921875, timing = 0.197571663), (rss_before =
 1191.546875, rss_after = 1444.28515625, delta_mib = 252.73828125, timing =
 0.525841597), (rss_before = 1195.4453125, rss_after = 1522.8046875, delta_
mib = 327.359375, timing = 1.473590147)])
 (name = "Gauss AD-Jacobian", results = [(rss_before = 1196.9609375, rss_af
ter = 1424.5078125, delta_mib = 227.546875, timing = 0.000772669), (rss_bef
ore = 1186.265625, rss_after = 1428.8046875, delta_mib = 242.5390625, timin
g = 0.005967424), (rss_before = 1184.06640625, rss_after = 1411.57421875, d
elta_mib = 227.5078125, timing = 0.026375316), (rss_before = 1187.1875, rss
_after = 1432.87890625, delta_mib = 245.69140625, timing = 0.186774504), (r
ss_before = 1198.01171875, rss_after = 1408.34375, delta_mib = 210.33203125
, timing = 0.618152533), (rss_before = 1199.140625, rss_after = 1446.605468
75, delta_mib = 247.46484375, timing = 2.035777785)])
 (name = "GaussKronrod AD-Jacobian", results = [(rss_before = 1191.01171875
, rss_after = 1411.2265625, delta_mib = 220.21484375, timing = 0.000806984)
, (rss_before = 1184.5390625, rss_after = 1426.69140625, delta_mib = 242.15
234375, timing = 0.00794931), (rss_before = 1184.56640625, rss_after = 1415
.328125, delta_mib = 230.76171875, timing = 0.059115883), (rss_before = 119
4.2734375, rss_after = 1441.3359375, delta_mib = 247.0625, timing = 0.30400
0281), (rss_before = 1184.609375, rss_after = 1448.796875, delta_mib = 264.
1875, timing = 0.842994811), (rss_before = 1196.33203125, rss_after = 1453.
91796875, delta_mib = 257.5859375, timing = 5.713374423)])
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
  [da2b9cff] Mooncake v0.5.84
  [1dea7af3] OrdinaryDiffEq v7.8.4
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.9.4
⌃ [65888b18] ParameterizedFunctions v5.27.3
  [91a5bcdd] Plots v1.41.11
  [08abe8d2] PrettyTables v3.5.1
  [37e2e3b7] ReverseDiff v1.18.16
⌃ [31c91b34] SciMLBenchmarks v0.2.3
⌃ [1ed8b502] SciMLSensitivity v7.119.18
⌃ [90137ffa] StaticArrays v1.9.26
  [c3572dad] Sundials v6.12.12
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
⌃ [70df07ce] BracketingNonlinearSolve v1.17.0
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
⌃ [6bb917b9] ModelingToolkitTearing v1.20.10
  [da2b9cff] Mooncake v0.5.84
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
⌃ [1fd47b50] QuadGK v2.11.3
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
⌃ [f2b01f46] Roots v3.0.18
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
  [c3572dad] Sundials v6.12.12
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

