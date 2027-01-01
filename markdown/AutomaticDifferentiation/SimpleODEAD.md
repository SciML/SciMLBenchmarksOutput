---
author: "Chris Rackauckas and Yingbo Ma"
title: "Differentiation of Simple ODE Benchmarks"
---


From the paper [A Comparison of Automatic Differentiation and Continuous Sensitivity Analysis for Derivatives of Differential Equation Solutions](https://ieeexplore.ieee.org/abstract/document/9622796)

```julia
using ParameterizedFunctions, OrdinaryDiffEq, LinearAlgebra, StaticArrays
using OrdinaryDiffEqRosenbrock
using SciMLSensitivity, ForwardDiff, FiniteDiff, ReverseDiff, BenchmarkTools, Test
using DataFrames, PrettyTables, Markdown
tols = (abstol = 1e-5, reltol = 1e-7)
```

```
(abstol = 1.0e-5, reltol = 1.0e-7)
```





## Define the Test ODEs

```julia
function lvdf(du, u, p, t)
    a, b, c = p
    x, y = u
    du[1] = a*x - b*x*y
    du[2] = -c*y + x*y
    nothing
end

function lvcom_df(du, u, p, t)
    a, b, c = p
    x, y, s1, s2, s3, s4, s5, s6 = u
    du[1] = a*x - b*x*y
    du[2] = -c*y + x*y
    #####################
    #     [a-by -bx]
    # J = [        ]
    #     [y    x-c]
    #####################
    J = @SMatrix [a-b*y -b*x
                  y x-c]
    JS = J*@SMatrix[s1 s3 s5
                    s2 s4 s6]
    G = @SMatrix [x -x*y 0
                  0 0 -y]
    du[3:end] .= vec(JS+G)
    nothing
end

lvdf_with_jacobian = ODEFunction{true, SciMLBase.FullSpecialize}(lvdf, jac = (
    J, u, p, t)->begin
    a, b, c = p
    x, y = u
    J[1] = a-b*y
    J[2] = y
    J[3] = -b*x
    J[4] = x-c
    nothing
end)

u0 = [1.0, 1.0];
tspan = (0.0, 10.0);
p = [1.5, 1.0, 3.0];
lvcom_u0 = [u0...; zeros(6)]
lvprob = ODEProblem{true, SciMLBase.FullSpecialize}(lvcom_df, lvcom_u0, tspan, p)
```

```
ODEProblem with uType Vector{Float64} and tType Float64. In-place: true
Non-trivial mass matrix: false
timespan: (0.0, 10.0)
u0: 8-element Vector{Float64}:
 1.0
 1.0
 0.0
 0.0
 0.0
 0.0
 0.0
 0.0
```



```julia
pkpdf = @ode_def begin
    dEv = -Ka1*Ev
    dCent = Ka1*Ev - (CL+Vmax/(Km+(Cent/Vc))+Q)*(Cent/Vc) + Q*(Periph/Vp) - Q2*(Cent/Vc) +
            Q2*(Periph2/Vp2)
    dPeriph = Q*(Cent/Vc) - Q*(Periph/Vp)
    dPeriph2 = Q2*(Cent/Vc) - Q2*(Periph2/Vp2)
    dResp = Kin*(1-(IMAX*(Cent/Vc)^γ/(IC50^γ+(Cent/Vc)^γ))) - Kout*Resp
end Ka1 CL Vc Q Vp Kin Kout IC50 IMAX γ Vmax Km Q2 Vp2

pkpdp = [
    1, # Ka1  Absorption rate constant 1 (1/time)
    1, # CL   Clearance (volume/time)
    20, # Vc   Central volume (volume)
    2, # Q    Inter-compartmental clearance (volume/time)
    10, # Vp   Peripheral volume of distribution (volume)
    10, # Kin  Response in rate constant (1/time)
    2, # Kout Response out rate constant (1/time)
    2, # IC50 Concentration for 50% of max inhibition (mass/volume)
    1, # IMAX Maximum inhibition
    1, # γ    Emax model sigmoidicity
    0, # Vmax Maximum reaction velocity (mass/time)
    2,  # Km   Michaelis constant (mass/volume)
    0.5, # Q2    Inter-compartmental clearance2 (volume/time)
    100 # Vp2   Peripheral2 volume of distribution (volume)
];

pkpdu0 = [100, eps(), eps(), eps(), 5.0] # exact zero in the initial condition triggers NaN in Jacobian
#pkpdu0 = ones(5)
pkpdcondition = function (u, t, integrator)
    t in 0:24:240
end
pkpdaffect! = function (integrator)
    integrator.u[1] += 100
end
pkpdcb = DiscreteCallback(pkpdcondition, pkpdaffect!, save_positions = (false, true))
pkpdtspan = (0.0, 240.0)
pkpdprob = ODEProblem{true, SciMLBase.FullSpecialize}(pkpdf.f, pkpdu0, pkpdtspan, pkpdp)

pkpdfcomp = let pkpdf=pkpdf, J=zeros(5, 5), JP=zeros(5, 14), tmpdu=zeros(5, 14)
    function (du, u, p, t)
        pkpdf.f(@view(du[:, 1]), u, p, t)
        pkpdf.jac(J, u, p, t)
        pkpdf.paramjac(JP, u, p, t)
        mul!(tmpdu, J, @view(u[:, 2:end]))
        du[:, 2:end] .= tmpdu .+ JP
        nothing
    end
end
pkpdcompprob = ODEProblem{true, SciMLBase.FullSpecialize}(
    pkpdfcomp, hcat(pkpdprob.u0, zeros(5, 14)), pkpdprob.tspan, pkpdprob.p)
```

```
ODEProblem with uType Matrix{Float64} and tType Float64. In-place: true
Non-trivial mass matrix: false
timespan: (0.0, 240.0)
u0: 5×15 Matrix{Float64}:
 100.0          0.0  0.0  0.0  0.0  0.0  …  0.0  0.0  0.0  0.0  0.0  0.0  0
.0
   2.22045e-16  0.0  0.0  0.0  0.0  0.0     0.0  0.0  0.0  0.0  0.0  0.0  0
.0
   2.22045e-16  0.0  0.0  0.0  0.0  0.0     0.0  0.0  0.0  0.0  0.0  0.0  0
.0
   2.22045e-16  0.0  0.0  0.0  0.0  0.0     0.0  0.0  0.0  0.0  0.0  0.0  0
.0
   5.0          0.0  0.0  0.0  0.0  0.0     0.0  0.0  0.0  0.0  0.0  0.0  0
.0
```



```julia
pollution = @ode_def begin
    dy1 = -k1 * y1-k10*y11*y1-k14*y1*y6-k23*y1*y4-k24*y19*y1+
          k2 * y2 * y4+k3 * y5 * y2+k9 * y11 * y2+k11*y13+k12*y10*y2+k22*y19+k25*y20
    dy2 = -k2 * y2 * y4-k3 * y5 * y2-k9 * y11 * y2-k12*y10*y2+k1 * y1+k21*y19
    dy3 = -k15*y3+k1 * y1+k17*y4+k19*y16+k22*y19
    dy4 = -k2 * y2 * y4-k16*y4-k17*y4-k23*y1*y4+k15*y3
    dy5 = -k3 * y5 * y2+k4 * y7+k4 * y7+k6 * y7 * y6+k7 * y9+k13*y14+k20*y17*y6
    dy6 = -k6 * y7 * y6-k8 * y9 * y6-k14*y1*y6-k20*y17*y6+k3 * y5 * y2+k18*y16+k18*y16
    dy7 = -k4 * y7-k5 * y7-k6 * y7 * y6+k13*y14
    dy8 = k4 * y7+k5 * y7+k6 * y7 * y6+k7 * y9
    dy9 = -k7 * y9-k8 * y9 * y6
    dy10 = -k12*y10*y2+k7 * y9+k9 * y11 * y2
    dy11 = -k9 * y11 * y2-k10*y11*y1+k8 * y9 * y6+k11*y13
    dy12 = k9 * y11 * y2
    dy13 = -k11*y13+k10*y11*y1
    dy14 = -k13*y14+k12*y10*y2
    dy15 = k14*y1*y6
    dy16 = -k18*y16-k19*y16+k16*y4
    dy17 = -k20*y17*y6
    dy18 = k20*y17*y6
    dy19 = -k21*y19-k22*y19-k24*y19*y1+k23*y1*y4+k25*y20
    dy20 = -k25*y20+k24*y19*y1
end k1 k2 k3 k4 k5 k6 k7 k8 k9 k10 k11 k12 k13 k14 k15 k16 k17 k18 k19 k20 k21 k22 k23 k24 k25

function make_pollution()
    comp = let pollution = pollution, J = zeros(20, 20), JP = zeros(20, 25),
        tmpdu = zeros(20, 25), tmpu = zeros(20, 25)

        function comp(du, u, p, t)
            tmpu .= @view(u[:, 2:26])
            pollution(@view(du[:, 1]), u, p, t)
            pollution.jac(J, u, p, t)
            pollution.paramjac(JP, u, p, t)
            mul!(tmpdu, J, tmpu)
            du[:, 2:26] .= tmpdu .+ JP
            nothing
        end
    end

    u0 = zeros(20)
    p = [.35e0, .266e2, .123e5, .86e-3, .82e-3, .15e5, .13e-3, .24e5, .165e5,
        .9e4, .22e-1, .12e5, .188e1, .163e5, .48e7, .35e-3, .175e-1,
        .1e9, .444e12, .124e4, .21e1, .578e1, .474e-1, .178e4, .312e1]
    u0[2] = 0.2
    u0[4] = 0.04
    u0[7] = 0.1
    u0[8] = 0.3
    u0[9] = 0.01
    u0[17] = 0.007
    compu0 = zeros(20, 26)
    compu0[1:20] .= u0
    comp, u0, p, compu0
end
```

```
make_pollution (generic function with 1 method)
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
    ODEProblem{true, SciMLBase.FullSpecialize}(
        brusselator_comp, copy([u0; zeros((N^2*2)*(N^2*4))]), (0.0, 10.0), p)
end
```

```
makebrusselator (generic function with 2 methods)
```





## Differentiation Setups

```julia
function diffeq_sen(prob, args...; kwargs...)
    diffeq_sen(prob.f, prob.u0, prob.tspan, prob.p, args...; kwargs...)
end
function auto_sen(prob, args...; kwargs...)
    auto_sen(prob.f, prob.u0, prob.tspan, prob.p, args...; kwargs...)
end

function diffeq_sen(
        f, u0, tspan, p, alg = Tsit5(); sensalg = ForwardSensitivity(), kwargs...)
    prob = ODEForwardSensitivityProblem(f, u0, tspan, p, sensalg)
    sol = solve(prob, alg; save_everystep = false, kwargs...)
    extract_local_sensitivities(sol, length(sol.t))[2]
end

function auto_sen(f, u0, tspan, p, alg = Tsit5(); kwargs...)
    test_f(p) = begin
        prob = ODEProblem{true, SciMLBase.FullSpecialize}(f, eltype(p).(u0), tspan, p)
        solve(prob, alg; save_everystep = false, kwargs...).u[end]
    end
    ForwardDiff.jacobian(test_f, p)
end

function numerical_sen(f, u0, tspan, p, alg = Tsit5(); kwargs...)
    test_f(out, p) = begin
        prob = ODEProblem{true, SciMLBase.FullSpecialize}(f, eltype(p).(u0), tspan, p)
        copyto!(out, solve(prob, alg; kwargs...).u[end])
    end
    J = Matrix{Float64}(undef, length(u0), length(p))
    FiniteDiff.finite_difference_jacobian!(
        J, test_f, p, FiniteDiff.JacobianCache(p, Array{Float64}(undef, length(u0))))
    return J
end

struct BacksolveFailure <: Exception
    reason::String
end

function checked_backsolve(adj_prob, alg; kwargs...)
    adj_sol = try
        solve(adj_prob, alg; save_everystep = false, save_start = false, kwargs..., save_end = true)
    catch err
        err isa DomainError || rethrow()
        throw(BacksolveFailure("reverse integration raised " * sprint(showerror, err)))
    end
    t0 = last(adj_sol.prob.tspan)
    last_time = isempty(adj_sol.t) ? nothing : last(adj_sol.t)
    if !SciMLBase.successful_retcode(adj_sol) || last_time != t0
        throw(BacksolveFailure("reverse integration did not complete successfully at t0 = $t0 " *
            "(retcode $(adj_sol.retcode), last saved time $last_time)"))
    end
    final_state = last(adj_sol.u)
    all(isfinite, final_state) || throw(BacksolveFailure("non-finite reverse state at t0 = $t0"))
    return adj_sol
end

struct CheckedBacksolve{A}
    alg::A
end

SciMLBase.forwarddiffs_model(alg::CheckedBacksolve) = SciMLBase.forwarddiffs_model(alg.alg)
SciMLBase.forwarddiffs_model_time(alg::CheckedBacksolve) = SciMLBase.forwarddiffs_model_time(alg.alg)
SciMLBase.solve(prob::ODEProblem, alg::CheckedBacksolve; kwargs...) =
    checked_backsolve(prob, alg.alg; kwargs...)

function diffeq_sen_l2(df, u0, tspan, p, t, alg = Tsit5();
        abstol = 1e-5, reltol = 1e-7,
        sensalg = InterpolatingAdjoint(), backsolve_checkpoints = identity, kwargs...)
    prob = ODEProblem(df, u0, tspan, p)
    dg(out, u, p, t, i) = (out .= u .- 1.0)
    if sensalg isa BacksolveAdjoint
        integrator = init(prob, alg; abstol, reltol, kwargs...)
        solve!(integrator)
        sol = integrator.sol
        t0, tf = sol.prob.tspan
        reached = integrator.t
        terminated = sol.retcode == SciMLBase.ReturnCode.Terminated
        if !SciMLBase.successful_retcode(sol) || (!terminated && reached != tf)
            throw(BacksolveFailure("forward solve did not reach its endpoint ($(sol.retcode))"))
        end
        lo, hi = minmax(t0, reached)
        covered(time) = lo <= convert(typeof(reached), time) <= hi
        if !all(covered, t)
            throw(BacksolveFailure("forward solve did not cover all loss observations ($(sol.retcode))"))
        end
        if isempty(sol.t) || last(sol.t) != reached
            # Preserve the caller's checkpoint grid before saving the state needed to start the adjoint.
            checkpoints = backsolve_checkpoints(copy(sol.t))
            _, saved_endpoint = SciMLBase.savevalues!(integrator, true)
            saved_endpoint || throw(BacksolveFailure("could not save the forward endpoint at t = $reached"))
        else
            checkpoints = backsolve_checkpoints(sol.t)
        end
        if terminated
            checkpoints = filter(covered, checkpoints)
        end
        return adjoint_sensitivities(
            sol, CheckedBacksolve(alg); t, dgdu_discrete = dg,
            abstol, reltol, sensealg = sensalg, checkpoints
        )[2]
    end
    sol = solve(prob, alg, sensealg = SciMLSensitivity.SensitivityADPassThrough(),
        abstol = abstol, reltol = reltol; kwargs...)
    adjoint_sensitivities(sol, alg; t, abstol = abstol, dgdu_discrete = dg,
        reltol = reltol, sensealg = sensalg)[2]
end

function auto_sen_l2(
        f, u0, tspan, p, t, alg = Tsit5(); diffalg = ReverseDiff.gradient, kwargs...)
    test_f(p) = begin
        prob = ODEProblem{true, SciMLBase.FullSpecialize}(f, eltype(p).(u0), tspan, p)
        sol = solve(prob, alg; sensealg = SciMLSensitivity.SensitivityADPassThrough(), kwargs...)(t)
        sum(sol.u) do x
            sum(z->(1-z)^2/2, x)
        end
    end
    diffalg(test_f, p)
end

function numerical_sen_l2(f, u0, tspan, p, t, alg = Tsit5(); kwargs...)
    test_f(p) = begin
        prob = ODEProblem(f, eltype(p).(u0), tspan, p)
        sol = solve(prob, alg; kwargs...)(t)
        sum(sol.u) do x
            sum(z->(1-z)^2/2, x)
        end
    end
    FiniteDiff.finite_difference_gradient(test_f, p, Val{:central})
end
```

```
numerical_sen_l2 (generic function with 2 methods)
```



```julia
_adjoint_methods = ntuple(3) do ii
    Alg = (InterpolatingAdjoint, QuadratureAdjoint, BacksolveAdjoint)[ii]
    (
        user = Alg(autodiff = false, autojacvec = false), # user Jacobian
        adjc = Alg(autodiff = true, autojacvec = false), # AD Jacobian
        advj = Alg(autodiff = true, autojacvec = EnzymeVJP()) # AD vJ
    )
end |> NamedTuple{(:interp, :quad, :backsol)}
@isdefined(ADJOINT_METHODS) ||
    (const ADJOINT_METHODS = mapreduce(collect, vcat, _adjoint_methods))
```

```
9-element Vector{SciMLBase.AbstractAdjointSensitivityAlgorithm{0, AD, Val{:
central}} where AD}:
 SciMLSensitivity.InterpolatingAdjoint{0, false, Val{:central}, Bool}(false
, false, false)
 SciMLSensitivity.InterpolatingAdjoint{0, true, Val{:central}, Bool}(false,
 false, false)
 SciMLSensitivity.InterpolatingAdjoint{0, true, Val{:central}, SciMLSensiti
vity.EnzymeVJP{EnzymeCore.ReverseMode{false, false, false, EnzymeCore.FFIAB
I, false, false}}}(SciMLSensitivity.EnzymeVJP{EnzymeCore.ReverseMode{false,
 false, false, EnzymeCore.FFIABI, false, false}}(0, EnzymeCore.ReverseMode{
false, false, false, EnzymeCore.FFIABI, false, false}()), false, false)
 SciMLSensitivity.QuadratureAdjoint{0, false, Val{:central}, Bool, Val{true
}}(false, 1.0e-6, 0.001, Val{true}())
 SciMLSensitivity.QuadratureAdjoint{0, true, Val{:central}, Bool, Val{true}
}(false, 1.0e-6, 0.001, Val{true}())
 SciMLSensitivity.QuadratureAdjoint{0, true, Val{:central}, SciMLSensitivit
y.EnzymeVJP{EnzymeCore.ReverseMode{false, false, false, EnzymeCore.FFIABI, 
false, false}}, Val{true}}(SciMLSensitivity.EnzymeVJP{EnzymeCore.ReverseMod
e{false, false, false, EnzymeCore.FFIABI, false, false}}(0, EnzymeCore.Reve
rseMode{false, false, false, EnzymeCore.FFIABI, false, false}()), 1.0e-6, 0
.001, Val{true}())
 SciMLSensitivity.BacksolveAdjoint{0, false, Val{:central}, Bool}(false, tr
ue, false)
 SciMLSensitivity.BacksolveAdjoint{0, true, Val{:central}, Bool}(false, tru
e, false)
 SciMLSensitivity.BacksolveAdjoint{0, true, Val{:central}, SciMLSensitivity
.EnzymeVJP{EnzymeCore.ReverseMode{false, false, false, EnzymeCore.FFIABI, f
alse, false}}}(SciMLSensitivity.EnzymeVJP{EnzymeCore.ReverseMode{false, fal
se, false, EnzymeCore.FFIABI, false, false}}(0, EnzymeCore.ReverseMode{fals
e, false, false, EnzymeCore.FFIABI, false, false}()), true, false)
```





## Run Forward Mode Benchmarks

These are testing for the construction of the full Jacobian.

```julia
forward_lv = let
    @info "Running the Lotka-Volterra model:"
    @info "  Running compile-time CSA"
    t1 = @belapsed solve($lvprob, $(Tsit5()); $tols...)
    @info "  Running DSA"
    t2 = @belapsed auto_sen($lvdf, $u0, $tspan, $p, $(Tsit5()); $tols...)
    @info "  Running CSA user-Jacobian"
    t3 = @belapsed diffeq_sen($lvdf_with_jacobian, $u0, $tspan, $p, $(Tsit5());
        sensalg = ForwardSensitivity(autodiff = false, autojacvec = false), $tols...)
    @info "  Running AD-Jacobian"
    t4 = @belapsed diffeq_sen($lvdf, $u0, $tspan, $p, $(Tsit5());
        sensalg = ForwardSensitivity(autojacvec = false), $tols...)
    @info "  Running AD-Jv seeding"
    t5 = @belapsed diffeq_sen($lvdf, $u0, $tspan, $p, $(Tsit5());
        sensalg = ForwardSensitivity(autojacvec = true), $tols...)
    @info "  Running numerical differentiation"
    t6 = @belapsed numerical_sen($lvdf, $u0, $tspan, $p, $(Tsit5()); $tols...)
    print('\n')
    [t1, t2, t3, t4, t5, t6]
end
```

```
6-element Vector{Float64}:
 2.9856e-5
 1.8935e-5
 7.5794e-5
 9.6533e-5
 7.5924e-5
 7.2627e-5
```



```julia
forward_bruss = let
    @info "Running the Brusselator model:"
    n = 5
    # Run low tolerance to test correctness
    bfun, b_u0, b_p, brusselator_jac, brusselator_comp = makebrusselator(n)
    sol1 = @time numerical_sen(
        bfun, b_u0, (0.0, 10.0), b_p, Rodas5(), abstol = 1.0e-6, reltol = 1.0e-8
    )
    sol2 = @time auto_sen(
        bfun, b_u0, (0.0, 10.0), b_p, Rodas5(), abstol = 1e-5, reltol = 1e-7);
    @test sol1 ≈ sol2 atol=1e-2
    sol3 = @time diffeq_sen(bfun, b_u0, (0.0, 10.0), b_p, Rodas5(autodiff = AutoFiniteDiff()),
        abstol = 1e-5, reltol = 1e-7);
    @test sol1 ≈ hcat(sol3...) atol=1e-3
    sol4 = @time diffeq_sen(
        ODEFunction{true, SciMLBase.FullSpecialize}(bfun, jac = brusselator_jac), b_u0,
        (0.0, 10.0), b_p, Rodas5(autodiff = AutoFiniteDiff()), abstol = 1e-5, reltol = 1e-7,
        sensalg = ForwardSensitivity(autodiff = false, autojacvec = false));
    @test sol1 ≈ hcat(sol4...) atol=1e-2
    sol5 = @time solve(brusselator_comp, Rodas5(autodiff = AutoFiniteDiff()), abstol = 1e-5, reltol = 1e-7);
    @test sol1 ≈ reshape(sol5.u[end][(2n * n + 1):end], 2n*n, 4n*n) atol=1e-3

    # High tolerance to benchmark
    @info "  Running compile-time CSA"
    t1 = @belapsed solve($brusselator_comp, $(Rodas5(autodiff = AutoFiniteDiff())); $tols...);
    @info "  Running DSA"
    t2 = @belapsed auto_sen($bfun, $b_u0, $((0.0, 10.0)), $b_p, $(Rodas5()); $tols...);
    @info "  Running CSA user-Jacobian"
    t3 = @belapsed diffeq_sen(
        $(ODEFunction{true, SciMLBase.FullSpecialize}(bfun, jac = brusselator_jac)),
        $b_u0, $((0.0, 10.0)), $b_p, $(Rodas5(autodiff = AutoFiniteDiff()));
        sensalg = ForwardSensitivity(autodiff = false, autojacvec = false), $tols...);
    @info "  Running AD-Jacobian"
    t4 = @belapsed diffeq_sen(
        $bfun, $b_u0, $((0.0, 10.0)), $b_p, $(Rodas5(autodiff = AutoFiniteDiff()));
        sensalg = ForwardSensitivity(autojacvec = false), $tols...);
    @info "  Running AD-Jv seeding"
    t5 = @belapsed diffeq_sen(
        $bfun, $b_u0, $((0.0, 10.0)), $b_p, $(Rodas5(autodiff = AutoFiniteDiff()));
        sensalg = ForwardSensitivity(autojacvec = true), $tols...);
    @info "  Running numerical differentiation"
    t6 = @belapsed numerical_sen($bfun, $b_u0, $((0.0, 10.0)), $b_p, $(Rodas5()); $tols...);
    print('\n')
    [t1, t2, t3, t4, t5, t6]
end
```

```
3.209159 seconds (11.72 M allocations: 579.150 MiB, 1.64% gc time, 91.08%
 compilation time)
  5.923725 seconds (24.32 M allocations: 1.120 GiB, 1.38% gc time, 96.65% c
ompilation time)
 56.373845 seconds (13.76 M allocations: 1.217 GiB, 0.42% gc time, 5.89% co
mpilation time)
 60.328223 seconds (19.76 M allocations: 1.671 GiB, 0.88% gc time, 6.27% co
mpilation time)
 43.427873 seconds (8.00 M allocations: 1.096 GiB, 0.98% gc time, 5.60% com
pilation time)

6-element Vector{Float64}:
 41.027869013
  0.19718208
 54.932523883
 50.080849744
 57.945118666
  0.194538228
```



```julia
forward_pollution = let
    @info "Running the pollution model:"
    pcomp, pu0, pp, pcompu0 = make_pollution()
    ptspan = (0.0, 60.0)
    @info "  Running compile-time CSA"
    t1 = 0#@belapsed solve($(ODEProblem(pcomp, pcompu0, ptspan, pp)), $(Rodas5(autodiff=AutoFiniteDiff())),);
    @info "  Running DSA"
    t2 = @belapsed auto_sen($(ODEFunction{true, SciMLBase.FullSpecialize}(pollution.f)),
        $pu0, $ptspan, $pp, $(Rodas5()); $tols...);
    @info "  Running CSA user-Jacobian"
    t3 = @belapsed diffeq_sen(
        $(ODEFunction{true, SciMLBase.FullSpecialize}(pollution.f, jac = pollution.jac)),
        $pu0, $ptspan, $pp, $(Rodas5(autodiff = AutoFiniteDiff()));
        sensalg = ForwardSensitivity(autodiff = false, autojacvec = false), $tols...);
    @info "  Running AD-Jacobian"
    t4 = @belapsed diffeq_sen($(ODEFunction{true, SciMLBase.FullSpecialize}(pollution.f)),
        $pu0, $ptspan, $pp, $(Rodas5(autodiff = AutoFiniteDiff()));
        sensalg = ForwardSensitivity(autojacvec = false), $tols...);
    @info "  Running AD-Jv seeding"
    t5 = @belapsed diffeq_sen($(ODEFunction{true, SciMLBase.FullSpecialize}(pollution.f)),
        $pu0, $ptspan, $pp, $(Rodas5(autodiff = AutoFiniteDiff()));
        sensalg = ForwardSensitivity(autojacvec = true), $tols...);
    @info "  Running numerical differentiation"
    t6 = @belapsed numerical_sen(
        $(ODEFunction{true, SciMLBase.FullSpecialize}(pollution.f)),
        $pu0, $ptspan, $pp, $(Rodas5()); $tols...);
    print('\n')
    [t1, t2, t3, t4, t5, t6]
end
```

```
6-element Vector{Float64}:
 0.0
 0.004433424
 0.061813928
 0.106221475
 0.076263599
 0.003379133
```



```julia
forward_pkpd = let
    @info "Running the PKPD model:"
    #sol1 = solve(pkpdcompprob, Tsit5(),abstol=1e-5,reltol=1e-7,callback=pkpdcb,tstops=0:24:240,).u[end][6:end]
    sol2 = vec(auto_sen(pkpdprob, Tsit5(), abstol = 1e-5, reltol = 1e-7,
        callback = pkpdcb, tstops = 0:24:240))
    sol3 = vec(hcat(diffeq_sen(pkpdprob, Tsit5(), abstol = 1e-5, reltol = 1e-7,
        callback = pkpdcb, tstops = 0:24:240)...))
    #@test sol1 ≈ sol2 atol=1e-3
    @test sol2 ≈ sol3 atol=1e-3
    @info "  Running compile-time CSA"
    #t1 = @belapsed solve($pkpdcompprob, $(Tsit5()),callback=$pkpdcb,tstops=0:24:240,);
    @info "  Running DSA"
    t2 = @belapsed auto_sen($(pkpdf.f), $pkpdu0, $pkpdtspan, $pkpdp, $(Tsit5());
        callback = $pkpdcb, tstops = 0:24:240, $tols...);
    @info "  Running CSA user-Jacobian"
    t3 = @belapsed diffeq_sen(
        $(ODEFunction{true, SciMLBase.FullSpecialize}(pkpdf.f, jac = pkpdf.jac)),
        $pkpdu0, $pkpdtspan, $pkpdp, $(Tsit5()); callback = $pkpdcb, tstops = 0:24:240,
        sensalg = ForwardSensitivity(autodiff = false, autojacvec = false), $tols...);
    @info "  Running AD-Jacobian"
    t4 = @belapsed diffeq_sen($(pkpdf.f), $pkpdu0, $pkpdtspan, $pkpdp,
        $(Tsit5()); callback = $pkpdcb, tstops = 0:24:240,
        sensalg = ForwardSensitivity(autojacvec = false), $tols...);
    @info "  Running AD-Jv seeding"
    t5 = @belapsed diffeq_sen($(pkpdf.f), $pkpdu0, $pkpdtspan, $pkpdp,
        $(Tsit5()); callback = $pkpdcb, tstops = 0:24:240,
        sensalg = ForwardSensitivity(autojacvec = true), $tols...);
    @info "  Running numerical differentiation"
    t6 = @belapsed numerical_sen($(pkpdf.f), $pkpdu0, $pkpdtspan, $pkpdp, $(Tsit5());
        callback = $pkpdcb, tstops = 0:24:240, $tols...);
    print('\n')
    [0, t2, t3, t4, t5, t6]
end
```

```
6-element Vector{Float64}:
 0.0
 0.000551005
 0.001785418
 0.001431487
 0.002249189
 0.002374657
```



```julia
forward_methods = ["Compile-time CSA", "DSA", "CSA user-Jacobian",
    "AD-Jacobian", "AD-Jv seeding", "Numerical Differentiation"]
forward_timings = DataFrame(
    methods = forward_methods, LV = forward_lv, Bruss = forward_bruss,
    Pollution = forward_pollution, PKPD = forward_pkpd)
display(forward_timings)
```

```
6×5 DataFrame
 Row │ methods                    LV         Bruss      Pollution   PKPD
     │ String                     Float64    Float64    Float64     Float64
─────┼─────────────────────────────────────────────────────────────────────
─────
   1 │ Compile-time CSA           2.9856e-5  41.0279    0.0         0.0
   2 │ DSA                        1.8935e-5   0.197182  0.00443342  0.00055
1005
   3 │ CSA user-Jacobian          7.5794e-5  54.9325    0.0618139   0.00178
542
   4 │ AD-Jacobian                9.6533e-5  50.0808    0.106221    0.00143
149
   5 │ AD-Jv seeding              7.5924e-5  57.9451    0.0762636   0.00224
919
   6 │ Numerical Differentiation  7.2627e-5   0.194538  0.00337913  0.00237
466
```





## Run Adjoint Benchmarks

Adjoint requires a slightly different setup even with forward mode ADs since it requires
a loss function choice. For that we simply take the L2 norm of the solution.

Each block records the time and relative error
`maximum(abs, g .- g_ForwardDiff) / maximum(abs, g_ForwardDiff)` of the gradient it
returns. The direct adjoint API can return the last gradient from a failed reverse solve.
For `BacksolveAdjoint`, we check the reverse ODE solution before
`adjoint_sensitivities` extracts the gradient. We require a successful return code, a
saved endpoint at the initial time, and a finite augmented state there. A forward
callback may terminate the solve once all loss observation times are covered. Backsolve also
retains the last integrated state internally if the forward save grid omits it. The loss
observation times and the input grid used to choose checkpoints stay the same.
An incomplete or non-finite solve, or a `DomainError` during reverse integration, prints
a diagnostic and records `missing` in both tables.

Brusselator and Pollution use reverse checkpoints spaced by 0.01 and 0.001,
respectively, over the full time span. PKPD adds 61 geometrically spaced checkpoints from
`1e-16` to `1e-1` h to the forward solver's saved times. Checkpoints reset the
reconstructed state to limit error growth during reverse integration. The loss is still
evaluated at the original observation times, and the error table assesses the accuracy
of completed solves against ForwardDiff.

```julia
relerr(g_ref, g) = maximum(abs, g_ref .- vec(g)) / maximum(abs, g_ref)
adjoint_relerrs(g_ref, gradients, timings) =
    [ismissing(t) ? missing : relerr(g_ref, g) for (g, t) in zip(gradients, timings)]

function map_adjoint_methods(f; gradients = nothing)
    map(eachindex(ADJOINT_METHODS)) do i
        gradients !== nothing && ismissing(gradients[i]) && return missing
        alg = ADJOINT_METHODS[i]
        try
            f(alg)
        catch err
            err isa BacksolveFailure || rethrow()
            println(alg, " fails: ", err.reason)
            missing
        end
    end
end

function try_gradient(name, f)
    try
        f()
    catch e
        println(name, " fails: ", first(split(sprint(showerror, e), '\n')))
        missing
    end
end
```

```
try_gradient (generic function with 1 method)
```



```julia
@testset "Report missing Backsolve timings and errors" begin
    failed_gradient = _adjoint_methods.backsol.user
    failed_timing = _adjoint_methods.backsol.adjc
    working = _adjoint_methods.interp.user
    gradients = map_adjoint_methods() do alg
        alg === failed_gradient && throw(BacksolveFailure("gradient test"))
        [1.0]
    end
    timed_failed_gradient = Ref(false)
    timings = map_adjoint_methods(; gradients) do alg
        alg === failed_gradient && (timed_failed_gradient[] = true)
        alg === failed_timing && throw(BacksolveFailure("timing test"))
        1.0
    end
    errors = adjoint_relerrs([1.0], gradients, timings)
    rows = map(alg -> findfirst(method -> method === alg, ADJOINT_METHODS),
        [failed_gradient, failed_timing, working])
    @test !timed_failed_gradient[]
    @test isequal(timings[rows], [missing, missing, 1.0])
    @test isequal(errors[rows], [missing, missing, 0.0])
end
```

```
SciMLSensitivity.BacksolveAdjoint{0, false, Val{:central}, Bool}(false, tru
e, false) fails: gradient test
SciMLSensitivity.BacksolveAdjoint{0, true, Val{:central}, Bool}(false, true
, false) fails: timing test
Test Summary:                               | Pass  Total  Time
Report missing Backsolve timings and errors |    3      3  2.0s
Test.DefaultTestSet("Report missing Backsolve timings and errors", Any[], 3
, false, false, true, 1.798768294691926e9, 1.798768296737441e9, false, "/ho
me/fleet/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl
/SciMLBenchmarks.jl/benchmarks/AutomaticDifferentiation/SimpleODEAD.jmd", R
andom.Xoshiro(0xb0af425bdc86a254, 0xa36662bbc88d16f3, 0xfb9400004b3462d9, 0
xb15d0248a26ba1c2, 0x5e517a8d1f2541b8))
```



```julia
@testset "Backsolve forward endpoints" begin
    rhs(u, p, t) = p[1] .* u
    initial = [2.0]
    params = [0.2]
    function exact_gradient(t0, observations)
        sum(observations) do t
            elapsed = t - t0
            u = only(initial) * exp(only(params) * elapsed)
            (u - 1) * elapsed * u
        end
    end

    for (span, observations, options) in (
            ((0.0, 1.0), [0.0, 0.25, 0.5], (; saveat = [0.0, 0.25, 0.5, 0.9])),
            ((0.0, 1.0), [0.0, 0.25, 0.5], (; saveat = [0.0, 0.25, 0.5, 0.9], save_end = false)),
            ((0.0, 1.0), [0.0, 0.25, 0.5], (; saveat = [0.0, 0.25, 0.5, 0.9], save_end = true)),
            ((0.0, 1 // 3), [0.0, 0.125, 0.25], (;)),
            ((0.0, 1 // 3), [0 // 1, 1 // 8, 1 // 4, 1 // 3], (;)),
            ((1.0, 0.0), [1.0, 0.75, 0.5], (; saveat = [1.0, 0.75, 0.5, 0.1], save_end = false)),
        )
        @testset "tspan=$span, options=$options" begin
            grid = solve(ODEProblem(rhs, initial, span, params), Tsit5();
                abstol = 1e-11, reltol = 1e-11, options...).t
            preserve_grid = times -> begin
                @test times == grid
                times
            end
            for checkpointing in (false, true)
                g = diffeq_sen_l2(rhs, initial, span, params, observations;
                    sensalg = BacksolveAdjoint(; checkpointing),
                    backsolve_checkpoints = preserve_grid, abstol = 1e-11, reltol = 1e-11,
                    options...)
                @test only(g) ≈ exact_gradient(first(span), observations) atol=1e-8
            end
        end
    end

    stop = DiscreteCallback((u, t, integrator) -> t == 0.75, SciMLBase.terminate!;
        save_positions = (false, false))
    options = (; callback = stop, tstops = [0.75], saveat = [0.0, 0.25, 0.5],
        save_end = false, abstol = 1e-11, reltol = 1e-11, sensalg = BacksolveAdjoint())
    # An observation at the unsaved termination time must use the state where the solver stopped.
    observations = [0.0, 0.25, 0.5, 0.75]
    g = diffeq_sen_l2(rhs, initial, (0.0, 1.0), params, observations; options...)
    @test only(g) ≈ exact_gradient(0.0, observations) atol=1e-8
    @test_throws BacksolveFailure diffeq_sen_l2(rhs, initial, (0.0, 1.0), params,
        [observations; 0.9]; options...)
    @test_throws BacksolveFailure diffeq_sen_l2(rhs, initial, (0.0, 1.0), params,
        observations; sensalg = BacksolveAdjoint(), adaptive = false, dt = 0.125, maxiters = 1)
end

@testset "Reject partial reverse solves" begin
    reverse_prob = ODEProblem((u, p, t) -> u, [1.0], (1.0, 0.0))
    @test_throws BacksolveFailure checked_backsolve(
        reverse_prob, Tsit5(); adaptive = false, dt = -0.25, maxiters = 1)
    stop_early = DiscreteCallback((u, t, integrator) -> t == 0.75, SciMLBase.terminate!)
    @test_throws BacksolveFailure checked_backsolve(
        reverse_prob, Tsit5(); adaptive = false, dt = -0.25, callback = stop_early)
    outside_domain = ODEProblem((u, p, t) -> sqrt.(u), [-1.0], (1.0, 0.0))
    @test_throws BacksolveFailure checked_backsolve(outside_domain, Tsit5())
end
```

```
Test Summary:               | Pass  Total   Time
Backsolve forward endpoints |   27     27  17.4s
Test Summary:                 | Pass  Total  Time
Reject partial reverse solves |    3      3  2.1s
Test.DefaultTestSet("Reject partial reverse solves", Any[], 3, false, false
, true, 1.798768314260209e9, 1.798768316352171e9, false, "/home/fleet/.loca
l/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmar
ks.jl/benchmarks/AutomaticDifferentiation/SimpleODEAD.jmd", Random.Xoshiro(
0xb0af425bdc86a254, 0xa36662bbc88d16f3, 0xfb9400004b3462d9, 0xb15d0248a26ba
1c2, 0x5e517a8d1f2541b8))
```



```julia
adjoint_lv = let
    @info "Running the Lotka-Volerra model:"
    lvu0 = [1.0, 1.0];
    lvtspan = (0.0, 10.0);
    lvp = [1.5, 1.0, 3.0];
    lvt = 0:0.5:10
    @time lsol1 = auto_sen_l2(
        lvdf, lvu0, lvtspan, lvp, lvt, (Tsit5()); diffalg = (ForwardDiff.gradient), tols...);
    @time lsol2 = auto_sen_l2(
        lvdf, lvu0, lvtspan, lvp, lvt, (Tsit5()); diffalg = (ReverseDiff.gradient), tols...);
    @time lsol3 = map_adjoint_methods() do alg
        f = SciMLSensitivity.alg_autodiff(alg) ? lvdf : lvdf_with_jacobian
        diffeq_sen_l2(f, lvu0, lvtspan, lvp, lvt, (Tsit5()); sensalg = alg, tols...)
    end
    @time lsol4 = numerical_sen_l2(lvdf, lvu0, lvtspan, lvp, lvt, Tsit5(); tols...);
    @test maximum(abs, lsol1 .- lsol2)/maximum(abs, lsol1) < 0.2
    accurate_adjoint(g) = !ismissing(g) && relerr(lsol1, g) < 0.2
    @test !accurate_adjoint(missing)
    @test all(accurate_adjoint, lsol3)
    @test maximum(abs, lsol1 .- lsol4)/maximum(abs, lsol1) < 0.2
    t1 = @belapsed auto_sen_l2($lvdf, $lvu0, $lvtspan, $lvp, $lvt, $(Tsit5());
        diffalg = $(ForwardDiff.gradient), $tols...);
    t2 = @belapsed auto_sen_l2($lvdf, $lvu0, $lvtspan, $lvp, $lvt, $(Tsit5());
        diffalg = $(ReverseDiff.gradient), $tols...);
    t3 = map_adjoint_methods(; gradients = lsol3) do alg
        f = SciMLSensitivity.alg_autodiff(alg) ? lvdf : lvdf_with_jacobian
        @belapsed diffeq_sen_l2(
            $f, $lvu0, $lvtspan, $lvp, $lvt, $(Tsit5()); sensalg = $alg, $tols...);
    end
    t4 = @belapsed numerical_sen_l2(
        $lvdf, $lvu0, $lvtspan, $lvp, $lvt, $(Tsit5()); $tols...);
    (times = [t1; t2; t3; t4],
        errors = [0.0; relerr(lsol1, lsol2); adjoint_relerrs(lsol1, lsol3, t3); relerr(lsol1, lsol4)])
end
```

```
2.092247 seconds (9.90 M allocations: 502.968 MiB, 2.06% gc time, 99.98% 
compilation time)
  4.279431 seconds (23.13 M allocations: 1.108 GiB, 2.02% gc time, 99.85% c
ompilation time)
 51.782906 seconds (197.52 M allocations: 10.429 GiB, 2.76% gc time, 99.96%
 compilation time)
  0.429647 seconds (2.13 M allocations: 110.558 MiB, 4.72% gc time, 99.79% 
compilation time)
(times = [3.4706e-5, 0.002773383, 0.000164683, 0.000202694, 0.000154172, 0.
000254032, 0.000544744, 0.000392264, 0.000276565, 0.000387275, 0.000233122,
 0.000202224], errors = [0.0, 0.0001361867564566343, 7.825104894891871e-5, 
7.846724290080916e-5, 7.847017720150285e-5, 7.82010206575425e-5, 7.82010151
4833208e-5, 7.820486665579423e-5, 0.00010391621804207256, 0.000103925862078
38939, 0.00010392586216108072, 0.0001570014403840637])
```



```julia
adjoint_bruss = let
    @info "Running the Brusselator model:"
    bt = 0:0.1:10
    tspan = (0.0, 10.0)
    bruss_checkpoints(_) = tspan[1]:0.01:tspan[2]
    n = 5
    bfun, b_u0, b_p, brusselator_jac, brusselator_comp = makebrusselator(n)
    @time bsol1 = auto_sen_l2(
        bfun, b_u0, tspan, b_p, bt, (Rodas5()); diffalg = (ForwardDiff.gradient), tols...);
    @time bsol2 = try_gradient("ReverseDiff",
        () -> auto_sen_l2(bfun, b_u0, tspan, b_p, bt, (Rodas5(autodiff = AutoFiniteDiff()));
            diffalg = (ReverseDiff.gradient), tols...))
    @time bsol3 = map_adjoint_methods() do alg
        @info "Running $alg"
        f = SciMLSensitivity.alg_autodiff(alg) ? bfun :
            ODEFunction{true, SciMLBase.FullSpecialize}(bfun, jac = brusselator_jac)
        solver = Rodas5(autodiff = AutoFiniteDiff())
        diffeq_sen_l2(
            f, b_u0, tspan, b_p, bt, solver, reltol = 1e-7;
            sensalg = alg, backsolve_checkpoints = bruss_checkpoints, tols...)
    end
    @time bsol4 = numerical_sen_l2(bfun, b_u0, tspan, b_p, bt, (Rodas5()); tols...);
    @test all(i->maximum(abs, bsol1 .- bsol3[i]')/maximum(abs, bsol1) < 4e-2,
        eachindex(ADJOINT_METHODS)[1:(2end ÷ 3)])
    @test maximum(abs, bsol1 .- bsol4)/maximum(abs, bsol1) < 2e-2
    t1 = @belapsed auto_sen_l2($bfun, $b_u0, $tspan, $b_p, $bt, $(Rodas5());
        diffalg = $(ForwardDiff.gradient), $tols...);
    t2 = ismissing(bsol2) ? missing :
         @belapsed auto_sen_l2($bfun, $b_u0, $tspan, $b_p, $bt,
        $(Rodas5(autodiff = AutoFiniteDiff())); diffalg = $(ReverseDiff.gradient), $tols...);
    t3 = map_adjoint_methods(; gradients = bsol3) do alg
        @info "Running $alg"
        f = SciMLSensitivity.alg_autodiff(alg) ? bfun :
            ODEFunction{true, SciMLBase.FullSpecialize}(bfun, jac = brusselator_jac)
        solver = Rodas5(autodiff = AutoFiniteDiff())
        @elapsed diffeq_sen_l2(f, b_u0, tspan, b_p, bt, solver;
            sensalg = alg, backsolve_checkpoints = bruss_checkpoints, tols...);
    end
    t4 = @belapsed numerical_sen_l2($bfun, $b_u0, $tspan, $b_p, $bt, $(Rodas5()); $tols...);
    (times = [t1; t2; t3; t4],
        errors = [0.0; ismissing(bsol2) ? missing : relerr(bsol1, bsol2);
                  adjoint_relerrs(bsol1, bsol3, t3); relerr(bsol1, bsol4)])
end
```

```
5.634333 seconds (21.47 M allocations: 1018.118 MiB, 1.52% gc time, 95.84
% compilation time)
ReverseDiff fails: Algorithm Choice not Allowed
 20.213278 seconds (58.31 M allocations: 2.605 GiB, 1.83% gc time, 99.87% c
ompilation time)
 96.847169 seconds (127.84 M allocations: 6.842 GiB, 0.91% gc time, 44.97% 
compilation time: <1% of which was recompilation)
  3.070989 seconds (7.08 M allocations: 392.512 MiB, 2.83% gc time, 82.47% 
compilation time: <1% of which was recompilation)
(times = Union{Missing, Float64}[0.202589394, missing, 1.222312954, 1.11649
5327, 0.21503446, 0.070718358, 0.163050112, 0.077201802, 24.305203942, 19.1
1176869, 4.886227499, 0.474984756], errors = Union{Missing, Float64}[0.0, m
issing, 6.452414656827577e-5, 6.456450182635997e-5, 6.459654417825827e-5, 6
.477872068270398e-5, 6.441080189007214e-5, 6.480872796179541e-5, 6.43481447
594538e-5, 6.436418947228962e-5, 6.436450111166044e-5, 3.8397717615815606e-
5])
```



```julia
adjoint_pollution = let
    @info "Running the Pollution model:"
    pcomp, pu0, pp, pcompu0 = make_pollution();
    ptspan = (0.0, 60.0)
    pts = 0:0.5:60
    pollution_checkpoints(_) = ptspan[1]:0.001:ptspan[2]
    @time psol1 = auto_sen_l2(
        (ODEFunction{true, SciMLBase.FullSpecialize}(pollution.f)), pu0, ptspan, pp,
        pts, (Rodas5(autodiff = AutoFiniteDiff())); diffalg = (ForwardDiff.gradient), tols...);
    @time psol2 = try_gradient("ReverseDiff",
        () -> auto_sen_l2((ODEFunction{true, SciMLBase.FullSpecialize}(pollution.f)), pu0,
            ptspan, pp, pts, (Rodas5(autodiff = AutoFiniteDiff()));
            diffalg = (ReverseDiff.gradient), tols...))
    @time psol3 = map_adjoint_methods() do alg
        @info "Running $alg"
        f = SciMLSensitivity.alg_autodiff(alg) ? pollution.f :
            ODEFunction{true, SciMLBase.FullSpecialize}(pollution.f, jac = pollution.jac)
        solver = Rodas5(autodiff = AutoFiniteDiff())
        diffeq_sen_l2(f, pu0, ptspan, pp, pts, solver;
            sensalg = alg, backsolve_checkpoints = pollution_checkpoints, tols...);
    end
    @time psol4 = numerical_sen_l2(
        (ODEFunction{true, SciMLBase.FullSpecialize}(pollution.f)),
        pu0, ptspan, pp, pts, (Rodas5(autodiff = AutoFiniteDiff())); tols...);
    @test all(i->maximum(abs, psol1 .- psol3[i]')/maximum(abs, psol1) < 1e-2,
        eachindex(ADJOINT_METHODS)[1:(2end ÷ 3)])
    @test maximum(abs, psol1 .- psol4)/maximum(abs, psol1) < 1e-2
    t1 = @belapsed auto_sen_l2(
        $(ODEFunction{true, SciMLBase.FullSpecialize}(pollution.f)), $pu0, $ptspan, $pp,
        $pts, $(Rodas5(autodiff = AutoFiniteDiff())); diffalg = $(ForwardDiff.gradient), $tols...);
    t2 = ismissing(psol2) ? missing :
         @belapsed auto_sen_l2($(ODEFunction{true, SciMLBase.FullSpecialize}(pollution.f)),
        $pu0, $ptspan, $pp, $pts, $(Rodas5(autodiff = AutoFiniteDiff()));
        diffalg = $(ReverseDiff.gradient), $tols...);
    t3 = map_adjoint_methods(; gradients = psol3) do alg
        @info "Running $alg"
        f = SciMLSensitivity.alg_autodiff(alg) ? pollution.f :
            ODEFunction{true, SciMLBase.FullSpecialize}(pollution.f, jac = pollution.jac)
        solver = Rodas5(autodiff = AutoFiniteDiff())
        @elapsed diffeq_sen_l2(f, pu0, ptspan, pp, pts, solver;
            sensalg = alg, backsolve_checkpoints = pollution_checkpoints, tols...);
    end
    t4 = @belapsed numerical_sen_l2(
        $(ODEFunction{true, SciMLBase.FullSpecialize}(pollution.f)),
        $pu0, $ptspan, $pp, $pts, $(Rodas5(autodiff = AutoFiniteDiff())); $tols...);
    (times = [t1; t2; t3; t4],
        errors = [0.0; ismissing(psol2) ? missing : relerr(psol1, psol2);
                  adjoint_relerrs(psol1, psol3, t3); relerr(psol1, psol4)])
end
```

```
5.173741 seconds (18.58 M allocations: 862.592 MiB, 1.62% gc time, 99.92%
 compilation time)
ReverseDiff fails: Algorithm Choice not Allowed
 14.560753 seconds (60.27 M allocations: 2.805 GiB, 2.85% gc time, 99.96% c
ompilation time)
 59.457108 seconds (99.58 M allocations: 5.068 GiB, 1.19% gc time, 63.45% c
ompilation time)
  4.017419 seconds (31.78 M allocations: 1.498 GiB, 7.94% gc time, 99.83% c
ompilation time)
(times = Union{Missing, Float64}[0.003829668, missing, 0.266378654, 0.70326
4634, 0.118397003, 0.074925975, 0.285377695, 0.08446691, 4.877574988, 11.10
7560914, 2.291499235, 0.006199586], errors = Union{Missing, Float64}[0.0, m
issing, 2.7139437907163305e-7, 2.7020629282956885e-7, 2.7152282006605374e-7
, 2.7268075162772045e-7, 2.7255012346744245e-7, 2.726260068528149e-7, 2.682
162590450647e-7, 2.680583712804545e-7, 2.6809182476168576e-7, 5.76041820057
5559e-6])
```



```julia
adjoint_pkpd = let
    @info "Running the PKPD model:"
    pts = 0:0.5:50
    early_checkpoints = 10.0 .^ range(-16, -1; length = 61)
    pkpd_checkpoints(saved_times) = sort!(union(saved_times, early_checkpoints))
    @testset "PKPD checkpoints preserve the saved times" begin
        saved_times = [0.0, 0.5, 1.0]
        checkpoints = pkpd_checkpoints(saved_times)
        @test checkpoints == [0.0; early_checkpoints; 0.5; 1.0]
        checkpoints[end] = 2.0
        @test saved_times == [0.0, 0.5, 1.0]
        saved_times[end] = 1.5
        @test pkpd_checkpoints(saved_times) == [0.0; early_checkpoints; 0.5; 1.5]
    end
    # need to use lower tolerances to avoid running into the complex domain because of exponentiation
    pkpdsol1 = @time auto_sen_l2((pkpdf.f), pkpdu0, pkpdtspan, pkpdp, pts,
        (Tsit5()); callback = pkpdcb, tstops = 0:24:240,
        diffalg = (ForwardDiff.gradient), tols...);
    pkpdsol2 = @time auto_sen_l2((pkpdf.f), pkpdu0, pkpdtspan, pkpdp, pts,
        (Tsit5()); callback = pkpdcb, tstops = 0:24:240,
        diffalg = (ReverseDiff.gradient), tols...);
    pkpdsol3 = @time map_adjoint_methods() do alg
        f = SciMLSensitivity.alg_autodiff(alg) ? pkpdf.f :
            ODEFunction{true, SciMLBase.FullSpecialize}(pkpdf.f, jac = pkpdf.jac)
        diffeq_sen_l2(f, pkpdu0, pkpdtspan, pkpdp, pts, (Tsit5()); sensalg = alg,
            callback = pkpdcb, tstops = 0:24:240, backsolve_checkpoints = pkpd_checkpoints, tols...);
    end
    pkpdsol4 = @time numerical_sen_l2(
        (ODEFunction{true, SciMLBase.FullSpecialize}(pkpdf.f)),
        pkpdu0, pkpdtspan, pkpdp, pts, (Tsit5());
        callback = pkpdcb, tstops = 0:24:240, tols...);
    @test maximum(abs, pkpdsol1 .- pkpdsol2)/maximum(abs, pkpdsol1) < 0.2
    @test all(i->maximum(abs, pkpdsol1 .- pkpdsol3[i]')/maximum(abs, pkpdsol1) < 0.2,
        eachindex(ADJOINT_METHODS)[1:(2end ÷ 3)])
    @test maximum(abs, pkpdsol1 .- pkpdsol4)/maximum(abs, pkpdsol1) < 0.2
    t1 = @belapsed auto_sen_l2($(pkpdf.f), $pkpdu0, $pkpdtspan, $pkpdp, $pts,
        $(Tsit5()); callback = pkpdcb, tstops = 0:24:240,
        diffalg = $(ForwardDiff.gradient), $tols...);
    t2 = @belapsed auto_sen_l2($(pkpdf.f), $pkpdu0, $pkpdtspan, $pkpdp, $pts,
        $(Tsit5()); callback = pkpdcb, tstops = 0:24:240,
        diffalg = $(ReverseDiff.gradient), $tols...);
    t3 = map_adjoint_methods(; gradients = pkpdsol3) do alg
        f = SciMLSensitivity.alg_autodiff(alg) ? pkpdf.f :
            ODEFunction{true, SciMLBase.FullSpecialize}(pkpdf.f, jac = pkpdf.jac)
        @belapsed diffeq_sen_l2(
            $f, $pkpdu0, $pkpdtspan, $pkpdp, $pts, $(Tsit5()); tstops = 0:24:240,
            callback = pkpdcb, sensalg = $alg, backsolve_checkpoints = $pkpd_checkpoints, tols...);
    end
    t4 = @belapsed numerical_sen_l2(
        $(ODEFunction{true, SciMLBase.FullSpecialize}(pkpdf.f)), $pkpdu0,
        $pkpdtspan, $pkpdp, $pts, $(Tsit5()); tstops = 0:24:240,
        callback = $pkpdcb, $tols...);
    (times = [t1; t2; t3; t4],
        errors = [0.0; relerr(pkpdsol1, pkpdsol2); adjoint_relerrs(pkpdsol1, pkpdsol3, t3);
                  relerr(pkpdsol1, pkpdsol4)])
end
```

```
Test Summary:                             | Pass  Total  Time
PKPD checkpoints preserve the saved times |    3      3  0.1s
  1.915490 seconds (9.37 M allocations: 473.800 MiB, 0.87% gc time, 99.93% 
compilation time)
  2.453244 seconds (13.45 M allocations: 644.157 MiB, 2.10% gc time, 96.17%
 compilation time)
 21.986437 seconds (71.81 M allocations: 3.693 GiB, 1.26% gc time, 99.78% c
ompilation time)
  0.472323 seconds (5.83 M allocations: 300.997 MiB, 5.01% gc time, 97.34% 
compilation time)
(times = [0.000742599, 0.077780958, 0.002188693, 0.001722469, 0.000838461, 
0.001551996, 0.002321175, 0.001598403, 0.00597042, 0.005793736, 0.002138348
, 0.005161084], errors = [0.0, 2.4048016549991466e-9, 1.903648672693317e-6,
 1.993458446464645e-6, 1.9029716123873985e-6, 4.505023818307959e-9, 4.50613
5936625484e-9, 4.6040476355632644e-9, 8.965071540012424e-9, 8.9887863409206
18e-9, 8.988786948120559e-9, 9.799362441685318e-5])
```





Timings (seconds):

```julia
adjoint_methods = ["ForwardDiff", "ReverseDiff",
    "InterpolatingAdjoint User Jac", "InterpolatingAdjoint AD Jac", "InterpolatingAdjoint v'J",
    "QuadratureAdjoint User Jac", "QuadratureAdjoint AD Jac", "QuadratureAdjoint v'J",
    "BacksolveAdjoint User Jac", "BacksolveAdjoint AD Jac", "BacksolveAdjoint v'J",
    "Numerical Differentiation"]
adjoint_timings = DataFrame(
    methods = adjoint_methods, LV = adjoint_lv.times, Bruss = adjoint_bruss.times,
    Pollution = adjoint_pollution.times, PKPD = adjoint_pkpd.times)
Markdown.parse(PrettyTables.pretty_table(
    String, adjoint_timings; backend = :markdown, column_labels = names(adjoint_timings)))
```


|                   **methods** |      **LV** | **Bruss** | **Pollution** |    **PKPD** |
| -----------------------------:| -----------:| ---------:| -------------:| -----------:|
|                   ForwardDiff |   3.4706e-5 |  0.202589 |    0.00382967 | 0.000742599 |
|                   ReverseDiff |  0.00277338 |   missing |       missing |    0.077781 |
| InterpolatingAdjoint User Jac | 0.000164683 |   1.22231 |      0.266379 |  0.00218869 |
|   InterpolatingAdjoint AD Jac | 0.000202694 |    1.1165 |      0.703265 |  0.00172247 |
|      InterpolatingAdjoint v'J | 0.000154172 |  0.215034 |      0.118397 | 0.000838461 |
|    QuadratureAdjoint User Jac | 0.000254032 | 0.0707184 |      0.074926 |    0.001552 |
|      QuadratureAdjoint AD Jac | 0.000544744 |   0.16305 |      0.285378 |  0.00232117 |
|         QuadratureAdjoint v'J | 0.000392264 | 0.0772018 |     0.0844669 |   0.0015984 |
|     BacksolveAdjoint User Jac | 0.000276565 |   24.3052 |       4.87757 |  0.00597042 |
|       BacksolveAdjoint AD Jac | 0.000387275 |   19.1118 |       11.1076 |  0.00579374 |
|          BacksolveAdjoint v'J | 0.000233122 |   4.88623 |        2.2915 |  0.00213835 |
|     Numerical Differentiation | 0.000202224 |  0.474985 |    0.00619959 |  0.00516108 |




Relative error of each gradient against the ForwardDiff gradient:

```julia
adjoint_errors = DataFrame(
    methods = adjoint_methods, LV = adjoint_lv.errors, Bruss = adjoint_bruss.errors,
    Pollution = adjoint_pollution.errors, PKPD = adjoint_pkpd.errors)
Markdown.parse(PrettyTables.pretty_table(
    String, adjoint_errors; backend = :markdown, column_labels = names(adjoint_errors)))
```


|                   **methods** |      **LV** |  **Bruss** | **Pollution** |   **PKPD** |
| -----------------------------:| -----------:| ----------:| -------------:| ----------:|
|                   ForwardDiff |         0.0 |        0.0 |           0.0 |        0.0 |
|                   ReverseDiff | 0.000136187 |    missing |       missing |  2.4048e-9 |
| InterpolatingAdjoint User Jac |   7.8251e-5 | 6.45241e-5 |    2.71394e-7 | 1.90365e-6 |
|   InterpolatingAdjoint AD Jac |  7.84672e-5 | 6.45645e-5 |    2.70206e-7 | 1.99346e-6 |
|      InterpolatingAdjoint v'J |  7.84702e-5 | 6.45965e-5 |    2.71523e-7 | 1.90297e-6 |
|    QuadratureAdjoint User Jac |   7.8201e-5 | 6.47787e-5 |    2.72681e-7 | 4.50502e-9 |
|      QuadratureAdjoint AD Jac |   7.8201e-5 | 6.44108e-5 |     2.7255e-7 | 4.50614e-9 |
|         QuadratureAdjoint v'J |  7.82049e-5 | 6.48087e-5 |    2.72626e-7 | 4.60405e-9 |
|     BacksolveAdjoint User Jac | 0.000103916 | 6.43481e-5 |    2.68216e-7 | 8.96507e-9 |
|       BacksolveAdjoint AD Jac | 0.000103926 | 6.43642e-5 |    2.68058e-7 | 8.98879e-9 |
|          BacksolveAdjoint v'J | 0.000103926 | 6.43645e-5 |    2.68092e-7 | 8.98879e-9 |
|     Numerical Differentiation | 0.000157001 | 3.83977e-5 |    5.76042e-6 | 9.79936e-5 |




## Appendix


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/AutomaticDifferentiation","SimpleODEAD.jmd")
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

