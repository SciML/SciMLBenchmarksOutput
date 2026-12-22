using OrdinaryDiffEq, Plots, DiffEqCallbacks, LinearAlgebra
using OrdinaryDiffEqRKN, OrdinaryDiffEqSymplecticRK
using OrdinaryDiffEqTaylorSeries
using TaylorIntegration
using ParameterizedFunctions
using StaticArrays
gr()
default(fmt = :png)

T(p) = A / 2 * norm(p)^2
function V(q)
    return A / 2 * (q[1]^2 + q[2]^2) + B / sqrt(2) * q[1] * (3 * q[2]^2 - q[1]^2) +
        D / 4 * (q[1]^2 + q[2]^2)^2
end
H(p, q, params) = T(p) + V(q)

const A, B, D = 1.0, 0.55, 0.4

function iip_dq(dq, p, q, params, t)
    dq[1] = A * p[1]
    return dq[2] = A * p[2]
end

function iip_dp(dp, p, q, params, t)
    dp[1] = -A * q[1] - 3 * B / sqrt(2) * (q[2]^2 - q[1]^2) - D * q[1] * (q[1]^2 + q[2]^2)
    return dp[2] = -q[2] * (A + 3 * sqrt(2) * B * q[1] + D * (q[1]^2 + q[2]^2))
end

const iip_q0 = [4.919080920016389, 2.836942666663649]
const iip_p0 = [0.0, 0.0]
const iip_u0 = vcat(iip_p0, iip_q0)

function oop_dq(p, q, params, t)
    return p
end

function oop_dp(p, q, params, t)
    dp1 = -A * q[1] - 3 * B / sqrt(2) * (q[2]^2 - q[1]^2) - D * q[1] * (q[1]^2 + q[2]^2)
    dp2 = -q[2] * (A + 3 * sqrt(2) * B * q[1] + D * (q[1]^2 + q[2]^2))
    return @SVector [dp1, dp2]
end

const oop_q0 = @SVector [4.919080920016389, 2.836942666663649]
const oop_p0 = @SVector [0.0, 0.0]
const oop_u0 = vcat(oop_p0, oop_q0)

function hamilton(z, params, t)
    return SVector(
        -A * z[3] - 3 * B / sqrt(2) * (z[4]^2 - z[3]^2) - D * z[3] * (z[3]^2 + z[4]^2),
        -z[4] * (A + 3 * sqrt(2) * B * z[3] + D * (z[3]^2 + z[4]^2)),
        z[1],
        z[2]
    )
end

function hamilton_iip!(dz, z, params, t)
    dz[1] = -A * z[3] - 3 * B / sqrt(2) * (z[4]^2 - z[3]^2) - D * z[3] * (z[3]^2 + z[4]^2)
    dz[2] = -z[4] * (A + 3 * sqrt(2) * B * z[3] + D * (z[3]^2 + z[4]^2))
    dz[3] = z[1]
    dz[4] = z[2]
    return nothing
end

function g(resid, u, p)
    resid[1] = H([u[1], u[2]], [u[3], u[4]], nothing) - E
    return resid[2:4] .= 0
end

function g_jacobian(J, u, p)
    J[1, 1] = A * u[1]
    J[1, 2] = A * u[2]
    J[1, 3] = A * u[3] + 3 * B / sqrt(2) * (u[4]^2 - u[3]^2) +
        D * u[3] * (u[3]^2 + u[4]^2)
    J[1, 4] = u[4] * (A + 3 * sqrt(2) * B * u[3] + D * (u[3]^2 + u[4]^2))
    return J[2:4, :] .= 0
end

const E = H(iip_p0, iip_q0, nothing)
const resid_prototype = zeros(4)
const cb = ManifoldProjection(
    g, manifold_jacobian = g_jacobian,
    resid_prototype = resid_prototype, nlopts = Dict(:ftol => 1.0e-13)
)


function energy_err(sol)
    return map(i -> H([sol[1, i], sol[2, i]], [sol[3, i], sol[4, i]], nothing) - E, 1:length(sol.u))
end
function abs_energy_err(sol)
    return [
        abs.(H([sol[1, j], sol[2, j]], [sol[3, j], sol[4, j]], nothing) - E)
            for j in 1:length(sol.u)
    ]
end

function compare(mode = :inplace, all = true, plt = nothing; tmax = 1.0e2)
    if mode == :inplace
        prob = DynamicalODEProblem(iip_dp, iip_dq, iip_p0, iip_q0, (0.0, tmax))
    else
        prob = DynamicalODEProblem(oop_dp, oop_dq, oop_p0, oop_q0, (0.0, tmax))
    end
    prob_linear = ODEProblem(hamilton, vcat(iip_p0, iip_q0), (0.0, tmax))
    prob_taylor = ODEProblem{true, SciMLBase.FullSpecialize}(
        hamilton_iip!, vcat(iip_p0, iip_q0), (0.0, tmax)
    )

    # Cap saved points so energy-error plots stay CI-friendly. Default
    # save_everystep+dense at long tmax stores millions of states per
    # symplectic solve; TaylorMethod(50) alone allocated ~32 GiB at tmax=2e4
    # in the previous published run. See CI run 30654781033.
    nsave = clamp(Int(round(tmax)) + 1, 101, 1001)
    saveat = range(0.0, tmax; length = nsave)
    common = (; dense = false, saveat)

    # Energy is read from an untimed rerun whose saved points are accepted steps.
    function timed_solve(p, alg; kw...)
        GC.gc()
        @time sol = solve(p, alg; common..., kw...)
        @assert SciMLBase.successful_retcode(sol) && sol.t[end] == tmax
        sol = solve(p, alg; common..., tstops = saveat, kw...)
        @assert SciMLBase.successful_retcode(sol) && sol.t[end] == tmax
        return sol
    end

    (mode == :inplace && all) &&
        (sol1 = timed_solve(prob, Vern9(), callback = cb, abstol = 1.0e-14, reltol = 1.0e-14))
    sol2 = timed_solve(prob, KahanLi8(), dt = 1.0e-2, maxiters = 1.0e7)
    sol3 = timed_solve(prob, SofSpa10(), dt = 1.0e-2, maxiters = 1.0e7)
    sol4 = timed_solve(prob, Vern9(), abstol = 1.0e-14, reltol = 1.0e-14)
    sol5 = timed_solve(prob, DPRKN12(), abstol = 1.0e-14, reltol = 1.0e-14)
    (mode == :inplace && all) &&
        (sol6 = timed_solve(prob_linear, TaylorMethod(50), abstol = 1.0e-20))
    (mode == :inplace && all) &&
        (
        sol7 = timed_solve(
            prob_taylor, ExplicitTaylor(order = Val(8)),
            abstol = 1.0e-14, reltol = 1.0e-14
        )
    )

    (mode == :inplace && all) && println(
        "Vern9 + ManifoldProjection max energy error:\t" *
            "$(maximum(abs_energy_err(sol1)))\tin\t$(length(sol1.u))\tsteps."
    )
    println("KahanLi8 max energy error:\t\t\t$(maximum(abs_energy_err(sol2)))\tin\t$(length(sol2.u))\tsteps.")
    println("SofSpa10 max energy error:\t\t\t$(maximum(abs_energy_err(sol3)))\tin\t$(length(sol3.u))\tsteps.")
    println("Vern9 max energy error:\t\t\t\t$(maximum(abs_energy_err(sol4)))\tin\t$(length(sol4.u))\tsteps.")
    println("DPRKN12 max energy error:\t\t\t$(maximum(abs_energy_err(sol5)))\tin\t$(length(sol5.u))\tsteps.")
    (mode == :inplace && all) &&
        println(
        "TaylorMethod max energy error:\t\t\t$(maximum(abs_energy_err(sol6)))" *
            "\tin\t$(length(sol6.u))\tsteps."
    )
    (mode == :inplace && all) &&
        println(
        "ExplicitTaylor max energy error:\t\t\t$(maximum(abs_energy_err(sol7)))" *
            "\tin\t$(length(sol7.u))\tsteps."
    )

    if plt == nothing
        plt = plot(xlabel = "t", ylabel = "Energy error")
    end

    (mode == :inplace && all) &&
        plot!(sol1.t, energy_err(sol1), label = "Vern9 + ManifoldProjection")
    plot!(
        sol2.t, energy_err(sol2), label = "KahanLi8", ls = mode == :inplace ? :solid :
            :dash
    )
    plot!(
        sol3.t, energy_err(sol3), label = "SofSpa10", ls = mode == :inplace ? :solid :
            :dash
    )
    plot!(sol4.t, energy_err(sol4), label = "Vern9", ls = mode == :inplace ? :solid : :dash)
    plot!(sol5.t, energy_err(sol5), label = "DPRKN12", ls = mode == :inplace ? :solid : :dash)
    (mode == :inplace && all) && plot!(sol6.t, energy_err(sol6), label = "TaylorMethod")
    (mode == :inplace && all) && plot!(sol7.t, energy_err(sol7), label = "ExplicitTaylor")

    return plt
end


compare(tmax = 1.0e2)


compare(tmax = 1.0e3)


# Long-horizon comparison without Taylor / ExplicitTaylor / ManifoldProjection.
# TaylorMethod(50) alone allocated ~32 GiB at tmax=2e4 in the previous publish.
compare(:inplace, false; tmax = 1.0e4)


function in_vs_out(; all = false, tmax = 1.0e2)
    println("In place versions:")
    plt = compare(:inplace, all, tmax = tmax)
    println("\nOut of place versions:")
    return plt = compare(:oop, false, plt; tmax = tmax)
end


in_vs_out(all = true, tmax = 1.0e2)


in_vs_out(tmax = 1.0e2)


in_vs_out(tmax = 1.0e3)


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])
