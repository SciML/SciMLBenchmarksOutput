using OrdinaryDiffEq, DiffEqDevTools, Sundials, RecursiveArrayTools,
    Plots, DASSL, DASKR
using ModelingToolkit
using ModelingToolkit: t_nounits as t, D_nounits as D
using LinearAlgebra
import ModelingToolkit: Symbolics, ForwardDiff


const VT0 = 0.2
const GAMMA_MOS = 0.035
const PHI = 1.01
const COX = 4.0e-12
const CAPD = 0.4e-12
const CAPS = 1.6e-12
const VHIGH = 20.0
const DELTAT_PULSE = 120.0e-9
const T1_PULSE = 50.0e-9
const T2_PULSE = 60.0e-9
const T3_PULSE = 110.0e-9

function qgate(vgb::T, vgs::T, vgd::T) where {T <: Real}
    if (vgs - vgd) <= 0
        ugs = vgd; ugd = vgs
    else
        ugs = vgs; ugd = vgd
    end
    ugb = vgb
    ubs = ugs - ugb
    vfb = VT0 - GAMMA_MOS * sqrt(PHI) - PHI
    phi_ubs = max(PHI - ubs, zero(T))
    vte = VT0 + GAMMA_MOS * (sqrt(phi_ubs) - sqrt(PHI))

    if ugb <= vfb
        # Accumulation region
        return COX * (ugb - vfb)
    elseif ugb > vfb && ugs <= vte
        # Depletion region
        return COX * GAMMA_MOS * (sqrt(max((GAMMA_MOS / 2)^2 + ugb - vfb, zero(T))) - GAMMA_MOS / 2)
    else
        # Inversion region
        ugst = ugs - vte
        ugdt = ugd > vte ? ugd - vte : zero(T)
        denom = ugdt + ugst
        denom = abs(denom) < 1.0e-30 ? T(1.0e-30) : denom
        return COX * (
            (2 / 3) * (ugdt + ugst - (ugdt * ugst) / denom) +
                GAMMA_MOS * sqrt(phi_ubs)
        )
    end
end
qgate(a, b, c) = qgate(promote(float(a), float(b), float(c))...)

function qsrc(vgb::T, vgs::T, vgd::T) where {T <: Real}
    if (vgs - vgd) <= 0
        ugs = vgd; ugd = vgs
    else
        ugs = vgs; ugd = vgd
    end
    ugb = vgb
    ubs = ugs - ugb
    vfb = VT0 - GAMMA_MOS * sqrt(PHI) - PHI
    phi_ubs = max(PHI - ubs, zero(T))
    vte = VT0 + GAMMA_MOS * (sqrt(phi_ubs) - sqrt(PHI))

    if ugb <= vfb || (ugb > vfb && ugs <= vte)
        return zero(T)
    else
        ugst = ugs - vte
        ugdt = ugd >= vte ? ugd - vte : zero(T)
        denom = ugdt + ugst
        denom = abs(denom) < 1.0e-30 ? T(1.0e-30) : denom
        return -COX * (1 / 3) * (ugdt + ugst - (ugdt * ugst) / denom)
    end
end
qsrc(a, b, c) = qsrc(promote(float(a), float(b), float(c))...)

function qdrain(vgb::T, vgs::T, vgd::T) where {T <: Real}
    if (vgs - vgd) <= 0
        ugs = vgd; ugd = vgs
    else
        ugs = vgs; ugd = vgd
    end
    ugb = vgb
    ubs = ugs - ugb
    vfb = VT0 - GAMMA_MOS * sqrt(PHI) - PHI
    phi_ubs = max(PHI - ubs, zero(T))
    vte = VT0 + GAMMA_MOS * (sqrt(phi_ubs) - sqrt(PHI))

    if ugb <= vfb || (ugb > vfb && ugs <= vte)
        return zero(T)
    else
        ugst = ugs - vte
        ugdt = ugd >= vte ? ugd - vte : zero(T)
        denom = ugdt + ugst
        denom = abs(denom) < 1.0e-30 ? T(1.0e-30) : denom
        return -COX * (1 / 3) * (ugdt + ugst - (ugdt * ugst) / denom)
    end
end
qdrain(a, b, c) = qdrain(promote(float(a), float(b), float(c))...)


function vin(t)
    dummy = mod(t, DELTAT_PULSE)
    if dummy < T1_PULSE
        return 0.0
    elseif dummy < T2_PULSE
        return (dummy - T1_PULSE) * 0.1e9 * VHIGH
    elseif dummy < T3_PULSE
        return VHIGH
    else
        return (DELTAT_PULSE - dummy) * 0.1e9 * VHIGH
    end
end


tspan = (0.0, 1200.0e-9)

disc_times = Float64[]
base_disc = [50.0e-9, 60.0e-9, 110.0e-9, 120.0e-9]
for k in 0:9
    for td in base_disc
        push!(disc_times, td + k * 120.0e-9)
    end
end
disc_times = sort(unique(filter(t -> 0.0 < t < tspan[2], disc_times)))


function dvin(t_val)
    dummy = mod(t_val, DELTAT_PULSE)
    return dummy < T1_PULSE ? 0.0 : dummy < T2_PULSE ? 0.1e9 * VHIGH :
        dummy < T3_PULSE ? 0.0 : -0.1e9 * VHIGH
end

@register_symbolic qgate(vgb, vgs, vgd)
@register_symbolic qsrc(vgb, vgs, vgd)
@register_symbolic qdrain(vgb, vgs, vgd)
@register_symbolic vin(t_val)
@register_symbolic dvin(t_val)

# ForwardDiff-based partial derivatives for Pantelides index reduction
for (fn, dfn_prefix) in [(qgate, :dqgate), (qsrc, :dqsrc), (qdrain, :dqdrain)]
    for i in 1:3
        dfn_name = Symbol(dfn_prefix, "_", i)
        @eval begin
            $dfn_name(vgb, vgs, vgd) = ForwardDiff.derivative(
                x -> $fn(ntuple(j -> j == $i ? x : [vgb, vgs, vgd][j], 3)...),
                Float64([vgb, vgs, vgd][$i])
            )
            @register_symbolic $dfn_name(vgb, vgs, vgd)
            @register_derivative $fn(vgb, vgs, vgd) $i $(Expr(:call, dfn_name, :vgb, :vgs, :vgd))
        end
    end
end
@register_derivative vin(t_val) 1 dvin(t_val)


@variables begin
    YT1(t) = qgate(0.0, 0.0, 0.0)
    YS(t) = 0.0
    YT2(t) = qsrc(0.0, 0.0, 0.0)
    YD(t) = 0.0
    YT3(t) = qdrain(0.0, 0.0, 0.0)
    U1(t) = 0.0
    U2(t) = 0.0
    U3(t) = 0.0
    II(t) = 0.0
end

eqs = [
    D(YT1) ~ -II,                                              # row 1 (differential)
    D(YS) + D(YT2) ~ 0,                                       # row 2 (differential)
    D(YD) + D(YT3) ~ 0,                                       # row 3 (differential)
    0 ~ -U1 + vin(t),                                          # row 4 (algebraic)
    0 ~ YT1 - qgate(U1, U1 - U2, U1 - U3),                   # row 5 (algebraic)
    0 ~ YS - CAPS * U2,                                       # row 6 (algebraic)
    0 ~ YT2 - qsrc(U1, U1 - U2, U1 - U3),                    # row 7 (algebraic)
    0 ~ YD - CAPD * U3,                                       # row 8 (algebraic)
    0 ~ YT3 - qdrain(U1, U1 - U2, U1 - U3),                  # row 9 (algebraic)
]

@mtkbuild sys = ODESystem(eqs, t)


println("MTK index reduction: $(9) original → $(length(unknowns(sys))) unknowns")
println("States: ", unknowns(sys))


mtkprob = ODEProblem(sys, [], tspan)
mtk_test = solve(
    mtkprob, Rodas5P(autodiff = AutoFiniteDiff()), abstol = 1.0e-4, reltol = 1.0e-4,
    tstops = disc_times, maxiters = Int(1.0e6), dt = 1.0e-15
)
println(
    "Rodas5P on MTK-reduced system: retcode = $(mtk_test.retcode), ",
    "steps = $(length(mtk_test.t)), final t = $(mtk_test.t[end])"
)


function charge_pump_rhs!(du, u, p, t)
    y1, y2, y3, y4, y5, y6, y7, y8, y9 = u
    v = vin(t)

    du[1] = -y9
    du[2] = 0.0
    du[3] = 0.0
    du[4] = -y6 + v
    du[5] = y1 - qgate(y6, y6 - y7, y6 - y8)
    du[6] = y2 - CAPS * y7
    du[7] = y3 - qsrc(y6, y6 - y7, y6 - y8)
    du[8] = y4 - CAPD * y8
    du[9] = y5 - qdrain(y6, y6 - y7, y6 - y8)
    return nothing
end

M = zeros(9, 9)
M[1, 1] = 1.0
M[2, 2] = 1.0
M[2, 3] = 1.0
M[3, 4] = 1.0
M[3, 5] = 1.0

# Consistent initial conditions from Fortran init subroutine
y0 = zeros(9)
y0[1] = qgate(0.0, 0.0, 0.0)
y0[3] = qsrc(0.0, 0.0, 0.0)
y0[5] = qdrain(0.0, 0.0, 0.0)

mmf = ODEFunction(charge_pump_rhs!, mass_matrix = M)
mmprob = ODEProblem(mmf, y0, tspan)


function charge_pump_dae!(out, du, u, p, t)
    y1, y2, y3, y4, y5, y6, y7, y8, y9 = u
    dy1, dy2, dy3, dy4, dy5, dy6, dy7, dy8, dy9 = du
    v = vin(t)

    # Differential equations (rows 1–3)
    out[1] = dy1 + y9                                          # Y'_T1 = -I
    out[2] = dy2 + dy3                                         # Y'_S + Y'_T2 = 0
    out[3] = dy4 + dy5                                         # Y'_D + Y'_T3 = 0

    # Algebraic constraints (rows 4–9)
    out[4] = y6 - v                                            # U_1 = V_in(t)
    out[5] = -(y1 - qgate(y6, y6 - y7, y6 - y8))             # Y_T1 = Q_G(U_1, U_1-U_2, U_1-U_3)
    out[6] = -(y2 - CAPS * y7)                                 # Y_S = C_S · U_2
    out[7] = -(y3 - qsrc(y6, y6 - y7, y6 - y8))              # Y_T2 = Q_S(U_1, U_1-U_2, U_1-U_3)
    out[8] = -(y4 - CAPD * y8)                                 # Y_D = C_D · U_3
    out[9] = -(y5 - qdrain(y6, y6 - y7, y6 - y8))            # Y_T3 = Q_D(U_1, U_1-U_2, U_1-U_3)
    return nothing
end

du0 = zeros(9)
differential_vars = [true, true, true, true, true, false, false, false, false]
daeprob = DAEProblem(
    charge_pump_dae!, du0, y0, tspan,
    differential_vars = differential_vars
)


dvin_left(t) = t <= 0 ? 0.0 : dvin(prevfloat(t, 4096))
g_src(U2, v) = CAPS * U2 + qsrc(v, v - U2, v - 4U2)

function solve_U2(v)
    v <= 0 && return 0.0
    lo, hi = 0.0, v
    while true
        mid = (lo + hi) / 2
        (mid == lo || mid == hi) && return mid
        g_src(mid, v) > 0 ? (hi = mid) : (lo = mid)
    end
    return
end

function exact_u(t)
    v = vin(t)
    vd = dvin_left(t)
    U2 = solve_U2(v)
    U3 = 4U2
    gU, gv = ForwardDiff.gradient(x -> g_src(x[1], x[2]), [U2, v])
    U2d = gU == 0 ? 0.0 : -gv * vd / gU
    U3d = 4U2d
    dq = ForwardDiff.gradient(x -> qgate(x...), [v, v - U2, v - U3])
    I = -(dq[1] * vd + dq[2] * (vd - U2d) + dq[3] * (vd - U3d))
    return [
        qgate(v, v - U2, v - U3), CAPS * U2, qsrc(v, v - U2, v - U3),
        CAPD * U3, qdrain(v, v - U2, v - U3), v, U2, U3, I,
    ]
end

exact_interp(ts::AbstractVector) = DiffEqArray([exact_u(ti) for ti in ts], ts)
exact_interp(ti::Number) = exact_u(ti)

t_grid = sort(unique([collect(range(tspan..., length = 24001)); disc_times]))
exact_ref = TestSolution(t_grid, [exact_u(ti) for ti in t_grid], exact_interp)

probs = [daeprob]
refs = [exact_ref]
println("Exact reference sampled at $(length(t_grid)) points on [0, $(tspan[2])]")


y_ref = zeros(9)
y_ref[1] = 0.126280042987675933170893e-12
y_ref[9] = 0.152255686815577679043511e-3

u_end = exact_u(tspan[2])
println("=== Exact solution vs IVP Test Set (GAMD) at t = 1.2e-6 ===")
for i in 1:9
    rel_err = abs(y_ref[i]) > 0 ? abs(u_end[i] - y_ref[i]) / abs(y_ref[i]) : abs(u_end[i])
    println(
        "  y[$i]: exact = $(u_end[i]),  GAMD = $(y_ref[i]),  ",
        abs(y_ref[i]) > 0 ? "rel_error" : "abs_error", " = $rel_err"
    )
end

println("=== Current vs finite difference of -Y_T1 (h = 1e-15) ===")
for ti in [55.0e-9, 115.0e-9, 1.2e-6]
    fd = -(exact_u(ti)[1] - exact_u(ti - 1.0e-15)[1]) / 1.0e-15
    println("  t = $ti: I = $(exact_u(ti)[9]),  finite difference = $fd")
end

ida_sol = solve(
    daeprob, IDA(), abstol = 5.0e-4, reltol = 5.0e-4,
    dt = 1.0e-15, tstops = disc_times, maxiters = Int(1.0e7)
)
println("=== IDA (tol = 5e-4): retcode = $(ida_sol.retcode), steps = $(length(ida_sol.t)) ===")
ida_err = [abs.(ida_sol.u[k] .- exact_u(ida_sol.t[k])) for k in eachindex(ida_sol.t)]
for i in 1:9
    println("  y[$i]: max abs error = $(maximum(e[i] for e in ida_err)),  error at t_end = $(ida_err[end][i])")
end
k9 = argmax([e[9] for e in ida_err])
println("  largest y[9] error at t = $(ida_sol.t[k9]) (phase $(mod(ida_sol.t[k9], DELTAT_PULSE) * 1.0e9) ns)")


p1 = plot(
    t_grid, [u[6] for u in exact_ref.u], title = "U₁ (node 1 potential)",
    xlabel = "t [s]", ylabel = "V", legend = false
)
p2 = plot(
    t_grid, [u[7] for u in exact_ref.u], title = "U₂ (node 2 potential)",
    xlabel = "t [s]", ylabel = "V", legend = false
)
p3 = plot(
    t_grid, [u[8] for u in exact_ref.u], title = "U₃ (node 3 potential)",
    xlabel = "t [s]", ylabel = "V", legend = false
)
p4 = plot(
    t_grid, [u[9] for u in exact_ref.u], title = "I (current)",
    xlabel = "t [s]", ylabel = "A", legend = false
)
plot(
    p1, p2, p3, p4, layout = (2, 2), size = (800, 600),
    plot_title = "Charge Pump — Exact Solution"
)


plot(
    t_grid, [u[1] for u in exact_ref.u],
    title = "Y_T1 (gate charge)",
    xlabel = "t [s]", ylabel = "C", legend = false
)


for tol in 1.0 ./ 10.0 .^ (1:3),
        (name, alg, save_everystep) in [
            ("IDA", IDA(), false), ("DASKR", DASKR.daskr(), false),
            ("DASKR, save_everystep = true", DASKR.daskr(), true),
        ]
    sol = solve(
        daeprob, alg; abstol = tol, reltol = tol, save_everystep,
        maxiters = Int(1.0e5), dt = 1.0e-15, tstops = disc_times
    )
    println(
        rpad(name, 29), " tol = $tol: retcode = $(sol.retcode), t_final = $(sol.t[end]), ",
        "saved points = $(length(sol.t)), final error in y[9] = $(abs(sol.u[end][9] - u_end[9]))"
    )
end


abstols = 1.0 ./ 10.0 .^ (1:3)
reltols = 1.0 ./ 10.0 .^ (1:3)

setups = [
    Dict(:prob_choice => 1, :alg => IDA()),
    Dict(:prob_choice => 1, :alg => DASKR.daskr()),
]

wp = WorkPrecisionSet(
    probs, abstols, reltols, setups;
    save_everystep = false, appxsol = refs, maxiters = Int(1.0e5), numruns = 1,
    names = ["IDA", "DASKR"], dt = 1.0e-15, tstops = disc_times
)
plot(wp, title = "Charge Pump DAE — Loose Tolerances (Final Value)")


abstols = 1.0 ./ 10.0 .^ (1:3)
reltols = 1.0 ./ 10.0 .^ (1:3)

setups = [
    Dict(:prob_choice => 1, :alg => IDA()),
    Dict(:prob_choice => 1, :alg => DASKR.daskr()),
]

wp = WorkPrecisionSet(
    probs, abstols, reltols, setups; error_estimate = :l2,
    appxsol = refs, maxiters = Int(1.0e5), numruns = 1,
    names = ["IDA", "DASKR"], dt = 1.0e-15, tstops = disc_times
)
plot(wp, title = "Charge Pump DAE — Loose Tolerances (L₂ Timeseries)")


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])
