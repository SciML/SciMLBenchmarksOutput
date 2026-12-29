
using OrdinaryDiffEq, DiffEqDevTools, Sundials, RecursiveArrayTools,
      Plots, DASSL, DASKR
using ModelingToolkit
using ModelingToolkit: t_nounits as t, D_nounits as D
using LinearAlgebra
import ModelingToolkit: Symbolics, ForwardDiff


const VT0 = 0.20
const GAMMA_MOS = 0.035
const PHI = 1.01
const COX = 4.0e-12
const CAPD = 0.40e-12
const CAPS = 1.60e-12
const VHIGH = 20.0
const DELTAT_PULSE = 120.0e-9
const T1_PULSE = 50.0e-9
const T2_PULSE = 60.0e-9
const T3_PULSE = 110.0e-9

function qgate(vgb::T, vgs::T, vgd::T) where T <: Real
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
        denom = abs(denom) < 1e-30 ? T(1e-30) : denom
        return COX * ((2 / 3) * (ugdt + ugst - (ugdt * ugst) / denom) +
                       GAMMA_MOS * sqrt(phi_ubs))
    end
end
qgate(a, b, c) = qgate(promote(float(a), float(b), float(c))...)

function qsrc(vgb::T, vgs::T, vgd::T) where T <: Real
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
        denom = abs(denom) < 1e-30 ? T(1e-30) : denom
        return -COX * (1 / 3) * (ugdt + ugst - (ugdt * ugst) / denom)
    end
end
qsrc(a, b, c) = qsrc(promote(float(a), float(b), float(c))...)

function qdrain(vgb::T, vgs::T, vgd::T) where T <: Real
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
        denom = abs(denom) < 1e-30 ? T(1e-30) : denom
        return -COX * (1 / 3) * (ugdt + ugst - (ugdt * ugst) / denom)
    end
end
qdrain(a, b, c) = qdrain(promote(float(a), float(b), float(c))...)


function vin(t)
    dummy = mod(t, DELTAT_PULSE)
    if dummy < T1_PULSE
        return 0.0
    elseif dummy < T2_PULSE
        return (dummy - T1_PULSE) * 0.10e9 * VHIGH
    elseif dummy < T3_PULSE
        return VHIGH
    else
        return (DELTAT_PULSE - dummy) * 0.10e9 * VHIGH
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
    dummy < T1_PULSE ? 0.0 : dummy < T2_PULSE ? 0.10e9 * VHIGH :
    dummy < T3_PULSE ? 0.0 : -0.10e9 * VHIGH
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
                Float64([vgb, vgs, vgd][$i]))
            @register_symbolic $dfn_name(vgb, vgs, vgd)
            @register_derivative $fn(vgb, vgs, vgd) $i $(Expr(:call, dfn_name, :vgb, :vgs, :vgd))
        end
    end
end
@register_derivative vin(t_val) 1 dvin(t_val)


@variables begin
    YT1(t) = qgate(0.0, 0.0, 0.0)
    YS(t)  = 0.0
    YT2(t) = qsrc(0.0, 0.0, 0.0)
    YD(t)  = 0.0
    YT3(t) = qdrain(0.0, 0.0, 0.0)
    U1(t)  = 0.0
    U2(t)  = 0.0
    U3(t)  = 0.0
    II(t)  = 0.0
end

eqs = [
    D(YT1) ~ -II,                                              # row 1 (differential)
    D(YS) + D(YT2) ~ 0,                                       # row 2 (differential)
    D(YD) + D(YT3) ~ 0,                                       # row 3 (differential)
    0 ~ -U1 + vin(t),                                          # row 4 (algebraic)
    0 ~ YT1 - qgate(U1, U1 - U2, U1 - U3),                   # row 5 (algebraic)
    0 ~ YS  - CAPS * U2,                                       # row 6 (algebraic)
    0 ~ YT2 - qsrc(U1, U1 - U2, U1 - U3),                    # row 7 (algebraic)
    0 ~ YD  - CAPD * U3,                                       # row 8 (algebraic)
    0 ~ YT3 - qdrain(U1, U1 - U2, U1 - U3),                  # row 9 (algebraic)
]

@mtkbuild sys = ODESystem(eqs, t)


println("MTK index reduction: $(9) original → $(length(unknowns(sys))) unknowns")
println("States: ", unknowns(sys))


mtkprob = ODEProblem(sys, [], tspan)
mtk_test = solve(mtkprob, Rodas5P(autodiff = AutoFiniteDiff()), abstol = 1e-4, reltol = 1e-4,
                 tstops = disc_times, maxiters = Int(1e6), dt = 1e-15)
println("Rodas5P on MTK-reduced system: retcode = $(mtk_test.retcode), ",
        "steps = $(length(mtk_test.t)), final t = $(mtk_test.t[end])")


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
    nothing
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
    nothing
end

du0 = zeros(9)
differential_vars = [true, true, true, true, true, false, false, false, false]
daeprob = DAEProblem(charge_pump_dae!, du0, y0, tspan,
                     differential_vars = differential_vars)


g_src(U2, v) = CAPS * U2 + qsrc(v, v - U2, v - 4U2)

function solve_U2(v)
    v <= VT0 && return 0.0
    lo, hi = 0.0, v
    while true
        mid = (lo + hi) / 2
        (mid == lo || mid == hi) && return mid
        g_src(mid, v) > 0 ? (hi = mid) : (lo = mid)
    end
end

const PUMP_PHASE_NS = (0.0, 50.0, 50.1, 60.0, 110.0, 119.9, 120.0)
const PUMP_PHASE_V = (0.0, 0.0, VT0, VHIGH, VHIGH, VT0, 0.0)
const PUMP_PHASE_SLOPE = (0.0, 2.0, 2.0, 0.0, -2.0, -2.0)
const PUMP_CHARGE_SCALE = 1e12

function pump_phase_state(v, slope, inversion)
    source = solve_U2(v)
    root = sqrt(PHI + source)
    source_dv = inversion ? inv(1 + 3CAPS / COX + GAMMA_MOS / (2root)) : 0.0
    gate_dv = inversion ? (2CAPS + COX * GAMMA_MOS / (2root)) * source_dv :
        COX * GAMMA_MOS / (2sqrt((GAMMA_MOS / 2)^2 + v - (VT0 - GAMMA_MOS * sqrt(PHI) - PHI)))
    gate = PUMP_CHARGE_SCALE * qgate(v, v - source, v - 4source)
    charge = PUMP_CHARGE_SCALE * CAPS * source
    charge_rate = PUMP_CHARGE_SCALE * CAPS * source_dv * slope
    current = -PUMP_CHARGE_SCALE * gate_dv * slope
    u = [gate, charge, -charge, charge, -charge, v, source, 4source, current]
    du = [-current, charge_rate, -charge_rate, charge_rate, -charge_rate,
        slope, source_dv * slope, 4source_dv * slope, 0.0]
    return u, du
end

# Index the same 0.05 ns grid used for plotting so the nominal corners
# have exactly the same floating-point times in the reference.
samples_per_ns = 20
samples_per_period = round(Int, last(PUMP_PHASE_NS) * samples_per_ns)
nominal_grid = range(tspan..., length = 10 * samples_per_period + 1)
phase_end_indices = [
    1 + cycle * samples_per_period + round(Int, stop * samples_per_ns)
        for cycle in 0:9 for stop in PUMP_PHASE_NS[2:end]
]
phase_ends = nominal_grid[phase_end_indices]

function exact_u(t)
    i = searchsortedfirst(phase_ends, t)
    k = mod1(i, 6)
    start = i == 1 ? tspan[1] : phase_ends[i - 1]
    vstart, slope = PUMP_PHASE_V[k], PUMP_PHASE_SLOPE[k]
    v = t == phase_ends[i] ? PUMP_PHASE_V[k + 1] : vstart + slope * ((t - start) * 1e9)
    u, _ = pump_phase_state(v, slope, k in (3, 4, 5))
    u[1:5] ./= PUMP_CHARGE_SCALE
    u[9] /= 1e3
    return u
end

exact_interp(ts::AbstractVector) = DiffEqArray([exact_u(ti) for ti in ts], ts)
exact_interp(ti::Number) = exact_u(ti)

t_grid = sort(unique([nominal_grid; disc_times]))
exact_ref = TestSolution(t_grid, [exact_u(ti) for ti in t_grid], exact_interp)

probs = [daeprob]
refs  = [exact_ref]
println("Exact reference sampled at $(length(t_grid)) points on [0, $(tspan[2])]")


y_ref = zeros(9)
y_ref[1] = 0.126280042987675933170893e-12
y_ref[9] = 0.152255686815577679043511e-3

u_end = exact_u(tspan[2])
println("=== Exact solution vs IVP Test Set (GAMD) at t = 1.2e-6 ===")
for i in 1:9
    rel_err = abs(y_ref[i]) > 0 ? abs(u_end[i] - y_ref[i]) / abs(y_ref[i]) : abs(u_end[i])
    println("  y[$i]: exact = $(u_end[i]),  GAMD = $(y_ref[i]),  ",
            abs(y_ref[i]) > 0 ? "rel_error" : "abs_error", " = $rel_err")
end

println("=== Current vs finite difference of -Y_T1 (h = 1e-15) ===")
for ti in [55e-9, 115e-9, 1.2e-6]
    fd = -(exact_u(ti)[1] - exact_u(ti - 1e-15)[1]) / 1e-15
    println("  t = $ti: I = $(exact_u(ti)[9]),  finite difference = $fd")
end

corner_step = 1.0e-15
corner_current_error = maximum(nominal_grid[phase_end_indices]) do ti
    u = exact_ref.u[searchsortedfirst(t_grid, ti)]
    incoming_current = (exact_u(ti - corner_step)[1] - u[1]) / corner_step
    return abs(u[9] - incoming_current)
end
println("Maximum incoming current finite-difference error at phase ends [A] = ", corner_current_error)
@assert corner_current_error < 1.0e-8

ida_sol = solve(daeprob, IDA(), abstol = 5e-4, reltol = 5e-4,
                dt = 1e-15, tstops = disc_times, maxiters = Int(1e7))
println("=== IDA (tol = 5e-4): retcode = $(ida_sol.retcode), steps = $(length(ida_sol.t)) ===")
ida_complete = SciMLBase.successful_retcode(ida_sol) && ida_sol.t[end] == tspan[end]
ida_err = [abs.(ida_sol.u[k] .- exact_u(ida_sol.t[k])) for k in eachindex(ida_sol.t)]
for i in 1:9
    err_end = ida_complete ? ida_err[end][i] : missing
    println("  y[$i]: max abs sampled error = $(maximum(e[i] for e in ida_err)),  error at t_end = $err_end")
end
k9 = argmax([e[9] for e in ida_err])
println("  largest y[9] error at t = $(ida_sol.t[k9]) (phase $(mod(ida_sol.t[k9], DELTAT_PULSE) * 1e9) ns)")


p1 = plot(t_grid, [u[6] for u in exact_ref.u], title = "U₁ (node 1 potential)",
          xlabel = "t [s]", ylabel = "V", legend = false)
p2 = plot(t_grid, [u[7] for u in exact_ref.u], title = "U₂ (node 2 potential)",
          xlabel = "t [s]", ylabel = "V", legend = false)
p3 = plot(t_grid, [u[8] for u in exact_ref.u], title = "U₃ (node 3 potential)",
          xlabel = "t [s]", ylabel = "V", legend = false)
p4 = plot(t_grid, [u[9] for u in exact_ref.u], title = "I (current)",
          xlabel = "t [s]", ylabel = "A", legend = false)
plot(p1, p2, p3, p4, layout = (2, 2), size = (800, 600),
     plot_title = "Charge Pump — Exact Solution")


plot(t_grid, [u[1] for u in exact_ref.u],
     title = "Y_T1 (gate charge)",
     xlabel = "t [s]", ylabel = "C", legend = false)


function pump_phase_dae!(out, du, u, p, time)
    vstart, slope, inversion = p
    y1, y2, y3, y4, y5, v, source, drain, current = u
    # On the inversion trajectory v - Vte = (1 + 3CS/COX)U2, so the
    # drain overdrive is negative and the source terminal stays selected.
    # Continue this branch smoothly to the two endpoints.
    if inversion
        root = sqrt(max(PHI + source, 0.0))
        overdrive = v - source - (VT0 + GAMMA_MOS * (root - sqrt(PHI)))
        qg = COX * ((2 / 3) * overdrive + GAMMA_MOS * root)
        qs = -(COX / 3) * overdrive
    else
        vfb = VT0 - GAMMA_MOS * sqrt(PHI) - PHI
        qg = COX * GAMMA_MOS * (sqrt(max((GAMMA_MOS / 2)^2 + v - vfb, 0.0)) - GAMMA_MOS / 2)
        qs = 0.0
    end

    out[1] = du[1] + current
    out[2] = du[2] + du[3]
    out[3] = du[4] + du[5]
    out[4] = v - (vstart + slope * time)
    out[5] = PUMP_CHARGE_SCALE * qg - y1
    out[6] = PUMP_CHARGE_SCALE * CAPS * source - y2
    out[7] = PUMP_CHARGE_SCALE * qs - y3
    out[8] = PUMP_CHARGE_SCALE * CAPD * drain - y4
    out[9] = PUMP_CHARGE_SCALE * qs - y5
    return nothing
end

function pump_phase_solve(k, tol)
    start, stop = PUMP_PHASE_NS[k], PUMP_PHASE_NS[k + 1]
    vstart, slope = PUMP_PHASE_V[k], PUMP_PHASE_SLOPE[k]
    inversion = k in (3, 4, 5)
    u0, du0 = pump_phase_state(vstart, slope, inversion)
    prob = DAEProblem(pump_phase_dae!, du0, u0, (0.0, stop - start),
        (vstart, slope, inversion); differential_vars)
    return solve(prob, IDA(); abstol = tol, reltol = tol, dt = 1e-6,
        maxiters = Int(1e7))
end

interior_errors = [1e3 * ida_err[i][9] for i in eachindex(ida_sol.t)
    if all(t -> abs(t - ida_sol.t[i]) > 8eps(t), phase_ends)]
ida_interior_error = ida_complete && !isempty(interior_errors) ? maximum(interior_errors) : missing
println("IDA without restarts, max interior current error [mA] = ", ida_interior_error)

for tol in (5e-4, 1e-5)
    max_error = 0.0
    completed = 0
    for i in eachindex(phase_ends)
        k = mod1(i, 6)
        sol = pump_phase_solve(k, tol)
        if !SciMLBase.successful_retcode(sol) || sol.t[end] != sol.prob.tspan[end]
            println("IDA phase $i, tol = $tol: retcode = $(sol.retcode), ",
                "last saved phase time [ns] = $(sol.t[end])")
            continue
        end
        completed += 1
        vstart, slope = PUMP_PHASE_V[k], PUMP_PHASE_SLOPE[k]
        for (time, u) in zip(sol.t, sol.u)
            v = time == sol.t[end] ? PUMP_PHASE_V[k + 1] : vstart + slope * time
            ref, _ = pump_phase_state(v, slope, k in (3, 4, 5))
            max_error = max(max_error, abs(u[9] - ref[9]))
        end
    end
    err = completed == length(phase_ends) ? max_error : missing
    println("IDA with phase restarts, tol = $tol: completed $completed/$(length(phase_ends)), ",
        "max sampled current error [mA] = $err")
end


for tol in 1.0 ./ 10.0 .^ (1:3),
    (name, alg, save_everystep) in [("IDA", IDA(), false), ("DASKR", DASKR.daskr(), false),
                                    ("DASKR, save_everystep = true", DASKR.daskr(), true)]
    sol = solve(daeprob, alg; abstol = tol, reltol = tol, save_everystep,
                maxiters = Int(1e5), dt = 1e-15, tstops = disc_times)
    completed = SciMLBase.successful_retcode(sol) && sol.t[end] == tspan[end]
    err = completed ? abs(sol.u[end][9] - u_end[9]) : missing
    println(rpad(name, 29), " tol = $tol: retcode = $(sol.retcode), last saved t = $(sol.t[end]), ",
        "saved points = $(length(sol.t)), final current error [A] = $err")
end


abstols = 1.0 ./ 10.0 .^ (1:3)
reltols = 1.0 ./ 10.0 .^ (1:3)

setups = [
    Dict(:prob_choice => 1, :alg => IDA()),
    Dict(:prob_choice => 1, :alg => DASKR.daskr()),
]

wp = WorkPrecisionSet(probs, abstols, reltols, setups;
    save_everystep = false, appxsol = refs, maxiters = Int(1e5), numruns = 1,
    names = ["IDA", "DASKR"], dt = 1e-15, tstops = disc_times)
plot(wp, title = "Charge Pump DAE — Loose Tolerances (Final Value)")


abstols = 1.0 ./ 10.0 .^ (1:3)
reltols = 1.0 ./ 10.0 .^ (1:3)

setups = [
    Dict(:prob_choice => 1, :alg => IDA()),
    Dict(:prob_choice => 1, :alg => DASKR.daskr()),
]

wp = WorkPrecisionSet(probs, abstols, reltols, setups; error_estimate = :l2,
    appxsol = refs, maxiters = Int(1e5), numruns = 1,
    names = ["IDA", "DASKR"], dt = 1e-15, tstops = disc_times)
plot(wp, title = "Charge Pump DAE — Loose Tolerances (L₂ Timeseries)")


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])

