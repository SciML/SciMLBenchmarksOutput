---
author: "Jayant Pranjal"
title: "Charge Pump Differential-Algebraic Equation (DAE) Work-Precision Diagrams"
---


This benchmark is for the Charge Pump problem, a stiff **index-2** DAE of dimension 9 from the
[IVP Test Set](http://www.dm.uniba.it/~testset/) (problem "pump"). The circuit consists of two
capacitors and an n-channel MOS transistor. The formulation uses charge-oriented MOS transistor
modelling where the charge functions $Q_G$, $Q_S$, $Q_D$ (gate, source, drain) depend nonlinearly
on the node voltages.

**Reference:** Michael Günther, Georg Denk, Uwe Feldmann: *How models for MOS transistors reflect
charge distribution effects.* Preprint 1745, May 1995, Technische Hochschule Darmstadt.

The system is:

```math
M \frac{dy}{dt} = f(t, y), \quad y(0) = y_0, \quad 0 \le t \le 1.2 \times 10^{-6}
```

where $y \in \mathbb{R}^9$ and the mass matrix $M$ is singular (rows 4–9 are zero).

The state vector is:
$y = (Y_{T1},\; Y_S,\; Y_{T2},\; Y_D,\; Y_{T3},\; U_1,\; U_2,\; U_3,\; I)^T$

where $Y_{T1}, Y_{T2}, Y_{T3}$ are transistor charges, $Y_S, Y_D$ are capacitor charges,
$U_1, U_2, U_3$ are node potentials, and $I$ is the current through the voltage source.

The first 8 variables have index 1, while $y_9$ (current $I$) has **index 2**. This makes the
problem particularly challenging — in the original IVP Test Set benchmarks, many specialised
Fortran solvers (RADAU, RADAU5, MEBDFDAE, MEBDFI) fail at all tolerances. Only BIMD, DASSL, GAMD,
and PSIDE-1 succeed, and even those only at loose tolerances.

**ModelingToolkit Index Reduction** reduces this index-2 DAE to index-1, with 6 unknowns. The reduced system includes derivatives of the piecewise charge functions $Q_G$, $Q_S$ and $Q_D$, which are discontinuous at MOS operating-region boundaries. The MTK formulation demonstrates structural analysis. The work-precision benchmarks use the direct DAE residual form with IDA and DASKR.

```julia
using OrdinaryDiffEq, DiffEqDevTools, Sundials, RecursiveArrayTools,
      Plots, DASSL, DASKR
using ModelingToolkit
using ModelingToolkit: t_nounits as t, D_nounits as D
using LinearAlgebra
import ModelingToolkit: Symbolics, ForwardDiff
```




## MOS Transistor Charge Functions

The charge functions $Q_G$, $Q_S$, $Q_D$ model the n-channel MOS transistor with parameters
$V_{T0} = 0.2$, $\gamma = 0.035$, $\phi = 1.01$, $C_{ox} = 4 \times 10^{-12}$.

Each function has three branches (accumulation, depletion, inversion) depending on terminal
voltages. The `max` guards prevent `DomainError` from `sqrt` when the solver explores
unphysical states during Newton iterations. The type parameter `T <: Real` ensures
compatibility with ForwardDiff dual numbers for the MTK derivative registration.

```julia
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
```

```
qdrain (generic function with 2 methods)
```





## Input Voltage Function

The pulsed input $V_{in}(t)$ is a periodic trapezoidal waveform with period $120\,\text{ns}$,
rise/fall times of $10\,\text{ns}$, and amplitude $20\,\text{V}$.

```julia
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
```

```
vin (generic function with 1 method)
```





## Discontinuity Points

The input voltage has derivative discontinuities at $\tau = 50, 60, 110, 120\,\text{ns}$ within
each period. We compute all discontinuity times across the integration interval
$[0, 1.2\,\mu\text{s}]$. These are passed to the solver via `tstops` to land on
each listed input breakpoint. A stop alone does not restart the solver with a new current.

```julia
tspan = (0.0, 1200.0e-9)

disc_times = Float64[]
base_disc = [50.0e-9, 60.0e-9, 110.0e-9, 120.0e-9]
for k in 0:9
    for td in base_disc
        push!(disc_times, td + k * 120.0e-9)
    end
end
disc_times = sort(unique(filter(t -> 0.0 < t < tspan[2], disc_times)))
```

```
40-element Vector{Float64}:
 5.0e-8
 6.0e-8
 1.1e-7
 1.2e-7
 1.7e-7
 1.7999999999999997e-7
 2.3e-7
 2.4e-7
 2.9e-7
 3.0e-7
 ⋮
 9.6e-7
 1.0099999999999999e-6
 1.02e-6
 1.07e-6
 1.0799999999999998e-6
 1.1299999999999998e-6
 1.1399999999999999e-6
 1.1899999999999998e-6
 1.1999999999999997e-6
```





## ModelingToolkit Index Reduction

Since this is an index-2 DAE, we use ModelingToolkit's Pantelides algorithm for structural
index reduction. The charge functions must be registered as opaque symbolic functions, and
their partial derivatives (computed via ForwardDiff) must be provided so that MTK can
differentiate the algebraic constraints during index reduction. We also register the input
voltage derivative $V'_{in}(t)$.

```julia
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
```




The MTK system is defined with all 9 original variables and 9 equations (3 differential,
6 algebraic). `@mtkbuild` applies Pantelides' algorithm to reduce the index.

```julia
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
```

```
Model sys:
Equations (6):
  6 standard: see equations(sys)
Unknowns (6): see unknowns(sys)
  YT3(t)
  YT2(t)
  U2(t)
  U3(t)
  ⋮
Observed (9): see observed(sys)
```





Pantelides reduces the 9-variable index-2 system to a 6-variable index-1 system with
unknowns $(Y_{T3}, Y_{T2}, U_2, U_3, \dot{U}_2, \dot{U}_3)$. The remaining original
variables become observed (algebraic) functions.

```julia
println("MTK index reduction: $(9) original → $(length(unknowns(sys))) unknowns")
println("States: ", unknowns(sys))
```

```
MTK index reduction: 9 original → 6 unknowns
States: SymbolicUtils.BasicSymbolicImpl.var"typeof(BasicSymbolicImpl)"{Symb
olicUtils.SymReal}[YT3(t), YT2(t), U2(t), U3(t), U2ˍt(t), U3ˍt(t)]
```





The index-reduced ODEProblem is an index-1 DAE in mass-matrix form. Its RHS involves the partial derivatives `dqgate_i`, `dqsrc_i` and `dqdrain_i`, which are discontinuous at the MOS operating-region boundaries ($V_{gb} = V_{fb}$, $V_{gs} = V_{te}$). The solve below reports the outcome for Rodas5P.

```julia
mtkprob = ODEProblem(sys, [], tspan)
mtk_test = solve(mtkprob, Rodas5P(autodiff = AutoFiniteDiff()), abstol = 1e-4, reltol = 1e-4,
                 tstops = disc_times, maxiters = Int(1e6), dt = 1e-15)
println("Rodas5P on MTK-reduced system: retcode = $(mtk_test.retcode), ",
        "steps = $(length(mtk_test.t)), final t = $(mtk_test.t[end])")
```

```
Rodas5P on MTK-reduced system: retcode = Unstable, steps = 8, final t = 6.0
e-8
```





## Mass-Matrix ODE Form

The mass matrix has the banded structure from the Fortran `meval` subroutine (stored in banded
format with `mlmas=0, mumas=2`). In full $9 \times 9$ form:

```math
M = \begin{pmatrix}
1 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 \\
0 & 1 & 1 & 0 & 0 & 0 & 0 & 0 & 0 \\
0 & 0 & 0 & 1 & 1 & 0 & 0 & 0 & 0 \\
0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 \\
0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 \\
0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 \\
0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 \\
0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 \\
0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0
\end{pmatrix}
```

The mass-matrix form is included for documentation. The work-precision benchmarks use only the DAE residual form.

```julia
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
```

```
ODEProblem with uType Vector{Float64} and tType Float64. In-place: true
Non-trivial mass matrix: true
timespan: (0.0, 1.2e-6)
u0: 9-element Vector{Float64}:
 1.2628004298767594e-13
 0.0
 0.0
 0.0
 0.0
 0.0
 0.0
 0.0
 0.0
```





## DAE Residual Form

The residual form $F(\dot{y}, y, t) = M\dot{y} - f(t, y) = 0$ for use with IDA and DASKR.

Variables 1–5 are differential ($\dot{y}$ appears in the equations); variables 6–9 are algebraic.

```julia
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
```

```
DAEProblem with uType Vector{Float64} and tType Float64. In-place: true
timespan: (0.0, 1.2e-6)
u0: 9-element Vector{Float64}:
 1.2628004298767594e-13
 0.0
 0.0
 0.0
 0.0
 0.0
 0.0
 0.0
 0.0
du0: 9-element Vector{Float64}:
 0.0
 0.0
 0.0
 0.0
 0.0
 0.0
 0.0
 0.0
 0.0
```





## Reference Solution

Rows 2 and 3 of the system integrate to the charge-conservation laws
$Y_S + Y_{T2} = \text{const}$ and $Y_D + Y_{T3} = \text{const}$, and both constants are zero at
$t = 0$. With $U_1 = V_{in}(t)$ and $Q_S \equiv Q_D$ (the two charge functions of the test set are
identical), this gives $C_S U_2 = C_D U_3$, so $U_3 = 4 U_2$, and $U_2$ is the unique root of the
scalar, monotone equation

```math
C_S U_2 + Q_S\left(V_{in}(t),\; V_{in}(t) - U_2,\; V_{in}(t) - 4 U_2\right) = 0 .
```

Every component is therefore a function of $t$ alone: the charges follow from the charge
functions, and the index-2 current is $I = -\frac{d}{dt} Q_G(U_1, U_1 - U_2, U_1 - U_3)$,
evaluated with the chain rule and the implicit-function derivative of $U_2$. The current jumps
at the four pulse corners and when the ramp crosses the inversion threshold
$V_{in}=V_{T0}$ (50.1 and 119.9 ns in each period). At a breakpoint the reference
uses the incoming phase for both the input slope and the charge derivative.
This exact solution is the reference for the work-precision diagrams.

```julia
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
```

```
Exact reference sampled at 24021 points on [0, 1.2e-6]
```





## Reference Solution Verification

The IVP Test Set provides a GAMD reference at $t = 1.2 \times 10^{-6}$:

```math
y_1^{\mathrm{ref}} = 0.126280 \times 10^{-12},\quad y_2 \!=\! \cdots \!=\! y_8 = 0,\quad y_9^{\mathrm{ref}} = 0.152256 \times 10^{-3}
```

At $t_{end}$ the transistor is in depletion with $U_2 = U_3 = 0$, so the exact current has the
closed form $I = C_{ox}\gamma\,|V'_{in}| / \left(2\sqrt{\gamma^2/4 - V_{fb}}\right)$. The
finite-difference check compares the current in `exact_u` with $-dY_{T1}/dt$
inside the ramps and from the incoming side at all nominal phase ends. IDA at
$5 \times 10^{-4}$ is compared against the exact solution at its saved times.

```julia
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
```

```
=== Exact solution vs IVP Test Set (GAMD) at t = 1.2e-6 ===
  y[1]: exact = 1.2628004298767594e-13,  GAMD = 1.2628004298767594e-13,  re
l_error = 0.0
  y[2]: exact = 0.0,  GAMD = 0.0,  abs_error = 0.0
  y[3]: exact = -0.0,  GAMD = 0.0,  abs_error = 0.0
  y[4]: exact = 0.0,  GAMD = 0.0,  abs_error = 0.0
  y[5]: exact = -0.0,  GAMD = 0.0,  abs_error = 0.0
  y[6]: exact = 0.0,  GAMD = 0.0,  abs_error = 0.0
  y[7]: exact = 0.0,  GAMD = 0.0,  abs_error = 0.0
  y[8]: exact = 0.0,  GAMD = 0.0,  abs_error = 0.0
  y[9]: exact = 0.0001522566103848534,  GAMD = 0.00015225568681557768,  rel
_error = 6.06590988510058e-6
=== Current vs finite difference of -Y_T1 (h = 1e-15) ===
  t = 5.5e-8: I = -0.002926388943980847,  finite difference = -0.0029263889
324488246
  t = 1.15e-7: I = 0.002926388943980847,  finite difference = 0.00292638895
3451457
  t = 1.2e-6: I = 0.0001522566103848534,  finite difference = 0.00015225650
363692532
Maximum incoming current finite-difference error at phase ends [A] = 6.3019
62788418658e-10
=== IDA (tol = 5e-4): retcode = Success, steps = 825 ===
  y[1]: max abs sampled error = 1.442041089329495e-15,  error at t_end = 7.
775013081858292e-27
  y[2]: max abs sampled error = 7.400701919099273e-16,  error at t_end = 1.
1709654061874394e-31
  y[3]: max abs sampled error = 7.400701919099273e-16,  error at t_end = 0.
0
  y[4]: max abs sampled error = 7.400701919099273e-16,  error at t_end = 1.
1709654061874394e-31
  y[5]: max abs sampled error = 7.400701919099273e-16,  error at t_end = 0.
0
  y[6]: max abs sampled error = 3.3306690738754696e-13,  error at t_end = 1
.0588166628189324e-13
  y[7]: max abs sampled error = 0.0004625438699437045,  error at t_end = 7.
318533788671496e-20
  y[8]: max abs sampled error = 0.0018501754797748174,  error at t_end = 2.
9274135154685985e-19
  y[9]: max abs sampled error = 0.002778558449076871,  error at t_end = 1.3
915024625875427e-6
  largest y[9] error at t = 1.199900050683731e-6 (phase 119.90005068373114 
ns)
```





The output above compares the exact solution with the GAMD reference and reports IDA errors for each component. The current can jump when the transistor switches off during the falling ramp.

## Solution Plots

```julia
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
```

![](figures/charge_pump_13_1.png)

```julia
plot(t_grid, [u[1] for u in exact_ref.u],
     title = "Y_T1 (gate charge)",
     xlabel = "t [s]", ylabel = "C", legend = false)
```

![](figures/charge_pump_14_1.png)



## IDA verification with phase restarts

The current has different limits on either side of a switch. For the original solve,
measure the largest current error strictly inside the smooth phases as well as
the error over all saved points.

This check retains the nine-variable charge DAE and gives IDA a fresh solve
on each of the 60 phases. It uses ns, pC, V and mA, so
$1\,\mathrm{pC/ns}=1\,\mathrm{mA}$. In inversion, $U_3=4U_2$ and the source
balance gives $V_{in}-V_{te}=(1+3C_S/C_{ox})U_2$. This makes the drain
overdrive negative and gives a smooth inversion formula through the phase
endpoints. Depletion uses its own smooth formula through the shared endpoints.
Each phase starts with the charges and voltages fixed by conservation and
with the outgoing current and charge rates. The end of the phase is scored
with the incoming current.

The phase solve uses the stated scalar tolerances in the scaled units.
The work-precision diagrams continue to use the original residual, units,
solvers and tolerances.

```julia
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
```

```
IDA without restarts, max interior current error [mA] = 2.778558449076871
IDA with phase restarts, tol = 0.0005: completed 60/60, max sampled current
 error [mA] = 0.008367611088921922
IDA with phase restarts, tol = 1.0e-5: completed 60/60, max sampled current
 error [mA] = 0.0007033009596916495
```





## Omissions

The work-precision diagrams use the DAE residual form with `tstops`. The omitted configurations and tolerance choices reflect the difficulty of this index-2 system and its switching points.

The mass-matrix ODE solvers, `DASSL.dassl()`, `DFBDF` and IDA without `tstops` are excluded from the diagrams. The input has a derivative discontinuity at $t = 50\,\text{ns}$, and the transistor also switches operating regions.

## Work-Precision Benchmarks

The [DASKR continuation fix](https://github.com/SciML/DASKR.jl/pull/122)
allows the wrapper to resume after a 500-step return even with only the final
value requested. The comparison prints a final current error only for a
successful solve that reaches the endpoint.

Only the DAE residual form is benchmarked, with IDA and DASKR both run at tolerances
$10^{-1}$ to $10^{-3}$. Errors are measured against the exact solution. A run that does not
reach $t_{end}$ has no error value and is left out of the diagrams, so the return codes at
each tolerance are printed first.

```julia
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
```

```
IDA                           tol = 0.1: retcode = Success, last saved t = 
1.2e-6, saved points = 2, final current error [A] = 0.002706072723387349
 DASKR--  AT T (=R1) AND STEPSIZE H (=R2) THE                              
      
      In above,  R1 =  0.1010147443211D-05   R2 =  0.5239114223067D-16
 DASKR--  NONLINEAR SOLVER FAILED TO CONVERGE                              
      
 DASKR--  REPEATEDLY OR WITH ABS(H)=HMIN                                   
      
DASKR                         tol = 0.1: retcode = ConvergenceFailure, last
 saved t = 1.010147443210919e-6, saved points = 2, final current error [A] 
= missing
 DASKR--  AT T (=R1) AND STEPSIZE H (=R2) THE                              
      
      In above,  R1 =  0.1010147443211D-05   R2 =  0.5239114223067D-16
 DASKR--  NONLINEAR SOLVER FAILED TO CONVERGE                              
      
 DASKR--  REPEATEDLY OR WITH ABS(H)=HMIN                                   
      
DASKR, save_everystep = true  tol = 0.1: retcode = ConvergenceFailure, last
 saved t = 1.010147443210919e-6, saved points = 314, final current error [A
] = missing
IDA                           tol = 0.01: retcode = Success, last saved t =
 1.2e-6, saved points = 2, final current error [A] = 0.002743393759535067
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.9606348979076D-06
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
DASKR                         tol = 0.01: retcode = Success, last saved t =
 1.2e-6, saved points = 2, final current error [A] = 0.00025747459620389956
DASKR, save_everystep = true  tol = 0.01: retcode = Success, last saved t =
 1.2e-6, saved points = 622, final current error [A] = 0.000257474596203899
56
IDA                           tol = 0.001: retcode = Success, last saved t 
= 1.2e-6, saved points = 2, final current error [A] = 2.55367255878056e-6
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.6000050643872D-06
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
DASKR                         tol = 0.001: retcode = Success, last saved t 
= 1.2e-6, saved points = 2, final current error [A] = 6.3979692515409524e-6
DASKR, save_everystep = true  tol = 0.001: retcode = Success, last saved t 
= 1.2e-6, saved points = 986, final current error [A] = 6.3979692515409524e
-6
```





The printed return codes above show which solves reach the end of the interval.

DDASKR returns control after 500 internal steps. DASKR.jl v3.2.0 treats that return as final when `save_everystep = false`, whereas saving every step allows the wrapper to resume. The timeseries diagram below saves every step.

### Loose Tolerances (Final-Value Error)

```julia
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
```

```
DASKR--  AT T (=R1) AND STEPSIZE H (=R2) THE                              
      
      In above,  R1 =  0.1010147443211D-05   R2 =  0.5239114223067D-16
 DASKR--  NONLINEAR SOLVER FAILED TO CONVERGE                              
      
 DASKR--  REPEATEDLY OR WITH ABS(H)=HMIN                                   
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.9606348979076D-06
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.9606348979076D-06
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.9606348979076D-06
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.6000050643872D-06
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.6000050643872D-06
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT                          
      
 DASKR--  AT CURRENT T (=R1)  500 STEPS                                    
      
      In above message,  R1 =  0.6000050643872D-06
 DASKR--  TAKEN ON THIS CALL BEFORE REACHING TOUT
```


![](figures/charge_pump_17_1.png)



### Loose Tolerances (L₂ Timeseries Error)

The timeseries error is computed at every step the solver saves, so this diagram saves every
step.

```julia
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
```

```
DASKR--  AT T (=R1) AND STEPSIZE H (=R2) THE                              
      
      In above,  R1 =  0.1010147443211D-05   R2 =  0.5239114223067D-16
 DASKR--  NONLINEAR SOLVER FAILED TO CONVERGE                              
      
 DASKR--  REPEATEDLY OR WITH ABS(H)=HMIN
```


![](figures/charge_pump_18_1.png)



### Conclusion

Compare the diagrams against the exact solution. The timeseries diagram saves every step, unlike the final-value diagram.


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/DAE","charge_pump.jmd")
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
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/DAE/Project.toml`
⌃ [165a45c3] DASKR v3.2.5
  [e993076c] DASSL v3.2.4
⌃ [f3b72e0c] DiffEqDevTools v5.0.0
⌃ [961ee093] ModelingToolkit v11.49.0
⌃ [09606e27] ODEInterfaceDiffEq v5.5.1
⌃ [1dea7af3] OrdinaryDiffEq v7.8.3
  [6ad6398a] OrdinaryDiffEqBDF v2.8.3
  [5960d6e9] OrdinaryDiffEqFIRK v2.10.1
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.9.3
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.11.1
⌃ [0a65194f] PETScDiffEq v0.16.4
  [91a5bcdd] Plots v1.41.11
⌃ [731186ca] RecursiveArrayTools v4.7.0
⌃ [31c91b34] SciMLBenchmarks v0.2.3
⌃ [a6db7da4] SciMLLogging v2.1.1
⌃ [90137ffa] StaticArrays v1.9.26
  [10745b16] Statistics v1.11.5
⌃ [c3572dad] Sundials v6.12.11
⌃ [2efcf032] SymbolicIndexingInterface v0.3.58
⌃ [0c5d862f] Symbolics v7.53.6
Info Packages marked with ⌃ have new versions available and may be upgradable.
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/DAE/Manifest.toml`
⌃ [47edcb42] ADTypes v1.25.1
  [14f7f29c] AMD v0.5.4
  [6e696c72] AbstractPlutoDingetjes v1.4.1
  [1520ce14] AbstractTrees v0.4.5
  [7d9f7c33] Accessors v0.1.46
  [79e6a3ab] Adapt v4.8.1
  [66dad0bd] AliasTables v1.1.3
  [ec485272] ArnoldiMethod v0.4.0
  [4fba245c] ArrayInterface v7.31.0
  [4c555306] ArrayLayouts v1.16.2
  [aae01518] BandedMatrices v1.15.0
  [e2ed5e7c] Bijections v0.2.2
⌃ [b2a6c25c] BinaryHeaps v1.1.0
⌃ [caf10ac8] BipartiteGraphs v0.1.16
  [62783981] BitTwiddlingConvenienceFunctions v0.1.6
  [8e7c35d0] BlockArrays v1.11.0
⌃ [70df07ce] BracketingNonlinearSolve v1.15.1
  [fa961155] CEnum v1.0.0
  [2a0fbf3d] CPUSummary v0.2.7
  [fb6a15b2] CloseOpenIntervals v0.1.13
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
⌃ [2569d6c7] ConcreteStructs v0.2.9
  [187b0558] ConstructionBase v1.6.1
  [d38c429a] Contour v0.6.3
  [adafc99b] CpuId v0.3.3
  [a8cc5b0e] Crayons v4.2.0
⌃ [165a45c3] DASKR v3.2.5
  [e993076c] DASSL v3.2.4
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [8bb1440f] DelimitedFiles v1.9.1
⌃ [2b5f629d] DiffEqBase v7.23.3
⌃ [459566f4] DiffEqCallbacks v4.20.1
⌃ [f3b72e0c] DiffEqDevTools v5.0.0
⌃ [77a26b50] DiffEqNoiseProcess v5.36.7
  [163ba53b] DiffResults v1.1.0
  [b552c78f] DiffRules v1.18.1
  [a0c0ee7d] DifferentiationInterface v0.7.22
⌃ [31c24e10] Distributions v0.25.136
⌅ [ffbed154] DocStringExtensions v0.9.5
  [5b8099bc] DomainSets v0.8.3
  [7c1d4256] DynamicPolynomials v0.7.1
  [4e289a0a] EnumX v1.0.7
⌃ [f151be2c] EnzymeCore v0.8.30
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [55351af7] ExproniconLite v0.10.16
  [c87230d0] FFMPEG v0.4.6
⌃ [7034ab61] FastBroadcast v2.0.0
  [9aa1b823] FastClosures v0.3.2
  [442a2c76] FastGaussQuadrature v1.3.0
  [a4df4552] FastPower v1.5.3
  [1a297f60] FillArrays v1.19.0
⌃ [64ca27bc] FindFirstFunctions v3.4.2
  [6a86dc24] FiniteDiff v2.33.1
  [53c48c17] FixedPointNumbers v0.9.4
  [1fa38f19] Format v1.3.7
  [f6369f11] ForwardDiff v1.5.1
  [a85aefff] FunctionMaps v0.1.2
  [069b7b12] FunctionWrappers v1.1.3
⌃ [77dc65aa] FunctionWrappersWrappers v1.13.1
  [46192b85] GPUArraysCore v0.2.2
⌃ [28b8d3ca] GR v0.73.30
  [a0844989] Gamma v1.2.2
  [86223c79] Graphs v1.15.0
  [076d061b] HashArrayMappedTries v0.2.0
⌅ [eafb193a] Highlights v0.5.3
  [34004b35] HypergeometricFunctions v0.3.31
  [615f187c] IfElse v0.1.1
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
⌃ [ba0b0d4f] Krylov v0.10.13
⌃ [2faa5264] LHLFactorization v2.5.1
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.18
  [10f19ff3] LayoutPointers v0.1.17
⌃ [21706172] LazyJLLWrappers v1.2.7
⌃ [87fe0de2] LineSearch v0.1.22
  [7ed4a6bd] LinearSolve v5.26.16
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [da04e1cc] MPI v0.20.29
  [3da0fdf6] MPIPreferences v0.1.12
  [1914dd2f] MacroTools v0.5.17
  [d125e4d3] ManualMemory v0.1.8
  [299715c1] MarchingCubes v0.1.11
⌃ [a3da1e36] MatchMaker v1.3.3
⌃ [bb5d69b7] MaybeInplace v0.1.9
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
⌃ [961ee093] ModelingToolkit v11.49.0
⌃ [7771a370] ModelingToolkitBase v1.85.2
⌃ [6bb917b9] ModelingToolkitTearing v1.20.10
  [2e0e35c7] Moshi v0.3.13
⌃ [46d2c3a1] MuladdMacro v0.2.8
  [102ac46a] MultivariatePolynomials v0.6.7
  [ffc61752] Mustache v1.1.0
  [d8a4904e] MutableArithmetics v1.9.5
  [77ba4419] NaNMath v1.2.0
⌃ [8913a72c] NonlinearSolve v4.34.0
⌃ [be0214bd] NonlinearSolveBase v2.58.2
⌃ [5959db7a] NonlinearSolveFirstOrder v2.11.2
⌃ [9a2c21bd] NonlinearSolveQuasiNewton v1.17.2
  [26075421] NonlinearSolveSpectralMethods v1.9.1
  [54ca160b] ODEInterface v0.5.2
⌃ [09606e27] ODEInterfaceDiffEq v5.5.1
  [6fe1bfb0] OffsetArrays v1.18.0
  [bac558e1] OrderedCollections v2.0.3
⌃ [1dea7af3] OrdinaryDiffEq v7.8.3
  [6ad6398a] OrdinaryDiffEqBDF v2.8.3
⌃ [bbf590c4] OrdinaryDiffEqCore v4.23.1
⌃ [50262376] OrdinaryDiffEqDefault v2.6.3
  [4302a76b] OrdinaryDiffEqDifferentiation v3.16.5
  [5960d6e9] OrdinaryDiffEqFIRK v2.10.1
⌃ [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.13.0
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.9.3
⌃ [b4bd8bb3] OrdinaryDiffEqRosenbrockTableaus v2.4.2
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.11.1
  [b1df2697] OrdinaryDiffEqTsit5 v2.2.1
⌃ [79d7bb75] OrdinaryDiffEqVerner v2.5.3
  [90014a1f] PDMats v0.11.41
⌅ [ace2c81b] PETSc v0.4.14
⌃ [0a65194f] PETScDiffEq v0.16.4
⌅ [69de0a69] Parsers v2.8.11
  [eebad327] PkgVersion v0.3.4
  [ccf2f8ad] PlotThemes v3.3.0
⌅ [995b91a9] PlotUtils v1.5.1
  [91a5bcdd] Plots v1.41.11
⌃ [e409e4f3] PoissonRandom v0.4.16
  [f517fe37] Polyester v0.7.19
  [1d0040c9] PolyesterWeave v0.2.2
  [2dfb63ee] PooledArrays v1.4.3
⌃ [d236fae5] PreallocationTools v1.7.3
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [27ebfcd6] Primes v0.5.7
  [43287f4e] PtrArrays v1.4.0
⌃ [0c0d3e7f] PureKLU v1.8.0
⌃ [1fd47b50] QuadGK v2.11.3
⌃ [a3311ec8] ReactantCore v0.1.28
  [988b38a3] ReadOnlyArrays v0.2.0
  [795d4caa] ReadOnlyDicts v1.0.1
  [3cdcf5f2] RecipesBase v1.4.0
  [01d81517] RecipesPipeline v0.6.12
⌃ [731186ca] RecursiveArrayTools v4.7.0
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
⌃ [ae5879a3] ResettableStacks v1.4.1
  [9fe22ead] RespecializeParams v1.3.1
  [79098fc4] Rmath v0.9.0
⌃ [47965b36] RootedTrees v2.27.1
⌃ [f2b01f46] Roots v3.0.18
⌃ [7e49a35a] RuntimeGeneratedFunctions v0.5.28
⌃ [9dfe8606] SCCNonlinearSolve v1.17.0
  [94e857df] SIMDTypes v0.1.0
⌃ [0bca4576] SciMLBase v3.63.1
⌃ [b3e5b1b7] SciMLBenchmarkTools v1.2.0
⌃ [31c91b34] SciMLBenchmarks v0.2.3
  [19f34311] SciMLJacobianOperators v0.1.21
⌃ [a6db7da4] SciMLLogging v2.1.1
⌃ [c0aeaf25] SciMLOperators v1.30.7
⌃ [431bcebd] SciMLPublic v1.3.1
  [53ae85a6] SciMLStructures v1.10.7
  [7e506255] ScopedValues v1.6.2
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [992d4aef] Showoff v1.1.1
⌃ [727e6d20] SimpleNonlinearSolve v2.15.1
  [699a6c99] SimpleTraits v0.9.6
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
⌃ [a57abbd0] SparseColumnPivotedQR v2.2.1
  [0a514795] SparseMatrixColorings v0.4.30
  [276daf66] SpecialFunctions v2.9.2
⌃ [d9f839d0] SpecializedDeepcopy v0.2.3
  [0c0c59c1] StarAlgebras v0.4.7
⌃ [64909d44] StateSelection v1.11.1
⌃ [aedffcd0] Static v1.4.7
  [0d7ed370] StaticArrayInterface v1.10.0
⌃ [90137ffa] StaticArrays v1.9.26
  [1e83bf80] StaticArraysCore v1.4.5
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
  [2913bbd2] StatsBase v0.34.14
  [4c63d2b9] StatsFuns v2.3.1
  [7792a7ef] StrideArraysCore v0.5.9
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
  [09ab397b] StructArrays v0.7.5
⌃ [c3572dad] Sundials v6.12.11
⌃ [2efcf032] SymbolicIndexingInterface v0.3.58
⌃ [19f23fe9] SymbolicLimits v1.3.3
⌃ [d1185830] SymbolicUtils v4.58.1
⌃ [0c5d862f] Symbolics v7.53.6
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [62fd8b95] TensorCore v0.1.1
⌃ [8ea1fca8] TermInterface v2.0.1
  [8290d209] ThreadingUtilities v0.5.8
  [a759f4b9] TimerOutputs v1.2.3
  [781d530d] TruncatedStacktraces v1.4.0
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
  [b8865327] UnicodePlots v3.9.0
  [41fe7b60] Unzip v0.2.0
  [d30d5f5c] WeakCacheSets v0.1.1
  [44d3d7a6] Weave v0.10.12
  [ddb6d928] YAML v0.4.18
  [6e34b625] Bzip2_jll v1.0.11
  [83423d85] Cairo_jll v1.18.8+1
  [655fdf9c] DASKR_jll v1.0.1+0
  [ee1fde0b] Dbus_jll v1.16.2+0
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
⌃ [0234f1f7] HDF5_jll v2.3.0+0
⌅ [5bee2580] HYPRE64_jll v3.1.0+3
⌅ [0a602bbd] HYPRE_jll v3.1.2+0
  [2e76f6c2] HarfBuzz_jll v100.15002.0+0
  [e33a78d0] Hwloc_jll v2.16.0+0
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
  [83cbd138] Jansson_jll v2.14.1+0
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
  [d00139f3] METIS_jll v5.1.4+1
  [856f044c] MKL_jll v2025.2.0+0
  [b5ada748] MPIABI_jll v1.0.2+0
  [7cb0a576] MPICH_jll v5.0.4+0
  [f1f71cc9] MPItrampoline_jll v5.5.7+0
  [ca64183c] MUMPS_jll v5.9.6+0
  [9237b28f] MicrosoftMPI_jll v10.1.5+0
  [c771fb93] ODEInterface_jll v0.0.2+2
  [e7412a2a] Ogg_jll v1.3.6+0
  [656ef2d0] OpenBLAS32_jll v0.3.34+2
  [fe0851c0] OpenMPI_jll v5.0.14+0
  [efe28fd5] OpenSpecFun_jll v0.5.6+0
  [91d4177d] Opus_jll v1.6.1+0
  [6b5a15aa] P4est_jll v2.8.10+0
  [b247a4be] PARMETIS_jll v4.0.9+0
  [8fa3689e] PETSc_jll v3.25.8+0
  [36c8627f] Pango_jll v1.58.3+0
  [30392449] Pixman_jll v0.46.4+0
  [c0090381] Qt6Base_jll v6.10.2+2
  [629bc702] Qt6Declarative_jll v6.10.2+2
  [ce943373] Qt6ShaderTools_jll v6.10.2+1
  [6de9746b] Qt6Svg_jll v6.10.2+0
  [e99dba38] Qt6Wayland_jll v6.10.2+1
  [f50d1b31] Rmath_jll v0.5.2+0
  [aabda75e] SCALAPACK32_jll v2.2.302+0
  [a8d0f55d] SCOTCH_jll v7.0.11+0
  [fb77eaff] Sundials_jll v7.9.0+0
  [9a1356b0] SuperLU_DIST_jll v9.3.2+0
  [b47fdcd6] TetGen_jll v1.6.3+0
  [5639c1d2] Triangle_jll v1.6.3+2
  [a44049a8] Vulkan_Loader_jll v1.3.243+0
  [a2964d1f] Wayland_jll v1.24.0+0
  [02c8fc9c] XML2_jll v2.15.7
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
  [2b3700d1] aws_c_auth_jll v1.0.1+0
  [70f11efc] aws_c_cal_jll v1.0.0+0
  [73048d1d] aws_c_common_jll v1.0.3+1
  [73a04cd5] aws_c_compression_jll v1.0.0+1
⌅ [3254fc65] aws_c_http_jll v1.0.0+0
⌅ [13c41daa] aws_c_io_jll v1.0.0+0
  [bd1f34fb] aws_c_s3_jll v1.3.1+0
  [1282aa60] aws_c_sdkutils_jll v1.0.0+0
  [b2a88e68] aws_checksums_jll v1.0.1+1
  [c4b69c83] dlfcn_win32_jll v1.4.3
  [35ca27e7] eudev_jll v3.2.14+0
⌅ [214eeab7] fzf_jll v0.61.1+0
  [477f73a3] libaec_jll v1.1.8+0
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
  [9aeb927a] mpif_jll v1.0.1+0
  [009596ad] mtdev_jll v1.1.7+0
  [1317d2d5] oneTBB_jll v2023.1.0+0
  [cddc5d3d] s2n_tls_jll v1.7.12+0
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

