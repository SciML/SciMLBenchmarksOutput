---
author: "Singh Harsh Rahulkumar"
title: "Andrews' Squeezing Mechanism DAE Work-Precision Diagrams"
---


This is a benchmark of Andrews' squeezing mechanism, a classic index-3 DAE
from the IVP Test Set (`andrews.f`). The system models the motion of 7 rigid
bodies connected by joints without friction.

**Mathematical form:** $K \frac{dy}{dt} = \phi(y)$ where
$y = (q, \dot{q}, \ddot{q}, \lambda) \in \mathbb{R}^{27}$ consists of
7 position coordinates, 7 velocities, 7 acceleration-like variables, and
6 Lagrange multipliers.

The underlying constrained mechanical system is:

```math
M(q)\ddot{q} = f(q, \dot{q}) - G^T(q)\lambda, \quad 0 = g(q)
```

We benchmark three formulations of this problem:

1. **Mass-Matrix ODE Form:** $K \cdot dy/dt = \phi(y)$ with
   $K = \textrm{diag}(I_{14}, 0_{13})$, solved with ODE solvers that handle
   singular mass matrices.
2. **DAE Residual Form:** $F(\dot{y}, y, t) = K \cdot \dot{y} - \phi(y) = 0$,
   solved with dedicated DAE solvers (IDA from Sundials).
3. **MTK Index-Reduced ODE:** The full index-3 system defined symbolically with
   position-level constraints, automatically index-reduced by `structural_simplify`.

**Characteristics:**
- 14 differential equations + 13 algebraic equations = 27 total
- Index-3 DAE (position-level constraints)
- Time interval: $t \in [0, 0.03]$
- 7×7 configuration-dependent mass matrix $M(q)$
- 6 holonomic constraints $g(q) = 0$
- The mechanism rotates dramatically: $\beta$ goes from $-0.062$ to $+15.8$ rad

This problem has a special structure exploited by the Fortran RADAU5 code:
$y_i' = y_{i+7}$ for $i = 1,\ldots,14$ (positions track velocities, velocities
track accelerations). The `M1`/`M2` parameters tell RADAU5 about this structure
so it only needs to solve a 13×13 (not 27×27) nonlinear system at each step.

Reference: Giles (1978), Manning (1981); Fortran source from
http://www.dm.uniba.it/~testset/

```julia
using OrdinaryDiffEq, Sundials, DiffEqDevTools, ModelingToolkit, Plots
using OrdinaryDiffEqBDF
using OrdinaryDiffEqRosenbrock
using ODEInterfaceDiffEq, LinearAlgebra
using ModelingToolkit: t_nounits as t, D_nounits as D
```




## Parameters

Physical parameters of the 7-body mechanism (from `andrews.f`):

```julia
# Body masses
const am_m1 = 0.04325;  const am_m2 = 0.00365;  const am_m3 = 0.02373
const am_m4 = 0.00706;  const am_m5 = 0.07050;  const am_m6 = 0.00706
const am_m7 = 0.05498

# Fixed pivot coordinates
const am_xa = -0.06934;  const am_ya = -0.00227
const am_xb = -0.03635;  const am_yb = 0.03273
const am_xc = 0.014;     const am_yc = 0.072

# Spring constant
const am_c0 = 4530.0

# Moments of inertia
const am_i1 = 2.194e-6;  const am_i2 = 4.410e-7;  const am_i3 = 5.255e-6
const am_i4 = 5.667e-7;  const am_i5 = 1.169e-5;  const am_i6 = 5.667e-7
const am_i7 = 1.912e-5

# Link lengths and geometry (d, e, u renamed to avoid Julia conflicts)
const am_d  = 28e-3;     const am_da = 0.0115
const am_e  = 0.02;      const am_ea = 0.01421
const am_rr = 7e-3;      const am_ra = 9.2e-4;    const am_l0 = 0.07785
const am_ss = 35e-3;     const am_sa = 0.01874;   const am_sb = 0.01043
const am_sc = 18e-3;     const am_sd = 0.02
const am_ta = 0.02308;   const am_tb = 9.16e-3
const am_u  = 0.04;      const am_ua = 0.01228;   const am_ub = 4.49e-3
const am_zf = 0.02;      const am_zt = 0.04;      const am_fa = 0.01421
const am_mom = 33e-3
```

```
0.033
```





## Initial Conditions

Consistent initial values from `andrews.f`. Positions $q_0$ satisfy the
constraints $g(q_0) = 0$, with zero initial velocities and consistent
initial accelerations and multipliers.

```julia
y0 = zeros(27)
# Positions q (angles of 7 rigid bodies: β, Θ, γ, Φ, δ, Ω, ε)
y0[1]  = -0.0617138900142764496358948458001
y0[2]  =  0.0
y0[3]  =  0.455279819163070380255912382449
y0[4]  =  0.222668390165885884674473185609
y0[5]  =  0.487364979543842550225598953530
y0[6]  = -0.222668390165885884674473185609
y0[7]  =  1.23054744454982119249735015568
# Velocities dq/dt (all zero)
# y0[8:14] = 0
# Accelerations (algebraic, from M*a = f - G^T*λ at t=0)
y0[15] =  14222.4439199541138705911625887
y0[16] = -10666.8329399655854029433719415
# y0[17:21] = 0
# Lagrange multipliers
y0[22] =  98.5668703962410896057654982170
y0[23] = -6.12268834425566265503114393122
# y0[24:27] = 0

println("Initial positions q₀ = ", y0[1:7])
println("Initial multipliers λ₀ = ", y0[22:27])
```

```
Initial positions q₀ = [-0.06171389001427645, 0.0, 0.45527981916307037, 0.2
2266839016588588, 0.48736497954384256, -0.22266839016588588, 1.230547444549
8212]
Initial multipliers λ₀ = [98.56687039624109, -6.122688344255662, 0.0, 0.0, 
0.0, 0.0]
```





## Reference Solution at t = 0.03

Computed by PSIDE on Cray C90 with double precision (from `andrews.f` `solut`):

```julia
y_ref = zeros(27)
y_ref[1]  =  0.1581077119629904e+2
y_ref[2]  = -0.1575637105984298e+2
y_ref[3]  =  0.4082224013073101e-1
y_ref[4]  = -0.5347301163226948e+0
y_ref[5]  =  0.5244099658805304e+0
y_ref[6]  =  0.5347301163226948e+0
y_ref[7]  =  0.1048080741042263e+1
y_ref[8]  =  0.1139920302151208e+4
y_ref[9]  = -0.1424379294994111e+4
y_ref[10] =  0.1103291221937134e+2
y_ref[11] =  0.1929337464421385e+2
y_ref[12] =  0.5735699284790808e+0
y_ref[13] = -0.1929337464421385e+2
y_ref[14] =  0.3231791658026955e+0
y_ref[15] = -0.2463176316945196e+5
y_ref[16] =  0.5185037701610329e+5
y_ref[17] =  0.3241025686413781e+6
y_ref[18] =  0.5667493645176213e+6
y_ref[19] =  0.1674362929479361e+5
y_ref[20] = -0.5667493645176222e+6
y_ref[21] =  0.9826520791458422e+4
y_ref[22] =  0.1991753333731910e+3
y_ref[23] = -0.2975531228015052e+2
y_ref[24] =  0.2306654119098399e+2
y_ref[25] =  0.3145271365475927e+2
y_ref[26] =  0.2264249232082739e+2
y_ref[27] =  0.1161740700019673e+2
```

```
11.61740700019673
```





## Right-Hand Side

The complete right-hand side $\phi(y)$ for the mass-matrix ODE form $K \cdot dy/dt = \phi(y)$.
The 27 variables decompose into 14 differential and 13 algebraic components.
The special block structure ($y_i' = y_{i+7}$ for $i = 1,\ldots,14$) is
exploited by RADAU5 via the `DIMOFIND1VAR`, `DIMOFIND2VAR`, `DIMOFIND3VAR`
parameters passed through the `radau5()` wrapper.

```julia
function andrews_rhs_full!(du, u, p, t)
    sibe = sin(u[1]); cobe = cos(u[1]); sith = sin(u[2]); cth  = cos(u[2])
    siga = sin(u[3]); coga = cos(u[3]); siph = sin(u[4]); coph = cos(u[4])
    side = sin(u[5]); cde  = cos(u[5]); siom = sin(u[6]); coom = cos(u[6])
    siep = sin(u[7]); coep = cos(u[7])
    sibeth = sin(u[1]+u[2]); cobeth = cos(u[1]+u[2])
    siphde = sin(u[4]+u[5]); cophde = cos(u[4]+u[5])
    siomep = sin(u[6]+u[7]); coomep = cos(u[6]+u[7])
    bep = u[8]; thp = u[9]; php = u[11]; dep = u[12]; omp = u[13]; epp = u[14]

    # 7×7 configuration-dependent mass matrix
    M = zeros(7,7)
    M[1,1] = am_m1*am_ra^2 + am_m2*(am_rr^2 - 2*am_da*am_rr*cth + am_da^2) + am_i1 + am_i2
    M[2,1] = am_m2*(am_da^2 - am_da*am_rr*cth) + am_i2; M[2,2] = am_m2*am_da^2 + am_i2
    M[3,3] = am_m3*(am_sa^2+am_sb^2) + am_i3; M[4,4] = am_m4*(am_e-am_ea)^2 + am_i4
    M[5,4] = am_m4*((am_e-am_ea)^2 + am_zt*(am_e-am_ea)*siph) + am_i4
    M[5,5] = am_m4*(am_zt^2 + 2*am_zt*(am_e-am_ea)*siph + (am_e-am_ea)^2) +
             am_m5*(am_ta^2+am_tb^2) + am_i4 + am_i5
    M[6,6] = am_m6*(am_zf-am_fa)^2 + am_i6
    M[7,6] = am_m6*((am_zf-am_fa)^2 - am_u*(am_zf-am_fa)*siom) + am_i6
    M[7,7] = am_m6*((am_zf-am_fa)^2 - 2*am_u*(am_zf-am_fa)*siom + am_u^2) +
             am_m7*(am_ua^2+am_ub^2) + am_i6 + am_i7
    for j in 2:7, i in 1:j-1; M[i,j] = M[j,i]; end

    # Spring force
    xd = am_sd*coga+am_sc*siga+am_xb; yd = am_sd*siga-am_sc*coga+am_yb
    lang = sqrt((xd-am_xc)^2+(yd-am_yc)^2); force = -am_c0*(lang-am_l0)/lang
    fx = force*(xd-am_xc); fy = force*(yd-am_yc)

    # Force vector
    f = zeros(7)
    f[1] = am_mom - am_m2*am_da*am_rr*thp*(thp+2*bep)*sith
    f[2] = am_m2*am_da*am_rr*bep^2*sith
    f[3] = fx*(am_sc*coga-am_sd*siga) + fy*(am_sd*coga+am_sc*siga)
    f[4] = am_m4*am_zt*(am_e-am_ea)*dep^2*coph
    f[5] = -am_m4*am_zt*(am_e-am_ea)*php*(php+2*dep)*coph
    f[6] = -am_m6*am_u*(am_zf-am_fa)*epp^2*coom
    f[7] = am_m6*am_u*(am_zf-am_fa)*omp*(omp+2*epp)*coom

    # Constraint Jacobian G(q): 6×7
    G = zeros(6,7)
    G[1,1] = -am_rr*sibe+am_d*sibeth; G[1,2] = am_d*sibeth; G[1,3] = -am_ss*coga
    G[2,1] = am_rr*cobe-am_d*cobeth; G[2,2] = -am_d*cobeth; G[2,3] = -am_ss*siga
    G[3,1] = -am_rr*sibe+am_d*sibeth; G[3,2] = am_d*sibeth
    G[3,4] = -am_e*cophde; G[3,5] = -am_e*cophde+am_zt*side
    G[4,1] = am_rr*cobe-am_d*cobeth; G[4,2] = -am_d*cobeth
    G[4,4] = -am_e*siphde; G[4,5] = -am_e*siphde-am_zt*cde
    G[5,1] = -am_rr*sibe+am_d*sibeth; G[5,2] = am_d*sibeth
    G[5,6] = am_zf*siomep; G[5,7] = am_zf*siomep-am_u*coep
    G[6,1] = am_rr*cobe-am_d*cobeth; G[6,2] = -am_d*cobeth
    G[6,6] = -am_zf*coomep; G[6,7] = -am_zf*coomep-am_u*siep

    # Constraints g(q)
    gg = zeros(6)
    gg[1] = am_rr*cobe-am_d*cobeth-am_ss*siga-am_xb
    gg[2] = am_rr*sibe-am_d*sibeth+am_ss*coga-am_yb
    gg[3] = am_rr*cobe-am_d*cobeth-am_e*siphde-am_zt*cde-am_xa
    gg[4] = am_rr*sibe-am_d*sibeth+am_e*cophde-am_zt*side-am_ya
    gg[5] = am_rr*cobe-am_d*cobeth-am_zf*coomep-am_u*siep-am_xa
    gg[6] = am_rr*sibe-am_d*sibeth-am_zf*siomep+am_u*coep-am_ya

    # Assemble: rows 1-14 are dq/dt = v, dv/dt = a
    for i in 1:14; du[i] = u[i+7]; end
    # Rows 15-21: 0 = -f + M*a + G^T*λ
    for i in 1:7
        du[14+i] = -f[i]
        for j in 1:7; du[14+i] += M[i,j]*u[14+j]; end
        for j in 1:6; du[14+i] += G[j,i]*u[21+j]; end
    end
    # Rows 22-27: 0 = g(q)
    for i in 1:6; du[21+i] = gg[i]; end
    nothing
end
```

```
andrews_rhs_full! (generic function with 1 method)
```





## Problem Collection

### Mass-Matrix ODE Formulation

The 27-variable first-order form $K \cdot dy/dt = \phi(y)$ where
$K = \text{diag}(I_{14}, 0_{13})$:

```julia
K_mat = Matrix(Diagonal(vcat(ones(14), zeros(13))))
mmf = ODEFunction(andrews_rhs_full!, mass_matrix = K_mat)
tspan = (0.0, 0.03)
prob_mm = ODEProblem(mmf, y0, tspan)
```

```
ODEProblem with uType Vector{Float64} and tType Float64. In-place: true
Non-trivial mass matrix: true
timespan: (0.0, 0.03)
u0: 27-element Vector{Float64}:
 -0.06171389001427645
  0.0
  0.45527981916307037
  0.22266839016588588
  0.48736497954384256
 -0.22266839016588588
  1.2305474445498212
  0.0
  0.0
  0.0
  ⋮
  0.0
  0.0
  0.0
 98.56687039624109
 -6.122688344255662
  0.0
  0.0
  0.0
  0.0
```





### DAE Residual Formulation

The same system as $F(\dot{y}, y, t) = K \cdot \dot{y} - \phi(y) = 0$:

```julia
function andrews_dae!(res, du, u, p, t)
    f = similar(u)
    andrews_rhs_full!(f, u, p, t)
    res .= K_mat * du - f
    nothing
end

du0 = zeros(27)
du0[1:7]  .= y0[8:14]    # d(positions)/dt = velocities (all zero)
du0[8:14] .= y0[15:21]   # d(velocities)/dt = accelerations
differential_vars = [trues(14); falses(13)]
prob_dae = DAEProblem(andrews_dae!, du0, y0, tspan,
                      differential_vars = differential_vars)

# Verify DAE consistency at initial conditions
f_check = similar(y0)
andrews_rhs_full!(f_check, y0, nothing, 0.0)
println("DAE residual norm at IC: ", norm(K_mat * du0 - f_check))
```

```
DAE residual norm at IC: 2.3870227603277585e-15
```





### MTK Index-Reduced Formulation

ModelingToolkit can automatically reduce the DAE index via `structural_simplify`.
We define the full system symbolically — 7 kinematic equations (positions track
velocities), 7 dynamics equations (with configuration-dependent mass matrix),
and 6 position-level holonomic constraints — for a total of 20 equations with
20 unknowns (7 positions, 7 velocities, 6 multipliers).

The mechanism has one degree of freedom, so after index reduction only one
angle and its velocity remain differential states. Only those two get initial
conditions (β and β̇, the driven crank angle); the other angles, velocities and
the multipliers are guesses, solved by initialization from the constraints and
their derivatives. Fixing them as well would make the initialization system
overdetermined. The `state_priority` metadata on β and β̇ selects them as the
differential states, for the reason shown below.

```julia
@variables begin
    p1(t), [guess = y0[1], state_priority = 10]  # β
    p2(t), [guess = y0[2]]  # Θ
    p3(t), [guess = y0[3]]  # γ
    p4(t), [guess = y0[4]]  # Φ
    p5(t), [guess = y0[5]]  # δ
    p6(t), [guess = y0[6]]  # Ω
    p7(t), [guess = y0[7]]  # ε
    w1(t), [guess = 0.0, state_priority = 10]  # dβ/dt
    w2(t), [guess = 0.0]  # dΘ/dt
    w3(t), [guess = 0.0]  # dγ/dt
    w4(t), [guess = 0.0]  # dΦ/dt
    w5(t), [guess = 0.0]  # dδ/dt
    w6(t), [guess = 0.0]  # dΩ/dt
    w7(t), [guess = 0.0]  # dε/dt
    lm1(t), [guess = y0[22]]
    lm2(t), [guess = y0[23]]
    lm3(t), [guess = 0.0]
    lm4(t), [guess = 0.0]
    lm5(t), [guess = 0.0]
    lm6(t), [guess = 0.0]
end

# Symbolic compound angles
s12 = sin(p1 + p2);  c12 = cos(p1 + p2)
s45 = sin(p4 + p5);  c45 = cos(p4 + p5)
s67 = sin(p6 + p7);  c67 = cos(p6 + p7)

# 7×7 mass matrix M(q) entries (symmetric, block-sparse)
mm11_s = am_m1*am_ra^2 + am_m2*(am_rr^2 - 2*am_da*am_rr*cos(p2) + am_da^2) + am_i1 + am_i2
mm21_s = am_m2*(am_da^2 - am_da*am_rr*cos(p2)) + am_i2
mm22_s = am_m2*am_da^2 + am_i2
mm33_s = am_m3*(am_sa^2 + am_sb^2) + am_i3
mm44_s = am_m4*(am_e - am_ea)^2 + am_i4
mm54_s = am_m4*((am_e - am_ea)^2 + am_zt*(am_e - am_ea)*sin(p4)) + am_i4
mm55_s = am_m4*(am_zt^2 + 2*am_zt*(am_e - am_ea)*sin(p4) + (am_e - am_ea)^2) +
         am_m5*(am_ta^2 + am_tb^2) + am_i4 + am_i5
mm66_s = am_m6*(am_zf - am_fa)^2 + am_i6
mm76_s = am_m6*((am_zf - am_fa)^2 - am_u*(am_zf - am_fa)*sin(p6)) + am_i6
mm77_s = am_m6*((am_zf - am_fa)^2 - 2*am_u*(am_zf - am_fa)*sin(p6) + am_u^2) +
         am_m7*(am_ua^2 + am_ub^2) + am_i6 + am_i7

# M(q) × D(v) — configuration-dependent mass matrix × acceleration vector
Mdv = [
    mm11_s*D(w1) + mm21_s*D(w2),
    mm21_s*D(w1) + mm22_s*D(w2),
    mm33_s*D(w3),
    mm44_s*D(w4) + mm54_s*D(w5),
    mm54_s*D(w4) + mm55_s*D(w5),
    mm66_s*D(w6) + mm76_s*D(w7),
    mm76_s*D(w6) + mm77_s*D(w7),
]

# Spring force (depends only on γ = p3)
xd_s = am_sd*cos(p3) + am_sc*sin(p3) + am_xb
yd_s = am_sd*sin(p3) - am_sc*cos(p3) + am_yb
lang_s = sqrt((xd_s - am_xc)^2 + (yd_s - am_yc)^2)
force_s = -am_c0 * (lang_s - am_l0) / lang_s
fx_s = force_s * (xd_s - am_xc)
fy_s = force_s * (yd_s - am_yc)

# Force vector f(q, dq/dt)
F_s = [
    am_mom - am_m2*am_da*am_rr*w2*(w2 + 2*w1)*sin(p2),
    am_m2*am_da*am_rr*w1^2*sin(p2),
    fx_s*(am_sc*cos(p3) - am_sd*sin(p3)) + fy_s*(am_sd*cos(p3) + am_sc*sin(p3)),
    am_m4*am_zt*(am_e - am_ea)*w5^2*cos(p4),
    -am_m4*am_zt*(am_e - am_ea)*w4*(w4 + 2*w5)*cos(p4),
    -am_m6*am_u*(am_zf - am_fa)*w7^2*cos(p6),
    am_m6*am_u*(am_zf - am_fa)*w6*(w6 + 2*w7)*cos(p6),
]

# Constraint Jacobian G(q): 6×7 — nonzero entries only
gp11_s = -am_rr*sin(p1) + am_d*s12;  gp12_s =  am_d*s12;  gp13_s = -am_ss*cos(p3)
gp21_s =  am_rr*cos(p1) - am_d*c12;  gp22_s = -am_d*c12;  gp23_s = -am_ss*sin(p3)
gp31_s = -am_rr*sin(p1) + am_d*s12;  gp32_s =  am_d*s12
gp34_s = -am_e*c45;  gp35_s = -am_e*c45 + am_zt*sin(p5)
gp41_s =  am_rr*cos(p1) - am_d*c12;  gp42_s = -am_d*c12
gp44_s = -am_e*s45;  gp45_s = -am_e*s45 - am_zt*cos(p5)
gp51_s = -am_rr*sin(p1) + am_d*s12;  gp52_s =  am_d*s12
gp56_s =  am_zf*s67;  gp57_s = am_zf*s67 - am_u*cos(p7)
gp61_s =  am_rr*cos(p1) - am_d*c12;  gp62_s = -am_d*c12
gp66_s = -am_zf*c67;  gp67_s = -am_zf*c67 - am_u*sin(p7)

# G^T × λ for each DOF
GTlam = [
    gp11_s*lm1 + gp21_s*lm2 + gp31_s*lm3 + gp41_s*lm4 + gp51_s*lm5 + gp61_s*lm6,
    gp12_s*lm1 + gp22_s*lm2 + gp32_s*lm3 + gp42_s*lm4 + gp52_s*lm5 + gp62_s*lm6,
    gp13_s*lm1 + gp23_s*lm2,
    gp34_s*lm3 + gp44_s*lm4,
    gp35_s*lm3 + gp45_s*lm4,
    gp56_s*lm5 + gp66_s*lm6,
    gp57_s*lm5 + gp67_s*lm6,
]

# 6 position constraints g(q) = 0
g_cons = [
    am_rr*cos(p1) - am_d*c12 - am_ss*sin(p3) - am_xb,
    am_rr*sin(p1) - am_d*s12 + am_ss*cos(p3) - am_yb,
    am_rr*cos(p1) - am_d*c12 - am_e*s45 - am_zt*cos(p5) - am_xa,
    am_rr*sin(p1) - am_d*s12 + am_e*c45 - am_zt*sin(p5) - am_ya,
    am_rr*cos(p1) - am_d*c12 - am_zf*c67 - am_u*sin(p7) - am_xa,
    am_rr*sin(p1) - am_d*s12 - am_zf*s67 + am_u*cos(p7) - am_ya,
]

# Assemble 20 equations: 7 kinematic + 7 dynamics + 6 constraints
pvec = [p1, p2, p3, p4, p5, p6, p7]
wvec = [w1, w2, w3, w4, w5, w6, w7]
eqs = vcat(
    [D(pvec[i]) ~ wvec[i] for i in 1:7],
    [Mdv[i] ~ F_s[i] - GTlam[i] for i in 1:7],
    [0 ~ g_cons[i] for i in 1:6],
)

@mtkbuild sys = ODESystem(eqs, t)
prob_mtk = ODEProblem(sys, [p1 => y0[1], w1 => 0.0], tspan)
println("MTK index-reduced: $(length(ModelingToolkit.unknowns(sys))) states ",
        "(from 20 original)")
println("Unknowns: ", ModelingToolkit.unknowns(sys))
println("Differential states: ",
        [eq.lhs for eq in equations(sys) if ModelingToolkit.isdiffeq(eq)])
```

```
MTK index-reduced: 25 states (from 20 original)
Unknowns: SymbolicUtils.BasicSymbolicImpl.var"typeof(BasicSymbolicImpl)"{Sy
mbolicUtils.SymReal}[w1(t), p1(t), p2(t), p3(t), p6(t), p7(t), p4(t), p5(t)
, p2ˍt(t), p3ˍt(t), p6ˍt(t), p7ˍt(t), p4ˍt(t), p5ˍt(t), lm1(t), lm2(t), lm3
(t), lm4(t), lm5(t), lm6(t), p1ˍtt(t), p4ˍtt(t), p5ˍtt(t), p6ˍtt(t), p7ˍtt(
t)]
Differential states: SymbolicUtils.BasicSymbolicImpl.var"typeof(BasicSymbol
icImpl)"{SymbolicUtils.SymReal}[Differential(t, 1)(w1(t)), Differential(t, 
1)(p1(t))]
```





With a single degree of freedom, the constraints are solved for six of the
angles given the seventh. The Jacobian of those six with respect to the
constraints must be nonsingular. At $t = 0$, where $\Theta = 0$, the β and Θ
columns of $\partial g / \partial q$ are parallel, so every choice that keeps both
β and Θ among the solved angles is singular at the initial time:

```julia
G_sym = Symbolics.jacobian(g_cons, pvec)
G_fun = Symbolics.build_function(G_sym, pvec; expression = Val(false))[1]
G0 = G_fun(y0[1:7])
for j in 1:7
    println("q$j as the free angle: cond(∂g/∂q of the other six) at t = 0 = ",
            cond(G0[:, setdiff(1:7, j)]))
end
```

```
q1 as the free angle: cond(∂g/∂q of the other six) at t = 0 = 4.65080189767
0952
q2 as the free angle: cond(∂g/∂q of the other six) at t = 0 = 4.40353501296
0176
q3 as the free angle: cond(∂g/∂q of the other six) at t = 0 = 1.43218212847
9717e16
q4 as the free angle: cond(∂g/∂q of the other six) at t = 0 = 1.26646838079
79258e17
q5 as the free angle: cond(∂g/∂q of the other six) at t = 0 = 4.97805580240
3594e17
q6 as the free angle: cond(∂g/∂q of the other six) at t = 0 = 1.66986862645
18976e17
q7 as the free angle: cond(∂g/∂q of the other six) at t = 0 = 2.11263024479
40028e16
```





Left to itself, index reduction picks ε and ε̇ as the differential states, for
which this matrix is singular at $t = 0$, and every solver fails at the first
step. With β (or Θ) as the free angle the matrix is well-conditioned. The 25
unknowns of the reduced system are β and β̇ (differential) and 23 algebraic
variables: the other six angles, six first and five second derivatives of the
angles (dummy derivatives introduced by the index reduction), and the six
multipliers. The remaining velocities and accelerations are observed variables.


## Reference Solution

High-accuracy reference computed using RADAU5 with Hessenberg index hints
`(14, 7, 6)` and an initial step-size hint `dt=1e-6` (mapped to Fortran
`INITIALSS`). The tightest reliable tolerance for the DiffEq wrapper on this
index-3 problem is `3e-8`.

```julia
const radau5_alg = radau5(DIMOFIND1VAR=14, DIMOFIND2VAR=7, DIMOFIND3VAR=6)

ref_sol = solve(prob_mm, radau5_alg; abstol=3e-8, reltol=3e-8, dt=1e-6,
                maxiters=Int(1e6))
println("Reference retcode: ", ref_sol.retcode)
println("NaN in reference? ", any(isnan, ref_sol.u[end]))
```

```
Reference retcode: Success
NaN in reference? false
```





The MTK index-reduced system has a different set of unknowns, so it gets its
own reference, solved with Rodas5P at `1e-11`:

```julia
mtk_ref = solve(prob_mtk, Rodas5P(); abstol = 1e-11, reltol = 1e-11)
println("MTK reference retcode: ", mtk_ref.retcode, ", t_final = ", mtk_ref.t[end])
```

```
MTK reference retcode: Success, t_final = 0.03
```



```julia
probs = [prob_mm, prob_dae, prob_mtk]
refs  = [ref_sol, ref_sol, mtk_ref];
```




## Solution Plots

```julia
plot(ref_sol; idxs=[1,2,3,4,5,6,7],
     label=["q₁ (β)" "q₂ (Θ)" "q₃ (γ)" "q₄ (Φ)" "q₅ (δ)" "q₆ (Ω)" "q₇ (ε)"],
     title="Andrews' Mechanism: Position Angles",
     xlabel="t", ylabel="angle (rad)",
     layout=(4,2), size=(800,800), lw=1.5)
```

![](figures/andrews_mechanism_13_1.png)

```julia
plot(ref_sol; idxs=[8,9,10,11,12,13,14],
     label=["v₁" "v₂" "v₃" "v₄" "v₅" "v₆" "v₇"],
     title="Andrews' Mechanism: Velocities",
     xlabel="t", ylabel="angular velocity",
     layout=(4,2), size=(800,800), lw=1.5)
```

![](figures/andrews_mechanism_14_1.png)

```julia
plot(ref_sol; idxs=[22,23,24,25,26,27],
     label=["λ₁" "λ₂" "λ₃" "λ₄" "λ₅" "λ₆"],
     title="Andrews' Mechanism: Lagrange Multipliers",
     xlabel="t", ylabel="λ",
     layout=(3,2), size=(800,600), lw=1.5)
```

![](figures/andrews_mechanism_15_1.png)



## Verification against PSIDE Reference

```julia
names_ref = ["q₁(β)", "q₂(Θ)", "q₃(γ)", "q₄(Φ)", "q₅(δ)", "q₆(Ω)", "q₇(ε)"]
xs = ref_sol.u[end]
println("=== Verification at t = 0.03 (positions) ===")
println("Variable    | PSIDE Reference         | RADAU5 Solution         | Rel Error")
println("-"^85)
for i in 1:7
    ref_val = y_ref[i]
    our_val = xs[i]
    relerr = abs(ref_val) > 0 ? abs((our_val - ref_val) / ref_val) : abs(our_val)
    status = relerr < 1e-6 ? "✓" : (relerr < 1e-3 ? "~" : "✗")
    println("$(rpad(names_ref[i], 12))| $(lpad(string(ref_val), 24)) | $(lpad(string(round(our_val, sigdigits=15)), 24)) | $(round(relerr, sigdigits=3)) $status")
end
```

```
=== Verification at t = 0.03 (positions) ===
Variable    | PSIDE Reference         | RADAU5 Solution         | Rel Error
---------------------------------------------------------------------------
----------
q₁(β)       |        15.81077119629904 |         15.8107711215518 | 4.73e-9
 ✓
q₂(Θ)       |       -15.75637105984298 |        -15.7563709664431 | 5.93e-9
 ✓
q₃(γ)       |      0.04082224013073101 |        0.040822239407278 | 1.77e-8
 ✓
q₄(Φ)       |      -0.5347301163226948 |       -0.534730117587806 | 2.37e-9
 ✓
q₅(δ)       |       0.5244099658805303 |         0.52440996584292 | 7.17e-1
1 ✓
q₆(Ω)       |       0.5347301163226948 |        0.534730117587805 | 2.37e-9
 ✓
q₇(ε)       |        1.048080741042263 |         1.04808074102107 | 2.02e-1
1 ✓
```





## Constraint Satisfaction

The 6 position constraints $g(q) = 0$ must be satisfied throughout the
integration. We check their violation at the final time and along the
full trajectory:

```julia
function eval_constraints(q)
    sibe = sin(q[1]); cobe = cos(q[1])
    sibeth = sin(q[1] + q[2]); cobeth = cos(q[1] + q[2])
    siga = sin(q[3]); coga = cos(q[3])
    siphde = sin(q[4] + q[5]); cophde = cos(q[4] + q[5])
    side = sin(q[5]); cde = cos(q[5])
    siomep = sin(q[6] + q[7]); coomep = cos(q[6] + q[7])
    siep = sin(q[7]); coep = cos(q[7])
    return [
        am_rr*cobe - am_d*cobeth - am_ss*siga - am_xb,
        am_rr*sibe - am_d*sibeth + am_ss*coga - am_yb,
        am_rr*cobe - am_d*cobeth - am_e*siphde - am_zt*cde - am_xa,
        am_rr*sibe - am_d*sibeth + am_e*cophde - am_zt*side - am_ya,
        am_rr*cobe - am_d*cobeth - am_zf*coomep - am_u*siep - am_xa,
        am_rr*sibe - am_d*sibeth - am_zf*siomep + am_u*coep - am_ya,
    ]
end

g_final = eval_constraints(xs[1:7])
println("Position constraints at t = 0.03:")
for i in 1:6
    println("  g[$i] = $(g_final[i])")
end
println("Max |g|: $(maximum(abs, g_final))")
```

```
Position constraints at t = 0.03:
  g[1] = 6.938893903907228e-18
  g[2] = -4.163336342344337e-17
  g[3] = 1.3877787807814457e-17
  g[4] = -4.2934406030425976e-17
  g[5] = 1.3877787807814457e-17
  g[6] = -3.599551212651875e-17
Max |g|: 4.2934406030425976e-17
```



```julia
max_g = [maximum(abs, eval_constraints(u[1:7])) for u in ref_sol.u]
plot(ref_sol.t, max_g, yscale = :log10,
    title = "Constraint Violation Along Trajectory",
    xlabel = "t", ylabel = "max|g(q)|",
    lw = 2, legend = false, ylims = (1e-16, 1e-6))
```

![](figures/andrews_mechanism_18_1.png)



## Solver Performance on Each Formulation

Andrews' squeezing mechanism is an index-3 DAE, significantly harder than
the index-1 or index-2 systems encountered in most SciMLBenchmarks. We test
each formulation with standard solvers to demonstrate this challenge.

### Mass-Matrix ODE Form

The singular mass matrix $K = \text{diag}(I_{14}, 0_{13})$ creates difficulties
for standard implicit methods. Without DIMOFIND index hints, solvers cannot
exploit the Hessenberg structure. In the latest run, Rodas5P, FBDF and
NordsieckBDF all stop with `MaxIters`, and the Fortran RADAU/RADAU5 codes stop
at $t = 0$ with a repeatedly singular iteration matrix.

```julia
println("=== Mass-Matrix ODE Form ===")
for (name, alg) in [("Rodas5P(autodiff=AutoFiniteDiff())", Rodas5P(autodiff = AutoFiniteDiff())),
                     ("FBDF(autodiff=AutoFiniteDiff())",    FBDF(autodiff = AutoFiniteDiff())), ("NordsieckBDF(autodiff=AutoFiniteDiff())",    NordsieckBDF(autodiff = AutoFiniteDiff())),
                     ("radau()",                 radau()),
                     ("radau5()",                radau5())]
    print("  $name: ")
    try
        sol = solve(prob_mm, alg, reltol = 1e-6, abstol = 1e-6, maxiters = 100000)
        has_nan = any(isnan, sol.u[end])
        println("retcode = $(sol.retcode), NaN = $has_nan")
    catch e
        println("failed ($(typeof(e)))")
    end
end
```

```
=== Mass-Matrix ODE Form ===
  Rodas5P(autodiff=AutoFiniteDiff()): retcode = MaxIters, NaN = false
  FBDF(autodiff=AutoFiniteDiff()): retcode = MaxIters, NaN = false
  NordsieckBDF(autodiff=AutoFiniteDiff()): retcode = MaxIters, NaN = false
  radau(): retcode = Success, NaN = true
  radau5(): retcode = Success, NaN = true
```





### DAE Residual Form

IDA (Sundials) is designed for index-1 DAEs and cannot handle the index-3
structure of Andrews' mechanism:

```julia
println("\n=== DAE Residual Form ===")
print("  IDA: ")
try
    sol_dae = solve(prob_dae, IDA(), reltol = 1e-6, abstol = 1e-6)
    println("retcode = $(sol_dae.retcode), t_final = $(sol_dae.t[end])")
catch e
    println("failed ($(typeof(e)))")
end

print("  IDA (init_all=false): ")
try
    sol_dae2 = solve(prob_dae, IDA(init_all = false), reltol = 1e-6, abstol = 1e-6)
    println("retcode = $(sol_dae2.retcode), t_final = $(sol_dae2.t[end])")
catch e
    println("failed ($(typeof(e)))")
end
```

```
=== DAE Residual Form ===
  IDA: retcode = ConvergenceFailure, t_final = 0.0
  IDA (init_all=false): retcode = ConvergenceFailure, t_final = 0.0
```





### MTK Index-Reduced Form

With β as the free angle, the matrix the constraints are solved with stays
well-conditioned along the whole reference trajectory:

```julia
conds = [cond(G_fun(u[1:7])[:, 2:7]) for u in ref_sol.u]
println("cond(∂g/∂(q₂..q₇)) along the reference: min = $(minimum(conds)), max = $(maximum(conds))")
```

```
cond(∂g/∂(q₂..q₇)) along the reference: min = 3.367141010935301, max = 4.99
4738485141602
```





Each solver is run on the reduced system and its final positions and
multipliers are compared with the PSIDE reference values:

```julia
println("\n=== MTK Index-Reduced Form ===")
qvars = [p1, p2, p3, p4, p5, p6, p7]
lvars = [lm1, lm2, lm3, lm4, lm5, lm6]
for (name, alg) in [("Rodas5P", Rodas5P()),
                     ("FBDF",    FBDF()), ("NordsieckBDF",    NordsieckBDF()),
                     ("Rodas4P", Rodas4P())]
    print("  $name: ")
    try
        sol_mtk = solve(prob_mtk, alg, reltol = 1e-6, abstol = 1e-6, maxiters = 100000)
        print("retcode = $(sol_mtk.retcode), t_final = $(sol_mtk.t[end])")
        if sol_mtk.retcode == ReturnCode.Success
            q_err = maximum(abs.((sol_mtk[qvars][end] .- y_ref[1:7]) ./ y_ref[1:7]))
            λ_err = maximum(abs.((sol_mtk[lvars][end] .- y_ref[22:27]) ./ y_ref[22:27]))
            print(", max rel. error: positions $(round(q_err, sigdigits = 3)), multipliers $(round(λ_err, sigdigits = 3))")
        end
        println()
    catch e
        println("failed ($(typeof(e)))")
    end
end
```

```
=== MTK Index-Reduced Form ===
  Rodas5P: retcode = Success, t_final = 0.03, max rel. error: positions 1.7
8e-8, multipliers 1.08e-6
  FBDF: retcode = Success, t_final = 0.03, max rel. error: positions 2.69e-
7, multipliers 4.21e-6
  NordsieckBDF: retcode = Success, t_final = 0.03, max rel. error: position
s 3.96e-6, multipliers 4.38e-5
  Rodas4P: retcode = Success, t_final = 0.03, max rel. error: positions 1.9
6e-8, multipliers 1.06e-6
```





## Work-Precision Diagrams

We use `WorkPrecisionSet` from DiffEqDevTools to benchmark RADAU5 with
Hessenberg index hints on the mass-matrix ODE formulation, and Rosenbrock and
BDF methods on the MTK index-reduced system. Each formulation's errors are
measured against its own reference.

The `dt=1e-6` initial step-size hint is required — without it, the Fortran
RADAU5 code fails at certain tolerance levels on this stiff index-3 system.

```julia
abstols = [3e-5, 1e-5, 3e-6, 3e-7, 1e-7]
reltols = [3e-5, 1e-5, 3e-6, 3e-7, 1e-7]

setups = [Dict(:prob_choice => 1, :alg => radau5_alg),
          Dict(:prob_choice => 3, :alg => Rodas5P()),
          Dict(:prob_choice => 3, :alg => Rodas4P()),
          Dict(:prob_choice => 3, :alg => FBDF()),
          Dict(:prob_choice => 3, :alg => NordsieckBDF())]
labels = ["RADAU5 (mass matrix)", "Rodas5P (MTK)", "Rodas4P (MTK)",
          "FBDF (MTK)", "NordsieckBDF (MTK)"]

wp = WorkPrecisionSet(probs, abstols, reltols, setups;
    names = labels, save_everystep = false, appxsol = refs,
    maxiters = Int(1e5), numruns = 3, dt = 1e-6)
plot(wp; title = "Andrews' Mechanism WPD")
```

![](figures/andrews_mechanism_23_1.png)



In the latest run the MTK solvers take roughly 5–85 ms per solve and RADAU5 on
the mass-matrix form 55–210 ms. Rodas5P and Rodas4P reduce their error steadily
with tolerance, down to about `1e-4`; FBDF and NordsieckBDF do not at the
loosest tolerances. RADAU5's final-point errors stay between about 1 and 300,
because they include the accelerations and multipliers (of order `1e5`) and are
measured against a reference solved at only `3e-8`. The two sets of errors
cover different variables and use different references, so only the timings
compare directly.

## Conclusion

Andrews' squeezing mechanism is one of the most challenging standard DAE
benchmarks. This index-3 problem reveals fundamental solver limitations:

- **Mass-matrix ODE:** Standard implicit solvers (Rosenbrock, BDF) do not reach
  the final time (`MaxIters`), and RADAU/RADAU5 without index hints fail at
  $t = 0$ with a repeatedly singular iteration matrix.
- **DAE residual:** IDA (Sundials) cannot handle index-3 DAEs (designed for
  index-1 only).
- **MTK index-reduced:** with initial conditions only on β and β̇ and those two
  selected as the differential states, Rodas5P, Rodas4P, FBDF and NordsieckBDF
  all reach $t = 0.03$ at `1e-6`, matching the PSIDE positions to relative
  errors between about `2e-8` (Rodas) and `7e-6` (NordsieckBDF). The state
  selection matters: with ε as the free angle, which index reduction picks
  without `state_priority`, the reduced system is singular at $t = 0$.
- **RADAU5 with DIMOFIND:** the only approach tested here that succeeds on the
  unreduced index-3 form; it matches the PSIDE reference positions to relative
  errors below `2e-8`. The Hessenberg index dimensions `(14, 7, 6)` are essential
  for correct error estimation and step size control on this index-3 system.


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/DAE","andrews_mechanism.jmd")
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
  [165a45c3] DASKR v3.2.3
⌃ [e993076c] DASSL v3.2.1
  [f3b72e0c] DiffEqDevTools v5.0.0
⌃ [961ee093] ModelingToolkit v11.49.0
⌃ [09606e27] ODEInterfaceDiffEq v5.5.1
⌃ [1dea7af3] OrdinaryDiffEq v7.8.3
⌃ [6ad6398a] OrdinaryDiffEqBDF v2.7.1
  [5960d6e9] OrdinaryDiffEqFIRK v2.10.1
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.9.3
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.11.1
  [0a65194f] PETScDiffEq v0.16.4
  [91a5bcdd] Plots v1.41.11
⌃ [731186ca] RecursiveArrayTools v4.7.0
  [31c91b34] SciMLBenchmarks v0.2.3
⌃ [a6db7da4] SciMLLogging v2.1.1
⌃ [90137ffa] StaticArrays v1.9.26
  [10745b16] Statistics v1.11.5
⌃ [c3572dad] Sundials v6.12.0
⌃ [2efcf032] SymbolicIndexingInterface v0.3.58
⌃ [0c5d862f] Symbolics v7.53.6
Info Packages marked with ⌃ have new versions available and may be upgradable.
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/DAE/Manifest.toml`
  [47edcb42] ADTypes v1.25.1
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
  [b2a6c25c] BinaryHeaps v1.1.0
⌃ [caf10ac8] BipartiteGraphs v0.1.16
  [62783981] BitTwiddlingConvenienceFunctions v0.1.6
  [8e7c35d0] BlockArrays v1.11.0
⌃ [70df07ce] BracketingNonlinearSolve v1.15.1
  [fa961155] CEnum v1.0.0
  [2a0fbf3d] CPUSummary v0.2.7
  [fb6a15b2] CloseOpenIntervals v0.1.13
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
⌃ [2569d6c7] ConcreteStructs v0.2.9
  [187b0558] ConstructionBase v1.6.1
  [d38c429a] Contour v0.6.3
  [adafc99b] CpuId v0.3.3
  [a8cc5b0e] Crayons v4.2.0
  [165a45c3] DASKR v3.2.3
⌃ [e993076c] DASSL v3.2.1
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [8bb1440f] DelimitedFiles v1.9.1
⌃ [2b5f629d] DiffEqBase v7.23.3
⌃ [459566f4] DiffEqCallbacks v4.20.1
  [f3b72e0c] DiffEqDevTools v5.0.0
  [77a26b50] DiffEqNoiseProcess v5.36.7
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
  [7034ab61] FastBroadcast v2.0.0
  [9aa1b823] FastClosures v0.3.2
  [442a2c76] FastGaussQuadrature v1.3.0
  [a4df4552] FastPower v1.5.3
  [1a297f60] FillArrays v1.19.0
  [64ca27bc] FindFirstFunctions v3.4.2
  [6a86dc24] FiniteDiff v2.33.1
  [53c48c17] FixedPointNumbers v0.9.4
  [1fa38f19] Format v1.3.7
  [f6369f11] ForwardDiff v1.5.1
  [a85aefff] FunctionMaps v0.1.2
  [069b7b12] FunctionWrappers v1.1.3
  [77dc65aa] FunctionWrappersWrappers v1.13.1
  [46192b85] GPUArraysCore v0.2.2
  [28b8d3ca] GR v0.73.30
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
  [21706172] LazyJLLWrappers v1.2.7
⌃ [87fe0de2] LineSearch v0.1.22
⌃ [7ed4a6bd] LinearSolve v5.23.0
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [da04e1cc] MPI v0.20.29
  [3da0fdf6] MPIPreferences v0.1.12
  [1914dd2f] MacroTools v0.5.17
  [d125e4d3] ManualMemory v0.1.8
  [299715c1] MarchingCubes v0.1.11
  [a3da1e36] MatchMaker v1.3.3
  [bb5d69b7] MaybeInplace v0.1.9
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
⌃ [961ee093] ModelingToolkit v11.49.0
⌃ [7771a370] ModelingToolkitBase v1.85.2
  [6bb917b9] ModelingToolkitTearing v1.20.10
  [2e0e35c7] Moshi v0.3.13
  [46d2c3a1] MuladdMacro v0.2.8
  [102ac46a] MultivariatePolynomials v0.6.7
  [ffc61752] Mustache v1.1.0
  [d8a4904e] MutableArithmetics v1.9.5
  [77ba4419] NaNMath v1.2.0
⌃ [8913a72c] NonlinearSolve v4.34.0
⌃ [be0214bd] NonlinearSolveBase v2.58.2
⌃ [5959db7a] NonlinearSolveFirstOrder v2.11.2
  [9a2c21bd] NonlinearSolveQuasiNewton v1.17.2
  [26075421] NonlinearSolveSpectralMethods v1.9.1
  [54ca160b] ODEInterface v0.5.2
⌃ [09606e27] ODEInterfaceDiffEq v5.5.1
  [6fe1bfb0] OffsetArrays v1.18.0
  [bac558e1] OrderedCollections v2.0.3
⌃ [1dea7af3] OrdinaryDiffEq v7.8.3
⌃ [6ad6398a] OrdinaryDiffEqBDF v2.7.1
⌃ [bbf590c4] OrdinaryDiffEqCore v4.23.1
⌃ [50262376] OrdinaryDiffEqDefault v2.6.3
⌃ [4302a76b] OrdinaryDiffEqDifferentiation v3.16.2
  [5960d6e9] OrdinaryDiffEqFIRK v2.10.1
⌃ [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.13.0
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.9.3
  [b4bd8bb3] OrdinaryDiffEqRosenbrockTableaus v2.4.2
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.11.1
  [b1df2697] OrdinaryDiffEqTsit5 v2.2.1
⌃ [79d7bb75] OrdinaryDiffEqVerner v2.5.3
  [90014a1f] PDMats v0.11.41
⌅ [ace2c81b] PETSc v0.4.14
  [0a65194f] PETScDiffEq v0.16.4
⌅ [69de0a69] Parsers v2.8.11
  [eebad327] PkgVersion v0.3.4
  [ccf2f8ad] PlotThemes v3.3.0
⌃ [995b91a9] PlotUtils v1.5.1
  [91a5bcdd] Plots v1.41.11
  [e409e4f3] PoissonRandom v0.4.16
  [f517fe37] Polyester v0.7.19
  [1d0040c9] PolyesterWeave v0.2.2
  [2dfb63ee] PooledArrays v1.4.3
  [d236fae5] PreallocationTools v1.7.3
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [27ebfcd6] Primes v0.5.7
  [43287f4e] PtrArrays v1.4.0
  [0c0d3e7f] PureKLU v1.8.0
  [1fd47b50] QuadGK v2.11.3
  [a3311ec8] ReactantCore v0.1.28
  [988b38a3] ReadOnlyArrays v0.2.0
  [795d4caa] ReadOnlyDicts v1.0.1
  [3cdcf5f2] RecipesBase v1.4.0
  [01d81517] RecipesPipeline v0.6.12
⌃ [731186ca] RecursiveArrayTools v4.7.0
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
  [ae5879a3] ResettableStacks v1.4.1
  [9fe22ead] RespecializeParams v1.3.1
  [79098fc4] Rmath v0.9.0
⌃ [47965b36] RootedTrees v2.27.1
  [f2b01f46] Roots v3.0.18
  [7e49a35a] RuntimeGeneratedFunctions v0.5.28
⌃ [9dfe8606] SCCNonlinearSolve v1.17.0
  [94e857df] SIMDTypes v0.1.0
⌃ [0bca4576] SciMLBase v3.63.1
  [b3e5b1b7] SciMLBenchmarkTools v1.2.0
  [31c91b34] SciMLBenchmarks v0.2.3
  [19f34311] SciMLJacobianOperators v0.1.21
⌃ [a6db7da4] SciMLLogging v2.1.1
⌃ [c0aeaf25] SciMLOperators v1.30.7
  [431bcebd] SciMLPublic v1.3.1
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
  [a57abbd0] SparseColumnPivotedQR v2.2.1
  [0a514795] SparseMatrixColorings v0.4.30
  [276daf66] SpecialFunctions v2.9.2
⌅ [d9f839d0] SpecializedDeepcopy v0.2.3
  [0c0c59c1] StarAlgebras v0.4.7
  [64909d44] StateSelection v1.11.1
  [aedffcd0] Static v1.4.7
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
⌃ [c3572dad] Sundials v6.12.0
⌃ [2efcf032] SymbolicIndexingInterface v0.3.58
⌃ [19f23fe9] SymbolicLimits v1.3.3
⌃ [d1185830] SymbolicUtils v4.58.1
⌃ [0c5d862f] Symbolics v7.53.6
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [62fd8b95] TensorCore v0.1.1
  [8ea1fca8] TermInterface v2.0.1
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
  [a3f928ae] Fontconfig_jll v2.18.4+0
  [d7e528f0] FreeType2_jll v2.15.0+0
  [559328eb] FriBidi_jll v1.0.19+0
  [0656b61e] GLFW_jll v3.5.1+0
  [d2c73de3] GR_jll v0.73.30+0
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

