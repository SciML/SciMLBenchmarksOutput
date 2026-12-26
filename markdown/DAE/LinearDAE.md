---
author: "Chris Rackauckas"
title: "Linear Differential-Algebraic Equation (DAE) Work-Precision Diagrams"
---


# Linear DAE Benchmarks

This benchmark suite tests linear Differential-Algebraic Equations (DAEs) of different index levels derived from the ARCH-COMP 2018 benchmarks and the [DAEV repository](https://github.com/verivital/daev). All systems are implemented in the standard linear DAE form:

**E * dx/dt = A * x + B * u**
**y = C * x**

## References

The benchmark systems are sourced from:

 1. **ARCH-COMP 2018**: Frehse, G., et al. (2018). "ARCH-COMP18 Category Report: Continuous and Hybrid Systems with Linear Continuous Dynamics." *ARCH@ CPSWeek*, pp. 23-52. [Paper PDF](http://ceur-ws.org/Vol-2124/paper_2_archcomp18.pdf)

 2. **DAEV Repository**: Verivital Lab. "Differential-Algebraic Equation Verification (DAEV) Benchmarks." GitHub repository: [https://github.com/verivital/daev](https://github.com/verivital/daev)

## Benchmark Systems

The suite includes:

  - **Index-1 DAEs**: RLC Circuit, Electric Generator
  - **Index-2 DAEs**: Two Interconnected Rotating Masses, RL Network
  - **Index-3 DAEs**: Cart Pendulum, Damped Mass-Spring System

Each DAE is written symbolically in ModelingToolkit, with physically meaningful time-dependent input functions, and compiled with `@mtkcompile`. Every system is benchmarked both as an in-place problem and as an out-of-place `StaticArrays` problem.

```julia
using OrdinaryDiffEq, DiffEqDevTools, Sundials, ModelingToolkit, ODEInterfaceDiffEq,
      Plots, DASSL, DASKR, StaticArrays, SciMLLogging
using OrdinaryDiffEqBDF, OrdinaryDiffEqRosenbrock
using LinearAlgebra, SparseArrays
using SymbolicIndexingInterface: getsym, remake_buffer
using ModelingToolkit: t_nounits as t, D_nounits as D
const SA = StaticArrays.SA

# Common tolerances for reference solutions
abstol_ref = 1e-12
reltol_ref = 1e-12
```

```
1.0e-12
```





## Index-1 DAE: RLC Circuit

**System**: E*dx/dt = A*x + B*u, where x = [i_L, v_C, i_R, i_C]

```julia
# RLC Circuit Parameters
L_rlc, C_rlc, R_rlc = 1e-3, 1e-6, 1e3

# System matrices from DAEV repository
E_rlc = [L_rlc 0 0 0
         0 0 1 0
         0 0 0 0
         0 0 0 0]

A_rlc = [0 1 0 0
         1/C_rlc 0 0 0
         -R_rlc 0 0 1
         0 1 1 1]

B_rlc = [0; 0; 0; -1]
C_rlc = [1 0 0 0; 0 0 1 0]

# ModelingToolkit formulation using E*Dx = A*x + B*u
@variables i_L(t) [guess = 0.0] v_C(t) [guess = 0.0] i_R(t) [guess = 0.0] i_C(t) [guess = 0.0]

# State vector x and its derivative Dx
x = [i_L, v_C, i_R, i_C]
Dx = D.(x)

# Input function: constant voltage source
u(t) = 1.0

# E*Dx = A*x + B*u
rlc_eqs = E_rlc * Dx ~ A_rlc * x + B_rlc .* u(t)

@mtkcompile rlc_sys = System(rlc_eqs, t)

# Problems using constant voltage input
rlc_prob = ODEProblem(rlc_sys, [i_L => 0.0, i_R => 0.0], (0.0, 1e-3))
rlc_static_prob = ODEProblem{false}(rlc_sys, SA[i_L => 0.0, i_R => 0.0], (0.0, 1e-3))
```

```
ODEProblem with uType StaticArraysCore.SVector{2, Float64} and tType Float6
4. In-place: false
Initialization status: FULLY_DETERMINED
Non-trivial mass matrix: false
timespan: (0.0, 0.001)
u0: 2-element StaticArraysCore.SVector{2, Float64} with indices SOneTo(2):
 0.0
 0.0
```





## Index-2 DAE: Two Interconnected Rotating Masses

**System**: E*dx/dt = A*x + B*u, where x = [θ1, θ2, ω1, ω2]

```julia
# Two Masses Parameters  
J1_masses, J2_masses = 1.0, 1.0

# System matrices from DAEV repository
E_masses = [J1_masses 0 0 0
            0 J2_masses 0 0
            0 0 0 0
            0 0 0 0]

A_masses = [0 0 1 0
            0 0 0 1
            0 0 -1 -1
            -1 1 0 0]

B_masses = [1 0; 0 1; 0 0; 0 0]
C_masses = [1 0 0 0; 0 0 1 0]

# ModelingToolkit formulation using E*Dx = A*x + B*u
@variables θ1(t) [guess = 0.0] θ2(t) [guess = 0.0] ω1(t) [guess = 0.0] ω2(t) [guess = 0.0]

# State vector x and its derivative Dx
x = [θ1, θ2, ω1, ω2]
Dx = D.(x)

# Input functions: torque on first mass, sine wave on second
u1(t) = 1.0  # Constant torque on first mass
u2(t) = 0.5*sin(2π*t)  # Sinusoidal torque on second mass
u(t) = [u1(t), u2(t)]

# E*Dx = A*x + B*u
masses_eqs = E_masses * Dx ~ A_masses * x + B_masses * u(t)

@mtkcompile masses_sys = System(masses_eqs, t)

# Problems using torque inputs
masses_prob = ODEProblem(masses_sys, [θ1 => 0.0], (0.0, 1.0))
masses_static_prob = ODEProblem{false}(masses_sys, SA[θ1 => 0.0], (0.0, 1.0))
```

```
ODEProblem with uType StaticArraysCore.SVector{2, Float64} and tType Float6
4. In-place: false
Initialization status: FULLY_DETERMINED
Non-trivial mass matrix: true
timespan: (0.0, 1.0)
u0: 2-element StaticArraysCore.SVector{2, Float64} with indices SOneTo(2):
  0.0
 -0.5
```





## Index-2 DAE: RL Network

**System**: E*dx/dt = A*x + B*u, where x = [i1, i2, v_L]

```julia
# RL Network Parameters
R_rl, L_rl = 1.0, 1.0

# System matrices from DAEV repository  
E_rl = [0 0 0
        0 0 0
        0 0 L_rl]

A_rl = [-R_rl R_rl 0
        R_rl -R_rl -1
        0 1 0]

B_rl = [1; 0; 0]
C_rl = [1 0 0]

# ModelingToolkit formulation using E*Dx = A*x + B*u
@variables i1(t) [guess = 0.0] i2(t) [guess = 0.0] v_L(t) [guess = 0.0]

# State vector x and its derivative Dx
x = [i1, i2, v_L]
Dx = D.(x)

# Input function: step current source
u(t) = 1.0

# E*Dx = A*x + B*u
rl_eqs = E_rl * Dx ~ A_rl * x + B_rl .* u(t)

@mtkcompile rl_sys = System(rl_eqs, t)

# Problems using current source input
rl_prob = ODEProblem(rl_sys, [v_L => 1.0], (0.0, 1.0))
rl_static_prob = ODEProblem{false}(rl_sys, SA[v_L => 1.0], (0.0, 1.0))
```

```
ODEProblem with uType StaticArraysCore.SVector{2, Float64} and tType Float6
4. In-place: false
Initialization status: FULLY_DETERMINED
Non-trivial mass matrix: true
timespan: (0.0, 1.0)
u0: 2-element StaticArraysCore.SVector{2, Float64} with indices SOneTo(2):
 1.0
 0.0
```





## Index-3 DAE: Cart Pendulum

**System**: E*dx/dt = A*x + B*u, where x = [x, y, φ, dx, dy, dφ, λ]

```julia
# Cart Pendulum Parameters
m1_cart, m2_cart, L_cart, g_cart = 1.0, 1.0, 1.0, 9.81

# System matrices (linearized around equilibrium)
E_cart = [1.0 0 0 0 0 0 0
          0 1.0 0 0 0 0 0
          0 0 1.0 0 0 0 0
          0 0 0 m1_cart 0 0 0
          0 0 0 0 m2_cart 0 0
          0 0 0 0 0 0 0
          0 0 0 0 0 0 0]

A_cart = [0 0 0 1 0 0 0
          0 0 0 0 1 0 0
          0 0 0 0 0 1 0
          0 0 0 0 0 0 1
          0 0 0 0 0 0 1
          0 0 -g_cart/L_cart 0 0 0 0
          1 0 -L_cart 0 0 0 0]

B_cart = [0; 0; 0; 1; 0; 0; 0]
C_cart = [1 0 0 0 0 0 0; 0 0 1 0 0 0 0]

# ModelingToolkit formulation using E*Dx = A*x + B*u  
@variables x_cart(t) [guess = 0.0] y_cart(t) [guess = 0.0] φ_cart(t) [guess = 0.0]
@variables dx_cart(t) [guess = 0.0] dy_cart(t) [guess = 0.0] dφ_cart(t) [guess = 0.0] λ_cart(t) [guess = 0.0]

# State vector x and its derivative Dx
x = [x_cart, y_cart, φ_cart, dx_cart, dy_cart, dφ_cart, λ_cart]
Dx = D.(x)

# Input function: step force input to stabilize the cart
u(t) = 1.0 * exp(-t)  # Decaying force input

# E*Dx = A*x + B*u
cart_eqs = E_cart * Dx ~ A_cart * x + B_cart .* u(t)

@mtkcompile cart_sys = System(cart_eqs, t)

# Problems using force input
cart_prob = ODEProblem(cart_sys, [dy_cart => 0.0, y_cart => 0.0], (0.0, 1.0))
cart_static_prob = ODEProblem{false}(cart_sys, SA[dy_cart => 0.0, y_cart => 0.0], (
    0.0, 1.0))
```

```
ODEProblem with uType StaticArraysCore.SVector{2, Float64} and tType Float6
4. In-place: false
Initialization status: FULLY_DETERMINED
Non-trivial mass matrix: false
timespan: (0.0, 1.0)
u0: 2-element StaticArraysCore.SVector{2, Float64} with indices SOneTo(2):
 0.0
 0.0
```





## Index-1 DAE: Electric Generator

**System**: E*dx/dt = A*x + B*u, where x = [ω, i, v_emf, v_load]

A simplified DC generator with rotor inertia, back-EMF coupling, winding
resistance, and a resistive load.  Only ω is differential; the remaining
three variables are algebraically determined.

```julia
# Electric Generator Parameters
J_gen = 1.0    # rotor inertia
R1_gen = 1.0   # winding resistance
R2_gen = 1.0   # load resistance
k_gen = 1.0    # back-EMF / torque constant

# System matrices (4x4)
# State: [ω, i, v_emf, v_load]
# Row 1  (differential): J*dω/dt = -k*i + u(t)
# Row 2  (algebraic):    0 = k*ω - v_emf
# Row 3  (algebraic):    0 = v_emf - R1*i - v_load
# Row 4  (algebraic):    0 = v_load - R2*i
E_gen = [J_gen 0 0 0
         0 0 0 0
         0 0 0 0
         0 0 0 0]

A_gen = [0      -k_gen  0   0
         k_gen   0     -1   0
         0      -R1_gen 1  -1
         0      -R2_gen 0   1]

B_gen = [1; 0; 0; 0]
C_gen = [1 0 0 0; 0 0 0 1]

# ModelingToolkit formulation using E*Dx = A*x + B*u
@variables ω_gen(t) [guess = 1.0] i_gen(t) [guess = 0.0] v1_gen(t) [guess = 0.0] v2_gen(t) [guess = 0.0]

# State vector x and its derivative Dx
x = [ω_gen, i_gen, v1_gen, v2_gen]
Dx = D.(x)

# Input function: variable torque input
u(t) = 1.0 + 0.5*cos(2π*t)  # Oscillating torque

# E*Dx = A*x + B*u
gen_eqs = E_gen * Dx ~ A_gen * x + B_gen .* u(t)

@mtkcompile gen_sys = System(gen_eqs, t)

# Problems using torque input
gen_prob = ODEProblem(gen_sys, [ω_gen => 1.0], (0.0, 1.0))
gen_static_prob = ODEProblem{false}(gen_sys, SA[ω_gen => 1.0], (0.0, 1.0))
```

```
ODEProblem with uType StaticArraysCore.SVector{1, Float64} and tType Float6
4. In-place: false
Initialization status: FULLY_DETERMINED
Non-trivial mass matrix: false
timespan: (0.0, 1.0)
u0: 1-element StaticArraysCore.SVector{1, Float64} with indices SOneTo(1):
 1.0
```





## Index-3 DAE: Damped Mass-Spring System

**System**: E*dx/dt = A*x + B*u, where x = [x1, x2, v1, v2, λ]

The 7-variable three-mass matrices are defined for reference, but the benchmarked
system is the 5-variable two-mass version (`E_spring_5`, `A_spring_5`).

The input force jumps from 10 to 0.1·e⁻⁵ᵗ at t = 0.1. The Lagrange multiplier λ depends
algebraically on the input, so it jumps there too. A step that crosses t = 0.1 has an error
in λ of the size of the jump however short the step is, so an adaptive solver cannot step
over it. The problem therefore stops the integration at t = 0.1 (`tstops`), switches the input with a
`DiscreteCallback` that sets the parameter `impulse_on` to 0, and resets λ to the value that
satisfies the algebraic equation with the new input. The differential states x1 and v1 are
continuous and left unchanged. The benchmark solves do not save the two event points, so
errors are measured at the same saved points as for the other systems. The reference solves
save both sides of the jump, so their interpolant is correct up to t = 0.1 and after it.

```julia
# Mass-Spring Parameters (3 masses)
m_spring, k_spring, d_spring = 100.0, 2.0, 5.0

# System matrices
E_spring = [m_spring 0 0 0 0 0 0
            0 m_spring 0 0 0 0 0
            0 0 m_spring 0 0 0 0
            0 0 0 0 0 0 0
            0 0 0 0 0 0 0
            0 0 0 0 0 0 0
            0 0 0 0 0 0 0]

A_spring = [0 0 0 1 0 0 0
            0 0 0 0 1 0 0
            0 0 0 0 0 1 0
            -k_spring k_spring 0 -d_spring d_spring 0 1
            k_spring -2*k_spring k_spring d_spring -2*d_spring d_spring 0
            0 k_spring -k_spring 0 d_spring -d_spring 1
            1 0 -1 0 0 0 0]

B_spring = [0; 0; 0; 1; 0; 0; 0]
C_spring = [1 0 0 0 0 0 0; 0 0 1 0 0 0 0]

# Simplified 5x5 system matrices (2 masses + constraint)
E_spring_5 = [1.0 0 0 0 0
              0 1.0 0 0 0
              0 0 m_spring 0 0
              0 0 0 m_spring 0
              0 0 0 0 0]

A_spring_5 = [0 0 1 0 0
              0 0 0 1 0
              -k_spring 0 -d_spring 0 1
              k_spring -k_spring d_spring -d_spring -1
              1 -1 0 0 0]

B_spring_5 = [0; 0; 1; 0; 0]
C_spring_5 = [1 0 0 0 0; 0 1 0 0 0]

# ModelingToolkit formulation using E*Dx = A*x + B*u
@variables x1_spring(t) [guess = 0.0] x2_spring(t) [guess = 0.0] v1_spring(t) [guess = 0.0] v2_spring(t) [guess = 0.0] λ_spring(t) [guess = 0.0]

# State vector x and its derivative Dx
x = [x1_spring, x2_spring, v1_spring, v2_spring, λ_spring]
Dx = D.(x)

# Input: impulse force of 10 until t = 0.1, then 0.1*exp(-5t)
@parameters impulse_on = 1.0
u_spring = impulse_on * 10.0 + (1 - impulse_on) * 0.1 * exp(-5 * t)

# E*Dx = A*x + B*u
spring_eqs = E_spring_5 * Dx ~ A_spring_5 * x + B_spring_5 .* u_spring

@mtkcompile spring_sys = System(spring_eqs, t)

# λ enters the algebraic equation linearly, so its consistent value after the switch
# is the symbolic solution of that equation.
λ_consistent = getsym(spring_sys,
    Symbolics.symbolic_linear_solve(only(alg_equations(spring_sys)), λ_spring))
λ_idx = findfirst(isequal(λ_spring), unknowns(spring_sys))
function end_impulse!(integ)
    integ.p = remake_buffer(spring_sys, integ.p, (impulse_on,), (0.0,))
    λ = λ_consistent(integ)
    if integ.u isa SVector
        integ.u = Base.setindex(integ.u, λ, λ_idx)
    else
        integ.u[λ_idx] = λ
    end
end
impulse_end(save) = DiscreteCallback((u, t, integ) -> t == 0.1, end_impulse!;
    save_positions = (save, save), initializealg = SciMLBase.NoInit())

# Problems using force input
spring_prob = ODEProblem(spring_sys, [x1_spring => 0.0, v1_spring => 1.0], (0.0, 20.0);
    callback = impulse_end(false), tstops = [0.1])
spring_static_prob = ODEProblem{false}(spring_sys, SA[x1_spring => 0.0, v1_spring => 1.0],
    (0.0, 20.0); callback = impulse_end(false), tstops = [0.1])
```

```
ODEProblem with uType StaticArraysCore.SVector{3, Float64} and tType Float6
4. In-place: false
Initialization status: FULLY_DETERMINED
Non-trivial mass matrix: true
timespan: (0.0, 20.0)
u0: 3-element StaticArraysCore.SVector{3, Float64} with indices SOneTo(3):
  0.0
  1.0
 -2.5
```





## Generate Reference Solutions

```julia
# Generate reference solutions for all systems using robust methods
rlc_ref = solve(rlc_prob, Rodas5P(), abstol = abstol_ref, reltol = reltol_ref)
rlc_static_ref = solve(rlc_static_prob, Rodas5P(), abstol = abstol_ref, reltol = reltol_ref)

masses_ref = solve(masses_prob, Rodas5P(), abstol = abstol_ref, reltol = reltol_ref)
masses_static_ref = solve(masses_static_prob, Rodas5P(), abstol = abstol_ref, reltol = reltol_ref)

rl_ref = solve(rl_prob, Rodas5P(), abstol = abstol_ref, reltol = reltol_ref)
rl_static_ref = solve(rl_static_prob, Rodas5P(), abstol = abstol_ref, reltol = reltol_ref)

cart_ref = solve(cart_prob, Rodas5P(), abstol = abstol_ref, reltol = reltol_ref)
cart_static_ref = solve(cart_static_prob, Rodas5P(), abstol = abstol_ref, reltol = reltol_ref)

gen_ref = solve(gen_prob, Rodas5P(), abstol = abstol_ref, reltol = reltol_ref)
gen_static_ref = solve(gen_static_prob, Rodas5P(), abstol = abstol_ref, reltol = reltol_ref)

spring_ref = solve(spring_prob, Rodas5P(), abstol = abstol_ref, reltol = reltol_ref,
    callback = impulse_end(true))
spring_static_ref = solve(spring_static_prob, Rodas5P(), abstol = abstol_ref,
    reltol = reltol_ref, callback = impulse_end(true))

# λ on both sides of the input switch in the mass-spring reference
i_switch = findall(==(0.1), spring_ref.t)
println("Mass-spring reference at t = 0.1: λ = ", spring_ref[λ_spring][i_switch],
    ", retcodes = ", (spring_ref.retcode, spring_static_ref.retcode))

# Problem and reference solution arrays
all_probs = [
    # Index-1: RLC Circuit
    [rlc_prob, rlc_static_prob],
    # Index-2: Two Masses and RL Network
    [masses_prob, masses_static_prob],
    [rl_prob, rl_static_prob],
    # Index-3: Cart and Spring; Index-1: Generator
    [cart_prob, cart_static_prob],
    [gen_prob, gen_static_prob],
    [spring_prob, spring_static_prob]
]

all_refs = [
    [rlc_ref, rlc_static_ref],
    [masses_ref, masses_static_ref],
    [rl_ref, rl_static_ref],
    [cart_ref, cart_static_ref],
    [gen_ref, gen_static_ref],
    [spring_ref, spring_static_ref]
]

system_names = ["RLC Circuit (Index-1)", "Two Masses (Index-2)", "RL Network (Index-2)",
    "Cart Pendulum (Index-3)", "Electric Generator (Index-1)", "Mass-Spring (Index-3)"]
```

```
Mass-spring reference at t = 0.1: λ = [-2.393759575646881, 2.57591389136748
77, 2.5759138913674877], retcodes = (SciMLBase.ReturnCode.Success, SciMLBas
e.ReturnCode.Success)
6-element Vector{String}:
 "RLC Circuit (Index-1)"
 "Two Masses (Index-2)"
 "RL Network (Index-2)"
 "Cart Pendulum (Index-3)"
 "Electric Generator (Index-1)"
 "Mass-Spring (Index-3)"
```





## Visualize Solutions

```julia
# Plot solutions for each system
p1 = plot(rlc_ref, title = "RLC Circuit", legend = :topright)
p2 = plot(masses_ref, title = "Two Masses", legend = :topright)
p3 = plot(rl_ref, title = "RL Network", legend = :topright)
plot(p1, p2, p3, layout = (1, 3), size = (1200, 400))
```

![](figures/LinearDAE_9_1.png)

```julia
p4 = plot(cart_ref, title = "Cart Pendulum", legend = :topright)
p5 = plot(gen_ref, title = "Electric Generator", legend = :topright)
p6 = plot(spring_ref, title = "Mass-Spring", legend = :topright)
plot(p4, p5, p6, layout = (1, 3), size = (1200, 400))
```

![](figures/LinearDAE_10_1.png)



## Work-Precision Diagrams

Each compiled system is benchmarked via `DiffEqDevTools.autobenchmark` with the
`DAE` profile on the mass-matrix / `@mtkcompile` formulation
(`include_dae_residual = false`), plus the out-of-place `StaticArrays` variant
with `Rodas5P` supplied via `extra_setups`. For the Mass-Spring system (which
uses a `DiscreteCallback` at `t = 0.1`), `ODEInterfaceDiffEq` solvers (`:radau`,
`:rodas`, `:seulex`) are excluded because they do not support callbacks.

```julia
abstols = 1.0 ./ 10.0 .^ (3:12)
reltols = 1.0 ./ 10.0 .^ (1:10)

linear_reports = map(zip(all_probs, all_refs, system_names)) do (probs, refs, name)
    has_cb = haskey(probs[1].kwargs, :callback)
    ex = has_cb ? [:radau, :rodas, :seulex] : Symbol[]
    profile = DAE(
        coverage = :comprehensive,
        outputs = (:endpoint, :dense),
        external = :available,
        include_mass_matrix = true,
        include_dae_residual = false,
        reference_ids = (:rodas5p, :fbdf, :nordsieckbdf),
        exclude = ex,
        extra_setups = [
            Dict{Symbol, Any}(
                :prob_choice => 2,
                :alg => Rodas5P(),
                :name => "Rodas5P (Static)",
                :spec_id => :rodas5p_static,
            ),
        ],
        abstols = abstols,
        reltols = reltols,
        numruns = 10,
        maxiters = Int(1e5),
        timeout = 60.0,
    )
    autobenchmark(
        probs[1], profile;
        static_prob = probs[2],
        reference = refs,
        env = @__MODULE__,
        best_ranking = :pareto,
        problem_name = name,
        verbose = SciMLLogging.None(),
    )
end;
```




## Endpoint Work-Precision

```julia
for (name, report) in zip(system_names, linear_reports)
    for view in plot_views(report; lanes = (:endpoint,))
        display(plot(view; title = "$name — Endpoint"))
    end
end
```

![](figures/LinearDAE_12_1.png)
![](figures/LinearDAE_12_2.png)
![](figures/LinearDAE_12_3.png)
![](figures/LinearDAE_12_4.png)
![](figures/LinearDAE_12_5.png)
![](figures/LinearDAE_12_6.png)
![](figures/LinearDAE_12_7.png)
![](figures/LinearDAE_12_8.png)
![](figures/LinearDAE_12_9.png)
![](figures/LinearDAE_12_10.png)
![](figures/LinearDAE_12_11.png)
![](figures/LinearDAE_12_12.png)
![](figures/LinearDAE_12_13.png)
![](figures/LinearDAE_12_14.png)
![](figures/LinearDAE_12_15.png)
![](figures/LinearDAE_12_16.png)
![](figures/LinearDAE_12_17.png)
![](figures/LinearDAE_12_18.png)
![](figures/LinearDAE_12_19.png)
![](figures/LinearDAE_12_20.png)
![](figures/LinearDAE_12_21.png)
![](figures/LinearDAE_12_22.png)
![](figures/LinearDAE_12_23.png)
![](figures/LinearDAE_12_24.png)
![](figures/LinearDAE_12_25.png)
![](figures/LinearDAE_12_26.png)
![](figures/LinearDAE_12_27.png)
![](figures/LinearDAE_12_28.png)
![](figures/LinearDAE_12_29.png)
![](figures/LinearDAE_12_30.png)
![](figures/LinearDAE_12_31.png)
![](figures/LinearDAE_12_32.png)
![](figures/LinearDAE_12_33.png)
![](figures/LinearDAE_12_34.png)
![](figures/LinearDAE_12_35.png)
![](figures/LinearDAE_12_36.png)
![](figures/LinearDAE_12_37.png)
![](figures/LinearDAE_12_38.png)
![](figures/LinearDAE_12_39.png)
![](figures/LinearDAE_12_40.png)
![](figures/LinearDAE_12_41.png)
![](figures/LinearDAE_12_42.png)
![](figures/LinearDAE_12_43.png)
![](figures/LinearDAE_12_44.png)
![](figures/LinearDAE_12_45.png)
![](figures/LinearDAE_12_46.png)
![](figures/LinearDAE_12_47.png)
![](figures/LinearDAE_12_48.png)
![](figures/LinearDAE_12_49.png)
![](figures/LinearDAE_12_50.png)
![](figures/LinearDAE_12_51.png)



## Dense Interpolation Work-Precision

Continuous $L^2$ error tests each solver interpolant over the integration
interval.

```julia
for (name, report) in zip(system_names, linear_reports)
    for view in plot_views(report; lanes = (:dense_output,))
        display(plot(view; title = "$name — Dense L2"))
    end
end
```

![](figures/LinearDAE_13_1.png)
![](figures/LinearDAE_13_2.png)
![](figures/LinearDAE_13_3.png)
![](figures/LinearDAE_13_4.png)
![](figures/LinearDAE_13_5.png)
![](figures/LinearDAE_13_6.png)
![](figures/LinearDAE_13_7.png)
![](figures/LinearDAE_13_8.png)
![](figures/LinearDAE_13_9.png)
![](figures/LinearDAE_13_10.png)
![](figures/LinearDAE_13_11.png)
![](figures/LinearDAE_13_12.png)
![](figures/LinearDAE_13_13.png)
![](figures/LinearDAE_13_14.png)
![](figures/LinearDAE_13_15.png)
![](figures/LinearDAE_13_16.png)
![](figures/LinearDAE_13_17.png)
![](figures/LinearDAE_13_18.png)
![](figures/LinearDAE_13_19.png)
![](figures/LinearDAE_13_20.png)
![](figures/LinearDAE_13_21.png)
![](figures/LinearDAE_13_22.png)
![](figures/LinearDAE_13_23.png)
![](figures/LinearDAE_13_24.png)
![](figures/LinearDAE_13_25.png)
![](figures/LinearDAE_13_26.png)
![](figures/LinearDAE_13_27.png)
![](figures/LinearDAE_13_28.png)
![](figures/LinearDAE_13_29.png)
![](figures/LinearDAE_13_30.png)
![](figures/LinearDAE_13_31.png)
![](figures/LinearDAE_13_32.png)
![](figures/LinearDAE_13_33.png)
![](figures/LinearDAE_13_34.png)
![](figures/LinearDAE_13_35.png)
![](figures/LinearDAE_13_36.png)
![](figures/LinearDAE_13_37.png)
![](figures/LinearDAE_13_38.png)
![](figures/LinearDAE_13_39.png)
![](figures/LinearDAE_13_40.png)
![](figures/LinearDAE_13_41.png)
![](figures/LinearDAE_13_42.png)
![](figures/LinearDAE_13_43.png)
![](figures/LinearDAE_13_44.png)
![](figures/LinearDAE_13_45.png)
![](figures/LinearDAE_13_46.png)



## Summary

```julia
Base.Text(join([report_summary_markdown(r) for r in linear_reports], "\n\n"))
```

# Benchmark Report: RLC Circuit (Index-1)

## Lane: `:endpoint` (`:final`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| radau | 10/10 | 4.49e-16 | 0.000142 | order_13, adaptive, firk, odeinterface, stiff, reference, external, mass_matrix |
| FBDF | 10/10 | 1.99e-12 | 9.33e-05 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, reference, mass_matrix |
| Rodas5P | 10/10 | 7.22e-15 | 8.29e-05 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, reference, mass_matrix |
| Rosenbrock23 | 10/10 | 8.17e-09 | 7.65e-05 | order_2, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, reference, mass_matrix |
| TRBDF2 | 10/10 | 1.3e-05 | 9.11e-05 | order_2, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, reference, mass_matrix |
| rodas | 10/10 | 1.98e-12 | 0.000135 | order_4, adaptive, rosenbrock, odeinterface, stiff, external, mass_matrix |
| KenCarp4 | 10/10 | 1.54e-07 | 0.000109 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| QNDF | 10/10 | 6.22e-11 | 9.11e-05 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, mass_matrix |
| Rodas4P | 10/10 | 9.54e-13 | 8.4e-05 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| seulex | 10/10 | 1.48e-12 | 0.000139 | order_12, adaptive, extrapolation, odeinterface, stiff, external, mass_matrix |
| KenCarp3 | 10/10 | 7.44e-07 | 8.3e-05 | order_3, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| KenCarp47 | 10/10 | 6.01e-09 | 0.000117 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| Kvaerno4 | 10/10 | 1.16e-08 | 0.000106 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, mass_matrix |
| Kvaerno5 | 10/10 | 6.36e-09 | 0.000113 | order_5, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, mass_matrix |
| NordsieckBDF | 10/10 | 1.52e-10 | 9.09e-05 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, reference, mass_matrix |
| Rodas4 | 10/10 | 6.61e-13 | 8.19e-05 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| Rodas5 | 10/10 | 2.15e-13 | 9.01e-05 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| Rosenbrock32 | 10/10 | 1.3e-12 | 0.000116 | order_3, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| SDIRK2 | 10/10 | 3e-06 | 0.000102 | order_2, adaptive, implicit, ordinarydiffeq, sdirk, stiff, mass_matrix |
| Rodas5P (Static) | 10/10 | 6.67e-15 | 0.000268 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock |

## Lane: `:dense_output` (`:L2`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| radau | 10/10 | 0.00164 | 0.000281 | order_13, adaptive, firk, odeinterface, stiff, reference, external, mass_matrix |
| FBDF | 10/10 | 3.91e-12 | 0.000106 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, reference, mass_matrix |
| Rodas5P | 10/10 | 1.08e-12 | 8.75e-05 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, reference, mass_matrix |
| Rosenbrock23 | 10/10 | 6.55e-09 | 8.97e-05 | order_2, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, reference, mass_matrix |
| TRBDF2 | 10/10 | 1.16e-05 | 9.85e-05 | order_2, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, reference, mass_matrix |
| KenCarp4 | 10/10 | 7.44e-07 | 0.000116 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| QNDF | 10/10 | 5.67e-11 | 0.000102 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, mass_matrix |
| Rodas4P | 10/10 | 5.51e-12 | 8.83e-05 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| KenCarp3 | 10/10 | 5.72e-07 | 8.49e-05 | order_3, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| KenCarp47 | 10/10 | 9.52e-07 | 0.000123 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| Kvaerno4 | 10/10 | 2.02e-08 | 0.000105 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, mass_matrix |
| Kvaerno5 | 10/10 | 3.22e-07 | 0.000111 | order_5, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, mass_matrix |
| NordsieckBDF | 10/10 | 1.38e-10 | 9.56e-05 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, reference, mass_matrix |
| Rodas4 | 10/10 | 2.03e-12 | 9.47e-05 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| Rodas5 | 10/10 | 5.89e-13 | 9.43e-05 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| Rosenbrock32 | 10/10 | 6.21e-12 | 0.00012 | order_3, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| SDIRK2 | 10/10 | 2.4e-06 | 0.00011 | order_2, adaptive, implicit, ordinarydiffeq, sdirk, stiff, mass_matrix |
| Rodas5P (Static) | 10/10 | 1.09e-12 | 0.00031 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock |

## Failures and Timeouts

_No solver failures or timeouts recorded._

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| rodas | odeinterface | dense_output lane skipped: specification marks supports_dense = false |
| seulex | odeinterface | dense_output lane skipped: specification marks supports_dense = false |



# Benchmark Report: Two Masses (Index-2)

## Lane: `:endpoint` (`:final`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| radau | 10/10 | 3.47e-14 | 0.000188 | order_13, adaptive, firk, odeinterface, stiff, reference, external, mass_matrix |
| FBDF | 10/10 | 1.52e-11 | 0.000108 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, reference, mass_matrix |
| Rodas5P | 10/10 | 7.8e-13 | 0.000117 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, reference, mass_matrix |
| Rosenbrock23 | 8/10 | 2.16e-13 | 0.000116 | order_2, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, reference, mass_matrix |
| TRBDF2 | 10/10 | 1.31e-08 | 0.00012 | order_2, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, reference, mass_matrix |
| rodas | 10/10 | 2.76e-13 | 0.00022 | order_4, adaptive, rosenbrock, odeinterface, stiff, external, mass_matrix |
| KenCarp4 | 10/10 | 1.49e-12 | 0.000132 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| QNDF | 10/10 | 2.57e-10 | 0.000106 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, mass_matrix |
| Rodas4P | 10/10 | 3.35e-12 | 9.95e-05 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| seulex | 10/10 | 1.12e-11 | 0.000175 | order_12, adaptive, extrapolation, odeinterface, stiff, external, mass_matrix |
| KenCarp3 | 10/10 | 1.72e-12 | 0.000102 | order_3, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| KenCarp47 | 10/10 | 2.04e-12 | 0.000141 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| Kvaerno4 | 10/10 | 2.86e-10 | 0.000123 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, mass_matrix |
| Kvaerno5 | 10/10 | 1.13e-09 | 0.00013 | order_5, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, mass_matrix |
| NordsieckBDF | 10/10 | 1.18e-11 | 0.000107 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, reference, mass_matrix |
| Rodas4 | 10/10 | 1.06e-13 | 0.000104 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| Rodas5 | 10/10 | 0.000248 | 0.000102 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| SDIRK2 | 4/10 | 3.07e-05 | 0.000114 | order_2, adaptive, implicit, ordinarydiffeq, sdirk, stiff, mass_matrix |
| Rodas5P (Static) | 10/10 | 2.24e-12 | 0.000345 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock |

## Lane: `:dense_output` (`:L2`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| radau | 10/10 | 0.00655 | 0.000306 | order_13, adaptive, firk, odeinterface, stiff, reference, external, mass_matrix |
| FBDF | 10/10 | 7.03e-11 | 0.000127 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, reference, mass_matrix |
| Rodas5P | 10/10 | 1.06e-09 | 0.000108 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, reference, mass_matrix |
| Rosenbrock23 | 8/10 | 8.48e-11 | 0.000126 | order_2, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, reference, mass_matrix |
| TRBDF2 | 10/10 | 1.72e-07 | 0.00012 | order_2, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, reference, mass_matrix |
| KenCarp4 | 10/10 | 8.79e-07 | 0.000135 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| QNDF | 10/10 | 2.23e-10 | 0.000109 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, mass_matrix |
| Rodas4P | 10/10 | 2.85e-10 | 0.000108 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| KenCarp3 | 10/10 | 2.48e-06 | 0.000102 | order_3, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| KenCarp47 | 10/10 | 4.13e-06 | 0.000146 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| Kvaerno4 | 10/10 | 8.15e-05 | 0.000123 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, mass_matrix |
| Kvaerno5 | 10/10 | 0.00068 | 0.000131 | order_5, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, mass_matrix |
| NordsieckBDF | 10/10 | 8.68e-11 | 0.000106 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, reference, mass_matrix |
| Rodas4 | 10/10 | 4.54e-09 | 0.000114 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| Rodas5 | 10/10 | 0.00504 | 0.000103 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| SDIRK2 | 4/10 | 0.000218 | 0.00012 | order_2, adaptive, implicit, ordinarydiffeq, sdirk, stiff, mass_matrix |
| Rodas5P (Static) | 10/10 | 9.14e-10 | 0.000391 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock |

## Failures and Timeouts

| Lane | Algorithm | abstol | reltol | Status | Detail |
|:--|:--|--:|--:|:--|:--|
| endpoint | Rosenbrock23 | 1e-11 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Rosenbrock23 | 1e-12 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 1e-06 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 1e-08 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 1e-09 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 1e-10 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 1e-11 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 1e-12 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| dense_output | Rosenbrock23 | 1e-11 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Rosenbrock23 | 1e-12 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 1e-06 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 1e-08 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 1e-09 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 1e-10 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 1e-11 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 1e-12 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| rodas | odeinterface | dense_output lane skipped: specification marks supports_dense = false |
| seulex | odeinterface | dense_output lane skipped: specification marks supports_dense = false |
| Rosenbrock32 | ordinarydiffeq | Rosenbrock32 does not support singular mass matrices (DAEs) |



# Benchmark Report: RL Network (Index-2)

## Lane: `:endpoint` (`:final`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| radau | 4/10 | 5.55e-17 | 0.000263 | order_13, adaptive, firk, odeinterface, stiff, reference, external, mass_matrix |
| FBDF | 6/10 | 0 | 0.000191 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, reference, mass_matrix |
| Rodas5P | 10/10 | 0 | 0.000195 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, reference, mass_matrix |
| Rosenbrock23 | 10/10 | 5.55e-17 | 0.000187 | order_2, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, reference, mass_matrix |
| TRBDF2 | 0/10 | — | — | order_2, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, reference, mass_matrix |
| rodas | 10/10 | 0 | 0.000258 | order_4, adaptive, rosenbrock, odeinterface, stiff, external, mass_matrix |
| KenCarp4 | 0/10 | — | — | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| QNDF | 9/10 | 0 | 0.000194 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, mass_matrix |
| Rodas4P | 10/10 | 0 | 0.000186 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| seulex | 10/10 | 0 | 0.000261 | order_12, adaptive, extrapolation, odeinterface, stiff, external, mass_matrix |
| KenCarp3 | 0/10 | — | — | order_3, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| KenCarp47 | 0/10 | — | — | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| Kvaerno4 | 0/10 | — | — | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, mass_matrix |
| Kvaerno5 | 0/10 | — | — | order_5, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, mass_matrix |
| NordsieckBDF | 0/10 | — | — | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, reference, mass_matrix |
| Rodas4 | 10/10 | 0 | 0.000189 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| Rodas5 | 10/10 | 0 | 0.000194 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| SDIRK2 | 0/10 | — | — | order_2, adaptive, implicit, ordinarydiffeq, sdirk, stiff, mass_matrix |
| Rodas5P (Static) | 10/10 | 0 | 0.000212 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock |

## Lane: `:dense_output` (`:L2`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| radau | 4/10 | 1e-15 | 0.000388 | order_13, adaptive, firk, odeinterface, stiff, reference, external, mass_matrix |
| FBDF | 6/10 | 1.15e-14 | 0.000198 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, reference, mass_matrix |
| Rodas5P | 10/10 | 0 | 0.000198 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, reference, mass_matrix |
| Rosenbrock23 | 10/10 | 1.26e-16 | 0.000188 | order_2, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, reference, mass_matrix |
| TRBDF2 | 0/10 | — | — | order_2, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, reference, mass_matrix |
| KenCarp4 | 0/10 | — | — | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| QNDF | 9/10 | 3.95e-16 | 0.000201 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, mass_matrix |
| Rodas4P | 10/10 | 0 | 0.000188 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| KenCarp3 | 0/10 | — | — | order_3, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| KenCarp47 | 0/10 | — | — | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| Kvaerno4 | 0/10 | — | — | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, mass_matrix |
| Kvaerno5 | 0/10 | — | — | order_5, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, mass_matrix |
| NordsieckBDF | 0/10 | — | — | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, reference, mass_matrix |
| Rodas4 | 10/10 | 0 | 0.00019 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| Rodas5 | 10/10 | 0 | 0.000189 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| SDIRK2 | 0/10 | — | — | order_2, adaptive, implicit, ordinarydiffeq, sdirk, stiff, mass_matrix |
| Rodas5P (Static) | 10/10 | 0 | 0.000217 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock |

## Failures and Timeouts

| Lane | Algorithm | abstol | reltol | Status | Detail |
|:--|:--|--:|--:|:--|:--|
| endpoint | radau | 1e-07 | 1e-05 | nonfinite_error | Non-finite result (time=0.00118007, final=NaN) |
| endpoint | radau | 1e-08 | 1e-06 | nonfinite_error | Non-finite result (time=0.001174429, final=NaN) |
| endpoint | radau | 1e-09 | 1e-07 | nonfinite_error | Non-finite result (time=0.001167346, final=NaN) |
| endpoint | radau | 1e-10 | 1e-08 | nonfinite_error | Non-finite result (time=0.001340619, final=NaN) |
| endpoint | radau | 1e-11 | 1e-09 | nonfinite_error | Non-finite result (time=0.001338084, final=NaN) |
| endpoint | radau | 1e-12 | 1e-10 | nonfinite_error | Non-finite result (time=0.001332384, final=NaN) |
| endpoint | FBDF | 1e-09 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | FBDF | 1e-10 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | FBDF | 1e-11 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | FBDF | 1e-12 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | TRBDF2 | 0.001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | TRBDF2 | 0.0001 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | TRBDF2 | 1e-05 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | TRBDF2 | 1e-06 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | TRBDF2 | 1e-07 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | TRBDF2 | 1e-08 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | TRBDF2 | 1e-09 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | TRBDF2 | 1e-10 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | TRBDF2 | 1e-11 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | TRBDF2 | 1e-12 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp4 | 0.001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp4 | 0.0001 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp4 | 1e-05 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp4 | 1e-06 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp4 | 1e-07 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp4 | 1e-08 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp4 | 1e-09 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp4 | 1e-10 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp4 | 1e-11 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp4 | 1e-12 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | QNDF | 1e-12 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp3 | 0.001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp3 | 0.0001 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp3 | 1e-05 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp3 | 1e-06 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp3 | 1e-07 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp3 | 1e-08 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp3 | 1e-09 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp3 | 1e-10 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp3 | 1e-11 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp3 | 1e-12 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp47 | 0.001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp47 | 0.0001 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp47 | 1e-05 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp47 | 1e-06 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp47 | 1e-07 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp47 | 1e-08 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp47 | 1e-09 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp47 | 1e-10 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp47 | 1e-11 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp47 | 1e-12 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Kvaerno4 | 0.001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Kvaerno4 | 0.0001 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Kvaerno4 | 1e-05 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Kvaerno4 | 1e-06 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Kvaerno4 | 1e-07 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Kvaerno4 | 1e-08 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Kvaerno4 | 1e-09 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Kvaerno4 | 1e-10 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Kvaerno4 | 1e-11 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Kvaerno4 | 1e-12 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Kvaerno5 | 0.001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Kvaerno5 | 0.0001 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Kvaerno5 | 1e-05 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Kvaerno5 | 1e-06 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Kvaerno5 | 1e-07 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Kvaerno5 | 1e-08 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Kvaerno5 | 1e-09 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Kvaerno5 | 1e-10 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Kvaerno5 | 1e-11 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Kvaerno5 | 1e-12 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | NordsieckBDF | 0.001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | NordsieckBDF | 0.0001 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | NordsieckBDF | 1e-05 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | NordsieckBDF | 1e-06 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | NordsieckBDF | 1e-07 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | NordsieckBDF | 1e-08 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | NordsieckBDF | 1e-09 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | NordsieckBDF | 1e-10 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | NordsieckBDF | 1e-11 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | NordsieckBDF | 1e-12 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 0.001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 0.0001 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 1e-05 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 1e-06 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 1e-07 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 1e-08 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 1e-09 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 1e-10 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 1e-11 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 1e-12 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| dense_output | radau | 1e-07 | 1e-05 | nonfinite_error | Non-finite result (time=0.001314971, L2=NaN) |
| dense_output | radau | 1e-08 | 1e-06 | nonfinite_error | Non-finite result (time=0.001302898, L2=NaN) |
| dense_output | radau | 1e-09 | 1e-07 | nonfinite_error | Non-finite result (time=0.001338755, L2=NaN) |
| dense_output | radau | 1e-10 | 1e-08 | nonfinite_error | Non-finite result (time=0.001489105, L2=NaN) |
| dense_output | radau | 1e-11 | 1e-09 | nonfinite_error | Non-finite result (time=0.001501048, L2=NaN) |
| dense_output | radau | 1e-12 | 1e-10 | nonfinite_error | Non-finite result (time=0.001498684, L2=NaN) |
| dense_output | FBDF | 1e-09 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | FBDF | 1e-10 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | FBDF | 1e-11 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | FBDF | 1e-12 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | TRBDF2 | 0.001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | TRBDF2 | 0.0001 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | TRBDF2 | 1e-05 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | TRBDF2 | 1e-06 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | TRBDF2 | 1e-07 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | TRBDF2 | 1e-08 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | TRBDF2 | 1e-09 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | TRBDF2 | 1e-10 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | TRBDF2 | 1e-11 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | TRBDF2 | 1e-12 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp4 | 0.001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp4 | 0.0001 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp4 | 1e-05 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp4 | 1e-06 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp4 | 1e-07 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp4 | 1e-08 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp4 | 1e-09 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp4 | 1e-10 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp4 | 1e-11 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp4 | 1e-12 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | QNDF | 1e-12 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp3 | 0.001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp3 | 0.0001 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp3 | 1e-05 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp3 | 1e-06 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp3 | 1e-07 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp3 | 1e-08 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp3 | 1e-09 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp3 | 1e-10 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp3 | 1e-11 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp3 | 1e-12 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp47 | 0.001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp47 | 0.0001 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp47 | 1e-05 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp47 | 1e-06 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp47 | 1e-07 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp47 | 1e-08 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp47 | 1e-09 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp47 | 1e-10 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp47 | 1e-11 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | KenCarp47 | 1e-12 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Kvaerno4 | 0.001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Kvaerno4 | 0.0001 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Kvaerno4 | 1e-05 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Kvaerno4 | 1e-06 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Kvaerno4 | 1e-07 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Kvaerno4 | 1e-08 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Kvaerno4 | 1e-09 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Kvaerno4 | 1e-10 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Kvaerno4 | 1e-11 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Kvaerno4 | 1e-12 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Kvaerno5 | 0.001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Kvaerno5 | 0.0001 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Kvaerno5 | 1e-05 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Kvaerno5 | 1e-06 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Kvaerno5 | 1e-07 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Kvaerno5 | 1e-08 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Kvaerno5 | 1e-09 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Kvaerno5 | 1e-10 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Kvaerno5 | 1e-11 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | Kvaerno5 | 1e-12 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | NordsieckBDF | 0.001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | NordsieckBDF | 0.0001 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | NordsieckBDF | 1e-05 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | NordsieckBDF | 1e-06 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | NordsieckBDF | 1e-07 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | NordsieckBDF | 1e-08 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | NordsieckBDF | 1e-09 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | NordsieckBDF | 1e-10 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | NordsieckBDF | 1e-11 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | NordsieckBDF | 1e-12 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 0.001 | 0.1 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 0.0001 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 1e-05 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 1e-06 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 1e-07 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 1e-08 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 1e-09 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 1e-10 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 1e-11 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 1e-12 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| rodas | odeinterface | dense_output lane skipped: specification marks supports_dense = false |
| seulex | odeinterface | dense_output lane skipped: specification marks supports_dense = false |
| Rosenbrock32 | ordinarydiffeq | Rosenbrock32 does not support singular mass matrices (DAEs) |



# Benchmark Report: Cart Pendulum (Index-3)

## Lane: `:endpoint` (`:final`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| radau | 10/10 | 1.63e-14 | 0.000144 | order_13, adaptive, firk, odeinterface, stiff, reference, external, mass_matrix |
| FBDF | 10/10 | 5.83e-12 | 9.75e-05 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, reference, mass_matrix |
| Rodas5P | 10/10 | 5.5e-13 | 8.94e-05 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, reference, mass_matrix |
| Rosenbrock23 | 10/10 | 1.33e-08 | 8.49e-05 | order_2, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, reference, mass_matrix |
| TRBDF2 | 10/10 | 5.92e-07 | 9.92e-05 | order_2, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, reference, mass_matrix |
| rodas | 10/10 | 2.22e-13 | 0.000144 | order_4, adaptive, rosenbrock, odeinterface, stiff, external, mass_matrix |
| KenCarp4 | 10/10 | 6.5e-10 | 0.000115 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| QNDF | 10/10 | 3.77e-11 | 8.98e-05 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, mass_matrix |
| Rodas4P | 10/10 | 6.19e-13 | 8.89e-05 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| seulex | 10/10 | 1.75e-13 | 0.000159 | order_12, adaptive, extrapolation, odeinterface, stiff, external, mass_matrix |
| KenCarp3 | 10/10 | 3.66e-09 | 8.72e-05 | order_3, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| KenCarp47 | 10/10 | 7.86e-10 | 0.000122 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| Kvaerno4 | 10/10 | 3.15e-11 | 0.00011 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, mass_matrix |
| Kvaerno5 | 10/10 | 5.47e-11 | 0.000114 | order_5, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, mass_matrix |
| NordsieckBDF | 10/10 | 1.39e-10 | 8.91e-05 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, reference, mass_matrix |
| Rodas4 | 10/10 | 6.58e-14 | 9.03e-05 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| Rodas5 | 10/10 | 1.15e-13 | 9.13e-05 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| Rosenbrock32 | 10/10 | 7.81e-07 | 0.000105 | order_3, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| SDIRK2 | 10/10 | 1.56e-05 | 0.000105 | order_2, adaptive, implicit, ordinarydiffeq, sdirk, stiff, mass_matrix |
| Rodas5P (Static) | 10/10 | 5.51e-13 | 0.000291 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock |

## Lane: `:dense_output` (`:L2`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| radau | 10/10 | 0.000667 | 0.000266 | order_13, adaptive, firk, odeinterface, stiff, reference, external, mass_matrix |
| FBDF | 10/10 | 3.27e-12 | 0.000102 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, reference, mass_matrix |
| Rodas5P | 10/10 | 8.59e-13 | 8.98e-05 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, reference, mass_matrix |
| Rosenbrock23 | 10/10 | 6.15e-09 | 8.96e-05 | order_2, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, reference, mass_matrix |
| TRBDF2 | 10/10 | 3.2e-07 | 9.69e-05 | order_2, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, reference, mass_matrix |
| KenCarp4 | 10/10 | 2.56e-09 | 0.000115 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| QNDF | 10/10 | 6.13e-11 | 9.39e-05 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, mass_matrix |
| Rodas4P | 10/10 | 2.91e-12 | 8.94e-05 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| KenCarp3 | 10/10 | 2.32e-09 | 8.81e-05 | order_3, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| KenCarp47 | 10/10 | 1.07e-08 | 0.000122 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| Kvaerno4 | 10/10 | 4.39e-11 | 0.00011 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, mass_matrix |
| Kvaerno5 | 10/10 | 1.36e-08 | 0.000115 | order_5, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, mass_matrix |
| NordsieckBDF | 10/10 | 5.29e-11 | 8.85e-05 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, reference, mass_matrix |
| Rodas4 | 10/10 | 3.35e-12 | 9.15e-05 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| Rodas5 | 10/10 | 4.75e-13 | 9.11e-05 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| Rosenbrock32 | 10/10 | 4.43e-07 | 9.32e-05 | order_3, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| SDIRK2 | 10/10 | 1.03e-05 | 0.000108 | order_2, adaptive, implicit, ordinarydiffeq, sdirk, stiff, mass_matrix |
| Rodas5P (Static) | 10/10 | 8.48e-13 | 0.000292 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock |

## Failures and Timeouts

_No solver failures or timeouts recorded._

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| rodas | odeinterface | dense_output lane skipped: specification marks supports_dense = false |
| seulex | odeinterface | dense_output lane skipped: specification marks supports_dense = false |



# Benchmark Report: Electric Generator (Index-1)

## Lane: `:endpoint` (`:final`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| radau | 10/10 | 1.17e-12 | 0.000146 | order_13, adaptive, firk, odeinterface, stiff, reference, external, mass_matrix |
| FBDF | 10/10 | 2.98e-10 | 9.5e-05 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, reference, mass_matrix |
| Rodas5P | 10/10 | 1.07e-11 | 8.74e-05 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, reference, mass_matrix |
| Rosenbrock23 | 10/10 | 1.44e-09 | 8.41e-05 | order_2, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, reference, mass_matrix |
| TRBDF2 | 10/10 | 1.54e-07 | 9.71e-05 | order_2, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, reference, mass_matrix |
| rodas | 10/10 | 2.58e-14 | 0.000149 | order_4, adaptive, rosenbrock, odeinterface, stiff, external, mass_matrix |
| KenCarp4 | 10/10 | 1.46e-08 | 0.000115 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| QNDF | 10/10 | 1.38e-09 | 8.65e-05 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, mass_matrix |
| Rodas4P | 10/10 | 8.6e-12 | 8.36e-05 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| seulex | 10/10 | 1.17e-12 | 0.000148 | order_12, adaptive, extrapolation, odeinterface, stiff, external, mass_matrix |
| KenCarp3 | 10/10 | 4.82e-09 | 8.5e-05 | order_3, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| KenCarp47 | 10/10 | 3.08e-08 | 0.00012 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| Kvaerno4 | 10/10 | 5.68e-10 | 0.000107 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, mass_matrix |
| Kvaerno5 | 10/10 | 3.3e-09 | 0.000113 | order_5, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, mass_matrix |
| NordsieckBDF | 10/10 | 3.77e-09 | 8.5e-05 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, reference, mass_matrix |
| Rodas4 | 10/10 | 5.88e-14 | 8.8e-05 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| Rodas5 | 10/10 | 1.03e-10 | 8.48e-05 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| Rosenbrock32 | 10/10 | 4.94e-07 | 8.56e-05 | order_3, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| SDIRK2 | 10/10 | 1.52e-07 | 9.93e-05 | order_2, adaptive, implicit, ordinarydiffeq, sdirk, stiff, mass_matrix |
| Rodas5P (Static) | 10/10 | 1.07e-11 | 0.000228 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock |

## Lane: `:dense_output` (`:L2`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| radau | 10/10 | 0.00156 | 0.000272 | order_13, adaptive, firk, odeinterface, stiff, reference, external, mass_matrix |
| FBDF | 10/10 | 1.88e-10 | 9.42e-05 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, reference, mass_matrix |
| Rodas5P | 10/10 | 2.14e-11 | 8.89e-05 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, reference, mass_matrix |
| Rosenbrock23 | 10/10 | 2.63e-08 | 8.43e-05 | order_2, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, reference, mass_matrix |
| TRBDF2 | 10/10 | 2.21e-06 | 9.67e-05 | order_2, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, reference, mass_matrix |
| KenCarp4 | 10/10 | 5.19e-08 | 0.000115 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| QNDF | 10/10 | 1.3e-09 | 9.23e-05 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, mass_matrix |
| Rodas4P | 10/10 | 3.36e-11 | 8.54e-05 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| KenCarp3 | 10/10 | 1.45e-08 | 8.67e-05 | order_3, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| KenCarp47 | 10/10 | 1.88e-07 | 0.000121 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| Kvaerno4 | 10/10 | 6.22e-09 | 0.000105 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, mass_matrix |
| Kvaerno5 | 10/10 | 4.62e-07 | 0.000112 | order_5, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, mass_matrix |
| NordsieckBDF | 10/10 | 1.8e-09 | 8.66e-05 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, reference, mass_matrix |
| Rodas4 | 10/10 | 2.88e-11 | 8.56e-05 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| Rodas5 | 10/10 | 7.86e-11 | 8.6e-05 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| Rosenbrock32 | 10/10 | 1.12e-06 | 8.67e-05 | order_3, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| SDIRK2 | 10/10 | 1.66e-06 | 0.000102 | order_2, adaptive, implicit, ordinarydiffeq, sdirk, stiff, mass_matrix |
| Rodas5P (Static) | 10/10 | 2.14e-11 | 0.00023 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock |

## Failures and Timeouts

_No solver failures or timeouts recorded._

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| rodas | odeinterface | dense_output lane skipped: specification marks supports_dense = false |
| seulex | odeinterface | dense_output lane skipped: specification marks supports_dense = false |



# Benchmark Report: Mass-Spring (Index-3)

## Lane: `:endpoint` (`:final`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| FBDF | 10/10 | 6.51e-11 | 0.000154 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, reference, mass_matrix |
| Rodas5P | 10/10 | 3.17e-11 | 0.000151 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, reference, mass_matrix |
| Rosenbrock23 | 9/10 | 1.31e-06 | 0.000137 | order_2, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, reference, mass_matrix |
| TRBDF2 | 10/10 | 2.11e-06 | 0.000155 | order_2, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, reference, mass_matrix |
| KenCarp4 | 10/10 | 2.37e-09 | 0.000177 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| QNDF | 10/10 | 2.39e-09 | 0.00015 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, mass_matrix |
| Rodas4P | 10/10 | 6.34e-11 | 0.000144 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| KenCarp3 | 10/10 | 9.98e-09 | 0.000144 | order_3, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| KenCarp47 | 10/10 | 1.7e-09 | 0.000186 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| Kvaerno4 | 10/10 | 2.75e-10 | 0.000169 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, mass_matrix |
| Kvaerno5 | 10/10 | 2.18e-10 | 0.000173 | order_5, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, mass_matrix |
| NordsieckBDF | 10/10 | 2.57e-09 | 0.000144 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, reference, mass_matrix |
| Rodas4 | 10/10 | 2.5e-11 | 0.000142 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| Rodas5 | 10/10 | 5.55e-11 | 0.000145 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| SDIRK2 | 7/10 | 1.08e-07 | 0.000157 | order_2, adaptive, implicit, ordinarydiffeq, sdirk, stiff, mass_matrix |
| Rodas5P (Static) | 10/10 | 2.56e-11 | 0.00076 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock |

## Lane: `:dense_output` (`:L2`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| FBDF | 10/10 | 1.31e-10 | 0.000159 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, reference, mass_matrix |
| Rodas5P | 10/10 | 8.41e-10 | 0.000146 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, reference, mass_matrix |
| Rosenbrock23 | 9/10 | 6.01e-07 | 0.000145 | order_2, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, reference, mass_matrix |
| TRBDF2 | 10/10 | 3.3e-06 | 0.000162 | order_2, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, reference, mass_matrix |
| KenCarp4 | 10/10 | 0.000213 | 0.000176 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| QNDF | 10/10 | 3.76e-09 | 0.00015 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, mass_matrix |
| Rodas4P | 10/10 | 7.3e-10 | 0.000151 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| KenCarp3 | 10/10 | 7.94e-06 | 0.000142 | order_3, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| KenCarp47 | 10/10 | 0.000411 | 0.000184 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, mass_matrix |
| Kvaerno4 | 10/10 | 2.17e-05 | 0.000176 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, mass_matrix |
| Kvaerno5 | 10/10 | 0.00416 | 0.000179 | order_5, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, mass_matrix |
| NordsieckBDF | 10/10 | 3.92e-09 | 0.00014 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, reference, mass_matrix |
| Rodas4 | 10/10 | 6.75e-09 | 0.000145 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| Rodas5 | 10/10 | 2.98e-09 | 0.000148 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, mass_matrix |
| SDIRK2 | 7/10 | 5.37e-08 | 0.000167 | order_2, adaptive, implicit, ordinarydiffeq, sdirk, stiff, mass_matrix |
| Rodas5P (Static) | 10/10 | 8.86e-10 | 0.000716 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock |

## Failures and Timeouts

| Lane | Algorithm | abstol | reltol | Status | Detail |
|:--|:--|--:|--:|:--|:--|
| endpoint | Rosenbrock23 | 1e-12 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 1e-06 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 1e-09 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | SDIRK2 | 1e-12 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| dense_output | Rosenbrock23 | 1e-12 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 1e-06 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 1e-09 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |
| dense_output | SDIRK2 | 1e-12 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, L2=NaN) |

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| radau | odeinterface | excluded by profile/caller |
| rodas | odeinterface | excluded by profile/caller |
| seulex | odeinterface | excluded by profile/caller |
| Rosenbrock32 | ordinarydiffeq | Rosenbrock32 does not support singular mass matrices (DAEs) |





## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/DAE","LinearDAE.jmd")
```

Computer Information:

```
Julia Version 1.12.7
Commit 6d172b025e4 (2026-08-15 08:05 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 28 × AMD Ryzen 9 5950X 16-Core Processor
  WORD_SIZE: 64
  LLVM: libLLVM-18.1.7 (ORCJIT, znver3)
  GC: Built with stock GC
Threads: 28 default, 1 interactive, 28 GC (on 28 virtual cores)
Environment:
  JULIA_NUM_THREADS = auto

```

Package Information:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/DAE/Project.toml`
  [165a45c3] DASKR v3.2.3
  [e993076c] DASSL v3.2.1
⌃ [f3b72e0c] DiffEqDevTools v3.13.0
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
  [a6db7da4] SciMLLogging v2.1.1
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
  [e993076c] DASSL v3.2.1
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [8bb1440f] DelimitedFiles v1.9.1
  [2b5f629d] DiffEqBase v7.23.3
⌃ [459566f4] DiffEqCallbacks v4.20.1
⌃ [f3b72e0c] DiffEqDevTools v3.13.0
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
  [31c91b34] SciMLBenchmarks v0.2.3
  [19f34311] SciMLJacobianOperators v0.1.21
  [a6db7da4] SciMLLogging v2.1.1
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

