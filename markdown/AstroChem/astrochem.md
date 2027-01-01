---
author: "Gijs Vermariën and Chris Rackauckas"
title: "AstroChem Work-Precision Diagrams"
---
```julia
using Catalyst
using SciMLLogging
using OrdinaryDiffEq
using OrdinaryDiffEqBDF, OrdinaryDiffEqExtrapolation, OrdinaryDiffEqFIRK, OrdinaryDiffEqRosenbrock, OrdinaryDiffEqSDIRK
using Plots
using Symbolics
using DiffEqDevTools
using Sundials, ODEInterface, ODEInterfaceDiffEq, LSODA
using RecursiveFactorization
```




The benchmark suites are generated automatically via `DiffEqDevTools.autobenchmark`
with `StiffODE`, discovering loaded solvers from `SciMLBase.alg_spec` metadata.

## Without Temperature Dynamics

```julia
# Some basic astrochemistry constants:
# u_vec = [H2 O C O⁺ OH⁺ H H2O⁺ H3O⁺ E H2O OH C⁺ CO CO⁺ H⁺ HCO⁺ T]
# println(u_vec)
# @species 
kboltzmann = 1.38064852e-16  # erg / K
pmass = 1.6726219e-24  # g
# dust2gas = 1e-2 # ratio
mu = 2.34
seconds_per_year = 3600 * 24 * 365
gamma_ad = 1.4
gnot = 1e1
# Simulation parameters:
number_density = 1e5
# dust2gas = 0.01
minimum_fractional_density = 1e-30 * number_density

# @register_symbolic get_heating(H, H2, E, tgas, ntot, dust2gas)
function get_heating(H, H2, E, tgas, ntot, dust2gas)
    """
       get_heating(x, tgas, cr_rate, gnot)

    Calculate the total heating rate based on various processes.

    ## Arguments
    - `x`: Dict{String, Float64} — A dictionary containing the abundances of different species:
        - `"H"`: Abundance of hydrogen
        - `"H2"`: Abundance of molecular hydrogen
        - `"E"`: Abundance of electrons
        - `"dust2gas"`: Dust-to-gas ratio
    - `tgas`: Float64 — Gas temperature
    - `cr_rate`: Float64 — Cosmic ray ionization rate
    - `gnot`: Float64 — Scaling factor for cosmic ray ionization rate

    ## Returns
    - Float64 — Total heating rate considering cosmic ray ionization and photoelectric heating processes.
    """

    rate_H2 = 5.68e-11 * gnot
    heats = [
        cosmic_ionisation_rate * (5.5e-12 * H + 2.5e-11 * H2),
        get_photoelectric_heating(H, E, tgas, gnot, ntot, dust2gas),
        6.4e-13 * rate_H2 * H2
    ]

    return sum(heats)
end

# @register_symbolic get_photoelectric_heating(H, E, tgas, gnot, ntot, dust2gas)
function get_photoelectric_heating(H, E, tgas, gnot, ntot, dust2gas)
    """
       get_photoelectric_heating(x, tgas, gnot)

    Calculate the photoelectric heating rate due to dust grains.

    ## Arguments
    - `x`: Dict{String, Float64} — A dictionary containing the abundances of different species:
        - `"H"`: Abundance of hydrogen
        - `"H2"`: Abundance of molecular hydrogen
        - `"E"`: Abundance of electrons
    - `tgas`: Float64 — Gas temperature
    - `gnot`: Float64 — Scaling factor for cosmic ray ionization rate

    ## Returns
    - Float64 — Photoelectric heating rate based on dust recombination and ionization processes.
    """
    # ntot = sum(x)
    bet = 0.735 * tgas^(-0.068)
    psi = (E>0) * gnot * sqrt(tgas) / E

    # grains recombination cooling
    recomb_cool = 4.65e-30 * tgas^0.94 * psi^bet * E * H

    eps = 4.9e-2 / (1 + 4e-3 * psi^0.73) + 3.7e-2 * (tgas * 1e-4)^0.7 / (1 + 2e-4 * psi)

    # net photoelectric heating
    return (1.3e-24 * eps * gnot * ntot - recomb_cool) * dust2gas
end

# @register_symbolic get_cooling(H, H2, O, E, tgas)
function get_cooling(H, H2, O, E, tgas)
    """
       get_cooling(x, tgas)

    Calculate the total cooling rate based on various processes.

    ## Arguments
    - `x`: Dict{String, Float64} — A dictionary containing the abundances of different species:
        - `"H"`: Abundance of hydrogen
        - `"E"`: Abundance of electrons
        - `"O"`: Abundance of oxygen
        - `"H2"`: Abundance of molecular hydrogen
    - `tgas`: Float64 — Gas temperature

    ## Returns
    - Float64 — Total cooling rate considering Lyman-alpha, OI 630nm, and H2 cooling processes.
    """

    cool = 7.3e-19 * H * E * exp(-118400.0 / tgas)  # Ly-alpha
    cool += 1.8e-24 * O * E * exp(-22800 / tgas)  # OI 630nm
    cool += cooling_H2(H, H2, tgas) # H2 cooling by dissociation and recombination
    return cool
end

@register_symbolic cooling_H2(H, H2, temp)
function cooling_H2(H, H2, temp)
    """
       cooling_H2(x, temp)

    Calculate the cooling rate for molecular hydrogen (H2) at a given temperature.

    ## Arguments
    - `x`: Dict{String, Float64} — A dictionary containing the abundances of different species:
        - `"H"`: Abundance of hydrogen
        - `"H2"`: Abundance of molecular hydrogen
    - `temp`: Float64 — Gas temperature

    ## Returns
    - Float64 — Cooling rate due to molecular hydrogen (H2) dissociation and recombination processes.
    """
    t3 = temp * 1e-3  # (T/1000)
    logt3 = log10(t3)

    logt32 = logt3 * logt3
    logt33 = logt32 * logt3
    logt34 = logt33 * logt3
    logt35 = logt34 * logt3
    logt36 = logt35 * logt3
    logt37 = logt36 * logt3
    logt38 = logt37 * logt3

    if temp < 2e3
        HDLR = (9.5e-22 * t3^3.76) / (1.0 + 0.12 * t3^2.1) * exp(-((0.13 / t3)^3)) +
               3.0e-24 * exp(-0.51 / t3)
        HDLV = 6.7e-19 * exp(-5.86 / t3) + 1.6e-18 * exp(-11.7 / t3)
        HDL = HDLR + HDLV
    elseif 2e3 <= temp <= 1e4
        HDL = 1e1^(
            -2.0584225e1
            +
            5.0194035 * logt3
            -
            1.5738805 * logt32
            -
            4.7155769 * logt33
            + 2.4714161 * logt34
            + 5.4710750 * logt35
            -
            3.9467356 * logt36
            -
            2.2148338 * logt37
            +
            1.8161874 * logt38
        )
    else
        HDL = 5.531333679406485e-19
    end

    if temp <= 1e2
        f = 1e1^(
            -16.818342e0
            + 3.7383713e1 * logt3
            + 5.8145166e1 * logt32
            + 4.8656103e1 * logt33
            + 2.0159831e1 * logt34
            + 3.8479610e0 * logt35
        )
    elseif 1e2 < temp <= 1e3
        f = 1e1^(
            -2.4311209e1
            +
            3.5692468e0 * logt3
            -
            1.1332860e1 * logt32
            -
            2.7850082e1 * logt33
            -
            2.1328264e1 * logt34
            -
            4.2519023e0 * logt35
        )
    elseif 1e3 < temp <= 6e3
        f = 1e1^(
            -2.4311209e1
            +
            4.6450521e0 * logt3
            -
            3.7209846e0 * logt32
            +
            5.9369081e0 * logt33
            -
            5.5108049e0 * logt34
            +
            1.5538288e0 * logt35
        )
    else
        f = 1.862314467912518e-22
    end

    LDL = f * H

    if LDL * HDL == 0.0
        return 0.0
    end

    cool = H2 / (1.0 / HDL + 1.0 / LDL)

    return cool
end

function get_heating_cooling(
        T, H2, O, C, O⁺, OH⁺, H, H2O⁺, H3O⁺, E, H2O, OH, C⁺, CO, CO⁺, H⁺, HCO⁺, dust2gas)
    ntot = get_ntot(H2, O, C, O⁺, OH⁺, H, H2O⁺, H3O⁺, E, H2O, OH, C⁺, CO, CO⁺, H⁺, HCO⁺)
    return (gamma_ad - 1e0) *
           (get_heating(H, H2, E, T, ntot, dust2gas) - get_cooling(H, H2, O, E, T)) /
           kboltzmann / ntot
end

function get_ntot(H2, O, C, O⁺, OH⁺, H, H2O⁺, H3O⁺, E, H2O, OH, C⁺, CO, CO⁺, H⁺, HCO⁺)
    return sum([H2 O C O⁺ OH⁺ H H2O⁺ H3O⁺ E H2O OH C⁺ CO CO⁺ H⁺ HCO⁺])
end

ka_reaction(Tgas, α = 1.0, β = 1.0, γ = 0.0) = α*(Tgas/300)^β*exp(−γ / Tgas)

# CONTINUE HERE
# Try this: https://docs.sciml.ai/Catalyst/stable/catalyst_functionality/constraint_equations/#Coupling-ODE-constraints-via-directly-building-a-ReactionSystem

@independent_variables t
@variables T(t) = 100.0 # Define the variables before the species!
@species H2(t) O(t) C(t) O⁺(t) OH⁺(t) H(t) H2O⁺(t) H3O⁺(t) E(t) H2O(t) OH(t) C⁺(t) CO(t) CO⁺(t) H⁺(t) HCO⁺(t)
@parameters cosmic_ionisation_rate radiation_field dust2gas

D = Differential(t)
reaction_equations = [
    (@reaction 1.6e-9, $O⁺ + $H2 --> $OH⁺ + $H),
    (@reaction 1e-9, $OH⁺ + $H2 --> $H2O⁺ + $H),
    (@reaction 6.1e-10, $H2O⁺ + $H2 --> $H3O⁺ + $H),
    (@reaction ka_reaction(T, 1.1e-7, -1/2), $H3O⁺ + $E --> $H2O + $H),
    (@reaction ka_reaction(T, 8.6e-8, -1/2), $H2O⁺ + $E --> $OH + $H),
    (@reaction ka_reaction(T, 3.9e-8, -1/2), $H2O⁺ + $E --> $O + $H2),
    (@reaction ka_reaction(T, 6.3e-9, -0.48), $OH⁺ + $E --> $O + $H),
    (@reaction ka_reaction(T, 3.4e-12, -0.63), $O⁺ + $E --> $O),
    (@reaction 2.8 * cosmic_ionisation_rate, $O --> $O⁺ + $E),
    (@reaction 2.62 * cosmic_ionisation_rate, $C --> $C⁺ + $E),
    (@reaction 5.0 * cosmic_ionisation_rate, $CO --> $C + $O),
    (@reaction ka_reaction(T, 4.4e-12, -0.61), $C⁺ + $E --> $C),
    (@reaction ka_reaction(T, 1.15e-10, -0.339), $C⁺ + $OH --> CO + $H),
    (@reaction 9.15e-10 * (0.62 + 0.4767 * 5.5 * sqrt(300 / T)), $C⁺ + $OH --> $CO⁺ + $H),
    (@reaction 4e-10, $CO⁺ + $H --> $CO + $H⁺),
    (@reaction 7.28e-10, $CO⁺ + $H2 --> $HCO⁺ + $H),
    (@reaction ka_reaction(T, 2.8e-7, -0.69), $HCO⁺ + $E --> $CO + $H),
    (@reaction ka_reaction(T, 3.5e-12, -0.7), $H⁺ + $E --> $H),
    (@reaction 2.121e-17 * dust2gas / 1e-2, $H + $H --> $H2),
    (@reaction 1e-1 * cosmic_ionisation_rate, $H2 --> $H + $H),
    (@reaction 3.39e-10 * radiation_field, $C --> $C⁺ + $E),
    (@reaction 2.43e-10 * radiation_field, $CO --> $C + $O),
    (@reaction 7.72e-10 * radiation_field, $H2O --> $OH + $H)    # (D(T) ~ get_heating_cooling(T, H2, O, C, O⁺, OH⁺, H, H2O⁺, H3O⁺, E, H2O, OH, C⁺, CO, CO⁺, H⁺, HCO⁺, dust2gas)) 
]

@named system = ReactionSystem(reaction_equations, t)

u0 = [:H2 => number_density, :O => number_density*2e-4, :C => number_density*1e-4,
    :O⁺=>minimum_fractional_density, :OH⁺=>minimum_fractional_density,
    :H => minimum_fractional_density, :H2O⁺ => minimum_fractional_density,
    :H3O⁺=>minimum_fractional_density, :E=>minimum_fractional_density,
    :H2O=>minimum_fractional_density, :OH=>minimum_fractional_density,
    :C⁺=>minimum_fractional_density, :CO=>minimum_fractional_density,
    :CO⁺=>minimum_fractional_density, :H⁺=>minimum_fractional_density,
    :HCO⁺ => minimum_fractional_density, :T => 100.0]

tspan = (0.0, 1e6*seconds_per_year)

params = [dust2gas => 0.01, radiation_field => 1e-1, cosmic_ionisation_rate => 1e-17]

println("Attempting to solve the ODE...")

sys = ode_model(complete(system))
# oprob = ODEProblemExpr(sys, [], tspan, params)

ssys = structural_simplify(sys)
```

```
Attempting to solve the ODE...
Model system:
Equations (16):
  16 standard: see equations(system)
Unknowns (16): see unknowns(system)
  O⁺(t)
  H2(t)
  OH⁺(t)
  H(t)
  ⋮
Parameters (4): see parameters(system)
  T
  cosmic_ionisation_rate
  dust2gas
  radiation_field
```



```julia
oprob = ODEProblem(ssys, merge(Dict{Any, Any}(u0), Dict{Any, Any}(params)), tspan)
println("ODEProblem created successfully.")
sol = solve(oprob, Rodas5()) # Rodas5()) # Tsit5()

# Generate a tight-tolerance reference solution
refsol = solve(oprob, Rodas5P(), abstol = 1e-14, reltol = 1e-14)
```

```
ODEProblem created successfully.
retcode: Success
Interpolation: specialized 4th (Rodas6P = 5th) order "free" stiffness-aware
 interpolation
t: 977-element Vector{Float64}:
     0.0
     0.06082607907396814
     1.229171955447668
    12.912630719184667
   113.88277823347391
   707.7691154666559
  2844.6587610462457
  6040.284582743488
  9980.23611290047
 15188.69982533134
     ⋮
     2.0144482634872902e13
     2.1526073166378168e13
     2.2930462373518484e13
     2.4362746536339824e13
     2.5818919216339492e13
     2.729521835419074e13
     2.88066115476245e13
     3.034377054439344e13
     3.1536e13
u: 977-element Vector{Vector{Float64}}:
 [1.0e-25, 100000.0, 1.0e-25, 1.0e-25, 1.0e-25, 1.0e-25, 1.0e-25, 1.0e-25, 
1.0e-25, 20.0, 10.0, 1.0e-25, 1.0e-25, 1.0e-25, 1.0e-25, 1.0e-25]
 [3.4062438630386e-17, 100000.0, 1.6585069951163527e-22, 1.216521598064504e
-14, 1.0033630285797331e-25, 1.0000037135125647e-25, 2.0620090805091148e-11
, 9.999999999953043e-26, 1.0000000000046958e-25, 20.0, 9.99999999997938, 2.
062005674248678e-11, 9.99999999998522e-26, 9.999955718712477e-26, 1.0e-25, 
1.0000044281287524e-25]
 [6.882686128941345e-16, 100000.0, 6.767958348646245e-20, 2.458344587746652
e-13, 2.8730174327549605e-24, 1.0005947892198404e-25, 4.166903032674292e-10
, 9.999999999051079e-26, 1.0000000000948927e-25, 19.999999999999996, 9.9999
99999583311, 4.1668961493113254e-10, 9.999999999701312e-26, 9.9991052028519
19e-26, 1.0e-25, 1.0000894797148081e-25]
 [7.223608570186277e-15, 100000.0, 7.461420306318696e-18, 2.582533611682799
e-12, 3.2119181733692947e-21, 7.326734499751503e-25, 4.377392427028017e-9, 
9.999999990031619e-26, 1.0000000010509517e-25, 19.999999999999993, 9.999999
995622616, 4.377385195954844e-9, 9.999999996862394e-26, 9.99060402182374e-2
6, 1.0e-25, 1.0009395978176092e-25]
 [6.319684472185919e-14, 99999.99999999999, 5.753217212209104e-16, 2.277713
5350954505e-11, 2.1855653236493427e-18, 3.8027417083435176e-21, 3.860635535
8269505e-8, 9.999999966480992e-26, 1.0000028752946513e-25, 19.9999999999999
32, 9.999999961393707, 3.860629158391365e-8, 9.999999972339639e-26, 9.91743
6065379278e-26, 1.0e-25, 1.0082563934607618e-25]
 [3.747324046905505e-13, 99999.99999999991, 2.1112529558681416e-14, 1.41575
95262540606e-10, 5.00308721728384e-16, 5.4616907499688056e-18, 2.3993430905
099553e-7, 1.0003007418307437e-25, 1.0255323062051095e-25, 19.9999999999996
02, 9.999999760066085, 2.3993391270029276e-7, 9.999999828536361e-26, 9.4977
93432728616e-26, 9.999999999999993e-26, 1.050220656675094e-25]
 [1.2797549552167566e-12, 99999.9999999997, 2.8457406379194827e-13, 5.69274
9314935838e-10, 2.7434440989417764e-14, 1.2454461824386424e-15, 9.643416118
06589e-7, 2.1180775124491795e-25, 2.425577130593082e-24, 19.999999999998405
, 9.999999035659979, 9.643400187976868e-7, 9.999999318005503e-26, 8.1294554
03352161e-26, 9.999999999999898e-26, 1.187054458781779e-25]
 [2.16848487345842e-12, 99999.99999999936, 9.880690538715798e-13, 1.2095177
993236304e-9, 2.0520259589982742e-13, 2.080284294291859e-14, 2.047661229018
745e-6, 8.722046434942975e-24, 8.194774290806163e-23, 19.999999999996618, 9
.999997952342152, 2.0476578464593905e-6, 9.99999858087969e-26, 6.4420859051
63948e-26, 9.999999999999544e-26, 1.3557914118810563e-25]
 [2.7911239442008906e-12, 99999.99999999897, 1.985801407075363e-12, 1.99977
97605294056e-9, 6.892840731886264e-13, 1.2272279725729977e-13, 3.3833076736
90252e-6, 1.4360992484933111e-22, 7.894560347586819e-22, 19.99999999999441,
 9.999996616697912, 3.3833020847580413e-6, 9.999997781991943e-26, 4.8356921
40981378e-26, 9.999999999998749e-26, 1.5164309659340548e-25]
 [3.1919298867785313e-12, 99999.99999999843, 3.1517297426325565e-12, 3.0457
057422008706e-9, 1.6719894247522605e-12, 4.900228389292263e-13, 5.148980400
301408e-6, 1.3834009452372882e-21, 4.728463174396773e-21, 19.99999999999149
5, 9.9999948510281, 5.148971894629543e-6, 9.999997650787015e-26, 3.30969186
0371889e-26, 9.999999999997091e-26, 1.6690335806123322e-25]
 ⋮
 [3.5000660703234983e-12, 99997.94235668243, 5.5973512613380924e-12, 4.1152
723389983805, 9.028265807327603e-12, 6.270282296748009e-10, 4.6098291446946
12, 7.1335865640748e-6, 2.4710694058475443e-8, 19.999969922702142, 5.390530
6359230005, 4.609446445721452, 2.2918152966326217e-5, 7.388756187064258e-12
, 3.4887768371256536e-10, 1.9527077620450575e-10]
 [3.5000710033416706e-12, 99997.8014189713, 5.597359136212948e-12, 4.397147
761232758, 9.028277766237707e-12, 6.270258552883742e-10, 4.609846210021266,
 7.1335859591440635e-6, 2.4710742680308242e-8, 19.99996992270334, 5.3905398
34266245, 4.6094372473788345, 2.291815232685619e-5, 7.388754950992433e-12, 
3.7280681521249076e-10, 1.952697454441498e-10]
 [3.5000760164673576e-12, 99997.65819297299, 5.597367138965505e-12, 4.68359
9757811456, 9.028289919198982e-12, 6.270234417388431e-10, 4.609863556979826
, 7.133585344272918e-6, 2.471079210460096e-8, 19.999969922704555, 5.3905491
84373683, 4.60942789727211, 2.2918151676878055e-5, 7.388753694811444e-12, 3
.971242822280133e-10, 1.9526869776204718e-10]
 [3.5000811277336276e-12, 99997.51216350113, 5.5973752983826986e-12, 4.9756
58701508518, 9.028302309909624e-12, 6.270209802691369e-10, 4.60988124852062
, 7.133584717235379e-6, 2.4710842510715446e-8, 19.9999699227058, 5.39055872
0173778, 4.609418361472707, 2.2918151014038683e-5, 7.388752413997935e-12, 4
.219175452278549e-10, 1.9526762936654517e-10]
 [3.5000863226721673e-12, 99997.3637439398, 5.597383591367544e-12, 5.272497
82413145, 9.028314903276134e-12, 6.270184777659144e-10, 4.609899235157516, 
7.133584079791091e-6, 2.4710893757664027e-8, 19.999969922707066, 5.39056841
4991178, 4.609408666655934, 2.2918150340198237e-5, 7.38875111217244e-12, 4.
4711640852005377e-10, 1.952665432571697e-10]
 [3.5000915876930764e-12, 99997.21332257241, 5.597391996225334e-12, 5.57334
0558883776, 9.028327666335218e-12, 6.27015940695667e-10, 4.609917470422818,
 7.133583433592526e-6, 2.471094571305863e-8, 19.999969922708345, 5.39057824
37779175, 4.609398837869796, 2.2918149657103485e-5, 7.388749792735542e-12, 
4.726549399935221e-10, 1.9526544225067877e-10]
 [3.500096975976323e-12, 99997.05938007512, 5.5974005978499135e-12, 5.88122
555343883, 9.028340727978897e-12, 6.270133433375741e-10, 4.609936139198014,
 7.133582772094785e-6, 2.471099890366569e-8, 19.999969922709656, 5.39058830
6182558, 4.609388775465763, 2.291814895783586e-5, 7.388748442354216e-12, 4.
987910790406218e-10, 1.9526431519721588e-10]
 [3.5001024540419028e-12, 99996.90287299504, 5.5974093427947674e-12, 6.1942
39713599458, 9.028354007023363e-12, 6.27010701724117e-10, 4.609955126261868
, 7.133582099388045e-6, 2.471105300120816e-8, 19.999969922710985, 5.3905985
400985905, 4.609378541550312, 2.2918148246719032e-5, 7.388747069412436e-12,
 5.253624117407304e-10, 1.9526316906723747e-10]
 [3.500106701349836e-12, 99996.7815287164, 5.59741612300862e-12, 6.43692827
0871379, 9.028364302489391e-12, 6.270086528899966e-10, 4.609969852758916, 7
.133581577682398e-6, 2.4711094959688146e-8, 19.99996992271202, 5.3906064775
62864, 4.609370604086576, 2.2918147695225007e-5, 7.388746004886036e-12, 5.4
596375163102e-10, 1.9526228022174257e-10]
```



```julia
abstols = 1.0 ./ 10.0 .^ (7:13)
reltols = 1.0 ./ 10.0 .^ (4:10)

profile = StiffODE(
    coverage = :comprehensive,
    outputs = (:endpoint,),
    external = :available,
    include_static = false,
    reference_ids = (:rodas5p, :fbdf, :nordsieckbdf),
    # On Julia 1.12, WorkPrecisionSet does not forward erase_callbacks = false,
    # so LSODA rejects the erased callback.
    exclude = [:lsoda],
    abstols = abstols,
    reltols = reltols,
    maxiters = Int(1e5),
    numruns = 10,
    timeout = 120.0,
)
report = autobenchmark(
    oprob, profile;
    reference = refsol,
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "AstroChem",
    verbose = SciMLLogging.None(),
)
for view in plot_views(report; lanes = (:endpoint,))
    display(plot(view))
end
```

![](figures/astrochem_4_1.png)
![](figures/astrochem_4_2.png)
![](figures/astrochem_4_3.png)
![](figures/astrochem_4_4.png)
![](figures/astrochem_4_5.png)
![](figures/astrochem_4_6.png)
![](figures/astrochem_4_7.png)
![](figures/astrochem_4_8.png)
![](figures/astrochem_4_9.png)

```julia
Base.Text(report_summary_markdown(report))
```

# Benchmark Report: AstroChem

## Lane: `:endpoint` (`:final`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| radau | 7/7 | 5.64e-11 | 0.000333 | order_13, adaptive, firk, odeinterface, stiff, reference, external |
| FBDF | 7/7 | 2.1e-08 | 0.000236 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, reference |
| RadauIIA5 | 7/7 | 5.32e-11 | 0.000349 | order_5, adaptive, implicit, ordinarydiffeq, firk, stiff, recommended |
| Rodas5P | 7/7 | 4.89e-11 | 0.000271 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, reference |
| Rosenbrock23 | 7/7 | 8.52e-09 | 0.000241 | order_2, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, reference |
| TRBDF2 | 1/7 | 4.7e-11 | 0.109 | order_2, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, reference |
| CVODE_BDF | 7/7 | 5e-10 | 0.000175 | order_5, adaptive, bdf, multistep, sundials, stiff, reference, external |
| rodas | 7/7 | 7.16e-11 | 0.000325 | order_4, adaptive, rosenbrock, odeinterface, stiff, external |
| KenCarp4 | 3/7 | 2.18e-10 | 0.022 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff |
| QNDF | 7/7 | 2.55e-10 | 0.000224 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff |
| Rodas4P | 7/7 | 6.03e-11 | 0.000271 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff |
| seulex | 7/7 | 7.93e-11 | 0.000244 | order_12, adaptive, extrapolation, odeinterface, stiff, external |
| ImplicitEulerExtrapolation | 7/7 | 7.55e-11 | 0.000188 | adaptive, implicit, ordinarydiffeq, extrapolation, stiff |
| KenCarp47 | 0/7 | — | — | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff |
| Kvaerno5 | 3/7 | 3.54e-10 | 0.0707 | order_5, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff |
| NordsieckBDF | 7/7 | 6.18e-10 | 0.000186 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, reference |

## Failures and Timeouts

| Lane | Algorithm | abstol | reltol | Status | Detail |
|:--|:--|--:|--:|:--|:--|
| endpoint | TRBDF2 | 1e-07 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | TRBDF2 | 1e-08 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | TRBDF2 | 1e-09 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | TRBDF2 | 1e-11 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | TRBDF2 | 1e-12 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | TRBDF2 | 1e-13 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp4 | 1e-09 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp4 | 1e-11 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp4 | 1e-12 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp4 | 1e-13 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp47 | 1e-07 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp47 | 1e-08 | 1e-05 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp47 | 1e-09 | 1e-06 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp47 | 1e-10 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp47 | 1e-11 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp47 | 1e-12 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp47 | 1e-13 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Kvaerno5 | 1e-07 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Kvaerno5 | 1e-11 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Kvaerno5 | 1e-12 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Kvaerno5 | 1e-13 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| lsoda | lsoda | excluded by profile/caller |






## With Temperature Dynamics

```julia
@variables T(t) = 100.0
D = Differential(t)
# Interpolate T-dependent rates so @reaction does not also treat T as a parameter.
k_H3O_E = ka_reaction(T, 1.1e-7, -1/2)
k_H2O_E_OH = ka_reaction(T, 8.6e-8, -1/2)
k_H2O_E_O = ka_reaction(T, 3.9e-8, -1/2)
k_OH_E = ka_reaction(T, 6.3e-9, -0.48)
k_O_E = ka_reaction(T, 3.4e-12, -0.63)
k_Cp_E = ka_reaction(T, 4.4e-12, -0.61)
k_Cp_OH_CO = ka_reaction(T, 1.15e-10, -0.339)
k_Cp_OH_COp = 9.15e-10 * (0.62 + 0.4767 * 5.5 * sqrt(300 / T))
k_HCO_E = ka_reaction(T, 2.8e-7, -0.69)
k_Hp_E = ka_reaction(T, 3.5e-12, -0.7)
reaction_equations = [
    (@reaction 1.6e-9, $O⁺ + $H2 --> $OH⁺ + $H),
    (@reaction 1e-9, $OH⁺ + $H2 --> $H2O⁺ + $H),
    (@reaction 6.1e-10, $H2O⁺ + $H2 --> $H3O⁺ + $H),
    (@reaction $k_H3O_E, $H3O⁺ + $E --> $H2O + $H),
    (@reaction $k_H2O_E_OH, $H2O⁺ + $E --> $OH + $H),
    (@reaction $k_H2O_E_O, $H2O⁺ + $E --> $O + $H2),
    (@reaction $k_OH_E, $OH⁺ + $E --> $O + $H),
    (@reaction $k_O_E, $O⁺ + $E --> $O),
    (@reaction 2.8 * cosmic_ionisation_rate, $O --> $O⁺ + $E),
    (@reaction 2.62 * cosmic_ionisation_rate, $C --> $C⁺ + $E),
    (@reaction 5.0 * cosmic_ionisation_rate, $CO --> $C + $O),
    (@reaction $k_Cp_E, $C⁺ + $E --> $C),
    (@reaction $k_Cp_OH_CO, $C⁺ + $OH --> CO + $H),
    (@reaction $k_Cp_OH_COp, $C⁺ + $OH --> $CO⁺ + $H),
    (@reaction 4e-10, $CO⁺ + $H --> $CO + $H⁺),
    (@reaction 7.28e-10, $CO⁺ + $H2 --> $HCO⁺ + $H),
    (@reaction $k_HCO_E, $HCO⁺ + $E --> $CO + $H),
    (@reaction $k_Hp_E, $H⁺ + $E --> $H),
    (@reaction 2.121e-17 * dust2gas / 1e-2, $H + $H --> $H2),
    (@reaction 1e-1 * cosmic_ionisation_rate, $H2 --> $H + $H),
    (@reaction 3.39e-10 * radiation_field, $C --> $C⁺ + $E),
    (@reaction 2.43e-10 * radiation_field, $CO --> $C + $O),
    (@reaction 7.72e-10 * radiation_field, $H2O --> $OH + $H),
    (D(T) ~ get_heating_cooling(
        T, H2, O, C, O⁺, OH⁺, H, H2O⁺, H3O⁺, E, H2O, OH, C⁺, CO, CO⁺, H⁺, HCO⁺, dust2gas))
]

@named system = ReactionSystem(reaction_equations, t)

u0 = [:H2 => number_density, :O => number_density*2e-4, :C => number_density*1e-4,
    :O⁺=>minimum_fractional_density, :OH⁺=>minimum_fractional_density,
    :H => minimum_fractional_density, :H2O⁺ => minimum_fractional_density,
    :H3O⁺=>minimum_fractional_density, :E=>minimum_fractional_density,
    :H2O=>minimum_fractional_density, :OH=>minimum_fractional_density,
    :C⁺=>minimum_fractional_density, :CO=>minimum_fractional_density,
    :CO⁺=>minimum_fractional_density, :H⁺=>minimum_fractional_density,
    :HCO⁺ => minimum_fractional_density, :T => 100.0]

tspan = (0.0, 1e6*seconds_per_year)

params = [dust2gas => 0.01, radiation_field => 1e-1, cosmic_ionisation_rate => 1e-17]

println("Attempting to solve the ODE...")

sys = ode_model(complete(system))
# oprob = ODEProblemExpr(sys, [], tspan, params)

ssys = structural_simplify(sys)

oprob = ODEProblem(ssys, merge(Dict{Any, Any}(u0), Dict{Any, Any}(params)), tspan)
println("ODEProblem created successfully.")
refsol = solve(oprob, Rodas5P(), abstol = 1e-14, reltol = 1e-14)
```

```
Attempting to solve the ODE...
ODEProblem created successfully.
retcode: Success
Interpolation: specialized 4th (Rodas6P = 5th) order "free" stiffness-aware
 interpolation
t: 11475-element Vector{Float64}:
    0.0
    0.03306297961107439
    0.12617696833110145
    1.057316855531372
    6.191301052900895
   26.88348873708194
   91.83684923350933
  260.53021662194794
  634.79236809892
 1373.6507494864936
    ⋮
    3.150662746774097e13
    3.1510741573627777e13
    3.1514855679514586e13
    3.1518969785401395e13
    3.1523083891288203e13
    3.152719799717501e13
    3.153131210306182e13
    3.153542620894863e13
    3.1536e13
u: 11475-element Vector{Vector{Float64}}:
 [1.0e-25, 100000.0, 1.0e-25, 1.0e-25, 1.0e-25, 1.0e-25, 1.0e-25, 1.0e-25, 
1.0e-25, 20.0, 10.0, 1.0e-25, 1.0e-25, 1.0e-25, 1.0e-25, 1.0e-25, 100.0]
 [1.851521970869178e-17, 100000.0, 4.907345567696503e-23, 6.61259597128843e
-15, 1.000541025692682e-25, 1.0000020171151974e-25, 1.120837726591731e-11, 
9.999999999974476e-26, 1.0000000000025525e-25, 20.0, 9.999999999988791, 1.1
208358750648673e-11, 9.999999999991965e-26, 9.999975930179811e-26, 1.0e-25,
 1.000002406982019e-25, 100.00000003481105]
 [7.065838912611004e-17, 100000.0, 7.133363059488448e-22, 2.523539437956275
4e-14, 1.0300029434488718e-25, 1.0000077545362807e-25, 4.277409598162033e-1
1, 9.999999999902593e-26, 1.0000000000097408e-25, 20.0, 9.999999999957225, 
4.277402532251791e-11, 9.999999999969339e-26, 9.999908143588938e-26, 1.0e-2
5, 1.0000091856411062e-25, 100.00000013284807]
 [5.9204735925342e-16, 100000.0, 5.007827915430402e-20, 2.1146342118808592e
-13, 1.864966194504058e-24, 1.0003490864197849e-25, 3.5843128313316943e-10,
 9.999999999183754e-26, 1.0000000000816249e-25, 19.999999999999996, 9.99999
9999641568, 3.5843069103572876e-10, 9.999999999743072e-26, 9.99923030295237
1e-26, 1.0e-25, 1.0000769697047627e-25, 100.00000111321835]
 [3.46541187368452e-15, 100000.0, 1.7163618753325111e-18, 1.238261927650624
3e-12, 3.5433117602570846e-22, 1.334866586049533e-25, 2.0988561459626182e-9
, 9.999999995220331e-26, 1.0000000004793408e-25, 19.999999999999993, 9.9999
99997901146, 2.0988526788340372e-9, 9.99999999849555e-26, 9.995493748453761
e-26, 1.0e-25, 1.0004506251546201e-25, 100.00000651864187]
 [1.5022422121925888e-14, 99999.99999999999, 3.230260728309403e-17, 5.37673
0107963102e-12, 2.8951982190605675e-20, 1.1974782235928408e-23, 9.113524775
945812e-9, 9.999999979255519e-26, 1.0000000041893302e-25, 19.99999999999998
2, 9.999999990886488, 9.113509721192103e-9, 9.999999993468032e-26, 9.980447
959265512e-26, 1.0e-25, 1.0019552040733762e-25, 100.000028304848]
 [5.1052635948719604e-14, 99999.99999999997, 3.7484983649435716e-16, 1.8367
746997720425e-11, 1.1481754462047792e-18, 1.6105054445299758e-21, 3.1132767
331587584e-8, 9.999999943826985e-26, 1.0000009862389173e-25, 19.99999999999
9943, 9.999999968867282, 3.113271590295201e-8, 9.999999977692183e-26, 9.933
365770950564e-26, 1.0e-25, 1.0066634229040926e-25, 100.00009669236323]
 [1.4289789247923447e-13, 99999.99999999994, 2.973063711876095e-15, 5.21090
6842151889e-11, 2.586193542508726e-17, 1.0318215546709163e-19, 8.8319957200
65965e-8, 1.0000007382143006e-25, 1.0001779103360536e-25, 19.99999999999984
7, 9.999999911680186, 8.831981130373846e-8, 9.999999936760659e-26, 9.812121
344064498e-26, 1.0e-25, 1.0187878655866438e-25, 100.0002743047323]
 [3.3802703241608503e-13, 99999.99999999991, 1.7090075612761446e-14, 1.2697
63004822686e-10, 3.630674490729378e-16, 3.550657865199832e-18, 2.1519513226
942235e-7, 1.0001551452977261e-25, 1.0149000130905496e-25, 19.9999999999996
38, 9.99999978480522, 2.1519477678569553e-7, 9.99999984616575e-26, 9.548386
702978328e-26, 9.999999999999996e-26, 1.045161329660442e-25, 100.0006683545
3077]
 [6.905777742832022e-13, 99999.99999999985, 7.512348568107653e-14, 2.748124
3398507684e-10, 3.468877149909162e-15, 7.428259840384967e-17, 4.65668722374
5064e-7, 1.0152913012411172e-25, 1.6731935310884464e-25, 19.999999999999222
, 9.999999534332044, 4.6566795313008547e-7, 9.999999668236719e-26, 9.048358
123484809e-26, 9.999999999999977e-26, 1.0951641874499238e-25, 100.001446277
15936]
 ⋮
 [3.5001071420547057e-12, 99996.78395601013, 5.5993164507834555e-12, 6.4320
73498256997, 9.136068944587435e-12, 2.1987331501944206e-9, 8.15408887089596
7, 7.218684535440268e-6, 5.2989938883119886e-8, 19.99996971685428, 1.846331
088895889, 8.153645901850817, 2.3007898904173066e-5, 7.390102652011074e-12,
 3.888500230939896e-9, 1.347934158475579e-9, 3757.0940569857466]
 [3.5001071567075705e-12, 99996.78353730796, 5.59931645952696e-12, 6.432910
902602418, 9.13606818232182e-12, 2.1986932012584227e-9, 8.154054312737145, 
7.2186839026317556e-6, 5.2989512647760793e-8, 19.99996971685609, 1.84636573
38295099, 8.153611256917905, 2.300789823302811e-5, 7.390101602438199e-12, 3
.888903976578793e-9, 1.34789815653545e-9, 3756.926345872569]
 [3.5001071713604195e-12, 99996.78311860625, 5.599316468272459e-12, 6.43374
8306003079, 9.13606742016542e-12, 2.1986532592128422e-9, 8.154019759403033,
 7.218683269909658e-6, 5.2989086477317253e-8, 19.999969716857898, 1.8464003
739386692, 8.153576616809456, 2.3007897561975168e-5, 7.390100553052338e-12,
 3.889307712981176e-9, 1.3478621610778193e-9, 3756.75866753312]
 [3.5001071860132524e-12, 99996.78269990502, 5.59931647701995e-12, 6.434585
708458861, 9.136066658118199e-12, 2.198613324055515e-9, 8.153985210892282, 
7.218682637273952e-6, 5.298866037177048e-8, 19.999969716859702, 1.846435009
2247133, 8.15354198152412, 2.300789689101422e-5, 7.390099503853438e-12, 3.8
89711440148344e-9, 1.3478261721005993e-9, 3756.5910219563248]
 [3.5001072006660687e-12, 99996.78228120426, 5.5993164857694336e-12, 6.4354
23109969639, 9.136065896180129e-12, 2.1985733957842054e-9, 8.15395066720354
4, 7.218682004724608e-6, 5.2988234331100546e-8, 19.999969716861507, 1.84646
96396889917, 8.153507351060547, 2.3007896220145245e-5, 7.390098454841424e-1
2, 3.890115158081592e-9, 1.347790189601637e-9, 3756.4234091308444]
 [3.5001072153188685e-12, 99996.78186250398, 5.599316494520907e-12, 6.43626
0510535295, 9.136065134351175e-12, 2.198533474396801e-9, 8.153916128335469,
 7.218681372261606e-6, 5.2987808355289336e-8, 19.999969716863312, 1.8465042
653328527, 8.153472725417396, 2.3007895549368212e-5, 7.390097406016252e-12,
 3.890518866782216e-9, 1.3477542135788914e-9, 3756.2558290457846]
 [3.5001072299716545e-12, 99996.78144380414, 5.599316503274374e-12, 6.43709
7910155706, 9.13606437263132e-12, 2.198493559891081e-9, 8.15388159428671, 7
.218680739884919e-6, 5.2987382444317074e-8, 19.999969716865117, 1.846538886
157643, 8.153438104593313, 2.30078948786831e-5, 7.390096357377847e-12, 3.89
0922566251511e-9, 1.3477182440302212e-9, 3756.088281689864]
 [3.5001072446244223e-12, 99996.78102510479, 5.599316512029829e-12, 6.43793
5308830752, 9.13606361102052e-12, 2.198453652264902e-9, 8.15384706505592, 7
.218680107594523e-6, 5.2986956598165326e-8, 19.99996971686692, 1.8465735021
647087, 8.153403488586955, 2.3007894208089877e-5, 7.39009530892617e-12, 3.8
91326256490772e-9, 1.3476822809535604e-9, 3755.9207670520823]
 [3.5001072466680314e-12, 99996.78096670916, 5.599316513251104e-12, 6.43805
2100077821, 9.136063504807935e-12, 2.1984480869267887e-9, 8.153842249674534
, 7.218680019416344e-6, 5.2986897210893476e-8, 19.999969716867174, 1.846578
3296487337, 8.153398661103028, 2.3007894114570077e-5, 7.390095162714296e-12
, 3.891382558111613e-9, 1.3476772657262298e-9, 3755.8974065189605]
```



```julia
refsol = solve(oprob, Rodas5P(), abstol = 1e-13, reltol = 1e-13)

abstols = 1.0 ./ 10.0 .^ (9:10)
reltols = 1.0 ./ 10.0 .^ (9:10)

profile_temp = StiffODE(
    coverage = :comprehensive,
    outputs = (:endpoint,),
    external = :available,
    include_static = false,
    reference_ids = (:rodas5p, :fbdf, :nordsieckbdf),
    # Exclude LSODA (erased callback on Julia 1.12) and extrapolation solvers (seulex, ImplicitEulerExtrapolation)
    # that step into T < 0, triggering log10 DomainError in cooling_H2.
    exclude = [:lsoda, :seulex, :implicit_euler_extrapolation],
    abstols = abstols,
    reltols = reltols,
    maxiters = Int(1e5),
    numruns = 10,
    timeout = 120.0,
)
report_temp = autobenchmark(
    oprob, profile_temp;
    reference = refsol,
    env = @__MODULE__,
    best_ranking = :pareto,
    problem_name = "AstroChemTemperature",
    verbose = SciMLLogging.None(),
)
for view in plot_views(report_temp; lanes = (:endpoint,))
    display(plot(view))
end
```

![](figures/astrochem_7_1.png)
![](figures/astrochem_7_2.png)
![](figures/astrochem_7_3.png)
![](figures/astrochem_7_4.png)
![](figures/astrochem_7_5.png)
![](figures/astrochem_7_6.png)
![](figures/astrochem_7_7.png)
![](figures/astrochem_7_8.png)

```julia
Base.Text(report_summary_markdown(report_temp))
```

# Benchmark Report: AstroChemTemperature

## Lane: `:endpoint` (`:final`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| radau | 2/2 | 8.99e-09 | 0.00184 | order_13, adaptive, firk, odeinterface, stiff, reference, external |
| FBDF | 2/2 | 1.48e-07 | 0.00331 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, reference |
| RadauIIA5 | 2/2 | 2.9e-07 | 0.00265 | order_5, adaptive, implicit, ordinarydiffeq, firk, stiff, recommended |
| Rodas5P | 2/2 | 4.38e-11 | 0.00778 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, reference |
| Rosenbrock23 | 2/2 | 3.4e-08 | 0.081 | order_2, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, reference |
| TRBDF2 | 0/2 | — | — | order_2, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, reference |
| CVODE_BDF | 2/2 | 3.84e-09 | 0.00257 | order_5, adaptive, bdf, multistep, sundials, stiff, reference, external |
| rodas | 2/2 | 7.96e-09 | 0.0222 | order_4, adaptive, rosenbrock, odeinterface, stiff, external |
| KenCarp4 | 0/2 | — | — | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff |
| QNDF | 2/2 | 2.19e-09 | 0.00202 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff |
| Rodas4P | 2/2 | 1.47e-08 | 0.0111 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff |
| KenCarp47 | 0/2 | — | — | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff |
| Kvaerno5 | 0/2 | — | — | order_5, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff |
| NordsieckBDF | 2/2 | 9.42e-10 | 0.00227 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, reference |

## Failures and Timeouts

| Lane | Algorithm | abstol | reltol | Status | Detail |
|:--|:--|--:|--:|:--|:--|
| endpoint | TRBDF2 | 1e-09 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | TRBDF2 | 1e-10 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp4 | 1e-09 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp4 | 1e-10 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp47 | 1e-09 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | KenCarp47 | 1e-10 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Kvaerno5 | 1e-09 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Kvaerno5 | 1e-10 | 1e-10 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| seulex | odeinterface | excluded by profile/caller |
| ImplicitEulerExtrapolation | ordinarydiffeq | excluded by profile/caller |
| lsoda | lsoda | excluded by profile/caller |





## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/AstroChem","astrochem.jmd")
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
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/AstroChem/Project.toml`
  [6e4b80f9] BenchmarkTools v1.8.0
  [479239e8] Catalyst v17.2.1
⌃ [f3b72e0c] DiffEqDevTools v5.0.0
  [7f56f5a3] LSODA v1.2.0
⌃ [7ed4a6bd] LinearSolve v5.21.3
  [77ba4419] NaNMath v1.2.0
  [54ca160b] ODEInterface v0.5.2
⌃ [09606e27] ODEInterfaceDiffEq v5.5.1
⌃ [1dea7af3] OrdinaryDiffEq v7.8.2
⌃ [6ad6398a] OrdinaryDiffEqBDF v2.7.1
⌃ [bbf590c4] OrdinaryDiffEqCore v4.23.0
⌃ [becaefa8] OrdinaryDiffEqExtrapolation v2.8.0
⌃ [5960d6e9] OrdinaryDiffEqFIRK v2.9.0
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.8.0
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.10.0
  [91a5bcdd] Plots v1.41.11
  [f2c3362d] RecursiveFactorization v0.2.30
⌃ [31c91b34] SciMLBenchmarks v0.2.3
⌃ [a6db7da4] SciMLLogging v2.1.1
  [c3572dad] Sundials v6.12.12
⌃ [0c5d862f] Symbolics v7.53.4
Info Packages marked with ⌃ have new versions available and may be upgradable.
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/AstroChem/Manifest.toml`
⌃ [47edcb42] ADTypes v1.25.0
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
  [6e4b80f9] BenchmarkTools v1.8.0
  [e2ed5e7c] Bijections v0.2.2
⌃ [b2a6c25c] BinaryHeaps v1.1.0
⌃ [caf10ac8] BipartiteGraphs v0.1.15
  [62783981] BitTwiddlingConvenienceFunctions v0.1.6
  [8e7c35d0] BlockArrays v1.11.0
⌃ [70df07ce] BracketingNonlinearSolve v1.15.0
  [fa961155] CEnum v1.0.0
  [2a0fbf3d] CPUSummary v0.2.7
  [479239e8] Catalyst v17.2.1
  [fb6a15b2] CloseOpenIntervals v0.1.13
  [35d6a980] ColorSchemes v3.32.0
⌃ [3da002f7] ColorTypes v0.12.5
  [c3611d14] ColorVectorSpace v0.11.3
⌃ [5ae59095] Colors v0.13.4
⌅ [861a8166] Combinatorics v1.0.2
⌃ [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
⌃ [f70d9fcc] CommonWorldInvalidations v1.2.2
  [34da2185] Compat v4.18.1
  [b152e2b5] CompositeTypes v0.1.4
  [a33af91c] CompositionsBase v0.1.2
⌃ [2569d6c7] ConcreteStructs v0.2.9
  [187b0558] ConstructionBase v1.6.1
  [d38c429a] Contour v0.6.3
  [adafc99b] CpuId v0.3.3
  [a8cc5b0e] Crayons v4.2.0
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [8bb1440f] DelimitedFiles v1.9.1
⌃ [2b5f629d] DiffEqBase v7.23.2
⌃ [459566f4] DiffEqCallbacks v4.20.0
⌃ [f3b72e0c] DiffEqDevTools v5.0.0
⌃ [77a26b50] DiffEqNoiseProcess v5.36.6
  [163ba53b] DiffResults v1.1.0
  [b552c78f] DiffRules v1.18.1
  [a0c0ee7d] DifferentiationInterface v0.7.22
⌃ [8d63f2c5] DispatchDoctor v0.4.29
⌃ [31c24e10] Distributions v0.25.136
⌅ [ffbed154] DocStringExtensions v0.9.5
  [5b8099bc] DomainSets v0.8.3
  [7c1d4256] DynamicPolynomials v0.7.1
  [06fc5a27] DynamicQuantities v1.14.0
  [4e289a0a] EnumX v1.0.7
⌃ [f151be2c] EnzymeCore v0.8.30
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [55351af7] ExproniconLite v0.10.16
  [c87230d0] FFMPEG v0.4.6
⌅ [7034ab61] FastBroadcast v1.5.2
  [9aa1b823] FastClosures v0.3.2
  [442a2c76] FastGaussQuadrature v1.3.0
⌃ [a4df4552] FastPower v1.5.2
  [1a297f60] FillArrays v1.19.0
⌃ [64ca27bc] FindFirstFunctions v3.4.1
⌃ [6a86dc24] FiniteDiff v2.33.0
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
  [3e5b6fbb] HostCPUFeatures v0.1.18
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
⌃ [2faa5264] LHLFactorization v2.2.4
  [7f56f5a3] LSODA v1.2.0
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.18
  [10f19ff3] LayoutPointers v0.1.17
⌃ [21706172] LazyJLLWrappers v1.2.7
⌃ [87fe0de2] LineSearch v0.1.21
⌃ [7ed4a6bd] LinearSolve v5.21.3
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [bdcacae8] LoopVectorization v0.12.178
  [1914dd2f] MacroTools v0.5.17
  [d125e4d3] ManualMemory v0.1.8
⌃ [a3da1e36] MatchMaker v1.3.3
⌃ [bb5d69b7] MaybeInplace v0.1.8
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
⌃ [7771a370] ModelingToolkitBase v1.85.1
  [2e0e35c7] Moshi v0.3.13
⌃ [46d2c3a1] MuladdMacro v0.2.8
  [102ac46a] MultivariatePolynomials v0.6.7
  [ffc61752] Mustache v1.1.0
  [d8a4904e] MutableArithmetics v1.9.5
  [77ba4419] NaNMath v1.2.0
⌃ [8913a72c] NonlinearSolve v4.34.0
⌃ [be0214bd] NonlinearSolveBase v2.58.0
⌃ [5959db7a] NonlinearSolveFirstOrder v2.11.1
⌃ [9a2c21bd] NonlinearSolveQuasiNewton v1.17.1
⌃ [26075421] NonlinearSolveSpectralMethods v1.9.0
  [54ca160b] ODEInterface v0.5.2
⌃ [09606e27] ODEInterfaceDiffEq v5.5.1
  [6fe1bfb0] OffsetArrays v1.18.0
⌅ [bac558e1] OrderedCollections v1.8.2
⌃ [1dea7af3] OrdinaryDiffEq v7.8.2
⌃ [6ad6398a] OrdinaryDiffEqBDF v2.7.1
⌃ [bbf590c4] OrdinaryDiffEqCore v4.23.0
⌃ [50262376] OrdinaryDiffEqDefault v2.6.3
⌃ [4302a76b] OrdinaryDiffEqDifferentiation v3.15.1
⌃ [becaefa8] OrdinaryDiffEqExtrapolation v2.8.0
⌃ [5960d6e9] OrdinaryDiffEqFIRK v2.9.0
⌃ [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.12.1
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.8.0
⌃ [b4bd8bb3] OrdinaryDiffEqRosenbrockTableaus v2.4.2
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.10.0
⌃ [b1df2697] OrdinaryDiffEqTsit5 v2.2.0
⌃ [79d7bb75] OrdinaryDiffEqVerner v2.5.1
  [90014a1f] PDMats v0.11.41
⌅ [d96e819e] Parameters v0.12.3
⌅ [69de0a69] Parsers v2.8.11
  [ccf2f8ad] PlotThemes v3.3.0
⌅ [995b91a9] PlotUtils v1.5.1
  [91a5bcdd] Plots v1.41.11
⌃ [e409e4f3] PoissonRandom v0.4.16
  [f517fe37] Polyester v0.7.19
  [1d0040c9] PolyesterWeave v0.2.2
  [2dfb63ee] PooledArrays v1.4.3
⌃ [d236fae5] PreallocationTools v1.7.2
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [27ebfcd6] Primes v0.5.7
  [43287f4e] PtrArrays v1.4.0
⌃ [0c0d3e7f] PureKLU v1.7.1
⌃ [1fd47b50] QuadGK v2.11.3
⌃ [a3311ec8] ReactantCore v0.1.28
  [988b38a3] ReadOnlyArrays v0.2.0
  [795d4caa] ReadOnlyDicts v1.0.1
  [3cdcf5f2] RecipesBase v1.4.0
  [01d81517] RecipesPipeline v0.6.12
⌃ [731186ca] RecursiveArrayTools v4.6.2
  [f2c3362d] RecursiveFactorization v0.2.30
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
⌃ [ae5879a3] ResettableStacks v1.4.1
  [9fe22ead] RespecializeParams v1.3.1
  [79098fc4] Rmath v0.9.0
⌃ [47965b36] RootedTrees v2.27.0
⌃ [f2b01f46] Roots v3.0.18
⌃ [7e49a35a] RuntimeGeneratedFunctions v0.5.27
⌃ [9dfe8606] SCCNonlinearSolve v1.16.0
  [94e857df] SIMDTypes v0.1.0
  [476501e8] SLEEFPirates v0.6.46
⌃ [0bca4576] SciMLBase v3.62.0
⌃ [b3e5b1b7] SciMLBenchmarkTools v1.2.0
⌃ [31c91b34] SciMLBenchmarks v0.2.3
⌃ [19f34311] SciMLJacobianOperators v0.1.20
⌃ [a6db7da4] SciMLLogging v2.1.1
⌃ [c0aeaf25] SciMLOperators v1.30.5
⌃ [431bcebd] SciMLPublic v1.3.1
⌃ [53ae85a6] SciMLStructures v1.10.6
  [7e506255] ScopedValues v1.6.2
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [992d4aef] Showoff v1.1.1
⌃ [727e6d20] SimpleNonlinearSolve v2.15.0
  [699a6c99] SimpleTraits v0.9.6
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
⌃ [bd59d7e1] SparseBandedMatrices v1.4.1
⌃ [a57abbd0] SparseColumnPivotedQR v2.2.0
  [0a514795] SparseMatrixColorings v0.4.30
  [276daf66] SpecialFunctions v2.9.2
⌅ [d9f839d0] SpecializedDeepcopy v0.2.2
  [0c0c59c1] StarAlgebras v0.4.7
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
  [c3572dad] Sundials v6.12.12
⌃ [2efcf032] SymbolicIndexingInterface v0.3.57
⌃ [19f23fe9] SymbolicLimits v1.3.0
⌃ [d1185830] SymbolicUtils v4.58.1
⌃ [0c5d862f] Symbolics v7.53.4
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [62fd8b95] TensorCore v0.1.1
⌃ [8ea1fca8] TermInterface v2.0.1
  [1c621080] TestItems v1.1.0
  [8290d209] ThreadingUtilities v0.5.8
  [a759f4b9] TimerOutputs v1.2.3
  [d5829a12] TriangularSolve v0.2.6
  [410a4b4d] Tricks v0.1.13
  [781d530d] TruncatedStacktraces v1.4.0
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
  [41fe7b60] Unzip v0.2.0
  [3d5dd08c] VectorizationBase v0.21.74
  [33b4df10] VectorizedRNG v0.2.26
  [d30d5f5c] WeakCacheSets v0.1.1
  [44d3d7a6] Weave v0.10.12
  [ddb6d928] YAML v0.4.18
  [6e34b625] Bzip2_jll v1.0.11
  [83423d85] Cairo_jll v1.18.8+1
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
  [2e76f6c2] HarfBuzz_jll v100.15002.0+0
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
  [aacddb02] JpegTurbo_jll v3.2.2
  [c1c5ebd0] LAME_jll v4.1.0
  [88015f11] LERC_jll v4.3.1
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
  [aae0fff6] LSODA_jll v0.1.3+0
⌅ [e9f186c6] Libffi_jll v3.4.7+0
  [7e76a0d4] Libglvnd_jll v1.7.2+0
  [94ce4f54] Libiconv_jll v1.18.2
  [4b2f31a3] Libmount_jll v2.42.4+0
  [89763e89] Libtiff_jll v4.7.3+0
  [38a345b3] Libuuid_jll v2.42.4+0
  [856f044c] MKL_jll v2025.2.0+0
  [c771fb93] ODEInterface_jll v0.0.2+2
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

