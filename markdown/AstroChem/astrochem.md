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




Each diagram is followed by a summary computed from its runs. It lists the tolerances at which a method produced no finite error and time (the solve failed, timed out or diverged), the smallest error each method reached, and each method's unbeaten runs with their errors and times. A run is beaten when another run on the same diagram is at least as accurate, comparing errors as printed to 3 significant digits, and more than 1.2× faster; the factor keeps timing noise from deciding a comparison, so two methods within it of each other both keep their runs. In the smallest-error list, ≈ marks an error within 1.2× of the one listed before it and < one further away.

```julia
function wp_verdict(wp; estimate = wp.error_estimate, margin = 1.2)
    fmt(x) = string(round(x; sigdigits = 3))
    println("Summary computed from the $estimate errors and times above:")
    if !all(w -> hasproperty(w.errors, estimate), wp.wps)
        println("  No $estimate errors were recorded, so nothing is compared.")
        return nothing
    end
    runs = map(wp.wps) do w
        errors = getproperty(w.errors, estimate)
        bad = [i for i in eachindex(w.times) if !(isfinite(errors[i]) && isfinite(w.times[i]))]
        good = setdiff(eachindex(w.times), bad)
        steps = w.dts === nothing ? ("abstol", w.abstols) : ("dt", w.dts)
        (; name = w.name, errors = errors[good], times = w.times[good], bad = steps[2][bad], label = steps[1])
    end
    allunique(r.name for r in runs) ||
        println("  Note: several setups share a legend name, so their lines below cannot be told apart.")
    failed = [r for r in runs if !isempty(r.bad)]
    println(
        "  Runs without a finite error and time (failed, timed out or diverged): ",
        isempty(failed) ? "none" :
            join(("$(r.name) at $(r.label) $(join(fmt.(r.bad), ", "))" for r in failed), "; ")
    )
    ok = [r for r in runs if !isempty(r.errors)]
    if length(ok) < 2
        who = isempty(ok) ? "No method" : "Only $(only(ok).name)"
        println("  $who produced a usable run, so nothing is compared.")
        return nothing
    end
    best = sort!([(r.name, minimum(r.errors)) for r in ok]; by = last)
    parts = String[]
    for (i, (name, e)) in enumerate(best)
        i > 1 && push!(parts, e <= margin * best[i - 1][2] ? "≈" : "<")
        push!(parts, "$name ($(fmt(e)))")
    end
    println("  Smallest error reached, most accurate first: ", join(parts, " "))
    points = [(e, t) for r in ok for (e, t) in zip(r.errors, r.times)]
    shown(x) = round(x; sigdigits = 3)
    beaten(e, t) = any(p -> shown(p[1]) <= shown(e) && margin * p[2] < t, points)
    front = map(ok) do r
        kept = sort!([(e, t) for (e, t) in zip(r.errors, r.times) if !beaten(e, t)]; by = first)
        (; r.name, kept, n = length(r.errors))
    end
    sort!(front; by = f -> isempty(f.kept) ? Inf : first(f.kept[1]))
    println(
        "  Unbeaten runs by method, as error (time); a run is beaten when another run",
        " is at least as accurate (as printed) and more than $(margin)x faster:"
    )
    for f in front
        runs_of = "of $(f.n) usable $(f.n == 1 ? "run" : "runs")"
        println(
            "    $(f.name): ",
            isempty(f.kept) ? "none $runs_of (every run is beaten)" :
                "$(length(f.kept)) $runs_of: " * join(("$(fmt(e)) ($(fmt(t)) s)" for (e, t) in f.kept), ", ")
        )
    end
    return nothing
end
```

```
wp_verdict (generic function with 1 method)
```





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
t: 976-element Vector{Float64}:
     0.0
     0.06082607907396814
     1.2538157290785135
    13.183712229123966
   113.35399848471256
   713.7560404806743
  2857.3460599125474
  6056.595056607884
 10003.81332944824
 15219.160854661315
     ⋮
     2.1170209095935008e13
     2.2561031601439465e13
     2.397631083273015e13
     2.5433125598354816e13
     2.689622519539366e13
     2.839937668866934e13
     2.9919117431295992e13
     3.1471686012991414e13
     3.1536e13
u: 976-element Vector{Vector{Float64}}:
 [1.0e-25, 100000.0, 1.0e-25, 1.0e-25, 1.0e-25, 1.0e-25, 1.0e-25, 1.0e-25, 
1.0e-25, 20.0, 10.0, 1.0e-25, 1.0e-25, 1.0e-25, 1.0e-25, 1.0e-25]
 [3.4062438630386017e-17, 100000.0, 1.6585069951163565e-22, 1.2165215980645
066e-14, 1.0033630285797331e-25, 1.0000037135125647e-25, 2.0620090805091067
e-11, 9.999999999953043e-26, 1.0000000000046958e-25, 20.0, 9.99999999997938
, 2.06200567424868e-11, 9.99999999998522e-26, 9.999955718712477e-26, 1.0e-2
5, 1.0000044281287524e-25]
 [7.020663850793171e-16, 100000.0, 7.042046142708638e-20, 2.507632162420517
7e-13, 3.0431671276365706e-24, 1.0006392488780413e-25, 4.25044562785115e-10
, 9.999999999032054e-26, 1.0000000000967951e-25, 19.999999999999996, 9.9999
99999574957, 4.250438606483079e-10, 9.999999999695323e-26, 9.99908726380613
5e-26, 1.0e-25, 1.0000912736193864e-25]
 [7.375097620583205e-15, 100000.0, 7.777808936615606e-18, 2.636750230472437
3e-12, 3.4184022059015164e-21, 7.874810324164267e-25, 4.4692892816857785e-9
, 9.999999989822363e-26, 1.0000000010777992e-25, 19.999999999999993, 9.9999
99995530718, 4.469281898806933e-9, 9.999999996796526e-26, 9.990406861857091
e-26, 1.0e-25, 1.0009593138142733e-25]
 [6.29060625158156e-14, 99999.99999999999, 5.700175494623019e-16, 2.2671374
036397562e-11, 2.1553538288794114e-18, 3.732733059974453e-21, 3.84270985894
72736e-8, 9.999999965369113e-26, 1.0000028094314939e-25, 19.999999999999936
, 9.999999961572964, 3.842703511123353e-8, 9.99999997246801e-26, 9.91781784
607234e-26, 1.0e-25, 1.0082182153914677e-25]
 [3.7772469013320115e-13, 99999.99999999993, 2.1460178276257114e-14, 1.4277
371094962381e-10, 5.128675682081539e-16, 5.64669189290244e-18, 2.4196388150
309726e-7, 1.000316293859121e-25, 1.0266195511982394e-25, 19.9999999999996,
 9.999999758036518, 2.419634817997131e-7, 9.999999827090592e-26, 9.49365473
9103719e-26, 9.999999999999993e-26, 1.050634526036686e-25]
 [1.2842574095768006e-12, 99999.99999999971, 2.868140291255661e-13, 5.71815
3775316723e-10, 2.777554451208113e-14, 1.2668103311179931e-15, 9.6864261613
5539e-7, 2.1474945335349604e-25, 2.4759527240323574e-24, 19.999999999998394
, 9.999999031358985, 9.686410160217404e-7, 9.999999315009918e-26, 8.1219502
1748123e-26, 9.999999999999899e-26, 1.1878049773613811e-25]
 [2.1719551655931688e-12, 99999.99999999937, 9.921177389430167e-13, 1.21278
73774232776e-9, 2.0661261867125433e-13, 2.10077083273713e-14, 2.05319049193
22436e-6, 8.855245405894036e-24, 8.297340915256924e-23, 19.999999999996604,
 9.9999979468129, 2.0531871002390152e-6, 9.999998577232719e-26, 6.434441097
2058e-26, 9.999999999999544e-26, 1.3565558927784058e-25]
 [2.793793036851213e-12, 99999.99999999898, 1.991646699293762e-12, 2.004511
420836076e-9, 6.929789374768024e-13, 1.2371678935162435e-13, 3.391300366773
053e-6, 1.454847335638667e-22, 7.976777031320516e-22, 19.99999999999439, 9.
999996608705235, 3.391294764637597e-6, 9.99999777804141e-26, 4.827399204735
6355e-26, 9.999999999998746e-26, 1.5172602624711197e-25]
 [3.1934276923095754e-12, 99999.99999999844, 3.157680556895367e-12, 3.05182
62307913e-9, 1.6784861844492582e-12, 4.931356357861847e-13, 5.1593067089609
03e-6, 1.39810496009621e-21, 4.7676409187080866e-21, 19.99999999999147, 9.9
99994840701813, 5.1592981862308545e-6, 9.99999765738561e-26, 3.302360893957
237e-26, 9.999999999997085e-26, 1.669766712282045e-25]
 ⋮
 [3.5000697328339213e-12, 99997.83771769467, 5.597357108024941e-12, 4.32455
0314150744, 9.02827468621242e-12, 6.270264668707772e-10, 4.609841814406471,
 7.1335861149556116e-6, 2.4710730156498322e-8, 19.999969922702842, 5.390537
464999135, 4.609439616645415, 2.291815249156387e-5, 7.38875526934821e-12, 3
.6664384766555256e-10, 1.952700109349419e-10]
 [3.5000746978739006e-12, 99997.69586540971, 5.597365034016134e-12, 4.60825
4884043917, 9.028286722642583e-12, 6.270240766318749e-10, 4.609858993783483
, 7.133585506013151e-6, 2.4710779103312193e-8, 19.99996992270405, 5.3905467
24788827, 4.60943035685632, 2.2918151847852942e-5, 7.388754025226128e-12, 3
.9072812713674615e-10, 1.9526897335059074e-10]
 [3.500079748842238e-12, 99997.55155854557, 5.597373097176987e-12, 4.896868
61233172, 9.028298967223864e-12, 6.270216443810643e-10, 4.609876475273208, 
7.133584886407612e-6, 2.4710828910942973e-8, 19.99996992270528, 5.390556147
380936, 4.609420934264822, 2.2918151192869978e-5, 7.38875275953341e-12, 4.1
52289710092418e-10, 1.9526791761380758e-10]
 [3.5000849465022193e-12, 99997.40306111569, 5.597381394507144e-12, 5.19386
347204701, 9.02831156723733e-12, 6.270191407689066e-10, 4.6098944698342645,
 7.133584248668205e-6, 2.471088018045325e-8, 19.999969922706544, 5.39056584
6480311, 4.609411235166122, 2.2918150518717603e-5, 7.388751457038218e-12, 4
.404411071707903e-10, 1.952668309967487e-10]
 [3.500090164914267e-12, 99997.25397124176, 5.5973897249614974e-12, 5.49204
3219873719, 9.028324217364493e-12, 6.270166263768461e-10, 4.609912542051672
4, 7.133583608232067e-6, 2.4710931671279484e-8, 19.999969922707812, 5.39057
5587395513, 4.6094014942516015, 2.2918149841714354e-5, 7.38875014929502e-12
, 4.657536310837314e-10, 1.9526573980335971e-10]
 [3.500095524333864e-12, 99997.10085324918, 5.597398280510483e-12, 5.798279
205016915, 9.028337209100093e-12, 6.270140431762068e-10, 4.60993110901772, 
7.133582950324516e-6, 2.4710984571795454e-8, 19.999969922709116, 5.39058559
4937083, 4.609391486710732, 2.291814914624194e-5, 7.388748806162238e-12, 4.
917498431730211e-10, 1.9526461886139905e-10]
 [3.50010094089571e-12, 99996.94610318562, 5.597406927274668e-12, 6.1077793
3210354, 9.028350339122828e-12, 6.270114314896637e-10, 4.6099498809227395, 
7.1335822852218055e-6, 2.4711038056290866e-8, 19.999969922710434, 5.3905957
12895995, 4.609381368752526, 2.291814844316336e-5, 7.388747448651292e-12, 5
.180229332528226e-10, 1.952634856810731e-10]
 [3.5001064722664247e-12, 99996.78807355044, 5.597415757310105e-12, 6.42383
860243617, 9.028363747195637e-12, 6.27008763412536e-10, 4.609969058347923, 
7.133581605824239e-6, 2.4711092696265048e-8, 19.99996992271178, 5.390606049
382291, 4.609371032266951, 2.291814772497355e-5, 7.388746062303424e-12, 5.4
48525995684254e-10, 1.95262328167608e-10]
 [3.500106701349811e-12, 99996.78152871622, 5.59741612300858e-12, 6.4369282
70871374, 9.028364302489325e-12, 6.270086528899813e-10, 4.609969852758987, 
7.133581577682332e-6, 2.4711094959688543e-8, 19.999969922711838, 5.39060647
7562811, 4.609370604086461, 2.2918147695224797e-5, 7.388746004885981e-12, 5
.459637516310467e-10, 1.952622802217378e-10]
```



```julia
abstols = 1.0 ./ 10.0 .^ (7:13)
reltols = 1.0 ./ 10.0 .^ (4:10)

# WorkPrecisionSet only forwards keywords listed in SciMLBase.allowedkeywords.
# On Julia 1.12, solve erases callbacks unless erase_callbacks=false reaches it,
# and LSODA rejects that erased callback.
@eval SciMLBase const allowedkeywords = (allowedkeywords..., :erase_callbacks)

setups = [
    Dict(:alg=>FBDF()),
    Dict(:alg=>QNDF()),
    Dict(:alg=>NordsieckBDF()),
    Dict(:alg=>Rodas4P()),
    Dict(:alg=>CVODE_BDF()),
    #Dict(:alg=>ddebdf()),
    Dict(:alg=>Rodas4()),
    Dict(:alg=>Rodas5P()),
    #Dict(:alg=>rodas()),
    #Dict(:alg=>radau()),
    Dict(:alg=>lsoda(), :erase_callbacks=>false),
    #Dict(:alg=>ImplicitEulerExtrapolation(min_order = 5, init_order = 3,threading = OrdinaryDiffEqCore.PolyesterThreads())),
    Dict(:alg=>ImplicitEulerExtrapolation(min_order = 5, init_order = 3, threading = false)),
    #Dict(:alg=>ImplicitEulerBarycentricExtrapolation(min_order = 5, threading = OrdinaryDiffEqCore.PolyesterThreads())),
    Dict(:alg=>ImplicitEulerBarycentricExtrapolation(min_order = 5, threading = false))
]
wp = WorkPrecisionSet(oprob, abstols, reltols, setups; verbose = SciMLLogging.None(),
    save_everystep = false, appxsol = refsol, maxiters = Int(1e5), numruns = 10)
plot(wp)
```

![](figures/astrochem_5_1.png)

```julia
wp_verdict(wp)
```

```
Summary computed from the final errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): none
  Smallest error reached, most accurate first: ImplicitEulerExtrapolation (4.19e-12) < Rodas5P (5.89e-11) ≈ ImplicitEulerBarycentricExtrapolation (6.0e-11) < Rodas4P (7.62e-11) ≈ Rodas4 (7.85e-11) ≈ lsoda (8.42e-11) < QNDF (2.66e-10) < NordsieckBDF (4.54e-10) ≈ CVODE_BDF (4.89e-10) < FBDF (4.72e-9)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    ImplicitEulerExtrapolation: 3 of 7 usable runs: 4.19e-12 (0.000399 s), 6.13e-10 (0.000359 s), 8.61e-10 (0.000421 s)
    ImplicitEulerBarycentricExtrapolation: 1 of 7 usable runs: 6.0e-11 (0.000457 s)
    Rodas5P: 1 of 7 usable runs: 8.63e-11 (0.000404 s)
    Rodas4P: 1 of 7 usable runs: 2.14e-9 (0.000391 s)
    Rodas4: 1 of 7 usable runs: 3.03e-9 (0.000396 s)
    NordsieckBDF: 4 of 7 usable runs: 2.76e-8 (0.000359 s), 1.82e-7 (0.000296 s), 1.26e-5 (0.00026 s), 5.28e-5 (0.000258 s)
    QNDF: 3 of 7 usable runs: 3.96e-8 (0.00038 s), 2.25e-6 (0.000288 s), 4.67e-5 (0.000288 s)
    lsoda: 2 of 7 usable runs: 7.41e-8 (0.000326 s), 3.17e-5 (0.000265 s)
    CVODE_BDF: 2 of 7 usable runs: 4.26e-6 (0.000311 s), 6.12e-5 (0.000246 s)
    FBDF: none of 7 usable runs (every run is beaten)
```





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
t: 11471-element Vector{Float64}:
    0.0
    0.03306297961107439
    0.12617696833110145
    1.057316855531372
    6.1913000736979225
   26.831874328732773
   92.19900502949216
  261.0924349442806
  636.1031733161742
 1378.2323805357246
    ⋮
    3.1507047772554934e13
    3.1511135396680727e13
    3.151522302080652e13
    3.1519310644932312e13
    3.1523398269058105e13
    3.15274858931839e13
    3.153157351730969e13
    3.1535661141435484e13
    3.1536e13
u: 11471-element Vector{Vector{Float64}}:
 [1.0e-25, 100000.0, 1.0e-25, 1.0e-25, 1.0e-25, 1.0e-25, 1.0e-25, 1.0e-25, 
1.0e-25, 20.0, 10.0, 1.0e-25, 1.0e-25, 1.0e-25, 1.0e-25, 1.0e-25, 100.0]
 [1.851521970869167e-17, 100000.0, 4.907345567696514e-23, 6.612595971288364
e-15, 1.000541025692682e-25, 1.0000020171151974e-25, 1.1208377265917242e-11
, 9.999999999974476e-26, 1.0000000000025525e-25, 20.0, 9.999999999988791, 1
.1208358750648657e-11, 9.999999999991965e-26, 9.999975930179811e-26, 1.0e-2
5, 1.000002406982019e-25, 100.00000003481105]
 [7.065838912610987e-17, 100000.0, 7.133363059488412e-22, 2.523539437956254
3e-14, 1.0300029434488716e-25, 1.0000077545362807e-25, 4.2774095981620296e-
11, 9.999999999902593e-26, 1.0000000000097408e-25, 20.0, 9.999999999957225,
 4.277402532251784e-11, 9.999999999969339e-26, 9.999908143588938e-26, 1.0e-
25, 1.0000091856411062e-25, 100.00000013284807]
 [5.920473592534242e-16, 100000.0, 5.007827915430418e-20, 2.114634211880851
1e-13, 1.864966194504061e-24, 1.0003490864197849e-25, 3.584312831331709e-10
, 9.999999999183754e-26, 1.0000000000816249e-25, 19.999999999999996, 9.9999
99999641568, 3.584306910357288e-10, 9.999999999743072e-26, 9.99923030295237
1e-26, 1.0e-25, 1.0000769697047627e-25, 100.00000111321835]
 [3.4654113258738143e-15, 100000.0, 1.7163613325659647e-18, 1.2382617318094
904e-12, 3.5433100798023463e-22, 1.334866374402677e-25, 2.0988558140120093e
-9, 9.999999995220331e-26, 1.0000000004793406e-25, 19.999999999999993, 9.99
9999997901146, 2.0988523468839775e-9, 9.99999999849555e-26, 9.9954937491662
99e-26, 1.0e-25, 1.0004506250833664e-25, 100.00000651864084]
 [1.4993641994161756e-14, 99999.99999999999, 3.2178832780171716e-17, 5.3664
07102185863e-12, 2.878566461635542e-20, 1.1883889521785173e-23, 9.096027449
10426e-9, 9.999999979295255e-26, 1.000000004165138e-25, 19.999999999999982,
 9.999999990903987, 9.096012423254598e-9, 9.999999993480572e-26, 9.98048546
1157888e-26, 1.0e-25, 1.0019514538841389e-25, 100.00002825050467]
 [5.125247916318197e-14, 99999.99999999997, 3.778002389872568e-16, 1.844018
1134602527e-11, 1.1617787259543537e-18, 1.6360204287950007e-21, 3.125553844
373465e-8, 9.999999943900233e-26, 1.0000010057011003e-25, 19.99999999999994
, 9.999999968744511, 3.1255486812292004e-8, 9.999999977604247e-26, 9.933103
88179103e-26, 1.0e-25, 1.0066896118200393e-25, 100.00009707366657]
 [1.4319986678735712e-13, 99999.99999999994, 2.9857641562723268e-15, 5.2221
52512233515e-11, 2.602855361313451e-17, 1.040719538475895e-19, 8.8510549672
38842e-8, 1.0000007480035761e-25, 1.0001798313922226e-25, 19.99999999999984
4, 9.999999911489596, 8.851040346062557e-8, 9.999999936624342e-26, 9.811719
747122773e-26, 1.0e-25, 1.018828025280786e-25, 100.00027489667568]
 [3.386901197854172e-13, 99999.99999999991, 1.71587944866318e-14, 1.2723853
476306903e-10, 3.6528300845882764e-16, 3.579776937431215e-18, 2.15639496305
9813e-7, 1.0001570664668053e-25, 1.0150531733153594e-25, 19.99999999999963,
 9.999999784360861, 2.156391400882036e-7, 9.999999845848986e-26, 9.54747557
6184146e-26, 9.999999999999996e-26, 1.0452524423396852e-25, 100.00066973463
966]
 [6.926364973819534e-13, 99999.99999999985, 7.559594897753851e-14, 2.757293
026863684e-10, 3.502429978209626e-15, 7.525676246026019e-17, 4.672218989938
51e-7, 1.015596065774153e-25, 1.6842877603095444e-25, 19.99999999999922, 9.
999999532778876, 4.672211271837178e-7, 9.999999667137374e-26, 9.04534061258
2889e-26, 9.999999999999977e-26, 1.0954659385387325e-25, 100.00145110102622
]
 ⋮
 [3.5001071435514576e-12, 99996.78391323735, 5.599316451676275e-12, 6.43215
9049105298, 9.136068866707382e-12, 2.1987290686198774e-9, 8.154085340147544
, 7.218684470787155e-6, 5.298989533513473e-8, 19.999969716853776, 1.8463346
285086861, 8.15364236223772, 2.3007898835602636e-5, 7.390102544775716e-12, 
3.8885414787784104e-9, 1.3479304801522531e-9, 3757.076921799179]
 [3.5001071581100015e-12, 99996.78349723034, 5.599316460363694e-12, 6.43299
106313641, 9.136068109359068e-12, 2.198689377505478e-9, 8.15405100490775, 7
.218683842060416e-6, 5.298947184975862e-8, 19.999969716855567, 1.8463690499
647525, 8.153607940782358, 2.3007898168786766e-5, 7.390101501977138e-12, 3.
888942624671041e-9, 1.3478947105875152e-9, 3756.910293434697]
 [3.500107172668531e-12, 99996.78308122378, 5.599316469053082e-12, 6.433823
076234875, 9.136067352118566e-12, 2.1986496931928796e-9, 8.154016674430622,
 7.2186832134189755e-6, 5.298904842846337e-8, 19.99996971685736, 1.84640346
6658392, 8.15357352408942, 2.3007897502061736e-5, 7.390100459363175e-12, 3.
889343761445807e-9, 1.3478589474218997e-9, 3756.743697422363]
 [3.5001071872270455e-12, 99996.78266521769, 5.599316477744438e-12, 6.43465
5088400573, 9.136066594985846e-12, 2.1986100156799237e-9, 8.15398234871484,
 7.2186825848628135e-6, 5.298862507122991e-8, 19.999969716859155, 1.8464378
785909281, 8.153539112157585, 2.300789683542751e-5, 7.390099416933748e-12, 
3.889744889103979e-9, 1.3478231906533235e-9, 3756.5771337511783]
 [3.500107201785543e-12, 99996.78224921206, 5.599316486437761e-12, 6.435487
099633387, 9.136065837960867e-12, 2.1985703449644755e-9, 8.153948027759082,
 7.218681956391907e-6, 5.298820177803978e-8, 19.99996971686095, 1.846472285
7636826, 8.153504704985533, 2.3007896168884068e-5, 7.390098374688827e-12, 3
.8901460076468305e-9, 1.3477874402797354e-9, 3756.4106024102434]
 [3.5001072163440248e-12, 99996.78183320691, 5.599316495133048e-12, 6.43631
9109933196, 9.136065081043607e-12, 2.1985306810444193e-9, 8.15391371156203,
 7.218681328006235e-6, 5.298777854887436e-8, 19.999969716862743, 1.84650668
81779773, 8.153470302571941, 2.3007895502431382e-5, 7.39009733262833e-12, 3
.890547117075631e-9, 1.347751696299085e-9, 3756.244103388704]
 [3.50010723090249e-12, 99996.78141720223, 5.599316503830299e-12, 6.4371511
19299881, 9.136064324234033e-12, 2.1984910239175943e-9, 8.15387940012236, 7
.2186806997057694e-6, 5.298735538371483e-8, 19.999969716864534, 1.846541085
835133, 8.153435904915485, 2.3007894836069435e-5, 7.39009629075222e-12, 3.8
9094821739165e-9, 1.3477159587092988e-9, 3756.0776366755786]
 [3.5001072454609394e-12, 99996.781001198, 5.599316512529517e-12, 6.4379831
27733325, 9.13606356753212e-12, 2.1984513735818923e-9, 8.15384509343875, 7.
218680071490487e-6, 5.298693228254269e-8, 19.999969716866325, 1.84657547873
64712, 8.15340151201485, 2.30078941697982e-5, 7.390095249060426e-12, 3.8913
49308596158e-9, 1.347680227508335e-9, 3755.911202260034]
 [3.5001072466678153e-12, 99996.78096671183, 5.59931651325076e-12, 6.438052
100076062, 9.136063504807378e-12, 2.198448086926934e-9, 8.153842249674069, 
7.2186800194161054e-6, 5.298689721089389e-8, 19.999969716866474, 1.84657832
96484959, 8.153398661102884, 2.300789411456928e-5, 7.390095162713853e-12, 3
.891382558110802e-9, 1.3476772657263423e-9, 3755.8974065192865]
```



```julia
refsol = solve(oprob, Rodas5P(), abstol = 1e-13, reltol = 1e-13)

# Run Benchmark

abstols = 1.0 ./ 10.0 .^ (9:10)
reltols = 1.0 ./ 10.0 .^ (9:10)

setups = [
    Dict(:alg=>FBDF()),
    Dict(:alg=>QNDF()),
    Dict(:alg=>NordsieckBDF()),
    Dict(:alg=>CVODE_BDF()),
    #Dict(:alg=>ddebdf()),
    Dict(:alg=>Rodas5P()),
    Dict(:alg=>KenCarp4()),
    Dict(:alg=>KenCarp47()),
    #Dict(:alg=>RadauIIA9()),
    #Dict(:alg=>rodas()),
    #Dict(:alg=>radau()),
    Dict(:alg=>lsoda(), :erase_callbacks=>false)
    #Dict(:alg=>ImplicitEulerExtrapolation(min_order = 5, init_order = 3,threading = OrdinaryDiffEqCore.PolyesterThreads())),
    #Dict(:alg=>ImplicitEulerExtrapolation(min_order = 5, init_order = 3,threading = false)),
    #Dict(:alg=>ImplicitEulerBarycentricExtrapolation(min_order = 5, threading = OrdinaryDiffEqCore.PolyesterThreads())),
    #Dict(:alg=>ImplicitEulerBarycentricExtrapolation(min_order = 5, threading = false)),
]
wp = WorkPrecisionSet(oprob, abstols, reltols, setups; verbose = SciMLLogging.None(),
    save_everystep = false, appxsol = refsol, maxiters = Int(1e5), numruns = 10,
    print_names = true)
plot(wp)
```

```
FBDF
QNDF
NordsieckBDF
CVODE_BDF
Rodas5P
KenCarp4
KenCarp47
lsoda
```


![](figures/astrochem_8_1.png)

```julia
wp_verdict(wp)
```

```
Summary computed from the final errors and times above:
  Runs without a finite error and time (failed, timed out or diverged): KenCarp4 at abstol 1.0e-9, 1.0e-10; KenCarp47 at abstol 1.0e-9, 1.0e-10
  Smallest error reached, most accurate first: Rodas5P (4.32e-10) < lsoda (6.0e-10) < QNDF (1.16e-9) < NordsieckBDF (1.84e-9) < CVODE_BDF (3.81e-9) < FBDF (1.28e-7)
  Unbeaten runs by method, as error (time); a run is beaten when another run is at least as accurate (as printed) and more than 1.2x faster:
    Rodas5P: 1 of 2 usable runs: 4.32e-10 (0.018 s)
    lsoda: 1 of 2 usable runs: 6.0e-10 (0.00483 s)
    QNDF: 2 of 2 usable runs: 1.16e-9 (0.00298 s), 7.99e-9 (0.00242 s)
    NordsieckBDF: 1 of 2 usable runs: 1.84e-9 (0.00253 s)
    FBDF: none of 2 usable runs (every run is beaten)
    CVODE_BDF: none of 2 usable runs (every run is beaten)
```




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
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/AstroChem/Project.toml`
  [6e4b80f9] BenchmarkTools v1.8.0
⌃ [479239e8] Catalyst v17.2.0
⌃ [f3b72e0c] DiffEqDevTools v3.7.0
  [7f56f5a3] LSODA v1.2.0
⌃ [7ed4a6bd] LinearSolve v5.21.0
  [77ba4419] NaNMath v1.2.0
  [54ca160b] ODEInterface v0.5.2
⌃ [09606e27] ODEInterfaceDiffEq v5.5.0
  [1dea7af3] OrdinaryDiffEq v7.8.2
⌃ [6ad6398a] OrdinaryDiffEqBDF v2.4.17
  [bbf590c4] OrdinaryDiffEqCore v4.22.0
⌃ [becaefa8] OrdinaryDiffEqExtrapolation v2.6.5
⌃ [5960d6e9] OrdinaryDiffEqFIRK v2.8.9
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.7.5
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.9.11
  [91a5bcdd] Plots v1.41.11
  [f2c3362d] RecursiveFactorization v0.2.30
  [31c91b34] SciMLBenchmarks v0.2.2
⌃ [a6db7da4] SciMLLogging v2.1.0
  [c3572dad] Sundials v6.10.0
  [0c5d862f] Symbolics v7.53.4
Info Packages marked with ⌃ have new versions available and may be upgradable.
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/AstroChem/Manifest.toml`
  [47edcb42] ADTypes v1.25.0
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
  [b2a6c25c] BinaryHeaps v1.1.0
  [caf10ac8] BipartiteGraphs v0.1.15
  [62783981] BitTwiddlingConvenienceFunctions v0.1.6
  [8e7c35d0] BlockArrays v1.11.0
  [70df07ce] BracketingNonlinearSolve v1.15.0
⌅ [fa961155] CEnum v0.5.0
  [2a0fbf3d] CPUSummary v0.2.7
⌃ [479239e8] Catalyst v17.2.0
  [fb6a15b2] CloseOpenIntervals v0.1.13
  [35d6a980] ColorSchemes v3.32.0
  [3da002f7] ColorTypes v0.12.5
  [c3611d14] ColorVectorSpace v0.11.3
  [5ae59095] Colors v0.13.4
⌅ [861a8166] Combinatorics v1.0.2
  [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
  [f70d9fcc] CommonWorldInvalidations v1.2.2
  [34da2185] Compat v4.18.1
  [b152e2b5] CompositeTypes v0.1.4
  [a33af91c] CompositionsBase v0.1.2
⌃ [2569d6c7] ConcreteStructs v0.2.8
  [187b0558] ConstructionBase v1.6.1
  [d38c429a] Contour v0.6.3
  [adafc99b] CpuId v0.3.3
  [a8cc5b0e] Crayons v4.2.0
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [8bb1440f] DelimitedFiles v1.9.1
  [2b5f629d] DiffEqBase v7.23.2
  [459566f4] DiffEqCallbacks v4.20.0
⌃ [f3b72e0c] DiffEqDevTools v3.7.0
  [77a26b50] DiffEqNoiseProcess v5.36.6
  [163ba53b] DiffResults v1.1.0
  [b552c78f] DiffRules v1.18.1
  [a0c0ee7d] DifferentiationInterface v0.7.22
  [8d63f2c5] DispatchDoctor v0.4.29
  [31c24e10] Distributions v0.25.136
⌅ [ffbed154] DocStringExtensions v0.9.5
  [5b8099bc] DomainSets v0.8.3
⌃ [7c1d4256] DynamicPolynomials v0.6.8
  [06fc5a27] DynamicQuantities v1.14.0
  [4e289a0a] EnumX v1.0.7
⌃ [f151be2c] EnzymeCore v0.8.29
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [55351af7] ExproniconLite v0.10.16
  [c87230d0] FFMPEG v0.4.6
  [7034ab61] FastBroadcast v1.5.2
  [9aa1b823] FastClosures v0.3.2
  [442a2c76] FastGaussQuadrature v1.3.0
  [a4df4552] FastPower v1.5.2
  [1a297f60] FillArrays v1.19.0
  [64ca27bc] FindFirstFunctions v3.4.1
  [6a86dc24] FiniteDiff v2.33.0
  [53c48c17] FixedPointNumbers v0.9.4
  [1fa38f19] Format v1.3.7
  [f6369f11] ForwardDiff v1.5.1
  [a85aefff] FunctionMaps v0.1.2
  [069b7b12] FunctionWrappers v1.1.3
⌃ [77dc65aa] FunctionWrappersWrappers v1.13.0
  [46192b85] GPUArraysCore v0.2.2
  [28b8d3ca] GR v0.73.30
  [a0844989] Gamma v1.2.2
  [86223c79] Graphs v1.15.0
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
  [ccbc3e58] JumpProcesses v10.2.1
  [ba0b0d4f] Krylov v0.10.13
⌃ [2faa5264] LHLFactorization v2.2.3
  [7f56f5a3] LSODA v1.2.0
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.18
  [10f19ff3] LayoutPointers v0.1.17
  [21706172] LazyJLLWrappers v1.2.7
  [87fe0de2] LineSearch v0.1.21
⌃ [7ed4a6bd] LinearSolve v5.21.0
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [bdcacae8] LoopVectorization v0.12.178
  [1914dd2f] MacroTools v0.5.17
  [d125e4d3] ManualMemory v0.1.8
  [a3da1e36] MatchMaker v1.3.3
  [bb5d69b7] MaybeInplace v0.1.8
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
⌃ [7771a370] ModelingToolkitBase v1.84.0
  [2e0e35c7] Moshi v0.3.13
⌃ [46d2c3a1] MuladdMacro v0.2.7
⌅ [102ac46a] MultivariatePolynomials v0.5.20
  [ffc61752] Mustache v1.1.0
  [d8a4904e] MutableArithmetics v1.9.5
  [77ba4419] NaNMath v1.2.0
⌃ [8913a72c] NonlinearSolve v4.33.0
⌃ [be0214bd] NonlinearSolveBase v2.56.0
⌃ [5959db7a] NonlinearSolveFirstOrder v2.10.0
⌃ [9a2c21bd] NonlinearSolveQuasiNewton v1.16.1
  [26075421] NonlinearSolveSpectralMethods v1.9.0
  [54ca160b] ODEInterface v0.5.2
⌃ [09606e27] ODEInterfaceDiffEq v5.5.0
  [6fe1bfb0] OffsetArrays v1.18.0
⌅ [bac558e1] OrderedCollections v1.8.2
  [1dea7af3] OrdinaryDiffEq v7.8.2
⌃ [6ad6398a] OrdinaryDiffEqBDF v2.4.17
  [bbf590c4] OrdinaryDiffEqCore v4.22.0
  [50262376] OrdinaryDiffEqDefault v2.6.3
⌃ [4302a76b] OrdinaryDiffEqDifferentiation v3.13.1
⌃ [becaefa8] OrdinaryDiffEqExtrapolation v2.6.5
⌃ [5960d6e9] OrdinaryDiffEqFIRK v2.8.9
⌃ [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.10.0
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.7.5
  [b4bd8bb3] OrdinaryDiffEqRosenbrockTableaus v2.4.2
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.9.11
⌃ [b1df2697] OrdinaryDiffEqTsit5 v2.1.6
⌃ [79d7bb75] OrdinaryDiffEqVerner v2.4.3
  [90014a1f] PDMats v0.11.41
⌅ [d96e819e] Parameters v0.12.3
⌅ [69de0a69] Parsers v2.8.11
  [ccf2f8ad] PlotThemes v3.3.0
  [995b91a9] PlotUtils v1.5.1
  [91a5bcdd] Plots v1.41.11
⌃ [e409e4f3] PoissonRandom v0.4.15
  [f517fe37] Polyester v0.7.19
  [1d0040c9] PolyesterWeave v0.2.2
  [2dfb63ee] PooledArrays v1.4.3
  [d236fae5] PreallocationTools v1.7.2
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [27ebfcd6] Primes v0.5.7
  [43287f4e] PtrArrays v1.4.0
⌃ [0c0d3e7f] PureKLU v1.7.0
  [1fd47b50] QuadGK v2.11.3
  [a3311ec8] ReactantCore v0.1.28
  [988b38a3] ReadOnlyArrays v0.2.0
  [795d4caa] ReadOnlyDicts v1.0.1
  [3cdcf5f2] RecipesBase v1.4.0
  [01d81517] RecipesPipeline v0.6.12
  [731186ca] RecursiveArrayTools v4.6.2
  [f2c3362d] RecursiveFactorization v0.2.30
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
⌃ [ae5879a3] ResettableStacks v1.4.0
⌃ [9fe22ead] RespecializeParams v1.3.0
  [79098fc4] Rmath v0.9.0
  [47965b36] RootedTrees v2.27.0
⌃ [f2b01f46] Roots v3.0.17
  [7e49a35a] RuntimeGeneratedFunctions v0.5.27
  [9dfe8606] SCCNonlinearSolve v1.16.0
  [94e857df] SIMDTypes v0.1.0
  [476501e8] SLEEFPirates v0.6.46
⌃ [0bca4576] SciMLBase v3.61.1
  [31c91b34] SciMLBenchmarks v0.2.2
  [19f34311] SciMLJacobianOperators v0.1.20
⌃ [a6db7da4] SciMLLogging v2.1.0
  [c0aeaf25] SciMLOperators v1.30.5
⌃ [431bcebd] SciMLPublic v1.3.0
  [53ae85a6] SciMLStructures v1.10.6
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [992d4aef] Showoff v1.1.1
  [727e6d20] SimpleNonlinearSolve v2.15.0
  [699a6c99] SimpleTraits v0.9.6
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
  [bd59d7e1] SparseBandedMatrices v1.4.1
  [a57abbd0] SparseColumnPivotedQR v2.2.0
  [0a514795] SparseMatrixColorings v0.4.30
  [276daf66] SpecialFunctions v2.9.2
⌅ [d9f839d0] SpecializedDeepcopy v0.2.2
⌅ [0c0c59c1] StarAlgebras v0.3.1
⌃ [aedffcd0] Static v1.4.6
  [0d7ed370] StaticArrayInterface v1.10.0
  [90137ffa] StaticArrays v1.9.26
  [1e83bf80] StaticArraysCore v1.4.5
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
  [2913bbd2] StatsBase v0.34.14
  [4c63d2b9] StatsFuns v2.3.1
  [7792a7ef] StrideArraysCore v0.5.9
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
  [09ab397b] StructArrays v0.7.5
  [c3572dad] Sundials v6.10.0
  [2efcf032] SymbolicIndexingInterface v0.3.57
⌃ [19f23fe9] SymbolicLimits v1.2.3
⌃ [d1185830] SymbolicUtils v4.57.2
  [0c5d862f] Symbolics v7.53.4
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [62fd8b95] TensorCore v0.1.1
  [8ea1fca8] TermInterface v2.0.1
  [1c621080] TestItems v1.1.0
⌃ [8290d209] ThreadingUtilities v0.5.7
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
  [6e34b625] Bzip2_jll v1.0.10
  [83423d85] Cairo_jll v1.18.8+1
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
⌃ [7746bdde] Glib_jll v2.90.2+0
  [3b182d85] Graphite2_jll v1.3.16+0
  [2e76f6c2] HarfBuzz_jll v100.15002.0+0
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
⌃ [aacddb02] JpegTurbo_jll v3.2.1+0
  [c1c5ebd0] LAME_jll v4.1.0
  [88015f11] LERC_jll v4.3.1
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
  [aae0fff6] LSODA_jll v0.1.3+0
⌅ [e9f186c6] Libffi_jll v3.4.7+0
  [7e76a0d4] Libglvnd_jll v1.7.2+0
  [94ce4f54] Libiconv_jll v1.18.1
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

