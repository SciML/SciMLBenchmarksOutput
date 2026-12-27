---
author: "Chris Rackauckas"
title: "Orbital Dynamics BVP Benchmark"
---


This is a benchmark of a small non-stiff BVP.

```julia
using BoundaryValueDiffEq, OrdinaryDiffEq, BenchmarkTools, SciMLBase
using OrdinaryDiffEqLowOrderRK

y0 = [
    -4.7763169762853989E+06,
    -3.8386398704441520E+05,
    -5.3500183933132319E+06,
    -5528.612564911408,
    1216.8442360202787,
    4845.114446429901
]
init_val = [
    -4.7763169762853989E+06,
    -3.8386398704441520E+05,
    -5.3500183933132319E+06,
    7.0526926403748598E+06,
    -7.9650476230388973E+05,
    -1.1911128863666430E+06
]
J2 = 1.08262668E-3
req = 6378137
myu = 398600.4418E+9
t0 = 86400 * 2.3577475462484435E+04
t1 = 86400 * 2.3577522023524125E+04
tspan = (t0, t1)

# ODE solver
function orbital(dy, y, p, t)
    r2 = (y[1]^2 + y[2]^2 + y[3]^2)
    r3 = r2^(3 / 2)
    w = 1 + 1.5J2 * (req * req / r2) * (1 - 5y[3] * y[3] / r2)
    w2 = 1 + 1.5J2 * (req * req / r2) * (3 - 5y[3] * y[3] / r2)
    dy[1] = y[4]
    dy[2] = y[5]
    dy[3] = y[6]
    dy[4] = -myu * y[1] * w / r3
    dy[5] = -myu * y[2] * w / r3
    dy[6] = -myu * y[3] * w2 / r3
end

function bc!_generator(resid, sol, init_val)
    resid[1] = sol.u[1][1] - init_val[1]
    resid[2] = sol.u[1][2] - init_val[2]
    resid[3] = sol.u[1][3] - init_val[3]
    resid[4] = sol.u[end][1] - init_val[4]
    resid[5] = sol.u[end][2] - init_val[5]
    resid[6] = sol.u[end][3] - init_val[6]
end
cur_bc! = (resid, sol, p, t) -> bc!_generator(resid, sol, init_val)
resid_f = Array{Float64}(undef, 6)
bvp = BVProblem(orbital, cur_bc!, y0, tspan; nlls = Val(false))

function validate_solution(sol, tolerance)
    SciMLBase.successful_retcode(sol) || error("solve failed with retcode $(sol.retcode)")
    residual_norm = maximum(abs, sol.resid)
    residual_norm < tolerance ||
        error("boundary residual $residual_norm exceeds tolerance $tolerance")
    return sol
end

timings = NamedTuple[]
function record!(name, bench)
    sol = bench.value
    push!(timings, (; name, time = bench.time, bytes = bench.bytes, points = length(sol.t)))
    mib = round(bench.bytes / 2^20; sigdigits = 3)
    println("$name: $(round(bench.time; sigdigits = 3)) s, $mib MiB, $(length(sol.t)) time points")
    return sol
end
```

```
record! (generic function with 1 method)
```



```julia
tolerance = 1.0e-6
bench = @btimed solve(
    bvp,
    Shooting(DP5());
    force_dtmin = true,
    abstol = $tolerance,
    reltol = $tolerance,
    verbose = false,
    odesolve_kwargs = (
        abstol = $tolerance,
        reltol = $tolerance,
        adaptive = false,
        dt = 10000,
    ),
)
sol = record!("Shooting(DP5())", bench)
validate_solution(sol, tolerance)
```

```
Shooting(DP5()): 0.000107 s, 0.363 MiB, 2 time points
retcode: Success
Interpolation: specialized 4th order "free" interpolation
t: 2-element Vector{Float64}:
 2.037093879958655e9
 2.0370979028324845e9
u: 2-element Vector{Vector{Float64}}:
 [-4.776316976285399e6, -383863.9870444152, -5.350018393313232e6, 1346.5765
437671323, -1125.5339226720744, -6745.842613173398]
 [7.05269264037487e6, -796504.7623038935, -1.191112886366656e6, 3042.824631
9149207, 294.02721275605336, 3748.3448289404446]
```



```julia
dt = (t1 - t0) / 100
bench = @btimed solve(
    bvp, MIRK2(); dt = $dt, abstol = $tolerance, reltol = $tolerance, verbose = false
)
sol = record!("MIRK2", bench)
validate_solution(sol, tolerance)
```

```
MIRK2: 2.27 s, 388.0 MiB, 2868 time points
retcode: Success
Interpolation: MIRK Order 2 Interpolation
t: 2868-element Vector{Float64}:
 2.037093879958655e9
 2.0370938810930052e9
 2.0370938822295437e9
 2.0370938833684258e9
 2.0370938845098143e9
 2.0370938856536438e9
 2.037093886799757e9
 2.0370938879484541e9
 2.0370938891010053e9
 2.037093890256236e9
 ⋮
 2.0370978961896727e9
 2.0370978970270035e9
 2.0370978978620353e9
 2.0370978986948533e9
 2.0370978995259783e9
 2.037097900355298e9
 2.037097901182751e9
 2.037097902008421e9
 2.0370979028324845e9
u: 2868-element Vector{Vector{Float64}}:
 [-4.776316976285399e6, -383863.9870444152, -5.350018393313232e6, 2365.2156
45807943, -1248.451047643458, -6968.66350502397]
 [-4.773630698872327e6, -385279.90219881025, -5.3579195932821315e6, 2371.02
49635808896, -1247.98317060264, -6962.133058837474]
 [-4.770932637720586e6, -386698.01621914475, -5.365828608402302e6, 2376.832
0400412163, -1247.513485963418, -6955.591825130842]
 [-4.768222400176208e6, -388118.5185486947, -5.373746476358328e6, 2382.6376
208656375, -1247.041928473764, -6949.038930922089]
 [-4.765499572394863e6, -389541.60753727047, -5.381674282023219e6, 2388.442
4820743748, -1246.5684293413156, -6942.473461779974]
 [-4.762764281969917e6, -390967.1974883217, -5.389611526701465e6, 2394.2462
381972255, -1246.093014007953, -6935.895813554056]
 [-4.7600168800943075e6, -392395.087585692, -5.397557072338313e6, 2400.0480
39250832, -1245.6157467022147, -6929.306913473158]
 [-4.757256619804592e6, -393825.647574632, -5.40551295558954e6, 2405.849353
2062794, -1245.1365009080066, -6922.705055910794]
 [-4.754480408782773e6, -395260.4534857172, -5.41348791128189e6, 2411.65651
3867187, -1244.6547435043615, -6916.082966904601]
 [-4.751691034776936e6, -396698.03749211546, -5.421473750274055e6, 2417.463
5217693212, -1244.1709620777078, -6909.4474201052535]
 ⋮
 [7.068764447830813e6, -804791.4023551536, -1.237119472830429e6, -2394.4824
980917974, 1244.6272484152105, 6921.444545963638]
 [7.066756846572885e6, -803748.9386349743, -1.2313234740521621e6, -2400.757
840250413, 1245.3413459566723, 6922.543164630269]
 [7.064749522098272e6, -802708.7417510449, -1.2255424748649318e6, -2407.022
1749609254, 1246.053470222539, 6923.635025209119]
 [7.062742306438453e6, -801670.710209832, -1.219775894872728e6, -2413.27609
9945688, 1246.763693159066, 6924.720258659586]
 [7.060733976108344e6, -800634.1991731118, -1.2140201380857686e6, -2419.523
4895508647, 1247.4724579723406, 6925.799558845229]
 [7.0587248301075995e6, -799599.3524175431, -1.208275990939067e6, -2425.763
468406791, 1248.1796680475184, 6926.872792586929]
 [7.056715046722697e6, -798566.2506077331, -1.202543888484445e6, -2431.9955
404709585, 1248.8852700900313, 6927.939894153582]
 [7.054704451154716e6, -797534.7928393494, -1.1968232582694134e6, -2438.220
304855621, 1249.5893348322447, 6929.00098555137]
 [7.05269264037486e6, -796504.7623038897, -1.191112886366643e6, -2444.43906
15936704, 1250.2920118860409, 6930.056305590274]
```



```julia
bench = @btimed solve(
    bvp, MIRK3(); dt = $dt, abstol = $tolerance, reltol = $tolerance, verbose = false
)
sol = record!("MIRK3", bench)
validate_solution(sol, tolerance)
```

```
MIRK3: 0.102 s, 94.7 MiB, 233 time points
retcode: Success
Interpolation: MIRK Order 3 Interpolation
t: 233-element Vector{Float64}:
 2.037093879958655e9
 2.0370938926483893e9
 2.0370939055096657e9
 2.0370939185854652e9
 2.0370939318962803e9
 2.0370939454450243e9
 2.037093959258547e9
 2.037093973354587e9
 2.0370939876710587e9
 2.0370940022259235e9
 ⋮
 2.0370978194434617e9
 2.0370978304817636e9
 2.0370978413476305e9
 2.0370978520644395e9
 2.0370978626373181e9
 2.037097872887499e9
 2.0370978829977393e9
 2.037097892977964e9
 2.0370979028324845e9
u: 233-element Vector{Vector{Float64}}:
 [-4.776316976285399e6, -383863.9870444152, -5.350018393313232e6, 2365.2137
153330027, -1248.4509573379028, -6968.661693973385]
 [-4.745893754170551e6, -399673.08497059386, -5.437985756657288e6, 2429.442
9314897657, -1243.1662461530132, -6895.711537474096]
 [-4.714238353130098e6, -415626.75656585593, -5.526199243457009e6, 2492.870
3002391917, -1237.700312418293, -6822.017575053354]
 [-4.681229618805599e6, -431773.7598275344, -5.6149141604303345e6, 2555.679
0167452477, -1232.0358575518171, -6747.356889597224]
 [-4.646795282600304e6, -448134.19970732613, -5.7042227181748655e6, 2617.92
8148211729, -1226.1643583849682, -6671.637922873769]
 [-4.610906009905206e6, -464706.1167442084, -5.794094630099132e6, 2679.5892
933609866, -1220.0848056750847, -6594.870583767106]
 [-4.573467119982547e6, -481516.39219408436, -5.884654327543242e6, 2740.738
937439718, -1213.7853041935705, -6516.930554086922]
 [-4.534403948835237e6, -498580.066978662, -5.975958737469709e6, 2801.40361
5460231, -1207.257661831352, -6437.747526480481]
 [-4.493867090298929e6, -515815.701431561, -6.067551106959152e6, 2861.27431
69033483, -1200.5312108772214, -6357.698663273813]
 [-4.451789271429054e6, -533238.9329356338, -6.159496680311534e6, 2920.3942
84996068, -1193.598723798138, -6276.7103346258355]
 ⋮
 [7.231123370224955e6, -897801.153701585, -1.7640665362615471e6, -1844.8249
177401024, 1179.236567532862, 6806.159869180469]
 [7.210340788450185e6, -884732.5849559944, -1.6888370341614408e6, -1920.876
5109032497, 1188.6235974030876, 6824.385505243765]
 [7.189057728728558e6, -871766.9173444904, -1.614588984992225e6, -1996.6987
773901549, 1197.8725767827784, 6841.820755657009]
 [7.167254545320714e6, -858880.6344686047, -1.5411766309443729e6, -2072.428
1584102673, 1207.0015830278494, 6858.506570096189]
 [7.144943922992881e6, -846071.5178923503, -1.4685777176883915e6, -2148.077
459347986, 1216.0132288229152, 6874.452900064952]
 [7.122546000584874e6, -833562.3709011864, -1.398036265929659e6, -2222.3206
349880215, 1224.7533440770073, 6889.405616490521]
 [7.09970389394329e6, -821136.2326992633, -1.3283102971129112e6, -2296.4346
026953335, 1233.3760627740396, 6903.647406889907]
 [7.076416241278124e6, -808784.3854981469, -1.2593423155674452e6, -2370.470
212600611, 1241.8882911836727, 6917.194646563834]
 [7.05269264037486e6, -796504.7623038897, -1.191112886366643e6, -2444.43898
3764563, 1250.292182395628, 6930.0549650752355]
```



```julia
bench = @btimed solve(
    bvp, MIRK4(); dt = $dt, abstol = $tolerance, reltol = $tolerance, verbose = false
)
sol = record!("MIRK4", bench)
validate_solution(sol, tolerance)
```

```
MIRK4: 0.0444 s, 61.0 MiB, 68 time points
retcode: Success
Interpolation: MIRK Order 4 Interpolation
t: 68-element Vector{Float64}:
 2.037093879958655e9
 2.03709392113539e9
 2.037093964385944e9
 2.0370940098916209e9
 2.0370940573480098e9
 2.0370941058951921e9
 2.0370941550442262e9
 2.0370942048692534e9
 2.037094255452797e9
 2.037094306861088e9
 ⋮
 2.0370976058659005e9
 2.0370976491622458e9
 2.0370976904734323e9
 2.0370977299493952e9
 2.0370977676736143e9
 2.0370978037399828e9
 2.0370978382383068e9
 2.0370978712466276e9
 2.0370979028324845e9
u: 68-element Vector{Vector{Float64}}:
 [-4.776316976285399e6, -383863.9870444152, -5.350018393313232e6, 2365.2140
23570558, -1248.4509947615124, -6968.6618538167295]
 [-4.674697449101183e6, -434913.9358204708, -5.632100895182455e6, 2567.7347
00997155, -1230.9191413126475, -6732.8291931093345]
 [-4.559357087313976e6, -487733.8985050968, -5.917995261296751e6, 2763.0060
447428555, -1211.4222179508035, -6488.086504726623]
 [-4.429285429766595e6, -542374.5818051985, -6.20744912141989e6, 2950.84074
99028817, -1189.9113890381814, -6234.217978864211]
 [-4.2849494828160815e6, -598293.1543106213, -6.497103709709343e6, 3129.202
642779209, -1166.5803080487935, -5973.712380299664]
 [-4.128949521140618e6, -654332.0483470232, -6.780735905337113e6, 3294.8276
31724332, -1141.9386167503278, -5711.891424114171]
 [-3.963216960227402e6, -709830.6887545191, -7.055056405351829e6, 3446.7315
79607149, -1116.3462462438688, -5451.7404581368455]
 [-3.787955683892168e6, -764795.0743254962, -7.320224673061729e6, 3585.9761
532075668, -1089.870548233818, -5193.0894963275005]
 [-3.603283032477662e6, -819235.4223912082, -7.576377774587542e6, 3713.4913
93952622, -1062.5572622020607, -4935.70079279647]
 [-3.409329320481714e6, -873138.4577840585, -7.823503214773892e6, 3830.0319
385787025, -1034.4468780956622, -4679.403999588463]
 ⋮
 [7.480882307128243e6, -1.1304813473747058e6, -3.1739404767593923e6, -545.3
39092606317, 1000.8730919719184, 6374.364607523254]
 [7.452130453812199e6, -1.0863795579264916e6, -2.8958300280996175e6, -784.6
562272358368, 1036.3952511910015, 6471.797221859961]
 [7.414814986215044e6, -1.0428588870113256e6, -2.6266207572926087e6, -1023.
6953956430184, 1070.625225247423, 6560.739093886599]
 [7.369724590976185e6, -999944.6135011419, -2.366020348427089e6, -1262.4958
301242802, 1103.6157354665006, 6641.519321957614]
 [7.3176355738891745e6, -957713.2804656758, -2.114086541705134e6, -1500.760
7867739616, 1135.3690093514506, 6714.32605557768]
 [7.25925457255013e6, -916214.5216692549, -1.8707378685733124e6, -1738.2913
723563365, 1165.9001384080116, 6779.376183691004]
 [7.195232230901533e6, -875487.3715863818, -1.6358547264145769e6, -1974.904
3514821021, 1195.2250675691155, 6836.88314113743]
 [7.126182751576831e6, -835570.8840198459, -1.4093389461634445e6, -2210.375
866449584, 1223.3539508307822, 6887.045447943312]
 [7.05269264037486e6, -796504.7623038897, -1.191112886366643e6, -2444.43955
224529, 1250.2920938683649, 6930.0541361795795]
```



```julia
bench = @btimed solve(
    bvp, MIRK5(); dt = $dt, abstol = $tolerance, reltol = $tolerance, verbose = false
)
sol = record!("MIRK5", bench)
validate_solution(sol, tolerance)
```

```
MIRK5: 0.0431 s, 68.2 MiB, 88 time points
retcode: Success
Interpolation: MIRK Order 5 Interpolation
t: 88-element Vector{Float64}:
 2.037093879958655e9
 2.0370939136446574e9
 2.0370939481470807e9
 2.0370939834919918e9
 2.0370940197033148e9
 2.0370940568032713e9
 2.0370940948125756e9
 2.0370941337505224e9
 2.0370941736350257e9
 2.0370942144826381e9
 ⋮
 2.0370976107049067e9
 2.0370976441153162e9
 2.037097678675864e9
 2.037097714285578e9
 2.0370977509030685e9
 2.0370977885592859e9
 2.0370978272003286e9
 2.0370978654557917e9
 2.0370979028324845e9
u: 88-element Vector{Vector{Float64}}:
 [-4.776316976285399e6, -383863.9870444152, -5.350018393313232e6, 2365.2143
106584845, -1248.451062401287, -6968.662026833817]
 [-4.693798693534985e6, -425681.18357357965, -5.581507172623652e6, 2532.142
5004828425, -1234.1886733466486, -6775.536540484809]
 [-4.603649254080618e6, -468001.20284648874, -5.811893716261428e6, 2691.686
1144331897, -1218.8605060975458, -6579.598695884955]
 [-4.505788465505296e6, -510794.47650906374, -6.040933139795778e6, 2843.976
7122460785, -1202.504521544898, -6381.026340587879]
 [-4.400144216794402e6, -554026.3379520231, -6.268351198713629e6, 2989.1300
549943735, -1185.1570229785912, -6179.9953710250265]
 [-4.2866535446655555e6, -597657.6017654715, -6.493848788174637e6, 3127.250
852610616, -1166.8527212903543, -5976.677402247138]
 [-4.16526392346039e6, -641644.8436135321, -6.717104569407154e6, 3258.43551
67201384, -1147.6248176829877, -5771.238720722784]
 [-4.0359346012307727e6, -685940.5582731102, -6.937776808113814e6, 3382.773
933842775, -1127.5050780075444, -5563.839753128842]
 [-3.8986379018610725e6, -730493.2703842663, -7.15550487670883e6, 3500.3506
88339461, -1106.5238897805807, -5354.634740233103]
 [-3.753360446567138e6, -775247.6331741485, -7.369910628977964e6, 3611.2459
382412103, -1084.7102986979492, -5143.771475862972]
 ⋮
 [7.478180012564206e6, -1.125628566194868e6, -3.1430681034780536e6, -571.53
8780455928, 1004.8245677910147, 6385.450464920382]
 [7.456018587335097e6, -1.0915996804115428e6, -2.9284646827422255e6, -756.1
823342449321, 1032.2354921414412, 6460.651001212543]
 [7.426481980582556e6, -1.055431792253846e6, -2.7038746578845955e6, -954.32
6437095373, 1060.8179087345593, 6535.773303454003]
 [7.388745935366768e6, -1.0171286377580703e6, -2.469805980613734e6, -1166.4
869744686948, 1090.4943816210164, 6609.995394779903]
 [7.341902596717581e6, -976635.4111073257, -2.2264241419948735e6, -1393.586
9280181414, 1121.2277548968736, 6682.5258595449595]
 [7.284872848517215e6, -933815.9904150959, -1.9734512264766041e6, -1637.117
366483018, 1153.0311060799067, 6752.575917900948]
 [7.216606745841278e6, -888628.3943263418, -1.7112220045537364e6, -1898.166
6529619274, 1185.8320274075863, 6819.020183935443]
 [7.13886100082733e6, -842640.8297922085, -1.4491963715427974e6, -2168.4031
03473687, 1218.4161616984416, 6878.614465703629]
 [7.05269264037486e6, -796504.7623038897, -1.191112886366643e6, -2444.43930
64602314, 1250.2921405485688, 6930.054469200492]
```



```julia
bench = @btimed solve(
    bvp, MIRK6(); dt = $dt, abstol = $tolerance, reltol = $tolerance, verbose = false
)
sol = record!("MIRK6", bench)
validate_solution(sol, tolerance)
```

```
MIRK6: 0.0569 s, 92.7 MiB, 102 time points
retcode: Success
Interpolation: MIRK Order 6 Interpolation
t: 102-element Vector{Float64}:
 2.037093879958655e9
 2.037093919789089e9
 2.037093959619523e9
 2.037093999449957e9
 2.037094039280391e9
 2.0370940791108248e9
 2.037094118941259e9
 2.0370941587716928e9
 2.0370941986021268e9
 2.0370942384325607e9
 ⋮
 2.0370975841890128e9
 2.0370976240194468e9
 2.0370976638498807e9
 2.0370977036803148e9
 2.0370977435107486e9
 2.0370977833411827e9
 2.0370978231716166e9
 2.0370978630020506e9
 2.0370979028324845e9
u: 102-element Vector{Vector{Float64}}:
 [-4.776316976285399e6, -383863.9870444152, -5.350018393313232e6, 2365.2143
08254377, -1248.4510547253133, -6968.662026800079]
 [-4.678150113520943e6, -433256.351225534, -5.623031317602253e6, 2561.37778
70633367, -1231.5092990575074, -6740.498394028997]
 [-4.572477500799231e6, -481954.5103568359, -5.887006427016087e6, 2742.3146
777324005, -1213.619450849351, -6514.898592789235]
 [-4.459880752754734e6, -529923.6974241135, -6.142051363700975e6, 2909.2527
811266705, -1194.928040942382, -6292.125991932322]
 [-4.340894991844244e6, -577134.5379594417, -6.38828269387538e6, 3063.30073
7274816, -1175.5598592279869, -6072.367859694572]
 [-4.216013359595788e6, -623562.2499467575, -6.625823181634678e6, 3205.4599
304766707, -1155.6212799085824, -5855.750731897327]
 [-4.085691062218087e6, -669185.9697628987, -6.85479963655999e6, 3336.63540
36947223, -1135.2030518205236, -5642.35276048613]
 [-3.950349013639071e6, -713988.1756680771, -7.0753411807417255e6, 3457.645
7472321704, -1114.3826448020961, -5432.213676490608]
 [-3.8103770918017263e6, -757954.2014829094, -7.287577894676042e6, 3569.232
0249245613, -1093.2262217216328, -5225.342799844085]
 [-3.666137070848082e6, -801071.818142518, -7.491639729010576e6, 3672.06577
1807242, -1071.7903014921376, -5021.725516050468]
 ⋮
 [7.491444380701823e6, -1.1519857837281816e6, -3.311574225611212e6, -429.61
039609970567, 983.2314389905627, 6324.141776507499]
 [7.47008679442232e6, -1.1121772828894344e6, -3.057846948298811e6, -644.330
0331956151, 1015.721504228396, 6415.704854581804]
 [7.439992206550773e6, -1.0710683108921384e6, -2.800538312231903e6, -868.41
19949475368, 1048.5289395702237, 6503.8988109154125]
 [7.40077648330755e6, -1.0286466124189486e6, -2.539791699132738e6, -1102.42
67719367128, 1081.6332789938676, 6588.250958548389]
 [7.352031954081734e6, -984900.8860138427, -2.275770728726341e6, -1346.9861
100378541, 1115.006903524523, 6668.216277077599]
 [7.293325727174974e6, -939821.097506298, -2.0086623559517846e6, -1602.7449
182138312, 1148.613454556738, 6743.165612450278]
 [7.22419794261178e6, -893398.8675721127, -1.7386805040109907e6, -1870.4026
951723351, 1182.4058931333686, 6812.371774070615]
 [7.144159975935842e6, -845627.9405640081, -1.466070273551918e6, -2150.7042
519927163, 1216.3241315196883, 6874.993162953845]
 [7.05269264037486e6, -796504.7623038897, -1.191112886366643e6, -2444.43930
643876, 1250.292132267868, 6930.054473256705]
```





## Summary

`validate_solution` stops the page when a solve fails or its boundary residual
exceeds the tolerance, so the summary below is printed only when every solve
above passed that check. It orders the solves by their minimum time over the
BenchmarkTools samples, fastest first; neighbours within a factor of 1.2 are
joined by ≈.
[BoundaryValueDiffEq.jl#648](https://github.com/SciML/BoundaryValueDiffEq.jl/pull/648)
changed how MIRK seeds the nonlinear solve after mesh refinement;
the timings here use the BoundaryValueDiffEq version in this folder's Manifest.

```julia
sorted = sort(timings; by = r -> r.time)
parts = String[]
for (i, r) in enumerate(sorted)
    i > 1 && push!(parts, r.time <= 1.2 * sorted[i - 1].time ? "≈" : "<")
    push!(parts, "$(r.name) ($(round(r.time; sigdigits = 3)) s)")
end
println("Summary computed from the timings above, fastest first:")
println("  ", join(parts, " "))
for r in sorted
    ratio = round(r.time / sorted[1].time; sigdigits = 3)
    mib = round(r.bytes / 2^20; sigdigits = 3)
    println("  $(r.name): $(ratio)x the fastest, $mib MiB, $(r.points) time points")
end
```

```
Summary computed from the timings above, fastest first:
  Shooting(DP5()) (0.000107 s) < MIRK5 (0.0431 s) ≈ MIRK4 (0.0444 s) < MIRK6 (0.0569 s) < MIRK3 (0.102 s) < MIRK2 (2.27 s)
  Shooting(DP5()): 1.0x the fastest, 0.363 MiB, 2 time points
  MIRK5: 401.0x the fastest, 68.2 MiB, 88 time points
  MIRK4: 413.0x the fastest, 61.0 MiB, 68 time points
  MIRK6: 529.0x the fastest, 92.7 MiB, 102 time points
  MIRK3: 952.0x the fastest, 94.7 MiB, 233 time points
  MIRK2: 21100.0x the fastest, 388.0 MiB, 2868 time points
```





## Appendix


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/NonStiffBVP","orbital.jmd")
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
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/NonStiffBVP/Project.toml`
⌃ [ded0fc24] BVProblemLibrary v0.1.13
  [6e4b80f9] BenchmarkTools v1.8.0
⌃ [764a87c0] BoundaryValueDiffEq v5.25.1
  [13f3f980] CairoMakie v0.15.17
  [f3b72e0c] DiffEqDevTools v5.0.0
⌃ [5959db7a] NonlinearSolveFirstOrder v2.10.0
  [54ca160b] ODEInterface v0.5.2
⌃ [1dea7af3] OrdinaryDiffEq v7.8.1
⌃ [1344f307] OrdinaryDiffEqLowOrderRK v2.2.6
⌃ [91a5bcdd] Plots v1.41.8
⌃ [0bca4576] SciMLBase v3.63.8
⌃ [31c91b34] SciMLBenchmarks v0.2.1
⌃ [be0294bd] SimpleBoundaryValueDiffEq v1.6.0
Info Packages marked with ⌃ have new versions available and may be upgradable.
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/NonStiffBVP/Manifest.toml`
⌃ [47edcb42] ADTypes v1.24.0
  [14f7f29c] AMD v0.5.4
  [621f4979] AbstractFFTs v1.5.0
  [1520ce14] AbstractTrees v0.4.5
  [7d9f7c33] Accessors v0.1.46
⌃ [79e6a3ab] Adapt v4.8.0
  [4f381ef7] AdaptiveArrayPools v0.3.12
  [35492f91] AdaptivePredicates v1.2.0
  [66dad0bd] AliasTables v1.1.3
  [a95523ee] AlmostBlockDiagonals v0.1.10
  [27a7e980] Animations v0.4.2
⌃ [4fba245c] ArrayInterface v7.30.2
⌃ [4c555306] ArrayLayouts v1.16.1
  [a9b6321e] Atomix v1.7.0
  [67c07d97] Automa v1.2.0
  [13072b0f] AxisAlgorithms v1.1.0
  [39de3d68] AxisArrays v0.4.8
⌃ [ded0fc24] BVProblemLibrary v0.1.13
⌃ [aae01518] BandedMatrices v1.14.0
  [18cc8868] BaseDirs v1.4.0
  [6e4b80f9] BenchmarkTools v1.8.0
  [b2a6c25c] BinaryHeaps v1.1.0
⌃ [764a87c0] BoundaryValueDiffEq v5.25.1
⌃ [7227322d] BoundaryValueDiffEqAscher v1.18.1
⌃ [56b672f2] BoundaryValueDiffEqCore v2.8.5
⌃ [85d9eb09] BoundaryValueDiffEqFIRK v1.20.1
⌃ [1a22d4ce] BoundaryValueDiffEqMIRK v1.19.3
⌃ [9255f1d6] BoundaryValueDiffEqMIRKN v1.18.0
⌃ [ed55bfe0] BoundaryValueDiffEqShooting v1.19.0
⌃ [70df07ce] BracketingNonlinearSolve v1.12.8
⌅ [fa961155] CEnum v0.5.0
  [96374032] CRlibm v1.2.0
  [159f3aea] Cairo v1.1.1
  [13f3f980] CairoMakie v0.15.17
⌃ [d360d2e6] ChainRulesCore v1.26.8
  [6b39b394] CodecZstd v0.8.7
  [a2cac450] ColorBrewer v0.4.2
  [35d6a980] ColorSchemes v3.32.0
  [3da002f7] ColorTypes v0.12.5
  [c3611d14] ColorVectorSpace v0.11.3
  [5ae59095] Colors v0.13.4
  [861a8166] Combinatorics v1.1.0
  [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
  [34da2185] Compat v4.18.1
  [a33af91c] CompositionsBase v0.1.2
  [95dc2771] ComputePipeline v0.1.9
⌃ [2569d6c7] ConcreteStructs v0.2.8
  [187b0558] ConstructionBase v1.6.1
  [d38c429a] Contour v0.6.3
  [b7a15901] CoreMath v0.1.0
  [a8cc5b0e] Crayons v4.2.0
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [927a84f5] DelaunayTriangulation v1.7.0
  [8bb1440f] DelimitedFiles v1.9.1
⌃ [2b5f629d] DiffEqBase v7.21.6
  [f3b72e0c] DiffEqDevTools v5.0.0
⌃ [77a26b50] DiffEqNoiseProcess v5.36.5
  [163ba53b] DiffResults v1.1.0
⌃ [b552c78f] DiffRules v1.18.0
  [a0c0ee7d] DifferentiationInterface v0.7.22
⌃ [31c24e10] Distributions v0.25.135
⌅ [ffbed154] DocStringExtensions v0.9.5
  [4e289a0a] EnumX v1.0.7
⌃ [f151be2c] EnzymeCore v0.8.28
⌃ [429591f6] ExactPredicates v2.2.9
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [c87230d0] FFMPEG v0.4.6
  [b86e33f2] FFTA v0.3.3
⌃ [9d29842c] FastAlmostBandedMatrices v0.1.14
⌅ [7034ab61] FastBroadcast v1.5.1
  [9aa1b823] FastClosures v0.3.2
  [9ea80cae] FastInterpolations v0.4.20
⌃ [a4df4552] FastPower v1.5.1
  [5789e2e9] FileIO v1.20.0
  [8fc22ac5] FilePaths v0.9.0
⌃ [48062228] FilePathsBase v0.9.24
  [1a297f60] FillArrays v1.19.0
⌃ [64ca27bc] FindFirstFunctions v3.4.1
⌃ [6a86dc24] FiniteDiff v2.33.0
⌅ [53c48c17] FixedPointNumbers v0.8.6
  [1fa38f19] Format v1.3.7
⌃ [f6369f11] ForwardDiff v1.5.0
  [b38be410] FreeType v4.1.1
  [663a7486] FreeTypeAbstraction v0.10.8
  [069b7b12] FunctionWrappers v1.1.3
⌃ [77dc65aa] FunctionWrappersWrappers v1.13.0
  [46192b85] GPUArraysCore v0.2.2
⌃ [28b8d3ca] GR v0.73.27
⌃ [a0844989] Gamma v1.2.1
  [5c1252a2] GeometryBasics v0.5.13
  [a2bd30eb] Graphics v1.1.3
  [3955a311] GridLayoutBase v0.11.3
  [19dc6840] HCubature v1.8.0
  [076d061b] HashArrayMappedTries v0.2.0
  [5880b2e8] HelpPlots v1.1.1
⌅ [eafb193a] Highlights v0.5.3
  [34004b35] HypergeometricFunctions v0.3.31
  [2803e5a7] ImageAxes v0.6.12
  [c817782e] ImageBase v0.1.7
  [a09fc81d] ImageCore v0.10.5
  [82e4d734] ImageIO v0.6.10
  [bc367c6b] ImageMetadata v0.9.10
  [9b13fd28] IndirectArrays v1.0.0
  [d25df0c9] Inflate v0.1.5
  [842dd82b] InlineStrings v2.0.1
  [18e54dd8] IntegerMathUtils v0.1.4
⌃ [de52edbc] Integrals v5.5.4
  [a98d9a8b] Interpolations v0.16.3
⌃ [d1acc4aa] IntervalArithmetic v1.0.14
  [8197267c] IntervalSets v0.7.15
  [3587e190] InverseFunctions v0.1.18
  [41ab1584] InvertedIndices v1.3.1
  [92d709cd] IrrationalConstants v0.2.7
  [f1662d9f] Isoband v0.1.1
  [c8e1da08] IterTools v1.11.0
  [82899510] IteratorInterfaceExtensions v1.0.0
  [1019f520] JLFzf v0.1.11
  [692b3bcd] JLLWrappers v1.8.0
⌅ [682c06a0] JSON v0.21.4
  [b835a17e] JpegTurbo v0.1.6
⌅ [63c18a36] KernelAbstractions v0.9.48
  [5ab0869b] KernelDensity v0.6.13
⌃ [ba0b0d4f] Krylov v0.10.12
⌃ [2faa5264] LHLFactorization v2.2.2
⌃ [929cbde3] LLVM v10.7.0
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.12
⌅ [73f95e8e] LatticeRules v0.0.2
⌃ [5078a376] LazyArrays v2.14.9
  [21706172] LazyJLLWrappers v1.2.7
  [8cdb02fc] LazyModules v0.3.1
⌃ [87fe0de2] LineSearch v0.1.20
⌃ [7ed4a6bd] LinearSolve v5.18.3
  [2ab3a3ac] LogExpFunctions v1.0.6
⌃ [e6f89c97] LoggingExtras v1.2.0
⌃ [1914dd2f] MacroTools v0.5.16
  [ee78f7c6] Makie v0.24.17
  [dbb5928d] MappedArrays v0.4.3
  [0a4f8689] MathTeXEngine v0.6.9
⌃ [a3b82374] MatrixFactorizations v3.2.0
⌃ [bb5d69b7] MaybeInplace v0.1.8
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
⌅ [4886b29c] MonteCarloIntegration v0.3.1
  [e94cdb99] MosaicViews v0.3.4
⌃ [46d2c3a1] MuladdMacro v0.2.7
  [ffc61752] Mustache v1.1.0
⌃ [77ba4419] NaNMath v1.1.5
  [f09324ee] Netpbm v1.1.1
⌃ [8913a72c] NonlinearSolve v4.32.0
⌃ [be0214bd] NonlinearSolveBase v2.55.1
⌃ [5959db7a] NonlinearSolveFirstOrder v2.10.0
⌃ [9a2c21bd] NonlinearSolveQuasiNewton v1.15.3
⌃ [26075421] NonlinearSolveSpectralMethods v1.8.3
  [54ca160b] ODEInterface v0.5.2
⌃ [510215fc] Observables v0.5.5
  [6fe1bfb0] OffsetArrays v1.18.0
  [52e1d378] OpenEXR v0.3.3
⌃ [bca83a33] OptimizationBase v5.10.1
  [bac558e1] OrderedCollections v2.0.3
⌃ [1dea7af3] OrdinaryDiffEq v7.8.1
⌃ [6ad6398a] OrdinaryDiffEqBDF v2.4.14
⌃ [bbf590c4] OrdinaryDiffEqCore v4.19.1
⌃ [50262376] OrdinaryDiffEqDefault v2.6.2
⌃ [4302a76b] OrdinaryDiffEqDifferentiation v3.12.5
⌃ [1344f307] OrdinaryDiffEqLowOrderRK v2.2.6
⌃ [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.9.10
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.7.5
  [b4bd8bb3] OrdinaryDiffEqRosenbrockTableaus v2.4.2
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.9.8
⌃ [b1df2697] OrdinaryDiffEqTsit5 v2.1.5
⌃ [79d7bb75] OrdinaryDiffEqVerner v2.4.2
  [90014a1f] PDMats v0.11.41
  [f57f5aa1] PNGFiles v0.4.5
  [19eb6ba3] Packing v0.5.1
  [5432bcbf] PaddedViews v0.5.12
⌅ [69de0a69] Parsers v2.8.11
⌃ [eebad327] PkgVersion v0.3.3
  [ccf2f8ad] PlotThemes v3.3.0
⌃ [995b91a9] PlotUtils v1.5.1
⌃ [91a5bcdd] Plots v1.41.8
⌃ [e409e4f3] PoissonRandom v0.4.14
  [647866c9] PolygonOps v0.1.2
  [2dfb63ee] PooledArrays v1.4.3
⌃ [d236fae5] PreallocationTools v1.7.1
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [27ebfcd6] Primes v0.5.7
  [92933f4c] ProgressMeter v1.13.0
  [43287f4e] PtrArrays v1.4.0
⌃ [0c0d3e7f] PureKLU v1.6.0
  [4b34888f] QOI v1.0.3
  [1fd47b50] QuadGK v2.11.3
⌅ [8a4e6c94] QuasiMonteCarlo v0.4.4
  [b3c3ace0] RangeArrays v0.3.2
  [c84ed2f1] Ratios v0.4.5
⌃ [a3311ec8] ReactantCore v0.1.27
  [3cdcf5f2] RecipesBase v1.4.0
  [01d81517] RecipesPipeline v0.6.12
⌃ [731186ca] RecursiveArrayTools v4.5.6
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
⌃ [ae5879a3] ResettableStacks v1.4.0
⌃ [9fe22ead] RespecializeParams v1.3.0
  [79098fc4] Rmath v0.9.0
⌃ [47965b36] RootedTrees v2.27.0
⌃ [f2b01f46] Roots v3.0.15
⌃ [5eaf0fd0] RoundingEmulator v0.2.1
⌃ [7e49a35a] RuntimeGeneratedFunctions v0.5.27
⌃ [fdea26ae] SIMD v3.8.2
⌃ [0bca4576] SciMLBase v3.63.8
  [b3e5b1b7] SciMLBenchmarkTools v1.2.0
⌃ [31c91b34] SciMLBenchmarks v0.2.1
⌃ [19f34311] SciMLJacobianOperators v0.1.20
⌃ [a6db7da4] SciMLLogging v2.1.0
⌃ [c0aeaf25] SciMLOperators v1.30.4
⌃ [431bcebd] SciMLPublic v1.3.0
⌃ [53ae85a6] SciMLStructures v1.10.6
  [7e506255] ScopedValues v1.6.2
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
⌃ [65257c39] ShaderAbstractions v0.5.1
  [992d4aef] Showoff v1.1.1
  [73760f76] SignedDistanceFields v0.4.1
⌃ [be0294bd] SimpleBoundaryValueDiffEq v1.6.0
⌃ [727e6d20] SimpleNonlinearSolve v2.14.6
  [699a6c99] SimpleTraits v0.9.6
⌃ [45858cf5] Sixel v0.1.6
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
⌃ [a57abbd0] SparseColumnPivotedQR v2.1.8
  [9f842d2f] SparseConnectivityTracer v1.2.5
⌃ [0a514795] SparseMatrixColorings v0.4.29
  [276daf66] SpecialFunctions v2.9.2
  [cae243ae] StackViews v0.1.2
⌃ [90137ffa] StaticArrays v1.9.25
  [1e83bf80] StaticArraysCore v1.4.5
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
  [2913bbd2] StatsBase v0.34.14
  [4c63d2b9] StatsFuns v2.3.1
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
⌃ [09ab397b] StructArrays v0.7.4
⌃ [2efcf032] SymbolicIndexingInterface v0.3.56
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [62fd8b95] TensorCore v0.1.1
  [731e570b] TiffImages v0.11.10
  [a759f4b9] TimerOutputs v1.2.3
  [3bb67fe8] TranscodingStreams v0.11.3
  [981d1d27] TriplotBase v0.1.0
  [781d530d] TruncatedStacktraces v1.4.0
  [1cfade01] UnicodeFun v0.4.1
  [1986cc42] Unitful v1.29.0
  [013be700] UnsafeAtomics v0.4.0
  [41fe7b60] Unzip v0.2.0
  [44d3d7a6] Weave v0.10.12
  [e3aaa7dc] WebP v0.1.3
  [efce3f68] WoodburyMatrices v1.1.0
  [ddb6d928] YAML v0.4.18
⌃ [6e34b625] Bzip2_jll v1.0.9+0
  [4e9b3aee] CRlibm_jll v1.0.3+0
  [83423d85] Cairo_jll v1.18.8+1
  [a38c48d9] CoreMath_jll v0.1.0+0
  [ee1fde0b] Dbus_jll v1.16.2+0
⌅ [5ae413db] EarCut_jll v2.2.4+0
  [2702e6a9] EpollShim_jll v0.0.20230411+1
⌃ [2e619515] Expat_jll v2.10.0+0
⌃ [b22a6f82] FFMPEG_jll v9.0.2+0
  [a3f928ae] Fontconfig_jll v2.18.4+0
⌅ [d7e528f0] FreeType2_jll v2.14.3+1
  [559328eb] FriBidi_jll v1.0.19+0
  [0656b61e] GLFW_jll v3.5.1+0
⌅ [d2c73de3] GR_jll v0.73.27+0
⌅ [b0724c58] GettextRuntime_jll v0.22.4+0
⌅ [61579ee1] Ghostscript_jll v9.55.1+0
  [59f7168a] Giflib_jll v6.1.3+0
⌃ [7746bdde] Glib_jll v2.90.1+0
  [3b182d85] Graphite2_jll v1.3.16+0
⌃ [2e76f6c2] HarfBuzz_jll v100.15001.0+0
  [905a6f67] Imath_jll v3.2.2+0
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
⌃ [aacddb02] JpegTurbo_jll v3.2.1+0
⌃ [c1c5ebd0] LAME_jll v3.100.3+0
⌃ [88015f11] LERC_jll v4.3.0+0
⌅ [dad2f222] LLVMExtra_jll v0.0.60+0
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
⌅ [e9f186c6] Libffi_jll v3.4.7+0
⌃ [7e76a0d4] Libglvnd_jll v1.7.1+1
⌃ [94ce4f54] Libiconv_jll v1.18.1
  [4b2f31a3] Libmount_jll v2.42.4+0
  [89763e89] Libtiff_jll v4.7.3+0
  [38a345b3] Libuuid_jll v2.42.4+0
  [856f044c] MKL_jll v2025.2.0+0
  [c771fb93] ODEInterface_jll v0.0.2+2
  [e7412a2a] Ogg_jll v1.3.6+0
  [6cdc7f73] OpenBLASConsistentFPCSR_jll v0.3.34+0
⌃ [18a262bb] OpenEXR_jll v3.5.4+0
⌅ [95196869] OpenJPH_jll v0.32.0+0
  [efe28fd5] OpenSpecFun_jll v0.5.6+0
  [91d4177d] Opus_jll v1.6.1+0
⌃ [36c8627f] Pango_jll v1.58.2+0
  [30392449] Pixman_jll v0.46.4+0
  [c0090381] Qt6Base_jll v6.10.2+2
  [629bc702] Qt6Declarative_jll v6.10.2+2
  [ce943373] Qt6ShaderTools_jll v6.10.2+1
  [6de9746b] Qt6Svg_jll v6.10.2+0
  [e99dba38] Qt6Wayland_jll v6.10.2+1
  [f50d1b31] Rmath_jll v0.5.2+0
  [a44049a8] Vulkan_Loader_jll v1.3.243+0
  [a2964d1f] Wayland_jll v1.24.0+0
⌃ [ffd25f8a] XZ_jll v5.8.4+0
  [f67eecfb] Xorg_libICE_jll v1.1.2+0
  [c834827a] Xorg_libSM_jll v1.2.6+0
⌃ [4f6342f7] Xorg_libX11_jll v1.8.14+0
  [0c0b7dd1] Xorg_libXau_jll v1.0.13+0
⌃ [935fb764] Xorg_libXcursor_jll v1.2.4+0
  [a3789734] Xorg_libXdmcp_jll v1.1.6+0
  [1082639a] Xorg_libXext_jll v1.3.8+0
  [d091e8ba] Xorg_libXfixes_jll v6.0.2+0
  [a51aa0fd] Xorg_libXi_jll v1.8.5+0
  [d1454406] Xorg_libXinerama_jll v1.1.7+0
  [ec84b674] Xorg_libXrandr_jll v1.5.6+0
  [ea2f1a96] Xorg_libXrender_jll v0.9.13+0
⌃ [a65dc6b1] Xorg_libpciaccess_jll v0.19.0+0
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
⌃ [3161d3a3] Zstd_jll v1.5.7+2
  [35ca27e7] eudev_jll v3.2.14+0
⌅ [214eeab7] fzf_jll v0.61.1+0
  [9a68df92] isoband_jll v0.2.4+0
  [a4ae2306] libaom_jll v3.15.3+0
  [0ac62f75] libass_jll v0.17.5+0
  [1183f4f0] libdecor_jll v0.2.2+0
⌃ [46979653] libdeflate_jll v1.26.0+1
  [8e53e030] libdrm_jll v2.4.134+0
  [2db6ffa8] libevdev_jll v1.13.4+0
⌅ [f638f0a6] libfdk_aac_jll v2.0.4+0
⌃ [36db933b] libinput_jll v1.28.1+0
  [b53b4c65] libpng_jll v1.6.59+1
  [075b6546] libsixel_jll v1.80.702+0
  [9a156e7d] libva_jll v2.24.1+0
  [f27f6e37] libvorbis_jll v1.3.8+0
  [c5f90fcd] libwebp_jll v1.6.1+0
  [009596ad] mtdev_jll v1.1.7+0
  [1317d2d5] oneTBB_jll v2023.1.0+0
⌅ [1270edf5] x264_jll v10164.0.1+0
⌅ [dfaa095f] x265_jll v4.1.0+0
  [d8fb68d0] xkbcommon_jll v1.13.0+0
  [0dad84c5] ArgTools v1.1.2
  [56f22d72] Artifacts v1.11.0
  [2a0f44e3] Base64 v1.11.0
  [8bf52ea8] CRC32c v1.11.0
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
  [1a1011a3] SharedArrays v1.11.0
  [6462fe0b] Sockets v1.11.0
  [2f01184e] SparseArrays v1.12.0
  [f489334b] StyledStrings v1.11.0
  [4607b0f0] SuiteSparse
  [fa267f1f] TOML v1.0.3
  [a4e569a6] Tar v1.10.0
  [8dfed614] Test v1.11.0
  [cf7118a7] UUIDs v1.11.0
  [4ec0a83e] Unicode v1.11.0
  [e66e0078] CompilerSupportLibraries_jll v1.3.0+1
  [deac9b47] LibCURL_jll v8.15.0+0
  [e37daf67] LibGit2_jll v1.9.0+0
  [29816b5a] LibSSH2_jll v1.11.3+1
  [14a3606d] MozillaCACerts_jll v2025.11.4
  [4536629a] OpenBLAS_jll v0.3.29+0
  [05823500] OpenLibm_jll v0.8.7+0
  [458c3c95] OpenSSL_jll v3.5.4+0
  [efcefdf7] PCRE2_jll v10.44.0+1
  [bea87d4a] SuiteSparse_jll v7.8.3+2
  [83775a58] Zlib_jll v1.3.1+2
  [8e850b90] libblastrampoline_jll v5.15.0+0
  [8e850ede] nghttp2_jll v1.64.0+1
  [3f19e933] p7zip_jll v17.7.0+0
Info Packages marked with ⌃ and ⌅ have new versions available. Those with ⌃ may be upgradable, but those with ⌅ are restricted by compatibility constraints from upgrading. To see why use `status --outdated -m`
```

