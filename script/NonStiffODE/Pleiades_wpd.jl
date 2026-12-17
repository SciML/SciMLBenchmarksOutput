
using OrdinaryDiffEq, ODEInterfaceDiffEq, LSODA, Sundials, DiffEqDevTools, IRKGaussLegendre
using OrdinaryDiffEqAdamsBashforthMoulton, OrdinaryDiffEqExtrapolation, OrdinaryDiffEqHighOrderRK, OrdinaryDiffEqLowOrderRK, OrdinaryDiffEqSDC
using SciMLLogging

f = (du, u, p, t) -> begin
    @inbounds begin
        x = view(u, 1:7)   # x
        y = view(u, 8:14)  # y
        v = view(u, 15:21) # x′
        w = view(u, 22:28) # y′
        du[1:7] .= v
        du[8:14] .= w
        for i in 15:28
            du[i] = zero(u[1])
        end
        for i in 1:7, j in 1:7

            if i != j
                r = ((x[i]-x[j])^2 + (y[i] - y[j])^2)^(3/2)
                du[14 + i] += j*(x[j] - x[i])/r
                du[21 + i] += j*(y[j] - y[i])/r
            end
        end
    end
end

prob = ODEProblem{true, SciMLBase.FullSpecialize}(f,
    [3.0, 3.0, -1.0, -3.0, 2.0, -2.0, 2.0, 3.0, -3.0, 2.0, 0, 0,
        -4.0, 4.0, 0, 0, 0, 0, 0, 1.75, -1.5, 0, 0, 0, -1.25, 1, 0, 0],
    (0.0, 3.0))

abstols = 1.0 ./ 10.0 .^ (6:9)
reltols = 1.0 ./ 10.0 .^ (3:6);

using Plots;
gr()


sol = solve(prob, Vern8(), abstol = 1/10^12, reltol = 1/10^10, maxiters = 1000000)
test_sol = TestSolution(sol);
plot(sol)


#setups = [Dict(:alg=>ode45())]
#wp = WorkPrecisionSet(prob,abstols,reltols,setups;appxsol=test_sol,save_everystep=false,numruns=100,maxiters=10000)
#plot(wp)


setups = [Dict(:alg=>DP5())
          Dict(:alg=>dopri5())
          Dict(:alg=>Tsit5())
          Dict(:alg=>Vern6())
          Dict(:alg=>IRKGL16(simd = false))
          Dict(:alg=>IRKGL16(simd = true))]
wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol,
    save_everystep = false, verbose = SciMLLogging.None(), numruns = 100, maxiters = 10000)
plot(wp)


setups = [Dict(:alg=>DP5())
          Dict(:alg=>Tsit5())
          Dict(:alg=>Vern6())
          Dict(:alg=>IRKGL16(simd = false))
          Dict(:alg=>IRKGL16(simd = true))]
wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol, verbose = SciMLLogging.None(), numruns = 100,
    maxiters = 10000, error_estimate = :L2, dense_errors = true)
plot(wp)


#setups = [Dict(:alg=>ode78())]
#wp = WorkPrecisionSet(prob,abstols,reltols,setups;appxsol=test_sol,save_everystep=false,numruns=100,maxiters=1000)
#plot(wp)


setups = [Dict(:alg=>DP8())
          Dict(:alg=>Vern6())
          Dict(:alg=>Vern7())
          Dict(:alg=>Vern8())
          Dict(:alg=>Vern9())
          Dict(:alg=>IRKGL16(simd = false))
          Dict(:alg=>IRKGL16(simd = true))
          Dict(:alg=>dop853())]
wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol,
    save_everystep = false, verbose = SciMLLogging.None(), numruns = 100, maxiters = 1000)
plot(wp)


setups = [Dict(:alg=>odex())
          Dict(:alg=>Vern7())
          Dict(:alg=>CVODE_Adams())
          Dict(:alg=>lsoda())
          Dict(:alg=>Vern6())
          Dict(:alg=>Tsit5())
          Dict(:alg=>IRKGL16(simd = false))
          Dict(:alg=>IRKGL16(simd = true))
          Dict(:alg=>ddeabm())
          Dict(:alg=>ARKODE(Sundials.Explicit(), order = 6))]
wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol,
    save_everystep = false, verbose = SciMLLogging.None(), numruns = 20)
plot(wp)


setups = [Dict(:alg=>DP8())
          Dict(:alg=>Vern6())
          Dict(:alg=>Vern7())
          Dict(:alg=>Vern8())
          Dict(:alg=>Vern9())
          Dict(:alg=>IRKGL16(simd = false))
          Dict(:alg=>IRKGL16(simd = true))]
wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol, verbose = SciMLLogging.None(), numruns = 100,
    maxiters = 1000, error_estimate = :L2, dense_errors = true)
plot(wp)


setups = [Dict(:alg=>Tsit5())
          Dict(:alg=>Vern9())
          Dict(:alg=>VCABM())
          Dict(:alg=>IRKGL16(simd = false))
          Dict(:alg=>IRKGL16(simd = true))
          Dict(:alg=>AitkenNeville(min_order = 1, max_order = 9, init_order = 4, threading = true))
          Dict(:alg=>ExtrapolationMidpointDeuflhard(
              min_order = 1, max_order = 9, init_order = 4, threading = true))
          Dict(:alg=>ExtrapolationMidpointHairerWanner(
              min_order = 2, max_order = 11, init_order = 4, threading = true))]
solnames = ["Tsit5", "Vern9", "VCABM", "IRKGL16", "IRKGL16 SIMD",
    "AitkenNeville", "Midpoint Deuflhard", "Midpoint Hairer Wanner"]
wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol, names = solnames,
    save_everystep = false, verbose = SciMLLogging.None(), numruns = 100)
plot(wp)


setups = [Dict(:alg=>ExtrapolationMidpointDeuflhard(
              min_order = 1, max_order = 9, init_order = 9, threading = false))
          Dict(:alg=>ExtrapolationMidpointHairerWanner(
              min_order = 2, max_order = 11, init_order = 4, threading = false))
          Dict(:alg=>ExtrapolationMidpointHairerWanner(
              min_order = 2, max_order = 11, init_order = 4, threading = true))
          Dict(:alg=>ExtrapolationMidpointHairerWanner(
              min_order = 2, max_order = 11, init_order = 4,
              sequence = :romberg, threading = true))
          Dict(:alg=>ExtrapolationMidpointHairerWanner(
              min_order = 2, max_order = 11, init_order = 4,
              sequence = :bulirsch, threading = true))]
solnames = ["Deuflhard", "No threads", "standard", "Romberg", "Bulirsch"]
wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol, names = solnames,
    save_everystep = false, verbose = SciMLLogging.None(), numruns = 100)
plot(wp)


setups = [Dict(:alg=>ExtrapolationMidpointHairerWanner(
              min_order = 2, max_order = 11, init_order = 10, threading = true))
          Dict(:alg=>ExtrapolationMidpointHairerWanner(
              min_order = 2, max_order = 11, init_order = 4, threading = true))
          Dict(:alg=>ExtrapolationMidpointHairerWanner(
              min_order = 5, max_order = 11, init_order = 10, threading = true))
          Dict(:alg=>ExtrapolationMidpointHairerWanner(
              min_order = 2, max_order = 15, init_order = 10, threading = true))
          Dict(:alg=>ExtrapolationMidpointHairerWanner(
              min_order = 5, max_order = 7, init_order = 6, threading = true))]
solnames = ["1", "2", "3", "4", "5"]
wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol, names = solnames,
    save_everystep = false, verbose = SciMLLogging.None(), numruns = 100)
plot(wp)


setups = [Dict(:alg=>Tsit5())
          Dict(:alg=>Vern9())
          Dict(:alg=>SDC(sweeper = SDCSweeper.FE, num_nodes = 4, num_sweeps = 4))
          Dict(:alg=>SDC(sweeper = SDCSweeper.FE, num_nodes = 4, num_sweeps = 7))]
solnames = ["Tsit5", "Vern9", "SDC-FE (4 nodes, 4 sweeps)", "SDC-FE (4 nodes, 7 sweeps)"]
wp = WorkPrecisionSet(prob, abstols, reltols, setups; appxsol = test_sol, names = solnames,
    save_everystep = false, verbose = SciMLLogging.None(), numruns = 100)
plot(wp)


using Statistics
tighter_ref = solve(prob, Vern9(), abstol = 1 / 10^14, reltol = 1 / 10^12,
    maxiters = 1000000)
ref_floor = mean(abs.(sol.u[end] - tighter_ref.u[end]))
println("Final-point gap between the reference and a tighter solve: ", ref_floor)
for (name, setup) in zip(solnames[3:4], setups[3:4])
    for (abstol, reltol) in zip(abstols, reltols)
        s = solve(prob, setup[:alg]; abstol = abstol, reltol = reltol)
        err = mean(abs.(s.u[end] - test_sol(s.t[end])))
        flag = err <= 10 * ref_floor ? " (reference-limited)" : ""
        println("$name abstol=$abstol reltol=$reltol: nf=$(s.stats.nf), final error=$err$flag")
    end
end


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])

