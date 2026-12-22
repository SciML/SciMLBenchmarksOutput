using StochasticDiffEq, SDEProblemLibrary, Random
import OrdinaryDiffEqCore: PIController
Random.seed!(200)
prob = SDEProblemLibrary.oval2ModelExample(largeFluctuations = true, useBigs = false)

using LinearAlgebra
BLAS.set_num_threads(1)


Random.seed!(200)
@time for i in 1:10
    sol = solve(
        prob, SRIW1(), dt = (1 / 2)^(18), controller = PIController(SRIW1(); qmax = 1.125),
        saveat = 0.1, maxiters = 1.0e7, abstol = 1.0e-5, reltol = 1.0e-3
    )
end


Random.seed!(200)
@time for i in 1:10
    @show i
    sol = solve(prob, ImplicitEM(), dt = 1 / 60000)
end


Random.seed!(200)
@time for i in 1:10
    @show i
    sol = solve(prob, ImplicitRKMil(), dt = 1 / 50000)
end


Random.seed!(200)
@time for i in 1:10
    sol = solve(
        prob, SOSRI(), dt = (1 / 2)^(18), controller = PIController(SOSRI(); qmax = 1.125),
        saveat = 0.1, maxiters = 1.0e7, abstol = 1.0e-4, reltol = 1.0e-2
    )
end


Random.seed!(200)
@time for i in 1:10
    sol = solve(
        prob, SOSRI2(), dt = (1 / 2)^(18), controller = PIController(SOSRI2(); qmax = 1.125),
        saveat = 0.1, maxiters = 1.0e7, abstol = 1.0e-4, reltol = 1.0e-4
    )
end


Random.seed!(200)
@time for i in 1:10
    sol = solve(
        prob, SOSRI2(), dt = (1 / 2)^(18), controller = PIController(SOSRI2(); qmax = 1.125),
        saveat = 0.1, maxiters = 1.0e7, abstol = 1.0e-5, reltol = 1.0e-3
    )
end


Random.seed!(200)
@time for i in 1:10
    sol = solve(
        prob, SOSRI(), dt = (1 / 2)^(18), controller = PIController(SOSRI(); qmax = 1.125),
        saveat = 0.1, maxiters = 1.0e7, abstol = 1.0e-3, reltol = 1.0e-2
    )
end


Random.seed!(200)
@time for i in 1:10
    sol = solve(
        prob, SOSRI(), dt = (1 / 2)^(18), controller = PIController(SOSRI(); qmax = 1.125),
        saveat = 0.1, maxiters = 1.0e7, abstol = 1.0e-4, reltol = 1.0e-4
    )
end


Random.seed!(200)
@time for i in 1:10
    sol = solve(
        prob, SOSRI(), dt = (1 / 2)^(18), controller = PIController(SOSRI(); qmax = 1.125),
        saveat = 0.1, maxiters = 1.0e7, abstol = 1.0e-2, reltol = 1.0e-2
    )
end


Random.seed!(200)
@time for i in 1:10
    sol = solve(
        prob, SOSRI(), dt = (1 / 2)^(18), controller = PIController(SOSRI(); qmax = 1.125),
        saveat = 0.1, maxiters = 1.0e7, abstol = 1.0e-5, reltol = 1.0e-3
    )
end


Random.seed!(200)
@time for i in 1:10
    sol = solve(
        prob, SOSRI(), dt = (1 / 2)^(18), controller = PIController(SOSRI(); qmax = 1.125),
        saveat = 0.1, maxiters = 1.0e7, abstol = 1.0e-2, reltol = 1.0e-1
    )
end


Random.seed!(200)
@time for i in 1:10
    sol = solve(
        prob, SOSRI2(), dt = (1 / 2)^(18), controller = PIController(SOSRI2(); qmax = 1.125),
        saveat = 0.1, maxiters = 1.0e7, abstol = 1.0e-4, reltol = 1.0e-1
    )
end


Random.seed!(200)
@time for i in 1:10
    @show i
    sol = solve(prob, ImplicitEM(), dt = 1 / 50000)
end


Random.seed!(200)
@time for i in 1:10
    @show i
    sol = solve(prob, ImplicitRKMil(), dt = 1 / 40000)
end


using SciMLBenchmarks
SciMLBenchmarks.bench_footer(WEAVE_ARGS[:folder], WEAVE_ARGS[:file])
