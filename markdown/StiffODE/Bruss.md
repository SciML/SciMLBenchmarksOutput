---
author: "Chris Rackauckas and Utkarsh"
title: "Brusselator Work-Precision Diagrams"
---
```julia
using OrdinaryDiffEq, DiffEqDevTools, Sundials, ParameterizedFunctions, Plots,
      ODEInterfaceDiffEq, LSODA, SparseArrays, LinearSolve,
      LinearAlgebra, IncompleteLU, AlgebraicMultigrid, Symbolics, ModelingToolkit,
      RecursiveFactorization, SciMLLogging
using OrdinaryDiffEqBDF, OrdinaryDiffEqSDIRK, OrdinaryDiffEqStabilizedRK
gr()

const N = 8

xyd_brusselator = range(0, stop = 1, length = N)
brusselator_f(x, y, t) = (((x-0.3)^2 + (y-0.6)^2) <= 0.1^2) * (t >= 1.1) * 5.0
limit(a, N) = a == N+1 ? 1 : a == 0 ? N : a
function brusselator_2d_loop(du, u, p, t)
    A, B, alpha, dx = p
    alpha = alpha/dx^2
    @inbounds for I in CartesianIndices((N, N))
        i, j = Tuple(I)
        x, y = xyd_brusselator[I[1]], xyd_brusselator[I[2]]
        ip1, im1, jp1, jm1 = limit(i+1, N), limit(i-1, N), limit(j+1, N), limit(j-1, N)
        du[i, j, 1] = alpha*(u[im1, j, 1] + u[ip1, j, 1] + u[i, jp1, 1] + u[i, jm1, 1] -
                             4u[i, j, 1]) +
                      B + u[i, j, 1]^2*u[i, j, 2] - (A + 1)*u[i, j, 1] +
                      brusselator_f(x, y, t)
        du[i, j, 2] = alpha*(u[im1, j, 2] + u[ip1, j, 2] + u[i, jp1, 2] + u[i, jm1, 2] -
                             4u[i, j, 2]) +
                      A*u[i, j, 1] - u[i, j, 1]^2*u[i, j, 2]
    end
end
p = (3.4, 1.0, 10.0, step(xyd_brusselator))

input = rand(N, N, 2)
output = similar(input)
sparsity_pattern = Symbolics.jacobian_sparsity(brusselator_2d_loop, output, input, p, 0.0)
jac_sparsity = Float64.(sparse(sparsity_pattern))
f = ODEFunction{true, SciMLBase.FullSpecialize}(brusselator_2d_loop; jac_prototype = jac_sparsity)
function init_brusselator_2d(xyd)
    N = length(xyd)
    u = zeros(N, N, 2)
    for I in CartesianIndices((N, N))
        x = xyd[I[1]]
        y = xyd[I[2]]
        u[I, 1] = 22*(y*(1-y))^(3/2)
        u[I, 2] = 27*(x*(1-x))^(3/2)
    end
    u
end
u0 = init_brusselator_2d(xyd_brusselator)
prob = ODEProblem(f, u0, (0.0, 11.5), p);
```


```julia
prob_mtk = ODEProblem(
    complete(modelingtoolkitize(prob)), [], (0.0, 11.5), jac = true, sparse = true);
```




Also comparing with MethodOfLines.jl:

```julia
using MethodOfLines, DomainSets
@parameters x y t
@variables u(..) v(..)
Dt = Differential(t)
Dx = Differential(x)
Dy = Differential(y)
Dxx = Differential(x)^2
Dyy = Differential(y)^2

∇²(u) = Dxx(u) + Dyy(u)

brusselator_f(x, y, t) = (((x-0.3)^2 + (y-0.6)^2) <= 0.1^2) * (t >= 1.1) * 5.0

x_min = y_min = t_min = 0.0
x_max = y_max = 1.0
t_max = 11.5

α = 10.0

u0_mol(x, y, t) = 22(y*(1-y))^(3/2)
v0_mol(x, y, t) = 27(x*(1-x))^(3/2)

eq = [
    Dt(u(x, y, t)) ~
    1.0 + v(x, y, t)*u(x, y, t)^2 - 4.4*u(x, y, t) + α*∇²(u(x, y, t)) +
    brusselator_f(x, y, t),
    Dt(v(x, y, t)) ~ 3.4*u(x, y, t) - v(x, y, t)*u(x, y, t)^2 + α*∇²(v(x, y, t))]

domains = [x ∈ Interval(x_min, x_max),
    y ∈ Interval(y_min, y_max),
    t ∈ Interval(t_min, t_max)]

bcs = [u(x, y, 0) ~ u0_mol(x, y, 0),
    u(0, y, t) ~ u(1, y, t),
    u(x, 0, t) ~ u(x, 1, t), v(x, y, 0) ~ v0_mol(x, y, 0),
    v(0, y, t) ~ v(1, y, t),
    v(x, 0, t) ~ v(x, 1, t)]

@named pdesys = PDESystem(eq, bcs, domains, [x, y, t], [u(x, y, t), v(x, y, t)])

# Method of lines discretization

dx = 1/N
dy = 1/N

order = 2

discretization = MOLFiniteDifference(
    [x=>dx, y=>dy], t; approx_order = order, jac = true, sparse = true, wrap = Val(false))

# Convert the PDE system into an ODE problem
prob_mol = discretize(pdesys, discretization)
```

```
ODEProblem with uType Vector{Float64} and tType Float64. In-place: true
Initialization status: FULLY_DETERMINED
Non-trivial mass matrix: false
timespan: (0.0, 11.5)
u0: 128-element Vector{Float64}:
 0.0
 0.0
 0.0
 0.0
 0.0
 0.0
 0.0
 0.0
 0.9766542925609525
 0.9766542925609525
 ⋮
 0.7957923865311465
 0.0
 0.7957923865311465
 1.7861773953054048
 2.4962587973602495
 2.7500000000000004
 2.496258797360249
 1.7861773953054048
 0.7957923865311465
```



```julia
using Base.Experimental: Const, @aliasscope
macro vp(expr)
    nodes = (Symbol("llvm.loop.vectorize.predicate.enable"), 1)
    if expr.head != :for
        error("Syntax error: loopinfo needs a for loop")
    end
    push!(expr.args[2].args, Expr(:loopinfo, nodes))
    return esc(expr)
end

struct Brusselator2DLoop <: Function
    N::Int
    s::Float64
end
function (b::Brusselator2DLoop)(du, unc, p, t)
    N = b.N
    s = b.s
    A, B, alpha, dx = p
    alpha = alpha/abs2(dx)
    u = Base.Experimental.Const(unc)
    Base.Experimental.@aliasscope begin
        @inbounds @fastmath begin
            b = ((abs2(-0.3) + abs2(-0.6)) <= abs2(0.1)) * (t >= 1.1) * 5.0
            du1 = alpha*(u[N, 1, 1] + u[2, 1, 1] + u[1, 2, 1] + u[1, N, 1] - 4u[1, 1, 1]) +
                  B + abs2(u[1, 1, 1])*u[1, 1, 2] - (A + 1)*u[1, 1, 1] + b
            du2 = alpha*(u[N, 1, 2] + u[2, 1, 2] + u[1, 2, 2] + u[1, N, 2] - 4u[1, 1, 2]) +
                  A*u[1, 1, 1] - abs2(u[1, 1, 1])*u[1, 1, 2]
            du[1, 1, 1] = du1
            du[1, 1, 2] = du2
            @vp for i in 2:(N - 1)
                x = (i-1)*s
                ip1 = i+1
                im1 = i-1
                b = ((abs2(x-0.3) + abs2(-0.6)) <= abs2(0.1)) * (t >= 1.1) * 5.0
                du1 = alpha*(u[im1, 1, 1] + u[ip1, 1, 1] + u[i, 2, 1] + u[i, N, 1] -
                             4u[i, 1, 1]) +
                      B + abs2(u[i, 1, 1])*u[i, 1, 2] - (A + 1)*u[i, 1, 1] + b
                du2 = alpha*(u[im1, 1, 2] + u[ip1, 1, 2] + u[i, 2, 2] + u[i, N, 2] -
                             4u[i, 1, 2]) +
                      A*u[i, 1, 1] - abs2(u[i, 1, 1])*u[i, 1, 2]
                du[i, 1, 1] = du1
                du[i, 1, 2] = du2
            end
            b = ((abs2(0.7) + abs2(-0.6)) <= abs2(0.1)) * (t >= 1.1) * 5.0
            du1 = alpha*(u[N - 1, 1, 1] + u[1, 1, 1] + u[N, 2, 1] + u[N, N, 1] -
                         4u[N, 1, 1]) +
                  B + abs2(u[N, 1, 1])*u[N, 1, 2] - (A + 1)*u[N, 1, 1] + b
            du2 = alpha*(u[N - 1, 1, 2] + u[1, 1, 2] + u[N, 2, 2] + u[N, N, 2] -
                         4u[N, 1, 2]) +
                  A*u[N, 1, 1] - abs2(u[N, 1, 1])*u[N, 1, 2]
            du[N, 1, 1] = du1
            du[N, 1, 2] = du2
            for j in 2:(N - 1)
                y = (j-1)*s
                jp1 = j+1
                jm1 = j-1
                b0 = ((abs2(-0.3) + abs2(y-0.6)) <= abs2(0.1)) * (t >= 1.1) * 5.0
                du[1, j, 1] = alpha*(u[N, j, 1] + u[2, j, 1] + u[1, jp1, 1] + u[1, jm1, 1] -
                                     4u[1, j, 1]) +
                              B + abs2(u[1, j, 1])*u[1, j, 2] - (A + 1)*u[1, j, 1] + b0
                du[1, j, 2] = alpha*(u[N, j, 2] + u[2, j, 2] + u[1, jp1, 2] + u[1, jm1, 2] -
                                     4u[1, j, 2]) +
                              A*u[1, j, 1] - abs2(u[1, j, 1])*u[1, j, 2]
                @vp for i in 2:(N - 1)
                    x = (i-1)*s
                    b = ((abs2(x-0.3) + abs2(y-0.6)) <= abs2(0.1)) * (t >= 1.1) * 5.0
                    du1 = alpha*(u[i - 1, j, 1] + u[i + 1, j, 1] + u[i, jp1, 1] +
                                 u[i, jm1, 1] - 4u[i, j, 1]) +
                          B + abs2(u[i, j, 1])*u[i, j, 2] - (A + 1)*u[i, j, 1] + b
                    du2 = alpha*(u[i - 1, j, 2] + u[i + 1, j, 2] + u[i, jp1, 2] +
                                 u[i, jm1, 2] - 4u[i, j, 2]) +
                          A*u[i, j, 1] - abs2(u[i, j, 1])*u[i, j, 2]
                    du[i, j, 1] = du1
                    du[i, j, 2] = du2
                end
                bN = ((abs2(0.7) + abs2(y-0.6)) <= abs2(0.1)) * (t >= 1.1) * 5.0
                du[N, j, 1] = alpha*(u[N - 1, j, 1] + u[1, j, 1] + u[N, jp1, 1] +
                                     u[N, jm1, 1] - 4u[N, j, 1]) +
                              B + abs2(u[N, j, 1])*u[N, j, 2] - (A + 1)*u[N, j, 1] + bN
                du[N, j, 2] = alpha*(u[N - 1, j, 2] + u[1, j, 2] + u[N, jp1, 2] +
                                     u[N, jm1, 2] - 4u[N, j, 2]) +
                              A*u[N, j, 1] - abs2(u[N, j, 1])*u[N, j, 2]
            end
            b = ((abs2(-0.3) + abs2(0.4)) <= abs2(0.1)) * (t >= 1.1) * 5.0
            du1 = alpha*(u[N, N, 1] + u[2, N, 1] + u[1, 1, 1] + u[1, N - 1, 1] -
                         4u[1, N, 1]) +
                  B + abs2(u[1, N, 1])*u[1, N, 2] - (A + 1)*u[1, N, 1] + b
            du2 = alpha*(u[N, N, 2] + u[2, N, 2] + u[1, 1, 2] + u[1, N - 1, 2] -
                         4u[1, N, 2]) +
                  A*u[1, N, 1] - abs2(u[1, N, 1])*u[1, N, 2]
            du[1, N, 1] = du1
            du[1, N, 2] = du2
            @vp for i in 2:(N - 1)
                x = (i-1)*s
                ip1 = i+1
                im1 = i-1
                b = ((abs2(x-0.3) + abs2(0.4)) <= abs2(0.1)) * (t >= 1.1) * 5.0
                du1 = alpha*(u[im1, N, 1] + u[ip1, N, 1] + u[i, 1, 1] + u[i, N - 1, 1] -
                             4u[i, N, 1]) +
                      B + abs2(u[i, N, 1])*u[i, N, 2] - (A + 1)*u[i, N, 1] + b
                du2 = alpha*(u[im1, N, 2] + u[ip1, N, 2] + u[i, 1, 2] + u[i, N - 1, 2] -
                             4u[i, N, 2]) +
                      A*u[i, N, 1] - abs2(u[i, N, 1])*u[i, N, 2]
                du[i, N, 1] = du1
                du[i, N, 2] = du2
            end
            b = ((abs2(0.7) + abs2(0.4)) <= abs2(0.1)) * (t >= 1.1) * 5.0
            du1 = alpha*(u[N - 1, N, 1] + u[1, N, 1] + u[N, 1, 1] + u[N, N - 1, 1] -
                         4u[N, N, 1]) +
                  B + abs2(u[N, N, 1])*u[N, N, 2] - (A + 1)*u[N, N, 1] + b
            du2 = alpha*(u[N - 1, N, 2] + u[1, N, 2] + u[N, 1, 2] + u[N, N - 1, 2] -
                         4u[N, N, 2]) +
                  A*u[N, N, 1] - abs2(u[N, N, 1])*u[N, N, 2]
            du[N, N, 1] = du1
            du[N, N, 2] = du2
        end
    end
end

function fast_bruss(N)
    xyd_brusselator = range(0, stop = 1, length = N)
    brusselator_2d_loop = Brusselator2DLoop(N, Float64(step(xyd_brusselator)))
    p = (3.4, 1.0, 10.0, step(xyd_brusselator))

    input = rand(N, N, 2)
    output = similar(input)
    sparsity_pattern = Symbolics.jacobian_sparsity(
        brusselator_2d_loop, output, input, p, 0.0)
    jac_sparsity = Float64.(sparse(sparsity_pattern))
    f = ODEFunction(brusselator_2d_loop; jac_prototype = jac_sparsity)
    u0 = zeros(N, N, 2)
    @inbounds for I in CartesianIndices((N, N))
        x = xyd_brusselator[I[1]]
        y = xyd_brusselator[I[2]]
        u0[I, 1] = 22*(y*(1-y))^(3/2)
        u0[I, 2] = 27*(x*(1-x))^(3/2)
    end
    return ODEProblem(f, u0, (0.0, 11.5), p)
end

fastprob = fast_bruss(N)
```

```
ODEProblem with uType Array{Float64, 3} and tType Float64. In-place: true
Non-trivial mass matrix: false
timespan: (0.0, 11.5)
u0: 8×8×2 Array{Float64, 3}:
[:, :, 1] =
 0.0  0.942661  2.02828  2.66625  2.66625  2.02828  0.942661  0.0
 0.0  0.942661  2.02828  2.66625  2.66625  2.02828  0.942661  0.0
 0.0  0.942661  2.02828  2.66625  2.66625  2.02828  0.942661  0.0
 0.0  0.942661  2.02828  2.66625  2.66625  2.02828  0.942661  0.0
 0.0  0.942661  2.02828  2.66625  2.66625  2.02828  0.942661  0.0
 0.0  0.942661  2.02828  2.66625  2.66625  2.02828  0.942661  0.0
 0.0  0.942661  2.02828  2.66625  2.66625  2.02828  0.942661  0.0
 0.0  0.942661  2.02828  2.66625  2.66625  2.02828  0.942661  0.0

[:, :, 2] =
 0.0      0.0      0.0      0.0      0.0      0.0      0.0      0.0
 1.1569   1.1569   1.1569   1.1569   1.1569   1.1569   1.1569   1.1569
 2.48926  2.48926  2.48926  2.48926  2.48926  2.48926  2.48926  2.48926
 3.27221  3.27221  3.27221  3.27221  3.27221  3.27221  3.27221  3.27221
 3.27221  3.27221  3.27221  3.27221  3.27221  3.27221  3.27221  3.27221
 2.48926  2.48926  2.48926  2.48926  2.48926  2.48926  2.48926  2.48926
 1.1569   1.1569   1.1569   1.1569   1.1569   1.1569   1.1569   1.1569
 0.0      0.0      0.0      0.0      0.0      0.0      0.0      0.0
```



```julia
sol = solve(prob, CVODE_BDF(), abstol = 1/10^14, reltol = 1/10^14)
sol2 = solve(prob_mtk, CVODE_BDF(linear_solver = :KLU), abstol = 1/10^14, reltol = 1/10^14)
sol3 = solve(prob_mol, CVODE_BDF(linear_solver = :KLU),
    abstol = 1/10^14, reltol = 1/10^14, wrap = Val(false))
```

```
retcode: Success
Interpolation: 3rd order Hermite
t: 7143-element Vector{Float64}:
  0.0
  1.4238870862469186e-15
  1.4240294749555432e-11
  1.5662900337424728e-10
  2.9901771199893913e-10
  5.160801982906716e-10
  8.725711852620078e-10
  1.4781897826487706e-9
  2.5196750445265957e-9
  4.319034942627398e-9
  ⋮
 11.495406176791194
 11.496001205189772
 11.49659623358835
 11.497191261986929
 11.497786290385507
 11.498381318784086
 11.498976347182664
 11.499571375581242
 11.5
u: 7143-element Vector{Vector{Float64}}:
 [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9766542925609525, 0.97665429256
09525  …  1.7861773953054048, 0.7957923865311465, 0.0, 0.7957923865311465, 
1.7861773953054048, 2.4962587973602495, 2.7500000000000004, 2.4962587973602
49, 1.7861773953054048, 0.7957923865311465]
 [1.7800261566757715e-12, 1.7838787595843077e-12, 1.788673427427272e-12, 1.
7921110849383928e-12, 1.7933395009321227e-12, 1.7921110849383928e-12, 1.788
673427427272e-12, 1.783878759584308e-12, 0.9766542925611701, 0.976654292561
1731  …  1.7861773953051494, 0.7957923865313222, 1.451815570303514e-12, 0.7
957923865313211, 1.786177395305144, 2.496258797359828, 2.749999999999533, 2
.4962587973598276, 1.786177395305144, 0.7957923865313211]
 [1.7802041309561312e-8, 1.7840571189693174e-8, 1.7888522661068798e-8, 1.79
22902672131794e-8, 1.7935188059760784e-8, 1.792290267213179e-8, 1.788852266
1068798e-8, 1.7840571189693174e-8, 0.9766542947374913, 0.9766542947672135  
…  1.7861773927526943, 0.7957923882887697, 1.4519607284922573e-8, 0.7957923
882778083, 1.7861773926974722, 2.4962587931457567, 2.749999995322024, 2.496
2587931457563, 1.7861773926974722, 0.7957923882778083]
 [1.958046352534055e-7, 1.9622842530506597e-7, 1.967558434287292e-7, 1.9713
398906013183e-7, 1.9726911599160383e-7, 1.9713398906013178e-7, 1.9675584342
87292e-7, 1.9622842530506597e-7, 0.9766543165007099, 0.9766543168276247  … 
 1.7861773672281442, 0.7957924058632492, 1.5970114639958973e-7, 0.795792405
7426853, 1.786177366620756, 2.496258751005046, 2.7499999485469364, 2.496258
7510050454, 1.786177366620756, 0.7957924057426853]
 [3.738072040103176e-7, 3.746162540951588e-7, 3.7562313871805606e-7, 3.7634
50498181779e-7, 3.766030182291104e-7, 3.763450498181779e-7, 3.7562313871805
606e-7, 3.746162540951588e-7, 0.976654338263937, 0.9766543388880443  …  1.7
861773417035964, 0.7957924234377355, 3.048826647424529e-7, 0.79579242320756
9, 1.7861773405440422, 2.4962587088643358, 2.7499999017718495, 2.4962587088
643353, 1.7861773405440422, 0.795792423207569]
 [6.451606906641518e-7, 6.465570447547621e-7, 6.48294845089084e-7, 6.495408
043552462e-7, 6.499860366145139e-7, 6.495408043552461e-7, 6.48294845089084e
-7, 6.465570447547621e-7, 0.9766543714406037, 0.9766543725177618  …  1.7861
773027930594, 0.7957924502289312, 5.26202566971035e-7, 0.7957924498316827, 
1.7861773007917632, 2.496258644623518, 2.7499998304662205, 2.49625864462351
78, 1.7861773007917632, 0.7957924498316827]
 [1.0908159630742983e-6, 1.0931768708239627e-6, 1.0961150843689888e-6, 1.09
8221709453607e-6, 1.0989744927618077e-6, 1.098221709453607e-6, 1.0961150843
689888e-6, 1.0931768708239627e-6, 0.9766544259281074, 0.9766544277493293  …
  1.7861772388886357, 0.7957924942292941, 8.896855727857615e-7, 0.795792493
5576396, 1.786177235504911, 2.496258539118087, 2.749999713357947, 2.4962585
391180867, 1.786177235504911, 0.7957924935576396]
 [1.8479093707522265e-6, 1.8519088917059916e-6, 1.8568864041708616e-6, 1.86
04551541697104e-6, 1.861730414262434e-6, 1.8604551541697104e-6, 1.856886404
1708616e-6, 1.8519088917059918e-6, 0.9766545184934048, 0.9766545215786648  
…  1.7861771303257372, 0.795792568978666, 1.5071821063075594e-6, 0.79579256
78408411, 1.7861771245934985, 2.496258359882011, 2.749999514410578, 2.49625
83598820105, 1.7861771245934985, 0.7957925678408411]
 [3.1498854062675967e-6, 3.156702851776998e-6, 3.165187349281769e-6, 3.1712
70515430318e-6, 3.173444278340797e-6, 3.1712705154303185e-6, 3.165187349281
769e-6, 3.1567028517769986e-6, 0.9766546776788019, 0.9766546829378283  …  1
.7861769436296946, 0.7957926975258515, 2.5690929250531193e-6, 0.79579269558
63499, 1.7861769338587072, 2.4962580516489004, 2.7499991722798534, 2.496258
0516489, 1.7861769338587072, 0.7957926955863499]
 [5.399288093915895e-6, 5.410974009673444e-6, 5.425517455752366e-6, 5.43594
47229291665e-6, 5.439670807788267e-6, 5.435944722929167e-6, 5.4255174557523
66e-6, 5.410974009673444e-6, 0.9766549527024437, 0.9766549617170394  …  1.7
861766210777967, 0.7957929196160421, 4.403738834272312e-6, 0.79579291629149
15, 1.7861766043291254, 2.49625751911889, 2.749998581185373, 2.496257519118
8896, 1.7861766043291254, 0.7957929162914915]
 ⋮
 [1.1868250023319835, 1.1868178668505516, 1.1868098565839507, 1.18680593314
9766, 1.1868098565839507, 1.1868178668505514, 1.1868250023319833, 1.1868277
845009023, 1.1868292775530003, 1.1868235093216672  …  4.073054582179821, 4.
072862583651809, 4.072869317358456, 4.073295464879039, 4.073968145047753, 4
.074636068880318, 4.073968145047753, 4.073295464879038, 4.072869317358456, 
4.0727264665571745]
 [1.1833625277229345, 1.1833554208131432, 1.1833474425332133, 1.18334353470
35859, 1.1833474425332133, 1.1833554208131432, 1.1833625277229347, 1.183365
2987354975, 1.1833667857711656, 1.1833610407289101  …  4.074780752583591, 4
.07458877112266, 4.074595507064251, 4.0750216167363735, 4.075694251137281, 
4.0763621486590385, 4.075694251137281, 4.0750216167363735, 4.07459550706425
06, 4.074452670553985]
 [1.1799277683814635, 1.1799206898803756, 1.179912743404996, 1.179908851091
2867, 1.179912743404996, 1.1799206898803756, 1.1799277683814635, 1.17993052
83013455, 1.179932009355021, 1.1799262873692946  …  4.0764781894149245, 4.0
762862249240435, 4.076292963087517, 4.076719035126443, 4.077391624019227, 4
.078059495378891, 4.077391624019227, 4.076719035126442, 4.076292963087516, 
4.076150140786888]
 [1.176520609729283, 1.1765135594737128, 1.1765056446204807, 1.176501767733
9105, 1.1765056446204807, 1.1765135594737128, 1.1765206097292829, 1.1765233
58620256, 1.1765248337264271, 1.1765191346644825  …  4.078147024310662, 4.0
77955076692647, 4.077961817064925, 4.078387851686253, 4.079060395331014, 4.
079728240677544, 4.079060395331014, 4.078387851686253, 4.077961817064924, 4
.077819008892429]
 [1.1731409359750058, 1.1731339138015449, 1.1731260303878035, 1.17312216883
94673, 1.1731260303878035, 1.1731339138015446, 1.1731409359750058, 1.173143
673900928, 1.1731451430941289, 1.1731394668230415  …  4.0797873900420365, 4
.079595459199567, 4.079602201767558, 4.080028199187192, 4.080700697844399, 
4.081368517326975, 4.0807006978443985, 4.080028199187192, 4.079602201767557
, 4.0794594076415756]
 [1.1697886301497273, 1.1697816358947688, 1.1697737837376372, 1.16976993743
8518, 1.1697737837376372, 1.1697816358947686, 1.1697886301497273, 1.1697913
571745335, 1.169792820489338, 1.1697871668760262  …  4.0813994204784265, 4.
081207506314059, 4.08121425106466, 4.081640211498771, 4.082312665429228, 4.
0829804591972305, 4.082312665429227, 4.081640211498771, 4.08121425106466, 4
.081071470903475]
 [1.1664635741423452, 1.16645660764211, 1.1664487865585105, 1.1664449554194
924, 1.1664487865585105, 1.1664566076421101, 1.1664635741423452, 1.16646629
03300371, 1.1664677478010534, 1.1664621167123  …  4.082983250551393, 4.0827
91352967581, 4.082798099887679, 4.083224023552672, 4.083896433017475, 4.084
5642012204575, 4.0838964330174745, 4.083224023552672, 4.082798099887679, 4.
082655333609487]
 [1.1631656487346114, 1.1631587098251726, 1.1631509196318583, 1.16314710356
3741, 1.1631509196318583, 1.1631587098251728, 1.1631656487346114, 1.1631683
541492475, 1.163169805811114, 1.1631641971135849  …  4.084539016219012, 4.0
84347135118113, 4.08435388419459, 4.0847797713070735, 4.08545213656757, 4.0
86119879355236, 4.08545213656757, 4.0847797713070735, 4.08435388419459, 4.0
84211131717509]
 [1.1608067550041232, 1.1607998358678735, 1.16079206781253, 1.1607882625453
165, 1.16079206781253, 1.1607998358678735, 1.1608067550041232, 1.1608094526
981854, 1.160810900196949, 1.1608053075461058  …  4.085642388495738, 4.0854
50519207644, 4.085457269829319, 4.085883130745777, 4.086555464326076, 4.087
223188898836, 4.086555464326075, 4.085883130745777, 4.085457269829319, 4.08
5314527242998]
```



```julia
test_sol = [sol, sol2, sol, sol3]
probs = [prob, prob_mtk, fastprob, prob_mol];
```


```julia
plot(sol, idxs = 1)
```

![](figures/Bruss_7_1.png)

```julia
plot(sol, idxs = 10)
```

![](figures/Bruss_8_1.png)



## Setup Preconditioners

### OrdinaryDiffEq

```julia
function incompletelu(A, p)
    W = convert(AbstractMatrix, A)
    W = W isa SparseMatrixCSC ? W : sparse(W)

    Pl = ilu(W; τ = 50.0)

    return Pl, I
end

function algebraicmultigrid(A, p)
    W = convert(AbstractMatrix, A)
    W = W isa SparseMatrixCSC ? W : sparse(W)

    Pl = aspreconditioner(ruge_stuben(W))

    return Pl, I
end
```

```
algebraicmultigrid (generic function with 1 method)
```





### Sundials

```julia
const jaccache = prob_mtk.f.jac(prob.u0, prob.p, 0.0)
const W = I - 1.0*jaccache

prectmp = ilu(W, τ = 50.0)
const preccache = Ref(prectmp)

function psetupilu(p, t, u, du, jok, jcurPtr, gamma)
    if !jok
        prob_mtk.f.jac(jaccache, u, p, t)
        jcurPtr[] = true

        # W = I - gamma*J
        @. W = -gamma*jaccache
        idxs = diagind(W)
        @. @view(W[idxs]) = @view(W[idxs]) + 1

        # Build preconditioner on W
        preccache[] = ilu(W, τ = 5.0)
    end
end

function precilu(z, r, p, t, y, fy, gamma, delta, lr)
    ldiv!(z, preccache[], r)
end

prectmp2 = aspreconditioner(ruge_stuben(
    W, presmoother = AlgebraicMultigrid.Jacobi(rand(size(W, 1))),
    postsmoother = AlgebraicMultigrid.Jacobi(rand(size(W, 1)))))
const preccache2 = Ref(prectmp2)
function psetupamg(p, t, u, du, jok, jcurPtr, gamma)
    if !jok
        prob_mtk.f.jac(jaccache, u, p, t)
        jcurPtr[] = true

        # W = I - gamma*J
        @. W = -gamma*jaccache
        idxs = diagind(W)
        @. @view(W[idxs]) = @view(W[idxs]) + 1

        # Build preconditioner on W
        preccache2[] = aspreconditioner(ruge_stuben(
            W, presmoother = AlgebraicMultigrid.Jacobi(rand(size(W, 1))),
            postsmoother = AlgebraicMultigrid.Jacobi(rand(size(W, 1)))))
    end
end

function precamg(z, r, p, t, y, fy, gamma, delta, lr)
    ldiv!(z, preccache2[], r)
end
```

```
precamg (generic function with 1 method)
```





## Compare Problem Implementations

```julia
abstols = 1.0 ./ 10.0 .^ (5:8)
reltols = 1.0 ./ 10.0 .^ (1:4);
setups = [Dict(:alg => KenCarp47(linsolve = KLUFactorization())),
    Dict(:alg => KenCarp47(linsolve = KLUFactorization()), :prob_choice => 2),
    Dict(:alg => KenCarp47(linsolve = KLUFactorization()), :prob_choice => 3),
    Dict(:alg => KenCarp47(linsolve = KLUFactorization()), :prob_choice => 4),
    Dict(:alg => KenCarp47(linsolve = KrylovJL_GMRES())),
    Dict(:alg => KenCarp47(linsolve = KrylovJL_GMRES()), :prob_choice => 2),
    Dict(:alg => KenCarp47(linsolve = KrylovJL_GMRES()), :prob_choice => 3),
    Dict(:alg => KenCarp47(linsolve = KrylovJL_GMRES()), :prob_choice => 4)]
names = [
    "KenCarp47 KLU", "KenCarp47 KLU MTK", "KenCarp47 KLU FastBruss", "KenCarp47 KLU MOL",
    "KenCarp47 GMRES", "KenCarp47 GMRES MTK", "KenCarp47 GMRES FastBruss", "KenCarp47 GMRES MOL"];

wp = WorkPrecisionSet(probs, abstols, reltols, setups; names = names,
    save_everystep = false, appxsol = test_sol, maxiters = Int(1e5), numruns = 10, wrap = Val(false))
plot(wp)
```

![](figures/Bruss_11_1.png)



## High Tolerances

This is the speed when you just want the answer.

```julia
bruss_precs = [
    "iLU" => (;
        precs = incompletelu,
        concrete_jac = true,
        sundials_prec = precilu,
        sundials_psetup = psetupilu,
        sundials_prec_side = 1,
    ),
]
stabilized_extras = [
    Dict(:alg => ROCK4(), :name => "ROCK4", :tags => [:stabilized_rk, :ordinarydiffeq, :stiff]),
    Dict(:alg => TSRKC3(), :name => "TSRKC3", :tags => [:stabilized_rk, :ordinarydiffeq, :stiff]),
]

abstols = 1.0 ./ 10.0 .^ (5:8)
reltols = 1.0 ./ 10.0 .^ (1:4)
high_tol_profile = StiffODE(
    coverage = :comprehensive,
    accuracies = (:low,),
    outputs = (:endpoint,),
    external = :available,
    linsolves = :auto,
    preconditioners = bruss_precs,
    abstols = abstols,
    reltols = reltols,
    maxiters = Int(1e5),
    numruns = 10,
    timeout = 60.0,
    exclude = [:radau, :rodas, :lsoda],
    extra_setups = stabilized_extras,
)
high_tol_report = autobenchmark(
    prob_mtk,
    high_tol_profile;
    reference = sol2,
    env = @__MODULE__,
    problem_name = "Bruss High Tolerances",
    best_ranking = :pareto,
    verbose = SciMLLogging.None(),
)
```

```
BenchmarkReport("Bruss High Tolerances", lanes=[:endpoint], failures=3, ski
pped=4, fingerprint=8b306ae13c7c...)
  :endpoint -> 36 series (default :final)
```



```julia
for view in plot_views(high_tol_report; lanes = (:endpoint,))
    display(plot(view))
end
```

![](figures/Bruss_13_1.png)
![](figures/Bruss_13_2.png)
![](figures/Bruss_13_3.png)
![](figures/Bruss_13_4.png)
![](figures/Bruss_13_5.png)
![](figures/Bruss_13_6.png)
![](figures/Bruss_13_7.png)
![](figures/Bruss_13_8.png)

```julia
Base.Text(report_summary_markdown(high_tol_report; error_floor = 1e-12))
```

# Benchmark Report: Bruss High Tolerances

## Lane: `:endpoint` (`:final`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| FBDF | 4/4 | 0.000391 | 0.00186 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, reference |
| FBDF (KLU) | 4/4 | 0.000391 | 0.00147 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, linsolve_variant |
| FBDF (UMFPACK) | 4/4 | 0.000391 | 0.00389 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, linsolve_variant |
| FBDF (SupernodalLU) | 4/4 | 0.000391 | 0.00162 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, linsolve_variant |
| FBDF (GMRES) | 4/4 | 0.000363 | 0.00145 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, linsolve_variant |
| FBDF (GMRES + iLU) | 4/4 | 0.000287 | 0.00215 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, linsolve_variant, preconditioned |
| Rodas5P | 4/4 | 2.34e-05 | 0.00178 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, reference |
| Rodas5P (KLU) | 4/4 | 2.34e-05 | 0.0014 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, linsolve_variant |
| Rodas5P (UMFPACK) | 4/4 | 2.45e-05 | 0.00354 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, linsolve_variant |
| Rodas5P (SupernodalLU) | 4/4 | 5.61e-05 | 0.00164 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, linsolve_variant |
| Rodas5P (GMRES) | 4/4 | 6.38e-05 | 0.00344 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, linsolve_variant |
| Rodas5P (GMRES + iLU) | 1/4 | 1.51 | 0.00114 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, linsolve_variant, preconditioned |
| Rosenbrock23 | 4/4 | 0.000566 | 0.00124 | order_2, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, reference |
| TRBDF2 | 4/4 | 0.00225 | 0.00168 | order_2, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, reference |
| CVODE_BDF (KLU) | 4/4 | 0.00237 | 0.00182 | order_5, adaptive, bdf, multistep, sundials, stiff, external, linsolve_variant |
| CVODE_BDF (GMRES) | 4/4 | 0.00115 | 0.00155 | order_5, adaptive, bdf, multistep, sundials, stiff, external, linsolve_variant |
| CVODE_BDF (GMRES + iLU) | 4/4 | 0.000653 | 0.00123 | order_5, adaptive, bdf, multistep, sundials, stiff, external, linsolve_variant, preconditioned |
| KenCarp4 | 4/4 | 0.00148 | 0.00214 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff |
| QNDF | 4/4 | 0.000296 | 0.00083 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff |
| Rodas4P | 4/4 | 1.65e-05 | 0.00171 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff |
| KenCarp47 | 4/4 | 0.000957 | 0.00182 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff |
| KenCarp47 (KLU) | 4/4 | 0.000957 | 0.00143 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, linsolve_variant |
| KenCarp47 (UMFPACK) | 4/4 | 0.000957 | 0.00333 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, linsolve_variant |
| KenCarp47 (SupernodalLU) | 4/4 | 0.000957 | 0.0018 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, linsolve_variant |
| KenCarp47 (GMRES) | 4/4 | 0.00375 | 0.00206 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, linsolve_variant |
| KenCarp47 (GMRES + iLU) | 4/4 | 0.0125 | 0.00167 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, linsolve_variant, preconditioned |
| Kvaerno5 | 4/4 | 0.000636 | 0.00229 | order_5, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff |
| NordsieckBDF | 4/4 | 0.000433 | 0.00134 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff |
| NordsieckBDF (KLU) | 4/4 | 0.000433 | 0.00104 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, linsolve_variant |
| NordsieckBDF (UMFPACK) | 4/4 | 0.000433 | 0.00297 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, linsolve_variant |
| NordsieckBDF (SupernodalLU) | 4/4 | 0.000433 | 0.00113 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, linsolve_variant |
| NordsieckBDF (GMRES) | 4/4 | 0.000774 | 0.00121 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, linsolve_variant |
| NordsieckBDF (GMRES + iLU) | 4/4 | 0.000827 | 0.00177 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, linsolve_variant, preconditioned |
| ROCK2 | 4/4 | 1.57e-05 | 0.000733 | order_2, adaptive, explicit, ordinarydiffeq, stabilized_rk, stiff |
| ROCK4 | 4/4 | 3.1e-05 | 0.00114 | order_4, adaptive, explicit, ordinarydiffeq, stabilized_rk, stiff |
| TSRKC3 | 4/4 | 3.75e-05 | 0.00104 | order_3, adaptive, explicit, ordinarydiffeq, stabilized_rk, stiff |

## Failures and Timeouts

| Lane | Algorithm | abstol | reltol | Status | Detail |
|:--|:--|--:|--:|:--|:--|
| endpoint | Rodas5P (GMRES + iLU) | 1e-06 | 0.01 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Rodas5P (GMRES + iLU) | 1e-07 | 0.001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Rodas5P (GMRES + iLU) | 1e-08 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| CVODE_BDF | sundials | Sundials default :Dense linear solver does not support sparse analytical Jacobians; swept via :KLU/:GMRES variants |
| radau | odeinterface | excluded by profile/caller |
| rodas | odeinterface | excluded by profile/caller |
| lsoda | lsoda | excluded by profile/caller |






### Low Tolerances

This is the speed at lower tolerances, measuring what's good when accuracy is needed.

```julia
abstols = 1.0 ./ 10.0 .^ (7:12)
reltols = 1.0 ./ 10.0 .^ (4:9)
low_tol_profile = StiffODE(
    coverage = :comprehensive,
    accuracies = (:high,),
    outputs = (:endpoint,),
    external = :available,
    linsolves = :auto,
    preconditioners = bruss_precs,
    abstols = abstols,
    reltols = reltols,
    maxiters = Int(1e5),
    numruns = 10,
    timeout = 60.0,
    exclude = [:radau, :rodas, :lsoda, :rock2],
    # ROCK2 needs about 250,000 steps at the tightest tolerance.
    extra_setups = [
        stabilized_extras...,
        Dict(:alg => ROCK2(), :name => "ROCK2", :spec_id => :rock2,
            :tags => [:stabilized_rk, :ordinarydiffeq, :stiff], :maxiters => 1_000_000),
    ],
)
low_tol_report = autobenchmark(
    prob_mtk,
    low_tol_profile;
    reference = sol2,
    env = @__MODULE__,
    problem_name = "Bruss Low Tolerances",
    best_ranking = :pareto,
    verbose = SciMLLogging.None(),
)
```

```
BenchmarkReport("Bruss Low Tolerances", lanes=[:endpoint], failures=6, skip
ped=5, fingerprint=4e9779539ccf...)
  :endpoint -> 36 series (default :final)
```



```julia
for view in plot_views(low_tol_report; lanes = (:endpoint,))
    display(plot(view))
end
```

![](figures/Bruss_16_1.png)
![](figures/Bruss_16_2.png)
![](figures/Bruss_16_3.png)
![](figures/Bruss_16_4.png)
![](figures/Bruss_16_5.png)
![](figures/Bruss_16_6.png)
![](figures/Bruss_16_7.png)
![](figures/Bruss_16_8.png)

```julia
Base.Text(report_summary_markdown(low_tol_report; error_floor = 1e-12))
```

# Benchmark Report: Bruss Low Tolerances

## Lane: `:endpoint` (`:final`)

| Algorithm | Usable points | Best error | Min time (s) | Tags |
|:--|:--|--:|--:|:--|
| FBDF | 6/6 | 2.58e-08 | 0.0042 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, reference |
| FBDF (KLU) | 6/6 | 2.58e-08 | 0.00324 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, linsolve_variant |
| FBDF (UMFPACK) | 6/6 | 2.58e-08 | 0.00867 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, linsolve_variant |
| FBDF (SupernodalLU) | 6/6 | 2.58e-08 | 0.00351 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, linsolve_variant |
| FBDF (GMRES) | 6/6 | 2.71e-08 | 0.00471 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, linsolve_variant |
| FBDF (GMRES + iLU) | 3/6 | 6.76e-06 | 0.00525 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, recommended, linsolve_variant, preconditioned |
| Rodas5P | 6/6 | 1.09e-09 | 0.00464 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, reference |
| Rodas5P (KLU) | 6/6 | 1.28e-09 | 0.00376 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, linsolve_variant |
| Rodas5P (UMFPACK) | 6/6 | 1.22e-09 | 0.0093 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, linsolve_variant |
| Rodas5P (SupernodalLU) | 6/6 | 1.26e-09 | 0.00434 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, linsolve_variant |
| Rodas5P (GMRES) | 6/6 | 1.21e-09 | 0.0102 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, linsolve_variant |
| Rodas5P (GMRES + iLU) | 5/6 | 7.44e-09 | 0.0212 | order_5, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, recommended, linsolve_variant, preconditioned |
| Rosenbrock23 | 6/6 | 2.55e-07 | 0.00604 | order_2, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff, reference |
| TRBDF2 | 6/6 | 9.6e-06 | 0.00326 | order_2, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff, reference |
| CVODE_BDF (KLU) | 6/6 | 3.75e-08 | 0.00349 | order_5, adaptive, bdf, multistep, sundials, stiff, external, linsolve_variant |
| CVODE_BDF (GMRES) | 6/6 | 1.07e-08 | 0.00473 | order_5, adaptive, bdf, multistep, sundials, stiff, external, linsolve_variant |
| CVODE_BDF (GMRES + iLU) | 6/6 | 1.58e-07 | 0.0025 | order_5, adaptive, bdf, multistep, sundials, stiff, external, linsolve_variant, preconditioned |
| KenCarp4 | 6/6 | 4.78e-07 | 0.00335 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff |
| QNDF | 6/6 | 3.15e-08 | 0.00319 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff |
| Rodas4P | 6/6 | 8.44e-11 | 0.00523 | order_4, adaptive, implicit, ordinarydiffeq, rosenbrock, stiff |
| KenCarp47 | 6/6 | 5.9e-07 | 0.00316 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff |
| KenCarp47 (KLU) | 6/6 | 5.9e-07 | 0.00253 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, linsolve_variant |
| KenCarp47 (UMFPACK) | 6/6 | 5.9e-07 | 0.00496 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, linsolve_variant |
| KenCarp47 (SupernodalLU) | 6/6 | 5.9e-07 | 0.00336 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, linsolve_variant |
| KenCarp47 (GMRES) | 6/6 | 1.83e-06 | 0.0062 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, linsolve_variant |
| KenCarp47 (GMRES + iLU) | 6/6 | 3.82e-06 | 0.00438 | order_4, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, split, stiff, linsolve_variant, preconditioned |
| Kvaerno5 | 6/6 | 6.58e-07 | 0.00406 | order_5, adaptive, implicit, ordinarydiffeq, sdirk, esdirk, stiff |
| NordsieckBDF | 6/6 | 3.56e-08 | 0.00251 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff |
| NordsieckBDF (KLU) | 6/6 | 3.56e-08 | 0.002 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, linsolve_variant |
| NordsieckBDF (UMFPACK) | 6/6 | 3.56e-08 | 0.0054 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, linsolve_variant |
| NordsieckBDF (SupernodalLU) | 6/6 | 3.56e-08 | 0.00223 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, linsolve_variant |
| NordsieckBDF (GMRES) | 6/6 | 3.41e-08 | 0.00421 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, linsolve_variant |
| NordsieckBDF (GMRES + iLU) | 4/6 | 3.36e-06 | 0.00382 | order_1, adaptive, implicit, ordinarydiffeq, bdf, multistep, stiff, linsolve_variant, preconditioned |
| ROCK4 | 6/6 | 3.59e-09 | 0.00165 | order_4, adaptive, explicit, ordinarydiffeq, stabilized_rk, stiff |
| TSRKC3 | 6/6 | 3.78e-10 | 0.00229 | order_3, adaptive, explicit, ordinarydiffeq, stabilized_rk, stiff |
| ROCK2 | 6/6 | 2.65e-08 | 0.00241 | order_2, adaptive, explicit, ordinarydiffeq, stabilized_rk, stiff |

## Failures and Timeouts

| Lane | Algorithm | abstol | reltol | Status | Detail |
|:--|:--|--:|--:|:--|:--|
| endpoint | FBDF (GMRES + iLU) | 1e-10 | 1e-07 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | FBDF (GMRES + iLU) | 1e-11 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | FBDF (GMRES + iLU) | 1e-12 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | Rodas5P (GMRES + iLU) | 1e-07 | 0.0001 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | NordsieckBDF (GMRES + iLU) | 1e-11 | 1e-08 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |
| endpoint | NordsieckBDF (GMRES + iLU) | 1e-12 | 1e-09 | failed_or_timed_out | Non-finite result (time=NaN, final=NaN) |

## Skipped / Unavailable Candidates

| Candidate | Provider | Reason |
|:--|:--|:--|
| CVODE_BDF | sundials | Sundials default :Dense linear solver does not support sparse analytical Jacobians; swept via :KLU/:GMRES variants |
| ROCK2 | ordinarydiffeq | excluded by profile/caller |
| radau | odeinterface | excluded by profile/caller |
| rodas | odeinterface | excluded by profile/caller |
| lsoda | lsoda | excluded by profile/caller |






## Exponential integrators and grid size

How does the cost of a Newton solve compare with applying an exponential as the
grid grows? We keep the periodic stencil and initial conditions above and measure
the smooth interval `[0, 1]`, before the forcing switches on at `t = 1.1`. Each
species has `N²` unknowns. We compare all methods at the same 21 output times.

### Applying the diffusion operator

In the split equation `u′ = Lu + g(u, t)`, the two species share a periodic
five-point Laplacian. ETDRK3 and ETDRK4 can approximate its matrix functions
in a Krylov subspace or apply them in Fourier space. The 2-D Fourier transform
diagonalizes the stencil, so the latter path evaluates the φ functions on
the eigenvalues once per step size.

```julia
using OrdinaryDiffEqExponentialRK, ExponentialUtilities, SciMLOperators, FFTL, Printf

struct FourierDiagOp{P} <: AbstractMatrix{Float64}
    coef::Matrix{Float64}
    plan::P
    bufx::Matrix{ComplexF64}
    bufc::Matrix{ComplexF64}
end
FourierDiagOp(coef, plan) =
    FourierDiagOp(coef, plan,
                  zeros(ComplexF64, size(coef)), zeros(ComplexF64, size(coef)))

Base.size(op::FourierDiagOp) = (2 * length(op.coef), 2 * length(op.coef))
Base.getindex(::FourierDiagOp, ::Int, ::Int) =
    error("FourierDiagOp is matrix-free; the ExpRK path never indexes it")
_like(op::FourierDiagOp, c) = FourierDiagOp(c, op.plan)

Base.:*(a::Number, op::FourierDiagOp)       = _like(op, a .* op.coef)
Base.:+(x::FourierDiagOp, y::FourierDiagOp) = _like(x, x.coef .+ y.coef)
Base.:-(x::FourierDiagOp, y::FourierDiagOp) = _like(x, x.coef .- y.coef)
Base.:-(x::FourierDiagOp)                   = _like(x, -x.coef)
Base.:*(x::FourierDiagOp, y::FourierDiagOp) = _like(x, x.coef .* y.coef)
Base.:^(x::FourierDiagOp, k::Integer)       = _like(x, x.coef .^ k)

function LinearAlgebra.mul!(y::AbstractVector, op::FourierDiagOp, x::AbstractVector)
    n = size(op.coef, 1)
    X = reshape(x, n, n, 2); Y = reshape(y, n, n, 2)
    @inbounds for c in 1:2
        @views op.bufx .= X[:, :, c]
        mul!(op.bufc, op.plan, op.bufx)
        op.bufc .*= op.coef
        ldiv!(op.bufx, op.plan, op.bufc)
        @views Y[:, :, c] .= real.(op.bufx)
    end
    return y
end
Base.:*(op::FourierDiagOp, x::AbstractVector) = mul!(similar(x), op, x)

function ExponentialUtilities.phi(op::FourierDiagOp, k::Integer)
    values = ExponentialUtilities.phi(Diagonal(vec(op.coef)), k)
    return [_like(op, reshape(diag(D), size(op.coef))) for D in values]
end

function bruss_operators(n, scale)
    D = spdiagm(-1 => ones(n - 1), 0 => fill(-2.0, n), 1 => ones(n - 1))
    D[1, n] = D[n, 1] = 1.0
    Id = sparse(I, n, n)
    L = scale * (kron(Id, D) + kron(D, Id))
    λ = [2 * (cospi(2 * i / n) - 1) for i in 0:(n - 1)]
    symbol = scale .* (λ .+ transpose(λ))
    return blockdiag(L, L), FourierDiagOp(symbol, plan_fft(zeros(ComplexF64, n, n)))
end

function bruss_reaction!(du, u, p, t, n, xyd)
    A, B = p
    u3 = reshape(u, n, n, 2); du3 = reshape(du, n, n, 2)
    @inbounds for j in 1:n, i in 1:n
        x = xyd[i]; y = xyd[j]
        du3[i, j, 1] = B + u3[i, j, 1]^2*u3[i, j, 2] - (A + 1)*u3[i, j, 1] +
                       brusselator_f(x, y, t)
        du3[i, j, 2] = A*u3[i, j, 1] - u3[i, j, 1]^2*u3[i, j, 2]
    end
end

function bruss_problems(n, base_params = p)
    grid = range(0, 1; length = n)
    params = (base_params[1], base_params[2], base_params[3], step(grid))
    initial = vec(init_brusselator_2d(grid))
    tspan = (0.0, 1.0)
    L, Lfft = bruss_operators(n, params[3] / params[4]^2)
    reaction!(du, u, p, t) = bruss_reaction!(du, u, p, t, n, grid)
    function full!(du, u, p, t)
        reaction!(du, u, p, t)
        mul!(du, L, u, 1, 1)
        return nothing
    end
    # The reaction couples the species at each point on the grid.
    J = L + spdiagm(n^2 => ones(n^2), -n^2 => ones(n^2))
    sparse_prob = ODEProblem(ODEFunction(full!; jac_prototype = J), initial, tspan, params)
    dense_prob = ODEProblem(full!, initial, tspan, params)
    split_problem(A) = SplitODEProblem(MatrixOperator(A), reaction!, copy(initial), tspan, params)
    return [sparse_prob, dense_prob, split_problem(L), split_problem(Lfft)]
end

let u = rand(N, N, 2), du_ref = similar(u), du_spl = zeros(2N^2), tmp = similar(du_spl)
    prob_split = bruss_problems(N)[3]
    brusselator_2d_loop(du_ref, u, p, 2.0)
    prob_split.f.f1(du_spl, vec(u), prob_split.p, 2.0)
    prob_split.f.f2(tmp, vec(u), prob_split.p, 2.0)
    err = maximum(abs, du_spl .+ tmp .- vec(du_ref))
    @assert err < 1e-12 "split RHS disagrees with brusselator_2d_loop by $err"
    @printf("Split vs monolithic RHS, maximum absolute difference %.3e\n", err)
end

const N_LARGE = 32
let v = randn(2 * N_LARGE^2)
    Lsp, Lfft = bruss_operators(N_LARGE, p[3] * (N_LARGE - 1)^2)
    rel  = norm(Lfft*v - Lsp*v)/norm(Lsp*v)
    @assert rel < 1e-12 "FFT symbol disagrees with the sparse Laplacian: $rel"
    @printf("FFT operator check: relative difference %.3e\n", rel)
    @assert parentmodule(typeof(Lfft.plan)) === FFTL "default FFT backend is not FFTL"
    phis_fft = ExponentialUtilities.phi(0.01 * Lfft, 3)
    phis_dense = ExponentialUtilities.phi(0.01 * Matrix(Lsp), 3)
    phi_rel = maximum(
        norm(phis_fft[k + 1] * v - phis_dense[k + 1] * v) /
        max(norm(phis_dense[k + 1] * v), eps()) for k in 0:3)
    @assert phi_rel < 1e-10 "FFT phi disagrees with dense reference: $phi_rel"
    @printf("FFT phi check: relative difference %.3e\n", phi_rel)
end
```

```
Split vs monolithic RHS, maximum absolute difference 3.126e-13
FFT operator check: relative difference 2.434e-16
FFT phi check: relative difference 5.363e-14
```





### Work-precision at N = 32

The two Newton methods use the same right-hand side with and without a Jacobian
sparsity pattern. The exponential methods take fixed steps. The largest Krylov
step scales with the square of the grid spacing to account for the growing
spectral radius. All four formulations share one reference solution per grid.

```julia
function check_sampling(problems, sample_times, reference)
    sparse_prob, dense_prob, krylov_prob, fft_prob = problems
    sols = (
        solve(sparse_prob, FBDF(); abstol = 1e-4, reltol = 1e-4,
              saveat = sample_times, save_everystep = false, maxiters = Int(1e6)),
        solve(dense_prob, FBDF(); abstol = 1e-4, reltol = 1e-4,
              saveat = sample_times, save_everystep = false, maxiters = Int(1e6)),
        solve(krylov_prob, ETDRK4(krylov = true, m = 15); dt = 0.005, adaptive = false,
              saveat = sample_times, save_everystep = false),
        solve(fft_prob, ETDRK4(krylov = false); dt = 0.005, adaptive = false,
              saveat = sample_times, save_everystep = false),
    )
    @assert all(SciMLBase.successful_retcode, sols)
    @assert all(sol.t == sols[1].t for sol in sols) "N=32 comparison paths saved different timestamps"
    @assert sols[1].t == sample_times "N=32 comparison timestamps do not match sample_times"
    cand = sols[3]
    l2_clean = appxtrue(cand, reference).errors[:l2]
    cand_pert = deepcopy(cand)
    mid_idx = findfirst(t -> t ≈ 0.5, cand.t)
    cand_pert.u[mid_idx] .= cand_pert.u[mid_idx] .+ 0.1
    l2_pert = appxtrue(cand_pert, reference).errors[:l2]
    @assert l2_pert > l2_clean "interior-only perturbation did not change :l2"
end

function bruss_work_precision(n)
    problems = bruss_problems(n)
    sol_ref = solve(problems[1], FBDF(); abstol = 1e-13, reltol = 1e-13, maxiters = Int(5e6))
    @assert SciMLBase.successful_retcode(sol_ref) "reference failed at N=$n: $(sol_ref.retcode)"
    reference = TestSolution(sol_ref)
    sample_times = range(problems[1].tspan...; length = 21)
    n == N_LARGE && check_sampling(problems, sample_times, reference)

    tols = 0.1 .^ (2:10)
    krylov_steps = 1 / (n - 1)^2 .* 0.5 .^ (0:5)
    fft_steps = 0.02 .* 0.5 .^ (0:7)
    function fixed(alg, name, choice, steps)
        grid = tols[1:length(steps)]
        return Dict(:alg => alg, :name => name, :prob_choice => choice, :dts => steps,
            :adaptive => false, :abstols => grid, :reltols => grid)
    end
    setups = [
        Dict(:alg => FBDF(), :name => "FBDF (sparse)", :prob_choice => 1),
        Dict(:alg => QNDF(), :name => "QNDF (sparse)", :prob_choice => 1),
        fixed(ETDRK3(krylov = true, m = 15), "ETDRK3 (Krylov)", 3, krylov_steps),
        fixed(ETDRK3(), "ETDRK3 (FFT)", 4, fft_steps),
    ]
    if n == N_LARGE
        push!(setups,
            Dict(:alg => FBDF(), :name => "FBDF (dense)", :prob_choice => 2),
            Dict(:alg => QNDF(), :name => "QNDF (dense)", :prob_choice => 2),
            fixed(ETDRK4(krylov = true, m = 15), "ETDRK4 (Krylov)", 3, krylov_steps),
            fixed(ETDRK4(), "ETDRK4 (FFT)", 4, fft_steps))
    end
    return WorkPrecisionSet(problems, tols, tols, setups;
        appxsol = fill(reference, length(problems)), error_estimate = :l2,
        saveat = sample_times, save_everystep = false, numruns = 3, maxiters = Int(1e6))
end

grid_sizes = [8, 16, N_LARGE]
grid_results = bruss_work_precision.(grid_sizes)
plot(last(grid_results), markershape = :auto, title = "Brusselator, N = $N_LARGE")
```

![](figures/Bruss_19_1.png)



### Time to fixed accuracy against grid size

We use the same trajectory errors and timings for both figures. For each of
the four methods measured on every grid, `rank_methods` interpolates the time
at an RMS error of `1e-6` on log-log axes. A missing point means the measured
errors did not bracket the target.

```julia
target = 1e-6
rankings = [rank_methods(wp; ranking = :time_at_error, target_error = target)
    for wp in grid_results]
p_scale = plot(xscale = :log10, yscale = :log10, xlabel = "ODEs (2N²)",
    ylabel = "Time to trajectory RMS error $target (s)", legend = :topleft)
for method in first(rankings)
    times = [only(r.time_at_target for r in rows if r.name == method.name) for rows in rankings]
    plot!(p_scale, 2 .* grid_sizes .^ 2, replace(times, Inf => NaN);
        label = method.name, markershape = :auto)
end
p_scale
```

![](figures/Bruss_20_1.png)


## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/StiffODE","Bruss.jmd")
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
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/StiffODE/Project.toml`
  [2169fc97] AlgebraicMultigrid v2.0.2
  [6e4b80f9] BenchmarkTools v1.8.0
  [f3b72e0c] DiffEqDevTools v5.0.0
⌅ [5b8099bc] DomainSets v0.7.18
  [d4d017d3] ExponentialUtilities v1.39.1
  [b53ef638] FFTL v0.3.6
⌅ [5a33fad7] GeometricIntegratorsDiffEq v1.3.3
  [40713840] IncompleteLU v0.2.1
  [7f56f5a3] LSODA v1.2.0
⌃ [7ed4a6bd] LinearSolve v5.21.3
⌃ [94925ecb] MethodOfLines v1.9.3
⌃ [961ee093] ModelingToolkit v11.48.0
⌅ [09606e27] ODEInterfaceDiffEq v4.1.0
⌃ [1dea7af3] OrdinaryDiffEq v7.8.2
⌃ [6ad6398a] OrdinaryDiffEqBDF v2.7.1
⌃ [bbf590c4] OrdinaryDiffEqCore v4.22.1
⌃ [e0540318] OrdinaryDiffEqExponentialRK v2.4.0
⌃ [becaefa8] OrdinaryDiffEqExtrapolation v2.8.0
⌃ [5960d6e9] OrdinaryDiffEqFIRK v2.9.0
⌃ [5dd0a6cf] OrdinaryDiffEqPDIRK v2.5.4
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.8.0
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.10.0
⌃ [358294b1] OrdinaryDiffEqStabilizedRK v2.8.0
⌃ [65888b18] ParameterizedFunctions v5.27.2
  [91a5bcdd] Plots v1.41.11
  [f517fe37] Polyester v0.7.19
⌃ [d236fae5] PreallocationTools v1.7.2
  [132c30aa] ProfileSVG v0.2.3
  [f2c3362d] RecursiveFactorization v0.2.30
⌃ [31c91b34] SciMLBenchmarks v0.2.3
⌃ [a6db7da4] SciMLLogging v2.1.1
⌃ [c0aeaf25] SciMLOperators v1.30.5
⌃ [90137ffa] StaticArrays v1.9.26
⌃ [c3572dad] Sundials v6.11.0
⌃ [0c5d862f] Symbolics v7.53.4
⌅ [a759f4b9] TimerOutputs v0.5.29
  [aae0fff6] LSODA_jll v0.1.3+0
  [37e2e46d] LinearAlgebra v1.12.0
  [de0858da] Printf v1.11.0
  [2f01184e] SparseArrays v1.12.0
Info Packages marked with ⌃ and ⌅ have new versions available. Those with ⌃ may be upgradable, but those with ⌅ are restricted by compatibility constraints from upgrading. To see why use `status --outdated`
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/StiffODE/Manifest.toml`
⌃ [47edcb42] ADTypes v1.25.0
  [14f7f29c] AMD v0.5.4
  [a4c015fc] ANSIColoredPrinters v0.0.1
  [621f4979] AbstractFFTs v1.5.0
  [6e696c72] AbstractPlutoDingetjes v1.4.1
  [1520ce14] AbstractTrees v0.4.5
  [7d9f7c33] Accessors v0.1.46
  [79e6a3ab] Adapt v4.8.1
  [2169fc97] AlgebraicMultigrid v2.0.2
  [66dad0bd] AliasTables v1.1.3
  [ec485272] ArnoldiMethod v0.4.0
  [4fba245c] ArrayInterface v7.31.0
  [4c555306] ArrayLayouts v1.16.2
  [13072b0f] AxisAlgorithms v1.1.0
  [aae01518] BandedMatrices v1.15.0
  [6e4b80f9] BenchmarkTools v1.8.0
  [0e736298] Bessels v0.2.8
  [e2ed5e7c] Bijections v0.2.2
  [b2a6c25c] BinaryHeaps v1.1.0
⌃ [caf10ac8] BipartiteGraphs v0.1.15
  [62783981] BitTwiddlingConvenienceFunctions v0.1.6
  [8e7c35d0] BlockArrays v1.11.0
⌃ [70df07ce] BracketingNonlinearSolve v1.15.0
  [fa961155] CEnum v1.0.0
  [2a0fbf3d] CPUSummary v0.2.7
⌃ [d360d2e6] ChainRulesCore v1.27.0
  [fb6a15b2] CloseOpenIntervals v0.1.13
  [944b1d66] CodecZlib v0.7.9
  [35d6a980] ColorSchemes v3.32.0
  [3da002f7] ColorTypes v0.12.5
  [c3611d14] ColorVectorSpace v0.11.3
  [5ae59095] Colors v0.13.4
⌅ [861a8166] Combinatorics v1.0.2
  [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
⌃ [f70d9fcc] CommonWorldInvalidations v1.2.2
⌅ [a09551c4] CompactBasisFunctions v0.2.15
  [34da2185] Compat v4.18.1
  [b152e2b5] CompositeTypes v0.1.4
  [a33af91c] CompositionsBase v0.1.2
⌃ [2569d6c7] ConcreteStructs v0.2.9
  [187b0558] ConstructionBase v1.6.1
⌅ [7ae1f121] ContinuumArrays v0.20.10
  [d38c429a] Contour v0.6.3
  [adafc99b] CpuId v0.3.3
  [a8cc5b0e] Crayons v4.2.0
  [717857b8] DSP v0.8.7
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [8bb1440f] DelimitedFiles v1.9.1
⌃ [2b5f629d] DiffEqBase v7.23.2
⌃ [459566f4] DiffEqCallbacks v4.20.0
  [f3b72e0c] DiffEqDevTools v5.0.0
⌃ [77a26b50] DiffEqNoiseProcess v5.36.6
  [163ba53b] DiffResults v1.1.0
  [b552c78f] DiffRules v1.18.1
  [a0c0ee7d] DifferentiationInterface v0.7.22
  [b4f34e82] Distances v0.10.12
⌃ [31c24e10] Distributions v0.25.136
⌅ [ffbed154] DocStringExtensions v0.9.5
  [e30172f5] Documenter v1.20.0
⌅ [5b8099bc] DomainSets v0.7.18
  [7c1d4256] DynamicPolynomials v0.7.1
  [4e289a0a] EnumX v1.0.7
⌃ [f151be2c] EnzymeCore v0.8.30
  [d4d017d3] ExponentialUtilities v1.39.1
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [55351af7] ExproniconLite v0.10.16
  [c87230d0] FFMPEG v0.4.6
  [b53ef638] FFTL v0.3.6
  [7a1cc6ca] FFTW v1.10.0
⌅ [7034ab61] FastBroadcast v1.5.2
  [9aa1b823] FastClosures v0.3.2
  [442a2c76] FastGaussQuadrature v1.3.0
⌃ [a4df4552] FastPower v1.5.2
  [057dd010] FastTransforms v0.17.7
  [5789e2e9] FileIO v1.20.0
  [1a297f60] FillArrays v1.19.0
⌃ [64ca27bc] FindFirstFunctions v3.4.1
⌃ [6a86dc24] FiniteDiff v2.33.0
⌅ [53c48c17] FixedPointNumbers v0.8.6
  [08572546] FlameGraphs v1.2.0
  [1fa38f19] Format v1.3.7
  [f6369f11] ForwardDiff v1.5.1
  [a85aefff] FunctionMaps v0.1.2
  [069b7b12] FunctionWrappers v1.1.3
  [77dc65aa] FunctionWrappersWrappers v1.13.1
  [46192b85] GPUArraysCore v0.2.2
  [28b8d3ca] GR v0.73.30
  [a0844989] Gamma v1.2.2
  [a8297547] GenericFFT v0.1.7
  [14197337] GenericLinearAlgebra v0.4.2
  [c145ed77] GenericSchur v0.6.0
⌅ [9a0b12b7] GeometricBase v0.14.12
⌃ [c85262ba] GeometricEquations v0.21.4
⌅ [dcce2d33] GeometricIntegrators v0.16.10
⌅ [71212ab4] GeometricIntegratorsBase v0.4.2
⌅ [5a33fad7] GeometricIntegratorsDiffEq v1.3.3
⌅ [7843afe4] GeometricSolutions v0.6.5
  [d7ba0133] Git v1.6.0
  [86223c79] Graphs v1.15.0
  [076d061b] HashArrayMappedTries v0.2.0
⌅ [eafb193a] Highlights v0.5.3
  [3e5b6fbb] HostCPUFeatures v0.1.18
  [34004b35] HypergeometricFunctions v0.3.31
  [b5f81e59] IOCapture v1.0.0
  [615f187c] IfElse v0.1.1
  [3263718b] ImplicitDiscreteSolve v2.3.1
  [40713840] IncompleteLU v0.2.1
  [9b13fd28] IndirectArrays v1.0.0
  [4858937d] InfiniteArrays v0.15.26
  [e1ba4f0e] Infinities v0.1.13
  [d25df0c9] Inflate v0.1.5
  [842dd82b] InlineStrings v2.0.1
  [18e54dd8] IntegerMathUtils v0.1.4
  [a98d9a8b] Interpolations v0.16.3
  [8197267c] IntervalSets v0.7.15
  [3587e190] InverseFunctions v0.1.18
  [41ab1584] InvertedIndices v1.3.1
  [92d709cd] IrrationalConstants v0.2.7
  [c8e1da08] IterTools v1.11.0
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
  [0e77f7df] LazilyInitializedFields v1.3.0
  [5078a376] LazyArrays v2.14.14
  [21706172] LazyJLLWrappers v1.2.7
  [1d6d02ad] LeftChildRightSiblingTrees v0.3.0
⌃ [87fe0de2] LineSearch v0.1.21
⌃ [7ed4a6bd] LinearSolve v5.21.3
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [bdcacae8] LoopVectorization v0.12.178
  [1914dd2f] MacroTools v0.5.17
  [d125e4d3] ManualMemory v0.1.8
  [d0879d2d] MarkdownAST v0.1.3
  [a3da1e36] MatchMaker v1.3.3
  [a3b82374] MatrixFactorizations v3.2.1
⌃ [bb5d69b7] MaybeInplace v0.1.8
  [442fdcdd] Measures v0.3.3
⌃ [94925ecb] MethodOfLines v1.9.3
  [e1d29d7a] Missings v1.2.1
⌃ [961ee093] ModelingToolkit v11.48.0
⌃ [7771a370] ModelingToolkitBase v1.85.1
  [6bb917b9] ModelingToolkitTearing v1.20.10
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
⌅ [09606e27] ODEInterfaceDiffEq v4.1.0
  [6fe1bfb0] OffsetArrays v1.18.0
⌅ [bac558e1] OrderedCollections v1.8.2
⌃ [1dea7af3] OrdinaryDiffEq v7.8.2
⌃ [6ad6398a] OrdinaryDiffEqBDF v2.7.1
⌃ [bbf590c4] OrdinaryDiffEqCore v4.22.1
⌃ [50262376] OrdinaryDiffEqDefault v2.6.3
⌃ [4302a76b] OrdinaryDiffEqDifferentiation v3.15.1
⌃ [e0540318] OrdinaryDiffEqExponentialRK v2.4.0
⌃ [becaefa8] OrdinaryDiffEqExtrapolation v2.8.0
⌃ [5960d6e9] OrdinaryDiffEqFIRK v2.9.0
⌃ [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.12.1
⌃ [5dd0a6cf] OrdinaryDiffEqPDIRK v2.5.4
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.8.0
  [b4bd8bb3] OrdinaryDiffEqRosenbrockTableaus v2.4.2
⌃ [2d112036] OrdinaryDiffEqSDIRK v2.10.0
⌃ [358294b1] OrdinaryDiffEqStabilizedRK v2.8.0
⌃ [b1df2697] OrdinaryDiffEqTsit5 v2.2.0
⌃ [79d7bb75] OrdinaryDiffEqVerner v2.5.1
⌃ [a7812802] PDEBase v0.1.47
  [90014a1f] PDMats v0.11.41
⌃ [65888b18] ParameterizedFunctions v5.27.2
⌅ [d96e819e] Parameters v0.12.3
⌅ [69de0a69] Parsers v2.8.11
  [ccf2f8ad] PlotThemes v3.3.0
⌅ [995b91a9] PlotUtils v1.5.1
  [91a5bcdd] Plots v1.41.11
  [e409e4f3] PoissonRandom v0.4.16
  [f517fe37] Polyester v0.7.19
  [1d0040c9] PolyesterWeave v0.2.2
  [f27b6e38] Polynomials v4.1.6
  [2dfb63ee] PooledArrays v1.4.3
⌃ [d236fae5] PreallocationTools v1.7.2
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [27ebfcd6] Primes v0.5.7
  [132c30aa] ProfileSVG v0.2.3
  [92933f4c] ProgressMeter v1.13.0
  [43287f4e] PtrArrays v1.4.0
⌃ [78ab2635] PureGebal v1.1.2
⌃ [0c0d3e7f] PureKLU v1.7.1
  [1fd47b50] QuadGK v2.11.3
⌅ [a08977f5] QuadratureRules v0.1.10
⌃ [c4ea9172] QuasiArrays v0.13.8
  [c84ed2f1] Ratios v0.4.5
⌃ [a3311ec8] ReactantCore v0.1.28
  [988b38a3] ReadOnlyArrays v0.2.0
  [795d4caa] ReadOnlyDicts v1.0.1
  [3cdcf5f2] RecipesBase v1.4.0
  [01d81517] RecipesPipeline v0.6.12
  [807425ed] RecurrenceRelationships v0.2.1
⌃ [731186ca] RecursiveArrayTools v4.6.2
  [f2c3362d] RecursiveFactorization v0.2.30
  [189a3867] Reexport v1.2.2
  [2792f1a3] RegistryInstances v0.1.0
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
  [ae5879a3] ResettableStacks v1.4.1
  [9fe22ead] RespecializeParams v1.3.1
  [79098fc4] Rmath v0.9.0
⌃ [47965b36] RootedTrees v2.27.0
  [f2b01f46] Roots v3.0.18
⌅ [fb486d5c] RungeKutta v0.5.23
⌃ [7e49a35a] RuntimeGeneratedFunctions v0.5.27
⌃ [9dfe8606] SCCNonlinearSolve v1.16.0
  [fdea26ae] SIMD v3.10.1
  [94e857df] SIMDTypes v0.1.0
  [476501e8] SLEEFPirates v0.6.46
  [1bc83da4] SafeTestsets v0.1.0
⌃ [0bca4576] SciMLBase v3.62.0
  [b3e5b1b7] SciMLBenchmarkTools v1.2.0
⌃ [31c91b34] SciMLBenchmarks v0.2.3
⌃ [19f34311] SciMLJacobianOperators v0.1.20
⌃ [a6db7da4] SciMLLogging v2.1.1
⌃ [c0aeaf25] SciMLOperators v1.30.5
  [431bcebd] SciMLPublic v1.3.1
⌃ [53ae85a6] SciMLStructures v1.10.6
  [7e506255] ScopedValues v1.6.2
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [992d4aef] Showoff v1.1.1
  [67d14529] SimpleImageMetadata v0.1.0
⌃ [727e6d20] SimpleNonlinearSolve v2.15.0
⌅ [36b790f5] SimpleSolvers v0.9.2
  [699a6c99] SimpleTraits v0.9.6
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
⌃ [bd59d7e1] SparseBandedMatrices v1.4.1
⌃ [a57abbd0] SparseColumnPivotedQR v2.2.0
  [0a514795] SparseMatrixColorings v0.4.30
  [276daf66] SpecialFunctions v2.9.2
⌅ [d9f839d0] SpecializedDeepcopy v0.2.2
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
⌃ [c3572dad] Sundials v6.11.0
⌃ [2efcf032] SymbolicIndexingInterface v0.3.57
⌃ [19f23fe9] SymbolicLimits v1.3.0
⌃ [d1185830] SymbolicUtils v4.57.4
⌃ [0c5d862f] Symbolics v7.53.4
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [62fd8b95] TensorCore v0.1.1
  [8ea1fca8] TermInterface v2.0.1
  [8290d209] ThreadingUtilities v0.5.8
⌅ [a759f4b9] TimerOutputs v0.5.29
  [c751599d] ToeplitzMatrices v0.8.5
  [3bb67fe8] TranscodingStreams v0.11.3
  [d5829a12] TriangularSolve v0.2.6
  [781d530d] TruncatedStacktraces v1.4.0
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
  [41fe7b60] Unzip v0.2.0
  [3d5dd08c] VectorizationBase v0.21.74
  [33b4df10] VectorizedRNG v0.2.26
  [d30d5f5c] WeakCacheSets v0.1.1
  [44d3d7a6] Weave v0.10.12
  [efce3f68] WoodburyMatrices v1.1.0
  [ddb6d928] YAML v0.4.18
⌃ [6e34b625] Bzip2_jll v1.0.10
  [83423d85] Cairo_jll v1.18.8+1
  [ee1fde0b] Dbus_jll v1.16.2+0
  [2702e6a9] EpollShim_jll v0.0.20230411+1
  [2e619515] Expat_jll v2.11.0+0
  [b22a6f82] FFMPEG_jll v9.1.0+0
  [f5851436] FFTW_jll v3.3.12+0
  [34b6f7d7] FastTransforms_jll v0.6.4+0
⌃ [a3f928ae] Fontconfig_jll v2.18.4+0
  [d7e528f0] FreeType2_jll v2.15.0+0
  [559328eb] FriBidi_jll v1.0.19+0
  [0656b61e] GLFW_jll v3.5.1+0
  [d2c73de3] GR_jll v0.73.30+0
⌅ [b0724c58] GettextRuntime_jll v0.22.4+0
  [61579ee1] Ghostscript_jll v10.8.0+0
  [020c3dae] Git_LFS_jll v3.8.1+0
  [f8c6e375] Git_jll v2.56.0+0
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
⌃ [94ce4f54] Libiconv_jll v1.18.1
  [4b2f31a3] Libmount_jll v2.42.4+0
  [89763e89] Libtiff_jll v4.7.3+0
  [38a345b3] Libuuid_jll v2.42.4+0
  [856f044c] MKL_jll v2025.2.0+0
  [c771fb93] ODEInterface_jll v0.0.2+2
  [e7412a2a] Ogg_jll v1.3.6+0
  [9bd350c2] OpenSSH_jll v10.6.2+0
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
  [781609d7] GMP_jll v6.3.0+2
  [deac9b47] LibCURL_jll v8.15.0+0
  [e37daf67] LibGit2_jll v1.9.0+0
  [29816b5a] LibSSH2_jll v1.11.3+1
  [3a97d323] MPFR_jll v4.2.2+0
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

