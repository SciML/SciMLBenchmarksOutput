---
author: "Avik Pal, Chris Rackauckas"
title: "Simple Neural Networks"
---


This benchmark compares Julia and Python deep learning frameworks on common neural
network workloads. We compare:

**Julia Frameworks:**
1. [Lux.jl](https://github.com/LuxDL/Lux.jl)
2. [Flux.jl](https://github.com/FluxML/Flux.jl)
3. [SimpleChains.jl](https://github.com/PumasAI/SimpleChains.jl) (via Lux.jl wrapper, CPU-optimized small networks)
4. [Reactant.jl](https://github.com/EnzymeAD/Reactant.jl) (XLA-compiled Lux models)

**Python Frameworks (isolated subprocess):**
5. [JAX](https://github.com/google/jax)
6. [PyTorch](https://github.com/pytorch/pytorch)

!!! note

    Not all benchmarks include all frameworks. SimpleChains.jl does not support
    batch normalization or convolutions with certain configurations and stays on
    CPU (it is a CPU-small-net library). Lux, Flux, Reactant, JAX, and PyTorch
    all run on the GPU exclusive runner. Python timing is done entirely in
    Python to avoid Julia-to-Python call overhead.

# Setup

```julia
ENV["XLA_REACTANT_GPU_MEM_FRACTION"] = "0.25"
ENV["XLA_REACTANT_GPU_PREALLOCATE"] = "false"
ENV["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

using PythonCall

python_env = copy(ENV)
delete!(python_env, "LD_LIBRARY_PATH")
python_script = joinpath(@__DIR__, "nn_benchmark_utils.py")
python_output = read(
    setenv(`$(PythonCall.python_executable_path()) $python_script`, python_env), String)

const python_timings = Dict{Tuple{String, String, String, Int}, Float64}()
const python_metadata = Dict{String, String}()
for line in eachline(IOBuffer(python_output))
    fields = split(line, '\t')
    if length(fields) == 6 && fields[1] == "TIMING"
        key = (String(fields[2]), String(fields[3]), String(fields[4]), parse(Int, fields[5]))
        python_timings[key] = parse(Float64, fields[6])
    elseif length(fields) == 3 && fields[1] == "METADATA"
        python_metadata[String(fields[2])] = String(fields[3])
    else
        error("Unexpected Python benchmark output: $line")
    end
end

python_time(framework, model, operation, batch_size) =
    python_timings[(framework, model, operation, batch_size)]

using BenchmarkTools, Random, Statistics
using CUDA, LuxCUDA
using Lux, Reactant, MLDataDevices
import Flux, SimpleChains
using Optimisers, Zygote, Enzyme
using CairoMakie

@assert CUDA.functional() "This benchmark requires a functional CUDA GPU"
println("GPU: ", CUDA.name(CUDA.device()))
Reactant.set_default_backend("gpu")
const gpud = gpu_device()
const xdev = reactant_device(; force = true)
println("Lux/Flux device: ", gpud)
println("Reactant device: ", xdev)

BenchmarkTools.DEFAULT_PARAMETERS.gcsample = true
BenchmarkTools.DEFAULT_PARAMETERS.seconds = 30

const rng = Random.default_rng()
Random.seed!(rng, 12345)
```

```
GPU: NVIDIA GeForce RTX 3070
Lux/Flux device: MLDataDevices.CUDADevice{Nothing, Missing}(nothing)
Reactant device: MLDataDevices.ReactantDevice{Missing, Missing, Missing, Mi
ssing, Union{}}(missing, missing, missing)
Random.TaskLocalRNG()
```





## Python Benchmarks

JAX and PyTorch run in a child process so their CUDA and cuDNN libraries do not
collide with the Julia GPU libraries. Only the measured timings return to Julia.

```julia
println("JAX device: ", python_metadata["JAX device"])
println("PyTorch device: ", python_metadata["PyTorch device"])
```

```
JAX device: cuda:0
PyTorch device: NVIDIA GeForce RTX 3070
```





## Julia Helper Functions

```julia
function append_timing!(results, key, time_s)
    if haskey(results, key)
        results[key] = (; timings=vcat(results[key].timings, time_s))
    else
        results[key] = (; timings=[time_s])
    end
end
```

```
append_timing! (generic function with 1 method)
```





## Shared Plotting Functions

```julia
const ASPECT_RATIO = 0.7
const WIDTH = 1200
const HEIGHT = round(Int, WIDTH * ASPECT_RATIO)
const STROKEWIDTH = 2.5

const FRAMEWORK_COLORS = Dict(
    "Lux" => :royalblue, "Flux" => :orange, "SimpleChains" => :green,
    "Reactant" => :purple, "JAX" => :red, "PyTorch" => :brown,
    "Lux+Zygote" => :royalblue, "Flux+Zygote" => :orange,
)

const FRAMEWORK_STYLES = Dict(
    "Lux" => :solid, "Flux" => :dash, "SimpleChains" => :dot,
    "Reactant" => :dashdot, "JAX" => :dashdotdot, "PyTorch" => :solid,
    "Lux+Zygote" => :solid, "Flux+Zygote" => :dash,
)

function plot_results(results, batch_sizes, name)
    fig = Figure(; size=(WIDTH, HEIGHT))
    ax = Axis(fig[1, 1]; xlabel="Batch Size (log2 scale)", ylabel="Time (s) (log2 scale)",
        xscale=log2, yscale=log2, xlabelsize=22, ylabelsize=22,
        xticklabelsize=20, yticklabelsize=20, xtickwidth=STROKEWIDTH,
        ytickwidth=STROKEWIDTH, spinewidth=STROKEWIDTH)

    handles, labels = [], String[]
    for (key, val) in sort(collect(results); by=first)
        timings = val.timings
        any(>(0), timings) || continue
        color = get(FRAMEWORK_COLORS, key, :gray)
        style = get(FRAMEWORK_STYLES, key, :solid)
        l = lines!(ax, batch_sizes, timings; color, linewidth=3, linestyle=style)
        sc = scatter!(ax, batch_sizes, timings; color, markersize=20)
        push!(handles, [l, sc])
        push!(labels, key)
    end

    axislegend(ax, handles, labels; framevisible=true, framewidth=STROKEWIDTH,
        labelsize=16, position=:lt, patchsize=(60.0f0, 20.0f0))
    fig[0, :] = Label(fig, "$name", fontsize=24, tellwidth=false, font=:bold)
    return fig
end
```

```
plot_results (generic function with 1 method)
```





# 7 Layer MLP (relu) Benchmark

## Setup

```julia
lux_mlp_relu = Chain(
    Dense(32, 256, relu), [Dense(256, 256, relu) for _ in 1:5]..., Dense(256, 10))
ps_lux, st_lux = Lux.setup(rng, lux_mlp_relu)
ps_lux_gpu, st_lux_gpu = ps_lux |> gpud, st_lux |> gpud

flux_mlp_relu = Flux.Chain(
    Flux.Dense(32, 256, relu), [Flux.Dense(256, 256, relu) for _ in 1:5]..., Flux.Dense(256, 10)) |> gpud

batch_sizes = [2, 8, 32, 128, 512, 2048]
```

```
6-element Vector{Int64}:
    2
    8
   32
  128
  512
 2048
```





## Inference

```julia
st_lux_test = Lux.testmode(st_lux_gpu)
Flux.testmode!(flux_mlp_relu)

ps_ra = ps_lux |> xdev
st_ra = Lux.testmode(st_lux) |> xdev

results = Dict{String, NamedTuple}()

for bs in batch_sizes
    x_host = randn(Float32, 32, bs)
    x_gpu = x_host |> gpud

    # Lux
    t = @benchmark CUDA.@sync($lux_mlp_relu($x_gpu, $ps_lux_gpu, $st_lux_test))
    append_timing!(results, "Lux", median(t).time / 1e9)

    # Flux
    t = @benchmark CUDA.@sync($flux_mlp_relu($x_gpu))
    append_timing!(results, "Flux", median(t).time / 1e9)

    # SimpleChains stays on CPU
    sc_model = ToSimpleChainsAdaptor((32,))(lux_mlp_relu)
    ps_sc, st_sc = Lux.setup(rng, sc_model)
    t = @benchmark $sc_model($x_host, $ps_sc, $st_sc)
    append_timing!(results, "SimpleChains", median(t).time / 1e9)

    # Reactant
    x_ra = Reactant.ConcreteRArray(x_host)
    compiled_fn = @compile lux_mlp_relu(x_ra, ps_ra, st_ra)
    t = @benchmark $compiled_fn($x_ra, $ps_ra, $st_ra)
    append_timing!(results, "Reactant", median(t).time / 1e9)

    append_timing!(results, "JAX", python_time("JAX", "mlp_relu", "inference", bs))
    append_timing!(results, "PyTorch",
        python_time("PyTorch", "mlp_relu", "inference", bs))

    @info "Batch $bs done"
end

plot_results(results, batch_sizes, "Inference: 7 Layer MLP (relu)")
```

![](figures/simple_networks_6_1.png)



## Training

```julia
train_batch_sizes = [32, 128, 512, 2048]
train_results = Dict{String, NamedTuple}()

for bs in train_batch_sizes
    x_host = randn(Float32, 32, bs)
    y_host = randn(Float32, 10, bs)
    x_gpu = x_host |> gpud
    y_gpu = y_host |> gpud

    # Lux + Zygote
    opt_state = Optimisers.setup(Adam(1.0f-3), ps_lux_gpu)
    function lux_zygote_step(model, ps, st, opt_state, x, y)
        (loss, st_new), back = Zygote.pullback(p -> begin
            ypred, st_ = model(x, p, st)
            sum(abs2, ypred .- y), st_
        end, ps)
        gs = back((one(loss), nothing))[1]
        opt_state_new, ps_new = Optimisers.update(opt_state, ps, gs)
        ps_new, st_new, opt_state_new, loss
    end
    lux_zygote_step(lux_mlp_relu, ps_lux_gpu, st_lux_gpu, opt_state, x_gpu, y_gpu)
    t = @benchmark CUDA.@sync($lux_zygote_step($lux_mlp_relu, $ps_lux_gpu, $st_lux_gpu, $opt_state, $x_gpu, $y_gpu))
    append_timing!(train_results, "Lux+Zygote", median(t).time / 1e9)

    # Flux + Zygote
    flux_opt = Flux.setup(Adam(1.0f-3), flux_mlp_relu)
    Flux.trainmode!(flux_mlp_relu)
    function flux_step(model, opt_state, x, y)
        loss, grads = Flux.withgradient(m -> sum(abs2, m(x) .- y), model)
        Flux.update!(opt_state, model, grads[1])
        loss
    end
    flux_step(flux_mlp_relu, flux_opt, x_gpu, y_gpu)
    t = @benchmark CUDA.@sync($flux_step($flux_mlp_relu, $flux_opt, $x_gpu, $y_gpu))
    append_timing!(train_results, "Flux+Zygote", median(t).time / 1e9)

    # Reactant
    x_ra = Reactant.ConcreteRArray(x_host)
    y_ra = Reactant.ConcreteRArray(y_host)
    ts = Training.TrainState(lux_mlp_relu, ps_ra, st_ra, Adam(1.0f-3))
    function reactant_step(ts, x, y)
        _, loss, _, ts_new = Training.single_train_step!(AutoEnzyme(), MSELoss(), (x, y), ts;
            sync=true)
        ts_new, loss
    end
    ts, _ = reactant_step(ts, x_ra, y_ra)
    t = @benchmark $reactant_step($ts, $x_ra, $y_ra)
    append_timing!(train_results, "Reactant", median(t).time / 1e9)

    append_timing!(train_results, "JAX", python_time("JAX", "mlp_relu", "training", bs))
    append_timing!(train_results, "PyTorch",
        python_time("PyTorch", "mlp_relu", "training", bs))

    @info "Training batch $bs done"
end

plot_results(train_results, train_batch_sizes, "Training Step: 7 Layer MLP (relu)")
```

![](figures/simple_networks_7_1.png)



# 7 Layer MLP (gelu) Benchmark

## Setup

```julia
lux_mlp_gelu = Chain(
    Dense(32, 256, gelu), [Dense(256, 256, gelu) for _ in 1:5]..., Dense(256, 10))
ps_gelu, st_gelu = Lux.setup(rng, lux_mlp_gelu)
ps_gelu_gpu, st_gelu_gpu = ps_gelu |> gpud, st_gelu |> gpud

flux_mlp_gelu = Flux.Chain(
    Flux.Dense(32, 256, gelu), [Flux.Dense(256, 256, gelu) for _ in 1:5]..., Flux.Dense(256, 10)) |> gpud
```

```
Chain(
  Dense(32 => 256, gelu_tanh),          # 8_448 parameters
  Dense(256 => 256, gelu_tanh),         # 65_792 parameters
  Dense(256 => 256, gelu_tanh),         # 65_792 parameters
  Dense(256 => 256, gelu_tanh),         # 65_792 parameters
  Dense(256 => 256, gelu_tanh),         # 65_792 parameters
  Dense(256 => 256, gelu_tanh),         # 65_792 parameters
  Dense(256 => 10),                     # 2_570 parameters
)                   # Total: 14 arrays, 339_978 parameters, 2.172 KiB.
```





## Inference

```julia
st_gelu_test = Lux.testmode(st_gelu_gpu)
Flux.testmode!(flux_mlp_gelu)
ps_gelu_ra = ps_gelu |> xdev
st_gelu_ra = Lux.testmode(st_gelu) |> xdev

gelu_results = Dict{String, NamedTuple}()

for bs in batch_sizes
    x_host = randn(Float32, 32, bs)
    x_gpu = x_host |> gpud

    t = @benchmark CUDA.@sync($lux_mlp_gelu($x_gpu, $ps_gelu_gpu, $st_gelu_test))
    append_timing!(gelu_results, "Lux", median(t).time / 1e9)

    t = @benchmark CUDA.@sync($flux_mlp_gelu($x_gpu))
    append_timing!(gelu_results, "Flux", median(t).time / 1e9)

    sc_model = ToSimpleChainsAdaptor((32,))(lux_mlp_gelu)
    ps_sc, st_sc = Lux.setup(rng, sc_model)
    t = @benchmark $sc_model($x_host, $ps_sc, $st_sc)
    append_timing!(gelu_results, "SimpleChains", median(t).time / 1e9)

    x_ra = Reactant.ConcreteRArray(x_host)
    compiled_fn = @compile lux_mlp_gelu(x_ra, ps_gelu_ra, st_gelu_ra)
    t = @benchmark $compiled_fn($x_ra, $ps_gelu_ra, $st_gelu_ra)
    append_timing!(gelu_results, "Reactant", median(t).time / 1e9)

    append_timing!(gelu_results, "JAX", python_time("JAX", "mlp_gelu", "inference", bs))
    append_timing!(gelu_results, "PyTorch",
        python_time("PyTorch", "mlp_gelu", "inference", bs))

    @info "Batch $bs done"
end

plot_results(gelu_results, batch_sizes, "Inference: 7 Layer MLP (gelu)")
```

![](figures/simple_networks_9_1.png)



## Training

```julia
gelu_train_results = Dict{String, NamedTuple}()

for bs in train_batch_sizes
    x_host = randn(Float32, 32, bs)
    y_host = randn(Float32, 10, bs)
    x_gpu = x_host |> gpud
    y_gpu = y_host |> gpud

    opt_state = Optimisers.setup(Adam(1.0f-3), ps_gelu_gpu)
    function lux_gelu_step(model, ps, st, opt_state, x, y)
        (loss, st_new), back = Zygote.pullback(p -> begin
            ypred, st_ = model(x, p, st)
            sum(abs2, ypred .- y), st_
        end, ps)
        gs = back((one(loss), nothing))[1]
        opt_state_new, ps_new = Optimisers.update(opt_state, ps, gs)
        ps_new, st_new, opt_state_new, loss
    end
    lux_gelu_step(lux_mlp_gelu, ps_gelu_gpu, st_gelu_gpu, opt_state, x_gpu, y_gpu)
    t = @benchmark CUDA.@sync($lux_gelu_step($lux_mlp_gelu, $ps_gelu_gpu, $st_gelu_gpu, $opt_state, $x_gpu, $y_gpu))
    append_timing!(gelu_train_results, "Lux+Zygote", median(t).time / 1e9)

    flux_opt = Flux.setup(Adam(1.0f-3), flux_mlp_gelu)
    Flux.trainmode!(flux_mlp_gelu)
    function flux_gelu_step(model, opt_state, x, y)
        loss, grads = Flux.withgradient(m -> sum(abs2, m(x) .- y), model)
        Flux.update!(opt_state, model, grads[1])
        loss
    end
    flux_gelu_step(flux_mlp_gelu, flux_opt, x_gpu, y_gpu)
    t = @benchmark CUDA.@sync($flux_gelu_step($flux_mlp_gelu, $flux_opt, $x_gpu, $y_gpu))
    append_timing!(gelu_train_results, "Flux+Zygote", median(t).time / 1e9)

    x_ra = Reactant.ConcreteRArray(x_host)
    y_ra = Reactant.ConcreteRArray(y_host)
    ts_gelu = Training.TrainState(lux_mlp_gelu, ps_gelu_ra, st_gelu_ra, Adam(1.0f-3))
    function reactant_gelu_step(ts, x, y)
        _, loss, _, ts_new = Training.single_train_step!(AutoEnzyme(), MSELoss(), (x, y), ts;
            sync=true)
        ts_new, loss
    end
    ts_gelu, _ = reactant_gelu_step(ts_gelu, x_ra, y_ra)
    t = @benchmark $reactant_gelu_step($ts_gelu, $x_ra, $y_ra)
    append_timing!(gelu_train_results, "Reactant", median(t).time / 1e9)

    append_timing!(gelu_train_results, "JAX", python_time("JAX", "mlp_gelu", "training", bs))
    append_timing!(gelu_train_results, "PyTorch",
        python_time("PyTorch", "mlp_gelu", "training", bs))

    @info "Training batch $bs done"
end

plot_results(gelu_train_results, train_batch_sizes, "Training Step: 7 Layer MLP (gelu)")
```

![](figures/simple_networks_10_1.png)



# 7 Layer MLP (relu) with Batch Normalization Benchmark

## Setup

```julia
lux_mlp_bn = Chain(
    Dense(32, 256), BatchNorm(256, relu),
    [Chain(Dense(256, 256), BatchNorm(256, relu)) for _ in 1:5]...,
    Dense(256, 10))
ps_bn, st_bn = Lux.setup(rng, lux_mlp_bn)
ps_bn_gpu, st_bn_gpu = ps_bn |> gpud, st_bn |> gpud

flux_mlp_bn = Flux.Chain(
    Flux.Dense(32, 256), Flux.BatchNorm(256, relu),
    [Flux.Chain(Flux.Dense(256, 256), Flux.BatchNorm(256, relu)) for _ in 1:5]...,
    Flux.Dense(256, 10)) |> gpud
```

```
Chain(
  Dense(32 => 256),                     # 8_448 parameters
  BatchNorm(256, relu),                 # 512 parameters, plus 512
  Chain(
    Dense(256 => 256),                  # 65_792 parameters
    BatchNorm(256, relu),               # 512 parameters, plus 512
  ),
  Chain(
    Dense(256 => 256),                  # 65_792 parameters
    BatchNorm(256, relu),               # 512 parameters, plus 512
  ),
  Chain(
    Dense(256 => 256),                  # 65_792 parameters
    BatchNorm(256, relu),               # 512 parameters, plus 512
  ),
  Chain(
    Dense(256 => 256),                  # 65_792 parameters
    BatchNorm(256, relu),               # 512 parameters, plus 512
  ),
  Chain(
    Dense(256 => 256),                  # 65_792 parameters
    BatchNorm(256, relu),               # 512 parameters, plus 512
  ),
  Dense(256 => 10),                     # 2_570 parameters
)         # Total: 26 trainable arrays, 343_050 parameters,
          # plus 12 non-trainable, 3_072 parameters, summarysize 5.922 KiB.
```





## Inference

```julia
st_bn_test = Lux.testmode(st_bn_gpu)
Flux.testmode!(flux_mlp_bn)
ps_bn_ra = ps_bn |> xdev
st_bn_test_ra = Lux.testmode(st_bn) |> xdev

bn_batch_sizes = [2, 8, 32, 128, 512, 2048]
bn_results = Dict{String, NamedTuple}()

for bs in bn_batch_sizes
    x_host = randn(Float32, 32, bs)
    x_gpu = x_host |> gpud

    t = @benchmark CUDA.@sync($lux_mlp_bn($x_gpu, $ps_bn_gpu, $st_bn_test))
    append_timing!(bn_results, "Lux", median(t).time / 1e9)

    t = @benchmark CUDA.@sync($flux_mlp_bn($x_gpu))
    append_timing!(bn_results, "Flux", median(t).time / 1e9)

    x_ra = Reactant.ConcreteRArray(x_host)
    compiled_fn = @compile lux_mlp_bn(x_ra, ps_bn_ra, st_bn_test_ra)
    t = @benchmark $compiled_fn($x_ra, $ps_bn_ra, $st_bn_test_ra)
    append_timing!(bn_results, "Reactant", median(t).time / 1e9)

    # JAX lacks a simple functional BatchNorm.
    append_timing!(bn_results, "PyTorch",
        python_time("PyTorch", "mlp_batchnorm", "inference", bs))

    @info "Batch $bs done"
end

plot_results(bn_results, bn_batch_sizes, "Inference: 7 Layer MLP + BN (relu)")
```

![](figures/simple_networks_12_1.png)



## Training

```julia
bn_train_results = Dict{String, NamedTuple}()
st_bn_train_ra = st_bn |> xdev

for bs in train_batch_sizes
    x_host = randn(Float32, 32, bs)
    y_host = randn(Float32, 10, bs)
    x_gpu = x_host |> gpud
    y_gpu = y_host |> gpud

    opt_state = Optimisers.setup(Adam(1.0f-3), ps_bn_gpu)
    function lux_bn_step(model, ps, st, opt_state, x, y)
        (loss, st_new), back = Zygote.pullback(p -> begin
            ypred, st_ = model(x, p, st)
            sum(abs2, ypred .- y), st_
        end, ps)
        gs = back((one(loss), nothing))[1]
        opt_state_new, ps_new = Optimisers.update(opt_state, ps, gs)
        ps_new, st_new, opt_state_new, loss
    end
    lux_bn_step(lux_mlp_bn, ps_bn_gpu, st_bn_gpu, opt_state, x_gpu, y_gpu)
    t = @benchmark CUDA.@sync($lux_bn_step($lux_mlp_bn, $ps_bn_gpu, $st_bn_gpu, $opt_state, $x_gpu, $y_gpu))
    append_timing!(bn_train_results, "Lux+Zygote", median(t).time / 1e9)

    flux_opt = Flux.setup(Adam(1.0f-3), flux_mlp_bn)
    Flux.trainmode!(flux_mlp_bn)
    function flux_bn_step(model, opt_state, x, y)
        loss, grads = Flux.withgradient(m -> sum(abs2, m(x) .- y), model)
        Flux.update!(opt_state, model, grads[1])
        loss
    end
    flux_bn_step(flux_mlp_bn, flux_opt, x_gpu, y_gpu)
    t = @benchmark CUDA.@sync($flux_bn_step($flux_mlp_bn, $flux_opt, $x_gpu, $y_gpu))
    append_timing!(bn_train_results, "Flux+Zygote", median(t).time / 1e9)

    x_ra = Reactant.ConcreteRArray(x_host)
    y_ra = Reactant.ConcreteRArray(y_host)
    ts_bn = Training.TrainState(lux_mlp_bn, ps_bn_ra, st_bn_train_ra, Adam(1.0f-3))
    function reactant_bn_step(ts, x, y)
        _, loss, _, ts_new = Training.single_train_step!(AutoEnzyme(), MSELoss(), (x, y), ts;
            sync=true)
        ts_new, loss
    end
    ts_bn, _ = reactant_bn_step(ts_bn, x_ra, y_ra)
    t = @benchmark $reactant_bn_step($ts_bn, $x_ra, $y_ra)
    append_timing!(bn_train_results, "Reactant", median(t).time / 1e9)

    append_timing!(bn_train_results, "PyTorch",
        python_time("PyTorch", "mlp_batchnorm", "training", bs))

    @info "Training batch $bs done"
end

plot_results(bn_train_results, train_batch_sizes, "Training Step: 7 Layer MLP + BN (relu)")
```

![](figures/simple_networks_13_1.png)



# LeNet 5 Benchmark

## Setup

```julia
lux_lenet = Chain(
    Conv((5, 5), 1 => 6, relu), MaxPool((2, 2)),
    Conv((5, 5), 6 => 16, relu), MaxPool((2, 2)),
    FlattenLayer(), Dense(256, 120, relu), Dense(120, 84, relu), Dense(84, 10))
ps_lenet, st_lenet = Lux.setup(rng, lux_lenet)
ps_lenet_gpu, st_lenet_gpu = ps_lenet |> gpud, st_lenet |> gpud

flux_lenet = Flux.Chain(
    Flux.Conv((5, 5), 1 => 6, relu), Flux.MaxPool((2, 2)),
    Flux.Conv((5, 5), 6 => 16, relu), Flux.MaxPool((2, 2)),
    Flux.flatten, Flux.Dense(256, 120, relu), Flux.Dense(120, 84, relu), Flux.Dense(84, 10)) |> gpud

lenet_batch_sizes = [2, 8, 32, 128]
```

```
4-element Vector{Int64}:
   2
   8
  32
 128
```





## Inference

```julia
st_lenet_test = Lux.testmode(st_lenet_gpu)
Flux.testmode!(flux_lenet)
ps_lenet_ra = ps_lenet |> xdev
st_lenet_ra = Lux.testmode(st_lenet) |> xdev

lenet_results = Dict{String, NamedTuple}()

for bs in lenet_batch_sizes
    x_host = randn(Float32, 28, 28, 1, bs)  # WHCN
    x_gpu = x_host |> gpud

    t = @benchmark CUDA.@sync($lux_lenet($x_gpu, $ps_lenet_gpu, $st_lenet_test))
    append_timing!(lenet_results, "Lux", median(t).time / 1e9)

    t = @benchmark CUDA.@sync($flux_lenet($x_gpu))
    append_timing!(lenet_results, "Flux", median(t).time / 1e9)

    x_ra = Reactant.ConcreteRArray(x_host)
    compiled_fn = @compile lux_lenet(x_ra, ps_lenet_ra, st_lenet_ra)
    t = @benchmark $compiled_fn($x_ra, $ps_lenet_ra, $st_lenet_ra)
    append_timing!(lenet_results, "Reactant", median(t).time / 1e9)

    append_timing!(lenet_results, "JAX", python_time("JAX", "lenet", "inference", bs))
    append_timing!(lenet_results, "PyTorch",
        python_time("PyTorch", "lenet", "inference", bs))

    @info "Batch $bs done"
end

plot_results(lenet_results, lenet_batch_sizes, "Inference: LeNet 5")
```

![](figures/simple_networks_15_1.png)



## Training

```julia
lenet_train_results = Dict{String, NamedTuple}()
lenet_train_batch_sizes = [32, 128]

for bs in lenet_train_batch_sizes
    x_host = randn(Float32, 28, 28, 1, bs)
    y_host = randn(Float32, 10, bs)
    x_gpu = x_host |> gpud
    y_gpu = y_host |> gpud

    opt_state = Optimisers.setup(Adam(1.0f-3), ps_lenet_gpu)
    function lux_lenet_step(model, ps, st, opt_state, x, y)
        (loss, st_new), back = Zygote.pullback(p -> begin
            ypred, st_ = model(x, p, st)
            sum(abs2, ypred .- y), st_
        end, ps)
        gs = back((one(loss), nothing))[1]
        opt_state_new, ps_new = Optimisers.update(opt_state, ps, gs)
        ps_new, st_new, opt_state_new, loss
    end
    lux_lenet_step(lux_lenet, ps_lenet_gpu, st_lenet_gpu, opt_state, x_gpu, y_gpu)
    t = @benchmark CUDA.@sync($lux_lenet_step($lux_lenet, $ps_lenet_gpu, $st_lenet_gpu, $opt_state, $x_gpu, $y_gpu))
    append_timing!(lenet_train_results, "Lux+Zygote", median(t).time / 1e9)

    flux_opt = Flux.setup(Adam(1.0f-3), flux_lenet)
    Flux.trainmode!(flux_lenet)
    function flux_lenet_step(model, opt_state, x, y)
        loss, grads = Flux.withgradient(m -> sum(abs2, m(x) .- y), model)
        Flux.update!(opt_state, model, grads[1])
        loss
    end
    flux_lenet_step(flux_lenet, flux_opt, x_gpu, y_gpu)
    t = @benchmark CUDA.@sync($flux_lenet_step($flux_lenet, $flux_opt, $x_gpu, $y_gpu))
    append_timing!(lenet_train_results, "Flux+Zygote", median(t).time / 1e9)

    x_ra = Reactant.ConcreteRArray(x_host)
    y_ra = Reactant.ConcreteRArray(y_host)
    ts_lenet = Training.TrainState(lux_lenet, ps_lenet_ra, st_lenet_ra, Adam(1.0f-3))
    function reactant_lenet_step(ts, x, y)
        _, loss, _, ts_new = Training.single_train_step!(AutoEnzyme(), MSELoss(), (x, y), ts;
            sync=true)
        ts_new, loss
    end
    ts_lenet, _ = reactant_lenet_step(ts_lenet, x_ra, y_ra)
    t = @benchmark $reactant_lenet_step($ts_lenet, $x_ra, $y_ra)
    append_timing!(lenet_train_results, "Reactant", median(t).time / 1e9)

    append_timing!(lenet_train_results, "JAX", python_time("JAX", "lenet", "training", bs))
    append_timing!(lenet_train_results, "PyTorch",
        python_time("PyTorch", "lenet", "training", bs))

    @info "Training batch $bs done"
end

plot_results(lenet_train_results, lenet_train_batch_sizes, "Training Step: LeNet 5")
```

![](figures/simple_networks_16_1.png)



# Small ResNet Benchmark

## Setup

```julia
function resnet_block(channels)
    main = Chain(
        Conv((3, 3), channels => channels; pad=1, use_bias=false),
        BatchNorm(channels, relu),
        Conv((3, 3), channels => channels; pad=1, use_bias=false),
        BatchNorm(channels))
    Parallel(+, main, NoOpLayer())
end

lux_resnet = Chain(
    Conv((3, 3), 3 => 64; pad=1, use_bias=false), BatchNorm(64, relu),
    resnet_block(64),
    Conv((3, 3), 64 => 128; stride=2, pad=1, use_bias=false), BatchNorm(128, relu),
    Conv((3, 3), 128 => 128; pad=1, use_bias=false), BatchNorm(128),
    GlobalMeanPool(), FlattenLayer(), Dense(128, 10))
ps_resnet, st_resnet = Lux.setup(rng, lux_resnet)
ps_resnet_gpu, st_resnet_gpu = ps_resnet |> gpud, st_resnet |> gpud

resnet_batch_sizes = [2, 8, 32]
```

```
3-element Vector{Int64}:
  2
  8
 32
```





## Inference

```julia
st_resnet_test = Lux.testmode(st_resnet_gpu)
ps_resnet_ra = ps_resnet |> xdev
st_resnet_test_ra = Lux.testmode(st_resnet) |> xdev

resnet_results = Dict{String, NamedTuple}()

for bs in resnet_batch_sizes
    x_host = randn(Float32, 32, 32, 3, bs)  # WHCN
    x_gpu = x_host |> gpud

    t = @benchmark CUDA.@sync($lux_resnet($x_gpu, $ps_resnet_gpu, $st_resnet_test))
    append_timing!(resnet_results, "Lux", median(t).time / 1e9)

    x_ra = Reactant.ConcreteRArray(x_host)
    compiled_fn = @compile lux_resnet(x_ra, ps_resnet_ra, st_resnet_test_ra)
    t = @benchmark $compiled_fn($x_ra, $ps_resnet_ra, $st_resnet_test_ra)
    append_timing!(resnet_results, "Reactant", median(t).time / 1e9)

    append_timing!(resnet_results, "PyTorch",
        python_time("PyTorch", "resnet", "inference", bs))

    @info "Batch $bs done"
end

plot_results(resnet_results, resnet_batch_sizes, "Inference: Small ResNet")
```

![](figures/simple_networks_18_1.png)



## Training

```julia
resnet_train_results = Dict{String, NamedTuple}()
st_resnet_train_ra = st_resnet |> xdev
resnet_train_batch_sizes = [8, 32]

for bs in resnet_train_batch_sizes
    x_host = randn(Float32, 32, 32, 3, bs)
    y_host = randn(Float32, 10, bs)
    x_gpu = x_host |> gpud
    y_gpu = y_host |> gpud

    opt_state = Optimisers.setup(Adam(1.0f-3), ps_resnet_gpu)
    function lux_resnet_step(model, ps, st, opt_state, x, y)
        (loss, st_new), back = Zygote.pullback(p -> begin
            ypred, st_ = model(x, p, st)
            sum(abs2, ypred .- y), st_
        end, ps)
        gs = back((one(loss), nothing))[1]
        opt_state_new, ps_new = Optimisers.update(opt_state, ps, gs)
        ps_new, st_new, opt_state_new, loss
    end
    lux_resnet_step(lux_resnet, ps_resnet_gpu, st_resnet_gpu, opt_state, x_gpu, y_gpu)
    t = @benchmark CUDA.@sync($lux_resnet_step($lux_resnet, $ps_resnet_gpu, $st_resnet_gpu, $opt_state, $x_gpu, $y_gpu))
    append_timing!(resnet_train_results, "Lux+Zygote", median(t).time / 1e9)

    x_ra = Reactant.ConcreteRArray(x_host)
    y_ra = Reactant.ConcreteRArray(y_host)
    ts_resnet = Training.TrainState(
        lux_resnet, ps_resnet_ra, st_resnet_train_ra, Adam(1.0f-3)
    )
    function reactant_resnet_step(ts, x, y)
        _, loss, _, ts_new = Training.single_train_step!(AutoEnzyme(), MSELoss(), (x, y), ts;
            sync=true)
        ts_new, loss
    end
    ts_resnet, _ = reactant_resnet_step(ts_resnet, x_ra, y_ra)
    t = @benchmark $reactant_resnet_step($ts_resnet, $x_ra, $y_ra)
    append_timing!(resnet_train_results, "Reactant", median(t).time / 1e9)

    append_timing!(resnet_train_results, "PyTorch",
        python_time("PyTorch", "resnet", "training", bs))

    @info "Training batch $bs done"
end

plot_results(resnet_train_results, resnet_train_batch_sizes, "Training Step: Small ResNet")
```

![](figures/simple_networks_19_1.png)



## Appendix

```julia
using InteractiveUtils
InteractiveUtils.versioninfo()

println()
println("Python versions:")
println("  JAX: ", python_metadata["JAX version"])
println("  PyTorch: ", python_metadata["PyTorch version"])
println("  PyTorch device: ", python_metadata["PyTorch device"])
println("  JAX device: ", python_metadata["JAX device"])
```

```
Julia Version 1.12.7
Commit 6d172b025e4 (2026-08-15 08:05 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 10 × 12th Gen Intel(R) Core(TM) i5-12600
  WORD_SIZE: 64
  LLVM: libLLVM-18.1.7 (ORCJIT, alderlake)
  GC: Built with stock GC
Threads: 10 default, 1 interactive, 10 GC (on 10 virtual cores)
Environment:
  JULIA_NUM_THREADS = auto
  JULIA_PYTHONCALL_EXE = /home/fleet/.local/share/fleet/sciml-benchmark-run
ner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/NeuralNetworks/.
CondaPkg/.pixi/envs/default/bin/python

Python versions:
  JAX: 0.12.2
  PyTorch: 2.16.0+cu132
  PyTorch device: NVIDIA GeForce RTX 3070
  JAX device: cuda:0
```




## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/NeuralNetworks","simple_networks.jmd")
```

Computer Information:

```
Julia Version 1.12.7
Commit 6d172b025e4 (2026-08-15 08:05 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 10 × 12th Gen Intel(R) Core(TM) i5-12600
  WORD_SIZE: 64
  LLVM: libLLVM-18.1.7 (ORCJIT, alderlake)
  GC: Built with stock GC
Threads: 10 default, 1 interactive, 10 GC (on 10 virtual cores)
Environment:
  JULIA_NUM_THREADS = auto
  JULIA_PYTHONCALL_EXE = /home/fleet/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/NeuralNetworks/.CondaPkg/.pixi/envs/default/bin/python

```

Package Information:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/NeuralNetworks/Project.toml`
  [6e4b80f9] BenchmarkTools v1.8.0
⌅ [052768ef] CUDA v5.11.1
  [13f3f980] CairoMakie v0.15.17
⌃ [992eb4ea] CondaPkg v0.2.33
⌃ [7da242da] Enzyme v0.13.220
⌃ [587475ba] Flux v0.16.12
⌃ [b2108857] Lux v1.31.3
⌃ [d0bbae9a] LuxCUDA v0.3.6
⌃ [7e8f7934] MLDataDevices v1.18.0
  [3bd65402] Optimisers v0.4.14
⌃ [6099a3de] PythonCall v0.9.36
⌃ [3c362404] Reactant v0.2.217
  [31c91b34] SciMLBenchmarks v0.2.3
⌅ [de6bee2f] SimpleChains v0.4.8
  [10745b16] Statistics v1.11.5
⌃ [e88e6eb3] Zygote v0.7.22
⌃ [02a925ec] cuDNN v1.4.7
  [9a3f8284] Random v1.11.0
Info Packages marked with ⌃ and ⌅ have new versions available. Those with ⌃ may be upgradable, but those with ⌅ are restricted by compatibility constraints from upgrading. To see why use `status --outdated`
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/NeuralNetworks/Manifest.toml`
  [47edcb42] ADTypes v1.25.1
  [621f4979] AbstractFFTs v1.5.0
  [1520ce14] AbstractTrees v0.4.5
  [7d9f7c33] Accessors v0.1.46
  [79e6a3ab] Adapt v4.8.1
  [4f381ef7] AdaptiveArrayPools v0.3.12
  [35492f91] AdaptivePredicates v1.2.0
  [66dad0bd] AliasTables v1.1.3
  [27a7e980] Animations v0.4.2
  [4fba245c] ArrayInterface v7.31.0
⌃ [a9b6321e] Atomix v1.2.1
  [67c07d97] Automa v1.2.0
  [13072b0f] AxisAlgorithms v1.1.0
  [39de3d68] AxisArrays v0.4.8
  [ab4f0b2a] BFloat16s v0.6.5
  [18cc8868] BaseDirs v1.4.0
  [6e4b80f9] BenchmarkTools v1.8.0
  [d1d4a3ce] BitFlags v0.1.12
  [62783981] BitTwiddlingConvenienceFunctions v0.1.6
  [e1450e63] BufferedStreams v1.2.2
⌅ [fa961155] CEnum v0.5.0
  [2a0fbf3d] CPUSummary v0.2.7
  [96374032] CRlibm v1.2.0
⌅ [052768ef] CUDA v5.11.1
⌅ [1af6417a] CUDA_Runtime_Discovery v1.0.0
  [159f3aea] Cairo v1.1.1
  [13f3f980] CairoMakie v0.15.17
  [082447d4] ChainRules v1.74.15
  [d360d2e6] ChainRulesCore v1.27.1
  [fb6a15b2] CloseOpenIntervals v0.1.13
  [da1fd8a2] CodeTracking v3.0.2
  [944b1d66] CodecZlib v0.7.9
  [6b39b394] CodecZstd v0.8.7
  [a2cac450] ColorBrewer v0.4.2
  [35d6a980] ColorSchemes v3.32.0
  [3da002f7] ColorTypes v0.12.5
  [c3611d14] ColorVectorSpace v0.11.3
  [5ae59095] Colors v0.13.4
  [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
  [f70d9fcc] CommonWorldInvalidations v1.2.3
  [34da2185] Compat v4.18.1
  [a33af91c] CompositionsBase v0.1.2
  [95dc2771] ComputePipeline v0.1.9
  [2569d6c7] ConcreteStructs v0.2.10
  [f0e56b4a] ConcurrentUtilities v2.8.0
⌃ [992eb4ea] CondaPkg v0.2.33
  [187b0558] ConstructionBase v1.6.1
  [d38c429a] Contour v0.6.3
  [b7a15901] CoreMath v0.1.0
  [adafc99b] CpuId v0.3.3
  [a8cc5b0e] Crayons v4.2.0
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [927a84f5] DelaunayTriangulation v1.7.0
  [163ba53b] DiffResults v1.1.0
⌃ [b552c78f] DiffRules v1.17.0
  [8d63f2c5] DispatchDoctor v0.4.30
  [31c24e10] Distributions v0.25.136
⌅ [ffbed154] DocStringExtensions v0.9.5
  [4e289a0a] EnumX v1.0.7
⌃ [7da242da] Enzyme v0.13.220
  [f151be2c] EnzymeCore v0.8.31
  [429591f6] ExactPredicates v2.3.0
  [460bff9d] ExceptionUnwrapping v0.1.12
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [b86e33f2] FFTA v0.3.3
  [9aa1b823] FastClosures v0.3.2
  [9ea80cae] FastInterpolations v0.4.20
  [5789e2e9] FileIO v1.20.0
  [8fc22ac5] FilePaths v0.9.0
  [48062228] FilePathsBase v0.9.25
  [1a297f60] FillArrays v1.19.0
⌅ [53c48c17] FixedPointNumbers v0.8.6
⌃ [587475ba] Flux v0.16.12
  [1fa38f19] Format v1.3.7
  [f6369f11] ForwardDiff v1.5.1
  [b38be410] FreeType v4.1.1
  [663a7486] FreeTypeAbstraction v0.10.8
  [d9f16b24] Functors v0.5.5
⌅ [0c68f7d7] GPUArrays v11.5.16
⌅ [46192b85] GPUArraysCore v0.2.1
⌅ [61eb1bfa] GPUCompiler v1.9.1 ⚲
⌅ [096a3bc2] GPUToolbox v1.1.1
⌃ [a0844989] Gamma v1.1.0
  [5c1252a2] GeometryBasics v0.5.13
  [a2bd30eb] Graphics v1.1.3
  [3955a311] GridLayoutBase v0.11.3
⌅ [cd3eb016] HTTP v1.11.1
  [076d061b] HashArrayMappedTries v0.2.0
  [5880b2e8] HelpPlots v1.1.1
⌅ [eafb193a] Highlights v0.5.3
  [3e5b6fbb] HostCPUFeatures v0.1.18
  [34004b35] HypergeometricFunctions v0.3.31
  [7869d1d1] IRTools v0.4.27
  [615f187c] IfElse v0.1.1
  [2803e5a7] ImageAxes v0.6.12
  [c817782e] ImageBase v0.1.7
  [a09fc81d] ImageCore v0.10.5
  [82e4d734] ImageIO v0.6.10
  [bc367c6b] ImageMetadata v0.9.10
  [9b13fd28] IndirectArrays v1.0.0
  [d25df0c9] Inflate v0.1.5
  [842dd82b] InlineStrings v2.0.1
  [18e54dd8] IntegerMathUtils v0.1.4
  [a98d9a8b] Interpolations v0.16.3
  [d1acc4aa] IntervalArithmetic v1.0.16
  [8197267c] IntervalSets v0.7.15
  [3587e190] InverseFunctions v0.1.18
  [41ab1584] InvertedIndices v1.3.1
  [92d709cd] IrrationalConstants v0.2.7
  [f1662d9f] Isoband v0.1.1
  [c8e1da08] IterTools v1.11.0
  [82899510] IteratorInterfaceExtensions v1.0.0
  [692b3bcd] JLLWrappers v1.8.0
⌅ [682c06a0] JSON v0.21.4
  [0f8b85d8] JSON3 v1.14.4
  [b835a17e] JpegTurbo v0.1.6
⌅ [63c18a36] KernelAbstractions v0.9.48
  [5ab0869b] KernelDensity v0.6.13
⌅ [929cbde3] LLVM v9.13.3
  [8b046642] LLVMLoopInfo v1.0.0
  [b964fa9f] LaTeXStrings v1.4.1
  [10f19ff3] LayoutPointers v0.1.17
  [21706172] LazyJLLWrappers v1.2.7
  [8cdb02fc] LazyModules v0.3.1
⌃ [2ab3a3ac] LogExpFunctions v0.3.29
  [e6f89c97] LoggingExtras v1.3.0
  [bdcacae8] LoopVectorization v0.12.178
⌃ [b2108857] Lux v1.31.3
⌃ [d0bbae9a] LuxCUDA v0.3.6
⌃ [bb33d45b] LuxCore v1.5.4
⌃ [82251201] LuxLib v1.15.10
  [c2834f40] MLCore v1.1.0
⌃ [7e8f7934] MLDataDevices v1.18.0
  [f1d291b0] MLUtils v0.4.17
  [1914dd2f] MacroTools v0.5.17
  [ee78f7c6] Makie v0.24.17
  [d125e4d3] ManualMemory v0.1.8
  [dbb5928d] MappedArrays v0.4.3
  [0a4f8689] MathTeXEngine v0.6.9
  [739be429] MbedTLS v1.2.0
  [0b3b1443] MicroMamba v0.1.16
  [e1d29d7a] Missings v1.2.1
  [e94cdb99] MosaicViews v0.3.4
  [46d2c3a1] MuladdMacro v0.2.8
  [ffc61752] Mustache v1.1.0
⌃ [872c559c] NNlib v0.9.45
  [5da4648a] NVTX v1.0.3
  [77ba4419] NaNMath v1.2.0
  [f09324ee] Netpbm v1.1.1
⌅ [d8793406] ObjectFile v0.5.1
  [510215fc] Observables v0.5.7
  [6fe1bfb0] OffsetArrays v1.18.0
  [0b1bfda6] OneHotArrays v0.2.12
  [52e1d378] OpenEXR v0.3.3
  [4d8831e6] OpenSSL v1.12.0
  [3bd65402] Optimisers v0.4.14
⌅ [bac558e1] OrderedCollections v1.8.2
  [90014a1f] PDMats v0.11.41
  [f57f5aa1] PNGFiles v0.4.5
  [19eb6ba3] Packing v0.5.1
  [5432bcbf] PaddedViews v0.5.12
⌅ [69de0a69] Parsers v2.8.11
  [fa939f87] Pidfile v1.3.0
  [eebad327] PkgVersion v0.3.4
  [995b91a9] PlotUtils v1.5.1
  [f517fe37] Polyester v0.7.19
  [1d0040c9] PolyesterWeave v0.2.2
  [647866c9] PolygonOps v0.1.2
  [2dfb63ee] PooledArrays v1.4.3
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [27ebfcd6] Primes v0.5.7
  [33c8b6b6] ProgressLogging v0.1.6
  [92933f4c] ProgressMeter v1.13.0
  [3349acd9] ProtoBuf v1.3.0
  [43287f4e] PtrArrays v1.4.0
⌃ [6099a3de] PythonCall v0.9.36
  [4b34888f] QOI v1.0.3
  [1fd47b50] QuadGK v2.11.3
  [74087812] Random123 v1.7.1
  [e6cf234a] RandomNumbers v1.6.0
  [b3c3ace0] RangeArrays v0.3.2
  [c84ed2f1] Ratios v0.4.5
⌃ [3c362404] Reactant v0.2.217
  [a3311ec8] ReactantCore v0.1.28
  [c1ae055f] RealDot v0.1.0
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
  [79098fc4] Rmath v0.9.0
  [f2b01f46] Roots v3.0.18
  [5eaf0fd0] RoundingEmulator v0.2.2
  [fdea26ae] SIMD v3.10.1
  [94e857df] SIMDTypes v0.1.0
  [476501e8] SLEEFPirates v0.6.46
  [31c91b34] SciMLBenchmarks v0.2.3
  [431bcebd] SciMLPublic v1.3.1
  [7e506255] ScopedValues v1.6.2
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [65257c39] ShaderAbstractions v0.5.2
  [73760f76] SignedDistanceFields v0.4.1
  [777ac1f9] SimpleBufferStream v1.2.0
⌅ [de6bee2f] SimpleChains v0.4.8
  [699a6c99] SimpleTraits v0.9.6
  [45858cf5] Sixel v0.1.7
  [a2af1166] SortingAlgorithms v1.2.3
  [dc90abb0] SparseInverseSubset v0.1.3
  [276daf66] SpecialFunctions v2.9.2
  [860ef19b] StableRNGs v1.1.0
  [cae243ae] StackViews v0.1.2
  [aedffcd0] Static v1.4.7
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
  [53d494c1] StructIO v0.3.1
  [856f2bd8] StructTypes v1.11.1
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [62fd8b95] TensorCore v0.1.1
  [8290d209] ThreadingUtilities v0.5.8
  [731e570b] TiffImages v0.11.10
  [e689c965] Tracy v0.1.6
  [3bb67fe8] TranscodingStreams v0.11.3
  [981d1d27] TriplotBase v0.1.0
  [5c2747f8] URIs v1.8.0
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
  [1986cc42] Unitful v1.29.0
⌅ [013be700] UnsafeAtomics v0.3.2
  [e17b2a0c] UnsafePointers v1.0.0
  [3d5dd08c] VectorizationBase v0.21.74
  [33b4df10] VectorizedRNG v0.2.26
  [44d3d7a6] Weave v0.10.12
  [e3aaa7dc] WebP v0.1.3
⌃ [d49dbf32] WeightInitializers v1.3.5
  [efce3f68] WoodburyMatrices v1.1.0
  [ddb6d928] YAML v0.4.18
⌃ [e88e6eb3] Zygote v0.7.22
  [700de1a5] ZygoteRules v0.2.8
⌃ [02a925ec] cuDNN v1.4.7
  [6e34b625] Bzip2_jll v1.0.11
  [4e9b3aee] CRlibm_jll v1.0.3+0
⌅ [d1e2174e] CUDA_Compiler_jll v0.4.4+1
  [4ee394cb] CUDA_Driver_jll v13.5.1+0
⌅ [76a88914] CUDA_Runtime_jll v0.21.0+1
⌃ [62b44479] CUDNN_jll v9.28.0+0
  [83423d85] Cairo_jll v1.18.8+1
  [a38c48d9] CoreMath_jll v0.1.0+0
⌅ [5ae413db] EarCut_jll v2.2.4+0
⌅ [7cc45869] Enzyme_jll v0.0.310+0
  [2e619515] Expat_jll v2.11.0+0
  [b22a6f82] FFMPEG_jll v9.1.0+0
  [a3f928ae] Fontconfig_jll v2.18.4+0
⌅ [d7e528f0] FreeType2_jll v2.14.3+1
  [559328eb] FriBidi_jll v1.0.19+0
⌅ [b0724c58] GettextRuntime_jll v0.22.4+0
  [59f7168a] Giflib_jll v6.1.3+0
  [7746bdde] Glib_jll v2.90.3+0
  [3b182d85] Graphite2_jll v1.3.16+0
  [2e76f6c2] HarfBuzz_jll v100.15002.0+0
  [905a6f67] Imath_jll v3.2.2+0
  [aacddb02] JpegTurbo_jll v3.2.2
  [9c1d0b0a] JuliaNVTXCallbacks_jll v0.2.2+0
  [c1c5ebd0] LAME_jll v4.1.0
  [88015f11] LERC_jll v4.3.1
⌅ [dad2f222] LLVMExtra_jll v0.0.47+0
⌅ [1d63c593] LLVMOpenMP_jll v18.1.8+0
  [ad6e5548] LibTracyClient_jll v0.13.1+0
⌅ [e9f186c6] Libffi_jll v3.4.7+0
  [7e76a0d4] Libglvnd_jll v1.7.2+0
  [94ce4f54] Libiconv_jll v1.18.2
  [4b2f31a3] Libmount_jll v2.42.4+0
  [89763e89] Libtiff_jll v4.7.3+0
  [38a345b3] Libuuid_jll v2.42.4+0
  [c8ffd9c3] MbedTLS_jll v2.28.1010+0
  [e98f9f5b] NVTX_jll v3.2.2+0
  [e7412a2a] Ogg_jll v1.3.6+0
  [6cdc7f73] OpenBLASConsistentFPCSR_jll v0.3.34+0
  [18a262bb] OpenEXR_jll v3.5.5+0
⌅ [95196869] OpenJPH_jll v0.32.0+0
  [efe28fd5] OpenSpecFun_jll v0.5.6+0
  [91d4177d] Opus_jll v1.6.1+0
  [36c8627f] Pango_jll v1.58.3+0
  [30392449] Pixman_jll v0.46.4+0
⌅ [0192cb87] Reactant_jll v0.0.324+0
  [f50d1b31] Rmath_jll v0.5.2+0
  [ffd25f8a] XZ_jll v5.8.5+0
  [4f6342f7] Xorg_libX11_jll v1.8.14+1
  [0c0b7dd1] Xorg_libXau_jll v1.0.13+0
  [a3789734] Xorg_libXdmcp_jll v1.1.6+0
  [1082639a] Xorg_libXext_jll v1.3.8+0
  [d091e8ba] Xorg_libXfixes_jll v6.0.2+0
  [ea2f1a96] Xorg_libXrender_jll v0.9.13+0
  [a65dc6b1] Xorg_libpciaccess_jll v0.19.1+0
  [c7cfdc94] Xorg_libxcb_jll v1.17.1+0
  [c5fb5394] Xorg_xtrans_jll v1.6.0+0
  [3161d3a3] Zstd_jll v1.6.0+1
  [1e29f10c] demumble_jll v1.3.0+0
  [9a68df92] isoband_jll v0.2.4+0
  [a4ae2306] libaom_jll v3.15.3+0
  [0ac62f75] libass_jll v0.17.5+0
  [46979653] libdeflate_jll v1.27.0+0
  [8e53e030] libdrm_jll v2.4.134+0
  [f638f0a6] libfdk_aac_jll v3.0.0+0
  [b53b4c65] libpng_jll v1.6.59+1
  [075b6546] libsixel_jll v1.80.702+0
  [9a156e7d] libva_jll v2.24.1+0
  [f27f6e37] libvorbis_jll v1.3.8+0
  [c5f90fcd] libwebp_jll v1.6.1+0
  [f8abcde7] micromamba_jll v2.3.1+0
  [3205ef68] mpg123_jll v1.34.0
  [4d7b5844] pixi_jll v0.84.2+0
  [1270edf5] x264_jll v10165.0.0+0
  [dfaa095f] x265_jll v4.2.0+0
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

