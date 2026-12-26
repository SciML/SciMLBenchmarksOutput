---
author: "Penelope Yong, Chris Rackauckas"
title: "Turing.jl Model AD Backend Comparison"
---


This benchmark differentiates the log density of a large collection of
[Turing.jl](https://turinglang.org/) probabilistic models with every AD backend
that Turing supports, and reports both whether each backend gets the right
answer and how much it costs relative to a single evaluation of the log density.

The models and the measurement methodology are taken from
[TuringLang/ADTests](https://github.com/TuringLang/ADTests), whose live results
are published at <https://turinglang.org/ADTests/>. The models are deliberately
diverse rather than uniformly large: they cover base Julia control flow and
threading, the corners of the `@model` DSL, individual distributions (including
constrained and matrix-variate ones), the models from the DynamicPPL arXiv
paper, a slice of [PosteriorDB](https://github.com/stan-dev/posteriordb), and
models that call out to ODE/DDE solvers, Lux neural networks, and Gaussian
processes. Between them they exercise most of the Julia language features that
an AD backend has to cope with, which is what makes this a useful stress test of
the AD ecosystem rather than only of Turing.

## What is measured

For each (model, backend) pair we call `DynamicPPL.TestUtils.AD.run_ad`, which

1. builds the `LogDensityFunction` for the model with all variables linked to
   unconstrained space,
2. checks the gradient against a reference backend (`FiniteDifferences`, except
   on `dppl_hmm_semisup` where finite differences itself fails and `ForwardDiff`
   is used instead), and
3. benchmarks the primal evaluation and the gradient evaluation with
   [Chairmarks.jl](https://github.com/LilithHafner/Chairmarks.jl).

The headline number is the **relative gradient time**, `gradient time / primal
time`. That ratio is the quantity of interest for a sampler: it is how much more
expensive one leapfrog step of NUTS is than one likelihood evaluation. Reporting
a ratio rather than an absolute time also makes the numbers comparable across
models of very different sizes. Absolute gradient times are reported separately
below.

A cell that is not a number is a failure, and failures are as much the point of
this benchmark as the timings:

| Status  | Meaning                                                                 |
|:--------|:------------------------------------------------------------------------|
| `wrong` | The backend returned a gradient that disagrees with the reference        |
| `NaN`   | The backend returned a gradient containing `NaN`                         |
| `error` | The backend threw an exception                                           |
| `crash` | The backend took the whole Julia process down (usually a segfault)       |

Because of that last row, each model is benchmarked in a separate worker
process; if the worker dies, the results already collected are kept and the
worker is restarted with the backends that have not run yet.

```julia
using DataFrames, Markdown, Plots, PrettyTables, Printf, Statistics

include("turing_ad_models.jl")

const WORKER_SCRIPT = joinpath(@__DIR__, "turing_ad_worker.jl")

struct Measurement
    status::String
    relative::Float64
    gradient::Float64
    primal::Float64
end

Measurement(status) = Measurement(status, NaN, NaN, NaN)

function worker_command(model_name, backends)
    # The threaded models are written to be run with 4 threads; everything else
    # is single threaded so that the timings are not at the mercy of how many
    # cores the benchmark machine happens to have.
    nthreads = startswith(model_name, "threaded_") ? 4 : 1
    return `$(Base.julia_cmd()) --project=$(Base.active_project()) --threads=$nthreads
            $WORKER_SCRIPT $model_name $backends`
end
```

```
worker_command (generic function with 1 method)
```





Driving the worker: read its records as they arrive, and restart it if it dies
partway through.

```julia
function benchmark_model(model_name)
    remaining = copy(BACKEND_NAMES)
    results = Dict{String, Measurement}()
    messages = Dict{String, String}()
    dimension = -1

    while !isempty(remaining)
        inflight = nothing
        try
            open(worker_command(model_name, remaining), "r") do io
                for line in eachline(io)
                    # Anything that is not a well-formed record is either the
                    # worker's own chatter or a line truncated by a crash.
                    fields = split(line, '\t')
                    if fields[1] == "META" && length(fields) == 3
                        dimension = parse(Int, fields[3])
                    elseif fields[1] == "BEGIN" && length(fields) == 2
                        inflight = fields[2]
                    elseif fields[1] == "MSG" && length(fields) == 3
                        messages[fields[2]] = fields[3]
                    elseif fields[1] == "RESULT" && length(fields) == 6
                        results[fields[2]] = Measurement(
                            fields[3], parse.(Float64, fields[4:6])...
                        )
                        inflight = nothing
                    end
                end
            end
        catch err
            err isa ProcessFailedException || rethrow()
        end

        if inflight !== nothing
            # Record the backend that killed the worker before restarting, so
            # that the restart does not walk straight back into the same crash.
            results[inflight] = Measurement("crash")
            messages[inflight] = "the worker process died while running this backend"
        end
        filter!(backend -> !haskey(results, backend), remaining)
        if inflight === nothing && !isempty(remaining)
            # The worker died without starting any of the backends it was given,
            # so it never got as far as building the model; restarting it would
            # only reproduce that.
            for backend in remaining
                results[backend] = Measurement("crash")
                messages[backend] = "the worker process died before building the model"
            end
            empty!(remaining)
        end
    end

    return (dimension = dimension, results = results, messages = messages)
end
```

```
benchmark_model (generic function with 1 method)
```





Now run every model. This is the expensive part: each model pays for a fresh
Julia process, and `FiniteDifferences` alone needs `4 * dimension + 1` log
density evaluations for every reference gradient.

```julia
runs = Dict{String, Any}()
for (i, model_name) in enumerate(MODEL_NAMES)
    @info "[$i/$(length(MODEL_NAMES))] benchmarking $model_name"
    # The workers write to the inherited file descriptor rather than through
    # Julia, so without this the progress log lags hours behind their output.
    flush(stderr)
    runs[model_name] = benchmark_model(model_name)
end
```


```julia
measurement(model_name, backend) = runs[model_name].results[backend]

df = DataFrame(
    [
        (
            category = CATEGORY_OF[model_name],
            model = model_name,
            dimension = runs[model_name].dimension,
            backend = backend,
            status = measurement(model_name, backend).status,
            relative = measurement(model_name, backend).relative,
            gradient = measurement(model_name, backend).gradient,
            primal = measurement(model_name, backend).primal,
        )
        for model_name in MODEL_NAMES, backend in BACKEND_NAMES
    ][:]
)
first(df, 10)
```

```
10×8 DataFrame
 Row │ category             model                          dimension  backe
nd  ⋯
     │ String               String                         Int64      Strin
g   ⋯
─────┼─────────────────────────────────────────────────────────────────────
─────
   1 │ Base Julia features  control_flow                           2  Finit
eDi ⋯
   2 │ Base Julia features  threaded_assume                       50  Finit
eDi
   3 │ Base Julia features  threaded_observe                       1  Finit
eDi
   4 │ Core Turing syntax   assume_submodel                        2  Finit
eDi
   5 │ Core Turing syntax   broadcast_macro                        2  Finit
eDi ⋯
   6 │ Core Turing syntax   dot_assume                             5  Finit
eDi
   7 │ Core Turing syntax   dot_observe                            1  Finit
eDi
   8 │ Core Turing syntax   dynamic_constraint                     2  Finit
eDi
   9 │ Core Turing syntax   multiple_constraints_same_var          4  Finit
eDi ⋯
  10 │ Core Turing syntax   observe_index                          1  Finit
eDi
                                                               5 columns om
itted
```





## Relative gradient time by model

Each cell is `gradient time / primal time`; lower is better. Non-numeric cells
are failures, as described above.

```julia
function cell(m)
    m.status == "ok" || return m.status
    return m.relative < 100 ? @sprintf("%.1f", m.relative) : @sprintf("%.0f", m.relative)
end

function category_table(category, model_names)
    table = DataFrame(
        "Model" => model_names,
        "Dim" => [runs[name].dimension for name in model_names],
    )
    for backend in BACKEND_NAMES
        table[!, backend] = [cell(measurement(name, backend)) for name in model_names]
    end
    return Markdown.parse(
        "### $category\n\n" * PrettyTables.pretty_table(
            String, table; backend = :markdown, column_labels = names(table)
        )
    )
end

for (category, model_names) in MODEL_CATEGORIES
    display(category_table(category, model_names))
end
```


### Base Julia features

|        **Model** | **Dim** | **FiniteDifferences** | **ForwardDiff** | **ReverseDiff** | **ReverseDiffCompiled** | **MooncakeRvs** | **MooncakeFwd** | **EnzymeFwd** | **EnzymeRvs** |
| ----------------:| -------:| ---------------------:| ---------------:| ---------------:| -----------------------:| ---------------:| ---------------:| -------------:| -------------:|
|     control_flow |       2 |                   373 |             5.4 |             714 |                    69.4 |             9.6 |             339 |           3.8 |           3.2 |
|  threaded_assume |      50 |                   232 |             3.5 |             6.3 |                     1.3 |           error |           error |         error |         error |
| threaded_observe |       1 |                   7.3 |             1.0 |             5.9 |                     1.1 |           error |           crash |         error |         error |

### Core Turing syntax

|                     **Model** | **Dim** | **FiniteDifferences** | **ForwardDiff** | **ReverseDiff** | **ReverseDiffCompiled** | **MooncakeRvs** | **MooncakeFwd** | **EnzymeFwd** | **EnzymeRvs** |
| -----------------------------:| -------:| ---------------------:| ---------------:| ---------------:| -----------------------:| ---------------:| ---------------:| -------------:| -------------:|
|               assume_submodel |       2 |                   643 |             9.5 |            1245 |                     113 |            18.2 |             619 |           6.5 |           5.7 |
|               broadcast_macro |       2 |                  88.1 |             1.8 |             427 |                    27.0 |             6.1 |            76.9 |           1.4 |           1.4 |
|                    dot_assume |       5 |                   158 |             2.3 |             225 |                    21.6 |             3.6 |            88.0 |           1.0 |           0.7 |
|                   dot_observe |       1 |                   145 |             4.2 |             861 |                    79.5 |            13.5 |             194 |           2.1 |           2.1 |
|            dynamic_constraint |       2 |                  70.8 |             1.8 |             174 |                    18.4 |             4.8 |            52.2 |           1.7 |           2.3 |
| multiple_constraints_same_var |       4 |                  63.3 |             1.2 |            68.9 |                     4.2 |             7.0 |            35.4 |           1.5 |           2.1 |
|                 observe_index |       1 |                   145 |             4.2 |             875 |                    78.1 |            12.9 |             195 |           2.0 |           2.0 |
|               observe_literal |       1 |                   434 |             8.9 |            1430 |                     131 |             9.5 |             520 |           5.4 |           6.0 |
|          observe_multivariate |       3 |                  95.8 |             1.6 |             164 |                    16.4 |             3.8 |            64.2 |           1.8 |           1.3 |
|              observe_submodel |       1 |                   441 |             8.9 |            1517 |                     127 |             9.9 |             546 |           5.8 |           6.1 |

### Distributions

|           **Model** | **Dim** | **FiniteDifferences** | **ForwardDiff** | **ReverseDiff** | **ReverseDiffCompiled** | **MooncakeRvs** | **MooncakeFwd** | **EnzymeFwd** | **EnzymeRvs** |
| -------------------:| -------:| ---------------------:| ---------------:| ---------------:| -----------------------:| ---------------:| ---------------:| -------------:| -------------:|
|         assume_beta |       1 |                  38.8 |             2.1 |            94.6 |                     8.8 |             3.8 |            39.0 |           1.3 |           1.4 |
|    assume_dirichlet |       1 |                  28.7 |             1.3 |            36.3 |                     5.3 |             7.0 |            25.2 |           1.8 |           2.3 |
|     assume_lkjcholu |      10 |                   162 |             2.4 |             100 |                    10.3 |             9.0 |             119 |           4.5 |           2.1 |
|     assume_mvnormal |       2 |                  43.7 |             1.0 |            29.6 |                     2.8 |            11.6 |            43.3 |           3.6 |           2.7 |
|       assume_normal |       1 |                   499 |             8.3 |             871 |                    89.1 |             9.1 |             589 |           5.6 |           6.4 |
|      assume_wishart |       3 |                  50.7 |             1.0 |            82.4 |                     6.5 |            12.9 |            43.6 |           5.0 |           5.2 |
|   observe_bernoulli |       1 |                  32.4 |             1.8 |             102 |                     9.3 |             4.9 |            33.3 |           1.2 |           1.6 |
| observe_categorical |       1 |                  21.1 |             1.2 |            29.3 |                     5.7 |             8.5 |            14.2 |           1.3 |           2.4 |
|   observe_von_mises |       1 |                  28.2 |             NaN |             NaN |                     7.7 |             3.7 |            24.2 |           2.4 |           3.1 |

### DynamicPPL arXiv paper

|                **Model** | **Dim** | **FiniteDifferences** | **ForwardDiff** | **ReverseDiff** | **ReverseDiffCompiled** | **MooncakeRvs** | **MooncakeFwd** | **EnzymeFwd** | **EnzymeRvs** |
| ------------------------:| -------:| ---------------------:| ---------------:| ---------------:| -----------------------:| ---------------:| ---------------:| -------------:| -------------:|
|       dppl_gauss_unknown |       2 |                  14.7 |             2.1 |             458 |                     106 |             1.1 |             2.1 |           4.5 |           1.4 |
|        dppl_hier_poisson |      13 |                   176 |             8.5 |             135 |                    12.7 |             8.5 |            63.2 |           5.2 |           1.8 |
|      dppl_high_dim_gauss |   10000 |                227784 |           52257 |             969 |                     186 |             1.8 |           92293 |        234582 |           3.6 |
|         dppl_hmm_semisup |     115 |                   NaN |            24.8 |            68.9 |                    13.8 |             7.3 |            4861 |          63.6 |           9.7 |
|                 dppl_lda |     535 |                  7584 |             445 |             101 |                    31.0 |            10.5 |            1760 |           248 |           3.5 |
| dppl_logistic_regression |     100 |                  1093 |             106 |            95.5 |                    12.1 |            11.1 |            1341 |          27.3 |           9.0 |
|         dppl_naive_bayes |     400 |                  7588 |             541 |             322 |                    80.0 |             6.4 |             982 |          2376 |           1.6 |
|      dppl_sto_volatility |     503 |                  3745 |             133 |             285 |                    31.9 |             2.7 |             811 |          58.9 |           1.8 |

### DynamicPPL demo models

|                                  **Model** | **Dim** | **FiniteDifferences** | **ForwardDiff** | **ReverseDiff** | **ReverseDiffCompiled** | **MooncakeRvs** | **MooncakeFwd** | **EnzymeFwd** | **EnzymeRvs** |
| ------------------------------------------:| -------:| ---------------------:| ---------------:| ---------------:| -----------------------:| ---------------:| ---------------:| -------------:| -------------:|
|                    demo_assume_dot_observe |       2 |                  76.4 |             2.6 |             340 |                    23.9 |             5.4 |            65.3 |           1.3 |           1.3 |
|            demo_assume_dot_observe_literal |       2 |                  91.7 |             3.2 |             411 |                    30.8 |             6.8 |            75.4 |           1.7 |           1.6 |
|                  demo_assume_index_observe |       4 |                  95.3 |             2.1 |             251 |                    16.8 |             5.0 |            56.9 |           2.4 |           1.8 |
|    demo_assume_matrix_observe_matrix_index |       4 |                  88.0 |             1.6 |             120 |                    10.3 |             8.2 |            54.4 |           2.7 |           3.4 |
|           demo_assume_multivariate_observe |       4 |                  88.2 |             1.7 |             154 |                    12.3 |             6.7 |            51.1 |           3.4 |           4.1 |
|   demo_assume_multivariate_observe_literal |       4 |                  88.2 |             1.7 |             142 |                    12.8 |             5.9 |            50.5 |           3.7 |           4.3 |
|                demo_assume_observe_literal |       2 |                  93.6 |             2.2 |             452 |                    32.8 |             4.7 |            75.8 |           1.6 |           1.5 |
| demo_assume_submodel_observe_index_literal |       4 |                  87.8 |             1.7 |             241 |                    14.2 |             5.5 |            51.0 |           3.0 |           2.4 |
|                    demo_dot_assume_observe |       4 |                  90.8 |             1.7 |             214 |                    13.2 |             7.9 |            59.5 |           3.2 |           2.0 |
|              demo_dot_assume_observe_index |       4 |                  86.9 |             2.4 |             221 |                    14.3 |             6.0 |            53.0 |           2.9 |           2.1 |
|      demo_dot_assume_observe_index_literal |       4 |                  89.4 |             1.7 |             245 |                    15.2 |             5.6 |            53.1 |           2.8 |           1.9 |
|       demo_dot_assume_observe_matrix_index |       4 |                  86.3 |             1.7 |             197 |                    11.5 |             8.9 |            57.0 |           2.9 |           3.0 |
|           demo_dot_assume_observe_submodel |       4 |                  88.8 |             1.6 |             218 |                    12.5 |             7.1 |            55.9 |           3.1 |           2.0 |

### Effect of model size

| **Model** | **Dim** | **FiniteDifferences** | **ForwardDiff** | **ReverseDiff** | **ReverseDiffCompiled** | **MooncakeRvs** | **MooncakeFwd** | **EnzymeFwd** | **EnzymeRvs** |
| ---------:| -------:| ---------------------:| ---------------:| ---------------:| -----------------------:| ---------------:| ---------------:| -------------:| -------------:|
|      n010 |      10 |                   213 |             4.1 |             237 |                    19.7 |             2.6 |             136 |           1.0 |           0.7 |
|      n050 |      50 |                   666 |            20.7 |             187 |                    25.7 |             1.7 |             136 |           3.9 |           0.5 |
|      n100 |     100 |                  1012 |            31.2 |             185 |                    27.9 |             1.5 |             166 |           7.7 |           0.5 |
|      n500 |     500 |                  5370 |             136 |             172 |                    24.3 |             1.4 |             565 |          47.7 |           0.5 |

### PosteriorDB

|                **Model** | **Dim** | **FiniteDifferences** | **ForwardDiff** | **ReverseDiff** | **ReverseDiffCompiled** | **MooncakeRvs** | **MooncakeFwd** | **EnzymeFwd** | **EnzymeRvs** |
| ------------------------:| -------:| ---------------------:| ---------------:| ---------------:| -----------------------:| ---------------:| ---------------:| -------------:| -------------:|
|               pdb_arma11 |       4 |                  54.7 |             3.4 |             426 |                    58.7 |             7.8 |            16.7 |           1.9 |           1.8 |
|             pdb_earnings |       3 |                  26.9 |             3.2 |             412 |                     104 |            21.8 |            12.6 |          18.1 |           4.1 |
|        pdb_earnings_male |       4 |                  35.0 |             4.1 |             271 |                    69.5 |            24.0 |            18.5 |           4.5 |           3.7 |
|    pdb_eightsch_centered |      10 |                   236 |             4.0 |             401 |                    32.2 |             5.8 |             248 |           4.1 |           2.1 |
| pdb_eightsch_noncentered |      10 |                   242 |             5.4 |             416 |                    32.4 |             6.0 |             265 |           4.2 |           2.1 |
|              pdb_garch11 |       4 |                  52.0 |             2.4 |             290 |                    38.4 |             4.1 |            10.0 |           1.3 |           1.9 |
|                pdb_kidiq |       3 |                  36.5 |             3.5 |             258 |                    58.2 |            15.8 |            20.7 |           3.8 |           2.9 |
|                pdb_radon |      90 |                  1056 |            35.9 |             473 |                    55.1 |             9.2 |             250 |          28.8 |           1.9 |
|                 pdb_rats |      65 |                   866 |            25.0 |             833 |                    55.8 |             7.2 |             228 |          25.5 |           1.9 |
|                pdb_sblrc |       6 |                   111 |             7.2 |             258 |                    42.0 |             6.9 |            97.0 |           5.9 |           2.3 |
|                pdb_sblri |       6 |                   111 |             7.4 |             257 |                    38.7 |             6.7 |            92.4 |           6.1 |           2.4 |

### External libraries

|      **Model** | **Dim** | **FiniteDifferences** | **ForwardDiff** | **ReverseDiff** | **ReverseDiffCompiled** | **MooncakeRvs** | **MooncakeFwd** | **EnzymeFwd** | **EnzymeRvs** |
| --------------:| -------:| ---------------------:| ---------------:| ---------------:| -----------------------:| ---------------:| ---------------:| -------------:| -------------:|
|    abstractgps |       7 |                  91.6 |             1.8 |           error |                   error |             9.4 |            41.1 |           5.2 |           7.7 |
|    delaydiffeq |       5 |                  61.6 |             1.1 |             4.5 |                     1.4 |           error |           error |           5.2 |           8.7 |
|         lux_nn |      20 |                   187 |             3.3 |             4.2 |                     0.8 |            13.0 |            44.6 |         error |          12.9 |
| ordinarydiffeq |       5 |                  56.7 |             7.7 |            28.3 |                     6.9 |           error |           error |          88.4 |           7.6 |




## Absolute gradient time by model

The same runs, reported as the wall time of a single gradient evaluation in
milliseconds. This is what matters when comparing models rather than backends.

```julia
function ms_cell(m)
    m.status == "ok" || return m.status
    return @sprintf("%.3g", 1000 * m.gradient)
end

# All backends time the same primal evaluation, so any spread across the row is
# measurement noise; take the fastest as the estimate.
function primal_time(model_name)
    times = [
        measurement(model_name, backend).primal
        for backend in BACKEND_NAMES if isfinite(measurement(model_name, backend).primal)
    ]
    return isempty(times) ? NaN : minimum(times)
end

function absolute_table(category, model_names)
    table = DataFrame(
        "Model" => model_names,
        "Primal (ms)" => [
            @sprintf("%.3g", 1000 * primal_time(name)) for name in model_names
        ],
    )
    for backend in BACKEND_NAMES
        table[!, backend] = [ms_cell(measurement(name, backend)) for name in model_names]
    end
    return Markdown.parse(
        "### $category\n\n" * PrettyTables.pretty_table(
            String, table; backend = :markdown, column_labels = names(table)
        )
    )
end

for (category, model_names) in MODEL_CATEGORIES
    display(absolute_table(category, model_names))
end
```


### Base Julia features

|        **Model** | **Primal (ms)** | **FiniteDifferences** | **ForwardDiff** | **ReverseDiff** | **ReverseDiffCompiled** | **MooncakeRvs** | **MooncakeFwd** | **EnzymeFwd** | **EnzymeRvs** |
| ----------------:| ---------------:| ---------------------:| ---------------:| ---------------:| -----------------------:| ---------------:| ---------------:| -------------:| -------------:|
|     control_flow |        8.51e-06 |               0.00317 |        4.63e-05 |         0.00633 |                0.000655 |        0.000106 |         0.00308 |      3.46e-05 |      2.83e-05 |
|  threaded_assume |          0.0293 |                  7.01 |           0.105 |           0.188 |                  0.0378 |           error |           error |         error |         error |
| threaded_observe |          0.0297 |                 0.217 |          0.0304 |           0.181 |                  0.0328 |           error |           crash |         error |         error |

### Core Turing syntax

|                     **Model** | **Primal (ms)** | **FiniteDifferences** | **ForwardDiff** | **ReverseDiff** | **ReverseDiffCompiled** | **MooncakeRvs** | **MooncakeFwd** | **EnzymeFwd** | **EnzymeRvs** |
| -----------------------------:| ---------------:| ---------------------:| ---------------:| ---------------:| -----------------------:| ---------------:| ---------------:| -------------:| -------------:|
|               assume_submodel |        4.76e-06 |               0.00309 |        4.76e-05 |         0.00647 |                0.000643 |        9.81e-05 |          0.0032 |      3.37e-05 |       2.7e-05 |
|               broadcast_macro |        4.83e-05 |               0.00426 |         8.7e-05 |          0.0207 |                 0.00134 |        0.000301 |         0.00376 |      7.05e-05 |         7e-05 |
|                    dot_assume |        7.19e-05 |                0.0117 |        0.000168 |          0.0163 |                 0.00155 |        0.000259 |         0.00657 |       7.2e-05 |      4.81e-05 |
|                   dot_observe |        1.28e-05 |               0.00185 |         5.5e-05 |          0.0111 |                 0.00108 |        0.000195 |         0.00255 |      2.71e-05 |       2.7e-05 |
|            dynamic_constraint |        7.19e-05 |               0.00509 |        0.000133 |          0.0127 |                 0.00134 |         0.00035 |         0.00377 |      0.000124 |      0.000168 |
| multiple_constraints_same_var |         0.00053 |                0.0336 |        0.000616 |          0.0366 |                 0.00225 |         0.00378 |          0.0188 |      0.000794 |       0.00116 |
|                 observe_index |        1.29e-05 |               0.00187 |        5.46e-05 |          0.0114 |                 0.00107 |        0.000189 |         0.00256 |      2.61e-05 |      2.62e-05 |
|               observe_literal |        3.93e-06 |               0.00172 |        3.68e-05 |         0.00591 |                0.000598 |        4.33e-05 |         0.00226 |      2.26e-05 |      2.34e-05 |
|          observe_multivariate |        7.72e-05 |               0.00757 |        0.000121 |          0.0126 |                 0.00131 |        0.000297 |         0.00502 |      0.000143 |        0.0001 |
|              observe_submodel |        3.94e-06 |               0.00174 |        3.74e-05 |         0.00631 |                0.000603 |        4.53e-05 |         0.00237 |      2.41e-05 |      2.43e-05 |

### Distributions

|           **Model** | **Primal (ms)** | **FiniteDifferences** | **ForwardDiff** | **ReverseDiff** | **ReverseDiffCompiled** | **MooncakeRvs** | **MooncakeFwd** | **EnzymeFwd** | **EnzymeRvs** |
| -------------------:| ---------------:| ---------------------:| ---------------:| ---------------:| -----------------------:| ---------------:| ---------------:| -------------:| -------------:|
|         assume_beta |        6.97e-05 |               0.00271 |        0.000146 |         0.00663 |                0.000627 |        0.000271 |         0.00272 |      9.09e-05 |      9.57e-05 |
|    assume_dirichlet |        0.000119 |               0.00349 |        0.000151 |         0.00435 |                0.000637 |        0.000829 |           0.003 |      0.000211 |      0.000275 |
|     assume_lkjcholu |        0.000338 |                0.0564 |        0.000811 |          0.0339 |                 0.00349 |         0.00306 |          0.0415 |       0.00156 |      0.000737 |
|     assume_mvnormal |         0.00018 |               0.00813 |        0.000179 |         0.00545 |                0.000501 |         0.00212 |         0.00797 |      0.000676 |      0.000498 |
|       assume_normal |        3.51e-06 |               0.00175 |        3.09e-05 |         0.00324 |                0.000389 |        3.74e-05 |         0.00232 |      2.06e-05 |      2.24e-05 |
|      assume_wishart |         0.00044 |                0.0223 |        0.000461 |          0.0373 |                 0.00292 |         0.00577 |          0.0199 |       0.00228 |       0.00236 |
|   observe_bernoulli |        8.93e-05 |               0.00295 |        0.000161 |         0.00916 |                0.000835 |        0.000444 |         0.00299 |      0.000109 |       0.00015 |
| observe_categorical |        0.000247 |               0.00523 |        0.000302 |         0.00728 |                 0.00141 |         0.00212 |         0.00354 |      0.000327 |      0.000609 |
|   observe_von_mises |        0.000124 |               0.00349 |             NaN |             NaN |                0.000965 |        0.000459 |         0.00299 |      0.000302 |      0.000389 |

### DynamicPPL arXiv paper

|                **Model** | **Primal (ms)** | **FiniteDifferences** | **ForwardDiff** | **ReverseDiff** | **ReverseDiffCompiled** | **MooncakeRvs** | **MooncakeFwd** | **EnzymeFwd** | **EnzymeRvs** |
| ------------------------:| ---------------:| ---------------------:| ---------------:| ---------------:| -----------------------:| ---------------:| ---------------:| -------------:| -------------:|
|       dppl_gauss_unknown |         0.00544 |                0.0802 |          0.0119 |            2.58 |                   0.588 |           0.015 |          0.0272 |        0.0593 |        0.0154 |
|        dppl_hier_poisson |        0.000869 |                 0.154 |         0.00744 |           0.117 |                  0.0113 |         0.00743 |          0.0567 |       0.00456 |       0.00158 |
|      dppl_high_dim_gauss |         0.00254 |                   854 |             132 |            2.47 |                   0.506 |         0.00532 |             259 |           717 |          0.01 |
|         dppl_hmm_semisup |           0.121 |                   NaN |            3.01 |            8.46 |                    1.67 |           0.902 |             606 |          7.83 |           1.2 |
|                 dppl_lda |          0.0476 |                   368 |            21.4 |            4.83 |                    1.48 |           0.619 |            86.3 |          13.5 |         0.188 |
| dppl_logistic_regression |           0.158 |                   173 |              17 |            15.6 |                    2.98 |            2.01 |             235 |          4.96 |          1.57 |
|         dppl_naive_bayes |           0.257 |              1.99e+03 |             139 |            82.7 |                    20.7 |            1.69 |             253 |           612 |         0.422 |
|      dppl_sto_volatility |          0.0111 |                    68 |            1.48 |            3.38 |                   0.373 |          0.0324 |            9.83 |         0.675 |         0.021 |

### DynamicPPL demo models

|                                  **Model** | **Primal (ms)** | **FiniteDifferences** | **ForwardDiff** | **ReverseDiff** | **ReverseDiffCompiled** | **MooncakeRvs** | **MooncakeFwd** | **EnzymeFwd** | **EnzymeRvs** |
| ------------------------------------------:| ---------------:| ---------------------:| ---------------:| ---------------:| -----------------------:| ---------------:| ---------------:| -------------:| -------------:|
|                    demo_assume_dot_observe |        5.89e-05 |                0.0045 |        0.000155 |          0.0203 |                 0.00145 |        0.000319 |         0.00386 |      7.92e-05 |      7.82e-05 |
|            demo_assume_dot_observe_literal |        4.49e-05 |               0.00419 |        0.000144 |          0.0186 |                 0.00142 |        0.000328 |         0.00343 |      7.74e-05 |      7.29e-05 |
|                  demo_assume_index_observe |        0.000134 |                0.0129 |        0.000284 |          0.0337 |                 0.00232 |        0.000676 |         0.00785 |      0.000322 |      0.000244 |
|    demo_assume_matrix_observe_matrix_index |         0.00019 |                 0.017 |        0.000305 |          0.0232 |                 0.00198 |         0.00158 |          0.0105 |      0.000517 |      0.000652 |
|           demo_assume_multivariate_observe |        0.000156 |                0.0138 |         0.00027 |          0.0248 |                 0.00195 |         0.00107 |         0.00807 |      0.000547 |      0.000639 |
|   demo_assume_multivariate_observe_literal |        0.000155 |                0.0137 |        0.000261 |          0.0222 |                   0.002 |        0.000908 |         0.00793 |      0.000577 |      0.000667 |
|                demo_assume_observe_literal |        4.56e-05 |               0.00433 |        0.000102 |          0.0207 |                 0.00151 |        0.000216 |         0.00346 |      7.36e-05 |      6.85e-05 |
| demo_assume_submodel_observe_index_literal |        0.000156 |                0.0139 |        0.000262 |          0.0376 |                 0.00224 |        0.000863 |         0.00804 |      0.000473 |      0.000386 |
|                    demo_dot_assume_observe |        0.000171 |                0.0155 |        0.000294 |           0.038 |                 0.00225 |         0.00136 |          0.0102 |      0.000543 |      0.000348 |
|              demo_dot_assume_observe_index |        0.000158 |                0.0139 |        0.000378 |          0.0369 |                 0.00226 |        0.000962 |         0.00847 |      0.000462 |       0.00034 |
|      demo_dot_assume_observe_index_literal |        0.000147 |                0.0132 |        0.000261 |          0.0361 |                 0.00228 |        0.000818 |         0.00791 |      0.000407 |      0.000282 |
|       demo_dot_assume_observe_matrix_index |        0.000192 |                0.0166 |        0.000323 |          0.0378 |                  0.0022 |         0.00178 |          0.0112 |      0.000568 |      0.000578 |
|           demo_dot_assume_observe_submodel |        0.000184 |                0.0165 |        0.000295 |          0.0404 |                 0.00231 |         0.00131 |          0.0103 |      0.000566 |       0.00037 |

### Effect of model size

| **Model** | **Primal (ms)** | **FiniteDifferences** | **ForwardDiff** | **ReverseDiff** | **ReverseDiffCompiled** | **MooncakeRvs** | **MooncakeFwd** | **EnzymeFwd** | **EnzymeRvs** |
| ---------:| ---------------:| ---------------------:| ---------------:| ---------------:| -----------------------:| ---------------:| ---------------:| -------------:| -------------:|
|      n010 |        0.000129 |                0.0288 |        0.000534 |          0.0312 |                 0.00304 |        0.000337 |          0.0179 |      0.000141 |       8.8e-05 |
|      n050 |        0.000593 |                  0.41 |          0.0126 |           0.114 |                  0.0152 |         0.00102 |          0.0846 |       0.00239 |      0.000324 |
|      n100 |         0.00118 |                  1.56 |           0.038 |           0.228 |                  0.0334 |         0.00181 |           0.202 |       0.00912 |      0.000583 |
|      n500 |         0.00591 |                  35.3 |           0.802 |            1.06 |                   0.152 |         0.00875 |            3.39 |         0.303 |       0.00333 |

### PosteriorDB

|                **Model** | **Primal (ms)** | **FiniteDifferences** | **ForwardDiff** | **ReverseDiff** | **ReverseDiffCompiled** | **MooncakeRvs** | **MooncakeFwd** | **EnzymeFwd** | **EnzymeRvs** |
| ------------------------:| ---------------:| ---------------------:| ---------------:| ---------------:| -----------------------:| ---------------:| ---------------:| -------------:| -------------:|
|               pdb_arma11 |        0.000951 |                0.0531 |         0.00334 |            0.42 |                  0.0572 |         0.00784 |          0.0167 |       0.00178 |       0.00172 |
|             pdb_earnings |        0.000883 |                0.0362 |         0.00299 |           0.371 |                  0.0919 |          0.0238 |          0.0184 |        0.0196 |       0.00405 |
|        pdb_earnings_male |         0.00138 |                0.0695 |         0.00595 |           0.374 |                  0.0957 |          0.0339 |          0.0271 |       0.00677 |       0.00535 |
|    pdb_eightsch_centered |        0.000121 |                0.0289 |        0.000485 |          0.0489 |                 0.00395 |        0.000699 |          0.0306 |      0.000512 |       0.00025 |
| pdb_eightsch_noncentered |         0.00012 |                0.0293 |        0.000656 |          0.0503 |                 0.00397 |        0.000721 |           0.032 |      0.000513 |       0.00025 |
|              pdb_garch11 |         0.00279 |                 0.145 |          0.0068 |           0.813 |                   0.109 |          0.0115 |          0.0286 |       0.00363 |       0.00566 |
|                pdb_kidiq |        0.000626 |                  0.03 |          0.0023 |           0.166 |                  0.0381 |         0.00987 |          0.0134 |       0.00256 |       0.00191 |
|                pdb_radon |         0.00739 |                  7.87 |           0.265 |            3.58 |                   0.409 |          0.0705 |            1.88 |          0.22 |        0.0152 |
|                 pdb_rats |        0.000986 |                 0.856 |          0.0261 |           0.828 |                   0.058 |         0.00709 |           0.226 |        0.0256 |       0.00194 |
|                pdb_sblrc |        0.000236 |                0.0261 |         0.00174 |          0.0614 |                  0.0101 |          0.0017 |          0.0229 |       0.00144 |      0.000568 |
|                pdb_sblri |        0.000233 |                0.0263 |         0.00173 |           0.061 |                 0.00975 |         0.00162 |          0.0226 |       0.00148 |      0.000586 |

### External libraries

|      **Model** | **Primal (ms)** | **FiniteDifferences** | **ForwardDiff** | **ReverseDiff** | **ReverseDiffCompiled** | **MooncakeRvs** | **MooncakeFwd** | **EnzymeFwd** | **EnzymeRvs** |
| --------------:| ---------------:| ---------------------:| ---------------:| ---------------:| -----------------------:| ---------------:| ---------------:| -------------:| -------------:|
|    abstractgps |         0.00128 |                 0.118 |         0.00232 |           error |                   error |          0.0126 |           0.055 |       0.00708 |        0.0104 |
|    delaydiffeq |           0.314 |                  19.3 |           0.364 |            1.41 |                   0.452 |           error |           error |          1.69 |          2.98 |
|         lux_nn |           0.029 |                  5.55 |          0.0953 |           0.121 |                  0.0225 |           0.416 |            1.42 |         error |         0.447 |
| ordinarydiffeq |          0.0426 |                  2.41 |           0.328 |            1.22 |                   0.301 |           error |           error |          3.97 |         0.345 |




## Summary

How often does each backend work at all, and how fast is it when it does?

```julia
statuses = ["ok", "wrong", "NaN", "error", "crash"]

summary = DataFrame(
    "Backend" => BACKEND_NAMES,
    [
        status => [count(
            name -> measurement(name, backend).status == status, MODEL_NAMES
        ) for backend in BACKEND_NAMES]
        for status in statuses
    ]...,
)
Markdown.parse(
    PrettyTables.pretty_table(
        String, summary; backend = :markdown, column_labels = names(summary)
    )
)
```


|         **Backend** | **ok** | **wrong** | **NaN** | **error** | **crash** |
| -------------------:| ------:| ---------:| -------:| ---------:| ---------:|
|   FiniteDifferences |     61 |         0 |       1 |         0 |         0 |
|         ForwardDiff |     61 |         0 |       1 |         0 |         0 |
|         ReverseDiff |     60 |         0 |       1 |         1 |         0 |
| ReverseDiffCompiled |     61 |         0 |       0 |         1 |         0 |
|         MooncakeRvs |     58 |         0 |       0 |         4 |         0 |
|         MooncakeFwd |     58 |         0 |       0 |         3 |         1 |
|           EnzymeFwd |     59 |         0 |       0 |         3 |         0 |
|           EnzymeRvs |     60 |         0 |       0 |         2 |         0 |




Aggregating the timings needs some care, because every backend fails on a
different subset of the models. The first three columns below summarise each
backend over the models *it* handles, so they are not directly comparable to one
another: a backend that only works on the easy models will look good. The last
two columns are the comparable ones — they compare each backend against
ForwardDiff over exactly the models that both of them get right.

```julia
geomean(xs) = isempty(xs) ? NaN : exp(mean(log, xs))
safe_median(xs) = isempty(xs) ? NaN : median(xs)
succeeded(backend) = [
    name for name in MODEL_NAMES if measurement(name, backend).status == "ok"
]
relative_times(backend) = [
    measurement(name, backend).relative for name in succeeded(backend)
]

function ratio_to_forwarddiff(backend)
    shared = intersect(succeeded(backend), succeeded("ForwardDiff"))
    ratios = [
        measurement(name, backend).relative / measurement(name, "ForwardDiff").relative
        for name in shared
    ]
    return length(shared), geomean(ratios)
end

comparison = DataFrame(
    "Backend" => BACKEND_NAMES,
    "Models OK" => [length(succeeded(b)) for b in BACKEND_NAMES],
    "Geometric mean" => [geomean(relative_times(b)) for b in BACKEND_NAMES],
    "Median" => [safe_median(relative_times(b)) for b in BACKEND_NAMES],
    "Shared with FD" => [first(ratio_to_forwarddiff(b)) for b in BACKEND_NAMES],
    "vs ForwardDiff" => [last(ratio_to_forwarddiff(b)) for b in BACKEND_NAMES],
)
Markdown.parse(
    PrettyTables.pretty_table(
        String, comparison;
        backend = :markdown, column_labels = names(comparison),
        formatters = [PrettyTables.fmt__printf("%.2f", [3, 4, 6])],
    )
)
```


|         **Backend** | **Models OK** | **Geometric mean** | **Median** | **Shared with FD** | **vs ForwardDiff** |
| -------------------:| -------------:| ------------------:| ----------:| ------------------:| ------------------:|
|   FiniteDifferences |            61 |             160.22 |      91.69 |                 60 |              30.85 |
|         ForwardDiff |            61 |               5.48 |       3.21 |                 61 |               1.00 |
|         ReverseDiff |            60 |             182.47 |     230.98 |                 60 |              32.67 |
| ReverseDiffCompiled |            61 |              20.21 |      21.56 |                 60 |               3.68 |
|         MooncakeRvs |            58 |               6.44 |       6.92 |                 57 |               1.12 |
|         MooncakeFwd |            58 |             105.36 |      64.79 |                 57 |              18.57 |
|           EnzymeFwd |            59 |               5.98 |       3.85 |                 58 |               1.06 |
|           EnzymeRvs |            60 |               2.47 |       2.13 |                 59 |               0.43 |




The scaling behaviour is the clearest signal in the whole benchmark: forward
mode costs a pass per parameter, so it climbs with the dimension of the model,
while reverse mode is bounded by a constant multiple of the primal.

```julia
scaling = plot(
    xscale = :log10, yscale = :log10,
    xlabel = "model dimension", ylabel = "gradient time / primal time",
    title = "Cost of a gradient against the number of parameters",
    legend = :outertopright, size = (900, 500),
)
for backend in BACKEND_NAMES
    names = succeeded(backend)
    isempty(names) && continue
    scatter!(
        scaling,
        [max(runs[name].dimension, 1) for name in names],
        [measurement(name, backend).relative for name in names];
        label = backend, markersize = 4, markerstrokewidth = 0,
    )
end
scaling
```

![](figures/TuringADTests_9_1.png)

```julia
relatives = [
    measurement(name, backend).relative
    for backend in BACKEND_NAMES, name in MODEL_NAMES
]
heatmap(
    log10.(relatives);
    xticks = (1:length(MODEL_NAMES), MODEL_NAMES), xrotation = 90,
    yticks = (1:length(BACKEND_NAMES), BACKEND_NAMES),
    colorbar_title = "log10(gradient time / primal time)",
    title = "Relative gradient time (blank = failure)",
    size = (1600, 620), bottom_margin = 60Plots.mm, left_margin = 12Plots.mm,
)
```

![](figures/TuringADTests_10_1.png)



## Failures

Every non-`ok` result, with the error it produced. Backends that a model's
maintainers already know to be unsupported show up here too, so this table is
long by design.

```julia
# `|` would be read as a column separator by the markdown table, and the longer
# Enzyme messages run to several hundred characters.
function readable(message)
    trimmed = length(message) > 120 ? first(message, 117) * "..." : message
    return replace(trimmed, '|' => '/')
end

failures = filter(:status => !=("ok"), df)[:, [:model, :backend, :status]]
failures.message = [
    readable(get(runs[row.model].messages, row.backend, "")) for row in eachrow(failures)
]
Markdown.parse(
    PrettyTables.pretty_table(
        String, failures; backend = :markdown, column_labels = names(failures)
    )
)
```


|         **model** |         **backend** | **status** |                                                                                                              **message** |
| -----------------:| -------------------:| ----------:| ------------------------------------------------------------------------------------------------------------------------:|
|  dppl_hmm_semisup |   FiniteDifferences |        NaN |                                                     ADIncorrectException: The AD backend returned an incorrect gradient. |
| observe_von_mises |         ForwardDiff |        NaN |                                                     ADIncorrectException: The AD backend returned an incorrect gradient. |
| observe_von_mises |         ReverseDiff |        NaN |                                                     ADIncorrectException: The AD backend returned an incorrect gradient. |
|       abstractgps |         ReverseDiff |      error | MethodError: -(::ReverseDiff.TrackedArray{Float64, Float64, 1, Vector{Float64}, Vector{Float64}}, ::FillArrays.Zeros{... |
|       abstractgps | ReverseDiffCompiled |      error | MethodError: -(::ReverseDiff.TrackedArray{Float64, Float64, 1, Vector{Float64}, Vector{Float64}}, ::FillArrays.Zeros{... |
|   threaded_assume |         MooncakeRvs |      error |                                                                   Mooncake failed to differentiate the following method: |
|  threaded_observe |         MooncakeRvs |      error | TypeError: in typeassert, expected Mooncake.CoDual{IdDict{Any, Any}, IdDict{Any, Any}}, got a value of type Mooncake.... |
|       delaydiffeq |         MooncakeRvs |      error |                                                 MethodError: no method matching +(::Vector{Float64}, ::Mooncake.NoRData) |
|    ordinarydiffeq |         MooncakeRvs |      error |                                                 MethodError: no method matching +(::Vector{Float64}, ::Mooncake.NoRData) |
|   threaded_assume |         MooncakeFwd |      error |                                                                                                      TaskFailedException |
|  threaded_observe |         MooncakeFwd |      crash |                                                                       the worker process died while running this backend |
|       delaydiffeq |         MooncakeFwd |      error | MethodError: no method matching frule!!(::Mooncake.Dual{typeof(getindex), Mooncake.NoTangent}, ::Mooncake.Dual{SciMLB... |
|    ordinarydiffeq |         MooncakeFwd |      error | MethodError: no method matching frule!!(::Mooncake.Dual{typeof(getindex), Mooncake.NoTangent}, ::Mooncake.Dual{SciMLB... |
|   threaded_assume |           EnzymeFwd |      error |                                                                                                      TaskFailedException |
|  threaded_observe |           EnzymeFwd |      error |                                                                         EnzymeRuntimeException: Enzyme execution failed. |
|            lux_nn |           EnzymeFwd |      error |                                                                         EnzymeRuntimeException: Enzyme execution failed. |
|   threaded_assume |           EnzymeRvs |      error |                                                                                                 EnzymeNoDerivativeError: |
|  threaded_observe |           EnzymeRvs |      error |                                                                                                 EnzymeNoDerivativeError: |



## Appendix

These benchmarks are a part of the SciMLBenchmarks.jl repository, found at: [https://github.com/SciML/SciMLBenchmarks.jl](https://github.com/SciML/SciMLBenchmarks.jl). For more information on high-performance scientific machine learning, check out the SciML Open Source Software Organization [https://sciml.ai](https://sciml.ai).

To locally run this benchmark, do the following commands:
```
using SciMLBenchmarks
SciMLBenchmarks.weave_file("benchmarks/AutomaticDifferentiationTuring","TuringADTests.jmd")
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
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/AutomaticDifferentiationTuring/Project.toml`
  [47edcb42] ADTypes v1.25.1
  [99985d1d] AbstractGPs v0.5.25
  [0ca39b1e] Chairmarks v1.3.1
  [a93c6f00] DataFrames v1.8.3
  [bcd4f6db] DelayDiffEq v6.5.2
  [8bb1440f] DelimitedFiles v1.9.1
  [a0c0ee7d] DifferentiationInterface v0.7.22
  [31c24e10] Distributions v0.25.136
  [366bfd00] DynamicPPL v0.42.20
  [7da242da] Enzyme v0.13.233
  [1a297f60] FillArrays v1.19.0
  [26cc04aa] FiniteDifferences v0.12.35
  [f6369f11] ForwardDiff v1.5.1
  [d9f16b24] Functors v0.5.5
  [6fdf6af0] LogDensityProblems v2.2.1
  [2ab3a3ac] LogExpFunctions v1.0.6
  [b2108857] Lux v1.33.0
  [da2b9cff] Mooncake v0.5.81
  [1dea7af3] OrdinaryDiffEq v7.8.4
  [b1df2697] OrdinaryDiffEqTsit5 v2.2.1
  [91a5bcdd] Plots v1.41.11
⌃ [1c4bc282] PosteriorDB v0.7.1
  [08abe8d2] PrettyTables v3.5.1
  [37e2e3b7] ReverseDiff v1.18.16
  [31c91b34] SciMLBenchmarks v0.2.3
  [1ed8b502] SciMLSensitivity v7.119.18
  [10745b16] Statistics v1.11.5
  [4c63d2b9] StatsFuns v2.3.1
  [fce5fe82] Turing v0.49.1
  [37e2e46d] LinearAlgebra v1.12.0
  [d6f4376e] Markdown v1.11.0
  [de0858da] Printf v1.11.0
  [9a3f8284] Random v1.11.0
Info Packages marked with ⌃ have new versions available and may be upgradable.
```

And the full manifest:

```
Status `~/.local/share/fleet/sciml-benchmark-runner/_work/SciMLBenchmarks.jl/SciMLBenchmarks.jl/benchmarks/AutomaticDifferentiationTuring/Manifest.toml`
  [47edcb42] ADTypes v1.25.1
  [14f7f29c] AMD v0.5.4
  [621f4979] AbstractFFTs v1.5.0
  [99985d1d] AbstractGPs v0.5.25
  [80f14c24] AbstractMCMC v5.22.0
  [7a57a42e] AbstractPPL v0.15.7
  [1520ce14] AbstractTrees v0.4.5
  [7d9f7c33] Accessors v0.1.46
  [79e6a3ab] Adapt v4.8.1
⌅ [0bf59076] AdvancedHMC v0.8.8
⌅ [5b7e9947] AdvancedMH v0.8.10
  [b5ca4192] AdvancedVI v0.7.1
  [66dad0bd] AliasTables v1.1.3
  [dce04be8] ArgCheck v2.5.0
  [4fba245c] ArrayInterface v7.31.0
⌃ [a9b6321e] Atomix v1.2.1
  [ab4f0b2a] BFloat16s v0.6.5
  [198e06fe] BangBang v0.4.9
  [76274a88] Bijectors v0.16.6
  [b2a6c25c] BinaryHeaps v1.1.0
  [70df07ce] BracketingNonlinearSolve v1.17.0
  [fa961155] CEnum v1.0.0
  [2a0fbf3d] CPUSummary v0.2.7
  [082447d4] ChainRules v1.74.15
  [d360d2e6] ChainRulesCore v1.27.1
  [0ca39b1e] Chairmarks v1.3.1
  [9e997f8a] ChangesOfVariables v0.1.11
  [35d6a980] ColorSchemes v3.32.0
  [3da002f7] ColorTypes v0.12.5
  [c3611d14] ColorVectorSpace v0.11.3
  [5ae59095] Colors v0.13.4
  [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
  [f70d9fcc] CommonWorldInvalidations v1.2.3
  [34da2185] Compat v4.18.1
  [a33af91c] CompositionsBase v0.1.2
  [2569d6c7] ConcreteStructs v0.2.10
  [88cd18e8] ConsoleProgressMonitor v0.1.2
  [187b0558] ConstructionBase v1.6.1
  [d38c429a] Contour v0.6.3
  [adafc99b] CpuId v0.3.3
  [a8cc5b0e] Crayons v4.2.0
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [bcd4f6db] DelayDiffEq v6.5.2
  [8bb1440f] DelimitedFiles v1.9.1
⌅ [b429d917] DensityInterface v0.4.0
  [2b5f629d] DiffEqBase v7.23.3
  [459566f4] DiffEqCallbacks v4.20.1
  [77a26b50] DiffEqNoiseProcess v5.36.7
  [163ba53b] DiffResults v1.1.0
  [b552c78f] DiffRules v1.18.1
  [a0c0ee7d] DifferentiationInterface v0.7.22
  [0703355e] DimensionalData v0.30.3
  [8d63f2c5] DispatchDoctor v0.4.30
  [b4f34e82] Distances v0.10.12
  [31c24e10] Distributions v0.25.136
⌅ [ffbed154] DocStringExtensions v0.9.5
  [366bfd00] DynamicPPL v0.42.20
  [cad2338a] EllipticalSliceSampling v2.0.0
  [4e289a0a] EnumX v1.0.7
  [7da242da] Enzyme v0.13.233
  [f151be2c] EnzymeCore v0.8.31
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [411431e0] Extents v0.1.6
  [c87230d0] FFMPEG v0.4.6
  [7034ab61] FastBroadcast v2.0.0
  [9aa1b823] FastClosures v0.3.2
  [a4df4552] FastPower v1.5.3
  [1a297f60] FillArrays v1.19.0
  [64ca27bc] FindFirstFunctions v3.4.2
  [6a86dc24] FiniteDiff v2.33.1
  [26cc04aa] FiniteDifferences v0.12.35
  [53c48c17] FixedPointNumbers v0.9.4
⌅ [4a37a8b9] FlexiChains v0.6.46
  [1fa38f19] Format v1.3.7
  [f6369f11] ForwardDiff v1.5.1
  [f62d2435] FunctionProperties v1.2.1
  [069b7b12] FunctionWrappers v1.1.3
  [77dc65aa] FunctionWrappersWrappers v1.13.1
  [d9f16b24] Functors v0.5.5
  [46192b85] GPUArraysCore v0.2.2
⌃ [61eb1bfa] GPUCompiler v1.23.1
  [28b8d3ca] GR v0.73.30
  [a0844989] Gamma v1.2.2
  [076d061b] HashArrayMappedTries v0.2.0
⌅ [eafb193a] Highlights v0.5.3
  [34004b35] HypergeometricFunctions v0.3.31
  [7869d1d1] IRTools v0.4.27
  [615f187c] IfElse v0.1.1
  [22cec73e] InitialValues v0.3.1
  [842dd82b] InlineStrings v2.0.1
  [85a1e053] Interfaces v0.3.2
  [8197267c] IntervalSets v0.7.15
  [3587e190] InverseFunctions v0.1.18
  [41ab1584] InvertedIndices v1.3.1
  [92d709cd] IrrationalConstants v0.2.7
  [82899510] IteratorInterfaceExtensions v1.0.0
  [1019f520] JLFzf v0.1.11
  [692b3bcd] JLLWrappers v1.8.0
⌅ [682c06a0] JSON v0.21.4
  [0f8b85d8] JSON3 v1.14.4
⌃ [63c18a36] KernelAbstractions v0.9.48
  [ec8451be] KernelFunctions v0.11.2
  [ba0b0d4f] Krylov v0.10.14
  [2faa5264] LHLFactorization v2.6.0
  [929cbde3] LLVM v10.14.1
  [b964fa9f] LaTeXStrings v1.4.1
⌅ [23fbe1c1] Latexify v0.16.18
  [21706172] LazyJLLWrappers v1.2.7
  [1d6d02ad] LeftChildRightSiblingTrees v0.3.0
  [6f1fad26] Libtask v0.9.19
⌃ [87fe0de2] LineSearch v0.1.22
  [d3d80556] LineSearches v7.8.2
  [7ed4a6bd] LinearSolve v5.26.1
  [6fdf6af0] LogDensityProblems v2.2.1
  [996a588d] LogDensityProblemsAD v1.13.2
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [b2108857] Lux v1.33.0
  [bb33d45b] LuxCore v1.5.5
  [82251201] LuxLib v1.16.0
  [be115224] MCMCDiagnosticTools v0.3.20
  [7e8f7934] MLDataDevices v1.18.2
  [1914dd2f] MacroTools v0.5.17
  [dbb5928d] MappedArrays v0.4.3
  [bb5d69b7] MaybeInplace v0.1.9
  [442fdcdd] Measures v0.3.3
  [e1d29d7a] Missings v1.2.1
  [dbe65cb8] MistyClosures v2.1.0
  [da2b9cff] Mooncake v0.5.81
  [46d2c3a1] MuladdMacro v0.2.8
  [ffc61752] Mustache v1.1.0
  [d41bc354] NLSolversBase v8.0.1
  [872c559c] NNlib v0.9.62
  [77ba4419] NaNMath v1.2.0
  [8913a72c] NonlinearSolve v4.34.1
⌃ [be0214bd] NonlinearSolveBase v2.59.0
  [5959db7a] NonlinearSolveFirstOrder v2.11.3
  [9a2c21bd] NonlinearSolveQuasiNewton v1.17.2
  [26075421] NonlinearSolveSpectralMethods v1.9.1
  [d8793406] ObjectFile v0.6.5
  [429524aa] Optim v2.3.2
  [3bd65402] Optimisers v0.4.14
  [7f7a1694] Optimization v5.9.3
  [bca83a33] OptimizationBase v5.11.2
  [36348300] OptimizationOptimJL v0.4.27
  [bac558e1] OrderedCollections v2.0.3
  [1dea7af3] OrdinaryDiffEq v7.8.4
  [6ad6398a] OrdinaryDiffEqBDF v2.7.1
⌃ [bbf590c4] OrdinaryDiffEqCore v4.23.4
  [50262376] OrdinaryDiffEqDefault v2.6.4
  [4302a76b] OrdinaryDiffEqDifferentiation v3.16.3
  [d3585ca7] OrdinaryDiffEqFunctionMap v2.3.2
  [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.13.1
⌃ [43230ef6] OrdinaryDiffEqRosenbrock v2.9.4
  [b4bd8bb3] OrdinaryDiffEqRosenbrockTableaus v2.4.2
  [2d112036] OrdinaryDiffEqSDIRK v2.11.3
  [b1df2697] OrdinaryDiffEqTsit5 v2.2.1
  [79d7bb75] OrdinaryDiffEqVerner v2.5.4
  [90014a1f] PDMats v0.11.41
⌅ [69de0a69] Parsers v2.8.11
  [569bd051] PartitionedDistributions v0.1.2
  [ccf2f8ad] PlotThemes v3.3.0
  [995b91a9] PlotUtils v1.5.1
  [91a5bcdd] Plots v1.41.11
  [e409e4f3] PoissonRandom v0.4.16
  [2dfb63ee] PooledArrays v1.4.3
  [85a6dd25] PositiveFactorizations v0.2.4
⌃ [1c4bc282] PosteriorDB v0.7.1
  [d236fae5] PreallocationTools v1.7.3
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [33c8b6b6] ProgressLogging v0.1.6
  [92933f4c] ProgressMeter v1.13.0
  [43287f4e] PtrArrays v1.4.0
  [0c0d3e7f] PureKLU v1.8.0
  [1fd47b50] QuadGK v2.11.3
  [74087812] Random123 v1.7.1
  [e6cf234a] RandomNumbers v1.6.0
  [a3311ec8] ReactantCore v0.1.28
  [c1ae055f] RealDot v0.1.0
  [3cdcf5f2] RecipesBase v1.4.0
  [01d81517] RecipesPipeline v0.6.12
  [731186ca] RecursiveArrayTools v4.8.0
  [189a3867] Reexport v1.2.2
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
  [ae5879a3] ResettableStacks v1.4.1
  [9fe22ead] RespecializeParams v1.3.1
  [37e2e3b7] ReverseDiff v1.18.16
  [708f8203] Richardson v1.4.3
  [79098fc4] Rmath v0.9.0
  [f2b01f46] Roots v3.0.18
  [7e49a35a] RuntimeGeneratedFunctions v0.5.28
⌃ [0bca4576] SciMLBase v3.63.5
  [31c91b34] SciMLBenchmarks v0.2.3
  [19f34311] SciMLJacobianOperators v0.1.21
  [a6db7da4] SciMLLogging v2.1.1
  [c0aeaf25] SciMLOperators v1.31.0
  [431bcebd] SciMLPublic v1.3.1
  [1ed8b502] SciMLSensitivity v7.119.18
  [53ae85a6] SciMLStructures v1.10.7
  [7e506255] ScopedValues v1.6.2
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [992d4aef] Showoff v1.1.1
  [727e6d20] SimpleNonlinearSolve v2.15.2
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
  [a57abbd0] SparseColumnPivotedQR v2.2.1
  [9f842d2f] SparseConnectivityTracer v1.2.5
  [dc90abb0] SparseInverseSubset v0.1.3
  [0a514795] SparseMatrixColorings v0.4.30
  [276daf66] SpecialFunctions v2.9.2
  [d9f839d0] SpecializedDeepcopy v0.3.1
  [aedffcd0] Static v1.4.7
  [90137ffa] StaticArrays v1.9.26
  [1e83bf80] StaticArraysCore v1.4.5
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
  [2913bbd2] StatsBase v0.34.14
  [4c63d2b9] StatsFuns v2.3.1
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
  [09ab397b] StructArrays v0.7.5
  [53d494c1] StructIO v0.3.1
  [856f2bd8] StructTypes v1.11.1
  [2efcf032] SymbolicIndexingInterface v0.3.59
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [62fd8b95] TensorCore v0.1.1
  [5d786b92] TerminalLoggers v0.1.8
  [a759f4b9] TimerOutputs v1.2.3
  [9f7883ad] Tracker v0.2.39
  [e689c965] Tracy v0.1.6
  [781d530d] TruncatedStacktraces v1.4.0
  [fce5fe82] Turing v0.49.1
  [1cfade01] UnicodeFun v0.4.1
⌅ [013be700] UnsafeAtomics v0.3.4
  [41fe7b60] Unzip v0.2.0
  [44d3d7a6] Weave v0.10.12
  [d49dbf32] WeightInitializers v1.3.8
  [ddb6d928] YAML v0.4.18
  [a5390f91] ZipFile v0.10.1
⌃ [e88e6eb3] Zygote v0.7.24
  [700de1a5] ZygoteRules v0.2.8
  [6e34b625] Bzip2_jll v1.0.11
  [83423d85] Cairo_jll v1.18.8+1
  [ee1fde0b] Dbus_jll v1.16.2+0
  [7cc45869] Enzyme_jll v0.0.320+0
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
  [2e76f6c2] HarfBuzz_jll v100.15002.0+0
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
  [aacddb02] JpegTurbo_jll v3.2.2
  [c1c5ebd0] LAME_jll v4.1.0
  [88015f11] LERC_jll v4.3.1
  [dad2f222] LLVMExtra_jll v0.0.62+0
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
  [ad6e5548] LibTracyClient_jll v0.13.1+0
⌅ [e9f186c6] Libffi_jll v3.4.7+0
  [7e76a0d4] Libglvnd_jll v1.7.2+0
  [94ce4f54] Libiconv_jll v1.18.2
  [4b2f31a3] Libmount_jll v2.42.4+0
  [89763e89] Libtiff_jll v4.7.3+0
  [38a345b3] Libuuid_jll v2.42.4+0
  [856f044c] MKL_jll v2025.2.0+0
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

