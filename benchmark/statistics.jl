# Cost of one statistics sample on the CPU and on the GPU, and the choice of `device` for STATISTICS
# (plan statistics.md, ADR-0030).
#
#   julia --project=benchmark -t auto benchmark/statistics.jl --N=1024 --model=incompressible --T=Float32 \
#       --period=0.05 --dt=1e-4 [--n_l=16] [--p=6,8] [--n_bins=200] [--observables=du_par,du_perp,Gamma] \
#       [--phases=false] [--devices=cpu,gpu] [--machine=label] [--file=benchmark/results/<machine>.toml]
#
# `--p=6,8` selects the signed orders 1:6 and the absolute orders 1:8 for every observable. A list selects
# explicit orders: `--p=signed=1,2,3:abs=1.5,2`. `--n_bins` is the number of linear bins per separation.
# The sample runs on a random band-limited velocity; the cost does not depend on the values (histogram
# atomics aside). The CPU sample uses all Julia threads (`-t auto`).
#
# `--phases=true` splits the sample time into the observable fields (multiplier kernel and inverse FFT), the
# σ pass with the histogram (a sample without moment orders, minus the fields) and the moments (the rest). `--devices=gpu` (or `cpu`) times one device
# only and skips the recommendation and the offline cost.
#
# Recommendation: `:cpu_async` when t_sample,CPU < (period/dt) · t_step,GPU, else `:stepper`. The GPU step
# time comes from the fit in the result file (RK4, integrating factor); without an entry, the script measures
# a few steps. Offline, the cost per snapshot is the read of one snapshot file plus one sample.
using CompReS, CUDA, KernelAbstractions, TOML

const FLOATS = Dict("Float64" => Float64, "Float32" => Float32)
const WARMUP, TIME_BUDGET, MIN_REPS, MAX_REPS = 2, 3.0, 5, 50

function parse_arguments(args)
    options = Dict{String,Any}("N" => nothing, "model" => nothing, "T" => nothing, "period" => nothing, "dt" => nothing,
                               "n_l" => "16", "p" => "6,8", "n_bins" => "200",
                               "observables" => "du_par,du_perp,Gamma",
                               "phases" => "false", "devices" => "cpu,gpu",
                               "machine" => get(ENV, "COMPRES_MACHINE", gethostname()), "file" => "")
    for arg in args
        m = match(r"^--(\w+)=(.*)$", arg)
        (m !== nothing && haskey(options, m[1])) || error("unknown argument $arg; keys: $(join(keys(options), ", "))")
        options[m[1]] = m[2]
    end
    missing_keys = [k for (k, v) in options if v === nothing]
    isempty(missing_keys) || error("missing arguments: ", join(sort(missing_keys), ", "))
    isempty(options["file"]) && (options["file"] = joinpath(@__DIR__, "results", options["machine"] * ".toml"))
    return options
end

# `6,8` -> (signed = 1:6, abs = 1:8); `signed=1,2:abs=1.5,2` -> explicit lists.
function parse_orders(s)
    occursin('=', s) || (n = parse.(Int, split(s, ',')); length(n) == 2 || error("--p=a,b needs two counts");
                         return (signed = 1:n[1], abs = 1:n[2]))
    kinds = Dict(split(part, '=') for part in split(s, ':'))
    return (signed = parse.(Int, split(get(kinds, "signed", ""), ',', keepempty = false)),
            abs = parse.(Float64, split(get(kinds, "abs", ""), ',', keepempty = false)))
end

median_of(xs) = sort(xs)[(length(xs) + 1) ÷ 2]

# Median wall time of `f()` after warm-up; `sync` waits for the device.
function timed_median(f, sync)
    for _ in 1:WARMUP
        f(); sync()
    end
    first_time = @elapsed (f(); sync())
    reps = clamp(round(Int, TIME_BUDGET / max(first_time, 1e-6)), MIN_REPS, MAX_REPS)
    return median_of([(@elapsed (f(); sync())) for _ in 1:reps])
end

make_model(model) = model == "compressible" ? Compressible(; eos = Isothermal(cs = 10), μ = 0.01, ζ = 0.005) :
                    Incompressible(; ν = 0.01)

# Everything one sample needs on `backend`: workspace, accumulator and a random velocity.
function sample_setup(backend, T, N, o; moments = true)
    grid = Grid(; Lx = 2π, Ly = 2π, Nx = N, Ny = N, T, backend)
    names = Symbol.(split(o["observables"], ','))
    orders = moments ? parse_orders(o["p"]) : (signed = Int[], abs = Float64[])
    p = NamedTuple{Tuple(names)}(ntuple(_ -> orders, length(names)))
    n_bins = parse(Int, o["n_bins"])
    bins = NamedTuple{Tuple(names)}(ntuple(_ -> LinearBins(n_bins, 10.0), length(names)))
    sw = StatisticsWorkspace(grid; p, n_l = parse(Int, o["n_l"]), bins)
    u = random_velocity(grid; spectrum = k -> k^4 * exp(-k^2 / 8), E_kin = 0.5, seed = 1)
    return (; grid, sw, acc = StatisticsAccumulator(sw), u, sync = () -> KernelAbstractions.synchronize(backend))
end

sample_time(s) = timed_median(() -> sample_statistics!(s.acc, s.u.ux, s.u.uy, s.sw), s.sync)

# Time of the observable fields of one sample: the multiplier kernel and the inverse FFT of every field.
function fields_time(s)
    sw, fields = s.sw, (ux = s.u.ux, uy = s.u.uy)
    function all_fields()
        for slot in sw.observables, m in sw.m, dir in slot.directions
            observable_field!(sw.buffer, slot.obs, fields, m, dir, sw)
        end
    end
    return timed_median(all_fields, s.sync)
end

ms(t) = round(1e3 * t; sigdigits = 4)

# Sample time on backend, with the phases when asked.
function report_sample(name, backend, T, N, o)
    s = sample_setup(backend, T, N, o)
    t = sample_time(s)
    line = string("sample time ", rpad(name, 6), " ", ms(t), " ms")
    if o["phases"] == "true"
        t_fields = fields_time(s)
        t_bare = sample_time(sample_setup(backend, T, N, o; moments = false))
        line *= string("   (fields ", ms(t_fields), " ms, σ pass + histogram ", ms(t_bare - t_fields),
                       " ms, moments ", ms(t - t_bare), " ms)")
    end
    println(line)
    return t
end

# Time of one step on the GPU in seconds: the fit of the result file, else a direct measurement.
function gpu_step_time(o, T, N, Δt)
    key = join((o["model"], "RK4", "IF", "cuda", o["T"]), "-")
    if isfile(o["file"])
        results = TOML.parsefile(o["file"])
        c = get(get(results, "config", Dict()), key, nothing)
        if c !== nothing
            lo, hi = extrema(c["N"])
            lo <= N <= hi || @warn "N = $N lies outside the measured range $lo to $hi; the step time extrapolates"
            return c["fit_a"] * N^2 * log(N) + c["fit_b"] * N^2 + c["fit_c"], "fit $key in $(basename(o["file"]))"
        end
    end
    grid = Grid(; Lx = 2π, Ly = 2π, Nx = N, Ny = N, T, backend = CUDABackend())
    sim = Simulation(grid, make_model(o["model"]); Δt, outdir = joinpath(tempdir(), "compres_benchmark_unused"))
    set_initial_condition!(sim, random_velocity(grid; spectrum = k -> k^4 * exp(-k^2 / 8), E_kin = 0.5, seed = 1))
    step_once!() = step!(sim.state, sim.problem, sim.workspace, sim.Δt)
    t = timed_median(step_once!, () -> KernelAbstractions.synchronize(CUDABackend()))
    return t, "measured directly (no entry $key in $(basename(o["file"])))"
end

# Offline cost per snapshot on `backend`: read one snapshot file plus one sample.
function offline_time(backend, T, N, o, path)
    s = sample_setup(backend, T, N, o)
    fields = (ux = similar(s.u.ux), uy = similar(s.u.uy))
    read_once!() = read_velocity!(fields, s.grid, s.sw.transforms, s.sw.buffer, path)
    t_read = timed_median(read_once!, s.sync)
    t_sample = timed_median(() -> sample_statistics!(s.acc, fields.ux, fields.uy, s.sw), s.sync)
    return t_read, t_sample
end

function main(args)
    o = parse_arguments(args)
    T, N = FLOATS[o["T"]], parse(Int, o["N"])
    period, Δt = parse(Float64, o["period"]), parse(Float64, o["dt"])
    gpu = CUDA.functional()
    println("statistics sample  N = ", N, "  ", o["model"], "  ", o["T"], "  n_l = ", o["n_l"], "  p = ", o["p"],
            "  n_bins = ", o["n_bins"], "  observables = ", o["observables"])
    println("threads            ", Threads.nthreads(), "  gpu: ", gpu ? CUDA.name(CUDA.device()) : "none")

    devices = split(o["devices"], ',')
    t_cpu = "cpu" in devices ? report_sample("CPU", CPU(), T, N, o) : nothing
    t_gpu = gpu && "gpu" in devices ? report_sample("GPU", CUDABackend(), T, N, o) : nothing
    (t_cpu === nothing || t_gpu === nothing) && return   # the recommendation needs both devices

    println("\nonline (device of STATISTICS)")
    if gpu
        t_step, source = gpu_step_time(o, T, N, Δt)
        steps = period / Δt
        budget = steps * t_step
        println("GPU time per step  ", round(1e3 * t_step; sigdigits = 4), " ms  (", source, ")")
        println("steps per period   ", round(steps; sigdigits = 4))
        println("GPU time/period    ", round(1e3 * budget; sigdigits = 4), " ms  (steps per period x time per step)")
        recommended = t_cpu < budget ? ":cpu_async" : ":stepper"
        println("recommendation     device = ", recommended, "   (t_sample,CPU = ", round(1e3 * t_cpu; sigdigits = 4),
                " ms ", t_cpu < budget ? "<" : ">=", " ", round(1e3 * budget; sigdigits = 4), " ms)")
        extra = recommended == ":stepper" ? t_gpu : 0.0
        println("cost per period    ", round(1e3 * extra; sigdigits = 4),
                " ms added to the GPU run (", recommended == ":stepper" ? "stepper pauses" : "CPU hidden behind the GPU steps", ")")
        println("predict.jl         --stat_period=", period, " --stat_sample_time=", t_gpu, " --stat_device=",
                recommended[2:end])
    else
        println("no functional CUDA device: the stepper runs on the CPU and samples with device = :stepper")
        println("predict.jl         --stat_period=", period, " --stat_sample_time=", t_cpu, " --stat_device=stepper")
    end

    println("\noffline (one snapshot: read the file, then sample)")
    mktempdir() do dir
        sim = Simulation(Grid(; Lx = 2π, Ly = 2π, Nx = N, Ny = N, T, backend = CPU()), make_model(o["model"]);
                         Δt, outdir = dir)
        set_initial_condition!(sim, random_velocity(sim.grid; spectrum = k -> k^4 * exp(-k^2 / 8), E_kin = 0.5, seed = 1))
        path = write_snapshot(dir, 0, sim.state, sim.problem, sim.workspace)
        println("snapshot file      ", round(filesize(path) / 2^20; digits = 1), " MiB")
        for (name, backend) in (("CPU", CPU()), ("GPU", gpu ? CUDABackend() : nothing))
            backend === nothing && continue
            t_read, t_sample = offline_time(backend, T, N, o, path)
            println("snapshot ", name, "       read ", round(1e3 * t_read; sigdigits = 4), " ms + sample ",
                    round(1e3 * t_sample; sigdigits = 4), " ms = ", round(1e3 * (t_read + t_sample); sigdigits = 4), " ms")
        end
    end
end

main(ARGS)
