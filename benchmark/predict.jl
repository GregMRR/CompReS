# Predict the cost of a target run from a benchmark result file (WP-16, ADR-0010, ADR-0030).
#
#   julia --project=benchmark benchmark/predict.jl --N=2048 --model=compressible --device=cuda --T=Float32 \
#       --t_end=100 --dt=1e-4 [--scheme=RK4] [--integrating_factor=true] [--machine=label] [--file=benchmark/results/<machine>.toml]
#
# Optional STATISTICS cost (plan statistics.md): `--stat_period=<time between samples> --stat_sample_time=<s per sample>
# [--stat_device=stepper|cpu_async]`. Take the sample time and the device from `benchmark/statistics.jl`, which
# prints them. `stepper` adds the sample time to the run; `cpu_async` adds only what the CPU sample exceeds
# the GPU steps of one period by (the stepper waits for the pending sample).
# The prediction covers `step!` and the statistics only: the other output, diagnostics and forcing of a real run add to it.
# A fit made on one machine does not transfer to another one (ADR-0010).
using TOML

function parse_arguments(args)
    options = Dict("N" => nothing, "model" => nothing, "device" => nothing, "T" => nothing, "t_end" => nothing,
                   "dt" => nothing, "scheme" => "RK4", "integrating_factor" => "true",
                   "machine" => get(ENV, "COMPRES_MACHINE", gethostname()), "file" => "",
                   "stat_period" => "", "stat_sample_time" => "", "stat_device" => "stepper")
    for arg in args
        m = match(r"^--(\w+)=(.*)$", arg)
        (m !== nothing && haskey(options, m[1])) || error("unknown argument $arg; keys: $(join(keys(options), ", "))")
        options[m[1]] = m[2]
    end
    xor(isempty(options["stat_period"]), isempty(options["stat_sample_time"])) &&
        error("give both --stat_period and --stat_sample_time, or neither")
    missing_keys = [k for (k, v) in options if v === nothing]
    isempty(missing_keys) || error("missing arguments: ", join(sort(missing_keys), ", "))
    isempty(options["file"]) && (options["file"] = joinpath(@__DIR__, "results", options["machine"] * ".toml"))
    return options
end

function main(args)
    o = parse_arguments(args)
    isfile(o["file"]) || error("no result file $(o["file"]); run benchmark/run.jl first")
    results = TOML.parsefile(o["file"])
    key = join((o["model"], o["scheme"], parse(Bool, o["integrating_factor"]) ? "IF" : "noIF", o["device"], o["T"]), "-")
    haskey(results["config"], key) || error("no configuration $key in $(o["file"]); it has: ",
                                           join(sort(collect(keys(results["config"]))), ", "))
    c = results["config"][key]
    N, t_end, Δt = parse(Int, o["N"]), parse(Float64, o["t_end"]), parse(Float64, o["dt"])
    lo, hi = extrema(c["N"])
    lo <= N <= hi || @warn "N = $N lies outside the measured range $lo to $hi; the prediction extrapolates"
    t_step = c["fit_a"] * N^2 * log(N) + c["fit_b"] * N^2 + c["fit_c"]
    memory = c["memory_fit_m"] * N^2 + c["memory_fit_c"]
    steps = ceil(Int, t_end / Δt)
    println("configuration  ", key, "  (measured on ", results["meta"]["machine"], ", ", results["meta"]["date"], ")")
    println("time per step  ", round(1e3 * t_step; sigdigits = 4), " ms")
    println("steps          ", steps)
    println("walltime       ", round(steps * t_step / 3600; sigdigits = 4), " h  (", round(steps * t_step; sigdigits = 4), " s)")
    if !isempty(o["stat_period"])
        period, t_sample = parse(Float64, o["stat_period"]), parse(Float64, o["stat_sample_time"])
        o["stat_device"] in ("stepper", "cpu_async") || error("--stat_device must be stepper or cpu_async")
        samples = floor(Int, t_end / period)
        per_sample = o["stat_device"] == "stepper" ? t_sample : max(0.0, t_sample - period / Δt * t_step)
        println("statistics     ", samples, " samples, ", round(1e3 * per_sample; sigdigits = 4), " ms each added (",
                o["stat_device"], ")")
        println("total walltime ", round((steps * t_step + samples * per_sample) / 3600; sigdigits = 4), " h  (",
                round(steps * t_step + samples * per_sample; sigdigits = 4), " s)")
    end
    println("memory         ", round(memory / 2^30; sigdigits = 4), " GiB on the ", c["device"] == "cuda" ? "device" : "host")
end

main(ARGS)
