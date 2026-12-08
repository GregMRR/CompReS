# Estimate the histogram edges of the statistics from the last snapshots of a run, and write them to a bins
# file that StatisticsOutput(; bins = path) and gather_statistics accept (plan statistics.md, Estimating the edges).
#
#   julia --project=benchmark benchmark/estimate_bins.jl --outdir=runs/case --p_max=8 --n_samples=1000 \
#       [--snapshots=3] [--observables=du_par,du_perp,Gamma] [--l=0.1,0.2] [--n_l=16] [--B=2] \
#       [--x_min_factor=1e-3] [--bins_per_peak=20] [--n_max=10000] [--kind=linear|log] [--out=bins.toml] \
#       [--device=cpu|cuda]
#
# `--snapshots` is a count of the last snapshots or a comma-separated list of snapshot file names.
# The script prints the expected counts of the outermost occupied bins after n_samples samples.
using CompReS
any(==("--device=cuda"), ARGS) && @eval using CUDA

function parse_arguments(args)
    options = Dict("outdir" => nothing, "p_max" => nothing, "n_samples" => nothing, "snapshots" => "3",
                   "observables" => "du_par,du_perp,Gamma", "l" => "", "n_l" => "16", "B" => "2",
                   "x_min_factor" => "1e-3", "bins_per_peak" => "20", "n_max" => "10000", "kind" => "linear",
                   "out" => "bins.toml", "device" => "cpu")
    for arg in args
        m = match(r"^--(\w+)=(.*)$", arg)
        (m !== nothing && haskey(options, m[1])) || error("unknown argument $arg; keys: $(join(keys(options), ", "))")
        options[m[1]] = m[2]
    end
    missing_keys = [k for (k, v) in options if v === nothing]
    isempty(missing_keys) || error("missing arguments: ", join(sort(missing_keys), ", "))
    return options
end

list(s) = String.(split(s, ','; keepempty = false))

function device(name)
    name == "cpu" && return :cpu
    name == "cuda" && return CUDA.CUDABackend()
    error("unknown device $name; use cpu or cuda")
end

function main(args)
    o = parse_arguments(args)
    snapshots = all(isdigit, o["snapshots"]) ? parse(Int, o["snapshots"]) : list(o["snapshots"])
    l = isempty(o["l"]) ? nothing : parse.(Float64, list(o["l"]))
    estimate_bins(o["outdir"]; snapshots, observables = Symbol.(list(o["observables"])), l,
                  n_l = parse(Int, o["n_l"]), p_max = parse(Float64, o["p_max"]), n_samples = parse(Int, o["n_samples"]),
                  B = parse(Float64, o["B"]), x_min_factor = parse(Float64, o["x_min_factor"]),
                  bins_per_peak = parse(Float64, o["bins_per_peak"]), n_max = parse(Int, o["n_max"]),
                  kind = Symbol(o["kind"]), out = o["out"], device = device(o["device"]))
    return nothing
end

main(ARGS)
