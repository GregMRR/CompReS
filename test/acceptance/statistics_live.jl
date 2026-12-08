# User acceptance run (plan statistics.md, check 3): the crossed Kolmogorov setup of crossed_kolmogorov.jl with the
# STATISTICS output in medium mode. Open the live plot in a second Julia session while this script runs.
#
# Run: julia --project=test test/acceptance/statistics_live.jl [outdir] [t_end]
# The output goes to `outdir` (default runs/acceptance_statistics_live, ignored by git). The script prints the
# command of the live plot before the run starts.
using CompReS
using CUDA

const ν = 4e-4
const N = 512
const T_PRE = 3.0                       # preliminary segment for estimate_bins
const PERIOD = 0.05

backend = CUDA.functional() ? CUDABackend() : CPU()
outdir = isempty(ARGS) ? joinpath(@__DIR__, "..", "..", "runs", "acceptance_statistics_live") : abspath(ARGS[1])
t_end = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 30.0
pre_dir = outdir * "_pre"

grid = Grid(; Lx = 2π, Ly = 2π, Nx = N, Ny = N, T = Float64, backend)
model = Incompressible(; ν)
ic = crossed_kolmogorov(grid; A1 = 1, k1 = 2, A2 = 1, k2 = 3)

# Preliminary segment: two snapshots near the end give the edges of the histograms.
pre = Simulation(grid, model; scheme = RK4(), integrating_factor = true, Δt = 1e-3,
                 outputs = (FIELDS = Output(period = 1.0),), outdir = pre_dir, overwrite = true)
set_initial_condition!(pre, ic)
run!(pre; t_end = T_PRE)
est = estimate_bins(pre_dir; snapshots = 3, observables = (:du_par, :du_perp, :Gamma), p_max = 6,
                    n_samples = round(Int, t_end / PERIOD), out = "bins.toml")

# Statistics run: the same flow, medium mode, from t = 0.
sim = Simulation(grid, model; scheme = RK4(), integrating_factor = true, Δt = 1e-3,
                 outputs = (GLOBAL = Output(period = 0.05),
                            STATISTICS = StatisticsOutput(; period = PERIOD, bins = est.path, mode = :medium)),
                 outdir, overwrite = true)
set_initial_condition!(sim, ic)

l_show = est.l[clamp(8, 1, length(est.l))]
println("""

Live plot: start a second Julia session and run

    using GLMakie, CompReS
    fig = plot_statistics("$outdir"; observable = :du_par, l = $(round(l_show; sigdigits = 4)), p = [2, 4, 6], watch = 10)
    # stop the updates with: stop_watch(fig)

The plot shows x^p P(x), the histogram check and the running moments (read from statistics.nc). Look for: the panels
update every 10 s while this run goes on; the moment densities fall to 0 inside the edges; the running moments
settle as the number of samples grows.
""")
run!(sim; t_end)
println("run finished; statistics in ", joinpath(outdir, "statistics.nc"))
