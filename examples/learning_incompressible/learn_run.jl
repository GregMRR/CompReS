# Learning script for the incompressible model: run a simulation with the CompReS API, step by step.
#
#   julia --project=examples/learning_incompressible examples/learning_incompressible/learn_run.jl [outdir]
#
# (from the repository root; the first call needs `using Pkg; Pkg.instantiate()` in that environment).
#
# As written, the script runs a small enstrophy-cascade example (N = 128, a few minutes on CPU, less on GPU)
# in three segments:
#   A. spin-up from a random velocity to t = 30, with snapshots;
#   B. histogram bins for the statistics, from the last snapshots of A (estimate_bins);
#   C. a statistics run that restarts from the last snapshot of A into a new directory, to t = 60.
# Each section lists the other options in comments. Change a value, or uncomment an option, and rerun.
# The outputs go to `outdir` (default: runs/learning, which git ignores).
#
# Read next: learn_analysis.jl in this folder (analysis of the saved data), and the docs in docs/src:
# getting_started.md, output.md, statistics.md. The compressible model has its own options (Compressible,
# equation of state, Mach number diagnostics); this script does not cover them.

using CompReS
using CUDA          # only for the GPU backend; remove it for CPU-only use
using Printf

outdir = length(ARGS) >= 1 ? ARGS[1] : joinpath("runs", "learning")
dir_A = joinpath(outdir, "A_spinup")       # segment A
dir_C = joinpath(outdir, "C_statistics")   # segment C

# ---------------------------------------------------------------------------------------------------------
# 1. Grid
# ---------------------------------------------------------------------------------------------------------
# Grid(; Lx, Ly, Nx, Ny, T, backend): periodic box, grid points, float type, device.
# - Nx, Ny even; equal spacings Lx/Nx = Ly/Ny. The Galerkin truncation keeps |k| < Nx/3 · 2π/Lx (2/3 rule).
# - T = Float32 (fast on consumer GPUs) or Float64 (CPU, or for checks). A Float32 run never promotes.
# - backend = CPU() (threads: start julia with -t auto) or CUDABackend() (NVIDIA). AMD: ROCBackend() with AMDGPU.
backend = CUDA.functional() ? CUDABackend() : CPU()
N = 128
grid = Grid(; Lx = 2π, Ly = 2π, Nx = N, Ny = N, T = Float32, backend)

# ---------------------------------------------------------------------------------------------------------
# 2. Model
# ---------------------------------------------------------------------------------------------------------
# Incompressible(; ν, large_scale): 2D Navier–Stokes in velocity form.
# - ν: kinematic viscosity. Rule of thumb: k_d = η^(1/6) ν^(-1/2) with η the enstrophy flux; keep
#   k_max/k_d ≥ 2 (k_max = N/3 for Lx = 2π).
# - large_scale = LargeScaleDissipation(; α, m): extra damping rate α k^(-2m) on every mode k ≠ 0.
#     m = 0: linear (Ekman) friction, acts at all scales.
#     m ≥ 1: hypoviscosity, acts at the largest scales (for example α = 8, m = 2 with forcing at k = 3–5).
#     α = 0 (default): none (enough with FixedAmplitudeForcing, whose forced modes are also the energy sink).
# Compressible(; eos, μ, ζ, κ, large_scale) is the low-Mach compressible model (see getting_started.md).
model = Incompressible(; ν = 4e-3)
# model = Incompressible(; ν = 4e-3, large_scale = LargeScaleDissipation(; α = 8, m = 2))

# ---------------------------------------------------------------------------------------------------------
# 3. Forcing
# ---------------------------------------------------------------------------------------------------------
# The support selects the forced modes: band(k1, k2) (k1 ≤ |k| ≤ k2), modes([(kx, ky), ...]), or
# support(predicate). Choose one forcing:
# - FixedAmplitudeForcing(grid, support; amplitude, τ_r, seed): after each step, sets |û(k)| = amplitude on
#   every forced wavevector; phases evolve with the flow and are redrawn every τ_r (τ_r = Inf: never).
#   Energy of the forced modes = (number of conjugate pairs) × amplitude². Incompressible only.
#   Its injection rates inj_E_kin, inj_Z are the jumps across the reset.
# - OUForcing(grid, support; ε, τ_f, seed): Ornstein–Uhlenbeck forcing term, mean energy injection ε,
#   correlation time τ_f. Needs large-scale dissipation, or energy piles up at k = 1.
# - RandomPhaseForcing(grid, support; f_rms, τ_r, seed): forcing term of fixed amplitude f_rms, phases
#   redrawn every τ_r. Injection ≈ f_rms² τ_r / 2 for short τ_r.
# - KolmogorovForcing(...): steady sinusoidal forcing (see `?KolmogorovForcing`).
# - NoForcing(): decaying run (default of Simulation).
forcing = FixedAmplitudeForcing(grid, band(1, 2); amplitude = sqrt(2.9 / 6), τ_r = 2.0, seed = 7)
# forcing = OUForcing(grid, band(3, 5); ε = 1.0, τ_f = 0.02, seed = 7)
# forcing = RandomPhaseForcing(grid, band(1, 2); f_rms = 20.0, τ_r = 0.005, seed = 7)

# ---------------------------------------------------------------------------------------------------------
# 4. Outputs
# ---------------------------------------------------------------------------------------------------------
# A NamedTuple with one entry per output class; a missing class writes nothing.
# - GLOBAL   = Output(; period, diagnostics = nothing): scalars → global.nc. nothing = the defaults
#              (E_kin, Z, P, inj_*, dissS_*, dissL_*). Add your own names (section 5).
# - SPECTRAL = Output(; period): shell spectra and fluxes → spectral.nc (E_kin_inc_k, Z_k, Pi_kin, Pi_Z).
# - FIELDS   = Output(; period): snapshots fields/snap_NNNNNN.nc (ux, uy, t, n, forcing state).
#              Snapshots are the restart points; at 2048² each is 32 MB.
# - STATISTICS = StatisticsOutput(; period, t_start, bins, mode, device, p, l, n_l): increment and
#              circulation statistics → statistics.nc and statistics_live.nc (section 8).
# Periods refer to t = 0, so a restart keeps the sampling times.
outputs_A = (GLOBAL = Output(; period = 0.1),
             SPECTRAL = Output(; period = 1.0),
             FIELDS = Output(; period = 5.0))

# ---------------------------------------------------------------------------------------------------------
# 5. Custom diagnostics (optional)
# ---------------------------------------------------------------------------------------------------------
# register_diagnostic!(class, name, f) adds a diagnostic f(state, problem, workspace) -> value. List its
# name in Output(; diagnostics = [...]). state.fields.ux, .uy are the spectral velocities on the device.
# A diagnostic can also write files, for example vorticity frames for an animation at every GLOBAL sample.
CompReS.register_diagnostic!(:GLOBAL, :ux_hat_max, (state, problem, ws) -> maximum(abs, state.fields.ux))
outputs_A = merge(outputs_A, (GLOBAL = Output(; period = 0.1,
                                              diagnostics = [CompReS.INCOMPRESSIBLE_DEFAULTS.GLOBAL...,
                                                             :ux_hat_max]),))

# ---------------------------------------------------------------------------------------------------------
# 6. Simulation
# ---------------------------------------------------------------------------------------------------------
# Simulation(grid, model; forcing, scheme, integrating_factor, Δt, outputs, outdir, ...)
# - scheme: RK4() (default), SSPRK3(), RK2(), Euler().
# - integrating_factor = true: viscosity integrated exactly (allows larger Δt at high k).
# - Δt: fixed time step. Keep the CFL number below about 0.5; the run stops above C_stop (default 1).
# - outdir: run directory. overwrite = true deletes the files of an older run there.
# - max_walltime (s): at the limit run! writes a snapshot and returns; continue later with restart!.
# - n_check (default 10): steps between the checks (finite fields, CFL ≤ C_stop).
Δt = 2e-3
sim = Simulation(grid, model; forcing, scheme = RK4(), integrating_factor = true, Δt,
                 outputs = outputs_A, outdir = dir_A, overwrite = true)

# ---------------------------------------------------------------------------------------------------------
# 7. Initial condition
# ---------------------------------------------------------------------------------------------------------
# Choose one:
# - set_initial_condition!(sim, random_velocity(grid; spectrum, E_kin, seed)): random solenoidal field.
# - restart!(sim, "dir/fields/snap_000007.nc"): continue a run (same grid). The forcing state is restored, so
#   the forcing sequence is reproduced. The next run! continues the files of the snapshot's directory if
#   outdir is that directory, or starts new files in another outdir.
# - restart!(sim, path; upscale = true): from a snapshot of another grid size of the same box (512² → 1024²).
#   New modes are zero; the run gets a new run identity. Use a new outdir.
# - restart!(sim, path; restore_forcing = false): keep the flow, start the forcing configured on sim (for
#   example after changing the forcing type or band).
# - set_initial_condition!(sim, kolmogorov(...)) or crossed_kolmogorov(...): analytic flows.
set_initial_condition!(sim, random_velocity(grid; spectrum = k -> k^4 * exp(-2k^2 / 16), E_kin = 0.1, seed = 2))
# restart!(sim, "path/to/fields/snap_000007.nc")
# restart!(sim, "path/to/smaller_grid/fields/snap_000003.nc"; upscale = true)

# ---------------------------------------------------------------------------------------------------------
# 8. Run segment A
# ---------------------------------------------------------------------------------------------------------
# run!(sim; t_end) integrates to the step nearest to t_end. Call it again with a later t_end to continue.
t0 = time()
run!(sim; t_end = 30.0)
@printf("A: t = %.2f after %.1f s, run files in %s\n", sim.state.t, time() - t0, dir_A)

# ---------------------------------------------------------------------------------------------------------
# 9. Bins for the statistics
# ---------------------------------------------------------------------------------------------------------
# estimate_bins(outdir; snapshots, p_max, n_samples, kind, device, observables) reads the last `snapshots`
# snapshots of a stationary run and writes outdir/bins.toml. n_samples = planned number of samples;
# p_max = highest moment order you want converged; kind = :linear or :log.
est = estimate_bins(dir_A; snapshots = 3, p_max = 6, n_samples = 300, kind = :linear)
bins_path = est.path
println("B: bins written to ", bins_path)

# ---------------------------------------------------------------------------------------------------------
# 10. Statistics segment C
# ---------------------------------------------------------------------------------------------------------
# StatisticsOutput(; period, t_start, bins, mode, device, p, l, n_l):
# - period: time between samples, within [0.1, 1] × the eddy turnover time (the run warns otherwise).
# - t_start: first sample time (skip the transient).
# - bins: path of a bins.toml or a table observable => [bins per separation].
# - mode = :light (sums and histograms only), :medium (+ one record of moments per sample: error bars and
#   convergence), :heavy (+ histograms per sample; allows restarts from earlier snapshots).
# - device = :stepper (sample on the stepper device) or :cpu_async (GPU run, sample on CPU threads; julia -t 2+).
# - p: observables and moment orders, for example
#     (du_par = (signed = 1:6, abs = 1:2), du_perp = (signed = 1:6, abs = 1:2), Gamma = (signed = 2:2:6, abs = 1:2))
#   du_par / du_perp: longitudinal / transverse velocity increments; Gamma: circulation over l × l squares.
# - l: list of separations (multiples of Δx); default: n_l = 16 log-spaced values from Δx to L/2.
# The run also writes statistics_live.nc (a compact copy, replaced atomically at each sample) for live plots.
p = (du_par = (signed = 1:6, abs = 1:2), du_perp = (signed = 1:6, abs = 1:2), Gamma = (signed = 2:2:6, abs = 1:2))
outputs_C = (GLOBAL = Output(; period = 0.1), SPECTRAL = Output(; period = 1.0), FIELDS = Output(; period = 10.0),
             STATISTICS = StatisticsOutput(; period = 0.2, t_start = 30.0, bins = bins_path, mode = :medium,
                                           device = :stepper, p))
sim = Simulation(grid, model; forcing = FixedAmplitudeForcing(grid, band(1, 2); amplitude = sqrt(2.9 / 6),
                                                              τ_r = 2.0, seed = 7),
                 Δt, outputs = outputs_C, outdir = dir_C, overwrite = true)
last_snapshot = sort(filter(endswith(".nc"), readdir(joinpath(dir_A, "fields"); join = true)))[end]
restart!(sim, last_snapshot)     # t = 30: the last snapshot of A
t0 = time()
run!(sim; t_end = 60.0)
@printf("C: t = %.2f after %.1f s, statistics in %s\n", sim.state.t, time() - t0, dir_C)
# To extend C later: build the same Simulation (same outdir, same StatisticsOutput), then
#   restart!(sim, <last snapshot of dir_C>); run!(sim; t_end = 100.0)
# The statistics continue in the same statistics.nc (medium mode: restart from the last snapshot only).

# ---------------------------------------------------------------------------------------------------------
# 11. Live plots (run them in a second Julia session while a run goes on)
# ---------------------------------------------------------------------------------------------------------
# using GLMakie, CompReS                      # GLMakie opens windows; CairoMakie writes files
# fig = plot_global("dir_C"; names = [:E_kin, :Z, :inj_Z, :dissS_Z])      # time series of global.nc
# fig = plot_spectrum("dir_C"; names = [:E_kin_inc_k, :Z_k])              # last spectrum (time = t picks one)
# fig = plot_field("dir_C"; field = :omega)                              # last snapshot, vorticity
# fig = plot_statistics("dir_C"; observable = :du_par, l = 0.3, p = [2, 4, 6], watch = 10)
#        # x^p P(x), histogram/direct moment ratio, running moments; re-reads statistics_live.nc every 10 s
# stop_watch(fig)                              # stop the updates of a watched figure
# animate_snapshots("dir_C", "dir_C/omega.mp4"; field = :omega)   # animation of the snapshots + spectra
# With CairoMakie: CairoMakie.save("file.png", fig).
