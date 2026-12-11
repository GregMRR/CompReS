# Learning script for the incompressible model: heatmaps and animations of the vorticity.
#
#   julia --project=examples/learning_incompressible examples/learning_incompressible/learn_visualize.jl [rundir] [outdir]
#
# rundir: a run directory with snapshots (default runs/learning/A_spinup, written by learn_run.jl);
# outdir: where the figures, movies and the live-run files go (default runs/learning/visualize).
#
# Part A works on saved snapshots (fields/snap_NNNNNN.nc). Snapshots hold the full velocity and are the
# restart points, but at large N they are heavy (2048², Float32: 32 MB each), so a run saves few of them.
# Part B makes the pictures during a run, without snapshots:
#   B1. a custom GLOBAL diagnostic writes light vorticity frames (Float32, spectrally truncated to M² points);
#   B2. a custom GLOBAL diagnostic draws each frame into a movie stream: only the movie is written.
# Both take the frames at the GLOBAL period. Each frame costs a device-to-host copy and an FFT: at 2048² with
# M = 1024, about 20 ms per frame.

using CompReS
using CUDA: CUDA, CUDABackend   # only these names: CUDA also exports `record`, which Makie needs
using FFTW
using NCDatasets
using Printf
using CairoMakie        # files only; use GLMakie instead to open windows that update during a run

rundir = length(ARGS) >= 1 ? ARGS[1] : joinpath("runs", "learning", "A_spinup")
outdir = length(ARGS) >= 2 ? ARGS[2] : joinpath("runs", "learning", "visualize")
mkpath(outdir)

# ---------------------------------------------------------------------------------------------------------
# A1. The quickest heatmap: plot_field (CompReS helper, any snapshot or run directory)
# ---------------------------------------------------------------------------------------------------------
# plot_field(path; field = :omega | :ux | :uy) draws the last snapshot of a directory, or the given file.
snaps = sort(filter(endswith(".nc"), readdir(joinpath(rundir, "fields"); join = true)))
save(joinpath(outdir, "A1_plot_field.png"), plot_field(snaps[end]; field = :omega))
# Save at grid resolution with one pixel per grid point.
save(joinpath(outdir, "A1_pixels.png"), plot_field(snaps[end]; field = :omega, pixels = true))

# ---------------------------------------------------------------------------------------------------------
# A2. A heatmap made by hand: vorticity by FFT, colour range, colour map, resolution
# ---------------------------------------------------------------------------------------------------------
# The snapshot holds the physical velocity ux, uy (Nx × Ny, index 1 = x, index 2 = y).
# ω = ∂x uy − ∂y ux spectrally; for Lx = 2π the wavenumbers are fftfreq(N, N).
function snapshot_vorticity(path)
    ux, uy, t = NCDataset(path) do ds
        Float64.(ds["ux"][:, :]), Float64.(ds["uy"][:, :]), Float64(ds["t"][])
    end
    N = size(ux, 1)
    k = fftfreq(N, N)
    ω = real(ifft(im .* k .* fft(uy) .- im .* reshape(k, 1, :) .* fft(ux)))
    return ω, t
end
ω, t = snapshot_vorticity(snaps[end])
# Colour range: symmetric, ± a high quantile of |ω| (the maximum alone makes most of the field pale).
quantile_abs(a, q) = sort(vec(abs.(a)))[clamp(round(Int, q * length(a)), 1, length(a))]
ωc = quantile_abs(ω, 0.995)
fig = Figure(size = (700, 620))
ax = Axis(fig[1, 1]; aspect = DataAspect(), title = @sprintf("ω at t = %.2f", t))
hidedecorations!(ax)
L = 2π; N = size(ω, 1)
xs = range(0, L; length = N + 1)[1:N]
hm = heatmap!(ax, xs, xs, ω; colormap = :RdBu, colorrange = (-ωc, ωc))   # ω[i, j] at (x_i, y_j)
Colorbar(fig[1, 2], hm; label = "ω")
save(joinpath(outdir, "A2_heatmap.png"), fig; px_per_unit = 2)    # px_per_unit scales the resolution
# Other colour maps: :balance, :seismic, :bwr, or your own: cgrad([:cyan, :black, :magenta]).
# A picture with exactly one pixel per grid point (no axes): map each value to a colour yourself.
cmap = cgrad(:RdBu)
img = [cmap[clamp((ω[i, j] / ωc + 1) / 2, 0, 1)] for j in N:-1:1, i in 1:N]   # rows = y from the top
save(joinpath(outdir, "A2_pixels.png"), img)
# Finer than the grid: zero-pad the spectrum (exact interpolation of the band-limited field), then map.

# ---------------------------------------------------------------------------------------------------------
# A3. An animation of the snapshots: animate_snapshots (CompReS helper)
# ---------------------------------------------------------------------------------------------------------
# One frame per snapshot, with the spectrum of spectral.nc at the same time beside the field.
animate_snapshots(rundir, joinpath(outdir, "A3_snapshots.mp4"); field = :omega, framerate = 4)

# ---------------------------------------------------------------------------------------------------------
# A4. An animation made by hand: Makie `record` over a list of files
# ---------------------------------------------------------------------------------------------------------
# Keep one colour range for all frames, update an Observable per frame.
obs = Observable(ω); label = Observable("")
fig = Figure(size = (620, 600))
ax = Axis(fig[1, 1]; aspect = DataAspect(), title = label)
hidedecorations!(ax)
heatmap!(ax, obs; colormap = :RdBu, colorrange = (-ωc, ωc))
record(fig, joinpath(outdir, "A4_record.mp4"), snaps; framerate = 4) do path
    w, tt = snapshot_vorticity(path)
    obs[] = w
    label[] = @sprintf("ω, t = %.2f", tt)
end

# ---------------------------------------------------------------------------------------------------------
# B0. Vorticity of the running state, truncated to M² points
# ---------------------------------------------------------------------------------------------------------
# In a diagnostic f(state, problem, ws): state.fields.ux, .uy are the spectral velocities on the device (real-FFT
# layout, (N/2+1) × N), ws.transforms.kx_deriv and .ky_deriv the derivative wavenumbers. The function computes
# ω̂ on the device, copies it to the host, keeps the modes |kx|, |ky| < M/2 and transforms them on M² points
# (brfft, unnormalised: CompReS stores f̂ = (1/N²) Σ f e^{-ik·x}). Truncation keeps the large scales exactly and
# removes the finer ones: M = N/2 still shows the enstrophy range of a well-resolved run.
function vorticity_frame(state, tr, M)
    ûx, ûy = state.fields.ux, state.fields.uy
    ω̂ = Array(im .* (tr.kx_deriv .* ûy .- reshape(tr.ky_deriv, 1, :) .* ûx))
    N = size(ω̂, 2)
    if M < N
        h = M ÷ 2
        c = zeros(eltype(ω̂), h + 1, M)
        c[1:h, 1:h] .= ω̂[1:h, 1:h]
        c[1:h, (M - h + 2):M] .= ω̂[1:h, (N - h + 2):N]
        ω̂ = c
    end
    return Float32.(brfft(ω̂, min(M, N)))
end

# A small live run for part B (same physics as learn_run.jl).
backend = CUDA.functional() ? CUDABackend() : CPU()
grid = Grid(; Lx = 2π, Ly = 2π, Nx = 128, Ny = 128, T = Float32, backend)
model = Incompressible(; ν = 4e-3)
# CompReS.band: Makie also exports a function `band`.
new_forcing() = FixedAmplitudeForcing(grid, CompReS.band(1, 2); amplitude = sqrt(2.9 / 6), τ_r = 2.0, seed = 7)
random_start!(sim) = set_initial_condition!(sim, random_velocity(grid; spectrum = k -> k^4 * exp(-2k^2 / 16),
                                                                 E_kin = 0.1, seed = 2))
M = 64                       # frame resolution
P_frame = 0.05               # frame period = GLOBAL period

# ---------------------------------------------------------------------------------------------------------
# B1. Light frames on disk during the run, movie afterwards
# ---------------------------------------------------------------------------------------------------------
# Each frame: M² Float32 values (1024²: 4 MB). The diagnostic writes the file and returns max|ω|, which goes to
# global.nc as an ordinary diagnostic. Write to a temporary name and rename, so a reader never sees a partial
# file. A diagnostic name is global: register each name once per Julia session.
frame_dir = joinpath(outdir, "B1_run", "frames")
mkpath(frame_dir)
CompReS.register_diagnostic!(:GLOBAL, :omega_frame_max, function (state, problem, ws)
    ωf = vorticity_frame(state, ws.transforms, M)
    path = joinpath(frame_dir, @sprintf("omega_%06d.nc", round(Int, state.t / P_frame)))
    NCDataset(path * ".tmp", "c") do ds
        ds.attrib["t"] = Float64(state.t)
        defVar(ds, "omega", ωf, ("x", "y"))
    end
    mv(path * ".tmp", path; force = true)
    return maximum(abs, ωf)
end)
sim = Simulation(grid, model; forcing = new_forcing(), Δt = 2e-3, outdir = joinpath(outdir, "B1_run"), overwrite = true,
                 outputs = (GLOBAL = Output(; period = P_frame,
                                            diagnostics = [:E_kin, :Z, :omega_frame_max]),))
random_start!(sim)
run!(sim; t_end = 10.0)
frames = sort(filter(endswith(".nc"), readdir(frame_dir; join = true)))
read_frame(path) = NCDataset(ds -> (Array(ds["omega"][:, :]), ds.attrib["t"]), path)
ωlast, _ = read_frame(frames[end])
ωc = quantile_abs(ωlast, 0.995)
obs = Observable(ωlast); label = Observable("")
fig = Figure(size = (620, 600))
ax = Axis(fig[1, 1]; aspect = DataAspect(), title = label)
hidedecorations!(ax)
heatmap!(ax, obs; colormap = :RdBu, colorrange = (-ωc, ωc))
record(fig, joinpath(outdir, "B1_frames.mp4"), frames; framerate = 30) do path
    w, tt = read_frame(path)
    obs[] = w
    label[] = @sprintf("ω, t = %.2f", tt)
end
println("B1: ", length(frames), " frames in ", frame_dir)

# ---------------------------------------------------------------------------------------------------------
# B2. No files: draw each frame into a movie stream during the run
# ---------------------------------------------------------------------------------------------------------
# VideoStream(fig) collects frames; recordframe!(stream) adds the current figure; save(path, stream) writes the
# movie at the end. The colour range must be fixed before the run (here: from the B1 run; otherwise from a short
# test run). With GLMakie, display(fig) also shows the figure live while the run goes on.
obs = Observable(zeros(Float32, M, M)); label = Observable("")
fig = Figure(size = (620, 600))
ax = Axis(fig[1, 1]; aspect = DataAspect(), title = label)
hidedecorations!(ax)
heatmap!(ax, obs; colormap = :RdBu, colorrange = (-ωc, ωc))
stream = VideoStream(fig; framerate = 30)
CompReS.register_diagnostic!(:GLOBAL, :omega_stream_max, function (state, problem, ws)
    ωf = vorticity_frame(state, ws.transforms, M)
    obs[] = ωf
    label[] = @sprintf("ω, t = %.2f (live)", state.t)
    recordframe!(stream)
    return maximum(abs, ωf)
end)
sim = Simulation(grid, model; forcing = new_forcing(), Δt = 2e-3, outdir = joinpath(outdir, "B2_run"), overwrite = true,
                 outputs = (GLOBAL = Output(; period = P_frame, diagnostics = [:E_kin, :omega_stream_max]),))
random_start!(sim)
# display(fig)                 # with GLMakie: a window that shows each frame as the run makes it
run!(sim; t_end = 10.0)
save(joinpath(outdir, "B2_stream.mp4"), stream)
println("figures and movies in ", outdir)
