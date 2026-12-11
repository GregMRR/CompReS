# Learning script for the incompressible model: analyse the saved data of a run (global.nc, spectral.nc,
# snapshots, statistics.nc).
#
#   julia --project=examples/learning_incompressible examples/learning_incompressible/learn_analysis.jl [outdir] [figdir]
#
# outdir: a run directory (default runs/learning/C_statistics, written by learn_run.jl); figdir: where the
# figures go (default <outdir>/learn_figures). Each section shows one way to read and process one file; the
# figures are deliberately plain. Sections 5–8 need a STATISTICS output in medium or heavy mode.
# Set k_f (section 5) to the mean forced wavenumber of your run.

using CompReS
using NCDatasets
using FFTW
using TOML
using Printf
using CairoMakie        # loads the CompReS plotting extension (plot_global, plot_spectrum, ...)

outdir = length(ARGS) >= 1 ? ARGS[1] : joinpath("runs", "learning", "C_statistics")
figdir = length(ARGS) >= 2 ? ARGS[2] : joinpath(outdir, "learn_figures")
mkpath(figdir)
mean(v) = sum(v) / length(v)
mean(f, v) = sum(f, v) / length(v)
mean(A::AbstractMatrix; dims) = sum(A; dims) ./ size(A, dims)
fit_slope(x, y) = (X = log.(x); Y = log.(y); sum((X .- mean(X)) .* (Y .- mean(Y))) / sum(abs2, X .- mean(X)))

# ---------------------------------------------------------------------------------------------------------
# 1. Parameters
# ---------------------------------------------------------------------------------------------------------
# params.toml holds the parameters of the run as nested tables (model, grid, forcing, run). Every .nc file
# has the same table as global attributes (keys joined with _, for example model_ν, run_Δt).
par = TOML.parsefile(joinpath(outdir, "params.toml"))
ν = Float64(par["model"]["ν"]); N = par["grid"]["Nx"]; k_max = par["grid"]["k_max"]
println("run $outdir: N = $N, ν = $ν, forcing = ", par["forcing"]["type"])

# ---------------------------------------------------------------------------------------------------------
# 2. global.nc: time series
# ---------------------------------------------------------------------------------------------------------
# Variables: time, step, and one (time) vector per diagnostic. inj_* are NaN at the first record of each
# run segment. Means over a window, and the enstrophy budget inj_Z ≈ dissS_Z + dissL_Z in a steady state.
g = NCDataset(joinpath(outdir, "global.nc"))
println("global.nc variables: ", keys(g))
t = Float64.(g["time"][:])
E = Float64.(g["E_kin"][:]); Z = Float64.(g["Z"][:])
η = mean(filter(isfinite, Float64.(g["dissS_Z"][:])))      # small-scale enstrophy dissipation = cascade rate
inj = mean(filter(isfinite, Float64.(g["inj_Z"][:])))
close(g)
half = length(t) ÷ 2
@printf("E_kin: first half %.3f, second half %.3f; Z: %.2f, %.2f; inj_Z = %.3f, dissS_Z = η = %.3f\n",
        mean(E[1:half]), mean(E[(half + 1):end]), mean(Z[1:half]), mean(Z[(half + 1):end]), inj, η)
fig = plot_global(outdir; names = [:E_kin, :Z, :dissS_Z])     # the CompReS helper: one panel per diagnostic
save(joinpath(figdir, "global.png"), fig)

# ---------------------------------------------------------------------------------------------------------
# 3. spectral.nc: spectra and fluxes
# ---------------------------------------------------------------------------------------------------------
# Spectra (shell, time) on shell_k; fluxes Pi_* (shell, time) on shell_edge (the flux through |k| = edge).
s = NCDataset(joinpath(outdir, "spectral.nc"))
k = Float64.(s["shell_k"][:]); kedge = Float64.(s["shell_edge"][:])
Ek = vec(mean(Float64.(s["E_kin_inc_k"][:, :]); dims = 2))         # time average
ΠZ = vec(mean(Float64.(s["Pi_Z"][:, :]); dims = 2))
close(s)
k_d = η^(1 / 6) / sqrt(ν)
r = findall(x -> 8 <= x <= k_d / 2, k)
@printf("k_d = %.0f, k_max/k_d = %.2f, slope of E(k) over 8 ≤ k ≤ k_d/2: %.2f (Kraichnan: −3)\n",
        k_d, k_max / k_d, fit_slope(k[r], Ek[r]))
fig = Figure(size = (1000, 400))
ax = Axis(fig[1, 1]; xscale = log10, yscale = log10, xlabel = "k", ylabel = "k³ E(k)")
m = (k .> 0) .& (Ek .> 0); lines!(ax, k[m], k[m] .^ 3 .* Ek[m])
ax = Axis(fig[1, 2]; xscale = log10, xlabel = "k", ylabel = "Π_Z(k) / η")
m = kedge .> 0; lines!(ax, kedge[m], ΠZ[m] ./ η); hlines!(ax, [1.0]; linestyle = :dash, color = :black)
save(joinpath(figdir, "spectrum_flux.png"), fig)
# fig = plot_spectrum(outdir; names = [:E_kin_inc_k, :Z_k], time = 900.0)   # one record, with the CompReS helper

# ---------------------------------------------------------------------------------------------------------
# 4. Snapshots: fields in physical space
# ---------------------------------------------------------------------------------------------------------
# fields/snap_NNNNNN.nc: physical ux, uy (Nx, Ny), t, n. The vorticity comes from an FFT: ω = ∂x uy − ∂y ux.
snaps = sort(filter(endswith(".nc"), readdir(joinpath(outdir, "fields"); join = true)))
ux, uy, ts = NCDataset(snaps[end]) do ds
    Float64.(ds["ux"][:, :]), Float64.(ds["uy"][:, :]), Float64(ds["t"][])
end
kk = fftfreq(N, N)                            # wavenumbers for Lx = 2π
ω = real(ifft(im .* kk .* fft(uy) .- im .* reshape(kk, 1, :) .* fft(ux)))
@printf("snapshot t = %.1f: max|u| = %.2f, ⟨ω²⟩ = %.2f (equals 2Z = %.2f from global.nc)\n", ts,
        maximum(hypot.(ux, uy)), mean(abs2, ω), 2 * Z[end])
save(joinpath(figdir, "vorticity.png"), plot_field(snaps[end]; field = :omega))    # the CompReS helper

isfile(joinpath(outdir, "statistics.nc")) || (println("no statistics.nc: stop here"); exit())

# ---------------------------------------------------------------------------------------------------------
# 5. statistics.nc: what read_statistics gives
# ---------------------------------------------------------------------------------------------------------
# read_statistics(path) normalises the sums: moments = sum / n_samples, PDFs = counts / (total × bin width).
# It reads statistics.nc, statistics_live.nc (during a run: no records) or an offline file.
st = read_statistics(joinpath(outdir, "statistics.nc"))
l = st.l
println("statistics: ", st.n_samples, " samples, mode ", st.mode, ", observables ", keys(st.observables))
dp = st.observables.du_par
println("fields of an observable: ", keys(dp))
#   p_signed, p_abs        orders of ⟨f^p⟩ and ⟨|f|^p⟩
#   signed, abs            moments (order × l)
#   edges, pdf             signed histogram edges and PDF, one vector per l
#   abs_edges, pdf_abs     PDF of |f|
#   hist, under, over      raw counts, under- and overflow per l
#   max                    largest |f| per l
#   records                medium/heavy: per-sample moments (order × l × sample), per direction, max, under/over
S(o, p) = o.signed[findfirst(==(p), o.p_signed), :]           # ⟨f^p⟩(l)
k_f = 1.5                                                     # mean forced wavenumber (band 1–2)
l_d, l_f = 2π / k_d, 2π / k_f
rng = findall(x -> l_d <= x <= l_f / 4, l)                    # enstrophy range in separations
@printf("enstrophy range: %.3f ≤ l ≤ %.3f (%d separations)\n", l[rng[1]], l[rng[end]], length(rng))

# ---------------------------------------------------------------------------------------------------------
# 6. Structure functions, exponents, flatness, third-order law
# ---------------------------------------------------------------------------------------------------------
# S_p(l) ∝ l^ζ_p in the enstrophy range. Self-similar prediction: ζ_p = p for increments, 2p for Gamma.
for (name, o) in pairs(st.observables)
    ζ = [fit_slope(l[rng], S(o, p)[rng]) for p in o.p_signed if iseven(p)]
    println(rpad(name, 8), " ζ_p (even signed p = ", [p for p in o.p_signed if iseven(p)], "): ", round.(ζ; digits = 2))
end
F = S(dp, 4) ./ S(dp, 2) .^ 2                                 # flatness (Gaussian: 3)
println("flatness of du_par in the range: ", round.(F[rng]; digits = 2))
println("⟨du_par³⟩/(η l³) (prediction 1/8 = 0.125): ", round.(S(dp, 3)[rng] ./ (η .* l[rng] .^ 3); digits = 3))

# ---------------------------------------------------------------------------------------------------------
# 7. Errors and convergence from the per-sample records (medium and heavy mode)
# ---------------------------------------------------------------------------------------------------------
# records.moment_signed[i, j, n]: order p_signed[i], separation l[j], sample n. Block means over nb blocks
# longer than a few T_L give the standard error. The running mean shows the convergence.
rec = Float64.(dp.records.moment_signed[findfirst(==(6), dp.p_signed), :, :])
nb = 20; bs = size(rec, 2) ÷ nb
blocks = [vec(sum(rec[:, ((b - 1) * bs + 1):(b * bs)]; dims = 2)) ./ bs for b in 1:nb]
S6 = vec(sum(rec; dims = 2)) ./ size(rec, 2)
err = [sqrt(sum(abs2, [bl[j] for bl in blocks] .- mean([bl[j] for bl in blocks])) / (nb - 1) / nb) for j in eachindex(l)]
println("relative block error of S_6(du_par) in the range: ", round.(100 .* err[rng] ./ S6[rng]; digits = 1), " %")
j = rng[length(rng) ÷ 2 + 1]
running = cumsum(rec[j, :]) ./ (1:size(rec, 2))
fig = Figure(size = (700, 400))
ax = Axis(fig[1, 1]; xlabel = "samples", ylabel = "running S_6 / final", title = @sprintf("du_par, l = %.3f", l[j]))
lines!(ax, 1:length(running), running ./ running[end])
save(joinpath(figdir, "running_S6.png"), fig)
# Isotropy: records.moment_signed_dir holds the moments per direction (x and y) for du_par and du_perp.

# ---------------------------------------------------------------------------------------------------------
# 8. PDFs and the moment integrand x^p P(x)
# ---------------------------------------------------------------------------------------------------------
# A moment is resolved when x^p P(x) falls to 0 inside the histogram range.
fig = Figure(size = (900, 400))
for (c, p) in enumerate((4, 6))
    local ax = Axis(fig[1, c]; xlabel = "x = du_par / σ_l", ylabel = "x^$p P(x)")
    for jj in rng
        e = dp.edges[jj]; xc = (e[1:(end - 1)] .+ e[2:end]) ./ 2; σ = sqrt(S(dp, 2)[jj])
        lines!(ax, xc ./ σ, (xc ./ σ) .^ p .* dp.pdf[jj] .* σ; label = @sprintf("l = %.3f", l[jj]))
    end
    c == 1 && axislegend(ax; labelsize = 9)
end
save(joinpath(figdir, "pdf_moments.png"), fig)
# The CompReS helper draws the same for one separation, with the histogram/direct moment ratio:
save(joinpath(figdir, "plot_statistics_du_par.png"),
     plot_statistics(outdir; observable = :du_par, l = l[j], p = [2, 4, 6], file = "statistics.nc"))

# ---------------------------------------------------------------------------------------------------------
# 9. Other tools (commented)
# ---------------------------------------------------------------------------------------------------------
# Offline statistics from saved snapshots (no rerun needed), for example with other orders or separations:
#   path = gather_statistics(outdir; bins = joinpath(outdir, "bins.toml"), mode = :medium, stride = 1,
#                            t_start = 0.0, device = :cpu, out = "statistics_offline.nc")
#   so = read_statistics(path)
# Bins for a new statistics run from the snapshots of a stationary run:
#   est = estimate_bins(outdir; snapshots = 3, p_max = 8, n_samples = 10_000, kind = :linear)
# Animation of the snapshots with their spectra:
#   animate_snapshots(outdir, joinpath(figdir, "snapshots.mp4"); field = :omega)
println("figures in ", figdir)
