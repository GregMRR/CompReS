# Non-blocking check of the increment and circulation statistics in the direct enstrophy cascade (plan
# statistics.md, check 2). A forced incompressible run with large-scale forcing and hypoviscosity reports, over
# the enstrophy range between the dissipation scale and the forcing scale:
# - the slope of E(k) (k⁻³ up to a log correction) and the enstrophy flux Pi_Z(k)/η;
# - the slope of S₂(l) of du_par (l² for a smooth field, up to a log correction);
# - the local slope of ⟨Gamma²⟩ (l⁴ for a smooth field);
# - S₃(l) of du_par against η l³/8 (Lindborg 1999, Bernard 1999: positive in the enstrophy range);
# - the flatness S₄/S₂² of du_par.
# The file asserts nothing. It is also the worked example of docs/src/statistics.md ("Example: the enstrophy
# cascade"): the CUDA run writes the figure docs/src/assets/enstrophy_cascade.png.
# Run alone: julia --project=test test/nonblocking/statistics_scaling.jl  (CUDA when functional, else CPU).
# On CUDA: N = 1024, Float32, about 8 min on an RTX 5070. The CPU fallback (N = 256, Float64, shorter run) has
# almost no enstrophy range; it only shows that the script runs.
module StatisticsScalingNonblocking

using Test
using CompReS
using CUDA
using NCDatasets
using Printf
import CairoMakie as CM

const FULL = CUDA.functional()
backend = FULL ? CUDABackend() : CPU()

# Grid and float type. Float32 runs about 10 times faster than Float64 on the RTX 5070 (ADR-0006).
const N = FULL ? 1024 : 256
const T = FULL ? Float32 : Float64
# Forcing: OU forcing on the band 5 ≤ |k| ≤ 7 (k_f ≈ 6), energy injection rate ε, enstrophy injection η ≈ ε k_f².
const K_BAND = (5, 7)
const ε = 1.0
const τ_f = 0.02
# Small-scale dissipation: k_d = η^{1/6} ν^{-1/2} ≈ 170 for N = 1024, below k_max = N/3 ≈ 341.
const ν = 1e-4 * (1024 / N)^2
# Large-scale dissipation: hypoviscosity m = 1, rate α/k². It removes the inverse-cascade energy at k ≈ 1-2 and
# takes little enstrophy (k² times less at the forcing scale); linear friction takes 2αZ at all scales.
const α, m = 0.5, 1
# Time step (CFL number about 0.5), preliminary segment (spin-up and bins), statistics segment and period.
const Δt = 2.5e-4 * (1024 / N)
const T_PRE = 15.0
const T_END = FULL ? 115.0 : 35.0
const PERIOD = 0.1

dir = mktempdir()
grid = Grid(; Lx = 2π, Ly = 2π, Nx = N, Ny = N, T, backend)
model = Incompressible(; ν, large_scale = LargeScaleDissipation(; α, m))
forcing() = OUForcing(grid, band(K_BAND...); ε, τ_f, seed = 7)
moments = (du_par = (signed = 1:6, abs = 1:2), Gamma = (signed = 2:2:6, abs = 1:2))

wall = time()
# Preliminary segment: spin-up to T_PRE with three snapshots for estimate_bins.
pre = Simulation(grid, model; forcing = forcing(), scheme = RK4(), integrating_factor = true, Δt,
                 outputs = (GLOBAL = Output(period = 0.5), FIELDS = Output(period = 2.5)),
                 outdir = joinpath(dir, "pre"))
set_initial_condition!(pre, random_velocity(grid; spectrum = k -> k^4 * exp(-k^2 / 32), E_kin = 0.1, seed = 2))
run!(pre; t_end = T_PRE)
est = estimate_bins(joinpath(dir, "pre"); snapshots = 3, observables = keys(moments), p_max = 6,
                    n_samples = round(Int, (T_END - T_PRE) / PERIOD), verbose = false)

# Statistics segment, restarted from the last snapshot of the preliminary segment.
snap = last(sort(filter(f -> endswith(f, ".nc"), readdir(joinpath(dir, "pre", "fields"); join = true))))
sim = Simulation(grid, model; forcing = forcing(), scheme = RK4(), integrating_factor = true, Δt,
                 outputs = (GLOBAL = Output(period = 0.5), SPECTRAL = Output(period = 1.0),
                            STATISTICS = StatisticsOutput(; period = PERIOD, p = moments, bins = est.path,
                                                          mode = :medium)),
                 outdir = joinpath(dir, "stat"))
restart!(sim, snap)
run!(sim; t_end = T_END)
wall = time() - wall

# Least-squares slope of log y against log x over the points with lo ≤ x ≤ hi.
function fit_slope(x, y, lo, hi)
    i = findall(v -> lo <= v <= hi, x)
    X, Y = log.(x[i]), log.(y[i])
    return sum((X .- mean(X)) .* (Y .- mean(Y))) / sum(abs2, X .- mean(X))
end
mean(v) = sum(v) / length(v)

# Standard error of the time mean of the per-sample values v, from the means of `n_blocks` blocks.
function block_error(v; n_blocks = 20)
    b = length(v) ÷ n_blocks
    means = [mean(v[((j - 1) * b + 1):(j * b)]) for j in 1:n_blocks]
    return sqrt(sum(abs2, means .- mean(means)) / (n_blocks - 1) / n_blocks)
end

@testset "non-blocking: statistics in the enstrophy cascade" begin
    # Steady state: means of E_kin and Z over the two halves of the statistics segment.
    g = NCDataset(joinpath(dir, "stat", "global.nc")) do ds
        (t = Array(ds["time"][:]), E = Array(ds["E_kin"][:]), Z = Array(ds["Z"][:]), η = Array(ds["dissS_Z"][:]),
         inj = Array(ds["inj_Z"][:]), dL = Array(ds["dissL_Z"][:]))
    end
    half = length(g.t) ÷ 2
    η = mean(g.η)
    k_f = (K_BAND[1] + K_BAND[2]) / 2
    k_d = η^(1 / 6) / sqrt(ν)
    l_f, l_d = 2π / k_f, 2π / k_d
    println("enstrophy cascade: N = $N, $T, ν = $ν, hypoviscosity α = $α, m = $m, Δt = $Δt, wall time ",
            round(wall / 60; digits = 1), " min")
    @printf("steady state: E_kin %.3f / %.3f, Z %.2f / %.2f (means of the two halves of t = %g..%g)\n",
            mean(g.E[1:half]), mean(g.E[(half + 1):end]), mean(g.Z[1:half]), mean(g.Z[(half + 1):end]),
            T_PRE, T_END)
    @printf("enstrophy budget: injection %.2f, small-scale dissipation η = %.2f, large-scale dissipation %.2f\n",
            mean(filter(isfinite, g.inj)), η, mean(filter(isfinite, g.dL)))
    @printf("scales: k_f = %.1f, k_d = η^(1/6) ν^(-1/2) = %.0f, k_max = %.0f; l_f = 2π/k_f = %.3f, l_d = 2π/k_d = %.4f\n",
            k_f, k_d, grid.k_max, l_f, l_d)

    # Spectrum and enstrophy flux, time means over the statistics segment.
    s = NCDataset(joinpath(dir, "stat", "spectral.nc")) do ds
        (k = Array(ds["shell_k"][2:end]), E = vec(mean.(eachrow(Array(ds["E_kin_inc_k"][2:end, :])))),
         Pi = vec(mean.(eachrow(Array(ds["Pi_Z"][2:end, :])))))
    end
    k_lo, k_hi = 2k_f, k_d / 2
    slope_E = fit_slope(s.k, s.E, k_lo, k_hi)
    @printf("E(k): slope %.2f over %.0f ≤ k ≤ %.0f (-3 up to a log correction)\n", slope_E, k_lo, k_hi)
    println("   k       E(k)        k³E(k)     Pi_Z(k)/η")
    for kk in (2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)
        i = findfirst(>=(kk), s.k)
        (i === nothing || s.k[i] > grid.k_max) && continue
        @printf("%6.1f  %.3e  %.3e  %6.3f\n", s.k[i], s.E[i], s.k[i]^3 * s.E[i], s.Pi[i] / η)
    end

    # Statistics.
    r = read_statistics(joinpath(dir, "stat", "statistics.nc"))
    l = r.l
    dp, G = r.observables.du_par, r.observables.Gamma
    S(p) = dp.signed[findfirst(==(p), dp.p_signed), :]
    S2, S3, S4 = S(2), S(3), S(4)
    G2 = G.signed[findfirst(==(2), G.p_signed), :]
    S3_rec = dp.records.moment_signed[findfirst(==(3), dp.p_signed), :, :]
    S3_err = [block_error(S3_rec[i, :]) for i in eachindex(l)]
    l_lo, l_hi = l_d, l_f / 4
    slope_S2 = fit_slope(l, S2, l_lo, l_hi)
    slope_G2 = fit_slope(l, G2, l_lo, l_hi)
    println("statistics: $(r.n_samples) samples, period $PERIOD")
    @printf("enstrophy range %.4f ≤ l ≤ %.3f: slope of S2 %.2f (2), slope of ⟨Gamma²⟩ %.2f (4)\n",
            l_lo, l_hi, slope_S2, slope_G2)
    println("      l     S2        local slope S2  ⟨Gamma²⟩ slope  S3 ± 2 err           S3/(η l³/8)  S4/S2²")
    for i in eachindex(l)
        j = i == lastindex(l) ? i - 1 : i
        sl(y) = log(y[j + 1] / y[j]) / log(l[j + 1] / l[j])
        @printf("%8.4f  %.3e  %6.2f          %6.2f          %+.3e ± %.1e  %7.3f      %.2f%s\n", l[i], S2[i],
                sl(S2), sl(G2), S3[i], 2S3_err[i], S3[i] / (η * l[i]^3 / 8), S4[i] / S2[i]^2,
                l_lo <= l[i] <= l_hi ? "  *" : "")
    end
    println("(* enstrophy range; local slopes between l and the next separation)")

    # Figure: E(k), S₂ and ⟨Gamma²⟩, S₃ against η l³/8, with reference slopes over the enstrophy range.
    fig = CM.Figure(; size = (1200, 380))
    ax1 = CM.Axis(fig[1, 1]; xscale = log10, yscale = log10, xlabel = "k", ylabel = "E(k)",
                  title = "energy spectrum")
    keep = findall(i -> s.k[i] <= grid.k_max && s.E[i] > 0, eachindex(s.k))
    CM.lines!(ax1, s.k[keep], s.E[keep]; label = "E(k)")
    kr = range(k_lo, k_hi; length = 2)
    i0 = findfirst(>=(k_lo), s.k)
    CM.lines!(ax1, kr, 3 .* s.E[i0] .* (kr ./ s.k[i0]) .^ -3; linestyle = :dash, color = :black, label = "k⁻³")
    CM.vlines!(ax1, [k_f, k_d]; color = :gray, linestyle = :dot)
    CM.axislegend(ax1; position = :lb)
    ax2 = CM.Axis(fig[1, 2]; xscale = log10, yscale = log10, xlabel = "l", title = "S₂ and ⟨Γ²⟩")
    CM.scatterlines!(ax2, l, S2; label = "S₂ (du_par)")
    CM.scatterlines!(ax2, l, G2; label = "⟨Γ²⟩")
    lr = range(l_lo, l_hi; length = 2)
    i1 = findfirst(>=(l_lo), l)
    CM.lines!(ax2, lr, 0.3 .* S2[i1] .* (lr ./ l[i1]) .^ 2; linestyle = :dash, color = :black, label = "l²")
    CM.lines!(ax2, lr, 0.3 .* G2[i1] .* (lr ./ l[i1]) .^ 4; linestyle = :dashdot, color = :black, label = "l⁴")
    CM.vlines!(ax2, [l_d, l_f]; color = :gray, linestyle = :dot)
    CM.axislegend(ax2; position = :rb)
    ax3 = CM.Axis(fig[1, 3]; xscale = log10, xlabel = "l", ylabel = "S₃ / (η l³/8)", title = "third moment")
    CM.scatterlines!(ax3, l, S3 ./ (η .* l .^ 3 ./ 8))
    CM.errorbars!(ax3, l, S3 ./ (η .* l .^ 3 ./ 8), 2 .* S3_err ./ (η .* l .^ 3 ./ 8))
    CM.hlines!(ax3, [0, 1]; color = :black, linestyle = :dash)
    CM.vlines!(ax3, [l_d, l_f]; color = :gray, linestyle = :dot)
    CM.ylims!(ax3, -1, 2)
    path = FULL ? joinpath(@__DIR__, "..", "..", "docs", "src", "assets", "enstrophy_cascade.png") :
           joinpath(dir, "enstrophy_cascade.png")
    CM.save(path, fig)
    println("figure: ", normpath(path))
    @test true
end

end
