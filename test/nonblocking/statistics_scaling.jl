# Non-blocking check of the increment and circulation statistics (plan statistics.md, check 2): a short forced
# incompressible run with STATISTICS reports S₂(l) and S₃(l) of du_par, the sign of ⟨du_par³⟩ for l above the
# forcing scale (inverse-cascade range), and the local slope of ⟨Gamma²⟩ against l⁴ for l below it
# (enstrophy range, ⟨Gamma²⟩ ∝ l⁴ for a smooth field). The file asserts nothing.
# Run alone: julia --project=test test/nonblocking/statistics_scaling.jl  (CUDA when functional, else CPU).
module StatisticsScalingNonblocking

using Test
using CompReS
using CUDA

const N = 256
const K_F = 32.0                  # centre of the forced band
const T_PRE, T_END = 20.0, 40.0   # preliminary segment (spin-up and bins), then the statistics segment

backend = CUDA.functional() ? CUDABackend() : CPU()
N_run = backend isa CPU ? 128 : N   # the CPU fallback uses a coarser grid
dir = mktempdir()

grid = Grid(; Lx = 2π, Ly = 2π, Nx = N_run, Ny = N_run, T = Float64, backend)
model = Incompressible(; ν = 2e-4 * (N / N_run), large_scale = LargeScaleDissipation(α = 0.1, m = 0))
forcing() = OUForcing(grid, band(K_F - 2, K_F + 2); ε = 1.0, τ_f = 0.05, seed = 7)
Δt = backend isa CPU ? 4e-3 : 2e-3
period = 0.05

# Preliminary segment: spin-up to T_PRE with snapshots for estimate_bins.
pre = Simulation(grid, model; forcing = forcing(), scheme = RK4(), integrating_factor = true, Δt,
                 outputs = (GLOBAL = Output(period = 1.0), FIELDS = Output(period = 2.0)),
                 outdir = joinpath(dir, "pre"))
set_initial_condition!(pre, random_velocity(grid; spectrum = k -> k^4 * exp(-k^2 / 8), E_kin = 0.5, seed = 2))
run!(pre; t_end = T_PRE)
est = estimate_bins(joinpath(dir, "pre"); snapshots = 4, observables = (:du_par, :Gamma), p_max = 6,
                    n_samples = round(Int, (T_END - T_PRE) / period), verbose = false)

# Statistics segment, restarted from the last snapshot of the preliminary segment.
snap = last(sort(filter(f -> endswith(f, ".nc"), readdir(joinpath(dir, "pre", "fields"); join = true))))
sim = Simulation(grid, model; forcing = forcing(), scheme = RK4(), integrating_factor = true, Δt,
                 outputs = (GLOBAL = Output(period = 1.0),
                            STATISTICS = StatisticsOutput(; period, p = (du_par = (signed = 1:6, abs = 1:2),
                                                                         Gamma = (signed = 2:2:6, abs = 1:2)),
                                                          bins = est.path, mode = :medium)),
                 outdir = joinpath(dir, "stat"))
restart!(sim, snap)
run!(sim; t_end = T_END)

@testset "non-blocking: statistics scaling" begin
    r = read_statistics(joinpath(dir, "stat", "statistics.nc"))
    l = r.l
    l_f = 2π / K_F
    dp = r.observables.du_par
    S2 = dp.signed[findfirst(==(2), dp.p_signed), :]
    S3 = dp.signed[findfirst(==(3), dp.p_signed), :]
    println("statistics scaling: N = $N_run, $(r.n_samples) samples, forcing scale 2π/k_f = $(round(l_f; digits = 4))")
    println("      l        S2(du_par)    S3(du_par)   S3/l")
    for i in eachindex(l)
        println(rpad(round(l[i]; sigdigits = 4), 10), rpad(round(S2[i]; sigdigits = 4), 14),
                rpad(round(S3[i]; sigdigits = 4), 14), round(S3[i] / l[i]; sigdigits = 4))
    end
    inverse = findall(>(l_f), l)
    println("inverse-cascade range (l > l_f): ⟨du_par³⟩ > 0 at $(count(>(0), S3[inverse])) of $(length(inverse)) separations")

    G = r.observables.Gamma
    G2 = G.signed[findfirst(==(2), G.p_signed), :]
    enstrophy = findall(<(l_f), l)
    println("enstrophy range (l < l_f): local slope d ln⟨Gamma²⟩ / d ln l (4 for ⟨Gamma²⟩ ∝ l⁴)")
    for (a, b) in zip(enstrophy[1:(end - 1)], enstrophy[2:end])
        println("  l = ", round(l[a]; sigdigits = 3), " .. ", round(l[b]; sigdigits = 3), ": slope ",
                round(log(G2[b] / G2[a]) / log(l[b] / l[a]); sigdigits = 4))
    end
    @test true
end

end
