# Probe: estimate_bins gives bins twice as wide as the docstring claims (bin width = Δ/bins_per_peak).
# Run: julia --project=test design/reviews/src-statistics/r1-E1-binwidth.jl
using CompReS, KernelAbstractions
using CompReS: peak_of_moment_density, PROVISIONAL_BINS
g = Grid(; Lx = 2π, Ly = 2π, Nx = 64, Ny = 64)
dir = mktempdir()
forcing = OUForcing(g, band(3, 5); ε = 1.0, τ_f = 0.2, seed = 3)
sim = Simulation(g, Incompressible(; ν = 0.01); forcing, Δt = 0.002, outdir = dir,
                 outputs = (FIELDS = Output(period = 0.05),))
set_initial_condition!(sim, random_velocity(g; spectrum = k -> k^4 * exp(-k^2 / 8), E_kin = 50, seed = 2))
run!(sim; t_end = 0.2)
bpp, pmax = 20, 4
r = estimate_bins(dir; snapshots = 3, observables = (:du_par,), l = [8 * 2π / 64], p_max = pmax, n_samples = 100,
                  bins_per_peak = bpp, verbose = false)
b = r.bins[:du_par][1]
# recompute Δ = x_hi - x_lo independently (same provisional histogram)
files = CompReS.estimate_snapshots(dir, 3)
sw = StatisticsWorkspace(g; p = (du_par = (signed = [2],),), l = r.l, bins = (du_par = LinearBins(2, 1.0),))
fields = (ux = zeros(ComplexF64, 33, 64), uy = zeros(ComplexF64, 33, 64))
fs = Float64[]
CompReS.each_observable_field(files, fields, sw) do k, li, f; append!(fs, abs.(Array(f))); end
xmax = 2 * maximum(fs); h = PROVISIONAL_BINS ÷ 2; w = xmax / h
c = zeros(Int, h); for x in fs; c[min(h, floor(Int, x / w) + 1)] += 1; end
xp, xlo, xhi = peak_of_moment_density(c, w, Float64(pmax))
spacing = 2 * b.x_max / b.n
println("n = ", b.n, "  x_max = ", b.x_max, "  bin spacing = ", spacing)
println("Δ = ", xhi - xlo, "  claimed width Δ/bpp = ", (xhi - xlo) / bpp)
println("actual bins per peak = ", (xhi - xlo) / spacing, "  (claimed ", bpp, ")")
