# Probe of the round-1 fixes (E1, E2) of src/statistics.
# Run: julia --project=test design/reviews/src-statistics/r2-probe-fixes.jl
using CompReS, KernelAbstractions
using CompReS: peak_of_moment_density, PROVISIONAL_BINS

# E1: independent Δ (the r1 probe), then bins per peak of the new n.
g = Grid(; Lx = 2π, Ly = 2π, Nx = 64, Ny = 64)
dir = mktempdir()
forcing = OUForcing(g, band(3, 5); ε = 1.0, τ_f = 0.2, seed = 3)
sim = Simulation(g, Incompressible(; ν = 0.01); forcing, Δt = 0.002, outdir = dir,
                 outputs = (FIELDS = Output(period = 0.05),))
set_initial_condition!(sim, random_velocity(g; spectrum = k -> k^4 * exp(-k^2 / 8), E_kin = 50, seed = 2))
run!(sim; t_end = 0.2)
for (bpp, pmax) in ((20, 4), (7, 6), (3.5, 2))
    r = estimate_bins(dir; snapshots = 3, observables = (:du_par,), l = [8 * 2π / 64], p_max = pmax, n_samples = 100,
                      bins_per_peak = bpp, n_max = 10^6, verbose = false, out = nothing)
    b = r.bins[:du_par][1]
    files = CompReS.estimate_snapshots(dir, 3)
    sw = StatisticsWorkspace(g; p = (du_par = (signed = [2],),), l = r.l, bins = (du_par = LinearBins(2, 1.0),))
    fields = (ux = zeros(ComplexF64, 33, 64), uy = zeros(ComplexF64, 33, 64))
    fs = Float64[]
    CompReS.each_observable_field(files, fields, sw) do k, li, f; append!(fs, abs.(Array(f))); end
    xmax = 2 * maximum(fs); h = PROVISIONAL_BINS ÷ 2; w = xmax / h
    c = zeros(Int, h); for x in fs; c[min(h, floor(Int, x / w) + 1)] += 1; end
    xp, xlo, xhi = peak_of_moment_density(c, w, Float64(pmax))
    spacing = 2 * b.x_max / b.n
    println("E1 bpp=$bpp p=$pmax: n = $(b.n), Δ(indep) = $(xhi - xlo), report Δ = $(r.report[1].peak_width), ",
            "bins per peak = $((xhi - xlo) / spacing)")
end

# E2: Float32 run, stored edges vs Float32 edges; explicit edges that are not Float32 numbers.
g32 = Grid(; Lx = 2f0π, Ly = 2f0π, Nx = 16, Ny = 16, T = Float32)
e = [-1.0, -0.1 - 1e-12, 0.1 + 1e-12, 1.0]   # ±(0.1 + 1e-12) round to ±Float32(0.1)
bins = (du_par = ExplicitBins(e), du_perp = LinearBins(10, 0.3), Gamma = LinearBins(10, 0.3))
d32 = mktempdir()
sim = Simulation(g32, Incompressible(; ν = 0.01f0); Δt = 0.005f0, outdir = d32,
                 outputs = (STATISTICS = StatisticsOutput(; period = 0.01, l = [2π / 16], bins, mode = :light),))
set_initial_condition!(sim, random_velocity(g32; spectrum = k -> k^4 * exp(-k^2 / 8), E_kin = 50, seed = 2))
run!(sim; t_end = 0.02)
st = read_statistics(joinpath(d32, "statistics.nc"))
println("E2 stored du_par edges      = ", st.observables.du_par.edges[1])
println("E2 Float32-rounded edges    = ", Float64.(Float32.(e)))
println("E2 stored == rounded: ", st.observables.du_par.edges[1] == Float64.(Float32.(e)),
        "   stored == given: ", st.observables.du_par.edges[1] == e)
