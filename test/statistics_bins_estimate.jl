# Tests of the bins files and of estimate_bins (plan statistics.md, section Estimating the edges; ADR-0033):
# the TOML round trip into StatisticsWorkspace and StatisticsOutput, symmetric even linear edges,
# x_max = B max|f|, the cap n_max, the log-bins form and the report, on the snapshots of a short N = 16 run.
module Statistics_bins_estimateTests

using Test
using KernelAbstractions
using CompReS

const SPECTRUM = k -> k^4 * exp(-k^2 / 8)
const L = [2π / 16, 4π / 16, 8π / 16]

# A forced N = 16 run with three snapshots (t = 0, 0.05, 0.1).
function snapshot_run(backend, outdir; T = Float64)
    g = Grid(; Lx = 2π, Ly = 2π, Nx = 16, Ny = 16, T, backend)
    forcing = OUForcing(g, band(2, 4); ε = 1.0, τ_f = 0.2, seed = 3)
    sim = Simulation(g, Incompressible(; ν = 0.01); forcing, Δt = 0.005, outdir,
                     outputs = (FIELDS = Output(period = 0.05),))
    set_initial_condition!(sim, random_velocity(g; spectrum = SPECTRUM, E_kin = 50, seed = 2))
    run!(sim; t_end = 0.1)
    return g
end

snapshot_paths(outdir) = sort!(filter(endswith(".nc"), readdir(joinpath(outdir, "fields"); join = true)))

# max|f| and σ of each observable and separation over the snapshots, computed directly with the core.
function direct_values(g, outdir, names)
    p = NamedTuple{Tuple(names)}(Tuple((signed = [2],) for _ in names))
    b = NamedTuple{Tuple(names)}(Tuple(LinearBins(2, 1.0) for _ in names))
    sw = StatisticsWorkspace(g; p, l = L, bins = b)
    T = typeof(g.Lx)
    fields = (ux = KernelAbstractions.zeros(g.backend, Complex{T}, 9, 16),
              uy = KernelAbstractions.zeros(g.backend, Complex{T}, 9, 16))
    mx = Dict(name => zeros(length(L)) for name in names)
    sq = Dict(name => zeros(length(L)) for name in names)
    npts = Dict(name => zeros(length(L)) for name in names)
    for path in snapshot_paths(outdir)
        read_velocity!(fields, g, sw.transforms, sw.buffer, path)
        for name in names, (li, m) in enumerate(sw.m), dir in directions(CompReS.observable(name))
            observable_field!(sw.buffer, CompReS.observable(name), fields, m, dir, sw)
            f = Array(sw.buffer)
            mx[name][li] = max(mx[name][li], maximum(abs, f))
            sq[name][li] += sum(abs2, f)
            npts[name][li] += length(f)
        end
    end
    return mx, Dict(name => sqrt.(sq[name] ./ npts[name]) for name in names)
end

symmetric(e) = e == -reverse(e)

function run_tests(backend)
    @testset "bins files and estimate_bins" begin
        @testset "write_bins and read_bins round trip" begin
            mktempdir() do dir
                path = joinpath(dir, "b.toml")
                bins = Dict(:du_par => [LinearBins(8, 3.0), LogBins(4, 0.01, 2.0)],
                            :Gamma => [ExplicitBins([-2.0, -0.5, 0.5, 2.0]), LinearBins(2, 1.5)])
                write_bins(path, bins; l = [0.5, 1.0], info = Dict("note" => "test"))
                r = read_bins(path)
                @test Set(keys(r.bins)) == Set([:du_par, :Gamma])
                for name in keys(bins)
                    @test map(bin_edges, r.bins[name]) == map(bin_edges, bins[name])
                    @test r.l[name] == [0.5, 1.0]
                end
                @test_throws ArgumentError read_bins(joinpath(dir, "missing.toml"))
                write(joinpath(dir, "bad.toml"), "[[bins.du_par]]\nl = 0.5\nkind = \"cubic\"\n")
                @test_throws ArgumentError read_bins(joinpath(dir, "bad.toml"))
                @test_throws ArgumentError write_bins(path, bins; l = [0.5])
            end
        end

        mktempdir() do outdir
            g = snapshot_run(backend, outdir)
            names = [:du_par, :du_perp, :Gamma]
            mx, σ = direct_values(g, outdir, names)

            @testset "linear bins: x_max = B max|f|, even, symmetric, TOML round trip" begin
                r = estimate_bins(outdir; snapshots = 3, l = L, p_max = 6, n_samples = 100, B = 2, device = backend,
                                  verbose = false)
                @test r.path == joinpath(outdir, "bins.toml") && isfile(r.path)
                @test r.l ≈ L
                file = read_bins(r.path)
                for name in names
                    @test length(r.bins[name]) == length(L)
                    for (li, b) in enumerate(r.bins[name])
                        @test b isa LinearBins && iseven(b.n) && 2 <= b.n <= 10_000
                        @test b.x_max ≈ 2 * mx[name][li] rtol = 1e-12
                        @test symmetric(bin_edges(b))
                    end
                    @test map(bin_edges, file.bins[name]) == map(bin_edges, r.bins[name])
                end
                @test length(r.report) == 3 * length(L)
                @test all(x -> x.expected_outer[1] > 0 && x.expected_outer[2] > 0, r.report)
                @test all(x -> 0 < x.x_peak <= x.max_abs * 2, r.report)
                @test [x.sigma for x in r.report if x.observable === :Gamma] ≈ σ[:Gamma] rtol = 1e-10
                # The expected outer counts scale with n_samples.
                r2 = estimate_bins(outdir; snapshots = 3, l = L, p_max = 6, n_samples = 200, out = nothing,
                                   device = backend, verbose = false)
                @test r2.path === nothing
                @test all(((a, b),) -> all(b.expected_outer .≈ 2 .* a.expected_outer), zip(r.report, r2.report))

                # The path form of the keyword bins.
                sw = StatisticsWorkspace(g; l = L, bins = r.path)
                @test sw.observables[1].edges == bin_edges.(r.bins[:du_par])
                @test_throws ArgumentError StatisticsWorkspace(g; l = L[1:2], bins = r.path)
                @test_throws ArgumentError StatisticsWorkspace(g; n_l = 4, bins = r.path)
                @test_throws ArgumentError StatisticsOutput(; period = 0.1, bins = joinpath(outdir, "none.toml"))
                s = StatisticsOutput(; period = 0.05, l = L, bins = relpath(r.path), mode = :light)
                @test isabspath(s.bins)
                mktempdir() do rundir
                    gg = Grid(; Lx = 2π, Ly = 2π, Nx = 16, Ny = 16, backend)
                    sim = Simulation(gg, Incompressible(; ν = 0.01); Δt = 0.005, outdir = rundir,
                                     outputs = (STATISTICS = s,))
                    set_initial_condition!(sim, random_velocity(gg; spectrum = SPECTRUM, E_kin = 50, seed = 2))
                    run!(sim; t_end = 0.1)
                    st = read_statistics(joinpath(rundir, "statistics.nc"))
                    @test st.n_samples == 2
                    @test st.observables.Gamma.edges == bin_edges.(r.bins[:Gamma])
                end
            end

            @testset "the cap n_max and one snapshot by name" begin
                r = estimate_bins(outdir; snapshots = ["snap_000002.nc"], observables = (:du_par,), l = L, p_max = 4,
                                  n_samples = 10, bins_per_peak = 1e6, n_max = 11, out = "capped.toml",
                                  device = backend, verbose = false)
                @test keys(r.bins) == Set([:du_par])
                @test all(b -> b.n == 10, r.bins[:du_par])
                @test read_bins(joinpath(outdir, "capped.toml")).bins[:du_par][1].n == 10
            end

            @testset "linear bin width resolves the peak with bins_per_peak bins" begin
                r = estimate_bins(outdir; l = L, p_max = 4, n_samples = 10, bins_per_peak = 20, n_max = 10^6,
                                  out = "width.toml", device = backend, verbose = false)
                for e in r.report
                    b = r.bins[e.observable][findfirst(==(e.l), r.l)]
                    w = e.peak_width / 20
                    @test b.n == 2 * ceil(Int, b.x_max / w)
                    @test 2 * b.x_max / b.n <= w
                end
            end

            @testset "peak and half width of x^p P(|x|) for a Gaussian" begin
                # Exact |x| counts of a unit Gaussian on the provisional bins; the peak of x^p exp(-x²/2) lies
                # at √p, and its half-maximum points follow from bisection.
                mass(a, b) = sum(exp(-((a + (j - 0.5) * (b - a) / 16)^2) / 2) for j in 1:16) * (b - a) / 16 / sqrt(2π)
                function bisect(f, a, b)
                    for _ in 1:200
                        m = (a + b) / 2
                        sign(f(m)) == sign(f(a)) ? (a = m) : (b = m)
                    end
                    return (a + b) / 2
                end
                for p in (2.0, 4.0, 6.0, 8.0)
                    h = CompReS.PROVISIONAL_BINS ÷ 2
                    w = 8.0 / h
                    c = [2e12 * mass((b - 1) * w, b * w) for b in 1:h]
                    x_star, x_lo, x_hi = CompReS.peak_of_moment_density(c, w, p)
                    g(x) = x^p * exp(-x^2 / 2)
                    half = g(sqrt(p)) / 2
                    Δ = bisect(x -> g(x) - half, sqrt(p), 50.0) - bisect(x -> g(x) - half, 1e-9, sqrt(p))
                    @test x_star ≈ sqrt(p) rtol = 0.01
                    @test x_hi - x_lo ≈ Δ rtol = 0.01
                end
            end

            @testset "log bins" begin
                r = estimate_bins(outdir; l = L, p_max = 6, n_samples = 10, kind = :log, x_min_factor = 1e-2,
                                  n_max = 101, out = "log.toml", device = backend, verbose = false)
                for name in names, (li, b) in enumerate(r.bins[name])
                    @test b isa LogBins && 2b.n + 1 <= 101
                    @test b.x_min ≈ 1e-2 * σ[name][li] rtol = 1e-10
                    @test b.x_max ≈ 2 * mx[name][li] rtol = 1e-12
                    @test symmetric(bin_edges(b))
                end
                @test map(bin_edges, read_bins(joinpath(outdir, "log.toml")).bins[:Gamma]) == map(bin_edges, r.bins[:Gamma])
            end

            @testset "argument checks" begin
                @test_throws ArgumentError estimate_bins(outdir; p_max = 6, n_samples = 1, B = 0.5, out = nothing)
                @test_throws ArgumentError estimate_bins(outdir; p_max = 6, n_samples = 1, kind = :cubic, out = nothing)
                @test_throws ArgumentError estimate_bins(outdir; p_max = 6, n_samples = 1, snapshots = 0, out = nothing)
                @test_throws ArgumentError estimate_bins(outdir; p_max = 6, n_samples = 1, snapshots = ["none.nc"],
                                                         out = nothing)
                @test_throws ArgumentError estimate_bins(outdir; p_max = 6, n_samples = 1, kind = :log,
                                                         x_min_factor = 1e3, out = nothing, verbose = false)
            end
        end
    end
end

end
