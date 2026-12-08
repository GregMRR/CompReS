# Tests of the per-sample core of the increment and circulation statistics (plan statistics.md): observables on
# single Fourier modes and random band-limited fields at N = 16, exact zeros, moments, histograms and validation.
module Statistics_coreTests

using Test
using Random
using KernelAbstractions
using CompReS
using CompReS: phase, phase_minus_one, geometry, moment_orders, bin_slot, add_histogram!, bin_count

# Device copy of a host array.
device(backend, a) = copyto!(KernelAbstractions.allocate(backend, eltype(a), size(a)), a)

spectral_zeros(g, T) = zeros(Complex{T}, g.Nx ÷ 2 + 1, g.Ny)

# Array position of the mode (i, j), i ≥ 0, in the real-FFT layout.
pos(g, i, j) = (i + 1, j < 0 ? g.Ny + j + 1 : j + 1)

# A velocity mode: component `comp` (:x or :y) equal to A cos(kx x + ky y + φ), with integer wavenumber indices.
struct Mode
    comp::Symbol
    A::Float64
    i::Int
    j::Int
    φ::Float64
end

# Spectral fields (ux, uy) on the device of the sum of the modes; each mode is set in spectral space, so the
# fields carry no roundoff in other modes.
function spectral_fields(g::Grid{T}, modes) where {T}
    h = (x = spectral_zeros(g, T), y = spectral_zeros(g, T))
    for md in modes
        c = md.A / 2 * cis(md.φ)
        i, j = md.i < 0 || (md.i == 0 && md.j < 0) ? (-md.i, -md.j) : (md.i, md.j)
        c = (i, j) == (md.i, md.j) ? c : conj(c)
        a = h[md.comp]
        a[pos(g, i, j)...] += c
        i == 0 && j != 0 && (a[pos(g, 0, -j)...] += conj(c))
    end
    return (ux = enforce_hermitian!(device(g.backend, h.x), g), uy = enforce_hermitian!(device(g.backend, h.y), g))
end

wavenumbers(g, md) = (2π * md.i / Float64(g.Lx), 2π * md.j / Float64(g.Ly))

# Velocity component `comp` of the modes at (x, y).
function velocity(g, modes, comp, x, y)
    s = 0.0
    for md in modes
        md.comp === comp || continue
        kx, ky = wavenumbers(g, md)
        s += md.A * cos(kx * x + ky * y + md.φ)
    end
    return s
end

# ∫_0^l u_comp(x + s ê, y) ds or ∫_0^l u_comp(x, y + s ê) ds (axis :x or :y) of the modes, in closed form.
function line_integral(g, modes, comp, x, y, l, axis)
    s = 0.0
    for md in modes
        md.comp === comp || continue
        kx, ky = wavenumbers(g, md)
        c0 = kx * x + ky * y + md.φ
        α = axis === :x ? kx : ky
        s += md.A * (α == 0 ? l * cos(c0) : (sin(α * l + c0) - sin(c0)) / α)
    end
    return s
end

# Analytic value of each observable at (x, y) for the separation l.
function analytic(g, modes, name, dir, x, y, l)
    u(c, x, y) = velocity(g, modes, c, x, y)
    if name === :du_par
        return dir === :x ? u(:x, x + l, y) - u(:x, x, y) : u(:y, x, y + l) - u(:y, x, y)
    elseif name === :du_perp
        return dir === :x ? u(:y, x + l, y) - u(:y, x, y) : -(u(:x, x, y + l) - u(:x, x, y))
    else
        L(c, x, y, axis) = line_integral(g, modes, c, x, y, l, axis)
        return L(:x, x, y, :x) + L(:y, x + l, y, :y) - L(:x, x, y + l, :x) - L(:y, x, y, :y)
    end
end

const NAMES = (du_par = ParallelIncrement(), du_perp = TransverseIncrement(), Gamma = Circulation())

grid_points(g) = (0:(g.Nx - 1)) .* (Float64(g.Lx) / g.Nx), (0:(g.Ny - 1)) .* (Float64(g.Ly) / g.Ny)

# Bins on [-3, 3] for every observable, for tests that do not look at the histograms.
wide_bins(names = keys(NAMES)) = NamedTuple{Tuple(names)}(Tuple(LinearBins(4, 3.0) for _ in names))

# Random spectral velocity with every retained mode set, Hermitian and truncated.
function random_fields(g::Grid{T}, seed) where {T}
    rng = MersenneTwister(seed)
    keep = Array(g.truncation)
    f() = truncate!(enforce_hermitian!(device(g.backend, keep .* randn(rng, Complex{T}, size(keep)) ./ 10), g), g)
    return (ux = f(), uy = f())
end

# Shift u_x(x + l) along x: a linear observable defined in the test, for the extension interface.
struct ShiftX <: StatObservable end
CompReS.directions(::ShiftX) = (:x,)
CompReS.multipliers(::ShiftX, i, j, m, grid, ::Val{:x}) =
    (phase(typeof(grid.Lx), i, m, grid.Nx), zero(Complex{typeof(grid.Lx)}))

function run_tests(backend)
    @testset "statistics core" begin
        @testset "Float32 edges are stored as the kernels use them" begin
            g = Grid(; Lx = 2π, Ly = 2π, Nx = 16, Ny = 16, T = Float32, backend)
            e = [-0.3, -0.1, 0.0, 0.1, 0.3]
            sw = StatisticsWorkspace(g; p = (du_par = (signed = [2],),), l = [2π / 16],
                                     bins = (du_par = ExplicitBins(e),))
            acc = StatisticsAccumulator(sw)
            @test acc[:du_par].edges[1] == Float64.(Float32.(e))
            @test acc[:du_par].edges[1] != e
        end

        @testset "phase and multipliers" begin
            g = Grid(; Lx = 2π, Ly = 2π, Nx = 16, Ny = 16, backend)
            geom = geometry(g)
            for T in (Float64, Float32), i in -8:8, m in 1:8
                @test phase(T, i, m, 16) ≈ cispi(2 * i * m / 16) atol = 4 * eps(T)
                @test phase_minus_one(T, i, m, 16) ≈ cispi(2 * i * m / 16) - 1 atol = 4 * eps(T)
                @test phase(T, -i, m, 16) == conj(phase(T, i, m, 16))
                @test phase_minus_one(T, -i, m, 16) == conj(phase_minus_one(T, i, m, 16))
            end
            # k·l ∈ 2πℤ gives exactly zero multipliers.
            for (i, m) in ((4, 4), (8, 2), (2, 8), (0, 3))
                @test all(iszero, multipliers(ParallelIncrement(), i, 3, m, geom, Val(:x)))
                @test all(iszero, multipliers(TransverseIncrement(), i, 3, m, geom, Val(:x)))
                @test all(iszero, multipliers(ParallelIncrement(), 3, i, m, geom, Val(:y)))
                @test all(iszero, multipliers(Circulation(), i, i, m, geom, Val(:none)))
            end
            @test directions(ParallelIncrement()) == (:x, :y)
            @test directions(Circulation()) == (:none,)
        end

        @testset "single modes against analytic values" begin
            g = Grid(; Lx = 2π, Ly = 2π, Nx = 16, Ny = 16, backend)
            modes = [Mode(:x, 1.3, 2, 1, 0.4), Mode(:x, 0.7, 0, 2, -1.1), Mode(:y, 0.9, 1, -3, 2.0),
                     Mode(:y, 0.5, 3, 0, 0.3)]
            u = spectral_fields(g, modes)
            sw = StatisticsWorkspace(g; bins = wide_bins())
            xs, ys = grid_points(g)
            for m in (1, 3, 8), (name, obs) in pairs(NAMES), dir in directions(obs)
                f = Array(observable_field!(sw.buffer, obs, u, m, dir, sw))
                l = m * 2π / 16
                expected = [analytic(g, modes, name, dir, x, y, l) for x in xs, y in ys]
                @test f ≈ expected atol = 1e-12
            end
        end

        @testset "integer l against direct subtraction; Hermitian product" begin
            g = Grid(; Lx = 2π, Ly = 2π, Nx = 16, Ny = 16, backend)
            u = random_fields(g, 7)
            tr = Transforms(g)
            ux = Array(to_physical!(KernelAbstractions.zeros(backend, Float64, 16, 16), u.ux, tr))
            uy = Array(to_physical!(KernelAbstractions.zeros(backend, Float64, 16, 16), u.uy, tr))
            sw = StatisticsWorkspace(g; bins = wide_bins())
            shift(a, m, dim) = circshift(a, dim == 1 ? (-m, 0) : (0, -m))
            expected = Dict((:du_par, :x) => m -> shift(ux, m, 1) - ux, (:du_par, :y) => m -> shift(uy, m, 2) - uy,
                            (:du_perp, :x) => m -> shift(uy, m, 1) - uy, (:du_perp, :y) => m -> ux - shift(ux, m, 2))
            for m in sw.m, ((name, dir), ref) in expected
                f = Array(observable_field!(sw.buffer, NAMES[name], u, m, dir, sw))
                @test f ≈ ref(m) atol = 1e-13
                # Hermitian symmetry on the kx = 0 column and zero Nyquist modes of the product.
                s = Array(sw.scratch)
                @test all(r -> s[1, r] == conj(s[1, 16 + 2 - r]), 2:8)
                @test imag(s[1, 1]) == 0
                @test all(iszero, s[end, :]) && all(iszero, s[:, 9])
            end
            # The extension interface: a registered linear observable defined outside the package.
            register_observable!(:shift_x, ShiftX())
            @test CompReS.observable(:shift_x) === ShiftX()
            for m in (1, 5)
                @test Array(observable_field!(sw.buffer, ShiftX(), u, m, :x, sw)) ≈ shift(ux, m, 1) atol = 1e-13
            end
        end

        @testset "Gamma against ∫∫ω and a direct loop sum" begin
            g = Grid(; Lx = 2π, Ly = 2π, Nx = 16, Ny = 16, backend)
            u = random_fields(g, 11)
            hx, hy = Array(u.ux), Array(u.uy)
            sw = StatisticsWorkspace(g; bins = wide_bins())
            xs, ys = grid_points(g)
            # Stored modes with their half-plane weight (1 on the kx = 0 column, 2 elsewhere).
            stored = [(c, r, c - 1, r - 1 < 8 ? r - 1 : r - 17) for c in 1:9, r in 1:16]
            weight(c) = c == 1 ? 1 : 2
            A(k, l) = k == 0 ? complex(l) : (cis(k * l) - 1) / (im * k)
            # Velocity at a point by the direct Fourier sum.
            vel(h, x, y) = sum(weight(c) * real(h[c, r] * cis(i * x + j * y)) for (c, r, i, j) in stored)
            # Composite Simpson rule on 2n intervals of ∫_0^l g(s) ds.
            simpson(gf, l, n) = (h = l / 2n; h / 3 * sum((s == 0 || s == 2n ? 1 : iseven(s) ? 2 : 4) * gf(s * h) for s in 0:2n))
            for m in (1, 3)
                l = m * 2π / 16
                f = Array(observable_field!(sw.buffer, Circulation(), u, m, :none, sw))
                # Stokes: Γ = ∫∫ω dA = Σ_k ω̂ e^{ik·x} A(kx) A(ky), with ω̂ = i(kx ûy − ky ûx).
                ωint(x, y) = sum(weight(c) * real(im * (i * hy[c, r] - j * hx[c, r]) * cis(i * x + j * y) * A(i, l) * A(j, l))
                                 for (c, r, i, j) in stored)
                @test f ≈ [ωint(x, y) for x in xs, y in ys] atol = 1e-12
                # Loop sum: Simpson quadrature of u·dℓ along the four edges, counter-clockwise.
                for (ix, iy) in ((1, 1), (4, 9), (16, 3), (11, 16))
                    x, y = xs[ix], ys[iy]
                    loop = simpson(s -> vel(hx, x + s, y), l, 100) + simpson(s -> vel(hy, x + l, y + s), l, 100) -
                           simpson(s -> vel(hx, x + s, y + l), l, 100) - simpson(s -> vel(hy, x, y + s), l, 100)
                    @test f[ix, iy] ≈ loop atol = 1e-8
                end
            end
        end

        @testset "exact zeros and the zero branch" begin
            for T in (Float64, Float32)
                g = Grid(; Lx = 2π, Ly = 2π, Nx = 16, Ny = 16, T, backend)
                # A single mode kx = 4 at l = 4Δx and 8Δx: the field is exactly zero.
                u = spectral_fields(g, [Mode(:x, 1.0, 4, 2, 0.3)])
                sw = StatisticsWorkspace(g; bins = wide_bins())
                for m in (4, 8)
                    @test all(iszero, Array(observable_field!(sw.buffer, ParallelIncrement(), u, m, :x, sw)))
                end
                # Laminar Kolmogorov u = sin(2y) x̂: du_par is zero in both directions, so σ == 0 exactly.
                k = kolmogorov(g; A = 1, n = 2)
                sw = StatisticsWorkspace(g; p = (du_par = (signed = 1:3, abs = [0.5, 2]), du_perp = (signed = 1:2,)),
                                         bins = (du_par = LinearBins(4, 2.0), du_perp = LinearBins(4, 2.0)))
                acc = StatisticsAccumulator(sw)
                sample_statistics!(acc, k.ux, k.uy, sw)
                a = acc[:du_par]
                @test all(iszero, a.sigma)
                @test all(iszero, a.moment_signed) && all(iszero, a.moment_abs) && all(iszero, a.max_sample)
                # Every point of both directions counts in the bin [0, 1) that holds 0.
                @test all(a.hist_sample[3, :] .== 2 * 256) && sum(a.hist_sample) == 2 * 256 * length(sw.m)
                @test all(iszero, a.under) && all(iszero, a.over)
                # du_perp along y is -(u_x(y + l) − u_x(y)), nonzero except at l = Ly/2 · integer of the period.
                b = acc[:du_perp]
                @test all(iszero, b.sigma[:, 1])
                @test all(>(0), b.sigma[sw.m .!= 8, 2])
                @test b.sigma[sw.m .== 8, 2] == [0]
                @test a.sum_signed == a.moment_signed && acc.n_samples == 1
            end
        end

        @testset "Float32 Gamma in a small box" begin
            L = 1e-6
            g = Grid(; Lx = L, Ly = L, Nx = 16, Ny = 16, T = Float32, backend)
            # u = √2 sin(k y) x̂, k = 2π/L, so U_rms = 1; Γ = l √2 (sin(k y) − sin(k(y + l))).
            k = kolmogorov(g; A = sqrt(2), n = 1)
            orders = (signed = 1:6, abs = [0.5, 1, 2, 3, 4])
            sw = StatisticsWorkspace(g; p = (Gamma = orders,), bins = (Gamma = LinearBins(2, 1e-7),))
            acc = StatisticsAccumulator(sw)
            sample_statistics!(acc, k.ux, k.uy, sw)
            a = acc[:Gamma]
            Lf = Float64(g.Lx)
            ys = (0:15) .* (Lf / 16)
            for (li, m) in enumerate(sw.m)
                l = m * Lf / 16
                Γ = [l * sqrt(2) * (sin(2π * y / Lf) - sin(2π * (y + l) / Lf)) for y in ys]
                σ = sqrt(sum(abs2, Γ) / 16)
                m == 1 && @test σ < 1e-7
                @test a.sigma[li, 1] ≈ σ rtol = 1e-3
                for (q, p) in enumerate(orders.signed)
                    ref = sum(Γ .^ p) / 16
                    @test abs(a.moment_signed[q, li] - ref) <= 1e-3 * max(abs(ref), σ^p)
                end
                for (q, p) in enumerate(orders.abs)
                    ref = sum(abs.(Γ) .^ p) / 16
                    @test a.moment_abs[q, li] ≈ ref rtol = 1e-3
                    @test a.moment_abs[q, li] > 0
                end
            end
        end

        @testset "moments, histograms and pooling of a known field" begin
            # u = (cos x, 2 cos 2y) at l = 2Δx = π/4: du_par along x and along y have different distributions.
            g = Grid(; Lx = 2π, Ly = 2π, Nx = 16, Ny = 16, backend)
            u = spectral_fields(g, [Mode(:x, 1.0, 1, 0, 0.0), Mode(:y, 2.0, 0, 2, 0.0)])
            xs, ys = grid_points(g)
            l = π / 4
            vx = [cos(x + l) - cos(x) for x in xs, y in ys]
            vy = [2cos(2(y + l)) - 2cos(2y) for x in xs, y in ys]
            values = vcat(vec(vx), vec(vy))
            # Edges at the midpoints between consecutive distinct |values|, mirrored around 0.
            pos_values = sort!(unique!(round.(filter(>(1e-9), abs.(values)); digits = 9)))
            pos_edges = vcat(pos_values[1] / 2, (pos_values[1:(end - 1)] .+ pos_values[2:end]) ./ 2, pos_values[end] + 1)
            edges = vcat(-reverse(pos_edges), pos_edges)
            narrow = [-1.0, -0.5, 0.5, 1.0]
            signed, absolute = [1, 2, 3, 4], [0.5, 1.0, 3.0]
            sw = StatisticsWorkspace(g; p = (du_par = (signed = signed, abs = absolute),), l = [l / 2, l],
                                     bins = (du_par = [ExplicitBins(narrow), ExplicitBins(edges)],))
            @test sw.m == [1, 2]
            acc = StatisticsAccumulator(sw)
            sample_statistics!(acc, u.ux, u.uy, sw)
            a = acc[:du_par]
            mean(v) = sum(v) / length(v)
            for (q, p) in enumerate(signed)
                @test a.moment_signed_dir[q, 2, 1] ≈ mean(vx .^ p) atol = 1e-12
                @test a.moment_signed_dir[q, 2, 2] ≈ mean(vy .^ p) atol = 1e-12
                @test a.moment_signed[q, 2] ≈ (mean(vx .^ p) + mean(vy .^ p)) / 2 atol = 1e-12
            end
            # |f|^0.5 of the roundoff values ~1e-16 where vy = 0 analytically contributes ~1e-8 per point.
            for (q, p) in enumerate(absolute)
                @test a.moment_abs[q, 2] ≈ (mean(abs.(vx) .^ p) + mean(abs.(vy) .^ p)) / 2 atol = 1e-7 rtol = 1e-12
            end
            # Histogram: the counts of both directions in one histogram, by the left-closed rule.
            expected = zeros(Int, length(edges) - 1)
            for v in values
                expected[searchsortedlast(edges, v)] += 1
            end
            @test a.hist_sample[1:length(expected), 2] == expected
            @test sum(a.hist_sample[:, 2]) == 2 * 256 && a.under_sample[2] == 0 && a.over_sample[2] == 0
            @test a.max_sample[2] ≈ maximum(abs, values) rtol = 1e-12
            # |f| histogram from the symmetric signed one: P(|f|) = P(f) + P(−f).
            # Bin P = length(pos_edges) is the central bin; bins P + b and P - b mirror each other.
            P = length(pos_edges)
            folded = [expected[P + b] + expected[P - b] for b in 1:(P - 1)]
            abs_counts = [count(v -> pos_edges[b] <= abs(v) < pos_edges[b + 1], values) for b in 1:(P - 1)]
            @test folded == abs_counts
            # Under- and overflow of the narrow bins at l = Δx.
            v1 = vcat(vec([cos(x + l / 2) - cos(x) for x in xs, y in ys]), vec([2cos(2(y + l / 2)) - 2cos(2y) for x in xs, y in ys]))
            @test a.under_sample[1] == count(<(-1), v1) && a.over_sample[1] == count(>(1), v1)
            @test a.under_sample[1] > 0
            @test sum(a.hist_sample[:, 1]) + a.under_sample[1] + a.over_sample[1] == 2 * 256
            # A second sample doubles the running sums and counts.
            first = (copy(a.sum_signed), copy(a.hist))
            sample_statistics!(acc, u.ux, u.uy, sw)
            @test acc.n_samples == 2
            @test a.sum_signed == 2 .* first[1] && a.hist == 2 .* first[2]
            @test a.max == a.max_sample
        end

        @testset "fused reductions against a Float64 host reference" begin
            # The reference takes each field to the host and sums in Float64. The counts agree exactly, because
            # both bin the same values of type T; the moments agree to roundoff, measured against
            # max(σ^p, ⟨|f|^p⟩). Gamma has more slots than the local histogram (global atomic adds).
            p = (signed = 1:6, abs = [0.5, 1, 1.5, 2, 3, 4, 5, 6, 8])
            for T in (Float64, Float32), N in (16, 32)
                g = Grid(; Lx = 2π, Ly = 2π, Nx = N, Ny = N, T, backend)
                u = random_fields(g, 7)
                bins = (du_par = LinearBins(40, 0.2), du_perp = LinearBins(4, 0.05),
                        Gamma = LinearBins(2 * CompReS.STAT_LOCAL_SLOTS, 1.0))
                sw = StatisticsWorkspace(g; p = (du_par = p, du_perp = p, Gamma = p), n_l = 4, bins)
                acc = StatisticsAccumulator(sw)
                sample_statistics!(acc, u.ux, u.uy, sw)
                tol = T === Float64 ? 1e-12 : 1e-5
                for (k, slot) in enumerate(sw.observables)
                    a = acc.observables[k]
                    for (li, m) in enumerate(sw.m)
                        e = T.(slot.edges[li])
                        counts = zeros(Int, length(e) + 1)
                        f_max = zero(T)
                        for (d, dir) in enumerate(slot.directions)
                            f = Array(observable_field!(sw.buffer, slot.obs, u, m, dir, sw))
                            x = Float64.(f)
                            σ = sqrt(sum(abs2, x) / length(x))
                            @test a.sigma[li, d] ≈ σ rtol = 10 * eps(T)
                            for (q, pq) in enumerate(p.signed)
                                ref = sum(x .^ pq) / length(x)
                                scale = max(σ^pq, sum(abs.(x) .^ pq) / length(x))
                                @test abs(a.moment_signed_dir[q, li, d] - ref) <= tol * scale
                            end
                            for (q, pq) in enumerate(p.abs)
                                ref = sum(abs.(x) .^ pq) / length(x)
                                @test abs(a.moment_abs_dir[q, li, d] - ref) <= tol * max(σ^pq, ref)
                            end
                            foreach(v -> counts[bin_slot(v, e, length(e))] += 1, f)
                            f_max = max(f_max, maximum(abs, f))
                        end
                        @test a.max_sample[li] == f_max
                        @test a.under_sample[li] == counts[1] && a.over_sample[li] == counts[end]
                        @test a.hist_sample[1:(length(e) - 1), li] == counts[2:(end - 1)]
                    end
                end
                # On the CPU, the sample uses the threaded loop; the kernels must give the same sums and counts.
                if backend isa CPU
                    slot = sw.observables[1]
                    f = observable_field!(sw.buffer, slot.obs, u, sw.m[2], :y, sw)
                    fill!(sw.counts, 0)
                    CompReS.field_sigma!(sw, f, 1, backend)
                    CompReS.field_moments!(sw, f, 1, 1, slot.device_edges[2], length(slot.edges[2]),
                                           slot.orders_signed, slot.orders_abs, backend)
                    threaded = (copy(sw.stats[:, 1]), copy(sw.counts[:, 1]))
                    fill!(sw.counts, 0)
                    CompReS.field_sigma_kernel!(sw, f, 1, backend)
                    CompReS.field_moments_kernel!(sw, f, 1, 1, slot.device_edges[2], length(slot.edges[2]),
                                                  slot.orders_signed, slot.orders_abs, backend)
                    KernelAbstractions.synchronize(backend)
                    @test sw.stats[:, 1] ≈ threaded[1] rtol = 100 * eps(T)
                    @test sw.counts[:, 1] == threaded[2]
                end
            end
        end

        @testset "bins and the histogram kernel" begin
            @test bin_edges(LinearBins(4, 2)) == [-2, -1, 0, 1, 2]
            @test bin_edges(LogBins(2, 0.1, 10)) ≈ [-10, -1, -0.1, 0.1, 1, 10]
            @test bin_count(LogBins(2, 0.1, 10)) == 5
            e = [-2.0, -1.0, 0.0, 1.0, 2.0]
            slots = Dict(-3.0 => 1, -2.0 => 2, -1.5 => 2, -1.0 => 3, 0.0 => 4, -0.0 => 4, 1.9 => 5, 2.0 => 5, 2.1 => 6)
            for (x, s) in slots
                @test bin_slot(x, e, 5) == s
            end
            # The device kernel with many equal values (atomic adds).
            xs = repeat(collect(keys(slots)), 100)
            counts = KernelAbstractions.zeros(backend, Int64, 6)
            add_histogram!(counts, device(backend, xs), device(backend, e), 5, backend)
            @test Array(counts) == [100, 200, 100, 200, 200, 100]
        end

        @testset "separations" begin
            g = Grid(; Lx = 2π, Ly = 2π, Nx = 16, Ny = 16, backend)
            @test separations(g) == 1:8
            @test separations(g; n_l = 4) == [1, 2, 4, 8]
            @test separations(g; l = [π / 4, π / 8, π / 4]) == [1, 2]
            @test separations(Grid(; Lx = 4π, Ly = 2π, Nx = 32, Ny = 16, backend); n_l = 4) == [1, 2, 4, 8]
            for bad in ([0.1], [0.0], [-π / 8], [9π / 8], Float64[])
                @test_throws ArgumentError separations(g; l = bad)
            end
            @test_throws ArgumentError separations(g; n_l = 1)
        end

        @testset "validation" begin
            g = Grid(; Lx = 2π, Ly = 2π, Nx = 16, Ny = 16, backend)
            for p in ((du_par = (signed = [2.5],),), (du_par = (signed = [0],),), (du_par = (signed = [-1],),),
                      (du_par = (abs = [0],),), (du_par = (abs = [-1.0],),), (du_par = (abs = [Inf],),),
                      (u_rms = (signed = 1:2,),), (du_par = (odd = 1:2,),), (du_par = (signed = [2, 2],),), NamedTuple())
                @test_throws ArgumentError moment_orders(p)
            end
            o = moment_orders((Gamma = (signed = 2:2:6, abs = [0.5, 1]), du_par = (abs = 1:2,)))
            @test first.(o) == [:Gamma, :du_par]
            @test o[1].second.signed == [2, 4, 6] && o[2].second.signed == Int[] && o[2].second.abs == [1.0, 2.0]
            @test_throws ArgumentError LinearBins(3, 1.0)
            @test_throws ArgumentError LinearBins(4, 0.0)
            @test_throws ArgumentError LogBins(4, 1.0, 0.5)
            @test_throws ArgumentError ExplicitBins([-1.0, 0.0, 2.0])
            @test_throws ArgumentError ExplicitBins([1.0, 0.0, -1.0])
            @test_throws ArgumentError ExplicitBins([1.0])
            @test_throws ArgumentError StatisticsWorkspace(g)
            @test_throws ArgumentError StatisticsWorkspace(g; bins = (du_par = LinearBins(4, 1.0),))
            @test_throws ArgumentError StatisticsWorkspace(g; p = (du_par = (signed = 1:2,),), n_l = 4,
                                                           bins = (du_par = [LinearBins(4, 1.0)],))
            # Edges that are distinct in Float64 and equal in Float32.
            g32 = Grid(; Lx = 2π, Ly = 2π, Nx = 16, Ny = 16, T = Float32, backend)
            @test_throws ArgumentError StatisticsWorkspace(g32; p = (du_par = (signed = 1:2,),),
                                                           bins = (du_par = ExplicitBins([-1 - 1e-12, -1, 1, 1 + 1e-12]),))
            @test_logs (:warn,) StatisticsWorkspace(g32; p = (du_par = (signed = 1:14,),),
                                                    bins = (du_par = LinearBins(4, 1.0),))
            sw = StatisticsWorkspace(g; p = (du_par = (signed = 1:2,),), bins = [:du_par => LinearBins(4, 1.0)])
            @test length(sw.observables) == 1
        end
    end
end

end
