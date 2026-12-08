# Estimate of the histogram edges of the statistics from a few snapshots (plan statistics.md, section
# Estimating the edges; ADR-0033).

# Number of provisional bins and half width (in provisional bins) of the moving average of the |x| histogram.
const PROVISIONAL_BINS = 4096
const PROVISIONAL_SMOOTHING = 8

estimate_backend(device::Symbol) =
    device === :cpu ? CPU() : throw(ArgumentError("device must be :cpu or a KernelAbstractions backend, got :$device"))
estimate_backend(device::KernelAbstractions.Backend) = device

# The snapshot files of the estimate: the last `snapshots` ones (an integer), or the given paths.
function estimate_snapshots(outdir, snapshots::Integer)
    snapshots >= 1 || throw(ArgumentError("snapshots must be at least 1, not $snapshots"))
    files = snapshot_files(outdir)
    return files[max(1, end - snapshots + 1):end]
end

function estimate_snapshots(outdir, snapshots)
    files = [isfile(s) ? String(s) : joinpath(outdir, "fields", s) for s in snapshots]
    isempty(files) && throw(ArgumentError("the list of snapshots is empty"))
    for f in files
        isfile(f) || throw(ArgumentError("no snapshot $f"))
    end
    return files
end

# Call visit(k, li, f) for each snapshot, observable k, separation index li and direction, with the real
# field f of the observable in sw.buffer.
function each_observable_field(visit, files, fields, sw::StatisticsWorkspace)
    for path in files
        read_velocity!(fields, sw.grid, sw.transforms, sw.buffer, path)
        for (k, slot) in enumerate(sw.observables), (li, m) in enumerate(sw.m), dir in slot.directions
            observable_field!(sw.buffer, slot.obs, fields, m, dir, sw)
            visit(k, li, sw.buffer)
        end
    end
    return nothing
end

# Host slot counts (underflow, bins, overflow) of the field f for the host edges e (Float64), on the device.
function slot_counts!(host, f, e, sw::StatisticsWorkspace{T}) where {T}
    n = length(e)
    eT = T.(e)
    all(k -> eT[k] < eT[k + 1], 1:(n - 1)) || throw(ArgumentError("two estimated edges are equal in $T"))
    device_edges = copyto!(KernelAbstractions.allocate(sw.grid.backend, T, n), eT)
    counts = KernelAbstractions.zeros(sw.grid.backend, Int64, n + 1)
    add_histogram!(counts, f, device_edges, n, sw.grid.backend)
    host .+= Array(counts)
    return host
end

# Position x* of the peak of g(x) = x^p P(|x|) and the bounds (x_lo, x_hi) of the region around it where
# g ≥ g(x*)/2, from the |x| counts c of the provisional bins of width w on [0, x_max]. A moving average over
# 2 PROVISIONAL_SMOOTHING + 1 bins smooths the noise of the sample.
function peak_of_moment_density(c, w, p)
    n = length(c)
    x = [(b - 0.5) * w for b in 1:n]
    g = c .* x .^ p
    h = PROVISIONAL_SMOOTHING
    s = [sum(@view g[max(1, b - h):min(n, b + h)]) / (min(n, b + h) - max(1, b - h) + 1) for b in 1:n]
    b_star = argmax(s)
    half = s[b_star] / 2
    lo = b_star
    while lo > 1 && s[lo - 1] >= half
        lo -= 1
    end
    hi = b_star
    while hi < n && s[hi + 1] >= half
        hi += 1
    end
    return x[b_star], (lo - 1) * w, hi * w
end

"""
    estimate_bins(outdir; snapshots = 3, observables = (:du_par, :du_perp, :Gamma), l = nothing, n_l = 16,
                  p_max, n_samples, B = 2, x_min_factor = 1e-3, bins_per_peak = 20, n_max = 10_000,
                  kind = :linear, out = "bins.toml", device = :cpu, verbose = true) -> NamedTuple

Estimate the histogram edges of the statistics from a few FIELDS snapshots of the run in `outdir`, and
write them to the bins file `joinpath(outdir, out)` ([`write_bins`](@ref)). The keyword `bins` of
[`StatisticsOutput`](@ref), [`StatisticsWorkspace`](@ref) and `gather_statistics` accepts the path of
this file. `out = nothing` writes no file.

- `snapshots`: the number of the last snapshots of `outdir/fields`, or a list of snapshot paths (a name
  without a directory is looked up in `outdir/fields`).
- `observables`, `l`, `n_l`: the observables and the separations, as in [`StatisticsWorkspace`](@ref).
- `p_max`: the largest moment order of the statistics; `n_samples`: the number of statistics samples
  that the run will take (for the report only).
- `kind`: `:linear` for [`LinearBins`](@ref), `:log` for [`LogBins`](@ref).
- `device`: `:cpu` or a KernelAbstractions backend, for the observable fields and the histograms.

For each (observable, separation), the sample is the field of every selected snapshot and every direction.
With `σ` the rms of the sample, the function sets:

- the range `x_max = B \\max|f|` (`B ≥ 1`, so no sample value is outside), and for `:log`
  `x_min = x_{\\min,\\mathrm{factor}}\\,σ`;
- the width: a provisional histogram of `|f|` (4096 linear bins on `[-x_max, x_max]`, smoothed over 17
  bins) gives the peak `x^*` of `|x|^{p_{\\max}} P(|x|)` and the width `Δ` of the region around it where this
  function is at least half its peak value. For `:linear`, the bin width is `Δ/\\mathrm{bins\\_per\\_peak}`
  and `n = 2\\lceil x_{\\max}/w\\rceil` (even, at least 2; `LinearBins(n, x_max)` spans `[-x_max, x_max]`), capped at `n_max`. For `:log`, the bins per
  decade are `\\mathrm{bins\\_per\\_peak}/\\log_{10}(x_{hi}/x_{lo})` for the peak region `[x_{lo}, x_{hi}]`
  (`x_lo ≥ x_min`), and `n` the positive bins of the decades `\\log_{10}(x_{\\max}/x_{\\min})`, capped so that
  the `2n + 1` bins stay at most `n_max`;
- the report: the counts `c_-`, `c_+` of the outermost occupied bins on each side, scaled to `n_samples`
  samples, `c\\,n_{\\mathrm{samples}}/n_{\\mathrm{snapshots}}`. A small value tells that the tail of the
  histogram will not converge.

A field with `max|f| = 0` gets `LinearBins(2, 1)` (or `LogBins(1, 0.5, 1)`) and a warning.

The function returns `(path, bins, l, report)`: the path of the file (or `nothing`), the bins as a
`Dict{Symbol,Vector{StatBins}}`, the separations (`Float64`) and a vector of `NamedTuple`s
`(observable, l, sigma, max_abs, x_peak, peak_width, peak_resolved, n_bins, expected_outer)`, where `peak_width` is `Δ`, with
`expected_outer = (c_-, c_+)`. `peak_resolved` is `false` when the half-peak region reaches the largest
sample value: the sample then does not converge the moment of order `p_max`, and the width of the peak, so
`n`, follows from the smoothing of the provisional histogram. With
`verbose = true`, it prints the report. It throws an `ArgumentError` for `B < 1`, `bins_per_peak < 1`,
`n_max < 2`, an unknown `kind`, and a `x_min ≥ x_max`.
"""
function estimate_bins(outdir; snapshots = 3, observables = keys(default_moments()), l = nothing,
                       n_l::Integer = 16, p_max::Real, n_samples::Integer, B::Real = 2, x_min_factor::Real = 1e-3,
                       bins_per_peak::Real = 20, n_max::Integer = 10_000, kind::Symbol = :linear,
                       out = "bins.toml", device = :cpu, verbose::Bool = true)
    B >= 1 || throw(ArgumentError("B must be at least 1, not $B"))
    bins_per_peak >= 1 || throw(ArgumentError("bins_per_peak must be at least 1, not $bins_per_peak"))
    n_max >= 2 || throw(ArgumentError("n_max must be at least 2, not $n_max"))
    p_max > 0 || throw(ArgumentError("p_max must be positive, not $p_max"))
    kind in (:linear, :log) || throw(ArgumentError("kind must be :linear or :log, not :$kind"))
    files = estimate_snapshots(outdir, snapshots)
    grid = snapshot_grid(first(files); backend = estimate_backend(device))
    T = typeof(grid.Lx)
    names = Symbol.(collect(observables))
    p = NamedTuple{Tuple(names)}(Tuple((signed = [2],) for _ in names))
    placeholder = NamedTuple{Tuple(names)}(Tuple(LinearBins(2, 1.0) for _ in names))
    sw = StatisticsWorkspace(grid; p, l, n_l, bins = placeholder)
    n_obs, n_l_used = length(names), length(sw.m)
    fields = (ux = KernelAbstractions.zeros(grid.backend, Complex{T}, grid.Nx ÷ 2 + 1, grid.Ny),
              uy = KernelAbstractions.zeros(grid.backend, Complex{T}, grid.Nx ÷ 2 + 1, grid.Ny))

    # Pass 1: σ and max|f| per (observable, separation).
    sum_sq, n_points, max_abs = zeros(n_obs, n_l_used), zeros(Int, n_obs, n_l_used), zeros(n_obs, n_l_used)
    each_observable_field(files, fields, sw) do k, li, f
        sum_sq[k, li] += Float64(sum(abs2, f))
        n_points[k, li] += length(f)
        max_abs[k, li] = max(max_abs[k, li], Float64(maximum(abs, f)))
    end
    σ = sqrt.(sum_sq ./ n_points)
    x_max = B .* max_abs

    # Pass 2: provisional histograms on [-x_max, x_max].
    provisional = [zeros(Int64, PROVISIONAL_BINS + 2) for _ in 1:n_obs, _ in 1:n_l_used]
    each_observable_field(files, fields, sw) do k, li, f
        x_max[k, li] > 0 && slot_counts!(provisional[k, li], f, bin_edges(LinearBins(PROVISIONAL_BINS, x_max[k, li])), sw)
    end

    # Edges per (observable, separation).
    bins = Dict(name => Vector{StatBins}(undef, n_l_used) for name in names)
    x_peak = fill(NaN, n_obs, n_l_used)
    peak_width = fill(NaN, n_obs, n_l_used)
    resolved = falses(n_obs, n_l_used)
    for k in 1:n_obs, li in 1:n_l_used
        name = names[k]
        if x_max[k, li] == 0
            @warn "estimate_bins: the field of :$name at l = $(sw.l[li]) is zero in every snapshot; default bins"
            bins[name][li] = kind === :linear ? LinearBins(2, 1.0) : LogBins(1, 0.5, 1.0)
            continue
        end
        h = PROVISIONAL_BINS ÷ 2
        c = provisional[k, li][2:(end - 1)]
        c_abs = [c[h + b] + c[h + 1 - b] for b in 1:h]
        w = x_max[k, li] / h
        x_peak[k, li], x_lo, x_hi = peak_of_moment_density(c_abs, w, Float64(p_max))
        resolved[k, li] = x_hi < max_abs[k, li]
        peak_width[k, li] = x_hi - x_lo
        if kind === :linear
            width = (x_hi - x_lo) / bins_per_peak
            n = 2 * ceil(Int, min(2 * x_max[k, li] / width, n_max) / 2)
            bins[name][li] = LinearBins(clamp(n, 2, 2 * (n_max ÷ 2)), x_max[k, li])
        else
            x_min = x_min_factor * σ[k, li]
            x_min < x_max[k, li] ||
                throw(ArgumentError("x_min = $x_min ≥ x_max = $(x_max[k, li]) for :$name at l = $(sw.l[li]); lower x_min_factor"))
            lo, hi = max(x_lo, x_min), max(x_hi, x_min)
            per_decade = hi > lo ? bins_per_peak / log10(hi / lo) : bins_per_peak
            n = ceil(Int, per_decade * log10(x_max[k, li] / x_min))
            bins[name][li] = LogBins(clamp(n, 1, (n_max - 1) ÷ 2), x_min, x_max[k, li])
        end
    end

    # Pass 3: counts of the final bins, for the report.
    final = [zeros(Int64, bin_count(bins[names[k]][li]) + 2) for k in 1:n_obs, li in 1:n_l_used]
    each_observable_field(files, fields, sw) do k, li, f
        slot_counts!(final[k, li], f, bin_edges(bins[names[k]][li]), sw)
    end
    scale = n_samples / length(files)
    report = map(Iterators.product(1:n_obs, 1:n_l_used)) do (k, li)
        c = final[k, li][2:(end - 1)]
        first_bin, last_bin = findfirst(>(0), c), findlast(>(0), c)
        outer = first_bin === nothing ? (0.0, 0.0) : (c[first_bin] * scale, c[last_bin] * scale)
        (observable = names[k], l = sw.l[li], sigma = σ[k, li], max_abs = max_abs[k, li], x_peak = x_peak[k, li],
         peak_width = peak_width[k, li],
         peak_resolved = resolved[k, li], n_bins = bin_count(bins[names[k]][li]), expected_outer = outer)
    end
    report = vec(permutedims(report))

    path = nothing
    if out !== nothing
        path = joinpath(outdir, out)
        info = Dict{String,Any}("outdir" => abspath(outdir), "snapshots" => basename.(files), "p_max" => p_max,
                                "n_samples" => n_samples, "B" => B, "x_min_factor" => x_min_factor,
                                "bins_per_peak" => bins_per_peak, "n_max" => n_max, "kind" => String(kind))
        entry(r) = Dict{String,Any}("sigma" => r.sigma, "max_abs" => r.max_abs, "x_peak" => r.x_peak,
                                    "peak_resolved" => r.peak_resolved,
                                    "expected_outer" => collect(r.expected_outer))
        table = Dict(name => [entry(r) for r in report if r.observable === name] for name in names)
        write_bins(path, bins; l = sw.l, info, report = table)
    end
    verbose && print_bins_report(stdout, report, length(files), n_samples, path)
    return (path = path, bins = bins, l = copy(sw.l), report = report)
end

function print_bins_report(io, report, n_files, n_samples, path)
    println(io, "estimate_bins: ", n_files, " snapshot(s); expected counts of the outermost occupied bins after ",
            n_samples, " samples")
    println(io, rpad("observable", 12), rpad("l", 12), rpad("sigma", 12), rpad("max|f|", 12), rpad("x_peak", 12),
            rpad("resolved", 10), rpad("bins", 8), "outer counts (-, +)")
    for r in report
        println(io, rpad(r.observable, 12), rpad(round(r.l; sigdigits = 4), 12), rpad(round(r.sigma; sigdigits = 4), 12),
                rpad(round(r.max_abs; sigdigits = 4), 12), rpad(round(r.x_peak; sigdigits = 4), 12), rpad(r.peak_resolved, 10), rpad(r.n_bins, 8),
                round.(r.expected_outer; sigdigits = 3))
    end
    path === nothing || println(io, "wrote ", path)
    return nothing
end
