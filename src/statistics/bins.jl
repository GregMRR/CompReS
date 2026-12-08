# Histogram bins of the statistics and the device histogram kernel (plan statistics.md, Histograms).

"""
    StatBins

Supertype of the histogram bins of one (observable, separation). Every subtype gives sorted edges
`x_0 < x_1 < … < x_n`, symmetric around 0 (`x_k = -x_{n-k}`), through [`bin_edges`](@ref).

Bins are left-closed, `[x_{k-1}, x_k)`; the last bin is closed, `[x_{n-1}, x_n]`. A value below `x_0`
counts as underflow; a value above `x_n` counts as overflow. The symmetry gives the histogram of `|f|`
from the signed one: `P(|f|) = P(f) + P(-f)`.
"""
abstract type StatBins end

"""
    LinearBins(n, x_max) <: StatBins

`n` equal bins on `[-x_max, x_max]`, with the edges `x_k = x_{\\max}(k - n/2)/(n/2)`, `k = 0, …, n`.
`n` must be even, so 0 is an edge and the bin `[0, 2x_{\\max}/n)` holds 0. The constructor throws an
`ArgumentError` for an odd or non-positive `n` and for a `x_max` that is not finite and positive.
"""
struct LinearBins <: StatBins
    n::Int
    x_max::Float64
    function LinearBins(n::Integer, x_max::Real)
        (n >= 2 && iseven(n)) || throw(ArgumentError("LinearBins needs an even n ≥ 2, not $n"))
        (isfinite(x_max) && x_max > 0) || throw(ArgumentError("LinearBins needs a finite x_max > 0, not $x_max"))
        return new(Int(n), Float64(x_max))
    end
end

"""
    LogBins(n, x_min, x_max) <: StatBins

`n` log-spaced bins of `|f|` on `[x_min, x_max]`, mirrored around 0, plus one central bin
`[-x_min, x_min)` that holds 0: `2n + 1` bins in all. The positive edges are
`x_min (x_max/x_min)^{k/n}`, `k = 0, …, n`. The constructor throws an `ArgumentError` unless `n ≥ 1` and
`0 < x_min < x_max < ∞`.
"""
struct LogBins <: StatBins
    n::Int
    x_min::Float64
    x_max::Float64
    function LogBins(n::Integer, x_min::Real, x_max::Real)
        n >= 1 || throw(ArgumentError("LogBins needs n ≥ 1, not $n"))
        (0 < x_min < x_max && isfinite(x_max)) ||
            throw(ArgumentError("LogBins needs 0 < x_min < x_max < ∞, not x_min = $x_min, x_max = $x_max"))
        return new(Int(n), Float64(x_min), Float64(x_max))
    end
end

"""
    ExplicitBins(edges) <: StatBins

Bins with the given `edges`. The constructor throws an `ArgumentError` unless the edges are finite, at
least two, strictly increasing and symmetric around 0 (`edges[k] == -edges[end + 1 - k]` exactly).
Tests place the edges between known values, so no value lies within roundoff of an edge.
"""
struct ExplicitBins <: StatBins
    edges::Vector{Float64}
    function ExplicitBins(edges::AbstractVector{<:Real})
        e = Float64.(collect(edges))
        length(e) >= 2 || throw(ArgumentError("ExplicitBins needs at least two edges"))
        all(isfinite, e) || throw(ArgumentError("ExplicitBins needs finite edges"))
        all(k -> e[k] < e[k + 1], 1:(length(e) - 1)) ||
            throw(ArgumentError("ExplicitBins needs strictly increasing edges"))
        all(k -> e[k] == -e[end + 1 - k], eachindex(e)) ||
            throw(ArgumentError("ExplicitBins needs edges symmetric around 0"))
        return new(e)
    end
end

"""
    bin_edges(bins::StatBins) -> Vector{Float64}

The sorted edges `x_0, …, x_n` of `bins`, symmetric around 0.
"""
function bin_edges end

function bin_edges(b::LinearBins)
    h = b.n ÷ 2
    return [b.x_max * (k - h) / h for k in 0:b.n]
end

function bin_edges(b::LogBins)
    positive = [b.x_min * (b.x_max / b.x_min)^(k / b.n) for k in 0:b.n]
    positive[end] = b.x_max
    return vcat(-reverse(positive), positive)
end

bin_edges(b::ExplicitBins) = copy(b.edges)

"""
    bin_count(bins::StatBins) -> Int

The number of bins `n` of `bins`, one less than the number of edges.
"""
bin_count(b::StatBins) = length(bin_edges(b)) - 1

# Slot of the value x in the count vector of the edges e[1:n]: 1 for underflow, k + 1 for the bin
# [e[k], e[k + 1]) (the last bin closed), n + 1 for overflow. The search is a binary search.
@inline function bin_slot(x, e, n)
    @inbounds begin
        x < e[1] && return 1
        x > e[n] && return n + 1
        x == e[n] && return n
        lo, hi = 1, n          # invariant: e[lo] ≤ x < e[hi]
        while hi - lo > 1
            mid = (lo + hi) >>> 1
            if x < e[mid]
                hi = mid
            else
                lo = mid
            end
        end
        return lo + 1
    end
end

@kernel function histogram_kernel!(counts, @Const(f), @Const(edges), n)
    I = @index(Global)
    @inbounds s = bin_slot(f[I], edges, n)
    KernelAbstractions.@atomic counts[s] += one(eltype(counts))
end

# Add the slot counts of the real field f, for the first n entries of the device edges, to the device
# vector counts (Int64; underflow in slot 1, overflow in slot n + 1). The kernel uses atomic adds.
function add_histogram!(counts, f, edges, n, backend)
    histogram_kernel!(backend)(counts, f, edges, n; ndrange = length(f))
    return counts
end

# --- Bins files (TOML) -----------------------------------------------------------------------------------

# TOML table of one StatBins, with the separation l.
bins_entry(b::LinearBins, l) = Dict{String,Any}("l" => l, "kind" => "linear", "n" => b.n, "x_max" => b.x_max)
bins_entry(b::LogBins, l) =
    Dict{String,Any}("l" => l, "kind" => "log", "n" => b.n, "x_min" => b.x_min, "x_max" => b.x_max)
bins_entry(b::ExplicitBins, l) = Dict{String,Any}("l" => l, "kind" => "explicit", "edges" => copy(b.edges))

# The StatBins of one TOML table of a bins file.
function bins_from_entry(e, path, name)
    kind = get(e, "kind", "")
    try
        kind == "linear" && return LinearBins(e["n"], e["x_max"])
        kind == "log" && return LogBins(e["n"], e["x_min"], e["x_max"])
        kind == "explicit" && return ExplicitBins(e["edges"])
    catch err
        err isa KeyError && throw(ArgumentError("the bins file $path lacks the key $(err.key) in an entry of :$name"))
        rethrow()
    end
    throw(ArgumentError("the bins file $path has the bins kind \"$kind\" for :$name; expected linear, log or explicit"))
end

"""
    write_bins(path, bins; l, info = Dict(), report = nothing) -> path

Write the histogram edges `bins` to the TOML file `path`, in the form that [`read_bins`](@ref) reads and
that the keyword `bins` of [`StatisticsWorkspace`](@ref) and [`StatisticsOutput`](@ref) accepts as a path.
`bins` maps each observable name to a vector of [`StatBins`](@ref), one per separation of `l` (the
separations as lengths, `Float64`). `info` is a table of extra values; the file stores it under `[info]`
and the reader ignores it. `report`, when given, is a table `observable => vector of tables` (one per
separation) that the file adds to the entries; the reader ignores it too.

Layout: one array of tables `[[bins.<obs>]]` per observable, one table per separation, with the keys
`l`, `kind` (`"linear"`, `"log"` or `"explicit"`) and `n`, `x_max` (linear), `n`, `x_min`, `x_max` (log)
or `edges` (explicit).
"""
function write_bins(path, bins; l, info = Dict{String,Any}(), report = nothing)
    table = Dict{String,Any}()
    for (name, bs) in pairs(bins)
        length(bs) == length(l) ||
            throw(ArgumentError("the bins of :$name have $(length(bs)) entries for $(length(l)) separations"))
        entries = [bins_entry(b, Float64(lv)) for (b, lv) in zip(bs, l)]
        report === nothing || foreach((e, r) -> merge!(e, r), entries, report[name])
        table[String(name)] = entries
    end
    open(path, "w") do io
        println(io, "# Histogram edges of the increment and circulation statistics (CompReS.write_bins).")
        TOML.print(io, Dict{String,Any}("info" => Dict{String,Any}(info), "bins" => table); sorted = true)
    end
    return path
end

"""
    read_bins(path) -> (bins, l)

Read the bins file `path` of [`write_bins`](@ref) or [`estimate_bins`](@ref). `bins` is a
`Dict{Symbol,Vector{StatBins}}`, one entry per separation; `l` is a `Dict{Symbol,Vector{Float64}}` of the
separations of the entries. The function throws an `ArgumentError` for a missing file, a file without a
`[bins]` table, and an entry with an unknown kind or a missing key.
"""
function read_bins(path)
    isfile(path) || throw(ArgumentError("no bins file $path"))
    data = TOML.parsefile(path)
    haskey(data, "bins") || throw(ArgumentError("the bins file $path has no [bins] table"))
    bins = Dict{Symbol,Vector{StatBins}}()
    ls = Dict{Symbol,Vector{Float64}}()
    for (name, entries) in data["bins"]
        bins[Symbol(name)] = StatBins[bins_from_entry(e, path, name) for e in entries]
        ls[Symbol(name)] = Float64[e["l"] for e in entries]
    end
    return (bins = bins, l = ls)
end
