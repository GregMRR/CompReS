# Per-sample core of the increment and circulation statistics: separations, moment orders, the
# statistics workspace, the accumulator and sample_statistics! (plan statistics.md, ADR-0033).

"""
    default_moments() -> NamedTuple

The default `p` table of the statistics: all three registered observables, with the signed orders
`1:6` and the absolute orders `1:8`:

```julia
(du_par = (signed = 1:6, abs = 1:8), du_perp = (signed = 1:6, abs = 1:8), Gamma = (signed = 1:6, abs = 1:8))
```
"""
default_moments() = (du_par = (signed = 1:6, abs = 1:8), du_perp = (signed = 1:6, abs = 1:8),
                     Gamma = (signed = 1:6, abs = 1:8))

"""
    moment_orders(p) -> Vector{Pair{Symbol,NamedTuple}}

Check the `p` table and return, per selected observable in the order of `p`, the pair
`name => (signed = Vector{Int}, abs = Vector{Float64})`. `p` maps an observable name to a table with
the kinds `signed` and `abs` (a `NamedTuple` or a `Dict`). An absent kind gives an empty list; an absent
observable is not computed.

- A signed order is an integer `p ≥ 1`, for the moment `\\langle f^p\\rangle`.
- An absolute order is a finite real `p > 0`, for the moment `\\langle |f|^p\\rangle`; `|f|^p` is not
  finite where `f = 0` for `p ≤ 0`.

The function throws an `ArgumentError` for an unknown observable or kind, a non-integer or non-positive
signed order, a non-positive absolute order, an empty table and a repeated order.
"""
function moment_orders(p)
    orders = Pair{Symbol,NamedTuple{(:signed, :abs),Tuple{Vector{Int},Vector{Float64}}}}[]
    for (name, kinds) in pairs(p)
        name = Symbol(name)
        observable(name)
        signed, absolute = Int[], Float64[]
        for (kind, values) in pairs(kinds)
            kind = Symbol(kind)
            if kind === :signed
                for v in values
                    (v isa Real && isinteger(v) && v >= 1) ||
                        throw(ArgumentError("signed order of $name must be an integer ≥ 1, not $v"))
                    push!(signed, Int(v))
                end
            elseif kind === :abs
                for v in values
                    (v isa Real && isfinite(v) && v > 0) ||
                        throw(ArgumentError("absolute order of $name must be a finite real > 0, not $v"))
                    push!(absolute, Float64(v))
                end
            else
                throw(ArgumentError("moment kind of $name must be :signed or :abs, not :$kind"))
            end
        end
        (allunique(signed) && allunique(absolute)) || throw(ArgumentError("repeated moment order of $name"))
        push!(orders, name => (signed = signed, abs = absolute))
    end
    isempty(orders) && throw(ArgumentError("the p table selects no observable"))
    return orders
end

"""
    separations(grid::Grid; n_l = 16, l = nothing) -> Vector{Int}

The separations of the statistics as integer multiples `m` of the grid spacing, `l = m Δx`, sorted and
without duplicates.

Without `l`, the values are `m_n = \\mathrm{round}(r^n)`, `n = 0, …, n_l - 1`, with
`r = (l_{\\max}/Δx)^{1/(n_l - 1)}` and `l_{\\max} = \\min(L_x, L_y)/2`: a log-spaced list from `Δx` to
`l_max`. The rounding can merge values at small `l`, so the list can hold fewer than `n_l` values.

The keyword `l` gives the separations as lengths instead. Each value must be an integer multiple of `Δx`
(to `10^{-6}Δx`) in `(0, l_max]`.

The function throws an `ArgumentError` for `n_l < 2` and for an invalid value of `l`.
"""
function separations(grid::Grid; n_l::Integer = 16, l = nothing)
    m_max = min(grid.Nx, grid.Ny) ÷ 2
    if l === nothing
        n_l >= 2 || throw(ArgumentError("n_l must be at least 2, not $n_l"))
        r = Float64(m_max)^(1 / (n_l - 1))
        return unique!([clamp(round(Int, r^n), 1, m_max) for n in 0:(n_l - 1)])
    end
    Δx = Float64(grid.Lx) / grid.Nx
    ms = Int[]
    for v in l
        q = Float64(v) / Δx
        (isfinite(q) && abs(q - round(q)) <= 1e-6) ||
            throw(ArgumentError("separation $v is not an integer multiple of Δx = $Δx"))
        m = round(Int, q)
        1 <= m <= m_max || throw(ArgumentError("separation $v lies outside (0, l_max], l_max = $(m_max * Δx)"))
        push!(ms, m)
    end
    isempty(ms) && throw(ArgumentError("the list of separations l is empty"))
    return sort!(unique!(ms))
end

# Per-observable data of a statistics workspace: the moment orders, the host edges (Float64, as given)
# and the device edges (type T) per separation, and the bin of the value 0 per separation.
struct ObservableSlot{O<:StatObservable,V<:AbstractVector}
    name::Symbol
    obs::O
    directions::Vector{Symbol}
    signed::Vector{Int}
    abs::Vector{Float64}
    edges::Vector{Vector{Float64}}
    device_edges::Vector{V}
    zero_bin::Vector{Int}
end

# Bins of the observable `name` for each of the n_l separations, from the bins table.
function observable_bins(table, name, n_l)
    table === nothing &&
        throw(ArgumentError("the statistics need histogram edges: give the keyword bins = (observable => bins per l)"))
    haskey(table, name) || throw(ArgumentError("the bins table has no edges for the observable :$name"))
    b = table[name]
    b isa StatBins && return fill(b, n_l)
    (b isa AbstractVector && all(x -> x isa StatBins, b)) ||
        throw(ArgumentError("the bins of :$name must be a StatBins or a vector of StatBins, one per separation"))
    length(b) == n_l ||
        throw(ArgumentError("the bins of :$name have $(length(b)) entries for $n_l separations"))
    return collect(StatBins, b)
end

"""
    StatisticsWorkspace(grid::Grid; p = default_moments(), l = nothing, n_l = 16, bins,
                        transforms = Transforms(grid), scratch, buffer)

The settings and buffers of the statistics core for one grid. [`sample_statistics!`](@ref) reuses its
buffers for every (separation, observable, direction), so a statistics sample allocates no field.

- `p`: the moment orders per observable (see [`moment_orders`](@ref)); the keys select the observables.
- `l`, `n_l`: the separations (see [`separations`](@ref)).
- `bins`: a table `observable => bins`, a `NamedTuple`, a `Dict` or a vector of pairs. The value is a
  vector of [`StatBins`](@ref), one per separation, or one `StatBins` for every separation. `bins` can
  also be the path of a TOML file of [`write_bins`](@ref) or [`estimate_bins`](@ref); the constructor
  then throws an `ArgumentError` when the separations of the file differ from those of `l`, `n_l`. There
  is no default: the constructor throws an `ArgumentError` without edges for a selected observable.
- `transforms`: the [`Transforms`](@ref) of `grid`; a run passes its own.
- `scratch`: one complex spectral field, `(Nx ÷ 2 + 1) × Ny`, for the product `\\hat f`.
- `buffer`: one real `Nx × Ny` field for the observable `f`. A run passes `workspace.physical.ux`.

The fields are `grid`, `transforms`, `scratch`, `buffer`, `m` (the integer separations), `l` (the
separations `m Δx` as `Float64`), `observables` (one entry per selected observable, in the order of
`p`), `counts` (a device `Int64` vector of histogram slots) and `host_counts` (its host copy).

The edges are converted to the float type `T` of the grid for the binning. The constructor throws an
`ArgumentError` when two edges become equal in `T`. It warns when a Float32 grid has an order
`p > 12`: the sum of `(f/σ)^p` over `N^2` points can then exceed the Float32 range.
"""
struct StatisticsWorkspace{T<:AbstractFloat,G<:Grid{T},TR<:Transforms,C<:AbstractMatrix{Complex{T}},
                           R<:AbstractMatrix{T},I<:AbstractVector{Int64}}
    grid::G
    transforms::TR
    scratch::C
    buffer::R
    m::Vector{Int}
    l::Vector{Float64}
    observables::Vector{ObservableSlot}
    counts::I
    host_counts::Vector{Int64}
end

function StatisticsWorkspace(grid::Grid{T}; p = default_moments(), l = nothing, n_l::Integer = 16, bins = nothing,
                             transforms::Transforms = Transforms(grid),
                             scratch = KernelAbstractions.zeros(grid.backend, Complex{T}, grid.Nx ÷ 2 + 1, grid.Ny),
                             buffer = KernelAbstractions.zeros(grid.backend, T, grid.Nx, grid.Ny)) where {T}
    size(scratch) == (grid.Nx ÷ 2 + 1, grid.Ny) || throw(ArgumentError("scratch must have the spectral size of the grid"))
    size(buffer) == (grid.Nx, grid.Ny) || throw(ArgumentError("buffer must have the physical size of the grid"))
    orders = moment_orders(p)
    ms = separations(grid; n_l, l)
    Δx = Float64(grid.Lx) / grid.Nx
    table = if bins isa AbstractString
        file = read_bins(bins)
        for (name, _) in orders
            haskey(file.l, name) || continue
            ls = file.l[name]
            (length(ls) == length(ms) && isapprox(ls, ms .* Δx; rtol = 1e-6)) ||
                throw(ArgumentError("the bins file $bins has the separations $ls for :$name; the statistics use $(ms .* Δx)"))
        end
        file.bins
    else
        bins === nothing || bins isa NamedTuple || bins isa AbstractDict ? bins : Dict(bins)
    end
    slots = ObservableSlot[]
    n_slots = 0
    for (name, o) in orders
        edges = map(bin_edges, observable_bins(table, name, length(ms)))
        device_edges = map(edges) do e
            eT = T.(e)
            all(k -> eT[k] < eT[k + 1], 1:(length(eT) - 1)) ||
                throw(ArgumentError("two edges of :$name are equal in $T"))
            copyto!(KernelAbstractions.allocate(grid.backend, T, length(eT)), eT)
        end
        zero_bin = [bin_slot(zero(T), T.(e), length(e)) - 1 for e in edges]
        n_slots = max(n_slots, maximum(length, edges) + 1)
        obs = observable(name)
        push!(slots, ObservableSlot(name, obs, collect(Symbol, directions(obs)), o.signed, o.abs, edges,
                                    device_edges, zero_bin))
    end
    p_max = maximum(s -> maximum(vcat(Float64.(s.signed), s.abs); init = 0.0), slots)
    T === Float32 && p_max > 12 &&
        @warn "moment order $p_max > 12 in a Float32 run: the sum of (f/σ)^p over the grid can exceed the Float32 range"
    counts = KernelAbstractions.zeros(grid.backend, Int64, n_slots)
    return StatisticsWorkspace(grid, transforms, scratch, buffer, ms, ms .* Δx, slots, counts, zeros(Int64, n_slots))
end

"""
    ObservableAccumulator{T}

The statistics of one observable in a [`StatisticsAccumulator`](@ref). Index `p` runs over the orders,
`l` over the separations, `dir` over the directions of the observable, `bin` over the bins (padded
with zeros to the largest bin count over `l`).

Settings: `name`, `signed` (`Vector{Int}`), `abs` (`Vector{Float64}`), `directions`, `edges` (the
`Float64` edges per separation, as given).

Running values over all samples (the light variables of the plan):

- `sum_signed` `(p, l)`, `sum_abs` `(p, l)`: `Float64` sums of the pooled per-sample moments;
- `hist` `(bin, l)`, `under` `(l)`, `over` `(l)`: `Int64` counts;
- `max` `(l)`: the running maximum of `|f|`, type `T`.

Values of the last sample, overwritten by each call of [`sample_statistics!`](@ref):

- `moment_signed`, `moment_abs` `(p, l)`: the pooled moments, the means over directions of
  `moment_signed_dir`, `moment_abs_dir` `(p, l, dir)`, the per-direction moments
  `\\langle f^p\\rangle = \\sigma^p\\langle (f/\\sigma)^p\\rangle` in `Float64`;
- `hist_sample` `(bin, l)`, `under_sample`, `over_sample` `(l)`: the counts of the sample, summed over
  directions;
- `max_sample` `(l)`: the largest `|f|` over directions;
- `sigma` `(l, dir)`: `\\sigma = \\sqrt{\\langle f^2\\rangle}` of each field, type `T`.
"""
struct ObservableAccumulator{T<:AbstractFloat}
    name::Symbol
    signed::Vector{Int}
    abs::Vector{Float64}
    directions::Vector{Symbol}
    edges::Vector{Vector{Float64}}
    sum_signed::Matrix{Float64}
    sum_abs::Matrix{Float64}
    hist::Matrix{Int64}
    under::Vector{Int64}
    over::Vector{Int64}
    max::Vector{T}
    moment_signed::Matrix{Float64}
    moment_abs::Matrix{Float64}
    moment_signed_dir::Array{Float64,3}
    moment_abs_dir::Array{Float64,3}
    hist_sample::Matrix{Int64}
    under_sample::Vector{Int64}
    over_sample::Vector{Int64}
    max_sample::Vector{T}
    sigma::Matrix{T}
end

function ObservableAccumulator{T}(slot::ObservableSlot, n_l) where {T}
    ns, na, nd = length(slot.signed), length(slot.abs), length(slot.directions)
    n_bin = maximum(length, slot.edges) - 1
    return ObservableAccumulator{T}(slot.name, copy(slot.signed), copy(slot.abs), copy(slot.directions),
                                    deepcopy(slot.edges), zeros(ns, n_l), zeros(na, n_l), zeros(Int64, n_bin, n_l),
                                    zeros(Int64, n_l), zeros(Int64, n_l), zeros(T, n_l), zeros(ns, n_l),
                                    zeros(na, n_l), zeros(ns, n_l, nd), zeros(na, n_l, nd), zeros(Int64, n_bin, n_l),
                                    zeros(Int64, n_l), zeros(Int64, n_l), zeros(T, n_l), zeros(T, n_l, nd))
end

"""
    StatisticsAccumulator(sw::StatisticsWorkspace)

The in-memory statistics of the samples that [`sample_statistics!`](@ref) adds, on the host.

The fields are `m` (the integer separations), `l` (the separations `m Δx`, `Float64`), `n_samples`
(the number of samples added) and `observables`, a vector of [`ObservableAccumulator`](@ref) in the
order of the `p` table. `acc[name]` returns the entry of the observable `name`. The running sums and
counts start at zero; the storage layer can set them to restart from a file.
"""
mutable struct StatisticsAccumulator{T<:AbstractFloat}
    const m::Vector{Int}
    const l::Vector{Float64}
    const observables::Vector{ObservableAccumulator{T}}
    n_samples::Int
end

StatisticsAccumulator(sw::StatisticsWorkspace{T}) where {T} =
    StatisticsAccumulator{T}(copy(sw.m), copy(sw.l),
                             [ObservableAccumulator{T}(s, length(sw.m)) for s in sw.observables], 0)

function Base.getindex(acc::StatisticsAccumulator, name::Symbol)
    k = findfirst(o -> o.name === name, acc.observables)
    k === nothing && throw(KeyError(name))
    return acc.observables[k]
end

"""
    sample_statistics!(acc::StatisticsAccumulator, ûx, ûy, sw::StatisticsWorkspace) -> acc

Add one statistics sample of the spectral velocity `(ûx, ûy)` (truncated and Hermitian) to `acc`.

The function loops over the separations, the observables and their directions. For each field `f`
([`observable_field!`](@ref), in `sw.buffer`) it computes, with `⟨·⟩` the mean over the grid points:

```math
\\sigma = \\sqrt{\\langle f^2\\rangle}, \\qquad
\\langle f^p\\rangle = \\sigma^p \\langle (f/\\sigma)^p\\rangle, \\qquad
\\langle |f|^p\\rangle = \\sigma^p \\langle |f/\\sigma|^p\\rangle .
```

The means `⟨(f/σ)^p⟩` are tree reductions in the float type `T`; the factor `σ^p` is applied in
`Float64` on the host, so a Float32 sum stays in range. The histogram counts of `f` go to the slots
of the edges of the (observable, separation), with atomic adds on the device; `max|f|` is recorded.

When `σ == 0` exactly, the function skips the field: every moment is 0, `max|f|` is 0, and every grid
point counts in the bin that holds 0. There is no threshold.

The pooled moment of an observable is the mean of its per-direction moments; the counts of all
directions go to one histogram. The function writes the values of the sample to the `*_sample`,
`moment_*` and `sigma` fields of `acc`, then adds them to the running values and increments
`acc.n_samples`. It throws an `ErrorException` when `σ` or a per-sample mean is not finite; the running
values then stay unchanged.
"""
function sample_statistics!(acc::StatisticsAccumulator, ûx, ûy, sw::StatisticsWorkspace)
    fields = (ux = ûx, uy = ûy)
    for (k, slot) in enumerate(sw.observables)
        sample_observable!(acc.observables[k], slot, fields, sw)
    end
    return add_sample!(acc)
end

# Add the values of the last sample (the `*_sample` and pooled `moment_*` fields) to the running values of
# acc and increment acc.n_samples. The storage layer calls it to replay stored records.
function add_sample!(acc::StatisticsAccumulator)
    for oa in acc.observables
        oa.sum_signed .+= oa.moment_signed
        oa.sum_abs .+= oa.moment_abs
        oa.hist .+= oa.hist_sample
        oa.under .+= oa.under_sample
        oa.over .+= oa.over_sample
        oa.max .= max.(oa.max, oa.max_sample)
    end
    acc.n_samples += 1
    return acc
end

# Moments, counts and max|f| of one observable at every separation and direction (function barrier on
# the concrete slot type).
function sample_observable!(oa::ObservableAccumulator{T}, slot::ObservableSlot, fields, sw::StatisticsWorkspace{T}) where {T}
    f = sw.buffer
    n_points = length(f)
    fill!(oa.hist_sample, 0)
    fill!(oa.under_sample, 0)
    fill!(oa.over_sample, 0)
    fill!(oa.max_sample, zero(T))
    nd = length(slot.directions)
    for (li, m) in enumerate(sw.m)
        n_edges = length(slot.edges[li])
        for (d, dir) in enumerate(slot.directions)
            observable_field!(f, slot.obs, fields, m, dir, sw)
            σ = sqrt(sum(abs2, f) / T(n_points))
            isfinite(σ) || error("observable $(slot.name) at l = $(sw.l[li]), direction $dir: σ = $σ is not finite")
            oa.sigma[li, d] = σ
            if iszero(σ)
                oa.moment_signed_dir[:, li, d] .= 0
                oa.moment_abs_dir[:, li, d] .= 0
                oa.hist_sample[slot.zero_bin[li], li] += n_points
                continue
            end
            s = inv(σ)
            for (q, p) in enumerate(slot.signed)
                μ = sum(x -> (x * s)^p, f) / T(n_points)
                isfinite(μ) || error("observable $(slot.name) at l = $(sw.l[li]): ⟨(f/σ)^$p⟩ = $μ is not finite")
                oa.moment_signed_dir[q, li, d] = Float64(μ) * Float64(σ)^p
            end
            for (q, p) in enumerate(slot.abs)
                pT = T(p)
                μ = sum(x -> abs(x * s)^pT, f) / T(n_points)
                isfinite(μ) || error("observable $(slot.name) at l = $(sw.l[li]): ⟨|f/σ|^$p⟩ = $μ is not finite")
                oa.moment_abs_dir[q, li, d] = Float64(μ) * Float64(σ)^p
            end
            fill!(sw.counts, 0)
            add_histogram!(sw.counts, f, slot.device_edges[li], n_edges, sw.grid.backend)
            copyto!(sw.host_counts, sw.counts)
            c = sw.host_counts
            oa.under_sample[li] += c[1]
            oa.over_sample[li] += c[n_edges + 1]
            for b in 1:(n_edges - 1)
                oa.hist_sample[b, li] += c[b + 1]
            end
            oa.max_sample[li] = max(oa.max_sample[li], maximum(abs, f))
        end
        for q in axes(oa.moment_signed, 1)
            oa.moment_signed[q, li] = sum(d -> oa.moment_signed_dir[q, li, d], 1:nd) / nd
        end
        for q in axes(oa.moment_abs, 1)
            oa.moment_abs[q, li] = sum(d -> oa.moment_abs_dir[q, li, d], 1:nd) / nd
        end
    end
    return oa
end
