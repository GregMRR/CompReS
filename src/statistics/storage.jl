# Storage of the increment and circulation statistics: the statistics file in light, medium and heavy mode,
# the live file, the continuation of a file and the reader (plan statistics.md, sections Storage, Live file,
# Restart rule and Run identity; ADR-0033, ADR-0035).

const STATISTICS_MODES = (:light, :medium, :heavy)

"""
    StatisticsFile

An open statistics file of [`create_statistics`](@ref) or [`continue_statistics`](@ref).
[`write_statistics!`](@ref) appends one statistics sample; `close(sf)` closes the file.

The fields are `ds` (the open `NCDataset`), `path`, `live` (the path of the live file, or `nothing`),
`mode` (`:light`, `:medium` or `:heavy`), `attributes` (the global attributes of the file), `last_step`
(the step of the last sample, `-1` before the first sample) and `last_index` (the period index of the
last sample).
"""
mutable struct StatisticsFile
    const ds::NCDataset
    const path::String
    const live::Union{Nothing,String}
    const mode::Symbol
    const attributes::Dict{String,Any}
    last_step::Int64
    last_index::Int64
end

Base.close(sf::StatisticsFile) = close(sf.ds)

# Flat attribute table of a nested parameter table (the table of `parameters`, a Dict or a NamedTuple)
# or of a flat one: nested keys join with "_", as in the NetCDF files of io.jl.
function flat_attributes(table, prefix = "", out = Dict{String,Any}())
    for (key, value) in pairs(table)
        name = isempty(prefix) ? string(key) : string(prefix, "_", key)
        value isa Union{AbstractDict,NamedTuple} ? flat_attributes(value, name, out) :
            (out[name] = attribute_value(value isa Symbol ? string(value) : value))
    end
    return out
end

# Global attributes of a statistics file: the run parameters, without the attributes of other output
# classes, plus run_id, mode, model, observables, the settings and the last_index of a new file.
function statistics_attributes(parameters, run_id, mode::Symbol, settings::NamedTuple, last_index::Integer, acc)
    mode in STATISTICS_MODES || throw(ArgumentError("the statistics mode must be one of $STATISTICS_MODES, not :$mode"))
    attrs = flat_attributes(parameters)
    foreach(k -> delete!(attrs, k), ("output_class", "snapshot_index", "period"))
    haskey(attrs, "model_type") || throw(ArgumentError("the parameters of the statistics file have no model type (model_type)"))
    run_id = something(run_id, get(attrs, "run_run_id", ""))
    attrs["output_class"] = "STATISTICS"
    attrs["run_id"] = String(run_id)
    attrs["mode"] = String(mode)
    attrs["model"] = attrs["model_type"]
    attrs["observables"] = join((String(o.name) for o in acc.observables), " ")
    attrs["settings"] = join((String(k) for k in keys(settings)), " ")
    for (k, v) in pairs(settings)
        attrs[String(k)] = attribute_value(v isa Symbol ? string(v) : v)
    end
    attrs["last_index_start"] = Int64(last_index)
    return attrs
end

# Edges of an observable as the matrix (edge, l), padded with NaN to the largest edge count over l.
function padded_edges(oa::ObservableAccumulator)
    e = fill(NaN, size(oa.hist, 1) + 1, length(oa.edges))
    for (li, x) in enumerate(oa.edges)
        e[1:length(x), li] = x
    end
    return e
end

moment_kinds(oa::ObservableAccumulator) = (("signed", oa.signed), ("abs", oa.abs))

# Dimensions, coordinates and variables of a statistics file of the mode `mode` for the settings of acc.
function define_statistics!(ds, acc::StatisticsAccumulator{T}, mode::Symbol) where {T}
    n_l = length(acc.l)
    defDim(ds, "l", n_l)
    defVar(ds, "l", Float64, ("l",))[:] = acc.l
    defDim(ds, "dir", 2)
    if mode !== :light
        defDim(ds, "time", Inf)
        defVar(ds, "time", Float64, ("time",))
        defVar(ds, "step", Int64, ("time",))
        defVar(ds, "index", Int64, ("time",))
    end
    for oa in acc.observables
        o = String(oa.name)
        nd = length(oa.directions)
        nd <= 2 || throw(ArgumentError("the statistics file stores at most 2 directions; :$o has $nd"))
        n_bin = size(oa.hist, 1)
        defDim(ds, "bin_$o", n_bin)
        defDim(ds, "edge_$o", n_bin + 1)
        defVar(ds, "edges_$o", Float64, ("edge_$o", "l"))[:, :] = padded_edges(oa)
        for (kind, ps) in moment_kinds(oa)
            isempty(ps) && continue
            pd = "p_$(o)_$kind"
            defDim(ds, pd, length(ps))
            defVar(ds, pd, eltype(ps), (pd,))[:] = ps
            defVar(ds, "sum_$(o)_$kind", Float64, (pd, "l"))
            mode === :light && continue
            defVar(ds, "moment_$(o)_$kind", Float64, (pd, "l", "time"))
            if nd == 2
                v = defVar(ds, "moment_$(o)_$(kind)_dir", Float64, (pd, "l", "dir", "time"))
                v.attrib["directions"] = join(String.(oa.directions), " ")
            end
        end
        defVar(ds, "hist_$o", Int64, ("bin_$o", "l"))
        defVar(ds, "under_$o", Int64, ("l",))
        defVar(ds, "over_$o", Int64, ("l",))
        defVar(ds, "max_$o", T, ("l",))
        mode === :light && continue
        defVar(ds, "under_$(o)_t", Int64, ("l", "time"))
        defVar(ds, "over_$(o)_t", Int64, ("l", "time"))
        defVar(ds, "max_$(o)_t", T, ("l", "time"))
        mode === :heavy && defVar(ds, "hist_$(o)_t", Int64, ("bin_$o", "l", "time"); deflatelevel = 4)
    end
    defVar(ds, "n_samples", Int64, ())
    defVar(ds, "last_step", Int64, ())
    defVar(ds, "last_index", Int64, ())
    return ds
end

# New NetCDF file at `path` with the attributes `attrs` and the layout of `mode`.
function new_statistics_dataset(path, acc, mode, attrs)
    ds = NCDataset(path, "c")
    try
        for (k, v) in attrs
            ds.attrib[k] = v
        end
        define_statistics!(ds, acc, mode)
    catch
        close(ds)
        rethrow()
    end
    return ds
end

# Write the running values of acc (the light variables) to ds.
function write_light!(ds, acc::StatisticsAccumulator, last_step, last_index)
    for oa in acc.observables
        o = String(oa.name)
        isempty(oa.signed) || (ds["sum_$(o)_signed"][:, :] = oa.sum_signed)
        isempty(oa.abs) || (ds["sum_$(o)_abs"][:, :] = oa.sum_abs)
        ds["hist_$o"][:, :] = oa.hist
        ds["under_$o"][:] = oa.under
        ds["over_$o"][:] = oa.over
        ds["max_$o"][:] = oa.max
    end
    ds["n_samples"][] = Int64(acc.n_samples)
    ds["last_step"][] = Int64(last_step)
    ds["last_index"][] = Int64(last_index)
    return ds
end

# Set the running values of acc from the light variables of ds.
function read_light!(acc::StatisticsAccumulator, ds)
    for oa in acc.observables
        o = String(oa.name)
        isempty(oa.signed) || (oa.sum_signed .= ds["sum_$(o)_signed"][:, :])
        isempty(oa.abs) || (oa.sum_abs .= ds["sum_$(o)_abs"][:, :])
        oa.hist .= ds["hist_$o"][:, :]
        oa.under .= ds["under_$o"][:]
        oa.over .= ds["over_$o"][:]
        oa.max .= ds["max_$o"][:]
    end
    acc.n_samples = ds["n_samples"][]
    return acc
end

# Set the running values of acc to zero.
function reset_running!(acc::StatisticsAccumulator{T}) where {T}
    for oa in acc.observables
        fill!(oa.sum_signed, 0)
        fill!(oa.sum_abs, 0)
        fill!(oa.hist, 0)
        fill!(oa.under, 0)
        fill!(oa.over, 0)
        fill!(oa.max, zero(T))
    end
    acc.n_samples = 0
    return acc
end

# Append the values of the last sample of acc as one record of the medium or heavy file ds.
function append_record!(ds, acc::StatisticsAccumulator, mode, time, step, index)
    i = ds.dim["time"] + 1
    ds["time"][i] = Float64(time)
    ds["step"][i] = Int64(step)
    ds["index"][i] = Int64(index)
    for oa in acc.observables
        o = String(oa.name)
        for (kind, ps) in moment_kinds(oa)
            isempty(ps) && continue
            ds["moment_$(o)_$kind"][:, :, i] = kind == "signed" ? oa.moment_signed : oa.moment_abs
            length(oa.directions) == 2 &&
                (ds["moment_$(o)_$(kind)_dir"][:, :, :, i] = kind == "signed" ? oa.moment_signed_dir : oa.moment_abs_dir)
        end
        ds["under_$(o)_t"][:, i] = oa.under_sample
        ds["over_$(o)_t"][:, i] = oa.over_sample
        ds["max_$(o)_t"][:, i] = oa.max_sample
        mode === :heavy && (ds["hist_$(o)_t"][:, :, i] = oa.hist_sample)
    end
    return ds
end

# Set the values of the last sample of acc from the record i of the heavy file ds. The field sigma is
# not stored and keeps its value.
function load_record!(acc::StatisticsAccumulator, ds, i)
    for oa in acc.observables
        o = String(oa.name)
        nd = length(oa.directions)
        if !isempty(oa.signed)
            oa.moment_signed .= ds["moment_$(o)_signed"][:, :, i]
            nd == 2 && (oa.moment_signed_dir .= ds["moment_$(o)_signed_dir"][:, :, :, i])
        end
        if !isempty(oa.abs)
            oa.moment_abs .= ds["moment_$(o)_abs"][:, :, i]
            nd == 2 && (oa.moment_abs_dir .= ds["moment_$(o)_abs_dir"][:, :, :, i])
        end
        oa.under_sample .= ds["under_$(o)_t"][:, i]
        oa.over_sample .= ds["over_$(o)_t"][:, i]
        oa.max_sample .= ds["max_$(o)_t"][:, i]
        oa.hist_sample .= ds["hist_$(o)_t"][:, :, i]
    end
    return acc
end

# Write the live file of sf: the light variables of acc, written to `live.tmp`, then renamed to `live`.
function write_live(sf::StatisticsFile, acc::StatisticsAccumulator)
    sf.live === nothing && return nothing
    tmp = sf.live * ".tmp"
    attrs = copy(sf.attributes)
    attrs["mode"] = "light"
    # An existing file stops HDF5 from printing its error stack in a thread other than the first, when
    # NetCDF probes a missing path (the :cpu_async task writes the live file).
    touch(tmp)
    ds = new_statistics_dataset(tmp, acc, :light, attrs)
    try
        write_light!(ds, acc, sf.last_step, sf.last_index)
    finally
        close(ds)
    end
    mv(tmp, sf.live; force = true)
    return sf.live
end

file_attributes(ds) = Dict{String,Any}(String(k) => v for (k, v) in ds.attrib)

"""
    create_statistics(path, acc::StatisticsAccumulator; mode = :light, parameters, run_id = nothing,
                      settings = (;), last_index = -1, live = nothing) -> StatisticsFile

Create the statistics file `path` (an existing file is overwritten) for the separations, observables,
moment orders and edges of `acc`, and return it open. `acc` must hold no sample yet.

- `mode`: `:light` (running sums and counts), `:medium` (plus one record of moments per sample along the
  unlimited dimension `time`) or `:heavy` (plus the histogram of each sample, NetCDF deflate level 4).
- `parameters`: the run parameters, the nested table of [`parameters`](@ref)`(problem; run)` or the
  flattened attributes of a NetCDF file of the run (for example a snapshot). The file stores them as
  global attributes with the keys joined by `_`.
- `run_id`: the run identity; the default is the parameter `run_run_id` (ADR-0034), or `""` without it.
- `settings`: the driver settings that a continuation must repeat, as a `NamedTuple` of numbers or
  strings, for example `(period = 0.1, t_start = 0.0)` online or `(stride = 1, t_start = 0.0)` offline.
  Each one becomes a global attribute of its name.
- `last_index`: the period index before the first sample (plan statistics.md, Online driver).
- `live`: the path of the live file, or `nothing` for none.

Layout, with `<obs>` an observable name and `<kind>` `signed` or `abs` (a kind without orders has no
variables):

- dimensions `l`, `dir` (2), `p_<obs>_<kind>`, `bin_<obs>` (the largest bin count over `l`),
  `edge_<obs>` (`bin_<obs>` + 1), and the unlimited `time` in medium and heavy mode;
- coordinates `l` (`Float64`), `p_<obs>_<kind>`, `edges_<obs>` `(edge, l)`, padded with `NaN`
  (the edges rounded to the float type `T` of the grid, as the kernels bin with them);
- light variables `sum_<obs>_<kind>` `(p, l)` (`Float64`, the sum over samples of the pooled per-sample
  moment), `hist_<obs>` `(bin, l)`, `under_<obs>`, `over_<obs>` `(l)` (`Int64`), `max_<obs>` `(l)` (type
  `T`), and the `Int64` scalars `n_samples`, `last_step`, `last_index`;
- medium records `time`, `step`, `index`, `moment_<obs>_<kind>` `(p, l, time)`,
  `moment_<obs>_<kind>_dir` `(p, l, dir, time)` for observables with two directions (`Float64`),
  `under_<obs>_t`, `over_<obs>_t` `(l, time)` (`Int64`), `max_<obs>_t` `(l, time)` (type `T`);
- heavy records: the medium records plus `hist_<obs>_t` `(bin, l, time)` (`Int64`);
- global attributes: the parameters, `output_class = "STATISTICS"`, `run_id`, `mode`, `model` (the
  model type), `observables` (the names, separated by spaces), `settings` (the setting names) and each
  setting, and `last_index_start` (the `last_index` of the new file).

The function also writes the live file. It throws an `ArgumentError` for an unknown mode, for parameters
without `model_type` and for an `acc` that holds samples.
"""
function create_statistics(path, acc::StatisticsAccumulator; mode::Symbol = :light, parameters, run_id = nothing,
                           settings::NamedTuple = (;), last_index::Integer = -1, live = nothing)
    acc.n_samples == 0 || throw(ArgumentError("a new statistics file needs an accumulator without samples"))
    attrs = statistics_attributes(parameters, run_id, mode, settings, last_index, acc)
    ds = new_statistics_dataset(path, acc, mode, attrs)
    write_light!(ds, acc, -1, last_index)
    sync(ds)
    sf = StatisticsFile(ds, String(path), live === nothing ? nothing : String(live), mode, attrs, -1, last_index)
    write_live(sf, acc)
    return sf
end

"""
    write_statistics!(sf::StatisticsFile, acc::StatisticsAccumulator; time, step, index) -> sf

Store the statistics sample that [`sample_statistics!`](@ref) has just added to `acc`. The sample is at
the time `time`, the step `step` and the period index `index`. The function writes the running values of
`acc` to the light variables of `sf`, sets `last_step = step` and `last_index = index`, appends one
record in medium and heavy mode, and flushes the file. It then writes the live file: the light
variables go to `<live>.tmp`, which is renamed to `<live>`, so a reader never sees a partial file.
"""
function write_statistics!(sf::StatisticsFile, acc::StatisticsAccumulator; time::Real, step::Integer, index::Integer)
    sf.mode === :light || append_record!(sf.ds, acc, sf.mode, time, step, index)
    sf.last_step = step
    sf.last_index = index
    write_light!(sf.ds, acc, step, index)
    sync(sf.ds)
    write_live(sf, acc)
    return sf
end

# Throw an ArgumentError when the stored value differs from the value of the run.
function check_setting(path, name, stored, value)
    isequal(stored, value) && return nothing
    detail = stored isa AbstractArray || value isa AbstractArray ? "another $name than this run" :
             "$name = $(repr(stored)), this run $(repr(value))"
    throw(ArgumentError("the statistics file $path has $detail"))
end

is_physical_parameter(k) = k == "float_type" || any(p -> startswith(k, p), ("model_", "grid_", "forcing_"))

# Compare the identity, settings and physical parameters of the open file ds with those of the run.
function check_statistics(ds, path, acc::StatisticsAccumulator, attrs)
    stored = file_attributes(ds)
    for name in ("run_id", "mode", "settings")
        check_setting(path, name, get(stored, name, nothing), attrs[name])
    end
    for name in split(attrs["settings"])
        check_setting(path, name, get(stored, name, nothing), attrs[name])
    end
    check_setting(path, "observables", get(stored, "observables", nothing), attrs["observables"])
    check_setting(path, "separations l", Vector{Float64}(ds["l"][:]), acc.l)
    for oa in acc.observables
        o = String(oa.name)
        for (kind, ps) in moment_kinds(oa)
            pd = "p_$(o)_$kind"
            check_setting(path, pd, haskey(ds, pd) ? Vector(ds[pd][:]) : eltype(ps)[], ps)
        end
        check_setting(path, "edges_$o", haskey(ds, "edges_$o") ? Array(ds["edges_$o"][:, :]) : nothing, padded_edges(oa))
    end
    for k in sort!(collect(filter(is_physical_parameter, union(keys(stored), keys(attrs)))))
        check_setting(path, "parameter $k", get(stored, k, nothing), get(attrs, k, nothing))
    end
    return nothing
end

function check_statistics_restart(ds, path, acc, attrs, mode, n₀)
    check_statistics(ds, path, acc, attrs)
    last_step, last_index = Int64(ds["last_step"][]), Int64(ds["last_index"][])
    if mode !== :heavy && last_step > n₀
        throw(ArgumentError(
            "the statistics file $path ($mode mode) holds samples up to step $last_step, after the restart " *
            "step $n₀; the cumulative histograms cannot drop them. Restart from a snapshot at or after step " *
            "$last_step, use heavy mode, or choose a new statistics file"))
    end
    return last_step, last_index
end

"""
    continue_statistics(path, acc::StatisticsAccumulator; mode = :light, parameters, run_id = nothing,
                        settings = (;), n₀ = typemax(Int), live = nothing) -> StatisticsFile

Open the existing statistics file `path` of [`create_statistics`](@ref) to add samples to it, from a run
continued at the step `n₀`. The keywords are those of `create_statistics`. The function sets the
running values of `acc` from the file, so the next [`sample_statistics!`](@ref) adds to them, and
returns the open file. The offline driver keeps the default `n₀ = typemax(Int)`: no record is dropped
and no file is rejected for its `last_step`.

Checks (ADR-0035), in this order; the first mismatch throws an `ArgumentError` that names it:
`run_id`, `mode`, the setting names and each setting, the observables, the separations `l`, the
moment orders `p_<obs>_<kind>`, the edges `edges_<obs>`, and every parameter of the groups `model`,
`grid` and `forcing` and `float_type`. Driver parameters of the `run` group, such as the time step,
may differ.

Restart rule:

- light and medium mode: the function throws an `ArgumentError` when `last_step > n₀`, because the
  cumulative histograms cannot drop the later samples. `last_step = n₀` is the normal case.
- heavy mode: the function drops the records with `step > n₀` (it rewrites the file through
  `<path>.tmp` when it drops one) and rebuilds every light variable from the kept records, in time
  order. The rebuild repeats the `Float64` additions of the run, so the sums equal those of an
  uninterrupted run up to `n₀`. Without kept records, `last_step = -1` and `last_index` is the
  `last_index_start` of the file.

The function writes the live file when `live` is a path.
"""
function continue_statistics(path, acc::StatisticsAccumulator; mode::Symbol = :light, parameters, run_id = nothing,
                             settings::NamedTuple = (;), n₀::Integer = typemax(Int), live = nothing)
    attrs = statistics_attributes(parameters, run_id, mode, settings, -1, acc)
    ds = NCDataset(path, "a")
    local last_step, last_index
    try
        last_step, last_index = check_statistics_restart(ds, path, acc, attrs, mode, n₀)
        attrs = file_attributes(ds)
        if mode !== :heavy
            read_light!(acc, ds)
        else
            steps = Vector{Int64}(ds["step"][:])
            k = count(<=(n₀), steps)
            all(<=(n₀), steps[1:k]) || error("the records of $path are not in step order")
            reset_running!(acc)
            target = ds
            if k < length(steps)
                target = new_statistics_dataset(path * ".tmp", acc, :heavy, attrs)
            end
            last_step, last_index = -1, Int64(attrs["last_index_start"])
            for i in 1:k
                load_record!(acc, ds, i)
                add_sample!(acc)
                last_step, last_index = Int64(steps[i]), Int64(ds["index"][i])
                target === ds || append_record!(target, acc, :heavy, ds["time"][i], last_step, last_index)
            end
            write_light!(target, acc, last_step, last_index)
            if target !== ds
                close(target)
                close(ds)
                mv(path * ".tmp", path; force = true)
                ds = NCDataset(path, "a")
            end
            sync(ds)
        end
    catch
        isopen(ds) && close(ds)
        rethrow()
    end
    sf = StatisticsFile(ds, String(path), live === nothing ? nothing : String(live), mode, attrs, last_step, last_index)
    write_live(sf, acc)
    return sf
end

# Edges and counts of the |f| histogram, folded from the signed histogram with the symmetric edges e:
# P(|f|) = P(f) + P(−f). With an even bin count, 0 is the edge e[h + 1]; with an odd one, the central
# bin [−e₀, e₀) becomes the |f| bin [0, e₀).
function fold_histogram(e::AbstractVector, c::AbstractVector)
    n = length(e) - 1
    h = n ÷ 2
    if iseven(n)
        return e[(h + 1):end], [c[h + k] + c[h + 1 - k] for k in 1:h]
    else
        return vcat(0.0, e[(h + 2):end]), vcat(c[h + 1], [c[h + 1 + k] + c[h + 1 - k] for k in 1:h])
    end
end

"""
    read_statistics(path) -> NamedTuple

Read the statistics file or live file `path` of [`create_statistics`](@ref) and normalise it. With
`N` the number of samples `n_samples`, `c_b` the count of bin `b = [x_{b-1}, x_b)` at a separation, and
`C = \\sum_b c_b + c_{\\mathrm{under}} + c_{\\mathrm{over}}` the total count:

```math
\\langle f^p\\rangle = \\frac{1}{N}\\sum_{\\mathrm{samples}} \\langle f^p\\rangle_{\\mathrm{sample}}, \\qquad
P_b = \\frac{c_b}{C\\,(x_b - x_{b-1})}, \\qquad
P^{|f|}_b = \\frac{c_b + c_{\\bar b}}{C\\,(x_b - x_{b-1})},
```

where `\\bar b` is the mirror bin of `b` around 0, so that `P(|f|) = P(f) + P(-f)`. The |f| bins are the
positive bins; with an odd bin count, the central bin `[-x_0, x_0)` becomes the |f| bin `[0, x_0)`.
`N = 0` gives `NaN` moments, `C = 0` gives `NaN` PDFs.

The result has the fields `l` (the separations), `n_samples`, `last_step`, `last_index`, `mode`,
`attributes` (the global attributes), the records `time`, `step`, `index` (`nothing` in light mode),
and `observables`, a `NamedTuple` with one entry per observable:

- `p_signed`, `p_abs`: the orders; `signed`, `abs` `(p, l)`: the normalised moments;
- `edges`, `pdf`: per separation, the edges (without the `NaN` padding) and the PDF;
- `abs_edges`, `pdf_abs`: per separation, the edges and the PDF of `|f|`;
- `hist` `(bin, l)`, `under`, `over`, `max` `(l)`: the raw counts and the running maximum of `|f|`;
- `records` (`nothing` in light mode): `moment_signed`, `moment_abs` `(p, l, time)`, the per-direction
  `moment_signed_dir`, `moment_abs_dir` `(p, l, dir, time)` (`nothing` for one direction), `under`,
  `over`, `max` `(l, time)`, and `hist` `(bin, l, time)` in heavy mode (`nothing` otherwise).
"""
function read_statistics(path)
    NCDataset(path) do ds
        attrs = file_attributes(ds)
        mode = Symbol(attrs["mode"])
        l = Vector{Float64}(ds["l"][:])
        n_l = length(l)
        n = Int(ds["n_samples"][])
        has_records = haskey(ds.dim, "time")
        read_or(name, f, default) = haskey(ds, name) ? f(ds[name]) : default
        observables = map(Symbol.(split(attrs["observables"]))) do name
            o = String(name)
            p_signed = read_or("p_$(o)_signed", v -> Vector{Int}(v[:]), Int[])
            p_abs = read_or("p_$(o)_abs", v -> Vector{Float64}(v[:]), Float64[])
            signed = read_or("sum_$(o)_signed", v -> Array{Float64}(v[:, :]) ./ n, zeros(0, n_l))
            absolute = read_or("sum_$(o)_abs", v -> Array{Float64}(v[:, :]) ./ n, zeros(0, n_l))
            padded = Array{Float64}(ds["edges_$o"][:, :])
            edges = [filter(!isnan, padded[:, li]) for li in 1:n_l]
            hist = Array{Int64}(ds["hist_$o"][:, :])
            under, over = Vector{Int64}(ds["under_$o"][:]), Vector{Int64}(ds["over_$o"][:])
            pdf, abs_edges, pdf_abs = Vector{Float64}[], Vector{Float64}[], Vector{Float64}[]
            for li in 1:n_l
                e = edges[li]
                c = hist[1:(length(e) - 1), li]
                C = sum(c) + under[li] + over[li]
                push!(pdf, c ./ C ./ diff(e))
                ae, ac = fold_histogram(e, c)
                push!(abs_edges, ae)
                push!(pdf_abs, ac ./ C ./ diff(ae))
            end
            records = nothing
            if has_records
                dir(kind) = read_or("moment_$(o)_$(kind)_dir", v -> Array{Float64}(v[:, :, :, :]), nothing)
                records = (moment_signed = read_or("moment_$(o)_signed", v -> Array{Float64}(v[:, :, :]), nothing),
                           moment_abs = read_or("moment_$(o)_abs", v -> Array{Float64}(v[:, :, :]), nothing),
                           moment_signed_dir = dir("signed"), moment_abs_dir = dir("abs"),
                           under = Array{Int64}(ds["under_$(o)_t"][:, :]), over = Array{Int64}(ds["over_$(o)_t"][:, :]),
                           max = Array(ds["max_$(o)_t"][:, :]),
                           hist = read_or("hist_$(o)_t", v -> Array{Int64}(v[:, :, :]), nothing))
            end
            name => (; p_signed, p_abs, signed, abs = absolute, edges, pdf, abs_edges, pdf_abs, hist, under, over,
                     max = Array(ds["max_$o"][:]), records)
        end
        records(name, T) = has_records ? Vector{T}(ds[name][:]) : nothing
        return (; l, n_samples = n, last_step = Int64(ds["last_step"][]), last_index = Int64(ds["last_index"][]),
                mode, attributes = attrs, time = records("time", Float64), step = records("step", Int64),
                index = records("index", Int64), observables = (; observables...))
    end
end
