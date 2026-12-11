# Plotting interface (WP-15, ADR-0012, ADR-0029): the generic plotting functions, whose methods the extensions
# CompReSMakieExt and CompReSPlotsExt add, and the readers of the output files that both extensions share.
# This file loads no plotting library.

# The plotting libraries and the extensions that implement the plotting functions for them.
const PLOTTING_EXTENSIONS = (Makie = :CompReSMakieExt, Plots = :CompReSPlotsExt)

# The library of the only loaded plotting extension.
function loaded_library()
    loaded = [lib for (lib, ext) in pairs(PLOTTING_EXTENSIONS) if !isnothing(Base.get_extension(@__MODULE__, ext))]
    isempty(loaded) && throw(ArgumentError("no plotting extension is loaded: load CairoMakie, GLMakie or Plots"))
    length(loaded) == 1 ||
        throw(ArgumentError("both plotting extensions are loaded: select one with library = :Makie or :Plots"))
    return only(loaded)
end

"""
    plot_field(path; field = :omega, pixels = false, library) -> figure or image

Plot one physical-space field of a FIELDS snapshot as a colour map over the grid points, with the time of the
snapshot in the title. `path` is a snapshot file `snap_NNNNNN.nc` or an output directory; for an output
directory the function takes the snapshot of the highest index in `path/fields`. `field` is a field of the
snapshot (`:ux`, `:uy`, and `:rho` in the compressible model) or `:omega`, the vorticity

```math
\\omega = \\partial_x u_y - \\partial_y u_x,
```

which the function computes spectrally from `ux` and `uy` on the CPU (specification, Conventions). A field with
values of both signs gets a colour range symmetric about zero. Vorticity uses the enstrophy-cascade
Cyberpunk palette, with teal for negative values, dark grey for zero and magenta for positive values.

Set `pixels = true` to return a colour matrix with one pixel per grid point and rows ordered from largest
to smallest `y`. Save this matrix directly to PNG, for example with
`CairoMakie.save("field.png", plot_field(path; pixels = true, library = :Makie))`.
The image uses the field plot's colour scale. Use the snapshot data for numerical analysis.

The keyword `library` selects the plotting extension. With `pixels = false`, `:Makie` returns a
`Makie.Figure` and `:Plots` returns a `Plots.Plot`. Load Makie through CairoMakie or GLMakie. The
default is the only loaded extension. The function throws an `ArgumentError` when none or both are loaded.
"""
plot_field(path; library::Symbol = loaded_library(), kwargs...) = plot_field(Val(library), path; kwargs...)

"""
    plot_spectrum(path; names = nothing, time = nothing, library) -> figure

Plot shell spectra of a SPECTRAL file on log–log axes against the shell centres `shell_k`, with a vertical line
at the largest retained wavenumber ``k_{\\max}``. `path` is a file `spectral.nc` or an output directory. `names`
are the spectra to plot; `nothing` selects every variable of the file whose coordinate is `shell_k`. `time`
selects the record nearest to that time; `nothing` selects the last record. The axes leave out the shell
``k = 0`` and every value that is not positive. Both log axes show minor ticks.

The function throws an `ArgumentError` for a name that is not in the file or whose coordinate is `shell_edge`
(a flux, which takes both signs).

The keyword `library` selects the plotting extension: `:Makie` (loaded by `using CairoMakie` or `using
GLMakie`) returns a `Makie.Figure`, `:Plots` (loaded by `using Plots`) returns a `Plots.Plot`. The default is
the only loaded extension; the function throws an `ArgumentError` when none or both are loaded.
"""
plot_spectrum(path; library::Symbol = loaded_library(), kwargs...) = plot_spectrum(Val(library), path; kwargs...)

"""
    plot_global(path; names = nothing, library) -> figure

Plot GLOBAL diagnostics against time, one panel per diagnostic. `path` is a file `global.nc` or an output
directory. `names` are the diagnostics to plot; `nothing` selects every diagnostic of the file. The injection
rates are `NaN` at the start time of each run segment (ADR-0024); the plot leaves those points out.

The function throws an `ArgumentError` for a name that is not in the file.

The keyword `library` selects the plotting extension: `:Makie` (loaded by `using CairoMakie` or `using
GLMakie`) returns a `Makie.Figure`, `:Plots` (loaded by `using Plots`) returns a `Plots.Plot`. The default is
the only loaded extension; the function throws an `ArgumentError` when none or both are loaded.
"""
plot_global(path; library::Symbol = loaded_library(), kwargs...) = plot_global(Val(library), path; kwargs...)

"""
    animate_snapshots(outdir, file; field = :omega, spectrum = :E_kin_inc_k, framerate = 10, decades = 12,
                      library) -> file

Write an animation of the FIELDS snapshots of the output directory `outdir` to the file `file` and return
`file`. The file extension of `file` selects the format, for example `.mp4` or `.gif`. Each frame shows
`field` of one snapshot, as [`plot_field`](@ref) draws it, and, unless `spectrum` is `nothing`, the shell
spectrum `spectrum` of `outdir/spectral.nc` at the record nearest to the snapshot time, as
[`plot_spectrum`](@ref) draws it. The frames follow the snapshot index.

All frames share one colour range (the extrema of `field` over all snapshots) and one spectrum axis, which
spans `decades` decades below the largest spectrum value over all records, so the frames show the evolution of
the spectrum tail. `framerate` is in frames per second.

The keyword `library` selects the plotting extension, `:Makie` or `:Plots`, as in [`plot_field`](@ref).
"""
animate_snapshots(outdir, file; library::Symbol = loaded_library(), kwargs...) =
    animate_snapshots(Val(library), outdir, file; kwargs...)

"""
    plot_statistics(outdir; observable, l, p = nothing, kind = :signed, file = "statistics_live.nc",
                    watch = nothing, library) -> figure

Plot the statistics of the observable `observable` (for example `:du_par`) at the separation nearest to `l`,
from the statistics file `file` of the output directory `outdir` ([`read_statistics`](@ref)). `outdir` can
also be the path of a statistics file. `p` is the list of moment orders of the kind `kind` (`:signed` or
`:abs`) to plot; `nothing` selects every order of the file. Each order must be in the file.

Panels:

1. the moment density `x^p P(x)` (`kind = :signed`) or `|x|^p P(|x|)` (`kind = :abs`) at the bin centres,
   one curve per `p`, each divided by its largest absolute value. A converged moment has a density that
   falls to 0 inside the range of the edges;
2. per `p`, the ratio of the moment of the histogram to the direct moment,
   ```math
   \\frac{1}{\\langle x^p\\rangle}\\sum_b P_b\\,\\frac{x_b^{p+1} - x_{b-1}^{p+1}}{p + 1},
   ```
   with the PDF `P_b` constant in each bin `[x_{b-1}, x_b)`; a ratio far from 1 tells that the bins
   do not resolve the moment or that values lie outside the edges;
3. in medium and heavy mode only: the running moment after `n` samples, divided by its last value,
   against `n`. The panel reads the records of `statistics.nc` of `outdir` (or of `file`, when it has records).

`watch = s` re-reads the files every `s` seconds with a `Timer` and updates the panels, for a run in
progress; a read error (for example a file that the run is writing) gets one retry after `min(s, 1)` s,
then a warning, and the panels keep the old values. The function returns at once; [`stop_watch`](@ref)`(fig)`
stops the updates.

The keyword `library` selects the plotting extension; only `:Makie` (loaded by `using CairoMakie` or
`using GLMakie`) has a method, which returns a `Makie.Figure`. `library = :Plots` throws an `ArgumentError`.
The function throws an `ArgumentError` for an observable or an order that the file does not have.
"""
plot_statistics(outdir; library::Symbol = loaded_library(), kwargs...) = plot_statistics(Val(library), outdir; kwargs...)

plot_statistics(::Val{L}, outdir; kwargs...) where {L} =
    throw(ArgumentError("plot_statistics has no method for library = :$L; load CairoMakie or GLMakie and use library = :Makie"))

# Watched figures of plot_statistics: the figure => (timer, number of updates).
const PLOT_WATCHES = IdDict{Any,Any}()

"""
    stop_watch(fig) -> Int

Stop the updates of the figure `fig` of [`plot_statistics`](@ref) with `watch`, and return the number of
updates that it made. A figure without updates returns 0.
"""
function stop_watch(fig)
    w = pop!(PLOT_WATCHES, fig, nothing)
    w === nothing && return 0
    close(w.timer)
    return w.updates[]
end

# Start a Timer that calls update() every `period` seconds for the figure fig. A failed call gets one retry
# after min(period, 1) s, then a warning.
function start_watch(update, fig, period::Real)
    period > 0 || throw(ArgumentError("watch must be a positive number of seconds, not $period"))
    haskey(PLOT_WATCHES, fig) && stop_watch(fig)
    updates = Ref(0)
    timer = Timer(period; interval = period) do _
        try
            update()
            updates[] += 1
        catch
            sleep(min(period, 1))
            try
                update()
                updates[] += 1
            catch err
                @warn "plot_statistics: the update failed twice; the panels keep the old values" exception = err
            end
        end
    end
    PLOT_WATCHES[fig] = (timer = timer, updates = updates)
    return fig
end

# --- Readers shared by the extensions -------------------------------------------------------------------

# The file `name` of the output directory `path`, or `path` itself when it is a file.
output_file(path, name) = isdir(path) ? joinpath(path, name) : path

# The snapshot files of the output directory `dir`, in index order.
function snapshot_files(dir)
    fields = joinpath(dir, "fields")
    files = isdir(fields) ? sort!(filter(f -> startswith(f, "snap_") && endswith(f, ".nc"), readdir(fields))) : String[]
    isempty(files) && throw(ArgumentError("the output directory $dir holds no snapshot in $fields"))
    return joinpath.(fields, files)
end

# The snapshot file `path`, or the snapshot of the highest index when `path` is an output directory.
snapshot_file(path) = isdir(path) ? last(snapshot_files(path)) : path

# Vorticity of the physical velocity `ux`, `uy` of the snapshot `ds`, computed spectrally on the CPU.
function snapshot_vorticity(ds)
    ux, uy = Array(ds["ux"][:, :]), Array(ds["uy"][:, :])
    T = eltype(ux)
    g = Grid(; Lx = ds.attrib["grid_Lx"], Ly = ds.attrib["grid_Ly"], Nx = size(ux, 1), Ny = size(ux, 2), T)
    tr = Transforms(g)
    û, ω̂, ∂ = (zeros(Complex{T}, g.Nx ÷ 2 + 1, g.Ny) for _ in 1:3)
    ∂x!(ω̂, to_spectral!(û, uy, tr), tr)
    ω̂ .-= ∂y!(∂, to_spectral!(û, ux, tr), tr)
    return to_physical!(similar(ux), ω̂, tr)
end

# The field `field` of the snapshot `path` (a name of the file or :omega), its coordinates and time.
function snapshot_field(path, field::Symbol)
    return NCDataset(path) do ds
        if field !== :omega && !haskey(ds, String(field))
            throw(ArgumentError("the snapshot $path has no field $field; use :omega or one of $(keys(ds))"))
        end
        values = field === :omega ? snapshot_vorticity(ds) : Array(ds[String(field)][:, :])
        (x = Array(ds["x"][:]), y = Array(ds["y"][:]), values, t = ds["t"][])
    end
end

# Gradient from scripts/picture.jl in the enstrophy-cascade project.
function cyberpunk_gradient(cgrad, RGB)
    colors = [RGB(0.82, 1.0, 0.97), RGB(0x7c / 255, 0x9d / 255, 0x96 / 255),
              RGB(0x2b / 255, 0x4f / 255, 0x57 / 255), RGB(0x1e / 255, 0x1f / 255, 0x29 / 255),
              RGB(0x5a / 255, 0x0d / 255, 0x4a / 255), RGB(0xdb / 255, 0x13 / 255, 0xa7 / 255),
              RGB(0xed / 255, 0x87 / 255, 0x96 / 255), RGB(1.0, 0.9, 0.95)]
    return cgrad(colors, [0.0, 0.18, 0.38, 0.5, 0.62, 0.8, 0.92, 1.0])
end

field_colormap(field, symmetric, cyberpunk) = field === :omega ? cyberpunk : symmetric ? :balance : :viridis

# Map samples directly to image pixels, with the largest y coordinate at the top.
function field_pixels(values, range, colormap, cgrad)
    gradient = colormap isa Symbol ? cgrad(colormap) : colormap
    first(range) == last(range) && return fill(gradient[0.5], reverse(size(values)))
    return [get(gradient, values[i, j], range) for j in reverse(axes(values, 2)), i in axes(values, 1)]
end

# Use a range symmetric about zero for vorticity and for other fields that take both signs.
# The second value tells whether the range is symmetric.
function color_range(field, lo, hi)
    if field === :omega || lo < 0 < hi
        limit = max(abs(lo), abs(hi))
        iszero(limit) && (limit = one(limit))
        return (-limit, limit), true
    end
    return (lo, hi), false
end

# Spectra `names` of the SPECTRAL file `path` (nothing: every variable with the coordinate shell_k).
# Returns the record times, the shell centres without the shell k = 0, k_max, and name => (shell, time) matrix.
function read_spectra(path, names)
    return NCDataset(path) do ds
        spectra = [name for name in keys(ds) if get(ds[name].attrib, "coordinates", "") == "shell_k"]
        selected = isnothing(names) ? spectra : String.(collect(names))
        for name in selected
            haskey(ds, name) || throw(ArgumentError("$path has no variable $name; its spectra are $spectra"))
            name in spectra || throw(ArgumentError("$name in $path is not a shell spectrum (coordinate shell_k)"))
        end
        (time = Array(ds["time"][:]), k = ds["shell_k"][2:end], k_max = ds.attrib["grid_k_max"],
         spectra = [name => Array(ds[name][:, :])[2:end, :] for name in selected])
    end
end

# Index of the record nearest to `time` in `times`; the last record for `time = nothing`.
record_index(times, ::Nothing) = lastindex(times)
record_index(times, time::Real) = argmin(abs.(times .- time))

# Values for log axes: NaN replaces every value that is not positive.
log_values(v) = map(x -> x > 0 ? x : oftype(x, NaN), v)

# Diagnostics `names` of the GLOBAL file `path` (nothing: every diagnostic), as the times and name => values.
function read_global(path, names)
    return NCDataset(path) do ds
        diagnostics = [name for name in keys(ds) if name ∉ ("time", "step") && dimnames(ds[name]) == ("time",)]
        selected = isnothing(names) ? diagnostics : String.(collect(names))
        for name in selected
            name in diagnostics || throw(ArgumentError("$path has no diagnostic $name; it has $diagnostics"))
        end
        (time = Array(ds["time"][:]), values = [name => Array(ds[name][:]) for name in selected])
    end
end

# Rows and columns of a near-square layout of `n` panels.
function panel_layout(n)
    columns = ceil(Int, sqrt(n))
    return cld(n, columns), columns
end

# The data of the frames of animate_snapshots: the snapshot files, the shared colour range of `field` and,
# unless `spectrum` is nothing, the spectra and the shared spectrum-axis limits over `decades` decades.
function animation_data(outdir, field, spectrum, decades)
    files = snapshot_files(outdir)
    lo, hi = mapreduce(f -> extrema(snapshot_field(f, field).values), ((a, b), (c, d)) -> (min(a, c), max(b, d)),
                       files)
    colors = color_range(field, lo, hi)
    isnothing(spectrum) && return (; files, colors, spectra = nothing)
    spectra = read_spectra(output_file(outdir, "spectral.nc"), (spectrum,))
    values = last(only(spectra.spectra))
    top = maximum(values)
    limits = (top * 10.0^(-decades), 10 * top)
    return (; files, colors, spectra = (; spectra.time, spectra.k, spectra.k_max, values, limits))
end

# Moment of order p of the histogram with edges e and PDF P (constant in each bin): Σ_b P_b ∫ x^p dx.
histogram_moment(e, P, p) = sum(P[b] * (e[b + 1]^(p + 1) - e[b]^(p + 1)) / (p + 1) for b in eachindex(P))

# The data of the panels of plot_statistics: the separation, the orders, the bin centres and the normalised
# moment densities per order, the ratio of the histogram moment to the direct moment per order, the number
# of samples, and the running moments (n, normalised values per order) or nothing.
function statistics_plot_data(outdir, file, observable::Symbol, l::Real, p, kind::Symbol)
    kind in (:signed, :abs) || throw(ArgumentError("kind must be :signed or :abs, not :$kind"))
    path = output_file(outdir, file)
    s = read_statistics(path)
    haskey(s.observables, observable) ||
        throw(ArgumentError("$path has no observable :$observable; it has $(keys(s.observables))"))
    o = s.observables[observable]
    li = argmin(abs.(s.l .- l))
    orders = kind === :signed ? o.p_signed : o.p_abs
    selected = p === nothing ? collect(orders) : collect(p)
    q = map(selected) do v
        k = findfirst(==(v), orders)
        k === nothing && throw(ArgumentError("$path has no $kind moment of order $v for :$observable; it has $orders"))
        k
    end
    direct = (kind === :signed ? o.signed : o.abs)[q, li]
    e, P = kind === :signed ? (o.edges[li], o.pdf[li]) : (o.abs_edges[li], o.pdf_abs[li])
    x = (e[1:(end - 1)] .+ e[2:end]) ./ 2
    density = map(selected) do v
        g = (kind === :signed ? x .^ v : abs.(x) .^ v) .* P
        m = maximum(abs, g; init = 0.0)
        m > 0 ? g ./ m : g
    end
    ratio = [histogram_moment(e, P, v) / d for (v, d) in zip(selected, direct)]
    records = isdir(outdir) ? joinpath(outdir, "statistics.nc") : path
    running = nothing
    if isfile(records)
        r = records == path ? s : read_statistics(records)
        if r.mode !== :light && r.n_samples > 0 && haskey(r.observables, observable)
            ro = r.observables[observable]
            m = kind === :signed ? ro.records.moment_signed : ro.records.moment_abs
            rorders = kind === :signed ? ro.p_signed : ro.p_abs
            n = 1:size(m, 3)
            running = (n = collect(n), values = map(selected) do v
                k = findfirst(==(v), rorders)
                k === nothing && return fill(NaN, length(n))
                c = cumsum(m[k, li, :]) ./ n
                iszero(c[end]) ? c : c ./ c[end]
            end)
        end
    end
    return (; l = s.l[li], p = selected, kind, x, density, ratio, n_samples = s.n_samples, running)
end
