# Offline driver of the increment and circulation statistics: the statistics of the saved snapshots of a run
# (plan statistics.md, section Offline driver; ADR-0033, ADR-0035).

# One snapshot of outdir/fields: its path, snapshot index, time, step and run identity.
const SnapshotInfo = @NamedTuple{path::String, index::Int64, t::Float64, step::Int64, run_id::Union{Nothing,String}}

function snapshot_info(path)
    NCDataset(path) do ds
        a = ds.attrib
        run_id = haskey(a, "run_run_id") ? String(a["run_run_id"]) : nothing
        return SnapshotInfo((path, Int64(a["snapshot_index"]), Float64(ds["t"][]), Int64(ds["n"][]), run_id))
    end
end

# The snapshots of outdir/fields with t ≥ t_start, every stride-th one, in snapshot-index order. A snapshot
# with the step of the previous one (the first snapshot of a continued segment repeats the last one of the
# segment before) is a duplicate state: the selection drops it before the stride applies.
function select_snapshots(outdir, stride, t_start)
    dir = joinpath(outdir, "fields")
    isdir(dir) || throw(ArgumentError("the run directory $outdir has no fields directory"))
    names = filter(n -> startswith(n, "snap_") && endswith(n, ".nc"), readdir(dir))
    infos = sort!(map(n -> snapshot_info(joinpath(dir, n)), names); by = s -> s.index)
    unique = [s for (k, s) in enumerate(infos) if k == 1 || s.step != infos[k - 1].step]
    return filter(s -> s.t >= t_start, unique)[1:stride:end]
end

# Warn when the times of the snapshots are not equally spaced, to a relative tolerance of 10⁻³.
function check_spacing(snaps)
    length(snaps) < 3 && return nothing
    Δ = diff([s.t for s in snaps])
    mean = sum(Δ) / length(Δ)
    if maximum(Δ) - minimum(Δ) > 1e-3 * abs(mean)
        @warn "the selected snapshots are not equally spaced in time: the spacings lie in " *
              "[$(minimum(Δ)), $(maximum(Δ))]; each snapshot has the same weight in the statistics"
    end
    return nothing
end

# The run identity of the snapshots; an ArgumentError when two snapshots differ, a warning without one.
function snapshots_run_id(snaps)
    ids = unique(s.run_id for s in snaps)
    length(ids) == 1 ||
        throw(ArgumentError("the selected snapshots belong to several runs (run_id $(join(repr.(ids), ", ")))"))
    id = only(ids)
    if id === nothing
        @warn "the snapshots have no run_id (a run before the run identity); the statistics file stores run_id = \"\""
        return ""
    end
    return id
end

# Mean square ⟨f²⟩ of the real field of the spectral field f̂ (Parseval sum over the stored half plane).
function mean_square(f̂, grid)
    s = 2 * Float64(sum(abs2, f̂)) - Float64(sum(abs2, view(f̂, 1, :)))
    iseven(grid.Nx) && (s -= Float64(sum(abs2, view(f̂, size(f̂, 1), :))))
    return s
end

statistics_backend(device::Symbol) =
    device === :cpu ? CPU() : throw(ArgumentError("device must be :cpu or a KernelAbstractions backend, got :$device"))
statistics_backend(device::KernelAbstractions.Backend) = device

"""
    gather_statistics(outdir; out = "statistics_offline.nc", p = default_moments(), l = nothing, n_l = 16,
                      bins, mode = :light, device = :cpu, stride = 1, t_start = 0) -> String

Compute the increment and circulation statistics of the saved snapshots `outdir/fields/snap_*.nc` of a
run, and return the path of the statistics file.

The function selects the snapshots with time `t ≥ t_start`, in snapshot-index order, and keeps every
`stride`-th one of them, from the first. Before the selection, it drops a snapshot with the step of the
previous snapshot: a continued segment starts with a copy of the last snapshot of the segment before. For each snapshot it reads `ux` and `uy`
([`read_velocity!`](@ref)), adds one statistics sample ([`sample_statistics!`](@ref)) and stores it
([`write_statistics!`](@ref)) with `time` the snapshot time, `step` its step and `index` its snapshot
index. The [`Grid`](@ref) comes from the snapshot attributes ([`snapshot_grid`](@ref)); the function
needs no `Problem` and no forcing, and accepts both models.

- `out`: the statistics file, relative to `outdir` (an absolute path also works). The live file is
  `<out stem>_live.nc` and the log `<out stem>.log`, next to `out`.
- `p`, `l`, `n_l`, `bins`: the moment orders, the separations and the histogram edges of
  [`StatisticsWorkspace`](@ref). `bins` has no default.
- `mode`: `:light`, `:medium` or `:heavy` (see [`create_statistics`](@ref)).
- `device`: `:cpu` or a KernelAbstractions backend, for example `CUDABackend()`.
- `stride`, `t_start`: the selection above. The file stores them as the settings `stride` and `t_start`.

When `out` exists, the function continues it ([`continue_statistics`](@ref), no record dropped): the
file must have the run identity of the snapshots and the same separations, moment orders, edges, mode,
`stride` and `t_start` (an `ArgumentError` otherwise). It then adds only the selected snapshots with a
step after the `last_step` of the file. This processes the new snapshots of a run in progress.

The function has no sampling period check: it has no forcing. It appends one line per snapshot with the
root-mean-square velocity ``U_\\mathrm{rms} = \\langle |\\mathbf{u}|^2 \\rangle^{1/2}`` to the log
instead. It warns when the selected snapshot times are not equally spaced (relative tolerance 10⁻³) and
when the snapshots have no `run_id`. It throws an `ArgumentError` when no snapshot is selected, when the
selected snapshots carry different `run_id` values, and for `stride < 1` or `t_start < 0`.

The function allocates one [`StatisticsWorkspace`](@ref) and one [`StatisticsAccumulator`](@ref) per
call, and two spectral velocity fields on `device`.
"""
function gather_statistics(outdir; out = "statistics_offline.nc", p = default_moments(), l = nothing,
                           n_l::Integer = 16, bins = nothing, mode::Symbol = :light, device = :cpu,
                           stride::Integer = 1, t_start::Real = 0)
    stride >= 1 || throw(ArgumentError("stride must be at least 1, got $stride"))
    (t_start >= 0 && isfinite(t_start)) || throw(ArgumentError("t_start must be finite and nonnegative, got $t_start"))
    mode in STATISTICS_MODES || throw(ArgumentError("the statistics mode must be one of $STATISTICS_MODES, got :$mode"))
    bins === nothing && throw(ArgumentError("gather_statistics needs histogram edges: give bins = (observable = bins per l, …)"))
    backend = statistics_backend(device)
    snaps = select_snapshots(outdir, Int(stride), Float64(t_start))
    isempty(snaps) && throw(ArgumentError("the run directory $outdir has no snapshot with t ≥ $t_start"))
    run_id = snapshots_run_id(snaps)
    check_spacing(snaps)

    grid = snapshot_grid(first(snaps).path; backend)
    T = typeof(grid.Lx)
    sw = StatisticsWorkspace(grid; p, l, n_l, bins)
    acc = StatisticsAccumulator(sw)
    fields = (ux = KernelAbstractions.zeros(backend, Complex{T}, grid.Nx ÷ 2 + 1, grid.Ny),
              uy = KernelAbstractions.zeros(backend, Complex{T}, grid.Nx ÷ 2 + 1, grid.Ny))

    path = joinpath(outdir, out)
    stem = splitext(path)[1]
    parameters = NCDataset(file_attributes, first(snaps).path)
    keywords = (mode, parameters, run_id, settings = (stride = Int64(stride), t_start = Float64(t_start)),
                live = stem * "_live.nc")
    sf = isfile(path) ? continue_statistics(path, acc; keywords...) : create_statistics(path, acc; keywords...)
    try
        open(stem * ".log", "a") do log
            new = filter(s -> s.step > sf.last_step, snaps)
            println(log, "gather_statistics: $(length(new)) new of $(length(snaps)) selected snapshots ",
                    "(stride $stride, t_start $t_start, $mode mode, device $(nameof(typeof(backend))))")
            for s in new
                read_velocity!(fields, grid, sw.transforms, sw.buffer, s.path)
                U = sqrt((mean_square(fields.ux, grid) + mean_square(fields.uy, grid)))
                println(log, "snapshot $(s.index): t = $(s.t), step $(s.step), U_rms = $U")
                flush(log)
                sample_statistics!(acc, fields.ux, fields.uy, sw)
                write_statistics!(sf, acc; time = s.t, step = s.step, index = s.index)
            end
        end
    finally
        close(sf)
    end
    return path
end
