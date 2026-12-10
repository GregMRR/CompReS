# Online driver of the increment and circulation statistics: the output class STATISTICS, its sampling rule,
# the asynchronous CPU sample and the sampling period check (plan statistics.md, sections Online driver and
# Sampling period check; ADR-0033, ADR-0035).

const STATISTICS_DEVICES = (:stepper, :cpu_async)

"""
    StatisticsOutput(; period, p = default_moments(), l = nothing, n_l = 16, bins, mode = :light,
               device = :stepper, t_start = 0)

The setting of the output class STATISTICS of a [`Simulation`](@ref): [`run!`](@ref) adds one statistics
sample ([`sample_statistics!`](@ref)) of the velocity increments and the circulation per period, and stores
it in `outdir/statistics.nc` and the live file `outdir/statistics_live.nc` ([`write_statistics!`](@ref)).

- `period`: the sampling period in time units. The samples lie at the steps nearest to the multiples
  ``jP`` of the period ``P`` (see [`run!`](@ref)).
- `p`, `l`, `n_l`, `bins`: the moment orders, the separations and the histogram edges of
  [`StatisticsWorkspace`](@ref). `bins` has no default. A path of a bins file ([`estimate_bins`](@ref))
  is stored as an absolute path; the constructor throws an `ArgumentError` when the file does not exist.
- `mode`: `:light`, `:medium` or `:heavy` (see [`create_statistics`](@ref)).
- `device`: `:stepper` samples on the device of the time stepper, between two steps. `:cpu_async`, with a
  GPU stepper only, copies ``\\hat u_x, \\hat u_y`` to the host and samples on the CPU in a task while the
  GPU steps; at most one sample is pending. It needs `Threads.nthreads() ≥ 2`.
- `t_start`: the time of the first sample. Samples before it are skipped, for example the spin-up.

The constructor throws an `ArgumentError` for `period ≤ 0`, no `bins`, an invalid `p` table
([`moment_orders`](@ref)), `n_l < 2`, an unknown `mode` or `device`, `t_start < 0`, and `:cpu_async`
with fewer than 2 threads. [`Simulation`](@ref) checks the edges against the grid, and throws an
`ArgumentError` for `:cpu_async` with a CPU stepper.
"""
struct StatisticsOutput{PT,LT,BT}
    period::Float64
    p::PT
    l::LT
    n_l::Int
    bins::BT
    mode::Symbol
    device::Symbol
    t_start::Float64
end

function StatisticsOutput(; period::Real, p = default_moments(), l = nothing, n_l::Integer = 16, bins = nothing,
                    mode::Symbol = :light, device::Symbol = :stepper, t_start::Real = 0)
    (period > 0 && isfinite(period)) || throw(ArgumentError("the statistics period must be positive, got $period"))
    bins === nothing &&
        throw(ArgumentError("StatisticsOutput needs histogram edges: give bins = (observable = bins per l, …)"))
    bins isa AbstractString && (isfile(bins) || throw(ArgumentError("no bins file $bins")); bins = abspath(bins))
    moment_orders(p)
    n_l >= 2 || throw(ArgumentError("n_l must be at least 2, got $n_l"))
    mode in STATISTICS_MODES || throw(ArgumentError("the statistics mode must be one of $STATISTICS_MODES, got :$mode"))
    device in STATISTICS_DEVICES ||
        throw(ArgumentError("the statistics device must be one of $STATISTICS_DEVICES, got :$device"))
    (t_start >= 0 && isfinite(t_start)) || throw(ArgumentError("t_start must be finite and nonnegative, got $t_start"))
    device === :cpu_async && Threads.nthreads() < 2 &&
        throw(ArgumentError("device = :cpu_async needs Threads.nthreads() ≥ 2; this session has " *
                            "$(Threads.nthreads()) (start Julia with -t 2 or more)"))
    return StatisticsOutput(Float64(period), p, l, Int(n_l), bins, mode, device, Float64(t_start))
end

# The state of the STATISTICS output of a run: the core workspace and accumulator, the host copies of the
# velocity (:cpu_async only), the mean forced wavenumber of the sampling period check (NaN without forcing),
# and per segment the open file, the pending task, the period index of the last sample and the warning flag.
mutable struct StatisticsDriver{SW<:StatisticsWorkspace,A<:StatisticsAccumulator,H}
    const setting::StatisticsOutput
    const workspace::SW
    const accumulator::A
    const host::H
    const k_forcing::Float64
    file::Union{Nothing,StatisticsFile}
    task::Union{Nothing,Task}
    last_index::Int64
    warned::Bool
end

# Mean |k| over the stored modes for additive forcing and over the representatives for fixed-amplitude
# forcing. A forcing without modes returns NaN.
mean_forced_wavenumber(grid, forcing::ModeForcing) = mean_forced_wavenumber(grid, forcing.modes.index)
mean_forced_wavenumber(grid, forcing::FixedAmplitudeForcing) = mean_forced_wavenumber(grid, forcing.index)
mean_forced_wavenumber(grid, forcing) = NaN

function mean_forced_wavenumber(grid, indices::AbstractVector{<:Integer})
    k = sqrt.(Array(grid.k2)[Array(indices)])
    return isempty(k) ? NaN : Float64(sum(k) / length(k))
end

# The driver of the setting s for a run on grid. :stepper reuses the scratch `ws.statistics` and the buffer
# `ws.physical.ux`; :cpu_async builds a CPU grid with its own transforms and buffers.
function StatisticsDriver(s::StatisticsOutput, grid::Grid{T}, forcing, ws) where {T}
    if s.device === :stepper
        sw = StatisticsWorkspace(grid; s.p, s.l, s.n_l, s.bins, transforms = ws.transforms, scratch = ws.statistics,
                                 buffer = ws.physical.ux)
        host = nothing
    else
        grid.backend isa CPU &&
            throw(ArgumentError("device = :cpu_async needs a GPU stepper; a CPU run uses device = :stepper"))
        cpu = Grid(; Lx = grid.Lx, Ly = grid.Ly, Nx = grid.Nx, Ny = grid.Ny, T, backend = CPU())
        sw = StatisticsWorkspace(cpu; s.p, s.l, s.n_l, s.bins)
        host = (ux = zeros(Complex{T}, grid.Nx ÷ 2 + 1, grid.Ny), uy = zeros(Complex{T}, grid.Nx ÷ 2 + 1, grid.Ny))
    end
    return StatisticsDriver(s, sw, StatisticsAccumulator(sw), host, mean_forced_wavenumber(grid, forcing), nothing,
                            nothing, Int64(-1), false)
end

statistics_driver(outputs, grid, forcing, ws) =
    haskey(outputs, :STATISTICS) ? StatisticsDriver(outputs.STATISTICS, grid, forcing, ws) : nothing

statistics_path(outdir) = joinpath(outdir, "statistics.nc")
statistics_live_path(outdir) = joinpath(outdir, "statistics_live.nc")

# Uncompressed size in bytes of one record of the medium or heavy file (plan statistics.md, Modes).
function record_bytes(acc::StatisticsAccumulator, mode::Symbol)
    mode === :light && return 0
    n_l = length(acc.l)
    bytes = 3 * 8
    for oa in acc.observables
        n_p = length(oa.signed) + length(oa.abs)
        bytes += n_l * 8 * (n_p * (length(oa.directions) == 2 ? 3 : 1) + 3)
        mode === :heavy && (bytes += n_l * 8 * size(oa.hist, 1))
    end
    return bytes
end

statistics_segment_keywords(s, outdir, problem, run_id, run) =
    (mode = s.mode, parameters = parameters(problem; run), run_id,
     settings = (period = s.period, t_start = s.t_start), live = statistics_live_path(outdir))

# Reject an incompatible existing statistics file before other output files are opened for writing.
function preflight_statistics(d::StatisticsDriver, outdir, problem, state, run_id, run)
    path = statistics_path(outdir)
    isfile(path) || return nothing
    keywords = statistics_segment_keywords(d.setting, outdir, problem, run_id, run)
    attrs = statistics_attributes(keywords.parameters, keywords.run_id, keywords.mode, keywords.settings, -1, d.accumulator)
    NCDataset(path) do ds
        check_statistics_restart(ds, path, d.accumulator, attrs, keywords.mode, state.n)
    end
    return nothing
end

# Open the statistics file of a segment: a new file for a new run or a continued run without one, else
# continue the file from step n₀ = state.n (ADR-0035). Return a line for the runtime log.
function open_statistics!(d::StatisticsDriver, outdir, problem, state, Δt, run_id, run, new_run::Bool)
    s = d.setting
    acc = d.accumulator
    path = statistics_path(outdir)
    keywords = statistics_segment_keywords(s, outdir, problem, run_id, run)
    d.file, d.task, d.warned = nothing, nothing, false
    if new_run || !isfile(path)
        reset_running!(acc)
        Δt = Float64(Δt)
        j_start = ceil(Int, (s.t_start - Δt / 2) / s.period)
        last_index = max(period_index(Float64(state.t), s.period, Δt), j_start - 1)
        d.file = create_statistics(path, acc; keywords..., last_index)
    else
        d.file = continue_statistics(path, acc; keywords..., n₀ = state.n)
    end
    d.last_index = d.file.last_index
    kB = round(record_bytes(acc, s.mode) / 1000; sigdigits = 3)
    return "statistics: $(s.mode) mode, device $(s.device), period $(s.period), t_start $(s.t_start), " *
           "$(acc.n_samples) samples in the file, last_index $(d.last_index)" *
           (s.mode === :light ? "\n" : ", about $kB kB per sample before compression\n")
end

# Root-mean-square velocity ⟨|u|²⟩^{1/2}, the grid mean without density weight (Parseval sum over the modes).
rms_speed(state, ws) =
    sqrt(mode_sum((kx, ky, ax, ay, bx, by) -> velocity_product(ax, ay, ax, ay), state.fields, state.fields, ws))

# Sampling period check: warn once per segment when the period lies outside [0.1, 1]·T_eddy,
# T_eddy = 2π/(k̄_f U_rms). Skip without forcing and at U_rms = 0.
function check_sampling_period!(d::StatisticsDriver, state, ws)
    (d.warned || isnan(d.k_forcing)) && return nothing
    U = Float64(rms_speed(state, ws))
    U > 0 || return nothing
    T_eddy = 2π / (d.k_forcing * U)
    P = d.setting.period
    if !(T_eddy / 10 <= P <= T_eddy)
        @warn "the statistics period $P lies outside [0.1, 1]·T_eddy = [$(T_eddy / 10), $T_eddy] " *
              "(T_eddy = 2π/(k̄_f U_rms), k̄_f = $(d.k_forcing), U_rms = $U at t = $(state.t))"
        d.warned = true
    end
    return nothing
end

# One sample of the CPU task: the core on the host copies, then the file and the live file.
function async_sample!(acc, host, sw, file, t, n, j)
    sample_statistics!(acc, host.ux, host.uy, sw)
    write_statistics!(file, acc; time = t, step = n, index = j)
    return nothing
end

# Wait for the pending CPU sample, timed as "STATISTICS wait"; a failed task throws a TaskFailedException.
function wait_statistics!(d::StatisticsDriver, timer)
    task = d.task
    task === nothing && return nothing
    d.task = nothing
    @timeit timer "STATISTICS wait" wait(task)
    return nothing
end

# Take a statistics sample at the step at time t (Float64) when its period index exceeds last_index.
function statistics_step!(d::StatisticsDriver, state, ws, timer, t::Float64, Δt::Float64)
    j = period_index(t, d.setting.period, Δt)
    j > d.last_index || return nothing
    d.host === nothing || wait_statistics!(d, timer)
    @timeit timer "STATISTICS" begin
        check_sampling_period!(d, state, ws)
        (; ux, uy) = state.fields
        if d.host === nothing
            sample_statistics!(d.accumulator, ux, uy, d.workspace)
            write_statistics!(d.file, d.accumulator; time = t, step = state.n, index = j)
        else
            copyto!(d.host.ux, ux)
            copyto!(d.host.uy, uy)
            d.task = Threads.@spawn async_sample!($(d.accumulator), $(d.host), $(d.workspace), $(d.file), $t,
                                                  $(state.n), $j)
        end
    end
    d.last_index = j
    return nothing
end

# Close the file of the segment. A pending task (only after an error) is waited for first; its own error
# goes to the log, so that the error of the run propagates.
function close_statistics!(d::StatisticsDriver)
    if d.task !== nothing
        task, d.task = d.task, nothing
        try
            wait(task)
        catch e
            @error "the pending statistics sample failed" exception = e
        end
    end
    d.file === nothing || close(d.file)
    d.file = nothing
    return nothing
end
