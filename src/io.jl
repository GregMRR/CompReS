# NetCDF output of the classes GLOBAL, SPECTRAL and FIELDS, parameter files and restart (WP-12, ADR-0009, ADR-0024).

"""
    Output(; period, diagnostics = nothing)

The sampling setting of one output class: the sampling `period` in time units and, for the classes GLOBAL
and SPECTRAL, the names of the diagnostics to write. `diagnostics = nothing` selects the defaults of the
model ([`default_diagnostics`](@ref)); [`selected_diagnostics`](@ref) resolves it. The class FIELDS takes
no diagnostics. The constructor throws an `ArgumentError` for `period ≤ 0`.
"""
struct Output
    period::Float64
    diagnostics::Union{Nothing,Vector{Symbol}}
end

function Output(; period::Real, diagnostics = nothing)
    period > 0 || throw(ArgumentError("the output period must be positive, got $period"))
    return Output(Float64(period), isnothing(diagnostics) ? nothing : Symbol.(collect(diagnostics)))
end

"""
    selected_diagnostics(output::Output, class::Symbol, model) -> Vector{Pair{Symbol,Diagnostic}}

The diagnostics that `output` selects for the output class `class` (`:GLOBAL` or `:SPECTRAL`) of `model`,
as [`select_diagnostics`](@ref) returns them. The writers [`open_global`](@ref) and
[`open_spectral`](@ref) take this vector.
"""
selected_diagnostics(output::Output, class::Symbol, model) =
    select_diagnostics(class, something(output.diagnostics, default_diagnostics(class, model)))

# --- Parameters -----------------------------------------------------------------------------------------

# Nested table of the scalar parameters of the parameter struct `x`: numbers, booleans and strings, and the
# tables of nested parameter structs of this package. Arrays, the backend and the names in `skip` are left out.
function parameter_table(x; skip = ())
    table = Dict{String,Any}("type" => string(nameof(typeof(x))))
    for name in fieldnames(typeof(x))
        name in skip && continue
        value = getfield(x, name)
        if value isa Union{Number,Bool,AbstractString}
            table[string(name)] = value
        elseif value isa Symbol
            table[string(name)] = string(value)
        elseif parentmodule(typeof(value)) === CompReS && !(value isa AbstractArray)
            table[string(name)] = parameter_table(value)
        end
    end
    return table
end

forcing_parameters(f) = parameter_table(f; skip = keys(forcing_state(f)))
forcing_parameters(f::FixedAmplitudeForcing) = Dict{String,Any}(
    "type" => "FixedAmplitudeForcing", "amplitude" => f.amplitude, "τ_r" => f.τ_r, "seed" => f.seed)

"""
    parameters(problem; run = (;)) -> Dict{String,Any}

The parameters of `problem` as a nested table with the sections `float_type`, `model` (including its
equation of state), `grid` and `forcing`, and `run` when the `NamedTuple` `run` is not empty (the settings of
the driver, for example the scheme and the time step; its values are numbers or strings). Each parameter
struct gives its scalar fields and its name under `type`; arrays and the state of the forcing are left out.
[`write_parameters`](@ref) and the NetCDF writers write this table.
"""
function parameters(problem; run::NamedTuple = (;))
    table = Dict{String,Any}("float_type" => string(typeof(problem.grid.Lx)),
                             "model" => parameter_table(problem.model),
                             "grid" => parameter_table(problem.grid),
                             "forcing" => forcing_parameters(problem.forcing))
    isempty(run) || (table["run"] = Dict{String,Any}(string(k) => v for (k, v) in pairs(run)))
    return table
end

"""
    write_parameters(path, problem; run = (;)) -> path

Write [`parameters`](@ref)`(problem; run)` to the TOML file `path`, the human-readable copy of ADR-0009.
"""
function write_parameters(path, problem; run::NamedTuple = (;))
    open(path, "w") do io
        TOML.print(io, parameters(problem; run); sorted = true)
    end
    return path
end

# NetCDF attribute value of a parameter: booleans become 0 or 1.
attribute_value(v::Bool) = Int8(v)
attribute_value(v) = v

# Write the nested table as global attributes; the attribute name joins the keys with "_".
function set_attributes!(ds, table, prefix = "")
    for (key, value) in table
        name = isempty(prefix) ? key : string(prefix, "_", key)
        value isa AbstractDict ? set_attributes!(ds, value, name) : (ds.attrib[name] = attribute_value(value))
    end
    return ds
end

# New NetCDF file at `path` with the parameters of `problem` as global attributes, plus the class and period.
function create_file(path, problem, class, period, run)
    ds = NCDataset(path, "c")
    set_attributes!(ds, parameters(problem; run))
    ds.attrib["output_class"] = String(class)
    isnothing(period) || (ds.attrib["period"] = Float64(period))
    return ds
end

# --- GLOBAL and SPECTRAL files --------------------------------------------------------------------------

"""
    open_global(path, problem, diagnostics; period, run = (;)) -> NCDataset

Create the NetCDF file `path` of the output class GLOBAL and return it open. `diagnostics` is the vector
that [`selected_diagnostics`](@ref) returns. The file has the unlimited dimension `time` and, along it, the
variables `time` (the time `t`), `step` (the step number `n`) and one variable per diagnostic, in the float
type `T` of the grid. The global attributes hold the [`parameters`](@ref) with the keys of each table joined
by `_` (for example `model_ν`, `forcing_seed`), `output_class` and `period`.

[`write_global!`](@ref) appends one record per call; the caller closes the file with `close`.
"""
function open_global(path, problem, diagnostics; period::Real, run::NamedTuple = (;))
    T = typeof(problem.grid.Lx)
    ds = create_file(path, problem, :GLOBAL, period, run)
    defDim(ds, "time", Inf)
    defVar(ds, "time", T, ("time",))
    defVar(ds, "step", Int64, ("time",))
    for (name, _) in diagnostics
        defVar(ds, String(name), T, ("time",))
    end
    return ds
end

"""
    write_global!(ds, state, problem, workspace, diagnostics) -> ds

Append one record of the GLOBAL file `ds` of [`open_global`](@ref): the time and step of `state` and the
value of every diagnostic in `diagnostics`, called as `d(state, problem, workspace)`. The values
that a diagnostic reads from the workspace (the injection rates, ADR-0016) are `NaN` before the first step;
the file stores them as plain values. The function flushes the file to disk.
"""
function write_global!(ds, state, problem, workspace, diagnostics)
    i = ds.dim["time"] + 1
    ds["time"][i] = state.t
    ds["step"][i] = state.n
    for (name, d) in diagnostics
        ds[String(name)][i] = d(state, problem, workspace)
    end
    sync(ds)
    return ds
end

"""
    open_spectral(path, problem, diagnostics; period, run = (;)) -> NCDataset

Create the NetCDF file `path` of the output class SPECTRAL and return it open. The file has the unlimited
dimension `time` and the dimension `shell`, with one entry per shell of the grid. The variables are `time` and
`step` as in [`open_global`](@ref); the shell coordinates `shell_k` (centres) and `shell_edge` (upper edges) in
the type `T` of the grid; the mode counts `shell_count` (retained modes) and `shell_count_all` (all grid
modes); and one variable `(shell, time)` per diagnostic. The attribute `coordinates` of a diagnostic variable
names its coordinate variable, as the [`Diagnostic`](@ref) fixes it. The global attributes are those of
[`open_global`](@ref).

[`write_spectral!`](@ref) appends one record per call; the caller closes the file with `close`.
"""
function open_spectral(path, problem, diagnostics; period::Real, run::NamedTuple = (;))
    grid = problem.grid
    T = typeof(grid.Lx)
    ds = create_file(path, problem, :SPECTRAL, period, run)
    defDim(ds, "time", Inf)
    defDim(ds, "shell", length(grid.shell_k))
    defVar(ds, "time", T, ("time",))
    defVar(ds, "step", Int64, ("time",))
    defVar(ds, "shell_k", T, ("shell",))[:] = grid.shell_k
    defVar(ds, "shell_edge", T, ("shell",))[:] = grid.shell_edge
    defVar(ds, "shell_count", Int64, ("shell",))[:] = grid.shell_count
    defVar(ds, "shell_count_all", Int64, ("shell",))[:] = grid.shell_count_all
    for (name, d) in diagnostics
        v = defVar(ds, String(name), T, ("shell", "time"))
        v.attrib["coordinates"] = String(d.coordinate)
    end
    return ds
end

"""
    write_spectral!(ds, state, problem, workspace, diagnostics) -> ds

Append one record to the SPECTRAL file `ds` of [`open_spectral`](@ref): the time and step of `state` and the
shell vector of every diagnostic in `diagnostics`. The function flushes the file to disk.
"""
function write_spectral!(ds, state, problem, workspace, diagnostics)
    i = ds.dim["time"] + 1
    ds["time"][i] = state.t
    ds["step"][i] = state.n
    for (name, d) in diagnostics
        ds[String(name)][:, i] = d(state, problem, workspace)
    end
    sync(ds)
    return ds
end

# --- FIELDS snapshots and restart -----------------------------------------------------------------------

# Forcing state in the NetCDF file: a complex vector becomes the variable (complex, index) of real parts and
# imaginary parts; a real scalar becomes a scalar variable.
function write_forcing_value!(ds, name, z::AbstractVector{<:Complex{T}}) where {T}
    haskey(ds.dim, "complex") || defDim(ds, "complex", 2)
    defDim(ds, name * "_index", length(z))
    defVar(ds, name, T, ("complex", name * "_index"))[:, :] = Array(reinterpret(reshape, T, z))
end

write_forcing_value!(ds, name, x::AbstractFloat) = (defVar(ds, name, typeof(x), ())[] = x)
write_forcing_value!(ds, name, x::Bool) = (defVar(ds, name, Int8, ())[] = Int8(x))

function write_forcing_value!(ds, name, x::AbstractVector{T}) where {T<:Union{Int64,UInt64}}
    dim = name * "_index"
    defDim(ds, dim, length(x))
    defVar(ds, name, T, (dim,))[:] = x
    return nothing
end

read_forcing_value(ds, name, ::AbstractVector{Complex{T}}) where {T} =
    Vector(reinterpret(reshape, Complex{T}, Array{T}(ds[name][:, :])))

read_forcing_value(ds, name, ::T) where {T<:AbstractFloat} = T(ds[name][])

snapshot_forcing_values(f) = forcing_state(f)

function snapshot_forcing_values(f::FixedAmplitudeForcing)
    (; mode_i, mode_j, clock_words, started, t_reset) = forcing_state(f)
    return (; mode_i, mode_j, clock_words, started, t_reset)
end

"""
    write_snapshot(dir, index, state, problem, workspace; run = (;)) -> path

Write the FIELDS snapshot number `index` of `state` to `dir/snap_NNNNNN.nc` (`NNNNNN` is `index`, zero-padded
to six digits) and return the path. `dir` must exist. The snapshot is the only restart input (ADR-0009).

The dimensions are `x` (`Nx`) and `y` (`Ny`). The variables, in the float type `T` of the grid, are the
coordinates `x` and `y`; the physical-space fields of the state, `ux`, `uy` and, compressible model only,
`rho`, of size `(x, y)`; the time `t`; the step `n` (`Int64`); and the [`forcing_state`](@ref) of
`problem.forcing` as the variables `forcing_<name>`. A complex vector is stored with the dimension
`complex` of size 2 (real part, imaginary part). [`FixedAmplitudeForcing`](@ref) stores the target in
the attribute `forcing_amplitude` and the mode labels and redraw clock in integer variables. The
attributes are those of [`open_global`](@ref) with
`output_class = "FIELDS"` and no `period`, plus `snapshot_index = index` (`Int64`), which [`restart!`](@ref)
reads to continue the numbering. The function overwrites `workspace.physical`.
"""
function write_snapshot(dir, index::Integer, state, problem, workspace; run::NamedTuple = (;))
    grid = problem.grid
    T = typeof(grid.Lx)
    path = joinpath(dir, "snap_$(lpad(index, 6, '0')).nc")
    ds = create_file(path, problem, :FIELDS, nothing, run)
    ds.attrib["snapshot_index"] = Int64(index)
    try
        defDim(ds, "x", grid.Nx)
        defDim(ds, "y", grid.Ny)
        defVar(ds, "x", T, ("x",))[:] = T(grid.Lx) .* (0:(grid.Nx - 1)) ./ grid.Nx
        defVar(ds, "y", T, ("y",))[:] = T(grid.Ly) .* (0:(grid.Ny - 1)) ./ grid.Ny
        for name in keys(state.fields)
            f = workspace.physical[name]
            to_physical!(f, state.fields[name], workspace.transforms)
            defVar(ds, String(name), T, ("x", "y"))[:, :] = Array(f)
        end
        defVar(ds, "t", T, ())[] = state.t
        defVar(ds, "n", Int64, ())[] = state.n
        for (name, value) in pairs(snapshot_forcing_values(problem.forcing))
            write_forcing_value!(ds, "forcing_$name", value)
        end
    finally
        close(ds)
    end
    return path
end

"""
    read_snapshot!(state, problem, workspace, path; upscale = false, restore_forcing = true) -> state

Restore `state` and the forcing state of `problem.forcing` from the snapshot `path` of [`write_snapshot`](@ref).
The function transforms the physical fields to spectral space and truncates them to the Galerkin truncation,
sets `state.t` and `state.n`, and calls [`set_forcing_state!`](@ref). The restored fields equal the saved ones
to `‖û_restart − û‖₂/‖û‖₂ ≤ 10·eps(T)` (ADR-0014, ADR-0015); with the forcing state, the seed and the step,
the forcing sequence continues exactly (ADR-0007). `problem` must have the grid size, the fields and the
forcing type (and seed) of the run that wrote the file. The function overwrites `workspace.physical`, and
throws an `ArgumentError` otherwise.

For [`FixedAmplitudeForcing`](@ref), a plain restart also checks the box, float type, amplitude, period and
forced wavevectors. It restores the redraw clock exactly and the velocity to the tolerance above.
With `restore_forcing = false`, the snapshot must have the same model and evolved fields. The function
restores the flow, time and step, and initializes the destination forcing afresh. With `upscale = false`,
this option requires the same grid and float type. A custom forcing with mutable state implements
`reset_forcing!` to support this option on a reused simulation.

**Upscaling** (`upscale = true`, ADR-0031). The snapshot may come from another grid size of the same box
(`Lx`, `Ly`) and another float type. The function copies each Fourier mode
``\\hat f(\\mathbf{k}) = \\langle f\\, e^{-i\\mathbf{k}\\cdot\\mathbf{x}} \\rangle`` of the snapshot to the same
wavevector of `problem.grid`, sets every other mode to zero (Fourier padding), and applies [`truncate!`](@ref)
and [`enforce_hermitian!`](@ref). A refinement keeps every mode; a coarsening removes the modes outside the
new Galerkin truncation. The forcing rules change:

- another seed: a warning; the function restores the forcing state, and the run continues with the new seed;
- another forcing type or another number of forced modes: a warning; the forcing keeps its current state.

For [`FixedAmplitudeForcing`](@ref), a different support, period or source forcing type gives a warning and
starts the destination clock afresh. Matching support maps by integer wavevector, and retains the redraw
clock if the period is unchanged. Other forcing types compare the mode count. The function throws an
`ArgumentError` for another box or a missing field.
"""
function read_snapshot!(state, problem, workspace, path; upscale::Bool = false, restore_forcing::Bool = true)
    NCDataset(path) do ds
        load_snapshot!(state, problem, workspace, ds, path; upscale, restore_forcing)
    end
    return state
end

function snapshot_attribute(ds, name, path)
    haskey(ds.attrib, name) || throw(ArgumentError("the snapshot $path lacks the attribute $name"))
    return ds.attrib[name]
end

function snapshot_integer(value, name, path)
    value isa Integer && 0 <= value <= typemax(Int) ||
        throw(ArgumentError("the snapshot $path has an invalid $name: $value"))
    return Int(value)
end

function snapshot_scalar(ds, name, path)
    haskey(ds, name) && ndims(ds[name]) == 0 ||
        throw(ArgumentError("the snapshot $path lacks the scalar $name"))
    return ds[name][]
end

function check_snapshot_fields(ds, path, state, model, dims; strict)
    fields = keys(state.fields)
    if strict
        snapshot_attribute(ds, "output_class", path) == "FIELDS" ||
            throw(ArgumentError("the file $path is not a FIELDS snapshot"))
        saved_model = snapshot_attribute(ds, "model_type", path)
        saved_model == string(nameof(typeof(model))) ||
            throw(ArgumentError("the snapshot $path has model $saved_model, the run $(nameof(typeof(model)))"))
        haskey(ds, "rho") == (:rho in fields) ||
            throw(ArgumentError("the snapshot $path has a different evolved field set from $fields"))
    end
    for field in fields
        name = String(field)
        haskey(ds, name) || throw(ArgumentError("the snapshot $path lacks the field $name"))
        size(ds[name]) == dims ||
            throw(ArgumentError("the field $name of the snapshot $path has size $(size(ds[name])), expected $dims"))
    end
    return nothing
end

function load_snapshot!(state, problem, workspace, ds, path; upscale, restore_forcing)
    grid, forcing = problem.grid, problem.forcing
    T = typeof(grid.Lx)
    strict = !restore_forcing || forcing isa FixedAmplitudeForcing
    dims = (snapshot_integer(snapshot_attribute(ds, "grid_Nx", path), "grid_Nx", path),
            snapshot_integer(snapshot_attribute(ds, "grid_Ny", path), "grid_Ny", path))
    all(>(0), dims) || throw(ArgumentError("the snapshot $path has invalid grid dimensions $dims"))
    upscale || dims == (grid.Nx, grid.Ny) ||
        throw(ArgumentError("the snapshot $path was written for another grid size: $dims"))
    if upscale || strict
        box = (snapshot_attribute(ds, "grid_Lx", path), snapshot_attribute(ds, "grid_Ly", path))
        expected = (grid.Lx, grid.Ly)
        all(x -> x isa Real && isfinite(x) && x > 0, box) ||
            throw(ArgumentError("the snapshot $path has invalid box $box"))
        box_matches = upscale ? all(isapprox.(box, expected; rtol = 1e-6)) : box == expected
        box_matches || throw(ArgumentError("the snapshot $path has the box $box, the run $expected"))
    end
    if strict && !upscale
        saved_type = snapshot_attribute(ds, "float_type", path)
        saved_type == string(T) || throw(ArgumentError("the snapshot $path has float type $saved_type, the run $T"))
    end
    check_snapshot_fields(ds, path, state, problem.model, dims; strict)
    saved_time = snapshot_scalar(ds, "t", path)
    saved_time isa Real && isfinite(T(saved_time)) ||
        throw(ArgumentError("the snapshot $path has invalid time $saved_time"))
    saved_step = snapshot_integer(snapshot_scalar(ds, "n", path), "step", path)
    saved_forcing = restore_forcing ? prepare_forcing_restore(forcing, ds, path; upscale) : Val(:reset)
    if upscale
        for name in keys(state.fields)
            f̂ = state.fields[name]
            copyto!(f̂, padded_spectrum(Array(ds[String(name)][:, :]), grid))
            truncate!(f̂, grid)
            enforce_hermitian!(f̂, grid)
        end
    else
        read_velocity!(state.fields, grid, workspace.transforms, workspace.physical.ux, ds)
        haskey(state.fields, :rho) &&
            read_field!(state.fields.rho, grid, workspace.transforms, workspace.physical.rho, ds, "rho")
    end
    apply_forcing_restore!(forcing, saved_forcing)
    state.t = T(saved_time)
    state.n = saved_step
    return state
end

# Spectral field f̂ on `grid` of the physical field `name` of the snapshot ds: host read, copy to the device
# buffer, to_spectral! and truncate!.
function read_field!(f̂, grid, transforms, buffer, ds, name)
    size(ds[name]) == (grid.Nx, grid.Ny) ||
        throw(ArgumentError("the field $name of the snapshot has the size $(size(ds[name])), the grid ($(grid.Nx), $(grid.Ny))"))
    copyto!(buffer, Array(ds[name][:, :]))
    to_spectral!(f̂, buffer, transforms)
    truncate!(f̂, grid)
    return f̂
end

"""
    read_velocity!(fields, grid, transforms, buffer, path) -> fields

Read the velocity `ux`, `uy` of the snapshot `path` of [`write_snapshot`](@ref) into the spectral fields
`fields.ux` and `fields.uy` on `grid`. For each component, the function reads the physical field on the host,
copies it to the real device array `buffer` (size `(Nx, Ny)`), transforms it with [`to_spectral!`](@ref) and
applies [`truncate!`](@ref). `transforms` are the [`Transforms`](@ref) of `grid`. The function reads no time,
step or forcing state, and needs no `Problem`; [`read_snapshot!`](@ref) uses the same code for a plain restart.
It overwrites `buffer`, and throws an `ArgumentError` when the snapshot has another grid size.
`path` can also be an open `NCDataset`.
"""
function read_velocity!(fields, grid, transforms, buffer, ds::NCDataset)
    read_field!(fields.ux, grid, transforms, buffer, ds, "ux")
    read_field!(fields.uy, grid, transforms, buffer, ds, "uy")
    return fields
end

read_velocity!(fields, grid, transforms, buffer, path::AbstractString) =
    NCDataset(ds -> read_velocity!(fields, grid, transforms, buffer, ds), path)

"""
    snapshot_grid(path; backend = CPU()) -> Grid

The [`Grid`](@ref) of the run that wrote the snapshot `path`, on `backend`: the box `grid_Lx`, `grid_Ly`, the
size `grid_Nx`, `grid_Ny` and the float type `float_type` of the snapshot attributes. The function throws an
`ArgumentError` for a float type other than `Float32` or `Float64`.
"""
function snapshot_grid(path; backend = CPU())
    NCDataset(path) do ds
        a = ds.attrib
        name = a["float_type"]
        T = name == "Float64" ? Float64 : name == "Float32" ? Float32 :
            throw(ArgumentError("the snapshot $path has the float type $name; expected Float32 or Float64"))
        return Grid(; Lx = Float64(a["grid_Lx"]), Ly = Float64(a["grid_Ly"]), Nx = Int(a["grid_Nx"]),
                    Ny = Int(a["grid_Ny"]), T, backend)
    end
end

"""
    read_run_id(path) -> Union{String,Nothing}

The run identity `run_id` of the NetCDF file `path` (the attribute `run_run_id`), or `nothing` when the file
has none (files of runs before the run identity existed). Every file of a [`Simulation`](@ref) carries it: a
new run creates it, and a plain [`restart!`](@ref) keeps it.
"""
read_run_id(path) = NCDataset(ds -> haskey(ds.attrib, "run_run_id") ? String(ds.attrib["run_run_id"]) : nothing, path)

# The forcing state that the snapshot ds holds for the entries of forcing_state(forcing).
function read_forcing_state(ds, forcing)
    template = forcing_state(forcing)
    return NamedTuple{keys(template)}(map((k, v) -> read_forcing_value(ds, "forcing_$k", v), keys(template), values(template)))
end

apply_forcing_restore!(forcing, saved) = set_forcing_state!(forcing, saved)
apply_forcing_restore!(forcing, ::Nothing) = forcing
apply_forcing_restore!(forcing, ::Val{:reset}) = reset_forcing!(forcing)

# Read all forcing data before the field restore. A legacy upscaling mismatch keeps the forcing state.
function prepare_forcing_restore(forcing, ds, path; upscale)
    saved_type = snapshot_attribute(ds, "forcing_type", path)
    type = string(nameof(typeof(forcing)))
    if saved_type != type
        upscale || throw(ArgumentError("the snapshot $path has the forcing type $saved_type, the run $type"))
        @warn "the snapshot $path has the forcing type $saved_type, the run $type; the forcing keeps its initial state"
        return nothing
    end
    if hasproperty(forcing, :seed)
        check_snapshot_seed(forcing, ds, path; upscale)
    end
    saved = read_forcing_state(ds, forcing)
    if upscale && map(length, saved) != map(length, forcing_state(forcing))
        @warn "the snapshot $path has another number of forced modes than the run; the forcing keeps its initial state"
        return nothing
    end
    return saved
end

function check_snapshot_seed(forcing, ds, path; upscale)
    seed = snapshot_attribute(ds, "forcing_seed", path)
    if forcing isa FixedAmplitudeForcing
        seed isa Integer && typemin(Int) <= seed <= typemax(Int) ||
            throw(ArgumentError("the snapshot $path has invalid forcing seed $seed"))
    end
    seed == forcing.seed && return nothing
    upscale || throw(ArgumentError("the snapshot $path has the forcing seed $seed, the run $(forcing.seed)"))
    @warn "the snapshot $path has the forcing seed $seed, the run $(forcing.seed); " *
              "the forcing state is restored and the run continues with the new seed"
    return nothing
end

function read_forcing_vector(ds, name, path, ::Type{T}) where {T<:Union{Int64,UInt64}}
    haskey(ds, name) && ndims(ds[name]) == 1 && Base.nonmissingtype(eltype(ds[name])) == T ||
        throw(ArgumentError("the snapshot $path lacks a vector $name of type $T"))
    values = ds[name][:]
    any(ismissing, values) && throw(ArgumentError("the snapshot $path has missing values in $name"))
    return Vector{T}(values)
end

function prepare_forcing_restore(forcing::FixedAmplitudeForcing{T}, ds, path; upscale) where {T}
    saved_type = snapshot_attribute(ds, "forcing_type", path)
    if saved_type != "FixedAmplitudeForcing"
        upscale || throw(ArgumentError("the snapshot $path has the forcing type $saved_type, the run FixedAmplitudeForcing"))
        @warn "the snapshot $path has the forcing type $saved_type; the fixed-amplitude clock starts afresh"
        return Val(:reset)
    end
    period = snapshot_attribute(ds, "forcing_τ_r", path)
    period isa AbstractFloat && period > 0 ||
        throw(ArgumentError("the snapshot $path has invalid forcing period $period"))
    if period != forcing.τ_r
        upscale || throw(ArgumentError("the snapshot $path has the forcing period $period, the run $(forcing.τ_r)"))
        @warn "the snapshot $path has the forcing period $period; the fixed-amplitude clock starts afresh"
        return Val(:reset)
    end
    amplitude = snapshot_attribute(ds, "forcing_amplitude", path)
    amplitude isa AbstractFloat && isfinite(amplitude) && amplitude > 0 ||
        throw(ArgumentError("the snapshot $path has invalid forcing amplitude $amplitude"))
    upscale || amplitude == forcing.amplitude ||
        throw(ArgumentError("the snapshot $path has the forcing amplitude $amplitude, the run $(forcing.amplitude)"))
    mode_i = read_forcing_vector(ds, "forcing_mode_i", path, Int64)
    mode_j = read_forcing_vector(ds, "forcing_mode_j", path, Int64)
    if mode_i != forcing.mode_i || mode_j != forcing.mode_j
        upscale || throw(ArgumentError("the snapshot $path has a different forcing support"))
        @warn "the snapshot $path has a different forcing support; the fixed-amplitude clock starts afresh"
        return Val(:reset)
    end
    check_snapshot_seed(forcing, ds, path; upscale)
    clock_words = read_forcing_vector(ds, "forcing_clock_words", path, UInt64)
    started = snapshot_scalar(ds, "forcing_started", path)
    started isa Integer && (started == 0 || started == 1) ||
        throw(ArgumentError("the snapshot $path has an invalid forcing started flag: $started"))
    t_reset = snapshot_scalar(ds, "forcing_t_reset", path)
    t_reset isa AbstractFloat || throw(ArgumentError("the snapshot $path has an invalid forcing reset time: $t_reset"))
    saved = (; amplitude = forcing.amplitude, mode_i, mode_j, clock_words, started = Bool(started), t_reset = T(t_reset))
    validate_forcing_state(forcing, saved)
    return saved
end

# Host spectral field on `grid` of the physical field f of another grid size of the same box: the modes of
# f that both grids store, without the Nyquist column and row of either grid; zero elsewhere (Fourier padding).
function padded_spectrum(f::AbstractMatrix, grid::Grid{T}) where {T}
    Mx, My = size(f)
    source = FFTW.rfft(T.(f)) ./ T(Mx * My)
    f̂ = zeros(Complex{T}, grid.Nx ÷ 2 + 1, grid.Ny)
    i_max, j_max = min(Mx, grid.Nx) ÷ 2 - 1, min(My, grid.Ny) ÷ 2 - 1
    for j in -j_max:j_max, i in 0:i_max
        f̂[i + 1, mod(j, grid.Ny) + 1] = source[i + 1, mod(j, My) + 1]
    end
    return f̂
end
