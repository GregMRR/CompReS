# Observables of the increment and circulation statistics and their registry (plan statistics.md, ADR-0033).

"""
    StatObservable

Supertype of the observables of the statistics module. An observable is a real field
`f(\\mathbf{x}; l, \\mathrm{dir})` computed from the spectral velocity at the separation `l = m Δx` and the
direction `dir` (plan `design/plans/statistics.md`, Observables).

Each observable is a singleton subtype with methods of [`directions`](@ref) and either
[`multipliers`](@ref) (an observable linear in `\\hat{\\mathbf{u}}`) or [`observable_field!`](@ref)
(any other observable). [`register_observable!`](@ref) gives it a name.
"""
abstract type StatObservable end

"""
    ParallelIncrement <: StatObservable

The parallel increment, observable `du_par`, with the directions `:x` and `:y`:

```math
\\delta u_\\parallel(\\mathbf{x}; l, \\hat{\\mathbf{e}}) = [\\mathbf{u}(\\mathbf{x} + l\\hat{\\mathbf{e}}) - \\mathbf{u}(\\mathbf{x})]\\cdot\\hat{\\mathbf{e}},
\\qquad (m_x, m_y) = (e^{ik_x l} - 1,\\ 0) \\text{ for } x, \\quad (0,\\ e^{ik_y l} - 1) \\text{ for } y .
```
"""
struct ParallelIncrement <: StatObservable end

"""
    TransverseIncrement <: StatObservable

The transverse increment, observable `du_perp`, with the directions `:x` and `:y` and
`\\hat{\\mathbf{e}}_\\perp = \\hat{\\mathbf{z}}\\times\\hat{\\mathbf{e}}`:

```math
\\delta u_\\perp(\\mathbf{x}; l, \\hat{\\mathbf{e}}) = [\\mathbf{u}(\\mathbf{x} + l\\hat{\\mathbf{e}}) - \\mathbf{u}(\\mathbf{x})]\\cdot\\hat{\\mathbf{e}}_\\perp,
\\qquad (m_x, m_y) = (0,\\ e^{ik_x l} - 1) \\text{ for } x, \\quad (-(e^{ik_y l} - 1),\\ 0) \\text{ for } y .
```
"""
struct TransverseIncrement <: StatObservable end

"""
    Circulation <: StatObservable

The circulation, observable `Gamma`, with the single direction `:none`: the counter-clockwise line
integral over the square `[x, x + l] \\times [y, y + l]`, equal to the integral of the vorticity over the
square (Stokes):

```math
\\Gamma(\\mathbf{x}; l) = \\oint \\mathbf{u}\\cdot d\\boldsymbol{\\ell} = \\iint \\omega\\, dA, \\qquad
(m_x, m_y) = \\big(A(k_x)(1 - e^{ik_y l}),\\ A(k_y)(e^{ik_x l} - 1)\\big),
```

with the hat transform `A(k) = (e^{ikl} - 1)/(ik)`, `A(0) = l`. The four terms are the bottom edge
`+A(k_x)\\hat u_x`, the top edge `-A(k_x)e^{ik_y l}\\hat u_x`, the right edge `+A(k_y)e^{ik_x l}\\hat u_y`
and the left edge `-A(k_y)\\hat u_y`. The formula is exact for the band-limited field.
"""
struct Circulation <: StatObservable end

"""
    directions(obs::StatObservable) -> Tuple of Symbol

The directions of the observable `obs`. The statistics of `obs` pool its directions: a moment is the
mean of the per-direction moments, and every direction adds its counts to one histogram.
"""
function directions end

directions(::ParallelIncrement) = (:x, :y)
directions(::TransverseIncrement) = (:x, :y)
directions(::Circulation) = (:none,)

# Signed residue s ∈ (−N/2, N/2] of i·m modulo N, in integer arithmetic. The phase k l is 2π s/N exactly.
@inline function phase_residue(i, m, N)
    r = mod(i * m, N)
    return ifelse(2r > N, r - N, r)
end

"""
    phase(T, i, m, N) -> Complex{T}

The exact phase factor `e^{ikl}` of the mode with integer index `i` (signed or not) along an axis of
`N` points, at the separation `l = m Δx`:

```math
e^{ikl} = e^{2\\pi i\\, s/N}, \\qquad s \\equiv i\\,m \\pmod N,\\quad -N/2 < s \\le N/2 .
```

The function reduces `i m` modulo `N` in integer arithmetic, so the factor is exactly `1` when
`i m ≡ 0 (mod N)`. The signed residue `s` gives `phase(T, -i, m, N) == conj(phase(T, i, m, N))` exactly.
The float type `T` is the first argument, so a Float32 kernel does not promote.
"""
@inline function phase(::Type{T}, i, m, N) where {T<:AbstractFloat}
    s = phase_residue(i, m, N)
    sn, cs = sincospi(T(2s) / T(N))
    return Complex(cs, sn)
end

"""
    phase_minus_one(T, i, m, N) -> Complex{T}

The increment multiplier `e^{ikl} - 1` of [`phase`](@ref), written without cancellation:

```math
e^{ikl} - 1 = -2\\sin^2(\\pi s/N) + i\\sin(2\\pi s/N).
```

It is exactly `0` when `i m ≡ 0 (mod N)`, and `phase_minus_one(T, -i, m, N)` is exactly the complex
conjugate of `phase_minus_one(T, i, m, N)`.
"""
@inline function phase_minus_one(::Type{T}, i, m, N) where {T<:AbstractFloat}
    s = phase_residue(i, m, N)
    h = sinpi(T(s) / T(N))
    return Complex(-2 * h * h, sinpi(T(2s) / T(N)))
end

# Hat transform A(k) = (e^{ikl} − 1)/(ik) of the mode index i, wavenumber k = 2π i/L; A(0) = l.
# With d = e^{ikl} − 1, d/(ik) = (imag(d) − i real(d))/k.
@inline function hat_transform(::Type{T}, i, m, N, L) where {T}
    i == 0 && return Complex(T(m) * L / T(N), zero(T))
    d = phase_minus_one(T, i, m, N)
    k = 2 * T(π) * T(i) / L
    return Complex(imag(d) / k, -real(d) / k)
end

"""
    multipliers(obs::StatObservable, i, j, m, grid, dir) -> (m_x, m_y)

The multipliers of the linear observable `obs`: `\\hat f = m_x \\hat u_x + m_y \\hat u_y`, as two values of
type `Complex{T}`. The default method of [`observable_field!`](@ref) evaluates them inside one kernel.

- `i ≥ 0` and signed `j` are the integer mode indices; the wavenumbers are `k_x = 2\\pi i/L_x` and
  `k_y = 2\\pi j/L_y`.
- `m` is the integer separation, `l = m Δx`.
- `grid` is the isbits geometry `(; Lx, Ly, Nx, Ny)` of the [`Grid`](@ref), with `Lx` and `Ly` of
  type `T`; a kernel cannot take the `Grid` itself.
- `dir` is the direction as a `Val`, for example `Val(:x)`, because a kernel cannot take a `Symbol`.

Use [`phase`](@ref) or [`phase_minus_one`](@ref) for the phase factors, so a multiplier that is zero
analytically is exactly zero. Each multiplier must satisfy `m(-\\mathbf{k}) = m(\\mathbf{k})^*`, so the
product keeps the Hermitian symmetry of `\\hat{\\mathbf{u}}` on the `kx = 0` column.
"""
function multipliers end

@inline function multipliers(::ParallelIncrement, i, j, m, grid, ::Val{:x})
    T = typeof(grid.Lx)
    return phase_minus_one(T, i, m, grid.Nx), zero(Complex{T})
end

@inline function multipliers(::ParallelIncrement, i, j, m, grid, ::Val{:y})
    T = typeof(grid.Lx)
    return zero(Complex{T}), phase_minus_one(T, j, m, grid.Ny)
end

@inline function multipliers(::TransverseIncrement, i, j, m, grid, ::Val{:x})
    T = typeof(grid.Lx)
    return zero(Complex{T}), phase_minus_one(T, i, m, grid.Nx)
end

@inline function multipliers(::TransverseIncrement, i, j, m, grid, ::Val{:y})
    T = typeof(grid.Lx)
    return -phase_minus_one(T, j, m, grid.Ny), zero(Complex{T})
end

@inline function multipliers(::Circulation, i, j, m, grid, ::Val)
    T = typeof(grid.Lx)
    dx = phase_minus_one(T, i, m, grid.Nx)
    dy = phase_minus_one(T, j, m, grid.Ny)
    return -hat_transform(T, i, m, grid.Nx, grid.Lx) * dy, hat_transform(T, j, m, grid.Ny, grid.Ly) * dx
end

# Isbits geometry of a grid, for the multipliers inside a kernel.
geometry(grid::Grid) = (Lx = grid.Lx, Ly = grid.Ly, Nx = grid.Nx, Ny = grid.Ny)

@kernel function multiplier_kernel!(f̂, obs, @Const(ûx), @Const(ûy), m, geom, dir)
    c, r = @index(Global, NTuple)
    mx, my = multipliers(obs, c - 1, signed_index(r, geom.Ny), m, geom, dir)
    @inbounds f̂[c, r] = mx * ûx[c, r] + my * ûy[c, r]
end

"""
    observable_field!(out, obs::StatObservable, fields, m, dir::Symbol, sw::StatisticsWorkspace) -> out

Write the real field of the observable `obs` at the separation `l = m Δx` (integer `m`) and the
direction `dir` into the real `Nx × Ny` array `out`. `fields` is a `NamedTuple` `(ux, uy)` of spectral
velocity fields, truncated and Hermitian.

The default method applies [`multipliers`](@ref) in one kernel, which writes
`\\hat f = m_x \\hat u_x + m_y \\hat u_y` into `sw.scratch`, and then the inverse FFT
[`to_physical!`](@ref) from `sw.scratch` into `out`. It allocates nothing. A nonlinear observable
overrides this method.
"""
function observable_field!(out, obs::StatObservable, fields, m::Integer, dir::Symbol, sw)
    grid = sw.grid
    multiplier_kernel!(grid.backend)(sw.scratch, obs, fields.ux, fields.uy, Int(m), geometry(grid), Val(dir);
                                     ndrange = size(sw.scratch))
    return to_physical!(out, sw.scratch, sw.transforms)
end

# Registry of the named observables.
const OBSERVABLES = Dict{Symbol,StatObservable}()

"""
    register_observable!(name::Symbol, obs::StatObservable) -> obs

Register the observable `obs` under `name`, the key of the `p` table and of the `bins` table of the
statistics (for example `:du_par`). A new registration under an existing name replaces the old one.
"""
register_observable!(name::Symbol, obs::StatObservable) = (OBSERVABLES[name] = obs)

"""
    observable(name::Symbol) -> StatObservable

The observable registered under `name`. The function throws an `ArgumentError` for an unknown name.
"""
function observable(name::Symbol)
    haskey(OBSERVABLES, name) ||
        throw(ArgumentError("no observable :$name; registered: $(join(sort!(collect(keys(OBSERVABLES))), ", "))"))
    return OBSERVABLES[name]
end

register_observable!(:du_par, ParallelIncrement())
register_observable!(:du_perp, TransverseIncrement())
register_observable!(:Gamma, Circulation())
