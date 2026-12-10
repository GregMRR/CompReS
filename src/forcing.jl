# Forcing supports and per-step forcing updates (ADR-0007, ADR-0036).

"""
    support(pred)

The forcing support of the wavevectors `\\mathbf{k}` with `pred(kx, ky) == true`, in physical
wavenumbers `k_x = 2\\pi i/L_x`, `k_y = 2\\pi j/L_y` of the float type of the grid.

A forcing is a real field, so its support holds `-\\mathbf{k}` with every `\\mathbf{k}`: a mode is in
the support when `pred` is true for `\\mathbf{k}` or for `-\\mathbf{k}`. A forcing constructor binds
the support to its grid and throws an `ArgumentError` when the support is empty, holds the mode
`\\mathbf{k} = 0`, or holds a mode outside the Galerkin truncation. See also [`band`](@ref) and
[`modes`](@ref).
"""
support(pred) = PredicateSupport(pred)

struct PredicateSupport{P}
    predicate::P
end

"""
    band(k_start, k_end)

The forcing band `k_{\\rm start} \\le |\\mathbf{k}| \\le k_{\\rm end}`, in physical wavenumbers (not
mode indices). The bounds are inclusive, with a relative tolerance of `8\\,\\mathrm{eps}(T)` on
`|\\mathbf{k}|^2` for the round-off of the grid wavenumbers. On `L_x = 4\\pi`, `band(0.5, 1)` holds
the mode indices `(1, 0)` and `(2, 0)`. The function throws an `ArgumentError` unless
`0 ≤ k_start ≤ k_end`. See [`support`](@ref) for the rules of a forcing support.
"""
function band(k_start::Real, k_end::Real)
    0 <= k_start <= k_end || throw(ArgumentError("band needs 0 ≤ k_start ≤ k_end, got $k_start, $k_end"))
    return support((kx, ky) -> in_band(kx^2 + ky^2, k_start, k_end))
end

function in_band(k2, k_start, k_end)
    slack = 8 * eps(typeof(k2))
    return k_start^2 * (1 - slack) <= k2 <= k_end^2 * (1 + slack)
end

"""
    modes(list)

The forcing support of the listed integer mode indices `(i, j)`, the wavevectors
`(2\\pi i/L_x, 2\\pi j/L_y)`. Each entry stands for the pair `\\pm(i, j)`, and a repeated pair counts
once. See [`support`](@ref) for the rules of a forcing support.
"""
modes(list) = ModeSupport([(Int(i), Int(j)) for (i, j) in list])

struct ModeSupport
    modes::Vector{Tuple{Int,Int}}
end

# Throw an ArgumentError when the mode (i, j) cannot be forced on grid.
function check_forced_mode(grid, i, j)
    (i, j) == (0, 0) && throw(ArgumentError("the forcing support holds the mode k = 0"))
    (-grid.Nx ÷ 2 < i < grid.Nx ÷ 2 && -grid.Ny ÷ 2 < j < grid.Ny ÷ 2 &&
     retained(i, j, grid.Nx, grid.Ny)) ||
        throw(ArgumentError("mode ($i, $j) of the forcing support lies outside the Galerkin truncation"))
    return nothing
end

# Linear positions in the real-FFT layout of the stored modes of a support, in increasing order. The
# kx = 0 column stores both (0, j) and (0, −j), so the positions hold both.
function support_positions(grid, s::PredicateSupport)
    kx, ky = Array(grid.kx), Array(grid.ky)
    positions = Int[]
    for I in CartesianIndices(kx)
        (s.predicate(kx[I], ky[I]) || s.predicate(-kx[I], -ky[I])) || continue
        check_forced_mode(grid, I[1] - 1, signed_index(I[2], grid.Ny))
        push!(positions, LinearIndices(kx)[I])
    end
    return positions
end

function support_positions(grid, s::ModeSupport)
    L = LinearIndices((grid.Nx ÷ 2 + 1, grid.Ny))
    row(j) = j < 0 ? grid.Ny + j + 1 : j + 1
    positions = Int[]
    for (i, j) in s.modes
        check_forced_mode(grid, i, j)
        a, b = i < 0 ? (-i, -j) : (i, j)
        push!(positions, L[a + 1, row(b)])
        a == 0 && push!(positions, L[1, row(-b)])
    end
    return sort!(unique!(positions))
end

# A forcing support bound to a grid: the device index list and unit wavevectors of the stored modes.
struct ForcedModes{I<:AbstractVector{Int32},V<:AbstractVector}
    index::I
    k̂x::V
    k̂y::V
    count::Int
end

# Bind the support s to grid. Returns the ForcedModes and, as host vectors, |k| and the full-plane
# weight of each stored mode (1 on the kx = 0 column, 2 elsewhere; no Nyquist mode is retained).
function bind_support(grid::Grid, s)
    positions = support_positions(grid, s)
    isempty(positions) && throw(ArgumentError("the forcing support holds no mode of the grid"))
    kx, ky = Array(grid.kx)[positions], Array(grid.ky)[positions]
    k = sqrt.(kx .^ 2 .+ ky .^ 2)
    weight = [(p - 1) % (grid.Nx ÷ 2 + 1) == 0 ? 1 : 2 for p in positions]
    on_device(a) = to_device(grid.backend, a)
    bound = ForcedModes(on_device(Int32.(positions)), on_device(kx ./ k), on_device(ky ./ k), sum(weight))
    return bound, k, weight
end

convert_float(::Type{T}, m::ForcedModes) where {T<:AbstractFloat} = ForcedModes(m.index, T.(m.k̂x), T.(m.k̂y), m.count)

# Amplitudes A = amp(|k|) √(total / Σ w amp²) of the stored modes, so that the full-plane sum Σ w A² is total.
function mode_amplitudes(amp, k::Vector{T}, weight, total) where {T}
    a = T.(amp.(k))
    norm2 = sum(weight .* a .^ 2)
    norm2 > 0 || throw(ArgumentError("the amplitude profile amp is zero on every forced mode"))
    return a .* sqrt(T(total) / norm2)
end

# Solenoidal and compressive amplitudes √(1 − χ) A and √χ A on the device, for the compressive fraction χ.
function split_amplitudes(backend, A::Vector{T}, χ) where {T}
    0 <= χ <= 1 || throw(ArgumentError("compressive_fraction must lie in [0, 1], got $χ"))
    return to_device(backend, sqrt(1 - T(χ)) .* A), to_device(backend, sqrt(T(χ)) .* A)
end

# A forcing that acts on the index list of its ForcedModes `modes`. On stored mode p it writes
#     f̂ = A_s z_s ê_s + A_c z_c ê_c,   ê_s = (−k̂y, k̂x),   ê_c = (k̂x, k̂y),
# with the amplitudes A_s = `solenoidal_amplitude[p]`, A_c = `compressive_amplitude[p]` and the complex
# coefficients z_s = `z[p]`, z_c = `z[m + p]` (m stored modes).
abstract type ModeForcing end

"""
    KolmogorovForcing(grid::Grid{T}; F, n)

Kolmogorov forcing, the single-mode shear acceleration (ADR-0007)

```math
\\mathbf{f} = F \\sin(k_f y)\\, \\hat{\\mathbf{x}}, \\qquad k_f = n\\, \\frac{2\\pi}{L_y}, \\qquad
\\hat f_x(0, \\pm k_f) = \\mp \\frac{iF}{2},
```

with support `(0, \\pm k_f)`. `F` is an acceleration (velocity per time); `n` is the mode index
along `y`, as in [`kolmogorov`](@ref). The forcing is solenoidal and has no state. The constructor
throws an `ArgumentError` for `n < 1` and for a mode outside the Galerkin truncation.
"""
struct KolmogorovForcing{T<:AbstractFloat,M<:ForcedModes,V<:AbstractVector{T},C<:AbstractVector{Complex{T}}} <: ModeForcing
    F::T
    n::Int
    modes::M
    solenoidal_amplitude::V
    compressive_amplitude::V
    z::C
end

function KolmogorovForcing(grid::Grid{T}; F::Real, n::Integer) where {T}
    n >= 1 || throw(ArgumentError("mode index n must be at least 1, not $n"))
    bound, _, _ = bind_support(grid, modes([(0, n)]))
    # Stored modes (0, n) and (0, −n), with ê_s = (−1, 0) and (1, 0): z_s = i and A_s = F/2 give the formula.
    amplitude = to_device(grid.backend, fill(T(F) / 2, 2))
    z = to_device(grid.backend, Complex{T}[im, im, 0, 0])
    return KolmogorovForcing(T(F), Int(n), bound, amplitude, zero(amplitude), z)
end

"""
    OUForcing(grid::Grid{T}, support; ε, τ_f, seed, compressive_fraction = 0, amp = Returns(1))

OU forcing on the forcing `support` ([`band`](@ref), [`modes`](@ref) or [`support`](@ref)): each
forced mode follows an independent complex Ornstein–Uhlenbeck process with correlation time `τ_f`
(ADR-0007). [`update_forcing!`](@ref) advances it once per step `Δt` with the exact update

```math
\\hat{\\mathbf{f}}(\\mathbf{k}) \\leftarrow e^{-\\Delta t/\\tau_f}\\, \\hat{\\mathbf{f}}(\\mathbf{k})
+ \\sqrt{1 - e^{-2\\Delta t/\\tau_f}}\\; \\sigma_k
\\big(\\sqrt{1-\\chi}\\, \\xi_s \\hat{\\mathbf{e}}_s + \\sqrt{\\chi}\\, \\xi_c \\hat{\\mathbf{e}}_c\\big),
\\qquad \\hat{\\mathbf{e}}_s = \\frac{(-k_y, k_x)}{|\\mathbf{k}|}, \\quad
\\hat{\\mathbf{e}}_c = \\frac{(k_x, k_y)}{|\\mathbf{k}|},
```

with `\\chi` = `compressive_fraction` and independent complex normal `\\xi_s, \\xi_c`,
`\\langle|\\xi|^2\\rangle = 1`. The stationary variance is `\\langle|\\hat{\\mathbf{f}}(\\mathbf{k})|^2\\rangle
= \\sigma_k^2`, with

```math
\\sigma_k^2 = \\frac{\\varepsilon}{\\tau_f}\\,
\\frac{\\mathrm{amp}(|\\mathbf{k}|)^2}{\\sum_{\\mathbf{q}} w_{\\mathbf{q}}\\, \\mathrm{amp}(|\\mathbf{q}|)^2},
```

where the sum runs over the stored forced modes and `w_{\\mathbf{q}}` is the half-plane weight (1 on
the `kx = 0` column, 2 elsewhere), so that `\\sum_{\\mathbf{k}} \\sigma_k^2 = \\varepsilon/\\tau_f` over
the full plane. For a velocity driven by the forcing alone, `\\partial_t\\hat{\\mathbf{u}} = \\hat{\\mathbf{f}}`,
the stationary mean injection rate is
`\\sum_{\\mathbf{k}} \\mathrm{Re}\\langle\\hat{\\mathbf{u}}^*\\cdot\\hat{\\mathbf{f}}\\rangle = \\tau_f \\sum_{\\mathbf{k}}\\sigma_k^2 = \\varepsilon`;
in a flow, this holds when `τ_f` is short against the time over which the flow changes `\\hat{\\mathbf{u}}`.
With the forcing held constant over a step, the injection `⟨u·f⟩ + ½Δt⟨|f|²⟩` of the
time-discrete process is `\\varepsilon\\, (\\Delta t/2\\tau_f) \\coth(\\Delta t/2\\tau_f) =
\\varepsilon\\,(1 + (\\Delta t/\\tau_f)^2/12 + \\dots)`.

Units: `ε` is an energy injection rate per unit mass (velocity² per time), `τ_f` a time. `amp(k)`,
a function of the physical `|\\mathbf{k}|`, is the dimensionless relative amplitude profile; only its
ratios between modes matter. The forcing starts at `\\hat{\\mathbf{f}} = 0` and reaches its
stationary variance after a few `τ_f`.

`seed` and the step number `n` seed the random numbers of each step (see [`update_forcing!`](@ref)).
A nonzero `compressive_fraction` needs the [`Compressible`](@ref) model; [`Problem`](@ref) checks it.
The constructor throws an `ArgumentError` for a bad support (see [`support`](@ref)), `ε < 0`,
`τ_f ≤ 0`, a `compressive_fraction` outside `[0, 1]`, or an `amp` that is zero on every forced mode.
"""
struct OUForcing{T<:AbstractFloat,M<:ForcedModes,V<:AbstractVector{T},C<:AbstractVector{Complex{T}}} <: ModeForcing
    ε::T
    τ_f::T
    compressive_fraction::T
    seed::Int
    modes::M
    solenoidal_amplitude::V
    compressive_amplitude::V
    z::C
    noise::C
    noise_host::Vector{Complex{T}}
end

function OUForcing(grid::Grid{T}, support; ε::Real, τ_f::Real, seed::Integer, compressive_fraction::Real = 0,
                   amp = Returns(1)) where {T}
    ε >= 0 || throw(ArgumentError("ε must be nonnegative, got $ε"))
    τ_f > 0 || throw(ArgumentError("τ_f must be positive, got $τ_f"))
    bound, k, weight = bind_support(grid, support)
    σ = mode_amplitudes(amp, k, weight, T(ε) / T(τ_f))
    a_s, a_c = split_amplitudes(grid.backend, σ, compressive_fraction)
    z = KernelAbstractions.zeros(grid.backend, Complex{T}, 2 * length(k))
    return OUForcing(T(ε), T(τ_f), T(compressive_fraction), Int(seed), bound, a_s, a_c, z, similar(z),
                     zeros(Complex{T}, length(z)))
end

"""
    RandomPhaseForcing(grid::Grid{T}, support; f_rms, τ_r, seed, compressive_fraction = 0, amp = Returns(1))

Random-phase forcing on the forcing `support` ([`band`](@ref), [`modes`](@ref) or [`support`](@ref)):
fixed amplitudes and random phases, all redrawn together every `τ_r` and constant in between
(ADR-0007). On each forced mode

```math
\\hat{\\mathbf{f}}(\\mathbf{k}) = a_k \\big(\\sqrt{1-\\chi}\\, e^{i\\varphi_s} \\hat{\\mathbf{e}}_s
+ \\sqrt{\\chi}\\, e^{i\\varphi_c} \\hat{\\mathbf{e}}_c\\big), \\qquad
a_k^2 = f_{\\rm rms}^2\\, \\frac{\\mathrm{amp}(|\\mathbf{k}|)^2}{\\sum_{\\mathbf{q}} w_{\\mathbf{q}}\\, \\mathrm{amp}(|\\mathbf{q}|)^2},
```

with `\\chi` = `compressive_fraction`, phases `\\varphi` uniform in `[0, 2\\pi)`, and the unit
vectors and half-plane weights `w_{\\mathbf{q}}` of [`OUForcing`](@ref). Then
`\\langle|\\mathbf{f}|^2\\rangle = \\sum_{\\mathbf{k}} |\\hat{\\mathbf{f}}(\\mathbf{k})|^2 = f_{\\rm rms}^2`.

Units: `f_rms` is an acceleration (velocity per time), `τ_r` a time; `amp(k)` is the dimensionless
relative amplitude profile of [`OUForcing`](@ref).

[`update_forcing!`](@ref) redraws the phases at the multiples `m τ_r` of the reset period: at the start
of the first step, and at each step that starts within `Δt/2` of the next multiple. A step length that
divides `τ_r` gives a redraw exactly every `τ_r/Δt` steps. A nonzero `compressive_fraction` needs the
[`Compressible`](@ref) model; [`Problem`](@ref) checks it. The constructor throws an `ArgumentError`
for a bad support (see [`support`](@ref)), `f_rms < 0`, `τ_r ≤ 0`, a `compressive_fraction` outside
`[0, 1]`, or an `amp` that is zero on every forced mode.
"""
mutable struct RandomPhaseForcing{T<:AbstractFloat,M<:ForcedModes,V<:AbstractVector{T},C<:AbstractVector{Complex{T}}} <: ModeForcing
    const f_rms::T
    const τ_r::T
    const compressive_fraction::T
    const seed::Int
    const modes::M
    const solenoidal_amplitude::V
    const compressive_amplitude::V
    const z::C
    const z_host::Vector{Complex{T}}
    t_reset::T
end

function RandomPhaseForcing(grid::Grid{T}, support; f_rms::Real, τ_r::Real, seed::Integer,
                            compressive_fraction::Real = 0, amp = Returns(1)) where {T}
    f_rms >= 0 || throw(ArgumentError("f_rms must be nonnegative, got $f_rms"))
    τ_r > 0 || throw(ArgumentError("τ_r must be positive, got $τ_r"))
    bound, k, weight = bind_support(grid, support)
    a = mode_amplitudes(amp, k, weight, T(f_rms)^2)
    a_s, a_c = split_amplitudes(grid.backend, a, compressive_fraction)
    z = KernelAbstractions.zeros(grid.backend, Complex{T}, 2 * length(k))
    return RandomPhaseForcing(T(f_rms), T(τ_r), T(compressive_fraction), Int(seed), bound, a_s, a_c, z,
                              zeros(Complex{T}, length(z)), T(-Inf))
end

"""
    mode_count(forcing) -> Int

The number of wavevectors in the forcing support of `forcing`, over the full wavenumber plane: a mode
and its opposite `-\\mathbf{k}` count as two.
"""
mode_count(f::ModeForcing) = f.modes.count

# SplitMix64 step (Steele, Lea and Flood, 2014): the next state and a well-mixed 64-bit output.
function splitmix64(x::UInt64)
    x += 0x9e3779b97f4a7c15
    z = (x ⊻ (x >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return x, z ⊻ (z >> 31)
end

# Generator of step n for seed: a Xoshiro state from SplitMix64 over (seed, n). A restart then needs only
# (seed, n) (ADR-0007), and each step draws an independent sequence.
function step_rng(seed::Integer, n::Integer)
    _, h = splitmix64(seed % UInt64)
    x, s0 = splitmix64(h ⊻ (n % UInt64))
    x, s1 = splitmix64(x)
    x, s2 = splitmix64(x)
    _, s3 = splitmix64(x)
    return Xoshiro(s0, s1, s2, s3)
end

@inline function write_mode!(fx, fy, I, k̂x, k̂y, s, c)
    @inbounds fx[I] = c * k̂x - s * k̂y
    @inbounds fy[I] = c * k̂y + s * k̂x
    return nothing
end

@kernel function write_kernel!(fx, fy, z, a_s, a_c, index, k̂x, k̂y)
    p = @index(Global)
    m = length(index)
    @inbounds write_mode!(fx, fy, index[p], k̂x[p], k̂y[p], a_s[p] * z[p], a_c[p] * z[m + p])
end

@kernel function ou_kernel!(fx, fy, z, ξ, a_s, a_c, index, k̂x, k̂y, decay, kick)
    p = @index(Global)
    m = length(index)
    @inbounds begin
        zs = decay * z[p] + kick * ξ[p]
        zc = decay * z[m + p] + kick * ξ[m + p]
        z[p], z[m + p] = zs, zc
        write_mode!(fx, fy, index[p], k̂x[p], k̂y[p], a_s[p] * zs, a_c[p] * zc)
    end
end

@kernel function add_kernel!(dux, duy, fx, fy, index)
    p = @index(Global)
    @inbounds begin
        I = index[p]
        dux[I] += fx[I]
        duy[I] += fy[I]
    end
end

# Make the forcing buffer of the workspace Hermitian on the kx = 0 column (ADR-0015).
function enforce_hermitian_forcing!(ws)
    grid = ws.transforms.grid
    enforce_hermitian!(ws.forcing.ux, grid)
    enforce_hermitian!(ws.forcing.uy, grid)
    return nothing
end

# Write f̂ of the coefficients z of f into the forcing buffer of ws.
function write_forcing!(f::ModeForcing, ws)
    m = f.modes
    write_kernel!(ws.transforms.grid.backend)(ws.forcing.ux, ws.forcing.uy, f.z, f.solenoidal_amplitude,
                                              f.compressive_amplitude, m.index, m.k̂x, m.k̂y;
                                              ndrange = length(m.index))
    enforce_hermitian_forcing!(ws)
    return nothing
end

"""
    update_forcing!(forcing, state, workspace, Δt) -> workspace

Advance the state of `forcing` once, at the start of the step `Δt` from `state.t` (step `state.n`), and
write the forcing ``\\hat{\\mathbf{f}}`` of that step into `workspace.forcing`. The time stepping calls
it once per step, before the first stage; ``\\hat{\\mathbf{f}}`` stays constant over the step (ADR-0005).

- [`NoForcing`](@ref): no change; `workspace.forcing` stays zero.
- [`KolmogorovForcing`](@ref): writes the fixed field.
- [`OUForcing`](@ref): applies the exact OU update with step `Δt`.
- [`RandomPhaseForcing`](@ref): redraws the phases when the step starts a new period `τ_r`.
- [`FixedAmplitudeForcing`](@ref): validates `Δt`. The velocity reset follows the Runge–Kutta stages.

The random numbers of step `n` come from a `Random.Xoshiro` generator on the host, seeded from
`(seed, n)`; the host copies them to the device. Every backend then gets the same sequence, and a
restart needs only the seed, the step and [`forcing_state`](@ref). Every written
``\\hat{\\mathbf{f}}`` passes through [`enforce_hermitian!`](@ref). The update touches only the forced
modes of `workspace.forcing`: its cost scales with the number of forced modes.
"""
update_forcing!(::NoForcing, state, ws, Δt) = ws

function update_forcing!(f::KolmogorovForcing, state, ws, Δt)
    write_forcing!(f, ws)
    return ws
end

function update_forcing!(f::OUForcing{T}, state, ws, Δt) where {T}
    randn!(step_rng(f.seed, state.n), f.noise_host)
    copyto!(f.noise, f.noise_host)
    r = T(Δt) / f.τ_f
    m = f.modes
    ou_kernel!(ws.transforms.grid.backend)(ws.forcing.ux, ws.forcing.uy, f.z, f.noise, f.solenoidal_amplitude,
                                           f.compressive_amplitude, m.index, m.k̂x, m.k̂y, exp(-r),
                                           sqrt(-expm1(-2r)); ndrange = length(m.index))
    enforce_hermitian_forcing!(ws)
    return ws
end

function update_forcing!(f::RandomPhaseForcing{T}, state, ws, Δt) where {T}
    t = state.t + T(Δt) / 2
    if t >= f.t_reset + f.τ_r
        rng = step_rng(f.seed, state.n)
        for p in eachindex(f.z_host)
            f.z_host[p] = cis(2 * T(π) * rand(rng, T))
        end
        copyto!(f.z, f.z_host)
        f.t_reset = f.τ_r * floor(t / f.τ_r)
    end
    write_forcing!(f, ws)
    return ws
end

"""
    add_forcing!(dû, forcing::Union{KolmogorovForcing,OUForcing,RandomPhaseForcing}, state, workspace) -> dû

Add the forcing ``\\hat{\\mathbf{f}}`` of the current step, stored in `workspace.forcing` by
[`update_forcing!`](@ref), to the velocity tendency `dû.ux`, `dû.uy` on the forced modes only. A
density tendency `dû.rho` stays unchanged. The incompressible model needs a solenoidal
``\\hat{\\mathbf{f}}``: with `compressive_fraction = 0` the forcing is solenoidal by construction,
``\\mathbf{k}\\cdot\\hat{\\mathbf{f}} = 0``, so it equals its projection, and [`Problem`](@ref) rejects
a nonzero compressive fraction with the [`Incompressible`](@ref) model.
"""
function add_forcing!(dû, f::ModeForcing, state, ws)
    add_kernel!(ws.transforms.grid.backend)(dû.ux, dû.uy, ws.forcing.ux, ws.forcing.uy, f.modes.index;
                                            ndrange = length(f.modes.index))
    return dû
end

# The incompressible model rejects a compressive forcing; Problem calls this check.
check_forcing(::Incompressible, f::Union{OUForcing,RandomPhaseForcing}) =
    iszero(f.compressive_fraction) ? nothing :
    throw(ArgumentError("the incompressible model takes no compressive forcing; compressive_fraction = $(f.compressive_fraction)"))

"""
    forcing_state(forcing) -> NamedTuple

The state of `forcing` that a restart needs besides the seed and the step, as host values (ADR-0007,
ADR-0009). [`set_forcing_state!`](@ref) restores it.

- [`NoForcing`](@ref), [`KolmogorovForcing`](@ref): `(;)`, no state.
- [`OUForcing`](@ref): `(; z)`, the unit-variance OU coefficients of the stored forced modes, with
  ``\\hat{\\mathbf{f}} = \\sigma_k(\\sqrt{1-\\chi}\\, z_s \\hat{\\mathbf{e}}_s + \\sqrt{\\chi}\\, z_c \\hat{\\mathbf{e}}_c)``:
  a `Vector{Complex{T}}` with the `z_s` of the `m` stored modes followed by their `z_c`.
- [`RandomPhaseForcing`](@ref): `(; z, t_reset)`, the current phase factors `e^{i\\varphi}` in the
  same layout, and the time of the last phase reset.
- [`FixedAmplitudeForcing`](@ref): `(; amplitude, mode_i, mode_j, clock_words, started, t_reset)`.
  The mode labels identify the representative wavevectors. The unsigned clock words encode the
  elapsed time since the last nominal redraw deadline. The spectral velocity carries the current phase.
"""
forcing_state(::Union{NoForcing,KolmogorovForcing}) = (;)
forcing_state(f::OUForcing) = (; z = Array(f.z))
forcing_state(f::RandomPhaseForcing) = (; z = Array(f.z), t_reset = f.t_reset)

"""
    set_forcing_state!(forcing, s::NamedTuple) -> forcing

Restore the state `s` of [`forcing_state`](@ref) into `forcing`, which has the same parameters and
support as the forcing that `s` comes from. Throws an `ArgumentError` when the length of `s.z`
differs from that of the forcing.
"""
set_forcing_state!(f::Union{NoForcing,KolmogorovForcing}, ::NamedTuple{()}) = f

function set_forcing_state!(f::OUForcing, s::NamedTuple{(:z,)})
    copy_coefficients!(f.z, s.z)
    return f
end

function set_forcing_state!(f::RandomPhaseForcing, s::NamedTuple{(:z, :t_reset)})
    copy_coefficients!(f.z, s.z)
    f.t_reset = s.t_reset
    return f
end

function copy_coefficients!(z, saved)
    length(saved) == length(z) ||
        throw(ArgumentError("the saved forcing state has $(length(saved)) coefficients, the forcing $(length(z))"))
    copyto!(z, saved)
    return z
end

convert_float(::Type{<:AbstractFloat}, f::NoForcing) = f

function convert_float(::Type{T}, f::KolmogorovForcing) where {T<:AbstractFloat}
    return KolmogorovForcing(T(f.F), f.n, convert_float(T, f.modes), T.(f.solenoidal_amplitude),
                             T.(f.compressive_amplitude), Complex{T}.(f.z))
end

function convert_float(::Type{T}, f::OUForcing) where {T<:AbstractFloat}
    z = Complex{T}.(f.z)
    return OUForcing(T(f.ε), T(f.τ_f), T(f.compressive_fraction), f.seed, convert_float(T, f.modes),
                     T.(f.solenoidal_amplitude), T.(f.compressive_amplitude), z, similar(z),
                     zeros(Complex{T}, length(z)))
end

function convert_float(::Type{T}, f::RandomPhaseForcing) where {T<:AbstractFloat}
    return RandomPhaseForcing(T(f.f_rms), T(f.τ_r), T(f.compressive_fraction), f.seed, convert_float(T, f.modes),
                              T.(f.solenoidal_amplitude), T.(f.compressive_amplitude), Complex{T}.(f.z),
                              zeros(Complex{T}, length(f.z)), T(f.t_reset))
end

# Encode nonnegative finite binary32 and binary64 inputs in units of 2^-1074.
# Adding two binary64 inputs takes at most 2099 bits.
const REDRAW_CLOCK_WORDS = 33

function clock_significand(t::Float64)
    bits = reinterpret(UInt64, t)
    exponent = Int(bits >> 52)
    fraction = bits & 0x000f_ffff_ffff_ffff
    return exponent == 0 ? (fraction, 0) : (fraction | (UInt64(1) << 52), exponent - 1)
end

function clock_significand(t::Float32)
    bits = reinterpret(UInt32, t)
    exponent = Int(bits >> 23)
    fraction = UInt64(bits & 0x007f_ffff)
    return exponent == 0 ? (fraction, 925) : (fraction | (UInt64(1) << 23), exponent + 924)
end

function store_clock_ticks!(words, t)
    significand, shift = clock_significand(t)
    word, bit = divrem(shift, 64)
    fill!(words, 0)
    words[word + 1] = significand << bit
    words[word + 2] = significand >> (64 - bit)
    return words
end

function clock_at_least(a, b)
    @inbounds for i in REDRAW_CLOCK_WORDS:-1:1
        a[i] == b[i] || return a[i] > b[i]
    end
    return true
end

function add_clock_ticks!(a, b)
    carry = UInt64(0)
    @inbounds for i in 1:REDRAW_CLOCK_WORDS
        sum = a[i] + b[i]
        result = sum + carry
        carry = UInt64(sum < a[i] || result < sum)
        a[i] = result
    end
    return a
end

function subtract_clock_ticks!(a, b)
    borrow = UInt64(0)
    @inbounds for i in 1:REDRAW_CLOCK_WORDS
        difference = a[i] - b[i]
        result = difference - borrow
        borrow = UInt64(a[i] < b[i] || difference < result)
        a[i] = result
    end
    return a
end

mutable struct ExactRedrawClock{T<:Union{Float32,Float64}}
    const phase::Vector{UInt64}
    const period::Vector{UInt64}
    const increment::Vector{UInt64}
    step::T
    covers_period::Bool
    started::Bool
end

function ExactRedrawClock(τ::T) where {T<:Union{Float32,Float64}}
    phase = zeros(UInt64, REDRAW_CLOCK_WORDS)
    period = similar(phase)
    store_clock_ticks!(period, isfinite(τ) ? τ : zero(T))
    return ExactRedrawClock(phase, period, similar(phase), zero(T), false, false)
end

function advance_redraw_clock!(clock, τ, h)
    isinf(τ) && return false
    if !clock.started
        clock.started = true
        return true
    end
    if clock.step != h
        # Dividing the finite binary significands gives a representable remainder.
        store_clock_ticks!(clock.increment, rem(h, τ))
        clock.step = h
        clock.covers_period = h >= τ
    end
    add_clock_ticks!(clock.phase, clock.increment)
    at_deadline = clock_at_least(clock.phase, clock.period)
    at_deadline && subtract_clock_ticks!(clock.phase, clock.period)
    return at_deadline || clock.covers_period
end

const RESET_SUM_CHUNK = 128

"""
    FixedAmplitudeForcing(grid, support; amplitude, τ_r, seed)

Set the Fourier velocity magnitude of each wavevector in the prescribed `support` to `amplitude`
after each complete [`step!`](@ref). This forcing acts on [`Incompressible`](@ref) only (ADR-0036).
Use [`band`](@ref), [`modes`](@ref), or [`support`](@ref) to select the modes. The initial velocity
must be real and solenoidal. The first reset is at the end of the first time step.

For each representative wavevector, the reset in the normalization of the specification's
Fourier conventions is

```math
\\hat{\\mathbf{u}}^+(\\mathbf{k}) =
\\begin{cases}
A e^{i\\phi} \\hat{\\mathbf{e}}_s, & \\text{on a redraw}, \\\\
A\\hat{\\mathbf{u}}^-(\\mathbf{k}) / |\\hat{\\mathbf{u}}^-(\\mathbf{k})|,
 & \\text{between redraws if } |\\hat{\\mathbf{u}}^-| > 0, \\\\
A\\hat{\\mathbf{e}}_s, & \\text{between redraws if } |\\hat{\\mathbf{u}}^-| = 0,
\\end{cases}
\\qquad \\hat{\\mathbf{e}}_s = \\frac{(-k_y,k_x)}{|\\mathbf{k}|}.
```

Here `A = amplitude` has velocity units and `τ_r` has time units. The kinetic energy per conjugate
pair just after a reset is `A²`. The reset writes the conjugate velocity on the opposite mode.
It adds no term to the Runge–Kutta stages. The GLOBAL rates `inj_E_kin` and `inj_Z` are the signed
changes in kinetic energy and enstrophy across the reset divided by the time step.

With finite `τ_r` the first reset draws independent uniform phases in `[0, 2π)` from the seed and the
step number before incrementing it. Later redraws occur at the first completed step on or after
each deadline measured from the first reset. A step at least as large as `τ_r` always redraws.
With `τ_r = Inf` the phases always evolve with the flow. Timing uses the exact binary values
of the grid type. For example, with Float64 `Δt = 0.1` and `τ_r = 3Δt`, the rounded period exceeds
three additions of the stored step, so the first deadline after startup is four steps away.

The constructor throws an `ArgumentError` for a nonpositive or nonfinite amplitude, a nonpositive
period or a finite period that becomes infinite in the grid type, a seed outside the range of `Int`,
or an empty or invalid support. The support excludes the mean, the Nyquist modes, and modes
outside the Galerkin truncation. Use a Float32 or Float64 grid and a positive finite time step
in that grid type.
"""
mutable struct FixedAmplitudeForcing{T<:Union{Float32,Float64},I<:AbstractVector{Int32},R<:AbstractVector{T},
                                     C<:AbstractVector{Complex{T}},P<:AbstractVector{NTuple{2,T}}}
    const amplitude::T
    const τ_r::T
    const seed::Int
    const mode_i::Vector{Int64}
    const mode_j::Vector{Int64}
    const index::I
    const partner::I
    const kx::R
    const ky::R
    const phase::C
    const phase_host::Vector{Complex{T}}
    const jumps::P
    const partials::P
    const result::P
    const result_host::Vector{NTuple{2,T}}
    const clock::ExactRedrawClock{T}
    t_reset::T
end

function fixed_amplitude_forcing(A::T, τ::T, seed::Int, mode_i, mode_j, index, partner, kx, ky) where {T}
    backend = get_backend(index)
    count = length(index)
    phase = KernelAbstractions.zeros(backend, Complex{T}, count)
    jumps = KernelAbstractions.allocate(backend, NTuple{2,T}, count)
    partials = KernelAbstractions.allocate(backend, NTuple{2,T}, cld(count, RESET_SUM_CHUNK))
    result = length(partials) == 1 ? partials : KernelAbstractions.allocate(backend, NTuple{2,T}, 1)
    return FixedAmplitudeForcing(A, τ, seed, mode_i, mode_j, index, partner, kx, ky, phase,
                                 zeros(Complex{T}, count), jumps, partials, result,
                                 Vector{NTuple{2,T}}(undef, 1), ExactRedrawClock(τ), T(-Inf))
end

function fixed_amplitude_parameters(::Type{T}, amplitude, period) where {T}
    T in (Float32, Float64) || throw(ArgumentError("fixed-amplitude forcing needs a Float32 or Float64 grid"))
    A, τ = T(amplitude), T(period)
    isfinite(A) && A > zero(T) ||
        throw(ArgumentError("amplitude must be finite and positive in $T, got $amplitude"))
    τ > zero(T) && (isfinite(τ) || isinf(period)) ||
        throw(ArgumentError("τ_r must be positive in $T, with Inf allowed, got $period"))
    return A, τ
end

function FixedAmplitudeForcing(grid::Grid{T}, support; amplitude::Real, τ_r::Real, seed::Integer) where {T}
    A, τ = fixed_amplitude_parameters(T, amplitude, τ_r)
    typemin(Int) <= seed <= typemax(Int) || throw(ArgumentError("seed must fit in Int, got $seed"))
    positions = support_positions(grid, support)
    isempty(positions) && throw(ArgumentError("the forcing support holds no mode of the grid"))
    nkx = grid.Nx ÷ 2 + 1
    labels = Tuple{Int,Int}[]
    for position in positions
        row, i = divrem(position - 1, nkx)
        j = signed_index(row + 1, grid.Ny)
        (i > 0 || j > 0) && push!(labels, (i, j))
    end
    sort!(labels)
    mode_i = Int64[first(label) for label in labels]
    mode_j = Int64[last(label) for label in labels]
    row(j) = j < 0 ? grid.Ny + j : j
    index = Int32[i + 1 + row(j) * nkx for (i, j) in labels]
    partner = Int32[i == 0 ? 1 + row(-j) * nkx : 0 for (i, j) in labels]
    kx, ky = Array(grid.kx)[index], Array(grid.ky)[index]
    backend = grid.backend
    return fixed_amplitude_forcing(A, τ, Int(seed), mode_i, mode_j, to_device(backend, index),
                                   to_device(backend, partner), to_device(backend, kx), to_device(backend, ky))
end

mode_count(f::FixedAmplitudeForcing) = 2 * length(f.index)
check_forcing(::Compressible, ::FixedAmplitudeForcing) =
    throw(ArgumentError("FixedAmplitudeForcing requires the incompressible model"))

function check_reset_step(h)
    isfinite(h) && h > zero(h) ||
        throw(ArgumentError("fixed-amplitude forcing needs a positive, finite time step in the grid type, got $h"))
    return nothing
end

function update_forcing!(::FixedAmplitudeForcing{T}, state, ws, Δt) where {T}
    check_reset_step(T(Δt))
    return ws
end

add_forcing!(dû, ::FixedAmplitudeForcing, state, ws) = dû

@inline function transverse_velocity(A, phase, kx, ky)
    magnitude = hypot(kx, ky)
    return (-(ky / magnitude) * phase * A, (kx / magnitude) * phase * A)
end

@inline function rescaled_velocity(A, ux, uy, kx, ky)
    scale = max(abs(real(ux)), abs(imag(ux)), abs(real(uy)), abs(imag(uy)))
    iszero(scale) && return transverse_velocity(A, one(ux), kx, ky)
    # Divide each component by scale, including when its reciprocal overflows.
    x = complex(real(ux) / scale, imag(ux) / scale)
    y = complex(real(uy) / scale, imag(uy) / scale)
    magnitude = sqrt(abs2(x) + abs2(y))
    return ((x / magnitude) * A, (y / magnitude) * A)
end

@inline function reset_jump(old_x, old_y, new_x, new_y, kx, ky)
    energy = (abs2(new_x) + abs2(new_y)) - (abs2(old_x) + abs2(old_y))
    enstrophy = abs2(kx * new_y - ky * new_x) - abs2(kx * old_y - ky * old_x)
    return energy, enstrophy
end

@kernel function reset_velocity_kernel!(ux, uy, jumps, index, partner, kx, ky, phase, draw, A)
    p = @index(Global)
    @inbounds begin
        i, j = index[p], partner[p]
        k_x, k_y = kx[p], ky[p]
        old_x, old_y = ux[i], uy[i]
        new_x, new_y = draw ? transverse_velocity(A, phase[p], k_x, k_y) :
                             rescaled_velocity(A, old_x, old_y, k_x, k_y)
        E, Z = reset_jump(old_x, old_y, new_x, new_y, k_x, k_y)
        ux[i], uy[i] = new_x, new_y
        # The omitted opposite wavevector cancels the 1/2 for kx > 0.
        # The kx = 0 column stores both wavevectors.
        if j != 0
            pair_x, pair_y = conj(new_x), conj(new_y)
            pair_E, pair_Z = reset_jump(ux[j], uy[j], pair_x, pair_y, -k_x, -k_y)
            ux[j], uy[j] = pair_x, pair_y
            E, Z = E / 2 + pair_E / 2, Z / 2 + pair_Z / 2
        end
        jumps[p] = (E, Z)
    end
end

@inline function sum_reset_jumps(jumps::AbstractVector{NTuple{2,T}}, first, last) where {T}
    E, Z = zero(T), zero(T)
    @inbounds for i in first:last
        jump_E, jump_Z = jumps[i]
        E += jump_E
        Z += jump_Z
    end
    return E, Z
end

@kernel function reset_sum_chunks_kernel!(partials, jumps)
    p = @index(Global)
    first = (p - 1) * RESET_SUM_CHUNK + 1
    last = min(p * RESET_SUM_CHUNK, length(jumps))
    @inbounds partials[p] = sum_reset_jumps(jumps, first, last)
end

@kernel function reset_sum_total_kernel!(result, partials)
    p = @index(Global)
    @inbounds result[p] = sum_reset_jumps(partials, 1, length(partials))
end

function reset_velocity!(f::FixedAmplitudeForcing{T}, state, ws, h) where {T}
    draw = advance_redraw_clock!(f.clock, f.τ_r, h)
    if draw
        rng = step_rng(f.seed, state.n)
        for i in eachindex(f.phase_host)
            f.phase_host[i] = cis(T(2) * T(π) * rand(rng, T))
        end
        copyto!(f.phase, f.phase_host)
        f.t_reset = state.t + h
    end
    backend = ws.transforms.grid.backend
    reset_velocity_kernel!(backend)(state.fields.ux, state.fields.uy, f.jumps, f.index, f.partner,
                                    f.kx, f.ky, f.phase, draw, f.amplitude; ndrange = length(f.index))
    reset_sum_chunks_kernel!(backend)(f.partials, f.jumps; ndrange = length(f.partials))
    if length(f.partials) > 1
        reset_sum_total_kernel!(backend)(f.result, f.partials; ndrange = 1)
    end
    copyto!(f.result_host, f.result)
    return f.result_host[1]
end

forcing_state(f::FixedAmplitudeForcing) =
    (; f.amplitude, mode_i = copy(f.mode_i), mode_j = copy(f.mode_j), clock_words = copy(f.clock.phase),
     started = f.clock.started, t_reset = f.t_reset)

function validate_forcing_state(f::FixedAmplitudeForcing{T}, s; check_amplitude::Bool = true) where {T}
    s.mode_i == f.mode_i && s.mode_j == f.mode_j ||
        throw(ArgumentError("the snapshot and forcing have different wavevectors"))
    isfinite(s.amplitude) && s.amplitude > 0 ||
        throw(ArgumentError("the snapshot forcing amplitude must be finite and positive"))
    (!check_amplitude || s.amplitude == f.amplitude) ||
        throw(ArgumentError("the snapshot has amplitude $(s.amplitude), the forcing $(f.amplitude)"))
    s.clock_words isa AbstractVector{UInt64} && length(s.clock_words) == REDRAW_CLOCK_WORDS ||
        throw(ArgumentError("invalid forcing clock words"))
    s.started isa Bool || throw(ArgumentError("invalid forcing clock started flag"))
    if s.started
        isfinite(f.τ_r) && isfinite(T(s.t_reset)) && !clock_at_least(s.clock_words, f.clock.period) ||
            throw(ArgumentError("invalid saved forcing clock"))
    else
        s.t_reset == T(-Inf) && all(iszero, s.clock_words) ||
            throw(ArgumentError("invalid saved forcing clock before its first draw"))
    end
    return nothing
end

function set_forcing_state!(f::FixedAmplitudeForcing{T}, s::NamedTuple) where {T}
    validate_forcing_state(f, s)
    copyto!(f.clock.phase, s.clock_words)
    f.clock.started = s.started
    f.t_reset = T(s.t_reset)
    return f
end

function convert_float(::Type{T}, f::FixedAmplitudeForcing) where {T<:AbstractFloat}
    A, τ = fixed_amplitude_parameters(T, f.amplitude, f.τ_r)
    converted = fixed_amplitude_forcing(A, τ, f.seed, copy(f.mode_i), copy(f.mode_j), f.index, f.partner,
                                        T.(f.kx), T.(f.ky))
    if τ == f.τ_r
        copyto!(converted.clock.phase, f.clock.phase)
        converted.clock.started = f.clock.started
        converted.t_reset = T(f.t_reset)
    end
    return converted
end

"""
    reset_forcing!(forcing) -> forcing

Restore a forcing to its constructor state before a restart that selects fresh forcing
(ADR-0036). This hook does no work for a stateless forcing. A custom forcing with mutable
state can supply a method that resets that state when a simulation is reused.
"""
reset_forcing!(forcing) = forcing

function reset_forcing!(f::OUForcing)
    fill!(f.z, zero(eltype(f.z)))
    return f
end

function reset_forcing!(f::RandomPhaseForcing{T}) where {T}
    fill!(f.z, zero(Complex{T}))
    fill!(f.z_host, zero(Complex{T}))
    f.t_reset = T(-Inf)
    return f
end

function reset_forcing!(f::FixedAmplitudeForcing{T}) where {T}
    fill!(f.clock.phase, 0)
    f.clock.step = zero(T)
    f.clock.started = false
    f.t_reset = T(-Inf)
    return f
end
