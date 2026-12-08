# Round 6 probe: plan l.23 claims that, with the integer phase reduction, "a single mode with k·l ∈ 2πℤ" and
# "du_par along x in a laminar Kolmogorov flow" give an observable that "is exactly 0 after the inverse FFT".
# The multiplier is exactly 0 only on the modes with i m ≡ 0 (mod N). This holds for the whole field only if
# û is exactly 0 on every other mode. Here the field is built in physical space and transformed with FFTW
# (as `read_velocity!` and an initial condition do), then the exact integer-phase multiplier is applied.
# Run: julia --project=. design/reviews/statistics/r6-probe-exactzero.jl
using FFTW, Printf

mult(i, m, N) = (r = mod(i * m, N); r == 0 ? zero(ComplexF64) : cispi(2r / N) - 1)

function du_par_x(ux, m)
    N = size(ux, 1)
    û = rfft(ux)                         # dim 1 = x, half axis
    for ix in 1:size(û, 1)
        û[ix, :] .*= mult(ix - 1, m, N)  # kx index i = ix - 1 >= 0
    end
    return irfft(û, N)
end

stats(f) = (σ = sqrt(sum(abs2, f) / length(f)), mx = maximum(abs, f), m1 = sum(f) / length(f), m3 = sum(f .^ 3) / length(f))

for N in (16, 64, 256), (k, m) in ((4, 4), (2, 8), (1, 0))
    m == 0 && (m = N)    # skip
    m > N ÷ 2 && continue
    x = (0:N-1) .* (2π / N)
    # single mode along x, varying with x: u_x = cos(k x)
    ux1 = repeat(cos.(k .* x), 1, N)
    s1 = stats(du_par_x(ux1, m))
    # same mode, built with sinpi-exact values (cospi(2 k j / N))
    ux1e = repeat(cospi.(2k .* (0:N-1) ./ N), 1, N)
    s1e = stats(du_par_x(ux1e, m))
    # laminar Kolmogorov: u_x = sin(k y), constant in x
    uxK = repeat(reshape(sin.(k .* x), 1, N), N, 1)
    sK = stats(du_par_x(uxK, m))
    @printf("N=%4d k=%d l=%2dΔx  single cos(kx): σ=%.2e max=%.2e   cospi-built: σ=%.2e   Kolmogorov sin(ky): σ=%.2e\n",
            N, k, m, s1.σ, s1.mx, s1e.σ, sK.σ)
end

# Odd moments of a single mode that is NOT annihilated (l = 3Δx, k = 1): ⟨f⟩ and ⟨f³⟩ are 0 analytically.
# Two paths that differ only by a physical round trip (as online vs offline) give different roundoff values.
N = 16; x = (0:N-1) .* (2π / N)
ux = repeat(cos.(x), 1, N)
fA = du_par_x(ux, 3)
ux_rt = irfft(rfft(ux), N)               # one physical round trip, as the snapshot path
fC = du_par_x(ux_rt, 3)
for (name, f) in (("A", fA), ("C round trip", fC))
    s = stats(f)
    @printf("path %-13s  ⟨f⟩=% .3e  ⟨f³⟩=% .3e  ⟨f²⟩=%.16e\n", name, s.m1, s.m3, s.σ^2)
end
sA, sC = stats(fA), stats(fC)
@printf("isapprox(⟨f³⟩_A, ⟨f³⟩_C; rtol=1e-10) = %s   isapprox(⟨f²⟩; rtol=1e-10) = %s\n",
        isapprox(sA.m3, sC.m3; rtol = 1e-10), isapprox(sA.σ^2, sC.σ^2; rtol = 1e-10))
