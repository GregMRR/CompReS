# Round 6 probe: does cuFFT give exact zeros on the kx ≠ 0 modes of a field constant in x (laminar Kolmogorov
# flow u_x = sin(k y))? Plan l.194 makes "σ = 0 exactly" a blocking test on CPU and CUDA.
# Also: a single mode cos(k x) built in physical space, at k·l ∈ 2πℤ.
# Run: julia --project=test design/reviews/statistics/r6-probe-cufft.jl
using CUDA, CUDA.CUFFT, Printf
mult(i, m, N) = (r = mod(i * m, N); r == 0 ? zero(ComplexF64) : cispi(2r / N) - 1)
function du_par_x_gpu(ux, m)
    N = size(ux, 1)
    û = Array(rfft(CuArray(ux)))
    M = [mult(ix - 1, m, N) for ix in 1:size(û, 1)]
    û .*= M
    return Array(irfft(CuArray(û), N))
end
for T in (Float64, Float32), N in (16, 64, 1024), (k, m) in ((1, 3), (4, 4))
    x = T.((0:N-1) .* (2π / N))
    uxK = repeat(reshape(sin.(k .* x), 1, N), N, 1)
    fK = du_par_x_gpu(uxK, m)
    ux1 = repeat(cos.(k .* x), 1, N)
    f1 = du_par_x_gpu(ux1, m)
    @printf("%-7s N=%5d k=%d l=%dΔx  Kolmogorov σ=%.2e   single cos(kx) σ=%.2e (k l = 2π·%.3f)\n", T, N, k, m,
            sqrt(sum(abs2, Float64.(fK)) / N^2), sqrt(sum(abs2, Float64.(f1)) / N^2), k * m / N)
end
