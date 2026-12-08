# Round 5 probe: the zero-field rule of plan l.56, `σ ≤ 10 eps(T) U_rms`, against a resolved Gamma field.
# Run: julia --project=. design/reviews/statistics/r5-probe-threshold.jl   (about 20 s, 1 GB)
# Field: laminar Kolmogorov flow u_x = sin(2π y / L), u_y = 0. Gamma over the square [x, x+l] × [y, y+l]
# is, exactly, Gamma = -(L/2π) l [sin(2π(y+l)/L) - sin(2π y/L)] · (2π/L) ... computed below in closed form.
using FFTW, Printf

function probe(T, N, L, m)
    Δx = L / N
    y = T.((0:N-1) .* Δx)
    k1 = T(2π / L)
    ux = repeat(reshape(sin.(k1 .* y), 1, N), N, 1)   # ux[ix, iy] depends on y only
    û = rfft(ux)
    l = T(m * Δx)
    ky = T.(2π / L .* fftfreq(N, N))                   # kx = 0 column only is nonzero: A(0) = l
    naive = [l * (1 - cis(ky[j] * l)) for j in 1:N]
    stable = [l * (-2im * sin(ky[j] * l / 2) * cis(ky[j] * l / 2)) for j in 1:N]
    out = Dict{Symbol,Any}()
    for (name, mult) in ((:naive, naive), (:stable, stable))
        ĝ = copy(û)
        ĝ .*= reshape(mult, 1, N)
        g = irfft(ĝ, N)
        out[name] = g
    end
    # exact Gamma (Float64): ω = -∂y u_x = -k1 cos(k1 y); Gamma = ∫∫ ω = -l [sin(k1(y+l)) - sin(k1 y)]
    yy = (0:N-1) .* (L / N); lb = m * L / N
    exact = -lb .* (sin.(2π / L .* (yy .+ lb)) .- sin.(2π / L .* yy))
    σ_exact = sqrt(sum(abs2, exact) / N)
    U_rms = sqrt(sum(abs2, Float64.(ux)) / N^2)
    thr = 10 * eps(T) * U_rms
    @printf("%-7s N=%5d L=%6.3f l=%d Δx: σ_exact=%.3e  threshold 10eps(T)U_rms=%.3e  zeroed=%s\n",
            T, N, L, m, σ_exact, thr, σ_exact <= thr)
    for name in (:naive, :stable)
        g = out[name]
        σ = sqrt(sum(abs2, Float64.(g)) / N^2)
        err = maximum(abs.(Float64.(g[1, :]) .- exact)) / σ_exact
        @printf("    %-6s multiplier: σ_computed=%.3e  max|err|/σ_exact=%.2e  zeroed by rule=%s\n",
                name, σ, err, σ <= thr)
    end
end

probe(Float32, 8192, 2π, 1)   # default box of the project, largest planned grid
probe(Float32, 8192, 2π, 2)
probe(Float32, 4096, 1.0, 1)  # unit box
probe(Float64, 4096, 1.0, 1)
