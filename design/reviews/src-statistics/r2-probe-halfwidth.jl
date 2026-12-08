# Independent check of peak_of_moment_density: exact expected |x| counts of a unit Gaussian on the
# provisional grid; peak sqrt(p) and half-maximum width of x^p exp(-x²/2) from bisection.
# Run: julia --project=test design/reviews/src-statistics/r2-probe-halfwidth.jl
using CompReS
using CompReS: peak_of_moment_density, PROVISIONAL_BINS
# Bin mass of the unit Gaussian by a 16-point midpoint rule (no special functions needed).
mass(a, b) = sum(exp(-((a + (j - 0.5) * (b - a) / 16)^2) / 2) for j in 1:16) * (b - a) / 16 / sqrt(2π)
function bisect(f, a, b)
    for _ in 1:200
        m = (a + b) / 2
        sign(f(m)) == sign(f(a)) ? (a = m) : (b = m)
    end
    return (a + b) / 2
end
for p in (2.0, 4.0, 6.0, 8.0), x_max in (8.0, 12.0)
    h = PROVISIONAL_BINS ÷ 2
    w = x_max / h
    c = [1e12 * 2 * mass((b - 1) * w, b * w) for b in 1:h]
    xs, lo, hi = peak_of_moment_density(c, w, p)
    g(x) = x^p * exp(-x^2 / 2)
    gs = g(sqrt(p))
    xlo = bisect(x -> g(x) - gs / 2, 1e-9, sqrt(p))
    xhi = bisect(x -> g(x) - gs / 2, sqrt(p), 50.0)
    println("p = $p, x_max = $x_max: x* = $(round(xs; digits = 4)) (exact $(round(sqrt(p); digits = 4))), ",
            "Δ = $(round(hi - lo; digits = 4)) (exact $(round(xhi - xlo; digits = 4))), ratio $(round((hi - lo) / (xhi - xlo); digits = 4))")
end
