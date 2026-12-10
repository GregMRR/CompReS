# Increment and circulation statistics

The statistics module gathers the moments and the histograms of velocity increments and circulation over a list of separations `l`.
It serves the study of intermittency against the Mach number (ADR-0033).
One core computes a *statistics sample* from the spectral velocity.
Two drivers call it: the output class `STATISTICS` of a run (online) and [`gather_statistics`](@ref) on saved snapshots (offline).
Both accept the incompressible and the compressible model and use the plain velocity `u`.

## Observables

An observable is a real field `f(x; l, dir)` computed from the spectral velocity at a separation `l` and a direction.
With the unit vector `ê` of the direction (`x̂` or `ŷ`) and `ê⊥ = ẑ × ê`:

| Name | Directions | Definition |
|---|---|---|
| `du_par` | `x`, `y` | `[u(x + l ê) − u(x)] · ê` (parallel increment) |
| `du_perp` | `x`, `y` | `[u(x + l ê) − u(x)] · ê⊥` (transverse increment) |
| `Gamma` | one | `∮ u · dℓ`, counter-clockwise, over the square `[x, x + l] × [y, y + l]` (circulation) |

Sign conventions:

- `du_perp` along `x` is `δu_y`; along `y` it is `−δu_x`, because `ẑ × ŷ = −x̂`.
- `Gamma` is positive for a positive (counter-clockwise) vorticity. By Stokes' theorem `Gamma = ∬ ω dA` over the square.

The spectral formulas are exact for the band-limited field: one multiplication of `û_x` and `û_y` in Fourier space, then one inverse FFT.
Each separation is an integer multiple of the grid spacing, `l = m Δx`, so the shift phase `e^{i k l}` is exact and a mode with `k l ∈ 2πℤ` gives exactly 0.

**Pooling.**
The statistics of an observable pool its directions.
A moment is the mean of the per-direction moments, and each direction adds its counts to the same histogram.
The module does not average the directions point by point, because that gives another random variable with a narrower PDF.

## Separations and moments

The separations are `l_n = Δx · round(r^n)` from `Δx` to `l_max = min(Lx, Ly)/2`, with `r = (l_max/Δx)^{1/(n_l − 1)}` and `n_l = 16` by default.
The rounding merges equal values, so the list can hold fewer than `n_l` separations; the file stores the list that the run uses.
The keyword `l` replaces the list: each value must be an integer multiple of `Δx` in `(0, l_max]`.

The keyword `p` selects the observables and the moments.
For each separation, `signed` lists the integer orders `p ≥ 1` of `⟨f^p⟩` and `abs` lists the real orders `p > 0` of `⟨|f|^p⟩`.
`⟨·⟩` is the mean over the grid points.

```julia
p = (du_par  = (signed = 1:6, abs = 1:8),
     du_perp = (signed = 1:6, abs = 1:8),
     Gamma   = (signed = 2:2:6, abs = [0.5, 1, 2, 3, 4]))
```

An observable or a kind that the table omits is not computed.
The default, `CompReS.default_moments()`, has the three observables with `signed = 1:6` and `abs = 1:8`.
In a `Float32` run, [`StatisticsOutput`](@ref) warns when the largest order exceeds 12: the sums of `(f/σ)^p` can leave the range of `Float32` for higher orders.

## Histograms and bins

Each (observable, separation) has one signed histogram.
The reader derives the histogram of `|f|` from it: `P(|f|) = P(f) + P(−f)`.
The edges must be symmetric around 0, and the module has no default for them: `bins` is required.

- `LinearBins(n, x_max)`: `n` equal bins on `[−x_max, x_max]`; `n` is even, so 0 is an edge.
- `LogBins(n, x_min, x_max)`: `n` log-spaced `|f|` bins on `[x_min, x_max]`, mirrored around 0, plus one central bin `[−x_min, x_min)`.
- `ExplicitBins(edges)`: sorted edges, symmetric around 0.

Bins are left-closed, `[a, b)`; the last bin is closed.
Values outside the range count as underflow or overflow, and each sample records `max|f|`, so a clipped tail is visible.
`bins` takes a table `observable => [bins for each l]` or the path of a TOML file written by [`estimate_bins`](@ref).

### Choosing the bins with `estimate_bins`

[`estimate_bins`](@ref) reads a few FIELDS snapshots of a run and writes the edges.
The range is `x_max = B · max|f|`.
The bin width resolves the peak of `|x|^{p_max} P(x)`, the part of the PDF that carries the moment of the highest order, with `bins_per_peak` bins.
`p_max` is the highest order that you want to converge.
`n_samples` is the number of statistics samples of the planned run; the function reports the expected count in the outermost occupied bins, which tells whether the tail will converge.

```julia
est = estimate_bins("runs/example"; snapshots = 3, p_max = 6, n_samples = 400, kind = :linear)
est.path        # runs/example/bins.toml
```

Use snapshots of a statistically steady part of the run.
Edges from a short run with weak tails give a range that clips the tails of the longer run; check `max_abs` against the range in the report, and `max|f|` in the output file after the run.
`benchmark/estimate_bins.jl` calls the function from the command line.

## Storage

The statistics file `statistics.nc` stores raw sums and counts, so a restart and a later offline call can keep adding.
There are three modes, set by `mode`.

| Mode | Content | Size |
|---|---|---|
| `:light` (default) | running sums of the moments, histograms with underflow and overflow, running `max|f|`, `n_samples` | fixed; independent of the number of samples |
| `:medium` | light, plus one record per sample (time, step, per-sample and per-direction moments, underflow, overflow, `max|f|`), without histograms | about 14 kB per sample at the defaults |
| `:heavy` | medium, plus the histograms of each sample | adds `n_l × 3 × n_bins × 8 B` per sample before compression, 1 MB for `n_l = 20` and 2000 bins |

The moments of a medium record take `n_l × (Σ n_p + 2 Σ' n_p) × 8 B`.
`Σ` runs over all (observable, kind) pairs and `Σ'` over those of `du_par` and `du_perp`, which store per-direction moments for the isotropy check.
The histogram variables use NetCDF deflate (level 4).
`StatisticsOutput` logs the estimated uncompressed size per sample when the run starts.
Medium mode gives the convergence of each moment against the sample count.
Heavy mode allows a restart from an earlier snapshot (see below).

## Online use

`STATISTICS` is an entry of `outputs`:

```julia
using CompReS

grid  = Grid(; Lx = 2π, Ly = 2π, Nx = 256, Ny = 256, T = Float64, backend = CPU())
model = Incompressible(; ν = 4e-4, large_scale = LargeScaleDissipation(α = 0.5, m = 1))
forcing = OUForcing(grid, band(5, 7); ε = 1.0, τ_f = 0.02, seed = 7)

sim = Simulation(grid, model; forcing, scheme = RK4(), integrating_factor = true, Δt = 2e-3,
                 outputs = (GLOBAL     = Output(period = 1.0),
                            FIELDS     = Output(period = 2.0),
                            STATISTICS = StatisticsOutput(; period = 0.05, t_start = 20.0,
                                                          bins = "runs/pre/bins.toml", mode = :medium)),
                 outdir = "runs/stat")
```

[`StatisticsOutput`](@ref) takes `period`, `p`, `l`, `n_l`, `bins`, `mode`, `device` and `t_start`.
The sample times are the steps nearest to the multiples of `period` that are at or after `t_start`; use `t_start` to skip the spin-up.
A run takes no sample at the first step of a segment.
The run writes `statistics.nc` and the [live file](#Live-plots) `statistics_live.nc`.
The model of the run is stored in the file attributes.

**Devices.**
`device = :stepper` (default) samples on the device of the time stepper, between two steps.
`device = :cpu_async` is for a GPU run: the run copies `û_x` and `û_y` to the host and samples on the CPU in a task, while the GPU continues to step.
At most one sample is pending; if the next sample time comes first, `run!` waits and logs the wait.
`:cpu_async` needs `Threads.nthreads() ≥ 2` (start Julia with `-t 2` or more) and a GPU stepper.
The benchmark recommends the device (see [Benchmark](#Benchmark)).
Sampling does not change the run: `global.nc` and `spectral.nc` are identical with and without `STATISTICS`.

**Sampling period check.**
At each sample, the run computes the eddy turnover time `T_eddy = L_f / U_rms`, with `L_f = 2π/k̄_f` and `k̄_f` the mean `|k|` of the forced modes.
It warns once per segment when `period` lies outside `[0.1, 1] · T_eddy`.
A period much shorter than `T_eddy` gives correlated samples; a period longer than `T_eddy` gives fewer samples per run time.
The check needs a forcing; without one it is skipped.

**Final snapshot.**
A run with `STATISTICS` writes a snapshot at the end of each segment, also when it reaches `t_end`.
A continued run can then restart at `last_step`.

### Restart rules

`restart!` keeps the snapshot's `run_id` with the default options, so a continued run can add to the same `statistics.nc` (ADR-0034, ADR-0035).
Both `upscale = true` and `restore_forcing = false` create a new `run_id`. Use a fresh statistics file for the new run.
A different `run_id`, separation list, `p` lists, edges, mode, `period` or `t_start`, or a different `model`, `grid` or `forcing` table, throws an `ArgumentError`.
Driver settings such as `Δt` may change.

The rule for a restart from step `n₀` depends on the mode:

- `:heavy` drops the records with `step > n₀` and rebuilds the light variables from the kept records. A restart from an earlier snapshot is allowed.
- `:light` and `:medium` throw an `ArgumentError` when `last_step > n₀`, because the cumulative histograms cannot drop the later samples. Restart from a snapshot at or after `last_step`, use heavy mode, or choose a new statistics file. `last_step = n₀` is the normal case after a stop at the walltime limit.

A run that `check!` stops writes a snapshot of the failed state. The recovery restarts from an earlier snapshot, so light and medium modes reject the file; start a new statistics file or use heavy mode.

## Offline use

[`gather_statistics`](@ref) computes the statistics of the snapshots `outdir/fields/snap_*.nc` of a run.
It needs no `Problem` and no forcing, and it has no sampling period check; it logs `U_rms` per snapshot instead.

```julia
path = gather_statistics("runs/stat"; bins = "runs/stat/bins.toml", mode = :medium,
                         stride = 2, t_start = 20.0, device = :cpu)
```

- `stride`: use every `stride`-th snapshot of the selection.
- `t_start`: skip the snapshots before this time.
- `device`: `:cpu` or a backend such as `CUDABackend()`.
- `out`: the statistics file, `statistics_offline.nc` by default, in `outdir`.

The function drops a snapshot with the step of the previous one (a continued segment repeats its first state) and warns when the selected snapshot times are not equally spaced.
The statistics of snapshots equal those of the online run at the same times, to round-off: the snapshot path goes through physical space, so the two differ by about `10⁻¹⁰ σ^p` in `Float64` (`10⁻⁴ σ^p` in `Float32`).

**Continuation.**
When `out` exists, the call continues it.
The file must have the same `run_id`, separations, `p` lists, edges, mode, `stride` and `t_start`; otherwise an `ArgumentError`.
It adds only the selected snapshots with a step after the `last_step` of the file.
Call it again during a run to process the new snapshots.

## Reading the statistics

[`read_statistics`](@ref) reads `statistics.nc`, `statistics_live.nc` or an offline file, and normalises the sums:
the moment is the sum over the samples divided by `n_samples`, and the PDF is `P_b = c_b / (C (x_b − x_{b−1}))`, with `C` the total count including underflow and overflow.

```julia
r = read_statistics("runs/stat/statistics.nc")
r.l                        # separations
r.n_samples
dp = r.observables.du_par
S3 = dp.signed[findfirst(==(3), dp.p_signed), :]   # ⟨du_par³⟩ at each separation
dp.edges[5], dp.pdf[5]     # edges and PDF at the fifth separation
dp.pdf_abs[5]              # PDF of |du_par|
```

The fields of `r.observables.<name>` are `p_signed`, `p_abs`, `signed` and `abs` (`p × l`), `edges`, `pdf`, `abs_edges`, `pdf_abs`, `hist`, `under`, `over` and `max`; medium and heavy files also give `records`, the per-sample values.
A file without samples gives `NaN`.

## Live plots

`plot_statistics` draws the statistics of one observable at the separation nearest to `l` (it needs a Makie backend):

- panel 1: the moment density `x^p P(x)` for each `p`; a converged moment has a density that falls to 0 inside the edges;
- panel 2: the ratio of the moment from the histogram to the direct moment; a value far from 1 shows that the bins do not resolve the moment or that values lie outside the edges;
- panel 3 (medium and heavy mode): the running moment against the number of samples.

With `watch = s`, the figure re-reads the file every `s` seconds and updates the panels.
The default file is the live file `statistics_live.nc`, which the run replaces by a rename at each sample, so the reader never sees a partial file.
Open the plot in a second Julia session while the run goes on:

```julia
using GLMakie, CompReS
fig = plot_statistics("runs/stat"; observable = :du_par, l = 0.3, p = [2, 4, 6], watch = 10)
# ...
stop_watch(fig)      # stops the updates and returns the number of updates
```

The acceptance run `test/acceptance/statistics_live.jl` does this for the crossed Kolmogorov flow.

## Benchmark

`benchmark/statistics.jl` measures the cost of one statistics sample on the CPU and on the GPU, recommends `device = :stepper` or `:cpu_async`, and prints the arguments that add the cost to `benchmark/predict.jl`.
The section [Statistics benchmark](tests_and_gpu.md#Statistics-benchmark) describes the options and the output.

## Example: the enstrophy cascade

The non-blocking check `test/nonblocking/statistics_scaling.jl` is a complete statistics run.
It drives a forced incompressible flow with a direct enstrophy cascade and compares the statistics with the smooth-field and the cascade predictions.
Run it alone with `julia --project=test test/nonblocking/statistics_scaling.jl`.
On CUDA it takes about 8 min on an RTX 5070 and writes the figure below; the CPU fallback (`N = 256`) has almost no enstrophy range and only shows that the script runs.

### Parameter choices

- **Grid and float type.** `N = 1024`, so `k_max ≈ 341`. The run uses `Float32`: on the RTX 5070, `Float64` is about 10 times slower per step. The moments go up to order 6, far below the `Float32` limit of 12.
- **Forcing.** [`OUForcing`](@ref) on the band `5 ≤ |k| ≤ 7` (`k_f ≈ 6`) with `ε = 1` and `τ_f = 0.02`. The enstrophy injection rate is `η ≈ ε k_f² ≈ 30`. A forcing at large scale leaves about 1.5 decades of wavenumbers for the enstrophy range.
- **Large-scale dissipation.** Hypoviscosity `m = 1`, `α = 0.5`: the rate `α/k²` removes the energy of the inverse cascade at `k ≈ 1–2` and takes little enstrophy. Linear friction takes `2αZ` at all scales: at `α = 0.5`, a test run at `N = 512` lost most of the enstrophy injection to friction, and at `α = 0.1` a condensate grew at `k = 1`. With the hypoviscosity, the large-scale term takes an enstrophy rate of 4.7, against 28.1 for the viscosity.
- **Viscosity.** `ν = 10⁻⁴` sets the dissipation wavenumber `k_d = η^{1/6} ν^{-1/2} ≈ 170`, half of `k_max`. Between `k_f` and `k_d` lies a factor of about 30.
- **Time.** `Δt = 2.5 × 10⁻⁴` (CFL number below 0.5). The preliminary segment (`t = 0` to `15`) reaches the statistically steady state at `t ≈ 6` and gives three snapshots to [`estimate_bins`](@ref). The statistics segment (`t = 15` to `115`) takes 1000 samples with `period = 0.1`, inside `[0.1, 1] · T_eddy` (`T_eddy ≈ 0.35`), in medium mode. The medium records give the error of `S₃` from block means.

The enstrophy range in separations is `l_d ≤ l ≤ l_f/4`, with `l_d = 2π/k_d ≈ 0.036` and `l_f = 2π/k_f ≈ 1.05`.

### Results

Measured values of one run (CUDA, `Float32`, 7.5 min wall time):

| Quantity | Prediction | Measured |
|---|---|---|
| `E_kin`, `Z`, means of the two halves of the statistics segment | equal (steady state) | 4.71 / 4.75, 99.4 / 101.8 |
| enstrophy budget: injection, small-scale `η`, large-scale | injection = `η` + large-scale | 28.6, 28.1, 4.7 (injection: mean of samples of a noisy rate) |
| enstrophy flux `Pi_Z(k)/η`, `8 ≤ k ≤ 32` | 1 | 0.93–0.99 |
| slope of `E(k)`, `12 ≤ k ≤ 87` | −3 (log correction steepens it) | −3.54 |
| slope of `S₂(l)` of `du_par`, `0.036 ≤ l ≤ 0.26` | 2 (log correction lowers it) | 1.82 (local 1.90 to 1.59) |
| slope of `⟨Gamma²⟩`, same range | 4 (log correction lowers it) | 3.75 (local 3.86 to 3.37) |
| `S₃/(η l³/8)` of `du_par`, `0.05 ≤ l ≤ 0.4` | 1 (Lindborg 1999, Bernard 1999) | 0.61 to 0.87, positive |
| flatness `S₄/S₂²` of `du_par`, `l ≤ 0.26` | about 3 (near Gaussian) | 3.42–3.45 |

Below `l_d`, the field is smooth: the local slopes of `S₂` and `⟨Gamma²⟩` reach 1.99 and 3.98 at `l = Δx`.
In the enstrophy range, the vorticity spectrum `Z(k) ∝ k^{-1}` adds a logarithm: `⟨Gamma²⟩ ∝ l⁴ ln(l_f/l)`, so the local slope decreases from 4 towards the forcing scale.
`S₃` is positive at all separations and reaches 87 % of the third-order law `⟨du_par³⟩ = η l³/8`; the law needs a wider range to hold exactly.

![Energy spectrum, S₂ and ⟨Gamma²⟩, and S₃ against η l³/8 in the enstrophy cascade. Dotted lines: forcing and dissipation scales.](assets/enstrophy_cascade.png)

### The script

The page includes the file `test/nonblocking/statistics_scaling.jl` when the docs are built:

```@eval
import CompReS, Markdown
path = joinpath(pkgdir(CompReS), "test", "nonblocking", "statistics_scaling.jl")
Markdown.MD(Markdown.Code("julia", read(path, String)))
```
