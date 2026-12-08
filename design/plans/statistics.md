# Increment and circulation statistics

Item of `PLAN.md`. Specified with the user on 2026-12-08 (grilling session). Decisions go to ADR-0033 (module design), ADR-0034 (run identity) and ADR-0035 (statistics restart rule).

## Purpose

Gather the statistics of velocity increments and circulation over a log-spaced list of separations `l`, for the study of intermittency against the Mach number. One core computes a statistics sample from the spectral velocity. Two drivers call it: the `STATISTICS` output class of a run (online) and `gather_statistics` on saved snapshots (offline).

## Observables

An observable is a real field `f(x; l, dir)` computed from the spectral velocity. Each observable has a list of directions. Its statistics pool the samples of all directions (see "Pooling").

The first three observables are linear in **u**: `f̂ = m_x(k, l, dir) û_x + m_y(k, l, dir) û_y`, then one inverse FFT. The unit vector of the direction is `ê`, and `ê⊥ = ẑ × ê`.

| Name | Directions | Definition | `(m_x, m_y)` |
|---|---|---|---|
| `du_par` (parallel increment) | `x`, `y` | `[u(x + l ê) − u(x)] · ê` | `x`: `(e^{ik_x l} − 1, 0)`; `y`: `(0, e^{ik_y l} − 1)` |
| `du_perp` (transverse increment) | `x`, `y` | `[u(x + l ê) − u(x)] · ê⊥` | `x`: `(0, e^{ik_x l} − 1)`; `y`: `(−(e^{ik_y l} − 1), 0)` |
| `Gamma` (circulation) | one | `∮ u · dℓ`, counter-clockwise, over `[x, x + l] × [y, y + l]` | `(A(k_x)(1 − e^{ik_y l}), A(k_y)(e^{ik_x l} − 1))` |

with the hat transform `A(k) = (e^{ikl} − 1)/(ik)`, `A(0) = l`. The four edges of the square give the four terms: bottom `+A(k_x) û_x`, top `−A(k_x) e^{ik_y l} û_x`, right `+A(k_y) e^{ik_x l} û_y`, left `−A(k_y) û_y`. The formula is exact for the band-limited field. By Stokes' theorem, `Gamma` equals `∫∫ ω` over the square.

The multiplier is evaluated on the real-FFT layout. The separation is `l = m Δx` with integer `m`, so the phase is `k_x l = 2π (i m mod N_x)/N_x` for the integer mode index `i`. The kernel reduces `i m` modulo `N_x` in integer arithmetic and evaluates `cispi(2 r / N_x)`. When `i m ≡ 0`, the phase factor is exactly 1 and the multiplier exactly 0, so an observable whose product `f̂` is zero mode by mode (a single mode with `k·l ∈ 2πℤ`, `du_par` along `x` in a laminar Kolmogorov flow) is exactly 0 after the inverse FFT, with no roundoff noise. This needs `û` without leakage into other modes: a field set in spectral space has none, while a field that went through physical space (a snapshot, or a mode sampled with `cos.(k .* x)`) carries roundoff in every mode and gives a roundoff-level `f`. The same holds for `k_y`. Each multiplier satisfies `m(−k) = conj(m(k))`, so the product keeps the Hermitian symmetry of `û` on the `kx = 0` column, and no `enforce_hermitian!` is needed. On the Nyquist row and column, the multiplier is not Hermitian. `û` is zero there after `truncate!`, so the product is zero too. A blocking test checks this on a field with all retained modes set.

### Extension interface

`src/statistics/observables.jl` holds a registry like the one of the diagnostics (ADR-0022):

- `abstract type StatObservable end`; one singleton subtype per observable.
- `directions(obs) -> Tuple` of direction symbols.
- `multipliers(obs, i, j, m, geom, dir) -> (m_x, m_y)`, scalar functions of type `Complex{T}`, evaluated inside one kernel. `geom` is the isbits tuple `(; Lx, Ly, Nx, Ny)` and `dir` is `Val(:x)`, `Val(:y)` or `Val(:none)`, because a GPU kernel takes neither a `Grid` nor a `Symbol`. `i ≥ 0` and signed `j` are the integer mode indices, and `m = l/Δx` is the integer separation. The helper `phase(T, i, m, N) = cispi(2 mod(i m, N) / N)` gives the exact phase factor `e^{ikl}` in type `T`; `phase_minus_one(T, i, m, N)` gives `e^{ikl} − 1` without cancellation; the wavenumbers are `k_x = 2π i / L_x`, `k_y = 2π j / L_y`.
- `observable_field!(out, obs, fields, m, dir, sw)` (integer separation `m = l/Δx`): the general method, which writes the real field to `out`. Its default method applies `multipliers` and the inverse FFT. A nonlinear observable (for example one with the density) overrides it.
- `register_observable!(name, obs)`.

A new linear observable needs one subtype, `directions`, `multipliers` and `register_observable!`.

### Pooling

The statistics of an observable pool its directions. A moment is the mean of the per-direction moments. Each direction adds its counts to the same histogram. Pointwise averaging of the directions is not used: it gives another random variable with a narrower PDF.

### Model

The online class and the offline driver accept both models. They use the plain velocity `u` (`state.fields.ux`, `uy`). The file stores the model in its attributes. Density-weighted observables go to Ideas.

## Separations

`l_n = Δx · round(r^n)`, with duplicates removed, from `Δx` to `l_max = min(Lx, Ly)/2`. The keyword `n_l` (default 16) sets `r = (l_max/Δx)^{1/(n_l − 1)}`. The rounding can merge values at small `l`, so the list can hold fewer than `n_l` separations; the file stores the list that the run uses. The values are integer multiples of `Δx`: a test compares them with direct subtraction on the grid, and the online and offline paths use the same values. The keyword `l` overrides the list; each value must be an integer multiple of `Δx` in `(0, l_max]`.

## Moments

For each observable and separation, at each statistics sample:

- signed moments `⟨f^p⟩` for each `p` of the `signed` list; each `p` must be an integer `≥ 1` (`ArgumentError` otherwise);
- absolute moments `⟨|f|^p⟩` for each real `p > 0` of the `abs` list (`ArgumentError` for `p ≤ 0`, because `|f|^p` is not finite where `f = 0`).

`⟨·⟩` is the mean over the grid points. The per-sample mean uses the float type `T` of the grid with a tree reduction. Running sums use `Float64`. To keep Float32 sums in range, the core first computes `σ = √⟨f²⟩` of the field. It then reduces `(f/σ)^p` in type `T` and multiplies the mean by `σ^p` in `Float64` on the host. The sum over `N²` points of `(f/σ)^p` stays below the Float32 limit `3·10³⁸` while `N² · (max|f|/σ)^p < 3·10³⁸`. For `N = 8192` and `max|f|/σ = 100`, this allows `p ≤ 15`. `StatisticsOutput` warns when the largest `p` exceeds 12 in a Float32 run; 12 leaves a margin below the bound 15. When `σ = 0` exactly, the core skips the division: every moment is 0, and every grid point counts in the bin that holds 0. The rule has no threshold, so it never zeroes a resolved field. Histogram counts of values within roundoff of a bin edge can differ between devices; the tests use `ExplicitBins` to avoid this. Otherwise the core throws when a per-sample mean is not finite.

The keyword `p` selects the moments and the observables at the same time:

```julia
p = (du_par = (signed = 1:6, abs = 1:8),
     du_perp = (signed = 1:6, abs = 1:8),
     Gamma = (signed = 2:2:6, abs = [0.5, 1, 2, 3, 4]))
```

An observable that is absent is not computed. A kind (`signed`, `abs`) that is absent is not computed. The default is all three observables, with `signed = 1:6` and `abs = 1:8`.

## Histograms

One signed histogram per (observable, separation). The |f| histogram comes from it in the reader: `P(|f|) = P(f) + P(−f)`. This needs edges that are symmetric around 0.

The user gives the edges per (observable, separation). There is no default; `StatisticsOutput` throws an `ArgumentError` without them.

- Bins are left-closed, `[a, b)`; the last bin is closed, `[a, x_max]`. Values outside `[−x_max, x_max]` count as underflow or overflow.
- `LinearBins(n, x_max)`: `n` equal bins on `[−x_max, x_max]`. `n` must be even (`ArgumentError` otherwise), so 0 is an edge, and the bin `[0, x_max/(n/2))` holds 0.
- `LogBins(n, x_min, x_max)`: `n` log-spaced |f| bins on `[x_min, x_max]`, mirrored around 0, plus one central bin `[−x_min, x_min)` that holds 0.
- `ExplicitBins(edges)`: given edges, sorted and symmetric around 0 (`ArgumentError` otherwise). Tests use it to place edges between known values.
- The keyword `bins` takes a table `observable => [bins for each l]`, or the path of a TOML file written by `estimate_bins`.

Counts are `Int64`. Underflow and overflow counts are separate. Each sample also records `max|f|` per (observable, separation), so clipped tails are visible. A GPU histogram uses atomic adds (`Atomix`, through KernelAbstractions).

### Estimating the edges

`estimate_bins(outdir; snapshots, observables, l, p_max, n_samples, B = 2, x_min_factor = 1e-3, bins_per_peak = 20, n_max = 10_000, kind = :linear, out = "bins.toml")` is a package function in `src/statistics/`, because `StatisticsOutput` reads its TOML. The script `benchmark/estimate_bins.jl` calls it from the command line. It reads a few snapshots and writes a TOML of edges:

- range: `x_max = B · max|f|` over the sample; `x_min = x_min_factor · σ_l` for `LogBins`;
- width: let `x*` be the peak of `|x|^{p_max} P(x)`, estimated from the sample. The bin width resolves the width of this peak with `bins_per_peak` bins. `n` follows from the width and the range, capped at `n_max`. For `LogBins`, the same rule sets the bins per decade near `x*`;
- report: the expected count in the outermost occupied bins after `n_samples` samples, to show whether the tail will converge.

## Storage

### Modes

- **Light mode** (default): running sums of the moments, the histogram counts with underflow and overflow, the running maximum of `|f|`, and `n_samples`.
- **Medium mode**: the light variables, plus one record per statistics sample, along the unlimited dimension `time`, without histograms. A record holds `time`, `step`, `index`, the per-sample moments, underflow and overflow counts and `max|f|`, and the per-direction moments. It gives the convergence of each moment against the sample count at about 14 kB per sample at the defaults (see below).
- **Heavy mode**: in addition, one record per statistics sample, along the unlimited dimension `time`. A record holds the per-sample moments, histograms, underflow and overflow counts and `max|f|`, and the per-direction moments of `du_par` and `du_perp` before pooling (isotropy check). Per-direction histograms are not stored: the per-direction moments are enough for the isotropy check.
- **Record size**: the moments take `n_l × (Σ n_p + 2 Σ' n_p) × 8 B` per record, where `Σ` runs over all (observable, kind) pairs and `Σ'` over those of `du_par` and `du_perp` (per-direction moments). At the defaults (`n_l = 16`, `n_p = 6 + 8` per observable) this is 16 × (42 + 56) × 8 B ≈ 12.5 kB, plus the underflow, overflow and `max|f|` values, about 14 kB in all. This is the medium record. A heavy record adds the histograms, `n_l × 3 × n_bins × 8 B`: 1 MB per record for 20 × 3 × 2000, or 10 GB for 10⁴ samples before compression. The histogram variables use NetCDF deflate (level 4); most bins of a single record are zero, so they compress well. `StatisticsOutput` logs the estimated uncompressed size per sample when the run starts.

The file stores raw sums and counts. The reader normalises them, so a restart and a later offline call can keep adding.

### Layout of `statistics.nc`

- Dimensions: `l`; for each (observable, kind) a dimension `p_<obs>_<kind>`; for each observable a dimension `bin_<obs>` (largest `n` over `l`, padded with NaN edges); `dir` (2); unlimited `time` (medium and heavy modes).
- Coordinates: `l`; `p_<obs>_<kind>`; `edges_<obs>` `(bin + 1, l)`.
- Light variables: `sum_<obs>_<kind>` `(p, l)` (`Float64`, the sum over samples of the pooled per-sample moment, that is the mean over directions); `hist_<obs>` `(bin, l)`, `under_<obs>`, `over_<obs>` `(l)` (`Int64`); `max_<obs>` `(l)` (type `T`, running maximum); `n_samples`; `last_step`; `last_index` (`Int64` scalars).
- Medium variables: `time`, `step`, `index` (the period index of the sample, `Int64`); `moment_<obs>_<kind>` `(p, l, time)` (`Float64`, the per-sample mean after the `σ^p` rescaling, so the rebuild of the sums repeats the same `Float64` additions); `under_<obs>_t`, `over_<obs>_t` `(l, time)` (`Int64`), `max_<obs>_t` `(l, time)` (type `T`); `moment_<obs>_<kind>_dir` `(p, l, dir, time)` for observables with two directions.
- Heavy variables: the medium variables, plus `hist_<obs>_t` `(bin, l, time)`.
- Attributes: the run parameters (ADR-0024), `run_id`, `mode`, `period`, `model`.

### Live file

At each statistics sample, the run also writes `statistics_live.nc`: the light variables only. The run writes it to a temporary name in the same directory, then renames it. A reader never sees a partial file. Size: about `n_l × 3 × n_bins × 8 B`, for example 1 MB for 20 × 3 × 2000.

## Online driver

`Simulation(...; outputs = (STATISTICS = StatisticsOutput(; period, p, l, n_l, bins, mode = :light, device = :stepper),))`.

- `STATISTICS` is a new entry of `OUTPUT_CLASSES`. It samples at times `t ≥ t_start` (keyword, default 0, to skip the spin-up).
- Sample times: the file stores `last_index`, the period index `j` of the last sample. The next sample is at the first step whose time `t` satisfies `t + Δt/2 ≥ (last_index + 1) · period`. After a sample at time `t`, the run sets `last_index = floor((t + Δt/2)/period)`, the `period_index` of that step. A step can pass more than one period multiple when `Δt > period`, or when `t_start > 0`; the update skips the passed multiples. The rule does not depend on the `Δt` of earlier segments, so a restart with another `Δt` neither loses nor repeats a period multiple. A new statistics file, on a new or a continued run that starts at `t₀`, sets `last_index = max(floor((t₀ + Δt/2)/period), j_start − 1)`, with `j_start = ceil((t_start − Δt/2)/period)`, the first period index whose step lies at or after `t_start`. The shift by `Δt/2` matches the `period_index` rule and absorbs the rounding of the quotient (for example `2.1/0.3 = 7.000000000000001`). The first sample is then at the first period multiple after `t₀` and at or after `t_start`. Examples: `t₀ = 0`, `t_start = 0` gives the first sample at `period`; `t_start = 5 period` gives it at `5 period`; a new file on a run continued at `t₀ = 3.2 period` gives it at `4 period`. `STATISTICS` takes no sample at the first step of a segment (`s = 0` in `run!`): on a new run that state is the initial condition, and on a continued run the previous segment owns it.
- `device = :stepper` samples on the device of the time stepper, between two steps. It reuses `workspace.physical.ux` as the real buffer: `rhs!` and the diagnostics overwrite it before they read it. The complex scratch is a new `Workspace` field `statistics`, one spectral array, allocated once when the run has a `STATISTICS` output and `nothing` otherwise. `workspace.forcing` is not reused: `update_forcing!` writes only the forced modes, and `record_injection!` reads the whole buffer. A blocking test checks that `global.nc` and `spectral.nc` are identical with and without `STATISTICS`.
- `device = :cpu_async` with a GPU stepper: at a sample time, the run copies `ûx` and `ûy` to host buffers and starts `Threads.@spawn` on the core. The GPU continues stepping. Allocated once: two host complex fields, one complex scratch, one real field and CPU FFT plans. One sample may be pending. If the next sample time comes first, `run!` waits and adds the wait time to the runtime log. The task is the only writer of `statistics.nc` and the live file. It needs `Threads.nthreads() ≥ 2`; otherwise `StatisticsOutput` throws an `ArgumentError`. `run!` waits for the pending task before it closes the files.
- The core loops over (separation, observable, direction): one field, then all its moments and its histogram, then the next field. Each field reuses the same buffer.

### Sampling period check

`U_rms = √⟨|u|²⟩`, the grid mean over both components, without density weight. This is the compressible GLOBAL diagnostic `u_rms`; the incompressible model computes it as `√(2 E_kin)`. At each statistics sample, the run computes `T_eddy = L_f / U_rms`, with `L_f = 2π/k̄_f` and `k̄_f` the mean `|k| = √(grid.k2)` over the positions `ForcedModes.index` of the forced modes. It warns, once per segment, when `period` lies outside `[0.1, 1] · T_eddy`. It skips samples with `U_rms = 0`. The check repeats at each sample because `U_rms` grows during the spin-up. Without forcing, it skips the check.

## Offline driver

`gather_statistics(outdir; out = "statistics_offline.nc", p, l, n_l, bins, mode = :light, device, stride = 1, t_start = 0)`:

- builds the `Grid` from the snapshot attributes (`grid_Lx`, `grid_Ly`, `grid_Nx`, `grid_Ny`, `float_type`) on the backend of `device`. It needs no `Problem` and no forcing;
- reads `ux` and `uy` of `snap_*.nc` of `outdir/fields` with `t ≥ t_start`, every `stride`-th one. The function `read_velocity!(fields, grid, transforms, buffer, path)` does the part of `read_snapshot!` that the core needs: host read, copy to the device, `to_spectral!` and `truncate!`. `read_snapshot!` calls it, so both paths use the same code;
- calls the core;
- skips the sampling period check: it has no forcing support. It reports `U_rms` per snapshot in the log instead;
- drops a snapshot whose step equals the step of the previous one (a continued run with FIELDS writes the state of its first step again), before the stride applies;
- warns when the snapshot times are not equally spaced;
- on an existing `out`, checks `run_id`, the separations, the `p` lists, the edges, the mode, `stride` and `t_start`, and adds only snapshots with `step > last_step`. This lets it process new snapshots of a run that is still going. A different `stride` or `t_start` throws an `ArgumentError`;
- uses `device` for the core: `:cpu` or a GPU backend.

### Final snapshot

A run with `STATISTICS` writes a snapshot at the end of each segment, also when it reaches `t_end`, unless the last step already has one. Today `run!` writes a final snapshot only at the walltime limit or on a failed check. Without this snapshot, a run that ends at `t_end` and then continues restarts from a snapshot before `last_step`, and light mode rejects it (see "Restart rule").

### Output directory

`run_files` lists `statistics.nc`, `statistics_live.nc` and the temporary file `statistics_live.nc.tmp` that a killed run can leave. A new run then rejects an `outdir` that holds them unless `overwrite = true`, as for the other output files.

## Run identity

- A new run creates `run_id`, a UUID (`UUIDs`, a standard library). The run table (`run_parameters`) holds it, so `params.toml`, every `.nc` file and every snapshot carry it as `run_run_id`.
- A plain `restart!` reads `run_id` from the snapshot and keeps it.
- An upscaling restart creates a new `run_id`. It starts a new statistics file.
- A snapshot without `run_id` (older runs): a restart creates a new one and warns; `gather_statistics` accepts it with a warning.

## Restart rule

On a continued run from step `n₀`, with an existing `statistics.nc`:

- a different `run_id`, separations, `p` lists, edges, mode, `period` or `t_start` throws an `ArgumentError`;
- a different physical parameter (the `model`, `grid` and `forcing` tables of the run parameters) throws an `ArgumentError`. `run_id` alone does not detect this: `restart!` keeps `run_id`, and `read_snapshot!` checks the grid size, forcing type and seed but not the model parameters (viscosity, equation of state) or the forcing amplitude. Driver settings of the `run` table, such as `Δt`, may change;
- heavy mode drops the records with `step > n₀` and rebuilds every light variable from the kept records: the sums, histograms, underflow and overflow counts, running maximum, `n_samples`, `last_step` and `last_index` (from the `index` of the last kept record). The rebuild adds the records in time order, so it gives the same `Float64` sums as the original run;
- light and medium modes with `last_step > n₀` throw an `ArgumentError`. The cumulative histograms cannot drop the later samples. The message says to restart from a snapshot at or after `last_step`, to use heavy mode, or to choose a new statistics file. `last_step = n₀` is the normal case after a stop at the walltime limit.

A run that `check!` stops writes a snapshot of the failed state. The recovery restarts from an earlier snapshot, so light and medium modes then reject the file. Heavy mode supports this recovery. The user accepts this: on such a restart of a large run, the user starts a new statistics file (grilling, 2026-12-08).

## Plotting

`plot_statistics(outdir; observable, l, p, kind = :signed, file = "statistics_live.nc", watch = nothing)`, stub in `src/plotting.jl`, Makie method in `ext/` (ADR-0012, ADR-0029):

- panel 1: `x^p P(x)` (or `|x|^p P(|x|)`) for the given `l` and each `p`;
- panel 2: the direct moment against `∫ x^p P(x) dx` from the histogram, per `p`;
- panel 3 (medium and heavy modes, file `statistics.nc`): the running moment against the sample count;
- `watch = s`: re-read the file every `s` seconds and update the panels, for a run in progress.

A reader `read_statistics(path)` in `src/` normalises the sums and returns the moments and PDFs.

## Benchmark

`benchmark/statistics.jl --N --model --T --n_l --p --n_bins --period --Δt`:

- measures the cost of one statistics sample on the CPU (all threads) and on the GPU;
- reads the GPU step time from `results/<machine>.toml`;
- recommends `:cpu_async` when `t_sample,CPU < (period/Δt) · t_step,GPU`, otherwise `:stepper`;
- offline: compares the CPU and GPU cost per snapshot, including file reading.

`benchmark/predict.jl` adds the sample cost to its prediction.

## Acceptance checks

1. **blocking** (CPU and CUDA, `run_tests(backend)`):
   - single Fourier modes at `N = 16`: `du_par`, `du_perp` and `Gamma` match their analytic values;
   - integer `l`: the spectral increments match direct subtraction on the grid; `Gamma` matches `∫∫ ω` over the square (both from the spectral formula and from a direct sum);
   - moments and histograms of a known field match hand-computed values, including pooling and the |f| histogram;
   - multipliers with `k·l ∈ 2πℤ` are exactly 0, and `du_par` along `x` of a laminar Kolmogorov flow gives `σ = 0` exactly (zero branch); a Float32 `Gamma` at `l = Δx` in a box `Lx = Ly = 10⁻⁶` at `N = 16`, for a single mode with `k = 2π/L` and `U_rms = 1`, gives nonzero moments that match the analytic value to `rtol = 10⁻³`; there `|Gamma| ≤ U k l² ≈ 2.5·10⁻⁸`, far below any velocity-unit threshold such as `10 eps(Float32) U_rms ≈ 10⁻⁶`;
   - non-integer or non-positive signed `p`, non-positive absolute `p`, odd `n` of `LinearBins`, missing edges and asymmetric edges throw `ArgumentError`;
   - light, medium and heavy modes give the same totals;
   - restart: the light-mode and medium-mode rejection, the heavy-mode drop and the `run_id` mismatch;
   - online and offline on the same snapshots agree: each moment to `atol = rtol · σ^p`, with `σ` the rms of the field at that separation and `rtol = 10⁻¹⁰` (Float64) or `10⁻⁴` (Float32). A tolerance relative to the moment alone fails on moments that are 0 analytically (`⟨f⟩`, odd moments of a single mode), whose computed value is path-dependent roundoff. They cannot agree bitwise, because `read_snapshot!` goes through physical space, `to_spectral!` and `truncate!`. The test uses a single-mode field, whose grid values are known in closed form, and `ExplicitBins` with edges at midpoints between consecutive distinct values, so the histograms are identical;
   - `:cpu_async` with a GPU stepper agrees with `:stepper` at the same tolerances (CUDA only); FFTW and cuFFT round differently;
   - `global.nc` and `spectral.nc` are identical with and without `STATISTICS`;
   - a heavy-mode restart from an earlier snapshot rebuilds light variables equal to those of an uninterrupted run up to that step;
2. **non-blocking**: a forced incompressible run with a direct enstrophy cascade (N = 1024, Float32, forcing at `k_f ≈ 6`, hypoviscosity `m = 1`) reports the slope of `E(k)`, `S₂(l)` and `⟨Gamma²⟩` against `l²` and `l⁴`, `S₃` against `η l³/8` and the flatness, in the enstrophy range. It replaced, on 2026-12-09, a first version at N = 256 that forced near `k_max` and had no enstrophy range; the inverse-cascade report of that version is dropped, because the new run has no inverse-cascade range.
3. **user**: inspect a live `plot_statistics(…; watch = 10)` during the crossed-Kolmogorov acceptance run.
4. **benchmark**: `benchmark/statistics.jl` gives a recommendation; `predict.jl` includes the sample cost.
5. **docs**: a guide page; `@autodocs` for the new files; ADR-0033 to 0035; `GLOSSARY.md` entries for parallel increment, transverse increment, circulation, observable, separation, statistics sample, light mode, medium mode, heavy mode, live file and run identity.

## Out of scope (go to Ideas)

- Density-weighted and other compressible observables.
- More directions than `x` and `y` (angle average over the unit circle).
