# Increment and circulation statistics

Date: 2026-12-08. Status: accepted.

The solver gathers the statistics of velocity increments and of the circulation, for the study of intermittency against the Mach number. Plan: `design/plans/statistics.md`. This ADR replaces the Ideas entry "Intermittency analysis"; ADR-0034 and ADR-0035 hold the run identity and the restart rule.

- **One core, two drivers.** `sample_statistics!` takes the spectral velocity and adds one statistics sample to an accumulator. The `STATISTICS` output class calls it during a run; `gather_statistics` calls it on FIELDS snapshots. Both read the velocity through the same code (`read_velocity!` for snapshots).
- **Observables in spectral space.** An observable is a real field computed from `û`. The parallel increment, the transverse increment and the circulation are linear in `û`: one multiplier per component, then one inverse FFT. The increment multiplier is `e^{ikl} − 1`; the circulation multiplier combines the hat transform `A(k) = (e^{ikl} − 1)/(ik)` of the four edges of the square. A registry (`register_observable!`) holds the observables; a nonlinear observable overrides `observable_field!`.
- **Exact phases.** Separations are integer multiples `m Δx`. The kernel reduces `i m` modulo `N` in integer arithmetic before the phase, so a multiplier that is zero analytically is exactly 0, and the zero branch (`σ = 0`) has no threshold.
- **Pooling.** The statistics of an observable pool its directions (`x`, `y`): moments are means over directions, and every direction adds to one histogram. Pointwise averaging of the directions would give another random variable.
- **One buffer.** The core reuses one complex scratch and one real field for every (separation, observable, direction). The scratch is a dedicated `Workspace` field; `workspace.forcing` is not reused, because `record_injection!` reads it whole.
- **Moments.** Signed moments for integer `p ≥ 1`, absolute moments for real `p > 0`. The core reduces `(f/σ)^p` in the float type `T` and rescales by `σ^p` in `Float64`, so Float32 sums stay in range.
- **Histograms.** The user gives symmetric edges per (observable, separation): `LinearBins`, `LogBins` or `ExplicitBins`. Bins are left-closed. The |f| histogram follows from the signed one. `estimate_bins` proposes edges from a few snapshots.
- **Storage modes.** Light: running sums and counts. Medium: plus per-sample moments. Heavy: plus per-sample histograms. The file stores raw sums; the reader normalises them. A small live file, written by rename at each sample, feeds `plot_statistics` during a run.
- **Devices.** The core runs on the device of the time stepper between steps, or on the CPU in a task while a GPU steps (`:cpu_async`, one pending sample). `benchmark/statistics.jl` recommends one of the two.
