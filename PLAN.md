# Work plan

Rules (full version: `CLAUDE.md`, section "Work plan"):
1. Before you implement a feature, find its item here. If there is none, add it under **Next**. A specification longer than about 10 lines goes to `design/plans/<slug>.md`.
2. In the commit that completes the item, move it to **Done** with the next number. Put each new design decision in the next ADR, `design/adr/NNNN-slug.md`.
3. Add each new idea under **Ideas**. Bug fixes and refactors change this file only when they change a design decision.

## Next

Items with a specification, ready to implement. Format:

```
### <Title>
- Goal: <what the user gets>.
- Read: ADR-NNNN, ... ; plan: `design/plans/<slug>.md` (if any).
- Accept: <checks, each with its tier: blocking, non-blocking, user, benchmark, docs>.
```

(empty)

## Ideas

Items without a specification. Each names the cost or defect, the proposed change, and its source. An item moves to **Next** when the user specifies it.

### Fixed-amplitude targets from velocity fields or snapshots
- Cost: fixed-amplitude forcing gives every forced wavevector the same velocity amplitude.
- Change: derive per-wavevector targets from the Fourier velocity magnitudes of a supplied velocity field or snapshot.
- Source: fixed-amplitude forcing design, 2026-12-10.

### Compressible statistics observables
- Defect: the statistics module (`design/plans/statistics.md`) uses the plain velocity `u` in both models; compressible intermittency studies also use density-weighted increments, such as those of `ρ^{1/3} u`.
- Change: add nonlinear observables through `observable_field!`.
- Source: grilling of the statistics module, 2026-12-08.

### Angle-averaged increments
- Cost: the statistics pool only the `x` and `y` directions; the full angle average is closer to isotropic statistics.
- Change: add more directions, for example lattice vectors `(1, 1)` and `(1, −1)` with `l` multiples of `√2 Δx`.
- Source: grilling of the statistics module, 2026-12-08.

### Store additive forcing wavevectors in the snapshot
- Defect: an upscaling restart cannot detect an additive forcing support with the same type and mode count but other wavevectors. The saved forcing state then loads onto other modes without a warning (ADR-0031).
- Change: write the wavevectors of the stored forced modes to the snapshot; compare them on an upscaling restart. This changes the snapshot layout of ADR-0024.
- Source: design of the upscaling restart, 2026-11-25.

### Fuse the stage combinations of `step!`
- Cost: one RK4 step with IF at N = 2048, Float64, takes 260 ms on CPU and 33 ms on CUDA; the four `rhs!` calls take 176 ms and 27 ms of it. The rest comes from 13 separate add and propagate passes, the two host-synchronising reductions of `record_injection!` and the host-to-device copy of the OU noise.
- Change: fuse each add-and-propagate sequence into one kernel that reads the linear rates; generate the OU noise on the device.
- Source: WP-7 report, `src/timestepping.jl` (`apply_ops!`).

### Reduce the stage storage of `step!`
- Cost: the stepper holds one tendency set per stage plus one stage set: 336 MB for RK4 at N = 2048, Float64, incompressible; about 5.4 GB at N = 8192, close to the 12 GB of the development GPU.
- Change: accumulate the final combination during the stages (low-storage form), so finished tendencies are freed for reuse.
- Source: WP-7 report.

### Share the advection between `Pi_kin` and `Pi_Z`
- Cost: each flux diagnostic calls `advection!` again (5 FFTs). Writing both fluxes doubles the cost. At N = 2048, Float64: `Pi_kin` takes 51 ms on CPU and 7.6 ms on CUDA.
- Change: compute the advection once per SPECTRAL sample and let both fluxes read it, for example through a per-sample cache in the workspace.
- Source: WP-8 report, `src/diagnostics/incompressible.jl` (`cumulative_flux`).

### Share the transfer terms between the compressible fluxes and spectra
- Cost: `Pi_kin`, `Pi_kin_inc` and `Pi_kin_comp` each rebuild `ŵ` and `N̂^w` (14 FFTs), and `E_kin_inc_k`, `E_kin_comp_k`, `E_kin_inc`, `E_kin_comp` each rebuild `ŵ`. At N = 2048, Float64, the compressible SPECTRAL defaults take 741 ms on CPU and 102 ms on CUDA, about 4/5 of it in the three `Pi_kin` variants; the GLOBAL defaults take 491 ms and 69 ms.
- Change: compute `ŵ`, `N̂^w` and the physical `u`, `ρ`, `ω` once per sample, for example through a per-sample cache in the workspace, and let every diagnostic of that sample read them.
- Source: WP-11 report, `src/diagnostics/compressible.jl`.

### Cheaper compressible injection rates
- Cost: the compressible `record_injection!` takes 7 inverse FFTs per step: 66 ms on CPU and 9.6 ms on CUDA at N = 2048, Float64, about 10% of one RK4 step with IF (623 ms and 82 ms).
- Change: reuse the physical `u`, `ρ`, `ω` of the first stage of `rhs!`, which `step!` evaluates on the same state right after, or evaluate `⟨ρu·f⟩` on the forcing support in spectral space.
- Source: WP-11 report.

### Skip the viscous FFTs in an inviscid compressible run
- Cost: the compressible `rhs!` always computes the viscous remainder. With `μ = ζ = 0`, it wastes 2 FFTs per call.
- Change: skip the viscous remainder when `μ = ζ = 0`.
- Source: WP-10 review, `src/nonlinear_compressible.jl`.

### Fuse the forward-FFT normalisation into the truncation
- Cost: the normalisation and the truncation are two passes over the same spectral array.
- Change: merge them into one kernel where a truncation follows a forward FFT.
- Source: WP-6 and WP-10 reviews, `src/transforms.jl`.

### Time the FFTs in the profile mode
- Cost: the profile mode of `run!` times the tasks of `step!` (`rhs!`, stage combination, forcing, injection), not the FFTs and the pointwise kernels inside `rhs!`. ADR-0010 lists FFT timings.
- Change: pass the profile timer to `rhs!` and time each transform and kernel with `@profiled`.
- Source: WP-13 report, `src/timestepping.jl`.

### Seed the OU forcing through the public random API
- Defect: `src/forcing.jl` calls the internal 4-word `Xoshiro` constructor. A Julia release can change it without notice.
- Change: derive the per-step generator from `(seed, step)` through public API only. Keep the forcing sequence reproducible across a restart.
- Source: WP-9 review.

### Reject a polytropic balanced density with a negative enthalpy
- Defect: for `Polytropic`, `balanced_density` needs `h + h₀ > 0` at every grid point. At a high Mach number the root find evaluates a negative enthalpy: `density_from_enthalpy` raises a `DomainError` on CPU and gives NaN on GPU.
- Change: check `minimum(h) + h₀ > 0` (and the lower bracket end) and throw an `ArgumentError` that names the Mach number limit.
- Source: WP-14 report.

### Write snapshots atomically
- Defect: `write_snapshot` writes straight to `snap_NNNNNN.nc`. A kill during the write leaves a partial file that a restart can pick up.
- Change: write to a temporary name in the same directory and rename after `close`.
- Source: WP-12 report, `src/io.jl`.

### Restart in another float type
- Defect: `read_snapshot!` expects a snapshot of the float type of the state; it does not check the attribute `float_type`.
- Change: compare `float_type` with the grid and either reject or convert with a warning.
- Source: WP-12 report.

### Keep the old records of a restart without loading them
- Cost: a continued run reads the kept records of `spectral.nc` into memory and writes them into a new file. At N = 8192 with 10⁴ samples and 8 diagnostics, this is about 3.7 GB.
- Change: copy the records in chunks of time, or truncate the unlimited dimension in place.
- Source: WP-13 report, `src/simulation.jl` (`kept_records`).

### Plot the fluxes
- Defect: `plot_spectrum` rejects the SPECTRAL variables with the coordinate `shell_edge` (`Pi_kin`, `Pi_Z`, `Pi_Omega`), because they take both signs and do not fit log–log axes.
- Change: add `plot_flux(path; names, time)` with a logarithmic `k` axis and a linear value axis, and an optional flux panel in `animate_snapshots`.
- Source: WP-15 report, ADR-0029.

### Animate large runs faster
- Cost: `animate_snapshots` reads every snapshot twice (once for the shared colour range, once for the frame), and `field = :omega` builds FFT plans and computes the vorticity on the CPU per snapshot. At N = 512 this is under 1 s per snapshot; at N = 8192 the reads and FFTs dominate.
- Change: store the field extrema in the snapshot attributes, or build the `Transforms` once per call.
- Source: WP-15 report, `src/plotting.jl`.

### Resolve the export clashes with Makie and CUDA
- Defect: CompReS exports `band`, which Makie (CairoMakie, GLMakie) also exports, and a script that loads CUDA and Makie gets an ambiguous `record`. With `using CompReS, CairoMakie`, a call `band(1, 2)` throws an `UndefVarError`; `examples/learning_incompressible/learn_visualize.jl` writes `CompReS.band` and `using CUDA: CUDA, CUDABackend` to work around both.
- Change: rename or stop exporting the clashing names (for example `forcing_band`, or `band` only through `CompReS.band`), check the other exports against Makie, Plots and CUDA, and add a test that loads them together.
- Source: learning scripts, 2026-12-11.

## Done

Format: `N. Title — commit or date — ADRs — plan file (if any)`. Items 0 to 17 are the work packages of the build roadmap, `design/origin/ROADMAP-build.md`; its reviews are in `design/reviews/roadmap/`.

0. Package skeleton and test harness — a7daa08 — ADR-0001, 0011, 0012
1. Grid — 2a68a48 — ADR-0003, 0006
2. Transforms and spectral operators — 7b469ea — ADR-0001
3. Equation of state — c38fdc4 — ADR-0008
4. State and initial conditions — 179a778 — ADR-0002, 0008
5. Linear operators and integrating factor — d96cb38 — ADR-0004, 0005
6. Incompressible nonlinear term — 923fc45 — ADR-0002, 0003
7. Time stepping — 16a063f — ADR-0005, 0011, 0023
8. Diagnostics registry and incompressible diagnostics — 90b6d1b — ADR-0009, 0022
9. Forcing — 32d0299 — ADR-0007
10. Compressible right-hand side — 32d0299 — ADR-0002, 0004
11. Compressible diagnostics — 865c126 — ADR-0009, 0011, 0025
12. NetCDF I/O and restart — 865c126 — ADR-0009, 0024
13. Simulation driver — ef3417b — ADR-0009, 0010, 0027
14. Balanced-density routine — ef3417b — ADR-0013, 0026
15. Visualisation extensions and acceptance animation — d4fbf9d, user pass 2026-11-25 — ADR-0011, 0012, 0029
16. Benchmark suite — 6c924a1 — ADR-0010, 0030
17. Documentation site — 97f8085 — ADR-0012, 0028
18. Upscaling restart — 2026-11-25 — ADR-0031 — `design/plans/upscaling.md`
19. Scaling benchmark and its docs figures — 2026-11-26 — ADR-0032
20. Increment and circulation statistics — 2026-12-08 — ADR-0033, 0034, 0035 — `design/plans/statistics.md` (user check `statistics_live` pending in `test/acceptance/RESULTS.md`)
21. Fixed-amplitude forcing — 2026-12-10 — ADR-0036 — `design/plans/fixed-amplitude-forcing.md`
22. Vorticity palette and spectrum ticks — 2026-03-26 — ADR-0037
23. Field images at grid resolution — 2026-03-26 — ADR-0038
