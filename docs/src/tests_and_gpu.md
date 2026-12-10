# Tests and GPU

## Test tiers

The test policy is in ADR-0011.
Every test is a function `run_tests(backend)`, so the CPU, CUDA and AMD runs share it.

1. **Blocking.** Must pass on the CPU and, when `CUDA.functional()`, on CUDA.
   Contents: unit tests per module on small hand-checkable examples (`N = 8` or `16`), and the integration tests of ADR-0011.
2. **Non-blocking.** Reports results and always exits 0.
   Contents: the compressible fluxes (sum over all grid modes, aliasing floor at `k_max`);
   the inviscid invariants `E_tot` and `Omega` of the compressible model (RK4 time-scheme error, aliasing floor against `N`).
   The second file writes `test/nonblocking/compressible_conservation.png` for visual inspection.
   `statistics_scaling.jl` runs the enstrophy cascade of the statistics guide (about 8 min on CUDA) and writes `docs/src/assets/enstrophy_cascade.png`.
   `fixed_amplitude_forcing.jl` reports kinetic energy, injection and dissipation rates, and the enstrophy flux after spin-up.
3. **User acceptance** (`test/acceptance/`). An animation that the user inspects; the result goes to `test/acceptance/RESULTS.md`.
4. **AMD.** The blocking tests on `ROCBackend()`. Stored; it needs AMD hardware.
5. **Docs.** `julia --project=docs docs/make.jl` builds without error.

## Commands

| Tier | Command |
|---|---|
| All blocking tests | `julia --project -e 'using Pkg; Pkg.test()'` |
| One test file | `julia --project=test test/runtests.jl <name>` |
| Non-blocking | `julia --project=test test/nonblocking/runtests.jl` |
| AMD (needs AMD hardware) | `julia --project=test test/amdgpu/runtests.jl` |
| Docs | `julia --project=docs docs/make.jl` |

`<name>` is the file name of `test/<name>.jl` without the extension, for example `grid` or `io`.

## Running on a GPU

One source runs on all devices (ADR-0001).
The package has no GPU dependency.
Loading the GPU package activates the package extension of CompReS for that device.
Pass the backend to `Grid`; every array of the run then lives on the device.

NVIDIA:

```julia
using CUDA, CompReS
grid = Grid(; Lx = 2π, Ly = 2π, Nx = 2048, Ny = 2048, T = Float32, backend = CUDABackend())
```

AMD:

```julia
using AMDGPU, CompReS
grid = Grid(; Lx = 2π, Ly = 2π, Nx = 2048, Ny = 2048, T = Float32, backend = ROCBackend())
```

The rest of the script does not change.
The output files are the same on every backend.
The AMD test run is not part of CI and has not been run on hardware.

## Float64 on consumer GPUs

The development machine has an RTX 5070.
It runs Float64 at about 1/64 of its Float32 rate.
Timings from this card do not predict timings on a cluster GPU with full-rate Float64.
Use `T = Float32` for a quick GPU check and `T = Float64` for production runs on a data-centre GPU or on the CPU.

## Benchmarks

The benchmark suite times `step!` and measures the memory of a run (ADR-0010, ADR-0030).
It has its own environment, `benchmark/`.

```
julia --project=benchmark -t auto benchmark/run.jl
julia --project=benchmark -t auto benchmark/run.jl --targets=cuda:Float32 --models=compressible --N=1024,2048
```

The keys of `run.jl` are `targets` (`device:Type` pairs, `cpu` or `cuda`), `models`, `schemes`, `ifs`, `N` and `out`.
The default set is both models with RK4 and the integrating factor on `cpu:Float64`, `cuda:Float64` and `cuda:Float32`, for `N = 256 … 4096`.
The full sweep takes about 4 minutes on the development machine.
Run nothing else on the machine during a sweep.

The run fits `t_step = a·N² log N + b·N² + c` to each configuration and writes the points and the coefficients to `benchmark/results/<machine>.toml`. The machine label is `--machine=`, else the environment variable `COMPRES_MACHINE`, else the hostname; `predict.jl` takes the same option. The development machine uses `COMPRES_MACHINE=DesktopNvidia`.
The residual of a fit is the maximum over the points of `|fit − t| / t`.
The result file of the development machine is in the repository.
A fit does not transfer to another machine: run `run.jl` on the cluster node before you extrapolate.

`predict.jl` reads a result file and prints the time per step, the walltime and the memory of a target run:

```
julia --project=benchmark benchmark/predict.jl --N=2048 --model=compressible --device=cuda --T=Float32 \
    --t_end=100 --dt=1e-4
```

The prediction covers `step!` only; forcing, diagnostics and output add to it.
The options `--stat_period`, `--stat_sample_time` and `--stat_device` add the cost of the statistics (see below).
`benchmark/cpu_kernel.jl` compares one kernel under the KernelAbstractions `CPU()` backend with a `Threads.@threads` loop.

### Statistics benchmark

`benchmark/statistics.jl` measures the cost of one statistics sample of the `STATISTICS` output and recommends its `device`.
It takes the grid (`--N`, `--model`, `--T`), the sampling (`--period`, `--dt`) and the settings of the statistics (`--n_l`, `--p`, `--n_bins`, `--observables`).
`--p=6,8` means the signed orders `1:6` and the absolute orders `1:8`; `--p=signed=1,2,3:abs=1.5,2` gives explicit lists.

```
julia --project=benchmark -t auto benchmark/statistics.jl --N=1024 --model=incompressible --T=Float32 \
    --period=0.05 --dt=1e-4
```

The script times one sample on a random velocity, on the CPU with all threads and on the GPU, as the median of several calls after warm-up.
It reads the GPU time per step from the fit in `benchmark/results/<machine>.toml`; without an entry it measures a few steps.
Read the output in this order:

- `sample time CPU` and `GPU`: the cost of one sample.
- `GPU time/period`: the steps per period times the time per step. This is the time the GPU needs between two samples.
- `recommendation`: `:cpu_async` when the CPU sample is shorter than `GPU time/period`, so the CPU sample hides behind the GPU steps. Otherwise `:stepper`: the CPU sample would make the stepper wait, and the sample on the GPU is cheaper.
- `cost per period`: the time that the statistics add to each period with the recommended device.
- `offline`: the cost per snapshot of `gather_statistics`, the read of one snapshot file plus one sample, on the CPU and on the GPU.

The recommendation holds for the machine of the result file and for the given `--period`; a shorter period favours `:stepper`.
On the development machine (RTX 5070, 16 CPU threads), at `period = 0.05` and `Δt = 10⁻⁴`, the benchmark recommends `:cpu_async` for N = 256 to 2048 in Float32 and Float64: one CPU sample takes 23 ms at N = 256, 194 ms at N = 1024 and 785 ms at N = 2048 (Float32). The option `--phases=true` splits the sample time into the observable fields (multipliers and inverse FFTs), the σ pass with the histogram, and the moments; `--devices=cpu` or `gpu` times one device only.
The last `predict.jl` line of the output gives the arguments `--stat_period`, `--stat_sample_time` and `--stat_device`.
They add the statistics to the prediction: `stepper` adds one sample time per period; `cpu_async` adds only the part of the CPU sample that exceeds the GPU steps of one period.

### Scaling with the resolution

`benchmark/scaling.jl` measures the mean time per step for `N = 128 … 6144`, on the CPU and on the GPU, for both models (ADR-0032).
A point is the mean of 300 consecutive calls of `step!` (RK4 with the integrating factor, Float64, random velocity, no forcing).
`benchmark/plot_scaling.jl` draws the result file into the figures below.

```
COMPRES_MACHINE=DesktopNvidia nice -n 10 julia --project=benchmark -t 32 benchmark/scaling.jl
julia --project=benchmark benchmark/plot_scaling.jl --machine=DesktopNvidia
```

The keys of `scaling.jl` are `devices`, `models`, `N`, `steps`, `T`, `machine` and `out`.
The development machine runs the CPU with 32 of its 40 hardware threads under `nice -n 10`, so the desktop stays usable during the sweep.
A grid that does not fit the GPU memory has no GPU point: on the RTX 5070 (12 GiB) the compressible model at `N = 6144` does not fit.

![Mean time per step of the incompressible model against the resolution, CPU and GPU](assets/scaling_incompressible.png)

![Mean time per step of the compressible model against the resolution, CPU and GPU](assets/scaling_compressible.png)
