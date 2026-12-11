# Learning scripts: incompressible model

These two scripts teach the CompReS API on the incompressible model. They are for learning, not for
production runs; the compressible model is not covered.

- `learn_run.jl`: a complete run, section by section (grid, model, forcing, outputs, custom diagnostics,
  `Simulation`, initial conditions with restart and upscale, `run!`, bins, statistics, live plots). Every
  section lists the other options in comments. As written it runs a small enstrophy cascade (`N = 128`,
  `FixedAmplitudeForcing` at `1 ≤ |k| ≤ 2`) in three segments: spin-up, `estimate_bins`, statistics run.
  It takes about 1 min on a GPU.
- `learn_analysis.jl`: the analysis of the saved data of a run: parameters, `global.nc` (means, budgets),
  `spectral.nc` (spectra, fluxes, slope), snapshots (vorticity by FFT), `statistics.nc` (`read_statistics`,
  structure functions, exponents, flatness, third-order law, block errors from the records, `x^p P(x)`), and
  the CompReS plotting helpers.

From the repository root:

```
julia --project=examples/learning_incompressible -e 'using Pkg; Pkg.instantiate()'
julia --project=examples/learning_incompressible examples/learning_incompressible/learn_run.jl
julia --project=examples/learning_incompressible examples/learning_incompressible/learn_analysis.jl
```

The outputs go to `runs/learning/`, which git ignores. `learn_analysis.jl <outdir>` analyses any other run
directory with a STATISTICS output in medium or heavy mode.
