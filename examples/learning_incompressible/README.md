# Learning scripts: incompressible model

These three scripts teach the CompReS API on the incompressible model. They are for learning, not for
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
- `learn_visualize.jl`: heatmaps and animations of the vorticity. Part A uses saved snapshots (`plot_field`,
  a heatmap by hand with colour range and colour map, a one-pixel-per-point image, `animate_snapshots`, a
  movie with Makie `record`). Part B makes them during a run without snapshots: a custom GLOBAL diagnostic
  writes light, spectrally truncated vorticity frames (B1), or draws each frame into a `VideoStream`, so only
  the movie is written (B2). Run `learn_run.jl` first: part A reads its snapshots.

From the repository root:

```
julia --project=examples/learning_incompressible -e 'using Pkg; Pkg.instantiate()'
julia --project=examples/learning_incompressible examples/learning_incompressible/learn_run.jl
julia --project=examples/learning_incompressible examples/learning_incompressible/learn_analysis.jl
julia --project=examples/learning_incompressible examples/learning_incompressible/learn_visualize.jl
```

The outputs go to `runs/learning/`, which git ignores. `learn_analysis.jl <outdir>` analyses any other run
directory with a STATISTICS output in medium or heavy mode.
