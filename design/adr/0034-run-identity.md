# Run identity

Date: 2026-12-08. Status: accepted.

A statistics file adds samples across run segments, so a continued run must prove that the file belongs to it. ADR-0024 checks only the grid size, the forcing type and the forcing seed at a restart. This ADR amends ADR-0024 and ADR-0031.

- **`run_id`.** A new run (`set_initial_condition!` or a state at rest) creates a UUID. The run table holds it, so `params.toml`, every NetCDF file and every snapshot carry it (`run_run_id`).
- **Restart.** A plain `restart!` keeps the `run_id` of the snapshot. An upscaling restart creates a new one (ADR-0031): the resolution changes the statistics at small separations. A snapshot without `run_id` (runs older than this ADR) gets a new one, with a warning.
- **Limits.** `run_id` does not detect a change of model parameters at a restart. The statistics files therefore also compare the `model`, `grid` and `forcing` tables of the run parameters (ADR-0035).
