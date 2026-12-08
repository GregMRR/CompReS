# Statistics restart rule and sample times

Date: 2026-12-08. Status: accepted.

Cumulative histograms cannot drop samples. This ADR fixes when a continued run or a later offline call may add to an existing statistics file. Plan: `design/plans/statistics.md`, sections "Restart rule" and "Online driver".

- **Checks.** A continued run throws an `ArgumentError` for another `run_id` (ADR-0034), other separations, `p` lists, edges, mode, period or `t_start`, or other `model`, `grid` or `forcing` parameters. `Δt` may change.
- **Light and medium modes.** A restart from step `n₀` with `last_step > n₀` throws. A recovery from an earlier snapshot after a failed check needs a new statistics file. The user accepts this (grilling, 2026-12-08).
- **Heavy mode.** The restart drops the records with `step > n₀` and rebuilds every cumulative variable from the kept records, in time order.
- **Sample times.** The file stores `last_index`, the period index of the last sample. The next sample is at the first step with `t + Δt/2 ≥ (last_index + 1) · period`; after it, `last_index = floor((t + Δt/2)/period)`. The rule does not depend on the `Δt` of earlier segments. `STATISTICS` takes no sample at the first step of a segment.
- **Final snapshot.** A run with `STATISTICS` writes a snapshot at the end of each segment, also at `t_end`, so the next segment restarts from the state of its last sample. This amends ADR-0027, where only the walltime limit and a failed check write a final snapshot.
