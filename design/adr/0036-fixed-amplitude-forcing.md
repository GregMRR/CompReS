# Fixed-amplitude forcing

Date: 2026-12-10. Status: accepted.

Add `FixedAmplitudeForcing` for incompressible flow. A single positive velocity amplitude applies to every wavevector in its support. The phase evolves with the flow between redraws. A period of `Inf` allows a run with no redraws. The plan in `design/plans/fixed-amplitude-forcing.md` specifies the interface and checks.

- **Velocity reset.** This amends ADR-0007 and ADR-0005. The forcing resets the velocity after the final Runge–Kutta combination, so saved steps expose the target amplitudes. An integrating factor advances the smooth substep, including dissipation on the forced modes. The end-of-step reset gives a first-order split between redraws. The compressible model rejects this forcing because resetting velocity can change density-weighted invariants and momentum.
- **Conjugate pairs.** This amends ADR-0015 for this forcing. One kernel thread writes both members of each stored conjugate pair. The reset enforces Hermitian symmetry as it writes the pair and visits only the forcing support.
- **Injection.** This amends ADR-0009, ADR-0017 and ADR-0022 for resets. Store the signed jump of each invariant divided by the time step in the existing injection diagnostic. Additive forcings keep their pre-stage injection calculation.
- **Restart.** This amends ADR-0024 and ADR-0031. Save the common target, forced wavevector identities and the exact binary phase of the redraw clock. A compatible plain restart reproduces the redraw stream exactly and restores the physical fields to the existing round-off tolerance. An upscaling restart maps forcing state by wavevector for this forcing. A support mismatch warns and starts the clock of the configured forcing afresh.
- **Forcing change.** `restart!(sim, path; restore_forcing = false)` carries over the flow, time and step and starts the configured forcing afresh. It creates a new run identity (ADR-0034). The statistics checks of ADR-0035 still apply.
