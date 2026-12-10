# Fixed-amplitude forcing

Item of PLAN.md. Decision record: ADR-0036. Specified with the user on 2026-12-10.

## Interface

    FixedAmplitudeForcing(grid, support; amplitude, τ_r, seed)

Use the existing forcing support constructors for a band in physical wavenumbers, explicit integer modes, or a predicate. Each accepted wavevector and its opposite receive the same Fourier velocity amplitude A = amplitude. The incompressible kinetic energy of a conjugate pair immediately after the reset is A², with the normalization in the specification's Fourier conventions. The energy of the forced modes in a shell is M A²/2, where M counts full-plane forced wavevectors in that shell. Implement mode_count as twice the representative count. The statistics driver uses the mean physical wavenumber magnitude over the representatives for its sampling-period check.

Require a finite, strictly positive amplitude in velocity units and a strictly positive period τ_r in time units. Accept positive infinity for τ_r. Check the converted values in the float type of the grid. A finite input period must stay finite after conversion. The seed is an integer representable as Int. Throw ArgumentError for an invalid value, an empty support, the mean mode, a Nyquist mode, or a mode outside the Galerkin truncation. check_forcing throws ArgumentError for Compressible. The constructor accepts a single amplitude. PLAN.md records field and snapshot targets as future work. The usual range limits of the grid precision apply to velocities and quadratic diagnostics. Amplitude error is absolute near underflow. The budget identities presume finite, representable invariants and rates.

A step with fixed-amplitude forcing requires a finite, positive Δt after conversion to the grid type. Simulation validates it before opening outputs. A direct step! call validates it before changing the state.

## Step and velocity reset

Apply the reset once after the final Runge–Kutta combination and before step! returns. The first reset acts at the end of the first step. The initial condition supplies the field at t = 0. The regular stages advance the unforced equations, including the selected small-scale and large-scale dissipation. With the integrating factor on, the propagator acts on the forced modes during these stages. The reset acts on the final velocity in spectral coordinates, after propagation.

Use a type separate from the additive ModeForcing hierarchy. Give the type a no-op additive tendency method and a post-step hook with a no-op default for other forcings. A step with fixed-amplitude forcing skips the additive update and additive injection work. Keep the existing pre-stage hooks for additive forcings and other step! callers. Compute the reset injection before returning from step! so GLOBAL samples use the rate for the step that produced the sampled state.

For a representative wavevector, let e_s(k) = (−k_y, k_x)/|k|. The reset is

$$
\hat{\boldsymbol u}^{+}(\boldsymbol k) =
\begin{cases}
A e^{i\phi}\boldsymbol e_s(\boldsymbol k),& \text{on a redraw},\\
A \hat{\boldsymbol u}^{-}(\boldsymbol k)/|\hat{\boldsymbol u}^{-}(\boldsymbol k)|,&
\text{between redraws when }|\hat{\boldsymbol u}^{-}|>0,\\
A\boldsymbol e_s(\boldsymbol k),&\text{between redraws when }|\hat{\boldsymbol u}^{-}|=0.
\end{cases}
$$

Here φ is uniform on [0, 2π). The initial velocity must satisfy the incompressible model's solenoidal and real-field constraints. Preserve the direction and complex phase of every nonzero solenoidal coefficient between redraws. Scale the coefficient by its largest real or imaginary component magnitude before normalizing it. This avoids underflow in the norm and overflow in A/|û⁻|. The exactly zero case uses phase zero. A redraw uses the drawn phase even when the input coefficient is zero.

In the real Fourier layout choose kx > 0 and kx = 0 with ky > 0 as representatives. The negative-ky partner on the kx = 0 column receives the conjugate of the written velocity vector. Each thread owns both stored members of such a pair and performs both writes. This enforces symmetry locally under ADR-0036. No Nyquist or mean mode is in the index list. The reset leaves modes outside the support untouched.

Runge–Kutta retains its order for the smooth substep, including RK4 with the integrating factor. Between phase redraws the end-of-step reset gives a first-order split approximation to the continuously constrained evolution, for smooth nonzero forced modes initialized on the constraint. Fourth-order tests still cover the smooth step. Convergence tests for the constraint should use τ_r = Inf or identical prescribed redraw events. Changing Δt changes the random draw indices and can move a redraw to another boundary.

## Redraw clock

- With τ_r = Inf, skip the redraw clock and draw no phases. With finite τ_r, draw at the first reset. Use that time as the origin of the redraw deadlines.
- Consume each deadline at the first completed step at or after it, using the exact binary values of Δt and τ_r after conversion to the grid type. Deadline m is origin + m τ_r. Draw once if the step covers one or more deadlines. If Δt divides τ_r in the grid type, the clock draws every τ_r/Δt steps. With Δt = 0.1 s and τ_r = 0.25 s the first draws are at approximately 0.1, 0.4, 0.6 and 0.9 s. With Float64 Δt = 0.1 s and τ_r computed as 3Δt, the period rounds above three exact additions of the stored step. The first deadline after startup is four steps away.
- Store the elapsed time since the most recent nominal deadline modulo τ_r. Initialize it to zero on the first redraw. For a subsequent step, add the remainder of Δt modulo τ_r. Draw if that sum reaches τ_r or if Δt ≥ τ_r. Subtract τ_r once if the sum reaches it. This consumes all covered deadlines even with many periods per step. A change of Δt only changes the increment. Neither the absolute time nor the run segment boundary enters the clock.
- Compute the modulo clock exactly on the host. A fixed-width unsigned integer in units of 2⁻¹⁰⁷⁴ s represents every finite Float32 and Float64 time and the sum of two remainders below τ_r. Use 33 UInt64 words for that integer. Decode binary significands and exponents directly from the grid type. Cache the step remainder and the Δt ≥ τ_r flag until Δt changes. For same-format binary floats the remainder Δt modulo τ_r is representable in that format. Compute it without forming the floating quotient. Use preallocated or inline fixed-width clock storage, with no arbitrary-precision allocation in step!. Save the modulo clock in the same integer units in both precisions.
- Fill a preallocated host phase buffer in a stable order of integer wavevectors using step_rng(seed, n), where n is the step number before the increment. Transfer it on a redraw. Set t_reset to the end time computed by step!, before any run! output-time correction. It is an informational timestamp with a sentinel before the first redraw. The spectral velocity carries the current phase between redraws.

## Injection and budgets

Let u⁻ be the state after the stages and u⁺ the state just after the reset. Use the incompressible kinetic energy and enstrophy from the specification. For each stored forced mode, compute the change from the actual old and written coefficients, with real Fourier weight w = 1 on kx = 0 and w = 2 for kx > 0. Use the actual curl for the enstrophy jump, which also handles round-off in the solenoidal constraint.

$$
J_E = \tfrac12\sum_{\boldsymbol k} w_{\boldsymbol k}
\bigl(|\hat{\boldsymbol u}^{+}|^2-|\hat{\boldsymbol u}^{-}|^2\bigr),
\qquad
J_Z = \tfrac12\sum_{\boldsymbol k} w_{\boldsymbol k}
\bigl(|\hat\omega^{+}|^2-|\hat\omega^{-}|^2\bigr),
\qquad
\hat\omega = i(k_x\hat u_y-k_y\hat u_x).
$$

Sum both stored members of a kx = 0 pair with weight 1 each. Reduce the jumps deterministically, without atomics. Publish J_E/Δt and J_Z/Δt through record_injection! using the existing workspace store and GLOBAL keys inj_E_kin and inj_Z. Their units are velocity squared per time and inverse time cubed. Both rates can be negative. A phase-only change leaves both invariants unchanged to round-off for a mode already at its target. The regular _inc and _comp naming rules still apply. The initial sample has no step injection and reads NaN.

Check budgets by splitting each step into the smooth change and the reset jump. The identity Q(u⁺) − Q(u_n) = [Q(u⁻) − Q(u_n)] + Δt inj_Q holds to round-off. Use the smooth integrator's dissipation quadrature or an analytic smooth change for a budget test. A single dissipation sample at output time has its own quadrature error. The injection rate is exact for the discrete reset to round-off. As a rate for the continuously constrained flow it is an interval estimate with generally first-order time error between redraws. With no large-scale dissipation, the resets can supply or remove energy and enstrophy, and viscosity still acts on every retained mode.

The compressible model has no reset and adds no new injection outputs. Any future compressible reset would require a definition of the reset variable and the jumps in the density-weighted kinetic energy and potential enstrophy. At fixed density the jump in total energy equals the kinetic energy jump. The incompressible spectral weights alone cannot compute those density-weighted jumps.

## Snapshots and restart

Use the existing physical FIELDS variables and their restart tolerance. Keep amplitude and τ_r as scalar forcing parameters and seed as the forcing_seed attribute. Include the uniform target once in the saved restart data, along with the canonical integer wavevector identities and the clock. The forcing_state interface exposes the target, identities and the clock as host values. Reuse the target metadata when encoding and decoding that state. Save the clock as exact integer words, a started flag, and t_reset. Keep the cached step remainder out of the snapshot. Every restart into FixedAmplitudeForcing requires an incompressible snapshot with the same evolved field set, including when forcing types differ during upscaling. For the new restart paths, prevalidate metadata, field names and dimensions, time, step and any forcing state to restore before overwriting destination fields or run state. convert_float converts the target, period and informational timestamp. Preserve the clock bits across a precision change if the converted period is numerically equal to the old period. Reinitialize the clock when conversion changes the period. Preserve the seed and mode indices. Allocate new scratch arrays when needed.

- **Plain restart.** Require the same grid, box, float type, forcing type, amplitude, period, seed and support for this forcing. Compare the support by integer wavevector. Restore its clock and reproduce the same redraw decisions and draws for the same future step lengths. Restore the velocity spectrum to the relative 10 eps(T) snapshot tolerance. The subsequent trajectory need not be bit-identical.
- **Upscaling restart.** Follow the existing same-box spectral padding and time and step continuation. Map matching fixed-amplitude support by integer wavevector, with no amplitude rescaling. Compare the saved period in its source precision with the destination period before restoring the integer clock. A different seed warns and uses the destination seed under ADR-0031. A different destination amplitude is a parameter change under ADR-0031. Apply it on the next reset. If the support, destination period or source forcing type differs, warn and initialize the destination fixed-amplitude clock as at construction, even when the Simulation has already run or the mode counts match. Existing fallback rules apply to other destination forcings.
- **Explicit forcing switch.** restart!(sim, path; restore_forcing = false) forwards the option to read_snapshot!. Require the same model and evolved field set, including when the source has an extra density field. Keep the relevant grid and box checks. Restore the flow, time, step and snapshot numbering. Skip forcing compatibility and state loading. Use a reset hook to initialize each built-in forcing as at construction, including when a Simulation is reused. A stateless forcing needs no work. A custom forcing with mutable state implements the hook to support reuse. Start a new run identity. New snapshots carry the active forcing alone. The regular GLOBAL and SPECTRAL continuation rules still allow earlier records in the same directory. ADR-0035 requires a fresh statistics file for the new run identity. Preflight that check before writing any run outputs, so a failed statistics check leaves existing files intact.
- **Fresh initial condition.** Reset this forcing's clock when set_initial_condition! starts a fresh run.

## Device code and documentation

Use KernelAbstractions for the reset and the support reduction on every backend. Bind the representative indices, stored partner indices, physical wavevectors and weights once. Store reusable phase and jump buffers on the relevant host or device. Visit only the forcing support for the reset and reduction. Allocate no time-loop arrays. Use the grid's float type for real quantities and Complex{T} for Fourier coefficients and phase factors. Use T-valued constants in host phase generation and device arithmetic.

The public Documenter docstring gives the constructor, reset equation in LaTeX, normalization, units, initial reset, redraw rules, zero fallback, signed diagnostic rates, supported model and argument errors. Include the rounded-period example with the redraw rules. Document restart!'s opt-in and its effects on saved outputs. Cite the Fourier conventions and incompressible invariants in docs/ns2d_equations.tex. Document the time-stepping and injection hooks that change. Build the documentation as the docs acceptance check.

## Acceptance checks

### Blocking

Run through the existing run_tests(backend) harness on CPU and CUDA. Use small N = 8 or 16 grids, Float64 checks and a Float32 smoke test.

1. On a 2π-periodic N = 16 grid, force one conjugate pair with τ_r = Inf. Advance many steps with viscosity and RK4, with and without the integrating factor. The completed-step amplitude stays at A to round-off and the phase is preserved for a pure decay mode. Repeat from rest to exercise the exact zero fallback. Check that the first reset occurs at Δt.
2. With the time step dividing τ_r, verify the expected step numbers of draws and that no redraw occurs between them. Exercise clock state near step 2²⁴ in Float32 by setting the step counter directly. Also check a nonintegral period, τ_r ≤ Δt and τ_r = Inf. Advect a single transverse Fourier mode by a nonzero uniform mean velocity U. Check its phase advance −k·U Δt between redraws against the smooth time integration to its truncation tolerance.
3. Force the pairs represented by (0, 1) and (2, 0) in a 2π-periodic box. Verify exact conjugacy of the stored pair after a redraw, solenoidality and unchanged out-of-support coefficients across the reset. The full-plane mode count is 4 and the statistics mean forcing wavenumber is 1.5. Use the same seed and step on CPU and CUDA and compare the host draw sequence exactly and spectral results and rates to tolerance.
4. On N = 16, compare both recorded jump rates with the independently transformed physical-grid energy and enstrophy jumps. Test gain and loss and both real Fourier weights. Check the full-step budget with a viscous single mode and its exact integrating factor. For explicit RK4 use its degree-four stability polynomial. Check the existing GLOBAL names and timestamps and confirm that additive-forcing budget tests still pass.
5. On each backend, compare uninterrupted and snapshot-restarted redraw steps and host phase factors bit for bit over multiple draws for the same future time steps. Exercise the normal Simulation restart and run! path with a split between redraws. Check that the loaded spectrum meets the existing round-off tolerance. Verify that the pending deadline persists across time-step changes, including from τ_r ≤ Δt to τ_r > Δt and multiple changes that make a far deadline reachable. Seed the clock state directly for large step counts. Rerun the timing cases in the round 3 clock probe, including Float64 to Float32 when the old step is below the Float32 range. Test t_reset against the end time of step!.
6. Upscale with matching support and check that all forced wavevectors retain their target and resume the clock. Upscale into a reused Simulation with mismatched support of the same size. Check that the clock starts fresh and the reader warns. A plain restart rejects incompatible support, amplitude, period or seed. Exercise the explicit forcing switch from OU forcing, check that the new configuration starts fresh at the saved step, and read a new snapshot back to check its forcing metadata and run identity. Check that a rejected model mismatch or invalid restart state leaves an already populated destination intact. Include upscaling into FixedAmplitudeForcing from a compressible snapshot. With an earlier snapshot and an incompatible statistics file, verify that the failed run preserves the output files already in the directory.
7. Check the constructor rejects invalid amplitudes, periods and supports and that the compressible model rejects this forcing. Check that zero and infinite steps in the grid type are rejected, including a positive input that underflows during conversion. Verify all floating work buffers and injection values keep Float32 in the smoke test.

### Non-blocking

Run an incompressible 256² case in a box of side 2π. Use finite τ_r, band(1, 2) and viscosity as the sole dissipation. Use fixed parameters in the report and record the time step, amplitude, period, seed, viscosity and averaging window. In the late-time window report the energy trace, windowed means and signed injection and dissipation. Check for bounded energy with no sustained drift and positive mean enstrophy flux over a resolved wavenumber range above the forcing band. Report the observed behavior even if a run fails to reach a stationary state.
