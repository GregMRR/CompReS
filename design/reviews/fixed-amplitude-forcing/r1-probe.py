#!/usr/bin/env python3
import cmath
import math
import struct


def f32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


step_before = 16_777_219
deadline = step_before + 1
elapsed_before = f32(f32(step_before) * 0.125)
elapsed_on_deadline = f32(f32(deadline) * 0.125)
assert elapsed_before == elapsed_on_deadline
print("Clock: offsets", step_before, deadline, "both give", elapsed_before)

# Independently recover the reset energy and enstrophy from physical grid means.
size = 16
modes = [(0, 1, 0.25, 0.5), (1, 0, 0.75, 0.5), (2, 1, 1.0, 0.5)]


def invariants(target):
    energy = enstrophy = 0.0
    for i in range(size):
        for j in range(size):
            ux = uy = omega = 0.0
            for kx, ky, before, after in modes:
                wavenumber = math.hypot(kx, ky)
                phase = (kx * i + ky * j) * 2 * math.pi / size + 0.3
                field = (after if target else before) * cmath.exp(1j * phase)
                ux -= 2 * field.real * ky / wavenumber
                uy += 2 * field.real * kx / wavenumber
                omega += 2 * (1j * wavenumber * field).real
            energy += 0.5 * (ux * ux + uy * uy) / size**2
            enstrophy += 0.5 * omega * omega / size**2
    return energy, enstrophy


grid_jumps = [after - before for before, after in zip(invariants(False), invariants(True))]
per_mode_jumps = [after**2 - before**2 for _, _, before, after in modes]
k2 = [kx**2 + ky**2 for kx, ky, _, _ in modes]
spectral_jumps = [sum(per_mode_jumps), sum(e * k for e, k in zip(per_mode_jumps, k2))]
assert all(math.isclose(a, b) for a, b in zip(grid_jumps, spectral_jumps))
assert not math.isclose(grid_jumps[0], spectral_jumps[0] / 2)
assert not math.isclose(grid_jumps[0], -spectral_jumps[0])
print("Physical-grid jumps:", grid_jumps, "spectral jumps:", spectral_jumps)

# Smooth split order for v' = -v, x' = v, constrained to v = 1.
errors = [1 + n * math.expm1(-1 / n) for n in (16, 32, 64)]
assert 1.9 < errors[0] / errors[1] < 2.1
assert 1.9 < errors[1] / errors[2] < 2.1
print("First-order smooth split errors:", errors)
