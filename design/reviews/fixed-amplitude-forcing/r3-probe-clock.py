#!/usr/bin/env python3
import math
import struct
from fractions import Fraction


def f32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


max_step = 2**63 - 1
period = Fraction(1)
initial_age = 1 - Fraction(2)**-40
pending = period - initial_age
old_step = Fraction(2)**-110
second_step = Fraction(2)**-109
assert math.ceil(pending / old_step) > max_step

pending -= 2**55 * old_step
assert math.ceil(pending / second_step) > max_step
rounded_offset = Fraction(float(pending - period))
pending -= second_step
final_step = Fraction(2)**-40 - Fraction(2)**-56
exact_count = math.ceil(pending / final_step)
rounded_count = math.ceil((period + rounded_offset - second_step) / final_step)
assert (exact_count, rounded_count) == (1, 2)
print(f"Far → far → near: exact countdown {exact_count}, single-offset countdown {rounded_count}")

period = Fraction(2)**-147
source_step = Fraction(2)**-151
source_count = 11
target_step = Fraction(2)**-149
assert f32(float(period)) == period
assert f32(float(source_step)) == 0
assert f32(float(target_step)) == target_step
exact_count = math.ceil(source_count * source_step / target_step)
assert exact_count == 3
print(f"Float64 → Float32: old step rounds to zero, exact target countdown {exact_count}")

dt = f32(0.1)
before = f32(6 * dt)
inside_step = f32(before + dt)
after_driver = f32(7 * dt)
assert inside_step != after_driver
print(f"At Float32 step 7, step! time {inside_step}, run! time {after_driver}")

assert 1e-50 > 0 and f32(1e-50) == 0
print("A positive supplied step of 1e-50 converts to zero in Float32")
