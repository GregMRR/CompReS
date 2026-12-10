#!/usr/bin/env python3
import math
from fractions import Fraction


def steps_until(time_remaining, step_length):
    return math.ceil(time_remaining / step_length)


def advance(phase, step_length, period):
    return divmod(phase + step_length, period)


before = 16_777_219
countdown = 2 - before % 2
assert countdown == 1
assert countdown - 1 == 0
print("Integer countdown preserves the two adjacent steps beyond 2^24.")

period = Fraction(1, 4)
crossed, phase = advance(Fraction(0), Fraction(1), period)
assert crossed == 4 and phase == 0
assert steps_until(period - phase, Fraction(1, 8)) == 2
print("Four deadlines consumed in the old step. The new draw waits two steps.")

large_period = Fraction(1e300)
initial_step = Fraction(1, 8)
abi_max = 2**63 - 1
assert steps_until(large_period, initial_step) > abi_max
new_step = Fraction(1e300 / 2)
assert steps_until(large_period - initial_step, new_step) == 2
print("The finite initial countdown exceeds Int64, then becomes two after a legal step change.")
