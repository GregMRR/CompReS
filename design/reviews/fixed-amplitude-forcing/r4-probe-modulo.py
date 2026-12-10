#!/usr/bin/env python3
import math
import random
import struct
import sys
from fractions import Fraction


UNIT_DENOMINATOR = 2**1074
WORD_BITS = 64
WORD_COUNT = 33
MASK = 2**WORD_BITS - 1


def units(value):
    numerator, denominator = value.as_integer_ratio()
    return numerator * (UNIT_DENOMINATOR // denominator)


def words(value):
    assert 0 <= value < 2 ** (WORD_BITS * WORD_COUNT)
    return [(value >> (i * WORD_BITS)) & MASK for i in range(WORD_COUNT)]


def from_words(limbs):
    return sum(word << (i * WORD_BITS) for i, word in enumerate(limbs))


def fixed_add(x, y):
    carry = 0
    result = []
    for lhs, rhs in zip(words(x), words(y)):
        total = lhs + rhs + carry
        result.append(total & MASK)
        carry = total >> WORD_BITS
    assert carry == 0
    return from_words(result)


def check_clock(period, steps, initial_elapsed=Fraction(0)):
    period_exact = Fraction(period)
    period_units = units(period)
    phase = int((initial_elapsed % period_exact) * UNIT_DENOMINATOR)
    elapsed = initial_elapsed
    last_deadlines = elapsed // period_exact
    draws = []
    for index, step in enumerate(steps, 1):
        remainder = math.fmod(step, period)
        assert Fraction(remainder) == Fraction(step) % period_exact
        advance = fixed_add(phase, units(remainder))
        draw = step >= period or advance >= period_units
        phase = advance - period_units if advance >= period_units else advance
        elapsed += Fraction(step)
        deadlines = elapsed // period_exact
        assert draw == (deadlines > last_deadlines)
        assert Fraction(phase, UNIT_DENOMINATOR) == elapsed - deadlines * period_exact
        last_deadlines = deadlines
        if draw:
            draws.append(index)
    return draws


largest = sys.float_info.max
almost_largest = math.nextafter(largest, 0)
assert fixed_add(units(almost_largest), units(almost_largest)).bit_length() == 2099
assert check_clock(largest, [almost_largest, almost_largest]) == [2]
assert check_clock(0.25, [1.0, 0.125, 0.125]) == [1, 3]
assert check_clock(0.25, [0.125, 0.125], (2**24 + 3) * Fraction(0.125)) == [1]
assert check_clock(1e300, [0.125, 1e300 / 2, 1e300 / 2]) == [3]
assert check_clock(1.0, [2.0**-109, 2.0**-40 - 2.0**-56],
                   1 - Fraction(2)**-40 + 2**55 * Fraction(2)**-110) == [2]
assert check_clock(2.0**-147, [2.0**-149] * 4, Fraction(5) * Fraction(2)**-151) == [3]

rng = random.Random(36)
for fmt, bit_length, upper in (("f", 32, 0x7F800000), ("d", 64, 0x7FF0000000000000)):
    def positive_float():
        return struct.unpack(">" + fmt, rng.randrange(1, upper).to_bytes(bit_length // 8, "big"))[0]

    for _ in range(200):
        check_clock(positive_float(), [positive_float() for _ in range(50)])

dt = 0.1
rounded_period = 3 * dt
assert rounded_period / dt > 3
assert check_clock(rounded_period, [dt] * 4) == [4]
print("Exact modulo matched the sum-of-times oracle for prior edge cases and 20,000 random steps.")
print("The largest two remainders require 2099 bits and fit in 33 UInt64 words.")
print("With Float64 τ_r = 3 * 0.1, the first redraw deadline after startup is four steps away.")
