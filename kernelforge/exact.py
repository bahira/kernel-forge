"""Exact accumulation by exponent buckets - the XENO exact-numerics idea in miniature.

A finite float is an integer mantissa times a power of two, so a sum of floats
grouped by exponent is an integer sum: associative, order free and exactly
reproducible (1 thread == 8 threads, bit for bit). The float path is not.

split(f) -> (m, e) with f == m * 2**e exactly and |m| < 2**53.
"""
import math
from fractions import Fraction


def split(f):
    assert math.isfinite(f)
    if f == 0:
        return 0, 0
    m, e = math.frexp(f)          # f = m * 2**e, 0.5 <= |m| < 1
    return int(m * (1 << 53)), e - 53


def _unbucket(buckets):
    return sum((Fraction(v) * Fraction(2) ** e for e, v in buckets.items()), Fraction(0))


def exact_sum(values):
    buckets = {}
    for f in values:
        m, e = split(f)
        buckets[e] = buckets.get(e, 0) + m
    return _unbucket(buckets)


def exact_dot(a, b):
    a = list(a)
    b = list(b)
    if len(a) != len(b):
        raise ValueError(f"exact_dot length mismatch: {len(a)} != {len(b)}")
    buckets = {}
    for x, y in zip(a, b):
        mx, ex = split(x)
        my, ey = split(y)
        buckets[ex + ey] = buckets.get(ex + ey, 0) + mx * my
    return _unbucket(buckets)


def naive_sum(values):
    s = 0.0
    for f in values:
        s += f
    return s
