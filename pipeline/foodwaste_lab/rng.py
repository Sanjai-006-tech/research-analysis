"""Seeded PRNG and statistics helpers.

mulberry32 is a bit-exact port of the JavaScript generator used by
Simulation Platform v2.0 and the Analysis Lab dashboard, so the Python
pipeline and the browser produce the *same* dataset from the same seed.
"""
import math

_MASK = 0xFFFFFFFF


def mulberry32(seed):
    """Return a callable yielding floats in [0, 1). Bit-exact JS port."""
    a = seed & _MASK

    def rnd():
        nonlocal a
        a = (a + 0x6D2B79F5) & _MASK
        t = ((a ^ (a >> 15)) * (a | 1)) & _MASK
        t = ((t + (((t ^ (t >> 7)) * (t | 61)) & _MASK)) ^ t) & _MASK
        return ((t ^ (t >> 14)) & _MASK) / 4294967296

    return rnd


def gaussian(rng, mu, sd):
    """Box-Muller transform, consuming the stream identically to the JS code."""
    u = 0.0
    v = 0.0
    while u == 0.0:
        u = rng()
    while v == 0.0:
        v = rng()
    return mu + sd * math.sqrt(-2.0 * math.log(u)) * math.cos(2.0 * math.pi * v)


def js_round(x):
    """JavaScript Math.round (half-up toward +inf), unlike Python's banker's rounding."""
    return math.floor(x + 0.5)


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def mean(a):
    return sum(a) / len(a)


def pstdev(a):
    m = mean(a)
    return math.sqrt(sum((v - m) ** 2 for v in a) / len(a))


def sample_std(a):
    m = mean(a)
    return math.sqrt(sum((v - m) ** 2 for v in a) / (len(a) - 1))


def percentile(arr, p):
    s = sorted(arr)
    i = (p / 100) * (len(s) - 1)
    lo = math.floor(i)
    hi = s[lo + 1] if lo + 1 < len(s) else s[lo]
    return s[lo] + (i - lo) * (hi - s[lo])


def median(a):
    return percentile(a, 50)


def norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))
