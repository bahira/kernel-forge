"""Exact rational intervals and rigorous power-series enclosures.

Every endpoint is a Fraction: no rounding is ever hidden. A transcendental
value comes back as an interval that provably contains it, with the remainder
bounded by a closed-form tail - not by a floating-point guess.

Only monotone building blocks are times range-reduced with rational
enclosures (ln 2, pi, sqrt), so every enclosure is rigorous by construction.
"""
from fractions import Fraction
from math import isqrt


def frac(x):
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x)
    return Fraction(x)  # a float is converted to its exact binary value


# rational enclosures of the constants we need (never their float value)
PI = (Fraction(314159265358979323846, 10**20), Fraction(314159265358979323847, 10**20))
LN2 = (Fraction(693147180559945309417, 10**21), Fraction(693147180559945309418, 10**21))


def sqrt_frac(a, scale=10**30):
    """[lo, hi] with lo <= sqrt(a) <= hi, a >= 0 rational, exact by isqrt(a.num*a.den*scale^2)."""
    a = frac(a)
    assert a >= 0
    if a == 0:
        return Fraction(0), Fraction(0)
    den = a.denominator * scale
    k = isqrt(a.numerator * a.denominator * scale * scale)
    return Fraction(k, den), Fraction(k + 1, den)


class Iv:
    """Closed interval [lo, hi] with exact rational endpoints."""

    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi=None):
        lo = frac(lo)
        hi = lo if hi is None else frac(hi)
        assert lo <= hi, (lo, hi)
        self.lo, self.hi = lo, hi

    def __add__(self, o):
        o = to_iv(o)
        return Iv(self.lo + o.lo, self.hi + o.hi)

    __radd__ = __add__

    def __neg__(self):
        return Iv(-self.hi, -self.lo)

    def __sub__(self, o):
        return self + (-to_iv(o))

    def __rsub__(self, o):
        return to_iv(o) + (-self)

    def __mul__(self, o):
        o = to_iv(o)
        ps = (self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi)
        return Iv(min(ps), max(ps))

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = to_iv(o)
        assert not (o.lo <= 0 <= o.hi), "division by an interval containing 0"
        return self * Iv(1 / o.hi, 1 / o.lo)

    def __pow__(self, n):
        assert isinstance(n, int) and n >= 0
        r = Iv(1)
        for _ in range(n):
            r = r * self
        return r

    def mag(self):
        """sup |v| over the interval."""
        return max(abs(self.lo), abs(self.hi))

    def __repr__(self):
        return f"Iv({float(self.lo):.12g}, {float(self.hi):.12g})"


def to_iv(x):
    return x if isinstance(x, Iv) else Iv(frac(x))


# --- exp -------------------------------------------------------------------

def _exp_parts(r, n):
    """r >= 0: (partial sum, upper bound) of exp(r), tail bounded by a geometric series."""
    assert r >= 0
    s, t = Fraction(1), Fraction(1)
    for k in range(1, n + 1):
        t = t * r / k
        s += t
    q = r / (n + 1)
    return s, (s if q == 0 else s + t * q / (1 - q))


def _exp(r):
    n = max(24, r.numerator // r.denominator + 24)
    if r >= 0:
        return _exp_parts(r, n)
    lo, up = _exp_parts(-r, n)
    return 1 / up, 1 / lo


def exp_iv(x):
    x = to_iv(x)
    lo = _exp(x.lo)[0]
    up = _exp(x.hi)[1]
    return Iv(lo, up)


# --- erf -------------------------------------------------------------------

def _two_over_sqrt_pi():
    slo, shi = sqrt_frac(PI[0]), sqrt_frac(PI[1])
    return Iv(2 / shi[1], 2 / slo[0])


def _erf_nonneg(r, n):
    """r >= 0: (lower, upper) of erf(r) from the alternating series."""
    s, t = Fraction(0), r
    for k in range(n):
        s += t / (2 * k + 1)
        t = -t * r * r / (k + 1)
    tail = abs(t) / (2 * n + 1)
    c = _two_over_sqrt_pi()
    return c.lo * (s - tail), c.hi * (s + tail)


def _erf_pt(r):
    rr = r * r
    n = max(24, rr.numerator // rr.denominator + 40)
    if r >= 0:
        return _erf_nonneg(r, n)
    lo, up = _erf_nonneg(-r, n)
    return -up, -lo


def erf_iv(x):
    x = to_iv(x)
    return Iv(_erf_pt(x.lo)[0], _erf_pt(x.hi)[1])


# --- log -------------------------------------------------------------------

def _log1p_series(z, n):
    """0 <= z < 1: (lower, upper) of 2*atanh(z) = log((1+z)/(1-z))."""
    s, t = Fraction(0), z
    for k in range(n):
        s += t / (2 * k + 1)
        t = t * z * z
    rem = 2 * t / ((2 * n + 1) * (1 - z * z))
    return 2 * s, 2 * s + rem


def _log_pt(r):
    """log(r) for r > 0: (lower, upper), range-reduced by powers of 2 with ln 2 enclosed."""
    assert r > 0
    k = 0
    m = r
    while m >= 2:
        m /= 2
        k += 1
    while m < 1:
        m *= 2
        k -= 1
    z = (m - 1) / (m + 1)
    lo, up = _log1p_series(z, 80)
    if k >= 0:
        return lo + k * LN2[0], up + k * LN2[1]
    return lo + k * LN2[1], up + k * LN2[0]


def log_iv(x):
    x = to_iv(x)
    assert x.lo > 0
    return Iv(_log_pt(x.lo)[0], _log_pt(x.hi)[1])


# --- sqrt ------------------------------------------------------------------

def sqrt_iv(x):
    x = to_iv(x)
    assert x.lo >= 0
    return Iv(sqrt_frac(x.lo)[0], sqrt_frac(x.hi)[1])


# --- derived kernels --------------------------------------------------------

def tanh_iv(x):
    t = exp_iv(2 * to_iv(x))
    return (t - 1) / (t + 1)


INV_SQRT2 = None


def gelu_iv(x):
    global INV_SQRT2
    if INV_SQRT2 is None:
        lo, hi = sqrt_frac(2)
        INV_SQRT2 = Iv(1 / hi, 1 / lo)
    x = to_iv(x)
    return x * Iv(Fraction(1, 2)) * (1 + erf_iv(x * INV_SQRT2))
