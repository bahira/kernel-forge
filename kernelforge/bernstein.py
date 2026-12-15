"""Tight rigorous sup-norm bounds via Bernstein control points.

For a power series f = sum a_k x^k + R (R an interval that bounds the tail),
the difference q = f - p is the polynomial sum (a_k - p_k) x^k plus R. Over
[u, v] the graph of a polynomial lies in the convex hull of its Bernstein
control points of any degree N >= deg(q), so max q <= max_i B_i and
min q >= min_i B_i - exactly, in rational arithmetic. Degree elevation makes
the control polygon converge to the curve, so the enclosure gets tight: there
is no dependency problem, because q is ONE polynomial and not two intervals
subtracted from each other.

This is the certificate the plain interval subdivision cannot give: it stays
exact AND tight for high-degree kernels with large alternating coefficients.
"""
from fractions import Fraction
from math import comb, factorial

from .interval import Iv, _two_over_sqrt_pi


def shifted_power_coeffs(coeffs, u, h):
    """Coefficients r_k of t -> q(u + h t), q given in the power basis (exact)."""
    d = len(coeffs) - 1
    r = [Fraction(0)] * (d + 1)
    for j, cj in enumerate(coeffs):
        if cj == 0:
            continue
        for k in range(j + 1):
            r[k] += cj * comb(j, k) * u ** (j - k) * h ** k
    return r


def bernstein_coeffs(coeffs, N):
    """Bernstein control points of degree N >= deg of the polynomial (exact)."""
    d = len(coeffs) - 1
    assert N >= d
    B = []
    for i in range(N + 1):
        s = Fraction(0)
        for k in range(min(i, d) + 1):
            if coeffs[k]:
                s += coeffs[k] * Fraction(comb(i, k), comb(N, k))
        B.append(s)
    return B


def hull(coeffs, rem, u, v, nextra=16):
    """Rigorous [lo, hi] containing q(x) for every x in [u, v], q = poly + rem."""
    coeffs = [Fraction(c) for c in coeffs]
    while coeffs and coeffs[-1] == 0:
        coeffs.pop()
    if not coeffs:
        return rem.lo, rem.hi
    r = shifted_power_coeffs(coeffs, Fraction(u), Fraction(v - u))
    B = bernstein_coeffs(r, len(r) - 1 + nextra)
    return min(B) + rem.lo, max(B) + rem.hi


# --- power series in the form (polynomial coefficients, tail interval) ------

def _exp_series(rmax, n):
    """exp = sum_{k<=n} x^k/k! + R over |x| <= rmax."""
    tail = Fraction(rmax) ** (n + 1) / factorial(n + 1)
    q = Fraction(rmax) / (n + 2)
    tail = tail / (1 - q) if q < 1 else tail * 2
    return [Fraction(1, factorial(k)) for k in range(n + 1)], Iv(-tail, tail)


def _erf_series(rmax, n):
    """erf = (2/sqrt(pi)) sum_{k<=n} (-1)^k x^(2k+1)/(k!(2k+1)) + R over |x| <= rmax."""
    c = _two_over_sqrt_pi()
    cmid, delta = (c.lo + c.hi) / 2, (c.hi - c.lo) / 2
    coeffs = [Fraction(0)] * (2 * n + 2)
    mass = Fraction(0)
    for k in range(n + 1):
        sk = Fraction((-1) ** k, factorial(k) * (2 * k + 1))
        coeffs[2 * k + 1] = cmid * sk
        mass += abs(sk) * Fraction(rmax) ** (2 * k + 1)
    last = abs(Fraction(1, factorial(n + 1) * (2 * n + 3))) * Fraction(rmax) ** (2 * n + 3)
    tail = c.hi * last + delta * mass
    return coeffs, Iv(-tail, tail)


SERIES = {"exp": _exp_series, "erf": _erf_series}


def _terms_for(rmax):
    return int(rmax) + 24 if rmax >= 0 else 24


def certify_series(name, poly, a, b, nsub=32, nextra=16):
    """Rigorous upper bound on max_{[a,b]} |f - poly| for a kernel with a known series."""
    ser = SERIES[name]
    poly = [Fraction(c) for c in poly]
    a, b = Fraction(a), Fraction(b)
    step = (b - a) / nsub
    worst = Fraction(0)
    for i in range(nsub):
        u, v = a + i * step, a + (i + 1) * step
        rmax = max(abs(u), abs(v))
        scoeffs, rem = ser(rmax, _terms_for(rmax))
        d = max(len(scoeffs), len(poly))
        diff = [(scoeffs[k] if k < len(scoeffs) else 0) - (poly[k] if k < len(poly) else 0)
                for k in range(d)]
        lo, hi = hull(diff, rem, u, v, nextra=nextra)
        worst = max(worst, abs(lo), abs(hi))
    return worst
