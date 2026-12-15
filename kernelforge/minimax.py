"""Near-minimax polynomial discovery, certified exactly.

The proposal is the Chebyshev interpolant of the kernel (near-minimax for
smooth functions, computed in the well-conditioned Chebyshev basis and then
re-expanded exactly in the monomial basis with rational coefficients). The
proposal is only a proposal: the returned polynomial is certified by exact
rational arithmetic (Bernstein hulls for kernels with a known series, interval
subdivision otherwise), and that bound - not the interpolation - is what this
repository trusts.

Coefficients are kept as Fraction(float(c)), the exact binary value of the
float, so no rounding claim is made anywhere.
"""
from fractions import Fraction
from math import comb

import numpy as np

from .interval import Iv


def chebyshev(f, a, b, deg):
    """Power-basis coefficients (exact Fractions) of the Chebyshev interpolant on [a, b]."""
    a, b = Fraction(a), Fraction(b)
    mid, half = (a + b) / 2, (b - a) / 2
    mf, hf = float(mid), float(half)
    g = lambda t: f(mf + hf * t)
    ct = np.polynomial.chebyshev.Chebyshev.interpolate(g, deg) \
        .convert(kind=np.polynomial.Polynomial).coef
    out = [Fraction(0)] * (deg + 1)
    for k, ck in enumerate(ct):
        ck = Fraction(float(ck))
        if ck == 0:
            continue
        for j in range(k + 1):
            out[j] += ck * comb(k, j) * (1 / half) ** j * (-mid / half) ** (k - j)
    return out


def grid_error(f, coeffs, a, b, grid=2001):
    xg = np.linspace(float(a), float(b), grid)
    return float(np.abs(np.polyval([float(c) for c in coeffs[::-1]], xg) - f(xg)).max())


def poly_iv(coeffs, x):
    """Exact interval Horner evaluation with rational coefficients."""
    acc = Iv(coeffs[-1])
    for c in reversed(coeffs[:-1]):
        acc = acc * x + Iv(c)
    return acc


def certify(ref_iv, coeffs, a, b, nsub=256):
    """Rigorous upper bound on max_{x in [a,b]} |ref(x) - poly(x)|.

    Every subinterval contributes an exact interval difference; the worst
    magnitude over all of them bounds the sup over the WHOLE range, not a
    sample of points. Rigorous but loose when coefficients alternate in sign:
    interval arithmetic cannot see that ref and poly vary together.
    """
    coeffs = [Fraction(c) for c in coeffs]
    a, b = Fraction(a), Fraction(b)
    step = (b - a) / nsub
    worst = Fraction(0)
    for i in range(nsub):
        x = Iv(a + i * step, a + (i + 1) * step)
        worst = max(worst, (ref_iv(x) - poly_iv(coeffs, x)).mag())
    return worst
