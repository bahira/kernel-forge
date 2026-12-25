"""Extended exact rational Bernstein convex-hull tests (log1p, sqrt1p, tanh, gelu)."""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from kernelforge.bernstein import certify_series, export_cert_json
from kernelforge.minimax import chebyshev


def _vec(fn):
    return lambda xs: np.array([fn(float(v)) for v in xs])


def _gelu(x: float) -> float:
    return 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))


def _grid_max_err(fn, poly_coeffs, a: float, b: float, n: int = 2001) -> float:
    worst = 0.0
    for i in range(n):
        x = a + (b - a) * i / (n - 1)
        val = 0.0
        for c in reversed(poly_coeffs):
            val = val * x + float(c)
        err = abs(fn(x) - val)
        if err > worst:
            worst = err
    return worst


def test_extended_bernstein_series_enclose_true_functions():
    cases = [
        ("log1p", math.log1p, -0.5, 0.5, 14),
        ("sqrt1p", lambda x: math.sqrt(1.0 + x), -0.5, 0.5, 14),
        ("tanh", math.tanh, -0.8, 0.8, 14),
        ("gelu", _gelu, -1.5, 1.5, 16),
    ]
    for name, fn, a, b, deg in cases:
        poly = chebyshev(_vec(fn), a, b, deg)
        bound = certify_series(name, poly, Fraction(str(a)), Fraction(str(b)), nsub=16, nextra=12)
        g_err = _grid_max_err(fn, poly, a, b)
        assert float(bound) >= g_err, f"{name}: bound {float(bound):.3e} < grid_err {g_err:.3e}"
        assert float(bound) < 1e-3, f"{name}: bound too loose: {float(bound):.3e}"


def test_export_cert_json_deterministic():
    poly = chebyshev(_vec(math.tanh), -0.5, 0.5, 10)
    c1 = export_cert_json("tanh", poly, Fraction(-1, 2), Fraction(1, 2))
    c2 = export_cert_json("tanh", poly, Fraction(-1, 2), Fraction(1, 2))
    assert c1 == c2
    assert c1["schema"] == "kernelforge.bernstein_cert/1.0"
    assert len(c1["sha256"]) == 64
    assert c1["sup_bound"] > 0.0
