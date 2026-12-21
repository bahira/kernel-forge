"""Tests for Bernstein series preconditions, exact_dot validation, and strict target mode."""
import math
from fractions import Fraction

import pytest

from kernelforge.bernstein import _erf_series, _exp_series, _terms_for, certify_series
from kernelforge.exact import exact_dot
from kernelforge.expr import best_kernel
from kernelforge.interval import Iv


def test_terms_for_uses_rmax_squared_for_large_ranges():
    for r in (6, 8, 10):
        n = _terms_for(r)
        assert n == r * r + 24
        assert r * r < n + 2
        _erf_series(r, n)


def test_terms_for_rejects_negative_and_excessive_rmax():
    with pytest.raises(ValueError):
        _terms_for(-1)
    with pytest.raises(ValueError):
        _terms_for(70)


def test_exp_and_erf_series_reject_unsound_term_counts():
    with pytest.raises(ValueError):
        _exp_series(Fraction(5), 2)
    with pytest.raises(ValueError):
        _erf_series(Fraction(6), 30)


def test_certify_series_erf_wide_range_sound():
    bound = certify_series("erf", [0], 0, 6, nsub=6, nextra=2)
    assert float(bound) >= math.erf(6)


def test_exact_dot_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        exact_dot([1.0, 2.0], [3.0])


def test_best_kernel_strict_raises_when_target_unreachable():
    with pytest.raises(ValueError):
        best_kernel("exp", Iv(-1, 1), Fraction(1, 10**12), max_deg=1, strict=True)
