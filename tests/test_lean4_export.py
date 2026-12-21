"""Tests for Lean 4 exact-rational Bernstein hull certificate export."""
from fractions import Fraction
import hashlib
import math
import re

import pytest

import kernelforge
from kernelforge import emit_bernstein_lean4, verify_certificate_integrity
from kernelforge.bernstein import _exp_series, hull
from kernelforge.interval import Iv
from kernelforge.lean4_export import REQUIRED_CERT_KEYS, SCHEMA


def _fmt_lean_rat(q: Fraction) -> str:
    num_lit = f"({q.numerator})" if q.numerator < 0 else str(q.numerator)
    return f"mkRat {num_lit} {q.denominator}"


def test_package_exports_preserved_and_extended():
    for existing in ("audit", "bernstein", "exact", "expr", "interval", "minimax", "pdf_shading", "vm"):
        assert existing in kernelforge.__all__
        assert hasattr(kernelforge, existing)
    assert "lean4_export" in kernelforge.__all__
    assert "emit_bernstein_lean4" in kernelforge.__all__
    assert "verify_certificate_integrity" in kernelforge.__all__


def test_exact_rational_parity_exp_series():
    u, v = Fraction(-1, 2), Fraction(1, 2)
    nextra = 16
    coeffs, rem = _exp_series(Fraction(1, 2), 8)
    expected_lo, expected_hi = hull(coeffs, rem, u, v, nextra=nextra)

    lean4_src, cert = emit_bernstein_lean4("exp_taylor_8", coeffs, rem, u, v, nextra=nextra)

    assert set(cert.keys()) == REQUIRED_CERT_KEYS
    assert cert["schema"] == SCHEMA
    assert cert["name"] == "exp_taylor_8"
    assert cert["domain"] == [str(u), str(v)]
    assert cert["degree"] == len(coeffs) - 1
    assert cert["nextra"] == nextra
    assert cert["n_control_points"] == len(coeffs) + nextra
    assert Fraction(cert["exact_lo_str"]) == expected_lo
    assert Fraction(cert["exact_hi_str"]) == expected_hi
    assert cert["lo_float"] == float(expected_lo)
    assert cert["hi_float"] == float(expected_hi)
    assert cert["exact_lo_str"] == str(expected_lo)
    assert cert["exact_hi_str"] == str(expected_hi)
    assert expected_lo <= Fraction(math.exp(-0.5)).limit_denominator(10**6) or cert["lo_float"] < math.exp(-0.5)
    assert cert["hi_float"] > math.exp(0.5)
    assert verify_certificate_integrity(lean4_src, cert) is True


def test_exact_rational_parity_cubic_kan_segment():
    # Cubic B-spline / KAN segment over [1/4, 3/4] with exact rational remainder
    coeffs = [Fraction(1, 5), Fraction(-2, 3), Fraction(7, 11), Fraction(-1, 13)]
    rem = Iv(Fraction(-3, 10**6), Fraction(5, 10**6))
    u, v = Fraction(1, 4), Fraction(3, 4)
    nextra = 12
    expected_lo, expected_hi = hull(coeffs, rem, u, v, nextra=nextra)

    lean4_src, cert = emit_bernstein_lean4("kan_cubic_seg0", coeffs, rem, u, v, nextra=nextra)

    assert Fraction(cert["exact_lo_str"]) == expected_lo
    assert Fraction(cert["exact_hi_str"]) == expected_hi
    assert cert["lo_float"] == float(expected_lo)
    assert cert["hi_float"] == float(expected_hi)
    assert cert["degree"] == 3
    assert cert["n_control_points"] == 3 + nextra + 1
    assert cert["domain"] == ["1/4", "3/4"]
    assert verify_certificate_integrity(lean4_src, cert) is True

    # Pointwise check inside [u, v]
    for k in range(21):
        x = u + (v - u) * Fraction(k, 20)
        val = sum(c * (x ** i) for i, c in enumerate(coeffs))
        assert expected_lo <= val + rem.lo
        assert val + rem.hi <= expected_hi


def test_lean4_module_structure_and_exact_bounds():
    coeffs = [Fraction(1, 3), Fraction(-5, 7), Fraction(2, 9), Fraction(4, 15)]
    rem = Iv(Fraction(-1, 1000), Fraction(2, 1000))
    u, v = Fraction(0), Fraction(1)
    expected_lo, expected_hi = hull(coeffs, rem, u, v, nextra=8)

    lean4_src, cert = emit_bernstein_lean4("kan_struct_check", coeffs, rem, u, v, nextra=8)

    # Required namespace and closure
    assert "namespace KernelForge.BernsteinCert" in lean4_src
    assert "end KernelForge.BernsteinCert" in lean4_src

    # Pure integer Rat representation with no undefined axioms or sorry
    assert "structure Rat where" in lean4_src
    assert "num : Int" in lean4_src
    assert "den : Nat" in lean4_src
    assert re.search(r"\baxiom\b", lean4_src) is None
    assert re.search(r"\bsorry\b", lean4_src) is None
    assert re.search(r"\badmit\b", lean4_src) is None

    # Required definitions and theorem statement
    assert "def domainLo : Rat := " + _fmt_lean_rat(u) in lean4_src
    assert "def domainHi : Rat := " + _fmt_lean_rat(v) in lean4_src
    assert "def remLo : Rat := " + _fmt_lean_rat(rem.lo) in lean4_src
    assert "def remHi : Rat := " + _fmt_lean_rat(rem.hi) in lean4_src
    assert "def controlPoints : List Rat :=" in lean4_src
    assert "def lowerBound : Rat := " + _fmt_lean_rat(expected_lo) in lean4_src
    assert "def upperBound : Rat := " + _fmt_lean_rat(expected_hi) in lean4_src
    assert "theorem bernstein_hull_sound" in lean4_src
    assert "def enclosure_verified : Bool :=" in lean4_src
    assert f"polySha256 : String := \"{cert['poly_sha256']}\"" in lean4_src


def test_verify_certificate_integrity_detects_tampering():
    coeffs = [Fraction(1, 2), Fraction(-1, 3), Fraction(1, 7)]
    rem = Iv(Fraction(-1, 100), Fraction(1, 100))
    lean4_src, cert = emit_bernstein_lean4("tamper_test", coeffs, rem, 0, 1, nextra=4)

    assert verify_certificate_integrity(lean4_src, cert) is True

    # Tampered Lean 4 source
    assert verify_certificate_integrity(lean4_src + " ", cert) is False
    assert verify_certificate_integrity(lean4_src.replace("lowerBound", "lowerB0und", 1), cert) is False

    # Tampered cert fields
    for key, bad_val in (
        ("name", "other_name"),
        ("schema", "kernelforge.lean4_bernstein/9.9"),
        ("domain", ["0", "2"]),
        ("degree", 99),
        ("nextra", 99),
        ("n_control_points", 999),
        ("exact_lo_str", "0"),
        ("exact_hi_str", "999"),
        ("lo_float", -123.0),
        ("hi_float", 456.0),
        ("poly_sha256", "0" * 64),
        ("lean4_sha256", "f" * 64),
        ("certificate_sha256", "a" * 64),
    ):
        tampered = dict(cert)
        tampered[key] = bad_val
        assert verify_certificate_integrity(lean4_src, tampered) is False, f"failed to catch {key}"

    # Tampered source + matching lean4_sha256 without updating certificate_sha256
    tampered_src = lean4_src + "\n-- tampered\n"
    tampered_cert = dict(cert)
    tampered_cert["lean4_sha256"] = hashlib.sha256(tampered_src.encode("utf-8")).hexdigest()
    assert verify_certificate_integrity(tampered_src, tampered_cert) is False

    # Extra / missing keys & invalid types
    extra = dict(cert)
    extra["unexpected"] = 1
    assert verify_certificate_integrity(lean4_src, extra) is False

    missing = dict(cert)
    del missing["exact_lo_str"]
    assert verify_certificate_integrity(lean4_src, missing) is False

    assert verify_certificate_integrity(None, cert) is False  # type: ignore[arg-type]
    assert verify_certificate_integrity(lean4_src, None) is False  # type: ignore[arg-type]

    non_json = dict(cert)
    non_json["extra"] = object()
    assert verify_certificate_integrity(lean4_src, non_json) is False


def test_zero_and_trailing_zero_polys_and_validation():
    rem = Iv(Fraction(-1, 10), Fraction(2, 10))
    src_empty, cert_empty = emit_bernstein_lean4("zero", [], rem, 0, 1, nextra=4)
    lo, hi = hull([], rem, 0, 1, nextra=4)
    assert Fraction(cert_empty["exact_lo_str"]) == lo == rem.lo
    assert Fraction(cert_empty["exact_hi_str"]) == hi == rem.hi
    assert cert_empty["degree"] == 0
    assert cert_empty["n_control_points"] == 5
    assert verify_certificate_integrity(src_empty, cert_empty) is True

    _, cert_a = emit_bernstein_lean4("trim", [Fraction(1), Fraction(2)], rem, 0, 1, nextra=4)
    _, cert_b = emit_bernstein_lean4("trim", [Fraction(1), Fraction(2), Fraction(0), Fraction(0)], rem, 0, 1, nextra=4)
    assert cert_a["poly_sha256"] == cert_b["poly_sha256"]
    assert cert_a["certificate_sha256"] == cert_b["certificate_sha256"]

    # Escaping special characters in name
    evil_name = 'bad "-/ name\nwith\tchars'
    src_evil, cert_evil = emit_bernstein_lean4(evil_name, [Fraction(1)], rem, 0, 1, nextra=2)
    assert cert_evil["name"] == evil_name
    assert verify_certificate_integrity(src_evil, cert_evil) is True
    comment_header = src_evil.split("-/\n", 1)[0]
    assert "-/" not in comment_header

    with pytest.raises(ValueError):
        emit_bernstein_lean4("bad_dom", [1], rem, 2, 1)
    with pytest.raises(ValueError):
        emit_bernstein_lean4("bad_nextra", [1], rem, 0, 1, nextra=-1)
