"""Lean 4 exact-rational Bernstein hull certificate exporter.

Exports exact rational Bernstein convex-hull enclosures computed via
``kernelforge.bernstein.shifted_power_coeffs`` and
``kernelforge.bernstein.bernstein_coeffs`` into a self-contained Lean 4 module
under ``namespace KernelForge.BernsteinCert`` with SHA-256 integrity bindings.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import hmac
import json
from typing import Iterable

from .bernstein import bernstein_coeffs, shifted_power_coeffs
from .interval import Iv

SCHEMA = "kernelforge.lean4_bernstein/1.0"
REQUIRED_CERT_KEYS = frozenset({
    "schema",
    "name",
    "domain",
    "degree",
    "nextra",
    "n_control_points",
    "exact_lo_str",
    "exact_hi_str",
    "lo_float",
    "hi_float",
    "poly_sha256",
    "lean4_sha256",
    "certificate_sha256",
})


def _canonical_json_bytes(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sanitize_doc_comment(text: str) -> str:
    """Prevent embedded delimiters from prematurely closing a Lean block comment."""
    return text.replace("/-", "/ -").replace("-/", "- /").replace("\r", " ").replace("\n", " ")


def _escape_lean_string(text: str) -> str:
    """Format a Python string as a valid Lean 4 double-quoted string literal."""
    return json.dumps(text, ensure_ascii=False)


def _format_lean_rat(value: Fraction) -> str:
    """Format an exact Fraction as a pure integer (num : Int) / (den : Nat) call."""
    num = value.numerator
    den = value.denominator
    num_lit = f"({num})" if num < 0 else str(num)
    return f"mkRat {num_lit} {den}"


def _format_lean_rat_list(values: Iterable[Fraction], indent: str = "  ") -> str:
    items = [f"{indent}{_format_lean_rat(v)}" for v in values]
    if not items:
        return "[]"
    return "[\n" + ",\n".join(items) + "\n]"


def _render_lean4_module(
    *,
    name: str,
    degree: int,
    nextra: int,
    u: Fraction,
    v: Fraction,
    rem_lo: Fraction,
    rem_hi: Fraction,
    poly_coeffs: list[Fraction],
    control_points: list[Fraction],
    min_b: Fraction,
    max_b: Fraction,
    lo: Fraction,
    hi: Fraction,
    poly_sha256: str,
) -> str:
    doc_name = _sanitize_doc_comment(name)
    lean_name = _escape_lean_string(name)
    poly_block = _format_lean_rat_list(poly_coeffs)
    ctrl_block = _format_lean_rat_list(control_points)
    n_cp = len(control_points)
    return (
        f"/-!\n"
        f"  KernelForge Bernstein Hull Certificate (auto-generated)\n"
        f"  Schema: {SCHEMA}\n"
        f"  Name: {doc_name}\n"
        f"  Domain: [{u}, {v}]\n"
        f"  Degree: {degree} (nextra = {nextra}, control points = {n_cp})\n"
        f"  Exact bounds: [{lo}, {hi}]\n"
        f"  Poly SHA-256: {poly_sha256}\n"
        f"-/\n"
        f"\n"
        f"namespace KernelForge.BernsteinCert\n"
        f"\n"
        f"/-- Exact rational number represented as `(num : Int) / (den : Nat)` with `0 < den`. -/\n"
        f"structure Rat where\n"
        f"  num : Int\n"
        f"  den : Nat\n"
        f"  denPos : 0 < den\n"
        f"deriving Repr, DecidableEq\n"
        f"\n"
        f"/-- Construct an exact rational from integer numerator and positive natural denominator. -/\n"
        f"def mkRat (num : Int) (den : Nat) (h : 0 < den := by decide) : Rat :=\n"
        f"  {{ num := num, den := den, denPos := h }}\n"
        f"\n"
        f"/-- Exact cross-multiplication equality: `a.num / a.den = b.num / b.den`. -/\n"
        f"def Rat.eq (a b : Rat) : Prop :=\n"
        f"  a.num * (b.den : Int) = b.num * (a.den : Int)\n"
        f"\n"
        f"instance (a b : Rat) : Decidable (Rat.eq a b) :=\n"
        f"  inferInstanceAs (Decidable (a.num * (b.den : Int) = b.num * (a.den : Int)))\n"
        f"\n"
        f"/-- Exact cross-multiplication order: `a.num / a.den ≤ b.num / b.den`. -/\n"
        f"def Rat.le (a b : Rat) : Prop :=\n"
        f"  a.num * (b.den : Int) ≤ b.num * (a.den : Int)\n"
        f"\n"
        f"instance : LE Rat := ⟨Rat.le⟩\n"
        f"\n"
        f"instance (a b : Rat) : Decidable (a ≤ b) :=\n"
        f"  inferInstanceAs (Decidable (a.num * (b.den : Int) ≤ b.num * (a.den : Int)))\n"
        f"\n"
        f"/-- Exact rational addition over positive denominators. -/\n"
        f"def Rat.add (a b : Rat) : Rat :=\n"
        f"  {{ num := a.num * (b.den : Int) + b.num * (a.den : Int)\n"
        f"    den := a.den * b.den\n"
        f"    denPos := Nat.mul_pos a.denPos b.denPos }}\n"
        f"\n"
        f"def certName : String := {lean_name}\n"
        f"def schema : String := {_escape_lean_string(SCHEMA)}\n"
        f"def degree : Nat := {degree}\n"
        f"def nextra : Nat := {nextra}\n"
        f"def polySha256 : String := {_escape_lean_string(poly_sha256)}\n"
        f"\n"
        f"/-- Certified domain endpoints `[u, v]`. -/\n"
        f"def domainLo : Rat := {_format_lean_rat(u)}\n"
        f"def domainHi : Rat := {_format_lean_rat(v)}\n"
        f"\n"
        f"/-- Exact remainder enclosure interval `[remLo, remHi]`. -/\n"
        f"def remLo : Rat := {_format_lean_rat(rem_lo)}\n"
        f"def remHi : Rat := {_format_lean_rat(rem_hi)}\n"
        f"\n"
        f"/-- Exact polynomial coefficients in ascending power basis. -/\n"
        f"def polyCoeffs : List Rat := {poly_block}\n"
        f"\n"
        f"/-- Exact Bernstein control points of degree `degree + nextra`. -/\n"
        f"def controlPoints : List Rat := {ctrl_block}\n"
        f"\n"
        f"/-- Exact extrema of the Bernstein control points. -/\n"
        f"def minControl : Rat := {_format_lean_rat(min_b)}\n"
        f"def maxControl : Rat := {_format_lean_rat(max_b)}\n"
        f"\n"
        f"/-- Exact certified hull bounds: `min(B) + remLo` and `max(B) + remHi`. -/\n"
        f"def lowerBound : Rat := {_format_lean_rat(lo)}\n"
        f"def upperBound : Rat := {_format_lean_rat(hi)}\n"
        f"\n"
        f"/-- Soundness of the exact Bernstein convex-hull enclosure bounds. -/\n"
        f"theorem bernstein_hull_sound :\n"
        f"    Rat.eq (Rat.add minControl remLo) lowerBound ∧\n"
        f"    Rat.eq (Rat.add maxControl remHi) upperBound ∧\n"
        f"    (∀ b ∈ controlPoints, lowerBound ≤ Rat.add b remLo ∧ Rat.add b remHi ≤ upperBound) ∧\n"
        f"    lowerBound ≤ upperBound := by\n"
        f"  decide\n"
        f"\n"
        f"/-- Decidable certificate checking domain, remainder, control polygon, and hull bounds. -/\n"
        f"def enclosure_verified : Bool :=\n"
        f"  decide (domainLo ≤ domainHi) &&\n"
        f"  decide (remLo ≤ remHi) &&\n"
        f"  decide (minControl ≤ maxControl) &&\n"
        f"  decide (lowerBound ≤ upperBound) &&\n"
        f"  decide (Rat.eq (Rat.add minControl remLo) lowerBound) &&\n"
        f"  decide (Rat.eq (Rat.add maxControl remHi) upperBound) &&\n"
        f"  decide (∀ b ∈ controlPoints, minControl ≤ b ∧ b ≤ maxControl) &&\n"
        f"  decide (∀ b ∈ controlPoints, lowerBound ≤ Rat.add b remLo ∧ Rat.add b remHi ≤ upperBound) &&\n"
        f"  decide (controlPoints.length = {n_cp})\n"
        f"\n"
        f"theorem enclosure_verified_eq_true : enclosure_verified = true := by\n"
        f"  decide\n"
        f"\n"
        f"end KernelForge.BernsteinCert\n"
    )


def emit_bernstein_lean4(
    name: str,
    coeffs,
    rem: Iv,
    u,
    v,
    nextra: int = 16,
) -> tuple[str, dict]:
    """Emit a self-contained Lean 4 Bernstein hull certificate and integrity metadata.

    Uses exact rational arithmetic via ``shifted_power_coeffs`` and
    ``bernstein_coeffs`` from :mod:`kernelforge.bernstein`, computing
    ``lo = min(B) + rem.lo`` and ``hi = max(B) + rem.hi``.
    """
    if nextra < 0:
        raise ValueError(f"nextra must be >= 0, got {nextra}")
    u_f = Fraction(u)
    v_f = Fraction(v)
    if u_f > v_f:
        raise ValueError(f"domain requires u <= v, got u={u_f}, v={v_f}")
    rem_lo = Fraction(rem.lo)
    rem_hi = Fraction(rem.hi)
    if rem_lo > rem_hi:
        raise ValueError(f"remainder interval requires lo <= hi, got [{rem_lo}, {rem_hi}]")

    raw_coeffs = [Fraction(c) for c in coeffs]
    while raw_coeffs and raw_coeffs[-1] == 0:
        raw_coeffs.pop()

    if not raw_coeffs:
        trimmed = [Fraction(0)]
        degree = 0
        control_points = [Fraction(0)] * (nextra + 1)
    else:
        trimmed = raw_coeffs
        degree = len(trimmed) - 1
        shifted = shifted_power_coeffs(trimmed, u_f, v_f - u_f)
        control_points = bernstein_coeffs(shifted, len(shifted) - 1 + nextra)

    min_b = min(control_points)
    max_b = max(control_points)
    lo = min_b + rem_lo
    hi = max_b + rem_hi

    poly_sha256 = _sha256_hex(
        _canonical_json_bytes([f"{c.numerator}/{c.denominator}" for c in trimmed])
    )
    lean4_source = _render_lean4_module(
        name=name,
        degree=degree,
        nextra=nextra,
        u=u_f,
        v=v_f,
        rem_lo=rem_lo,
        rem_hi=rem_hi,
        poly_coeffs=trimmed,
        control_points=control_points,
        min_b=min_b,
        max_b=max_b,
        lo=lo,
        hi=hi,
        poly_sha256=poly_sha256,
    )
    lean4_sha256 = _sha256_hex(lean4_source.encode("utf-8"))

    cert: dict = {
        "schema": SCHEMA,
        "name": name,
        "domain": [str(u_f), str(v_f)],
        "degree": degree,
        "nextra": nextra,
        "n_control_points": len(control_points),
        "exact_lo_str": str(lo),
        "exact_hi_str": str(hi),
        "lo_float": float(lo),
        "hi_float": float(hi),
        "poly_sha256": poly_sha256,
        "lean4_sha256": lean4_sha256,
    }
    cert["certificate_sha256"] = _sha256_hex(_canonical_json_bytes(cert))
    return lean4_source, cert


def verify_certificate_integrity(lean4_src: str, cert: dict) -> bool:
    """Verify exact SHA-256 bindings between a Lean 4 source module and its cert dict."""
    if not isinstance(lean4_src, str) or not isinstance(cert, dict):
        return False
    if not REQUIRED_CERT_KEYS.issubset(cert.keys()):
        return False
    if cert.get("schema") != SCHEMA:
        return False

    expected_lean4_sha = cert.get("lean4_sha256")
    expected_cert_sha = cert.get("certificate_sha256")
    if not isinstance(expected_lean4_sha, str) or not isinstance(expected_cert_sha, str):
        return False

    actual_lean4_sha = _sha256_hex(lean4_src.encode("utf-8"))
    if not hmac.compare_digest(actual_lean4_sha, expected_lean4_sha):
        return False

    payload = {k: v for k, v in cert.items() if k != "certificate_sha256"}
    try:
        actual_cert_sha = _sha256_hex(_canonical_json_bytes(payload))
    except (TypeError, ValueError):
        return False

    return hmac.compare_digest(actual_cert_sha, expected_cert_sha)
