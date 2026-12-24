"""Tests for kernelforge.cuda_export (KERNELFORGE-LEAN4-TO-SASS)."""
from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import sys

from kernelforge.cuda_export import (
    default_xib4_gelu_spec,
    emit_cuda_certified,
)
from kernelforge.interval import Iv
from kernelforge.lean4_export import verify_certificate_integrity


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def test_emit_cuda_certified_default_gelu():
    name, coeffs, rem, u, v, nextra = default_xib4_gelu_spec()
    cuda_src, lean4_src, cert = emit_cuda_certified(
        name, coeffs, rem, u=u, v=v, nextra=nextra
    )
    assert verify_certificate_integrity(lean4_src, cert)
    assert "sorry" not in lean4_src
    assert "axiom " not in lean4_src

    assert f'#define KF_CERT_POLY_SHA256   "{cert["poly_sha256"]}"' in cuda_src
    assert f'#define KF_CERT_LEAN4_SHA256  "{cert["lean4_sha256"]}"' in cuda_src
    assert f'#define KF_CERT_SHA256        "{cert["certificate_sha256"]}"' in cuda_src
    assert "__host__ __device__ static inline float kf_cert_xib4_gelu_hull(float t)" in cuda_src
    assert "fmaf(acc, t," in cuda_src
    assert "cudaMallocManaged" in cuda_src
    assert "cudaDeviceSynchronize" in cuda_src

    # Verify outward-rounded float32 bounds enclose exact rational hull.
    m_lo = re.search(r"#define KF_CERT_LO\s+([+-]?\d+\.\d+e[+-]\d+)f", cuda_src)
    m_hi = re.search(r"#define KF_CERT_HI\s+([+-]?\d+\.\d+e[+-]\d+)f", cuda_src)
    m_mg = re.search(r"#define KF_CERT_F32_MARGIN\s+([+-]?\d+\.\d+e[+-]\d+)f", cuda_src)
    assert m_lo and m_hi and m_mg
    lo_f = float(m_lo.group(1))
    hi_f = float(m_hi.group(1))
    margin = float(m_mg.group(1))
    assert Fraction(lo_f) <= Fraction(cert["exact_lo_str"])
    assert Fraction(hi_f) >= Fraction(cert["exact_hi_str"])

    # Verify float32 Horner evaluation across [0, 1] stays inside guarded hull.
    desc = [_f32(float(c)) for c in reversed(coeffs)]
    for i in range(1001):
        t = _f32(i / 1000.0)
        acc = desc[0]
        for c in desc[1:]:
            acc = _f32(float(Fraction(acc) * Fraction(t) + Fraction(c)))
        assert (lo_f - margin) <= acc <= (hi_f + margin), f"out of hull at t={t}: {acc}"


def test_emit_cuda_certified_simple_quadratic():
    # p(t) = t^2 - t on [0, 1], exact range [-0.25, 0]
    coeffs = [Fraction(0), Fraction(-1), Fraction(1)]
    rem = Iv(Fraction(-1, 1000), Fraction(1, 1000))
    cuda_src, lean4_src, cert = emit_cuda_certified(
        "quad-test", coeffs, rem, u=Fraction(0), v=Fraction(1), nextra=8
    )
    assert verify_certificate_integrity(lean4_src, cert)
    assert "kf_cert_quad_test(float t)" in cuda_src
    assert "#define KF_CERT_DEGREE        2" in cuda_src
    assert cert["lo_float"] <= -0.25
    assert cert["hi_float"] >= 0.0


def test_cuda_export_cli(tmp_path: Path):
    out_cu = tmp_path / "cert.cu"
    out_lean = tmp_path / "cert.lean"
    out_json = tmp_path / "cert.json"
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "kernelforge.cuda_export",
            "--out",
            str(out_cu),
            "--lean-out",
            str(out_lean),
            "--cert-out",
            str(out_json),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Synthesized" in res.stdout
    assert out_cu.exists() and out_cu.stat().st_size > 1000
    assert out_lean.exists() and out_lean.stat().st_size > 500
    cert = json.loads(out_json.read_text(encoding="utf-8"))
    assert verify_certificate_integrity(out_lean.read_text(encoding="utf-8"), cert)
