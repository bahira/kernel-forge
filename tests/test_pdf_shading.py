"""Tests for KILO-PDF (M5): ISO 32000-1 /FunctionType 4 4th VM semantics."""
import math
from fractions import Fraction

import pytest

from kernelforge.audit import certify_expr
from kernelforge.expr import Var, erf, exp
from kernelforge.interval import Iv
from kernelforge.pdf_shading import (
    build_shading_pdf,
    compile_prog_to_type4,
    compile_rgb_to_type4,
    eval_type4_stream,
)
from kernelforge.vm import run_fast


def test_type4_1d_matches_float_vm_and_certified_expr():
    x = Var()
    e = exp(-x * x) * erf(x / 2)
    cert = certify_expr(e, Iv(-2, 2), target=Fraction(1, 10**4))
    ps = compile_prog_to_type4(cert.prog, input_names=("X",), max_stack=100)
    worst = 0.0
    for i in range(65):
        xv = -2.0 + 4.0 * i / 64.0
        got = eval_type4_stream(ps, xv)[0]
        ref = run_fast(cert.prog, xv)
        worst = max(worst, abs(got - ref))
    assert worst < 1e-6, worst


def test_type4_2d_rgb_pdf_grid_parity_and_structure():
    # Three simple polynomial RGB channels over (X, Y)
    pr = [("X",), ("C", 0.7), ("MUL",), ("Y",), ("C", 0.3), ("MUL",), ("ADD",)]
    pg = [("X",), ("SAVE",), ("LOAD",), ("MUL",), ("C", 0.5), ("MUL",), ("Y",), ("C", 0.4), ("MUL",), ("ADD",)]
    pb = [("C", 1.0), ("Y",), ("NEG",), ("ADD",)]

    ps = compile_rgb_to_type4(pr, pg, pb, max_stack=100)
    errs = []
    for iy in range(64):
        yv = iy / 63.0
        for ix in range(64):
            xv = ix / 63.0
            r, g, b = eval_type4_stream(ps, xv, yv)
            rr = max(0.0, min(1.0, 0.7 * xv + 0.3 * yv))
            rg = max(0.0, min(1.0, 0.5 * xv * xv + 0.4 * yv))
            rb = max(0.0, min(1.0, 1.0 - yv))
            errs.extend([r - rr, g - rg, b - rb])
    max_err = max(abs(d) for d in errs)
    mse = sum(d * d for d in errs) / len(errs)
    psnr = float("inf") if mse == 0.0 else 20.0 * math.log10(1.0 / math.sqrt(mse))
    assert max_err < 1e-6, max_err
    assert psnr > 120.0, psnr

    pdf = build_shading_pdf(ps, cert_summary="Bernstein<=1.99e-6")
    assert len(pdf) < 8192
    assert b"/ShadingType 1" in pdf
    assert b"/FunctionType 4" in pdf
    assert b"/JS" not in pdf and b"/JavaScript" not in pdf and b"/Image" not in pdf
    assert b"Bernstein<=1.99e-6" in pdf
    # Verify exact xref offsets point to `N 0 obj`
    xref_idx = pdf.index(b"xref\n")
    lines = pdf[xref_idx:].splitlines()
    for obj_id in range(1, 8):
        off = int(lines[2 + obj_id].split()[0])
        assert pdf[off:].startswith(f"{obj_id} 0 obj\n".encode("ascii"))


def test_type4_rejects_disallowed_operator_and_stack_overflow():
    with pytest.raises(ValueError):
        eval_type4_stream("{ system }", 0.5)
    with pytest.raises(ValueError):
        eval_type4_stream("{ " + " ".join(["1"] * 105) + " }", 0.5, max_stack=100)
