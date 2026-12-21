"""Tests for S1 VAEKTOR-CERTIFIED (SE(3) Bernstein certificates + SO(3) KILO-PDF)."""
import math

from kernelforge.se3_cert import (
    certify_vaektor_small_angle_suite,
    check_so3_pdf_parity,
    emit_so3_kilo_pdf,
)


def _true_fn(name: str, t: float) -> float:
    if t == 0.0:
        return {"sinc_half": 1.0, "se3_B": 0.5, "se3_C": 1.0 / 6.0, "inv_j_coef": 1.0 / 12.0}[name]
    if name == "sinc_half":
        return math.sin(0.5 * t) / (0.5 * t)
    if name == "se3_B":
        return (1.0 - math.cos(t)) / (t * t)
    if name == "se3_C":
        return (t - math.sin(t)) / (t * t * t)
    if name == "inv_j_coef":
        return (1.0 - 0.5 * t / math.tan(0.5 * t)) / (t * t)
    raise ValueError(name)


def _eval_poly(coeffs, t: float) -> float:
    acc = 0.0
    for c in reversed(coeffs):
        acc = acc * t + float(c)
    return acc


def test_se3_bernstein_certificates_hold_pointwise():
    suite = certify_vaektor_small_angle_suite()
    assert len(suite) == 8
    from decimal import Decimal, getcontext
    getcontext().prec = 50
    def _true_dec(name: str, t_f: float) -> Decimal:
        t = Decimal(str(t_f))
        if name == "sinc_half":
            x = t / Decimal(2)
            s = Decimal(0)
            term = Decimal(1)
            for k in range(20):
                s += term
                term *= -x * x / Decimal((2 * k + 2) * (2 * k + 3))
            return s
        if name == "se3_B":
            s = Decimal(0)
            term = Decimal(1) / Decimal(2)
            for k in range(20):
                s += term
                term *= -t * t / Decimal((2 * k + 3) * (2 * k + 4))
            return s
        if name == "se3_C":
            s = Decimal(0)
            term = Decimal(1) / Decimal(6)
            for k in range(20):
                s += term
                term *= -t * t / Decimal((2 * k + 4) * (2 * k + 5))
            return s
        # inv_j_coef = (1 - (t/2)*cot(t/2)) / t^2 using cos(t/2)/sin(t/2)
        x = t / Decimal(2)
        sinx = Decimal(0); ts = x
        cosx = Decimal(0); tc = Decimal(1)
        for k in range(25):
            sinx += ts; ts *= -x * x / Decimal((2 * k + 2) * (2 * k + 3))
            cosx += tc; tc *= -x * x / Decimal((2 * k + 1) * (2 * k + 2))
        return (Decimal(1) - x * (cosx / sinx)) / (t * t)

    for key, res in suite.items():
        name = key.split("@", 1)[0]
        tmax = float(res.theta_max)
        bound = float(res.total_bound)
        worst = 0.0
        for i in range(1, 201):
            t = tmax * (i / 200.0)
            poly_d = sum(Decimal(c.numerator) / Decimal(c.denominator) * (Decimal(str(t)) ** idx) for idx, c in enumerate(res.poly_coeffs))
            err = float(abs(_true_dec(name, t) - poly_d))
            worst = max(worst, err)
        assert worst <= bound + 1e-18, f"{key}: worst={worst:.3e} > bound={bound:.3e}"
    assert float(suite["sinc_half@1e-2"].total_bound) < 1e-10
    assert float(suite["se3_B@1e-2"].total_bound) < 1e-10
    assert float(suite["se3_C@1e-2"].total_bound) < 1e-10
    assert float(suite["inv_j_coef@0.5"].total_bound) < 1e-7


def test_so3_kilo_pdf_is_tiny_and_clean():
    pdf_bytes, ps_code = emit_so3_kilo_pdf()
    assert len(pdf_bytes) < 2048, f"Expected < 2 KB PDF, got {len(pdf_bytes)} B"
    assert b"/JS" not in pdf_bytes
    assert b"/JavaScript" not in pdf_bytes
    assert b"/Image" not in pdf_bytes
    assert b"/ShadingType 1" in pdf_bytes
    assert b"/FunctionType 4" in pdf_bytes
    assert len(ps_code) < 512

    max_err, psnr = check_so3_pdf_parity(grid_n=32)
    assert max_err == 0.0, f"Expected exact stack parity, got max_err={max_err}"
    assert math.isinf(psnr)
