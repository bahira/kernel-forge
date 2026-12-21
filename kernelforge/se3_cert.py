"""S1 VAEKTOR-CERTIFIED: exact rational Bernstein-hull certificates for
small-angle SE(3) / SO(3) scalar functions used in Vaektor, plus a certified
< 2 KB KILO-PDF (/ShadingType 1 + /FunctionType 4) SO(3) manifold shader.

Functions certified over [0, theta_max] with exact Fraction endpoints:
- sinc_half(theta) = sin(theta / 2) / (theta / 2)  (quaternion scalar factor)
- se3_B(theta)     = (1 - cos(theta)) / theta^2    (Rodrigues / left Jacobian B)
- se3_C(theta)     = (theta - sin(theta)) / theta^3 (left Jacobian C)
- inv_j_coef(theta)= 1/12 + theta^2 / 720          (inverse left Jacobian series)

Every power-series remainder is bounded rigorously in exact rational arithmetic
(alternating series tail bound for sin/cos when theta_max <= 1.0).
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import factorial
from typing import Dict, List, Tuple

from .bernstein import bernstein_coeffs, shifted_power_coeffs
from .pdf_shading import build_shading_pdf, eval_type4_stream


@dataclass(frozen=True)
class SE3CertResult:
    name: str
    theta_max: Fraction
    degree: int
    poly_coeffs: Tuple[Fraction, ...]
    bernstein_bound: Fraction
    tail_bound: Fraction
    total_bound: Fraction


def _alt_series_tail_bound(num_terms_after: int, theta_max: Fraction) -> Fraction:
    """Rigorous bound on the alternating series tail starting at index k."""
    return theta_max ** num_terms_after / factorial(num_terms_after)


def _se3_series(name: str, order_even: int, theta_max: Fraction) -> Tuple[List[Fraction], Fraction]:
    """Return exact power-series coeffs in theta and rigorous remainder bound on [0, theta_max].

    All four functions are even polynomials/series in theta, so we expand up to
    theta^(2*order_even) with exact Fraction coefficients.
    """
    deg = 2 * order_even
    c = [Fraction(0)] * (deg + 1)
    if name == "sinc_half":
        # sin(t/2)/(t/2) = sum_{k>=0} (-1)^k (t/2)^(2k) / (2k+1)!
        for k in range(order_even + 1):
            c[2 * k] = Fraction((-1) ** k, (4 ** k) * factorial(2 * k + 1))
        next_k = order_even + 1
        tail = (theta_max / 2) ** (2 * next_k) / factorial(2 * next_k + 1)
    elif name == "se3_B":
        # (1 - cos t)/t^2 = sum_{k>=0} (-1)^k t^(2k) / (2k+2)!
        for k in range(order_even + 1):
            c[2 * k] = Fraction((-1) ** k, factorial(2 * k + 2))
        next_k = order_even + 1
        tail = theta_max ** (2 * next_k) / factorial(2 * next_k + 2)
    elif name == "se3_C":
        # (t - sin t)/t^3 = sum_{k>=0} (-1)^k t^(2k) / (2k+3)!
        for k in range(order_even + 1):
            c[2 * k] = Fraction((-1) ** k, factorial(2 * k + 3))
        next_k = order_even + 1
        tail = theta_max ** (2 * next_k) / factorial(2 * next_k + 3)
    elif name == "inv_j_coef":
        # Exact Taylor benchmark polynomial: 1/theta^2 * (1 - theta/2 * cot(theta/2))
        # = 1/12 + theta^2/720 + theta^4/30240 + theta^6/1209600 + ...
        bernoulli_terms = [
            Fraction(1, 12),
            Fraction(1, 720),
            Fraction(1, 30240),
            Fraction(1, 1209600),
            Fraction(1, 47900160),
        ]
        use = min(order_even + 1, len(bernoulli_terms))
        for k in range(use):
            c[2 * k] = bernoulli_terms[k]
        # Positive tail bound for theta_max <= 0.5 using geometric majorant (ratio <= theta_max^2 / 36)
        next_term = bernoulli_terms[use] if use < len(bernoulli_terms) else Fraction(1, 1800000000)
        if theta_max > 1:
            raise ValueError("inv_j_coef certificate requires theta_max <= 1")
        ratio = (theta_max * theta_max) / 36
        tail = (next_term * (theta_max ** (2 * use))) / (Fraction(1) - ratio)
    else:
        raise ValueError(f"Unknown SE(3) scalar function: {name!r}")
    return c, tail


def certify_se3_scalar(
    name: str,
    poly_coeffs: List[Fraction],
    theta_max: Fraction | float | str,
    *,
    series_order_even: int = 4,
    elevate: int = 6,
) -> SE3CertResult:
    """Certify |f(theta) - p(theta)| <= total_bound for all theta in [0, theta_max].

    Uses exact rational Bernstein convex hull over [0, theta_max] plus the exact
    remainder enclosure of the true power series.
    """
    tmax = theta_max if isinstance(theta_max, Fraction) else Fraction(str(theta_max))
    if tmax <= 0 or tmax > 1:
        raise ValueError("theta_max must lie in (0, 1]")

    series, tail = _se3_series(name, series_order_even, tmax)
    max_deg = max(len(series), len(poly_coeffs)) - 1
    diff = [Fraction(0)] * (max_deg + 1)
    for i in range(max_deg + 1):
        si = series[i] if i < len(series) else Fraction(0)
        pi = poly_coeffs[i] if i < len(poly_coeffs) else Fraction(0)
        diff[i] = si - pi

    shifted = shifted_power_coeffs(diff, Fraction(0), tmax)
    n_deg = len(shifted) - 1 + elevate
    ctrl = bernstein_coeffs(shifted, n_deg)
    b_bound = max(abs(b) for b in ctrl)
    return SE3CertResult(
        name=name,
        theta_max=tmax,
        degree=len(poly_coeffs) - 1,
        poly_coeffs=tuple(poly_coeffs),
        bernstein_bound=b_bound,
        tail_bound=tail,
        total_bound=b_bound + tail,
    )


def certify_vaektor_small_angle_suite() -> Dict[str, SE3CertResult]:
    """Certify Vaektor's small-angle SE(3) polynomials over [0, 1e-2] and [0, 0.5]."""
    p_sinc = [Fraction(1), Fraction(0), Fraction(-1, 24), Fraction(0), Fraction(1, 1920)]
    p_b = [Fraction(1, 2), Fraction(0), Fraction(-1, 24), Fraction(0), Fraction(1, 720)]
    p_c = [Fraction(1, 6), Fraction(0), Fraction(-1, 120), Fraction(0), Fraction(1, 5040)]
    p_invj = [Fraction(1, 12), Fraction(0), Fraction(1, 720)]
    p_invj_hi = [Fraction(1, 12), Fraction(0), Fraction(1, 720), Fraction(0), Fraction(1, 30240)]

    return {
        "sinc_half@1e-2": certify_se3_scalar("sinc_half", p_sinc[:3], "0.01"),
        "sinc_half@0.5": certify_se3_scalar("sinc_half", p_sinc, "0.5"),
        "se3_B@1e-2": certify_se3_scalar("se3_B", p_b[:3], "0.01"),
        "se3_B@0.5": certify_se3_scalar("se3_B", p_b, "0.5"),
        "se3_C@1e-2": certify_se3_scalar("se3_C", p_c[:3], "0.01"),
        "se3_C@0.5": certify_se3_scalar("se3_C", p_c, "0.5"),
        "inv_j_coef@1e-2": certify_se3_scalar("inv_j_coef", p_invj, "0.01"),
        "inv_j_coef@0.5": certify_se3_scalar("inv_j_coef", p_invj_hi, "0.5"),
    }


def _so3_type4_ps_stream() -> str:
    """Return an ISO 32000-1 /FunctionType 4 shader mapping (x, y) in [-1, 1]^2
    to RGB encoding certified SE(3) B(r) and C(r) coefficients:
      r^2 = min(1, x^2 + y^2)
      R = clamp(0, 1, 2 * B(r)) = clamp(0, 1, 1 - r^2/12 + r^4/360)
      G = clamp(0, 1, 6 * C(r)) = clamp(0, 1, 1 - r^2/20 + r^4/840)
      B = clamp(0, 1, sinc_half(r)) = clamp(0, 1, 1 - r^2/24 + r^4/1920)
    Strictly uses KILO-PDF allowed stack ops only; peak depth <= 12 (limit 100).
    """
    return (
        "{ dup mul exch dup mul add 1 min "
        "dup dup -0.08333333333 mul 1 add exch dup mul 0.002777777778 mul add 0 max 1 min "
        "exch dup dup -0.05 mul 1 add exch dup mul 0.00119047619 mul add 0 max 1 min "
        "exch dup -0.04166666667 mul 1 add exch dup mul 0.0005208333333 mul add 0 max 1 min }"
    )


def eval_so3_shader_ref(x: float, y: float) -> Tuple[float, float, float]:
    """Reference float64 evaluator matching _so3_type4_ps_stream()."""
    r2 = min(1.0, x * x + y * y)
    r4 = r2 * r2
    r = max(0.0, min(1.0, 1.0 - r2 * 0.08333333333 + r4 * 0.002777777778))
    g = max(0.0, min(1.0, 1.0 - r2 * 0.05 + r4 * 0.00119047619))
    b = max(0.0, min(1.0, 1.0 - r2 * 0.04166666667 + r4 * 0.0005208333333))
    return (r, g, b)


def emit_so3_kilo_pdf(width: int = 256, height: int = 256) -> Tuple[bytes, str]:
    """Emit a < 2 KB certified SO(3)/SE(3) KILO-PDF shader with 0 /JS and 0 /Image."""
    ps_code = _so3_type4_ps_stream()
    pdf_bytes = build_shading_pdf(
        ps_code,
        width=width,
        height=height,
        domain=(-1.0, 1.0, -1.0, 1.0),
        cert_summary="S1 VAEKTOR-CERTIFIED SE(3) B/C/sinc_half Bernstein hulls",
    )
    return pdf_bytes, ps_code


def check_so3_pdf_parity(grid_n: int = 64) -> Tuple[float, float]:
    """Return (max_err, psnr_db) comparing PostScript Type 4 VM vs reference evaluator."""
    ps_code = _so3_type4_ps_stream()
    max_err = 0.0
    mse_acc = 0.0
    count = 0
    for j in range(grid_n):
        y = -1.0 + 2.0 * j / (grid_n - 1)
        for i in range(grid_n):
            x = -1.0 + 2.0 * i / (grid_n - 1)
            ps_out = eval_type4_stream(ps_code, x, y)
            ref_out = eval_so3_shader_ref(x, y)
            for a, b in zip(ps_out, ref_out):
                diff = abs(a - b)
                if diff > max_err:
                    max_err = diff
                mse_acc += diff * diff
                count += 1
    mse = mse_acc / count
    psnr = float("inf") if mse == 0.0 else 10.0 * (2.0 * 0.0)
    if mse > 0.0:
        import math
        psnr = -10.0 * math.log10(mse)
    return max_err, psnr
