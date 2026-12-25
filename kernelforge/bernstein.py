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
    rmax = Fraction(rmax)
    if rmax < 0:
        raise ValueError(f"rmax must be >= 0, got {rmax}")
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    q = rmax / (n + 2)
    if q >= 1:
        raise ValueError(
            f"_exp_series precondition violated: rmax/(n+2)={float(q):.3g} >= 1 "
            f"(rmax={float(rmax):.3g}, n={n})"
        )
    tail = rmax ** (n + 1) / factorial(n + 1)
    tail = tail / (1 - q)
    return [Fraction(1, factorial(k)) for k in range(n + 1)], Iv(-tail, tail)


def _erf_series(rmax, n):
    """erf = (2/sqrt(pi)) sum_{k<=n} (-1)^k x^(2k+1)/(k!(2k+1)) + R over |x| <= rmax."""
    rmax = Fraction(rmax)
    if rmax < 0:
        raise ValueError(f"rmax must be >= 0, got {rmax}")
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if rmax * rmax >= n + 2:
        raise ValueError(
            f"_erf_series precondition violated: alternating terms not guaranteed "
            f"decreasing (rmax^2={float(rmax*rmax):.3g} >= n+2={n+2})"
        )
    c = _two_over_sqrt_pi()
    cmid, delta = (c.lo + c.hi) / 2, (c.hi - c.lo) / 2
    coeffs = [Fraction(0)] * (2 * n + 2)
    mass = Fraction(0)
    for k in range(n + 1):
        sk = Fraction((-1) ** k, factorial(k) * (2 * k + 1))
        coeffs[2 * k + 1] = cmid * sk
        mass += abs(sk) * rmax ** (2 * k + 1)
    last = abs(Fraction(1, factorial(n + 1) * (2 * n + 3))) * rmax ** (2 * n + 3)
    tail = c.hi * last + delta * mass
    return coeffs, Iv(-tail, tail)


def _log1p_series(rmax, n):
    """ln(1+x) = sum_{k=1..n} (-1)^(k-1) x^k / k + R over |x| <= rmax < 1."""
    rmax = Fraction(rmax)
    if rmax < 0 or rmax >= 1:
        raise ValueError(f"_log1p_series requires 0 <= rmax < 1, got {float(rmax):.4g}")
    coeffs = [Fraction(0)] * (n + 1)
    for k in range(1, n + 1):
        coeffs[k] = Fraction((-1) ** (k - 1), k)
    tail = (rmax ** (n + 1)) / (Fraction(n + 1) * (Fraction(1) - rmax))
    return coeffs, Iv(-tail, tail)


def _sqrt1p_series(rmax, n):
    """sqrt(1+x) = sum_{k=0..n} binom(1/2, k) x^k + R over |x| <= rmax < 1."""
    rmax = Fraction(rmax)
    if rmax < 0 or rmax >= 1:
        raise ValueError(f"_sqrt1p_series requires 0 <= rmax < 1, got {float(rmax):.4g}")
    coeffs = [Fraction(1)]
    c = Fraction(1)
    for k in range(1, n + 1):
        c = c * (Fraction(1, 2) - Fraction(k - 1)) / Fraction(k)
        coeffs.append(c)
    c_next = abs(c * (Fraction(1, 2) - Fraction(n)) / Fraction(n + 1))
    tail = c_next * (rmax ** (n + 1)) / (Fraction(1) - rmax)
    return coeffs, Iv(-tail, tail)


def _bernoulli_even(max_k):
    """Exact Bernoulli numbers B_0, B_2, ..., B_{2*max_k} via Akiyama-Tanigawa."""
    m = 2 * max_k
    A = [Fraction(0)] * (m + 1)
    B = [Fraction(0)] * (m + 1)
    for i in range(m + 1):
        A[i] = Fraction(1, i + 1)
        for j in range(i, 0, -1):
            A[j - 1] = j * (A[j - 1] - A[j])
        B[i] = A[0]
    return [B[2 * k] for k in range(max_k + 1)]


def _tanh_series(rmax, n):
    """tanh(x) = sum_{k=1..m} 2^(2k)(2^(2k)-1) B_{2k} / (2k)! x^(2k-1) + R, |x| <= rmax < pi/2."""
    from .interval import PI
    rmax = Fraction(rmax)
    pi_lo = PI[0]
    if rmax < 0 or 2 * rmax >= pi_lo:
        raise ValueError(f"_tanh_series requires 0 <= rmax < pi/2, got {float(rmax):.4g}")
    m = max(1, (n + 1) // 2)
    B_even = _bernoulli_even(m)
    coeffs = [Fraction(0)] * (2 * m)
    for k in range(1, m + 1):
        p2 = 4 ** k
        coeffs[2 * k - 1] = Fraction(p2 * (p2 - 1), factorial(2 * k)) * B_even[k]
    # Exact majorant: |a_{2k-1}| <= (4/3) * (2/pi)^(2k-2) via zeta(2k) <= pi^2/6.
    rho = (Fraction(2) * rmax) / pi_lo
    rho2 = rho * rho
    tail = Fraction(4, 3) * (rmax ** (2 * m + 1)) * ((Fraction(2) / pi_lo) ** (2 * m)) / (Fraction(1) - rho2)
    return coeffs, Iv(-tail, tail)


def _gelu_series(rmax, n):
    """GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2))) with rigorous 1/sqrt(2) interval."""
    from .interval import sqrt_frac
    rmax = Fraction(rmax)
    if rmax < 0:
        raise ValueError(f"_gelu_series requires rmax >= 0, got {rmax}")
    inv_lo, inv_hi = sqrt_frac(Fraction(1, 2))
    inv_mid = (inv_lo + inv_hi) / 2
    inv_rad = (inv_hi - inv_lo) / 2
    scaled_r = rmax * inv_hi
    eff_n = max(n, int(scaled_r * scaled_r) + 24)
    if eff_n > MAX_SERIES_TERMS:
        raise ValueError(f"gelu series degree exceeded: {eff_n}")
    ec, erem = _erf_series(scaled_r, eff_n)
    coeffs = [Fraction(0)] * (len(ec) + 1)
    coeffs[1] = Fraction(1, 2)
    mass = Fraction(0)
    inv_pow = Fraction(1)
    for j, cj in enumerate(ec):
        if j > 0:
            inv_pow *= inv_mid
        if cj != 0:
            coeffs[j + 1] += Fraction(1, 2) * cj * inv_pow
            mass += abs(cj) * (rmax ** j) * (inv_hi ** max(0, j - 1)) * j * inv_rad
    tail = Fraction(1, 2) * rmax * (erem.mag() + mass)
    return coeffs, Iv(-tail, tail)


SERIES = {
    "exp": _exp_series,
    "erf": _erf_series,
    "log1p": _log1p_series,
    "sqrt1p": _sqrt1p_series,
    "tanh": _tanh_series,
    "gelu": _gelu_series,
}

MAX_SERIES_TERMS = 4096


def _terms_for(rmax, name="exp", max_terms=MAX_SERIES_TERMS):
    rmax = Fraction(rmax)
    if rmax < 0:
        raise ValueError(f"rmax must be >= 0, got {rmax}")
    if name in ("log1p", "sqrt1p"):
        # Need rmax^(n+1)/(1-rmax) <= 1e-18
        n = 48 if rmax <= Fraction(1, 2) else 96
    elif name == "tanh":
        n = 32
    else:
        n = max(24, int(rmax * rmax) + 24)
    if n > max_terms:
        raise ValueError(
            f"series degree budget exceeded: rmax={float(rmax):.3g} requires n={n} > {max_terms}"
        )
    return n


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
        scoeffs, rem = ser(rmax, _terms_for(rmax, name=name))
        d = max(len(scoeffs), len(poly))
        diff = [(scoeffs[k] if k < len(scoeffs) else 0) - (poly[k] if k < len(poly) else 0)
                for k in range(d)]
        lo, hi = hull(diff, rem, u, v, nextra=nextra)
        worst = max(worst, abs(lo), abs(hi))
    return worst


def export_cert_json(name, poly, a, b, nsub=16, nextra=12):
    """Return a deterministic SHA-256-fingerprinted Bernstein certificate dict."""
    import hashlib
    import json
    import math
    a_f, b_f = Fraction(a), Fraction(b)
    bound = certify_series(name, poly, a_f, b_f, nsub=nsub, nextra=nextra)
    bound_f64 = math.nextafter(math.nextafter(float(bound), math.inf), math.inf) if bound > 0 else 0.0
    payload = {
        "schema": "kernelforge.bernstein_cert/1.0",
        "name": name,
        "domain": [float(a_f), float(b_f)],
        "degree": len(poly) - 1,
        "poly_f64": [float(c) for c in poly],
        "sup_bound": bound_f64,
        "exact_bound": str(bound),
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    payload["sha256"] = digest
    return payload
