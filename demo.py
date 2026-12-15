"""kernel-forge, measured. Every exactness claim is asserted, so a green run is
also a proof; every printed number comes from this run.

Run: python demo.py
"""
import math
import random
import time
from fractions import Fraction

import numpy as np

from kernelforge import exact
from kernelforge.audit import certify_expr, parity
from kernelforge.bernstein import certify_series
from kernelforge.expr import Var, best_kernel, erf, exp, gelu, tanh
from kernelforge.interval import Iv, erf_iv
from kernelforge.minimax import certify
from kernelforge.vm import run_fast


# --- 1. one kernel: proposal, tight certificate, loose certificate --------
print("[1] erf on [0, 2] - Chebyshev proposal, exact certificates")
deg, coeffs, _ = best_kernel("erf", Iv(0, 2), Fraction(1, 10**9), nsub=8)
t0 = time.time()
tight = certify_series("erf", coeffs, 0, 2, nsub=16)
t_tight = time.time() - t0
t0 = time.time()
loose = certify(erf_iv, coeffs, 0, 2, nsub=16)
t_loose = time.time() - t0
xs = np.linspace(0, 2, 100001)
measured = float(np.abs(np.polyval([float(c) for c in coeffs[::-1]], xs) - np.vectorize(math.erf)(xs)).max())
print(f"  degree {deg}")
print(f"  Bernstein certificate (whole range): {float(tight):.3e}  [{t_tight:.1f} s exact]")
print(f"  plain interval certificate:          {float(loose):.3e}  [{t_loose:.1f} s] - rigorous but loose")
print(f"  measured max on 1e5 points:          {measured:.3e}")
assert Fraction(measured) * (1 - 1e-9) <= tight


# --- 2. an expression: kernels composed, error propagated exactly --------
print("[2] exp(-x*x) * erf(x/2) on [-2, 2] - compiled to bytecode")
x = Var()
e = exp(-x * x) * erf(x / 2)
t0 = time.time()
cert = certify_expr(e, Iv(-2, 2), target=1e-6, subdiv=32)
t_cert = time.time() - t0
print(f"  kernels: " + ", ".join(f"{n} degree {d} certified {float(b):.2e}" for n, d, b in cert.kernels))
print(f"  propagated certificate (whole range): {float(cert.bound):.3e}  [{t_cert:.1f} s]")
print(f"  plain subdivision (cross-check):      {float(cert.loose):.3e} - the dependency problem")
rng = random.Random(0)
xs = [Fraction(rng.randint(-10**6, 10**6), 10**6) for _ in range(100)]
ulps, worst = parity(cert, e, xs)

def ref(v):
    return math.exp(-v * v) * math.erf(v / 2)

print(f"  parity at 100 points: float path vs exact bytecode <= {ulps:.1f} ulps")
print(f"  |float path - true value| <= {float(worst):.3e} (upon the certificate {float(cert.bound):.1e})")
assert worst <= cert.bound + Fraction(1, 10**12)


# --- 3. exact accumulation: the XENO bucket idea -------------------------
print("[3] exact accumulation - a float is an integer times a power of two")
values = [1e16, 1.0, -1e16, 1.0]
print(f"  naive sum, left to right: {exact.naive_sum(values)!r}")
print(f"  naive sum, reversed:      {exact.naive_sum(values[::-1])!r}")
print(f"  fsum (correctly rounded): {math.fsum(values)!r}")
print(f"  exact (exponent buckets): {float(exact.exact_sum(values))!r}  = {exact.exact_sum(values)}")
rng = random.Random(1)
vals = [rng.uniform(-1, 1) * 2.0 ** rng.randint(-30, 30) for _ in range(200)]
naive = {exact.naive_sum(list(p)) for p in (rng.sample(vals, len(vals)) for _ in range(50))}
exacts = {exact.exact_sum(list(p)) for p in (rng.sample(vals, len(vals)) for _ in range(50))}
print(f"  200 random floats, 50 orderings: naive sum takes {len(naive)} distinct values, exact takes {len(exacts)}")
assert len(exacts) == 1


# --- 4. what the VM costs -------------------------------------------------
print("[4] cost per point (this machine, pure Python)")
from kernelforge.vm import precompile, run_exact

fast_prog = precompile(cert.prog)
n = 5000
t0 = time.time()
for k in range(n):
    run_fast(fast_prog, -2.0 + 4.0 * k / n)
t_fast = (time.time() - t0) / n
t0 = time.time()
for k in range(20):
    run_exact(cert.prog, Fraction(-2) + Fraction(4 * k, 20))
t_exact = (time.time() - t0) / 20
print(f"  float VM (precompiled) {t_fast * 1e6:.1f} us/point")
print(f"  exact VM               {t_exact * 1e3:.1f} ms/point - {t_exact / t_fast:.0f}x the float path")
print(f"  the certificate is exact-VM work paid once per range, not per point")
