"""The certificate, the VM semantics and the exact accumulator against their oracles."""
import itertools
import math
import random
from fractions import Fraction

import numpy as np

from kernelforge import exact
from kernelforge.audit import certify_expr, parity
from kernelforge.bernstein import certify_series
from kernelforge.expr import Var, best_kernel, erf, exp, ref_iv
from kernelforge.interval import Iv, erf_iv, exp_iv, gelu_iv, log_iv, sqrt_iv, tanh_iv
from kernelforge.minimax import certify, chebyshev, grid_error
from kernelforge.vm import horner_prog, run_exact, run_fast, run_iv


# --- exact interval enclosures must contain the true values ---

def test_series_enclosures_contain_the_true_values():
    cases = [(exp_iv, math.exp, [0.0, 0.5, 2.0, 3.7]),
             (erf_iv, math.erf, [0.0, 0.3, 1.0, 2.5, 4.0, -2.0]),
             (log_iv, math.log, [0.1, 0.5, 2.0, 7.3]),
             (sqrt_iv, math.sqrt, [0.0, 2.0, 10.0]),
             (tanh_iv, math.tanh, [-2.0, 0.0, 0.7, 3.0])]
    for fn, true, xs in cases:
        for x in xs:
            iv = fn(Iv(x))
            v = true(x)
            tol = 4 * math.ulp(v)  # the float reference is itself rounded
            assert float(iv.lo) - tol <= v <= float(iv.hi) + tol, (fn.__name__, x, iv, v)


def test_gelu_enclosure_contains_the_true_value():
    def gelu(v):
        return 0.5 * v * (1 + math.erf(v / math.sqrt(2)))
    for x in (-2.0, 0.5, 1.7):
        iv = gelu_iv(Iv(x))
        v = gelu(x)
        tol = 1e-15  # the float reference is itself rounded at ~ulp(erf) scale
        assert float(iv.lo) - tol <= v <= float(iv.hi) + tol
        assert iv.hi - iv.lo < Fraction(1, 10**6)  # and the enclosure is tight


# --- the polynomial proposal and its certificates ---

def test_certificate_is_a_true_upper_bound():
    f = np.vectorize(math.erf)
    for deg in (4, 8, 12):
        c = chebyshev(f, 0.0, 2.0, deg)
        bound = certify(erf_iv, c, 0.0, 2.0, nsub=32)
        grid = grid_error(f, c, 0.0, 2.0)
        assert Fraction(grid) * (1 - 1e-9) <= bound, (deg, grid, float(bound))


def test_bernstein_is_tighter_than_subdivision():
    f = np.vectorize(math.erf)
    c = chebyshev(f, 0.0, 2.0, 12)
    tight = certify_series("erf", c, 0.0, 2.0, nsub=16)
    loose = certify(erf_iv, c, 0.0, 2.0, nsub=16)
    assert tight < loose / 10
    grid = grid_error(f, c, 0.0, 2.0)
    assert Fraction(grid) * (1 - 1e-9) <= tight


def test_best_kernel_meets_its_target():
    deg, coeffs, bound = best_kernel("exp", Iv(-1, 1), Fraction(1, 10**6), nsub=16)
    assert bound <= Fraction(1, 10**6)
    assert abs(sum(float(c) * 0.0 ** k for k, c in enumerate(coeffs)) - 1.0) < 1e-6


# --- the VM: three semantics, one bytecode ---

def test_vm_semantics_agree():
    coeffs = [Fraction(1), Fraction(-2), Fraction(3), Fraction(1, 3)]
    prog = horner_prog(coeffs)
    for x in (Fraction(0), Fraction(1, 2), Fraction(-7, 3)):
        exact_val = sum(c * x ** k for k, c in enumerate(coeffs))
        assert run_exact(prog, x) == exact_val
        iv = run_iv(prog, Iv(x))
        assert iv.lo <= exact_val <= iv.hi
        fast = run_fast(prog, float(x))
        assert abs(Fraction(fast) - exact_val) <= Fraction(math.ulp(float(exact_val))) * 8


# --- exact accumulation (the XENO gem) ---

def test_split_is_exact():
    rng = random.Random(0)
    for _ in range(200):
        f = rng.uniform(-1e6, 1e6) * 2.0 ** rng.randint(-60, 60)
        m, e = exact.split(f)
        assert Fraction(m) * Fraction(2) ** e == Fraction(f)


def test_exact_sum_equals_the_rational_sum_and_ignores_order():
    rng = random.Random(1)
    values = [1e16, 1.0, -1e16, 1.0, 1e-8, 3.5, -2.0]
    values += [rng.uniform(-1, 1) * 2.0 ** rng.randint(-30, 30) for _ in range(50)]
    truth = sum((Fraction(v) for v in values), Fraction(0))
    assert exact.exact_sum(values) == truth
    orderings = set()
    for _ in range(20):
        rng.shuffle(values)
        orderings.add(exact.exact_sum(values))
        exact.exact_sum(values)
    assert orderings == {truth}


def test_naive_sum_is_order_dependent_where_exact_is_not():
    values = [1e16, 1.0, -1e16]
    seen = {exact.naive_sum(list(p)) for p in itertools.permutations(values)}
    assert len(seen) > 1                      # the float path changes with the order
    assert len({exact.exact_sum(list(p)) for p in itertools.permutations(values)}) == 1


def test_exact_dot_equals_the_rational_dot():
    rng = random.Random(2)
    a = [rng.uniform(-1, 1) * 2.0 ** rng.randint(-20, 20) for _ in range(40)]
    b = [rng.uniform(-1, 1) * 2.0 ** rng.randint(-20, 20) for _ in range(40)]
    truth = sum((Fraction(x) * Fraction(y) for x, y in zip(a, b)), Fraction(0))
    assert exact.exact_dot(a, b) == truth


# --- the whole pipeline ---

def test_compiled_expression_is_certified():
    x = Var()
    e = exp(-x * x) * erf(x / 2)
    cert = certify_expr(e, Iv(-2, 2), target=Fraction(1, 10**4), subdiv=16)
    assert cert.bound <= Fraction(1, 10**4) * 4      # the budget slack is x4 per kernel
    rng = random.Random(3)
    xs = [Fraction(rng.randint(-10**6, 10**6), 10**6) for _ in range(40)]
    ulps, worst = parity(cert, e, xs)
    assert ulps < 32
    assert worst <= cert.bound + Fraction(1, 10**12)
