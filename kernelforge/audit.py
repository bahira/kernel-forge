"""End-to-end certificates for compiled expressions.

certify_expr bounds |compiled - reference| over the WHOLE input range by exact
interval arithmetic on a subdivision; parity() then audits the shipped float
path against the exact bytecode and against the reference at sample points.
"""
import math
from dataclasses import dataclass
from fractions import Fraction

from .expr import compile_expr, ref_iv
from .interval import Iv
from .vm import run_exact, run_fast, run_iv


@dataclass
class Certificate:
    prog: list
    bound: Fraction     # rigorous: sup |compiled - reference|, propagated exactly
    kernels: list       # (name, degree, certified local bound)
    loose: Fraction = None  # optional plain-subdivision cross-check (rigorous, looser)

    def as_dict(self):
        return {"bound": float(self.bound), "exact": str(self.bound),
                "loose": None if self.loose is None else float(self.loose),
                "kernels": [(n, d, float(b)) for n, d, b in self.kernels]}


def certify_expr(e, x_range, target=1e-9, subdiv=0):
    """subdiv > 0 also computes the plain-subdivision bound as an independent check."""
    x_range = x_range if isinstance(x_range, Iv) else Iv(x_range)
    prog, kernels, bound = compile_expr(e, x_range, target)
    loose = None
    if subdiv:
        step = (x_range.hi - x_range.lo) / subdiv
        loose = Fraction(0)
        for i in range(subdiv):
            x = Iv(x_range.lo + i * step, x_range.lo + (i + 1) * step)
            loose = max(loose, (ref_iv(e, x) - run_iv(prog, x)).mag())
    return Certificate(prog, bound, kernels, loose)


def parity(cert, e, xs):
    """Measured over sample points: (worst fast-vs-exact in ulps, worst |fast - reference| bound)."""
    worst_ulp = Fraction(0)
    worst_true = Fraction(0)
    for x in xs:
        xf = Fraction(x)
        fast = run_fast(cert.prog, float(xf))
        ex = run_exact(cert.prog, xf)
        ulp = math.ulp(float(ex)) if ex != 0 else 5e-324
        worst_ulp = max(worst_ulp, abs(Fraction(fast) - ex) / Fraction(ulp))
        ref = ref_iv(e, Iv(xf))
        worst_true = max(worst_true,
                         max(abs(Fraction(fast) - ref.lo), abs(Fraction(fast) - ref.hi)))
    return float(worst_ulp), worst_true
