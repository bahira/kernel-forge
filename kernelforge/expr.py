"""A tiny expression language with two lives: an exact interval reference and
a compiled bytecode kernel program.

Build expressions with Python operators on Var():

    x = Var()
    e = gelu(x) * exp(-x * x) + erf(x / 2)

ref_iv(e, x_iv)      exact enclosure of e over an interval (rigorous series)
compile_expr(e, r)   the bytecode program, with one certified minimax
                     polynomial per transcendental call
"""
import math
from fractions import Fraction

import numpy as np

from .bernstein import SERIES as SERIES_KERNELS, certify_series
from .interval import Iv, exp_iv, erf_iv, frac, gelu_iv, log_iv, sqrt_iv, tanh_iv
from .minimax import certify, chebyshev, grid_error
from .vm import horner_prog


class Expr:
    def __add__(self, o):
        return Bin("+", self, as_expr(o))

    def __radd__(self, o):
        return Bin("+", as_expr(o), self)

    def __sub__(self, o):
        return Bin("-", self, as_expr(o))

    def __rsub__(self, o):
        return Bin("-", as_expr(o), self)

    def __mul__(self, o):
        return Bin("*", self, as_expr(o))

    def __rmul__(self, o):
        return Bin("*", as_expr(o), self)

    def __neg__(self):
        return Neg(self)

    def __truediv__(self, o):
        return Bin("*", self, Const(Fraction(1) / frac(o)))


class Var(Expr):
    pass


class Const(Expr):
    def __init__(self, v):
        self.value = frac(v)


class Bin(Expr):
    def __init__(self, op, a, b):
        assert op in "+-*"
        self.op, self.a, self.b = op, a, b


class Neg(Expr):
    def __init__(self, a):
        self.a = a


class Call(Expr):
    def __init__(self, name, arg):
        assert name in REF
        self.name, self.arg = name, arg


def as_expr(v):
    return v if isinstance(v, Expr) else Const(v)


def exp(e):
    return Call("exp", as_expr(e))


def erf(e):
    return Call("erf", as_expr(e))


def tanh(e):
    return Call("tanh", as_expr(e))


def gelu(e):
    return Call("gelu", as_expr(e))


def log(e):
    return Call("log", as_expr(e))


def sqrt(e):
    return Call("sqrt", as_expr(e))


REF = {"exp": exp_iv, "erf": erf_iv, "tanh": tanh_iv, "gelu": gelu_iv,
       "log": log_iv, "sqrt": sqrt_iv}

FLOAT = {"exp": np.exp, "erf": np.vectorize(math.erf), "tanh": np.tanh,
         "gelu": lambda x: 0.5 * x * (1 + np.vectorize(math.erf)(x / np.sqrt(2))),
         "log": np.log, "sqrt": np.sqrt}


def ref_iv(e, x):
    """Exact enclosure of the expression over an interval x."""
    if isinstance(e, Var):
        return x
    if isinstance(e, Const):
        return Iv(e.value)
    if isinstance(e, Neg):
        return -ref_iv(e.a, x)
    if isinstance(e, Bin):
        a, b = ref_iv(e.a, x), ref_iv(e.b, x)
        return a + b if e.op == "+" else a - b if e.op == "-" else a * b
    if isinstance(e, Call):
        return REF[e.name](ref_iv(e.arg, x))
    raise TypeError(e)


def kernel_nodes(e, out=None):
    if out is None:
        out = []
    if isinstance(e, Call):
        out.append(e)
        kernel_nodes(e.arg, out)
    elif isinstance(e, Bin):
        kernel_nodes(e.a, out)
        kernel_nodes(e.b, out)
    elif isinstance(e, Neg):
        kernel_nodes(e.a, out)
    return out


def best_kernel(name, arg_range, target, max_deg=32, nsub=64, strict=False):
    """Smallest degree whose CERTIFIED error beats the target: (deg, coeffs, bound).

    Lawson proposes degrees on a grid (cheap); only the plausible degree is
    certified, and certification continues upward until the bound passes.
    A kernel with a known power series is certified through its Bernstein
    hull (tight); the others through plain interval subdivision (rigorous,
    but loose on wide ranges with large alternating coefficients).
    If ``strict=True``, raises ``ValueError`` when ``max_deg`` cannot meet ``target``.
    """
    f = FLOAT[name]
    ref = REF[name]
    a, b = arg_range.lo, arg_range.hi
    af, bf = float(a), float(b)
    if name in SERIES_KERNELS:
        def certify_kernel(c):
            return certify_series(name, c, a, b, nsub=32)
    else:
        def certify_kernel(c):
            return certify(ref, c, a, b, nsub=nsub)
    deg0 = max_deg
    for deg in range(max_deg + 1):
        c = chebyshev(f, af, bf, deg)
        if grid_error(f, c, af, bf) <= float(target) * 0.5:
            deg0 = deg
            break
    best = None
    for deg in range(deg0, max_deg + 1):
        c = chebyshev(f, af, bf, deg)
        bound = certify_kernel(c)
        if best is None or bound < best[2]:
            best = (deg, [Fraction(v) for v in c], bound)
        if bound <= target:
            break
    if strict and best[2] > target:
        raise ValueError(
            f"kernel {name!r} on [{float(a):.3g}, {float(b):.3g}] failed to meet "
            f"target {float(target):.3e} within max_deg={max_deg}: "
            f"best certified bound={float(best[2]):.3e} (deg={best[0]})"
        )
    return best


def compile_expr(e, x_range, target=1e-9, nsub=64, strict=False):
    """Range analysis, per-kernel minimax, bytecode.

    Returns (prog, kernels, bound): kernels lists (name, degree, certified
    bound) for every transcendental call, `bound` is the propagated error
    |compiled - reference| (rigorous: each kernel's certified bound goes
    through the exact operation ranges), and the program is exact arithmetic
    over rational constants.
    """
    x_range = x_range if isinstance(x_range, Iv) else Iv(x_range)
    ranges = {}

    def rng(node):
        if id(node) not in ranges:
            ranges[id(node)] = ref_iv(node, x_range)
        return ranges[id(node)]

    calls = kernel_nodes(e)
    local = Fraction(target) / (4 * max(1, len(calls)))
    prog, kernels = [], []

    def emit(node):
        """Emit the node and return a rigorous bound on |compiled - true|."""
        if isinstance(node, Var):
            prog.append(("X",))
            return Fraction(0)
        if isinstance(node, Const):
            prog.append(("C", node.value))
            return Fraction(0)
        if isinstance(node, Neg):
            err = emit(node.a)
            prog.append(("NEG",))
            return err
        if isinstance(node, Bin):
            ea = emit(node.a)
            eb = emit(node.b)
            if node.op == "+":
                prog.append(("ADD",))
                return ea + eb
            if node.op == "-":
                prog.append(("NEG",))
                prog.append(("ADD",))
                return ea + eb
            prog.append(("MUL",))
            ma, mb = rng(node.a).mag(), rng(node.b).mag()
            return ma * eb + mb * ea + ea * eb
        if isinstance(node, Call):
            emit(node.arg)
            prog.append(("SAVE",))
            deg, coeffs, bound = best_kernel(
                node.name, rng(node.arg), local, nsub=nsub, strict=strict
            )
            prog.extend(horner_prog(coeffs, load=("LOAD",)))
            kernels.append((node.name, deg, bound))
            return bound
        raise TypeError(node)

    bound = emit(e)
    return prog, kernels, bound
