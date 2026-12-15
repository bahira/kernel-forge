"""A stack VM with three interchangeable semantics for the same bytecode.

The program is a flat list of ops over an exact rational constant pool:

    ("C", Fraction)  push a constant        ("X",)   push the argument
    ("ADD",)         add the top two        ("MUL",) multiply the top two
    ("NEG",)         negate the top         ("SAVE",) pop into the register
    ("LOAD",)        push the register

The register implements the kernel-call convention: a transcendental argument
is computed once, SAVEd, and re-LOADed by every step of the Horner evaluation
that replaces the call. Saves are properly nested, so one register suffices.

run_fast  -> float64: what a kernel ships.
run_exact -> Fraction: the exact value of the compiled program, no rounding.
run_iv    -> Iv: an exact enclosure of the program over a range of the argument.

Same bytecode, three truths: the fast path and the certified path can never
silently disagree, because they execute the same program.
"""
from fractions import Fraction

from .interval import Iv


def _stack(prog, push_c, push_x, add, mul, neg):
    st, reg = [], None
    for op in prog:
        name = op[0]
        if name == "C":
            st.append(push_c(op[1]))
        elif name == "X":
            st.append(push_x())
        elif name == "SAVE":
            reg = st.pop()
        elif name == "LOAD":
            assert reg is not None, "LOAD before SAVE"
            st.append(reg)
        elif name == "ADD":
            b = st.pop()
            st.append(add(st.pop(), b))
        elif name == "MUL":
            b = st.pop()
            st.append(mul(st.pop(), b))
        elif name == "NEG":
            st.append(neg(st.pop()))
        else:
            raise ValueError(f"unknown op {name}")
    assert len(st) == 1, f"program left {len(st)} values on the stack"
    return st[0]


def precompile(prog):
    """The float specialization of a program: constants converted once."""
    return [("C", float(op[1])) if op[0] == "C" else op for op in prog]


def run_fast(prog, x):
    return _stack(prog, float, lambda: float(x),
                  lambda a, b: a + b, lambda a, b: a * b, lambda a: -a)


def run_exact(prog, x):
    x = Fraction(x)
    return _stack(prog, Fraction, lambda: x,
                  lambda a, b: a + b, lambda a, b: a * b, lambda a: -a)


def run_iv(prog, x):
    x = x if isinstance(x, Iv) else Iv(x)
    return _stack(prog, Iv, lambda: x,
                  lambda a, b: a + b, lambda a, b: a * b, lambda a: -a)


def horner_prog(coeffs, load=("X",)):
    """Bytecode for c0 + x*(c1 + x*(... + c_{d-1} + x*c_d)), lowest coefficient first.

    `load` is how the argument is fetched at each step: ("X",) for the input,
    ("LOAD",) inside a kernel call whose argument sits in the register.
    """
    prog = [("C", coeffs[-1])]
    for c in reversed(coeffs[:-1]):
        prog += [load, ("MUL",), ("C", c), ("ADD",)]
    return prog
