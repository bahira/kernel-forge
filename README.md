# kernel-forge

**Certified minimax kernels in a bytecode VM.**

A math expression compiles to bytecode for a tiny stack VM, where every
transcendental call is replaced by a polynomial. The polynomial is proposed by
Chebyshev interpolation and then **certified by exact rational arithmetic over
the whole input range** - not sampled: Bernstein hulls for kernels with a
known power series, interval subdivision otherwise, and an exact error
propagation for the composed program. All endpoints are `Fraction`s: no
rounding is ever hidden in the proof.

The same bytecode runs under three semantics - float64 (what ships), exact
rational, and exact interval - so the fast path and the certified path can
never silently disagree.

## Layout

- `kernelforge/interval.py` - rational intervals and rigorous power-series
  enclosures (`exp`, `erf`, `log`, `sqrt`, `tanh`, `gelu`) with closed-form
  remainder bounds.
- `kernelforge/minimax.py` - Chebyshev proposal in the monomial basis (exact
  re-expansion) and the plain subdivision certificate.
- `kernelforge/bernstein.py` - tight certificate: the graph of a polynomial
  lies in the convex hull of its Bernstein control points; exact, and immune
  to the interval dependency problem.
- `kernelforge/expr.py` - expression AST, exact range analysis, per-kernel
  degree selection, bytecode emission with error propagation.
- `kernelforge/vm.py` - the stack VM (`C`, `X`, `ADD`, `MUL`, `NEG`, `SAVE`,
  `LOAD`) with the three semantics.
- `kernelforge/audit.py` - end-to-end certificates and the pointwise parity
  audit of the float path.
- `kernelforge/exact.py` - exact accumulation by exponent buckets (a float is
  an integer mantissa times a power of two): associative, order independent,
  bit-for-bit reproducible.

## Measured

From `python demo.py` (exact bounds are deterministic; times are one 2-core
laptop and vary 2-4x):

| what | result |
|---|---|
| `erf` on [0, 2], degree 14 | Bernstein certificate **2.68e-10** over the whole range; measured max 2.47e-10 on 1e5 points |
| the same polynomial, plain interval certificate | 5.91e-01 - rigorous, but 9 orders of magnitude loose |
| `exp(-x*x) * erf(x/2)` on [-2, 2] | propagated certificate **1.99e-6**; float path within **1.6 ulps** of the exact bytecode; measured error 7.3e-9 |
| exact accumulation | naive float sum: 24 distinct results over 50 orderings; exact: **1** |

## What is proven, what is not

- Proven here: each certificate is a rigorous upper bound on the sup-norm
  error over the entire range (checked against the measured maximum in the
  tests and the demo); the VM semantics agree (tests); the bucket
  accumulator equals the rational sum exactly (tests).
- Not proven: tightness of the plain subdivision certificate; speed of the
  pure-Python VM; anything on a GPU or against a production kernel library.
  Only `exp` and `erf` have the tight Bernstein certificate.
- The Chebyshev proposal is near-minimax, not minimax: the certificate is
  the claim, and it certifies exactly what was built.

## Quickstart

```
pip install -e .[test]
python -m pytest -q
python demo.py
```

Inspired by the SPEAR / SpearVM / XENO lineage of
https://github.com/bahira (symbolic kernels, a VM for math kernels,
exact numerics) - this repository is its own small synthesis, with its own
certificates.
