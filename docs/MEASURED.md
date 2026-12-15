# Measured runs

Machine: Intel i7-7660U, 2 cores / 4 threads, 16 GB, Windows, no GPU.
Timings vary 2-4x between runs; the counts and the exact bounds do not.

## `python -m pytest -q` (2026-12-15)

```
...........                                                              [100%]
11 passed
```

## `python demo.py` (2026-12-15)

```
[1] erf on [0, 2] - Chebyshev proposal, exact certificates
  degree 14
  Bernstein certificate (whole range): 2.683e-10  [2.8 s exact]
  plain interval certificate:          5.911e-01  [0.1 s] - rigorous but loose
  measured max on 1e5 points:          2.468e-10
[2] exp(-x*x) * erf(x/2) on [-2, 2] - compiled to bytecode
  kernels: exp degree 15 certified 1.06e-08, erf degree 11 certified 3.62e-08
  propagated certificate (whole range): 1.985e-06  [7.6 s]
  plain subdivision (cross-check):      1.251e+00 - the dependency problem
  parity at 100 points: float path vs exact bytecode <= 1.6 ulps
  |float path - true value| <= 7.263e-09 (upon the certificate 2.0e-06)
[3] exact accumulation - a float is an integer times a power of two
  naive sum, left to right: 1.0
  naive sum, reversed:      0.0
  fsum (correctly rounded): 2.0
  exact (exponent buckets): 2.0  = 2
  200 random floats, 50 orderings: naive sum takes 24 distinct values, exact takes 1
[4] cost per point (this machine, pure Python)
  float VM (precompiled) 234.8 us/point
  exact VM               1.2 ms/point - 5x the float path
  the certificate is exact-VM work paid once per range, not per point
```

## Verified vs not

- Verified: the Bernstein certificate bounds the measured maximum from above
  (2.683e-10 >= 2.468e-10 on erf; 2.0e-6 >= 7.3e-9 on the composite); the
  float path stays within 1.6 ulps of the exact bytecode; the bucket
  accumulator equals the rational sum bit for bit and is order independent
  while the naive float sum takes 24 distinct values over 50 orderings.
- Not verified: tightness of the plain-subdivision certificate (it is
  rigorous but loose by construction - the dependency problem); nothing here
  was run on a GPU or against a production kernel library; the VM is a pure
  Python reference, its speed is not the point.
- Residual risk: the Bernstein hull is certified for kernels whose power
  series is implemented (`exp`, `erf`); other kernels (`tanh`, `gelu`,
  `log`, `sqrt`) get the loose subdivision bound. The float constants of a
  program are the exact binary values of the Chebyshev proposal, so the
  certificate is about the shipped polynomial, not an ideal one.
