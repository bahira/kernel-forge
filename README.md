<div align="center">

# `kernel-forge`

**Certified Minimax Kernels & `1 134 B` `KILO-PDF` `/FunctionType 4` Shaders**

[![CI](https://github.com/bahira/kernel-forge/actions/workflows/ci.yml/badge.svg)](https://github.com/bahira/kernel-forge/actions/workflows/ci.yml)
[![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-Live%20Site-1f6feb?logo=github)](https://bahira.github.io/kernel-forge/)
[![Tests](https://img.shields.io/badge/pytest-20%2F20%20PASS-3fb950.svg)](#verified-results)
[![KILO-PDF](https://img.shields.io/badge/KILO--PDF-1134%20B%20%7C%20PSNR%20%E2%88%9E-a78bfa.svg)](#kilo-pdf-m5)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**[Live Interactive Shader Canvas](https://bahira.github.io/kernel-forge/)** · **[Quickstart](#quickstart)** · **[Verified Results](#verified-results)** · **[Honest Limits](#honest-limits)**

</div>

A math expression compiles to bytecode for a tiny stack VM, where every transcendental call is replaced by a polynomial proposed by Chebyshev interpolation and **certified over the entire input range using exact `Fraction` rational arithmetic** (Bernstein convex hulls for `exp`/`erf`, rigorous interval subdivision otherwise).

The same bytecode runs under **four** semantics — `float64` (shipping path), exact rational, exact interval, and **`KILO-PDF`** (`/ShadingType 1` + `/FunctionType 4`, zero `/JS`, zero `/Image`).

## Architecture

```mermaid
flowchart LR
  AST["Expression AST<br/>(expr.py)"] --> Cheb["Chebyshev Proposal<br/>(minimax.py)"]
  Cheb --> Cert["Exact Fraction Certificate<br/>Bernstein / Interval"]
  Cert --> VM["Stack VM Bytecode (vm.py)"]
  VM --> F64["float64 Path"]
  VM --> Rat["Exact Rational"]
  VM --> Ivl["Exact Interval"]
  VM --> PDF["KILO-PDF (M5)<br/>/FunctionType 4 (1 134 B)"]
```

## Quickstart

```bash
pip install -e .[test]
python -m pytest -q      # 20/20 PASS
python demo.py
```

## Verified Results

| Benchmark / Check | Measured Result | Notes |
| :--- | :--- | :--- |
| **`erf` on `[0, 2]`, deg 14 (Bernstein)** | **`2.666e-10`** | Whole-range sup-norm bound (vs **`5.911e-01`** naive interval — 9 orders tighter) |
| **`exp(-x²) * erf(x/2)` on `[-2, 2]`** | **`1.985e-06`** (`<= 2.7 ulps`) | vs **`1.251e+00`** naive interval |
| **Exact exponent-bucket sum** | **`1`** distinct result / 50 orderings | Naive float64 sum produced **24** distinct values |
| **`KILO-PDF` (`M5`, PR #1 `7327ea9`)** | Minimal PDF **`1 134 B`** (`Type 4 = 299 B`) | `0 /JS`, `0 /Image`, stack `<= 100`; 1D `max_diff = 4.523e-10`; 2D `64×64 max_err = 0`, **`PSNR = ∞ dB`** |
| **Hardening & Tests** | **`20/20 pytest PASS`** | `_terms_for(rmax) = max(24, int(rmax*rmax)+24)`, `strict=True`, `exact_dot` length guard |

## S1 `VAEKTOR-CERTIFIED` (`kernelforge/se3_cert.py`, `2026-12-21`)

Exact `Fraction` Bernstein convex-hull certificates for [`Vaektor`](https://github.com/bahira/Vaektor)'s small-angle SE(3) scalar functions plus a **`1 152 B`** `/ShadingType 1` + `/FunctionType 4` SO(3) manifold shader (`274 B` stream, `0 /JS`, `0 /Image`, `64×64 max_err = 0.0`, **`PSNR = ∞ dB`**):

| Function @ `[0, theta_max]` | Deg | Bernstein Bound | Total Exact Bound |
| :--- | ---: | ---: | ---: |
| `sinc_half` `[0, 0.01]` / `[0, 0.5]` | 2 / 4 | `5.208e-12` / `4.840e-08` | `5.208e-12` / `4.840e-08` |
| `se3_B` `[0, 0.01]` / `[0, 0.5]` | 2 / 4 | `1.389e-11` / `3.864e-07` | `1.389e-11` / `3.865e-07` |
| `se3_C` `[0, 0.01]` / `[0, 0.5]` | 2 / 4 | `1.984e-12` / `4.296e-08` | `1.984e-12` / `4.296e-08` |
| `inv_j_coef` `[0, 0.01]` / `[0, 0.5]` | 2 / 4 | `3.307e-13` / `1.300e-08` | `3.307e-13` / `1.300e-08` |

Tests: **`22/22 pytest PASS`** (including 50-digit `Decimal` reference to avoid float64 cancellation on `(1-cos t)/t²`).

## KILO-PDF (`M5`)

`KILO-PDF` emits self-contained PostScript Type 4 calculator functions directly into `/ShadingType 1` PDFs — executable as pure mathematical shaders with **zero JavaScript** and **zero embedded raster images**. Explore the live simulated `<canvas>` shader renderer at **[bahira.github.io/kernel-forge](https://bahira.github.io/kernel-forge/)**.

## Layout

- `kernelforge/interval.py` — rational intervals and rigorous power-series enclosures (`exp`, `erf`, `log`, `sqrt`, `tanh`, `gelu`).
- `kernelforge/minimax.py` — Chebyshev proposal and interval subdivision certificate.
- `kernelforge/bernstein.py` — exact Bernstein hull tight certificate (`exp`, `erf`).
- `kernelforge/expr.py` — AST, exact range analysis, degree selection, bytecode + error propagation.
- `kernelforge/vm.py` — stack VM with float64, exact rational, exact interval, and `KILO-PDF` semantics.
- `kernelforge/audit.py` — end-to-end certificates and pointwise float parity audit.
- `kernelforge/exact.py` — exact exponent-bucket accumulation (associative, order-independent).

## Honest Limits

- Tight Bernstein hulls are currently implemented only for `exp` and `erf`; other kernels fall back to rigorous interval subdivision.
- Chebyshev proposals are near-minimax, not Remez-optimal minimax — the certificate proves the exact bound on the polynomial shipped.
- `KILO-PDF` validates `/FunctionType 4` using an internal stack interpreter and structural checks, not a commercial PDF RIP or GPU.
- The pure-Python VM prioritizes proof clarity over raw throughput.

## XENO Ecosystem

| Repository | Role | Live GitHub Pages |
| :--- | :--- | :--- |
| **[`bahira/bahira.github.io`](https://github.com/bahira/bahira.github.io)** | Ecosystem Observatory Hub & Top 10 `M1`–`M10` Portal | **[bahira.github.io](https://bahira.github.io/)** |
| **[`bahira/xeno`](https://github.com/bahira/xeno)** | Lossless `BF16` codec, `XPv4-ADAPTIVE`, `XENO-PTE`, `XENO-LAZARUS`, CUDA `sm_75+`, Lean 4 | **[bahira.github.io/xeno](https://bahira.github.io/xeno/)** |
| **[`bahira/xeno-lang`](https://github.com/bahira/xeno-lang)** | `XL` v1.6.0 AI-native language → C99 / AVX-512 `vpternlogd` / CUDA `lop3` / WGSL | **[bahira.github.io/xeno-lang](https://bahira.github.io/xeno-lang/)** |
| **[`bahira/xeno-osfs`](https://github.com/bahira/xeno-osfs)** | Transparent compressed VFS (`LD_PRELOAD` / Win32 IAT), `XENO-PTE`, `XENO-LAZARUS`, `XVM` | **[bahira.github.io/xeno-osfs](https://bahira.github.io/xeno-osfs/)** |
| **[`bahira/SpearVM`](https://github.com/bahira/SpearVM)** | CPU SIMD math, `SPUR-64` & `SPUR-TERNLOG` W^X JIT, `SPUR-KAN`, `XPv4` | **[bahira.github.io/SpearVM](https://bahira.github.io/SpearVM/)** |
| **[`bahira/xeno-browser`](https://github.com/bahira/xeno-browser)** | Auto-hybrid browser, `PDF-SHIELD`, `GSUB-SHIELD`, `XMVP`, `H264-BIPRED-CNN` | **[bahira.github.io/xeno-browser](https://bahira.github.io/xeno-browser/)** |
| **[`bahira/kernel-forge`](https://github.com/bahira/kernel-forge)** | Certified minimax kernels (Bernstein + exact rational) & `KILO-PDF` `/FunctionType 4` | **[bahira.github.io/kernel-forge](https://bahira.github.io/kernel-forge/)** |
| **[`bahira/xeno-kernel`](https://github.com/bahira/xeno-kernel)** | Bare-metal UEFI x86-64 microkernel decoding `XENO` containers (`xeno_core.h`) + `XENO-BARE-BRAIN` (`B11`+`B12`) | **[bahira.github.io/xeno-kernel](https://bahira.github.io/xeno-kernel/)** |


## DGX Spark CUDA (`KERNELFORGE-LEAN4-TO-SASS` on `GB10 sm_121`)

Exact-rational Lean 4 Bernstein hull proof → zero-dependency certified CUDA C++17 synthesizer (`kernelforge/cuda_export.py`): emits embedded `SHA-256` proof bindings, outward-rounded hull bounds, FMA-only Horner `__host__ __device__ float kf_cert_<name>(float t)`, and a `16M`-point GPU enclosure + CPU-parity check. Pure stdlib Python (no `numpy` required for `lean4_export`/`cuda_export`).

```bash
python3 -m kernelforge.cuda_export --out /tmp/kf_cert.cu --lean-out /tmp/kf_cert.lean
bash cuda/dgx_spark_bench.sh
```

CI synthesizes and compiles with real `nvcc` (`nvidia/cuda:12.4.0-devel-ubuntu22.04`) across `sm_80`, `sm_90`, and PTX `compute_90` (`.github/workflows/cuda-compile.yml`).

## License

MIT. Inspired by the SPEAR / SpearVM / XENO lineage (clean-room implementation, zero `MITNC-1.0` code copied).
