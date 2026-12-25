#!/usr/bin/env python3
"""Deterministic CI benchmark suite for kernel-forge (S1 Bernstein + KILO-PDF + C99)."""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kernelforge.bernstein import certify_series
from kernelforge.c99_se3_export import render_vaektor_s1_header
from kernelforge.minimax import chebyshev
from kernelforge.se3_cert import (
    certify_vaektor_small_angle_suite,
    check_so3_pdf_parity,
    emit_so3_kilo_pdf,
)


def bench_c99_throughput(n_evals: int = 20_000_000) -> dict:
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc:
        return {"skipped": True}
    header, digest = render_vaektor_s1_header()
    driver = r"""
#include <stdio.h>
#include <time.h>
#include "vaektor_s1_cert.h"
static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
int main(void) {
    const int N = %d;
    volatile double sink = 0.0;
    double acc = 0.0;
    double t0 = now_s();
    for (int i = 0; i < N; i++) {
        double t = 0.5 * (double)(i & 1023) / 1023.0;
        acc += kf_s1_sinc_half_05(t) + kf_s1_se3_B_05(t) + kf_s1_se3_C_05(t) + kf_s1_inv_j_coef_05(t);
    }
    double dt = now_s() - t0;
    sink = acc;
    (void)sink;
    double mevals = (double)N * 4.0 / dt / 1e6;
    printf("{\"evals\":%%d,\"elapsed_s\":%%.6f,\"mevals_per_s\":%%.2f}\n", N * 4, dt, mevals);
    return 0;
}
""" % (n_evals // 4)
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "vaektor_s1_cert.h").write_text(header, encoding="utf-8")
        src = Path(td) / "bench.c"
        exe = Path(td) / "bench"
        src.write_text(driver, encoding="utf-8")
        subprocess.run(
            [cc, "-std=c99", "-O3", "-D_POSIX_C_SOURCE=199309L", "-Wall", "-Wextra", "-Werror", "-I", td, str(src), "-lm", "-o", str(exe)],
            check=True,
        )
        out = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout.strip()
    data = json.loads(out)
    data["header_sha256"] = digest
    return data


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="Write JSON report to path")
    ap.add_argument("--markdown", help="Write Markdown table to path")
    args = ap.parse_args()

    t0 = time.perf_counter()
    s1_suite = certify_vaektor_small_angle_suite()
    s1_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    pdf_bytes, _ = emit_so3_kilo_pdf()
    pdf_ms = (time.perf_counter() - t1) * 1000.0
    max_err, psnr = check_so3_pdf_parity(64)

    t2 = time.perf_counter()
    import math
    import numpy as np
    p_erf = chebyshev(lambda xs: np.array([math.erf(float(v)) for v in xs]), 0.0, 2.0, 14)
    b_erf_res = certify_series("erf", p_erf, Fraction(0), Fraction(2))
    b_erf = float(b_erf_res[0] if isinstance(b_erf_res, tuple) else b_erf_res)
    erf_ms = (time.perf_counter() - t2) * 1000.0

    c99_res = bench_c99_throughput()

    report = {
        "repo": "kernel-forge",
        "arch": platform.machine(),
        "s1_cert_ms": round(s1_ms, 2),
        "s1_bounds": {k: float(v.total_bound) for k, v in sorted(s1_suite.items())},
        "kilo_pdf_bytes": len(pdf_bytes),
        "kilo_pdf_ms": round(pdf_ms, 2),
        "kilo_pdf_64x64_max_err": max_err,
        "kilo_pdf_64x64_psnr_db": "inf" if math.isinf(psnr) else round(psnr, 2),
        "erf_deg14_bernstein_bound": b_erf,
        "erf_deg14_ms": round(erf_ms, 2),
        "c99_s1_bench": c99_res,
    }

    md = "\n".join([
        "### `kernel-forge` CI Benchmark",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| S1 SE(3) 8-cert Bernstein suite | `{report['s1_cert_ms']:.2f} ms` |",
        f"| `erf` [0,2] deg 14 Bernstein bound | `{report['erf_deg14_bernstein_bound']:.3e}` (`{report['erf_deg14_ms']:.2f} ms`) |",
        f"| SO(3) KILO-PDF size | `{report['kilo_pdf_bytes']} B` (`{report['kilo_pdf_ms']:.2f} ms`) |",
        f"| SO(3) KILO-PDF 64×64 max_err / PSNR | `{report['kilo_pdf_64x64_max_err']}` / `{report['kilo_pdf_64x64_psnr_db']} dB` |",
        f"| C99 S1 Horner throughput | `{c99_res.get('mevals_per_s', 'skip')} M evals/s` |",
    ]) + "\n"

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.markdown:
        Path(args.markdown).parent.mkdir(parents=True, exist_ok=True)
        Path(args.markdown).write_text(md, encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
