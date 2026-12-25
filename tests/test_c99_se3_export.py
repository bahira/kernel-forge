"""Tests for kernelforge.c99_se3_export (S1 -> Vaektor C99 header synergy)."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from kernelforge.c99_se3_export import render_vaektor_s1_header


def test_c99_se3_header_deterministic():
    h1, d1 = render_vaektor_s1_header()
    h2, d2 = render_vaektor_s1_header()
    assert d1 == d2
    assert h1 == h2
    assert len(d1) == 64
    assert "kf_s1_sinc_half_05" in h1
    assert "kf_s1_se3_B_05" in h1
    assert "kf_s1_se3_C_05" in h1
    assert "kf_s1_inv_j_coef_05" in h1


def test_c99_se3_header_compiles_and_satisfies_bounds():
    cc = shutil.which("gcc") or shutil.which("cc")
    assert cc is not None
    header, _ = render_vaektor_s1_header()
    driver = r"""
#include <math.h>
#include <stdio.h>
#include "vaektor_s1_cert.h"

int main(void) {
    const int N = 100000;
    int viol = 0;
    double max_sinc = 0.0, max_b = 0.0, max_c = 0.0, max_invj = 0.0;
    for (int i = 1; i <= N; i++) {
        double t = 0.5 * (double)i / (double)N;
        double e_sinc = fabs(kf_s1_sinc_half_05(t) - sin(0.5 * t) / (0.5 * t));
        double e_b    = fabs(kf_s1_se3_B_05(t) - (1.0 - cos(t)) / (t * t));
        double e_c    = fabs(kf_s1_se3_C_05(t) - (t - sin(t)) / (t * t * t));
        double invj_ref = (1.0 - 0.5 * t * cos(0.5 * t) / sin(0.5 * t)) / (t * t);
        double e_invj = fabs(kf_s1_inv_j_coef_05(t) - invj_ref);
        if (t >= 1e-3) {
            if (e_sinc > max_sinc) max_sinc = e_sinc;
            if (e_b > max_b) max_b = e_b;
            if (e_c > max_c) max_c = e_c;
            if (e_invj > max_invj) max_invj = e_invj;
            if (e_sinc > KF_S1_SINC_HALF_05_BOUND + 1e-12) viol++;
            if (e_b > KF_S1_SE3_B_05_BOUND + 1e-10) viol++;
            if (e_c > KF_S1_SE3_C_05_BOUND + 1e-9) viol++;
            if (e_invj > KF_S1_INV_J_COEF_05_BOUND + 1e-8) viol++;
        }
    }
    printf("viol=%d max_sinc=%.3e max_b=%.3e max_c=%.3e max_invj=%.3e\n",
           viol, max_sinc, max_b, max_c, max_invj);
    return viol == 0 ? 0 : 1;
}
"""
    with tempfile.TemporaryDirectory() as td:
        hdr = Path(td) / "vaektor_s1_cert.h"
        src = Path(td) / "verify.c"
        exe = Path(td) / "verify"
        hdr.write_text(header, encoding="utf-8")
        src.write_text(driver, encoding="utf-8")
        subprocess.run(
            [cc, "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", "-I", td, str(src), "-lm", "-o", str(exe)],
            check=True,
        )
        res = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
        assert "viol=0" in res.stdout
