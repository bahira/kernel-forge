#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== DGX Spark CUDA Bench: KERNELFORGE-LEAN4-TO-SASS ==="
echo "Host: $(uname -m) | $(uname -sr)"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader
    CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '. ')
else
    CC=""
fi
nvcc --version | head -n4

CU="/tmp/kf_cert_xib4_gelu.cu"
LEAN="/tmp/kf_cert_xib4_gelu.lean"
BIN="/tmp/kf_cert_xib4_gelu"

python3 -m kernelforge.cuda_export --out "$CU" --lean-out "$LEAN"

if nvcc -O3 -std=c++17 -arch=native -Xcompiler -Wall,-Wextra "$CU" -o "$BIN" 2>/dev/null; then
    echo "Compiled with -arch=native"
elif [ -n "$CC" ] && nvcc -O3 -std=c++17 -arch="sm_${CC}" -Xcompiler -Wall,-Wextra "$CU" -o "$BIN" 2>/dev/null; then
    echo "Compiled with -arch=sm_${CC}"
else
    echo "Fallback: compiling with PTX compute_90 forward-compat"
    nvcc -O3 -std=c++17 -gencode arch=compute_90,code=compute_90 -Xcompiler -Wall,-Wextra "$CU" -o "$BIN"
fi
"$BIN"
