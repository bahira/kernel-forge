"""kernel-forge: certified minimax kernels in a bytecode VM."""
from __future__ import annotations

import importlib

_SUBMODULES = frozenset({
    "audit",
    "bernstein",
    "cuda_export",
    "exact",
    "expr",
    "interval",
    "lean4_export",
    "minimax",
    "pdf_shading",
    "vm",
})

_ATTR_EXPORTS = {
    "emit_bernstein_lean4": ("lean4_export", "emit_bernstein_lean4"),
    "emit_cuda_certified": ("cuda_export", "emit_cuda_certified"),
    "verify_certificate_integrity": ("lean4_export", "verify_certificate_integrity"),
}

__all__ = [
    "audit",
    "bernstein",
    "cuda_export",
    "emit_bernstein_lean4",
    "emit_cuda_certified",
    "exact",
    "expr",
    "interval",
    "lean4_export",
    "minimax",
    "pdf_shading",
    "verify_certificate_integrity",
    "vm",
]


def __getattr__(name: str):
    if name in _SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    if name in _ATTR_EXPORTS:
        sub_name, attr_name = _ATTR_EXPORTS[name]
        mod = importlib.import_module(f".{sub_name}", __name__)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
