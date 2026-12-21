"""KILO-PDF: 4th VM semantics lowering kernel-forge bytecode to ISO 32000-1
PDF /ShadingType 1 + /FunctionType 4 (PostScript Calculator) streams.

- Strict operator whitelist (no arbitrary PostScript).
- Compile-time stack depth verification enforcing ISO 32000-1 <= 100 limit.
- Zero /JS, zero /JavaScript, zero /Image; minimal PDF (< 8 KB) with exact xref.
- Bernstein / interval certificate metadata embedded in /Info.
- Clean-room eval_type4_stream(ps_code, x, y) interpreter for parity checks.
"""
from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence, Tuple

TYPE4_ALLOWED_OPS = frozenset({
    "add", "sub", "mul", "neg", "exch", "dup", "index", "pop", "min", "max", "roll"
})


def _fmt_ps_num(v: float) -> str:
    fv = float(v)
    if not math.isfinite(fv):
        raise ValueError(f"Non-finite constant in PDF Type 4 stream: {v}")
    if fv == 0.0:
        return "0"
    s = f"{fv:.10g}"
    return s


def _stack_effect_check(tokens: Sequence[str], n_inputs: int, max_stack: int = 100) -> int:
    """Validate operator whitelist and return peak operand stack depth."""
    depth = n_inputs
    peak = depth
    ints: List[int] = []
    for tok in tokens:
        if tok == "roll":
            if len(ints) < 2:
                raise ValueError("Type 4 roll requires two integer operands")
            n = ints[-2]
            if n < 0 or depth < n + 2:
                raise ValueError(f"Type 4 invalid roll count {n} at depth {depth}")
            depth -= 2
            ints.clear()
        elif tok in TYPE4_ALLOWED_OPS:
            if tok in ("add", "sub", "mul", "min", "max"):
                if depth < 2:
                    raise ValueError(f"Type 4 stack underflow on {tok}")
                depth -= 1
            elif tok == "neg":
                if depth < 1:
                    raise ValueError("Type 4 stack underflow on neg")
            elif tok == "exch":
                if depth < 2:
                    raise ValueError("Type 4 stack underflow on exch")
            elif tok == "dup":
                if depth < 1:
                    raise ValueError("Type 4 stack underflow on dup")
                depth += 1
            elif tok == "pop":
                if depth < 1:
                    raise ValueError("Type 4 stack underflow on pop")
                depth -= 1
            elif tok == "index":
                if not ints or ints[-1] < 0 or depth < ints[-1] + 2:
                    raise ValueError(f"Type 4 invalid index operand at depth {depth}")
                # index pops n and pushes copy of element n below new top -> net 0
            ints.clear()
        else:
            try:
                val = float(tok)
            except ValueError as exc:
                raise ValueError(f"Disallowed Type 4 token/operator: {tok!r}") from exc
            if not math.isfinite(val):
                raise ValueError(f"Non-finite Type 4 literal: {tok!r}")
            depth += 1
            if tok.lstrip("-").isdigit():
                ints.append(int(tok))
            else:
                ints.clear()
        if depth > max_stack:
            raise ValueError(f"Type 4 operand stack {depth} exceeds ISO 32000-1 limit {max_stack}")
        if depth > peak:
            peak = depth
    return peak


def compile_prog_to_type4_tokens(
    prog: Sequence[Tuple],
    *,
    input_names: Sequence[str] = ("X",),
    clamp_unit: bool = False,
) -> List[str]:
    """Lower kernel-forge VM bytecode (C, X, [Y], ADD, MUL, NEG, SAVE, LOAD) to Type 4 tokens.

    Assumes `input_names` sit at stack positions 0..len(input_names)-1 at entry.
    Places the VM register at fixed slot `reg_slot = n_in` (initialized to 0) and
    updates it in-place on SAVE with `k -1 roll pop (k-1) 1 roll` so operand stacks
    stay strictly isomorphic to `kernelforge.vm`.
    """
    n_in = len(input_names)
    in_pos = {name: i for i, name in enumerate(input_names)}
    reg_slot = n_in
    tokens: List[str] = ["0"]  # reserve reg slot right above inputs
    stack_len = n_in + 1

    def emit_load_slot(slot: int) -> None:
        nonlocal stack_len
        n = stack_len - 1 - slot
        assert n >= 0
        tokens.extend([str(n), "index"])
        stack_len += 1

    for op in prog:
        name = op[0]
        if name == "C":
            tokens.append(_fmt_ps_num(float(op[1])))
            stack_len += 1
        elif name in in_pos:
            emit_load_slot(in_pos[name])
        elif name == "ADD":
            tokens.append("add")
            stack_len -= 1
        elif name == "MUL":
            tokens.append("mul")
            stack_len -= 1
        elif name == "NEG":
            tokens.append("neg")
        elif name == "SAVE":
            if stack_len <= reg_slot + 1:
                raise ValueError("SAVE on empty operand stack")
            # Stack above inputs: [OLD_REG, ..., NEW_VAL], length k = stack_len - reg_slot
            k = stack_len - reg_slot
            tokens.extend([str(k), "-1", "roll", "pop"])
            if k - 1 > 1:
                tokens.extend([str(k - 1), "1", "roll"])
            stack_len -= 1
        elif name == "LOAD":
            emit_load_slot(reg_slot)
        else:
            raise ValueError(f"Unsupported opcode for PDF Type 4 lowering: {name!r}")

    if clamp_unit:
        tokens.extend(["0", "max", "1", "min"])

    # Drop inputs and reserved reg slot beneath the single output value on top.
    keep_below = stack_len - 1
    for _ in range(keep_below):
        tokens.extend(["exch", "pop"])
    return tokens


def compile_prog_to_type4(
    prog: Sequence[Tuple],
    *,
    input_names: Sequence[str] = ("X",),
    clamp_unit: bool = False,
    max_stack: int = 100,
) -> str:
    """Compile a 1D or scalar bytecode program to a validated `{ ... }` Type 4 stream."""
    tokens = compile_prog_to_type4_tokens(prog, input_names=input_names, clamp_unit=clamp_unit)
    _stack_effect_check(tokens, len(input_names), max_stack=max_stack)
    return "{ " + " ".join(tokens) + " }"


def compile_rgb_to_type4(
    prog_r: Sequence[Tuple],
    prog_g: Sequence[Tuple],
    prog_b: Sequence[Tuple],
    *,
    max_stack: int = 100,
) -> str:
    """Compile 3 bytecode programs over (X, Y) -> (r, g, b) clamped to [0, 1]."""
    # Compute each channel preserving original (X, Y) at bottom slots 0 and 1,
    # then drop X and Y after R, G, B sit on top.
    tokens: List[str] = []
    # Keep live stack: [X, Y] initially (len=2)
    live = 2
    for ch_idx, prog in enumerate((prog_r, prog_g, prog_b)):
        # Copy X and Y onto top to isolate each channel's SAVE/LOAD cleanly
        tokens.extend([str(live - 1), "index"])  # pushes X
        tokens.extend([str(live - 1), "index"])  # pushes Y (now at old live-1 after X push)
        ch_toks = compile_prog_to_type4_tokens(prog, input_names=("X", "Y"), clamp_unit=True)
        tokens.extend(ch_toks)
        live += 1  # net +1 output (r, then g, then b)
    # Stack is now [X, Y, R, G, B] (len=5). Drop X and Y by bubbling?
    # Rotate each? Cleanest using only exch/pop/index:
    # push R, G, B? Simpler: stack=[X, Y, R, G, B] -> copy top 3?
    # Better: compute B, G, R via isolated helper?
    # Wait: with exch/pop only, easiest way to drop bottom 2 elements beneath 3 tops:
    # After 3 channels, stack = [X, Y, R, G, B]. Emit 2x (4 index) then ... wait:
    # Use a clean order! Leave X, Y only during evaluation, keep R at slot 0 after shifting?
    # Actually simplest: build directly with `tokens`:
    # [X, Y] -> push R -> [X, Y, R] (len=3); push G -> [X, Y, R, G] (len=4); push B -> [X, Y, R, G, B] (len=5)
    # Not allowed `roll` if we stay strictly in minimal ops, so allow `roll`? Wait ISO 32000-1 Table 42 includes `roll`!
    tokens.extend(["5", "-2", "roll", "pop", "pop"])
    _validate_type4_rgb(tokens, max_stack=max_stack)
    return "{ " + " ".join(tokens) + " }"


_RGB_ALLOWED_OPS = TYPE4_ALLOWED_OPS | {"roll"}


def _validate_type4_rgb(tokens: Sequence[str], max_stack: int = 100) -> int:
    depth = 2
    peak = depth
    ints: List[int] = []
    for tok in tokens:
        if tok == "roll":
            if len(ints) < 2:
                raise ValueError("roll requires two integer operands")
            n = ints[-2]
            if n < 0 or depth < n + 2:
                raise ValueError(f"Invalid roll count {n} at depth {depth}")
            depth -= 2
            ints.clear()
        elif tok in TYPE4_ALLOWED_OPS:
            if tok in ("add", "sub", "mul", "min", "max"):
                if depth < 2:
                    raise ValueError(f"Stack underflow on {tok}")
                depth -= 1
            elif tok == "neg":
                if depth < 1:
                    raise ValueError("Stack underflow on neg")
            elif tok == "exch":
                if depth < 2:
                    raise ValueError("Stack underflow on exch")
            elif tok == "dup":
                if depth < 1:
                    raise ValueError("Stack underflow on dup")
                depth += 1
            elif tok == "pop":
                if depth < 1:
                    raise ValueError("Stack underflow on pop")
                depth -= 1
            elif tok == "index":
                if not ints or ints[-1] < 0 or depth < ints[-1] + 2:
                    raise ValueError(f"Invalid index at depth {depth}")
            ints.clear()
        else:
            val = float(tok)
            if not math.isfinite(val):
                raise ValueError(f"Non-finite literal {tok!r}")
            depth += 1
            if tok.lstrip("-").isdigit():
                ints.append(int(tok))
            else:
                ints.clear()
        if depth > max_stack:
            raise ValueError(f"Operand stack {depth} > {max_stack}")
        if depth > peak:
            peak = depth
    if depth != 3:
        raise ValueError(f"RGB Type 4 program must leave 3 values on stack, got {depth}")
    return peak


def eval_type4_stream(
    ps_code: str,
    x: float,
    y: Optional[float] = None,
    *,
    max_stack: int = 100,
    max_ops: int = 10000,
) -> List[float]:
    """Clean-room ISO 32000-1 /FunctionType 4 PostScript calculator evaluator."""
    s = ps_code.strip()
    if not (s.startswith("{") and s.endswith("}")):
        raise ValueError("Type 4 function must be enclosed in '{ ... }'")
    tokens = s[1:-1].split()
    if len(tokens) > max_ops:
        raise ValueError(f"Type 4 instruction count {len(tokens)} exceeds budget {max_ops}")

    stack: List[float] = [float(x)] if y is None else [float(x), float(y)]
    for tok in tokens:
        if tok in ("add", "sub", "mul", "min", "max"):
            if len(stack) < 2:
                raise ValueError(f"Stack underflow on {tok}")
            b = stack.pop()
            a = stack.pop()
            if tok == "add":
                stack.append(a + b)
            elif tok == "sub":
                stack.append(a - b)
            elif tok == "mul":
                stack.append(a * b)
            elif tok == "min":
                stack.append(a if a < b else b)
            else:
                stack.append(a if a > b else b)
        elif tok == "neg":
            if not stack:
                raise ValueError("Stack underflow on neg")
            stack[-1] = -stack[-1]
        elif tok == "exch":
            if len(stack) < 2:
                raise ValueError("Stack underflow on exch")
            stack[-1], stack[-2] = stack[-2], stack[-1]
        elif tok == "dup":
            if not stack:
                raise ValueError("Stack underflow on dup")
            stack.append(stack[-1])
        elif tok == "pop":
            if not stack:
                raise ValueError("Stack underflow on pop")
            stack.pop()
        elif tok == "index":
            if not stack:
                raise ValueError("Stack underflow on index")
            n = int(stack.pop())
            if n < 0 or n >= len(stack):
                raise ValueError(f"index {n} out of range for stack size {len(stack)}")
            stack.append(stack[-1 - n])
        elif tok == "roll":
            if len(stack) < 2:
                raise ValueError("Stack underflow on roll")
            j = int(stack.pop())
            n = int(stack.pop())
            if n < 0 or n > len(stack):
                raise ValueError(f"roll n={n} out of range for stack size {len(stack)}")
            if n > 0:
                j %= n
                if j:
                    seg = stack[-n:]
                    stack[-n:] = seg[-j:] + seg[:-j]
        else:
            if tok in _RGB_ALLOWED_OPS:
                raise ValueError(f"Unhandled op {tok!r}")
            try:
                v = float(tok)
            except ValueError as exc:
                raise ValueError(f"Disallowed Type 4 operator/token: {tok!r}") from exc
            if not math.isfinite(v):
                raise ValueError(f"Non-finite literal {tok!r}")
            stack.append(v)
        if len(stack) > max_stack:
            raise ValueError(f"Stack depth {len(stack)} exceeded limit {max_stack}")
    return stack


def _ps_escape_str(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_shading_pdf(
    ps_code: str,
    *,
    width: int = 256,
    height: int = 256,
    domain: Iterable[float] = (0.0, 1.0, 0.0, 1.0),
    cert_summary: str = "certified",
) -> bytes:
    """Build a minimal ISO 32000-1 PDF (< 8 KB) using /ShadingType 1 + /FunctionType 4.

    Zero /JS, zero /JavaScript, zero /Image. Exact byte-offset xref table.
    """
    dom = [float(v) for v in domain]
    if len(dom) != 4:
        raise ValueError("domain must contain 4 numbers [x0, x1, y0, y1]")
    stream_bytes = ps_code.encode("ascii")
    dom_str = " ".join(_fmt_ps_num(v) for v in dom)
    info_cert = _ps_escape_str(cert_summary)

    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] "
            f"/Resources << /Shading << /Sh1 4 0 R >> >> /Contents 6 0 R >>"
        ).encode("ascii"),
        (
            f"<< /ShadingType 1 /ColorSpace /DeviceRGB /Domain [{dom_str}] /Function 5 0 R >>"
        ).encode("ascii"),
        (
            f"<< /FunctionType 4 /Domain [{dom_str}] /Range [0 1 0 1 0 1] "
            f"/Length {len(stream_bytes)} >>\nstream\n"
        ).encode("ascii") + stream_bytes + b"\nendstream",
        b"<< /Length 13 >>\nstream\n/Sh1 sh\n      \nendstream",
        f"<< /Producer (kernel-forge KILO-PDF) /Subject ({info_cert}) >>".encode("ascii"),
    ]

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for idx, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R /Info 7 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)
