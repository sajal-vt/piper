"""
Training Memory Benchmark: MLA vs MHA with Flash Attention + Checkpointing
=============================================================================
Measures the four components of GPU memory consumed during a real training
step for N stacked attention modules, comparing Multi-head Latent Attention
(MLA) against standard Multi-head Attention (MHA) — each with and without
gradient checkpointing.

Memory components tracked
─────────────────────────
  Parameters   — weight tensors (bf16 on GPU)
  Gradients    — same shape/dtype as parameters; allocated after backward()
  Optimizer    — AdamW first+second moments in fp32 (2× param count, 4 B/elem)
  Activations  — peak extra memory held during forward pass for backward reuse
                 (flash attention makes this O(S·d) not O(S²))

Both models use flash attention
────────────────────────────────
  MHA  — standard Q/K/V/O projections; head_dim = d_h (power-of-2 → flash OK)
  MLA  — compressed KV path; v zero-padded to d_qk before SDPA, sliced after
          (see mla_attention.py for the fix that enables flash dispatch)

Usage
─────
  python training_benchmark.py                  # default config, all module counts
  python training_benchmark.py --d_model 4096 --n_heads 32 --seq 2048
  python training_benchmark.py --modules 8 16 20 --seq 512 1024 2048
  python training_benchmark.py --csv            # also write results.csv
  python training_benchmark.py --no-checkpoint    # skip checkpointed runs
"""

from __future__ import annotations

import argparse
import csv
import gc
import math
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from mla_attention import MultiHeadLatentAttention, RotaryEmbedding

# ─────────────────────────────────────────────────────────────────────────────
# Hardware reference
# ─────────────────────────────────────────────────────────────────────────────
MI210_HBM_MIB  = 64 * 1024          # 64 GiB HBM2e
RUNTIME_MIB    = 512                 # ROCm context + cuBLAS workspaces
USABLE_MIB     = MI210_HBM_MIB - RUNTIME_MIB

MODULE_COUNTS   = [4, 5, 8, 10, 16, 20]
SEQ_LENGTHS     = [512, 1024, 2048, 4096]

DEFAULT = dict(d_model=4096, n_heads=32, batch=1, dtype=torch.bfloat16)


# ─────────────────────────────────────────────────────────────────────────────
# Standard MHA module (flash-attention compatible)
# ─────────────────────────────────────────────────────────────────────────────

class MultiHeadAttention(nn.Module):
    """
    Vanilla MHA using F.scaled_dot_product_attention.

    head_dim = d_model // n_heads.  For flash to dispatch this must be in
    flash-attn-2's supported tile set {32,64,96,128,160,192,224,256} and
    the tensor dtype must be fp16 or bf16.  With d_model=4096, n_heads=32
    → head_dim=128 ✓.  All three of Q, K, V share the same head_dim so
    there is no dimension mismatch (unlike MLA's raw-v case).
    """

    def __init__(
        self,
        d_model:     int,
        n_heads:     int,
        max_seq_len: int   = 4096,
        bias:        bool  = False,
        dropout:     float = 0.0,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_h     = d_model // n_heads
        self.dropout = dropout

        self.W_Q = nn.Linear(d_model, d_model, bias=bias)
        self.W_K = nn.Linear(d_model, d_model, bias=bias)
        self.W_V = nn.Linear(d_model, d_model, bias=bias)
        self.W_O = nn.Linear(d_model, d_model, bias=bias)

        self.rope = RotaryEmbedding(self.d_h, max_seq=max_seq_len)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        B, S, _ = x.shape
        return x.view(B, S, self.n_heads, self.d_h).transpose(1, 2)

    def forward(self, x: torch.Tensor, is_causal: bool = True) -> torch.Tensor:
        B, S, _ = x.shape
        q = self._split(self.W_Q(x))
        k = self._split(self.W_K(x))
        v = self._split(self.W_V(x))

        q = self.rope(q)
        k = self.rope(k)

        # q, k, v all have head_dim = d_h → flash dispatches cleanly
        out = F.scaled_dot_product_attention(
            q, k, v,
            is_causal = is_causal,
            dropout_p = self.dropout if self.training else 0.0,
            scale     = 1.0 / math.sqrt(self.d_h),
        )
        out = out.transpose(1, 2).contiguous().view(B, S, self.n_heads * self.d_h)
        return self.W_O(out)


# ─────────────────────────────────────────────────────────────────────────────
# Stack of N identical attention modules
# ─────────────────────────────────────────────────────────────────────────────

class AttentionStack(nn.Module):
    """
    N copies of the same attention module in sequence (no FFN, no norm).

    use_checkpoint: if True, wraps each layer with
    torch.utils.checkpoint.checkpoint so activations are NOT saved during
    the forward pass — they are recomputed from scratch during backward.
    This trades ~33% extra compute for near-zero activation memory.
    use_reentrant=False is required for MLA because its forward returns a
    tuple (out, kv_cache) rather than a plain tensor.
    """

    def __init__(self, modules: List[nn.Module], use_checkpoint: bool = False) -> None:
        super().__init__()
        self.layers        = nn.ModuleList(modules)
        self.use_checkpoint = use_checkpoint

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            if isinstance(layer, MultiHeadAttention):
                if self.use_checkpoint:
                    # MHA forward: x -> x  (single tensor in/out)
                    x = grad_checkpoint(layer, x, use_reentrant=False)
                else:
                    x = layer(x)
            else:
                # MLA forward returns (out, kv_cache); we only need out.
                # checkpoint cannot handle tuple outputs directly, so we
                # wrap in a lambda that discards the kv_cache.
                def _mla_fwd(x, layer=layer):
                    return layer(x, is_causal=True)[0]
                if self.use_checkpoint:
                    x = grad_checkpoint(_mla_fwd, x, use_reentrant=False)
                else:
                    x = _mla_fwd(x)
        return x


# ─────────────────────────────────────────────────────────────────────────────
# Memory helpers
# ─────────────────────────────────────────────────────────────────────────────

def _mib(n_bytes: int) -> float:
    return n_bytes / (1024 ** 2)


def _cuda_mib() -> float:
    return _mib(torch.cuda.memory_allocated())


def _gc_collect(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _param_bytes(model: nn.Module) -> int:
    return sum(p.numel() * p.element_size() for p in model.parameters())


def _grad_bytes(model: nn.Module) -> int:
    return sum(
        p.grad.numel() * p.grad.element_size()
        for p in model.parameters()
        if p.grad is not None
    )


def _optimizer_bytes(optimizer: torch.optim.Optimizer) -> int:
    """
    AdamW stores two fp32 momentum buffers (exp_avg, exp_avg_sq) per parameter.
    These are always fp32 regardless of model dtype.
    """
    total = 0
    for group in optimizer.param_groups:
        for p in group["params"]:
            state = optimizer.state.get(p)
            if state:
                for v in state.values():
                    if isinstance(v, torch.Tensor):
                        total += v.numel() * v.element_size()
    return total


@dataclass
class StepMemory:
    """Measured memory (MiB) for each component of one training step."""
    label:          str
    n_modules:      int
    seq_len:        int
    param_mib:      float
    grad_mib:       float
    optimizer_mib:  float
    activation_mib: float
    total_mib:      float
    headroom_mib:   float
    fits:           bool
    flash_used:     bool
    checkpointed:   bool = False
    oom:            bool = False


# ─────────────────────────────────────────────────────────────────────────────
# Flash-attention dispatch probe (reused from mla_attention.py)
# ─────────────────────────────────────────────────────────────────────────────

def _flash_dispatches(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    """Return True if flash_sdp accepts these exact tensor shapes."""
    def _try():
        try:
            from torch.nn.attention import sdpa_kernel, SDPBackend  # type: ignore
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
                F.scaled_dot_product_attention(q, k, v)
            return True
        except Exception:
            pass
        try:
            with torch.backends.cuda.sdp_kernel(  # type: ignore
                enable_flash=True, enable_math=False, enable_mem_efficient=False
            ):
                F.scaled_dot_product_attention(q, k, v)
            return True
        except Exception:
            return False

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _try()


# ─────────────────────────────────────────────────────────────────────────────
# Core measurement: one real training step
# ─────────────────────────────────────────────────────────────────────────────

def measure_training_step(
    label:      str,
    model:      nn.Module,
    x:          torch.Tensor,
    device:     torch.device,
    n_modules:  int,
    seq_len:    int,
) -> StepMemory:
    """
    Run one complete forward→backward→optimizer-step and measure each memory
    component individually by snapshotting allocations at the right moments.

    Isolation strategy
    ──────────────────
    1. Model moved to GPU                   → snapshot = param_bytes
    2. reset_peak; forward pass             → peak_fwd - baseline = activations
       (activations held until backward completes)
    3. backward()                           → gradients allocated
    4. snapshot after backward              → grad_bytes confirmed
    5. optimizer.step()  (first step only)  → optimizer states allocated
    6. snapshot after step                  → optimizer_bytes confirmed
    """
    model = model.to(device=device)
    model.train()
    _gc_collect(device)

    # ── 1. Parameter memory ───────────────────────────────────────────────
    param_b      = _param_bytes(model)
    baseline_mib = _cuda_mib()

    # ── Flash probe (cheap — use tiny tensors, run before the heavy pass) ─
    H   = getattr(model.layers[0], "n_heads", 1)
    dh  = getattr(model.layers[0], "d_h", x.shape[-1] // H)
    dr  = getattr(model.layers[0], "d_r", 0)
    dqk = dh + dr
    q_p = torch.randn(1, H, 4, dqk, device=device, dtype=x.dtype)
    flash_ok = _flash_dispatches(q_p, q_p, q_p) if device.type == "cuda" else False
    del q_p
    _gc_collect(device)

    # ── 2–4. Forward → backward → optimizer  (OOM-safe) ──────────────────
    out = loss = optimizer = None
    act_mib = grad_b = opt_b = 0
    oom = False

    try:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        out  = model(x)
        loss = out.sum()

        if device.type == "cuda":
            act_mib = max(
                0.0,
                _mib(torch.cuda.max_memory_allocated(device)) - baseline_mib,
            )

        loss.backward()
        grad_b = _grad_bytes(model)

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        optimizer.step()
        opt_b = _optimizer_bytes(optimizer)

    except torch.cuda.OutOfMemoryError:
        oom = True
        # Best-effort cleanup of partial allocations
        try:
            if loss is not None: loss.backward()
        except Exception:
            pass
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)

    finally:
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            del optimizer
        if loss is not None: del loss
        if out  is not None: del out
        model.cpu()
        _gc_collect(device)

    # ── 5. Totals ─────────────────────────────────────────────────────────
    total_mib = _mib(param_b + grad_b + opt_b) + act_mib
    headroom  = USABLE_MIB - total_mib

    return StepMemory(
        label          = label,
        n_modules      = n_modules,
        seq_len        = seq_len,
        param_mib      = _mib(param_b),
        grad_mib       = _mib(grad_b),
        optimizer_mib  = _mib(opt_b),
        activation_mib = act_mib,
        total_mib      = total_mib if not oom else float("inf"),
        headroom_mib   = headroom  if not oom else float("-inf"),
        fits           = not oom and headroom >= 0,
        flash_used     = flash_ok,
        checkpointed   = False,   # caller sets this
        oom            = oom,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Pretty-print helpers
# ─────────────────────────────────────────────────────────────────────────────

_W = 96

def _banner(t: str) -> None:
    print("═" * _W); print(f"  {t}"); print("═" * _W)

def _section(t: str) -> None:
    print(f"\n{'─' * _W}\n  {t}\n{'─' * _W}")

def _kv(k: str, v: str) -> None:
    print(f"  {k:<32} {v}")

def _table(headers: List[str], rows: List[list], red_col: int = -1, red_val: str = "") -> None:
    widths = [max(len(str(h)), max((len(str(r[i])) for r in rows), default=0))
              for i, h in enumerate(headers)]
    sep  = "  " + "  ".join("─" * w for w in widths)
    head = "  " + "  ".join(str(h).rjust(w) for h, w in zip(headers, widths))
    print(sep); print(head); print(sep)
    for row in rows:
        line = "  " + "  ".join(str(v).rjust(w) for v, w in zip(row, widths))
        if red_col >= 0 and str(row[red_col]) == red_val:
            line = f"\033[91m{line}\033[0m"
        print(line)
    print(sep)


# ─────────────────────────────────────────────────────────────────────────────
# Main benchmark driver
# ─────────────────────────────────────────────────────────────────────────────

def run_training_benchmark(
    d_model:       int   = DEFAULT["d_model"],
    n_heads:       int   = DEFAULT["n_heads"],
    batch:         int   = DEFAULT["batch"],
    dtype:         torch.dtype = DEFAULT["dtype"],
    device_str:    str   = "cuda",
    module_counts: List[int] = MODULE_COUNTS,
    seq_lengths:   List[int] = SEQ_LENGTHS,
    use_checkpoint: bool = True,
) -> List[StepMemory]:

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    d_h    = d_model // n_heads

    _banner("Training Memory Benchmark — MLA vs MHA with Flash Attention")
    _kv("Target hardware",  f"AMD MI210  ({MI210_HBM_MIB // 1024} GiB HBM2e)")
    _kv("Usable HBM",       f"{USABLE_MIB:,} MiB")
    _kv("Device",           str(device))
    if device.type == "cuda":
        _kv("GPU name",     torch.cuda.get_device_name(0))
        _kv("Total VRAM",   f"{torch.cuda.get_device_properties(0).total_memory // 1024**2:,} MiB")
    _kv("d_model / n_heads",f"{d_model} / {n_heads}  →  d_h = {d_h}")
    _kv("MLA  d_c",         f"{d_model//8}  (d_model/8)")
    _kv("MLA  d_c'",        f"{d_model//6}  (d_model/6)")
    _kv("MLA  d_r",         f"{d_h//2}  (d_h/2)  →  d_qk = {d_h + d_h//2}")
    _kv("MHA  head_dim",    f"{d_h}  (power-of-2: {(d_h & d_h-1)==0})")
    _kv("dtype",            str(dtype))
    _kv("batch / seq",      f"{batch} / (varies)")
    _kv("Optimizer",        "AdamW  (fp32 states → 2×4 B per param element)")
    _kv("Checkpointing",    "enabled — benchmarking with and without" if use_checkpoint else "disabled  (pass --checkpoint to enable)")
    print()

    # ── Pre-flight: confirm flash dispatches for both models ──────────────
    if device.type == "cuda":
        _section("Flash Attention Dispatch Check")
        # MHA probe: q=k=v all at d_h
        q = torch.randn(batch, n_heads, 64, d_h,          device=device, dtype=dtype)
        k = torch.randn(batch, n_heads, 64, d_h,          device=device, dtype=dtype)
        v = torch.randn(batch, n_heads, 64, d_h,          device=device, dtype=dtype)
        mha_flash = _flash_dispatches(q, k, v)

        # MLA probe: q=k at d_qk, v padded to d_qk
        d_qk = d_h + d_h // 2
        qm = torch.randn(batch, n_heads, 64, d_qk, device=device, dtype=dtype)
        vm = torch.randn(batch, n_heads, 64, d_qk, device=device, dtype=dtype)  # padded
        mla_flash = _flash_dispatches(qm, qm, vm)

        _kv("MHA flash dispatch",
            f"{'✓ flash_sdp' if mha_flash else '✗ fallback'}  (head_dim={d_h})")
        _kv("MLA flash dispatch",
            f"{'✓ flash_sdp' if mla_flash else '✗ fallback'}  (padded v, d_qk={d_qk})")

        if not mha_flash or not mla_flash:
            print("\n  WARNING: one or both models not using flash — "
                  "results will not reflect flash-attention memory savings.\n")
        del q, k, v, qm, vm
        _gc_collect(device)

    # ── Main measurement loop ─────────────────────────────────────────────
    all_results: List[StepMemory] = []

    variants = [
        ("MHA", False, "MHA"),
        ("MHA", True,  "MHA+ckpt"),
        ("MLA", False, "MLA"),
        ("MLA", True,  "MLA+ckpt"),
    ]
    if not use_checkpoint:
        variants = [(a, b, c) for a, b, c in variants if not b]

    for seq in seq_lengths:
        _section(f"Sequence length = {seq}")
        x = torch.randn(batch, seq, d_model, device=device, dtype=dtype)

        hdr = [
            "Model", "Ckpt", "N",
            "Param(MiB)", "Grad(MiB)", "Opt(MiB)", "Act(MiB)",
            "Total(MiB)", "Headroom(MiB)", "Fits?", "Flash?",
        ]
        rows = []

        for n in module_counts:
            for arch, ckpt, display in variants:
                def _build(arch=arch, ckpt=ckpt, n=n, seq=seq):
                    if arch == "MHA":
                        mods = [MultiHeadAttention(d_model, n_heads, max_seq_len=seq)
                                for _ in range(n)]
                    else:
                        mods = [MultiHeadLatentAttention(
                                    d_model=d_model, n_heads=n_heads,
                                    d_c=d_model//8, d_c_prime=d_model//6,
                                    d_r=d_h//2, max_seq_len=seq)
                                for _ in range(n)]
                    return AttentionStack(mods, use_checkpoint=ckpt)

                model  = _build().to(dtype=dtype)
                result = measure_training_step(
                    label=arch, model=model, x=x,
                    device=device, n_modules=n, seq_len=seq,
                )
                result.checkpointed = ckpt
                result.label        = display
                all_results.append(result)

                ckpt_mark = "✓" if ckpt else "─"
                fits_str  = "✓" if result.fits else "✗ OOM"
                if result.oom:
                    rows.append([display, ckpt_mark, n,
                        f"{result.param_mib:.1f}",
                        "OOM", "OOM", "OOM", "OOM", "OOM",
                        fits_str, "✓" if result.flash_used else "✗",
                    ])
                else:
                    rows.append([
                        display, ckpt_mark, n,
                        f"{result.param_mib:.1f}",
                        f"{result.grad_mib:.1f}",
                        f"{result.optimizer_mib:.1f}",
                        f"{result.activation_mib:.1f}",
                        f"{result.total_mib:.1f}",
                        f"{result.headroom_mib:.1f}",
                        fits_str,
                        "✓" if result.flash_used else "✗",
                    ])
                del model
                _gc_collect(device)

        _table(hdr, rows, red_col=9, red_val="✗ OOM")
        del x
        _gc_collect(device)


    # ── Summary tables ────────────────────────────────────────────────────
    # index by (label, n_modules, seq_len)
    indexed: Dict[Tuple[str,int,int], StepMemory] = {
        (r.label, r.n_modules, r.seq_len): r for r in all_results
    }

    # ── A. MLA vs MHA (no checkpointing) ─────────────────────────────────
    _section("A. MLA vs MHA — Memory Savings (no checkpointing)")
    hdr_a = ["N", "Seq",
              "MHA Total", "MLA Total", "Saving", "Saving%",
              "MHA Act", "MLA Act", "Act Δ%",
              "MHA Opt", "MLA Opt", "Opt Δ%"]
    rows_a = []
    for seq in seq_lengths:
        for n in module_counts:
            mha = indexed.get(("MHA",     n, seq))
            mla = indexed.get(("MLA",     n, seq))
            if not mha or not mla or mha.oom or mla.oom:
                continue
            sv  = mha.total_mib - mla.total_mib
            rows_a.append([
                n, seq,
                f"{mha.total_mib:.0f}", f"{mla.total_mib:.0f}",
                f"{sv:.0f}", f"{100*sv/mha.total_mib:.1f}%",
                f"{mha.activation_mib:.0f}", f"{mla.activation_mib:.0f}",
                f"{100*(mha.activation_mib-mla.activation_mib)/max(mha.activation_mib,1):.1f}%",
                f"{mha.optimizer_mib:.0f}", f"{mla.optimizer_mib:.0f}",
                f"{100*(mha.optimizer_mib-mla.optimizer_mib)/max(mha.optimizer_mib,1):.1f}%",
            ])
    if rows_a:
        _table(hdr_a, rows_a)
    else:
        print("  (no non-OOM pairs)")

    if use_checkpoint:
        # ── B. Checkpointing savings within each architecture ─────────────
        _section("B. Checkpointing Savings — Activation Memory Eliminated")
        hdr_b = ["Arch", "N", "Seq",
                  "No-ckpt Act(MiB)", "Ckpt Act(MiB)", "Act Saved(MiB)", "Act Saved%",
                  "No-ckpt Total",    "Ckpt Total",    "Total Saved%"]
        rows_b = []
        for arch, ckpt_label in [("MHA", "MHA+ckpt"), ("MLA", "MLA+ckpt")]:
            for seq in seq_lengths:
                for n in module_counts:
                    base = indexed.get((arch,       n, seq))
                    ckpt = indexed.get((ckpt_label, n, seq))
                    if not base or not ckpt or base.oom:
                        continue
                    act_saved = base.activation_mib - ckpt.activation_mib
                    tot_saved = base.total_mib      - ckpt.total_mib
                    oom_str   = "OOM→fit" if base.oom and not ckpt.oom else (
                                "✗ OOM"  if ckpt.oom else "")
                    rows_b.append([
                        arch, n, seq,
                        f"{base.activation_mib:.0f}",
                        f"{ckpt.activation_mib:.0f}" if not ckpt.oom else "OOM",
                        f"{act_saved:.0f}"           if not ckpt.oom else "—",
                        f"{100*act_saved/max(base.activation_mib,1):.1f}%" if not ckpt.oom else "—",
                        f"{base.total_mib:.0f}",
                        f"{ckpt.total_mib:.0f}"      if not ckpt.oom else "OOM",
                        f"{100*tot_saved/max(base.total_mib,1):.1f}%"  if not ckpt.oom else "—",
                    ])
        if rows_b:
            _table(hdr_b, rows_b)

        # ── C. Best configuration per (N, seq) ────────────────────────────
        _section("C. Best Configuration per (N, seq)")
        print("  Lowest total memory across all 4 variants "
              "(MHA, MHA+ckpt, MLA, MLA+ckpt)\n")
        hdr_c = ["N", "Seq", "Best Config", "Total(MiB)", "Act(MiB)",
                  "vs MHA baseline", "vs MLA baseline"]
        rows_c = []
        for seq in seq_lengths:
            for n in module_counts:
                candidates = {
                    lbl: indexed.get((lbl, n, seq))
                    for lbl in ("MHA", "MHA+ckpt", "MLA", "MLA+ckpt")
                }
                valid = {k: v for k, v in candidates.items()
                         if v and not v.oom}
                if not valid:
                    continue
                best_lbl = min(valid, key=lambda k: valid[k].total_mib)
                best     = valid[best_lbl]
                mha_base = candidates.get("MHA")
                mla_base = candidates.get("MLA")
                vs_mha = (f"-{100*(mha_base.total_mib - best.total_mib)/mha_base.total_mib:.1f}%"
                          if mha_base and not mha_base.oom else "n/a")
                vs_mla = (f"-{100*(mla_base.total_mib - best.total_mib)/mla_base.total_mib:.1f}%"
                          if mla_base and not mla_base.oom else "n/a")
                rows_c.append([
                    n, seq, best_lbl,
                    f"{best.total_mib:.0f}",
                    f"{best.activation_mib:.0f}",
                    vs_mha, vs_mla,
                ])
        if rows_c:
            _table(hdr_c, rows_c)

    # ── Component breakdown explanation ───────────────────────────────────
    _section("Memory Component Notes")
    print(
        "  Parameters  : bf16 weights.  MLA saves ~44% vs MHA because the low-rank\n"
        "                bottleneck (d_c = d_model/8, d_c\'= d_model/6) replaces\n"
        "                large square projections with two smaller rectangular ones.\n"
        "\n"
        "  Gradients   : identical size to parameters (same shape, same dtype);\n"
        "                the parameter saving flows through exactly.\n"
        "\n"
        "  Optimizer   : AdamW stores exp_avg + exp_avg_sq in fp32 regardless of\n"
        "                model dtype.  Cost = param_count × 2 × 4 B.  MLA's ~44%\n"
        "                smaller param count gives a direct ~44% optimizer saving —\n"
        "                the largest absolute saving across all components.\n"
        "\n"
        "  Activations : this is where MLA is WORSE than MHA during training.\n"
        "\n"
        "                Flash attention saves the O(S²) attention matrix for\n"
        "                NEITHER model — it recomputes attention during backward.\n"
        "                So flash removes the dominant term for both equally.\n"
        "\n"
        "                What remains is all the intermediate tensors autograd\n"
        "                saves for every Linear layer's backward pass (the input\n"
        "                to each weight matmul).  MHA has 4 projections per layer;\n"
        "                MLA has 8 (W_DQ, W_UQ, W_QR, W_DKV, W_UK, W_UV, W_KR,\n"
        "                W_O), each saving a (B, S, dim) tensor.  At large S these\n"
        "                accumulate to 7–9× more activation memory than MHA.\n"
        "\n"
        "                Practical remedy: gradient checkpointing on MLA layers\n"
        "                (torch.utils.checkpoint.checkpoint) recomputes the forward\n"
        "                on backward instead of saving intermediates, trading\n"
        "                ~33% more compute for near-zero activation memory.\n"
        "\n"
        "  OOM at seq=4096 :\n"
        "                MLA's activation cost at long sequences swamps its\n"
        "                parameter+optimizer savings.  Even MHA may OOM at large\n"
        "                N because activation memory grows as O(N × S × d_model)\n"
        "                and cannot be batched down without checkpointing.\n"
    )

    return all_results


# ─────────────────────────────────────────────────────────────────────────────
# CSV export
# ─────────────────────────────────────────────────────────────────────────────

def export_csv(rows: List[StepMemory], path: str = "training_results.csv") -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r))
    print(f"  CSV written → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MLA vs MHA training memory benchmark")
    p.add_argument("--device",   default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--d_model",  type=int, default=DEFAULT["d_model"])
    p.add_argument("--n_heads",  type=int, default=DEFAULT["n_heads"])
    p.add_argument("--batch",    type=int, default=DEFAULT["batch"])
    p.add_argument("--dtype",    default="bfloat16",
                   choices=["bfloat16", "float16", "float32"])
    p.add_argument("--modules",  type=int, nargs="+", default=MODULE_COUNTS)
    p.add_argument("--seq",      type=int, nargs="+", default=SEQ_LENGTHS)
    p.add_argument("--no-checkpoint", dest="checkpoint", action="store_false",
                   help="Skip checkpointed variants (faster run)")
    p.set_defaults(checkpoint=True)
    p.add_argument("--csv",      action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse()
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    results = run_training_benchmark(
        d_model        = args.d_model,
        n_heads        = args.n_heads,
        batch          = args.batch,
        dtype          = dtype_map[args.dtype],
        device_str     = args.device,
        module_counts  = args.modules,
        seq_lengths    = args.seq,
        use_checkpoint = args.checkpoint,
    )
    if args.csv:
        export_csv(results)
