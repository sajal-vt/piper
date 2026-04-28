"""
MoE Attention Module Benchmark
--------------------------------
Benchmarks the full attention block of SoTA MoE models:

  Step 1 — QKV projection : [T, d]  @ [d,  (n_heads + 2*n_kv_heads)*head_dim]
  Step 2 — SDPA           : scaled_dot_product_attention(Q, K, V, is_causal=True)
  Step 3 — Output proj    : [T, d]  @ [d,  d]

where T = total tokens in the batch (B * seq_len).

Attention configs are taken from SoTA open MoE models:
  - OLMoE-1B-7B    (AI2,        2024)  — GQA
  - Mixtral-8x7B   (Mistral AI, 2023)  — GQA
  - Qwen2-57B-A14B (Alibaba,    2024)  — GQA
  - DeepSeek-V2    (DeepSeek,   2024)  — MLA (approx. as GQA)
  - Mixtral-8x22B  (Mistral AI, 2024)  — GQA
  - DBRX           (Databricks, 2024)  — MHA
  - Grok-1         (xAI,        2024)  — MQA
  - DeepSeek-V3    (DeepSeek,   2024)  — MLA (approx. as GQA)

FLOP counting (causal attention):
  QKV proj  : 2 * T * d * (n_heads + 2*n_kv_heads) * head_dim
  QK^T      : 2 * B * n_heads * S * S/2 * head_dim  (causal ≈ T²/2B factor)
  softmax*V : same as QK^T
  Out proj  : 2 * T * d * d
"""

import torch
import time
import argparse
import sys
from dataclasses import dataclass
from typing import List

# ── Colour helpers ─────────────────────────────────────────────────────────────
RESET  = "\033[0m"
BOLD   = "\033[1m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
RED    = "\033[91m"
DIM    = "\033[2m"

def col(text, color): return f"{color}{text}{RESET}"


# ── Model attention configurations ─────────────────────────────────────────────
@dataclass
class AttnConfig:
    name: str
    d: int           # hidden / model dim
    n_heads: int     # number of query heads
    n_kv_heads: int  # number of KV heads (< n_heads = GQA/MQA, == n_heads = MHA)
    head_dim: int    # dimension per head
    note: str = ""   # e.g. "GQA", "MQA", "MLA"


ATTN_CONFIGS: List[AttnConfig] = [
    # name               d      n_q  n_kv  d_h   note
    AttnConfig("OLMoE-1B-7B",    2048,  16,   8,   128, "GQA"),
    AttnConfig("Mixtral-8x7B",   4096,  32,   8,   128, "GQA"),
    AttnConfig("Qwen2-57B-A14B", 3584,  28,   4,   128, "GQA"),
    AttnConfig("DeepSeek-V2",    5120, 128,  128,   128, "MHA/MLA"),
    AttnConfig("Mixtral-8x22B",  6144,  48,   8,   128, "GQA"),
    AttnConfig("DBRX",           6144,  48,   8,   128, "GQA"),
    AttnConfig("Grok-1",         6144,  48,   8,   128, "GQA"),
    AttnConfig("DeepSeek-V3",    7168, 128,  128,   128, "MHA/MLA"),
]


# ── FLOP counting ───────────────────────────────────────────────────────────────
def attn_flops(cfg: AttnConfig, B: int, S: int) -> dict:
    """
    Returns a breakdown of FLOPs for one forward pass.
    Causal mask means the attention score matrix is triangular,
    so QK^T and softmax*V each cost B * n_heads * S*(S+1)/2 * head_dim * 2 FLOPs.
    """
    T = B * S
    # QKV projection: Q is [T, n_heads*head_dim], K/V are [T, n_kv_heads*head_dim]
    flops_qkv = 2 * T * cfg.d * (cfg.n_heads + 2 * cfg.n_kv_heads) * cfg.head_dim

    # Causal attention: sum_{i=0}^{S-1} (i+1) = S*(S+1)/2 per head per batch item
    causal_tokens = S * (S + 1) // 2
    flops_qkt   = 2 * B * cfg.n_heads * causal_tokens * cfg.head_dim   # QK^T
    flops_sv    = 2 * B * cfg.n_heads * causal_tokens * cfg.head_dim   # softmax*V

    # Output projection: [T, n_heads*head_dim] @ [n_heads*head_dim, d]
    flops_out   = 2 * T * cfg.n_heads * cfg.head_dim * cfg.d

    total = flops_qkv + flops_qkt + flops_sv + flops_out
    return dict(total=total, qkv=flops_qkv, attn=flops_qkt + flops_sv, out=flops_out)


# ── Core benchmark ──────────────────────────────────────────────────────────────
def benchmark_attention(
    cfg: AttnConfig,
    B: int,
    S: int,
    dtype: torch.dtype,
    device: torch.device,
    warmup: int = 20,
    iters: int = 200,
) -> dict:
    d      = cfg.d
    n_q    = cfg.n_heads
    n_kv   = cfg.n_kv_heads
    d_h    = cfg.head_dim
    T      = B * S

    # ── Weights ────────────────────────────────────────────────────────────────
    W_qkv = torch.randn(d, (n_q + 2 * n_kv) * d_h, dtype=dtype, device=device)
    W_out = torch.randn(n_q * d_h, d,                dtype=dtype, device=device)

    # ── Input ──────────────────────────────────────────────────────────────────
    x = torch.randn(T, d, dtype=dtype, device=device)

    def run_once():
        # QKV projection
        qkv = x @ W_qkv                                   # [T, (n_q+2*n_kv)*d_h]

        q = qkv[:, : n_q * d_h].view(B, S, n_q,  d_h).transpose(1, 2)   # [B,n_q,S,d_h]
        k = qkv[:, n_q*d_h : (n_q+n_kv)*d_h].view(B, S, n_kv, d_h).transpose(1, 2)
        v = qkv[:, (n_q+n_kv)*d_h :          ].view(B, S, n_kv, d_h).transpose(1, 2)

        # Expand KV heads to match Q heads for GQA/MQA
        if n_kv != n_q:
            repeat = n_q // n_kv
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)

        # Scaled dot-product attention (causal)
        out = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True
        )                                                   # [B, n_q, S, d_h]

        # Reshape and output projection
        out = out.transpose(1, 2).contiguous().view(T, n_q * d_h)
        out = out @ W_out                                   # [T, d]
        return out

    # Warmup
    for _ in range(warmup):
        _ = run_once()
    torch.cuda.synchronize()

    # Timed runs
    start = time.perf_counter()
    for _ in range(iters):
        _ = run_once()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    avg_ms  = elapsed / iters * 1e3
    flops   = attn_flops(cfg, B, S)
    tflops  = flops["total"] / (avg_ms * 1e-3) / 1e12

    return dict(avg_ms=avg_ms, tflops=tflops, flops=flops, B=B, S=S, T=T)


# ── Pretty printing ─────────────────────────────────────────────────────────────
SEP = "─" * 108

def print_header():
    print(col(SEP, DIM))
    print(col(
        f"{'Model':<22} {'Type':<10} "
        f"{'B':>4} {'S':>6} {'T':>7} "
        f"{'Time(ms)':>10} {'TFLOPS':>10} "
        f"{'QKV%':>6} {'Attn%':>6} {'Out%':>6}",
        BOLD + CYAN
    ))
    print(col(SEP, DIM))


def tflops_color(t: float) -> str:
    if t >= 100:  return col(f"{t:10.2f}", GREEN)
    if t >= 30:   return col(f"{t:10.2f}", YELLOW)
    return col(f"{t:10.2f}", RED)


def print_row(cfg: AttnConfig, result: dict):
    f      = result["flops"]
    total  = f["total"]
    qkv_p  = 100 * f["qkv"]  / total
    attn_p = 100 * f["attn"] / total
    out_p  = 100 * f["out"]  / total
    print(
        f"{cfg.name:<22} {cfg.note:<10} "
        f"{result['B']:>4} {result['S']:>6} {result['T']:>7} "
        f"{result['avg_ms']:>10.3f} "
        f"{tflops_color(result['tflops'])} "
        f"{qkv_p:>6.1f} {attn_p:>6.1f} {out_p:>6.1f}"
    )


# ── Main benchmark loop ─────────────────────────────────────────────────────────
def run_benchmark(
    seq_lens: List[int],
    batch_size: int,
    dtype: torch.dtype,
    device: torch.device,
    warmup: int,
    iters: int,
    models: List[AttnConfig],
):
    dtype_name = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}[dtype]
    print(f"\n{col('MoE Attention Benchmark', BOLD + CYAN)}")
    print(f"  Device  : {col(torch.cuda.get_device_name(device), YELLOW)}")
    print(f"  dtype   : {col(dtype_name, YELLOW)}")
    print(f"  batch   : {batch_size}   warmup: {warmup}   iters: {iters}")
    print(f"  Includes: QKV proj + causal SDPA + output proj")

    for S in seq_lens:
        T = batch_size * S
        print(f"\n{col(f'  Sequence length = {S}  (B={batch_size}, T={T} total tokens)', BOLD)}")
        print_header()

        for cfg in models:
            try:
                result = benchmark_attention(cfg, batch_size, S, dtype, device, warmup, iters)
                print_row(cfg, result)
            except torch.cuda.OutOfMemoryError:
                print(f"{cfg.name:<22} {'OOM':>10}  — sequence too long for available memory")
                torch.cuda.empty_cache()

            print(col(DIM + "  " + "·" * 104 + RESET, DIM))

        print(col(SEP, DIM))

    print(f"\n{col('Column legend:', BOLD)}")
    print("  QKV%  = fraction of FLOPs in QKV projection")
    print("  Attn% = fraction of FLOPs in QK^T + softmax*V  (causal)")
    print("  Out%  = fraction of FLOPs in output projection")
    print(f"  {col('≥100 TFLOPS', GREEN)}  {col('30–100 TFLOPS', YELLOW)}  {col('<30 TFLOPS', RED)}\n")


# ── CLI ─────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="MoE Attention Benchmark")
    p.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    p.add_argument("--seq-lens", type=int, nargs="+",
                   default=[512, 1024, 2048, 4096, 8192],
                   help="Sequence lengths to sweep (default: 512 1024 2048 4096 8192)")
    p.add_argument("--batch-size", type=int, default=4,
                   help="Batch size (default: 4)")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters",  type=int, default=200)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--models", type=str, nargs="+", default=None,
                   help="Subset of models, e.g. --models Mixtral-8x7B DeepSeek-V3")
    return p.parse_args()


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        print(col("ERROR: No CUDA device found.", RED))
        sys.exit(1)

    device = torch.device(f"cuda:{args.device}")
    dtype  = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]

    models = ATTN_CONFIGS
    if args.models:
        names  = {m.name for m in ATTN_CONFIGS}
        chosen = set(args.models)
        bad    = chosen - names
        if bad:
            print(col(f"Unknown model(s): {bad}. Available: {names}", RED))
            sys.exit(1)
        models = [m for m in ATTN_CONFIGS if m.name in chosen]

    run_benchmark(
        seq_lens=args.seq_lens,
        batch_size=args.batch_size,
        dtype=dtype,
        device=device,
        warmup=args.warmup,
        iters=args.iters,
        models=models,
    )


if __name__ == "__main__":
    main()
