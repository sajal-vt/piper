"""
MoE Expert GEMM Benchmark
--------------------------
Benchmarks the two core projections inside a MoE FFN expert:

  Up/Gate projection : [T, d]     @ [d,     d_ffn]  -> [T, d_ffn]
  Down projection    : [T, d_ffn] @ [d_ffn, d]      -> [T, d]

where T = tokens routed to this expert (varies by batch size and routing),
      d = model hidden dim, d_ffn = expert intermediate dim.

Model dimensions are taken from SoTA open MoE models:
  - Mixtral 8x7B  (Mistral AI, 2023)
  - Mixtral 8x22B (Mistral AI, 2024)
  - DBRX          (Databricks, 2024)
  - Grok-1        (xAI, 2024)
  - DeepSeek-V2   (DeepSeek, 2024)
  - DeepSeek-V3   (DeepSeek, 2024)
  - Qwen2-57B-A14B(Alibaba, 2024)
  - OLMoE-1B-7B   (AI2, 2024)
"""

import torch
import time
import argparse
from dataclasses import dataclass
from typing import List
import sys

# ── Colour helpers ─────────────────────────────────────────────────────────────
RESET  = "\033[0m"
BOLD   = "\033[1m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
RED    = "\033[91m"
DIM    = "\033[2m"

def col(text, color): return f"{color}{text}{RESET}"


# ── Model configurations ────────────────────────────────────────────────────────
@dataclass
class MoEConfig:
    name: str           # human-readable model name
    d: int              # hidden / model dim
    d_ffn: int          # expert intermediate dim (per expert)
    n_experts: int      # total routed experts per layer
    top_k: int          # experts activated per token


MODEL_CONFIGS: List[MoEConfig] = [
    # name              d       d_ffn   n_exp  top_k
    MoEConfig("OLMoE-1B-7B",        2048,   1024,   64,    8),
    MoEConfig("Mixtral-8x7B",        4096,  14336,    8,    2),
    MoEConfig("Qwen2-57B-A14B",      3584,   2560,   64,    8),
    MoEConfig("DeepSeek-V2",         5120,   1536,  160,    6),
    MoEConfig("Mixtral-8x22B",       6144,  16384,    8,    2),
    MoEConfig("DBRX",                6144,  10752,   16,    4),
    MoEConfig("Grok-1",              6144,  32768,    8,    2),
    MoEConfig("DeepSeek-V3",         7168,   2048,  256,    8),
]


# ── Benchmark core ──────────────────────────────────────────────────────────────
def benchmark_gemm(
    M: int, K: int, N: int,
    dtype: torch.dtype,
    device: torch.device,
    warmup: int = 20,
    iters: int = 200,
) -> dict:
    """
    Benchmark C = A @ B  where A is [M, K] and B is [K, N].
    Returns dict with timing and throughput metrics.
    """
    A = torch.randn(M, K, dtype=dtype, device=device)
    B = torch.randn(K, N, dtype=dtype, device=device)

    # Warmup
    for _ in range(warmup):
        C = torch.mm(A, B)
    torch.cuda.synchronize()

    # Timed runs
    start = time.perf_counter()
    for _ in range(iters):
        C = torch.mm(A, B)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    avg_ms   = elapsed / iters * 1e3
    # Each multiply-add counts as 2 FLOPs
    tflops   = (2 * M * K * N) / (avg_ms * 1e-3) / 1e12

    return {"avg_ms": avg_ms, "tflops": tflops, "M": M, "K": K, "N": N}


# ── Token count helpers ─────────────────────────────────────────────────────────
def tokens_per_expert(cfg: MoEConfig, total_tokens: int) -> int:
    """
    Expected tokens routed to one expert given total_tokens in the batch,
    assuming perfectly balanced load: total_tokens * top_k / n_experts.
    Rounded up to nearest multiple of 16 for alignment.
    """
    avg = max(1, round(total_tokens * cfg.top_k / cfg.n_experts))
    return ((avg + 15) // 16) * 16   # align to 16


# ── Pretty printer ──────────────────────────────────────────────────────────────
SEP = "─" * 100

def print_header():
    print(col(SEP, DIM))
    print(col(
        f"{'Model':<22} {'Proj':<6} "
        f"{'T':>6} {'d':>6} {'d_ffn':>7}  "
        f"{'Time(ms)':>10} {'TFLOPS':>10} {'Shape':>22}",
        BOLD + CYAN
    ))
    print(col(SEP, DIM))


def tflops_color(t: float) -> str:
    if t >= 100:  return col(f"{t:10.2f}", GREEN)
    if t >= 30:   return col(f"{t:10.2f}", YELLOW)
    return col(f"{t:10.2f}", RED)


def print_row(cfg: MoEConfig, proj: str, result: dict):
    M, K, N = result["M"], result["K"], result["N"]
    shape   = f"[{M}×{K}]@[{K}×{N}]"
    print(
        f"{cfg.name:<22} {proj:<6} "
        f"{M:>6} {cfg.d:>6} {cfg.d_ffn:>7}  "
        f"{result['avg_ms']:>10.3f} "
        f"{tflops_color(result['tflops'])} "
        f"{shape:>22}"
    )


# ── Main benchmark loop ─────────────────────────────────────────────────────────
def run_benchmark(
    total_tokens_list: List[int],
    dtype: torch.dtype,
    device: torch.device,
    warmup: int,
    iters: int,
    models: List[MoEConfig],
):
    dtype_name = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}[dtype]
    print(f"\n{col('MoE Expert GEMM Benchmark', BOLD + CYAN)}")
    print(f"  Device : {col(torch.cuda.get_device_name(device), YELLOW)}")
    print(f"  dtype  : {col(dtype_name, YELLOW)}")
    print(f"  warmup : {warmup} iters   benchmark: {iters} iters")

    for total_tokens in total_tokens_list:
        print(f"\n{col(f'  Total tokens in batch = {total_tokens}', BOLD)}")
        print_header()

        for cfg in models:
            T = tokens_per_expert(cfg, total_tokens)

            # ── Up / Gate projection: [T, d] @ [d, d_ffn] ──────────────────
            r_up = benchmark_gemm(T, cfg.d, cfg.d_ffn, dtype, device, warmup, iters)
            print_row(cfg, "up", r_up)

            # ── Down projection: [T, d_ffn] @ [d_ffn, d] ───────────────────
            r_dn = benchmark_gemm(T, cfg.d_ffn, cfg.d, dtype, device, warmup, iters)
            print_row(cfg, "down", r_dn)

            print(col(DIM + "  " + "·" * 96 + RESET, DIM))

        print(col(SEP, DIM))


# ── CLI ─────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="MoE Expert GEMM Benchmark")
    p.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp16",
                   help="Compute dtype (default: fp16)")
    p.add_argument("--tokens", type=int, nargs="+",
                   default=[256, 1024, 4096, 16384],
                   help="Total token counts to sweep (default: 256 1024 4096 16384)")
    p.add_argument("--warmup", type=int, default=20,
                   help="Warmup iterations (default: 20)")
    p.add_argument("--iters", type=int, default=200,
                   help="Benchmark iterations (default: 200)")
    p.add_argument("--device", type=int, default=0,
                   help="CUDA device index (default: 0)")
    p.add_argument("--models", type=str, nargs="+",
                   default=None,
                   help="Subset of models to run (e.g. --models Mixtral-8x7B DeepSeek-V3). "
                        "Default: all models.")
    return p.parse_args()


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        print(col("ERROR: No CUDA device found.", RED))
        sys.exit(1)

    device = torch.device(f"cuda:{args.device}")
    dtype  = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]

    models = MODEL_CONFIGS
    if args.models:
        names  = {m.name for m in MODEL_CONFIGS}
        chosen = set(args.models)
        bad    = chosen - names
        if bad:
            print(col(f"Unknown model(s): {bad}. Available: {names}", RED))
            sys.exit(1)
        models = [m for m in MODEL_CONFIGS if m.name in chosen]

    args.tokens = [4096, 8192, 16384, 32768, 131072]
    run_benchmark(
        total_tokens_list=args.tokens,
        dtype=dtype,
        device=device,
        warmup=args.warmup,
        iters=args.iters,
        models=models,
    )

    print(f"\n{col('Legend:', BOLD)}  "
          f"{col('≥100 TFLOPS', GREEN)}  "
          f"{col('30–100 TFLOPS', YELLOW)}  "
          f"{col('<30 TFLOPS', RED)}\n")


if __name__ == "__main__":
    main()
