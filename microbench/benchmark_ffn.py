"""
FFN vs SwiGLU-FFN Throughput Benchmark
=======================================
Compares a parameter-matched Regular FFN (GELU) against a SwiGLU FFN across
the per-expert dimensions of nine SoTA MoE models.

Parameter matching rule
-----------------------
  SwiGLU  : up[d × d_ffn] + gate[d × d_ffn] + down[d_ffn × d]  → 3 · d · d_ffn
  Regular : up[d × d_reg] + down[d_reg × d]                     → 2 · d · d_reg
  Matched : d_reg = (3/2) · d_ffn

SoTA MoE model expert dimensions (per-expert, single layer)
------------------------------------------------------------
  Model                  d_model   d_ffn(SwiGLU)  n_experts  top_k
  Mixtral 8×7B            4 096       14 336           8        2
  Mixtral 8×22B           6 144       16 384           8        2
  Grok-1 (xAI)            6 144       32 768           8        2
  DBRX (Databricks)       6 144       10 752          16        4
  DeepSeek-V2 (MoE)       5 120        1 536         160        6
  DeepSeek-V3             7 168        2 048         256        8
  OLMoE-1B-7B             2 048        1 024          64        8
  Qwen2-57B-A14B          3 584        2 048          64        8
  Snowflake Arctic        7 168        4 864         128        2
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import argparse
from dataclasses import dataclass, field
from typing import List, Optional


# ── Parameter matching ────────────────────────────────────────────────────────

def matched_regular_dim(d_ffn: int) -> int:
    """Return the Regular-FFN hidden dim that matches SwiGLU param count."""
    return (3 * d_ffn) // 2


# ── Model configs ─────────────────────────────────────────────────────────────

@dataclass
class MoEModelConfig:
    name: str           # Human-readable model name
    d_model: int        # Hidden / embedding dimension
    d_ffn: int          # SwiGLU expert intermediate dim  (= moe_intermediate_size)
    n_experts: int      # Total number of routed experts
    top_k: int          # Active experts per token
    org: str = ""       # Organisation / lab

    @property
    def d_reg(self) -> int:
        """Parameter-matched Regular-FFN hidden dim."""
        return matched_regular_dim(self.d_ffn)

    @property
    def active_expert_ratio(self) -> float:
        return self.top_k / self.n_experts


# Nine SoTA MoE models (per-expert FFN dimensions)
SOTA_MOE_MODELS: List[MoEModelConfig] = [
    MoEModelConfig("Mixtral 8×7B",      d_model=4096, d_ffn=14336, n_experts=8,   top_k=2, org="Mistral AI"),
    MoEModelConfig("Mixtral 8×22B",     d_model=6144, d_ffn=16384, n_experts=8,   top_k=2, org="Mistral AI"),
    MoEModelConfig("Grok-1",            d_model=6144, d_ffn=32768, n_experts=8,   top_k=2, org="xAI"),
    MoEModelConfig("DBRX",              d_model=6144, d_ffn=10752, n_experts=16,  top_k=4, org="Databricks"),
    MoEModelConfig("DeepSeek-V2 (MoE)", d_model=5120, d_ffn=1536,  n_experts=160, top_k=6, org="DeepSeek AI"),
    MoEModelConfig("DeepSeek-V3",       d_model=7168, d_ffn=2048,  n_experts=256, top_k=8, org="DeepSeek AI"),
    MoEModelConfig("OLMoE-1B-7B",       d_model=2048, d_ffn=1024,  n_experts=64,  top_k=8, org="Allen AI"),
    MoEModelConfig("Qwen2-57B-A14B",    d_model=3584, d_ffn=2048,  n_experts=64,  top_k=8, org="Alibaba"),
    MoEModelConfig("Snowflake Arctic",  d_model=7168, d_ffn=4864,  n_experts=128, top_k=2, org="Snowflake"),
]


# ── Modules ───────────────────────────────────────────────────────────────────

class RegularFFN(nn.Module):
    """Standard two-layer FFN with GELU activation."""

    def __init__(self, d_model: int, d_ffn: int):
        super().__init__()
        self.up   = nn.Linear(d_model, d_ffn, bias=False)
        self.down = nn.Linear(d_ffn, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.gelu(self.up(x)))

    @property
    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class SwiGLUFFN(nn.Module):
    """FFN with SwiGLU activation: out = down( SiLU(gate(x)) * up(x) )."""

    def __init__(self, d_model: int, d_ffn: int):
        super().__init__()
        self.up   = nn.Linear(d_model, d_ffn, bias=False)
        self.gate = nn.Linear(d_model, d_ffn, bias=False)
        self.down = nn.Linear(d_ffn, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))

    @property
    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ── Benchmark ─────────────────────────────────────────────────────────────────

@dataclass
class BenchResult:
    name: str
    d_ffn: int
    param_count: int
    latency_ms: float
    throughput_Mtoken_s: float
    memory_mb: float


def benchmark(
    model: nn.Module,
    x: torch.Tensor,
    name: str,
    d_ffn: int,
    n_warmup: int = 20,
    n_runs: int = 100,
) -> BenchResult:
    device = x.device
    model.eval()

    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(x)

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    latencies: List[float] = []
    with torch.no_grad():
        for _ in range(n_runs):
            if device.type == "cuda":
                start = torch.cuda.Event(enable_timing=True)
                end   = torch.cuda.Event(enable_timing=True)
                start.record()
                _ = model(x)
                end.record()
                torch.cuda.synchronize()
                latencies.append(start.elapsed_time(end))
            else:
                t0 = time.perf_counter()
                _ = model(x)
                latencies.append((time.perf_counter() - t0) * 1e3)

    latencies.sort()
    median_ms = latencies[len(latencies) // 2]

    batch, seq, _ = x.shape
    n_tokens = batch * seq
    throughput = (n_tokens / (median_ms * 1e-3)) / 1e6

    mem_mb = 0.0
    if device.type == "cuda":
        mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    return BenchResult(
        name=name,
        d_ffn=d_ffn,
        param_count=model.param_count,
        latency_ms=median_ms,
        throughput_Mtoken_s=throughput,
        memory_mb=mem_mb,
    )


# ── Formatting helpers ────────────────────────────────────────────────────────

def fmt_params(n: int) -> str:
    if n >= 1e9: return f"{n/1e9:.3f}B"
    if n >= 1e6: return f"{n/1e6:.1f}M"
    return f"{n/1e3:.0f}K"

def fmt_mem(mb: float) -> str:
    return f"{mb:.0f}" if mb > 0 else "N/A"

def speedup_str(reg_ms: float, swi_ms: float) -> str:
    if swi_ms == 0:
        return "∞"
    ratio = reg_ms / swi_ms
    winner = "swiglu" if ratio > 1.0 else "regular"
    r = ratio if ratio >= 1.0 else 1.0 / ratio
    return f"{'↑' if winner == 'swiglu' else '↓'}{r:.2f}×"


# ── Per-model result pair ─────────────────────────────────────────────────────

@dataclass
class ModelBenchPair:
    cfg: MoEModelConfig
    reg: BenchResult
    swi: BenchResult


# ── Printers ─────────────────────────────────────────────────────────────────

def print_per_model(pair: ModelBenchPair) -> None:
    cfg, reg, swi = pair.cfg, pair.reg, pair.swi
    W = 66
    print(f"\n{'═'*W}")
    print(f"  {cfg.name}  [{cfg.org}]")
    print(f"  d_model={cfg.d_model}  SwiGLU d_ffn={cfg.d_ffn}  "
          f"n_experts={cfg.n_experts}  top_k={cfg.top_k}")
    print(f"{'─'*W}")
    header = f"  {'Metric':<28} {'Regular FFN':>17} {'SwiGLU FFN':>17}"
    print(header)
    print(f"{'─'*W}")

    param_delta = abs(reg.param_count - swi.param_count) / reg.param_count * 100
    rows = [
        ("Hidden dim",          str(reg.d_ffn),                    str(swi.d_ffn)),
        ("Parameters",          fmt_params(reg.param_count),       fmt_params(swi.param_count)),
        ("Param mismatch",      f"{param_delta:.2f}%",             ""),
        ("Median latency (ms)", f"{reg.latency_ms:.3f}",           f"{swi.latency_ms:.3f}"),
        ("Throughput (M tok/s)",f"{reg.throughput_Mtoken_s:.2f}",  f"{swi.throughput_Mtoken_s:.2f}"),
        ("Peak memory (MB)",    fmt_mem(reg.memory_mb),            fmt_mem(swi.memory_mb)),
        ("Speedup (SwiGLU/Reg)",speedup_str(reg.latency_ms, swi.latency_ms), ""),
    ]
    for label, rv, sv in rows:
        print(f"  {label:<28} {rv:>17} {sv:>17}")
    print(f"{'═'*W}")


def print_summary_table(pairs: List[ModelBenchPair], device: str, dtype: str,
                        batch: int, seq: int) -> None:
    """One-line-per-model summary table with all key metrics."""
    W = 112
    print(f"\n\n{'═'*W}")
    print(f"  SUMMARY  ·  device={device}  dtype={dtype}  "
          f"batch={batch}  seq={seq}  (per-expert FFN benchmark)")
    print(f"{'─'*W}")

    # header
    c = [28, 8, 8, 10, 10, 10, 10, 10, 8]
    h = ["Model", "d_model", "d_ffn", "Params(R)", "Params(S)",
         "Lat(R)ms", "Lat(S)ms", "Tput(R)", "Speedup"]
    print("  " + "".join(f"{h[i]:<{c[i]}}" for i in range(len(h))))
    print(f"{'─'*W}")

    for p in pairs:
        reg, swi = p.reg, p.swi
        row = [
            p.cfg.name,
            str(p.cfg.d_model),
            str(p.cfg.d_ffn),
            fmt_params(reg.param_count),
            fmt_params(swi.param_count),
            f"{reg.latency_ms:.3f}",
            f"{swi.latency_ms:.3f}",
            f"{reg.throughput_Mtoken_s:.1f}M/s",
            speedup_str(reg.latency_ms, swi.latency_ms),
        ]
        print("  " + "".join(f"{row[i]:<{c[i]}}" for i in range(len(row))))

    print(f"{'═'*W}")

    # aggregate
    avg_speedup = sum(p.reg.latency_ms / p.swi.latency_ms for p in pairs) / len(pairs)
    wins_swiglu = sum(1 for p in pairs if p.swi.latency_ms < p.reg.latency_ms)
    print(f"\n  SwiGLU wins : {wins_swiglu}/{len(pairs)} configs")
    print(f"  Avg latency ratio (Reg/SwiGLU) : {avg_speedup:.3f}×  "
          f"({'SwiGLU faster' if avg_speedup > 1 else 'Regular faster'} on average)\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Per-expert FFN vs SwiGLU benchmark across SoTA MoE models"
    )
    p.add_argument("--batch",   type=int, default=8,
                   help="Batch size (tokens = batch × seq)")
    p.add_argument("--seq",     type=int, default=512,
                   help="Sequence length")
    p.add_argument("--warmup",  type=int, default=10,
                   help="Warm-up iterations per model")
    p.add_argument("--runs",    type=int, default=50,
                   help="Timed iterations per model")
    p.add_argument("--dtype",   type=str, default="float16",
                   choices=["float32", "float16", "bfloat16"])
    p.add_argument("--device",  type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--models",  type=str, default="all",
                   help="Comma-separated model indices (0-based) or 'all'")
    p.add_argument("--verbose", action="store_true",
                   help="Print per-model detail tables in addition to summary")
    return p.parse_args()


def main():
    args = parse_args()

    dtype_map = {"float32": torch.float32,
                 "float16": torch.float16,
                 "bfloat16": torch.bfloat16}
    dtype  = dtype_map[args.dtype]
    device = torch.device(args.device)

    # ── Model selection ───────────────────────────────────────────────────────
    if args.models == "all":
        selected = SOTA_MOE_MODELS
    else:
        indices  = [int(i.strip()) for i in args.models.split(",")]
        selected = [SOTA_MOE_MODELS[i] for i in indices]

    n_tokens = args.batch * args.seq
    print(f"\n{'═'*66}")
    print(f"  FFN vs SwiGLU-FFN  ·  SoTA MoE Expert Benchmark")
    print(f"{'═'*66}")
    print(f"  Device  : {device}")
    print(f"  Dtype   : {args.dtype}")
    print(f"  Batch   : {args.batch}  ·  Seq : {args.seq}  "
          f"·  Tokens/call : {n_tokens:,}")
    print(f"  Warmup  : {args.warmup}  ·  Runs : {args.runs}")
    print(f"  Models  : {len(selected)}")
    print(f"{'═'*66}\n")

    # ── Run benchmarks ────────────────────────────────────────────────────────
    pairs: List[ModelBenchPair] = []

    for idx, cfg in enumerate(selected):
        print(f"[{idx+1:2d}/{len(selected)}] {cfg.name:<22}  "
              f"d_model={cfg.d_model:5d}  d_ffn={cfg.d_ffn:6d}  "
              f"d_reg={cfg.d_reg:6d}  "
              f"n_experts={cfg.n_experts:3d}  top_k={cfg.top_k} ...",
              end="", flush=True)

        # Build parameter-matched pair
        reg_model = RegularFFN(cfg.d_model, cfg.d_reg).to(device=device, dtype=dtype)
        swi_model = SwiGLUFFN(cfg.d_model, cfg.d_ffn).to(device=device, dtype=dtype)

        x = torch.randn(args.batch, args.seq, cfg.d_model,
                        device=device, dtype=dtype)

        reg_result = benchmark(reg_model, x, "Regular FFN", cfg.d_reg,
                               args.warmup, args.runs)
        swi_result = benchmark(swi_model, x, "SwiGLU FFN",  cfg.d_ffn,
                               args.warmup, args.runs)

        pair = ModelBenchPair(cfg=cfg, reg=reg_result, swi=swi_result)
        pairs.append(pair)

        # Inline status
        sp = speedup_str(reg_result.latency_ms, swi_result.latency_ms)
        print(f"  reg={reg_result.latency_ms:.2f}ms  "
              f"swi={swi_result.latency_ms:.2f}ms  {sp}")

        if args.verbose:
            print_per_model(pair)

        # Free memory between configs
        del reg_model, swi_model, x
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ── Print summary ─────────────────────────────────────────────────────────
    print_summary_table(pairs, str(device), args.dtype,
                        args.batch, args.seq)

    # ── CSV dump ──────────────────────────────────────────────────────────────
    csv_path = "benchmark_results.csv"
    with open(csv_path, "w") as f:
        f.write("model,org,d_model,d_ffn,n_experts,top_k,"
                "reg_d_ffn,reg_params,swi_params,"
                "reg_latency_ms,swi_latency_ms,"
                "reg_throughput_Mts,swi_throughput_Mts,"
                "reg_mem_mb,swi_mem_mb,speedup_reg_over_swi\n")
        for p in pairs:
            speedup = p.reg.latency_ms / p.swi.latency_ms if p.swi.latency_ms else 0
            f.write(
                f"{p.cfg.name},{p.cfg.org},{p.cfg.d_model},{p.cfg.d_ffn},"
                f"{p.cfg.n_experts},{p.cfg.top_k},"
                f"{p.reg.d_ffn},{p.reg.param_count},{p.swi.param_count},"
                f"{p.reg.latency_ms:.4f},{p.swi.latency_ms:.4f},"
                f"{p.reg.throughput_Mtoken_s:.4f},{p.swi.throughput_Mtoken_s:.4f},"
                f"{p.reg.memory_mb:.1f},{p.swi.memory_mb:.1f},{speedup:.4f}\n"
            )
    print(f"  Results saved → {csv_path}\n")


if __name__ == "__main__":
    main()
