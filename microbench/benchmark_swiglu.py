import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import math
import argparse
from dataclasses import dataclass

# ── Parameter matching ────────────────────────────────────────────────────────
# SwiGLU  : up[d × d_ffn] + gate[d × d_ffn] + down[d_ffn × d]  → 3 · d · d_ffn
# Regular : up[d × d_reg] + down[d_reg × d]                     → 2 · d · d_reg
# Match   : d_reg = (3/2) · d_ffn

def matched_regular_dim(d_ffn: int) -> int:
    """Return the regular-FFN hidden dim that matches SwiGLU param count."""
    d_reg = (3 * d_ffn) // 2
    return d_reg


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


# ── Benchmark helpers ─────────────────────────────────────────────────────────

@dataclass
class BenchResult:
    name: str
    d_ffn: int
    param_count: int
    latency_ms: float       # median over warmup-excluded runs
    throughput_Mtoken_s: float
    memory_mb: float        # peak allocated on device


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

    # Warm-up
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(x)

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    latencies = []
    with torch.no_grad():
        for _ in range(n_runs):
            if device.type == "cuda":
                start = torch.cuda.Event(enable_timing=True)
                end   = torch.cuda.Event(enable_timing=True)
                start.record()
                _ = model(x)
                end.record()
                torch.cuda.synchronize()
                latencies.append(start.elapsed_time(end))  # ms
            else:
                t0 = time.perf_counter()
                _ = model(x)
                latencies.append((time.perf_counter() - t0) * 1e3)

    latencies.sort()
    median_ms = latencies[len(latencies) // 2]

    batch, seq, _ = x.shape
    n_tokens = batch * seq
    throughput = (n_tokens / (median_ms * 1e-3)) / 1e6   # M tokens/s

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


# ── Pretty printing ────────────────────────────────────────────────────────────

def fmt_params(n: int) -> str:
    if n >= 1e9: return f"{n/1e9:.3f} B"
    if n >= 1e6: return f"{n/1e6:.3f} M"
    return f"{n/1e3:.1f} K"

def print_results(reg: BenchResult, swi: BenchResult, d_model: int,
                  batch: int, seq: int) -> None:
    sep = "─" * 66
    print(f"\n{'═'*66}")
    print(f"  FFN Benchmark  │  d_model={d_model}  batch={batch}  seq_len={seq}")
    print(f"{'═'*66}")
    header = f"  {'Metric':<30} {'Regular FFN':>15} {'SwiGLU FFN':>15}"
    print(header)
    print(sep)

    rows = [
        ("Hidden dim (d_ffn)",   str(reg.d_ffn),                     str(swi.d_ffn)),
        ("Parameters",           fmt_params(reg.param_count),         fmt_params(swi.param_count)),
        ("Median latency (ms)",  f"{reg.latency_ms:.3f}",             f"{swi.latency_ms:.3f}"),
        ("Throughput (M tok/s)", f"{reg.throughput_Mtoken_s:.2f}",    f"{swi.throughput_Mtoken_s:.2f}"),
        ("Peak memory (MB)",     f"{reg.memory_mb:.1f}",              f"{swi.memory_mb:.1f}"),
    ]
    for label, rv, sv in rows:
        print(f"  {label:<30} {rv:>15} {sv:>15}")
    print(sep)

    speedup = reg.latency_ms / swi.latency_ms
    param_diff = abs(reg.param_count - swi.param_count) / reg.param_count * 100
    faster = "SwiGLU" if speedup > 1.0 else "Regular"
    ratio  = speedup if speedup > 1.0 else 1.0 / speedup
    print(f"  {'Parameter mismatch':<30} {param_diff:>14.2f}%")
    print(f"  {'Faster model':<30} {faster:>13} ({ratio:.2f}×)")
    print(f"{'═'*66}\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="FFN vs SwiGLU-FFN throughput benchmark")
    p.add_argument("--d_model",  type=int, default=2048,  help="Model (input) dimension")
    p.add_argument("--d_ffn",    type=int, default=5504,  help="SwiGLU hidden dim (d_ffn)")
    p.add_argument("--batch",    type=int, default=8,     help="Batch size")
    p.add_argument("--seq",      type=int, default=2048,  help="Sequence length")
    p.add_argument("--warmup",   type=int, default=20,    help="Warm-up iterations")
    p.add_argument("--runs",     type=int, default=100,   help="Benchmark iterations")
    p.add_argument("--dtype",    type=str, default="float16",
                   choices=["float32", "float16", "bfloat16"],
                   help="Tensor dtype")
    p.add_argument("--device",   type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()

    dtype_map = {"float32": torch.float32,
                 "float16": torch.float16,
                 "bfloat16": torch.bfloat16}
    dtype  = dtype_map[args.dtype]
    device = torch.device(args.device)

    d_reg = matched_regular_dim(args.d_ffn)

    print(f"\nDevice  : {device}")
    print(f"Dtype   : {args.dtype}")
    print(f"d_model : {args.d_model}")
    print(f"SwiGLU  d_ffn : {args.d_ffn}  → Regular d_ffn : {d_reg}")
    print(f"  SwiGLU params  = 3 × {args.d_model} × {args.d_ffn} = "
          f"{3*args.d_model*args.d_ffn:,}")
    print(f"  Regular params = 2 × {args.d_model} × {d_reg} = "
          f"{2*args.d_model*d_reg:,}")

    reg_model = RegularFFN(args.d_model, d_reg).to(device=device, dtype=dtype)
    swi_model = SwiGLUFFN(args.d_model, args.d_ffn).to(device=device, dtype=dtype)

    x = torch.randn(args.batch, args.seq, args.d_model,
                    device=device, dtype=dtype)

    print(f"\nRunning {args.warmup} warm-up + {args.runs} timed iterations …")

    reg_result = benchmark(reg_model, x, "Regular FFN", d_reg,
                           args.warmup, args.runs)
    swi_result = benchmark(swi_model, x, "SwiGLU FFN",  args.d_ffn,
                           args.warmup, args.runs)

    print_results(reg_result, swi_result, args.d_model, args.batch, args.seq)


if __name__ == "__main__":
    main()
