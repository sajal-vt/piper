#!/usr/bin/env python3
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re


STEP_RE = re.compile(
    r"STEP-(\d+)\s+\[BS-(\d+),\s*EP-(\d+),\s*PP-(\d+)\].*?"
    r"loss\s*=\s*([^,]+),\s*step_time\s*=\s*([\d.]+)\s*sec,\s*"
    r"perf\s*=\s*([\d.]+)\s*tflops",
    re.IGNORECASE,
)
LOSS_RE = re.compile(
    r"LOSS-(\d+)\s+\[stage\s+\d+\]:\s+loss\s*=\s*([^\s]+)",
    re.IGNORECASE,
)


def write_manifest(args):
    config = {
        "model": args.model,
        "nodes": args.nodes,
        "world_size": args.nodes * 8,
        "pipeline_parallel_size": args.pp,
        "expert_parallel_size": args.ep,
        "micro_batch_size": args.micro_batch_size,
        "microbatch_factor": args.microbatch_factor,
        "num_microbatches": args.pp * args.microbatch_factor,
        "local_batch_size": args.micro_batch_size * args.pp * args.microbatch_factor,
        "warmup_iters": args.warmup,
        "measurement_iters": args.measure,
        "precision": "fp16",
    }
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "source": {
            "paper": "https://arxiv.org/abs/2605.05049",
            "repository": "https://github.com/sajal-vt/piper",
            "revision": args.revision,
            "source_sha256": args.source_sha256,
        },
    }
    args.run_dir.mkdir(parents=True, exist_ok=False)
    (args.run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )


def parse_run(args):
    manifest = json.loads((args.run_dir / "manifest.json").read_text())
    config = manifest["config"]
    text = (args.run_dir / "training.log").read_text(errors="replace")
    losses = {}
    for match in LOSS_RE.finditer(text):
        try:
            loss = float(match.group(2))
        except ValueError:
            loss = None
        if loss is not None and not math.isfinite(loss):
            loss = None
        losses[int(match.group(1)) + 1] = loss

    rows = []
    for match in STEP_RE.finditer(text):
        try:
            loss = float(match.group(5))
        except ValueError:
            loss = None
        if loss is not None and not math.isfinite(loss):
            loss = None
        iteration = int(match.group(1)) + 1
        rows.append({
            "iteration": iteration,
            "local_batch_size": int(match.group(2)),
            "expert_parallel_size": int(match.group(3)),
            "pipeline_parallel_size": int(match.group(4)),
            "loss": losses.get(iteration, loss),
            "iteration_ms": float(match.group(6)) * 1000,
            "tflops_per_gpu": float(match.group(7)),
        })

    first = config["warmup_iters"] + 1
    last = first + config["measurement_iters"] - 1
    measured = [row for row in rows if first <= row["iteration"] <= last]
    complete = {row["iteration"] for row in measured} == set(
        range(first, last + 1)
    )
    finite_losses = bool(measured) and all(
        row["loss"] is not None for row in measured
    )
    lower = text.lower()
    oom = "out of memory" in lower or "hsa_status_error_out_of_resources" in lower
    classification = (
        "oom" if oom else
        "success" if complete and finite_losses else
        "nonfinite_loss" if complete else
        "failed"
    )
    result = {
        "classification": classification,
        "measurement_window": [first, last],
        "measurement_window_complete": complete,
        "finite_measured_losses": finite_losses,
        "iterations_found": len(rows),
        "iterations": rows,
    }
    if measured:
        result["average_tflops_per_gpu"] = sum(
            row["tflops_per_gpu"] for row in measured
        ) / len(measured)
        result["average_iteration_ms"] = sum(
            row["iteration_ms"] for row in measured
        ) / len(measured)
    (args.run_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0 if classification == "success" else 1


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    manifest = subparsers.add_parser("manifest")
    manifest.add_argument("run_dir", type=Path)
    manifest.add_argument("--model", choices=("small", "medium"), required=True)
    manifest.add_argument("--nodes", type=int, required=True)
    manifest.add_argument("--pp", type=int, required=True)
    manifest.add_argument("--ep", type=int, required=True)
    manifest.add_argument("--micro-batch-size", type=int, required=True)
    manifest.add_argument("--microbatch-factor", type=int, required=True)
    manifest.add_argument("--warmup", type=int, required=True)
    manifest.add_argument("--measure", type=int, required=True)
    manifest.add_argument("--revision", required=True)
    manifest.add_argument("--source-sha256", required=True)
    manifest.set_defaults(func=write_manifest)
    parse = subparsers.add_parser("parse")
    parse.add_argument("run_dir", type=Path)
    parse.set_defaults(func=parse_run)
    args = parser.parse_args()
    status = args.func(args)
    raise SystemExit(status or 0)


if __name__ == "__main__":
    main()
