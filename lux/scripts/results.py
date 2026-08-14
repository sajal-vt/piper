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
MIGRATION_PREFIXES = ("MIGRATION-DRY-RUN ", "MIGRATION-EVENT ")
CHECKPOINT_RESUME_PREFIX = "CHECKPOINT-RESUME "
CHECKPOINT_SAVE_PREFIX = "CHECKPOINT-SAVE "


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
        "num_layers": args.num_layers,
        "local_batch_size": args.micro_batch_size * args.pp * args.microbatch_factor,
        "warmup_iters": args.warmup,
        "measurement_iters": args.measure,
        "precision": "fp16",
        "migration": {
            "mode": args.migration_mode,
            "interval_steps": args.migration_interval,
            "imbalance_threshold": args.migration_threshold,
            "hysteresis_ratio": args.migration_hysteresis,
            "min_steps_between_events": args.migration_min_steps,
        },
        "checkpoint": {
            "root": args.checkpoint_root or None,
            "resume_from": args.resume_checkpoint or None,
            "save_interval_steps": args.checkpoint_interval,
            "save_at_end": args.checkpoint_save_at_end,
        },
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
    migration_events = []
    checkpoint_resume = None
    checkpoint_saves = []
    for line in text.splitlines():
        for prefix in MIGRATION_PREFIXES:
            if line.startswith(prefix):
                try:
                    migration_events.append(json.loads(line[len(prefix):]))
                except json.JSONDecodeError:
                    pass
                break
        if line.startswith(CHECKPOINT_RESUME_PREFIX):
            try:
                checkpoint_resume = json.loads(
                    line[len(CHECKPOINT_RESUME_PREFIX):]
                )
            except json.JSONDecodeError:
                pass
        elif line.startswith(CHECKPOINT_SAVE_PREFIX):
            try:
                checkpoint_saves.append(
                    json.loads(line[len(CHECKPOINT_SAVE_PREFIX):])
                )
            except json.JSONDecodeError:
                pass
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

    resume_step = (
        int(checkpoint_resume["step"])
        if checkpoint_resume is not None
        else 0
    )
    first = resume_step + config["warmup_iters"] + 1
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
        "migration_events": migration_events,
        "resume_step": resume_step,
        "checkpoint_saves": checkpoint_saves,
    }
    if migration_events:
        skip_reasons = {}
        stage_step_ms = {}
        for event in migration_events:
            reason = event.get("skip_reason", "unknown")
            skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
            key = (event.get("step", -1), event.get("stage", -1))
            stage_step_ms[key] = (
                stage_step_ms.get(key, 0.0) + event.get("migration_ms", 0.0)
            )
        critical_path_ms = sum(
            max(
                duration
                for (event_step, _), duration in stage_step_ms.items()
                if event_step == step
            )
            for step in {key[0] for key in stage_step_ms}
        )
        observed_step_ms = sum(row["iteration_ms"] for row in rows)
        result["migration_summary"] = {
            "decisions": len(migration_events),
            "events": sum(
                event.get("swap_count", 0) > 0 for event in migration_events
            ),
            "swaps": sum(event.get("swap_count", 0) for event in migration_events),
            "bytes_transferred": sum(
                event.get("bytes_transferred", 0) for event in migration_events
            ),
            "summed_layer_ms": sum(
                event.get("migration_ms", 0.0) for event in migration_events
            ),
            "critical_path_ms": critical_path_ms,
            "observed_step_overhead_percent": (
                100.0 * critical_path_ms / observed_step_ms
                if observed_step_ms
                else None
            ),
            "skip_reasons": skip_reasons,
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
    console_result = {
        key: value
        for key, value in result.items()
        if key != "migration_events"
    }
    print(json.dumps(console_result, indent=2, sort_keys=True, allow_nan=False))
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
    manifest.add_argument("--num-layers", type=int, required=True)
    manifest.add_argument("--warmup", type=int, required=True)
    manifest.add_argument("--measure", type=int, required=True)
    manifest.add_argument("--revision", required=True)
    manifest.add_argument("--source-sha256", required=True)
    manifest.add_argument(
        "--migration-mode", choices=("disabled", "dry-run", "live"), required=True
    )
    manifest.add_argument("--migration-interval", type=int, required=True)
    manifest.add_argument("--migration-threshold", type=float, required=True)
    manifest.add_argument("--migration-hysteresis", type=float, required=True)
    manifest.add_argument("--migration-min-steps", type=int, required=True)
    manifest.add_argument("--checkpoint-root", default="")
    manifest.add_argument("--resume-checkpoint", default="")
    manifest.add_argument("--checkpoint-interval", type=int, required=True)
    manifest.add_argument("--checkpoint-save-at-end", action="store_true")
    manifest.set_defaults(func=write_manifest)
    parse = subparsers.add_parser("parse")
    parse.add_argument("run_dir", type=Path)
    parse.set_defaults(func=parse_run)
    args = parser.parse_args()
    status = args.func(args)
    raise SystemExit(status or 0)


if __name__ == "__main__":
    main()
