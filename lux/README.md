# Piper on Lux

This harness runs the Piper Small (10.1B) and Medium (55.2B) configurations
on 8 Lux nodes (64 MI355X GPUs), using PP=8, EP=8, five warmup iterations,
and five measured iterations.

It includes the compatibility fixes required by the current Lux stack:

- PyTorch 2.13 pipeline schedule API support;
- correct Tutel overlap initialization for nonzero-stage EP groups;
- gradient-bearing pipeline example tensors;
- the `attentions.py` module omitted from the public snapshot.

The final pipeline stage emits a separate `LOSS-N` record because rank zero
belongs to pipeline stage zero and has no local loss value.

## Run

The scripts default to the qualified environment and JIT caches in
`/lustre/orion/proj-shared/stf218/sajal/lux_eval/xmoe`. Override
`PIPER_VENV` and `PIPER_CACHE_ROOT` when using another environment.

```bash
lux/scripts/preflight.sh
lux/scripts/submit_small_medium.sh --dry-run
lux/scripts/submit_small_medium.sh
```

For a one-iteration qualification:

```bash
lux/scripts/submit_small_medium.sh --models small --warmup 0 --measure 1
```

Manifests, logs, and parsed metrics are written under `lux/results/` and are
excluded from Git.
