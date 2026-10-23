# Lux Piper port

This branch contains the Piper changes used for MoE training on OLCF Lux
(MI355X, ROCm 7.2.4). The port adds direct Primus uneven experts, Tutel
grouped experts, true data parallelism, bounded gradient accumulation, and
communication/merge optimizations used by the Lux performance campaign.

## Environment

Use the validated Lux environment with MPICH 5.0.1, ROCm 7.2.4, and:

```text
/ccs/home/sajaldash/.conda/envs/lux_env
```

The large-model campaign uses OpenWebText mmap data and the launch wrapper in
the LuxEval workspace:

```text
slurm/run_piper.sbatch
scripts/submit_piper_large_weak_scaling.sh
scripts/submit_piper_large_strong_scaling.sh
```

The validated large configuration is PP8, EP4, direct `primus_uneven`, MBS2,
capacity factor 1.25, FP16 with an FP32 gate, no activation checkpointing, and
AdamW. Set `PIPER_DP` so that `world = DP * PP * EP`.

## Validation

Run the CPU-safe tests before submitting GPU work:

```bash
python -m compileall piper
pytest -q tests/test_blocks.py tests/test_primus_uneven.py \
  tests/test_tutel_grouped_expert.py
```

On Lux, disable the shared AMD COMGR cache and isolate Triton and extension
caches per job. A production qualification should have finite loss, a complete
measurement window, and Slurm exit code `0:0`.

## Main Lux changes

- `piper/primus_uneven.py`: variable-capacity Primus routing and overlap paths;
- `piper/piper_train.py`: data parallelism and bounded true accumulation;
- `piper/piper_blocks.py`: expert and grouped-expert integration;
- `piper/triton_merge.py`: fused expert-output merge kernels;
- `piper/count_true_parameters.py`: DP-aware logical parameter accounting;
- `tests/`: correctness coverage for the Lux paths.
