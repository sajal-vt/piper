# Piper

Efficient MoE training through resource modeling and pipelined hybrid
parallelization.

## Packaged training extensions

The `piper` package contains the runtime components used by
`piper/piper_train.py`:

- `primus_uneven.py`: packed variable-size expert dispatch with Primus grouped
  GEMM, including the direct Piper router and the Tutel-compatible router.
- `tutel_grouped_expert.py`: a Tutel expert module backed by Primus grouped
  GEMM.
- `piper_blocks.py`: legacy attention-to-MoE and GPT pre-norm residual blocks.
- `attentions.py`: self-contained MHA/GQA/MQA scaled-dot-product attention.
- `piper_data.py`: deterministic streaming from Megatron `.idx`/`.bin` token
  corpora.
- `piper_optim.py`: linear warmup with constant or cosine learning-rate decay.
- `piper_rotary.py`: shape-preserving rotary position embeddings.
- `telemetry.py`: optional per-rank JSONL memory and tensor-inventory records.

The training entry point remains compatible with direct execution:

```bash
python piper/piper_train.py --help
```

It can also be launched as a module from the repository root:

```bash
python -m piper.piper_train --help
```

### MoE backends

The stock Tutel backend is selected with `--moe_backend tutel`. The direct
packed backend uses:

```bash
--moe_backend primus_uneven \
--primus_schedule static \
--a2a_ffn_overlap_degree 1
```

To retain Tutel routing and overlap while replacing its padded expert compute
with packed Primus grouped GEMM, use:

```bash
--moe_backend tutel \
--tutel_expert_kernel primus_uneven \
--a2a_ffn_overlap_degree 4
```

`primus_turbo` is imported lazily, so CPU routing tests do not require a GPU or
Primus installation. Real training with either Primus backend requires a
ROCm-compatible `primus_turbo` installation.

### Runtime requirements

Training requires PyTorch with distributed and pipeline support plus Tutel.
The Primus-backed choices additionally require `primus_turbo`; the stock
`--moe_backend tutel --tutel_expert_kernel torch` path does not. The repository
does not pin those packages because GPU architecture, ROCm, PyTorch, Tutel, and
Primus builds must be kept compatible as one environment.

### Tests

From the repository root:

```bash
python -m pytest tests
```

The suite covers packed routing and gradients, two-rank Gloo dispatch,
Tutel-grouped expert compatibility, real-data windowing, GPT block semantics,
RoPE shape preservation, and learning-rate scheduling.
