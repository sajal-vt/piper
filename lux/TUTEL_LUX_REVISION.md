# Tutel revision used on Lux

The qualified Piper environment imports Tutel 0.4 from:

`/lustre/orion/stf218/proj-shared/sajal/lux_eval/kernels/vendor/tutel`

The source revision is:

`ac0e51b943bb7084d4a6a7243e44a4afe04b9911`

The environment contains one local ROCm compatibility change on top of that
revision: `tutel/experts/ffn.py` adds
`import torch.nn.functional as F`. The installed `tutel/impls/moe_layer.py`
matches the commit exactly (SHA-256
`62b750ea5d248b143b1b65fb0946017ccfb52dee952c1e3cb0e272166f14da3f`).

The first dynamic-migration implementation does not require a Tutel fork. It
uses two existing interfaces:

- Tutel's custom gate constructor to install `MigratableTopKGate`;
- `MOELayer.dispatch_count` to collect per-expert routed-token counts.

Do not edit the shared vendor checkout for Piper changes. If migration later
requires changes inside Tutel's dispatcher, create a clean Piper-owned Tutel
checkout pinned at the revision above, commit the ROCm import fix, and record
the new commit here before changing the Lux environment.
