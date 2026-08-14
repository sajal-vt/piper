#!/usr/bin/env bash
set -euo pipefail

export XALT_EXECUTABLE_TRACKING=no
export HF_HUB_DISABLE_TELEMETRY=1
export DISABLE_TELEMETRY=1

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
piper_venv="${PIPER_VENV:-/lustre/orion/proj-shared/stf218/sajal/lux_eval/xmoe/.venv}"

# Keep imports deterministic even when preflight is invoked from the parent
# workspace, where the repository directory itself is also named ``piper``.
cd "$repo_dir"

test -x "$piper_venv/bin/python"
test -f "$repo_dir/piper/attentions.py"
test -f "$repo_dir/piper/piper_train.py"

"$piper_venv/bin/python" -m py_compile \
    "$repo_dir/piper/attentions.py" \
    "$repo_dir/piper/checkpointing.py" \
    "$repo_dir/piper/expert_migration.py" \
    "$repo_dir/piper/expert_state_migration.py" \
    "$repo_dir/piper/migration_scheduler.py" \
    "$repo_dir/piper/migratable_gate.py" \
    "$repo_dir/piper/piper_train.py" \
    "$repo_dir/lux/scripts/results.py"

"$piper_venv/bin/python" - <<'PY'
import torch
import tutel
from torch.distributed.pipelining import PipelineStage, Schedule1F1B

print(f"torch={torch.__version__}")
print(f"tutel={tutel.__file__}")
print("torch.distributed.pipelining=available")
PY

git -C "$repo_dir" diff --check
"$piper_venv/bin/python" -m unittest discover -s "$repo_dir/tests" -v
echo "Piper Lux preflight passed"
