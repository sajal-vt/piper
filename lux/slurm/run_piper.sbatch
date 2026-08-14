#!/usr/bin/env bash
#SBATCH --account=stf218
#SBATCH --partition=batch
#SBATCH --output=lux/results/slurm-%x-%j.out
#SBATCH --error=lux/results/slurm-%x-%j.err
#SBATCH --time=02:00:00
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=16
#SBATCH --exclusive

set -euo pipefail
ulimit -c 0

repo_dir="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$repo_dir"
mkdir -p lux/results

module load mpich/5.0.1
module load miniforge3/26.3.2-3
module load rocm/7.2.4

piper_venv="${PIPER_VENV:-/lustre/orion/proj-shared/stf218/sajal/lux_eval/xmoe/.venv}"
source "$piper_venv/bin/activate"

export XALT_EXECUTABLE_TRACKING=no
export HF_HUB_DISABLE_TELEMETRY=1
export DISABLE_TELEMETRY=1

: "${PIPER_MODEL:?PIPER_MODEL is required}"
PIPER_PP="${PIPER_PP:-8}"
PIPER_EP="${PIPER_EP:-8}"
PIPER_MBS="${PIPER_MBS:-1}"
PIPER_FACTOR="${PIPER_FACTOR:-8}"
PIPER_OVERLAP="${PIPER_OVERLAP:-4}"
PIPER_WARMUP_ITERS="${PIPER_WARMUP_ITERS:-5}"
PIPER_MEASUREMENT_ITERS="${PIPER_MEASUREMENT_ITERS:-5}"
PIPER_MIGRATION_DRY_RUN="${PIPER_MIGRATION_DRY_RUN:-0}"
PIPER_EXPERT_MIGRATION="${PIPER_EXPERT_MIGRATION:-0}"
PIPER_MIGRATION_INTERVAL="${PIPER_MIGRATION_INTERVAL:-10}"
PIPER_MIGRATION_THRESHOLD="${PIPER_MIGRATION_THRESHOLD:-0.1}"
PIPER_MIGRATION_HYSTERESIS="${PIPER_MIGRATION_HYSTERESIS:-0.8}"
PIPER_MIGRATION_MIN_STEPS="${PIPER_MIGRATION_MIN_STEPS:-10}"
PIPER_CHECKPOINT_ROOT="${PIPER_CHECKPOINT_ROOT:-}"
PIPER_RESUME_CHECKPOINT="${PIPER_RESUME_CHECKPOINT:-}"
PIPER_CHECKPOINT_INTERVAL="${PIPER_CHECKPOINT_INTERVAL:-0}"
PIPER_CHECKPOINT_SAVE_AT_END="${PIPER_CHECKPOINT_SAVE_AT_END:-0}"

if (( PIPER_MIGRATION_DRY_RUN != 0 && PIPER_EXPERT_MIGRATION != 0 )); then
    echo "dry-run and live expert migration are mutually exclusive" >&2
    exit 2
fi

world_size="$((SLURM_JOB_NUM_NODES * 8))"
if (( world_size != PIPER_PP * PIPER_EP )); then
    echo "world size must equal PP * EP" >&2
    exit 2
fi
case "$PIPER_MODEL" in
    small|medium) PIPER_NUM_LAYERS="${PIPER_NUM_LAYERS:-28}" ;;
    *) echo "unsupported model: $PIPER_MODEL" >&2; exit 2 ;;
esac

revision="$(git rev-parse HEAD)"
source_sha256="$(sha256sum piper/piper_train.py piper/attentions.py \
    piper/count_true_parameters.py piper/expert_migration.py \
    piper/expert_state_migration.py piper/migratable_gate.py \
    piper/migration_scheduler.py piper/checkpointing.py \
    | sha256sum | cut -d' ' -f1)"
if (( PIPER_EXPERT_MIGRATION != 0 )); then
    migration_mode=live
elif (( PIPER_MIGRATION_DRY_RUN != 0 )); then
    migration_mode=dry-run
else
    migration_mode=disabled
fi
protocol="w${PIPER_WARMUP_ITERS}m${PIPER_MEASUREMENT_ITERS}"
run_id="${PIPER_MODEL}-n${SLURM_JOB_NUM_NODES}-pp${PIPER_PP}-ep${PIPER_EP}-${protocol}-j${SLURM_JOB_ID}"
run_dir="$repo_dir/lux/results/$run_id"
checkpoint_manifest_args=()
if (( PIPER_CHECKPOINT_SAVE_AT_END != 0 )); then
    checkpoint_manifest_args+=(--checkpoint-save-at-end)
fi

python lux/scripts/results.py manifest "$run_dir" \
    --model "$PIPER_MODEL" --nodes "$SLURM_JOB_NUM_NODES" \
    --pp "$PIPER_PP" --ep "$PIPER_EP" \
    --micro-batch-size "$PIPER_MBS" --microbatch-factor "$PIPER_FACTOR" \
    --num-layers "$PIPER_NUM_LAYERS" \
    --warmup "$PIPER_WARMUP_ITERS" --measure "$PIPER_MEASUREMENT_ITERS" \
    --revision "$revision" --source-sha256 "$source_sha256" \
    --migration-mode "$migration_mode" \
    --migration-interval "$PIPER_MIGRATION_INTERVAL" \
    --migration-threshold "$PIPER_MIGRATION_THRESHOLD" \
    --migration-hysteresis "$PIPER_MIGRATION_HYSTERESIS" \
    --migration-min-steps "$PIPER_MIGRATION_MIN_STEPS" \
    --checkpoint-root "$PIPER_CHECKPOINT_ROOT" \
    --resume-checkpoint "$PIPER_RESUME_CHECKPOINT" \
    --checkpoint-interval "$PIPER_CHECKPOINT_INTERVAL" \
    "${checkpoint_manifest_args[@]}"

case "$PIPER_MODEL" in
    small)
        experts=64
        PIPER_NUM_LAYERS="${PIPER_NUM_LAYERS:-28}"
        model_args=(--model_dim 2048 --hidden_size 1408
            --num_layers "$PIPER_NUM_LAYERS"
            --num_tokens 2048 --top 6 --num_attention_heads 32 --use_2dh)
        ;;
    medium)
        experts=128
        PIPER_NUM_LAYERS="${PIPER_NUM_LAYERS:-28}"
        model_args=(--model_dim 5120 --hidden_size 1536
            --num_layers "$PIPER_NUM_LAYERS"
            --num_tokens 4096 --top 6 --num_attention_heads 80)
        ;;
    *) echo "unsupported model: $PIPER_MODEL" >&2; exit 2 ;;
esac
if (( experts % PIPER_EP != 0 )); then
    echo "expert count must be divisible by EP" >&2
    exit 2
fi

num_microbatches="$((PIPER_PP * PIPER_FACTOR))"
local_batch_size="$((PIPER_MBS * num_microbatches))"
num_steps="$((PIPER_WARMUP_ITERS + PIPER_MEASUREMENT_ITERS))"
migration_args=()
if (( PIPER_EXPERT_MIGRATION != 0 )); then
    migration_args=(
        --expert-migration
        --migration-interval-steps "$PIPER_MIGRATION_INTERVAL"
        --migration-imbalance-threshold "$PIPER_MIGRATION_THRESHOLD"
        --migration-hysteresis-ratio "$PIPER_MIGRATION_HYSTERESIS"
        --migration-min-steps-between-events "$PIPER_MIGRATION_MIN_STEPS"
    )
elif (( PIPER_MIGRATION_DRY_RUN != 0 )); then
    migration_args=(
        --migration-dry-run
        --migration-interval-steps "$PIPER_MIGRATION_INTERVAL"
        --migration-imbalance-threshold "$PIPER_MIGRATION_THRESHOLD"
        --migration-hysteresis-ratio "$PIPER_MIGRATION_HYSTERESIS"
        --migration-min-steps-between-events "$PIPER_MIGRATION_MIN_STEPS"
    )
fi
checkpoint_args=()
if [[ -n "$PIPER_CHECKPOINT_ROOT" ]]; then
    checkpoint_args+=(--checkpoint-path "$PIPER_CHECKPOINT_ROOT")
fi
if [[ -n "$PIPER_RESUME_CHECKPOINT" ]]; then
    checkpoint_args+=(--resume-from-checkpoint "$PIPER_RESUME_CHECKPOINT")
fi
if (( PIPER_CHECKPOINT_INTERVAL > 0 )); then
    checkpoint_args+=(
        --checkpoint-save-interval-steps "$PIPER_CHECKPOINT_INTERVAL"
    )
fi
if (( PIPER_CHECKPOINT_SAVE_AT_END != 0 )); then
    checkpoint_args+=(--checkpoint-save-at-end)
fi

export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)"
export MASTER_PORT="$((24000 + SLURM_JOB_ID % 16000))"
export CUDA_DEVICE_MAX_CONNECTIONS=1
export OMP_NUM_THREADS=2
export PYTORCH_ROCM_ARCH=gfx950
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_ALGO=Ring
export NCCL_CROSS_NIC=1
export NCCL_MIN_NCHANNELS=32
export NCCL_MAX_NCHANNELS=32
export NCCL_NET_GDR_LEVEL=PHB
export NCCL_IB_HCA=ionic_
export NCCL_IB_DISABLE=0
export NCCL_DMABUF_ENABLE=0
export LD_PRELOAD="/lib64/libibverbs.so.1${LD_PRELOAD:+:$LD_PRELOAD}"
cache_root="${PIPER_CACHE_ROOT:-/lustre/orion/proj-shared/stf218/sajal/lux_eval/xmoe}"
export TORCH_EXTENSIONS_DIR="$cache_root/.torch_extensions/piper-lux"
export TRITON_CACHE_DIR="$cache_root/.triton-cache/piper-lux"
test -d "$TORCH_EXTENSIONS_DIR"
test -d "$TRITON_CACHE_DIR"

set +e
srun --nodes="$SLURM_JOB_NUM_NODES" --ntasks="$world_size" \
    --ntasks-per-node=8 --distribution=block:block --kill-on-bad-exit=1 \
    --cpus-per-task=16 --cpu-bind=cores --gpu-bind=closest \
    python piper/piper_train.py \
        --batch_size "$local_batch_size" --dtype float16 \
        --num_local_experts "$((experts / PIPER_EP))" \
        "${model_args[@]}" --num_steps "$num_steps" \
        --a2a_ffn_overlap_degree "$PIPER_OVERLAP" \
        --ep_size "$PIPER_EP" --pp_size "$PIPER_PP" \
        --num_microbatches "$num_microbatches" \
        --num_pipeline_stages "$PIPER_PP" \
        --capacity_factor 1.0 "${migration_args[@]}" \
        "${checkpoint_args[@]}" \
        2>&1 | tee "$run_dir/training.log"
train_status=${PIPESTATUS[0]}
set -e

parse_status=0
python lux/scripts/results.py parse "$run_dir" || parse_status=$?
if (( train_status != 0 )); then
    exit "$train_status"
fi
exit "$parse_status"
