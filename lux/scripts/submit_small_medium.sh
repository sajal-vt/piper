#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_dir"
mkdir -p lux/results

models="small,medium"
nodes=8
warmup=5
measure=5
dry_run=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --models) models="$2"; shift 2 ;;
        --nodes) nodes="$2"; shift 2 ;;
        --warmup) warmup="$2"; shift 2 ;;
        --measure) measure="$2"; shift 2 ;;
        --dry-run) dry_run=true; shift ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

if (( nodes != 8 )); then
    echo "This configuration is qualified only for 8 nodes." >&2
    exit 2
fi

IFS=, read -ra model_list <<< "$models"
for model in "${model_list[@]}"; do
    case "$model" in
        small|medium) ;;
        *) echo "unsupported model: $model" >&2; exit 2 ;;
    esac
    command=(
        sbatch --parsable --nodes="$nodes"
        --job-name="piper-${model}"
        --export="ALL,PIPER_MODEL=$model,PIPER_WARMUP_ITERS=$warmup,PIPER_MEASUREMENT_ITERS=$measure"
        lux/slurm/run_piper.sbatch
    )
    if [[ "$dry_run" == true ]]; then
        printf '%q ' "${command[@]}"
        printf '\n'
    else
        job_id="$("${command[@]}")"
        echo "$model job=$job_id"
    fi
done
