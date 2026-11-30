#!/usr/bin/env bash
#SBATCH --job-name=rss-debug
#SBATCH --account=gts-jli741
#SBATCH --partition=gpu-a100
#SBATCH --qos=inferno
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --signal=B:TERM@120
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1
debug_dir="$1"
baseline_run="$2"
smoke_run="$3"
mkdir -p "$debug_dir"
printf '%s\t%s\t%s\n' "$SLURM_JOB_ID" "$(hostname)" "$(date -Is)" > "$debug_dir/allocation.tsv"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > "$debug_dir/gpu.txt"
trap 'exit 0' TERM INT

run_stage() {
    local stage="$1"
    shift
    local result=0
    "$@" > "$debug_dir/$stage.log" 2>&1 || result=$?
    printf '%s\t%s\t%s\n' "$(date -Is)" "$stage" "$result" >> "$debug_dir/stages.tsv"
    return "$result"
}

# Preserve the allocation after an error so fixes can be tested with srun.
if run_stage baseline bash slurm/rss-baseline-audit.sbatch "$baseline_run"; then
    run_stage smoke bash slurm/rss-dsrl.sbatch "$smoke_run" || true
fi
touch "$debug_dir/ready-for-debug"
printf 'Allocation remains available for debugging; create %s/release to finish.\n' "$debug_dir"
while [[ ! -e "$debug_dir/release" ]]; do
    sleep 30 &
    wait "$!" || true
done
