#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/bin:/usr/bin:/bin
task_root="${RSS_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-}}"
if [[ -z "$task_root" ]]; then task_root=$(cd "$(dirname "$0")/.." && pwd); fi
cd "$task_root"
export PYTHONPATH="$task_root/.runtime/dsrl_gpu_deps:$task_root/src"
export PYTHONUNBUFFERED=1
export WANDB_ENTITY=gliu386-georgia-institute-of-technology
export WANDB_PROJECT=cbf-dsrl
if [[ -f "$task_root/.runtime/credentials/wandb-key" ]]; then
  IFS= read -r WANDB_API_KEY < "$task_root/.runtime/credentials/wandb-key"
  export WANDB_API_KEY
fi
if [[ "$1" == smoke ]]; then
  exec .runtime/arena/bin/python infra/portable_smoke.py "$2"
fi
test -f infra/model-preflight-passed.json
if [[ "$1" == raw ]]; then
  exec .runtime/arena/bin/python scripts/rss_raw150_eval.py run "runs/$2"
fi
if [[ "$1" == train-eval ]]; then
  .runtime/arena/bin/python -m cbf_dsrl_v2.runner run "runs/$2" --phase train
  exec .runtime/arena/bin/python -m cbf_dsrl_v2.runner run "runs/$2" --phase evaluate
fi
if [[ "$1" == evaluate ]]; then
  exec .runtime/arena/bin/python -m cbf_dsrl_v2.runner run "runs/$2" --phase evaluate
fi
echo 'Unknown portable run phase' >&2
exit 2
