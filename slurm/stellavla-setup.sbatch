#!/usr/bin/env bash
#SBATCH --job-name=stella-setup
#SBATCH --account=gts-jli741
#SBATCH --partition=cpu-small
#SBATCH --qos=inferno
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export UV_CACHE_DIR="$PWD/.runtime/cache/uv"
export HF_HOME="$PWD/.runtime/cache/stellavla-hf"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=120
export PYTHONUNBUFFERED=1
unset PYTHONPATH

server="$PWD/.runtime/stellavla-server"
arena="$PWD/.runtime/repos/stellavla-arena"
if [[ ! -x "$server/bin/python" ]]; then
    .tools/uv venv --python .runtime/python/cpython-3.10-linux-x86_64-gnu/bin/python "$server"
fi
.tools/uv pip install --python "$server/bin/python" -r .runtime/repos/stellavla/requirements.txt
.tools/uv pip install --python "$server/bin/python" --no-deps -e .runtime/repos/stellavla
"$server/bin/python" scripts/prepare_stellavla_assets.py

test -f "$arena/envs/base/uv.lock"
cp .runtime/repos/stellavla/docker/vla-arena-env-base.pyproject.toml "$arena/envs/base/pyproject.toml"
sed -i 's/^requires-python = "==3\.11"$/requires-python = "==3.11.*"/' "$arena/pyproject.toml"
"$PWD/.tools/uv" sync --project "$arena/envs/base" --frozen --python "$PWD/.runtime/python/cpython-3.11-linux-x86_64-gnu/bin/python"
.tools/uv pip install --python "$arena/envs/base/.venv/bin/python" \
  websockets==16.0 msgpack==1.1.2 tyro==1.0.13 omegaconf==2.3.0 websocket-client==1.8.0 \
  robosuite==1.5.2 mujoco==3.9.0
.tools/uv pip freeze --python "$server/bin/python" > reports/stellavla-full-20261123/server-packages.txt
.tools/uv pip freeze --python "$arena/envs/base/.venv/bin/python" > reports/stellavla-full-20261123/simulator-packages.txt
touch reports/stellavla-full-20261123/runtime-ready
