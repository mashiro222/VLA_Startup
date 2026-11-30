#!/usr/bin/env bash
set -euo pipefail
cd /storage/scratch1/1/gliu386/VLA_Startup
export SLURM_SUBMIT_DIR="$PWD"
/usr/bin/python3 -S -B - <<'PY'
import sys,subprocess
from pathlib import Path
root=Path.cwd();sys.path[:0]=[str(root/'src'),str(root/'scripts')]
import arena_baseline_audit as audit
env=audit.runtime_env();env['JAX_PLATFORMS']='cpu';env['PYTHONUNBUFFERED']='1'
raise SystemExit(subprocess.call([str(root/'.runtime/arena/bin/python'),str(root/'reports/rss-official-default-reference-20261123/preflight3.py')],env=env))
PY
