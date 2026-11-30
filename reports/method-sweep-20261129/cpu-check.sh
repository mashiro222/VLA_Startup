#!/usr/bin/env bash
set -euo pipefail
cd /storage/scratch1/1/gliu386/VLA_Startup
export PYTHONPATH="$PWD/src:$PWD/.runtime/cbf_deps:$PWD/.runtime/arena_audit_deps:$PWD/third_party/openpi/packages/openpi-client/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.runtime/arena/bin/python -m pytest -q tests/test_dsrl_v2.py tests/test_dsrl_protocol.py tests/test_dsrl_tracking.py tests/test_dsrl_learner.py tests/test_dsrl_env.py
.runtime/arena/bin/python - <<'PY'
import os,json,time
from pathlib import Path
Path('reports/method-sweep-20261129/cpu-tests-passed.json').write_text(json.dumps({'passed':True,'job_id':os.environ['SLURM_JOB_ID'],'time':time.time()}))
PY
