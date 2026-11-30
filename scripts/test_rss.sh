#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"
exec .runtime/arena/bin/python - <<'PY'
import subprocess
from cbf_static.common import environment
from pathlib import Path
root=Path.cwd()
env=environment()
# Evaluator import extras are isolated from the base simulator environment.
env['PYTHONPATH']=str(root/'.runtime/arena_audit_deps')+':'+str(root/'.runtime/repos/vla_arena/vla_arena/models/openpi/packages/openpi-client/src')+':'+env['PYTHONPATH']
raise SystemExit(subprocess.call([str(root/'.runtime/arena/bin/python'),'-m','pytest',
    'tests/test_dsrl_env.py','tests/test_dsrl_server.py','tests/test_dsrl_learner.py',
    'tests/test_rss_baseline_audit.py','tests/cbf_static','-q'],env=env))
PY
