#!/usr/bin/env bash
set -euo pipefail
cd /storage/scratch1/1/gliu386/VLA_Startup
export SLURM_SUBMIT_DIR="$PWD"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src:$PWD/scripts"
.runtime/arena/bin/python - <<'PY'
import json
from pathlib import Path
import time
import torch
import rss_expanded_baseline as expanded

receipt=Path('reports/pi05-checkpoint-provenance-20261123/provenance.json').resolve()
deadline=time.monotonic()+2400
print('CPU_PREPARER_READY_WAITING_FRESH_PROVENANCE',flush=True)
while True:
    if receipt.exists():
        value=json.loads(receipt.read_text())
        if value.get('passed') is True:
            break
    if time.monotonic()>deadline:
        raise TimeoutError('Fresh official provenance has not passed within40min')
    time.sleep(5)
expanded.prepare(Path('runs/rss-baseline-l0-fresh250-20261123-001').resolve(),
                 Path('.runtime/checkpoints/pi05_vla_arena-official-redownload-20261123').resolve(),receipt)
print('EXPANDED_PREPARED_FRESH_PROVENANCE_PASSED',flush=True)
PY
