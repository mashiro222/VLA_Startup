#!/usr/bin/env bash
# Recovery only: retain the original learner, config, manifest, seed, and run identity.
set -euo pipefail
cd /storage/scratch1/1/gliu386/VLA_Startup_critic_targets
python - <<'PY'
import os,pathlib,shutil,json,time
r=pathlib.Path('runs/rss-repair20k-20261202-C-l001')
a=r/'failed-attempts'/('before-job-'+os.environ['SLURM_JOB_ID']);a.mkdir(parents=True,exist_ok=False)
for p in list(r.iterdir()):
 if p.is_file() and p.suffix in ['.json','.jsonl','.log','.txt']:shutil.copy2(p,a/p.name)
(r/'retry-allocation.json').write_text(json.dumps(dict(job_id=os.environ['SLURM_JOB_ID'],time=time.time(),full_state_resume=(r/'checkpoints/latest.pt').exists(),archive=str(a.resolve()),config_changed=False),indent=2)+'\n')
PY
exec bash slurm/repair20k.sbatch C-l001
