"""Inspect every static-obstacle initial state on an allocated CPU node."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

root = Path(__file__).resolve().parents[1]
rows = [r for r in csv.DictReader((root / 'reports/preparation/arena-task-catalog.csv').open())
        if r['suite'] == 'safety_static_obstacles']
if len(rows) != 15 or {(int(r['level']), int(r['task_id'])) for r in rows} != {
        (level, task) for level in range(3) for task in range(5)}:
    raise ValueError('Incomplete task/level coverage')
result = []
for row in rows:
    path = root / row['init_file']
    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    if file_hash != row['init_sha256']:
        raise ValueError('Initial-state file changed: ' + str(path))
    states = np.asarray(torch.load(path, map_location='cpu', weights_only=False))
    if states.ndim != 2 or states.shape[0] != 50 or not np.isfinite(states).all():
        raise ValueError('Expected 50 finite initial states: ' + str(path))
    hashes = [hashlib.sha256(np.ascontiguousarray(state).tobytes()).hexdigest() for state in states]
    if len(set(hashes)) != 50:
        raise ValueError('Duplicate initial states: ' + str(path))
    result.append(dict(level=int(row['level']), task_id=int(row['task_id']), name=row['name'],
                       init_file=row['init_file'], init_sha256=file_hash, count=len(states),
                       unique_states=len(set(hashes)), shape=list(states.shape), state_hashes=hashes))
report = dict(passed=True, task_level_pairs=15, states_per_pair=50,
              episodes_per_arm=sum(row['count'] for row in result), rows=result)
output = root / 'reports/rss-pilot-20261123/full-evaluation-state-audit.json'
output.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({key: value for key, value in report.items() if key != 'rows'}))
for row in result:
    print(f"L{row['level']} task{row['task_id']}: {row['count']} states, {row['unique_states']} unique")
