"""Raw-control execution and population regressions; run in a compute allocation."""
import importlib.util
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('raw150', ROOT / 'scripts/rss_raw150_eval.py')
raw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(raw)


def test_shared_cbf_loop_cannot_enable_raw_control():
    class Env:
        def step(self, noise, *, cbf):
            self.applied_cbf = cbf
            assert noise is None
            return 'projected' if cbf else 'raw'
    env = raw.RawControl(Env())
    assert env.step(None, cbf=True) == 'raw'
    assert env.applied_cbf is False
    with pytest.raises(ValueError, match='native Gaussian'):
        env.step([0.] * 32)


def test_prepare_preserves_pairing_and_does_not_modify_reference(tmp_path):
    reference = ROOT / 'runs/rss-method-20261129-baseline'
    before = {name: (reference / name).read_bytes() for name in ('config.json', 'catalog.json', 'manifest.json')}
    run = tmp_path / 'raw'
    raw.prepare(run, reference)
    cfg = json.loads((run / 'config.json').read_text())
    ref = json.loads(before['config.json'])
    assert cfg['evaluation'] == ref['evaluation'] and cfg['filter'] == ref['filter']
    assert cfg['raw_evaluation']['apply_cbf'] is False
    rows = json.loads((run / 'paired-episodes.json').read_text())
    assert len(rows) == 150
    assert len({(x['level'], x['task_id'], x['init_index'], x['repeat']) for x in rows}) == 150
    assert all(x['seed'] == raw.episode_seed(x['level'], x['task_id'], x['init_index'], x['repeat']) for x in rows)
    assert all((reference / name).read_bytes() == content for name, content in before.items())
    raw.validate(run)
