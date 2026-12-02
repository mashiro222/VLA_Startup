"""The CBF evaluation must preserve learned noise and the paired test population."""
import importlib.util
import json
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('selectedcbf150',ROOT/'scripts/rss_selected_cbf_eval.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

def test_noise_preserved_cbf_enabled():
    noise=object()
    class Env:
        def step(self,value,*,cbf):
            assert value is noise
            self.applied_cbf=cbf
            return 'projected' if cbf else 'native'
    env=module.SelectedCBF(Env())
    assert env.step(noise,cbf=False)=='projected'
    assert env.applied_cbf is True
    with pytest.raises(ValueError,match='actor noise'):env.step(None)

def test_prepare_preserves_policy_and_grid(tmp_path):
    reference=ROOT/'runs/rss-critic-target-ln-debug-20261202'
    before={f:(reference/f).read_bytes() for f in ['config.json','catalog.json','selection.json']}
    run=tmp_path/'ablated';module.prepare(run,reference)
    cfg,_=module.validate(run)
    selected=json.loads(before['selection.json'])['selected']
    assert cfg['selected_cbf_evaluation']['selected_checkpoint']['sha256']==selected['sha256']
    assert cfg['dsrl']['baseline_only'] is False
    assert cfg['dsrl']['evaluation_deterministic']==json.loads(before['config.json'])['dsrl']['evaluation_deterministic']
    rows=json.loads((run/'paired-episodes.json').read_text())
    assert len(rows)==150
    assert {(r['level'],r['task_id'],r['init_index'],r['repeat']) for r in rows}=={(l,t,i,0) for l in range(3) for t in range(5) for i in range(10)}
    assert all((reference/f).read_bytes()==v for f,v in before.items())
