import math
import pytest
from cbf_dsrl_v2.protocol import discounted_cost,select_checkpoint,evaluation_grid


def test_cost_matches_partial_chunk_and_discount():
    corrections=[0.,.5,0.,.5,0.,.5]
    c=1-math.exp(-1)
    assert discounted_cost(corrections,.5,5,.9)==pytest.approx(2*c/5+.9*c)
    assert discounted_cost(corrections,.2,5,.9)>discounted_cost(corrections,.5,5,.9)


def candidate(milestone,safe=.8,sr=.9,cc=.1,correction=.2):
    return {'milestone':milestone,'summary':{'complete':True,'episodes':100,'by_level':{'0':{},'1':{}},
        'safe_SR':safe,'SR':sr,'CC':cc,'mean_intervention_action':correction}}


def test_selection_safe_success_first_and_no_cost_gaming():
    a=candidate(2500);b=candidate(5000,safe=.7,sr=1.,cc=0,correction=0)
    assert select_checkpoint([a,b]) is a
    assert select_checkpoint([candidate(5000),a]) is a
    with pytest.raises(ValueError):select_checkpoint([{'milestone':2500,'summary':{'complete':True,'episodes':150,'by_level':{'0':{},'1':{},'2':{}}}}])


def test_grid_disjoint_and_calibration_repeats():
    d=dict(train_levels=[1],calibration_init_indices=list(range(10,15)),calibration_repeats=[0,1],
        dev_init_indices=list(range(40,50)),eval_levels=[0,1,2],eval_init_indices=list(range(10)),
        evaluation_repeats=[0],tasks=list(range(5)))
    calib=evaluation_grid(d,'budget_calibration');dev=evaluation_grid(d,'dev-02500');test=evaluation_grid(d,'test')
    assert (len(calib),len(dev),len(test))==(50,100,150)
    assert not set(dev)&set(test)
    assert all(x[0]!=2 for x in dev)


def test_candidate_recovery_at_final_boundary(tmp_path):
    import torch
    from cbf_dsrl_v2.checkpointing import ensure_candidates
    class Agent:
        def save(self,path,metadata):
            path.parent.mkdir(parents=True,exist_ok=True)
            torch.save({'metadata':metadata},path)
    meta={'train_decisions':5031,'config_sha256':'example'}
    path=tmp_path/'checkpoints/decisions-05000.pt'
    Agent().save(path,meta) # crash after candidate saved, before JSON receipt
    assert not path.with_suffix('.json').exists()
    ensure_candidates(tmp_path,Agent(),meta,[5000],60)
    assert path.with_suffix('.json').exists()
    ensure_candidates(tmp_path,Agent(),meta,[5000],60)
    with pytest.raises(ValueError,match='historical'):
        ensure_candidates(tmp_path,Agent(),meta,[2500,5000],60)


def test_candidate_missing_after_final_resume_bundle(tmp_path):
    import torch
    from cbf_dsrl_v2.checkpointing import ensure_candidates
    class Agent:
        def save(self,path,metadata):
            path.parent.mkdir(parents=True,exist_ok=True)
            torch.save({'metadata':metadata},path)
    assert ensure_candidates(tmp_path,Agent(),{'train_decisions':5020,'config_sha256':'ok'},[5000],60)==[5000]
    assert (tmp_path/'checkpoints/decisions-05000.json').is_file()
