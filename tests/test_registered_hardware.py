"""Hardware replication changes registration, never silently accepts a wrong GPU."""
import copy
from pathlib import Path
import sys
import pytest
from cbf_dsrl_v2.runner import require_registered_gpu
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from compare_a100_method import matched_config


@pytest.mark.parametrize('phase',['train','evaluate','calibrate'])
def test_gpu_guard_enforces_explicit_hardware_and_historical_default(phase):
    require_registered_gpu('NVIDIA H200',{},phase)
    with pytest.raises(RuntimeError):require_registered_gpu('NVIDIA A100-SXM4-80GB',{},phase)
    cfg={'training_hardware':'A100','evaluation_hardware':'A100'}
    require_registered_gpu('NVIDIA A100-SXM4-80GB',cfg,phase)
    require_registered_gpu('NVIDIA A100-PCIE-40GB',cfg,phase)
    for name in ['NVIDIA H200','NVIDIA H100','NVIDIA RTX A6000']:
        with pytest.raises(RuntimeError):require_registered_gpu(name,cfg,phase)


def test_only_hardware_identity_and_evaluation_handoff_change():
    old={'evaluation':{'horizon':300},'dsrl':{'group':'old','variant':'old',
        'training_hardware':'H200','evaluation_hardware':'H200','debug_development_only':True,
        'train_decisions':5000,'sigma_action':.3,'learner':{'initial_lambda':.01,'lambda_mode':'auto'},
        'checkpoint_milestones':[2500,5000]}}
    backup=copy.deepcopy(old);new=matched_config(old)
    assert new['dsrl']['training_hardware']==new['dsrl']['evaluation_hardware']=='A100'
    for key in ['group','variant','training_hardware','evaluation_hardware','debug_development_only']:
        new['dsrl'][key]=old['dsrl'][key]
    assert new==old==backup
