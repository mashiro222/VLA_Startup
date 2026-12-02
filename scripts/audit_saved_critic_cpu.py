"""Read-only numeric diagnostics of saved original/LN runs, without a VLA server."""
import json
import math
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from cbf_static.common import digest,save

def main():
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Use a CPU compute allocation')
    import numpy as np
    import torch
    from cbf_dsrl_v2.diagnostics import load_audit_resume,diagnose_batch,sample_without_advancing,discounted_returns
    torch.set_num_threads(4)
    output=ROOT/'reports/critic-ln-debug-20261202/cpu-audit'
    cases={'original':ROOT.parent/'VLA_Startup/runs/rss-h200-repeat-20261201-B-s030',
           'layernorm':ROOT/'runs/rss-layernorm-20261201-B-s030'}
    for label,run in cases.items():
        begin=time.monotonic();cfg=json.loads((run/'config.json').read_text())
        policy=run/'checkpoints/decisions-05000.pt';resume=run/'checkpoints/latest.pt'
        assert digest(policy)==json.loads(policy.with_suffix('.json').read_text())['sha256']
        assert digest(resume)==json.loads((run/'reload-check.json').read_text())['checkpoint_sha256']
        agent,replay,meta=load_audit_resume(resume,policy,device='cpu')
        size=replay.size;order=np.arange(size)
        if size==replay.capacity:order=np.concatenate([order[replay.position:],order[:replay.position]])
        data={k:v[order] for k,v in replay.data.items()}
        assert ((data['costs']>=0)&(data['costs']<=1)).all()
        assert np.isin(data['dones'],[0,1]).all()
        assert (data['next_obs'][data['dones'].astype(bool)]==0).all()
        returns,valid=discounted_returns(data['costs'],data['dones'],agent.config.gamma_c)
        # The feature contract appends fraction of remaining low-level controls.
        horizon=cfg['evaluation']['horizon'];k=cfg['evaluation']['replan_steps']
        remaining=np.ceil(np.clip(data['obs'][:,-1],0,1)*horizon/k-1e-5)
        bound=(1-agent.config.gamma_c**remaining)/(1-agent.config.gamma_c)
        q=[];spread=[]
        with torch.no_grad():
            for start in range(0,size,128):
                values=agent.cost_critic(torch.from_numpy(data['obs'][start:start+128]),torch.from_numpy(data['actions'][start:start+128]))
                q.extend(values.max(0).values.tolist());spread.extend((values.max(0).values-values.min(0).values).tolist())
        q=np.asarray(q);spread=np.asarray(spread)
        assert np.isfinite(q).all()
        quantiles=lambda x:dict(zip(['min','p50','p90','p99','max'],map(float,np.quantile(x,[0,.5,.9,.99,1]))))
        metrics=diagnose_batch(agent,sample_without_advancing(replay,256,agent.device))
        result=dict(case=label,job=os.environ['SLURM_JOB_ID'],device='cpu',elapsed_seconds=time.monotonic()-begin,
            checkpoint=str(policy),checkpoint_sha256=digest(policy),replay_sha256=digest(resume),
            training_decisions=meta['train_decisions'],episodes=meta['episodes'],replay_size=size,
            complete_return_rows=int(valid.sum()),terminal_rows=int(data['dones'].sum()),
            cost_quantiles=quantiles(data['costs']),cost_nonzero_fraction=float(np.mean(data['costs']>0)),
            replay_q_quantiles=quantiles(q),replay_q_above_bound_fraction=float(np.mean(q>bound+1e-4)),
            behavior_return_quantiles=quantiles(returns[valid]),
            replay_q_behavior_return_MAE=float(np.mean(np.abs(q[valid]-returns[valid]))),
            ensemble_spread_quantiles=quantiles(spread),remaining_decision_bound_quantiles=quantiles(bound),
            alpha=float(agent.alpha.detach()),lagrange_multiplier=agent.lagrange_multiplier,diagnostics=metrics,
            limitation='CPU numeric checkpoint inspection, not success evaluation. Historical replay returns are from changing behavior policies, not unbiased current-policy Q targets. Cases have different replay; causal LN comparison requires the registered fixed-replay H200 test.')
        save(output/(label+'.json'),result)
        np.savez_compressed(output/(label+'.npz'),q=q,behavior_return=returns,valid=valid,bound=bound,spread=spread)
        print(json.dumps(result),flush=True)
        del agent,replay,data
    save(output/'completed.json',dict(complete=True,job=os.environ['SLURM_JOB_ID']))

if __name__=='__main__':main()
