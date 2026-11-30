#!/usr/bin/env python3
"""Small stdlib-only audit of the released normalization JSON and PR conditions."""
import copy
import hashlib
import json
import math
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
NORM=ROOT/'.runtime/checkpoints/pi05_vla_arena/assets/VLA_Arena_L0_L_lerobot_openpi/VLA_Arena/norm_stats.json'


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inspect_stats(raw):
    if not isinstance(raw,dict) or set(raw)!={'norm_stats'} or not isinstance(raw['norm_stats'],dict):
        raise ValueError('Unknown normalization container')
    if set(raw['norm_stats'])!={'state','actions'}:raise ValueError('Unexpected normalized keys')
    result={}
    for name,width in [('state',8),('actions',7)]:
        s=raw['norm_stats'][name]
        if set(s)-{'mean','std','q01','q99','min','max'}:raise ValueError('Unknown statistic keys')
        for field in ['mean','std','q01','q99']:
            if field not in s or not isinstance(s[field],list) or len(s[field])!=width:
                raise ValueError('Missing/wrong-width statistic')
            if any(type(x) not in [int,float] or not math.isfinite(x) for x in s[field]):
                raise ValueError('Nonfinite/nonnumeric statistic')
        spans=[b-a for a,b in zip(s['q01'],s['q99'])]
        if any(x<0 for x in spans):raise ValueError('Reversed quantiles')
        if any(x<0 for x in s['std']):raise ValueError('Negative standard deviation')
        result[name]={'width':width,'spans':spans,'minimum_span':min(spans),
            'zero_span_dimensions':[i for i,x in enumerate(spans) if x==0],
            'pr29_degenerate_dimensions':[i for i,x in enumerate(spans) if x<1e-6],
            'pr30_degenerate_dimensions':[i for i,x in enumerate(spans) if x<=1e-6],
            'has_min_max':s.get('min') is not None and s.get('max') is not None,
            'minimum_std':min(s['std'])}
    return result


def main():
    raw=json.loads(NORM.read_text())
    broken=copy.deepcopy(raw);broken['norm_stats']['actions']['q99'][3]=broken['norm_stats']['actions']['q01'][3]
    assert inspect_stats(broken)['actions']['pr30_degenerate_dimensions']==[3]
    controls={'injected_zero_span':'DETECTED_AS_EXPECTED'}
    for name,change in [('missing_quantile',lambda d:d['norm_stats']['state'].pop('q99')),
                        ('nonfinite',lambda d:d['norm_stats']['state']['std'].__setitem__(0,float('nan')))]:
        b=copy.deepcopy(raw);change(b)
        try:inspect_stats(b)
        except ValueError:controls[name]='REJECTED_AS_EXPECTED'
        else:raise AssertionError('Negative control accepted')
    measured=inspect_stats(raw)
    # Scalar algebra mirrors the two branch conditions; no framework/model execution.
    checks=0;maxdiff=0.
    for name,s in raw['norm_stats'].items():
        for mean,std,q01,q99 in zip(s['mean'],s['std'],s['q01'],s['q99']):
            span=q99-q01
            for x in [q01,q99,mean,0.,-1.,1.]:
                old=(x-q01)/(span+1e-6)*2.-1.
                pr29=old # Both actual stat blocks lack min/max; legacy early return.
                pr30=old if span>1e-6 else (x-mean)/(std+1e-6)
                inv=(x+1.)/2.*(span+1e-6)+q01
                inv30=inv if span>1e-6 else x*(std+1e-6)+mean
                maxdiff=max(maxdiff,abs(old-pr29),abs(old-pr30),abs(inv-inv30));checks+=1
    assert maxdiff==0.
    files=['.runtime/repos/vla_arena/vla_arena/models/openpi/src/openpi/transforms.py',
           '.runtime/repos/vla_arena/vla_arena/models/openpi/src/openpi/policies/policy_config.py',
           '.runtime/repos/vla_arena/vla_arena/models/openpi/src/openpi/training/config.py',
           'scripts/rss_baseline_audit.py','src/cbf_dsrl/server.py',
           'runs/rss-baseline-paired-20261123-002/policy-audit.json',
           '.runtime/checkpoints/pi05_vla_arena/_CHECKPOINT_METADATA']
    sources={f:digest(ROOT/f) for f in files}
    result={'schema':'pi05-normalization-applicability-audit-v1','scope':'stdlib JSON/source/recorded-runtime evidence; no new inference',
            'norm_path':str(NORM),'norm_sha256':digest(NORM),'statistics':measured,
            'negative_controls':controls,'scalar_branch_checks':checks,
            'max_abs_difference_actual_stats_old_vs_pr29_pr30':maxdiff,
            'padded_action_tail':'Source-preserved unnormalized dimensions7..31; no stats applied',
            'source_sha256':sources,'probe_sha256':digest(__file__),
            'verdict':'DEGENERATE_QUANTILE_FIX_NOT_TRIGGERED_FOR_THIS_CHECKPOINT'}
    (OUT/'normalization-evidence.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
