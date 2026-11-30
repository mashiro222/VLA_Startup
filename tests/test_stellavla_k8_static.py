"""Reject K8 comparisons with changed populations, stale results or a dead K knob."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import stellavla_k8_static as k8


class K8Design(unittest.TestCase):
    def setUp(self):
        self.base=json.loads((k8.BASE/'plan.json').read_text())
        self.plan=copy.deepcopy(self.base)
        self.plan['episodes']=[e for e in self.base['episodes'] if e['suite']==k8.SUITE]
        self.plan.update(expected_episodes=750,baseline_plan_sha256=k8.BASE_HASH)
        self.plan['protocol'].update(replan_steps=8,model_specific='Stella input256/H8; render256 and executedK8')

    def test_exact_static_partition_and_design(self):
        k8.validate_design(self.plan,self.base)
        self.assertEqual([len(k8.select(self.plan,i)) for i in range(3)],[250]*3)
        self.assertEqual(len({e['id'] for i in range(3) for e in k8.select(self.plan,i)}),750)

    def test_repeated_missing_or_changed_state_rejected(self):
        for field,value in [('seed',42),('init_index',49),('bddl_sha256','wrong')]:
            with self.subTest(field=field):
                bad=copy.deepcopy(self.plan);bad['episodes'][0][field]=value
                with self.assertRaises(ValueError):k8.validate_design(bad,self.base)
        bad=copy.deepcopy(self.plan);bad['episodes'][1]=bad['episodes'][0]
        with self.assertRaises(ValueError):k8.validate_design(bad,self.base)

    def test_unrequested_protocol_changes_rejected(self):
        for field,value in [('replan_steps',5),('horizon',400),('context_demo',False)]:
            with self.subTest(field=field):
                bad=copy.deepcopy(self.plan);bad['protocol'][field]=value
                with self.assertRaises(ValueError):k8.validate_design(bad,self.base)
        bad=copy.deepcopy(self.plan);bad['required_packages']['mujoco']='3.9.0'
        with self.assertRaises(ValueError):k8.validate_design(bad,self.base)

    def test_execution_prefix_is_live_and_cache_is_fresh(self):
        ep=self.plan['episodes'][0]
        row=dict(ep,complete=True,success=True,CC=0.,safe_success=True,steps=21,calls=3,plan_sha256='new')
        k8.validate_result(ep,row,'new',8)
        for patch in [dict(calls=5),dict(plan_sha256='K5'),dict(complete=False),dict(safe_success=False)]:
            with self.subTest(patch=patch):
                with self.assertRaises(ValueError):k8.validate_result(ep,dict(row,**patch),'new',8)


if __name__=='__main__':unittest.main()
