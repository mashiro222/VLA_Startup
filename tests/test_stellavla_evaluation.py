"""Completion/coverage guards: crashes and repeated states must not inflate scores."""
import importlib.util
from pathlib import Path
import unittest

path=Path(__file__).resolve().parents[1]/'scripts/stellavla_full_eval.py'
spec=importlib.util.spec_from_file_location('stella_eval_test',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class CoverageGuards(unittest.TestCase):
    def setUp(self):
        self.expected=[dict(id=f's:L0:t0:i{i:02d}',suite='s',level=0,task_id=0,init_index=i,seed=100+i) for i in range(50)]
        self.rows=[dict(e,plan_sha256='hash',complete=True,success=True,steps=100,CC=0.) for e in self.expected]

    def test_complete_population(self):
        self.assertEqual(len(module.validate_rows(self.expected,self.rows,'hash')),50)

    def test_repeated_first_state_not_full_coverage(self):
        with self.assertRaises(ValueError):
            module.validate_rows(self.expected,[self.rows[0]]*50,'hash')

    def test_crash_not_counted_as_policy_failure(self):
        bad=[dict(r) for r in self.rows];bad[0].update(complete=False,success=False)
        with self.assertRaises(ValueError):module.validate_rows(self.expected,bad,'hash')
        with self.assertRaises(ValueError):module.validate_rows(self.expected,self.rows[1:],'hash')

    def test_wrong_seed_stale_plan_or_nonfinite_cost_rejected(self):
        for field,value in [('seed',42),('plan_sha256','stale'),('CC',float('nan')),('success',1),('steps',0)]:
            with self.subTest(field=field):
                bad=[dict(r) for r in self.rows];bad[0][field]=value
                with self.assertRaises(ValueError):module.validate_rows(self.expected,bad,'hash')

    def test_full_grid_is_partitioned_once(self):
        episodes=[dict(suite=s,level=l,task_id=t,init_index=i,shard=si*3+l)
                  for si,s in enumerate(module.SUITES) for l in range(3) for t in range(5) for i in range(50)]
        plan={'episodes':episodes}
        shards=[module.select_episodes(plan,i) for i in range(6)]
        self.assertEqual([len(s) for s in shards],[250]*6)
        self.assertEqual(len({module.key(e) for s in shards for e in s}),1500)
        self.assertEqual(len(module.select_episodes(plan,smoke=True)),6)


if __name__=='__main__':unittest.main()
