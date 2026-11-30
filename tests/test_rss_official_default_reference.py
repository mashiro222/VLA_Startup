import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import rss_official_default_reference as reference


class NativeLogTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.run=Path(self.temp.name)
        self.manifest={'tasks':{f'L0-t{t}':{'prompt':f'task {t}'} for t in range(5)},
                       'states':{f'L0-t{t}':{'state_sha256':['a'*64]} for t in range(5)}}
        self.observer=reference.NativeLogRecords(self.run,self.manifest)
    def episode(self,task,trial,success=True):
        for message in [f'\nTask: task {task}',f'Starting episode {trial+1}...',
                        'Episode finished after 109 timesteps with cost 0',
                        'Episode finished with cost 0',f'Success: {success}']:
            self.observer.consume(message)
    def test_native50_task_order_counts_and_steps(self):
        for task in range(5):
            for trial in range(10):self.episode(task,trial,trial<8)
            self.observer.consume('Current task success rate: 0.8')
        self.assertEqual(len(self.observer.rows),50)
        self.assertEqual([r['successes'] for r in self.observer.task_summaries],[8]*5)
        self.assertTrue(all(r['steps']==100 and r['configured_init_index']==0 for r in self.observer.rows))
        self.assertEqual(len(json.loads((self.run/'episodes.json').read_text())),50)
    def test_infrastructure_error_never_becomes_failed_episode(self):
        with self.assertRaises(RuntimeError):self.observer.consume('Episode error: websocket timeout')
        self.assertEqual(self.observer.rows,[])
        self.assertFalse(json.loads((self.run/'infrastructure-error.json').read_text())['scored'])
    def test_native_timeout_t309_is_exactly300_control_steps(self):
        for message in ['Task: task 0','Starting episode 1...',
                        'Episode finished after 309 timesteps with cost 0',
                        'Episode finished with cost 0','Success: False']:
            self.observer.consume(message)
        self.assertEqual(self.observer.rows[0]['steps'],300)
        for message in ['Task: task 0','Starting episode 2...',
                        'Episode finished after 310 timesteps with cost 0','Episode finished with cost 0']:
            self.observer.consume(message)
        with self.assertRaises(ValueError):self.observer.consume('Success: False')
    def test_missing_cost_and_wrong_task_order_rejected(self):
        for message in ['Task: task 0','Starting episode 1...','Episode finished after 109 timesteps with cost 0']:
            self.observer.consume(message)
        with self.assertRaises(ValueError):self.observer.consume('Success: False')
        with self.assertRaises(ValueError):self.episode(1,0)
    def test_metrics_cannot_leak_from_previous_episode(self):
        self.episode(0,0)
        for message in ['Starting episode 2...','Episode finished after 109 timesteps with cost 0']:
            self.observer.consume(message)
        with self.assertRaises(ValueError):self.observer.consume('Success: True')
        self.assertEqual(len(self.observer.rows),1)
    def test_native_task_summary_cannot_score_partial_or_disagree(self):
        self.episode(0,0)
        with self.assertRaises(ValueError):self.observer.consume('Current task success rate: 1.0')
        for trial in range(1,10):self.episode(0,trial)
        with self.assertRaises(ValueError):self.observer.consume('Current task success rate: 0.9')
    def test_fallback_cannot_shadow_arena_physics_or_torch(self):
        versions={'numpy':'1.26.4','torch':'2.5.1+cpu','mujoco':'3.5.0','robosuite':'1.5.1'}
        files={n:str(ROOT/'.runtime/arena/lib/python3.11/site-packages'/n/'__init__.py') for n in versions}
        reference.require_arena_runtime({'packages':versions,'module_files':files})
        for name in versions:
            changed=dict(files);changed[name]=str(ROOT/'.runtime/server/lib/python3.11/site-packages'/name/'__init__.py')
            with self.subTest(name=name),self.assertRaises(ValueError):reference.require_arena_runtime({'packages':versions,'module_files':changed})
        wrong=dict(versions,mujoco='2.3.7')
        with self.assertRaises(ValueError):reference.require_arena_runtime({'packages':wrong,'module_files':files})

    def test_torchvision_requires_compatible_isolated_overlay(self):
        record={'packages':{'torchvision':'0.20.1+cpu'},'module_files':{'torchvision':str(reference.OVERLAY/'torchvision/__init__.py')}}
        reference.require_torchvision_runtime(record)
        record['packages']['torchvision']='0.22.0'
        with self.assertRaises(ValueError):reference.require_torchvision_runtime(record)
        record['packages']['torchvision']='0.20.1+cpu'
        record['module_files']['torchvision']=str(ROOT/'.runtime/server/lib/python3.11/site-packages/torchvision/__init__.py')
        with self.assertRaises(ValueError):reference.require_torchvision_runtime(record)

if __name__=='__main__':unittest.main()
