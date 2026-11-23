import faulthandler
faulthandler.dump_traceback_later(180, exit=True)
import contextlib
import importlib.util
import io
import json
import logging
from pathlib import Path
import tempfile
import sys
from types import SimpleNamespace, ModuleType
from unittest.mock import patch
import numpy as np
# Unit test only: substitute simulator/benchmark imports to avoid initializing
# PyTorch or MuJoCo on the login node. The actual official loops stay unmodified.
benchmark_stub = ModuleType('vla_arena.vla_arena.benchmark')
benchmark_stub.get_benchmark_dict = lambda: {}
env_stub = ModuleType('vla_arena.vla_arena.envs')
env_stub.OffScreenRenderEnv = object
utils_stub = ModuleType('vla_arena.vla_arena.utils.utils')
utils_stub.apply_instruction_replacement = lambda text, *args: text
utils_stub.load_replacements_dict = lambda *args: {}
for stub in (benchmark_stub, env_stub, utils_stub):
    sys.modules[stub.__name__] = stub
from vla_arena.models.openpi import evaluator as official
from arena_startup import transport

root = Path('/storage/home/hcoda1/1/gliu386/scratch/VLA_Startup')
spec = importlib.util.spec_from_file_location('audit', root / 'scripts/arena_baseline_audit.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

class Suite:
    def get_task_by_level_id(self, level, task):
        return SimpleNamespace(language=f'task {task}')

    def get_task_init_states(self, level, task):
        return np.arange(50)[:, None]

class Env:
    def reset(self):
        self.steps = 0

    def observation(self):
        image = np.arange(256*256*3, dtype=np.uint8).reshape(256, 256, 3)
        return {'agentview_image': image, 'robot0_eye_in_hand_image': image,
                'robot0_eef_pos': np.array([0.1, 0.2, 0.3]),
                'robot0_eef_quat': np.array([0.0, 0.0, 0.5, np.sqrt(0.75)]),
                'robot0_gripper_qpos': np.array([0.01, -0.01])}

    def set_init_state(self, state):
        assert state[0] == 0, state
        return self.observation()

    def step(self, action):
        if self.steps < 10:
            assert action == official.VLA_ARENA_DUMMY_ACTION
        self.steps += 1
        return self.observation(), 0, self.steps == 12, {'cost': 0, 'success': self.steps == 12}

class Client:
    broken = False
    requests = 0

    def __init__(self, *args, **kwargs): pass
    def __enter__(self): return self
    def __exit__(self, *args): pass

    def infer(self, element):
        assert '__vla_rng' not in element
        type(self).requests += 1
        if self.broken:
            raise RuntimeError('intentional preflight transport failure')
        return {'actions': np.zeros((10, 7))}

with tempfile.TemporaryDirectory(prefix='arena-baseline-test-') as tmp:
    run = Path(tmp)
    cfg = dict(task_suite_name='safety_static_obstacles', task_level=0, num_trials_per_task=10,
               seed=7, save_video_mode='none', use_local_log=False)
    (run / 'config.json').write_text(json.dumps(cfg))
    (run / 'manifest.json').write_text('{}')
    with patch.object(official.benchmark, 'get_benchmark_dict', return_value={'safety_static_obstacles': Suite}), \
         patch.object(official, 'get_vla_arena_env', side_effect=lambda task, **kw: (Env(), task.language)), \
         patch.object(transport, 'ArenaClient', Client), \
         contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        for handler in logging.getLogger().handlers:
            handler.setLevel(logging.WARNING)
        audit.evaluate(run, 12345)
        result = json.loads((run / 'summary.json').read_text())
        assert result['episodes'] == result['successes'] == Client.requests == 50, result
        assert result['adapter_image_mismatches'] == 0, result
        assert result['adapter_state_max_abs_difference'] < 1e-12, result
        assert all(r['steps'] == 2 for r in json.loads((run / 'episodes.json').read_text()))
        Client.broken = True
        try:
            audit.evaluate(run, 12345)
        except RuntimeError as error:
            assert 'intentional preflight transport failure' in str(error)
        else:
            raise AssertionError('Transport error was scored as a task failure')
print('PASS: official task/episode loops, 50 records, initial state 0, settling/action count, input equivalence, no episode RNG override, infrastructure failure abort.')
faulthandler.cancel_dump_traceback_later()
