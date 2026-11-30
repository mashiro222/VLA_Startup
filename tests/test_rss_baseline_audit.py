"""Failure-first tests for paired audit coverage and the real upstream loop.

The integration fixture has synthetic pixels and dynamics; it is test plumbing,
never experiment evidence. Run with the Arena runtime_env import paths.
"""
import copy
import importlib.util
import json
import logging
import sys
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/rss_baseline_audit.py'
spec = importlib.util.spec_from_file_location('rss_baseline_audit', SCRIPT)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.episodes = audit.make_episodes([0], [0], [0], [1, 5], 7)
        self.manifest = {'episodes': self.episodes, 'expected_episodes': 2}
        self.rows = [dict(e, status='complete', success=True, cost=0., steps=17,
                          initial_state_sha256='state', first_input_sha256='obs', first_chunk_sha256='chunk')
                     for e in self.episodes]

    def test_partial_duplicate_extra_and_error_refuse_scores(self):
        for rows in [self.rows[:1], [self.rows[0], self.rows[0]], self.rows + [self.rows[0]]]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                audit.complete_summary(self.manifest, rows)
        broken = copy.deepcopy(self.rows)
        broken[0]['status'] = 'error'
        with self.assertRaises(ValueError):
            audit.complete_summary(self.manifest, broken)

    def test_pair_mismatch_refuses_score(self):
        for key in ['seed', 'initial_state_sha256', 'first_input_sha256', 'first_chunk_sha256']:
            with self.subTest(key=key):
                broken = copy.deepcopy(self.rows)
                broken[0][key] = 'mismatch'
                with self.assertRaises(ValueError):
                    audit.complete_summary(self.manifest, broken)
        result = audit.complete_summary(self.manifest, self.rows)
        self.assertEqual(result['matched_pairs'], 1)
        self.assertEqual([r['success_rate'] for r in result['by_K']], [1., 1.])

    def test_episode_plan_pairs_match_rng_and_cover_60(self):
        rows = audit.make_episodes([0, 1], list(range(5)), [0, 1, 2], [1, 5], 0)
        self.assertEqual(len(rows), 60)
        self.assertEqual(len({r['id'] for r in rows}), 60)
        self.assertEqual([r['replan_steps'] for r in rows[:4]], [1, 5, 5, 1])
        for left, right in zip(rows[::2], rows[1::2]):
            self.assertEqual(left['seed'], right['seed'])
        self.assertEqual(len({r['seed'] for r in rows}), 30)
        with self.assertRaises(ValueError):
            audit.make_episodes([0], [0], [0], [1], 0)

    def test_errors_caught_by_upstream_cannot_become_failures(self):
        errors = audit.EpisodeErrors()
        errors.emit(logging.LogRecord('fixture', logging.INFO, '', 0, 'Episode error: disconnected', (), None))
        with self.assertRaisesRegex(RuntimeError, 'disconnected'):
            errors.require_clean()

    def test_distribution_refuses_empty_nonfinite_and_bad_dimensions(self):
        for arr in [np.empty((0, 7)), [[float('nan')]], [1., 2.]]:
            with self.assertRaises(ValueError):
                audit.distribution(arr)
        stats = audit.distribution([[0., 10.], [2., 20.]])
        self.assertEqual(stats['p50'], [1., 15.])

    def test_explicit_rng_restarts_after_other_episode(self):
        fake_jax = SimpleNamespace(random=SimpleNamespace(wrap_key_data=lambda words: words.copy(),
                                                         key_data=lambda key: key))
        class Policy:
            def infer(self, obs):
                self._rng = self._rng + np.array([0, 1], dtype=np.uint32)
                return {'actions': np.array(self._rng)}
        wrapper = audit.SeededPolicy(Policy())
        with patch.dict(sys.modules, {'jax': fake_jax}):
            with self.assertRaises(ValueError):
                wrapper.infer({'__vla_rng': [0, -1]})
            first = wrapper.infer({'__vla_rng': [0, 77]})
            wrapper.infer({'__vla_rng': [0, 999]})
            reset = wrapper.infer({'__vla_rng': [0, 77]})
            np.testing.assert_array_equal(first['actions'], reset['actions'])
            continued = wrapper.infer({'__vla_rng': reset['__vla_rng']})
            np.testing.assert_array_equal(continued['actions'], [0, 79])


class AdapterComparisonTests(unittest.TestCase):
    def setUp(self):
        self.front = np.zeros((4, 4, 3), np.uint8)
        self.wrist = np.ones((4, 4, 3), np.uint8)
        self.state = np.arange(8, dtype=np.float64)
        self.element = {'observation/image': self.front.copy(),
                        'observation/wrist_image': self.wrist.copy(),
                        'observation/state': self.state.copy()}

    def test_real_simulator_roundoff_is_recorded_without_changing_inputs(self):
        # Measured in adapter-numerics-probe.json, failed run001's seed/state,
        # CPU simulator step18. math.acos vs numpy.arccos differs by one ULP.
        official = np.array([-.20846466056582388, 2.240863487943967e-12, 1.17327947572964,
                             3.140339335468399, .0007735038741483425, -.08922200721617796,
                             .039157975188625224, -.039157914868743426])
        adapter = official.copy()
        adapter[3:6] = [3.1403393354683984, .0007735038741483424, -.08922200721617794]
        self.element['observation/state'] = official
        before = official.copy()
        self.assertFalse(np.array_equal(adapter, official))
        result = audit.compare_adapter_inputs(self.front, self.wrist, adapter, self.element)
        self.assertFalse(result['state_exact_equal'])
        self.assertEqual(result['state_max_abs_difference'], 4.440892098500626e-16)
        np.testing.assert_array_equal(self.element['observation/state'], before)
        self.assertIs(self.element['observation/state'], official)

    def test_true_state_mismatch_is_rejected_and_both_arrays_saved(self):
        self.element['observation/state'][3] += 1e-10
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                audit.compare_adapter_inputs(self.front, self.wrist, self.state, self.element, tmp)
            diagnostic = json.loads((Path(tmp) / 'adapter-mismatch.json').read_text())
            self.assertGreater(diagnostic['state_max_abs_difference'], 1e-12)
            with np.load(Path(tmp) / 'adapter-mismatch.npz') as arrays:
                np.testing.assert_array_equal(arrays['official_state'], self.element['observation/state'])
                np.testing.assert_array_equal(arrays['adapter_state'], self.state)

    def test_images_still_require_exact_equality(self):
        for key in ['observation/image', 'observation/wrist_image']:
            bad = copy.deepcopy(self.element)
            bad[key][0, 0, 0] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.compare_adapter_inputs(self.front, self.wrist, self.state, bad)

    def test_nonfinite_and_wrong_shape_state_rejected(self):
        for invalid in [np.full(8, np.nan), np.full(8, np.inf), np.zeros((1, 8)), np.zeros(7)]:
            for which in ['adapter', 'official']:
                element = copy.deepcopy(self.element)
                state = self.state if which == 'official' else invalid
                if which == 'official':
                    element['observation/state'] = invalid
                with self.subTest(shape=invalid.shape, which=which), self.assertRaises(ValueError):
                    audit.compare_adapter_inputs(self.front, self.wrist, state, element)


class OfficialLoopTests(unittest.TestCase):
    def test_real_official_loop_with_fake_env_preserves_pair_and_error_gate(self):
        from vla_arena.models.openpi import evaluator as official
        name = 'pick_the_apple_and_place_it_on_the_plate_0'
        task = SimpleNamespace(language='pick the apple and place it on the plate',
                               problem_folder='safety_static_obstacles', level=0, bddl_file=name + '.bddl',
                               init_states_file=name + '.pruned_init')
        state = np.arange(20, dtype=np.float64)
        suite = SimpleNamespace(get_task_by_level_id=lambda level, task_id: task,
                                get_task_init_states=lambda level, task_id: [state])
        seed_calls = []

        class FixtureEnv:
            def __init__(self):
                self.env = SimpleNamespace(control_freq=20)
                ctrl = type('OperationalSpaceController', (), {})()
                ctrl.input_min = np.full(6, -1.)
                ctrl.input_max = np.full(6, 1.)
                ctrl.output_min = np.array([-.05] * 3 + [-.5] * 3)
                ctrl.output_max = -ctrl.output_min
                ctrl.input_type = 'delta'
                ctrl.input_ref_frame = 'world'
                ctrl._goal_update_mode = 'achieved'
                self.robots = [SimpleNamespace(part_controllers={'right': ctrl})]
                self.t = 0

            def seed(self, seed):
                seed_calls.append(seed)

            def reset(self):
                self.t = 0

            def observation(self):
                frame = np.arange(256 * 256 * 3, dtype=np.uint8).reshape(256, 256, 3)
                return {'agentview_image': frame, 'robot0_eye_in_hand_image': frame.copy(),
                        'robot0_eef_pos': np.array([.1 + .001 * self.t, .2, .3]),
                        'robot0_eef_quat': np.array([0., 0., 0., 1.]),
                        'robot0_gripper_qpos': np.array([.02, .02])}

            def set_init_state(self, init):
                np.testing.assert_array_equal(init, state)
                return self.observation()

            def step(self, action):
                self.t += 1
                return self.observation(), 0., self.t == 17, {'cost': 0., 'success': self.t == 17}

            def close(self):
                pass

        class FixturePolicy:
            def infer(self, obs):
                seed = int(obs['__vla_rng'][1])
                chunk = np.random.default_rng(seed).uniform(-.1, .1, (10, 7))
                return {'actions': chunk, '__vla_rng': [0, (seed + 1) % 2**32]}

        episodes = audit.make_episodes([0], [0], [0], [1, 5], 0)
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            manifest = {'episodes': episodes, 'expected_episodes': 2,
                        'tasks': {'L0-t0': {'bddl': str(Path(official.get_vla_arena_path('bddl_files')) /
                                                       task.problem_folder / 'level_0' / task.bddl_file),
                                            'init_file': str(Path(official.get_vla_arena_path('init_states')) /
                                                             task.problem_folder / 'level_0' / task.init_states_file)}}}
            audit.save(run / 'manifest.json', manifest)
            rows = []
            # Pre-mark both outcome groups to avoid requiring an ffmpeg binary in unit tests.
            saved = {(0, 0, k, success) for k in [1, 5] for success in [False, True]}
            with patch.object(official, 'get_vla_arena_env', side_effect=lambda *a, **kw: (FixtureEnv(), task.language)):
                for ep in episodes:
                    cfg = official.GenerateConfig(replan_steps=ep['replan_steps'])
                    rows.append(audit.run_one(run, ep, cfg, suite, FixturePolicy(), manifest, saved))
            audit.check_pair(*rows)
            self.assertEqual(seed_calls, [episodes[0]['seed']] * 2)
            self.assertEqual([r['steps'] for r in rows], [7, 7])
            self.assertEqual([r['inference_calls'] for r in rows], [7, 2])
            self.assertTrue(all(r['success'] for r in rows))
            self.assertEqual(audit.summarize(run)['episodes'], 2)
            for row in rows:
                with np.load(run / 'episodes' / row['id'] / 'trace.npz') as trace:
                    np.testing.assert_allclose(trace['states_after'][:, 0] - trace['states_before'][:, 0], .001)
                    np.testing.assert_array_equal(trace['rng_inputs'][0], [0, row['seed']])
            (run / 'episodes' / rows[0]['id'] / 'trace.npz').write_bytes(b'corruption')
            with self.assertRaisesRegex(ValueError, 'Trace changed'):
                audit.load_records(run, manifest)


if __name__ == '__main__':
    unittest.main()
