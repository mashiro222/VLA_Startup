"""Boundary failures and behavior with an injected decoder, no GPU initialization."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cbf_dsrl.server import FrozenPolicyRPC, noise_chunk, norm_comparison


class ServerBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        def decode(obs, rng, noise):
            self.calls.append(noise)
            values = np.ones((10, 7)) if noise is None else noise[:, :7]
            return {'actions': values}, rng + np.uint32(1)
        self.server = FrozenPolicyRPC(decode, lambda obs: np.arange(4),
            lambda obs, rng: {'status': 'ok'}, feature_dim=4)
        self.obs = {'observation/image': np.zeros((224, 224, 3), np.uint8),
                    'observation/wrist_image': np.zeros((224, 224, 3), np.uint8),
                    'observation/state': np.zeros(8), 'prompt': 'pick cup', '__vla_rng': [0, 42]}

    def test_rejects_known_broken_noise(self):
        for value in [np.zeros((10, 32)), np.zeros(7), np.full(32, np.nan), np.full(32, 1.001)]:
            with self.subTest(shape=np.shape(value)), self.assertRaises(ValueError):
                self.server.infer(dict(self.obs, __dsrl_noise=value))
        self.assertEqual(self.calls, [])

    def test_rejects_privileged_observation(self):
        with self.assertRaisesRegex(ValueError, 'only observable'):
            self.server.infer(dict(self.obs, obstacle_centers=np.zeros((1, 3))))

    def test_rejects_float_images_and_bad_rng(self):
        with self.assertRaises(ValueError):
            self.server.infer(dict(self.obs, **{'observation/image': np.zeros((224, 224, 3))}))
        for key in [[-1, 2], [0.0, 2.0], [0, 2**32], [1]]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.server.infer(dict(self.obs, __vla_rng=key))

    def test_bounded_noise_reaches_decoder_and_changes_action(self):
        zeros = self.server.infer(dict(self.obs, __dsrl_noise=np.zeros(32)))
        ones = self.server.infer(dict(self.obs, __dsrl_noise=np.ones(32)))
        self.assertFalse(np.array_equal(zeros['actions'], ones['actions']))
        self.assertEqual(self.calls[-1].shape, (10, 32))
        np.testing.assert_array_equal(self.calls[-1], np.ones((10, 32)))

    def test_baseline_does_not_override_official_gaussian(self):
        out = self.server.infer(self.obs)
        self.assertIsNone(self.calls[-1])
        self.assertEqual(out['__vla_rng'], [1, 43])

    def test_features_dont_decode_or_advance_rng(self):
        out = self.server.infer(dict(self.obs, __dsrl_op='features'))
        self.assertEqual(out['__vla_rng'], self.obs['__vla_rng'])
        np.testing.assert_array_equal(out['features'], np.arange(4))
        self.assertEqual(self.calls, [])

    def test_invalid_features_fail(self):
        for invalid in [np.zeros(3), np.full(4, np.nan)]:
            self.server._features = lambda obs: invalid
            with self.assertRaises(ValueError):
                self.server.infer(dict(self.obs, __dsrl_op='features'))

    def test_unknown_operation_or_noninfer_noise_fails(self):
        for operation in ['bad', 'features', 'audit']:
            with self.assertRaises(ValueError):
                self.server.infer(dict(self.obs, __dsrl_op=operation, __dsrl_noise=np.zeros(32)))

    def test_decoder_shape_failure(self):
        self.server._infer = lambda *args: ({'actions': np.zeros((10, 32))}, [0, 0])
        with self.assertRaises(ValueError):
            self.server.infer(self.obs)

    def test_norm_comparison_checks_data_and_known_mismatch(self):
        def stats(n):
            return SimpleNamespace(mean=np.zeros(n), std=np.ones(n), q01=-np.ones(n), q99=np.ones(n))
        a = {'state': stats(8), 'actions': stats(7)}
        b = {'state': stats(8), 'actions': stats(7)}
        b['actions'].mean[0] = 2
        result = norm_comparison(a, b)
        self.assertFalse(result['actions']['mean']['identical'])
        with self.assertRaises(ValueError):
            norm_comparison({}, {})
        b['state'].std[0] = np.nan
        with self.assertRaises(ValueError):
            norm_comparison(a, b)


if __name__ == '__main__':
    unittest.main()
