"""Reject invalid populations and cross-policy/hardware result mixing without ML imports."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import rss_checkpoint_eval as evaluation


class CoverageContract(unittest.TestCase):
    def setUp(self):
        self.episodes = [dict(level=l, task_id=t, init_index=i, repeat=0,
            seed=evaluation.episode_seed(l, t, i, 0))
            for l in range(3) for t in range(5) for i in range(40, 50)]
        self.ids = {'base_raw': 'official:pinned', 'base_cbf': 'official:pinned', 'learned_cbf': 'noise:pinned'}
        self.rows = [dict(e, arm=a, success=True, SR=1, CC=0., steps=100,
            discounted_intervention_cost=0., wall_seconds=1., mean_intervention_m=0.,
            intervention_frequency=0., solver_failures=0, hardware_identity='GPU-a',
            config_sha256='config-a', policy_identity=self.ids[a])
            for e in self.episodes for a in evaluation.ARMS]

    def aggregate(self, rows):
        return evaluation.aggregate(rows, self.episodes, self.ids, 'config-a', 'GPU-a')

    def test_complete(self):
        result = self.aggregate(self.rows)
        self.assertEqual(result['episodes_total'], 450)
        self.assertEqual(result['arms']['base_raw']['episodes'], 150)

    def test_missing(self):
        with self.assertRaises(ValueError): self.aggregate(self.rows[:-1])

    def test_duplicate_substitution(self):
        with self.assertRaises(ValueError): self.aggregate(self.rows[:-1] + [self.rows[0]])

    def test_changed_seed(self):
        self.rows[0]['seed'] += 1
        with self.assertRaises(ValueError): self.aggregate(self.rows)

    def test_changed_checkpoint(self):
        self.rows[2]['policy_identity'] = 'noise:other'
        with self.assertRaises(ValueError): self.aggregate(self.rows)

    def test_changed_gpu(self):
        self.rows[2]['hardware_identity'] = 'GPU-b'
        with self.assertRaises(ValueError): self.aggregate(self.rows)

    def test_partial_not_success(self):
        self.rows[2]['success'] = 'false'
        with self.assertRaises(ValueError): self.aggregate(self.rows)

    def test_train_state_rejected(self):
        changed = copy.deepcopy(self.episodes); changed[0]['init_index'] = 0
        with self.assertRaises(ValueError): evaluation.check_population(changed)


if __name__ == '__main__': unittest.main()
