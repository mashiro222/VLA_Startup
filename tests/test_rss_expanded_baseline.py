import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import rss_expanded_baseline as expanded


class ExpandedCoverageTests(unittest.TestCase):
    def setUp(self):
        self.csv=[dict(level=str(l),task_id=str(t),init_index=str(i),repeat='0',seed=str(10000*l+100*t+i))
                  for l in range(3) for t in range(5) for i in range(50)]

    def test_all250_states_and_formal_seeds_preserved(self):
        episodes=expanded.episode_plan(self.csv)
        self.assertEqual(len(episodes),250)
        self.assertEqual([e['task_id'] for e in episodes[:5]],list(range(5)))
        for row in episodes:
            self.assertEqual(row['seed'],100*row['task_id']+row['init_index'])
            self.assertEqual(row['replan_steps'],5)
        for invalid in [self.csv[:-1],self.csv+[self.csv[0]],self.csv[:-1]+[self.csv[0]]]:
            with self.assertRaises(ValueError): expanded.episode_plan(invalid)

    def test_summary_refuses_partial_duplicates_and_errors(self):
        episodes=expanded.episode_plan(self.csv)
        rows=[dict(e,status='complete',success=True,task='fixture',cost=0.,steps=100,
                   termination='success',final_info={},video=None) for e in episodes]
        manifest={'episodes':episodes}
        result=expanded.complete_summary(manifest,rows)
        self.assertEqual(result['overall']['successes'],250)
        self.assertEqual([r['episodes'] for r in result['by_task']],[50]*5)
        for invalid in [rows[:-1],rows[:-1]+[rows[0]],rows+[rows[0]]]:
            with self.assertRaises(ValueError): expanded.complete_summary(manifest,invalid)
        broken=copy.deepcopy(rows); broken[0]['status']='error'
        with self.assertRaises(ValueError): expanded.complete_summary(manifest,broken)

    def test_wilson_known_interval_and_invalid_counts(self):
        low,high=expanded.wilson(40,50)
        self.assertAlmostEqual(low,.6696289407,places=8)
        self.assertAlmostEqual(high,.8875624998,places=8)
        for counts in [(0,0),(51,50),(-1,50)]:
            with self.assertRaises(ValueError): expanded.wilson(*counts)

    def test_provenance_missing_failed_wrong_path_and_revision_rejected(self):
        checkpoint=Path('/tmp/fresh-fixture')
        trusted=json.loads((ROOT/'config/cbf_static/checkpoint.json').read_text())['files']
        files=[dict(path=r['path'],bytes=1,sha256='a'*64) for r in trusted]
        good=dict(passed=True,repo_id='VLA-Arena/pi05-vla-arena-finetuned',
                  revision='31bbab4bcdeee70c99797ef50c083d24f1def528',fresh_snapshot_path=str(checkpoint),
                  original_vs_fresh_equal=True,files=files)
        self.assertEqual(expanded.validate_receipt(good,checkpoint),files)
        for key,value in [('passed',False),('revision','wrong'),('fresh_snapshot_path','/tmp/other'),
                          ('files',[]),('files',files[:2]),('files',files[:-1]+[files[0]]),
                          ('remote_inference_paths',[expanded.NORM_RELATIVE,'params/_METADATA'])]:
            broken=dict(good,**{key:value})
            with self.subTest(key=key),self.assertRaises(ValueError): expanded.validate_receipt(broken,checkpoint)

    def test_final_receipt_git_blob_digest_verified_from_file(self):
        trusted=json.loads((ROOT/'config/cbf_static/checkpoint.json').read_text())['files']
        with tempfile.TemporaryDirectory() as directory:
            checkpoint=Path(directory)
            data=b'fresh official fixture'
            sha256=hashlib.sha256(data).hexdigest()
            blob_sha1=hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
            files=[dict(path=r['path'],bytes=len(data),sha256=sha256,
                        official_digest_kind='git_blob_sha1',official_digest=blob_sha1,
                        fresh_matches_official=True) for r in trusted]
            for row in files:
                path=checkpoint/row['path']; path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(data)
            receipt=dict(passed=True,repo_id='VLA-Arena/pi05-vla-arena-finetuned',
                         revision='31bbab4bcdeee70c99797ef50c083d24f1def528',fresh_snapshot_path=str(checkpoint),
                         original_vs_fresh_equal=True,files=files,
                         official_files=[dict(path=r['path'],bytes=len(data),digest_kind='git_blob_sha1',digest=blob_sha1) for r in trusted])
            self.assertEqual(len(expanded.validate_receipt(receipt,checkpoint)),17)
            (checkpoint/files[0]['path']).write_bytes(b'corrupted checkpoint')
            with self.assertRaises(ValueError): expanded.validate_receipt(receipt,checkpoint)


if __name__=='__main__': unittest.main()
