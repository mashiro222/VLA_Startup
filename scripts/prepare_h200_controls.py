"""Extend the registered H200 repeats with fresh A and fixed-lambda controls."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
GROUP = 'rss-h200-repeat-20261201'
REPORT = ROOT / 'reports/h200-repeat-20261201'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def main():
    registration = json.loads((REPORT/'registration.json').read_text())
    targets = [('C-l010', 'C', 'fixed', .1), ('A', 'A', 'off', 0.)]
    originals = {}
    for name, branch, mode, coefficient in targets:
        run = ROOT/'runs'/f'{GROUP}-{name}'
        assert not run.exists(), 'Never overwrite an existing registered run'
        assert not any(x['variant'] == name for x in registration['runs'])
        source = ROOT/'runs'/f'rss-method-20261129-{name}'
        cfg = json.loads((source/'config.json').read_text())
        m = json.loads((source/'manifest.json').read_text())
        assert sha(source/'config.json') == m['config_sha256']
        assert sha(source/'catalog.json') == m['catalog_sha256']
        for rel, expected in m['source_sha256'].items():
            assert sha(ROOT/rel) == expected, rel
        for row in json.loads((source/'catalog.json').read_text()):
            for rel, field in [('bddl', 'bddl_sha256'), ('init_file', 'init_sha256')]:
                assert sha(ROOT/row[rel]) == row[field]
        assert cfg['dsrl']['branch'] == branch
        assert cfg['dsrl']['learner']['lambda_mode'] == mode
        assert cfg['dsrl']['learner']['initial_lambda'] == coefficient
        assert cfg['dsrl']['sigma_action'] == .5
        originals[name] = (source, cfg, m)
    spec = importlib.util.spec_from_file_location('control_tracking', ROOT/'src/cbf_dsrl_v2/tracking.py')
    tracking = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tracking)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    added = []
    for name, branch, mode, coefficient in targets:
        source, old_cfg, old_manifest = originals[name]
        run = ROOT/'runs'/f'{GROUP}-{name}'
        cfg = copy.deepcopy(old_cfg)
        changes = dict(group=GROUP, variant=run.name, training_hardware='H200',
                       calibration_source=str(ROOT/'runs'/f'{GROUP}-calibration'))
        cfg['dsrl'].update(changes)
        check = copy.deepcopy(cfg)
        for key in changes:
            check['dsrl'][key] = old_cfg['dsrl'][key]
        assert check == old_cfg, 'Scientific settings changed'
        run.mkdir()
        save(run/'config.json', cfg)
        shutil.copy2(source/'catalog.json', run/'catalog.json')
        manifest = copy.deepcopy(old_manifest)
        manifest.update(config_sha256=sha(run/'config.json'), code_commit=commit,
                        repeat_of=str(source), registration='fresh control; no outcomes/checkpoints copied',
                        hardware_contract='H200 for training, development and final evaluation',
                        budget_calibration='not used by fixed/off lambda',
                        launcher_sha256={p: sha(ROOT/p) for p in [
                            'scripts/prepare_h200_controls.py', 'slurm/rss-h200-repeat.sbatch']})
        save(run/'manifest.json', manifest)
        tracker = tracking.LocalTracker(run, config=cfg, group=GROUP, name=run.name)
        tracker.event('prepared', manifest_sha256=sha(run/'manifest.json'), repeat_of=str(source),
                      changed_metadata=changes, budget_calibration_required=False)
        item = dict(variant=name, run=str(run), repeat_of=str(source),
                    config_sha256=manifest['config_sha256'], wandb_id=tracker.metadata['id'],
                    changed_metadata=changes, budget_calibration_required=False)
        added.append(item)
        for filename in ['config.json', 'manifest.json', 'catalog.json']:
            dst = REPORT/'records'/name/filename
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(run/filename, dst)
    registration['runs'].extend(added)
    registration['extension_registered_at'] = datetime.now(timezone.utc).isoformat()
    registration['extension_code_commit'] = commit
    save(REPORT/'registration.json', registration)
    print(json.dumps(added, indent=2))


if __name__ == '__main__':
    main()
