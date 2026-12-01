"""Register fresh repeats from frozen configs without importing ML on login nodes."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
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
    targets = [('calibration', 'B-s020'), ('B-s020', 'B-s020'),
               ('B-s030', 'B-s030'), ('B-s050', 'B-s050')]
    for name, _ in targets:
        if (ROOT / 'runs' / f'{GROUP}-{name}').exists():
            raise FileExistsError('Never overwrite an existing registered repeat')
    originals = {}
    for name in ['B-s020', 'B-s030', 'B-s050']:
        source = ROOT / 'runs' / f'rss-method-20261129-{name}'
        cfg = json.loads((source / 'config.json').read_text())
        manifest = json.loads((source / 'manifest.json').read_text())
        assert sha(source / 'config.json') == manifest['config_sha256']
        assert sha(source / 'catalog.json') == manifest['catalog_sha256']
        for rel, expected in manifest['source_sha256'].items():
            assert sha(ROOT / rel) == expected, f'Frozen source changed: {rel}'
        for row in json.loads((source / 'catalog.json').read_text()):
            for rel, field in [('bddl', 'bddl_sha256'), ('init_file', 'init_sha256')]:
                assert sha(ROOT / row[rel]) == row[field]
        assert cfg['dsrl']['branch'] == 'B'
        assert cfg['dsrl']['learner']['lambda_mode'] == 'auto'
        originals[name] = (source, cfg, manifest)
    spec = importlib.util.spec_from_file_location('repeat_tracking', ROOT / 'src/cbf_dsrl_v2/tracking.py')
    tracking = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tracking)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    calibration = ROOT / 'runs' / f'{GROUP}-calibration'
    records = []
    for name, old_name in targets:
        source, original_cfg, original_manifest = originals[old_name]
        run = ROOT / 'runs' / f'{GROUP}-{name}'
        cfg = copy.deepcopy(original_cfg)
        changes = dict(group=GROUP, variant=run.name,
                       calibration_source=str(calibration), training_hardware='H200')
        cfg['dsrl'].update(changes)
        check = copy.deepcopy(cfg)
        for key in changes:
            check['dsrl'][key] = original_cfg['dsrl'][key]
        assert check == original_cfg, 'Scientific setting changed'
        run.mkdir()
        save(run / 'config.json', cfg)
        (run / 'catalog.json').write_bytes((source / 'catalog.json').read_bytes())
        manifest = copy.deepcopy(original_manifest)
        manifest.update(config_sha256=sha(run / 'config.json'), code_commit=commit,
                        repeat_of=str(source), registration='fresh config-only repeat; no outcomes/checkpoints copied',
                        hardware_contract='H200 for calibration, training, development and final evaluation',
                        launcher_sha256={p: sha(ROOT / p) for p in [
                            'scripts/prepare_h200_repeat.py', 'slurm/rss-h200-repeat.sbatch']})
        save(run / 'manifest.json', manifest)
        tracker = tracking.LocalTracker(run, config=cfg, group=GROUP, name=run.name)
        tracker.event('prepared', manifest_sha256=sha(run / 'manifest.json'),
                      repeat_of=str(source), fresh_calibration=True,
                      changed_metadata=changes)
        records.append(dict(variant=name, run=str(run), repeat_of=str(source),
                            config_sha256=manifest['config_sha256'],
                            wandb_id=tracker.metadata['id'], changed_metadata=changes))
    save(REPORT / 'registration.json', dict(
        registered_at=datetime.now(timezone.utc).isoformat(), code_commit=commit,
        group=GROUP, runs=records, scientific_settings_equal=True,
        checkpoint_verification='full checkpoint SHA256 is enforced inside every allocated GPU phase',
        calibration='Fresh 50 H200 episodes; shared traces, separately recomputed d per sigma'))
    print(json.dumps(records, indent=2))


if __name__ == '__main__':
    main()
