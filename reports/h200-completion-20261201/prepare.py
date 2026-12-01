"""Register only the two missing original-version H200 comparisons."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
GROUP = 'rss-h200-completion-20261201'
REPORT = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, v):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(v, indent=2) + '\n')


def main():
    spec = importlib.util.spec_from_file_location('tracking', ROOT/'src/cbf_dsrl_v2/tracking.py')
    tracking = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tracking)
    records = []
    for variant in ['C-l100', 'raw150']:
        source = ROOT/'runs'/('rss-method-20261129-'+variant)
        run = ROOT/'runs'/(GROUP+'-'+variant)
        if run.exists():
            raise FileExistsError(run)
        old = json.loads((source/'config.json').read_text())
        manifest = json.loads((source/'manifest.json').read_text())
        assert sha(source/'config.json') == manifest['config_sha256']
        assert sha(source/'catalog.json') == manifest['catalog_sha256']
        for rel, expected in manifest['source_sha256'].items():
            assert sha(ROOT/rel) == expected, rel
        cfg = copy.deepcopy(old)
        changes = dict(group=GROUP, variant=run.name, training_hardware='H200')
        cfg['dsrl'].update(changes)
        check = copy.deepcopy(cfg)
        for k in changes:
            if k in old['dsrl']: check['dsrl'][k] = old['dsrl'][k]
            else: del check['dsrl'][k]
        assert check == old
        if variant == 'C-l100':
            assert cfg['dsrl']['learner']['lambda_mode'] == 'fixed'
            assert cfg['dsrl']['learner']['initial_lambda'] == 1.0
            launcher = 'slurm/rss-h200-repeat.sbatch'
        else:
            assert cfg['raw_evaluation']['apply_cbf'] is False
            launcher = 'slurm/rss-raw150.sbatch'
        run.mkdir()
        save(run/'config.json', cfg)
        shutil.copy2(source/'catalog.json', run/'catalog.json')
        manifest.update(config_sha256=sha(run/'config.json'),
                        code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                        repeat_of=str(source), hardware_contract='H200 for every phase',
                        launcher_sha256={launcher:sha(ROOT/launcher)},
                        registration='fresh original-version repeat; no checkpoints or outcomes copied')
        save(run/'manifest.json', manifest)
        if (source/'paired-episodes.json').exists():
            shutil.copy2(source/'paired-episodes.json', run/'paired-episodes.json')
        (run/'slurm').mkdir()
        tracker = tracking.LocalTracker(run, config=cfg, group=GROUP, name=run.name)
        tracker.event('prepared', repeat_of=str(source), scientific_settings_equal=True,
                      required_gpu='H200', learner_version='original_no_layernorm')
        records.append(dict(variant=variant,run=str(run),launcher=launcher,
                            wandb_id=tracker.metadata['id'],config_sha256=manifest['config_sha256']))
        for file in ['config.json','catalog.json','manifest.json']:
            dest=REPORT/'records'/variant/file
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(run/file,dest)
    save(REPORT/'registration.json', records)
    print(json.dumps(records,indent=2))


if __name__ == '__main__':
    main()
