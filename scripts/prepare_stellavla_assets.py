"""Fetch the pinned public release and record content identities on a CPU allocation."""
import hashlib
import json
import os
from pathlib import Path
import tarfile

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
STELLA_REV = '46d0cf698cacacc02edcf5301a7f30547e9b8cdb'
QWEN_REV = 'ebb281ec70b05090aa6165b016eac8ec08e71b17'


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    target = ROOT / '.runtime/checkpoints/stellavla'
    backbone = ROOT / '.runtime/checkpoints/stellavla-qwen3-vl-4b'
    snapshot_download('StellarEdge/StellaVLA', revision=STELLA_REV,
                      allow_patterns=['vla-arena/*'], local_dir=target, max_workers=4)
    snapshot_download('Qwen/Qwen3-VL-4B-Instruct', revision=QWEN_REV,
                      ignore_patterns=['README.md', '.gitattributes'], local_dir=backbone,
                      max_workers=4)
    pack = ROOT / '.runtime/stellavla-demo-pack'
    if not (pack / 'manifest.json').exists():
        extracted = ROOT / '.runtime/stellavla-demo-extracted'
        extracted.mkdir(exist_ok=True)
        with tarfile.open(target / 'vla-arena/demo/demo_pack.tar') as archive:
            archive.extractall(extracted, filter='data')
        manifests = list(extracted.rglob('manifest.json'))
        if len(manifests) != 1:
            raise ValueError(f'Expected one demo manifest, found {manifests}')
        manifests[0].parent.rename(pack)
    files = [p for base in (target, backbone, pack) for p in base.rglob('*')
             if p.is_file() and '.cache' not in p.parts]
    records = {}
    for p in sorted(files):
        records[str(p.relative_to(ROOT))] = {'bytes': p.stat().st_size, 'sha256': sha256(p)}
        print('verified', p.relative_to(ROOT), flush=True)
    result = {'stella_revision': STELLA_REV, 'qwen_revision': QWEN_REV, 'files': records}
    dest = ROOT / 'reports/stellavla-full-20261123/assets.json'
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix('.tmp')
    temp.write_text(json.dumps(result, indent=2) + '\n')
    temp.replace(dest)
    print(json.dumps({'ready': True, 'files': len(records), 'bytes': sum(x['bytes'] for x in records.values())}))


if __name__ == '__main__':
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Run asset preparation on an allocated node')
    main()
