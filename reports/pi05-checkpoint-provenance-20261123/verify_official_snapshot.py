"""Independently verify pi0.5 inference files against fresh pinned HF metadata.

Run on one allocated CPU. Preserve the installed checkpoint. Download an isolated
inference snapshot with force_download=True and a new cache. Optimizer/train_state
files are intentionally excluded because official inference loads params/assets.
"""
from datetime import datetime, timezone
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
REPORT = Path(__file__).resolve().parent
REPO_ID = 'VLA-Arena/pi05-vla-arena-finetuned'
REVISION = '31bbab4bcdeee70c99797ef50c083d24f1def528'
ORIGINAL = ROOT / '.runtime/checkpoints/pi05_vla_arena'
FRESH = ROOT / '.runtime/checkpoints/pi05_vla_arena-official-redownload-20261123'
CACHE = ROOT / '.runtime/cache/pi05-provenance-20261123'
PATTERNS = ['assets/**', 'params/**', '_CHECKPOINT_METADATA']


def now():
    return datetime.now(timezone.utc).isoformat()


def save(name, value):
    path = REPORT / name
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def event(kind, **details):
    row = dict(time_utc=now(), event=kind, **details)
    with (REPORT / 'events.jsonl').open('a') as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps(row, ensure_ascii=False), flush=True)


def hashes(path):
    size = path.stat().st_size
    sha256 = hashlib.sha256()
    blob = hashlib.sha1(f'blob {size}\0'.encode())
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            sha256.update(block)
            blob.update(block)
    return dict(bytes=size, sha256=sha256.hexdigest(), git_blob_sha1=blob.hexdigest())


def remote_match(actual, remote):
    return (actual['bytes'] == remote['bytes']
            and actual[remote['digest_kind']] == remote['digest'])


def main():
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Requires an existing Slurm allocation')
    if FRESH.exists() or CACHE.exists():
        raise FileExistsError('Isolation requires new fresh snapshot and cache directories')
    started = time.monotonic()
    result = dict(schema='pi05-official-provenance-v1', passed=False, status='running',
        repo_id=REPO_ID, revision=REVISION, original_snapshot_path=str(ORIGINAL),
        fresh_snapshot_path=str(FRESH), isolated_cache_path=str(CACHE),
        started_utc=now(), job_id=os.environ['SLURM_JOB_ID'], host=socket.gethostname(),
        force_download=True, download_workers=1, cpu_budget=1,
        inference_patterns=PATTERNS, files=[], original_vs_fresh_equal=False,
        model_forward_performed=False, errors=[],
        original_checkpoint_modified=False,
        limitations=['Verifies released file identity, not training-data or model-quality correctness',
            'train_state optimizer files are excluded; inference uses params, assets and checkpoint metadata'])
    save('provenance.json', result)
    try:
        api_url = f'https://huggingface.co/api/models/{REPO_ID}/revision/{REVISION}?blobs=true'
        request = urllib.request.Request(api_url, headers={'Cache-Control': 'no-cache', 'Accept': 'application/json'})
        with urllib.request.urlopen(request, timeout=120) as response:
            raw = response.read()
            receipt = dict(url=api_url, fetched_utc=now(), status=response.status,
                final_url=response.url, headers={key: response.headers.get(key)
                    for key in ('Date', 'ETag', 'X-Repo-Commit', 'Content-Type', 'X-Request-Id')},
                payload_sha256=hashlib.sha256(raw).hexdigest())
        metadata = json.loads(raw)
        (REPORT / 'official-hf-metadata.json').write_bytes(raw)
        save('official-hf-metadata-receipt.json', receipt)
        if metadata.get('sha') != REVISION or metadata.get('id') != REPO_ID:
            raise ValueError('Fresh official API did not resolve the requested pinned repository/revision')
        siblings = metadata.get('siblings')
        if not isinstance(siblings, list) or not siblings:
            raise ValueError('Official file inventory is missing or malformed')
        remote_files = []
        excluded = []
        for row in siblings:
            name = row.get('rfilename')
            if not isinstance(name, str) or Path(name).is_absolute() or '..' in Path(name).parts:
                raise ValueError(f'Unsafe/malformed official filename: {name!r}')
            if not any(fnmatch.fnmatchcase(name, pattern) for pattern in PATTERNS):
                excluded.append(dict(path=name, bytes=row.get('size')))
                continue
            lfs = row.get('lfs')
            if lfs:
                digest = lfs.get('sha256') or lfs.get('oid')
                if isinstance(digest, str):
                    digest = digest.removeprefix('sha256:')
                size = lfs.get('size')
                kind = 'sha256'
            else:
                digest = row.get('blobId') or row.get('blob_id')
                size = row.get('size')
                kind = 'git_blob_sha1'
            if not isinstance(digest, str) or len(digest) != (64 if lfs else 40):
                raise ValueError(f'Official digest missing: {name}')
            if type(size) is not int or size < 1:
                raise ValueError(f'Official file size missing: {name}')
            remote_files.append(dict(path=name, bytes=size, digest_kind=kind, digest=digest,
                resolve_url=f'https://huggingface.co/{REPO_ID}/resolve/{REVISION}/{name}'))
        remote_files.sort(key=lambda r: r['path'])
        if len(remote_files) != 17:
            raise ValueError(f'Expected17 inference files; fresh official inventory has {len(remote_files)}')
        result.update(official_metadata_receipt=receipt, official_files=remote_files,
            excluded_remote_files=excluded, expected_bytes=sum(r['bytes'] for r in remote_files),
            official_metadata_verified=True)
        event('official_inventory_verified', files=len(remote_files), bytes=result['expected_bytes'],
              excluded_files=len(excluded), revision=REVISION)
        save('provenance.json', result)

        original_records = {}
        hash_start = time.monotonic()
        for remote in remote_files:
            path = ORIGINAL / remote['path']
            original = hashes(path)
            original_records[remote['path']] = original
            if not remote_match(original, remote):
                result['errors'].append(f'Original differs from official: {remote["path"]}')
            event('original_hashed', path=remote['path'], bytes=original['bytes'],
                  matches_official=remote_match(original, remote))
        result['original_files'] = original_records
        result['original_vs_official_equal'] = not result['errors']
        result['original_hash_seconds'] = time.monotonic() - hash_start
        save('original-vs-official.json', {k: result[k] for k in
             ('repo_id', 'revision', 'original_snapshot_path', 'official_metadata_receipt',
              'official_files', 'original_files', 'original_vs_official_equal', 'original_hash_seconds', 'errors')})
        save('provenance.json', result)
        event('original_verification_complete', equal=result['original_vs_official_equal'],
              seconds=result['original_hash_seconds'])

        from huggingface_hub import snapshot_download
        download_start = time.monotonic()
        event('isolated_download_started', path=str(FRESH), cache=str(CACHE), force_download=True)
        snapshot_download(repo_id=REPO_ID, revision=REVISION, allow_patterns=PATTERNS,
            local_dir=FRESH, cache_dir=CACHE, force_download=True, max_workers=1, token=False)
        result['download_seconds'] = time.monotonic() - download_start
        event('isolated_download_complete', seconds=result['download_seconds'],
              average_MiB_per_second=result['expected_bytes'] / result['download_seconds'] / 2**20)

        for remote in remote_files:
            fresh = hashes(FRESH / remote['path'])
            original = original_records[remote['path']]
            same = fresh['bytes'] == original['bytes'] and fresh['sha256'] == original['sha256']
            verified = remote_match(fresh, remote)
            if not verified:
                result['errors'].append(f'Fresh snapshot differs from official: {remote["path"]}')
            if not same:
                result['errors'].append(f'Original differs from fresh snapshot: {remote["path"]}')
            result['files'].append(dict(path=remote['path'], bytes=fresh['bytes'], sha256=fresh['sha256'],
                git_blob_sha1=fresh['git_blob_sha1'], official_digest_kind=remote['digest_kind'],
                official_digest=remote['digest'], fresh_matches_official=verified,
                original_sha256=original['sha256'], original_vs_fresh_equal=same))
            event('fresh_verified', path=remote['path'], bytes=fresh['bytes'],
                  fresh_matches_official=verified, original_vs_fresh_equal=same)
        result['original_vs_fresh_equal'] = all(row['original_vs_fresh_equal'] for row in result['files'])
        result['passed'] = len(result['files']) == 17 and not result['errors']
        result['status'] = 'passed' if result['passed'] else 'failed'
    except Exception as exc:
        result['errors'].append(f'{type(exc).__name__}: {exc}')
        result['status'] = 'failed'
    result.update(finished_utc=now(), elapsed_seconds=time.monotonic() - started,
        audit_script_sha256=hashes(Path(__file__))['sha256'])
    save('provenance.json', result)
    event('audit_finished', passed=result['passed'], errors=result['errors'],
          fresh_snapshot_path=str(FRESH), receipt=str(REPORT / 'provenance.json'),
          receipt_sha256=hashes(REPORT / 'provenance.json')['sha256'])
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
