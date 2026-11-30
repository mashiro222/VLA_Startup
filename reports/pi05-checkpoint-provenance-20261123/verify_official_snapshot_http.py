"""One-CPU fresh official HF inference download using only node-local stdlib."""
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import time
import urllib.request
from datetime import datetime, timezone

ROOT = Path('/storage/scratch1/1/gliu386/VLA_Startup')
REPORT = ROOT / 'reports/pi05-checkpoint-provenance-20261123'
REPO = 'VLA-Arena/pi05-vla-arena-finetuned'
REV = '31bbab4bcdeee70c99797ef50c083d24f1def528'
ORIGINAL = ROOT / '.runtime/checkpoints/pi05_vla_arena'
FRESH = ROOT / '.runtime/checkpoints/pi05_vla_arena-official-redownload-20261123'
STAGE = Path('/tmp/pi05-official-provenance-20261123-16051488')
PATTERNS = ['assets/**', 'params/**', '_CHECKPOINT_METADATA']


def now():
    return datetime.now(timezone.utc).isoformat()


def event(kind, **details):
    record = dict(time_utc=now(), event=kind, **details)
    with (STAGE / 'events.jsonl').open('a') as handle:
        handle.write(json.dumps(record) + '\n')
    print(json.dumps(record), flush=True)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def hashes(path):
    size = path.stat().st_size
    sha, blob = hashlib.sha256(), hashlib.sha1(f'blob {size}\0'.encode())
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            sha.update(block); blob.update(block)
    return dict(bytes=size, sha256=sha.hexdigest(), git_blob_sha1=blob.hexdigest())


def match(actual, remote):
    return actual['bytes'] == remote['bytes'] and actual[remote['digest_kind']] == remote['digest']


def main():
    if os.environ.get('SLURM_JOB_ID') != '16051488':
        raise RuntimeError('Run in authorized existing allocation16051488')
    STAGE.mkdir(exist_ok=False)
    began = time.monotonic()
    report = dict(schema='pi05-official-provenance-v2', passed=False, status='running',
        repo_id=REPO, revision=REV, original_snapshot_path=str(ORIGINAL),
        fresh_snapshot_path=str(FRESH), node_local_staging_path=str(STAGE / 'checkpoint'),
        job_id=os.environ['SLURM_JOB_ID'], host=socket.gethostname(), started_utc=now(),
        download_method='Explicit cache-free HTTP GET of pinned official resolve URLs; isolated new node-local staging then new shared snapshot',
        force_download_semantics='Every byte fetched from remote HTTP; no local HF cache/library consulted',
        cpu_budget=1, download_workers=1, inference_patterns=PATTERNS,
        original_vs_fresh_equal=False, files=[], errors=[], model_forward_performed=False,
        original_checkpoint_modified=False,
        limitations=['File integrity does not certify training-data or model quality',
                     'Optimizer/train_state excluded; not read by official inference'])
    save(STAGE / 'provenance.json', report)
    try:
        event('node_local_audit_started', staging=str(STAGE), python=sys.version)
        api = f'https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true'
        with urllib.request.urlopen(urllib.request.Request(api, headers={'Cache-Control':'no-cache'}), timeout=90) as response:
            raw = response.read()
            receipt = dict(url=api, fetched_utc=now(), status=response.status,
                payload_sha256=hashlib.sha256(raw).hexdigest(),
                headers={k: response.headers.get(k) for k in ('Date','ETag','X-Repo-Commit','X-Request-Id')})
        (STAGE / 'official-hf-metadata.json').write_bytes(raw)
        save(STAGE / 'official-hf-metadata-receipt.json', receipt)
        meta = json.loads(raw)
        if meta.get('sha') != REV or meta.get('id') != REPO:
            raise ValueError('Official metadata repository/revision mismatch')
        siblings = meta.get('siblings')
        if not isinstance(siblings, list) or not siblings:
            raise ValueError('Official inventory missing or malformed')
        remote, excluded = [], []
        for item in siblings:
            name = item.get('rfilename')
            if not isinstance(name, str) or Path(name).is_absolute() or '..' in Path(name).parts:
                raise ValueError('Unsafe/malformed official filename')
            if not any(fnmatch.fnmatchcase(name, pattern) for pattern in PATTERNS):
                excluded.append(dict(path=name, bytes=item.get('size'))); continue
            lfs = item.get('lfs')
            digest = (lfs.get('sha256') or lfs.get('oid')) if lfs else (item.get('blobId') or item.get('blob_id'))
            size = lfs.get('size') if lfs else item.get('size')
            if isinstance(digest, str): digest = digest.removeprefix('sha256:')
            if not isinstance(digest, str) or len(digest) != (64 if lfs else 40) or type(size) is not int or size < 1:
                raise ValueError(f'Missing official file digest or size: {name}')
            remote.append(dict(path=name, bytes=size, digest_kind='sha256' if lfs else 'git_blob_sha1', digest=digest))
        remote.sort(key=lambda r:r['path'])
        if len(remote) != 17: raise ValueError(f'Expected17 inference files, got{len(remote)}')
        total = sum(r['bytes'] for r in remote)
        if shutil.disk_usage(STAGE).free < total * 1.1: raise RuntimeError('Insufficient node-local staging space')
        report.update(official_files=remote, excluded_remote_files=excluded,
            official_metadata_receipt=receipt, expected_bytes=total)
        save(STAGE / 'provenance.json', report)
        # These deliberately wrong controls must fail before real comparisons.
        reference = dict(bytes=1, digest_kind='sha256', digest='good')
        assert not match(dict(bytes=1,sha256='bad'), reference)
        assert not match(dict(bytes=2,sha256='good'), reference)
        report['negative_controls'] = dict(wrong_digest_rejected=True, wrong_size_rejected=True)
        event('official_inventory_verified', files=len(remote), bytes=total, excluded_files=len(excluded))
        download_start = time.monotonic()
        downloaded = {}
        for entry in remote:
            destination = STAGE / 'checkpoint' / entry['path']
            destination.parent.mkdir(parents=True, exist_ok=True)
            partial = destination.with_suffix(destination.suffix + '.partial')
            for attempt in range(3):
                started = time.monotonic(); progress = started
                sha = hashlib.sha256(); blob = hashlib.sha1(f'blob {entry["bytes"]}\0'.encode()); written = 0
                url = f'https://huggingface.co/{REPO}/resolve/{REV}/{entry["path"]}?download=true&provenance_fresh={time.time_ns()}'
                try:
                    request = urllib.request.Request(url, headers={'Cache-Control':'no-cache','Accept-Encoding':'identity'})
                    with urllib.request.urlopen(request, timeout=120) as response, partial.open('wb') as handle:
                        if response.status != 200: raise ValueError(f'Unexpected HTTP status{response.status}')
                        for block in iter(lambda: response.read(4 * 1024 * 1024), b''):
                            handle.write(block); sha.update(block); blob.update(block); written += len(block)
                            if time.monotonic()-progress >= 30:
                                elapsed=time.monotonic()-started
                                event('download_progress',path=entry['path'],bytes=written,total=entry['bytes'],
                                    MiB_per_second=written/elapsed/2**20,eta_seconds=(entry['bytes']-written)*elapsed/written)
                                progress=time.monotonic()
                        handle.flush(); os.fsync(handle.fileno())
                    actual = dict(bytes=written, sha256=sha.hexdigest(), git_blob_sha1=blob.hexdigest())
                    if not match(actual, entry): raise ValueError('Downloaded bytes do not match official digest/size')
                    partial.replace(destination); downloaded[entry['path']] = actual
                    event('fresh_http_verified',path=entry['path'],bytes=written,sha256=actual['sha256'],seconds=time.monotonic()-started)
                    break
                except Exception as exc:
                    event('download_retry',path=entry['path'],attempt=attempt+1,error=str(exc))
                    if attempt == 2: raise
                    time.sleep(2)
        report['download_seconds']=time.monotonic()-download_start
        report['node_local_fresh_verified']=True
        save(STAGE/'fresh-download.json',dict(report,downloaded_files=downloaded))
        event('fresh_download_verified',files=len(downloaded),path=str(STAGE/'checkpoint'),
            average_MiB_per_second=total/report['download_seconds']/2**20)
        # Publishing and reading original checkpoint are intentionally postponed
        # until the fresh bytes are secured outside Lustre.
        FRESH.mkdir(exist_ok=False)
        for entry in remote:
            name=entry['path']; target=FRESH/name; target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(STAGE/'checkpoint'/name,target)
            fresh=hashes(target); original=hashes(ORIGINAL/name)
            equal=fresh['sha256']==original['sha256'] and fresh['bytes']==original['bytes']
            official=match(fresh,entry) and match(original,entry)
            if not official or not equal: report['errors'].append(f'Identity mismatch: {name}')
            report['files'].append(dict(path=name,bytes=fresh['bytes'],sha256=fresh['sha256'],
                original_sha256=original['sha256'],official_digest_kind=entry['digest_kind'],official_digest=entry['digest'],
                original_vs_fresh_equal=equal,original_matches_official=match(original,entry),fresh_matches_official=match(fresh,entry)))
            save(STAGE/'provenance.json',report)
            event('published_and_compared',path=name,bytes=fresh['bytes'],equal=equal,official_match=official)
        report['original_vs_fresh_equal']=all(r['original_vs_fresh_equal'] for r in report['files'])
        report['passed']=len(report['files'])==17 and not report['errors']
        report['status']='passed' if report['passed'] else 'failed'
    except Exception as exc:
        report['errors'].append(f'{type(exc).__name__}: {exc}');report['status']='failed'
    report.update(finished_utc=now(),elapsed_seconds=time.monotonic()-began)
    save(STAGE/'provenance.json',report)
    event('audit_finished',passed=report['passed'],errors=report['errors'],receipt=str(STAGE/'provenance.json'))
    REPORT.mkdir(parents=True,exist_ok=True)
    for name in ('official-hf-metadata.json','official-hf-metadata-receipt.json','events.jsonl','fresh-download.json'):
        if (STAGE/name).exists(): shutil.copyfile(STAGE/name,REPORT/name)
    save(REPORT/'provenance.json',report)
    print(json.dumps(dict(passed=report['passed'],fresh_snapshot_path=str(FRESH),
        receipt=str(REPORT/'provenance.json'),receipt_sha256=hashes(REPORT/'provenance.json')['sha256'])),flush=True)
    return 0 if report['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
