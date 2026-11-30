# Portable migration boundary audit — 2026-11-30

Scope: isolated migration adapters for already registered RSS experiments. This checks experimental identity across PACE → UCR/ISyE, not the previously accepted leaderboard reproduction or model quality. No GPU code, simulator, heavy library import, scheduler submission, original source edit, or checkpoint edit was performed.

## Verdict

Scientific artifact identity and protocol checks pass. The demonstrated path-resolution guard defect was fixed by the deployment owner and verified after copying the helper and updating its digest in all nine portable manifests. All 20 current tests pass. Runtime compatibility remains unverified until the allocated model/simulator smoke runs complete.

Test command: `python3 reports/migration-audit-20261130/test_migration.py` from the project root. Initial test evidence is in `test-results-before-fix.txt`; the current execution output is `test-results.txt`. The current suite has 20 passing tests. The original adapter failed two genuine traversal cases; a third initial test was corrected because nested local staging roots made that fixture ambiguous. The corrected test models the disjoint original and remote roots. No NumPy, Torch, JAX or MuJoCo modules were imported.

## Confirmed

| Boundary | Measured evidence | Result |
|---|---|---|
| Scientific configurations | All 9 portable config/catalog files equal original bytes; original manifests retained exactly | PASS |
| Source registration | Every portable source digest matches its portable manifest; every registered original digest matches original source | PASS |
| Scope of source changes | Only `runner.py` and `rss_raw150_eval.py` differ among original registered files; new `deployment.py` is separately registered | PASS |
| Trained policy identity | Six candidates, two each for A/C λ1/C λ10, are hard links to exact original files; receipts preserve config hash and original milestone interval | PASS |
| Candidate rejection | Corrupt candidate bytes and mismatched config identity both fail the existing loader-boundary check | PASS |
| Calibration transport | All 50 H200 source episode records and correction traces have identical original/portable hashes | PASS |
| Calibration selection | B resolves the source under the deployed project; scalar cost is recomputed from traces at each requested sigma in the existing routine | PASS by code inspection; full NumPy recomputation deferred |
| Inactive budgets | Off/fixed λ returns inactive budget 1.0 without reading calibration; matches trained effective configs | PASS |
| Sampling | All 9 configs preserve five L1 training tasks, IDs 10–39, 5k decisions, 1k warmup, UTD20; dev 100/candidate L0/L1 IDs40–49; test150 L0/L1/L2 IDs0–9 | PASS |
| Raw reference | Raw baseline resolves to portable frozen-CBF baseline with unchanged paired runtime, episode manifest and no applied CBF flags | PASS |
| Selection | Incomplete dev, L2-containing dev, and nonfinite metrics rejected; safe SR ranking and earlier-milestone tie rule preserved | PASS |
| Reporting | Partial population, duplicate identity, wrong planned grid and false aggregate SR are rejected before publication | PASS |
| Tracking | All 9 W&B identities, scientific tracked configs, and authoritative event sequences equal originals | PASS |
| GPU restrictions | A100 and RTX A6000 accepted only for ISyE; RTX 5000 Ada, RTX 5090, V100, H200 and RTX 6000 Ada rejected there; UCR RTX 6000 Ada accepted | PASS |
| Scheduler gates | No allocation, missing assigned GPU, and malformed Condor identity rejected; Slurm/Condor identities accepted in controlled fixtures | PASS |
| Reference containment | Initial lexical containment bug fixed with canonical resolution; external absolute, relative traversal, old-root traversal, and remote-root traversal rejected in disjoint remote-root fixtures | PASS after fix |

The scheduler tests validate accidental non-allocation execution guards using synthetic environment/job-ad fixtures. They are not a security attestation against fabricated scheduler environment variables. The actual scheduler receipts and assigned GPU checks remain required remotely.

## Needs review / runtime checks

- Allocate a GPU at each site and run the real frozen policy, rendering, action loop and relevant actor reload before release. This audit cannot establish 48 GB peak VRAM or host RAM requirements.
- Verify transferred official model checksums and actual candidate checksums remotely. Local staging candidate equality is proven by inode identity; no 12 GB model was deserialized here.
- A100 and A6000 may have different runtime support; a probe on one does not prove the other. Capture actual driver, architecture and library versions.
- Frozen configs intentionally still state historical H200 evaluation; `deployment.json`, portable manifest migration metadata and runtime receipts document the user-authorized override. Cross-hardware results must retain that provenance.
- Copying tracking IDs is correct for continuation only if original and migrated jobs are not simultaneously appending/syncing the same logical experiment. Parent must reconcile PACE queue ownership before releasing migrated scientific jobs.
- Staging candidates use hard links. Treat candidates as immutable and never overwrite them in place; remote copies must be independent transfer outputs.
- Existing completed baseline on H200 is historical comparison data; its presence in the image does not automatically require retraining or rerunning it.

This is a narrow file/protocol migration audit. No new training/evaluation clips exist from the target machines yet, so visual runtime validation is explicitly pending rather than marked passed.
