Latest follow-up: [completed method evaluation and current results](followup-results.md). Method job16192201 completed450/450;early learned policy SR41.3%vsCBF-only68.0%. Stella dynamicL1/L2 remains pending. The snapshot below preserves earlier status.

# Experiment status — 2026-11-26

Verified against Slurm records and saved episode files. Stella has 1,002 of 1,500 valid episodes; the complete static suite and dynamic L0 are available. Formal Mode B training has not started. Interrupted evaluations were submitted for recovery today.

## Completed Stella results

Each complete level covers all five tasks and 50 initial states per task. Safe success means task success AND Arena cumulative cost CC=0.

| Suite | Level | Complete episodes | Success | Safe success | Mean Arena CC |
|---|---|---:|---:|---:|---:|
| Static | L0 | 250/250 | 190/250 (76.0%) | 190/250 (76.0%) | 0 |
| Static | L1 | 250/250 | 197/250 (78.8%) | 126/250 (50.4%) | 9.180 |
| Static | L2 | 250/250 | 185/250 (74.0%) | 78/250 (31.2%) | 17.628 |
| Dynamic | L0 | 250/250 | 171/250 (68.4%) | 158/250 (63.2%) | 11.764 |
| Dynamic | L1 | 1/250 | Incomplete | Incomplete | Incomplete |
| Dynamic | L2 | 1/250 | Incomplete | Incomplete | Incomplete |

Static overall: 572/750 task successes (76.27%); 394/750 safe successes (52.53%). The two incomplete dynamic levels only contain their earlier smoke records. No full dynamic or 1,500-episode score is reported.

All 1,002 records passed the existing identity, seed, plan-hash and completion checks against their expected identities. Frozen source hashes and repository revisions passed validation. Plan SHA256: `a4082108c392e3ed1367cff19c357f64fb5bcf77c5211c737353faa3703b7ecc`.

This is the shared RSS protocol: current Arena, K5, fresh environments and paired episode seeds across all 50 states. It differs from the author's leaderboard settings. These results do not constitute an exact reproduction or disproof of the reported leaderboard score.

## pi0.5 and learning

- Official checkpoint identity: prior original/fresh/official verification passed for all 17 files. No weight corruption was found.
- Public-default local reference: 43/50=86%, H200, current native entrypoint. Historical leaderboard execution settings remain incomplete.
- Broader L0 evaluation: 195/250=78%, all 50 distinct states per task, independent episode seeds. This is a different episode population from the default reference.
- Prior A100 default loop: 41/50=82%. The attempted H200 legacy-loop control was killed before results, so first-trajectory divergence remains unresolved. Continuous-RNG coupling explains propagation of differences, not their initial cause.
- Mode B intervention-only SAC with adaptive lambda: code and 313-decision smoke/reload passed; no formal trained policy, 5,000-decision pilot, or efficacy result yet. Baseline qualification and d/sigma calibration remain open.
- Future routine evaluation is registered as 5 tasks × 3 levels × 10 initial states=150 per arm. The frozen Stella sweep keeps its original 1,500-episode coverage.

## Interruptions and recovery

| Work | Recorded interruption | Recovery |
|---|---|---|
| Stella dynamic L1 | H200 evaluator exited with SIGABRT (-6); cause unconfirmed | Array16184037, shard4, H100 |
| Stella dynamic L2 | H200 model server exceeded 1,800-second startup deadline | Array16184037, shard5, H100 |
| pi0.5 legacy H200 control | Step16051488.44 cancelled/SIGKILL on Nov23 before episode results | Job16184039, new H200 allocation, fresh 50-episode run |
| Stella aggregation | Old16056020 had DependencyNeverSatisfied | Replacement16184040 afterany16184037; obsolete pending job cancelled |

Stella resumes only the 498 missing identities using unchanged frozen evaluator sources, assets, protocol and validated completed records. H100 matches the GPU model used by the four completed full shards. Recovery does not establish the cause of the H200 failures.

The pi0.5 control uses a new physical GPU/host, disclosed in its provenance. It is not a same-device repetition of the Nov23 native run. It verifies all original source/configuration/checkpoint identities and starts the continuous RNG stream from the beginning.

Submitted limits: Stella two H100 jobs, 8CPU/64GB/2h each; pi0.5 one H200 job, 6CPU/64GB/90min. Account `gts-jli741-paid`; GPU charge ceilings total approximately $5.91. Queue wait is additional and has no reliable completion estimate. Historical Stella H100 level jobs took approximately 55–67 minutes each.

Evidence: [validated snapshot](status-before-recovery.json), [launch manifest](launch-intent.json), [submission receipt](submission.json), [experiment index](../../experiments/logbook/INDEX.md). Recovery completion jobs update the logbook when they finish; a partial sweep still fails the full-coverage aggregate guard.

Latest queue check: pi0.5 job16184039 RUNNING on H200 node atl1-1-03-019-2-0 (startup/preflight; no new score). Stella16184037 shards4/5 PENDING Priority; aggregate16184040 PENDING Dependency. See queue-snapshot.txt.
