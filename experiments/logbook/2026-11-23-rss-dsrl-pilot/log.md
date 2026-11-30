---
id: 2026-11-23-rss-dsrl-pilot
title: RSS intervention-only Mode B noise SAC pilot
status: planned
created: 2026-11-23
updated: 2026-11-28
hypothesis: With a frozen pi05 Arena checkpoint, noise-space SAC plus an adaptive intervention constraint improves task success and/or Arena collision cost relative to the same paired frozen-policy evaluator.
key_metric: Paired per-level SR and Arena CC
key_value: 313-decision smoke passed; formal training and d/sigma calibration NOT launched
baseline: Official pi05-vla-arena; L0 K1/K5 each12/15 and L1 each10/15 in small diagnostic
method: Mode B; bounded intervention only; automatic lambda; frozen pi05; raw base and base+CBF controls; learned noise+CBF deployment
tags: [pi05, arena, dsrl, cbf, modeB, lagrangian]
code_commit: dirty@a051451; exact source hashes in run manifests
artifacts:
  checkpoint: runs/rss-dsrl-smoke-20261123-004/checkpoints/latest.pt
  logs: runs/rss-dsrl-smoke-20261123-004; runs/rss-baseline-paired-20261123-001
  report: reports/rss-pilot-20261123/README.md
---

# RSS intervention-only Mode B noise SAC pilot

## Goal & Hypothesis
With a frozen pi05 Arena checkpoint, noise-space SAC plus an adaptive intervention constraint improves task success and/or Arena collision cost relative to the same paired frozen-policy evaluator.
<!-- 2-4 sentences, written BEFORE running. The question, why it matters, the expected outcome,
     and the decision that hinges on the result. Link the prior experiment if this is a follow-up. -->

## Method
<!-- The APPROACH, recorded before running. Distinct from Settings (which is the exact knobs):
     this is *what technique is under test*. Be explicit about which method/ablation arms are ON vs
     OFF — this is what separates a plain baseline from "+our contribution", so a result is never
     mis-attributed. State the prior/base method this builds on. -->

| Aspect | Value |
|--------|-------|
| Learning method / objective | Noise-space SAC, fixed pi0.5, task reward minus adaptive intervention constraint |
| Key techniques | 32D tanh-Gaussian noise repeated over10; CBF executes each step; bounded intervention cost; online lambda |
| Arms ON | Base raw; base+CBF; learned noise+CBF |
| Arms OFF / ablated | Collision cost in objective; ModeA; updates to pi0.5; DetAug |
| Factorial position | ModeB + intervention-only + adaptive lambda + deployment CBF |

## Settings

Baseline diagnostic is fixed by `runs/rss-baseline-paired-20261123-001/manifest.json`. Pilot settings are fixed separately by each run config and source manifest before submission. 60 baseline episodes compare K=1/5 on the same initial input and JAX key; source hashes and all checkpoint content are checked at runtime.
<!-- Recorded ONCE, before launch. Enough to reproduce from this table alone.
     Immutable: if something changes mid-run, add a line to the Results log, don't rewrite here. -->

| Item | Value |
|------|-------|
| Model / config | pi05_vla_arena, frozen official checkpoint31bbab4; Arena babe582; original quantile stats |
| Data | StaticObstacles; online L1 training initial states0–39; eval L0/L1/L2 states40–44 (smoke only40) |
| Hardware | 1GPU/job; baseline16050793, smoke16051099; inferno accountgts-jli741 |
| Hyperparams | actor1e-4, critics3e-4, batch256, ensemble10, UTD20, gamma/gamma_c.999, tau.005, seed7; smoke>=300 decisions |
| Init / from | Official pi05 frozen; noise actor/critics random init; warmup256 bounded uniform noises |
| Baseline | Same initial states, sampling seeds, model/checkpoint, K5, CBF geometry and horizon |
| Launch command | Exact prelaunch and submission commands in append-only Results log and each submission.json |
| Code commit | a051451 plus local sources pinned by SHA256 in each manifest |
| Throughput (measured) | Pending GPU start; training-progress.json records50-decision rate/ETA |
| Utilisation (measured) | Pending GPU start; nvidia-smi sampled at training progress updates |

## Results log
<!-- APPEND-ONLY. Newest at the BOTTOM. Every line timestamped. Never edit or delete a past line;
     corrections are new lines. Log milestones, eval numbers WITH their breakdown, crashes+fixes,
     decisions. This is the audit trail. -->

- `YYYY-MM-DD HH:MM` started — <note: job id, node, initial loss>
-
- `2026-11-23 13:38` Pre-launch: current code base a051451 plus source-hashed local changes. No GPU job yet. Main stages: 60-episode paired K1/K5 baseline audit, small end-to-end smoke, then 5000-decision exploratory pilot. Base stays frozen; no collision term in optimization. Hardware estimate pending.
- `2026-11-23 13:39` Static learner tests passed (7), server-boundary tests passed (10), intervention/unit tests passed (4). Measured live A100 rate $0.50148/GPU-hour, 2h upper bound $1.00 from gts-jli741 ($97.60 available). test-only predicts Nov25-26 starts even for short jobs; these are scheduler estimates, not guarantees. Existing CPU allocation16047433 available for lightweight preflight. Normalization stats suggest delta-transformed provenance, but successful recorded actions are controller-scale; no evidence yet justifies changing official delta flag.
- `2026-11-23 13:41` Prepared baseline diagnostic runs/rss-baseline-paired-20261123-001: official pinned evaluator and checkpoint, 60 episodes (L0/L1 x tasks0..4 x initial states0,1,2 x K1,5), seed0 mapped deterministically per pair. Same first input and first chunk required between paired arms. Launch planned: sbatch -A gts-jli741 -p gpu-a100,gpu-l40s,gpu-h100,gpu-h200 -q inferno --gres=gpu:1 -c4 --mem=48G -t00:45:00 -o runs/rss-baseline-paired-20261123-001/slurm-%j.out slurm/rss-baseline-audit.sbatch runs/rss-baseline-paired-20261123-001. Upper cost A100$0.38; H100/H200 up to$0.51; resources and hashes stored before launch.
- `2026-11-23 13:43` Submitted baseline audit job16050793. Correction to preceding pre-launch estimate: live H200 billing rate is $1.41324/GPU-hour, so actual45min multi-partition upper bound is $1.06 (A100 remains$0.38). CUDA torch2.7.1+cu126 overlay imported successfully on allocated CPU node. No current GPU results.
- `2026-11-23 13:44` Prelaunch frozen smoke002: one task (Apple), L1 calibration init0, heldout init40 across L0/L1/L2 for three arms; ModeB K5/H10, intervention-only, sigma=.2*0.0111924213m, budget=.5*discounted base-CBF episode cost; gamma/gamma_c=.999, seed7, warmup256 uniform bounded noises, >=300 decisions through episode end, batch256, ensemble10, UTD20, 3x128, automatic alpha/lambda. Frozen front+wrist+instruction embedding and normalized proprio, no privileged state. Source hashes in manifest. Launch: sbatch --parsable -A gts-jli741 -p gpu-a100,gpu-l40s,gpu-h100,gpu-h200 --constraint=A100\|L40S\|H100\|H200 -q inferno --gres=gpu:1 -c4 --mem=64G -t02:00:00 -o runs/rss-dsrl-smoke-20261123-002/slurm-%j.out slurm/rss-dsrl.sbatch runs/rss-dsrl-smoke-20261123-002. Max live-rate cost$2.83 if H200; A100$1.00/L40S$0.69.
- `2026-11-23 13:45` Before submission, superseded unsubmitted smoke001/002 with smoke003 after correcting EGL selection to follow allocated CUDA_VISIBLE_DEVICES through installed Robosuite, rather than hardcoding physical GPU0. All scientific settings unchanged; exact launch command same as prior entry with run suffix003.
- `2026-11-23 13:47` Submitted training smoke job16051099 (run smoke003), GPU type constrained to A100/L40S/H100/H200. Baseline job16050793 still pending Resources but scheduler now suggests near-term start rather than earlier test-only multi-day estimate; estimates are unstable. GPU inference/gradient/rollout checks still pending.
- `2026-11-23 13:52` Canceled pending smoke003 job16051099 before allocation: focused review found evaluation cache identity/coverage needed fail-closed validation. Fixed catalog and asset hashing, expected episode count, config/policy/episode identity, and appended remaining horizon to frozen learner features. Independent recheck and seven environment tests passed. Prepared smoke004 with same scientific settings and resources as smoke003; launch command replaces suffix003 with004. No GPU time consumed by canceled smoke003.
- `2026-11-23 13:53` Submitted corrected smoke004 job16051334 with source-pinned config; exact launch command in submission.json. Baseline16050793 remains queued. CPU regression srun inherited 16 tasks from the tunnel allocation and exhausted its 8GB step memory; stopped only that test step and reran explicitly with nodes1/ntasks1. This was test-launch configuration, not model training OOM.
- `2026-11-23 13:55` Aggregate regression finished on allocated CPU: 55 tests passed, 15 subtests passed in79.73s; only upstream deprecation warnings. Includes learner checkpoint/optimizer/replay/RNG roundtrip, frozen RPC contracts, invalid cached-evaluation rejection, official-loop pairing and existing real-physics CBF integration. GPU runtime audit remains pending.
- `2026-11-23 13:57` User requests a dedicated eight-hour debug allocation and prioritizes efficiency over cost. Prelaunch: one A100/L40S/H100/H200 GPU, nodes1/ntasks1,8CPU,64GB,08:00:00,inferno,gts-jli741. Runs baseline audit then smoke004 sequentially; retains allocation on completion or failure for in-place debugging, release sentinel or scancel ends it early. Replaces the two still-pending short jobs; scientific run configs/manifests unchanged. Launch: sbatch --parsable -A gts-jli741 -p gpu-a100,gpu-l40s,gpu-h100,gpu-h200 --constraint=A100\|L40S\|H100\|H200 -q inferno -N1 -n1 --gres=gpu:1 -c8 --mem=64G -t08:00:00 -o runs/rss-debug-20261123-001/slurm-%j.out slurm/rss-debug.sbatch runs/rss-debug-20261123-001 runs/rss-baseline-paired-20261123-001 runs/rss-dsrl-smoke-20261123-004.
- `2026-11-23 13:58` Dedicated eight-hour debug allocation submitted as16051488. Pending short jobs16050793/16051334 replaced without altering run manifests. Allocation automatically runs paired baseline then smoke004, preserves the node on failure/completion for interactive srun debugging; does not automatically launch full training. 1GPU,8CPU,64GB,inferno; first available compatible A100/L40S/H100/H200. 55 tests and15 subtests passed; no new GPU results yet.
- `2026-11-23 14:15` User requires comprehensive formal evaluation: all50 initial states per each of5 tasks and3 levels, once each, for every deployment arm. Registered config/plans/rss-static-full-evaluation.json and a shared750-identity episode CSV;2250 episodes for base_raw/base_cbf/learned_cbf. Prior smoke/pilot coverage was smaller and is not the formal benchmark. Exact identity, count and hash checks validate the plan. Full-grid reports will include L1 training-pool states0-39 and separately report held-out IDs40-49, with actual training visits retained. Formal evaluation not submitted; frozen queued debug run is unchanged.
- `2026-11-23 14:20` Actual-file audit passed on CPU job16052044: all15 StaticObstacles task/level files match catalog SHA256 and contain exactly50 finite, distinct initial-state vectors. Evidence and per-state hashes in reports/rss-pilot-20261123/full-evaluation-state-audit.json. Formal protocol pins this audit hash and750 exact episode identities/arm; planned three-arm total2250. Frozen debug sources unchanged.
- `2026-11-23 14:27` Parameter audit saved with full provenance. d=0.5*mean discounted base+CBF episode cost is not yet measured; sigma=.2*0.0111924213m=0.0022384843m. PDF specifies half-budget and sigma sweep0.1/0.2/0.3; lambda0=.01,dual_lr=.01,window10,alpha0=.1/alpha_lr1e-4 and frozen-feature pooling are provisional choices. DSRL Table11 numeric hyperparameters verified from original paper; its Libero CNN differs from our frozen SigLIP/prompt features. Proposed training-pool calibration and short constraint-stability probes before formal training; no sweep launched and frozen debug parameters unchanged.
- `2026-11-23 17:29` RESULT 17:28EST status check: baseline002 completed16:23:15 with60/60episodes,30matchedpairs,normalization/observation/action checks passed after4.44e-16 precision false-positive fix. L0K1/K5 both12/15;L1both10/15 (diagnostic only). ModeBsmoke004 exited0 at16:44:25;313actualtrainingdecisions/8episodes;noise/RPC/featureprobes passed,checkpoint reload identical(maxdiff0),lambda updated. Eacharm only3evaluationepisodes,alltaskfailures; learnedCC0 is NOT evidence of usefulimprovement. Formal learning parameters still require discussion/calibration.
- `2026-11-23 18:44 EST` LOGBOOK reconciliation: updated headline/summary to reflect the already recorded60-episode paired diagnostic and313-decision smoke completion. No new training or parameter changes. Formal pilot remains unlaunched pending baseline investigation and calibration; source run files unchanged.
- `2026-11-23T19:37:30.887025-05:00` User reduces subsequent repeated comparisons to5x3x10=150episodes/arm. Registered separate routine150 plan and exact CSV using pre-existing reservedIDs40-49, unchanged per-episode seeds and training exclusion. Existing frozen runs unchanged. Routine selection set is validation, not an untouched final test; larger final main-comparison checks remain recommendation only. No formal training/evaluation launched by this plan.
- `2026-11-26 11:28` Status reconciliation: formal5000-decision pilot and parameter calibration have not been launched. Only313-decision smoke/reload complete; no demonstrated policy improvement. No learner job currently running. Routine150 evaluation remains registered for future runs; baseline qualification and d/sigma calibration remain open.

- `2026-11-28 13:11 EST` Ledger reconciliation: formal5000-decision training and d/sigma calibration remain unlaunched. The existing313-decision smoke checkpoint has now completed a separate routine150-per-arm evaluation (450episodes total) onNov26: raw SR66%/safe50%, CBF SR68%/safe66%, learned+CBF SR41.33%/safe38%. See ../2026-11-26-rss-smoke-checkpoint-eval/log.md. Updated the stale summary below; original smoke results and settings remain unchanged. Current squeue has no running or pending jobs for gliu386.

## Summary

As of2026-11-28:313-decision smoke/reload completed, followed by a separate450-episode paired evaluation of that same checkpoint. Formal5000-decision pilot and d/sigma calibration remain unlaunched. There is no demonstrated policy improvement; the short-training policy underperforms CBF-only in the completed paired evaluation.
<!-- The scannable headline. Update as key numbers land. Bold the best. -->

| Variant | SR / CC | Notes | Status |
|---------|---------|-------|--------|
| Paired official baseline | L0 each12/15; L1 each10/15 | 60 episodes; K1/K5;30 matched pairs passed | completed |
| Noise learner smoke | 0/3 successes in each evaluation arm | 313 decisions/8 training episodes; reload exact; pipeline validation only | completed |
| Later paired evaluation of the smoke checkpoint | Learned SR41.33%/safe38%, versus CBF SR68%/safe66% | 150episodes/arm; [separate evaluation log](../2026-11-26-rss-smoke-checkpoint-eval/log.md) | completed; no improvement |
| Full 5000-decision pilot | Pending | Three paired deployment arms | not launched; baseline investigation and parameter calibration pending |

## Interpretation

The smoke run verifies end-to-end execution and checkpoint reload, not convergence. Its58actor updates and single-task training do not establish the performance of a fully trained method. The later paired evaluation shows that lower intervention and collision cost coincide with lower task success, so those reductions alone are not evidence of a useful improvement.
<!-- Filled as understanding forms. What the numbers mean, surprises, root causes, next steps.
     Keep it honest — a null/negative result recorded clearly is worth more than a buried one. -->
