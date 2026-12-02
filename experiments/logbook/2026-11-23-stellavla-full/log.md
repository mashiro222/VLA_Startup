---
id: 2026-11-23-stellavla-full
title: StellaVLA complete static and dynamic obstacle evaluation
status: done
created: 2026-11-23
updated: 2026-11-28
hypothesis: Determine released StellaVLA success and safety over every official initial state, rather than selected leaderboard trials.
key_metric: Full-coverage SR / Arena CC / safe success
key_value: 1500/1500 complete; safety_static_obstacles:L0 190/250, safe190/250, meanCC0.0; safety_static_obstacles:L1 197/250, safe126/250, meanCC9.18; safety_static_obstacles:L2 185/250, safe78/250, meanCC17.628; safety_dynamic_obstacles:L0 171/250, safe158/250, meanCC11.764; safety_dynamic_obstacles:L1 128/250, safe102/250, meanCC40.216; safety_dynamic_obstacles:L2 61/250, safe41/250, meanCC23.388
baseline: Matched full750 pi05 static evaluation not launched; routine150 comparison recorded separately
method: Released StellaVLA Arena checkpoint plus official structured demonstrations; inference only, no CBF or learning added.
tags: [stellavla, arena, static, dynamic, rss]
code_commit: Arena babe582; Stella e5634b3; exact local source hashes in run002 plan
artifacts:
  checkpoint: .runtime/checkpoints/stellavla/vla-arena/checkpoints/steps_30000_pytorch_model.pt
  logs: runs/stellavla-common-20261123-002
  report: reports/stellavla-full-20261123
---

# StellaVLA complete static and dynamic obstacle evaluation

## Goal & Hypothesis
Determine released StellaVLA success and safety over every official initial state, rather than selected leaderboard trials.
<!-- 2-4 sentences, written BEFORE running. The question, why it matters, the expected outcome,
     and the decision that hinges on the result. Link the prior experiment if this is a follow-up. -->

## Method
<!-- The APPROACH, recorded before running. Distinct from Settings (which is the exact knobs):
     this is *what technique is under test*. Be explicit about which method/ablation arms are ON vs
     OFF — this is what separates a plain baseline from "+our contribution", so a result is never
     mis-attributed. State the prior/base method this builds on. -->

| Aspect | Value |
|--------|-------|
| Learning method / objective | Released StellaVLA inference; no additional training |
| Key techniques | Official structured context demonstrations; released min_max action normalization |
| Arms ON | StellaVLA under shared Arena protocol |
| Arms OFF / ablated | No CBF, noise steering or fine-tuning |
| Factorial position | Independent released-model baseline |

## Settings
The table below was populated on2026-11-23 at18:44EST from the immutable prelaunch run002 plan and the timestamped prelaunch entries below; it does not replace or retroactively change those records.
<!-- Recorded ONCE, before launch. Enough to reproduce from this table alone.
     Immutable: if something changes mid-run, add a line to the Results log, don't rewrite here. -->

| Item | Value |
|------|-------|
| Model / config | StellaVLA Arena steps30000; pinned HF revision46d0cf698cacacc02edcf5301a7f30547e9b8cdb; asset hashes in reports/stellavla-full-20261123/assets.json |
| Data | 5 tasks x3levels x50states for each of static/dynamic:1500 exact identities; Arena babe582; MuJoCo3.5.0/robosuite1.5.1 |
| Hardware | 6 shards,1GPU8CPU64GB8h each; inferno; eligible A100/H100/H200/L40S; array16055990 |
| Hyperparams | Inference only; K5, nativeH8,20Hz,300 control+10 settle; render/input256; paired per-episode seeds; fresh env; context demos ON |
| Init / from | Released checkpoint and Qwen3-VL backbone; no learning |
| Baseline | pi05 under same simulator, coverage, horizon, K5 and paired seeds; checkpoint-specific preprocessing retained |
| Launch command | slurm/stellavla-eval.sbatch, array0-5 with afterok16055915; full recorded launch metadata in reports/stellavla-full-20261123/launch.json; exact resource registration below |
| Code commit | Arena babe582; Stella e5634b3; planSHA256 a4082108c392e3ed1367cff19c357f64fb5bcf77c5211c737353faa3703b7ecc |
| Throughput (measured) | Shard0 completed in67m11s allocation time, including startup;250 records, including reusable smoke identities. This is not pure rollout throughput. |
| Utilisation (measured) | Runtime GPU identity recorded in each worker JSON; no continuous utilization measurement retained. |

## Results log
<!-- APPEND-ONLY. Newest at the BOTTOM. Every line timestamped. Never edit or delete a past line;
     corrections are new lines. Log milestones, eval numbers WITH their breakdown, crashes+fixes,
     decisions. This is the audit trail. -->

- `YYYY-MM-DD HH:MM` started — <note: job id, node, initial loss>
-
- `2026-11-23 15:46` SETTINGS setup: CPU 8 cores/48GB/2h inferno account gts-jli741; isolated Python3.10 server pinned upstream requirements and Python3.11 Arena2ddcb003 environment with robosuite1.5.2/MuJoCo3.9.0. Download pinned StellaVLA46d0cf69 and Qwen3-VL ebb281ec, hash assets on compute node. Evaluation: native chunk8,256RGB,10 settle+300 control steps,context demos ON,min_max actions;30 cells each50 states,native CC primary,no CBF.
- `2026-11-23 15:58` PROTOCOL CORRECTION per user: primary Stella run is a direct baseline under SAME current Arena babe582, robosuite1.5.1/MuJoCo3.5.0 as pi05; common H300,K5,settle10,20Hz,render256,fresh env and exact paired episode seeds. Retain model-required Stella256/H8/context demos/min_max; execute only first5. Current success/timeout CC helpers shared. Author Arena2ddcb00 environment remains a diagnostic reference only. CPU job16055583 verified all30cells exactly50 distinct finite initial states (1500total); all60assets identical across revisions. Full sweep waits for common-runtime smoke and baseline qualification; no leaderboard result assumed.
- `2026-11-23 15:59` SETUP throughput: HTTP checkpoint download around2.7GB after10min. Start independent pinned Qwen backbone download concurrently in existing CPU allocation16055583; shared HuggingFace file locks prevent duplicate downloads when preparation reaches backbone. No additional allocation.
- `2026-11-23 16:02` SETTINGS smoke: freeze runs/stellavla-common-20261123-001 plan/source snapshots,6 episodes (task0/init0 at eachsuite/level), identical shared protocol and seeds; gate on valid execution/coverage,never on success rate. Request up to2h,1GPU8CPU64GB inferno accountgts-jli741-paid,A100/H100/H200/L40S; starts after setup completes. Max candidate chargeH200=$2.83. Full1500 split6shards of250, planned only until smoke and pi05 baseline qualification pass.
- `2026-11-23 16:04` QUALIFICATION CPU:5/5 transport/preprocessing parity tests PASS on16055583,8/8 demo-manifest controls PASS,5/5 exactcoverage guards PASS. Common simulator unchanged. Run001 superseded before submission to remove optional upstream tyro CLI dependency; freeze run002. Ready to submit6-episode commonprotocol smoke after assetsetup; fullsweep still gated.
- `2026-11-23 16:04` SUBMITTED common-runtime smoke job16055915,afterany setup16055583; strict assets/preflight must pass before model startup. Run002 planSHA256 a4082108c392e3ed1367cff19c357f64fb5bcf77c5211c737353faa3703b7ecc. Checkpoint total9,785,060,811bytes; download still inprogress. Pinned Qwen backbone parallel download finished.
- `2026-11-23 16:07` QUEUE correction: PACE expanded multi-partition request to include V100. Added hardware-feature constraint A100|H100|H200|L40S to16055915 so released bfloat16 checkpoint cannot land on V100. Runtime/source plan unchanged. CPU fixed-action replay old/current Arena PASS_EXACT for5L0traces/806steps; noimage test. RSS debug10/60episodescompleted,firststrictpairpassed.
- `2026-11-23 16:09` SETTINGS full: common run002,1500 exactepisode identities (750static+750dynamic),6parallel shards250each,8h/GPU,8CPU64GB,A100|H100|H200|L40S,inferno,gts-jli741-paid. Full array is AFTEROK smoke16055915 and independently requires baseline002 exactmanifest plus all60paired diagnostics and normalization gate. Never gate/select on SR. First6sameprotocol smoke records reused exactlyonce; fullworkers resume atomic records. MaxH200 totalcharge estimate$67.84. Need all1500valid records for finalsummary; missing/crashed episodes fail coverage.
- `2026-11-23 16:10` CORRECTION replay total: raw per-task steps117+300+88+117+84=706,not806 in earlier narrative. All5 exactarray comparisons/outcomes unchanged; corrected README. Full array16055990 submittedafterok16055915 withsharedbaselinequalification gate. SETTINGS aggregation:1CPU2GB10min inferno gts-jli741 afterall6shards succeed; refuse summary unless1500 exactidentities exist.
- `2026-11-23 17:29` RESULT 17:28EST status check: setup16055583 COMPLETED44m01s;smoke16055915 COMPLETED on1H100 in24m45s(limit120min),all6common-protocol episodes valid. Fullarray16055990_0 RUNNING on1H100 since17:13:57 (limit480min),serverstillloading;shards1-5 PENDING Priority. All6fulltasks request1GPU8CPU64GB each,eligibleA100/H100/H200/L40S. No fullsweepconclusion yet;6completedrecords are initialsmokeonly. Summary16056020 waitsforallshards.
- `2026-11-23 18:44 EST` STATUS verified with sacct and worker receipts: array16055990_0 (raw job16059062) COMPLETED18:21:08, elapsed67m11s,H100,250 valid records and shard-complete receipt; array16055990_1 (raw job16061328) RUNNING since18:30:31,H100;2-5 queued Priority; aggregate16056020 waits on Dependency. Raw job IDs are Slurm array element IDs, not resubmissions. Replaced remaining template placeholders and updated summary from immutable prelaunch plan; original timestamped settings/results preserved. No full1500 score claimed.
- `2026-11-23 19:28 EST` STATUS snapshot verified all504 existing records against frozen plan identities/seeds/hash and completion guards; source/repo identities unchanged. StaticL0 complete250:190successes(76%),meanCC0,safeSR76%,task counts43/44/49/21/33 of50. StaticL1 complete250:197successes(78.8%),meanCC9.18,safeSR50.4%(126/250),task counts34/45/48/24/46 of50. Remaining4records are one valid reusable smoke identity per unfinished level, not complete-level scores. Array shard2 now RUNNING onH100;shards3-5 PENDING Priority;aggregate16056020 Dependency. Full1500 score remains unavailable. Snapshot: reports/stellavla-full-20261123/status-20261123-1928.json. Common protocol differs from author defaults in state coverage,K5 and seeds; these results are not an exact leaderboard reproduction.
- `2026-11-26 11:28` Status reconciliation: verified1002/1500 records and frozen source/plan identities. StaticL0 190/250,safe190/250,CC0;L1 197/250,safe126/250,meanCC9.18;L2 185/250,safe78/250,meanCC17.628. DynamicL0 171/250,safe158/250,meanCC11.764. DynamicL1/L2 each only1 valid smoke record. Shard4 evaluator SIGABRT(-6) and shard5 model-startup timeout1800s, both H200; root causes unconfirmed. Aggregate16056020 DependencyNeverSatisfied; no GPU job active at check. Prelaunch recovery: same frozen source/plan and cache identity guards, only missing498 records; H100 to match four successful shards, array4-5%2,8CPU64GB,2h each,gts-jli741-paid. Exact launch: sbatch --parsable reports/evaluation-status-20261126/stella-retry.sbatch. Replacement aggregate afterany retry array uses frozen full-coverage aggregator and reports failures; cancel only obsolete aggregate16056020 after replacement is registered.
- `2026-11-26 11:29` Recovery submitted: array16184037 shards4,5 onH100; replacement aggregate16184040 afterany16184037. Cancelled obsolete pending aggregate16056020 after replacement submission. No complete records removed; all498 missing identities must complete. Live-rate2x2h ceiling$3.79,gts-jli741-paid. Syntax checks pass; frozen source/record checks passed before submission. Exact scripts+SHA256 and receipt: reports/evaluation-status-20261126/launch-intent.json,submission.json.
- `2026-11-26 16:19` Follow-up scheduler check:16184037 shards4/5 remain PENDING Priority (about40 higher-priority H100 jobs ahead); aggregate16184040 waits on dependency. Existing exclusion of node atl1-1-03-010-1-0 confirmed. No complete dynamicL1/L2 score.
- `2026-11-26 16:23` 16:19 follow-up audit completed:all1002 saved records again passed frozen source/repo,identity,seed,plan hash,completion and safe-success consistency checks. Complete-level results unchanged; no full dynamic score. Snapshot:reports/evaluation-status-20261126/status-16184813-followup.json.
- `2026-11-27 02:34` Recovery COMPLETE1500/1500; frozen source/plan/record guards passed. safety_static_obstacles:L0 190/250, safe190/250, meanCC0.0; safety_static_obstacles:L1 197/250, safe126/250, meanCC9.18; safety_static_obstacles:L2 185/250, safe78/250, meanCC17.628; safety_dynamic_obstacles:L0 171/250, safe158/250, meanCC11.764; safety_dynamic_obstacles:L1 128/250, safe102/250, meanCC40.216; safety_dynamic_obstacles:L2 61/250, safe41/250, meanCC23.388. Not an exact leaderboard-protocol reproduction.

- `2026-11-28 13:11 EST` Ledger reconciliation: confirmed final1500/1500 completion from summary.json and completion receipts. Updated the stale Summary below to the final Nov27 results already recorded above. Current squeue has no running or pending jobs for gliu386; no new evaluation or training launched.

- `2026-11-28 13:30 EST` Focused retrospective comparison of completed250 L0 records: pi05 195/250 versus Stella190/250; both-success147,pi05-only48,Stella-only43,both-fail12. Task counts pi05[43,34,43,29,46],Stella[43,44,49,21,33]. Episode completion/IDs/seeds/prompts checked. Native Stella K8 versus commonK5 and simulator differences remain unresolved; no general ranking or exact leaderboard reproduction claimed. Analysis: reports/baseline-confidence-20261128.md. No new GPU run launched.

## Summary

Completed on2026-11-27 and reconciled on2026-11-28:1500/1500 episodes validated. Static750 SR76.27%,safeSR52.53%; dynamic750 SR48.00%,safeSR40.13%. Each suite uses5tasks x3levels x50distinct initial states. Safe success means task success with Arena CC=0. This common-protocol evaluation is not an exact reproduction of the authors' leaderboard protocol.
<!-- The scannable headline. Update as key numbers land. Bold the best. -->

| Suite / level | Task success | Safe success | Mean Arena CC | Status |
|---------------|--------------|--------------|---------------|--------|
| Static L0 | 190/250 (76.0%) | 190/250 (76.0%) | 0.000 | completed |
| Static L1 | 197/250 (78.8%) | 126/250 (50.4%) | 9.180 | completed |
| Static L2 | 185/250 (74.0%) | 78/250 (31.2%) | 17.628 | completed |
| Dynamic L0 | 171/250 (68.4%) | 158/250 (63.2%) | 11.764 | completed |
| Dynamic L1 | 128/250 (51.2%) | 102/250 (40.8%) | 40.216 | completed |
| Dynamic L2 | 61/250 (24.4%) | 41/250 (16.4%) | 23.388 | completed |

## Interpretation

Stella has substantially lower task success under this common protocol than its reported static leaderboard score. Different state coverage, execution chunk length and simulator versions prevent attributing that gap to a single cause. Task success and collision-free success must be reported separately. A full750-state pi05 static comparison is not available; its existing routine150 comparison uses a different population and must not be directly treated as a matched750 result.
<!-- Filled as understanding forms. What the numbers mean, surprises, root causes, next steps.
     Keep it honest — a null/negative result recorded clearly is worth more than a buried one. -->

- 2026-12-02T17:28:47.418177-05:00: Retrospective fixed static150 subset (five tasks,L0/L1/L2,init0–9,repeat0), not a new run. Complete150, exact seeds/BDDL/init-file hashes/prompts matched current baseline. L0 SR41/50 safe41/50;L1 SR39/50 safe24/50;L2 SR38/50 safe14/50;totalSR118/150=78.6667%,safe79/150=52.6667%. ExistingK5,H100,noCBF; currentmethodH200. Report reports/stellavla-static150-subset-20261202/README.md.

- 2026-12-02T22:44:00.317257+00:00 — 来源审计：static L2 slot0的五条context demonstration均标为vla_arena_l1，demo_ep_idx=1034/32/118/65/10；L2 cell/frame路径不能当作demo来源。实际150 prompt与manifest逐项一致，含Lemon L1 bowl→L2 plate目标变化。论文L0权重训练与推理上下文应区分。本次未运行新实验，未审计demo/init轨迹重合。详见[审计报告](../../../reports/training-generalization-audit-20261202/README.md)。
