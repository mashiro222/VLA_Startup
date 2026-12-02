---
id: 2026-12-01-critic-layernorm
title: H200 LayerNorm and critic stability diagnostic
status: running
created: 2026-12-01
updated: 2026-12-02
hypothesis: Hidden LayerNorm may stabilize cost-Q bootstrapping; inspect actual returns and actor gradients before extending training.
key_metric: Cost Q vs return, gradient norms, development safe SR
key_value: pending
baseline: original B-s030 on H200
method: Isolated 128x3 actor/critic LN; three fixed-replay normalization cases; original/new on-policy MC; 5000-decision B sigma0.3 with identical H200 d and UTD20, development-only evaluation.
tags: [h200, debug, layernorm]
code_commit: 5a0dfc2
artifacts:
  checkpoint: runs/rss-critic-ln-debug-20261201/checkpoints
  logs: reports/critic-ln-debug-20261201/job.json
  report: reports/critic-ln-debug-20261201/README.md
---

# H200 LayerNorm and critic stability diagnostic

## Goal & Hypothesis
Hidden LayerNorm may stabilize cost-Q bootstrapping; inspect actual returns and actor gradients before extending training.
<!-- 2-4 sentences, written BEFORE running. The question, why it matters, the expected outcome,
     and the decision that hinges on the result. Link the prior experiment if this is a follow-up. -->

## Method

Frozen π0.5 + noise-space constrained SAC; hidden LayerNorm diagnostic.

## Settings

B σ=.3, d=1.208255305998498, actor+critic LN; 128×3, UTD20, warmup1000,5000 decisions, seed7; five L1 tasks IDs10–39; dev L0/L1 IDs40–49; no formal test.

Exact configs, source hashes, launcher commands, paid account, walltimes and W&B IDs are retained in the report registration/receipts and run directory. No GPU utilization or throughput is measured yet while queued.

## Results log
<!-- APPEND-ONLY. Newest at the BOTTOM. Every line timestamped. Never edit or delete a past line;
     corrections are new lines. Log milestones, eval numbers WITH their breakdown, crashes+fixes,
     decisions. This is the audit trail. -->

- `2026-12-01 11:51` Preregistered code/config: actor+critic hidden LN at width128/depth3/eps1e-6, UTD20 and sigma0.3/d1.208255305998498 unchanged; original no-LN checkpoints read without conversion. Five L1 tasks, train IDs10–39, 5000 decisions/warmup1000/seed7; dev L0/L1 IDs40–49, no final test. Three short fixed-replay LN cases (300 updates x UTD20 each), 10 original and 10 LN fixed-policy MC episodes on L1 init10, seeds900/901. H200 1GPU/6CPU/64GiB, paid/inferno/nice0/8h, estimated upper bound $11.31. Job runs unit regression tests before model startup; local+W&B diagnostics retained.
- `2026-12-01 11:59` Submitted H200 diagnostic16428230 (paid,8h,$11.31 upper bound), pending11:59EST. Separate CPU regression16428497 is running (paid,15min,$0.0041 upper bound). Scientific implementation commit5a0dfc2. No new critic or success metrics yet.
- `2026-12-01 12:04` 12:04EST: code/report pushed to codex/critic-layernorm-debug (fdfd16b); consolidated original/H200 results on main(e40332c). All registered source hashes and catalog paths verified. CPU regression16428497 is executing; at least first test completed, suite not complete. Import delay confirmed as Lustre cl_sync_io_wait, not an observed test failure. H200 diagnostic16428230 still pendingPriority; no new stability result yet.
- `2026-12-01 12:05` CPU regression job16428497 completed:23 passed in396.62s. Independent critic LN, old checkpoint behavior, exact resume and diagnostic RNG preservation verified. H200 diagnostic remains pending; no online performance result yet.
- `2026-12-01 17:08` 17:07 EST: dedicated8h H200 job16428230 remains PENDING Priority,paid/inferno/nice0. Queue helper reports67higher-priority jobs and0/96free H200s; no reliable start estimate. No extra jobs submitted. Separate onlineLN experiment finished5010decisions: loggedcostQ15.79 versus3684.96original,loss0.704 versus22532.18. This is training-journal evidence of reduced inflation; matched replay,gradient andMC diagnostics are still pending.
- `2026-12-01 21:54` 21:49EST: dedicated H20016428230 still PENDING Priority after about10h; paid gts-jli741-paid/inferno/nice0. Helper reports56 higher-priority pending jobs; squeue/scontrol tentatively estimate Dec2 07:18:30EST. Estimate may change. Separate LN formal test completed150: SR54%,safeSR47.33%; reduced Q inflation did not improve policy performance. Fixed-replay/MC/gradient diagnostic remains unrun.
- `2026-12-02 00:14` 2026-12-02 inspection: job16428230 FAILED after8m50s at2026-12-01 22:53:59EST; diagnostic used decisions-05000.pt, an inference checkpoint with no replay. No critic audit/stress/online diagnostic completed. Fix loads latest.pt full resume, requires exact network/metadata/update/alpha/lambda equality to decisions-05000.pt, and checks this on CPU before model startup. Missing/empty replay and mismatched networks are regression-tested. Retry in fresh rss-critic-ln-debug-20261202, preserving failed outputs; same H200 paid/inferno/nice0,8h plan. CPU validation gates retry.
- `2026-12-02 00:19` Retry job16471292 (H2008h paid/inferno/nice0,$11.31 upper bound) gates on CPU validation16471290. While GPU queues, registered read-only CPU inspection of original and LN full replay: cost support/terminal masks, finite-horizon Q bounds, behavior-return quantiles, and decomposed actor gradients. CPU cases use their own replay and are not causal LN comparisons; no optimizer updates or formal-test selection. Script scripts/audit_saved_critic_cpu.py,4CPU16G30min.
- `2026-12-02 00:21` User confirmed dedicated debug allocation should survive Python errors. Replacing pending16471292 before it starts: launcher now retains H200 on nonzero worker exit, writes explicit worker_failed_allocation_retained state, and waits for agent retry-request or release-allocation. The agent actively investigates; no blind automatic retry. Successful completion or Slurm8h limit releases resource. Immutable pre-guard manifest archived before launcher-hash update; scientific code/config unchanged.
- `2026-12-02 00:21` CPU16471290 passed24 tests in180s and verified actual original full resume: replay5012 transitions; all networks and training metadata match selected inference checkpoint exactly. Replacement allocation-retaining H200 job16471464 is pendingPriority;16471292 canceled before start, no GPU charge. Numerical CPU audit submitted (receipt reports/critic-ln-debug-20261202/cpu-audit-job.json), max$0.0164 paid.
- `2026-12-02 00:30` Read-only CPU audit 16471486 COMPLETED in 5m01s. Original B cost-Q p50=3907.6847 and 99.9800% exceed state horizon bound; LN p50=15.8553 and 18.5828% exceed state horizon bound. Terminal targets exactly equal immediate costs/rewards; terminal next features zero. Replay contains only bounded [0,1] costs. Actor gradient norms original reward=509.26, cost=1646.01 but lambda=0; LN reward=186.63, lambda-weighted cost=9.585. Historical behavior returns are not current-policy ground truth. CPU audit metrics appended to local W&B journal; raw JSON/NPZ retained.
- `2026-12-02 00:30` Register read-only bootstrap target decomposition: saved original B and LN 5000-decision checkpoints on their own complete training replay; CPU4/16G/20min, paid/inferno/nice0. Fixed independent actor sampling seed314159. Measure immediate terms, max-minus-mean cost target premium, mean-minus-min reward target discount, entropy backup, terminal Q errors and feature scale. No optimizer updates or SR evaluation; no production learner or pending-job source changes. Hypothesis: extreme ensemble reductions amplify existing value errors; measurements alone cannot establish causality. Command: sbatch --output=reports/critic-ln-debug-20261202/bootstrap-terms-%j.log reports/critic-ln-debug-20261202/bootstrap-terms.sbatch.
- `2026-12-02 00:32` Submitted registered read-only bootstrap audit as job16471951, paid/inferno CPU4/16G/20min; code d99dbbd. Existing H200 jobs16471291 and16471464 remain unchanged. Source decomposition uses pinned DSRL-pi0 commit7f48937: mean reduction/no entropy backup differ from current reward-min10/cost-max10/soft reward target. These differences require controlled diagnosis; not yet a proven root cause.
- `2026-12-02 00:39` Bootstrap audit16471951 completed in4m14s. Original cost max-minus-mean target premium216.0376 vs mean immediate cost0.03859; LN premium1.74227 vs immediate0.05469. Original reward min-versus-mean reduction127.174, entropy backup -4.411. This supports examining extreme-reduction feedback but is not a causal retraining test. Feature row RMS approximately1 in both, no unbounded input scale detected. A/B/LN training failures all end at horizon300; reward accumulation exact; no early-failure reward exploit found.
- `2026-12-02 00:39` Corrected W&B sidecar destination in pending debug script before worker starts: explicit entity gliu386-georgia-institute-of-technology/project cbf-dsrl/mode online, credentials already present in netrc. Preserved previous manifest and registered updated launcher SHA. Numerical source/config/checkpoint unchanged. Trigger was no-CBF sidecar selecting offline due missing entity/project; active no-CBF worker kept untouched and its separate tracking mirror is being recovered online.
- `2026-12-02 00:48` Register additional causal numerical probe motivated by measured216-point target selection premium: original fixed B-s030 actor and its complete5012-transition L1 training replay; fresh identical no-LN cost critics; paired batches/actor draws; only cost bootstrap reducer changes max10 vs mean10.10000 cost-critic updates per case, batch256, same Adam3e-4/gamma_c0.999/tau0.005, init7/replay161803/actor314159. No actor/reward-critic/dual updates, no environment steps, no formal/dev test episodes. H2001/CPU6/32G/45min paid/inferno/nice0. Distinct from existing LN replay stress test; probes reduction causality while8h job queues. No policy checkpoint produced or selected. First/last draw hashes and final RNG equality verify pairing.
- `2026-12-02 00:49` Submitted controlled max-vs-mean fixed-actor cost probe16472535,45min H200 paid/inferno/nice0,code31a1960; upper cost$1.06. W&B4f51cc7848b949a4. Same numerical objective except reduction, no policy/checkpoint selection or formal evaluation. Existing8h diagnostic16471464 remains queued unchanged.
- `2026-12-02 01:01` Completed H200 paired probe16472535 in5m06s; W&B online mirror terminal event confirmed. At10000 updates max-target Qmax mean2.7133 vs mean-target0.3904; max prediction7.477 vs3.532, horizon-bound fractions1.5625% vs0%. Identical initial tensors, paired first/last batch+actor draw hashes, matching final RNG states, actor unchanged. No catastrophic divergence yet, so this short result does NOT establish the original failure cause. Updates ran132–182/s after startup.
- `2026-12-02 01:01` Register extended paired fixed-actor cost probe, same protocol but80260 updates per case to match original B actual critic update count (verified final training episode). Motivated by short probe not reaching original failure time scale; original exceeded60 after roughly18k critic updates. New immutable run rss-cost-bootstrap-long-20261202. H2001/CPU6/32G/30min paid/inferno/nice0; measured132–182updates/s predicts15–21min compute plus startup. Still no actor/dual/reward updates, no environment or test usage. This is a numerical diagnostic, not a learned-policy experiment.
- `2026-12-02 01:02` Before submitting long probe, added exact final80260-update diagnostic snapshot (500-update periodic logging alone would end at80000). Original unlaunched registration preserved at runs/rss-cost-bootstrap-long-registration-only-20261202 and registration-before-final-snapshot.json; no job or cloud run had started. Fresh immutable registration follows. This is logging only; paired numerical updates unchanged.
- `2026-12-02 01:03` Submitted extended paired numerical probe16473144 (80260 updates per reducer), paid/inferno/nice0 H20030min. Started immediately on atl1-1-03-020-11-0. W&Bcda9719b3c55e215; code db89ded. Prior unused W&Bidentity db1061511bcb1d2a never uploaded or launched and remains archived as registration-only. No repeated scientific run was performed.
- `2026-12-02 01:18` REGISTERED reward bootstrap diagnosis: source d7cf963, fixed original B actor and alpha, original5012 training replay, no environment/actor/alpha/lambda updates. Two fresh paired reward critics use min10 versus mean10 TD reduction; all other settings identical including entropy backup, 80260 updates each to match original critic update budget. Paired init/batch/action RNG plus terminal-target production equality checked in worker. H2001/6CPU/32G/30min paid inferno nice0; preflight upper$0.7066 available$5756.41. W&B a73654c4b859eded. This is numerical diagnosis, not policy performance; soft reward Q does not obey raw -300 lower bound.
- `2026-12-02 01:26` COMPLETED fixed-actor matched-budget cost diagnosis16473144 in18m56s, paired80260 updates/arm. Max TD target: max-head Qmean2656.697/Qmax4253.550, state-bound violation100%, loss8395.854, gradient norm197044.422. Mean TD target: Qmean0.33707/Qmax3.17746, violations0%, loss0.000947, gradient norm0.05333. All paired init/draw/RNG/actor checks passed. W&B cda9719b3c55e215 mirrored terminal. Strong evidence of extreme-target feedback in current regime, not proof mean is calibrated or policy improves. Reward min/mean counterpart16473793 running. Opt-in repair isolated in codex/critic-mean-target-debug; old running/pending code untouched.

## Summary

Pending new results. Existing measurements remain in the consolidated results table; no improvement is claimed from a queued job.

## Interpretation

Numerical stability and task performance must be assessed separately. Hardware-matched reruns use the frozen original implementation; LayerNorm runs are a separate version.
