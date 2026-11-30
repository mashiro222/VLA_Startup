---
id: 2026-11-23-pi05-repeatability
title: Isolate pi05 default-evaluation changes using the old loop on H200
status: done
created: 2026-11-23
updated: 2026-11-28
hypothesis: The changed default score41/50 to43/50 reflects hardware/runtime or evaluator differences amplified by continuous policy RNG; weights are identical.
key_metric: Exact episode outcomes and steps against both prior50 runs
key_value: 43/50; full comparison saved
baseline: A100 old loop41/50; H200 native loop43/50
method: Reuse unchanged legacy audit script/source and original verified weights on the same H200 allocation as native50
artifacts:
  run: runs/rss-legacy-loop-h200-20261123-001
  report: reports/pi05-repeatability-20261123
---

# Same-H200 legacy-loop control

## Goal & Hypothesis
Distinguish evaluator-path effects from differences associated with the A100-to-H200 runtime change. One control cannot identify GPU arithmetic separately from every host/runtime effect; identical episode outcomes/lengths are evidence of agreement, not full action equality.

## Settings
Registered before launch. Reuse scripts/arena_baseline_audit.py unchanged and all source hashes from Nov19; original checkpoint17files must match the already verified manifest. StaticL0,5tasks x10 repeats of init0,NumPyseed7 once,persistent JAXkey0,K5/H10,10flowsteps,10settle+300controlsteps. No CBF or learning. Preserve all50 outcomes and full legacy action/state/chunk traces. No score threshold, no partial resume. Existing authorized H200 job16051488 (gts-jli741),6CPU/1GPU,step limit2h; no new allocation. Exact command and launcher hashes recorded before execution.

## Results log

- `2026-11-23T19:34:47.787992-05:00` Prelaunch audit: all legacy frozen source digests match. Prior41/50 versus43/50 differ in8episode outcomes (5fail→success,3success→fail). First episode129vs131steps implies26vs27 inference calls, so subsequent native RNG offsets differ. No cause assigned to initial divergence. Control prepared to preserve old code while matching H200 hardware.
- `2026-11-23T19:36:13.112275-05:00` Exact prelaunch command: `srun --jobid=16051488 --overlap --exact --nodes=1 --ntasks=1 --cpus-per-task=6 --gres=gpu:1 --time=02:00:00 --output=/storage/scratch1/1/gliu386/VLA_Startup/reports/pi05-repeatability-20261123/control-slurm.log bash /storage/scratch1/1/gliu386/VLA_Startup/reports/pi05-repeatability-20261123/launch-legacy-h200.sh`. Launcher syntax parsed; frozen legacy source check passes; existing allocation has no other GPU steps.
- `2026-11-23T19:36:54.390048-05:00` Control sources/configuration and all17 checkpoint files passed. Starting unchanged legacy loop on H200; exact command and launch context saved in control-context.json.
- `2026-11-26 11:28` Status reconciliation: old control step16051488.44 was CANCELLED/SIGKILL Nov23 19:43:58 before episodes.json or summary.json. Checkpoint/source/config preflight had passed; no result and no established cancellation cause. Prelaunch recovery in NEW runs/rss-legacy-loop-h200-20261126-001; unchanged legacy evaluator, all17 checkpoint hashes/config/source equality required. New H200 allocation changes physical GPU and host, so cannot claim same-device control against Nov23 native50. One50-episode run, no partial resume/score threshold. gts-jli741-paid,6CPU64GB,90min. Exact launch: sbatch --parsable reports/evaluation-status-20261126/pi05-retry.sbatch. Isolated driver reports/evaluation-status-20261126/run_legacy_h200_retry.py; original run preserved.
- `2026-11-26 11:29` Recovery submitted:16184039,newH200,90min,6CPU64GB,gts-jli741-paid;live-rate ceiling$2.12. Fresh run rss-legacy-loop-h200-20261126-001. No completed repeatability score yet. Original cancelled attempt retained. Batch job continues independently of chat tool session.
- `2026-11-26 11:30` Recovery16184039 confirmed RUNNING on atl1-1-03-019-2-0 at final status check; startup/preflight phase, no new episodes or throughput yet. Stella16184037 shards4/5 remain PENDING Priority. Queue snapshot saved in reports/evaluation-status-20261126/queue-snapshot.txt.
- `2026-11-26T11:31:15.058076-05:00` Control sources/configuration and all17 checkpoint files passed. Starting unchanged legacy loop on H200; exact command and launch context saved in control-context.json.
- `2026-11-26T11:51:17.045271-05:00` Complete50: 43/50, meanCC0.0. Comparison against both prior runs saved in legacy-h200-comparison.json; initial-divergence attribution needs interpretation.
- `2026-11-26 16:18` Verified completed H200 control43/50=86%, meanCC0. All50 success outcomes AND all50 episode step counts match prior native H200 run exactly. Versus old A100 run8 success outcomes differ. This weakens the evaluator-entrypoint explanation under H200; hardware/runtime association is not proof of GPU arithmetic as sole cause.

- `2026-11-28 13:30 EST` Retrospective comparison: legacy H200 versus native H200 agrees in all50 outcomes and step counts; versus old A100,8 outcomes differ(H200-only5,A100-only3),45 step counts differ. First episode131versus129steps shifts persistent model RNG consumption atK5; initial divergence cause still unknown. GPU-only causation not established. See reports/baseline-confidence-20261128.md; no new GPU run launched.

## Summary

As of2026-11-26: original H200 step was killed before any complete score. Fresh50 recovery16184039 submitted on a new H200 allocation; no claim of same-device repeatability. Prior A10041/50 and nativeH20043/50 remain unchanged.
Complete: 43/50. See reports/pi05-repeatability-20261123/legacy-h200-comparison.json. This diagnostic does not change the routine150 or existing Stella protocol.
