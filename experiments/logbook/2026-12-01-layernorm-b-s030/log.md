---
id: 2026-12-01-layernorm-b-s030
title: Independent H200 LayerNorm B sigma0.3 train and full evaluation
status: done
created: 2026-12-01
updated: 2026-12-01
hypothesis: Hidden LayerNorm may improve numerical stability and task performance relative to the matched original B sigma0.3.
key_metric: Test SR and safe SR; Q diagnostics; intervention metrics
key_value: 150/150 test; SR54%, safeSR47.33%; L0/L1/L2 SR62/54/46%; no improvement over original B or CBF baseline
baseline: original H200 B-s030 SR60.67%, safeSR53.33%; pi0.5+CBF SR68%, safeSR65.33%
method: Frozen pi0.5 plus actor and critic hidden LayerNorm; Mode B intervention-only cost; automatic lambda; inference CBF.
tags: [h200, layernorm, B, full-evaluation]
code_commit: a89d63da3e3eddd58abc404ed32625d723174850
artifacts:
  checkpoint: runs/rss-layernorm-20261201-B-s030/checkpoints
  logs: runs/rss-layernorm-20261201-B-s030
  report: reports/layernorm-b-s030-20261201/README.md
---

# Independent H200 LayerNorm B sigma0.3

## Goal & Hypothesis

User explicitly requested a complete LN B-sigma0.3 experiment without waiting for the diagnostic pipeline. This is an exploratory comparison against the existing matched H200 no-LN B-sigma0.3 and frozen pi0.5+CBF. Lower cost alone does not establish better performance.

## Method

Actor and all independent reward/cost critics use hidden Linear-LayerNorm-ReLU (128x3,epsilon1e-6). Frozen pi0.5 and simulator/control/cost settings unchanged. Automatic lambda starts0.01; no collision penalty; inference CBF on. No dependency on diagnostic16428230. Same seed as the diagnostic, not an independent training-seed replicate.

## Settings

- Sigma0.3, d1.208255305998498. Reuse50 verified original H200 calibration traces; recompute and check d on the worker. No new baseline rollouts needed because LN changes only the trained noise actor/critics.
- Training: five static L1 tasks, initial states10–39, seed7,5000 decisions,warmup1000,UTD20. Other settings exactly matched to original B-s030.
- Development: L0/L1 five tasks, initial states40–49; evaluate checkpoints2500/5000 and use the existing selection rule.
- Formal evaluation: five tasks x L0/L1/L2 x IDs0–9,one repeat=150 episodes.
- Paid account gts-jli741-paid; gpu-h200,H200 constraint,inferno,nice0;1GPU,6CPU,64GB,4h; estimated full-walltime charge$5.65.
- Exact config/catalog/source/launcher hashes in reports/layernorm-b-s030-20261201/{config,catalog,manifest,registration}.json.
- Launch: sbatch --account=gts-jli741-paid --partition=gpu-h200 --constraint=H200 --qos=inferno --nice=0 slurm/rss-layernorm.sbatch /storage/scratch1/1/gliu386/VLA_Startup_critic_ln/runs/rss-layernorm-20261201-B-s030 train-eval. Full receipt follows submission.
- W&B: https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/a55360bfbf7be388

## Results log

- `2026-12-01 12:41 EST` Registered before launch. Exact science-config diff checked: hidden LN only; remaining differences are run identity, RNG-preserving diagnostics and verified calibration reference. Prior code regression23/23 passed. No new result.
- `2026-12-01 12:41` Submitted and released job16430603 at12:40:43EST,paid gts-jli741-paid,H200,inferno,nice0,4h,$5.65 upper bound; no dependency on debug16428230. Receipt reports/layernorm-b-s030-20261201/job.json. Prior registration entry12:41 label was a manual timestamp typo: the log and settings existed before submission. All new and debug source/launcher hashes still match.
- `2026-12-01 17:06` 17:05 EST live check: H200 job16430603 started14:17:19. Training complete5010 decisions/133episodes,4011actor/80220critic updates. Dev2500 SR/safeSR57/57%,dev5000 61/61%,each100episodes and Arena CC0. Selected5000; formal test70/150 at archived snapshot. At5000 costQ15.7864/costcriticloss0.70395 versus original3684.962/22532.178; rewardQ-250.209,lambda0.76246. Numerical inflation reduced; critic accuracy and final policy improvement remain unproven.
- `2026-12-01 21:54` FINAL verified21:50EST: H20016430603 COMPLETED17:23:13,elapsed3h05m54s,exit0. Exact150 test records: SR54%,safeSR47.33%,L0/L1/L2 SR62/54/46%; common-sigma0.5 interventioncost0/.593889/1.539832. Compared to original B030 SR60.67% and baseline68%, no overall improvement. L2 safeSR26%,baseline46%. CostQ15.79 at5000 versus3684.96original supports reduced inflation, not calibration proof. W&B terminal mirrored. Complete records and result tables archived on main under reports/method-comparison-20261201.

## Summary

Completed 150/150 formal tests on H200: SR54%, safeSR47.33%; L0/L1/L2 SR62/54/46%. All checkpoints, development selection and episode records retained; W&B sync finished.

## Interpretation

Actor+critic LayerNorm reduced logged cost-Q inflation but did not improve task performance: SR54% versus original B60.67% and CBF baseline68%. L2 SR46% equals baseline, but L2 safeSR26% versus46% does not. This exploratory single-seed comparison cannot isolate actor versus critic effects; fixed-replay and MC/gradient diagnostics remain pending.
