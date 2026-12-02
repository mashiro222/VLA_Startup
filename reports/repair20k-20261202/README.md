# Repaired 20k training and actor LayerNorm comparison — 2026-12-02

Status: registered before submission; no new results yet.

Question: does additional online interaction improve the repaired policy's development performance and intervention tradeoff? Does actor LayerNorm help when the critics and TD targets already use the numerical repair? Fixed lambda0.01 is a separate control.

| Variant | Initialization | Actor LN | Critic LN | Lambda | Total decisions |
|---|---|---|---|---|---|
| B | Full-state continuation from repaired5058 decisions | no | yes | automatic, preserve current0.967196 |20000|
| B-actorLN | Fresh seed7, same official frozen pi0.5 | yes | yes | automatic, initially0.01 |20000|
| C-l001 | Fresh seed7, same official frozen pi0.5 | no | yes | fixed0.01, dual updates disabled |20000|
| A | Full-state continuation from repaired5022 decisions | no | yes | zero, dual updates disabled |20000|

All four use sigma0.3, d1.208255305998498 (inactive for fixed/off lambda), mean10 reward/cost TD targets, original actor reward-min10/cost-max10 objective, gamma/gamma_c0.999, 32D noise, K5, 128x3 MLPs, UTD20, batch256, replay20k, warmup1000 and the same clipping/CBF contract. No new calibration: cost definition and sigma remain unchanged. Reporting cost uses common sigma0.5.

Train all five L1 tasks, init10–39. Save candidates5000/10000/15000/20000 (finish the current episode). Development: five tasks x L0/L1 x init40–49 =100 per candidate. Use existing development safeSR/SR/CC/intervention/tie-break rule; only then run formal five tasks x L0/L1/L2 x init0–9 =150, one registered stochastic seed per episode. The previously observed formal5k results motivated this follow-up; the new experiment is exploratory, and no selection uses the new formal outcomes.

A/B retain full networks, target networks, all Adam states, alpha, lambda/history, replay and its sampling RNG, actor/global RNGs, driver RNG and episode counters. A new run-provenance hash is the only changed checkpoint payload field, with exact recursive equality verified on compute. Original5k checkpoint files and results remain untouched. Fresh C/B-actorLN do not inherit any learned critic/actor state.

A/B continuation has the same training endpoint budget as fresh controls, but previous runs had stopped and restarted. All original random states are preserved; cross-node floating-point differences remain possible even on H200. The actor-LN change is the only scientific parameter difference between B variants. This comparison holds critic LayerNorm on, so it does not isolate the effect of adding critic LayerNorm itself.

Resource request per arm: paid gts-jli741-paid, inferno, nice0, one H200,6CPU,64GB,6h maximum. Exclude atl1-1-02-012-16-0 and atl1-1-02-014-9-0 after repeated native rendering faults. Submission order B, B-actorLN, C-l001, A; same scheduling priority, independent jobs. Full training, final critic/MC audit, development and formal evaluation run within each job. Worker errors retain the allocation for diagnosis; completed simulations are not rerun because of publication failure.

Logging: local append-only journals, W&B training/evaluation records and tables, per-episode JSON/NPZ, manifests, selection and checkpoint hashes. New runs live under runs/rss-repair20k-20261202-<variant>. Job receipts and configuration snapshots are saved here and pushed to GitHub. Large checkpoints/traces remain local.

## Planned commands

`sbatch --parsable --output=reports/repair20k-20261202/prepare-%j.out slurm/repair20k-prepare.sbatch`

After successful validation, for B, B-actorLN, C-l001, A:

`sbatch --parsable --job-name=repair20k-<variant> --output=runs/rss-repair20k-20261202-<variant>/slurm/%j.out slurm/repair20k.sbatch <variant>`

## Results log

- 2026-12-02T11:39:47.885295-05:00: Registered four arms, unchanged splits/seeds/d, explicit full-state continuation checks. Validation and submission pending.

- 2026-12-02T11:47:00.114279-05:00: All38 regression tests passed in292.52s. CPU job16493989 is preparing immutable configs and exact full-state checkpoint copies. GPU jobs are submitted with afterok:16493989 and kill-on-invalid-dep, so no GPU starts unless preparation succeeds.

- 2026-12-02T11:49:02.169128-05:00: CPU validation16493989 COMPLETED0:0 (7m07s); all four actual-config preflights passed. Exact continuation rebind preserves full A/B state. Jobs B16494186, B-actorLN16494187, C16494188, A16494189 are now pending Priority, same paid/inferno/nice0; no remaining dependency. GPU upper estimate8.48 dollars each, total33.92. CPU request was routed by Slurm to cpu-medium, billed734 units/hour for the allocation.

- 2026-12-02T17:18:40.388568-05:00: Completed and action-trace-audited B20k: SR79.333/safe77.333, L0/L1/L2=84/98/56, commoncost1.024984; B-actorLN20k (dev-selected15k): SR79.333/safe74,94/94/50,cost1.627386; A20k: SR76.667/safe73.333,92/94/44,cost2.221307. Same registered150 states/seeds; single training seed. C worker SIGABRT at read_pixels ~50 decisions retained allocation idle from12:14 until17:13 restart; continuation job16507607 submitted unchanged science,paid H2006h. Report: main/reports/repair-followups-20261202/README.md.
