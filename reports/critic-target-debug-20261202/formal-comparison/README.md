# Completed repaired-policy formal comparison

All four rows use H200, the same150 registered static-obstacle task/level/initial-state/seed combinations, and the same clip-first inference CBF. Each learned policy uses its development-selected checkpoint. These are single-training-seed preliminary results; no formal-test checkpoint or parameter selection was performed.

| Policy | SR | Safe SR | Mean intervention cost | Episodes with CC>0 | Mean Arena CC |
|---|---:|---:|---:|---:|---:|
|Frozen pi0.5 + CBF|68.00%|65.33%|1.8035|21/150|16.2600|
|Original B sigma0.3 + CBF|60.67%|53.33%|0.6828|17/150|2.6267|
|Repaired B auto lambda + CBF|65.33%|64.67%|1.2519|15/150|7.9800|
|Repaired A lambda0 + CBF|69.33%|68.00%|1.8618|8/150|3.0267|

Cost uses common reporting sigma0.5, gamma_c0.999, with within-decision mean control costs; it is not critic Q or Arena CC. Training sigma remains0.3 for both repaired policies.

| Policy | Level | SR | Safe SR | Intervention cost | Mean Arena CC |
|---|---|---:|---:|---:|---:|
|Frozen pi0.5 + CBF|L0|78%|78%|0.0000|0.000|
|Frozen pi0.5 + CBF|L1|80%|72%|1.2861|5.100|
|Frozen pi0.5 + CBF|L2|46%|46%|4.1244|43.680|
|Original B sigma0.3 + CBF|L0|76%|76%|0.0000|0.000|
|Original B sigma0.3 + CBF|L1|66%|60%|0.7773|0.740|
|Original B sigma0.3 + CBF|L2|40%|24%|1.2711|7.140|
|Repaired B auto lambda + CBF|L0|78%|78%|0.0000|0.000|
|Repaired B auto lambda + CBF|L1|76%|76%|0.7792|0.240|
|Repaired B auto lambda + CBF|L2|42%|40%|2.9766|23.700|
|Repaired A lambda0 + CBF|L0|84%|84%|0.0000|0.000|
|Repaired A lambda0 + CBF|L1|80%|78%|1.0367|0.400|
|Repaired A lambda0 + CBF|L2|44%|42%|4.5487|8.680|

## Paired interpretation

- Repaired B versus baseline:98 versus102 successes;76 both succeed,26 baseline-only,22 B-only,26 both fail. Safe success97 versus98. B has30.6% lower mean intervention cost and11.6% lower intervention frequency, but has not surpassed baseline success.
- Repaired A versus baseline:104 versus102 successes;84 both succeed,18 baseline-only,20 A-only,28 both fail. Safe success102 versus98. These small gaps do not establish a robust improvement.
- Repaired B versus matched A:98 versus104 successes,97 versus102 safe successes. Cost is32.8% lower for B; episodes with Arena CC>0 are15 versus8. Thus this run supports an intervention/performance tradeoff, not a claim that the constraint improves every safety/task metric.
- Original B versus repaired B: success91→98 and safe success80→97, with intervention cost0.6828→1.2519. Numerical repair helped completion/safe completion in this sample but its online comparison combines mean TD targets with critic-only LayerNorm and a different actor normalization choice relative to the historical LN control.

## L2 collision-cost concentration

L2 B mean CC23.7 is lower than baseline43.68 and higher than repaired A8.68. Six failed300-step B episodes contribute1077 of1185 L2 CC (90.9%). Apple improves0/10→2/10, Lemon remains0/10, Mango and Onion each drop9/10→7/10, and Tomato stays5/10 relative to baseline.

CC is accumulated Arena cost: the implementation adds each control step's `info["cost"]` and, at external timeout, the benchmark final cost. Temporal violations may contribute over many steps; final predicates can add a terminal penalty. It is neither distinct collision-event count nor simply positive-cost-step count. For B, the largest observed difference between CC and positive-cost-step count is10, consistent with these terminal-cost rules. This is a metric interpretation, not a new evaluation bug or a reason to change historical scores. A geometrical failure cause cannot be established from these scalar summaries alone.

## What remains unresolved

B ended training with moving realized cost2.19110 above d1.208255, lambda0.967196 increasing, and only5058 decisions/136 episodes. Sparse cost-Q bound errors remain. This does not establish policy or constrained convergence. Development and formal performance differ, and the L2 transfer result remains weak. Lower intervention does not itself measure state OOD. A longer matched A/B training budget and independent training seeds should be assessed using the fixed development protocol; no such follow-up was launched from this test result.

## Receipts

- B formal recovery16479942 COMPLETED0:0,39m05s; A16480209 COMPLETED0:0,33m47s. Each execution audit checked all150 records and equality of projected versus executed commands. The first failed B episode attempt was not scored; its one valid completed episode was preserved on recovery.
- Both W&B journals finished. Compact tables were uploaded; their initial immediate verification saw a stale cloud summary. Read-only verification retries confirmed source SHA,150 episodes,4 summary rows and5 task rows without duplicate uploads.
- [B W&B](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/8c71b91532f3678b) · [A W&B](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/a36e22b251e0822d).
- [Full cross-experiment table and task cells](https://github.com/mashiro222/VLA_Startup/tree/main/reports/method-comparison-20261201).
- [Summary CSV](summary.csv) · [Largest L2 collision-cost episodes](largest-L2-collision-counts.csv) · [Immutable source hashes](diagnostic-provenance.json).
- [B completion receipts](../formal-B/completed) · [A completion receipts](../../critic-target-A-20261202/formal/completed).
