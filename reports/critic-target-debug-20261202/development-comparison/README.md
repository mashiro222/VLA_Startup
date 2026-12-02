# Complete development grids

H200; L0/L1 only, five tasks × initial states40–49 × one repeat. These are development results, not the150-episode formal test. Cost is the discounted sum of mean intervention cost per decision, recomputed at common sigma0.5; it is not the training sigma0.3 cost.

| Variant | Milestone (actual decisions) | Level | SR | Safe SR | Mean CC | Intervention cost | Selected |
|---|---:|---|---:|---:|---:|---:|---|
| Original-B | 2500 (2508) | all | 46.0% | 46.0% | 0.000 | 0.2235 | False |
| Original-B | 2500 (2508) | 0 | 48.0% | 48.0% | 0.000 | 0.0000 | False |
| Original-B | 2500 (2508) | 1 | 44.0% | 44.0% | 0.000 | 0.4469 | False |
| Original-B | 5000 (5012) | all | 62.0% | 59.0% | 0.250 | 0.3585 | True |
| Original-B | 5000 (5012) | 0 | 78.0% | 78.0% | 0.000 | 0.0000 | True |
| Original-B | 5000 (5012) | 1 | 46.0% | 40.0% | 0.500 | 0.7169 | True |
| ActorCritic-LN | 2500 (2501) | all | 57.0% | 57.0% | 2.320 | 0.2541 | False |
| ActorCritic-LN | 2500 (2501) | 0 | 66.0% | 66.0% | 0.000 | 0.0000 | False |
| ActorCritic-LN | 2500 (2501) | 1 | 48.0% | 48.0% | 4.640 | 0.5083 | False |
| ActorCritic-LN | 5000 (5010) | all | 61.0% | 61.0% | 0.000 | 0.2299 | True |
| ActorCritic-LN | 5000 (5010) | 0 | 62.0% | 62.0% | 0.000 | 0.0000 | True |
| ActorCritic-LN | 5000 (5010) | 1 | 60.0% | 60.0% | 0.000 | 0.4598 | True |
| Repair-B | 2500 (2547) | all | 61.0% | 61.0% | 8.560 | 1.2952 | False |
| Repair-B | 2500 (2547) | 0 | 62.0% | 62.0% | 0.000 | 0.0000 | False |
| Repair-B | 2500 (2547) | 1 | 60.0% | 60.0% | 17.120 | 2.5904 | False |
| Repair-B | 5000 (5058) | all | 79.0% | 78.0% | 4.510 | 0.6194 | True |
| Repair-B | 5000 (5058) | 0 | 84.0% | 84.0% | 0.000 | 0.0000 | True |
| Repair-B | 5000 (5058) | 1 | 74.0% | 72.0% | 9.020 | 1.2387 | True |
| Repair-A | 2500 (2555) | all | 69.0% | 67.0% | 4.280 | 0.5836 | False |
| Repair-A | 2500 (2555) | 0 | 74.0% | 74.0% | 0.000 | 0.0000 | False |
| Repair-A | 2500 (2555) | 1 | 64.0% | 60.0% | 8.560 | 1.1672 | False |
| Repair-A | 5000 (5022) | all | 85.0% | 85.0% | 6.250 | 0.7227 | True |
| Repair-A | 5000 (5022) | 0 | 90.0% | 90.0% | 0.000 | 0.0000 | True |
| Repair-A | 5000 (5022) | 1 | 80.0% | 80.0% | 12.500 | 1.4454 | True |

Only complete100-episode grids are included. Selection comes from the run’s predeclared safeSR/SR/CC/intervention rule; this exporter performs no selection. Single training seed; historical and repaired algorithms differ, so this is not a clean cost-objective ablation. Matched repaired A and B share architecture, target aggregation, training budget and seed; only their intervention objective differs.
