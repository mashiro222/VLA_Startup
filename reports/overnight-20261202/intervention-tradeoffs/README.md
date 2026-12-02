# Intervention versus task completion: descriptive check

All records are existing H200 formal tests, with matched states, scenario hashes and seeds. Each level has50 episodes. Cost is the common reporting-sigma0.5 discounted episode cost; it is not critic Q.

## All L1+L2 episodes

| Variant | N | SR | Cost | Steps | Intervention frequency | Low-motion windows |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 100 | 63.0% | 2.705 | 194.6 | 12.60% | 0.16% |
| A | 100 | 55.0% | 1.156 | 199.1 | 9.47% | 0.31% |
| B-s030 | 100 | 53.0% | 1.024 | 205.0 | 7.08% | 1.69% |
| LN-B-s030 | 100 | 50.0% | 1.067 | 219.3 | 6.83% | 0.28% |
| Repair-B-s030 | 100 | 59.0% | 1.878 | 194.3 | 11.15% | 0.21% |
| Repair-A | 100 | 62.0% | 2.793 | 187.9 | 14.01% | 1.96% |

## Same initial states where both baseline and method succeed

| Method | Level | Pairs | Baseline cost | Method cost | Baseline steps | Method steps |
|---|---|---:|---:|---:|---:|---:|
| A | L1 | 29 | 1.060 | 1.149 | 122.7 | 109.7 |
| B-s030 | L1 | 27 | 1.318 | 1.043 | 123.7 | 109.9 |
| LN-B-s030 | L1 | 22 | 1.061 | 0.829 | 116.3 | 121.1 |
| Repair-B-s030 | L1 | 30 | 1.272 | 0.634 | 125.3 | 108.8 |
| Repair-A | L1 | 33 | 1.114 | 1.078 | 121.3 | 109.2 |
| A | L2 | 15 | 1.533 | 3.022 | 142.3 | 130.7 |
| B-s030 | L2 | 14 | 0.843 | 1.189 | 153.9 | 141.6 |
| LN-B-s030 | L2 | 17 | 0.798 | 1.457 | 149.6 | 169.2 |
| Repair-B-s030 | L2 | 15 | 1.092 | 1.686 | 153.3 | 141.0 |
| Repair-A | L2 | 18 | 1.007 | 1.716 | 150.1 | 133.5 |
| A | L1+L2 | 44 | 1.221 | 1.788 | 129.4 | 116.8 |
| B-s030 | L1+L2 | 41 | 1.156 | 1.093 | 134.0 | 120.7 |
| LN-B-s030 | L1+L2 | 39 | 0.946 | 1.103 | 130.8 | 142.1 |
| Repair-B-s030 | L1+L2 | 45 | 1.212 | 0.985 | 134.6 | 119.6 |
| Repair-A | L1+L2 | 51 | 1.076 | 1.303 | 131.5 | 117.8 |

## Interpretation limits

- Lower intervention alone is insufficient; task success and safe success remain primary. A(lambda0) also changes the policy, so a decrease is not uniquely attributable to the learned constraint.
- Both-success pairs ask whether lower cost appears only because of failed tasks. They condition on an outcome affected by the methods and are not an unbiased causal comparison or a substitute for all episodes.
- Low-motion fraction means the end effector remains within1cm of the first position in a60-control-observation window (~3s). It is pooled by eligible-window count here. It is not an OOD measure or a definitive stuck detector; grasping can also have low motion.
- A single training seed and small per-task samples limit claims. No new parameters or checkpoints were selected using this analysis.

[All outcome strata](outcome-strata.csv) · [All matched outcome groups](paired-outcomes.csv) · [Provenance](provenance.json)
