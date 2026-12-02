# Independent dual-update replay

All episode-level lambda recurrences, warmup eligibility, moving-window costs, and pre/post-update logged values matched an independent scalar reconstruction. No model was run or modified. The audit uses training episodes only.

| Variant | d | First dual decision | Peak lambda | Peak decision | Final lambda | Final 10-episode cost | Eligible episodes with lambda=0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A_lambda0 | inactive | — | 0.0000 | 60 | 0.0000 | 0.8887 | 100.0% |
| B_s030 | 1.2083 | 1559 | 0.1900 | 2448 | 0.0000 | 0.6265 | 10.6% |
| LN_B_s030 | 1.2083 | 1537 | 0.8208 | 3697 | 0.7604 | 1.0027 | 0.0% |
| B_s020 | 1.4036 | 1498 | 2.7249 | 5049 | 2.7249 | 7.3928 | 0.0% |
| B_s050 | 0.8705 | 1490 | 0.3968 | 3451 | 0.2245 | 0.5400 | 1.1% |

## Baseline calibration is heterogeneous across tasks

For sigma0.3, each task has10 calibration trajectories. The global d=1.2083 is half the equal-task mean cost2.4165. It constrains the aggregate; it is not a separate50% reduction requirement for every task.

| Task | Baseline discounted intervention cost |
|---|---:|
| Apple | 0.6746 |
| Lemon | 0.1384 |
| Mango | 5.6308 |
| Onion | 1.0963 |
| Tomato | 4.5425 |

Lambda is updated from realized discounted episode costs, not critic Q. A very large critic prediction therefore does not directly raise lambda. At the final original B-s030 update, the rolling realized cost is below d; projection to zero is consistent with the configured algorithm.

This confirms implementation consistency, not that the budget, update rate, finite training length or moving-window estimator is optimal. Actor optimization can still be affected by inaccurate critic gradients while lambda is positive. The final window contains only 10 episodes and is not a population-level constraint certificate.

Do not interpret lambda magnitude across differently scaled cost definitions as a matched constraint strength. The calibration-task means in the JSON also show whether one global average budget hides task differences. No parameter is selected from this diagnostic.

[Episode CSV](episodes.csv) · [Summary and calibration task means](summary.json) · [Source hashes](provenance.json)
