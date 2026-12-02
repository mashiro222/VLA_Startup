# Online critic diagnostic evidence

Ten fixed-policy trajectories per phase use five L1 tasks, training initial state10, and two registered episode seeds that also seed the noise policy. Partial phases are explicitly labelled. These are noisy calibration checks, not success-rate benchmarks or independent per-decision samples.

| Variant / phase | Episodes | Initial cost Q | Observed cost return | Initial MAE | Q above finite-horizon bound | Last-action MAE |
|---|---:|---:|---:|---:|---:|---:|
| LN-control / layernorm | 10/10 | 21.2793 | 3.4384 | 18.7980 | 27.59% | 9.3351 |
| LN-control / original | 10/10 | 4003.5696 | 0.3264 | 4003.2432 | 99.79% | 2380.2988 |
| repair / mean_targets_final5000 | 10/10 | 1.3422 | 1.8867 | 1.2976 | 0.00% | 0.0468 |

Cost bound: sum of gamma_c^i over the maximum remaining noise decisions, because each decision cost is in [0,1]. The violation fraction pools all observed decisions and uses tolerance0.001. A physically bounded estimate can still be inaccurate. The max-cost ensemble estimate is conservative, so MAE alone does not establish a bug. Last-action return includes early successful termination, which an imperfect critic need not predict exactly.

Soft reward returns, when present in the source, include entropy for future actions only. The ordinary finite task-reward bound does not apply to the soft reward Q. Actor-gradient components in online-diagnostics.csv are not critic optimizer gradient norms.

Within the LN-control run, phase original audits the historical no-LayerNorm checkpoint; phase layernorm audits the newly trained actor+critic LayerNorm control. Timeline rows labelled LN-control refer to its online LayerNorm training, not the historical checkpoint.

No policies, seeds, budgets, checkpoints, or selection decisions are modified by this exporter.
