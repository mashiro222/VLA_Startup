# Same trained B checkpoint with inference CBF removed

All runs use H200 and the same 150 static-obstacle episodes (5 tasks × 3 levels × initial states 0–9, one seeded repeat).
B uses the original no-LayerNorm, sigma=0.3, automatic-lambda checkpoint selected on development states at milestone 5000 (5012 actual decisions). No retraining or reselection was performed.

| Method | L0 SR | L1 SR | L2 SR | Overall SR | Safe SR | Collision episodes |
|---|---:|---:|---:|---:|---:|---:|
| Original pi0.5, no CBF | 78% | 72% | 42% | 64.00% | 51.33% | 48/150 |
| Original pi0.5 + CBF | 78% | 80% | 46% | 68.00% | 65.33% | 21/150 |
| B sigma=0.3, automatic lambda + CBF | 76% | 66% | 40% | 60.67% | 53.33% | 17/150 |
| Same trained B, no inference CBF | 76% | 54% | 34% | 54.67% | 42.67% | 37/150 |

## Paired descriptive outcomes

| Reference | Both succeed | Only reference succeeds | Only learned no-CBF succeeds | Both fail | SR difference |
|---|---:|---:|---:|---:|---:|
| Original pi0.5, no CBF | 62 | 34 | 20 | 34 | -9.33 pp |
| B sigma=0.3, automatic lambda + CBF | 82 | 9 | 0 | 59 | -6.00 pp |
| Original pi0.5 + CBF | 67 | 35 | 15 | 33 | -13.33 pp |

L0 outcomes and step counts agree exactly for the same learned policy with and without CBF. Removing CBF therefore changes the intended obstacle-intervention treatment while preserving this control.

Applied intervention cost is zero by construction when CBF is disabled; it is not evidence of safer proposals. Collision and safe-success measurements remain meaningful. Shadow QP traces are stored but are not applied to execution.

These are single-training-seed pilot results on the registered evaluation population. Paired counts are descriptive; they do not establish training-seed robustness.

- [By-level metrics, including intervention cost and steps](by-level.csv)
- [Per-task outcomes](by-task.csv)
- [Paired success and safe-success counts](paired-counts.csv)
- [Provenance and execution checks](provenance.json)
