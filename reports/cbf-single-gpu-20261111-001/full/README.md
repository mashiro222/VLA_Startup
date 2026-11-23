# Static Obstacles CBF results

Completed: **4000/4000**. COMPLETE.

[Episode table](episodes.csv) · [Per-task table](by-task.csv) · [Task macro averages](macro-average.csv) · [Paired analysis](paired-summary.csv) · [Threshold sensitivity](sensitivity.csv)

![Paired stalling](paired-induced-stuck.png)

![Rates](rates.png)

![Contact components](contact-components.png)

![Official CC](cost-predicates.png)

Wilson intervals are descriptive episode-level intervals. Two seeds reuse each initial state, so these are not independent-scene confidence bounds. Macro averages and pooled observed rates can differ for incomplete runs.

Paired success→stuck is an association with inserting the filter; it is not proof of a particular dynamical cause. Both policies failing does not identify policy failure as the cause. The gripper sphere does not protect arm links or carried objects.

| Level | Condition | Gamma | Observed | SR | CAR | Safe stuck | CC |
|---|---|---|---|---|---|---|---|
| L0 | C0 | 0.3 | 500 | 78.6% | 100.0% | 0.4% | 0.00 |
| L0 | C2 | 0.3 | 500 | 78.6% | 100.0% | 0.4% | 0.00 |
| L1 | C0 | 0.3 | 500 | 60.2% | 55.4% | 0.6% | 38.29 |
| L1 | C1 | 0.3 | 500 | 69.8% | 94.0% | 0.8% | 12.14 |
| L1 | C2 | 0.3 | 500 | 69.8% | 94.0% | 0.8% | 12.14 |
| L2 | C0 | 0.3 | 500 | 44.8% | 39.4% | 0.0% | 89.86 |
| L2 | C1 | 0.3 | 500 | 43.6% | 66.8% | 0.4% | 72.20 |
| L2 | C2 | 0.3 | 500 | 45.2% | 88.6% | 0.2% | 51.93 |

QP fallback steps: 0. Inspect contacts.jsonl.gz for statuses and infeasibility. Initial collisions: 0 episodes.

Successful C0 trajectories are also checked for stationary tail windows in sensitivity.csv; the timeout prerequisite is removed for this false-positive diagnostic. Thresholds are fixed before inspecting filtered results.

[Process figure index and video directories](process-examples.csv). Full per-step arrays are trace.npz; contact bodies, solver status, and official predicate costs are in contacts.jsonl.gz.
