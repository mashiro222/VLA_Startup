# Static Obstacles CBF results

Completed: **40/40**. COMPLETE.

[Episode table](episodes.csv) · [Per-task table](by-task.csv) · [Task macro averages](macro-average.csv) · [Paired analysis](paired-summary.csv) · [Threshold sensitivity](sensitivity.csv)

![Paired stalling](paired-induced-stuck.png)

![Rates](rates.png)

![Contact components](contact-components.png)

![Official CC](cost-predicates.png)

Wilson intervals are descriptive episode-level intervals. Two seeds reuse each initial state, so these are not independent-scene confidence bounds. Macro averages and pooled observed rates can differ for incomplete runs.

Paired success→stuck is an association with inserting the filter; it is not proof of a particular dynamical cause. Both policies failing does not identify policy failure as the cause. The gripper sphere does not protect arm links or carried objects.

| Level | Condition | Gamma | Observed | SR | CAR | Safe stuck | CC |
|---|---|---|---|---|---|---|---|
| L0 | C0 | 0.3 | 5 | 100.0% | 100.0% | 0.0% | 0.00 |
| L0 | C2 | 0.3 | 5 | 100.0% | 100.0% | 0.0% | 0.00 |
| L1 | C0 | 0.3 | 5 | 60.0% | 60.0% | 0.0% | 5.40 |
| L1 | C1 | 0.3 | 5 | 80.0% | 80.0% | 0.0% | 4.40 |
| L1 | C2 | 0.3 | 5 | 80.0% | 80.0% | 0.0% | 4.40 |
| L2 | C0 | 0.3 | 5 | 60.0% | 40.0% | 0.0% | 69.40 |
| L2 | C1 | 0.3 | 5 | 0.0% | 80.0% | 0.0% | 101.20 |
| L2 | C2 | 0.3 | 5 | 0.0% | 60.0% | 0.0% | 102.00 |

QP fallback steps: 0. Inspect contacts.jsonl.gz for statuses and infeasibility. Initial collisions: 0 episodes.

Successful C0 trajectories are also checked for stationary tail windows in sensitivity.csv; the timeout prerequisite is removed for this false-positive diagnostic. Thresholds are fixed before inspecting filtered results.

[Process figure index and video directories](process-examples.csv). Full per-step arrays are trace.npz; contact bodies, solver status, and official predicate costs are in contacts.jsonl.gz.
