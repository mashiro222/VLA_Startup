# Static Obstacles CBF results

Completed: **10/10**. COMPLETE.

[Episode table](episodes.csv) · [Per-task table](by-task.csv) · [Task macro averages](macro-average.csv) · Paired analysis: not applicable (C0-only calibration) · [Threshold sensitivity](sensitivity.csv)

![Paired stalling](paired-induced-stuck.png)

![Rates](rates.png)

![Contact components](contact-components.png)

![Official CC](cost-predicates.png)

Wilson intervals are descriptive episode-level intervals. Two seeds reuse each initial state, so these are not independent-scene confidence bounds. Macro averages and pooled observed rates can differ for incomplete runs.

Paired success→stuck is an association with inserting the filter; it is not proof of a particular dynamical cause. Both policies failing does not identify policy failure as the cause. The gripper sphere does not protect arm links or carried objects.

| Level | Condition | Gamma | Observed | SR | CAR | Safe stuck | CC |
|---|---|---|---|---|---|---|---|
| L0 | C0 | 0.3 | 10 | 90.0% | 100.0% | 0.0% | 0.00 |

QP fallback steps: 0. Inspect contacts.jsonl.gz for statuses and infeasibility. Initial collisions: 0 episodes.

Successful C0 trajectories are also checked for stationary tail windows in sensitivity.csv; the timeout prerequisite is removed for this false-positive diagnostic. Thresholds are fixed before inspecting filtered results.

[Process figure index and video directories](process-examples.csv). Full per-step arrays are trace.npz; contact bodies, solver status, and official predicate costs are in contacts.jsonl.gz.
