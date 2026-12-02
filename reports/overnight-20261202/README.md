# Overnight experiment and critic debugging — 2026-12-02

Active goal window: approximately 00:15–08:15 EST. The agent actively inspects results and fixes verified implementation errors; this is not an unattended report-only workflow.

Status at06:07 EST: all currently registered overnight jobs have reached a
terminal state. Both repaired formal150 evaluations **completed and passed the
full execution audit**, B16479942 and A16480209. All20 completed formal evaluations
are in the [central result table](../method-comparison-20261201/README.md), including
[300 task-by-level cells](../method-comparison-20261201/per-task-metrics.csv).

| H200 policy, all with CBF | L0 SR | L1 SR | L2 SR | Overall SR | Safe SR | Mean intervention cost | Episodes with CC>0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen pi0.5 baseline |78%|80%|46%|68.00%|65.33%|1.8035|21/150|
| Original B sigma0.3 |76%|66%|40%|60.67%|53.33%|0.6828|17/150|
| Repaired B sigma0.3, automatic lambda |78%|76%|42%|65.33%|64.67%|1.2519|15/150|
| Repaired A, lambda0 |84%|80%|44%|69.33%|68.00%|1.8618|8/150|

Each row uses the same150 initial-state/task/level/seed combinations. Cost is the
mean discounted episode intervention cost at common reporting sigma0.5, not
collision cost or critic Q. Repaired B improves over original B by4.67 percentage
points in success and11.33 in safe success, while its intervention cost increases.
Against frozen pi0.5+CBF, repaired B reduces intervention cost30.6% and intervention
frequency11.6%, but loses4 successes (98 versus102) and one safe success (97 versus98).
Against matched repaired A, B reduces cost32.8% but loses6 successes and5 safe successes.
This supports an observed performance/intervention tradeoff, not an across-metric win.
A's gain over baseline is only2 successful episodes and4 safe successes. All are
single-training-seed preliminary results; no seed, checkpoint or parameter was
selected using these formal test outcomes.

The largest numerical defect was substantially reduced. On10 registered diagnostic
trajectories per frozen policy, initial cost Q / observed cost return is4003.57/0.3264
for original B,21.28/3.4384 for actor+critic LayerNorm only, and1.3422/1.8867 for repaired B.
These involve different policies and are calibration diagnostics, not a benchmark.
The matched fixed-replay probe separately isolated bootstrap amplification from
max-cost TD targets. The executed repair adds **critic-only LayerNorm and mean10 TD
targets**, retains the original actor without hidden LayerNorm, and keeps its conservative
reward-min/cost-max actor objective. [Exact equations and implementation differences](https://github.com/mashiro222/VLA_Startup/blob/codex/critic-mean-target-debug/reports/critic-target-debug-20261202/implementation-note.md).

This does not establish convergence. Repaired B ended after5058 decisions/136 episodes
with moving realized training cost2.19110 above d1.208255 and lambda0.967196 still
increasing. Seven of5058 replay estimates still exceed the finite-horizon cost bound;
matched A has3/5022. Original LayerNorm control reproduced all133 training and200
development scalar outcomes of its historical same-seed run. Both repaired checkpoints
were selected solely on the registered development states40–49 before formal testing.

L2 remains the main transfer limitation. Its B SR42% is below baseline46%; Apple is2/10
versus0/10, Lemon remains0/10, while Mango and Onion each fall9/10→7/10. B's mean L2 Arena
CC23.7 is **lower than baseline43.68 but higher than repaired A8.68**. Six failed B
trajectories account for1077/1185 of its L2 CC. Arena CC is accumulated benchmark
violation cost, including terminal penalties, not a count of distinct physical collisions.
The intervention filter covers end-effector translation; these observations do not
prove reduced state OOD or comprehensive collision protection.

- [Repaired B training and numerical evidence](https://github.com/mashiro222/VLA_Startup/tree/codex/critic-mean-target-debug/reports/critic-target-debug-20261202).
- [Matched repaired A report](https://github.com/mashiro222/VLA_Startup/tree/codex/critic-mean-target-debug/reports/critic-target-A-20261202).
- [Complete development grids](https://github.com/mashiro222/VLA_Startup/tree/codex/critic-mean-target-debug/reports/critic-target-debug-20261202/development-comparison).
- [B formal W&B](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/8c71b91532f3678b) · [A formal W&B](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/a36e22b251e0822d). Both finished; each has verified4-row level/overall and5-row task tables plus CSVs.
- [Full job history, including failed attempts and deliberate releases](job-history.csv).

The renderer failed on two nodes independently of policy weights/CBF. Allocations
were retained for controlled debugging and then deliberately released; unchanged
recovery excluded the two affected nodes and completed. The underlying driver/hardware
cause remains unresolved. All source, failure, retry, selection and result receipts
are preserved. The publication helper also now handles delayed W&B summary visibility
with a read-only verification retry, without duplicating uploaded run history.

The next useful training question is whether a longer matched A/B budget reaches a
stable development tradeoff and satisfies d; the current5k budget is too short to
claim convergence. No extended run, new d, new sigma or additional seed was selected
or launched from the formal test results during this overnight goal.

## Completed no-CBF ablation

Job **16471291** completed successfully in **41m58s**. All 150 registered episodes
passed the execution audit; W&B's online mirror received the terminal event.
[Full comparison and downloadable tables](learned-no-cbf-comparison/README.md).

| H200 method | L0 SR | L1 SR | L2 SR | Overall SR | Safe SR |
|---|---:|---:|---:|---:|---:|
| Original pi0.5, no CBF | 78% | 72% | 42% | 64.00% | 51.33% |
| Original pi0.5 + CBF | 78% | 80% | 46% | 68.00% | 65.33% |
| B sigma=0.3, automatic lambda + CBF | 76% | 66% | 40% | 60.67% | 53.33% |
| Same selected B checkpoint, no inference CBF | 76% | 54% | 34% | 54.67% | 42.67% |

Removing CBF from this B policy loses 9 successful episodes and gains none;
collision episodes increase from 17 to 37. All 50 L0 pairs match exactly for
success and step count. This pilot does not show an improvement over raw pi0.5
without the filter. Applied intervention cost is zero by construction in the
no-CBF arm and cannot be interpreted as safer proposals.

[W&B run](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/2560b3b36ceceee2).

## Registered tasks

| Task | Job | Settings | State at registration |
|---|---|---|---|
| No-CBF wrapper regression / frozen setup checks | 16471289 | CPU, paid, 15min | Running |
| B sigma0.3 automatic lambda, inference CBF OFF | 16471291 | H200, paid/inferno/nice0, 90min | After successful validation |
| Replay regression + actual checkpoint equality | 16471290 | CPU, paid, 15min | Running |
| Critic diagnostic retry | 16471292 | H200, paid/inferno/nice0, 8h | After successful validation |

No-CBF reuses original no-LayerNorm B's development-selected 5000-decision checkpoint, trained for 5012 actual decisions. There is no retraining, recalibration, or new selection. Evaluation remains 5 tasks × 3 levels × initial states0–9, one repeat, with the same stochastic policy seed per episode. The environment's normal controller clipping remains active; a shadow QP is recorded but never applied. Zero applied intervention is therefore a construction, not evidence that proposals are safe.

Matched existing H200 SR: raw pi0.5 78/72/42% (overall64%); this B with CBF 76/66/40% (overall60.67%). Both must be compared to the new arm using task success, collision and safe success, with paired outcome counts.

The former debug job16428230 failed on2026-12-01 at22:53:59 after8m50s. Cause: the audit opened an inference-only checkpoint without replay. Retry uses the full training resume, requiring identical metadata, networks, update counters, entropy state and lambda to the frozen inference checkpoint before any VLA server startup. The failed run is preserved.

## Live sources

- No-CBF run: `../../runs/rss-learned-no-cbf-20261202-B-s030/`
- Debug run: `/storage/scratch1/1/gliu386/VLA_Startup_critic_ln/runs/rss-critic-ln-debug-20261202/`
- Debug branch: `codex/critic-layernorm-debug`, fix715d245.
- No-CBF implementation: d555312, with SHA256 manifest alongside this report.
- Submission receipt: [jobs.json](jobs.json).

## Status log

- 00:17 EST: both CPU jobs running; H200 jobs depend on successful tests. Prior obsolete held jobs remain held. No new evaluation or numerical critic result yet.

- 00:22 EST:4 no-CBF/raw control regressions passed;24 debug regressions passed. Actual original resume contains5012 replay transitions and exactly matches selected inference checkpoint networks/state. Pending debug16471292 replaced before allocation by16471464, whose launcher retains the H200 allocation on worker errors for active agent debugging. Numerical CPU audit registered separately while H200 waits.

- 00:35 EST: no-CBF H200 job16471291 started at00:31; model import/startup in progress, no episode result yet. CPU saved-checkpoint audit16471486 completed in5m01s: original cost-Q replay median3907.685, LN15.855; terminal targets verified. Follow-up read-only target decomposition16471951 running. Debug16471464 still pending. [Numerical audit report](https://github.com/mashiro222/VLA_Startup/blob/codex/critic-layernorm-debug/reports/critic-ln-debug-20261202/README.md).

- 00:55 EST: learned no-CBF evaluation71/150 complete. All50 L0 pairs exactly match the same B+CBF checkpoint for success,steps,collision,seed and policy identity:38/50=76%. Online W&B mirror recovered with explicit destination; no simulation restart. H200 sampled68% utilization and10.0GiB GPU memory. Separate registered fixed-actor max-vs-mean cost-critic diagnostic16472535 has started on H200; it never reads test episodes or updates a policy. Main8h diagnostic remains pending.

- 01:49 EST: all18 completed formal evaluations are now included in the [central table](../method-comparison-20261201/README.md). Fixed-actor paired cost probe16473144 completed80260 updates/arm: max-target Qmean2656.7 versus mean-target0.337. Reward counterpart16473793 also completed; mean targets reduced but did not remove large terminal-Q errors. Critic-only LayerNorm follow-up16474320 is running. The [combined repair candidate](https://github.com/mashiro222/VLA_Startup/tree/codex/critic-mean-target-debug/reports/critic-target-debug-20261202) passed actual configuration/checkpoint preflight and is registered but not submitted until numerical follow-up is inspected. Dedicated8h debug16471464 remains queued.

- 02:05 EST: paired critic-only LayerNorm reward probe16474320 completed20m34s and W&B synchronized. Terminal Q MAE for no-LN/min, no-LN/mean, critic-LN/min, critic-LN/mean is634.654,43.893,31.668,14.223 respectively; combination improves endpoint diagnostics but residual error and late loss growth remain. [Curves and CSV](https://github.com/mashiro222/VLA_Startup/tree/codex/critic-layernorm-debug/reports/critic-ln-debug-20261202). Registered combined online candidate16474872 was submitted at02:01, paidH2003h, train/MC/development only. No formal test selection. To improve backfill eligibility, the still-pending original debug16471464 time limit was reduced8h→3h with every scientific stage and its priority unchanged; measured stage runtimes support the shorter request. The active overnight work window remains00:15–08:15 EST.

- 02:37 EST: both online H200 diagnostics started on atl1-1-02-012-16-0, passed in-allocation tests and full checkpoint/config preflight, then aborted in native MuJoCo image readback before online optimization. Both allocations are retained for active diagnosis; first-attempt logs remain intact. GPU graphics Xid31 errors are associated with their devices; application-versus-driver cause is not yet established. No new policy result is claimed.

[Intervention versus completion analysis](intervention-tradeoffs/README.md) now separates all episodes from descriptive both-success pairs. Lower intervention in isolation is insufficient evidence of improvement; no test-based parameter or checkpoint selection was performed.

- 02:59 EST: the renderer failure was isolated with controls: Arena+CUDA fails repeatedly on node16, Arena without CUDA succeeds there, and the identical Arena+CUDA script passes1000 steps on another H200 node (16475592, completed3m42s). Failure evidence and probes are [published](https://github.com/mashiro222/VLA_Startup/blob/codex/critic-mean-target-debug/reports/critic-target-debug-20261202/renderer-diagnosis.md). Old allocations were deliberately released after archiving. Unchanged scientific runs were resubmitted as16475899 (mean targets + critic-only LN) and16475900 (original LN diagnostic), paid/inferno/nice0/H2003h, excluding node16; both are pending for priority. No online training result yet.

- 04:37 EST: repaired B completed; selected5000 checkpoint SHA
`d8daa3e7422d107f03429e8a11cbaf2b516c736722d5cc60dbd88c5b138bbc33`.
Formal150 job16478421 submitted without retraining, recalibration or reselection.
Two wrapper regressions passed with JUnit receipt; projected commands are audited
against executed commands for every formal episode. Matched A job16477376 uses
the same repaired critic architecture/targets and disables dual updates with
lambda exactly0. Original LN control dev2500 reproduces historical SR57%.

- 04:57 EST: LayerNorm-only control16475900 completed1h45m23s; all133 training
and200 development outcome/cost summaries reproduce the historical same-seed run.
Matched repaired A has completed5022 decisions and its10 fixed-policy MC checks,
with finite gradients and3/5022 replay cost-bound violations (maximum excess0.594672).
B formal150 job16478421 started04:55:23 on H200 node9; wrapper tests/model startup underway.
[Actual overnight job history, including failures and cancelled preallocation](job-history.csv).

- 05:28 EST: A training and development completed; selection fixed at5000(actual5022),
SR85%,safeSR85%,common-sigma cost0.722709 on development. B development cost0.619358
is lower, with SR79%,safeSR78%; this is a potential performance/intervention tradeoff,
not evidence from the formal test. New formal A16480209 and unchanged B recovery16479942
are running. Node9 repeated Arena+CUDA failure independently of policy/CBF; its CUDA-free
control passed1000steps. Exact failure cause remains unresolved; operational node
exclusion does not establish a hardware defect. Old allocation16478421 cancelled only
after diagnostics completed.

- 06:07 EST: both fixed formal150 evaluations completed and execution-audited.
A16480209 elapsed33m47s, B recovery16479942 elapsed39m05s. Main table now20 complete
runs /60 level rows /300 task-level cells. Historical18 rows remain unchanged.
B results65.33% SR,64.67% safeSR; A69.33%,68%; baseline68%,65.33%.
W&B tables uploaded successfully; initial verification raced delayed cloud summary
visibility and was repaired with verify-only retries. Both cloud states nowfinished,
with exact source SHA and4/5 table-row checks passed. No active overnight worker remains.
