# Critic diagnosis — December 2, 2026

This is a numerical debugging record, not a new success-rate benchmark. Existing
formal evaluation results and selected checkpoints are unchanged.

## Completed CPU inspection

Job **16471486** completed on `cpu-small`, paid account, in 5m01s. The loader
verified that each full resume checkpoint has exactly the same networks and
training state as its selected inference checkpoint. No optimizer step was taken.

| Measurement | Original B, sigma 0.3 | Actor + critic LayerNorm B |
|---|---:|---:|
| Replay transitions | 5012 | 5010 |
| Training episodes | 130 | 133 |
| Cost-Q median on replay actions | 3907.685 | 15.855 |
| Cost-Q maximum on replay actions | 4892.558 | 46.218 |
| Fraction above remaining-horizon bound | 99.980% | 18.583% |
| Historical behavior cost-return maximum | 17.298 | 36.442 |
| Ensemble max-minus-min, median | 179.743 | 1.394 |
| Mean cost TD target in audit batch | 3556.042 | 15.720 |
| Terminal target error, maximum | 0 | 0 |
| Reward actor-gradient norm | 509.257 | 186.629 |
| Lambda-weighted cost actor-gradient norm | 0 | 9.585 |
| Final lambda | 0 | 0.7604 |

Every stored decision cost is in `[0,1]`. With 60 remaining decisions and
`gamma_c=0.999`, the maximum possible initial cost return is about 58.264, and the
bound decreases as the horizon is consumed. The original cost-Q is invalid even
under the looser infinite-horizon upper bound of 1000. LayerNorm substantially
reduces this numerical failure, but does not make all values accurate.

Terminal next observations are zero and both reward and cost Bellman targets
equal the immediate term exactly on terminal rows. This check does not support a
terminal-mask implementation failure. Historical behavior returns come from a
changing policy, so their difference from current Q is **not** an unbiased
current-policy estimation error. The policy-independent bound is stronger
evidence. The state-bound calculation uses float32 features; tiny boundary
differences alone should not be interpreted as meaningful violations.

Artifacts: [original JSON](cpu-audit/original.json),
[LayerNorm JSON](cpu-audit/layernorm.json), matching NPZ arrays in the same folder,
and [full log](cpu-audit-16471486.log). Metrics are appended to the local journal
for W&B run `42ffdd12207d3993`; its sidecar will synchronize them.

## Training trajectory evidence

[Training trajectory audit](training-trajectory-audit.json) records raw-file
hashes and episode-end metrics in 1000-decision bins. The no-cost A arm, with
lambda held exactly at zero, also develops a large cost-Q (final 4127.224).
Original B ends at 3710.5 and the LayerNorm run at 17.457 in the episode-end log.
These are sampled actor-Q metrics and therefore differ from replay medians above.
The A result means neither the budget nor automatic lambda updates are necessary
for this instability. It does not identify the sole cause.

## Target reduction investigation

The locally pinned official DSRL-pi0 reference is
`nakamotoo/dsrl_pi0@7f48937d4553e95244cd81c79236a3256df80597`.
Its simulation launcher uses a 128x3 MLP and ten critics with `critic_reduction='mean'`:
[source](https://github.com/nakamotoo/dsrl_pi0/blob/7f48937d4553e95244cd81c79236a3256df80597/examples/launch_train_sim.py).
Its critic update also defaults to no entropy backup, and the learner does not
override that argument. Our implementation instead uses reward-min10,
cost-max10, and an entropy term in reward backup. These are algorithmic
differences, not identical replication of the upstream simulation recipe.

A registered read-only CPU probe measures extreme-versus-mean target shifts on
the **same sampled next actions**, terminal Q residuals, entropy contributions,
and input feature scales. It does not alter production code or train a replacement
policy. A fixed-checkpoint decomposition cannot establish whether using means
would prevent divergence during training.

The probe completed as **16471951**, in 4m14s. On exactly the same sampled next
actions, replacing the cost ensemble mean with its maximum increases the current
original target by **216.038 on average**, compared with an average immediate cost
of **0.03859**. The analogous LayerNorm quantities are **1.7423** and **0.05469**.
For reward targets, min10 lowers the original target by **127.174** relative to
mean10; its entropy-backup contribution averages **-4.411**. All ten cost heads
sometimes supply the maximum; this is not one single head always dominating.
Feature-vector RMS is about one in both runs. These frozen-checkpoint measurements
make extreme-reduction feedback a specific suspect, but do not establish which
change prevents instability in training. Raw results and exact provenance are in
[bootstrap-terms](bootstrap-terms/).

The [termination audit](termination-audit.json) checks all saved training episode
records for A, B and LayerNorm. Every failed episode reaches the 300-control-step
horizon; there are no early failure terminations. Reward equals `-steps + success`
for every episode, and no episode records a QP solver failure. The observed runs
therefore do not show an early-failure reward exploit.

At 00:39 EST, the debug supervisor's W&B sidecar was given explicit, previously
verified destination arguments. The original pending launcher manifest was
archived and its script hash updated; numerical code and scientific config did
not change. The running no-CBF evaluation's model and simulation were left intact
while its offline tracking process was replaced by an online mirror of the same
canonical journal. Online status was verified for run `2560b3b36ceceee2`.

## Pending H200 work

- **16471464:** dedicated eight-hour debug allocation; retains the allocation if
  a worker fails and waits for an explicit repair/retry signal. Stages include
  matched replay stress tests, fixed-policy Monte Carlo checks, and an online
  instrumented LayerNorm pilot evaluated only on development states.
- **16471291:** original selected B sigma 0.3 checkpoint evaluated without applying
  inference CBF, using the unchanged 150 paired formal-test episodes. This is
  managed and recorded in the main worktree's overnight report.

Both were pending for priority when this report was written. Queue estimates are
not guarantees. See append-only experiment log and jobs JSON for later updates.
