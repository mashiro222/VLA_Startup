# Experiment status — December 1, 2026, approximately 17:00–17:10 EST

The user decided to keep the existing Arena tasks and defer the proposed custom multi-obstacle extension. No custom-scene jobs were submitted.

## Completed formal evaluations

Every row below has 150 episodes (five tasks, three levels, initial indices 0–9). New results were independently recounted and checked against the baseline's exact episode identities, seeds, BDDL hashes, and initial-state hashes. See [verification.json](verification.json).

| Experiment | GPU | SR | Safe SR | L0 / L1 / L2 SR | Selected milestone |
|---|---|---:|---:|---|---:|
| Fixed lambda 0.1 | H200 | 60.00% | 46.67% | 68 / 66 / 46% | 2500 |
| Fixed lambda 1 | H200 | 55.33% | 53.33% | 64 / 66 / 36% | 5000 |
| Fixed lambda 0.1 | RTX 6000 Ada, UCR | 57.33% | 52.67% | 58 / 74 / 40% | 5000 |

PACE jobs 16424947 and 16427948 completed with exit code 0. UCR's remaining fixed-lambda run also completed, has a terminal tracking event, and the user's UCR queue was empty at the live check. W&B status for all three runs is `mirrored`, with terminal events seen.

- [H200 lambda 0.1](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/9a7a9b623c5479ec)
- [H200 lambda 1](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/e515ebfa3746b208)
- [UCR lambda 0.1](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/f249adac6f18000f)
- [Complete original/H200 comparison](../h200-completion-20261201/ALL-RESULTS.md)

All eight requested original-implementation H200 comparisons are now complete, counting the existing H200 baseline. The lambda 10 rerun remains omitted as requested. LayerNorm is a separate implementation version.

## LayerNorm B sigma 0.3

Job 16430603 started on H200 at 14:17:19 EST, using the paid account and inferno QOS. Training finished at 5010 decisions / 133 episodes, with 4011 actor and 80220 critic updates. The two 100-episode development evaluations were:

| Milestone | Development SR | Development safe SR | L0 / L1 SR |
|---|---:|---:|---|
| 2500 | 57% | 57% | 66 / 48% |
| 5000 | 61% | 61% | 62 / 60% |

Both development evaluations had Arena cost zero on every episode. The registered selection rule chose milestone 5000. Formal test progress was **70/150** at the archived snapshot and **81/150** at the 17:07 EST live check; this is partial progress, not a final performance result. [Live W&B run](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/a55360bfbf7be388).

The training journal gives encouraging numerical evidence at decision 5000:

| Logged quantity | Original H200 B sigma 0.3 | Actor + critic LayerNorm |
|---|---:|---:|
| Cost Q | 3684.96 | 15.79 |
| Cost critic loss | 22532.18 | 0.704 |
| Reward Q | -1304.12 | -250.21 |
| Reward critic loss | 7356.57 | 187.12 |
| Lambda | 0 | 0.76246 |

These are the same-budget runs, not identical replay batches. The recorded LayerNorm cost Q never exceeded 15.92 at logged points. This supports reduced numerical inflation, but does not establish critic calibration or final policy improvement. Monte Carlo returns and gradient diagnostics are still needed.

## Dedicated diagnostic allocation

Eight-hour H200 job **16428230 has not started**. Live state was `PENDING / Priority`, paid account `gts-jli741-paid`, inferno, nice 0. The queue helper reported 67 pending jobs with higher priority and 0 free H200 GPUs out of 96 usable. `squeue --start` did not provide a start time.

A **test-only** scheduler query for 45 minutes also gave a distant provisional bound; it did not submit a job. Do not interpret that estimate as a guaranteed wait. The existing eight-hour request is retained.

Earlier CPU regression checks passed 23 tests. Source/log analysis has proceeded, but the saved-critic/replay/Monte-Carlo diagnostic pipeline has not run on its dedicated GPU yet. Do not label the critic issue fully debugged.
