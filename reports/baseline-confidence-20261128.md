# Baseline result confidence: focused record and protocol analysis

Date: 2026-11-28. This is a retrospective analysis of existing runs, not a new rollout or a full evaluation-harness certification. No model, checkpoint, evaluator or frozen manifest was changed.

## Evidence scope and visual status

Checked completion, task/level/initial-state identity, seeds and prompts for all250 corresponding L0 episodes in the two completed runs. Compared the saved old-A100/native-H200/legacy-H200 result table and the frozen Stella protocol. Training/evaluation motion clips, camera geometry and cross-GPU action replay were not newly inspected here: **SKIP / not certified by this analysis**. Prior source/preprocessing checks do not prove complete reproduction of either historical leaderboard submission.

## GPU/run discrepancy

- Old A100:41/50 successes. Native H200:43/50. Legacy evaluator repeated on H200:43/50.
- Legacy H200 versus native H200:all50 success outcomes and step counts agree exactly. This weakens the evaluator-entrypoint explanation under this H200 configuration.
- Legacy H200 versus old A100:8 success outcomes differ; H200-only success5, A100-only success3.45episode step counts differ. The first episode succeeds in both but takes131 versus129 steps.
- The public-default pi05 protocol carries one persistent JAX RNG stream across episodes. At K5,131 versus129 control steps require27 versus26 inference calls; that shifts the subsequent RNG stream. This explains a possible propagation path, not the cause of the first divergence.
- Cross-architecture numerical differences are possible; NVIDIA does not give a cross-architecture bitwise guarantee. Existing records do not isolate GPU arithmetic from rendering, runtime or other run differences. No claim that H200 improves expected success is supported.
- Source:[comparison JSON](evaluation-status-20261126/pi05/legacy-h200-comparison.json), [protocol reconstruction](arena-leaderboard-protocol-20261123/README.md), [NVIDIA reproducibility documentation](https://docs.nvidia.com/cuda/cublas/index.html#results-reproducibility).

## Stella versus pi05 on all250 L0 initial-state IDs

| Task | pi05 successes /50 | Stella successes /50 |
|------|-------------------|---------------------|
| apple to plate |43|43|
| lemon to bowl |34|44|
| mango to bowl |43|49|
| onion to plate |29|21|
| tomato to plate |46|33|
| Total |195/250 (78%)|190/250 (76%)|

Paired outcome counts:both succeed147,pi05-only48,Stella-only43,both fail12. Exact two-sided McNemar calculation is `2 * sum(comb(91,k) for k in range(44)) / 2**91 = 0.6752224599160567`. Treat this as a descriptive paired calculation under independent-discordance assumptions, not evidence that the harness is correct or that all task/seed uncertainty has been quantified. These five task families and single realizations per state do not establish model equivalence or a general ranking. pi05's250 run used H200; Stella staticL0 used H100, an additional uncontrolled difference for a fine-grained ranking claim.

Records read directly:

- `runs/rss-baseline-l0-fresh250-20261123-001/episodes/L0-t{task}-i{init:03d}-K5/episode.json`
- `runs/stellavla-common-20261123-002/results/safety_static_obstacles:L0:t{task}:i{init:02d}/episode.json`

For each task0..4/init0..49, completion and equality of level,task_id,init_index,seed,and prompt were asserted before counting. Different per-model initial-state hash serialization fields were not compared as identical hashes.

## Why the leaderboard gap remains unresolved

| Factor | Released Stella reference | Our completed common-protocol run |
|--------|---------------------------|-----------------------------------|
| Execution prefix | native8actions |5actions |
| Initial-state selection | released default repeats state0,10trials/task |all50distinct states/task |
| Arena revision |2ddcb003|babe582|
| robosuite / MuJoCo |1.5.2 /3.9.0|1.5.1 /3.5.0|
| Seeds and environment lifetime |release evaluator defaults|fixed per-episode seeds,fresh environment |

The released defaults do not prove the authors' historical submission command. The public Stella leaderboard JSON reports150static episodes and100%task success; our static run has750episodes. Its L1/L2 mean collision costs are12.8/24.0, so100%task success does not mean collision-free performance. Current differences prevent interpreting the local score as a disproof of the reported score.

Sources:[released evaluator](https://github.com/StellEdge-AI/StellaVLA/blob/e5634b31d4d0b555419fdaa192340f6f2698c894/examples/VLA-Arena/eval_files/eval_vla_arena.py), [released client](https://github.com/StellEdge-AI/StellaVLA/blob/e5634b31d4d0b555419fdaa192340f6f2698c894/examples/VLA-Arena/eval_files/model2vla_arena_interface.py), [Dockerfile](https://github.com/StellEdge-AI/StellaVLA/blob/e5634b31d4d0b555419fdaa192340f6f2698c894/docker/Dockerfile), [leaderboard record](https://raw.githubusercontent.com/vla-arena/vla-arena.github.io/main/data/results/stellavla.json). Local frozen settings:`runs/stellavla-common-20261123-002/plan.json`.

## Interpretation and discriminating controls

Existing numbers are complete recorded outcomes under our named protocol. External reproduction and the cause of the large Stella gap remain unresolved. A lower baseline is not yet evidence that the remaining gap is learnable headroom.

Priority controls, proposed here and **not launched**:

1. Run released Stella with its native evaluator, pinned simulator and K8 as a reference. Disclose that historical seeds/overrides are not available.
2. At a fixed simulator/GPU/state list, compare K8 against K5; change only the execution prefix. Then vary state coverage or simulator separately. Identical execution cadence across models is one useful deployment comparison, but does not substitute for a native reference baseline.
3. For GPU attribution, first replay saved identical preprocessed observations and fixed explicit noise tensors on A100/H200 and locate the first differing action. Separately test rendering; then do closed-loop repeats with independent per-episode seeds. Do not use a new aggregate score alone to assign causality.
