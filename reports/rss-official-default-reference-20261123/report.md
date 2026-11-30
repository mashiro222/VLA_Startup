# Native official-default pi05 L0 reference

Complete at 2026-11-23T19:10:22.654085-05:00: **43/50 = 86.0%**, mean collision cost 0; descriptive Wilson95% 73.8%–93.0%.

| Task | Successes | SR | Wilson95% | Mean CC |
|---|---:|---:|---|---:|
| 0: pick the apple and place it on the plate | 9/10 | 90.0% | 59.6%–98.2% | 0 |
| 1: pick the lemon and place it on the bowl | 7/10 | 70.0% | 39.7%–89.2% | 0 |
| 2: pick the mango and place it on the bowl | 10/10 | 100.0% | 72.2%–100.0% | 0 |
| 3: pick the onion and place it on the plate | 7/10 | 70.0% | 39.7%–89.2% | 0 |
| 4: pick the tomato and place it on the plate | 10/10 | 100.0% | 72.2%–100.0% | 0 |

This is the current public default recipe: five tasks in native order, init0 repeated ten times per task, NumPy seed7 once, continuous native JAX key0, K5/H10, ten flow steps, ten settling plus300 control steps. It uses the native policy server/client and unchanged official eval_vla_arena/run_task/run_episode. Only passive official logging records metrics; all50 episodes and five task summaries agree with the native result JSON. No probe or warmup inference was inserted. No90% score threshold was applied.

All20 recorded runtime module paths/hashes match frozen sources. Evaluator NumPy1.26.4, Torch2.5.1+cpu, MuJoCo3.5.0 and robosuite1.5.1 remained in the arena environment. Native config import required missing dependencies from the server environment plus isolated torchvision0.20.1+cpu matching arena Torch2.5.1. The official CPU wheel SHA256 is a4153bcc9f6219596c65761aa00588704e91e3db91d911c251e614f6140ed047; no existing environment was modified. The first preflight failure and recovery logs remain preserved. The compatibility pair is documented at https://pytorch.org/get-started/previous-versions/.

The evaluator Torch2.5.1+cpu differs from published lock2.7.1; policy server Torch2.7.1 matches. Physics, NumPy and JAX versions match the published lock, which does not prove the historical paper runtime. Evaluator config-resolution JAX was CPU-only and deterministic server flags were set before process startup.

Failure count 7;300-step timeout failures 7; infrastructure errors0. All outcomes and failures are exported in episodes.csv and failures.csv. Native first-success/first-failure videos are indexed in videos.json. Native execution intentionally has no injected action/state recorder, so these50 episodes have native videos/logs rather than the expanded run's action traces.

The earlier official-loop A100 reference already measured41/50 (82%; per-task9,7,10,6,9), using custom transport and observation wrappers. This H200 native reference changes both transport/instrumentation and hardware, so differences cannot isolate one cause. The separate full-state run measured 195/250 (78.0%) across unique states with per-episode RNG reset; that population differs from these repeated-init0 trials. Neither protocol is an exact reproduction of the self-reported historical90% leaderboard result, whose historical counts/seeds/config are unpublished. The binomial interval is descriptive and does not quantify variation across repeated seeds or prove independent sampling.

All work was local on PACE; no leaderboard submission was made.
