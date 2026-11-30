# StellaVLA common RSS evaluation

Primary comparison uses the same Arena commit `babe582`, robosuite `1.5.1`, MuJoCo `3.5.0` and existing `.runtime/arena` as pi05. The released Stella model runs in an isolated server environment. This is a controlled common-protocol baseline, not a claim of exact leaderboard reproduction.

| Setting | Common evaluation |
|---|---|
| Population | Static750 + dynamic750; each5tasks ×3levels ×50distinct states |
| Seed / reset | Shared RSS repeat0 per-episode seed; fresh environment; env.seed/reset/set_init_state |
| Control / budget | 20Hz;10settling controls excluded from primary cost;300scored controls |
| Replan | Execute5actions, then observe and infer again for every policy |
| Camera | Same256×256 front+wrist render; no image perturbations |
| Model preprocessing | Stella256/H8/min_max/context demos; pi05224/H10/checkpoint quantile normalization |
| Success / cost | Current Arena is_success_done; native cost plus timeout-final cost only at external cap |
| Stella CBF | Off; released policy baseline |
| Reporting | SR,meanCC,zero-cost success,violation rate; eachtask/level/suite and exactepisode records |

Model-required preprocessing and predicted chunk lengths remain checkpoint-specific. Execution cadence, scenes, physical dynamics and scoring are shared. Every state file contains50distinct finite payloads; all30demo cells passed early payload/image checks. Full checkpoint verification and model smoke are still pending.

The full sweep is six independent250episode shards. Six identical-protocol smoke episodes are counted exactly once, then skipped by resumed full workers. Jobs stop on model/environment errors; errors never become task failures. Aggregation requires exactly1500valid identities, with no missing or duplicate episodes.

Jobs and frozen identities are in [launch.json](launch.json). The complete plan and source snapshots are under `runs/stellavla-common-20261123-002`. Full workers require all60pi05 protocol checks to pass and the Stella smoke dependency to succeed. No gate depends on a favorable task success rate.

The author-reference Arena2ddcb00 runtime is not used for this primary sweep. The old/current source-only L0 check replayed706actions from5predeclared traces with identical physics libraries: all trajectories and outcomes matched exactly. Images and alternative physics-library versions were not tested; see [replay evidence](pi05-arena-source-replay/README.md).
