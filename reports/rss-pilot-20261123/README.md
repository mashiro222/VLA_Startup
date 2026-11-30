# RSS Mode B pilot — 2026-11-23

Current status: a persistent eight-hour GPU debug allocation (job16051488) is queued for resources. It runs the paired baseline diagnostic and end-to-end smoke sequentially, then retains the node for debugging. New GPU results are not yet available. No demonstrated defect in the released checkpoint has been established.

## Audit evidence

- [Policy/data boundary audit and moving clips](policy-audit.md): training front/wrist/prompt/proprio, image orientation and padding, real action/statistics distributions, unresolved camera geometry and original training recipe.
- [Evaluation audit](baseline-audit.md): actual official protocol, paired K=1/K=5 probe, error/coverage gates and remaining reference-score gap.
- [Living experiment log](../../experiments/logbook/2026-11-23-rss-dsrl-pilot/log.md): hypothesis and settings recorded before launch, exact commands and append-only outcomes.

## Runs

| Run | Purpose | Job | Status |
|---|---|---|---|
| `rss-baseline-paired-20261123-001` | L0/L1 × five tasks × init0–2 × replan1/5;60 episodes |16051488| queued within debug allocation |
| `rss-dsrl-smoke-20261123-004` | One task; >=300 noise decisions, checkpoint reload and L0/L1/L2 eval |16051488| follows baseline in debug allocation |
| Training pilot | Five tasks; >=5000 noise decisions; three small paired deployment arms | not submitted | waits for runtime validation |
| Comprehensive evaluation | Five tasks × L0/L1/L2 × all50 initial states;750 episodes/arm,2250 total | not submitted | registered plan; follows runtime validation |

Run artifacts live in `../../runs/<run>/`. Runs001/002 of the training smoke were prepared but never submitted; they were superseded before launch. Run003/job16051099 was canceled before allocation for additional identity/coverage checks and the finite-horizon feature. Source manifests fail closed if implementation changes after preparation. The two pending short jobs16050793/16051334 were replaced by the user-requested eight-hour allocation; no scientific settings changed. See [debug allocation usage](../../runs/rss-debug-20261123-001/README.md).

## Method implemented

The official `pi05_vla_arena` checkpoint remains frozen. A small stochastic noise actor emits a bounded32-vector, repeated over the10-action denoising horizon. Each decision executes up to5 actions, projecting each through the existing GT end-effector CBF. Reward sums −1 until success (0 at success); cost averages bounded intervention across the actually executed substeps. Arena collision cost is logged and never enters the learning objective.

Reward critics use the ensemble minimum with entropy; cost critics use the ensemble maximum without entropy. Both discounts are.999 per noise decision. The projected dual update uses a moving mean of discounted episode intervention, with budget half the base+CBF calibration mean. Timeout is terminal for this300-step finite-horizon task. Networks are3×128,10 critics per signal, batch256, critic UTD20 and one actor/temperature update per transition.

Actor inputs are fixed front/wrist image embeddings, masked instruction-token embeddings and normalized proprioception, plus the fraction of control horizon remaining. No simulator object positions, obstacle geometry or CBF diagnostics enter the learned policy. CBF itself uses GT geometry as in the existing implementation. Features and base weights stay fixed.

The comparison includes raw base, base+CBF and trained-noise+CBF, with matched task/initial state/seed/horizon/K. Noise training uses L1 states0–39; pilot evaluation uses states40–44 on L0/L1/L2. This is a split for the new noise learner; the released base checkpoint's original initial-state overlap is unknown. One training seed and small evaluation coverage make this exploratory evidence, not a final RSS significance claim.

## Validation

The aggregate regression suite passed on an allocated CPU node:55 tests and15 subtests, including learner resume/reload, invalid cached-result rejection, official evaluator pairing and real-physics CBF integration. Real GPU inference, learning and paired outcomes remain pending allocation.

## Comprehensive evaluation protocol

The user requires each of the50 distinct initial states for each of the15 task/level pairs to be evaluated once. The [registered protocol](../../config/plans/rss-static-full-evaluation.json) fixes750 episode identities per arm, with [one shared episode list](full-evaluation-episodes.csv) for raw baseline, baseline+CBF, and learned-noise+CBF. Counts are50 per task/level,250 per level,750 per arm,2250 overall. Missing or crashed episodes prevent a complete-result declaration. Report SR and Arena CC per task/level, per level, per task and overall.

This formal protocol is registered but has not been submitted; the immutable debug/smoke and pilot configurations still use their smaller populations. Formal job preparation must use the registered full population. The [state-file audit](full-evaluation-state-audit.json) checks the actual files, their hashes, finite states, and50 distinct state vectors per pair.

All50 results include the L1 init0-39 training pool for the new noise policy. Also report init40-49 separately under matched evaluation seeds and retain the actually visited training-state identities. Full-grid scores must not be described as entirely held-out generalization; the released base checkpoint's original training-state overlap is unknown. Freeze checkpoint selection independently of this formal evaluation.

## Current limitations

The old78.6% and official-default82% L0 results used different state/RNG protocols. Their difference is not a measured repair. K1/K5 influence is unmeasured until the new paired job completes. Unusual checkpoint normalization statistics are compensated in actual decoded actions; adding robot state back is not justified. Full original training provenance and wrist camera extrinsics remain unverified.

The GT CBF uses an empirical displacement approximation (0.0111924m per normalized translation command, held-out relative RMSE0.3098); it is not a robust whole-robot safety certificate. Collision outcomes remain necessary evaluation metrics even though collision cost is excluded from this learning objective.
