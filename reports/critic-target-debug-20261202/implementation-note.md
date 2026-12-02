# What the repaired learner actually changes

This note documents the executed implementation, not a new proposal or a proof of convergence. Source: `src/cbf_dsrl_v2/learner.py` (`bellman_targets`, `EnsembleCritic`, `SACAgent.update`, `finish_episode`) and `runner.py` (training loop). The source hashes are frozen in each run manifest.

| Component | Original B | Historical LN B | Repaired A/B |
|---|---|---|---|
| Actor hidden LayerNorm | no | yes | no |
| Critic hidden LayerNorm | no | yes | yes, independent per critic, epsilon1e-6 |
| Reward TD ensemble reduction | min10 | min10 | mean10 |
| Cost TD ensemble reduction | max10 | max10 | mean10 |
| Actor reward/cost ensemble reduction | min10 / max10 | min10 / max10 | min10 / max10 |
| Reward backup entropy | included | included | included |
| Cost backup entropy | excluded | excluded | excluded |
| Actor/critic hidden widths |128×3|128×3|128×3|

LayerNorm normalizes each example's128 hidden units independently in each ensemble member, between its linear layer and ReLU. Neither batch examples nor critics share normalization statistics or affine parameters. The scalar critic output remains linear and unbounded; LayerNorm does not mathematically constrain Q to the return range.

For a replay transition `(s,z,r,c,s',done)`, draw `z'` from the current actor. With target critics and `m=1-done`, the repaired backups are

\[
y_r=r+\gamma m\left[\frac1{10}\sum_{j=1}^{10}\bar Q^r_j(s',z')-\alpha\log\pi(z'|s')\right],
\qquad
y_c=c+\gamma_c m\frac1{10}\sum_{j=1}^{10}\bar Q^c_j(s',z').
\]

Each ensemble member regresses to its corresponding shared target with MSE. There are20 critic updates per collected noise decision after warmup, followed by one actor and one temperature update. Target networks use Polyak coefficient0.005. This is the current project's update schedule; it is not a claim of exact upstream DSRL reproduction.

The actor still minimizes

\[
L_\pi=\mathbb E\left[\alpha\log\pi(z|s)-\min_j Q^r_j(s,z)+\lambda\max_j Q^c_j(s,z)\right].
\]

Repaired A sets lambda exactly0 and disables dual updates. Repaired B starts lambda0.01 and, after an eligible episode finishes and at least10 eligible episode costs are available, performs

\[
\lambda\leftarrow\max\{0,\lambda+0.01(\widehat J_c-d)\},
\quad \widehat J_c=\text{mean of the latest10 eligible realized discounted episode costs}.
\]

An episode is eligible only if it starts at or after the1000-decision warmup boundary. An episode that crosses that boundary is excluded from the dual window. Lambda uses realized costs, not cost-Q estimates; a large critic prediction does not directly enter the dual update. B's unchanged sigma0.3 calibration gives d1.208255305998498. All eligible tasks contribute to this global window; there is no separate per-task50% constraint.

Cost remains the bounded clip-first intervention cost: per-control-step normalized translation corrections produce values in[0,1], actual executed-control costs are averaged within each noise decision, and decision costs are discounted with gamma_c0.999. Consequently, with n remaining decisions, a true finite-horizon cost return is bounded by `(1-gamma_c**n)/(1-gamma_c)`. This bound applies to cost Q, not to the soft reward Q, which includes entropy. Reported formal intervention costs use common sigma0.5 for comparability; training sigma0.3 and the calibrated d retain their original units.

The fixed-replay, fixed-actor max-versus-mean cost probe isolated strong bootstrap amplification in the original configuration. The online repaired policy combines mean TD targets with critic-only LayerNorm; its performance cannot isolate these changes individually. The matched repaired A/B pair isolates the additional intervention objective under the same numerical repair. Sparse remaining cost-bound violations and B's final moving cost above d mean that neither accurate value calibration everywhere nor constrained convergence has been established.

If the repaired learner is used in the paper, its TD equations and normalization placement must be described explicitly. Lower intervention is evidence about policy/filter agreement; by itself it is not a measurement of reduced state-distribution shift or proof that frozen-weight VLA capabilities are preserved.
