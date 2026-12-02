# Source-backed DSRL comparison for the critic diagnosis

Checked against the locally pinned official pi0 implementation
[`nakamotoo/dsrl_pi0@7f48937d4553e95244cd81c79236a3256df80597`](https://github.com/nakamotoo/dsrl_pi0/tree/7f48937d4553e95244cd81c79236a3256df80597).
This is a comparison to its supplied **LIBERO launch recipe**, not a claim about
every DSRL experiment or the VLA-Arena environment. No running job was changed
because of this audit.

| Component | Pinned DSRL-pi0 LIBERO recipe | Our original B / current repair candidate |
|---|---|---|
| Hidden MLP / ensemble | 128×3; 10 independent critics | Same widths/count; separate reward and cost ensembles |
| Critic hidden LayerNorm | Enabled; Dense→LN→ReLU | Original absent; candidate enabled, eps1e-6 |
| Actor hidden LayerNorm | Disabled | Original and candidate disabled; earlier actor+critic-LN control enabled it |
| Observation input | Learned image encoder; 50D Dense→LN→tanh bottleneck, plus state | 6144 frozen features + 8 proprioception + remaining time; no learned input bottleneck |
| Noise representation | One32D vector repeated over the50-position pi0 horizon | One32D vector repeated over the10-position pi0.5 horizon; the low-dimensional repeat design is shared |
| Warmup | Gaussian noise before first updates; supplied LIBERO warmup500 replay entries | Uniform[-1,1]32D noise;1000 decisions; replay validation enforces action bounds |
| Reward at each noise decision | -1; successful final decision0 | Sum of control-step penalties, plus success; usually-5, terminal chunk can be shorter |
| Discount | Per-control0.999, stored decision discount0.999^20 for query frequency20 | Per-decision0.999 at execution chunk5; separate cost discount also0.999 |
| TD ensemble reduction | Mean; reward entropy backup disabled | Original reward-min/cost-max; candidate bothmean. Reward entropy backup enabled in both our versions |
| Actor ensemble reduction | Mean reward Q | Min reward Q minus lambda×max cost Q, in both our versions |
| Update ratio | Supplied script UTD20; every gradient iteration updates critic, actor and temperature, after a trajectory | Each collected decision after warmup triggers20 critic updates, then1 actor and1 temperature update |
| Learning rates | Actor1e-4, critic3e-4, temperature3e-4 | Actor1e-4, critic3e-4, temperature1e-4 |
| Temperature | Initial1.0; objective alpha×(entropy−target), target-16 for32D | Initial0.1; log-alpha objective, target-16 |
| Timeout semantics | Unsuccessful horizon retains bootstrap mask1 | Finite-horizon task; remaining-time feature; horizon mask0 |
| Budget unit | max_steps500000 counts full gradient iterations, not environment decisions | train_decisions5000 counts collected noise decisions, rounded to episode end |

The launcher parser defaults are **not** the supplied experiment settings:
`run_libero.sh` overrides batch size to256, UTD to20 and warmup to500. Aloha uses
different warmup/action-range/entropy settings. Quoting only parser defaults
would misdescribe the reference.

The original B training receipt contains **5012 decisions,130 episodes,
80260 critic updates and4013 actor updates**. Therefore our UTD20 does not give
the actor the same update budget as the reference's UTD20. The reference loop
collects a whole trajectory, then performs approximately20 complete SAC updates
per recorded noise decision; its500000-update stopping budget represents much
more actor optimization and data than this5000-decision pilot. The exact number
of reference trajectories was not measured here.

These differences are not all implementation bugs. Finite-horizon termination,
reward units and constrained cost objectives are legitimate design choices, but
their numerical settings cannot be called a direct replication. Changing reward
scale changes its balance with entropy and lambda; changing cost discount or
cost aggregation changes d's meaning. They should not be silently altered in a
running comparison. The ongoing candidate isolates a combined critic repair
while preserving these other choices.

The highest-priority remaining checks after the candidate are **actual Q/return
calibration and actor learning progress**, followed by a separately registered
update-ratio check if needed. More actor updates are not automatically beneficial
while the critic is inaccurate. The completed paired fixed-actor probes already
show that extreme-head TD selection can reproduce large numerical errors without
changing d, lambda, actor optimization, or environment trajectories.

Primary source map:

- [Actual LIBERO launch settings](https://github.com/nakamotoo/dsrl_pi0/blob/7f48937d4553e95244cd81c79236a3256df80597/examples/scripts/run_libero.sh).
- [Learner initialization and complete update order](https://github.com/nakamotoo/dsrl_pi0/blob/7f48937d4553e95244cd81c79236a3256df80597/jaxrl2/agents/pixel_sac/pixel_sac_learner.py).
- [Trajectory collection, reward/mask transformation, discount and update loop](https://github.com/nakamotoo/dsrl_pi0/blob/7f48937d4553e95244cd81c79236a3256df80597/examples/train_utils_sim.py).
- [Noise action-space shape](https://github.com/nakamotoo/dsrl_pi0/blob/7f48937d4553e95244cd81c79236a3256df80597/examples/train_sim.py).
- [Critic target](https://github.com/nakamotoo/dsrl_pi0/blob/7f48937d4553e95244cd81c79236a3256df80597/jaxrl2/agents/pixel_sac/critic_updater.py), [actor objective](https://github.com/nakamotoo/dsrl_pi0/blob/7f48937d4553e95244cd81c79236a3256df80597/jaxrl2/agents/pixel_sac/actor_updater.py), [temperature objective](https://github.com/nakamotoo/dsrl_pi0/blob/7f48937d4553e95244cd81c79236a3256df80597/jaxrl2/agents/pixel_sac/temperature_updater.py).
- [Hidden LayerNorm and input-path distinction](README.md#precise-upstream-layernorm-comparison).
