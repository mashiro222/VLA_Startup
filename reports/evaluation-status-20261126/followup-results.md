# Early Mode B policy evaluation: lower intervention, lower task success

Date:2026-11-26 | Project:RSS CBF-guided latent steering | Status:method evaluation completed;Stella partial

The first313-decision checkpoint does not improve on CBF-only:SR41.3%vs68.0%,safeSR38.0%vs66.0%. All450paired episodes passed provenance and completion validation; this evaluates a smoke-training artifact, not a converged policy.

## Results summary

All three arms use the same150identities:5tasks x3levels x10distinct reserved initial states40–49, on one physical H200 GPU. Safe success means task success and Arena CC=0.

| Arm | Successes | SR | Safe successes | Safe SR | Mean CC | Intervention frequency | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| Raw pi05 |99/150|66.0%|75/150|50.0%|39.373|Counterfactual only|Completed|
| pi05+CBF |102/150|**68.0%**|99/150|**66.0%**|18.253|5.11%|Completed|
| Learned noise+CBF |62/150|41.3%|57/150|38.0%|**4.107**|**2.85%**|Completed|

Intervention frequency is the episode-averaged fraction of steps with a correction greater than5mm. Lower CC/intervention alone is insufficient when task success drops. Raw-arm projection solver diagnostics are counterfactual; executed filtered arms both report zero solver failures.

| Level (50episodes/arm) | Raw SR | CBF SR | Learned SR | Raw safeSR | CBF safeSR | Learned safeSR |
|---|---:|---:|---:|---:|---:|---:|
| L0 |78%|78%|52%|78%|78%|52%|
| L1 |70%|74%|50%|48%|74%|42%|
| L2 |50%|52%|22%|24%|46%|20%|

## Findings and interpretation

1. CBF-only raises observed safeSR from50%to66%, while task SR changes66%to68%; no statistical-significance claim is made.
2. The short-trained noise policy loses26.7percentage points SR and28points safeSR relative to CBF-only. There is no demonstrated method improvement.
3. Training was only8L1apple episodes/313decisions, including256warmup decisions:58actor updates and1160critic updates. Other four tasks are transfer; even held-out L1apple falls from8/10CBF successes to3/10learned successes.
4. This run validates end-to-end evaluation and measures the preliminary checkpoint. More training and parameter calibration are needed before assessing a converged method; the cause of this performance drop is not yet established.

## Motivation, method and setup

The user requested a first measured comparison before deciding further experiments. ModeB treats CBF as part of the environment and trains a lightweight initial-noise policy with intervention-only cost and automatic Lagrange updates; the base pi05 stays frozen. This job performed inference only, with no additional training or recalibration.

| Setting | Value |
|---|---|
| Job / runtime |16192201,completed18:19:53EST,1h49m15s,1H200,6CPU,64GB|
| Task protocol |Static obstacles,H300,settle10,K5,H10,20Hz,10flow steps,render256,policy224|
| Simulator |Pinned currentArena,MuJoCo3.5.0,robosuite1.5.1|
| Training |L1apple only,seed7,8episodes,313decisions,58actor updates|
| Intervention cost |sigma0.0022384842644036173m,gamma_c0.999,budget1.0344309182628988|
| Budget provenance |0.5times a single L1apple init0CBF calibration episode; not calibrated across tasks|
| CBF |gamma0.3,margin0.01m,gripper radius0.05m|
| Code |dirty@a051451d1eb9c5f21f652748f9a89bf145c8b5ec;exact per-file hashes in manifest|
| W&B |Disabled in the existing runtime; no W&B run exists. Local immutable manifests, JSON records, traces and videos provide evidence.|

## Other experiments

- pi05 default-protocol reference/control:43/50=86%,CC0. Legacy and native H200 runs match all50outcomes and step counts. This differs from the150-state population above.
- pi05 full distinct-state L0:195/250=78%,CC0.
- Stella static750complete:572/750=76.27%,safe394/750=52.53%. By level SR76.0%,78.8%,74.0%.
- Stella dynamicL0:171/250=68.4%,safe158/250=63.2%. DynamicL1/L2 each retain only one smoke record;498episodes await recovery array16184037. No full dynamic aggregate. CurrentH100queue reasonPriority,13jobs ahead at latest check; no guaranteed start time.

## Next steps

Review failure trajectories and task progress, calibrate d/sigma and reward-cost balance, then run longer policy training and controlled ablations. Finish Stella dynamic evaluation. These steps are proposed; formaltraining has not started.

## Artifacts

- [Completed run report](../../runs/rss-smoke-checkpoint-eval-20261126-003/report.md)
- [Full comparison](../../runs/rss-smoke-checkpoint-eval-20261126-003/comparison.json)
- [Parent validation](../../runs/rss-smoke-checkpoint-eval-20261126-003/parent-result-validation.json)
- [Config](../../runs/rss-smoke-checkpoint-eval-20261126-003/config.json),[manifest](../../runs/rss-smoke-checkpoint-eval-20261126-003/manifest.json),[Slurm log](../../runs/rss-smoke-checkpoint-eval-20261126-003/slurm-16192201.out)
- [Training checkpoint](../../runs/rss-dsrl-smoke-20261123-004/checkpoints/latest.pt)
- [pi05 episode comparison](pi05/legacy-h200-comparison.json)
- [Experiment ledger](../../experiments/logbook/2026-11-26-rss-smoke-checkpoint-eval/log.md)

Validation timestamp:2026-11-26T23:45:08.543278-05:00. Previous failed jobs16184813/16192173 and their logs remain preserved; the H200 recovery completed successfully without changing scientific inputs.
