# A100 replication of repaired B — 2026-12-02

Registered before launch. No A100 method result yet.

User requested the best currently completed full method on A100, explicitly excluding lambda0. Replicate the repaired H200 B: sigma0.3, automatic lambda initially0.01, d1.208255305998498, critic-only hidden LayerNorm, mean10 TD targets, original no-LN actor and actor reward-min/cost-max. Fresh seed7,5000 decisions (finish final episode), warmup1000,UTD20,128x3,32D noise,batch256,replay20k. Official pi0.5 weights remain frozen.

Only hardware changes: training and development/formal evaluation both A100. Reuse the same fixed calibrated d to isolate hardware from budget changes. Train five L1 tasks IDs10–39; save2500/5000; select on five-task L0/L1 IDs40–49 using the existing rule; formal five tasks x three levels x IDs0–9 =150, same stochastic episode seeds. Source H200 reference is runs/rss-critic-target-ln-debug-20261202 in the critic-targets checkout; its formal result is65.33% SR and64.67% safeSR. This comparison combines training and inference hardware effects, and cannot separate them causally.

The H200 guard is replaced in this isolated branch by an explicit per-run registered hardware check. Legacy/default H200 configurations still reject A100. Wrong GPUs are tested/rejected. Simulator, policy, CBF and learning calculations remain identical. No formal test is used for selecting new hyperparameters.

One paid A100, inferno,nice0,6CPU,64GB,5h maximum. Exact launch: `sbatch --parsable --output=reports/repair-A100-20261202/slurm-%j.out slurm/a100-method.sbatch`. Model training, final critic/MC audit, development selection, formal150 and W&B table publication are included. Local records/manifests and GitHub snapshots are maintained. Registration, job receipt and cost estimate follow below.

## Results log

- PRELAUNCH: configuration and hardware guard prepared; validation and submission pending.

- 2026-12-02T11:53:26.936926-05:00: Submitted 16494308, paid gpu-a100/inferno/nice0,5h maximum2.51 dollars. Pure hardware/configuration checks passed; full regressions and actual-config checks gate model startup inside the allocation. Initial ad-hoc check used scripts ahead of src and hit a Python import-shadow error; corrected command passed without changing scientific code. W&B run120672c663417f73.
