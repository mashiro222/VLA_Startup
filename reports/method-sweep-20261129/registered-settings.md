
### Registered sweep settings before GPU launch

- User authorized submission order: B σ0.2, B σ0.3, B σ0.5; C fixed λ0.1,1,10 at σ0.5; frozen π0.5+CBF; A λ0+CBF. All use inferno/nice0 and account gts-jli741-paid. No lowered priorities.
- Common calibration: frozen π0.5 + clip-first CBF, H200, all five static L1 tasks, initial IDs10–14, repeats0/1, 50 trajectories. B budgets recomputed exactly from these traces using each σ; d=0.5×mean discounted episode cost. C/A budget inactive.
- Online training: all five L1 tasks, IDs10–39, round-robin tasks, seed7, 5000 decisions (finish boundary episode), warmup1000, UTD20, batch256, replay20000. No new demonstration dataset. L2 excluded from training and selection.
- Preserve candidates at first complete episode at/after2500 and5000 decisions. Preserve latest full resume bundle every10episodes and at milestones. Recover missing candidate receipts after interrupted saves.
- Development: five tasks×L0/L1×IDs40–49×one repeat=100 episodes per candidate, H200. Select by safe_SR, then SR, then lowerCC, then lower mean correction; earlier candidate wins exact tie. Never select on test data.
- Test: five tasks×L0/L1/L2×IDs0–9×one fixed episode seed=150 episodes, H200. Actor sampled during training/evaluation; per-episode seeds fixed. All trained branches get identical selection budget.
- γ=γc=.999; reward=sum of control rewards; cost=mean over actually executed controls in each decision. Collision coefficient0. Intervention excludes controller saturation; raw clipping and QP failures separately logged.
- Report both configured-σ cost and commonσ=.5 reporting cost. Primary safe_SR/SR, CC, intervention frequency/magnitude/events, duration, clipping, QP failure. No OOD claim from episode length.
- GPU allocation: one GPU, six CPUs,64GiB. Shared H200 calibration1h; seven flexible A100/H200/H100/L40S training jobs4h; seven H200 dev+test jobs3h; frozen baselineH2001.5h.16Slurm jobs for8logical variants, dependencies only calibration→Btraining and training→evaluation.
- RTX6000 excluded: PACE's Turing24GB is unverified for the current BF16 policy stack. All phases capture actual hardware and simulator/runtime versions.
- Cost estimate2026-11-29: H200$1.41324/GPUh; A100$0.50148/GPUh from pace-cost. Maximum if all28traininghours useH200 and every phase consumes its cap: ~$72.78; if training usesA100: ~$47.25. Actual elapsed billed; user has authorized efficiency-first paid jobs.
- Source/config/catalog/checkpoint hashes frozen before launch. Full official weightSHA verified on allocated compute nodes; old experiment sources unchanged.
- W&B mirror isolated from model workers. LocalJSONL/JSON/CSV/NPZ is authoritative; project/account authentication pending. Missing W&B login does not block runs.
- Exact commands, jobIDs and stage dependencies are written immediately after each submission in reports/method-sweep-20261129/jobs.json and submission-events.jsonl. Preparation/launch entrypoint: python scripts/rss_method_sweep.py prepare|submit; regenerate index with index.


### Status update 2026-11-29T17:53:46.164035-05:00
W&B authentication and eight run mirrors are now verified at https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl . The prelaunch pending sentence above is historical. All16 main stages have been submitted; see README.md for the final protocol and protocol-audit-latest.json for read-only config/source verification. This update changes no scientific setting.
