# Follow-up experiments — 2026-12-02

Four20k H200 arms plus one matched5k A100 replication, all charged to gts-jli741-paid with inferno/nice0. All critics have hidden LayerNorm and mean TD targets; the actor objective retains reward-min/cost-max. Sigma0.3, seed7, original task/state splits and d1.208255305998498 are fixed.

| Variant | Actor LN | Lambda | Total decisions | GPU | Job | Live status at snapshot |
|---|---|---|---:|---|---|---|
|B|no|automatic|20000|H200|16494186|PENDING: (Priority)|
|B-actorLN|yes|automatic|20000|H200|16494187|PENDING: (Priority)|
|C-l001|no|fixed0.01|20000|H200|16494188|PENDING: (Priority)|
|A|no|off0|20000|H200|16494189|PENDING: (Priority)|
|B-A100-5k|no|automatic|5000|A100|16494308|PENDING: (Priority)|

H200 A/B continue from their exact full5k training state (5022/5058 actual decisions). Both-LN B and fixed-lambda C start fresh. All20k arms select from5k/10k/15k/20k on development; A100 replicates the completed best full-method5k H200 configuration, selects2500/5000, and runs both training and evaluation on A100. Each selected policy receives the same150 formal episodes. This tests the combined training/evaluation hardware change, not inference hardware alone.

Validation:38 regression tests passed plus all four full-state/config preflights; CPU gate16493989 completed0:0. A100 pure hardware registration checks passed; full tests and actual configuration checks run before model startup on its allocation. Historical source checkpoints/results remain unchanged.

Cost upper bounds:8.48 dollars per H200 arm(6h),2.51 dollars for A100(5h), approximately36.43 total plus the small CPU check; actual elapsed time is billed. Queue wait is not a promised start time.

- [H200 configs, continuation receipts and logs](https://github.com/mashiro222/VLA_Startup/tree/codex/critic-mean-target-debug/reports/repair20k-20261202)
- [A100 configuration and job receipt](https://github.com/mashiro222/VLA_Startup/tree/codex/a100-method-comparison/reports/repair-A100-20261202)
- [Existing completed results](../method-comparison-20261201/README.md)

W&B identities (pages populate when allocation starts and online sync connects):
- [B](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/00bb668956fbffdc)
- [B-actorLN](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/2826b3a88920680f)
- [C-l001](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/fd4cba0d6a09bc12)
- [A](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/f9b8385e3545a5b9)
- [B-A100-5k](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/120672c663417f73)
