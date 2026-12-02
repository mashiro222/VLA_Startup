# LayerNorm B sigma0.3 — independent full H200 experiment

Requested2026-12-01; no dependency on the8-hour critic diagnostic.

Actor+critic hidden LN; sigma0.3; auto lambda(initial0.01); d1.208255305998498 reused and rechecked from50 verified H200 calibration traces. Preserve128x3,warmup1000,UTD20,seed7,5000 training decisions and the original five L1 training tasks/IDs10–39. Development L0/L1 IDs40–49 selects checkpoint2500 or5000; formal test covers five tasks x three levels x IDs0–9=150.

One H200/6CPU/64GB/4h,paid gts-jli741-paid,inferno,nice0; estimated maximum$5.65. Configuration,source hashes and exact launch receipt are stored alongside this file. GPU identity is checked before each pipeline starts. These are the same original settings plus hidden LN; there is no silent adjustment to d,UTD,network width or training seed.

[W&B](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/a55360bfbf7be388) · [Living experiment log](../../experiments/logbook/2026-12-01-layernorm-b-s030/log.md) · [Registration](registration.json)

Live outputs: `/storage/scratch1/1/gliu386/VLA_Startup_critic_ln/runs/rss-layernorm-20261201-B-s030/`.

No new performance result yet. Original no-LN B-s030 SR60.67%,safeSR53.33%; frozen pi0.5+CBF SR68%,safeSR65.33%,each150 episodes. Report both reference comparisons; reduced intervention alone is not sufficient evidence of improvement.

Submitted and released **job16430603** at2026-12-01 12:40:43EST. [Exact submission receipt](job.json). No scheduler dependency on debug16428230.

## Final result verified 2026-12-01 21:50 EST

Job16430603 completed17:23EST,exit0,elapsed3h05m54s. Training5010decisions; selected5000 on the registered development grid. Formal150: SR54%,safeSR47.33%; L0/L1/L2 SR62/54/46%; common-sigma0.5 interventioncost0/.593889/1.539832. Original B-s030 SR60.67%,baseline68%; LayerNorm has not improved overall task performance. L2 safeSR26% versus baseline46%. W&B terminal mirrored.

[Complete final comparison and snapshots](https://github.com/mashiro222/VLA_Startup/blob/main/reports/method-comparison-20261201/layernorm-final.md). Fixed-replay/MC/gradient debug16428230 still pending at21:49EST.
