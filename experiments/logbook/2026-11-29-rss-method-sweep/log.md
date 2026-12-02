---
id: 2026-11-29-rss-method-sweep
title: CBF-DSRL clip-first sigma and lambda sweep
status: done
created: 2026-11-29
updated: 2026-12-01
hypothesis: Mode-B noise RL with intervention-only constraints can improve safe task success and reduce CBF correction relative to a frozen pi05 plus the same CBF; compare automatic, fixed and disabled lambda.
key_metric: Test SR/safe SR, 150 episodes; actual GPU recorded
key_value: All nine original variants completed; heterogeneous GPU results archived separately from eight H200 controls
baseline: clip-first frozen pi05 plus CBF; SR 68%, safe SR 65.33%, 150 episodes, H200
method: Frozen official pi05; train 32D latent noise policy; execute clip-first CBF in training and evaluation; no collision cost; three automatic-lambda sigmas, three fixed-lambda controls, frozen CBF baseline, lambda-zero policy.
tags: [rss, cbf-dsrl, pi05, sigma, lambda, H200]
code_commit: dirty@a051451; exact frozen source hashes archived per run
artifacts:
  checkpoint: runs/rss-method-20261129-*/checkpoints/
  logs: runs/rss-method-20261129-*/tracking/
  report: reports/method-sweep-20261129/RESULTS.md
---

# CBF-DSRL clip-first sigma and lambda sweep

## Goal & Hypothesis
Mode-B noise RL with intervention-only constraints can improve safe task success and reduce CBF correction relative to a frozen pi05 plus the same CBF; compare automatic, fixed and disabled lambda.
<!-- 2-4 sentences, written BEFORE running. The question, why it matters, the expected outcome,
     and the decision that hinges on the result. Link the prior experiment if this is a follow-up. -->

## Method
<!-- The APPROACH, recorded before running. Distinct from Settings (which is the exact knobs):
     this is *what technique is under test*. Be explicit about which method/ablation arms are ON vs
     OFF — this is what separates a plain baseline from "+our contribution", so a result is never
     mis-attributed. State the prior/base method this builds on. -->

| Aspect | Value |
|--------|-------|
| Learning method / objective | e.g. pi0.5 flow-matching BC + FAST-token CE |
| Key techniques | e.g. relative-EEF action space; own quantile norm-stats |
| Arms ON | e.g. — (baseline) |
| Arms OFF / ablated | e.g. contact/bbox aux head, CFG quality-meta guidance |
| Factorial position | e.g. control cell of the 2x2 (aux × CFG) |

## Settings
<!-- Recorded ONCE, before launch. Enough to reproduce from this table alone.
     Immutable: if something changes mid-run, add a line to the Results log, don't rewrite here. -->

| Item | Value |
|------|-------|
| Model / config | |
| Data | name, size, version/commit |
| Hardware | GPUs x N, partition, SLURM/job ids |
| Hyperparams | lr, batch, steps, seed, schedule |
| Init / from | e.g. init from checkpoint X |
| Baseline | what we compare against |
| Launch command | `exact command` |
| Code commit | sha / branch |
| Throughput (measured) | s/it, samples/s, and the ETA it implies — fill in within minutes of launch |
| Utilisation (measured) | GPU %, dataloader workers, host load vs cores. **GPU ~0% = starved, not "fine"** |

## Results log
<!-- APPEND-ONLY. Newest at the BOTTOM. Every line timestamped. Never edit or delete a past line;
     corrections are new lines. Log milestones, eval numbers WITH their breakdown, crashes+fixes,
     decisions. This is the audit trail. -->

- `YYYY-MM-DD HH:MM` started — <note: job id, node, initial loss>
-
- `2026-11-29 17:25` CPU verification job16348601 COMPLETED:48 tests passed in189.42s; totalwall3m46s. Includes clip-first intervention, lambda branches, sigma cost reconstruction, disjoint dev/test and checkpoint interruption recovery. Slow startup observed in cl_sync_io_wait (shared filesystem). Config preparation job16348787 submitted afterok:test. No GPU sweep jobs submitted yet.
- `2026-11-29 17:30` SUBMITTED all8 logical variants /16GPU stages in requested B,C,baseline,A order. Shared calibration16349004. B0.2 train/eval16349007/16349008; B0.3 16349009/16349010; B0.5 16349012/16349013; Cλ0.1 16349014/16349015; Cλ1 16349016/16349017; Cλ10 16349018/16349019; baseline16349020; A16349021/16349022. All paid inferno,nice0; necessary afterok dependencies only. Config preparation16348787 COMPLETED. Exactcommands in reports/method-sweep-20261129/jobs.json. W&B project authenticated: https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl ; runtime destination passed to alljobs; separate CPU mirror verification submitted.
- `2026-11-29 17:31` Scheduling update: Cλ0.1 training16349014 has started onH100, substantially earlier than --test-only estimates. PACE auto-expanded multi-partition requests to includeV100; applied explicit Features=A100|H100|H200|L40S to remaining6pendingtraining jobs. Update for16349014 was rejected because alreadyrunning; inspected actualH100 allocation is within allowedtypes, so kept itrunning. Priority/Nice remain250002/0 for allvariants. No source changes. W&B mirror verification CPUjob16349050.
- `2026-11-29 17:36` W&B CPUmirror16349050 COMPLETED; all8 runs successfullymirroredonline. Cλ0.1 failedbeforemodel onbadH100node: retainedattempt16349014, retriedtrain/eval16349283/16349284 withnodeexcluded. Current BcalibrationH200 andCλ1/10 A100 have passedfullweightsSHA/CUDAguards andareloading. Accountbalance39.51/reserved39.48/available0.03; requestedadditionalcredit toavoidbillingholds; prioritiesunchanged.
- `2026-11-29 17:45` Funding/status 2026-11-29 17:45 EST: fresh labquota reports paid balance $39.14, available $0.03; shared account reservations include other lab jobs. Jobs 16349004 (H200 calibration), 16349016 and 16349018 (A100 fixed-lambda training stages) remain RUNNING. Startup was slowed by Lustre mmap reads; read-only prefetch in each existing allocation read 3.80GB in ~19s. Subsequently all three policy logs completed official checkpoint restoration (H200 7.12s; A100 4.38s/4.37s); no rollout throughput measured yet. H200 GPU memory 8793MiB, instantaneous utilization 0%. No scientific settings or frozen source files changed. Official PACE paid-account page describes staff requests via pace-support@oit.gatech.edu and separate prepaid/postpaid models; no immediate/weekend activation SLA found. Actual account billing type not confirmed, so an increase request should distinguish credit purchase from spending-limit increase. User says PI must handle funding; no email sent, no priorities lowered, no other users jobs altered.
- `2026-11-29 17:53` 17:53 EST protocol/account review: automatic lambda initial0.01 and lr0.01 confirmed in all three frozen B configs. Source/config audit passes8 runs/33 files and disjoint train/dev/test IDs;16 stagedjobs=1calibration+7train+8evaluate. Shared free account gts-jli741 balance5.56USD/available0.49USD; paid38.91USD/available0.03USD at latest quota refresh. User contacted PI. Calibration30/50; C fixedlambda1=950decisions,lambda10=900, warmup throughput3.38/3.25decisions/s,GPU76/65percent. Not yet a post-warmup ETA or policy result. Added reports/method-sweep-20261129/README.md, parallel-followups.md and protocol-audit-latest.json; followup controls are proposals, not new submitted jobs.
- `2026-11-29 17:54` First post-warmup learning confirmed: C lambda1 and lambda10 each at1050decisions,51actorupdates/1020criticupdates (UTD20), finite losses and alpha~0.09949. Fixed lambda remains1/10 respectively. GPU snapshot58/55percent,~11.6/11.4GiB reported MiB units; displayed whole-run decision rates3.25/3.16persecond still warmup-dominated, not an update-only ETA. Shared calibration34/50 complete. No completed evaluation yet.
- `2026-11-29 17:54` Unit correction to preceding startup snapshot: GPU memory readings were11599MiB and11441MiB, approximately11.33GiB and11.17GiB. The approximate11.6/11.4GiB labels above were incorrect; raw nvidia-smi values are unchanged.
- `2026-11-29 19:04` Status19:04EST: commoncalibration16349004 completed50/50 in25m58s; C lambda1/10 training16349016/18 completed5012/5001 decisions, checkpoint reload checks passed, eval pending. Late critic magnitudes grew substantially (rewardQ about-2453/-2967; costQ1281/451), finite but concerning; completion does not establish successful learning. Preserve frozen experiments and inspect evaluations before changing method. C lambda0.1 retry16349283 failed CUDA initialization again on atl1-1-03-010-1-0; dependent eval16349284 cancelled. Although submit command requested exclusion, placement did not avoid that node. Next retry will submit held, set and verify Features/ExcNodeList via scontrol, then release at inferno/nice0. This repairs an existing arm, not a new ablation. Prior4h cost cap retained: A100~2.01USD, H200 upper~5.65USD. Other pending B jobs verified to carry required features/exclusion.
- `2026-11-29 19:08` C lambda0.1 recovery now16352308 train ->16352309 H200eval. Submitted held, verified A100|H100|H200|L40S features and excludedfaultyH100node via scontrol, then released inferno/nice0; verification receipts stored in reports/method-sweep-20261129/retry-16352308-*.txt. Old16349283 error receipts archived in attempts/16349283. User authorized only additional rawpi05static150:16352340, separate log2026-11-29-pi05-raw150. Thus9logicalexperiments/17mainstages, retries extra. Other proposed followups deferred until first-batch results.
- `2026-11-30 10:33` 2026-11-30 10:33 EST live check: paid balance $31.68 / available $0.59; free balance $4.95 / available $0.42. No running user jobs; ten pending. Four eligible H200 eval jobs explicitly AssocGrpBillingMinutes; three flexible train jobs Reason=None, StartTime=Unknown. A/C-lambda1/C-lambda10 training completed5006/5012/5001 decisions, reload passed, evals pending. B sigma0.2 train16349007 failed before worker start: server startup >1800s; no training data, root cause not yet established; dependent eval absent from queue, recovery outstanding. B sigma0.3/.5 and C lambda0.1 retry still pending. Baseline+clip-firstCBF16349020 completed150/150: independently recounted SR102/150=68%,safeSR98/150=65.33%; L0 39/50=78%,L1 40/50=80%,L2 23/50=46%; meanCC16.26,mean episode interventionfrequency8.403%,zeroQPfailures. All jobs retaininferno/nice0; no new submission/config changes this check. Details reports/method-sweep-20261129/status-20261130-1033.md.
- `2026-11-30 12:14` User-authorized relocation: UCR evaluates C lambda1/C lambda10/A plus raw150; ISyE runs B sigma0.2/0.3/0.5 and C lambda0.1 train+dev+test, strictly A100 or RTX A6000. Completed clip-first CBF baseline retained. Existing source/configs/checkpoints unchanged; portable copy records original manifests and hardware amendment. File-by-file runtime transfer is metadata-limited (~85kB/s for tiny files); preparing a 2-CPU,4G,30min inferno packaging job on gts-jli741-paid to transfer a compressed bundle. No new scientific run submitted yet.
- `2026-11-30 13:35` Record audit: latest local experiment records were not yet committed to GitHub (main a051451). Exported nine-variant records, 150 baseline episode rows, source SHA manifest and comparison CSV via scripts/export_rss_results.py; preparing Git synchronization. Full checkpoints/traces remain on experiment servers; W&B remains an online mirror. Future remote results must be retrieved and verified before Git publication.
- `2026-11-30 23:44` 2026-11-30 23:43 EST: user requested separate all-H200 B repeats. Fresh calibration 16410398; B sigma .2/.3/.5 16410399/16410400/16410401, inferno/nice0, midnight earliest start. Original UCR jobs12589-12592 preserved and still pending Priority. See reports/h200-repeat-20261201/README.md; these are additional repeats, not replacements or new results in the original nine-arm table.
- `2026-12-01 14:15` 2026-12-01 14:15 EST: UCR retries12680/12681/12682 completed B-s020/s030/s050, each150 formal episodes after train+two development checkpoints. Recounted SR60.67/64.67/64.00%,safeSR57.33/61.33/62.67%; L0/L1/L2=78/72/32,76/80/38,70/70/52%; selected5000/5000/2500. Training and evaluation both RTX6000Ada, no LayerNorm. Verified configs/catalogs against registration, all150 IDs/seeds/asset hashes against baseline, and row means against summaries. Archived snapshots/20261201-1414; verification-20261201-1414.json; refreshed consolidated H200-completion ALL-RESULTS.md. UCR C-lambda0.1 job12683 running, trained and evaluating development; no final result yet. Hardware differs from H200 baseline, so these are not a controlled GPU-only comparison.
- `2026-12-01 17:06` 17:05 EST: UCR last C-lambda0.1 job12683 complete; verified150 matched episodes SR86/150=57.33%,safeSR79/150=52.67%,levels58/74/40%,selected5000. Queue empty; W&B terminal event mirrored. Archived snapshots/20261201-1700/C-l010, imported into unified records; all16 original/H200 table rows now have complete150-episode tests. User deferred custom multi-obstacle expansion: retain existing Arena only.
- `2026-12-01 17:18` Compiled all 16 completed formal method evaluations (eight H200, eight UCR-evaluated) into reports/method-comparison-20261201/README.md with per-level SR and common-sigma=0.5 discounted intervention cost. Recounted 2400 episodes; exact 150-episode grid, matched seeds/BDDL/init payload hashes, gamma_c=.999 and K=5 checked. All L0 intervention costs zero. Native training-sigma costs and intervention frequency preserved separately in per-level-metrics.csv. Historical Stella/baseline/smoke protocols remain separate; no new jobs or scientific settings changed. LN formal test still incomplete at the snapshot.
- `2026-12-01 21:54` LayerNorm B-s030 full H200 evaluation now complete and archived: 150 episodes, SR54%, safeSR47.33%; L0/L1/L2 SR62/54/46%; common-sigma=.5 costs0/.593889/1.539832. Original B030 SR60.67%, baseline68%; LN does not improve overall task performance. L2 safeSR26% versus baseline46%. Unified comparison now17 complete evaluations; paired-grid/assets/seeds checks passed. W&B a55360bfbf7be388 terminal mirrored. Debug16428230 remains PENDING Priority at21:49EST, 56 higher-priority jobs; scheduler tentative Dec2 07:18EST.

## Summary
<!-- The scannable headline. Update as key numbers land. Bold the best. -->

| Variant | Test SR / safe SR | Notes | Status |
|---------|----------------|-------|--------|
| B three sigmas / C lambda0.1 | pending | UCR train/eval12589–12592 pending | running |
| raw pi05, no CBF | 66% / 50% | 150 episodes, RTX6000Ada | done |
| A lambda0 + CBF | 60% / 54.67% | candidate5000; 150 episodes, RTX6000Ada | done |
| C lambda1 + CBF | 34% / 32% | candidate2500; 150 episodes, RTX6000Ada | done |
| C lambda10 + CBF | 56% / 53.33% | candidate5000; 150 episodes, RTX6000Ada | done |
| baseline + CBF | 68% / 65.33% | 150 episodes, H200 | done |

## Interpretation
<!-- Filled as understanding forms. What the numbers mean, surprises, root causes, next steps.
     Keep it honest — a null/negative result recorded clearly is worth more than a buried one. -->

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

- 2026-11-29T22:23:10.485204+00:00: Protocol registered before any sweep GPU submission; CPU verification job16348601 running.


### 2026-11-30 cross-cluster deployment prelaunch
User routing: UCR C-l100/C-l1000/A/raw150 evaluations; ISyE B-s020/B-s030/B-s050/C-l010 training+selection+test, A100 or RTX A6000 only. Six trained candidate files and 50 original calibration episodes preserved. Scientific configs and catalog hashes unchanged. Runtime rebuilt from exact installed distribution versions with four original Transformers source patches. Twenty migration boundary tests passed; real allocated GPU smoke still pending. PACE CPU full-environment packaging job16387093 cancelled after17m due metadata I/O; no scientific run was executed there. Direct asset transfers and remote CPU package installation replace it. Remote model smoke gates all new science; IDs recorded on submission.

2026-11-30: Published two compact result tables in existing baseline W&B run837727962fe1efff: results/summary_table(4rows), results/task_table(5rows); existing test/episodes_table contains150rows. Cloud GraphQL verification confirms original test metrics unchanged and run finished. CSVs and provenance under reports/method-sweep-20261129/result-tables/rss-method-20261129-baseline. SDK verification read was stale immediately after upload; direct cloud summary confirms success.

2026-11-30 13:04 EST: UCR workflow accepted: transfer gate12525, asset preparation12526, allocated GPU preflight12527, then C-lambda1 eval12528/C-lambda10 eval12529/A eval12530/raw150 eval12531. Bootstrap12523 and pinned HF download12524 running; gate reports48 missing asset files, scientific jobs pending dependencies. ISyE bootstrap103153 has produced runtime-package-install-ready.json; DAG103154 running with A100/RTX A6000 restrictions. GPU smoke/model execution not yet verified on either remote site. Ten pending PACE duplicates held successfully as backups, not cancelled, to prevent duplicate execution and simultaneous W&B writers. Full receipts in reports/migration-ucr-20261130/submission-receipt.json and reports/method-sweep-20261129/pace-migration-backup-holds.json.

2026-11-30T15:52:23.077795-05:00: Live cross-site audit found no new scientific results. ISyE smoke103161 failed before model loading (Torch overlay missing in launcher PYTHONPATH); smoke103192 then failed because Condor supplied abbreviated GPU UUID rejected by nvidia-smi --id. Launcher overlay and unambiguous full-UUID inventory resolution fixed in isolated deployment; six identity-matching checks passed. Source digest receipts updated only for deployment helper. RecoveryDAG103199/smoke103200 queued, constrained to A100/RTX A6000. UCR runtime12523 and pinned base12524 complete; transfer gate12525 timed out. Detached rsync1617997 with partial-resume remains alive (host namespace verified), and transfer progressed from23MB to318MB in the current331MB pack. Recovery gate12534 used wrong SLURM_SUBMIT_DIR; replacement explicitly exports RSS_PROJECT_ROOT and submits from project root:12541 gate→12542 prepare→12543 smoke→12544 C1/12545 C10/12546 A/12547 raw. Scientific settings, checkpoint identities, seed/splits and PACE originals unchanged. PACE duplicates stay held. Original submit/failed-job receipts retained.

2026-11-30T16:45:38.234008-05:00: UCR transfer exited0 at16:03:57 EST; all650asset gate files present by16:04:41. Allocated model preflight12543 passed (66.2s, full baseSHA verified, native and reloaded actor simulator smoke); sampled peak GPU memory9597MiB of49140MiB. C-l100 evaluation12544 started16:11 EST and is producing complete episode records. At16:44, dev-02500 completed100 episodes:SR53%,safe_SR53%,L0SR58%,L1SR48%,meanCC4.58,intervention_frequency0.0623094,QPfailure0; dev-05000 86/100. Final150 test awaits development-based selection. These are development scores, not comparable to prior baseline test. Runtime approx32min for184 episodes at16:43 (~5.75episodes/min including startup); recent completed episodes14-17s each. C-l1000/A/raw jobs12545-47 pendingPriority. ISyE103200 still idle with no eligible currently free A100/A6000 allocation; available V10016GB excluded as authorized. W&B local status online/mirroring, run083df808af64f358.

2026-11-30T22:04:48.600481-05:00: ISyE smoke103200 eventually started18:39:52 EST and failed18:41:11 before model execution. GPU-to-EGL comparison had discarded the PCI domain, aliasing distinct bus IDs with the same00:05.0 suffix. Full domain normalization patch passes8CPU checks;9scientific configuration hashes unchanged. Replacement workflow migration-recovery-2208 retains A100/RTX A6000-only allocation and identical science, gates all4training branches on actual GPU model/simulator smoke; submitting next. UCR reverse tunnel disconnected, but W&B authoritative completed summaries show all4remote tests finished150/150; full episode archive retrieval pending reconnection.

- `2026-11-30T22:13:36-05:00` ISyE103297/103298 failed before model start: retaining the full PCI domain did not resolve two EGL devices reporting the same full DRM PCI address. The earlier domain-collision explanation was a hypothesis and is not supported by this retry. Corrected deployment uses EGL_CUDA_DEVICE_NV -> cuDeviceGetUuid and requires a unique full UUID match to the Condor allocation. Five CPU regression cases pass, including aliased PCI paths, missing/mismatched UUID and duplicate UUID rejection. Next attempt keeps the same smoke -> four train/eval DAG, A100/RTX A6000 allowlist, 20min smoke cap, priorities and scientific configs. No CUDA_VISIBLE_DEVICES override. Actual GPU validation remains pending. References: https://registry.khronos.org/EGL/extensions/NV/EGL_NV_device_cuda.txt and https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__DEVICE.html .

- `2026-11-30T22:15:11-05:00` UCR12544/12545/12546/12547 all complete, user queue empty. Retrieved four final150 tests and six development100 tests; verified exact state grids, paired episode seeds and scene/init hashes versus baseline, unchanged configs/catalogs, CSV row counts, and row-recomputed main metrics matching W&B. Final SR/safeSR: raw66/50%, A60/54.67%, Cλ1 34/32%, Cλ10 56/53.33%. L0/L1/L2 SR: raw84/68/46%, A64/72/44%, Cλ1 54/34/14%, Cλ10 58/78/32%. Selected A5000/Cλ1 2500/Cλ10 5000 on registered development split. Baseline remains68/65.33%, H200; UCR results useRTX6000Ada. None of the trained branches beats baseline; lower intervention alone is not method success. Full automaticλB remains unevaluated. Records and interpretation: reports/method-sweep-20261129/results-20261130.md. ISyE UUID repair retry submitted as DAG103299 with unchanged four branches behind smoke; no duplicate PACE jobs released.

- `2026-11-30T22:21:00-05:00` USER CHANGE / PRELAUNCH: stop ISyE and move every remaining branch to UCR. ISyE DAG103299 and smoke103300 cancelled; condor_q confirms no user jobs remain. Next submission order Bσ0.2, Bσ0.3, Bσ0.5, Cλ0.1, four independent Slurm gpu jobs, each1RTX6000Ada/6CPU/40GB/4h,nice0. Each performs train -> two development100 candidate evaluations -> selected checkpoint final150. Reuse validated UCR runtime/smoke12543 and the same50H200 calibration traces; d reconstructed perσ, no new calibration rollouts, no scientific parameters changed.34source files and config/catalog hashes checked perbranch; no prior training checkpoints in these four UCR folders. Existing PACE duplicate holds retained. Live UCR:8/8allocated,21pending including held jobs; no immediate-start promise. Exact launcher reports/migration-ucr-20261130/submit-remaining-on-ucr.py.

- `2026-11-30T22:22:41-05:00` SUBMITTED remaining four experiments on UCR in user-requested order: Bσ0.2=12589, Bσ0.3=12590, Bσ0.5=12591, Cλ0.1=12592. All gpu/nice0/1GPU/6CPU/40GB/4h; no interbranch dependency; train-eval wrapper runs training then both100-episode development candidates and final150. squeue verifies all PENDING Priority and StartTimeUnknown. ISyE user queue verified empty after removal; no ISyE restarts planned. Exact commands and timestamps saved in reports/migration-ucr-20261130/remaining-ucr-submission.json. UCR deployment metadata amended to include these branches; immutable scientific configs and source manifests untouched.

- 2026-12-01T10:36:21.410223-05:00 — BEFORE UCR RETRY: jobs12589–12592 are absent from squeue/scontrol, accounting disabled, eight log files are empty, no train/eval progress or checkpoint. W&B contains no new training/test metrics. Launcher prioritizes RSS_PROJECT_ROOT then SLURM_SUBMIT_DIR; --chdir alone does not guarantee the intended project root. This is a plausible startup failure, not a confirmed historical cause. Retry B sigma.2/.3/.5 and fixed lambda.1 with explicit RSS_PROJECT_ROOT, submission cwd, visible root/preflight logging and PYTHONFAULTHANDLER; identical science hashes/seeds. Preserve original attempts. gpu partition1GPU/6CPU/40GiB/4h/nice0; approved RTX6000Ada platform.

- 2026-12-01T10:38:24-05:00 — UCR retry12680/12681/12682/12683 accepted and released, allPriority. No new UCR outcomes. Root-pinned launcher and submission hashes/settings recorded in reports/migration-ucr-20261130/retry-remaining-20261201.json. Separate H200 repeats produced four verified final150 tests; see reports/h200-repeat-20261201/RESULTS.md, do not merge their run identities with this sweep.
