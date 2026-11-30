# Cross-cluster queue and remaining-work review

Checked 2026-11-30 11:52–11:58 EST. Read-only scheduler review: no scientific job was submitted, cancelled or moved in this review. UCR `sbatch --test-only` creates no allocation; its printed hypothetical IDs are not submitted experiment jobs.

## Nine scientific variants

PACE squeue/sacct confirm the previously recorded status:

| Remaining work | Variants | Count |
|---|---|---:|
| Complete | Frozen pi0.5 + clip-first CBF, 150 formal episodes | 1 |
| Training complete; development/checkpoint selection and formal evaluation remain | A lambda=0, C lambda=1, C lambda=10 | 3 |
| Training and subsequent evaluation remain | B sigma=0.2/0.3/0.5, C lambda=0.1 | 4 |
| Formal evaluation only, no training | Original pi0.5 without CBF, 150 episodes | 1 |

B sigma=0.2 failed at policy-server startup, before learner training. Its previous dependent evaluation was cancelled; it needs a recovered execution chain. Shared calibration has completed and is not a tenth variant. Infrastructure probes are also not scientific variants.

## UCR TASL snapshot

- Hardware: 8 RTX 6000 Ada GPUs, 48 GiB class, shared by both Slurm partitions.
- `tasl-gpu-status`: 6 allocated, 2 allocatable; two cards have no GPU process.
- Four running jobs request 6 GPUs total.
- Seven pending jobs: five eligible-to-wait jobs request **8 GPUs total**; two `JobHeldUser` jobs request another 3 GPUs and are excluded from ready competition.
- Ready queue requests: two 1-GPU/64G/72-hour jobs and three 2-GPU/160G/40-hour jobs.
- Node allocation: 44/96 CPU threads; 455616/500000 MiB memory allocated. Remaining schedulable RAM: 44384 MiB, approximately 43.3 GiB. This is less than our existing 64G job request even though two GPUs are unallocated.
- First ready pending job 12513 has scheduler-estimated start 2026-12-01 17:49:41 PST, i.e. 20:49:41 EST. This is a planning estimate assuming resource use continues; jobs may end earlier.
- Read-only estimates for new one-GPU jobs were pessimistic: 6 CPU/64G/8h -> Dec 12 17:49:41 PST; 6 CPU/40G/8h and 6 CPU/32G/4h -> Dec 11 08:56:44 PST. These are Slurm test-only projections, **not measured waits or reliable promises**. They do not support promising a fast long-job start today. Do not reduce memory below measured requirements merely to seek a slot.

## ISyE snapshot

- Current partitionable-slot advertisements expose 18 physical GPUs: 3 A100 80GB, 5 RTX A6000 48GB, 5 RTX 5000 Ada 32GB, 3 RTX 5090 32GB, and 2 V100 16GB.
- Advertised free GPUs: 2 A6000, 1 RTX 5000 Ada, 2 V100. The V100s are not suitable targets for the existing model/runtime; other targets still need full runtime verification.
- The free A6000 on hpc0460 shares only 4 unallocated CPUs and 24114 MiB RAM. It does not currently fit our existing 6-CPU/64G request. The free A6000 on hpc1231-4 has much more available CPU/RAM.
- GPU-only `condor_q -allusers -constraint 'RequestGPUs > 0'` snapshot: **327 idle jobs requesting 328 GPUs; 13 running jobs requesting 13 GPUs; 664 held jobs**. These are individual jobs, not batches, and exclude CPU-only jobs.
- 324 of the 327 idle GPU jobs belong to one submitter; their resource restrictions form 50 distinct groups. HTCondor resource matching and submitter priority mean this is **not a FIFO position of 327 jobs ahead of us**. No exact start time for our full experiment has been established.
- Our hardware probe 103114.0 requested only 2 CPUs/4 GiB RAM/1 GPU and started at submission time, finishing after two seconds on an A6000. It verifies a small job can run, not that a full experiment starts immediately or that ML dependencies are ready.
- Source queue JSON and count summary: `../migration-isye-20261130/gpu-queue-20261130-1200.json` and `../migration-isye-20261130/gpu-queue-summary-20261130-1156.json`. The raw file basename is a nominal snapshot label; its measured timestamp is 11:56:33 EST.

## Allocation recommendation

Prepare both destinations, initially favor ISyE for the actual model/runtime validation and urgent B experiments. Treat UCR as supplementary capacity unless a suitable allocation becomes available. Do not lock four variants to each site based only on variant count: four require training, three already have checkpoints, and one is a raw evaluation. Learned runs still require development evaluation/checkpoint selection plus formal evaluation; their remaining work is larger than the raw control's 150 episodes.

Dispatch distinct variants according to actual compatible allocations and remaining work, retaining the requested B-first submission order among new training runs. Do not launch duplicate copies across clusters. Record migration and restore/reuse completed checkpoints and calibration receipts; verify source/config/weights and scheduler-aware runtime first. Existing PACE frozen configurations and queues remain unchanged by this review.

Both SSH paths are verified; ISyE hardware probe has passed. Full code, dependency environments, base weights and learner checkpoints have **not yet been deployed and validated** on either remote destination. No formal method experiment is running on UCR or ISyE as of this review.
