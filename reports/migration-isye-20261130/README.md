# ISyE connection and GPU preflight — 2026-11-30

Connection and GPU job execution are verified. User authentication is complete.

- Gateway: `gliu386@castle.isye.gatech.edu`.
- Submission endpoint: `gliu386@isye-compute01.isye.gatech.edu` (actual hostname `isye-hps0401`), HTCondor 23.10.28.
- Project destination: `/home/gliu386/2026/rss-cbf-dsrl`. NFS home is shared with execution nodes; reported free filesystem capacity is not a per-user quota.
- From PACE, run `bash reports/migration-isye-20261130/ssh-isye.sh '<command>'`. It uses the user-authenticated gateway socket, with a separate proxied SSH connection to compute01. No credentials are stored in the helper.
- Gateway master is configured with an eight-hour idle persistence period; expired authentication requires user login again. Submitted HTCondor jobs do not depend on keeping the SSH session open.

## Completed infrastructure job

HTCondor **103114.0**, submitted and started **2026-11-30 11:47:26 EST**, completed **11:47:28 EST** with exit code **0**.

Allocated one **RTX A6000 48GB** on `isye-hpc0460`. Driver535.104.12; glibc2.28; Python3.11.13. Shared project directory visible and libcuda/libEGL/libGL loadable. The worker took2seconds and released its GPU immediately. GPU binding was provided by HTCondor; the job did not override it.

This probe validates authentication, submission, allocation and basic libraries. It does **not** validate JAX/PyTorch, model loading, simulator rollout, training, or evaluation quality.

Artifacts: `gpu-preflight.103114.0.out`, `.err`, `gpu-preflight.103114.events.log`, `job-receipt.json`, `connection-preflight.json`; registered source inputs are `gpu-preflight.sh` and `gpu-preflight.submit`. Living log: `experiments/logbook/2026-11-30-isye-hardware-preflight/log.md` in the main PACE project.

## Next deployment work

User permits available supported GPU models across UCR and ISyE for urgent runs, with exact hardware recorded and later uniform-hardware repeats. Scientific settings and seed/split identities stay registered. Preserve old PACE runs and create separate migration artifacts. The old absolute-path virtual environments and GPU-model guards need a deliberate portable deployment; no existing frozen experiment source was edited by this connection task.

Use the scheduler for all model/simulator compute. Condor event logs are on submission-host local `/tmp`, with archived copies here; large outputs belong in the shared project directory.

References: [ISyE submission guide](https://www.isye.gatech.edu/kb/start-here-how-run-unixlinux-compute-jobs-using-condor), [GPU jobs](https://www.isye.gatech.edu/kb/jobs-use-gpus).
