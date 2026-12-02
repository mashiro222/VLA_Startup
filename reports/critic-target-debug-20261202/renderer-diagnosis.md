# Native renderer failure diagnosis, December 2

Two separate H200 GPUs on `atl1-1-02-012-16-0` aborted in `mujoco.mjr_readPixels` before online optimization. Both debug allocations were retained while the following isolation checks ran. Their batch wrappers did not release the GPU just because the worker failed.

| Probe | Location | Outcome |
|---|---|---|
| Original online MC / combined-repair warmup | Node16, separate H200 GPUs | SIGABRT, graphics Xid31 on matching PCI addresses |
| Arena zero-action scene + tiny Torch CUDA arithmetic | Node16, GPU9b | SIGABRT before step100; EGL current-context pointer matched owner |
| Same, rebinding EGL before each step | Node16, GPU9b | SIGABRT before step100 |
| Same, initialize CUDA before EGL | Node16, GPU9b | SIGABRT before step100 |
| Arena zero-action scene, no Torch GPU operations | Node16, GPU9b | Completed 2 x 500 steps |
| Minimal MuJoCo sphere scene, no Torch | Node16, GPUdb | Completed 2000 frames |
| Minimal sphere plus Torch CUDA | Node16, GPUdb | Stalled after first logged frame; terminated when the failed allocation was deliberately released; no completed result |
| Identical registered Arena + CUDA script | Node `atl1-1-03-019-2-0`, job16475592 | Completed 2 x 500 steps, job COMPLETED 0:0 in3m42s |

The alternate-node control uses the same `615.71.09` driver version, Torch2.7.1+cu126, MuJoCo3.5.0, Robosuite1.5.1, source/runtime and task/init. Its successful physical-state trace hash equals the CUDA-free local control. Pixel hashes differ across those probes, so this is not a bitwise-image equivalence claim. No controller, CBF, policy or training parameter was changed.

These results support excluding the failing node for practical recovery. They do not prove whether the underlying cause is driver state, hardware state, or a node-specific library interaction, nor establish that all CUDA/OpenGL combinations are faulty. NVIDIA documents that [Xid31 can originate from applications, drivers or hardware](https://docs.nvidia.com/deploy/xid-errors/archive/index.html#xid-31-fifo-mmu-error); it is not a standalone hardware diagnosis.

The completed cross-node probe is separately registered in `render-node-control-registration.json`. Full original failure snapshots, logs and hashes are preserved under `node16-failure-16474872/` here and `node16-failure-16471464/` in the LayerNorm debug branch. GPU-step probes are diagnostics, not task-performance evaluations. Original formal results and checkpoint selection remain unchanged.

Recovery: archive before overwrite, release the diagnosed node, resubmit both unchanged diagnostic launchers with `--exclude=atl1-1-02-012-16-0 --time=03:00:00`, paid/inferno/nice0/H200. Preserve the failure-retaining wrapper on the new allocation. No blind automated training retry.

## Additional node9 failure and recovery, 05:25 EST

Formal repaired B job16478421 on `atl1-1-02-014-9-0` completed one episode, then aborted in native `mjr_readPixels` on the next episode. The driver logged graphics Xid31 for the worker PID1783080 at PCI3B:00.0, GPU `GPU-c0239183-b7f8-10aa-11ef-b7e9c10a4235`. The failed episode has no completion record and is not scored. The allocation remained alive for diagnosis.

The same-process Arena plus tiny CUDA probe failed independently of model weights and CBF (step16478421.2, exit250). A separate-process CUDA arithmetic/rendering probe stalled after step0 and was deliberately terminated after3m39s (step.3); process separation is therefore not a demonstrated fix. The CUDA-free Arena control completed2×500 steps in19s (step.5, exit0), physical-state hash `8b2046c2f42bd2a82fd584ad048c51ca4696492666000c7ee0360787d1b8d618`. Logs and driver evidence are under `formal-B/`.

This extends the failure to another node and leaves the driver/hardware/runtime cause unresolved. The successful original LayerNorm control ran on node9 but its physical GPU identity was not recorded; that does not establish that it used this failing GPU. No driver reset or scientific/runtime parameter change was made. Recovery16479942 retains the exact selected B checkpoint, config, initial states and seeds, resumes valid completed records, and excludes both affected nodes. A formal evaluation16480209 uses the same exclusions and fixed comparison protocol. After these bounded controls completed, the obsolete16478421 allocation was deliberately released by job ID; its shared run directory was not marked for release, so the recovery remains active.
