# RSS pilot: frozen policy boundary audit — 2026-11-23

## What you are looking at

Training: one official L0 apple episode (global frames 224–340), both front and wrist, stored image beside the true 224×224 model image tensor. Evaluation: prior official L0 apple success and failure. GIFs contain 30 temporally subsampled frames played in 4.8 seconds; playback speed is illustrative, not a velocity measurement. Training imagery contains no new RSS policy rollout.

![Official training front and wrist](training-two-camera-model.gif)

![Prior official evaluation success](eval-success.gif)

![Prior official evaluation failure](eval-failure.gif)

## Verdict

INCONCLUSIVE for a full experiment validity claim. No confirmed checkpoint decoding or image adapter defect in the inspected evidence. The existing official L0 run produced 41/50 successes (82%), zero adapter pixel mismatches and zero state discrepancies. That establishes a useful control and supports the evaluation boundary; it does not reproduce the paper’s exact multi-seed protocol or certify all training-camera provenance. The new DSRL inference boundary has passed CPU mock tests and requires its real-observation GPU audit before any learning result is accepted.

## Implemented boundary

`src/cbf_dsrl/server.py` loads the official JAX pi05 checkpoint once, uses its exact official input/output transforms, freezes its modules, and invokes official `Policy.infer`. Ordinary requests preserve the native independent Gaussian H×32 noise. DSRL requests supply a bounded 32-vector repeated across H=10; no custom action decoder or additional normalization exists. Output is the official 10×7 controller command chunk. Out-of-range command values are recorded, not silently clipped in the server.

RPC: `__dsrl_op=features|infer|audit` (default `infer`); `__dsrl_noise` is accepted only for infer; `__vla_rng` carries two uint32 words. The driver sends exactly front, wrist, proprio8 and prompt. Unknown keys, non-uint8 images, wrong shape, invalid noise/RNG, nonfinite actions or features fail explicitly. Features and audit do not advance the caller’s RNG.

The learned actor/critics receive 6152 observable features, in this order: front pooled frozen SigLIP projection (2048), wrist equivalent (2048), masked mean official prompt token embedding (2048), and official quantile-normalized proprio (8). Each of the three embedding blocks uses a fixed per-sample layer normalization with epsilon 1e-5; no fitted or changing running statistics. The prompt embedding is token embedding pooling, not contextual language decoding. It uses no task IDs, target coordinates, obstacle centers, collision labels, or CBF state. Schema: `siglip-front-wrist+masked-prompt-mean-layernorm+official-normalized-proprio8-v2`.

The GPU audit checks: equal explicit noise with different RNG produces identical actions; changing noise changes decoded actions; reconstructed official auto-norm inference equals wrapped explicit-norm inference for both fixed noise and native Gaussian noise; features have the expected dimension, are finite and deterministic; changing prompt changes features. It writes `RUN/policy-audit.json`, returning metadata and refusing a failed result. This is an interface/liveness check on one real observation, not a policy competence test.

## Actual sources and conventions

| Boundary | Evidence / actual value | Confidence |
|---|---|---|
| Frozen checkpoint | `VLA-Arena/pi05-vla-arena-finetuned`, revision `31bbab4bcdeee70c99797ef50c083d24f1def528`; official `pi05_vla_arena`, H=10, padded width32, real width7, 10 denoising steps | High: pinned artifact manifest and previous GPU log |
| Official L0 data | Dataset revision `8c6cdcac185c7c97582a78f8ad8c2ef3757ce2c7`; `.runtime/training/arena_l0`; 3018 episodes, 361736 frames, 60 task IDs, 10 FPS | High: local metadata and manifest; full array hashes rechecked |
| Training pixels | Raw HDF5 RLDS converter rotates both cameras 180°; stored LeRobot RGB uint8 256²; official JAX resize to 224², then [-1,1] | High: converter and real samples inspected |
| Eval pixels | MuJoCo `agentview_image`, `robot0_eye_in_hand_image` → both axes reversed → official client PIL resize224 → official JAX resize224 → [-1,1] | High: code, previous zero mismatch trace, clip |
| Pixel padding | Measured with official resize and validity masks: front/wrist train0%, eval0% on square256/224 inputs | High: `pixel-probe.json` |
| State | `[eef_xyz, axis_angle_xyz, gripper_qpos2]`, xyzw simulator quaternion converted by shared adapter | High: adapter/state equality; recording code supplies ee_states+gripper_states |
| Actions | normalized OSC_POSE deltas in controller base frame; first3 translation, next3 axis-angle rotation, final absolute gripper command; no gripper inversion | High: controller and official adapter |
| Controller scale | input±1 → translation±0.05m, rotation±0.5rad; actual `.runtime/arena` config has `input_type=delta`, `input_ref_frame=base`; controller saturates; Scene audits runtime scale/frame and rotates to world for CBF | High: installed robosuite OSC config and Scene runtime guards |
| Eval wrist mount | source XML: right_hand-relative pos[0.05,0,0], quat(wxyz)[0,0.707108,0.707108,0], vertical FOV75° | High for source XML; runtime transform relative to EE site must still be checked |
| Training wrist mount | per-episode extrinsics/FOV not in downloaded LeRobot metadata; unavailable original HDF5 simulator rig | Not determined: never treated as passing |

## Distributions and normalization

Measured training population: all 361736 frames in pinned official L0 packed arrays. Measured evaluation population: 14590 decoded rows including unexecuted chunk tails in the prior 50-episode L0 audit; proprio is sampled only at replanning. The task mixture and sampling rate differ, so distribution differences alone do not establish a bug. All entries below are measured p01 / p50 / p99.

| Quantity | Training | Prior evaluation |
|---|---|---|
| eef_x | -0.3259 / -0.0929 / 0.1240 | -0.2930 / -0.0483 / 0.0552 |
| eef_y | -0.2955 / -0.0468 / 0.2904 | -0.2188 / 0.0005 / 0.2633 |
| eef_z | 0.0438 / 1.0671 / 1.2817 | 0.9114 / 1.0264 / 1.1914 |
| rot_x | 2.1632 / 3.1341 / 4.0256 | 2.6488 / 3.1029 / 3.1855 |
| rot_y | -2.2733 / -0.0021 / 2.1655 | -0.0349 / 0.0099 / 0.0672 |
| rot_z | -0.9025 / -0.0604 / 0.2881 | -0.5057 / -0.0892 / 0.1466 |
| finger1 | 0.0040 / 0.0354 / 0.0400 | 0.0002 / 0.0336 / 0.0399 |
| finger2 | -0.0400 / -0.0351 / -0.0040 | -0.0399 / -0.0331 / -0.0005 |
| a_x | -1.0000 / 0.0000 / 1.0000 | -1.0131 / 0.0010 / 1.0343 |
| a_y | -1.0000 / 0.0000 / 1.0000 | -1.0276 / -0.0029 / 1.0276 |
| a_z | -1.0000 / 0.0000 / 1.0000 | -1.0312 / -0.0035 / 1.0179 |
| a_rx | 0.0000 / 0.0000 / 0.0000 | -0.0451 / -0.0047 / 0.0412 |
| a_ry | 0.0000 / 0.0000 / 0.0000 | -0.0160 / 0.0004 / 0.0178 |
| a_rz | -0.4500 / -0.0000 / -0.0000 | -0.0055 / 0.0005 / 0.0074 |
| gripper | -1.0000 / 1.0000 / 1.0000 | -1.0247 / 0.9665 / 1.0169 |

Episode-length p01/p50/p99: training [61.0, 119.0, 188.0]; prior evaluation [76.98, 114.5, 300.0] control steps. Training 60 tasks; prior evaluation five static-obstacle L0 tasks.

The actual normalization file is `assets/VLA_Arena_L0_L_lerobot_openpi/VLA_Arena/norm_stats.json` inside the pinned checkpoint, SHA256 `493863de57fd3bf73359be2c4f75128e652e35c304e941986ad55f4d26dce514`. Method is quantile normalization, with q01/q99; all state/action widths and finite nondegenerate spans are checked. Previous GPU audit confirmed automatic resolver and explicit load are exactly equal. The new server repeats this check. The JSON contains no training revision or statistics-generation config, so exact statistics provenance is unknown.

A suspicious but insufficient clue: checkpoint action rotation-X mean is -3.10276, while raw training action mean is +0.00326; action-minus-state mean is -3.10017. Raw training normalized p99 absolute rotation-X is 3.385; after subtracting state it is 1.103. This resembles the old extra-delta transform. However, the current official config intentionally uses `extra_delta_transform=False`, and prior decoded rotation-X mean is -0.00468 with p01/p99 -0.0451/+0.0412 and 41/50 successful episodes. Thus adding state or replacing statistics would be an unsupported change that could break a working checkpoint. The weights may compensate for unusual reused normalization; the exact original training recipe remains unavailable.

## CONFIRMED

- All ten CPU tests pass, including intentionally malformed input schemas, nonfinite/out-of-bounds noise, unknown privileged keys, invalid RNG, malformed decoder outputs, invalid features, and deliberately mismatched normalization statistics. Compilation and diff whitespace checks pass.
- Stored training front/wrist images and prior eval front images are physically upright; table, robot, gripper, apple and target plate are present. The converter and evaluator apply the same 180° convention. True official JAX resizing produces zero padding on both cameras. Training and eval camera placement appears compatible in these stills, which cannot prove the camera-mount invariant.
- Numeric packed arrays match their stored SHA256 manifests; source episode0 Parquet matches its pinned upstream SHA256. No full re-hash of the 37.5GB packed image blob was performed in this audit.
- The prior official evaluation output is sensible normalized controller commands despite the unusual action statistics. No correction to checkpoint normalization is justified by this evidence.

## NEEDS REVIEW

- Real GPU audit for the new 6152-dimensional feature encoder and explicit-noise path is pending; CPU mocks cannot certify real model liveness or memory use.
- Training-camera→EE transforms, runtime camera→EE transforms in the same coordinate frame, FOV equality, and matched-motion wrist comparison cannot be established from the currently inspected corpus. Prior evaluation videos contain front only; fresh RSS rollouts should retain wrist clips.
- Exact original checkpoint training settings, whether stats were intentionally borrowed from an extra-delta training run, and which precise dataset revision supplied them are not embedded in the stats. Do not interpret same dataset-name text as provenance.
- Training clip shown is one episode; broader episodes/tasks, held-out leakage and static L1/L2 distributions require the broader audit. Existing 82% score uses repeated init-state0 and one RNG stream and is not the final pilot comparison.
- A complete trial verdict depends on the parent audit of temporal alignment, controller/filter geometry, held-out sampling, complete result coverage and actual submitted-job metadata.

Evidence files: `training-statistics.json`, `prior-evaluation-statistics.json`, `pixel-probe.json`, `dataset-verification.json`, `sampling-context.json`. Original prior run: `runs/arena-baseline-official-20261119-001`. Audit scope: experiment-audit-robot-learning phases 1+1b and 2+3 plus frozen policy RPC implementation.
