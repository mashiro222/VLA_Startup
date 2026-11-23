"""One editable English training slide; read-only with respect to experiment code.

Build with /storage/scratch1/1/gliu386/.vla-slides-venv/bin/python.
Metadata snapshots in evidence/ identify the exact public dataset releases.
"""
from pathlib import Path
import json
import re
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_AUTO_SIZE, MSO_ANCHOR

HERE = Path(__file__).resolve().parent
TEMPLATE = Path('/storage/home/hcoda1/1/gliu386/.codex/attachments/accbd662-d52c-4eab-9269-393f15600019/Startup_1015.pptx')
OUT = HERE / 'Training_pi05_EN.pptx'
NAVY, TEAL, GOLD = '003057', '008C95', 'B3A369'
GRAY, LIGHT, PALE, WHITE = '545859', 'F3F5F6', 'F5F1E5', 'FFFFFF'
FONT = 'Arial'
prs = Presentation(TEMPLATE)
layout = prs.slides[1].slide_layout
for sid in list(prs.slides._sldIdLst):
    prs.part.drop_rel(sid.rId)
    prs.slides._sldIdLst.remove(sid)
s = prs.slides.add_slide(layout)
for sh in list(s.shapes):
    sh._element.getparent().remove(sh._element)
s._element.set('showMasterSp', '0')

def color(hexcode):
    return RGBColor.from_string(hexcode)

def rect(x, y, w, h, fill):
    sh = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = color(fill)
    sh.line.fill.background()
    return sh

def text(x, y, w, h, value, size=16, bold=False, fg=NAVY, font=FONT, spacing=1.06):
    sh = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = sh.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = Inches(.01)
    tf.margin_top = tf.margin_bottom = Inches(.005)
    for n, line in enumerate(value.split('\n')):
        p = tf.paragraphs[0] if n == 0 else tf.add_paragraph()
        p.text = line
        p.space_before = p.space_after = Pt(0)
        p.line_spacing = spacing
        p.font.name = font
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = color(fg)
    return sh

def panel(x, y, w, h, heading, accent=TEAL):
    rect(x, y, w, h, LIGHT)
    rect(x, y, .055, h, accent)
    text(x+.16, y+.12, w-.30, .32, heading, 19, True, accent)

def table(x, y, widths, rows, heights, size=15):
    tbl = s.shapes.add_table(len(rows), len(widths), Inches(x), Inches(y), Inches(sum(widths)), Inches(sum(heights))).table
    for i, w in enumerate(widths):
        tbl.columns[i].width = Inches(w)
    for ri, row in enumerate(rows):
        tbl.rows[ri].height = Inches(heights[ri])
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.text = val
            cell.margin_left = cell.margin_right = Inches(.075)
            cell.margin_top = cell.margin_bottom = Inches(.025)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = color(NAVY if ri == 0 else WHITE if ri % 2 else 'E8ECEF')
            for p in cell.text_frame.paragraphs:
                p.space_before = p.space_after = Pt(0)
                p.line_spacing = 1.0
                p.font.name = FONT
                p.font.size = Pt(size)
                p.font.bold = ri == 0
                p.font.color.rgb = color(WHITE if ri == 0 else NAVY)
    return tbl

datasets = {label: json.loads((HERE/'evidence'/f'{label}-info.json').read_text()) for label in ['libero', 'plus', 'arena']}
assert datasets['plus']['info']['total_episodes'] == 14347
assert datasets['arena']['info']['total_frames'] == 361736

text(.5, .26, 12.3, .55, 'Fine-tuning π0.5: data, objective and compute', 30, True)
text(.52, .89, 12.2, .35, 'Proposed imitation learning from pi05_base  •  OpenPI / JAX  •  Training has not yet been run', 15, fg=GRAY)
rect(.5, 1.29, 12.3, .025, GOLD)

# 1. Actual Plus release, distinguished from the original LIBERO fine-tuning set.
panel(.5, 1.46, 6.03, 2.54, '1  Demonstrations → supervised samples')
text(.68, 1.97, 5.64, .27, 'LIBERO-Plus: 14,347 demos / 2.24M frames / 40 tasks', 15.0, True)
text(.68, 2.28, 5.64, .27, 'Replayed successful trajectories in perturbed scenes.', 15, fg=GRAY)
text(.68, 2.65, 5.64, .27, 'Arena L0-L: 3,018 episodes / 361,736 frames / 60 tasks', 15.3, True)
text(.68, 2.96, 5.64, .27, 'L0 demonstrations across domains; not Safety-only.', 15, fg=GRAY)
rect(.66, 3.32, 5.70, .53, PALE)
text(.77, 3.37, 5.47, .44, 'Sample: 2 RGB views + instruction + state(8)\nTarget: 10 × 7 action values → normalize, pad to 32D', 14.2)

# 2. MSE must be applied to the flow target, not to a direct action prediction.
panel(6.75, 1.46, 6.05, 2.54, '2  IL with a squared flow-matching loss')
code = '''for obs, A in demos:        # A: [B, 10, 32]
    eps = normal_like(A)
    t = 0.001 + 0.999 * beta(1.5, 1)
    x = (1 - t) * A + t * eps
    v = policy(obs.images, obs.text, x, t)
    loss = mean((v - (eps - A)) ** 2)
    adamw_step(loss, trainable_params)'''
text(6.94, 1.99, 5.67, 1.58, code, 13.6, font='DejaVu Sans Mono', spacing=1.11)
text(6.94, 3.68, 5.67, .22, 'No reward or online rollouts; state is unused in this config.', 13.1, fg=GRAY)

# 3. The checked dual-LoRA recipe leaves the image encoder fully trainable.
panel(.5, 4.18, 6.03, 2.75, '3  Policy modules and the dual-LoRA recipe')
table(.67, 4.69, [2.75, 2.94], [
    ['Module (~3.35B total)', 'Updated with dual LoRA'],
    ['SigLIP vision encoder (~415M)', 'All vision weights'],
    ['Gemma 2B + embeddings', 'Adapters only (rank 16)'],
    ['Action expert (~428M)', 'Adapters only (rank 32)'],
    ['Action / time projections (~2M)', 'All projection weights'],
], [.32, .32, .32, .32, .32], 13.7)
text(.68, 6.40, 5.64, .43, 'Gemma / expert base weights, embeddings and adaRMS are frozen.\nFull fine-tuning updates all modules; transforms have no weights.', 13.1, fg=GRAY)

# 4. Reference memory versus explicitly hypothetical runtime sensitivity.
panel(6.75, 4.18, 6.05, 2.75, '4  Memory, batch size and A100 80 GB time')
text(6.94, 4.70, 5.67, .28, 'OpenPI reference: full >70 GB  |  LoRA >22.5 GB', 16.1, True)
text(6.94, 5.03, 5.67, .43, 'Batch unspecified; not a guarantee for global B = 256.\nVRAM ≈ model state + activations (grow with B per GPU).', 13.8, fg=GRAY)
text(6.94, 5.52, 5.67, .40, 'FSDP shards model / optimizer state across GPUs.\nTime = steps × sec/step; smaller B changes sample exposure.', 13.4, fg=GRAY)
table(6.93, 6.02, [1.56, 1.91, 2.20], [
    ['30k steps*', '1 × A100', '4 × A100, one node'],
    ['Same global B', '2–6 s/step → 17–50 h', 'If 3× faster → 6–17 h'],
], [.29, .32], 12.4)
text(6.94, 6.68, 5.67, .18, '*Illustrative only; unmeasured. 60k steps: 2× time. Excludes queue / setup.', 11.9, fg=GRAY)

# Small, clickable references; full release identities and caveats live in notes.
footer = text(.52, 7.10, 12.2, .24, 'Sources: learning/04-training-finetune • public dataset metadata • OpenPI 215abfb / Arena babe582  |  Full references and assumptions in notes', 10.1, fg=GRAY)

notes = '''SCOPE
This is a proposed training design, not a report of a completed training run. Both full fine-tuning and LoRA start from pi05_base. Existing evaluations use pi05_libero with no additional training. OpenPI/JAX is the checked implementation; another library can use a different freeze policy.

1. DATA AND SAMPLES
The original learning note describes physical-intelligence/libero: 1,693 episodes, 273,465 frames, 40 tasks, metadata FPS 10. This is the dataset used by the official pi05_libero configuration. It is not the same as the separately released LIBERO-Plus training set.
The checked Sylvest/libero_plus_lerobot release has 14,347 episodes, 2,238,036 frames, 40 task texts and metadata FPS 20. It stores observation.images.front and observation.images.wrist as 256x256 AV1 videos; observation.state (8), action (7), indices and timestamps are in per-episode Parquet. task_index resolves to instruction text in meta/tasks.jsonl. The paper describes replaying original LIBERO state/action trajectories in altered scenes, retaining successful rollouts and filtering no-ops. Its broader training-data description reports over 20,000 trajectories, which must not be substituted for the 14,347 episodes in this specific LeRobot release. The release contains 40 unique task texts; it does not by itself establish that every language-rewrite variant in the paper survived this conversion.
The Arena VLA_Arena_L0_L_lerobot_openpi release has 3,018 episodes, 361,736 frames, 60 task texts, and metadata FPS 10. The 60 tasks cover multiple domains, not only Safety. Images are embedded image fields named image and wrist_image; state is 8-dimensional and actions is 7-dimensional. Instructions are recovered through task_index and meta/tasks.jsonl. L0-L means the Large demonstration set at L0; evaluating L0 after this training is not zero-shot.
For the LIBERO/Arena recipe, one sample is the current front image, wrist image, instruction and recorded 8D state, paired with the contiguous demonstration actions at frame i through i+9. The action vector has six Cartesian/rotation control dimensions plus one gripper dimension. Images are resized to 224x224. State/actions are normalized; action vectors are padded from 7 to 32 dimensions, producing a [batch, 10, 32] target. Near episode boundaries, follow the loader's padding convention rather than crossing episodes.
The pi05=True, discrete_state_input=False configuration does not condition the neural network on the recorded state values. State still exists in the loader and preprocessing. This is specific to the selected LIBERO/Arena configuration, not every pi05_base deployment.
Using Plus with the pinned OpenPI loader requires field repacking AND action_sequence_keys=("action",), because action chunking is applied before repacking. The existing LIBERO config expects "actions". Video decoding, image orientation, action conventions and LeRobot version compatibility need a training-data smoke check. No such adapter or training run has been executed here. Keep the Plus evaluation variants separate from training variants; use the published training split and audit the actual separation.

2. LOSS
This is supervised imitation learning using flow matching, not reinforcement learning. A denotes normalized, padded demonstration action chunks; eps is independent Gaussian noise; t is sampled per batch item from Beta(1.5,1), scaled into [0.001,1], and broadcast across the chunk and action dimensions. x=(1-t)A+t*eps and the velocity target is eps-A. The loss is the mean squared error between predicted velocity v and eps-A, averaged over batch, action horizon and dimensions. This is not direct MSE between a predicted final action and the demonstration. Backpropagate only through trainable parameters, clip gradients as configured, and apply AdamW. The full recipe also updates EMA; the dual-LoRA reference disables EMA. At inference, integrate the learned velocity from noise to actions. The pseudocode omits augmentation, masks and optimizer state for clarity.

3. POLICY AND FREEZING
The parameter count is approximately 3.35B for this pi05 network: SigLIP vision encoder ~415M; Gemma language backbone ~1.982B plus token embeddings ~527M; action expert ~428M including time-conditioned adaRMS; action/time projections ~2.17M. The action expert variant is named gemma_300m, but pi05 adaRMS layers increase its actual count. Tokenization, normalization and I/O transforms are nonlearned preprocessing/postprocessing.
Full fine-tuning: all neural network parameters are updated.
The checked dual-LoRA recipe uses gemma_2b_lora (rank 16) and gemma_300m_lora (rank 32), with adapters in attention and feed-forward layers. get_freeze_filter() freezes llm paths except LoRA parameters. Therefore base Gemma weights, the embedding table, base action expert and adaRMS weights are frozen; LoRA matrices are trained. SigLIP and the action/time projection layers lie outside the llm freeze filter and remain fully trainable. Frozen parameters are converted to bf16, and EMA is disabled. Thus this recipe does not mean that only small adapter matrices are trained globally. The matrix equation is W_effective = W_frozen + scale * L_left * L_right; no change is made to W_frozen.

4. MEMORY AND RUNTIME: REFERENCES, NOT MEASUREMENTS
OpenPI's README gives >70 GB for full fine-tuning and >22.5 GB for LoRA, assuming a single GPU, without stating a batch size. These are repository-wide reference estimates, not measured guarantees for this particular pi05 dataset and batch. They do not establish that full fine-tuning at the official global batch of 256 fits one A100 80 GB. Camera count/resolution, token length, horizon, precision, activation rematerialization and EMA also affect memory.
Memory has a model-state component and an activation component. Optimizer states and gradients are allocated for trainable parameters; frozen parameters do not need Adam moment buffers. Activation memory grows approximately with the per-device batch at fixed sequence length. A full fp32 bookkeeping estimate with parameters, gradients, two Adam moments and EMA is ~20 bytes x 3.35B = ~67 decimal GB before activations/workspaces; actual compiler peak and reuse differ. The document uses GB loosely as the upstream README does; these numbers are not precise GPU allocator measurements.
The JAX path supports one node. Four GPUs must be allocated to the same training job on that node, unlike four independent evaluation workers. Global B is split across the four GPUs (e.g., B=32 gives 8 per GPU; B=256 gives 64). Ordinary replicated data parallelism does not divide the parameter/optimizer memory; fsdp_devices=4 shards sufficiently large parameter and state arrays but adds communication and temporary gathers. Peak VRAM must be profiled and is not exactly one quarter.
No matched A100 training throughput has been measured for either full or LoRA in this project. The slide gives a sensitivity scenario, not a predicted speed: choose a global batch that actually fits both compared configurations. If one A100 takes 2 to 6 seconds per optimizer step, 30,000 steps take 16.7 to 50 hours. IF four A100s achieve 3x throughput at the same global batch, that is 5.6 to 16.7 hours. Neither 2–6 seconds/step nor 3x scaling is an empirical result, a guaranteed range, or a claim that LoRA and full training run at the same speed. They must be profiled separately. A 60,000-step run doubles these times at unchanged step throughput: 33.3–100 hours on one GPU, or 11.1–33.3 hours under the same hypothetical 3x speedup. Excludes queue wait, download, JAX compilation, validation and checkpoint I/O.
Official LIBERO and Arena full configurations use B=256, 30k steps (7.68M sampled chunks); the Arena low-memory LoRA configuration uses default B=32 and 60k steps (1.92M chunks). These schedules have different sample exposure and are not an equal-work comparison. B=32 for 30k steps is only 0.96M chunks; to match the B=256/30k sample budget at B=32 would require 240k steps. Do not reduce batch and call it a strict reproduction of the original schedule. Warm up the intended full/LoRA configuration, measure ~100–200 steady-state steps and peak memory, then estimate runtime = steps x measured seconds/step plus overhead. More data does not necessarily increase fixed-step compute time, but it changes coverage; at a fixed epoch count it increases the number of steps.

SOURCES
'''
refs = [
    'Local: docs/learning/04-training-finetune.md (read 2026-10-15)',
    'https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/README.md',
    'https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py',
    'https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0_config.py',
    'https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/config.py',
    'https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/data_loader.py',
    'https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/scripts/train.py',
    'https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/sharding.py',
    'https://github.com/PKU-Alignment/VLA-Arena/blob/babe582ebffc82b979b77964a7e56417d02f63a4/vla_arena/models/openpi/src/openpi/training/config.py',
    'https://github.com/sylvestf/LIBERO-plus/blob/4976dc30028e805ff8094b55501d532c48fec182/README.md',
    'https://arxiv.org/html/2510.13626v1#A4',
    'https://arxiv.org/abs/2512.22539',
]
for data in datasets.values():
    refs.append(f"https://huggingface.co/datasets/{data['repo']}/blob/{data['revision']}/meta/info.json")
notes += '\n'.join(refs)
s.notes_slide.notes_text_frame.text = notes
assert len(prs.slides) == 1
for sh in s.shapes:
    assert sh.left >= 0 and sh.top >= 0
    assert sh.left + sh.width <= prs.slide_width
    assert sh.top + sh.height <= prs.slide_height
    if sh.has_text_frame:
        assert not re.search('[\u3400-\u9fff]', sh.text)
assert not re.search('[\u3400-\u9fff]', notes)
prs.save(OUT)
(HERE/'Training_pi05_EN_notes.txt').write_text(notes+'\n')
(HERE/'provenance.json').write_text(json.dumps({
    'datasets': {k: {'repo':v['repo'], 'revision':v['revision'], **{f:v['info'][f] for f in ['total_episodes','total_frames','total_tasks','fps']}} for k,v in datasets.items()},
    'runtime': {'type':'illustrative sensitivity, not a measured forecast', 'steps':30000, 'assumed_single_gpu_seconds_per_step':[2,6], 'assumed_four_gpu_speedup':3, 'same_global_batch_required':True, 'a100_vram_gb':80},
    'references': refs,
}, indent=2)+'\n')
print(OUT)
