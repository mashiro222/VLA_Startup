# Method 实验决策：先恢复任务能力，再检验 intervention 约束

- 日期：2026-11-29（America/New_York）
- 项目：VLA_Startup / RSS CBF-DSRL
- 状态：已有结果核对完成；下列实验与代码调整为建议，尚未执行。
- 当前决策：按用户与导师讨论结果，接受现有 baseline evaluation 协议为工作前提，不再把 leaderboard 复现作为 method 实验的前置条件。
- 结论：优先处理噪声策略的行为、训练覆盖、cost 定义和预算校准。现有短训练不能支持有效性结论，也不能把退化归因于 λ 太强。先做三个可比较的训练分支，避免全面扫参。
- W&B：此前关闭，无可提供的链接；下列本地结果、冻结 manifest 与 logbook 是权威记录。

## 1. 已测事实与它们对下一步的影响

来源：`runs/rss-smoke-checkpoint-eval-20261126-003/comparison.json`；同一 H200，150 个配对回合/arm，450/450 完成，Slurm16192201。所有数值和源文件 hash 另存 `evidence.json`。

| 部署策略 | L0 SR | L1 SR | L2 SR | 总 SR | Safe SR | 平均 Arena CC | intervention frequency |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原始 π0.5 | **78%** | 70% | 50% | 66% | 50% | 39.37 | 不作为实际干预指标：仅反事实投影 |
| π0.5 + CBF | **78%** | **74%** | **52%** | **68%** | **66%** | 18.25 | 5.11% |
| 短训练 noise policy + CBF | 52% | 50% | 22% | 41.33% | 38% | **4.11** | **2.85%** |

Safe SR = 成功且 Arena CC=0。现有干预频率定义为估计平移修正 >5mm；不是任何非零修正的频率。降低 CC 和干预频率同时伴随成功率大幅下降，不能作为方法提升。

- CBF 对照当前提高了总体 SR 和 safe SR；不能先假定它普遍破坏任务表现。
- 学习策略在 L0 也从78%降至52%，且 L0 的三组干预成本均为0。应先检查噪声策略和训练，而不能只调整避障成本。这个事实不排除 L1 训练中的成本梯度影响了整个 actor。
- 已训练的 Apple L1 在 reserved states 上也由 CBF 的8/10降至3/10；Apple L0由8/10降至0/10。因此问题不只是其他四个任务的跨任务泛化。
- 实际训练仅313次噪声决策、8个 Apple L1 回合、58次 actor 更新、1160次 critic 更新；256次决策用于 warmup。不是5000决策的正式 pilot。
- 最后一次 actor-update 日志：λ=0.0467364，Qc=0.390989，Qr=−15.2501，λQc≈0.01827；episode8结束后 λ=0.0522961。标量惩罚约为 |Qr| 的0.12%，不支持直接认定 λ 惩罚主导损失；这不是梯度强弱的证明。
- 实际 d=1.0344309183；来自单个 Apple L1、init0 的 base+CBF rollout，Jc=2.0688618365。旧参数审计中“未测量”的字段是启动前状态，现已过时。当前50回合 L1 evaluation 的 base+CBF Jc均值4.2114，只能说明单回合标定代表性不足，不能用该 validation 数值直接重设训练预算。

其他实验的用途：官方/本地入口与权重检查已完成，作为固定协议使用；π0.5/Stella L0任务差异说明应均衡覆盖五任务。Stella K5 static750和dynamic750均完整。K8目前仅254/750，L1完成200/250=80%，L0仅3、L2仅1；不是完整K8成绩，且K5/H100与K8/H200有硬件差异，不据此改变 π0.5 的K5。旧Nov11配对实验与当前初始状态/协议不同，不合并统计。

## 2. 调参前必须处理的实现与定义

### 2.1 配置必须真的传给 learner

`src/cbf_dsrl/runner.py` 当前构造 `SACConfig(budget=budget)`，只显式传入预算；actor/critic LR、α、λ学习率、λ窗口、bound、discount等使用 dataclass 默认值。现有实际值与声明默认值一致，但未来仅改JSON不能保证改变 learner。

新实验入口应显式构造全部 learner 参数，保存 requested/effective config，并检查环境 gamma_c 与 critic gamma_c、server noise bound 与 actor bound 一致。λ=0对照必须关闭 dual update；只将初始λ设为0不会让它保持0。固定λ同理。旧run及源文件hash保留，新版本单独冻结。

### 2.2 明确 intervention 是否包含控制器饱和

目前 cost 用 raw xyz 与 QP xyz 之差；QP还含[-1,1]动作边界，因此可能惩罚控制器本来就会截断的越界值。建议主成本比较两个实际控制器输入：

`u_nom = clip(raw_xyz, controller_bounds)`

`u_safe = clip(projected_xyz, controller_bounds)`

`delta = action_scale_m * ||u_nom - u_safe||`

`c_t = mean_k[1 - exp(-(delta_k / sigma_c)^2)]`

两侧都clip，保证无障碍且投影旁路时成本仍为0。先仅改学习成本的测量参考，保留现有QP与执行动作以复用CBF对照。不得把“两个范数相减”当作向量差的分解。原始总修正、clip修正、有效CBF修正均另记；安全成功率仍按原始Arena CC计算。

旧trace只保存执行动作、状态与总修正，无法在所有状态可靠恢复这个分解。新标定应保存 raw / clipped raw / projected 三组动作与障碍约束状态。σ和d必须用最终同一成本口径重算。

### 2.3 噪声控制是首要小实验，不是重新审核 baseline

现有原始π0.5使用每次推理独立生成的10×32高斯噪声；method使用32维、有界、沿10步重复的噪声。warmup为 uniform[-1,1]；训练actor采样，evaluation用 tanh(mean)。这些是不同的动作生成分布。冻结VLA权重不保证原来的部署行为。

先在固定小集合比较 native-noise+CBF、未训练actor的确定性输出、现有actor的确定性输出、现有actor的采样输出。建议5任务×L0/L1×3个训练池初始状态=30回合/arm，配对seed并完整报告。若需继续定位，再加zero/repeated-random-noise对照。零噪声不是“还原原始π0.5”。一次30回合诊断只决定继续查哪一项，不用于发表模型排名。

保留32维/b=1作为首轮设置；是否改采样部署或噪声参数化，取决于这个对照。不能把原始320维独立高斯rollout伪装成一个32维z存入当前replay。

## 3. 参数优先级、当前值、处理建议

| 项目 | 当前实际设置 / 来源 | 影响与下一步 |
|---|---|---|
| 训练覆盖与训练量 | Apple L1；313决策/58actor updates，调通用 | 极高。主训练改为全部5任务均衡采样，先固定L1；L0检查能力保持，L2明确为等级迁移。初筛5000决策/arm，有改善再延长至10000–20000；不是收敛保证。 |
| 噪声表示与部署 | 32维重复H10，b=1；method/DSRL；训练随机、评估确定性 | 极高。先做上述未训练/采样对照，再决定调整；不把zero noise当base。 |
| 成本σ_c | 0.2×0.0111924m=2.2385mm | 高。0.1/0.2/0.3来自method；对应当前约定约1.12/2.24/3.36mm。先用标定数据离线统计非零修正、成本接近0/1的比例，再选主值。经验action gain不是实测最大位移。σ_c不是actor高斯标准差。 |
| 预算d | 单回合Jc的一半，1.03443 | 极高。在5任务L1训练分布上重新标定。d=ρ×E[Jc_base+CBF]；初筛ρ=0.5、0.75，后者是建议的较宽松对照，不是论文默认。暂不启动0.25强约束。 |
| λ更新 | λ0=.01，eta=.01，窗口10回合；从warmup即更新 | 中高。保留数值作起点，建议warmup结束后才更新；记录Jc/d、λ、λQc、actor梯度贡献。只有出现震荡/约束始终不生效才扫eta。自动λ不能替代合理d。 |
| 奖励与成本时间尺度 | 每控制步−1直到成功；K内奖励求和、成本均值；决策级γ=γc=.999 | 高，但首轮固定。d用每回合折扣成本和，不是单步均值或干预百分比。改变reward尺度必须同步考虑α、λ；当前不添加碰撞奖励或稠密奖励。 |
| Replay/warmup | smoke容量1000、warmup256；预设pilot容量6000 | 中高。5000决策比较建议容量20000、warmup约1000并均衡任务；这属于新提案。所有replay必须有实际执行过的合法z。不要把warmup算成有效actor更新。 |
| UTD | 20critic updates/actor update；DSRL Libero起点 | 中高。首轮仍20；若出现过拟合、估值发散或算力瓶颈，再比较5。小replay、高UTD和10个critic的组合应监控，不预设是退化原因。 |
| 观测编码 | front/wrist frozen SigLIP全局均值、prompt原始token embedding均值、proprio、剩余时间，6153维 | 高潜在影响、尚无直接性能证据。先保持；若λ=0在5任务也学不好，再试保留空间信息的池化/投影或上下文化VLM特征。当前不是DSRL原论文的CNN输入。 |
| Critic集成 | reward取10个min，cost取10个max | 中高。遵循method第4节，是额外保守设计；不能说是完整照搬DSRL Table11的“no clipped double Q”。先记录ensemble分歧与MC return偏差，必要时单独做聚合消融。 |
| Actor/critic网络及LR | 3×128，batch256，actor1e−4，critic3e−4，tau=.005 | 暂时固定，来自DSRL Libero起点；没有证据优先扩大网络或扫LR。 |
| α与目标熵 | α0=.1、αLR1e−4为暂定；目标熵−16来自−dim(z)/2 | 暂时固定并记录熵、std、饱和率。这里dim(z)=32，与预算d无关。 |
| CBF参数 | gamma_cbf=.3，gripper radius5cm，margin1cm，经验scale.0111924m | 首轮固定旧CBF，以隔离学习贡献。原始Arm碰撞仍可能存在，不代表成本实现有误；main collision_weight保持0。改CBF需重标定d。 |
| 执行与环境 | H10/K5、flow10、20Hz、horizon300、settle10、现有MuJoCo/Arena | 固定。Stella的K8不是切换π0.5执行长度的理由。 |

来源与适用性：[DSRL原论文C.5及Table11](https://arxiv.org/html/2506.15799v2) 使用π0、单个目标任务、训练视觉CNN、H50/K20；我们的π0.5、多任务障碍环境、冻结特征、H10/K5并不相同。因此表中引用值只作为初始化方案。32维重复噪声有原文依据；确定性部署来自当前method稿，需与采样部署直接比较。

## 4. d、σ、λ如何统一

冻结CBF、K和成本定义后，用以下口径：

`c_t(sigma_c) = mean over actually executed controls of bounded correction cost`

`Jc_episode(sigma_c) = sum_t gamma_c**t * c_t(sigma_c)`

`d(sigma_c,rho) = rho * mean over balanced calibration episodes of Jc_episode(sigma_c)`

`lambda <- max(0, lambda + eta_lambda * (moving_mean(Jc_episode) - d))`

建议标定集合：L1、五任务、init0–4、两个repeat seeds，共50回合，来自训练池，不使用40–49选择σ或d；成功和失败的有效回合都纳入。各任务同时报告Jc，先用等权总体预算维持单λ方法，不悄悄改成每任务多λ。若任务间成本极不均衡，再讨论按任务归一化，这是方法变化。

σ候选可在同批轨迹离线重算，不需分别再跑50回合。每个σ必须有自己的d；不得改变σ后沿用旧的1.03443。一次标定用于所有训练分支，训练中不要为了追分而滚动重设d。

## 5. 最小实验组合与推进顺序

1. **方法定义/配置接线**：有效成本、超参数传递、λ=0真正禁用dual、噪声采样策略、训练/评估划分。建立新版本，保存旧实验。
2. **可并行的短工作**：50回合成本标定与噪声部署诊断。它们回答成本单位和能力保持的问题，不重新要求baseline复现90%。
3. **三个训练分支并行**：相同5任务L1、初始网络seed7、相同episode schedule、预算定义、warmup、5000决策。A: noiseRL+CBF、λ固定0；B:完整自动λ、ρ=.5；C:完整自动λ、ρ=.75。A不是冻结π0.5+CBF，它是“训练噪声策略但不惩罚干预”的必要消融。
4. **小检查与统一150评估**：2k决策做训练曲线/开发回合检查，5k统一5×3×10=150；保留L0/1/2与每任务分项。先不每隔少量步都跑450回合。主要看safeSR与SR，并列CC、成功回合的干预、失败率/超时/步数，不以cost最低选模型。
5. **根据结果分流**：A也明显退化→优先噪声部署、表示、reward critic和训练量；A能维持/提升而B/C下降→重点约束、d、cost critic；B/C出现可重复改善→延长训练并补至少2个训练seed（建议13、23），再做最必要的with/without CBF消融。没有趋势不盲目启动大网格。

5000/10000/20000、warmup1000、容量20000、ρ=.75和训练seed13/23均是本次建议，不是已执行或来自原论文的最优值。优胜设置须用多个训练seed确认，不能把相同250/150回合当作独立训练重复。

## 6. 评估与记录的固定事项

- 主验证仍为init40–49，5任务×3等级×10=150/arm，固定配对seed、K5、checkpoint标识和软件环境。重复选参使它成为validation，不能称未触碰的最终test。
- 训练init0–39，先L1全5任务。若之后加入L0/L2训练，明确登记curriculum与比例，不能继续把L2称未见等级。
- 原始π0.5和CBF对照若协议/硬件/状态一致可复用；改变CBF执行则重新跑匹配control。更改学习成本但不改动作执行，只需重算相关成本记录。
- GPU按用户偏好不固定兼容型号；记录每次真实GPU。关键模型对照在同一个评估allocation上跑，避免把小分差直接归因于训练。训练与推理断点、实际actor/critic更新数、task覆盖、噪声分布、λ/α、cost分位数和QP失败均留档。
- intervention-only保持不变；原始Arena CC和safeSR是外部评价，不能因为训练没用collision就不报告碰撞。
- 当前不将ModeA、collision cost扩展、DetAug、新模拟器或Stella新配置作为主训练前置任务。

## 7. 可追溯文件

- 方法稿：用户提供的 `cbf_dsrl_method.pdf`（v3，2026-11-19）。
- 参数来源：`reports/rss-pilot-20261123/parameter-audit.json`（启动前快照，测量状态需以上文更新）。
- 训练：`runs/rss-dsrl-smoke-20261123-004/{config.json,budget.json,training/episode-00008.json}`。
- 评估：`runs/rss-smoke-checkpoint-eval-20261126-003/{comparison.json,report.md,parent-result-validation.json}`。
- 实验日志：`experiments/logbook/2026-11-26-rss-smoke-checkpoint-eval/log.md`。
- 评估计划：`config/plans/rss-static-routine150-evaluation.json`。
- 代码：`src/cbf_dsrl/{runner.py,learner.py,env.py,server.py}`、`src/cbf_static/filter.py`。
- 本次数值与源文件hash：`evidence.json`。


Update after user decisions: the new fixed-sigma and fixed-lambda-C protocol supersedes the earlier proposed settings. See [implementation and decisions](../method-implementation-20261129/README.md). This does not overwrite the historical observations above.
