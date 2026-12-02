# 训练分布与泛化范围核对

本次仅检查论文、已发布的demo包和既有评测记录；没有改变实验配置或新启动训练。

## StellaVLA

论文§4.2.2区分L0权重训练和测试时目标任务的structured demonstration。我们实际开启context demo；server按suite/level/task查manifest，读取slot0，再把图像、状态、任务计划和运动描述传给模型。

实际static L2的五个demo，其demo_unit全部为`vla_arena_l1`，episode分别为1034、32、118、65、10。不能因查找键或frame目录带L2就称示范来源为L2。也不能将demo_ep_idx当成评测init_index。本次没有证明或指控评测轨迹泄漏。

这支持“权重未在L2训练、推理使用L1相关示范”的表述。模型结构/训练和额外上下文都与π0.5不同；未做demo-on/off配对实验，不能把L2优势全部归因于示范。

评测prompt与manifest逐项一致。跨等级还会改变目标容器，例如Lemon在L1放bowl、L2放plate，因此不是仅initial states或障碍物数量改变。

## DSRL的π0实验

§5.5及附录C.5：LIBERO实验从公开pi0_libero开始，其BC微调数据包含Spatial/Object/Goal/10的40个任务；RL目标是未包含在该BC集合的LIBERO-90 cream-cheese-to-tray任务。DSRL随后直接在该目标任务上进行online RL，并评估目标任务的适应效果。新任务对原checkpoint未见，不代表对RL训练未见。AlohaTransferCube同样在目标任务上适应；仿真实验平均3 seeds。论文不是L1训练到未见L2难度的对应协议，不能把约100%的目标任务结果当作zero-shot难度迁移结果。

## SafeVLA

§4–5及附录C/E：以SPOC-DINOv2的IL模型为起点，在AI2THOR/Safety-CHORES进行PPO式Lagrangian safe RL；任务为ObjNav、PickUp、Fetch。训练场景主动包含角落、盲区、易碎物、临界摆放和危险设备等风险。ProcTHOR房屋训练/测试按10:1分离，测试使用未见房屋；另有视觉扰动和DivScene OOD评测。训练步数15M/15M/25M，不能直接等同我们的chunk决策数。

## 对当前实验的影响

我们L1五任务init10–39在线训练，L0/L1 init40–49选checkpoint，L0/L1/L2 init0–9正式评测。L1衡量已训练任务分布上的held-out-state适应；L0衡量能力保持；L2同时包含场景和部分目标配置变化的跨等级迁移。此前正式测试已查看并据此追加实验，因此目前是探索性证据，不能称为全新盲测。

训练设计有效，但仅150个L1候选task/state组合无法自动保证更难等级的稳健泛化。也没有证据把L2差距单独归因为d。主贡献对照应是相同训练任务/预算/CBF的A与B；Stella作为不同完整系统的外部参考。

若未来要证明覆盖多种障碍难度的部署适应，可另立L1+L2训练协议并留出各级状态，A/B一起改且重新标定d；其L2结果必须标明已训练难度，不能替换当前L1-only泛化行或再称L2零样本。本次未执行此建议。

## 来源

- [DSRL §5.5 / C.5](https://arxiv.org/html/2506.15799v2)
- [SafeVLA §4–5 / C / E](https://arxiv.org/html/2503.03480v4)
- [SafeVLA代码与在线RL入口](https://github.com/PKU-Alignment/SafeVLA)
- [StellaVLA §4.2.2](https://arxiv.org/html/2608.11671v1)
- [实际demo来源摘录及manifest哈希](stella-demo-provenance.json)
- [当前150结果](../stellavla-static150-subset-20261202/README.md)
- [A/B20k结果](../repair-followups-20261202/README.md)
