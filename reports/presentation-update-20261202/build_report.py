from pathlib import Path
import csv, json, hashlib, statistics, datetime
import sys

ROOT=Path('/storage/scratch1/1/gliu386/VLA_Startup')
OUT=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/tmp/presentation-update-20261202')
OUT.mkdir(exist_ok=True,parents=True)
sources={}
def read(p):
    p=Path(p); p=p if p.is_absolute() else ROOT/p
    data=p.read_bytes(); sources[str(p)]=hashlib.sha256(data).hexdigest()
    return json.loads(data)
def mean(xs): return statistics.mean(xs)
def table(head,rows):
    return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])+'\n'
def fmt(x,n=2): return '—' if x is None else f'{x:.{n}f}'
def pct(x): return fmt(100*x)
def csvout(name, rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

registry=list(csv.DictReader((ROOT/'reports/method-comparison-20261201/comparison.csv').open()))
formal=[]; runs=[]
for r in registry:
    source=Path(r['source']); root=ROOT/source.parent.parent
    doc=read(source); rows=doc['rows']; cfg=read(root/'config.json'); ds=cfg['dsrl']; le=ds['learner']
    assert len(rows)==150
    assert len({(x['level'],x['task_id'],x['init_index'],x['repeat']) for x in rows})==150
    assert {int(x['init_index']) for x in rows}==set(range(10))
    assert all(bool(x['safe_SR'])==(bool(x['success']) and x['CC']==0) for x in rows)
    sel=read(root/'selection.json').get('selected',{}) if (root/'selection.json').exists() else {}
    if not sel:
        fallback={'Repair-B-s030':(5000,5058),'Repair-A':(5000,5022),'B-noCBF':(5000,5012)}
        if r['variant'] in fallback: sel=dict(zip(['milestone','actual_train_decisions'],fallback[r['variant']]))
    learned=r['variant'] not in ('raw150','baseline')
    ln=le.get('layer_norm',False)
    actorln=le.get('actor_layer_norm',ln); criticln=le.get('critic_layer_norm',ln)
    lam=le.get('lambda_mode','auto')
    lamtext=('自动，初值0.01' if lam=='auto' else ('0（关闭更新）' if lam=='off' else str(le['initial_lambda']))) if learned else '—'
    ident=('H' if r['eval_gpu']=='H200' else 'U')+str(1+sum(x['eval_gpu']==r['eval_gpu'] for x in runs)).zfill(2)
    rr={**r,'id':ident,'sigma':ds.get('sigma_action') if learned else None,'lambda':lamtext,
        'actor_LN':actorln if learned else None,'critic_LN':criticln if learned else None,
        'TD':('mean/mean' if le.get('cost_target_reduction')=='mean' else 'min/max') if learned else '—',
        'budget_decisions':ds.get('train_decisions') if learned else None,
        'selected_milestone':sel.get('milestone'),'selected_actual_decisions':sel.get('actual_train_decisions'),
        'checkpoint_sha256':sel.get('sha256',''),'applied':r['applied_CBF'].lower() in ('true','1','yes'),
        'config_path':str((source.parent.parent/'config.json'))}
    runs.append(rr)
    for level in [0,1,2,'all']:
        sub=rows if level=='all' else [x for x in rows if int(x['level'])==level]
        assert len(sub)==(150 if level=='all' else 50)
        q={k:rr[k] for k in ['id','variant','eval_gpu','train_gpu','sigma','lambda','actor_LN','critic_LN','TD','budget_decisions','selected_milestone','selected_actual_decisions']}
        q.update(level=level,episodes=len(sub),successes=sum(bool(x['success']) for x in sub),safe_successes=sum(bool(x['safe_SR']) for x in sub),SR_pct=100*mean(x['success'] for x in sub),safe_SR_pct=100*mean(x['safe_SR'] for x in sub),common_IC=mean(x['common_discounted_intervention_cost'] for x in sub) if rr['applied'] else None,mean_Arena_CC=mean(x['CC'] for x in sub),intervention_frequency_pct=100*mean(x['intervention_frequency'] for x in sub) if rr['applied'] else None,native_IC=mean(x['discounted_intervention_cost'] for x in sub) if rr['applied'] else None,job_ids=r['job_ids'],wandb_url=r['wandb_url'],source=r['source'])
        formal.append(q)
    overall=formal[-1]
    assert abs(overall['SR_pct']-float(r['overall_SR_pct']))<1e-7
assert len(runs)==23 and sum(r['eval_gpu']=='H200' for r in runs)==15
csvout('formal150-results.csv',formal)
def metric(r,l): return next(x for x in formal if x['id']==r['id'] and x['level']==l)
def triple(r,k,n=2): return ' / '.join(fmt(metric(r,l)[k],n) for l in range(3))
def find(v,gpu='H200'): return next(r for r in runs if r['variant']==v and r['eval_gpu']==gpu)
def metadata(group):
    return table(['编号 / 配置','σ训练','λ','LN：actor / critic','TD：reward / cost','训练预算 → 选中决策里程碑','训练GPU'],[
        [r['id']+' '+r['variant'],fmt(r['sigma'],1),r['lambda'],('有' if r['actor_LN'] else '无')+' / '+('有' if r['critic_LN'] else '无') if r['actor_LN'] is not None else '—',r['TD'],str(r['budget_decisions'])+' → '+str(r['selected_milestone']) if r['budget_decisions'] else '无新增RL',r['train_gpu']] for r in group])
def metrics(group):
    return table(['编号','SR%：L0 / L1 / L2','Safe SR%：L0 / L1 / L2','IC↓：L0 / L1 / L2','Arena CC↓：L0 / L1 / L2','总体 SR / Safe SR%'],[
        [r['id'],triple(r,'SR_pct'),triple(r,'safe_SR_pct'),triple(r,'common_IC',3),triple(r,'mean_Arena_CC',2),fmt(metric(r,'all')['SR_pct'])+' / '+fmt(metric(r,'all')['safe_SR_pct'])] for r in group])

stella=[]
summary=read('runs/stellavla-common-20261123-002/summary.json')
for suite,label in [('safety_static_obstacles','Static750 K5'),('safety_dynamic_obstacles','Dynamic750 K5')]:
    for level in [0,1,2,'all']:
        cells=[v for k,v in summary['by_cell'].items() if k.startswith(suite+':') and (level=='all' or f':L{level}:' in k)]
        n=sum(x['n'] for x in cells)
        stella.append(dict(experiment=label,gpu='H100',K=5,level=level,episodes=n,SR_pct=100*sum(x['SR']*x['n'] for x in cells)/n,safe_SR_pct=100*sum(x['safe_SR']*x['n'] for x in cells)/n,mean_Arena_CC=sum(x['mean_CC']*x['n'] for x in cells)/n,IC=None,status='完整',source='runs/stellavla-common-20261123-002/summary.json'))
subset=read('reports/stellavla-static150-subset-20261202/episodes.json')
assert len(subset)==150
for l in [0,1,2,'all']:
    rows=[x for x in subset if l=='all' or x['level']==l]
    stella.append(dict(experiment='Static150：从750固定提取',gpu='H100',K=5,level=l,episodes=len(rows),SR_pct=100*mean(x['success'] for x in rows),safe_SR_pct=100*mean(x['safe_success'] for x in rows),mean_Arena_CC=mean(x['CC'] for x in rows),IC=None,status='完整子集；非独立重跑',source='reports/stellavla-static150-subset-20261202/episodes.json'))
k8rows=[]
for p in (ROOT/'runs/stellavla-static-k8-20261128-001/results').glob('*:L1:*/episode.json'):
    k8rows.append(read(p))
assert len(k8rows)==250 and all(x['complete'] for x in k8rows)
stella.append(dict(experiment='Static K8：仅L1完整',gpu='H200',K=8,level=1,episodes=250,SR_pct=100*mean(x['success'] for x in k8rows),safe_SR_pct=100*mean(x['safe_success'] for x in k8rows),mean_Arena_CC=mean(x['CC'] for x in k8rows),IC=None,status='L1完整；整套失败',source='runs/stellavla-static-k8-20261128-001/results'))
csvout('stella-results.csv',stella)

md=[]
def add(s): md.append(s.strip()+'\n')
add(r'''# CBF-DSRL 实验汇报：20k训练后的任务、安全与干预表现

日期：2026-12-02；结果截点：18:10 EST。项目：CBF-DSRL / RSS。状态：阶段性完成，单训练seed的探索性结果。

**当前主要结果：H200上修复后的B（σ=0.3、自动λ、critic LN、20k决策）总体SR为79.33%，Safe SR为77.33%；π0.5+CBF分别为68.00%和65.33%。L2仍有明显差距，不能据此宣称已经解决跨难度泛化或证明OOD减少。**

本文件按汇报需要，先给方法与数据划分，再给完整结果。覆盖本轮RSS讨论涉及的15组H200正式150回合评测、8组UCR正式评测、全部Stella主评测/完整分片、历史baseline诊断和4000回合stuck研究。校准、开发集评测、启动smoke和失败重试不重复计为新的正式方法组。

## 1. 方法：σ、d、λ分别控制什么

### 1.1 先clip，再做CBF；σ决定干预cost的尺度

对每个控制步的平移指令（XYZ三维）定义：

$$
u_t^{nom}=\mathrm{clip}(a_t^{raw},-1,1),\qquad
u_t^{safe}=\arg\min_{u\in\mathcal{U}_{\mathrm{CBF}}(s_t),\;-1\leq u\leq1}\|u-u_t^{nom}\|_2^2.
$$

$$
\Delta u_t=u_t^{safe}-u_t^{nom},\qquad
c_t^{(\sigma)}=1-\exp\left(-\frac{\|\Delta u_t\|_2^2}{\sigma^2}\right)\in[0,1].
$$

- mode B实际执行安全动作；cost只计CBF在合法nominal action之上的额外修改。普通clipping另行记录，不混入避障干预cost。
- σ是**归一化平移动作修正量的尺度**，不是actor探索噪声的标准差，也不是米。三维L2范数等于σ时cost≈0.632；σ较小，同一修正的惩罚更大且更易饱和。
- 本轮σ取0.2、0.3、0.5；没有按每个任务重新拟合σ。CBF控制器的动作到米映射另有经验标定，不能与σ混为一谈。
- 当前CBF是基于障碍几何、末端/夹爪球近似与线性化离散barrier的硬约束QP，含动作box约束；不是完整机械臂、手指和被抓物的碰撞保证。固定barrier系数0.3、夹爪半径0.05m、安全margin 0.01m。所有当前CBF对照共用这个过滤器。

一次noise decision生成10个动作位置，执行前K=5个控制步，再观察和决策。对实际执行的K_j步：

$$
\bar c_j^{(\sigma)}=\frac1{K_j}\sum_{k=1}^{K_j}c_{j,k}^{(\sigma)},\qquad
J_c^{(\sigma)}(\tau)=\sum_{j=0}^{T(\tau)-1}\gamma_c^j\bar c_j^{(\sigma)},\quad\gamma_c=0.999.
$$

300控制步至多60个决策，因此真实有限时域cost return的上界约为58.26；单步cost有界不等于累计cost≤1。

### 1.2 d是标定后的回合cost预算

用冻结π0.5+同版CBF，在**五个L1任务、每任务init10–14、每状态两个固定seed**上采集50回合，计算：

$$
\widehat J_{base}^{(\sigma)}=\frac{1}{5}\sum_{q=1}^{5}\frac1{10}\sum_{i=1}^{10}J_{c,q,i}^{(\sigma)},\qquad
d_\sigma=0.5\widehat J_{base}^{(\sigma)}.
$$

这是希望平均折扣干预负担降至标定baseline的一半，**不是允许50%碰撞，也不是每个任务必须各降50%**。σ改变后，必须按新σ重新计算d；已有完整修正轨迹时可直接重算，不必每次重新跑模拟器。固定σ、CBF、任务分布、K和时域后，本轮d固定，不随训练或测试结果移动。
''')
budgetrows=[]
for s in ['020','030','050']:
    d=read(f'runs/rss-h200-repeat-20261201-B-s{s}/budget.json')
    budgetrows.append([fmt(d['sigma_action'],1),fmt(d['mean_discounted_cost'],6),fmt(d['budget'],6)])
add(table(['σ训练','H200标定平均 J_base','d = 0.5 × J_base'],budgetrows))
add(r'''修复后的σ=0.3分支沿用d=1.208255305998498；不是换LN后再按结果调d。固定λ与λ=0分支不启用dual约束，d不参与更新，配置文件中的占位值不能解释为另一种有效标定预算。

### 1.3 λ如何更新，以及它与SAC的关系

Actor在reward和干预之间取舍：

$$
L_\pi=\mathbb{E}\left[\alpha\log\pi_\theta(z\mid s)-\min_iQ_i^r(s,z)+\lambda\max_iQ_i^c(s,z)\right].
$$

自动版本采用非负投影的Lagrange dual更新：

$$
\lambda_{e+1}=\max\{0,\lambda_e+\eta_\lambda(\widehat J_{c,e}-d)\},\quad
\lambda_0=0.01,\quad\eta_\lambda=0.01,
$$

$$
\widehat J_{c,e}=\frac{1}{10}\sum_{m=0}^{9}J_{c,e-m}.
$$

其中 e 是合格训练回合的编号，每项 J 表示对应回合实际记录的折扣cost。成本高于d就增大惩罚，低于d就减小。warmup为1000个noise decisions；只有**开始于warmup结束之后**的回合进入窗口，跨过边界的回合不算。累计10个合格回合后，每完成一个新回合更新一次λ。使用实际rollout cost，不直接使用可能失真的critic预测。窗口混合五个任务，因此这是全局平均约束，不是五个独立约束。

分支对应：基准=冻结π0.5+CBF；A=训练noise policy但λ固定0且关闭dual；B=自动λ；C=固定λ。已完成的固定值有0.1、1、10；新修复版0.01在截点尚无完整结果。A仍有CBF和在线RL，并非原始π0.5。

## 2. RL到底在哪训练，50个initial states如何使用

### 2.1 在线交互流程

1. 加载冻结的官方`VLA-Arena/pi05-vla-arena-finetuned`，不更新其VLA权重；先前BC权重来源与本次在线RL是两件事。
2. 五个**static L1**任务轮转，每次从该任务init10–39随机有放回抽取一个初始状态；L2没有进入本轮训练。
3. 输入当前图像的冻结特征、指令特征、proprioception和剩余时域；noise actor输出一个32维有界随机向量，并沿10个动作位置重复，交给冻结flow模型生成action chunk。
4. 依次执行前5步，每步先clip再CBF，收集Arena任务reward和intervention-only cost；collision不进入训练cost。
5. 将一个chunk决策转移写入replay：状态、noise action、累计reward、平均cost、下一状态、终止标志。超时按有限时域terminal处理。
6. warmup后，每个收集到的noise decision做20次critic更新，再做1次actor和1次温度α更新；episode结束再按上一节规则更新λ。
7. 保存checkpoint；用开发集按预定规则选择，再对固定150测试状态评估一次。评估仍使用随机actor，但每回合固定seed；不是为了挑最高分而反复改seed。

**我们的RL阶段没有读取L1或L2 demonstration做模仿学习。** 训练数据来自有障碍物的L1在线交互，因此CBF干预cost可以非零。基础π0.5的L0示范微调已经发生在官方checkpoint训练阶段；不能把“base训练用了L0示范”理解成“我们的在线RL在无障碍L0训练”。

### 2.2 数据划分
''')
add(table(['用途','等级','每个task的init IDs','规模/作用'],[
['正式评估','L0、L1、L2','0–9','5×3×10=150；每任务每等级10回合，固定一个seed'],
['在线训练','仅L1','10–39','5×30=150个候选task/state组合；有放回抽取，不是150条示范'],
['d标定','仅L1','10–14','训练池子集，5×5×2=50；不使用正式测试状态'],
['开发/选checkpoint','L0、L1','40–49','5×2×10=100/候选；不使用L2选模型'],
['L2其余状态','L2','10–49','本轮方法训练和checkpoint选择均不用；Stella750曾完整评测']]))
add(r'''这些ID属于各自task/level的`.pruned_init`文件，不是跨等级完全相同的物理场景，也不是demonstration编号。该划分只约束我们新学的noise policy；官方base模型示范与这些初始状态是否重叠没有完整映射，不能称为基础VLA从未见过的状态。

5k训练的候选checkpoint为2500/5000决策；20k为5000/10000/15000/20000。选择顺序：开发集Safe SR更高 → SR更高 → Arena CC更低 → intervention更低 → 相同则更早checkpoint。20k actor+critic LN版本最终选中15k，因此“训练预算20k”不等于“用20k权重出表”。20k critic-only B/A由已有修复5k训练状态继续训练；actor+critic LN的20k分支是另起训练，不能称所有行均从零训练20k。

5000指**noise decisions**，不是5000回合或5000梯度更新。一个失败长回合最多60个决策；旧B σ=0.3的5000预算实际约130回合，任务/状态覆盖有限。训练到20k增加的是在线交互量和随后的更新量。

L0用于观察原有能力保持，L1是已训练任务分布的留出状态，L2是跨等级迁移。L2还会改变部分目标容器，不只是障碍物更多。
''')
add(table(['任务对象','L0目标','L1目标（RL训练）','L2目标（不训练）'],[
['Apple','plate','bowl','bowl'],['Lemon','bowl','bowl','plate'],['Mango','bowl','桌子中心的mango → bowl','bowl'],['Onion','plate','bowl','bowl'],['Tomato','plate','bowl','bowl']]))
add(r'''共同训练参数：actor与每个critic均为3层128宽ReLU MLP；10个reward critic与10个cost critic；batch256；replay容量20k；actor LR=1e-4、critic LR=3e-4、温度LR=1e-4；α初值0.1、target entropy=-16；Polyak τ=0.005；γ=γc=0.999；训练seed=7。LN放在线性层与ReLU之间，eps=1e-6；不是给最后的Q强行限幅。

本轮学习协议借鉴DSRL的冻结基础策略与noise-space RL，但特征、约束和部分learner实现是本项目的选择，并非原版逐项复刻。[实现说明](../critic-target-debug-20261202/implementation-note.md)；[训练分布与DSRL/SafeVLA对照](../training-generalization-audit-20261202/README.md)。

## 3. 指标口径：所有表必须先这样读

- **SR**：完成任务的回合比例，越高越好。
- **Safe SR**：任务成功且该回合Arena累计cost `CC=0` 的比例，越高越好。它只按Arena记录的碰撞/违规口径判断，不是硬件安全证明。
- **IC**：回合折扣干预cost `J_c` 的均值，越低表示对该CBF修正的依赖越小。当前正式表统一按 **σ_report=0.5** 从每条轨迹计算，训练σ仍单独列出。不能直接拿表中统一IC与σ=0.3的d比较。
- **Arena CC**：Arena原生累计碰撞/违规cost的每回合均值，越低越好；不是IC，也不是碰撞回合百分比。没有归一化成0–1。
- 不挂CBF的raw、B-noCBF和Stella：IC写“—”，不把未使用CBF解释为安全能力更强或干预优化到0。保存的shadow QP量也不当作实际执行干预。
- 三元组始终按 **L0 / L1 / L2**。当前150协议每级50回合，总体是150回合平均；每级增加一个成功即+2个百分点。所有展示值经四舍五入，CSV保留原始精度。

## 4. H200：全部15组已完成的当前150协议

测试均为static obstacles，init0–9；K=5，最多300控制步，10步settling；Arena `babe582`，MuJoCo3.5.0 / robosuite1.5.1；H200评测。每行150/150完整，W&B和job索引见第10节。

### 4.1 原实现及其消融：H01–H10

`min/max`表示reward TD target取10个target critic的最小值、cost取最大值；该版存在已确认的bootstrap放大问题，保留作为历史结果，不与修复版混为同一算法。
''')
h=[r for r in runs if r['eval_gpu']=='H200'];u=[r for r in runs if r['eval_gpu']!='H200']
add(metadata(h[:10]));add(metrics(h[:10]))
add('H10 B-noCBF使用H05的同一个已选checkpoint，只移除推理时CBF，没有重新训练。其L0逐回合结果和steps与H05完全一致；L1/L2总共少成功9回合。这个消融是旧5k模型的结果，不代表修复后20k B移除CBF后的效果。')
add('### 4.2 Critic修复后的结果：H11–H15\n\n修复版reward/cost TD均取ensemble mean；actor目标仍使用reward min / cost max。H11–H13、H15仅critic加LN；H14两者都加。')
add(metadata(h[10:]));add(metrics(h[10:]))
add('### 4.3 最适合在汇报中强调的对照')
focus=[find(v) for v in ['raw150','baseline','Repair-A','Repair-B-s030','Repair20k-A','Repair20k-B','Repair20k-B-actorLN']]
add(table(['配置','总体SR%','总体Safe SR%','总体IC↓','总体Arena CC↓','平均干预步频%↓'],[[r['id']+' '+r['variant'],fmt(metric(r,'all')['SR_pct']),fmt(metric(r,'all')['safe_SR_pct']),fmt(metric(r,'all')['common_IC'],3),fmt(metric(r,'all')['mean_Arena_CC']),fmt(metric(r,'all')['intervention_frequency_pct'])] for r in focus]))
base=metric(find('baseline'),'all');b=metric(find('Repair20k-B'),'all');a=metric(find('Repair20k-A'),'all')
add(f'''- 修复B20k相对π0.5+CBF：SR **+{b['SR_pct']-base['SR_pct']:.2f}个百分点**，Safe SR **+{b['safe_SR_pct']-base['safe_SR_pct']:.2f}个百分点**，统一IC下降 **{100*(1-b['common_IC']/base['common_IC']):.1f}%**。
- 同样修复、同样20k预算，B相对λ=0的A：SR **+{b['SR_pct']-a['SR_pct']:.2f}个百分点**，Safe SR **+{b['safe_SR_pct']-a['safe_SR_pct']:.2f}个百分点**，IC下降 **{100*(1-b['common_IC']/a['common_IC']):.1f}%**。这是比“和冻结baseline比较”更直接的干预目标消融。
- 延长训练同时改善A和B；不能把相对冻结baseline的全部提升都归因于Lagrangian约束。
- 当前B20k的平均干预步频为8.48%，baseline为8.40%；**cost下降不等于干预次数/频率也下降**。相对A20k的10.99%有所降低，但相对冻结baseline尚未观察到频率降低。
- 两个B20k版本总体SR相同，但Safe SR、L2和干预代价不同；因此不能仅据总体SR说actor LN更好。
- 以上是单训练seed的阶段性证据。初始状态/seed已固定，但正式结果已多次查看并据此追加实验，属于探索性评测；尚未建立独立重复训练的误差范围。''')

add('## 5. UCR：8组完整评测，以及跨GPU差异\n\nUCR实际硬件是 **NVIDIA RTX 6000 Ada 48GB**，不是RTX A6000。以下全在该卡评测；A、C λ=1/10的训练此前在PACE A100完成，其余B/C0.1在UCR训练。版本均为原实现、无actor/critic LN、min/max TD，预算5k。')
add(metadata(u));add(metrics(u))
add('### 5.1 同一名义配方，在不同执行平台上的结果')
paired=[]
for v in ['raw150','A','B-s020','B-s030','B-s050','C-l010','C-l100']:
    x=find(v);y=find(v,'RTX 6000 Ada')
    paired.append([v,triple(x,'SR_pct'),triple(y,'SR_pct'),fmt(metric(x,'all')['SR_pct']),fmt(metric(y,'all')['SR_pct']),fmt(metric(x,'all')['SR_pct']-metric(y,'all')['SR_pct']),str(x['selected_milestone'])+' / '+str(y['selected_milestone']) if v!='raw150' else '同一基础权重'])
add(table(['配置','H200 SR% L0/L1/L2','UCR SR% L0/L1/L2','H200总SR%','UCR总SR%','H200−UCR (pp)','选中里程碑 H/U'],paired))
add(r'''这些记录说明：**名义配置相同，在不同硬件/运行环境上独立训练和评测，实测结果可能差很多**。它们不足以证明差异全部由GPU计算造成。

- 原始π0.5权重相同，H200总SR64%、UCR66%；L0为78%与84%。这两组没有学习到不同noise policy，仍包含数值、渲染、库/运行环境的差异。
- 学习组重新训练后，权重、交互轨迹和开发集选中的里程碑也可能不同。例：σ=0.5在H200选5k，在UCR选2.5k；固定λ=1同样选到了不同里程碑。不能叫“把完全相同的policy只换了一张卡”。
- UCR记录导出的B预算与上表H200数值一致；没有证据把这里的分数差归因于不同d数值。校准来源、runtime和checkpoint的完整记录保留在各run配置中。
- 早期官方50回合测试A100为82%、H200为86%，仅差两个成功；持续JAX RNG流会因早期动作/结束步数差异而改变后续噪声序列。这是可能的传播路径，不是已经隔离的GPU根因。

正式汇报建议使用“跨平台复现差异”这一表述，主方法对照统一用H200。要量化纯GPU效应，需要固定checkpoint、输入/显式噪声、软件栈，先逐动作重放，再做配对闭环测试。[原始复现分析](../baseline-confidence-20261128.md)。

## 6. StellaVLA：所有主评测及750→150子集

### 6.1 配置与完整结果

Stella不是在π0.5上学习noise policy。所用公开checkpoint为 `StellarEdge/StellaVLA` 中Arena的 `steps_30000_pytorch_model.pt`；code `e5634b31`，HF revision `46d0cf69`。本地评测开启官方context demonstrations；模型原生输出H=8动作，K5测试每次执行前5步，K8执行全部8步。没有CBF，也没有本方法的σ/d/λ或附加SAC actor/critic LN，故这些参数均为N/A。

750表示每等级5任务×50状态，共三个等级；150子集仅保留各任务各等级init0–9、repeat0。**子集已核对任务、seed、场景文件与当前方法150协议匹配；它仍是旧H100运行的子集，不是H200复测，也不是750之外新增150个独立样本。**
''')
add(table(['实验','GPU / K','等级','回合数','SR%','Safe SR%','IC','Arena CC↓'],[[x['experiment'],x['gpu']+' / '+str(x['K']),('合计' if x['level']=='all' else 'L'+str(x['level'])),x['episodes'],fmt(x['SR_pct']),fmt(x['safe_SR_pct']),'—',fmt(x['mean_Arena_CC'],3)] for x in stella]))
add(r'''K8整套作业已经失败，不是在排队：L0只有3/250、L2只有1/250完成，不能给出这两个等级或750总体分数。L1完整250回合：SR80%、Safe SR45.6%、CC12.604。相较K5的L1（78.8% / 50.4% / 9.180），任务SR略高但安全指标更差；同时GPU由H100换成H200，不能单独归因于K。

完整static/dynamic使用H100；K8完整L1使用H200。Stella无CBF的高任务完成率不能等同于高安全完成率：150子集L2 SR76%，但Safe SR只有28%。当前critic-only B20k的L2 SR56%，任务泛化仍有差距；需要同时看该行Safe SR和Arena CC，而不是只按任务SR排名。

### 6.2 Stella怎么训练，有没有L2 demonstrations？

论文将训练和推理时上下文分开：以Qwen3-VL-4B-Instruct为基础，使用连续动作头和动作回归，并配合空间/运动相关语言监督；Arena权重训练使用L0。推理时通过结构化示范提供任务计划、图像以及2D/3D运动信息，不在测试现场做我们的这种online RL。[StellaVLA论文§4.2.2](https://arxiv.org/html/2608.11671v1)。

**就我们实际跑的static L2五个任务而言，没有读取来源为L2的示范；实际读取的是L1来源的相关示范。** server按suite/level/task查manifest并取slot0；虽然检索键/帧目录包含L2，五条记录的`demo_unit`均为`vla_arena_l1`，`demo_ep_idx`依次为1034、32、118、65、10。这些是示范编号，不能当成评测初始状态ID。该结论限定于已核对的static五任务，不外推成整个发布包不存在任何L2内容。

因此应描述为“L0权重训练 + 推理使用L1相关任务示范，在L2评测”，而不是“它没有任何任务相关信息也能泛化”。我们没有额外提供这种context demo，也没有完成Stella demo-on/off消融；不能把它的L2优势单独归因于示范。模型容量、预训练、任务表达和动作头也不同。

[demo来源逐条记录及manifest哈希](../training-generalization-audit-20261202/stella-demo-provenance.json)；[750/动态实验日志](../../experiments/logbook/2026-11-23-stellavla-full/log.md)；[K8失败与完整L1日志](../../experiments/logbook/2026-11-28-stellavla-static-k8/log.md)；[150子集校验](../stellavla-static150-subset-20261202/README.md)。这些早期Stella作业未启用W&B，原始episode和JSON仍保存。

## 7. 更早的H200完成测试：不同协议，单独展示

这些结果为历史诊断，不能并入第4节当前150均值；早期官方协议反复使用state0，旧method使用init40–49和旧cost定义。没有启用W&B的行保留日志链接，不补造run链接。
''')
add(table(['H200历史测试','评估协议','L0 SR / Safe SR%','L1 SR / Safe SR%','L2 SR / Safe SR%','IC','Arena CC','来源'],[
['官方native loop','5任务×state0重复10次=50','86 / 86','—','—','—','L0=0','[日志](../../experiments/logbook/2026-11-23-rss-official-default-reference/log.md)'],
['旧loop在H200复测','相同官方50协议','86 / 86','—','—','—','L0=0','[日志](../../experiments/logbook/2026-11-23-pi05-repeatability/log.md)'],
['原始π0.5全L0','5×50=250','78 / 78','—','—','—','L0=0','[日志](../../experiments/logbook/2026-11-23-rss-expanded-baseline/log.md)']]))
add('native loop指本地运行官方实现流程，不是把checkpoint提交到线上leaderboard。上两组H200的50个成功结果和steps逐项相同。另有K1/K5小型配对诊断（每种K各L0/L1各15回合），两者SR均为80%/66.67%；硬件不在本表重新断言，详见[原始记录](../../experiments/logbook/2026-11-23-rss-dsrl-pilot/log.md)。')
legacy=read('reports/method-comparison-20261201/legacy-smoke-comparison.json')
oldrows=[]
for k,label in [('base_raw','旧raw'),('base_cbf','旧base+CBF'),('learned_cbf','旧313决策policy+CBF')]:
    x=legacy['arms'][k]; by=x['by_level']
    oldrows.append([label,' / '.join(pct(by[str(l)]['SR']) for l in range(3)),' / '.join(pct(by[str(l)]['safe_SR']) for l in range(3)),'—' if k=='base_raw' else ' / '.join(fmt(by[str(l)]['discounted_intervention_cost'],3) for l in range(3)),' / '.join(fmt(by[str(l)]['CC']) for l in range(3)),pct(x['SR'])+' / '+pct(x['safe_SR'])])
add('### 7.1 11月26日的三组配对150评估\n\n同一H200，job16192201；每组150，init40–49。旧policy仅Apple L1训练8回合/313决策，无LN。σ=0.0022384843米（当时约对应动作尺度0.2），使用旧raw-reference干预定义和当时自动λ试运行；不是当前五任务训练/clip-first算法。以下IC为**旧原生cost**，不可与第4节统一σ_report=0.5的IC横向比较。')
add(table(['旧版本','SR% L0/L1/L2','Safe SR% L0/L1/L2','旧IC L0/L1/L2','Arena CC L0/L1/L2','总体SR / Safe SR%'],oldrows))
add('[旧配对完整记录](../method-comparison-20261201/legacy-smoke-comparison.json)。旧raw分支记录的shadow QP不影响执行，因此表中IC仍写“—”。')

add(r'''## 8. Stuck诊断：为什么不把它作为核心hypothesis

这是更早的 **A100-80GB** 独立诊断（不是H200/当前150训练实验），job15488898；11月13日完成4000/4000回合。每个有效condition×level为5任务×50状态×2次=500回合。C0=原始策略；C1=只约束按末端到目标线段挑选的单个障碍；C2=约束全部障碍。L0没有相关障碍，C0/C2用作一致性对照。

严格stuck定义：**回合超时**，且最后3秒（20Hz下60步）末端位置均在该窗口均值周围3cm以内，同时gripper各qpos变化范围≤0.005m。成功后的静止不算stuck。`filter-associated stuck`还要求该窗口里超过一半控制步的干预量>0.005m；这只是关联标签。
''')
stuck=list(csv.DictReader((ROOT/'reports/cbf-single-gpu-20261111-001/full/macro-average.csv').open()))
add(table(['等级','条件','n','SR%','Safe SR%','stuck%','safe-stuck%','未stuck但超时%','平均Arena CC'],[['L'+x['level'],x['condition'],x['episodes_observed'],pct(float(x['success'])),pct(float(x['safe_success'])),pct(float(x['stuck'])),pct(float(x['safe_stuck'])),pct(float(x['wandering_timeout'])),fmt(float(x['CC']))] for x in stuck]))
add(r'''配对检查“原始策略成功，但加过滤器后变成stuck”：L1 C1/C2分别只有1/500=0.2%；L2 C1为1/500=0.2%，C2为0/500；L0为0。C1和C2是不同处理组，不把同一场景的重复统计当成独立证据。

**汇报结论：本场景和上述定义下，严格stuck发生率低，且过滤后新增stuck很少，不适合支撑‘频繁stuck是主要失效机制’的核心叙事。** 因而本轮hypothesis不纳入stuck。另一方面，很多失败属于仍在移动的超时（过滤组L1约29.4%、L2约54.6–54.8%）；不能把低stuck率解释成没有无效运动、没有策略/过滤器冲突，或没有OOD。

干预幅度、干预频率与成功/安全指标可以直接量化policy-filter agreement。**steps更多或stuck更少都不是OOD度量**；若论文要保留“OOD减少”的因果说法，仍需状态/视觉特征分布与参考数据的专门证据。目前可以将它作为待验证解释，不能写成已证明结果。

[4000回合完整报告](../cbf-single-gpu-20261111-001/full/README.md)；[逐回合CSV](../cbf-single-gpu-20261111-001/full/episodes.csv)；[配对分析](../cbf-single-gpu-20261111-001/full/paired-summary.csv)。此研究早于当前cost设计，不能用来替代新版B的机制消融。

## 9. 重要debug：critic爆炸及修复

### 9.1 问题不是先改d就能解决

原版用cost ensemble最大值做TD bootstrap，每次更新把当前偏高的成员继续当目标；reward端取最小值有相反方向的偏差。高UTD下，这种反馈可以放大值估计误差。我们用固定replay、固定actor的max-versus-mean对照观察到强烈bootstrap放大，因此有证据把它列为主要数值问题；不是仅凭分数不好猜测d有问题。

cost Q对应有限时域折扣return，最多约58.26，并随剩余时域缩短。出现远大于该范围的cost估计显然需要检查。**这个上界不适用于包含entropy项的soft reward Q**；不能要求所有critic都小于58，也不能通过硬裁Q值就宣称修复了算法。

### 9.2 实际修复

1. Critic每个hidden layer加入独立LayerNorm；默认actor不加，另设actor LN消融。
2. Reward/cost TD target改用10个target critic的平均值；actor优化仍使用reward min / cost max。cost target不加entropy项。
3. 对照实际Monte Carlo return、终止状态Q、剩余时域上界、梯度有限性和ensemble分歧；而不是只看loss变小。

$$
y_r=r+\gamma(1-\mathrm{done})\left[\frac{1}{10}\sum_{i=1}^{10}\bar Q_i^r(s',z')-\alpha\log\pi(z'|s')\right],
$$

$$
y_c=\bar c+\gamma_c(1-\mathrm{done})\frac{1}{10}\sum_{i=1}^{10}\bar Q_i^c(s',z').
$$

固定replay的reward-terminal Q误差诊断：无LN/min约634.65，无LN/mean约43.89，critic LN/min约31.67，critic LN/mean约14.22。它支持数值修复方向，但不是四组在线训练成功率消融。单独给原算法加actor+critic LN的正式结果只有54% SR，低于旧B σ=0.3的60.67%，说明LN不是自动提升分数的开关。

修复B20k的10回合MC探针中，初始cost Q约1.191，对应实际return约1.312，MAE约0.473；全replay诊断仍有22/20000条超过各自剩余时域上界。最终λ约1.746、最近窗口cost约1.430，仍高于d≈1.208。**数值尺度大幅恢复，但不能宣称已经完全价值校准或收敛到约束可行解。**

### 9.3 同期修复/排除的工程问题

- 成本与执行契约：先clip后QP，cost比较nominal与safe；基准与学习组共用实现。旧QP本来就有动作bounds，不能把此次变化泛称为“修复了一个原本无bounds的QP”。
- 参数接入：显式传入learner超参数并保存effective config，防止只改JSON而实际仍用类默认值。
- checkpoint恢复：推理checkpoint不含完整replay；最初debug误用于resume而失败，已改成完整训练存档并核对恢复计数/RNG。
- 渲染/CUDA问题：MuJoCo EGL原生SIGABRT和节点初始化失败归为基础设施错误，与critic NaN/算法发散分开记录；作业running不等于正在产生训练转移。
- 评估审计：核对seed、BDDL/init哈希、checkpoint哈希、投影动作与实际执行动作；L0同一policy有/无CBF做一致性控制。

[夜间debug与作业时间线](../overnight-20261202/README.md)；[20k跟进结果](../repair-followups-20261202/README.md)；[修复learner的精确实现说明](../critic-target-debug-20261202/implementation-note.md)。

## 10. 结果入口、W&B与追溯

下面的源文件是已经保存的逐回合快照，含完整配置、身份和指标；本文CSV由这些快照聚合，不从W&B图像估读。W&B负责曲线与在线浏览，本地JSON/CSV和GitHub负责可复核的结果表。
''')
add(table(['编号 / 配置','Job ID（可能含阶段或重试）','W&B','逐回合源记录 / 配置'],[[r['id']+' '+r['variant'],r['job_ids'],'[run]('+r['wandb_url']+')','[test.json](../../'+r['source']+') / [config](../../'+r['config_path']+')'] for r in runs]))
add(r'''Stella作业：static原数组16055990_0/1/2；dynamic原分片及重试16184037_4/5，最终聚合16184040；K8数组16297940仅L1分片完整。详见第6节日志，未启用W&B。旧H200三组配对job16192201、stuck job15488898也未启用W&B。

本次导出：

- [formal150-results.csv](formal150-results.csv)：23组×4行（L0/L1/L2/总计），包含SR、安全SR、统一/原生IC、Arena CC、干预频率、σ/λ/LN/TD、训练/评估GPU和checkpoint里程碑。
- [stella-results.csv](stella-results.csv)：750 static/dynamic、150固定子集、完整K8 L1。
- [provenance.json](provenance.json)：源文件SHA256、覆盖范围和聚合时间。
- [build_report.py](build_report.py)：仅依赖Python标准库的聚合与文档生成脚本，不调用GPU。
- [原有跨实验总表](../method-comparison-20261201/README.md)、[实验日志总索引](../../experiments/logbook/INDEX.md)。

截点未纳入：新修复C λ=0.01的完整训练/评估仍未产出，重试job16507607待调度；A100修复B job16494308仍在运行。未完成结果不填成0，也不混入完成表。

**目前可以支持的汇报主张**：在固定的本地Arena协议下，修复后的20k B同时改善相对冻结π0.5+CBF的任务成功、安全成功和平均干预幅度；相对同预算λ=0的A也显示更低干预负担。Stella的L2任务完成率仍更高，但安全完成率显著较低。跨seed稳健性、严格的GPU因果效应、对Stella示范上下文的独立消融，以及OOD机制仍未完成验证。
''')
(OUT/'README.md').write_text('\n'.join(md).replace('../critic-target-debug-20261202/implementation-note.md','https://github.com/mashiro222/VLA_Startup/blob/codex/critic-mean-target-debug/reports/critic-target-debug-20261202/implementation-note.md'))
for rel in ['reports/method-comparison-20261201/comparison.csv','reports/cbf-single-gpu-20261111-001/full/macro-average.csv','reports/cbf-single-gpu-20261111-001/full/paired-summary.csv','reports/training-generalization-audit-20261202/stella-demo-provenance.json','reports/overnight-20261202/README.md','reports/repair-followups-20261202/README.md']:
    p=ROOT/rel;sources[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
(OUT/'provenance.json').write_text(json.dumps({'generated_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'cutoff':'2026-12-02 18:10 America/New_York','H200_formal150_runs':15,'UCR_formal150_runs':8,'formal_rows':len(formal),'stella_rows':len(stella),'hardware_caveat':'UCR is RTX 6000 Ada; comparisons do not isolate pure GPU causality','sha256':sources},ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'output':str(OUT),'H200_runs':15,'UCR_runs':8,'formal_rows':len(formal),'stella_rows':len(stella),'md_lines':len((OUT/'README.md').read_text().splitlines())}))
