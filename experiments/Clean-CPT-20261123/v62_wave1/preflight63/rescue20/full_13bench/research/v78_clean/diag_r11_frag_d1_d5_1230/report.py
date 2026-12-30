from pathlib import Path
import pandas as pd, numpy as np,os
A=Path(__file__).resolve().parent
def read(n):return pd.read_csv(A/(n+'.csv'),float_precision='round_trip',low_memory=False)
def md(columns,rows):
 return '| '+' | '.join(columns)+' |\n|'+'|'.join(['---']*len(columns))+'|\n'+'\n'.join('| '+' | '.join(map(str,w))+' |' for w in rows)
def fmt(x):return f'{x:.4f}'
def pp(x):return f'{100*x:+.2f}'
def pct(x):return f'{100*x:.2f}%'
r=read('d1_d4_summary')
m=r[(r.task=='D4')&(r.subset=='all')].copy()
assert len(m)==6
by=read('d4_sources')
avg=m.groupby('view').mean(numeric_only=True)
v=avg.loc['V0'];c=avg.loc['C2b']
d6=read('d6_td_curve')
g=d6[d6.seed.eq('mean')].sort_values(['arm','t_D'])
assert len(g)==10
g5=read('d5_probe')
g5=g5[g5.source=='equal_available']
d4tab=[]
for view in ['V0','C2b']:
 for _,t in m[m.view.eq(view)].sort_values('seed').iterrows():
  d4tab.append([view,int(t.seed),fmt(t.PQ),fmt(t.PQ_oracle),pp(t.delta_PQ),fmt(t.mSA),fmt(t.mSA_oracle),pp(t.delta_mSA),int(t.affected),int(t.merged_markers)])
 t=avg.loc[view]
 d4tab.append([view,'均值',fmt(t.PQ),fmt(t.PQ_oracle),pp(t.delta_PQ),fmt(t.mSA),fmt(t.mSA_oracle),pp(t.delta_mSA),'—','—'])
go='GO' if v.delta_PQ>=.03 else 'NO-GO' if v.delta_PQ<.02 else '证据不足'
q=by.pivot(index='source',columns='view',values='delta_PQ')
w=read('d3_effects').set_index('source')
d3=r[(r.task=='D3') & (r.subset=='all')]
D2=r[(r.task=='D2') & (r.subset=='all')].sort_values('t')
def viewdelta(u):return pp(by[(by.source=='me2-mossy')&(by.view==u)].delta_PQ_loo.iloc[0])
text=f"""# R11 内部验证 · 碎片化与种子连通性

**裁决 {go}，仅建议检验轮廓门控的 D 迟滞连通。** IB 的同 GT 标记合并 Oracle 将八来源 V0 PQ 从 {fmt(v.PQ)} 提至 {fmt(v.PQ_oracle)}（{pp(v.delta_PQ)} pp），C2b 为 {pp(c.delta_PQ)} pp。去掉 Mossy 后分别为 {viewdelta('V0')} 和 {viewdelta('C2b')} pp。收益集中程度必须随总表一起解读。Oracle 已知实例身份，不能视为部署增益或所有解码方法的数学上限。

预设 V0 主判，C2b 交叉核验。D4 小于 2 pp 则 NO-GO，2 至不足 3 pp 保留，至少 3 pp 还需 D1/D2/D5 指向可验证的单一机制。这里只给研究立项判断，未启动 R12。建议在原 B/C 候选内用低 D 支持连接高 D 种子，保持前景和地形不变。最强简单对照为单阈值成种。若真实异 ID 共享标记反弹、跨来源 PQ 未优于该对照，或只在 Mossy 有效，应放弃通用性主张。该方案不增加网络参数，尚未测量额外 CPU 开销。

## D4 · 原协议下同 GT 种子合并

{md(['视图','seed','原 PQ','Oracle PQ','Δ pp','原 mSA','Oracle mSA','Δ pp','受影响 GT','合并掉的 ID'],d4tab)}

固定每个模型原 B/C/D 与有效域。种子 26 连通并删除小于 20 体素的组件。只统一有效范围内唯一归属同一正 GT 的多个标记编号，跨 GT 共享和未命中 GT 的标记保持原样。保留全部原标记体素，再用 −D 地形、B>0.50 支持域重跑六邻域分水岭。V0 按原流程逐 ID 六连通拆分，C2b 先删除小于 64 体素的候选再拆分，随后仅删除体积小于 15M nm³ 且平均 B 小于 0.80 的实例。因此统一标记并不强制跨背景断口连接。计数为每颗种子 11 卷池化，评分先平均 Pyra 四块，再八来源等权，最后三种子等权。

{md(['来源','ΔPQ V0 pp','ΔPQ C2b pp','IB−H 多标记率 pp','IB−H 有效拆分率 pp'],[[s[4:],pp(t.V0),pp(t.C2b),pp(w.loc[s].dmulti),pp(w.loc[s].dbulk)] for s,t in q.iterrows()])}

## D1 · 从哪一层开始断裂

V0 每个 GT 至少两个预测实例各自覆盖其有效体素的 10% 才记有效拆分。IB 共 832 个 GT×种子事件，359 个独立 GT，其中 201 个在三颗种子重复。GT 有效域内以 26 连通计数，同时追踪最大的两块各自实际存活标记的 D 最大点。

{md(['定义','B 先断','加 C 先断','加 D 先断','20 过滤先断','未定位'],[['任一多连通域',308,94,427,0,3],['两主块标记间的路径',173,79,572,0,8]])}

B、BC、BCD、过滤后至少两连通域分别有 308、377、824、824 例。先出现的微小孤岛不一定是两个主块的断点。主块路径中 572/832（68.75%）到 D 才断，8 例找不到两块各自的本地标记。删除整块不会把单个连通种子切开。计数和路径均限制在该 GT 内，真实标记编号按全卷生成。

**IB 相对 H 的新增**。按 10% 口径新增 504、消失 29，净增 475。504 次涉及 277 个独立 GT，372 次来自 Stem，匹配丢失 149、恢复 62。445 次 B/C 仍连通且单独 D>0.25 已分成不同岛，其中 134 次丢失匹配。对这些 445 次做同位置路径检查，换回 H 的 D 而保留 IB 的 B/C 有 436 次连通。31 次 B/C 与 D 均断，15 次前景支持路径已断，8 次仅联合条件断，1 次仅 B/C 断，4 次缺少本地种子。局部替换仅检查路径，未将其计为真实重评分。D 岛指固定阈值的超水平集分离，不等同于计算所有局部极大值。

对照 HN 的 seed 16/17，H→HN→IB 有效拆分为 129→411→251、112→546→289。加 Peak 后净减 160、257，但仍各新增 70、68 次。HN-15 整卷零预测，不能作为健康对照。证据更支持 HN 配方引入或加剧断裂、Peak 部分缓解，不能再分解背景项与接触项。未把所有 FP 当作碎片。详见 new_bulk_by_id.csv、transitions.csv、d1_gt_stages.csv。

## D2 · 真实标签天然多峰

使用 R10 原生网格逐 ID 三维体素 EDT、异 ID 接触清零、按实例最大值归一化、12 位打包再除以 4095 的 GT-D 缓存。严格大于给定阈值，按 26 连通计数。完整与截断分开，保留所有有效 ID。

{md(['GT-D 阈值','原始多种子 /3347','实例池化','八来源等权','过滤后 /3347'],[[x.t,int(x.raw_multi),pct(x.multi_rate),pct(x.source_macro),int(x.after20)] for _,x in D2.iterrows()])}

0.25 时，完整实例 39/1914，细长组 42/834，大体积组 41/837，分支代理组 64/693。细长按物理主轴长短比上四分位（≥4.831，12 例缺比值），体积按上四分位（≥145593600 nm³）。分支代理在 2 倍降采样的占用网格上提取 Lee 骨架，去除度数≥3 的节点及相邻点后至少三支，可能受各向异性和裁切影响。各组可重叠。

832 个拆分事件中仅 149 个的真实标签天然多峰，保留 ≥20 体素后为 140。新增 504 个中仅 40 个天然多峰。几何风险确实存在，解释不了多数新增断裂。

## D3 · 同一 GT 的全卷独立标记数

{md(['模型','seed','0','1','2','≥3','池化多标记率','八来源多标记率','八来源拆分率'],[[x.model,int(x.seed),int(x.z0),int(x.z1),int(x.z2),int(x.z3plus),pct(x.multi_rate),pct(x.source_macro),pct(x.bulk_macro)] for _,x in d3.sort_values(['model','seed']).iterrows()])}

H→IB 的多标记率池化 8.79%→11.70%，八来源等权 13.99%→13.16%（−0.82 pp）。有效拆分率等权 4.00%→7.54%（+3.54 pp）。逐来源绑定全部种子及 Pyra 块，在来源差可交换符号假设下穷举 256 种翻转，双侧描述性 p 分别 0.8125、0.015625。没有跨来源一致的多标记率升高证据。多标记与真正形成大碎片需要区分。

## D5 · 冻结特征与局部统计的留一来源探针

{md(['任务','模型','有效来源','样本','AUROC','AUPRC'],[[x.probe,x.model,int(x.sources),x.N,fmt(x.AUROC),fmt(x.AUPRC)] for _,x in g5.iterrows()])}

IB 三颗种子 V0。选取相邻预测盆地，要求各盆地过半体积属于主 GT、覆盖该 GT 至少 10%。六邻域面上同 GT 断口为正类，真实异 ID 接触为负类。断口是细颈代理，不保证为天然细颈。按同卷同种子的界面面积平方根与内部点物理距离做一对一匹配，两项比值至多 2。263 对、526 行。Sperm 无匹配正例，Pyra val04 无合格配对，保留 NA；全部 Pyra 绑定留出。Mossy 占 340 行，Macro 仅 4 行。类别各半，来源等权，样本重复不按独立实验计算。

旧实例级向量无法定位断口，旧相位窗口也未覆盖对应坐标。CPU 对两种冻结骨干提取同一原图归一化 144×144 局部窗口的第 23 层中心 token。D5a 用界面中心，D5b 在各盆地经 18×18 纯前景检查后取物理 EDT 深处的一个 16×16 token，比较余弦。BCD 用 3×7×7 的均值、标准差和极值，D5b 用两侧均值和绝对差。折内标准化及 L2 逻辑回归，未训练分割器。两类界面宽度中位数仍有 193 与 125 nm 的不平衡。限定宽度与距离差均在 25% 内，沿用原折外分数的 158 行、5 来源中，D5b 的 Clean/P0/BCD AUROC 为 0.489/0.557/0.627。不能据此主张领域预训练有叶片亲和优势。

## D6 · 仅改变成种 D 阈值

{md(['模型','阈值','PQ','mSA','Stem 小召回','bgFP','共享率'],[[x.arm,x.t_D,fmt(x.PQ),fmt(x.mSA),pct(x.StemRecall),f'{x.bgFP:.1f}',pct(x.shared)] for _,x in g.iterrows()])}

V0。PQ、mSA、共享率按八来源等权，Stem 小召回按每颗种子的 678 个 GT，bgFP 为 11 卷总数取三种子均值。阈值扫描只报告敏感性，不改锁定阈值。独立校验见 validation.log、anchor_hashes.csv、per_case.csv 和 d4_by_case.csv。
"""
(A/'REPORT.md').write_text(text,encoding='utf8')
