from release import *
from review import log
pyr=per_pyra()
u=effects_table();s=numbers();compare()
t1,t1b,t1c,t2=[tab(P/(n+'.csv')) for n in ('table1','table1b','table1c','table2')]
status()
for p in ('ME2_11_COMPLETE','TEM_COMPLETE','MB1_ALL7_COMPLETE'):print(p,(X/p).exists())
rows=load(Q/'per_case.csv')
def extra():
 def get(d,m,v):
  return {(r['seed'],r['case']):r for r in rows if r['arm']==m and r['view']==v and r['dataset']==d}
 r=[]
 for d in ['ME2-10','MB-1-3D6','Pyra']:
  a=get(d,'IB',views[0]); b=get(d,'IB',views[1])
  for k in sorted(set(k for n,k in a)):
   for key in ['PQ','mSA','Dice','merge_FN','split_FN','bgFP','fragment_FP','TP','FP','FN']:
    deltas=[b[n,k][key]-a[n,k][key] for n in [20261015,20261016,20261017]]
    r.append(dict(dataset=d,case=k,stat=key,mean=mean(deltas),sd=stdev(deltas),seed15=deltas[0],seed16=deltas[1],seed17=deltas[2]))
 write(P/'fig2_event_stats.csv',r)
 ss=[]
 for e in ['IB R7-R0','IB-H R7-V0','IB-PIB R7-V0','ZIB-IB R7-V0','interaction']:
  for base,extended in [('ME2-10','ME2-11'),('MB-1-3D6','MB-1-All7')]:
   for metric in main:
    select=lambda d:{x['seed']:x[metric] for x in ef if x['dataset']==d and x['effect']==e}
    a,b=select(base),select(extended)
    v=[100*(b[x]-a[x]) for x in a]
    ss.append(dict(effect=e,base=base,extended=extended,metric=metric,added_pp=mean(v),sd=stdev(v)))
 write(Q/'denominator_changes.csv',ss)
extra()
# Coverage is determined by required keys, never by performance.
apg=one(native[3],'ME2-11').get('PQ') is not None
claims=[]
for t in u:
 claims.append(dict(claim='paired PQ points '+t['Dataset'],evidence='metrics/paired_effects.csv',comparison=t,seed='15/16/17',denominator=t['Dataset'],scope='fixed protocol, same-case contrast, no independence of seeds'))
for r in po:
 claims.append(dict(claim='mean PQ, mSA, Dice',evidence='metrics/per_case.csv + tem/per_image.csv via metrics/per_seed.csv',comparison=[r['arm'],r['dataset'],r['view']],seed='15/16/17' if r['seeds']==3 else 'single',denominator=[r['coverage'],r['target']],scope='descriptive; exposure not excluded. Missing not zero'))
write(P/'claim_evidence.csv',claims)
(P/'captions_en.md').write_text("""**Figure 1.** Frozen feature transfer and marker assignment. The residual includes the gate. Training penalizes excessive distance responses at labeled contacts and selected hard background locations, and low responses in three-dimensional instance cores. R7 shares identities across eligible bridges while keeping the strong-marker coordinates fixed.

**Figure 2.** Fixed downstream seed 16, with one candidate near the median complete target volume per prespecified event. Glycolytic muscle shows an instance recovered after a split. No complete recovery met the rule in C. elegans. Pyra shows a reference object. Beta shows a lost match with merged coverage. Annotation colors identify the largest local overlap. A darker tone indicates an additional piece assigned to the same reference. Gray indicates no local overlap. Scale bars are physical. Cases illustrate events, not effect sizes. Restricted imagery is retained internally.

**Figure 3.** Recall stratified by physical GT volume and precision by predicted volume for IB. Small objects fall below the historical 15 million nm³ threshold after its spacing-dependent conversion. Pooled ratios use summed counts, and macro ratios average volumes with a defined denominator. Error bars give sample SD across three downstream seeds. Undefined precision is shown as a gap.
""")
(P/'limitations_en.md').write_text((X/'fairness/FAIRNESS.md').read_text().split('## Limitations')[-1].strip()+' Historical native results without retained partitions support receipt-level comparisons only. '+'See the APG resource audit for the scope of reference agreement. '+('The APG result has no independent whole-volume Pyra reference.' if apg else 'APG coverage is incomplete on ME2, precluding a full comparison.')+'\n')
(P/'results_en.md').write_text(f"""IB with R7 achieved mean full-volume PQ of {pm(one('IB','ME2-11'),'PQ')} across eleven MitoEM volumes. The eight-source average was {pm(one('IB','ME2-8'),'PQ')}. On Pyra alone, IB scored 0.3339 and the archived AIS result was 0.3871. ZIB yielded higher mean PQ on ME2-11 but remained an extension.

Relative to R0, R7 changed IB PQ by {effect('ME2-11','IB R7-R0')} percentage points on ME2-11, with gains in three of eight sources. The positive interaction ({effect('ME2-11','interaction')} points) largely reflected declining H performance. Mean split-associated misses decreased from 158.3 to 114.0, while merge-associated misses increased from 280.0 to 436.3 per seed. These categories can overlap.

On the six three-dimensional MB-1 volumes, IB improved from 0.4959 to 0.5214 with R7. Its two-dimensional readout reached 0.5976 across 100 TEM images, below APG at 0.6122. The supplementary seven-unit mean was 0.5323. Final volume filtering raised six-volume PQ but removed all matches to the 113 small ground-truth instances in each seed.
""")
active=read(X/'archive/R14.json')
log('S5','Do both weighting schemes preserve the expected denominator?','Independent arithmetic and R14 integer evidence','metrics/per_case.csv audit/second_recompute.csv audit/missing.csv','Volume weights favor repeated sources','On ME2-8 AIS exceeds IB despite weaker 11-volume PQ','Independent calculation by source and volume. Native 2D and 3D explicitly separated in recount.','Only complete tracks reported.', 'PASS' if apg else 'PARTIAL')
log('S6','Which mechanistic changes survive aggregation?','IB R0 paired with R7; H and PIB controls','paper/table1.csv paper/table2.csv paper/fig2_event_stats.csv paper/claim_evidence.csv','Prior exposure and native methods differ','Merge-associated failures increase and H declines','IB R7 gains limited on ME2, larger on MB1.','No claim of universal superiority.')
JX=tab(J/'key_counts.csv')
txt=f"""# R15 固定协议复评

**主方法保留 IB + R7-V0。** ME2-11 按卷 PQ 为 0.5784，八来源为 0.5611。Pyra 单卷 0.3339，低于 AIS 的历史 0.3871。MB-1 六卷 0.5214，TEM-100 0.5976，跨维 All7 0.5323。ZIB 作为预先披露的扩展，不据外评分数重新选型。

**进度**　{JX[-1]['verified']}/3480 视图。{('APG 覆盖完整，等价性等级见资源报告。' if apg else 'APG 的 Pyra 缺失，相关 ME2-11 与 ME2-8 均为 NA，不能声称在完整 ME2 击败 APG。')} 原始回执 421 条校验通过，R14 的 192 个输入、576 个视图及四锚点已复核。本地隔离提交 {active['commit']}。本轮无推送。

## 1　分母与完整方法
{markdown(JX)}

自有模型为下游三种子的均值 ± 样本标准差。原生基线为单一权重。缺少历史实例图的三种 3D 原生基线按回执核验，仅作描述性对照。ME2 按卷与按来源等权分列，Beta 三卷、Mossy 两卷先在来源内平均。分母变化见 metrics/denominator_changes.csv。

{markdown(t1)}

{markdown(t1c)}

## 2　MB-1 独立二维与七项
{markdown(t1b)}

六卷含 salivary gland。TEM 每图一票，不拼成体积。七项为六个三维值与一项二维均值的等权合成。仅混合 PQ、mSA、Dice。V15 不应用于二维或七项。覆盖列为已完成与应有的种子单元数。

## 3　配对效应
{markdown(u)}

表中差值为百分点。ME2-11 的正交互主要来自 H 退化。IB 仅在 3/8 来源改善，不能把交互解读为普遍协同。相同来源逐种子明细见 metrics/paired_effects.csv。

{markdown(t2)}

## 4　尺度与结构错误
{markdown(s)}

小目标按历史物理阈值以真实 spacing 换算，召回的分母是 GT，精度的分母是预测。宏平均只计算有定义的组并给出组数。多碎片和多 GT 覆盖可能同时出现，不能相加当作独立漏检。R7 在 ME2-10 的合并型漏检增加，MB-1 六卷的碎片型漏检和背景误检减少。V15 在 MB-1 的 113 个小实例上逐种子召回均为零，保留为尺度损伤对照。

## 5　Pyra 整卷
{markdown(pyr)}

## 6　边界与文件
本次为已曝光数据的固定协议复评。R12 的 R6 未通过，R7 来自探索。R13 主方案只通过 2/5 项。下游种子不等于独立预训练或不同采集。数据与方法风险见 fairness/FAIRNESS.md、exposure_matrix.csv。原生处理与上下文不同，不宣称严格零样本或相同计算预算。两份 APG 小卷对照不能证明完整 Pyra 逐体素一致。资源和等价性见 resources/apg_recovery.md。论文表、主张证据和预设示例在 paper/。含受限影像的 Fig. 2 只留本地。
"""
(X/'REPORT.md').write_text(txt)
