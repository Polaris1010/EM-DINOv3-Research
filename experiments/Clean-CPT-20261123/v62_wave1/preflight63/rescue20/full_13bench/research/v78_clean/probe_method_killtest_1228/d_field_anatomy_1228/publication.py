from audit import *
def md(a):
 def fmt(x):
  if pd.isna(x):return 'NA'
  if isinstance(x,float):return f'{x:.5f}'
  return str(x)
 return '\n'.join(['|'+'|'.join(map(str,a.columns))+'|','|'+'|'.join(['---']*len(a.columns))+'|']+['|'+'|'.join(map(fmt,i))+'|' for i in a.itertuples(index=False,name=None)])
def build_report():
 m=post('macro8').set_index(['view','mode']).loc[[(v,k) for v in ['V0','V15'] for k in ['T00','T10_fg','T10_all','T01_fg','T01_all','T11']]].reset_index()
 a=post('contributions_pp');u=post('errors_macro')
 r=post('roi_sensitivity');q=post('core_modes')
 means=a.groupby('view').mean(numeric_only=True).reset_index()
 pos=a.groupby('view').agg({x:lambda z:int((z>0).sum()) for x in ['background','foreground','terrain','background_terrain','interaction','total']}).reset_index()
 d=means.set_index('view')
 assert abs(d.loc['V0','total']-18.08912)<1e-4 and abs(d.loc['V15','total']-10.77648)<1e-4
 core=post('core_hist_macro')
 txt=f"""# H-16 距离场反事实拆解

官方内部验证 11 例，8 来源等权。Pyra 四个内部块先平均。H-16、HM-16、PH-16 为固定权重历史概率，纯 CPU，无训练或外部评测。六格干预只针对 H-16。

## 主要发现

V0 的前景种子项 {d.loc['V0','foreground']:+.3f} pp，背景种子项 {d.loc['V0','background']:+.3f} pp，前景地形项 {d.loc['V0','terrain']:+.3f} pp。背景地形项和种子×地形交互同样影响总差，不能把前三项归一化成因果份额。

## 六格结果

{md(m)}

bgFP、merge、split、TP、FP、FN 为来源等权的卷计数均值。bgFP 为有效区与全部 GT 无重叠的预测。merge、split 分别为重叠图中度数大于 1 的预测和 GT 数。shared 为与其他 GT 共用至少一个过滤后标记的独立 GT 占比。V15 仅删除体积 <15M nm³ 的预测，先按原网格全体积过滤再用有效域计分。无 GT 删除。V0 不作最终体积删除。

## 各项对 PQ 的影响（pp）

{md(means)}

{md(a)}

正向来源数，分母 8：

{md(pos)}

foreground = T10_fg−T00，background = T10_all−T10_fg，terrain = T01_fg−T00，background_terrain = T01_all−T01_fg，interaction = T11−T10_all−T01_all+T00。五项逐来源相加得到 total = T11−T00。前景种子变化包括补种、拆桥及去除冗余种子。背景变化可影响前景连通和分水岭，不能全部解释成独立 bgFP 删除。

## D 误差

{md(u[['model','region','sources','N','meanGT','meanD','MAE','Bias','passD','passBCD','p10','p50','p90']])}

D 为无量纲逐实例距离，非 nm。Bias = 预测−目标。BG 按各模型本身 B>0.5 且 GT=0 取有效体素，模型间背景集合并不相同。Touch 为六邻域异正 ID 面两侧去重体素，GT-D=0。Core 为 GT-D>0.5。passD 为严格 D>0.25，passBCD 还需 B>0.85 且 C<0.50，尚未过滤种子。分位数先逐卷计算，再按来源平均。N 为原始计数。Small 和 Large 为逐实例峰值，按有效体积 <15M nm³ 分小实例，仅六来源有小实例；另见 size_common_sources.csv。分区间可重叠。

{md(q)}

核心区按实例统计。gateZero 是所有核心体素均未过门，low 是实例核心中位数 ≤0.25。multipleLocalPeaks 是过门区域至少两个 26 邻域局部极大平台，可能包括噪声。fragmented 限真核心连通者，统计过门后分成多个连通域的比例。twoHistPeaks 为 20 档幅值直方图恰有两个局部峰的比例，受样本数量与离散化影响。空间多峰不等于概率分布双峰，单个 checkpoint 不能验证时间振荡。

## 回执与复核

复用 O00、O01 的逐卷原值。T00 的 bgFP 取 R9；O01 未存 bgFP，T11 使用同一解码补计，PQ 与 TP/FP/FN、共享标记率、拆合数全部对齐。GT-D 沿用原标签函数，在原生网格逐实例计算 EDT、异 ID 界面归零、按实例归一化并量化至 12 位。仅前景替换严格按 GT>0。种子过滤为 20 体素，26 连通，地形为负 D，分水岭 6 连通。T00 与两条 T01 标记哈希逐卷一致，T10_all 与 T11 同样一致。有效域一对一匹配为 IoU≥0.50。

以下表格为保留无效区预测 D 相对原 all 口径的额外核验差值，涉及 Mossy 和 Pyra val01，未改主表。

{md(r)}
"""
 return txt

