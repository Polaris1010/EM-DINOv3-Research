from show9 import *
def report():
 sections=['''# R9 固定半幅双种子复核
## 决策
优先保留固定半幅 H 和二维 D，追问 EM-CPT 的实例收益有多少来自背景误检减少。该接口可作下一次验证的参考，两种子不足以定型。外评单列，未用于裁决。
- 内部八来源 V0 PQ，H−PH +6.39 pp，HM−PHM +6.01 pp。两种子平均均为八来源同向，但单种子 H 在 Stem 15 和 Mossy 16 分别落后约 0.14、0.59 pp。对应 Dice 均约 +0.80 pp。
- H 相对 PH 每来源平均少 39.88 个零重叠 FP。固定匹配仅从 PQ 分母拿掉这些误检，差距缩至 +2.70 pp。HM 相对 PHM 少 28.45 个，差距缩至 +3.18 pp。此为分母敏感性，不能当因果中介比例。
- Mask 在 C0 上共享率下降 3.71 pp、Recall 提升 1.83 pp，同时 bgFP 增加 9.58，V0 PQ −0.29 pp，V15 +1.21 pp。P0 的 V0 Mask 效应跨种子翻转，交互也翻转。暂无稳定依据将 Mask 设为默认。
- H 较 C4 的最差种子 V0 略高，但两种子极差约 1.85 pp，C4 约 0.21 pp。H-15 的 V15 比 C4-15 低约 0.59 pp。半幅未证明比硬限幅更稳定。
- 唯一后续建议为新增独立配对种子复核 H 对 PH，固定读出和阈值，以原始 PQ 和同匹配免 bgFP 的 PQ 对照。若后者仍稳定保留接近全部差值，则背景控制主解释被削弱。未启动。
## 设计与完整性
内部 v24576012，Pyra 四个 val 先均值再与其余七来源等权。另报十一卷等权。小实例按有效体积 <15M nm³，仅有分母时平均。V0 不删最终实例，V15 同图按原体积规则删除。两者均使用同一批标记。概率阈值 B>0.85、C<0.50、D>0.25、支持 B>0.50，IoU≥0.5。
七组新训练各 10k，H-15 原样复用，原始 HEAD 与更早补丁包未独立核实，按 R8 实际源码和回执核对。各组 ME2/CEM 更新 7500/2500，Mask 仅对 CEM 直接距离项乘零。200/2k/6k/10k 核对配对与窗口，旧数据没有独立光度增强参数的完整明细，以输入标签哈希为准。历史原版仅作背景行，沿用 R8 对齐后的重评分，见 validation/background_only.csv。
## 八来源等权
origN/P/15/16 对应原 N0、P0、C0 seed 15、C0 seed 16。表中计数为宏平均，合并拆分按重叠统计，不能等同确定因果。''',show(8),'## 十一卷等权',show(11),'## 八来源 PQ 效应与留一来源分析',eff(),'''K、M 分别为保留和屏蔽二维 D。CPT 为同种子 C0−P0，Mask_C 和 Mask_P 为同骨干 M−K，I 为前者减后者。CPT_interface 为 CPT_K 减 C4−P4，mask_interface 为 Mask_C 减 M4−C4，仅 seed 15 有值，该行胜负与留一亦仅 seed 15。其余按两种子平均。没有三因素全析因证据。逐来源和各指标见 factorial/effects.csv。
## 动力学
三个区间表中为训练抽样的 Stage 2 有效 RMS 比值。''',dy(),'''每 13 步及检查点抽样，末段均值均低于中段，未见一致持续放大。Gate 可学习，不能据此排除投影补偿或瞬态峰值。原始梯度与投影见 training/gradients.csv 与 dynamics.csv。
## 小实例转移
每行同一批 894 个 GT。前序 BCD 指在 B/C 候选中 D 无通过者。seeded 表示尚有标记。失检查 M、得检查 K。终态按重叠连通图，many 为多对多，V15drop 指原成功预测被删除。''',pair(),'''487 个触边或不完整对象仅适用于观察到的有效域。407 个完整小实例的 Lost/Gained 与物理峰值、主轴比见下。''']
 sections.append(md('K 完整失/得 接触失/得 完整峰值中位nm失/得 完整长短轴比失/得',[[m]+['/'.join(d[m,c][a] for a in ['lost','gained']) for c in ('complete','contact')]+['/'.join(d[m,'full'][a+f] for a in ('Lost','Gained')) for f in ('peak','LS')] for d in [{(x['K'],x['scope']):x for x in rows(A/'small_profile.csv')}] for m,c in d if c=='full']))
 sections+=['''同一 GT 在各对照重复使用，不能相加视作独立样本。R8 小目标池化净得 44，六来源宏平均却下降 6.69 pp，Macro 仅 2 个目标，Stem 有 678 个。H-16 中 39 个 Lost 里 37 个仍有种子，多对多 17 个，合并候选 13 个。H-15 净得 66，方向相反。不能归结为普遍 D 门失效。完整实例峰值在 15 号种子的两种骨干上 Lost 较低，在 16 号种子上反转。充分分层后的样本有限，连续形态和分层样本数详见 attribution/morphology_quartiles.csv 和 strata.csv。
## 授权追加的外评
每组固定 10k、V0/V15，非盲、未调参。ME2-10 为同数据集官方测试来源，不含 Pyra test。MB-1 六个三维卷，含 salivary_gland，不含 TEM-100，存在训练来源暴露风险，不宣称严格零样本。按卷平均，与内部决策分离。''',extab(),'''逐卷记录见 external/per_case.csv。外评 H-15 lucchi_pp 首次日志计时异常，重试仅计入最终成功键。独立核验见 audit/balance.csv、checkpoints.csv 与 stage_reviews.jsonl。''']
 return '\n\n'.join(sections)+'\n'
if __name__=='__main__':print(report())
