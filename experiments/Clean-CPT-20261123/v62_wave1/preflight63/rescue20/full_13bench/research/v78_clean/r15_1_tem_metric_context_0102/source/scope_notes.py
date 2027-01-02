from core import *
p=Path('f4/errata_proposed.md')
if '## 发布包核验' not in p.read_text():
 with p.open('a') as f:
  f.write("""
## 发布包核验
 
从 v24576012 metadata.zip 的 evaluation/reference_metrics.py 复核。第 44–76 行定义有效域前景 IoU，116–234 行的实例函数提供多种匹配策略。235 行起的 mitoem2_evaluation_metrics 默认最大总 IoU 指派，对应源码说明中的 6652028ddac518ab01718c5c058f27238458fa96。以原有整数交叠替代体素遍历，保留原指派代码。自有 612 个和 APG 历史 16 个视图共 628 个，TP 与本地一致。分开报告语义 IoU、SA50、替换指派后的实例准确率和 PQ，未将此诊断当论文复现。
 
其余 51 项回执见 native_recovered.csv，无法切换指派规则。以 MitoNet ZS 为例，ME2 八来源前景 IoU 为 54.108%，实例 SA50 为 20.301%，原论文两项为 76.0% 和 27.2%。FT 相应为 43.372% 和 15.102%，论文为 83.1% 和 44.7%。项目平均按每来源内部等卷、再等来源。Beta 三卷 ZS 原始回执的预测计数非零但 IoU 都为零，保留原值并标记待核。原生掩码已不可用，不能凭此确定失败原因。36 项本地指标并列只用于核查方法差异。
""")
p=Path('f1/train_contract.md')
if 'stage_hashes.csv' not in p.read_text():
 with p.open('a') as f:f.write('\n对同一批 32 张图另用零值与常数哨兵填充的上游 batch 检查替换逻辑。输出输入张量和各尺度标签相同。stage_hashes.csv 分列原始图、缩放后、CNN 与 VFM 重排张量的摘要。历史 CEM 分支本身没有独立的几何增强开关。\n')
p=Path('f3/metric_contract.csv');x=tab(p)
x[5]['protocol']='TEM threshold, max-sum vs max-cardinality vs greedy, epsilon and split4 sensitivity. Local wheel AP=TP/(TP+FP+FN), publication revision unknown. TEM has no ignore/crowd, edge or size exclusion. Original IDs preserved; 4-connected split is a partition change.'
write(p,x)
print('OK')

