from publication import *
a=build_report().replace("## 六格结果","""**主要判断**　将完整 GT-D 用于种子并保留预测地形，可得 V0 0.79112，较原始 +17.89554 pp。再换地形只多 +0.19358 pp。V15 完整换种子得到 +10.60184 pp，再换地形多 +0.17464 pp。地形会改变重叠图，但对最终 PQ 的净影响远小于种子。

按指定路径，T10_fg 的 TP 均值从 274.78 升至 302.75，同时 bgFP 从 67.47 增至 202.78，其他 FP 从 54.53 增至 118.88。前景内修正 D 可能把仍维持高 D 的背景残片孤立成标记。这一图景与计数相容，尚未逐种子追踪。T10_fg 在八来源 V0 全降，V15 全升。T10_all 相对 T10_fg 的 +28.08 pp 仅是先换前景后再换背景的条件效应。

以原始 T00 为起点，仅理想删除已经成形的零重叠背景 FP，V0 PQ 由 0.61217 到 0.71029，约 +9.81 pp。基于历史逐卷匹配，以分母排除零重叠预测的诊断值见 diagnostic_bg.csv。不能把 +28.08 pp 归给原始 bgFP，也不能据此推断仅改背景就能达到该值。缺少先单独替换背景的独立对照。

## 六格结果""").replace("核心区按实例统计。", """H-16 的核心均值偏低，但核心 D 过门率 97.76%，不是整体塌缩。按 20 档汇总，三组核心区的概率分布都呈一个主要峰。H-16 的小实例峰值通过率为 83.93%，HM-16 为 75.24%。同六来源大实例分别为 99.78% 与 99.39%。边界谷偏浅与小实例峰偏低可以并存。HM-16 的对照只用于描述，不能仅据此归因于监督来源。

核心区按实例统计。""")
a+='\n\n真核心为单个连通域时，过门后分裂成多个连通域的比例\n\n'+md(post('core_fragmentation'))
a+='\n\nMossy 有 430 个无效区候选体素。保留无效区预测 D 时，T10_all 的 V0 下降 0.836 pp，八来源相应下降 0.104 pp。T01_all 的 V0 在 Mossy 下降 0.180 pp，Pyra val01 无变化。其余来源无受影响支持体素。上表仍按锁定协议计算。\n'
a+='\n\n额外纯删除诊断\n\n'+md(post('diagnostic_bg'))
tmp=W/'D_ANATOMY_REPORT.tmp'
with tmp.open('x') as f:f.write(a)
os.link(tmp,W/'D_ANATOMY_REPORT.md')
files=['D_ANATOMY_REPORT.md']+[p.name for p in W.glob('*.csv') if not p.name.startswith(('me2-','roi_me2-'))]+[p.name for p in W.glob('*.py')]
with open('sha256.txt','x') as f:
 for p in sorted(files):f.write(hashlib.sha256(Path(p).read_bytes()).hexdigest()+'  '+p+'\n')
print(len(files),len(a))

