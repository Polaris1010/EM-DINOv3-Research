# Wave 3、Metric-RoPE v2 与 FG1 收口审核 · 2026-12-20

本次归档覆盖五组 30k CPT、C01-aug 10k 对照、C10-v2 10k、T1c、两组 Joint 及 FG1 2k。七套正式评测、十组 D4 拆解均已完成。全为单种子结果。历史快照 [28_OVERNIGHT](28_OVERNIGHT.md) 中 C01/C11 只完成冒烟的状态已由本报告更新。未扩跑 100k。

## 给 Argon 的结论

- 相同 CEM 监督下，C01-aug 对 C00 的 ME2 Dice、PQ 分别提高 3.17、1.40 个百分点，MB-1 则下降 0.08、1.01 个百分点。五体制内部第一名 C11 在 MB-1 上落后于 C00。不同来源的表现差异应逐项报告。
- C10-v2 未达到放行线。10k 与旧 C10 30k 的预算不同，不能据此断定所有物理坐标方法都无效。没有启动延长训练。
- 2k FG1 对照中，C01-aug 未在两卷同时改善 Dice3D 或 PQ3D。Jiang25 的误检和小碎片增加最明显。历史 N2 在两卷等权 PQ3D 上最高，FG1 C00 在 Dice3D 上最高。
- MB-1 已多次用于诊断，本轮外部 ME2 成绩也已披露。下表用于比较，不能再把已用于选择的方法在这些数据上的表现称为独立盲测。

## 正式 2D 评分与既有公开权重实测

MB-1 为 2,595 张、七组等权，含 TEM-100。ME2 为 5,102 张、十卷等权，Han24 使用有效区，不含 Pyra。每列均为逐切片 2D 指标。MitoNet 3D 行在六个体积上运行 3D 推理，TEM-100 使用 2D。所有历史基线取自 [2026-12-02 汇总](../../frontier_baselines_20261202/frontier_summary.csv)，本次没有重跑这些模型。

| 模型 | 监督或推理 | MB-1 Dice | MB-1 PQ | ME2 Dice | ME2 PQ |
|---|---|---:|---:|---:|---:|
| MitoNet-v1 | 官方 2D | 0.7122 | 0.4666 | 0.5517 | 0.3429 |
| MitoNet-v1 | 官方 3D / TEM 2D | 0.7411 | 0.5463 | 0.4507 | 0.1613 |
| μSAM2 | AIS 2D | 0.5005 | 0.3377 | 0.8119 | 0.5619 |
| μSAM2 | APG 2D | 0.6565 | 0.4940 | 0.8065 | 0.6096 |
| C00 30k | CEM | 0.7493 | 0.5094 | 0.7323 | 0.4997 |
| C01-aug 30k | CEM | 0.7485 | 0.4993 | 0.7640 | 0.5137 |
| C10 30k | CEM | 0.7171 | 0.4732 | 0.6980 | 0.4629 |
| C11 30k | CEM | 0.7100 | 0.4533 | 0.7751 | 0.5078 |
| C10-v2 10k | CEM | 0.7317 | 0.4855 | 0.6908 | 0.4570 |
| C00 30k | Joint | 0.7172 | 0.4648 | 0.9215 | 0.6883 |
| C10 30k | Joint | 0.6729 | 0.4400 | 0.9196 | 0.6860 |

“直接推理”表示本项目没有为官方权重追加微调。[μSAM2 数据审计](../../mitoem2_indomain_vs_usam2/USAM2_DATASET_AUDIT.md) 确认公开配方使用 ME2 train/val，并与 MB-1 的 Lucchi 采集存在重叠。未核实发布权重逐图曝光。Joint 也使用 ME2 训练标注，故不能按跨数据集零样本解释。CEM-val 包含锁参图。HQ-5nm 无 GT，七组方孔均为 0。

[跨模型 CSV](rescue20/HISTORICAL_COMPARISON.csv) 包含 IoU、SQ/RQ、AP50/75、MAE。[完整四数据集表](rescue20/FULL_BENCHMARK_SUMMARY.md) 及 [各组结果目录](rescue20/bench/) 包含每个模型的 results 子表、锁参记录和权重哈希。CEM 仅用固定 175 张锁实例参数，Joint 再加入 Jiang25 的 100 张，两域 PQ 等权。语义阈值按原评估配置固定。无 spacing 的图像用原始 RoPE，MB-1 采用清单记录的 XY 间距。

## 诊断与公平性

1. [匹配 Head D 排行](w3_day/MATCHED_HEAD_D.md)及[逐卷结果](w3_day/matched_by_volume.csv)。Head D 固定 seed 20261014、batch 4、40k 更新，冻结骨干。C11 内部两卷 Dice 0.65248，但第 23 层 Patch 反相识别准确率达 97.5%，不能声称 GRL 已消除极性信息。
2. [T1c](rescue20/T1c_summary.csv) 在 Müller 将 C00 从 0.2030 提升到 0.8204，将增强组从 0.4055 提升到 0.8639。两个模型都误反转了 Kunduri，分别损失 21.61 与 31.92 个百分点。保留原始决策，不根据 GT 修正。
3. [Joint 13 卷](rescue20/Joint13_scores.csv) 每步 2 CEM + 2 ME2，Müller 在训练内，Jiang25 用于锁参。内部表按锁定的 0.55 计算，正式 benchmark 的语义分支按原固定阈值计算。实际入口为 [joint13.py](joint13.py) 与 [run13.sh](run13.sh)。rescue_joint.py 和 queue_joint.sh 是未运行的 12 卷草稿，不属于实测协议。
4. [门控轨迹](rescue20/gate_formal10000.csv)与[五卷结果](rescue20/matched/C10-v2_10000/eval/volumes.csv)。C10-v2 使用 12 nm 参考值，对有效间距比的自然对数作 ±ln2 截断，仅调制低频半段。MV 用真实 spacing，CEM 用单位缩放。第 200、2k、5k、10k 步 tanh(α) 依次为 −0.0000075、0.001667、−0.001202、−0.017321。五卷 Dice 0.73060，Kunduri 0.83225，[第 23 层 fg_gap](rescue20/matched/C10-v2_10000/eval/probe.csv) 为 0.22448。错误 spacing 余弦接近 1 与极小的门控幅度相容。
5. [D0/D4 对照](rescue20/FG1_comparison.csv)和[PQ3D 拆解](rescue20/PQ3D_DIAG.md)。两组新训练序列哈希一致，均为 2k。FG1 C00 与 C01-aug 两卷 Dice3D 为 0.88575 / 0.87049，PQ3D 为 0.39975 / 0.35409。Jiang25 的 FP 从 787 增至 1124，其中不足 1000 体素的 FP 从 194 增至 335。Merge/Split 以任意正重叠计数。历史脚本内部沿用 N2 架构标签，新实验实际骨干由 BC_ARM 指定，见 [训练入口](bc_train20.py)。

## 可复核材料

在仓库根目录运行 `python experiments/Clean-CPT-20261123/v62_wave1/preflight63/rescue20/audit_closeout.py`，可离线验证 22 行宏平均、样本总数、锁参记录、配对采样与 D4 分解。提交包含 [Wave 2](w2_b/)、[Wave 3](w3_day/) 和 [收口实验](rescue20/) 的文本记录。trace.json 从 rank 0 提取第 1 步及每 100 步记录。FG1 steps 按每 1000 步拆分，保留全部更新。服务器原始权重、图像、缓存、完整日志与预测体不进入 Git。脚本按原服务器布局归档，训练入口依赖已有数据和环境，审核时只需运行离线校验。
