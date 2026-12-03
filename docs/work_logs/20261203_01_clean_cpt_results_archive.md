# Clean-CPT 实验进度与指标归档

快照时间为 2026 年 12 月 3 日 19:15–19:20（香港时间）。本轮对照服务器完成回执、逐组指标和 GPU 进程后，将报告、汇总 CSV 与复现代码归档至评审分支。各目录内运行中的报告是当前快照。

| 项目 | 核实状态 | 后续 |
| --- | --- | --- |
| Wave B 联合主表 | 七条训练臂和冻结特征 RAG 对照均完成。BoundaryFlow 在 MB-1 与 ME2 十卷的 PQ 为 0.5421 和 0.7143。 | 主表已齐。 |
| Wave B CEM-only | BoundaryFlow 与 Clean-C1 LoRA 都已完成训练，Pyra 已分别评分 56/500 和 81/500。 | 继续原队列，按当前耗时约 1–1.5 小时。 |
| Batch × Steps | 八组训练与全量评分均结束，含 Pyra 和 80k 组的 40k 中点，服务器校验通过。 | 完整报告、逐组逐卷表和资源表已归档。 |
| DINOv3 Context | P0、Clean-C0、Clean-C1 各完成 16/17 个体积，Pyra 分别约 200、100、200/500 层。 | 粗估约 1–2.5 小时。 |
| Clean-C1 2.5D 复现 | 约 22,000/40,000 steps。 | 训练约余 1.6 小时，后续含 Pyra 评测。 |
| 3D 后处理 | 四套验证参数均已落盘。共享盘缓存清理调用在锁参后报错，测试阶段未开始。已修复 mmap 清理并启动恢复队列，首两组复用已保存的锁参。 | 两组并行恢复、余两组接续。结束时间由三轴全卷推理及 Pyra 决定。 |
| Wave 2 三 seed / Frontier / Pyra | Wave 2 的 18 个读出完成。Frontier 基线有完成标记，Pyra 补测 11 卷与八子集表已生成。 | 归档包含对应报告和轻量指标。 |
| ME2-only 和 Joint CEM+ME2 | 完整结果已在 f8fc49c。 | 首页入口指向现有报告。 |

### 归档入口

- [Wave B 联合评测](../../experiments/Clean-CPT-20261123/instance_topology_20261203/waveB_mechanisms/WAVEB_COMPARISON_SUMMARY.md)
- [Batch × Steps 完整报告](../../experiments/Clean-CPT-20261123/ablation_batch_steps_20261203/ABLATION_BATCH_STEPS_SUMMARY.md)
- [Context 与 3D 后处理快照](../../experiments/Clean-CPT-20261123/context_and_3d_pp_20261203/CONTEXT_AND_3DPP_SUMMARY.md)
- [Wave 2 三 seed 完整报告](../../experiments/Clean-CPT-20261123/eval_wave2_3seed/THREE_SEED_MAIN_TABLE_SUMMARY.md)
- [Frontier 基线报告](../../experiments/Clean-CPT-20261123/frontier_baselines_20261202/FRONTIER_BASELINES_SUMMARY.md)

恢复流程仅启动本项目的评分进程。既有权重、历史目录、服务与其他用户作业维持原状态。定性图、实例预测、权重和运行日志保存在服务器。
