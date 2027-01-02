# 固定协议复评的可比性

本次重新核对官方 11 个 test ID，含一份 Pyra 整卷。ME2 训练 27 例与验证 11 例的 ID 均不在 test 清单内。Pyra 的开发裁块有独立有效区约束。原始层面仍涉及 Wei 数据，不能用 ID 隔离证明不同采集。另见 [MitoEM 2.0](https://www.nature.com/articles/s41597-026-07731-0) 及 audit/release.csv。

- H、IB、ZIB 共享冻结 Clean-C0。清单列出 119 份体积与 597 个 CEM 集合，含 Wei MitoEM-R。旧 B100k 的 Conrad 抽样重叠证据不能直接转移到这一版本。PIB 是自然图起点，仍用下游 ME2 与 CEM 监督。训练代码以 20,447 条候选生成固定 5,000 条二维监督子集。逐图查对 TEM 的 100 个 UID，未在 Clean 清单、监督分组及所选条目发现直接 ID 对应，不能排除同源图或改名。旧 TEM 输出存在，是否曾参与上游开发为 UNKNOWN。
- [MitoNet](https://doi.org/10.1016/j.cels.2022.12.006) 报告原六卷与 100 幅 TEM 留出。这里按 Engine2d 及正交平面 3D 共识分别评估。3D 置信度 0.5、最小体积 500 体素，按 dz 解析 median kernel。FT 使用从官方 v1 出发的本项目历史权重。ftmasked.py 第 67–100 行记录 ME2 训练、内部验证 Dice 选权重。FT 有目标域监督。权重以 versions.csv 为准，未利用本轮成绩重选。
- [μSAM2](https://computational-cell-analytics.github.io/micro-sam/micro_sam/v2/datasets/generalist_loader.html) 的 AIS 与 APG 入口指定 hvit_s_em_mito。历史 AIS 缺逐键模型内容哈希时保留不确定性。1.7.5 加载器标注 Lucchi++ 和 Lucchi 训练卷有关，并因 Pyra 与 MitoEM-H 关联排除重复路径；还包含 ME2 训练加载分支。这是上游风险线索，无法凭加载器确定实际 checkpoint 的样本暴露。各方法全自动，无人工或 GT 提示。
- 既有 ZS、FT、AIS 3D 只保留原生逐卷回执的部分，无法从已清理的分区复核全部尺寸、误差与并列规则。保留原分，缺失项 NA。只作描述性对照。原生方法单权重不复制为三个种子。

## Limitations

This is a fixed-protocol re-evaluation on previously inspected benchmarks. R7 arose from exploratory development after the prespecified R6 test failed. R13 did not qualify. Three seeds repeat downstream optimization with a shared backbone. Historical training exposure, preprocessing, native postprocessing and compute budgets differ across methods. Acquisition-level independence cannot be established from identifier checks. TEM uses native image predictors or a replicated-image center readout and cannot assess axial continuity. The seven-unit mean mixes dimensions and is supplementary.
