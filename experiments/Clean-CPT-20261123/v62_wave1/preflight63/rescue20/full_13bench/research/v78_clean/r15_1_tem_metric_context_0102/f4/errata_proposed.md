# 勘误候选与论断边界
## 确认的算术问题
任务单中的 MitoNet 六卷参考均值 0.499833 应为 0.523333。对应本地 0.434609 的差距是 +8.8724 pp。该均值由原文显示值计算，原文没有直接报告此六卷均值。无需改写 R15 的本地结果。
## 直接核验
R14 的 576 个视图与 R15 对应记录对齐。R15 逐样本重算后，6,944 个可比汇总字段、654 个主表及图 2 核查点、834 个增补表图与排版核查点、52 项报告配对统计与正文核查均通过。各组分母指核查点，同一底层观测可被多次核查。见 check_counts.csv 和 text_checks.csv。未提交的最终稿未受检。ME2-8 的 AIS 比 IB 高 0.05656 pp，不支持 IB 领先。ME2-11 的 IB 增量约 +0.26 pp，正交互主要来自 H 退化。IB 的拆分相关 FN 与合并相关 FN 走向相反。MB-1 六卷 V15 小召回每个 seed 均为 0/113。
## 口径差异与未知
[MitoEM 2.0 Table 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC13785588/) 涉及按来源训练或微调、语义 IoU 与指定实例分配指标。9 行×10 栏登记为 DIFFERENT_PROTOCOL。R15 的原生处理、全卷 PQ 和十阈值 mSA 无逐格等价性。MitoNet-FT 在本地两库关联同一项目冻结权重，不作为论文通用权重或按每个来源单独微调的复现。未从单一权重外推新微调表现。
 
[μSAM 自动分割接口](https://computational-cell-analytics.github.io/micro-sam/micro_sam/v2/automatic_segmentation.html) 中须区分 AIS、APG 和 AMG。项目的 μSAM2 指 micro_sam 1.7.5 v2 路径。TEM 两种模式指向同一 hvit_s_em_mito 引用，未在现有作者资料中定位完全同版、同数据、同协议的 18 个目标值，记录 NOT_REPORTED。并非 18 次复现失败。历史 AIS 三维只有回执的键无法证明每卷模型字节与实际默认参数。单帧自动模式不等于交互分割。不能用原版 micro-SAM 或名称相近的论文替代。
 
R14/R15 本地归档提交分别经只读 git log 核为 a7cd5e7ff360323347981e8b44a64facb473fdfc 和 4ee50da627b6d02f2115d0394ba8a5e0a7c0df7d。未查询远端。

## 发布包核验
 
从 v24576012 metadata.zip 的 evaluation/reference_metrics.py 复核。第 44–76 行定义有效域前景 IoU，116–234 行的实例函数提供多种匹配策略。235 行起的 mitoem2_evaluation_metrics 默认最大总 IoU 指派，对应源码说明中的 6652028ddac518ab01718c5c058f27238458fa96。以原有整数交叠替代体素遍历，保留原指派代码。自有 612 个和 APG 历史 16 个视图共 628 个，TP 与本地一致。分开报告语义 IoU、SA50、替换指派后的实例准确率和 PQ，未将此诊断当论文复现。
 
其余 51 项回执见 native_recovered.csv，无法切换指派规则。以 MitoNet ZS 为例，ME2 八来源前景 IoU 为 54.108%，实例 SA50 为 20.301%，原论文两项为 76.0% 和 27.2%。FT 相应为 43.372% 和 15.102%，论文为 83.1% 和 44.7%。项目平均按每来源内部等卷、再等来源。Beta 三卷 ZS 原始回执的预测计数非零但 IoU 都为零，保留原值并标记待核。原生掩码已不可用，不能凭此确定失败原因。36 项本地指标并列只用于核查方法差异。
