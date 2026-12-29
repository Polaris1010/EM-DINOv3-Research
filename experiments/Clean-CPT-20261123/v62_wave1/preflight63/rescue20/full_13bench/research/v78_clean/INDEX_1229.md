# EM-DINOv3 实验结果归档 · 2026-12-29

本目录保留原始运行状态，训练数据、评测图像、GT、模型权重和概率缓存不纳入 Git。历史实验保留各自的有效域、分母与版本说明。R8 的 PARTIAL 状态沿用原记录。

## 内部验证和机制诊断

- [融合与合并](diag_merge_val_1227/REPORT.md)
- [R7 零训练机制复核](zero_train_mech_1227/REPORT.md)
- [R8 稳定性和几何审计](wave_r8_1227/REPORT.md)
- [R9 固定半幅与二维监督](wave_r9_1227/REPORT.md)
- [R9 误差分解](diag_r9_error_anatomy_1228/REPORT.md)
- [双探针补测](probe_method_killtest_1228/supplement_v2/SUPPLEMENT_REPORT.md)
- [距离场干预](probe_method_killtest_1228/d_field_anatomy_1228/D_ANATOMY_REPORT.md)
- [R10 种子监督](wave_r10_1228/REPORT.md)

## 独立存档的既有外评

[R9 汇总](wave_r9_1227/external/summary.csv) · [R10 原生后处理对照](wave_r10_1228/external/comparison/REPORT.md)

这些历史结果不参与内部解码诊断或选参。基线使用各自原生后处理。V15 仅用于自研方法。训练暴露不同，不能据此声称全部模型均为零样本。

## 文件完整性

[原始文件校验清单](ARCHIVE_1229_old.csv) 记录原文件相对路径、字节数、SHA256 和分片数。超过仓库单文件限制的 CSV 存为同名 `.csv.parts/` 目录下按编号排序的 CSV。第一片保留表头，后续分片去除首行后按原始字节顺序拼接即可复原，拼接后的哈希与清单对应。清单中的路径均相对此目录。旧回执中的运行路径、历史状态和原服务器清单按当时记录保存，无法由本次归档推断未收录的中间产物仍存在。
