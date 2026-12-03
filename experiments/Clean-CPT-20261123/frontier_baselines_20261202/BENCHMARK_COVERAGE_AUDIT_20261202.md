# MB-1、MitoEM 2.0 与 HQ-5nm 评测覆盖核查

核查时间为 2026-12-02 22:09（香港时间）。本报告交叉核对官方 benchmark 的发布清单、MitoVerse 划分、每个模型的逐图逐切片评分和 Pyra 独立补测记录。

## 结论

- **MB-1 已覆盖六个体积和 TEM-100。** 已完成的 15 个通用评测配置对齐到相同的 2,595 条样本键。TEM 图像、标注和评测记录的 100 个 ID 完全一致。BiomedParse v2 官方 3D 路径覆盖 2,495 张体数据切片，TEM-100 单列为不适用。
- **当前 Frontier 主表的 ME2 统一范围有 7 个子集、10 个测试卷、5,102 张有效切片。** 与官方公布的每子集测试卷数相比，唯一少计的子集是 **ME2-Pyra**。其他七个子集的测试卷数均一致，已完成配置使用同一组本地卷与切片。
- **Pyra 历史补测已完成。** 有 18 组 Wave 1/2 冻结编码器读出和 1 组官方 MitoNet-v1 3D 预测，每组 500 张切片。它们可查含 Pyra 的 8 子集等权或 11 卷等权结果。其余 Frontier 配置仍没有 Pyra 成绩。
- **HQ-5nm 使用固定的共同 20 FOV。** 15 个通用评测配置使用相同 FOV，输出封闭空洞与方孔统计。BiomedParse v2 官方 3D 路径不适用于这批独立二维视野。

## MB-1 覆盖

| 官方组别 | 本地评分切片或图像数 |
|---|---:|
| C. elegans | 256 |
| Fly brain | 256 |
| Glycolytic muscle | 302 |
| HeLa | 256 |
| Lucchi++ | 165 |
| Salivary gland | 1,260 |
| TEM-100 | 100 |
| **合计** | **2,595** |

官方 MitoNet-v1 3D 在六个体积上用正交平面 3D 推理，在 TEM-100 上使用官方 2D 推理。两个 MitoNet 配置的 TEM-100 结果因此一致。SAM 3 有完整的 100 张 TEM-100 记录，Dice 和 PQ 为 0；MB-1 和 ME2 全部样本的预测前景均为空。 [EMPIAR-10982 官方数据记录](https://www.ebi.ac.uk/empiar/EMPIAR-10982/)

## ME2 覆盖

| 子集 | 官方测试卷数 | Frontier 已评分卷数 | Frontier 有效切片数 | 本地评测卷 ID |
|---|---:|---:|---:|---|
| Beta | 3 | 3 | 2,977 | `muller21_high_c2`, `muller21_high_c4`, `muller21_low_c3` |
| Jurkat | 1 | 1 | 256 | `openorganelle_jrc_jurkat-1_recon-1_test1` |
| Macro | 1 | 1 | 256 | `openorganelle_jrc_macrophage-2_recon-1_test1` |
| Mossy | 2 | 2 | 745 | `han24_neg1`, `han24_pos1` |
| Podo | 1 | 1 | 256 | `openorganelle_jrc_mus-kidney_recon-1_test1` |
| Pyra | 1 | 0 | 0 | `me2-pyra_test01` 单独补测，500 张 |
| Sperm | 1 | 1 | 512 | `kunduri22_test01` |
| Stem | 1 | 1 | 100 | `jiang25_vol0` |
| **合计** | **11** | **10** | **5,102** | 含独立 Pyra 补测为 5,602 张 |

卷数依据官方测试划分核对。Frontier 读取 MitoVerse 的 Zarr 副本，并核验了各模型的本地评分键。尚无证据把 MitoVerse 的图像、标签和有效区逐体素等同于官方压缩包。Mossy 使用 Han24 有效区，Pyra 使用官方测试包的 ROI mask。 [MitoEM 2.0 论文与测试划分](https://www.nature.com/articles/s41597-026-07731-0.pdf#page=8) · [MitoVerse ME2 映射](https://huggingface.co/datasets/pytc/MitoVerse/blob/main/splits/mitoem2.0.json) · [ME2 官方发布](https://zenodo.org/records/20417683)

### Pyra 历史结果与重叠范围

| 模型 | Pyra Dice | Pyra PQ | Pyra AP75 | 含 Pyra 的 11 卷 Dice | 含 Pyra 的 11 卷 PQ |
|---|---:|---:|---:|---:|---:|
| P0 / Head C | 0.8453 | 0.4941 | 0.3849 | 0.7355 | 0.4587 |
| P0 / Head D | 0.8393 | 0.4993 | 0.4057 | 0.7290 | 0.4798 |
| Clean-C0 / Head C | 0.8557 | 0.5159 | 0.4079 | 0.7907 | 0.4993 |
| Clean-C0 / Head D | 0.8550 | 0.5363 | 0.4424 | 0.7881 | 0.5279 |
| Clean-C1 / Head C | 0.8537 | 0.5179 | 0.4131 | 0.7947 | 0.5031 |
| Clean-C1 / Head D | 0.8537 | 0.5367 | 0.4426 | 0.7967 | 0.5350 |
| 官方 MitoNet-v1 3D | 0.8000 | 0.4528 | 0.3140 | 0.4825 | 0.1878 |

前六行为三个 decoder seeds 的均值。MitoNet 的表格值来自 3D 推理后按同一逐切片指标评分，Pyra 单卷还另有体积级 Dice 0.8651、PQ 0.2116。`me2_pyra/mitoem2_with_pyra_per_seed.csv` 保留逐 seed 的 8 子集和 11 卷两种汇总。

Frontier 的 DINOv2 Head C/D、MitoNet-v1 2D、μSAM1 AIS、μSAM2 AIS/APG、SAM 3、OmniEM 和 BiomedParse v2 尚无 Pyra 数据可并入。nnU-Net 尚在训练，最后一次核查为第 418/1,000 epoch 附近。 [BiomedParse v2 官方推理范围](https://github.com/microsoft/BiomedParse/tree/v2)

## 指标汇总与状态

MB-1 主表按七组等权；BiomedParse v2 的 MB-1 小计按六体积等权。Frontier 的 ME2 当前按十卷等权，含 Pyra 的历史比较提供十一卷和八子集两种汇总。以下 Frontier 表使用逐模型已落盘汇总。HQ-5nm 一列为方孔总数。

| 模型 | MB-1 Dice | MB-1 PQ | TEM Dice | TEM PQ | TEM AP75 | ME2 Dice | ME2 PQ | ME2 AP75 | HQ-5nm 方孔 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P0 / Head C | 0.7503 | 0.5061 | 0.8408 | 0.5599 | 0.3644 | 0.6947 | 0.4452 | 0.2946 | 0 |
| P0 / Head D | 0.7328 | 0.4911 | 0.8286 | 0.5300 | 0.3975 | 0.6974 | 0.4590 | 0.3229 | 0 |
| Clean-C0 / Head C | 0.7714 | 0.4993 | 0.8639 | 0.5164 | 0.3352 | 0.7968 | 0.4897 | 0.3121 | 0 |
| Clean-C0 / Head D | 0.7640 | 0.5183 | 0.8658 | 0.5592 | 0.4272 | 0.7815 | 0.5297 | 0.3790 | 0 |
| Clean-C1 / Head C | 0.7581 | 0.5091 | 0.8684 | 0.5910 | 0.4145 | 0.7849 | 0.4946 | 0.3285 | 0 |
| Clean-C1 / Head D | 0.7596 | 0.5134 | 0.8632 | 0.5755 | 0.4397 | 0.7766 | 0.5276 | 0.3827 | 0 |
| DINOv2 / Head C | 0.7239 | 0.4606 | 0.8286 | 0.5160 | 0.3238 | 0.6531 | 0.4067 | 0.2672 | 0 |
| DINOv2 / Head D | 0.7306 | 0.4752 | 0.8484 | 0.5454 | 0.4150 | 0.6435 | 0.4285 | 0.3121 | 0 |
| MitoNet-v1 2D | 0.7122 | 0.4666 | 0.8183 | 0.5692 | 0.4466 | 0.5517 | 0.3429 | 0.2503 | 1 |
| MitoNet-v1 3D | 0.7411 | 0.5463 | 0.8183 | 0.5692 | 0.4466 | 0.4507 | 0.1613 | 0.1069 | 1 |
| μSAM1 AIS | 0.6955 | 0.5030 | 0.7999 | 0.6422 | 0.5308 | 0.5192 | 0.3617 | 0.2649 | 0 |
| μSAM2 AIS | 0.5005 | 0.3377 | 0.7314 | 0.5485 | 0.3901 | 0.8119 | 0.5619 | 0.4026 | 14 |
| μSAM2 APG | 0.6565 | 0.4940 | 0.7272 | 0.6122 | 0.4810 | 0.8065 | 0.6096 | 0.4665 | 0 |
| OmniEM | 0.6511 | 0.3793 | 0.6698 | 0.3136 | 0.2042 | 0.5045 | 0.2748 | 0.1692 | 0 |
| BiomedParse v2 3D | 0.0662 | 0.0264 | — | — | — | 0.1747 | 0.0992 | 0.0837 | — |
| SAM 3 | 0.0086 | 0.0086 | 0.0000 | 0.0000 | 0.0000 | 0.0772 | 0.0772 | 0.0772 | 0 |

完整逐组、逐卷、逐 seed 汇总见交付包中的 CSV。
