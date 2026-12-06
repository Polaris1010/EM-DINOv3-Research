# C004 多层 HeadDB 核对与 C005 MitoNet 3D 复核

核对日期 2026-12-06。来源提交 `8f9bdbe099d0e5a055bfce7223123537bba9a63c`。服务端 Context 报告和逐卷 CSV 的 SHA-256 与该提交的本地归档一致。

## C004 多层 HeadDB

**按停止条件结束 C004。** 现有 Joint C1 LoRA4 + HeadDB 的 DINOv3 ViT-L/16 骨干有 24 个 block，`BoundaryLoRA.features()` 已取零基索引 `[5, 11, 17, 23]`。父类把四张特征图一起送进 `MultiScaleContextDecoder`。该解码器逐层执行 `1×1 Conv + GroupNorm + GELU`，随后求均值并上采样。前景、流场和接触边界分支均读取融合特征。末层单独用于 RAG 亲和向量。

本次未创建 `Exp3A_MultiLayer_HeadDB`，没有新的单 seed 指标。预设的 MB-1 PQ、唾液腺漏检和 Sep rate 扩跑门槛因停止条件触发而不适用。

[BoundaryLoRA](../step_b.py#L13-L26) · [HeadDB 前向](../../instance_topology_20261203/waveB_mechanisms/wave_b.py#L235-L262) · [多层投影与融合](../../../Decoder-Cavity-Instance/model.py#L15-L39)

## C005 官方 MitoNet-v1 原生 3D 口径

**两份报告经逐卷核对一致。** Context 报告的原生 3D 节列出逐卷 PQ3D，MitoNet 终表从同一份 CSV 对卷等权汇总。核对了全部 17 卷的 Dice3D、PQ3D、AP50、AP75 和实例数 MAE，两份报告与原始 CSV 在显示精度内完全一致。

| 范围 | 卷数 | 有效评分切片 | 原始 PQ3D 均值 | 引用值 |
| --- | ---: | ---: | ---: | ---: |
| MB1_6_VOLUMES | 6 | 2,495 | 0.4725536703 | 0.4726 |
| ME2_10_VOLUMES | 10 | 5,102 | 0.0895119513 | 0.0895 |
| ME2_11_VOLUMES | 11 | 5,602 | 0.1006152476 | 0.1006 |

- **0.3910** 出现在 Context 报告第 25 行，是 `context-cem-Clean-C0_100k-cellpose / Bootstrap_HeadD` 在 ME2 十一卷上的**逐切片 AP75**。该行的模型、数据集列和指标列均可直接核对。
- **0.1054** 在上述两份已归档报告及服务器对应 Context 版本中无匹配，且无法由同一组 ME2 十一卷的等权 PQ3D 复算得到。它的原始来源仍未核实。
- MitoNet 的三轴推理在获得原生实例 ID 后，和 PP3 共用 `benchmark_volumes()`、`score_indices`、`Volume.gt()` 与 `VolumeScore`。两者都按同一掩膜裁掉 Han24 和 Pyra 的无效像素，原生实例匹配使用相同的 IoU 阈值与 PQ 公式。推理方式各自保持原有配置。

**论文唯一引用版本采用 `MITONET_OFFICIAL_3D_FINAL.md` 的体积等权汇总。MB-1 六卷 PQ3D 为 0.4726，ME2 十一卷 PQ3D 为 0.1006。** 用于论文对照时，对 PP3 原生逐卷值采用同样的等权汇总。

[Context 原生逐卷表](../../context_and_3d_pp_20261203/CONTEXT_AND_3DPP_SUMMARY.md#L331-L351) · [MitoNet 官方终表](../../context_and_3d_pp_20261203/MITONET_OFFICIAL_3D_FINAL.md) · [同源逐卷 CSV](../../context_and_3d_pp_20261203/metrics_3d_volume_level.csv) · [共用 3D 评分路径](../../context_and_3d_pp_20261203/run_context.py#L280-L308)

复算输入 `metrics_3d_volume_level.csv` SHA-256 为 `264654d30ca196e371db620a1c6cb8c29f42323026d97a9e801ddd69ac2725c9`。
