# Clean-CPT 双源联合监督适配

四组使用冻结的 Clean-C0 或 Clean-C1、原版 Head C/D、batch 4、40,000 updates、seed 20261014。每步从 20,447 张 CEM-MitoLab 训练图与 13 个本地 ME2 训练卷各抽两张。放弃使用未按区域切分的本地 Pyra 占位训练条目。

锁参采用 CEM-val 固定 175 张的来源等权 PQ 与 `jiang25_vol2` 100 层的 PQ 各占一半。同分时按同口径 AP75、阈值字典序选定。全部模型统一比较 MB-1 七组、ME2 十卷及 HQ-5nm 二十视野。

| 模型 | 评测范围 | N | Dice | PQ | AP75 | MAE | 方孔 |
|---|---|---:|---:|---:|---:|---:|---:|
| CEM-only cleanc0 / panoptic | mb1 | 2595 | 0.7714 | 0.4993 | 0.3384 | 5.1830 | — |
| CEM-only cleanc0 / panoptic | me2 | 5102 | 0.7968 | 0.4897 | 0.3121 | 21.8401 | — |
| CEM-only cleanc0 / panoptic | hq | 20 | — | — | — | — | 0 |
| CEM-only cleanc0 / cellpose | mb1 | 2595 | 0.7640 | 0.5183 | 0.3848 | 7.1166 | — |
| CEM-only cleanc0 / cellpose | me2 | 5102 | 0.7815 | 0.5297 | 0.3790 | 21.3787 | — |
| CEM-only cleanc0 / cellpose | hq | 20 | — | — | — | — | 0 |
| CEM-only cleanc1 / panoptic | mb1 | 2595 | 0.7581 | 0.5091 | 0.3610 | 3.9898 | — |
| CEM-only cleanc1 / panoptic | me2 | 5102 | 0.7849 | 0.4946 | 0.3285 | 15.3261 | — |
| CEM-only cleanc1 / panoptic | hq | 20 | — | — | — | — | 0 |
| CEM-only cleanc1 / cellpose | mb1 | 2595 | 0.7596 | 0.5134 | 0.3770 | 6.5044 | — |
| CEM-only cleanc1 / cellpose | me2 | 5102 | 0.7766 | 0.5276 | 0.3827 | 20.9492 | — |
| CEM-only cleanc1 / cellpose | hq | 20 | — | — | — | — | 0 |
| ME2-only Clean-C0 / panoptic | mb1 | 2595 | 0.4233 | 0.2382 | 0.1501 | 9.3132 | — |
| ME2-only Clean-C0 / panoptic | me2 | 5102 | 0.9247 | 0.6646 | 0.4959 | 13.2735 | — |
| ME2-only Clean-C0 / cellpose | mb1 | 2595 | 0.4714 | 0.2867 | 0.1962 | 12.0300 | — |
| ME2-only Clean-C0 / cellpose | me2 | 5102 | 0.9240 | 0.6969 | 0.5513 | 17.3521 | — |
| CEM+ME2 Clean-C0_100k / panoptic | mb1 | 2595 | 0.7454 | 0.4974 | 0.3425 | 3.9495 | — |
| CEM+ME2 Clean-C0_100k / panoptic | me2 | 5102 | 0.9213 | 0.6667 | 0.4949 | 9.7622 | — |
| CEM+ME2 Clean-C0_100k / panoptic | hq | 20 | — | — | — | — | 0 |
| CEM+ME2 Clean-C0_100k / panoptic | cem_validation | 1424 | 0.5778 | 0.5000 | 0.3980 | 1.4811 | — |
| CEM+ME2 Clean-C0_100k / cellpose | mb1 | 2595 | 0.7679 | 0.5186 | 0.3867 | 7.1514 | — |
| CEM+ME2 Clean-C0_100k / cellpose | me2 | 5102 | 0.9199 | 0.6905 | 0.5454 | 19.2718 | — |
| CEM+ME2 Clean-C0_100k / cellpose | hq | 20 | — | — | — | — | 0 |
| CEM+ME2 Clean-C0_100k / cellpose | cem_validation | 1424 | 0.5876 | 0.5101 | 0.4033 | 2.3101 | — |
| CEM+ME2 Clean-C1_100k / panoptic | mb1 | 2595 | 0.7392 | 0.4972 | 0.3434 | 3.9586 | — |
| CEM+ME2 Clean-C1_100k / panoptic | me2 | 5102 | 0.9223 | 0.6697 | 0.4977 | 9.4243 | — |
| CEM+ME2 Clean-C1_100k / panoptic | hq | 20 | — | — | — | — | 0 |
| CEM+ME2 Clean-C1_100k / panoptic | cem_validation | 1424 | 0.6223 | 0.5621 | 0.4539 | 1.4502 | — |
| CEM+ME2 Clean-C1_100k / cellpose | mb1 | 2595 | 0.7481 | 0.4911 | 0.3499 | 7.9353 | — |
| CEM+ME2 Clean-C1_100k / cellpose | me2 | 5102 | 0.9214 | 0.6912 | 0.5456 | 18.9902 | — |
| CEM+ME2 Clean-C1_100k / cellpose | hq | 20 | — | — | — | — | 0 |
| CEM+ME2 Clean-C1_100k / cellpose | cem_validation | 1424 | 0.6096 | 0.5145 | 0.4179 | 2.3468 | — |
| μSAM2 APG | mb1 | 2595 | 0.6565 | 0.4940 | 0.3906 | 5.9754 | — |
| μSAM2 APG | me2 | 5102 | 0.8065 | 0.6096 | 0.4665 | 5.0575 | — |
| μSAM2 APG | hq | 20 | — | — | — | — | 0 |
| ME2-only Clean-C0 / panoptic | hq | 20 | — | — | — | — | 0 |
| ME2-only Clean-C0 / cellpose | hq | 20 | — | — | — | — | 1 |

## 训练运行记录

- Clean-C0_100k-panoptic，物理 GPU 3，40k 用时 85.6 分钟，保留显存峰值 2.10 GiB。
- Clean-C0_100k-cellpose，物理 GPU 0，40k 用时 78.5 分钟，保留显存峰值 1.84 GiB。
- Clean-C1_100k-panoptic，物理 GPU 2，40k 用时 88.2 分钟，保留显存峰值 2.10 GiB。
- Clean-C1_100k-cellpose，物理 GPU 1，40k 用时 84.6 分钟，保留显存峰值 1.84 GiB。

μSAM2 APG 的监督来源见独立数据审计。其训练数据规模、架构与预算均不同，MB-1 Lucchi++ 存在已确认的训练数据重叠。

ME2 含 Pyra 的 11 卷等权和 8 子集等权结果另见 `joint_me2_with_pyra.csv`。
