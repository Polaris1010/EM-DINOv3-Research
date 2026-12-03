# DINOv3 Context 与 3D 后处理

## 当前状态

原生体积评测已完成 0/8 个 worker。训练复现单独计。

仓库和本地历史引用中定位到 Wave B Exp4B 的可训练 2.5D Context。复用已有 Clean-C0 结果。Clean-C1 使用相同上下文结构、联合训练划分和预算独立复现。Mask2Former 和 UPerNet 未找到现成的 EM Context 权重。

Meta 传播保留归一化末层特征、半径 12 圆形邻域、Top-5 带并列、温度 0.2 和首标签切片常驻。GT 提示组保留最近 7 层，提示层排除在评分外，输出二值概率与其 8 连通域实例。与 Head D 自举分开报告。首层无历史预测时，自举等于当前头预测。

PP1 对前景及轴向位移做 0.25/0.50/0.25 加权，保留 Head C 的当前中心热图。PP2 只融合前景概率，实例生成使用 XY 坐标下的中心和偏移或流场。明确三轴体素尺寸且最大与最小之比不超过 1.25 的卷进入 iso 组。PP3 和 PP4 都建立在 PP1 上。PP3 移除单层及尺寸过小的 3D 实例并回填跨层链接 ID。PP4 用三层预测进行概率传播。正交权重、链接门槛及 alpha 只在 ME2 验证卷确定。

逐切片 PQ、SQ、RQ 和 AP 使用既有指标实现。3D 使用原生实例 ID，AP 为固定 IoU 下的匹配数除以实例并集。基准汇总对分组或卷等权；Sep rate 为逐卷分开接触对数除以 GT 接触对数，汇总按组等权。

## Context 传播

| 实验 | 档位 | 分组 / 卷 | dice | iou | PQ | SQ | RQ | AP50 | AP75 | MAE | sep_rate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| context-cem-Clean-C0_100k-cellpose | Bootstrap_HeadD | MB1_6_VOLUMES | 0.7436 | 0.6402 | 0.5068 | 0.7715 | 0.6050 | 0.4845 | 0.3726 | 4.0917 | 0.3960 |
| context-cem-Clean-C0_100k-cellpose | Bootstrap_HeadD_base | MB1_6_VOLUMES | 0.7470 | 0.6428 | 0.5115 | 0.7799 | 0.6077 | 0.4852 | 0.3778 | 4.1410 | 0.4043 |
| context-cem-Clean-C0_100k-cellpose | GT_first | MB1_6_VOLUMES | 0.1613 | 0.1184 | 0.0903 | 0.1594 | 0.1247 | 0.0964 | 0.0337 | 10.4748 | 0.0296 |
| context-cem-Clean-C0_100k-cellpose | GT_16 | MB1_6_VOLUMES | 0.5067 | 0.3875 | 0.2084 | 0.4742 | 0.2774 | 0.2218 | 0.1260 | 6.1166 | 0.0971 |
| context-cem-Clean-C0_100k-cellpose | GT_32 | MB1_6_VOLUMES | 0.4392 | 0.3296 | 0.1845 | 0.4119 | 0.2475 | 0.2004 | 0.1067 | 6.6448 | 0.1197 |
| context-cem-Clean-C0_100k-cellpose | Bootstrap_HeadD | ME2_10_VOLUMES | 0.7823 | 0.6968 | 0.5342 | 0.7811 | 0.6364 | 0.5195 | 0.3851 | 20.8059 | 0.6839 |
| context-cem-Clean-C0_100k-cellpose | Bootstrap_HeadD_base | ME2_10_VOLUMES | 0.7815 | 0.6950 | 0.5297 | 0.7795 | 0.6322 | 0.5140 | 0.3790 | 21.3787 | 0.6902 |
| context-cem-Clean-C0_100k-cellpose | GT_first | ME2_10_VOLUMES | 0.3990 | 0.3317 | 0.1257 | 0.3687 | 0.1520 | 0.1185 | 0.0845 | 32.2452 | 0.1140 |
| context-cem-Clean-C0_100k-cellpose | GT_16 | ME2_10_VOLUMES | 0.7892 | 0.6740 | 0.2302 | 0.6641 | 0.3025 | 0.2121 | 0.1145 | 26.4159 | 0.1463 |
| context-cem-Clean-C0_100k-cellpose | GT_32 | ME2_10_VOLUMES | 0.7543 | 0.6347 | 0.2118 | 0.6407 | 0.2785 | 0.1962 | 0.1064 | 26.4179 | 0.1602 |
| context-cem-Clean-C1_100k-cellpose | Bootstrap_HeadD | MB1_6_VOLUMES | 0.7423 | 0.6437 | 0.5030 | 0.7593 | 0.6029 | 0.4823 | 0.3665 | 3.8768 | 0.4093 |
| context-cem-Clean-C1_100k-cellpose | Bootstrap_HeadD_base | MB1_6_VOLUMES | 0.7423 | 0.6437 | 0.5030 | 0.7593 | 0.6029 | 0.4823 | 0.3665 | 3.8768 | 0.4093 |
| context-cem-Clean-C1_100k-cellpose | GT_first | MB1_6_VOLUMES | 0.1316 | 0.0951 | 0.0615 | 0.1540 | 0.0839 | 0.0648 | 0.0272 | 11.1427 | 0.0532 |
| context-cem-Clean-C1_100k-cellpose | GT_16 | MB1_6_VOLUMES | 0.5151 | 0.3949 | 0.2139 | 0.4788 | 0.2836 | 0.2269 | 0.1316 | 6.1490 | 0.0756 |
| context-cem-Clean-C1_100k-cellpose | GT_32 | MB1_6_VOLUMES | 0.4431 | 0.3311 | 0.1841 | 0.4136 | 0.2487 | 0.2010 | 0.1007 | 6.6563 | 0.0942 |
| context-cem-Clean-C1_100k-cellpose | Bootstrap_HeadD | ME2_10_VOLUMES | 0.7766 | 0.6927 | 0.5276 | 0.7846 | 0.6244 | 0.5091 | 0.3827 | 20.9492 | 0.6680 |
| context-cem-Clean-C1_100k-cellpose | Bootstrap_HeadD_base | ME2_10_VOLUMES | 0.7766 | 0.6927 | 0.5276 | 0.7846 | 0.6244 | 0.5091 | 0.3827 | 20.9492 | 0.6680 |
| context-cem-Clean-C1_100k-cellpose | GT_first | ME2_10_VOLUMES | 0.4038 | 0.3336 | 0.1265 | 0.3807 | 0.1541 | 0.1196 | 0.0838 | 32.4420 | 0.1057 |
| context-cem-Clean-C1_100k-cellpose | GT_16 | ME2_10_VOLUMES | 0.7936 | 0.6791 | 0.2316 | 0.6605 | 0.3045 | 0.2134 | 0.1146 | 26.6389 | 0.1441 |
| context-cem-Clean-C1_100k-cellpose | GT_32 | ME2_10_VOLUMES | 0.7608 | 0.6415 | 0.2125 | 0.6350 | 0.2790 | 0.1964 | 0.1066 | 26.6372 | 0.1545 |
| context-cem-P0-cellpose | Bootstrap_HeadD | MB1_6_VOLUMES | 0.7092 | 0.6076 | 0.4826 | 0.7609 | 0.5784 | 0.4594 | 0.3499 | 4.8324 | 0.3489 |
| context-cem-P0-cellpose | Bootstrap_HeadD_base | MB1_6_VOLUMES | 0.7168 | 0.6150 | 0.4846 | 0.7702 | 0.5785 | 0.4563 | 0.3494 | 4.8064 | 0.3562 |
| context-cem-P0-cellpose | GT_first | MB1_6_VOLUMES | 0.0988 | 0.0725 | 0.0672 | 0.1437 | 0.0888 | 0.0635 | 0.0325 | 12.9016 | 0.0000 |
| context-cem-P0-cellpose | GT_16 | MB1_6_VOLUMES | 0.3925 | 0.2984 | 0.1711 | 0.3487 | 0.2251 | 0.1832 | 0.1026 | 7.4405 | 0.1050 |
| context-cem-P0-cellpose | GT_32 | MB1_6_VOLUMES | 0.2945 | 0.2240 | 0.1406 | 0.2663 | 0.1827 | 0.1491 | 0.0849 | 9.0485 | 0.0439 |
| context-cem-P0-cellpose | Bootstrap_HeadD | ME2_10_VOLUMES | 0.6972 | 0.6105 | 0.4647 | 0.7489 | 0.5496 | 0.4397 | 0.3297 | 24.2222 | 0.5634 |
| context-cem-P0-cellpose | Bootstrap_HeadD_base | ME2_10_VOLUMES | 0.6974 | 0.6093 | 0.4590 | 0.7497 | 0.5438 | 0.4319 | 0.3229 | 25.0591 | 0.5696 |
| context-cem-P0-cellpose | GT_first | ME2_10_VOLUMES | 0.2273 | 0.1910 | 0.0977 | 0.2410 | 0.1092 | 0.0944 | 0.0799 | 37.0323 | 0.1052 |
| context-cem-P0-cellpose | GT_16 | ME2_10_VOLUMES | 0.6914 | 0.5690 | 0.1829 | 0.6133 | 0.2360 | 0.1686 | 0.0986 | 27.2273 | 0.1724 |
| context-cem-P0-cellpose | GT_32 | ME2_10_VOLUMES | 0.6159 | 0.5007 | 0.1629 | 0.5689 | 0.2069 | 0.1508 | 0.0939 | 28.6732 | 0.1947 |
| Joint Clean-C0 / Head D (f8fc49c) | archived | MB1_6_VOLUMES | 0.7506 | 0.6538 | 0.5099 | 0.7510 | 0.6136 | 0.4940 | 0.3781 | 4.0617 | — |
| μSAM2 APG | archived | MB1_6_VOLUMES | 0.6447 | 0.5365 | 0.4743 | 0.7876 | 0.5413 | 0.4293 | 0.3756 | 5.3229 | — |
| History_Exp4B_CleanC0 | 2.5D | MB1_6_VOLUMES | 0.7477 | 0.6517 | 0.5052 | 0.7412 | 0.6119 | 0.4938 | 0.3668 | 3.9759 | 0.4121 |

## PP0–PP4

| 实验 | 档位 | 分组 / 卷 | dice | iou | PQ | SQ | RQ | AP50 | AP75 | MAE | sep_rate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pp-cem-Clean-C0_100k-cellpose | PP0_TEM100_2D | TEM-100 | 0.8658 | 0.7778 | 0.5592 | 0.8694 | 0.6382 | 0.5122 | 0.4272 | 24.9700 | — |
| pp-cem-Clean-C0_100k-panoptic | PP0_TEM100_2D | TEM-100 | 0.8639 | 0.7751 | 0.5164 | 0.8211 | 0.6236 | 0.4812 | 0.3352 | 10.7400 | — |
| pp-joint-Clean-C0_100k-cellpose | PP0_TEM100_2D | TEM-100 | 0.8715 | 0.7865 | 0.5703 | 0.8734 | 0.6470 | 0.5181 | 0.4382 | 25.6900 | — |
| pp-joint-Clean-C0_100k-panoptic | PP0_TEM100_2D | TEM-100 | 0.8738 | 0.7873 | 0.6018 | 0.8165 | 0.7212 | 0.5913 | 0.4106 | 4.2700 | — |

## 重点卷

| 实验 | 档位 | 分组 / 卷 | dice | iou | PQ | SQ | RQ | AP50 | AP75 | MAE | sep_rate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |

| 实验 | 卷 | PP3−PP0 ΔPQ | PP3−PP0 ΔMAE |
| --- | --- | ---: | ---: |

## 正交面启用的卷

| 卷 | 体素间距 Z/Y/X | iso 组启用 |
| --- | --- | --- |

## 原生 3D 指标

| 实验 | 档位 | 分组 / 卷 | Dice3D | PQ3D | AP50_3D | AP75_3D | MAE3D |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
