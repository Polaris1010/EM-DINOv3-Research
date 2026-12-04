# DINOv3 Context 与 3D 后处理

## 当前状态

原生体积评测已完成 8/8 个 worker。训练复现单独计。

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
| context-cem-Clean-C0_100k-cellpose | Bootstrap_HeadD | ME2_11_VOLUMES | 0.7890 | 0.7037 | 0.5349 | 0.7834 | 0.6372 | 0.5192 | 0.3910 | 19.0728 | 0.6872 |
| context-cem-Clean-C0_100k-cellpose | Bootstrap_HeadD | ME2_8_SUBSETS | 0.8361 | 0.7559 | 0.5680 | 0.7977 | 0.6787 | 0.5518 | 0.4108 | 22.5720 | 0.7509 |
| context-cem-Clean-C0_100k-cellpose | Bootstrap_HeadD_base | ME2_10_VOLUMES | 0.7815 | 0.6950 | 0.5297 | 0.7795 | 0.6322 | 0.5140 | 0.3790 | 21.3787 | 0.6902 |
| context-cem-Clean-C0_100k-cellpose | Bootstrap_HeadD_base | ME2_11_VOLUMES | 0.7882 | 0.7020 | 0.5304 | 0.7818 | 0.6330 | 0.5137 | 0.3848 | 19.5926 | 0.6929 |
| context-cem-Clean-C0_100k-cellpose | Bootstrap_HeadD_base | ME2_8_SUBSETS | 0.8353 | 0.7543 | 0.5633 | 0.7964 | 0.6741 | 0.5458 | 0.4044 | 23.6320 | 0.7541 |
| context-cem-Clean-C0_100k-cellpose | GT_first | ME2_10_VOLUMES | 0.3990 | 0.3317 | 0.1257 | 0.3687 | 0.1520 | 0.1185 | 0.0845 | 32.2452 | 0.1140 |
| context-cem-Clean-C0_100k-cellpose | GT_first | ME2_11_VOLUMES | 0.3654 | 0.3034 | 0.1160 | 0.3415 | 0.1402 | 0.1089 | 0.0779 | 29.7508 | 0.1037 |
| context-cem-Clean-C0_100k-cellpose | GT_first | ME2_8_SUBSETS | 0.4553 | 0.3720 | 0.1182 | 0.4239 | 0.1512 | 0.1086 | 0.0665 | 32.6337 | 0.1333 |
| context-cem-Clean-C0_100k-cellpose | GT_16 | ME2_10_VOLUMES | 0.7892 | 0.6740 | 0.2302 | 0.6641 | 0.3025 | 0.2121 | 0.1145 | 26.4159 | 0.1463 |
| context-cem-Clean-C0_100k-cellpose | GT_16 | ME2_11_VOLUMES | 0.7788 | 0.6655 | 0.2440 | 0.6662 | 0.3164 | 0.2232 | 0.1274 | 24.2514 | 0.1562 |
| context-cem-Clean-C0_100k-cellpose | GT_16 | ME2_8_SUBSETS | 0.7860 | 0.6748 | 0.2444 | 0.6786 | 0.3178 | 0.2201 | 0.1249 | 29.8963 | 0.1538 |
| context-cem-Clean-C0_100k-cellpose | GT_32 | ME2_10_VOLUMES | 0.7543 | 0.6347 | 0.2118 | 0.6407 | 0.2785 | 0.1962 | 0.1064 | 26.4179 | 0.1602 |
| context-cem-Clean-C0_100k-cellpose | GT_32 | ME2_11_VOLUMES | 0.7311 | 0.6145 | 0.2188 | 0.6342 | 0.2847 | 0.2009 | 0.1142 | 24.3250 | 0.1589 |
| context-cem-Clean-C0_100k-cellpose | GT_32 | ME2_8_SUBSETS | 0.7393 | 0.6250 | 0.2170 | 0.6469 | 0.2843 | 0.1957 | 0.1090 | 30.0075 | 0.1492 |
| context-cem-Clean-C1_100k-cellpose | Bootstrap_HeadD | MB1_6_VOLUMES | 0.7423 | 0.6437 | 0.5030 | 0.7593 | 0.6029 | 0.4823 | 0.3665 | 3.8768 | 0.4093 |
| context-cem-Clean-C1_100k-cellpose | Bootstrap_HeadD_base | MB1_6_VOLUMES | 0.7423 | 0.6437 | 0.5030 | 0.7593 | 0.6029 | 0.4823 | 0.3665 | 3.8768 | 0.4093 |
| context-cem-Clean-C1_100k-cellpose | GT_first | MB1_6_VOLUMES | 0.1316 | 0.0951 | 0.0615 | 0.1540 | 0.0839 | 0.0648 | 0.0272 | 11.1427 | 0.0532 |
| context-cem-Clean-C1_100k-cellpose | GT_16 | MB1_6_VOLUMES | 0.5151 | 0.3949 | 0.2139 | 0.4788 | 0.2836 | 0.2269 | 0.1316 | 6.1490 | 0.0756 |
| context-cem-Clean-C1_100k-cellpose | GT_32 | MB1_6_VOLUMES | 0.4431 | 0.3311 | 0.1841 | 0.4136 | 0.2487 | 0.2010 | 0.1007 | 6.6563 | 0.0942 |
| context-cem-Clean-C1_100k-cellpose | Bootstrap_HeadD | ME2_10_VOLUMES | 0.7766 | 0.6927 | 0.5276 | 0.7846 | 0.6244 | 0.5091 | 0.3827 | 20.9492 | 0.6680 |
| context-cem-Clean-C1_100k-cellpose | Bootstrap_HeadD | ME2_11_VOLUMES | 0.7838 | 0.7000 | 0.5287 | 0.7865 | 0.6261 | 0.5094 | 0.3883 | 19.2036 | 0.6727 |
| context-cem-Clean-C1_100k-cellpose | Bootstrap_HeadD | ME2_8_SUBSETS | 0.8384 | 0.7585 | 0.5671 | 0.8056 | 0.6743 | 0.5464 | 0.4108 | 22.8887 | 0.7421 |
| context-cem-Clean-C1_100k-cellpose | Bootstrap_HeadD_base | ME2_10_VOLUMES | 0.7766 | 0.6927 | 0.5276 | 0.7846 | 0.6244 | 0.5091 | 0.3827 | 20.9492 | 0.6680 |
| context-cem-Clean-C1_100k-cellpose | Bootstrap_HeadD_base | ME2_11_VOLUMES | 0.7838 | 0.7000 | 0.5287 | 0.7865 | 0.6261 | 0.5094 | 0.3883 | 19.2036 | 0.6727 |
| context-cem-Clean-C1_100k-cellpose | Bootstrap_HeadD_base | ME2_8_SUBSETS | 0.8384 | 0.7585 | 0.5671 | 0.8056 | 0.6743 | 0.5464 | 0.4108 | 22.8887 | 0.7421 |
| context-cem-Clean-C1_100k-cellpose | GT_first | ME2_10_VOLUMES | 0.4038 | 0.3336 | 0.1265 | 0.3807 | 0.1541 | 0.1196 | 0.0838 | 32.4420 | 0.1057 |
| context-cem-Clean-C1_100k-cellpose | GT_first | ME2_11_VOLUMES | 0.3701 | 0.3053 | 0.1170 | 0.3524 | 0.1424 | 0.1101 | 0.0774 | 29.9331 | 0.0961 |
| context-cem-Clean-C1_100k-cellpose | GT_first | ME2_8_SUBSETS | 0.4610 | 0.3743 | 0.1196 | 0.4369 | 0.1541 | 0.1102 | 0.0658 | 32.8337 | 0.1253 |
| context-cem-Clean-C1_100k-cellpose | GT_16 | ME2_10_VOLUMES | 0.7936 | 0.6791 | 0.2316 | 0.6605 | 0.3045 | 0.2134 | 0.1146 | 26.6389 | 0.1441 |
| context-cem-Clean-C1_100k-cellpose | GT_16 | ME2_11_VOLUMES | 0.7818 | 0.6690 | 0.2445 | 0.6614 | 0.3173 | 0.2238 | 0.1278 | 24.4608 | 0.1464 |
| context-cem-Clean-C1_100k-cellpose | GT_16 | ME2_8_SUBSETS | 0.7882 | 0.6776 | 0.2452 | 0.6746 | 0.3192 | 0.2211 | 0.1254 | 30.0510 | 0.1447 |
| context-cem-Clean-C1_100k-cellpose | GT_32 | ME2_10_VOLUMES | 0.7608 | 0.6415 | 0.2125 | 0.6350 | 0.2790 | 0.1964 | 0.1066 | 26.6372 | 0.1545 |
| context-cem-Clean-C1_100k-cellpose | GT_32 | ME2_11_VOLUMES | 0.7330 | 0.6173 | 0.2160 | 0.6223 | 0.2809 | 0.1980 | 0.1129 | 24.5304 | 0.1480 |
| context-cem-Clean-C1_100k-cellpose | GT_32 | ME2_8_SUBSETS | 0.7394 | 0.6262 | 0.2135 | 0.6340 | 0.2799 | 0.1925 | 0.1071 | 30.1165 | 0.1411 |
| context-cem-P0-cellpose | Bootstrap_HeadD | MB1_6_VOLUMES | 0.7092 | 0.6076 | 0.4826 | 0.7609 | 0.5784 | 0.4594 | 0.3499 | 4.8324 | 0.3489 |
| context-cem-P0-cellpose | Bootstrap_HeadD_base | MB1_6_VOLUMES | 0.7168 | 0.6150 | 0.4846 | 0.7702 | 0.5785 | 0.4563 | 0.3494 | 4.8064 | 0.3562 |
| context-cem-P0-cellpose | GT_first | MB1_6_VOLUMES | 0.0988 | 0.0725 | 0.0672 | 0.1437 | 0.0888 | 0.0635 | 0.0325 | 12.9016 | 0.0000 |
| context-cem-P0-cellpose | GT_16 | MB1_6_VOLUMES | 0.3925 | 0.2984 | 0.1711 | 0.3487 | 0.2251 | 0.1832 | 0.1026 | 7.4405 | 0.1050 |
| context-cem-P0-cellpose | GT_32 | MB1_6_VOLUMES | 0.2945 | 0.2240 | 0.1406 | 0.2663 | 0.1827 | 0.1491 | 0.0849 | 9.0485 | 0.0439 |
| context-cem-P0-cellpose | Bootstrap_HeadD | ME2_10_VOLUMES | 0.6972 | 0.6105 | 0.4647 | 0.7489 | 0.5496 | 0.4397 | 0.3297 | 24.2222 | 0.5634 |
| context-cem-P0-cellpose | Bootstrap_HeadD | ME2_11_VOLUMES | 0.7093 | 0.6224 | 0.4672 | 0.7526 | 0.5533 | 0.4416 | 0.3359 | 22.2371 | 0.5631 |
| context-cem-P0-cellpose | Bootstrap_HeadD | ME2_8_SUBSETS | 0.7809 | 0.6922 | 0.5099 | 0.7816 | 0.6082 | 0.4810 | 0.3596 | 25.8046 | 0.6453 |
| context-cem-P0-cellpose | Bootstrap_HeadD_base | ME2_10_VOLUMES | 0.6974 | 0.6093 | 0.4590 | 0.7497 | 0.5438 | 0.4319 | 0.3229 | 25.0591 | 0.5696 |
| context-cem-P0-cellpose | Bootstrap_HeadD_base | ME2_11_VOLUMES | 0.7094 | 0.6210 | 0.4614 | 0.7529 | 0.5475 | 0.4342 | 0.3290 | 23.0065 | 0.5723 |
| context-cem-P0-cellpose | Bootstrap_HeadD_base | ME2_8_SUBSETS | 0.7798 | 0.6902 | 0.5037 | 0.7811 | 0.6015 | 0.4727 | 0.3523 | 27.3555 | 0.6546 |
| context-cem-P0-cellpose | GT_first | ME2_10_VOLUMES | 0.2273 | 0.1910 | 0.0977 | 0.2410 | 0.1092 | 0.0944 | 0.0799 | 37.0323 | 0.1052 |
| context-cem-P0-cellpose | GT_first | ME2_11_VOLUMES | 0.2079 | 0.1744 | 0.0896 | 0.2217 | 0.1003 | 0.0865 | 0.0728 | 34.1179 | 0.0956 |
| context-cem-P0-cellpose | GT_first | ME2_8_SUBSETS | 0.2432 | 0.1979 | 0.0823 | 0.2623 | 0.0970 | 0.0781 | 0.0594 | 38.3698 | 0.1296 |
| context-cem-P0-cellpose | GT_16 | ME2_10_VOLUMES | 0.6914 | 0.5690 | 0.1829 | 0.6133 | 0.2360 | 0.1686 | 0.0986 | 27.2273 | 0.1724 |
| context-cem-P0-cellpose | GT_16 | ME2_11_VOLUMES | 0.6771 | 0.5564 | 0.1896 | 0.6095 | 0.2440 | 0.1733 | 0.1036 | 25.0229 | 0.1684 |
| context-cem-P0-cellpose | GT_16 | ME2_8_SUBSETS | 0.6879 | 0.5701 | 0.1900 | 0.6306 | 0.2472 | 0.1702 | 0.0985 | 30.8071 | 0.1562 |
| context-cem-P0-cellpose | GT_32 | ME2_10_VOLUMES | 0.6159 | 0.5007 | 0.1629 | 0.5689 | 0.2069 | 0.1508 | 0.0939 | 28.6732 | 0.1947 |
| context-cem-P0-cellpose | GT_32 | ME2_11_VOLUMES | 0.5886 | 0.4774 | 0.1621 | 0.5496 | 0.2057 | 0.1490 | 0.0932 | 26.4136 | 0.1846 |
| context-cem-P0-cellpose | GT_32 | ME2_8_SUBSETS | 0.6027 | 0.4940 | 0.1606 | 0.5729 | 0.2075 | 0.1445 | 0.0854 | 32.6684 | 0.1658 |
| Joint Clean-C0 / Head D (f8fc49c) | archived | MB1_6_VOLUMES | 0.7506 | 0.6538 | 0.5099 | 0.7510 | 0.6136 | 0.4940 | 0.3781 | 4.0617 | — |
| μSAM2 APG | archived | MB1_6_VOLUMES | 0.6447 | 0.5365 | 0.4743 | 0.7876 | 0.5413 | 0.4293 | 0.3756 | 5.3229 | — |
| History_Exp4B_CleanC0 | 2.5D | MB1_6_VOLUMES | 0.7477 | 0.6517 | 0.5052 | 0.7412 | 0.6119 | 0.4938 | 0.3668 | 3.9759 | 0.4121 |
| History_Exp4B_CleanC1 | 2.5D | MB1_6_VOLUMES | 0.7395 | 0.6397 | 0.4918 | 0.7362 | 0.5985 | 0.4787 | 0.3515 | 4.3864 | 0.3895 |

## PP0–PP4

| 实验 | 档位 | 分组 / 卷 | dice | iou | PQ | SQ | RQ | AP50 | AP75 | MAE | sep_rate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pp-cem-Clean-C0_100k-cellpose | PP0_Base2D | MB1_6_VOLUMES | 0.7470 | 0.6428 | 0.5115 | 0.7799 | 0.6077 | 0.4852 | 0.3778 | 4.1410 | 0.4043 |
| pp-cem-Clean-C0_100k-cellpose | PP1_ZSmooth | MB1_6_VOLUMES | 0.7516 | 0.6504 | 0.5150 | 0.7767 | 0.6118 | 0.4911 | 0.3824 | 4.1178 | 0.3951 |
| pp-cem-Clean-C0_100k-cellpose | PP2_Ortho_all | MB1_6_VOLUMES | 0.7663 | 0.6774 | 0.4673 | 0.7385 | 0.5639 | 0.4429 | 0.3231 | 5.2615 | 0.3885 |
| pp-cem-Clean-C0_100k-cellpose | PP2_Ortho_iso | MB1_6_VOLUMES | 0.7520 | 0.6510 | 0.4830 | 0.7739 | 0.5786 | 0.4482 | 0.3357 | 5.4663 | 0.3951 |
| pp-cem-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | MB1_6_VOLUMES | 0.7448 | 0.6436 | 0.5486 | 0.7786 | 0.6535 | 0.5364 | 0.4118 | 3.3732 | 0.3509 |
| pp-cem-Clean-C0_100k-cellpose | PP4_ContextProp | MB1_6_VOLUMES | 0.7516 | 0.6504 | 0.5150 | 0.7767 | 0.6118 | 0.4911 | 0.3824 | 4.1178 | 0.3951 |
| pp-cem-Clean-C0_100k-cellpose | PP0_Base2D | ME2_10_VOLUMES | 0.7815 | 0.6950 | 0.5297 | 0.7795 | 0.6322 | 0.5140 | 0.3790 | 21.3787 | 0.6902 |
| pp-cem-Clean-C0_100k-cellpose | PP1_ZSmooth | ME2_10_VOLUMES | 0.7857 | 0.7008 | 0.5351 | 0.7823 | 0.6365 | 0.5192 | 0.3861 | 21.1366 | 0.6982 |
| pp-cem-Clean-C0_100k-cellpose | PP2_Ortho_all | ME2_10_VOLUMES | 0.7747 | 0.6806 | 0.4402 | 0.7802 | 0.5243 | 0.4053 | 0.3026 | 29.7464 | 0.7041 |
| pp-cem-Clean-C0_100k-cellpose | PP2_Ortho_iso | ME2_10_VOLUMES | 0.7857 | 0.7008 | 0.5351 | 0.7823 | 0.6365 | 0.5192 | 0.3861 | 21.1366 | 0.6982 |
| pp-cem-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | ME2_10_VOLUMES | 0.7861 | 0.7015 | 0.5593 | 0.7844 | 0.6638 | 0.5528 | 0.4135 | 12.9448 | 0.6370 |
| pp-cem-Clean-C0_100k-cellpose | PP4_ContextProp | ME2_10_VOLUMES | 0.7857 | 0.7008 | 0.5351 | 0.7823 | 0.6365 | 0.5192 | 0.3861 | 21.1366 | 0.6982 |
| pp-cem-Clean-C0_100k-cellpose | PP0_Base2D | ME2_11_VOLUMES | 0.7882 | 0.7020 | 0.5304 | 0.7818 | 0.6330 | 0.5137 | 0.3848 | 19.5926 | 0.6929 |
| pp-cem-Clean-C0_100k-cellpose | PP1_ZSmooth | ME2_11_VOLUMES | 0.7924 | 0.7078 | 0.5363 | 0.7846 | 0.6380 | 0.5197 | 0.3926 | 19.3800 | 0.7002 |
| pp-cem-Clean-C0_100k-cellpose | PP2_Ortho_all | ME2_11_VOLUMES | 0.7826 | 0.6897 | 0.4452 | 0.7825 | 0.5300 | 0.4102 | 0.3103 | 27.2262 | 0.7074 |
| pp-cem-Clean-C0_100k-cellpose | PP2_Ortho_iso | ME2_11_VOLUMES | 0.7924 | 0.7078 | 0.5363 | 0.7846 | 0.6380 | 0.5197 | 0.3926 | 19.3800 | 0.7002 |
| pp-cem-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | ME2_11_VOLUMES | 0.7928 | 0.7086 | 0.5589 | 0.7866 | 0.6635 | 0.5509 | 0.4181 | 11.9282 | 0.6445 |
| pp-cem-Clean-C0_100k-cellpose | PP4_ContextProp | ME2_11_VOLUMES | 0.7924 | 0.7078 | 0.5363 | 0.7846 | 0.6380 | 0.5197 | 0.3926 | 19.3800 | 0.7002 |
| pp-cem-Clean-C0_100k-cellpose | PP0_Base2D | ME2_8_SUBSETS | 0.8353 | 0.7543 | 0.5633 | 0.7964 | 0.6741 | 0.5458 | 0.4044 | 23.6320 | 0.7541 |
| pp-cem-Clean-C0_100k-cellpose | PP1_ZSmooth | ME2_8_SUBSETS | 0.8392 | 0.7600 | 0.5703 | 0.7993 | 0.6801 | 0.5532 | 0.4136 | 23.1498 | 0.7664 |
| pp-cem-Clean-C0_100k-cellpose | PP2_Ortho_all | ME2_8_SUBSETS | 0.8218 | 0.7339 | 0.4726 | 0.7986 | 0.5633 | 0.4363 | 0.3280 | 32.2797 | 0.7653 |
| pp-cem-Clean-C0_100k-cellpose | PP2_Ortho_iso | ME2_8_SUBSETS | 0.8392 | 0.7600 | 0.5703 | 0.7993 | 0.6801 | 0.5532 | 0.4136 | 23.1498 | 0.7664 |
| pp-cem-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | ME2_8_SUBSETS | 0.8396 | 0.7605 | 0.5966 | 0.8012 | 0.7103 | 0.5897 | 0.4417 | 12.4818 | 0.7073 |
| pp-cem-Clean-C0_100k-cellpose | PP4_ContextProp | ME2_8_SUBSETS | 0.8392 | 0.7600 | 0.5703 | 0.7993 | 0.6801 | 0.5532 | 0.4136 | 23.1498 | 0.7664 |
| pp-cem-Clean-C0_100k-cellpose | PP0_TEM100_2D | TEM-100 | 0.8658 | 0.7778 | 0.5592 | 0.8694 | 0.6382 | 0.5122 | 0.4272 | 24.9700 | — |
| pp-cem-Clean-C0_100k-panoptic | PP0_Base2D | MB1_6_VOLUMES | 0.7560 | 0.6542 | 0.4964 | 0.7714 | 0.5969 | 0.4667 | 0.3390 | 4.2568 | 0.4128 |
| pp-cem-Clean-C0_100k-panoptic | PP1_ZSmooth | MB1_6_VOLUMES | 0.7607 | 0.6615 | 0.5049 | 0.7719 | 0.6053 | 0.4763 | 0.3475 | 4.2127 | 0.4040 |
| pp-cem-Clean-C0_100k-panoptic | PP2_Ortho_all | MB1_6_VOLUMES | 0.7618 | 0.6712 | 0.5113 | 0.7536 | 0.6178 | 0.4980 | 0.3543 | 4.1173 | 0.4125 |
| pp-cem-Clean-C0_100k-panoptic | PP2_Ortho_iso | MB1_6_VOLUMES | 0.7621 | 0.6639 | 0.5103 | 0.7700 | 0.6129 | 0.4864 | 0.3534 | 3.9824 | 0.4040 |
| pp-cem-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | MB1_6_VOLUMES | 0.7707 | 0.6727 | 0.5296 | 0.7661 | 0.6331 | 0.5123 | 0.3791 | 3.6088 | 0.2281 |
| pp-cem-Clean-C0_100k-panoptic | PP4_ContextProp | MB1_6_VOLUMES | 0.7607 | 0.6615 | 0.5049 | 0.7719 | 0.6053 | 0.4763 | 0.3475 | 4.2127 | 0.4040 |
| pp-cem-Clean-C0_100k-panoptic | PP0_Base2D | ME2_10_VOLUMES | 0.7968 | 0.7061 | 0.4897 | 0.7588 | 0.6045 | 0.4774 | 0.3121 | 21.8401 | 0.7096 |
| pp-cem-Clean-C0_100k-panoptic | PP1_ZSmooth | ME2_10_VOLUMES | 0.8021 | 0.7134 | 0.4961 | 0.7620 | 0.6113 | 0.4848 | 0.3178 | 21.4267 | 0.7115 |
| pp-cem-Clean-C0_100k-panoptic | PP2_Ortho_all | ME2_10_VOLUMES | 0.7939 | 0.6939 | 0.4993 | 0.7711 | 0.6143 | 0.4844 | 0.3215 | 18.4667 | 0.7266 |
| pp-cem-Clean-C0_100k-panoptic | PP2_Ortho_iso | ME2_10_VOLUMES | 0.8021 | 0.7134 | 0.4961 | 0.7620 | 0.6113 | 0.4848 | 0.3178 | 21.4267 | 0.7115 |
| pp-cem-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | ME2_10_VOLUMES | 0.8049 | 0.7146 | 0.4949 | 0.7632 | 0.6040 | 0.4838 | 0.3309 | 13.0974 | 0.5819 |
| pp-cem-Clean-C0_100k-panoptic | PP4_ContextProp | ME2_10_VOLUMES | 0.8021 | 0.7134 | 0.4961 | 0.7620 | 0.6113 | 0.4848 | 0.3178 | 21.4267 | 0.7115 |
| pp-cem-Clean-C0_100k-panoptic | PP0_Base2D | ME2_11_VOLUMES | 0.8016 | 0.7114 | 0.4899 | 0.7608 | 0.6045 | 0.4766 | 0.3180 | 20.0181 | 0.7105 |
| pp-cem-Clean-C0_100k-panoptic | PP1_ZSmooth | ME2_11_VOLUMES | 0.8068 | 0.7185 | 0.4964 | 0.7639 | 0.6114 | 0.4841 | 0.3239 | 19.6426 | 0.7123 |
| pp-cem-Clean-C0_100k-panoptic | PP2_Ortho_all | ME2_11_VOLUMES | 0.7999 | 0.7015 | 0.4972 | 0.7717 | 0.6115 | 0.4815 | 0.3230 | 16.9464 | 0.7278 |
| pp-cem-Clean-C0_100k-panoptic | PP2_Ortho_iso | ME2_11_VOLUMES | 0.8068 | 0.7185 | 0.4964 | 0.7639 | 0.6114 | 0.4841 | 0.3239 | 19.6426 | 0.7123 |
| pp-cem-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | ME2_11_VOLUMES | 0.8088 | 0.7189 | 0.4976 | 0.7651 | 0.6075 | 0.4861 | 0.3383 | 12.0720 | 0.5945 |
| pp-cem-Clean-C0_100k-panoptic | PP4_ContextProp | ME2_11_VOLUMES | 0.8068 | 0.7185 | 0.4964 | 0.7639 | 0.6114 | 0.4841 | 0.3239 | 19.6426 | 0.7123 |
| pp-cem-Clean-C0_100k-panoptic | PP0_Base2D | ME2_8_SUBSETS | 0.8377 | 0.7534 | 0.5111 | 0.7697 | 0.6333 | 0.4968 | 0.3257 | 24.1540 | 0.7803 |
| pp-cem-Clean-C0_100k-panoptic | PP1_ZSmooth | ME2_8_SUBSETS | 0.8430 | 0.7609 | 0.5179 | 0.7723 | 0.6407 | 0.5050 | 0.3320 | 23.5624 | 0.7827 |
| pp-cem-Clean-C0_100k-panoptic | PP2_Ortho_all | ME2_8_SUBSETS | 0.8313 | 0.7395 | 0.5186 | 0.7809 | 0.6391 | 0.5023 | 0.3334 | 19.9985 | 0.7897 |
| pp-cem-Clean-C0_100k-panoptic | PP2_Ortho_iso | ME2_8_SUBSETS | 0.8430 | 0.7609 | 0.5179 | 0.7723 | 0.6407 | 0.5050 | 0.3320 | 23.5624 | 0.7827 |
| pp-cem-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | ME2_8_SUBSETS | 0.8426 | 0.7588 | 0.5260 | 0.7760 | 0.6461 | 0.5124 | 0.3482 | 12.2190 | 0.6570 |
| pp-cem-Clean-C0_100k-panoptic | PP4_ContextProp | ME2_8_SUBSETS | 0.8430 | 0.7609 | 0.5179 | 0.7723 | 0.6407 | 0.5050 | 0.3320 | 23.5624 | 0.7827 |
| pp-cem-Clean-C0_100k-panoptic | PP0_TEM100_2D | TEM-100 | 0.8639 | 0.7751 | 0.5164 | 0.8211 | 0.6236 | 0.4812 | 0.3352 | 10.7400 | — |
| pp-joint-Clean-C0_100k-cellpose | PP0_Base2D | MB1_6_VOLUMES | 0.7506 | 0.6538 | 0.5099 | 0.7510 | 0.6136 | 0.4940 | 0.3781 | 4.0617 | 0.3934 |
| pp-joint-Clean-C0_100k-cellpose | PP1_ZSmooth | MB1_6_VOLUMES | 0.7546 | 0.6608 | 0.5117 | 0.7462 | 0.6166 | 0.4988 | 0.3812 | 4.0062 | 0.3954 |
| pp-joint-Clean-C0_100k-cellpose | PP2_Ortho_all | MB1_6_VOLUMES | 0.7523 | 0.6679 | 0.4779 | 0.7025 | 0.5825 | 0.4691 | 0.3412 | 4.7445 | 0.3875 |
| pp-joint-Clean-C0_100k-cellpose | PP2_Ortho_iso | MB1_6_VOLUMES | 0.7553 | 0.6619 | 0.4979 | 0.7430 | 0.6041 | 0.4823 | 0.3598 | 4.6052 | 0.3954 |
| pp-joint-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | MB1_6_VOLUMES | 0.7487 | 0.6544 | 0.5609 | 0.7504 | 0.6757 | 0.5719 | 0.4341 | 3.0512 | 0.3468 |
| pp-joint-Clean-C0_100k-cellpose | PP4_ContextProp | MB1_6_VOLUMES | 0.7546 | 0.6608 | 0.5117 | 0.7462 | 0.6166 | 0.4988 | 0.3812 | 4.0062 | 0.3954 |
| pp-joint-Clean-C0_100k-cellpose | PP0_Base2D | ME2_10_VOLUMES | 0.9199 | 0.8623 | 0.6905 | 0.8489 | 0.8013 | 0.6888 | 0.5454 | 19.2718 | 0.9025 |
| pp-joint-Clean-C0_100k-cellpose | PP1_ZSmooth | ME2_10_VOLUMES | 0.9251 | 0.8688 | 0.6961 | 0.8524 | 0.8069 | 0.6952 | 0.5515 | 18.5608 | 0.9101 |
| pp-joint-Clean-C0_100k-cellpose | PP2_Ortho_all | ME2_10_VOLUMES | 0.9032 | 0.8350 | 0.5979 | 0.8282 | 0.7041 | 0.5891 | 0.4512 | 25.7399 | 0.8939 |
| pp-joint-Clean-C0_100k-cellpose | PP2_Ortho_iso | ME2_10_VOLUMES | 0.9251 | 0.8688 | 0.6961 | 0.8524 | 0.8069 | 0.6952 | 0.5515 | 18.5608 | 0.9101 |
| pp-joint-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | ME2_10_VOLUMES | 0.9256 | 0.8684 | 0.7167 | 0.8577 | 0.8263 | 0.7212 | 0.5856 | 8.7714 | 0.7268 |
| pp-joint-Clean-C0_100k-cellpose | PP4_ContextProp | ME2_10_VOLUMES | 0.9251 | 0.8688 | 0.6961 | 0.8524 | 0.8069 | 0.6952 | 0.5515 | 18.5608 | 0.9101 |
| pp-joint-Clean-C0_100k-cellpose | PP0_Base2D | ME2_11_VOLUMES | 0.9149 | 0.8554 | 0.6777 | 0.8463 | 0.7869 | 0.6728 | 0.5368 | 17.6742 | 0.8896 |
| pp-joint-Clean-C0_100k-cellpose | PP1_ZSmooth | ME2_11_VOLUMES | 0.9199 | 0.8618 | 0.6838 | 0.8498 | 0.7930 | 0.6797 | 0.5432 | 17.0331 | 0.8946 |
| pp-joint-Clean-C0_100k-cellpose | PP2_Ortho_all | ME2_11_VOLUMES | 0.9001 | 0.8312 | 0.5900 | 0.8268 | 0.6946 | 0.5785 | 0.4459 | 23.5866 | 0.8818 |
| pp-joint-Clean-C0_100k-cellpose | PP2_Ortho_iso | ME2_11_VOLUMES | 0.9199 | 0.8618 | 0.6838 | 0.8498 | 0.7930 | 0.6797 | 0.5432 | 17.0331 | 0.8946 |
| pp-joint-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | ME2_11_VOLUMES | 0.9204 | 0.8617 | 0.7031 | 0.8546 | 0.8112 | 0.7040 | 0.5748 | 8.1318 | 0.7280 |
| pp-joint-Clean-C0_100k-cellpose | PP4_ContextProp | ME2_11_VOLUMES | 0.9199 | 0.8618 | 0.6838 | 0.8498 | 0.7930 | 0.6797 | 0.5432 | 17.0331 | 0.8946 |
| pp-joint-Clean-C0_100k-cellpose | PP0_Base2D | ME2_8_SUBSETS | 0.9069 | 0.8430 | 0.6563 | 0.8432 | 0.7643 | 0.6423 | 0.5105 | 23.1067 | 0.8691 |
| pp-joint-Clean-C0_100k-cellpose | PP1_ZSmooth | ME2_8_SUBSETS | 0.9130 | 0.8509 | 0.6644 | 0.8476 | 0.7721 | 0.6513 | 0.5190 | 22.2289 | 0.8759 |
| pp-joint-Clean-C0_100k-cellpose | PP2_Ortho_all | ME2_8_SUBSETS | 0.8899 | 0.8161 | 0.5614 | 0.8239 | 0.6622 | 0.5408 | 0.4153 | 29.8961 | 0.8565 |
| pp-joint-Clean-C0_100k-cellpose | PP2_Ortho_iso | ME2_8_SUBSETS | 0.9130 | 0.8509 | 0.6644 | 0.8476 | 0.7721 | 0.6513 | 0.5190 | 22.2289 | 0.8759 |
| pp-joint-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | ME2_8_SUBSETS | 0.9140 | 0.8514 | 0.6899 | 0.8523 | 0.7978 | 0.6849 | 0.5570 | 9.8830 | 0.7120 |
| pp-joint-Clean-C0_100k-cellpose | PP4_ContextProp | ME2_8_SUBSETS | 0.9130 | 0.8509 | 0.6644 | 0.8476 | 0.7721 | 0.6513 | 0.5190 | 22.2289 | 0.8759 |
| pp-joint-Clean-C0_100k-cellpose | PP0_TEM100_2D | TEM-100 | 0.8715 | 0.7865 | 0.5703 | 0.8734 | 0.6470 | 0.5181 | 0.4382 | 25.6900 | — |
| pp-joint-Clean-C0_100k-panoptic | PP0_Base2D | MB1_6_VOLUMES | 0.7240 | 0.6260 | 0.4800 | 0.7094 | 0.5872 | 0.4734 | 0.3311 | 3.8961 | 0.3081 |
| pp-joint-Clean-C0_100k-panoptic | PP1_ZSmooth | MB1_6_VOLUMES | 0.7251 | 0.6293 | 0.4783 | 0.7042 | 0.5853 | 0.4734 | 0.3306 | 3.9170 | 0.3004 |
| pp-joint-Clean-C0_100k-panoptic | PP2_Ortho_all | MB1_6_VOLUMES | 0.7130 | 0.6230 | 0.4493 | 0.6613 | 0.5589 | 0.4575 | 0.3010 | 4.3516 | 0.2832 |
| pp-joint-Clean-C0_100k-panoptic | PP2_Ortho_iso | MB1_6_VOLUMES | 0.7263 | 0.6313 | 0.4781 | 0.7010 | 0.5884 | 0.4785 | 0.3268 | 3.8513 | 0.3004 |
| pp-joint-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | MB1_6_VOLUMES | 0.7131 | 0.6154 | 0.4713 | 0.6944 | 0.5823 | 0.4696 | 0.3131 | 4.2813 | 0.1963 |
| pp-joint-Clean-C0_100k-panoptic | PP4_ContextProp | MB1_6_VOLUMES | 0.7251 | 0.6293 | 0.4783 | 0.7042 | 0.5853 | 0.4734 | 0.3306 | 3.9170 | 0.3004 |
| pp-joint-Clean-C0_100k-panoptic | PP0_Base2D | ME2_10_VOLUMES | 0.9213 | 0.8636 | 0.6667 | 0.8325 | 0.7889 | 0.6709 | 0.4949 | 9.7622 | 0.8698 |
| pp-joint-Clean-C0_100k-panoptic | PP1_ZSmooth | ME2_10_VOLUMES | 0.9265 | 0.8704 | 0.6709 | 0.8357 | 0.7920 | 0.6743 | 0.5022 | 9.4789 | 0.8713 |
| pp-joint-Clean-C0_100k-panoptic | PP2_Ortho_all | ME2_10_VOLUMES | 0.8969 | 0.8281 | 0.6102 | 0.8099 | 0.7349 | 0.6186 | 0.4339 | 6.9214 | 0.8589 |
| pp-joint-Clean-C0_100k-panoptic | PP2_Ortho_iso | ME2_10_VOLUMES | 0.9265 | 0.8704 | 0.6709 | 0.8357 | 0.7920 | 0.6743 | 0.5022 | 9.4789 | 0.8713 |
| pp-joint-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | ME2_10_VOLUMES | 0.9252 | 0.8679 | 0.6239 | 0.8361 | 0.7353 | 0.6051 | 0.4551 | 11.7125 | 0.6834 |
| pp-joint-Clean-C0_100k-panoptic | PP4_ContextProp | ME2_10_VOLUMES | 0.9265 | 0.8704 | 0.6709 | 0.8357 | 0.7920 | 0.6743 | 0.5022 | 9.4789 | 0.8713 |
| pp-joint-Clean-C0_100k-panoptic | PP0_Base2D | ME2_11_VOLUMES | 0.9160 | 0.8566 | 0.6546 | 0.8308 | 0.7743 | 0.6549 | 0.4884 | 9.0300 | 0.8580 |
| pp-joint-Clean-C0_100k-panoptic | PP1_ZSmooth | ME2_11_VOLUMES | 0.9211 | 0.8633 | 0.6593 | 0.8339 | 0.7779 | 0.6589 | 0.4959 | 8.7746 | 0.8594 |
| pp-joint-Clean-C0_100k-panoptic | PP2_Ortho_all | ME2_11_VOLUMES | 0.8943 | 0.8248 | 0.6011 | 0.8099 | 0.7227 | 0.6051 | 0.4291 | 6.4516 | 0.8499 |
| pp-joint-Clean-C0_100k-panoptic | PP2_Ortho_iso | ME2_11_VOLUMES | 0.9211 | 0.8633 | 0.6593 | 0.8339 | 0.7779 | 0.6589 | 0.4959 | 8.7746 | 0.8594 |
| pp-joint-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | ME2_11_VOLUMES | 0.9200 | 0.8612 | 0.6180 | 0.8350 | 0.7276 | 0.5973 | 0.4556 | 10.8093 | 0.6885 |
| pp-joint-Clean-C0_100k-panoptic | PP4_ContextProp | ME2_11_VOLUMES | 0.9211 | 0.8633 | 0.6593 | 0.8339 | 0.7779 | 0.6589 | 0.4959 | 8.7746 | 0.8594 |
| pp-joint-Clean-C0_100k-panoptic | PP0_Base2D | ME2_8_SUBSETS | 0.9083 | 0.8443 | 0.6332 | 0.8260 | 0.7531 | 0.6265 | 0.4604 | 11.3597 | 0.8365 |
| pp-joint-Clean-C0_100k-panoptic | PP1_ZSmooth | ME2_8_SUBSETS | 0.9139 | 0.8519 | 0.6391 | 0.8299 | 0.7575 | 0.6314 | 0.4697 | 11.0348 | 0.8384 |
| pp-joint-Clean-C0_100k-panoptic | PP2_Ortho_all | ME2_8_SUBSETS | 0.8815 | 0.8069 | 0.5725 | 0.8048 | 0.6911 | 0.5689 | 0.3986 | 7.8440 | 0.8255 |
| pp-joint-Clean-C0_100k-panoptic | PP2_Ortho_iso | ME2_8_SUBSETS | 0.9139 | 0.8519 | 0.6391 | 0.8299 | 0.7575 | 0.6314 | 0.4697 | 11.0348 | 0.8384 |
| pp-joint-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | ME2_8_SUBSETS | 0.9129 | 0.8503 | 0.5988 | 0.8313 | 0.7081 | 0.5711 | 0.4316 | 13.3093 | 0.6807 |
| pp-joint-Clean-C0_100k-panoptic | PP4_ContextProp | ME2_8_SUBSETS | 0.9139 | 0.8519 | 0.6391 | 0.8299 | 0.7575 | 0.6314 | 0.4697 | 11.0348 | 0.8384 |
| pp-joint-Clean-C0_100k-panoptic | PP0_TEM100_2D | TEM-100 | 0.8738 | 0.7873 | 0.6018 | 0.8165 | 0.7212 | 0.5913 | 0.4106 | 4.2700 | — |

## 重点卷

| 实验 | 档位 | 分组 / 卷 | dice | iou | PQ | SQ | RQ | AP50 | AP75 | MAE | sep_rate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pp-cem-Clean-C0_100k-cellpose | PP0_Base2D | jiang25_vol0 | 0.8361 | 0.7187 | 0.5125 | 0.7525 | 0.6810 | 0.5177 | 0.2400 | 54.9600 | 0.5806 |
| pp-cem-Clean-C0_100k-cellpose | PP1_ZSmooth | jiang25_vol0 | 0.8441 | 0.7305 | 0.5309 | 0.7638 | 0.6950 | 0.5340 | 0.2730 | 50.9800 | 0.6935 |
| pp-cem-Clean-C0_100k-cellpose | PP2_Ortho_all | jiang25_vol0 | 0.6005 | 0.4337 | 0.1528 | 0.7188 | 0.2125 | 0.1218 | 0.0491 | 38.3500 | 0.5484 |
| pp-cem-Clean-C0_100k-cellpose | PP2_Ortho_iso | jiang25_vol0 | 0.8441 | 0.7305 | 0.5309 | 0.7638 | 0.6950 | 0.5340 | 0.2730 | 50.9800 | 0.6935 |
| pp-cem-Clean-C0_100k-cellpose | PP4_ContextProp | jiang25_vol0 | 0.8441 | 0.7305 | 0.5309 | 0.7638 | 0.6950 | 0.5340 | 0.2730 | 50.9800 | 0.6935 |
| pp-cem-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | jiang25_vol0 | 0.8476 | 0.7358 | 0.5466 | 0.7663 | 0.7133 | 0.5556 | 0.2878 | 37.8300 | 0.5968 |
| pp-cem-Clean-C0_100k-cellpose | PP0_Base2D | muller21_low_c3 | 0.3513 | 0.2444 | 0.1585 | 0.5875 | 0.1971 | 0.1380 | 0.0945 | 21.6908 | 0.1178 |
| pp-cem-Clean-C0_100k-cellpose | PP1_ZSmooth | muller21_low_c3 | 0.3458 | 0.2410 | 0.1558 | 0.5860 | 0.1922 | 0.1351 | 0.0951 | 22.3388 | 0.1093 |
| pp-cem-Clean-C0_100k-cellpose | PP2_Ortho_all | muller21_low_c3 | 0.3543 | 0.2474 | 0.1522 | 0.5640 | 0.1873 | 0.1325 | 0.0932 | 20.7763 | 0.1411 |
| pp-cem-Clean-C0_100k-cellpose | PP2_Ortho_iso | muller21_low_c3 | 0.3458 | 0.2410 | 0.1558 | 0.5860 | 0.1922 | 0.1351 | 0.0951 | 22.3388 | 0.1093 |
| pp-cem-Clean-C0_100k-cellpose | PP4_ContextProp | muller21_low_c3 | 0.3458 | 0.2410 | 0.1558 | 0.5860 | 0.1922 | 0.1351 | 0.0951 | 22.3388 | 0.1093 |
| pp-cem-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | muller21_low_c3 | 0.3273 | 0.2281 | 0.1606 | 0.5886 | 0.1983 | 0.1389 | 0.0975 | 23.3531 | 0.1027 |
| pp-cem-Clean-C0_100k-cellpose | PP0_Base2D | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9510 | 0.9067 | 0.5457 | 0.8551 | 0.6380 | 0.4702 | 0.3662 | 75.0430 | 0.9389 |
| pp-cem-Clean-C0_100k-cellpose | PP1_ZSmooth | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9516 | 0.9078 | 0.5433 | 0.8554 | 0.6350 | 0.4670 | 0.3637 | 76.2969 | 0.9382 |
| pp-cem-Clean-C0_100k-cellpose | PP2_Ortho_all | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9573 | 0.9182 | 0.5512 | 0.8572 | 0.6429 | 0.4756 | 0.3702 | 81.3281 | 0.9477 |
| pp-cem-Clean-C0_100k-cellpose | PP2_Ortho_iso | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9516 | 0.9078 | 0.5433 | 0.8554 | 0.6350 | 0.4670 | 0.3637 | 76.2969 | 0.9382 |
| pp-cem-Clean-C0_100k-cellpose | PP4_ContextProp | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9516 | 0.9078 | 0.5433 | 0.8554 | 0.6350 | 0.4670 | 0.3637 | 76.2969 | 0.9382 |
| pp-cem-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9451 | 0.8960 | 0.6561 | 0.8632 | 0.7600 | 0.6142 | 0.4893 | 30.9844 | 0.9282 |
| pp-cem-Clean-C0_100k-cellpose | PP0_Base2D | salivary_gland | 0.3169 | 0.2171 | 0.1504 | 0.5021 | 0.1956 | 0.1327 | 0.0765 | 4.8738 | 0.2354 |
| pp-cem-Clean-C0_100k-cellpose | PP1_ZSmooth | salivary_gland | 0.3080 | 0.2121 | 0.1492 | 0.4893 | 0.1904 | 0.1312 | 0.0808 | 5.5857 | 0.2156 |
| pp-cem-Clean-C0_100k-cellpose | PP2_Ortho_all | salivary_gland | 0.2779 | 0.1941 | 0.1027 | 0.3488 | 0.1209 | 0.0941 | 0.0737 | 5.7706 | 0.1647 |
| pp-cem-Clean-C0_100k-cellpose | PP2_Ortho_iso | salivary_gland | 0.3080 | 0.2121 | 0.1492 | 0.4893 | 0.1904 | 0.1312 | 0.0808 | 5.5857 | 0.2156 |
| pp-cem-Clean-C0_100k-cellpose | PP4_ContextProp | salivary_gland | 0.3080 | 0.2121 | 0.1492 | 0.4893 | 0.1904 | 0.1312 | 0.0808 | 5.5857 | 0.2156 |
| pp-cem-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | salivary_gland | 0.2882 | 0.1996 | 0.1567 | 0.4972 | 0.2009 | 0.1383 | 0.0828 | 6.3817 | 0.1774 |
| pp-cem-Clean-C0_100k-panoptic | PP0_Base2D | jiang25_vol0 | 0.8268 | 0.7050 | 0.4460 | 0.7202 | 0.6192 | 0.4496 | 0.1552 | 71.6700 | 0.7097 |
| pp-cem-Clean-C0_100k-panoptic | PP1_ZSmooth | jiang25_vol0 | 0.8387 | 0.7224 | 0.4595 | 0.7245 | 0.6341 | 0.4656 | 0.1682 | 67.7500 | 0.7258 |
| pp-cem-Clean-C0_100k-panoptic | PP2_Ortho_all | jiang25_vol0 | 0.6313 | 0.4646 | 0.4141 | 0.7348 | 0.5624 | 0.3932 | 0.1702 | 40.5000 | 0.6774 |
| pp-cem-Clean-C0_100k-panoptic | PP2_Ortho_iso | jiang25_vol0 | 0.8387 | 0.7224 | 0.4595 | 0.7245 | 0.6341 | 0.4656 | 0.1682 | 67.7500 | 0.7258 |
| pp-cem-Clean-C0_100k-panoptic | PP4_ContextProp | jiang25_vol0 | 0.8387 | 0.7224 | 0.4595 | 0.7245 | 0.6341 | 0.4656 | 0.1682 | 67.7500 | 0.7258 |
| pp-cem-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | jiang25_vol0 | 0.8296 | 0.7090 | 0.4727 | 0.7285 | 0.6487 | 0.4816 | 0.1803 | 44.2100 | 0.5806 |
| pp-cem-Clean-C0_100k-panoptic | PP0_Base2D | muller21_low_c3 | 0.4361 | 0.3020 | 0.1939 | 0.6195 | 0.2585 | 0.1736 | 0.0885 | 19.3575 | 0.1670 |
| pp-cem-Clean-C0_100k-panoptic | PP1_ZSmooth | muller21_low_c3 | 0.4376 | 0.3048 | 0.1958 | 0.6281 | 0.2585 | 0.1744 | 0.0935 | 19.6732 | 0.1627 |
| pp-cem-Clean-C0_100k-panoptic | PP2_Ortho_all | muller21_low_c3 | 0.4772 | 0.3391 | 0.2121 | 0.6396 | 0.2797 | 0.1899 | 0.1014 | 18.6974 | 0.2391 |
| pp-cem-Clean-C0_100k-panoptic | PP2_Ortho_iso | muller21_low_c3 | 0.4376 | 0.3048 | 0.1958 | 0.6281 | 0.2585 | 0.1744 | 0.0935 | 19.6732 | 0.1627 |
| pp-cem-Clean-C0_100k-panoptic | PP4_ContextProp | muller21_low_c3 | 0.4376 | 0.3048 | 0.1958 | 0.6281 | 0.2585 | 0.1744 | 0.0935 | 19.6732 | 0.1627 |
| pp-cem-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | muller21_low_c3 | 0.4608 | 0.3261 | 0.1601 | 0.6061 | 0.2086 | 0.1431 | 0.0820 | 22.5833 | 0.1180 |
| pp-cem-Clean-C0_100k-panoptic | PP0_Base2D | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9451 | 0.8960 | 0.4538 | 0.8038 | 0.5643 | 0.3949 | 0.2587 | 62.7969 | 0.9467 |
| pp-cem-Clean-C0_100k-panoptic | PP1_ZSmooth | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9458 | 0.8972 | 0.4551 | 0.8045 | 0.5655 | 0.3961 | 0.2599 | 62.6445 | 0.9474 |
| pp-cem-Clean-C0_100k-panoptic | PP2_Ortho_all | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9548 | 0.9135 | 0.4661 | 0.8054 | 0.5784 | 0.4087 | 0.2671 | 63.8867 | 0.9572 |
| pp-cem-Clean-C0_100k-panoptic | PP2_Ortho_iso | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9458 | 0.8972 | 0.4551 | 0.8045 | 0.5655 | 0.3961 | 0.2599 | 62.6445 | 0.9474 |
| pp-cem-Clean-C0_100k-panoptic | PP4_ContextProp | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9458 | 0.8972 | 0.4551 | 0.8045 | 0.5655 | 0.3961 | 0.2599 | 62.6445 | 0.9474 |
| pp-cem-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9420 | 0.8904 | 0.5354 | 0.8164 | 0.6559 | 0.4894 | 0.3324 | 9.3750 | 0.8604 |
| pp-cem-Clean-C0_100k-panoptic | PP0_Base2D | salivary_gland | 0.3181 | 0.2150 | 0.1524 | 0.4826 | 0.1986 | 0.1386 | 0.0771 | 5.1714 | 0.2516 |
| pp-cem-Clean-C0_100k-panoptic | PP1_ZSmooth | salivary_gland | 0.3169 | 0.2168 | 0.1543 | 0.4757 | 0.1995 | 0.1399 | 0.0812 | 5.5190 | 0.2444 |
| pp-cem-Clean-C0_100k-panoptic | PP2_Ortho_all | salivary_gland | 0.2813 | 0.1964 | 0.1353 | 0.4295 | 0.1695 | 0.1238 | 0.0798 | 6.0849 | 0.2361 |
| pp-cem-Clean-C0_100k-panoptic | PP2_Ortho_iso | salivary_gland | 0.3169 | 0.2168 | 0.1543 | 0.4757 | 0.1995 | 0.1399 | 0.0812 | 5.5190 | 0.2444 |
| pp-cem-Clean-C0_100k-panoptic | PP4_ContextProp | salivary_gland | 0.3169 | 0.2168 | 0.1543 | 0.4757 | 0.1995 | 0.1399 | 0.0812 | 5.5190 | 0.2444 |
| pp-cem-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | salivary_gland | 0.3513 | 0.2474 | 0.1406 | 0.4331 | 0.1814 | 0.1285 | 0.0756 | 7.1786 | 0.1478 |
| pp-joint-Clean-C0_100k-cellpose | PP0_Base2D | jiang25_vol0 | 0.8886 | 0.7999 | 0.5660 | 0.8294 | 0.6823 | 0.5190 | 0.3817 | 69.0500 | 0.7258 |
| pp-joint-Clean-C0_100k-cellpose | PP1_ZSmooth | jiang25_vol0 | 0.8993 | 0.8173 | 0.5844 | 0.8354 | 0.6995 | 0.5392 | 0.4038 | 62.8400 | 0.7903 |
| pp-joint-Clean-C0_100k-cellpose | PP2_Ortho_all | jiang25_vol0 | 0.7052 | 0.5472 | 0.1630 | 0.7258 | 0.2226 | 0.1295 | 0.0598 | 59.8900 | 0.5806 |
| pp-joint-Clean-C0_100k-cellpose | PP2_Ortho_iso | jiang25_vol0 | 0.8993 | 0.8173 | 0.5844 | 0.8354 | 0.6995 | 0.5392 | 0.4038 | 62.8400 | 0.7903 |
| pp-joint-Clean-C0_100k-cellpose | PP4_ContextProp | jiang25_vol0 | 0.8993 | 0.8173 | 0.5844 | 0.8354 | 0.6995 | 0.5392 | 0.4038 | 62.8400 | 0.7903 |
| pp-joint-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | jiang25_vol0 | 0.9018 | 0.8214 | 0.6101 | 0.8396 | 0.7266 | 0.5718 | 0.4377 | 45.4600 | 0.6774 |
| pp-joint-Clean-C0_100k-cellpose | PP0_Base2D | muller21_low_c3 | 0.9297 | 0.8743 | 0.7183 | 0.8523 | 0.8384 | 0.7347 | 0.5789 | 4.3947 | 0.9549 |
| pp-joint-Clean-C0_100k-cellpose | PP1_ZSmooth | muller21_low_c3 | 0.9305 | 0.8756 | 0.7197 | 0.8523 | 0.8401 | 0.7368 | 0.5803 | 4.3279 | 0.9556 |
| pp-joint-Clean-C0_100k-cellpose | PP2_Ortho_all | muller21_low_c3 | 0.9339 | 0.8808 | 0.7235 | 0.8513 | 0.8454 | 0.7447 | 0.5848 | 5.0428 | 0.9624 |
| pp-joint-Clean-C0_100k-cellpose | PP2_Ortho_iso | muller21_low_c3 | 0.9305 | 0.8756 | 0.7197 | 0.8523 | 0.8401 | 0.7368 | 0.5803 | 4.3279 | 0.9556 |
| pp-joint-Clean-C0_100k-cellpose | PP4_ContextProp | muller21_low_c3 | 0.9305 | 0.8756 | 0.7197 | 0.8523 | 0.8401 | 0.7368 | 0.5803 | 4.3279 | 0.9556 |
| pp-joint-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | muller21_low_c3 | 0.9289 | 0.8731 | 0.7623 | 0.8633 | 0.8769 | 0.7960 | 0.6739 | 2.3925 | 0.8279 |
| pp-joint-Clean-C0_100k-cellpose | PP0_Base2D | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9548 | 0.9137 | 0.5746 | 0.8563 | 0.6708 | 0.5065 | 0.3948 | 73.3906 | 0.9521 |
| pp-joint-Clean-C0_100k-cellpose | PP1_ZSmooth | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9553 | 0.9146 | 0.5735 | 0.8568 | 0.6692 | 0.5048 | 0.3946 | 73.9805 | 0.9525 |
| pp-joint-Clean-C0_100k-cellpose | PP2_Ortho_all | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9567 | 0.9171 | 0.5760 | 0.8564 | 0.6724 | 0.5086 | 0.3949 | 75.5352 | 0.9554 |
| pp-joint-Clean-C0_100k-cellpose | PP2_Ortho_iso | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9553 | 0.9146 | 0.5735 | 0.8568 | 0.6692 | 0.5048 | 0.3946 | 73.9805 | 0.9525 |
| pp-joint-Clean-C0_100k-cellpose | PP4_ContextProp | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9553 | 0.9146 | 0.5735 | 0.8568 | 0.6692 | 0.5048 | 0.3946 | 73.9805 | 0.9525 |
| pp-joint-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9495 | 0.9039 | 0.7537 | 0.8687 | 0.8673 | 0.7670 | 0.6233 | 3.8516 | 0.8685 |
| pp-joint-Clean-C0_100k-cellpose | PP0_Base2D | salivary_gland | 0.2545 | 0.1757 | 0.1129 | 0.3753 | 0.1453 | 0.1064 | 0.0613 | 6.2500 | 0.1759 |
| pp-joint-Clean-C0_100k-cellpose | PP1_ZSmooth | salivary_gland | 0.2469 | 0.1723 | 0.1092 | 0.3564 | 0.1388 | 0.1036 | 0.0625 | 6.7635 | 0.1633 |
| pp-joint-Clean-C0_100k-cellpose | PP2_Ortho_all | salivary_gland | 0.1865 | 0.1330 | 0.0732 | 0.1800 | 0.0820 | 0.0719 | 0.0611 | 7.0000 | 0.0833 |
| pp-joint-Clean-C0_100k-cellpose | PP2_Ortho_iso | salivary_gland | 0.2469 | 0.1723 | 0.1092 | 0.3564 | 0.1388 | 0.1036 | 0.0625 | 6.7635 | 0.1633 |
| pp-joint-Clean-C0_100k-cellpose | PP4_ContextProp | salivary_gland | 0.2469 | 0.1723 | 0.1092 | 0.3564 | 0.1388 | 0.1036 | 0.0625 | 6.7635 | 0.1633 |
| pp-joint-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | salivary_gland | 0.2289 | 0.1606 | 0.1163 | 0.3707 | 0.1501 | 0.1106 | 0.0634 | 7.4357 | 0.1442 |
| pp-joint-Clean-C0_100k-panoptic | PP0_Base2D | jiang25_vol0 | 0.8793 | 0.7848 | 0.5551 | 0.8090 | 0.6860 | 0.5236 | 0.3449 | 47.2400 | 0.6452 |
| pp-joint-Clean-C0_100k-panoptic | PP1_ZSmooth | jiang25_vol0 | 0.8931 | 0.8070 | 0.5738 | 0.8212 | 0.6986 | 0.5384 | 0.3765 | 45.3500 | 0.6613 |
| pp-joint-Clean-C0_100k-panoptic | PP2_Ortho_all | jiang25_vol0 | 0.6430 | 0.4783 | 0.1998 | 0.7135 | 0.2790 | 0.1666 | 0.0654 | 20.2700 | 0.5484 |
| pp-joint-Clean-C0_100k-panoptic | PP2_Ortho_iso | jiang25_vol0 | 0.8931 | 0.8070 | 0.5738 | 0.8212 | 0.6986 | 0.5384 | 0.3765 | 45.3500 | 0.6613 |
| pp-joint-Clean-C0_100k-panoptic | PP4_ContextProp | jiang25_vol0 | 0.8931 | 0.8070 | 0.5738 | 0.8212 | 0.6986 | 0.5384 | 0.3765 | 45.3500 | 0.6613 |
| pp-joint-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | jiang25_vol0 | 0.8952 | 0.8105 | 0.5516 | 0.8192 | 0.6729 | 0.5089 | 0.3545 | 23.4200 | 0.5161 |
| pp-joint-Clean-C0_100k-panoptic | PP0_Base2D | muller21_low_c3 | 0.9297 | 0.8736 | 0.6993 | 0.8395 | 0.8278 | 0.7200 | 0.5422 | 4.0219 | 0.9107 |
| pp-joint-Clean-C0_100k-panoptic | PP1_ZSmooth | muller21_low_c3 | 0.9306 | 0.8752 | 0.7001 | 0.8401 | 0.8280 | 0.7203 | 0.5434 | 3.9463 | 0.9106 |
| pp-joint-Clean-C0_100k-panoptic | PP2_Ortho_all | muller21_low_c3 | 0.9346 | 0.8812 | 0.7046 | 0.8395 | 0.8322 | 0.7277 | 0.5503 | 4.0296 | 0.9114 |
| pp-joint-Clean-C0_100k-panoptic | PP2_Ortho_iso | muller21_low_c3 | 0.9306 | 0.8752 | 0.7001 | 0.8401 | 0.8280 | 0.7203 | 0.5434 | 3.9463 | 0.9106 |
| pp-joint-Clean-C0_100k-panoptic | PP4_ContextProp | muller21_low_c3 | 0.9306 | 0.8752 | 0.7001 | 0.8401 | 0.8280 | 0.7203 | 0.5434 | 3.9463 | 0.9106 |
| pp-joint-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | muller21_low_c3 | 0.9283 | 0.8717 | 0.6336 | 0.8354 | 0.7509 | 0.6233 | 0.4666 | 4.9737 | 0.6943 |
| pp-joint-Clean-C0_100k-panoptic | PP0_Base2D | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9551 | 0.9141 | 0.5425 | 0.8081 | 0.6710 | 0.5071 | 0.3239 | 11.4766 | 0.9324 |
| pp-joint-Clean-C0_100k-panoptic | PP1_ZSmooth | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9555 | 0.9149 | 0.5434 | 0.8084 | 0.6719 | 0.5080 | 0.3252 | 11.1953 | 0.9324 |
| pp-joint-Clean-C0_100k-panoptic | PP2_Ortho_all | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9574 | 0.9183 | 0.5474 | 0.8099 | 0.6757 | 0.5124 | 0.3295 | 11.1523 | 0.9333 |
| pp-joint-Clean-C0_100k-panoptic | PP2_Ortho_iso | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9555 | 0.9149 | 0.5434 | 0.8084 | 0.6719 | 0.5080 | 0.3252 | 11.1953 | 0.9324 |
| pp-joint-Clean-C0_100k-panoptic | PP4_ContextProp | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9555 | 0.9149 | 0.5434 | 0.8084 | 0.6719 | 0.5080 | 0.3252 | 11.1953 | 0.9324 |
| pp-joint-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9518 | 0.9082 | 0.4860 | 0.8210 | 0.5921 | 0.4239 | 0.2935 | 40.5430 | 0.7821 |
| pp-joint-Clean-C0_100k-panoptic | PP0_Base2D | salivary_gland | 0.1751 | 0.1253 | 0.0875 | 0.2463 | 0.1033 | 0.0843 | 0.0635 | 9.0302 | 0.0440 |
| pp-joint-Clean-C0_100k-panoptic | PP1_ZSmooth | salivary_gland | 0.1641 | 0.1191 | 0.0820 | 0.2222 | 0.0947 | 0.0793 | 0.0628 | 9.2389 | 0.0364 |
| pp-joint-Clean-C0_100k-panoptic | PP2_Ortho_all | salivary_gland | 0.1188 | 0.0923 | 0.0648 | 0.0992 | 0.0675 | 0.0642 | 0.0613 | 9.6913 | 0.0281 |
| pp-joint-Clean-C0_100k-panoptic | PP2_Ortho_iso | salivary_gland | 0.1641 | 0.1191 | 0.0820 | 0.2222 | 0.0947 | 0.0793 | 0.0628 | 9.2389 | 0.0364 |
| pp-joint-Clean-C0_100k-panoptic | PP4_ContextProp | salivary_gland | 0.1641 | 0.1191 | 0.0820 | 0.2222 | 0.0947 | 0.0793 | 0.0628 | 9.2389 | 0.0364 |
| pp-joint-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | salivary_gland | 0.1441 | 0.1073 | 0.0795 | 0.2012 | 0.0910 | 0.0773 | 0.0621 | 9.6063 | 0.0202 |

| 实验 | 卷 | PP3−PP0 ΔPQ | PP3−PP0 ΔMAE |
| --- | --- | ---: | ---: |
| pp-cem-Clean-C0_100k-cellpose | jiang25_vol0 | +0.0341 | -17.1300 |
| pp-cem-Clean-C0_100k-cellpose | muller21_low_c3 | +0.0021 | +1.6623 |
| pp-cem-Clean-C0_100k-cellpose | openorganelle_jrc_mus-kidney_recon-1_test1 | +0.1105 | -44.0586 |
| pp-cem-Clean-C0_100k-cellpose | salivary_gland | +0.0063 | +1.5079 |
| pp-cem-Clean-C0_100k-panoptic | jiang25_vol0 | +0.0266 | -27.4600 |
| pp-cem-Clean-C0_100k-panoptic | muller21_low_c3 | -0.0339 | +3.2259 |
| pp-cem-Clean-C0_100k-panoptic | openorganelle_jrc_mus-kidney_recon-1_test1 | +0.0816 | -53.4219 |
| pp-cem-Clean-C0_100k-panoptic | salivary_gland | -0.0118 | +2.0071 |
| pp-joint-Clean-C0_100k-cellpose | jiang25_vol0 | +0.0441 | -23.5900 |
| pp-joint-Clean-C0_100k-cellpose | muller21_low_c3 | +0.0440 | -2.0022 |
| pp-joint-Clean-C0_100k-cellpose | openorganelle_jrc_mus-kidney_recon-1_test1 | +0.1791 | -69.5391 |
| pp-joint-Clean-C0_100k-cellpose | salivary_gland | +0.0034 | +1.1857 |
| pp-joint-Clean-C0_100k-panoptic | jiang25_vol0 | -0.0035 | -23.8200 |
| pp-joint-Clean-C0_100k-panoptic | muller21_low_c3 | -0.0657 | +0.9518 |
| pp-joint-Clean-C0_100k-panoptic | openorganelle_jrc_mus-kidney_recon-1_test1 | -0.0565 | +29.0664 |
| pp-joint-Clean-C0_100k-panoptic | salivary_gland | -0.0079 | +0.5762 |

## 正交面启用的卷

| 卷 | 体素间距 Z/Y/X | iso 组启用 |
| --- | --- | --- |
| c_elegans | 未知 | False |
| fly_brain | 未知 | False |
| glycolytic_muscle | 未知 | False |
| han24_neg1 | 未知 | False |
| han24_pos1 | 未知 | False |
| hela_cell | 未知 | False |
| jiang25_vol0 | 未知 | False |
| kunduri22_test01 | 未知 | False |
| lucchi_pp | [5.0, 5.0, 5.0] | True |
| me2-pyra_test01 | 未知 | False |
| muller21_high_c2 | 未知 | False |
| muller21_high_c4 | 未知 | False |
| muller21_low_c3 | 未知 | False |
| openorganelle_jrc_jurkat-1_recon-1_test1 | 未知 | False |
| openorganelle_jrc_macrophage-2_recon-1_test1 | 未知 | False |
| openorganelle_jrc_mus-kidney_recon-1_test1 | 未知 | False |
| salivary_gland | 未知 | False |

## 原生 3D 指标

| 实验 | 档位 | 分组 / 卷 | Dice3D | PQ3D | AP50_3D | AP75_3D | MAE3D |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| official-official-official-official | Official_MitoNet_v1_3D | c_elegans | 0.6298 | 0.2257 | 0.1861 | 0.0838 | 55.0000 |
| official-official-official-official | Official_MitoNet_v1_3D | fly_brain | 0.9477 | 0.8248 | 0.8866 | 0.7767 | 1.0000 |
| official-official-official-official | Official_MitoNet_v1_3D | glycolytic_muscle | 0.9162 | 0.5729 | 0.5574 | 0.3971 | 18.0000 |
| official-official-official-official | Official_MitoNet_v1_3D | han24_neg1 | 0.7190 | 0.1239 | 0.1009 | 0.0334 | 89.0000 |
| official-official-official-official | Official_MitoNet_v1_3D | han24_pos1 | 0.5385 | 0.0500 | 0.0370 | 0.0103 | 148.0000 |
| official-official-official-official | Official_MitoNet_v1_3D | hela_cell | 0.8804 | 0.5235 | 0.5044 | 0.2977 | 34.0000 |
| official-official-official-official | Official_MitoNet_v1_3D | jiang25_vol0 | 0.1817 | 0.0289 | 0.0242 | 0.0012 | 372.0000 |
| official-official-official-official | Official_MitoNet_v1_3D | kunduri22_test01 | 0.9249 | 0.1483 | 0.1095 | 0.0608 | 148.0000 |
| official-official-official-official | Official_MitoNet_v1_3D | lucchi_pp | 0.9297 | 0.6885 | 0.6304 | 0.6304 | 9.0000 |
| official-official-official-official | Official_MitoNet_v1_3D | me2-pyra_test01 | 0.8651 | 0.2116 | 0.1509 | 0.1091 | 48.0000 |
| official-official-official-official | Official_MitoNet_v1_3D | muller21_high_c2 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 99.0000 |
| official-official-official-official | Official_MitoNet_v1_3D | muller21_high_c4 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 273.0000 |
| official-official-official-official | Official_MitoNet_v1_3D | muller21_low_c3 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 209.0000 |
| official-official-official-official | Official_MitoNet_v1_3D | openorganelle_jrc_jurkat-1_recon-1_test1 | 0.0058 | 0.0000 | 0.0000 | 0.0000 | 144.0000 |
| official-official-official-official | Official_MitoNet_v1_3D | openorganelle_jrc_macrophage-2_recon-1_test1 | 0.8166 | 0.2271 | 0.1766 | 0.0969 | 161.0000 |
| official-official-official-official | Official_MitoNet_v1_3D | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9417 | 0.3170 | 0.2505 | 0.1688 | 316.0000 |
| official-official-official-official | Official_MitoNet_v1_3D | salivary_gland | 0.0782 | 0.0000 | 0.0000 | 0.0000 | 34.0000 |
| pp-cem-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | c_elegans | 0.7145 | 0.2474 | 0.2073 | 0.0769 | 176.0000 |
| pp-cem-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | fly_brain | 0.9303 | 0.6759 | 0.6720 | 0.5255 | 27.0000 |
| pp-cem-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | glycolytic_muscle | 0.8170 | 0.2425 | 0.1962 | 0.1003 | 231.0000 |
| pp-cem-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | han24_neg1 | 0.9361 | 0.5398 | 0.4887 | 0.3624 | 134.0000 |
| pp-cem-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | han24_pos1 | 0.9259 | 0.5636 | 0.5324 | 0.3891 | 99.0000 |
| pp-cem-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | hela_cell | 0.8112 | 0.1842 | 0.1506 | 0.0605 | 162.0000 |
| pp-cem-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | jiang25_vol0 | 0.8478 | 0.3570 | 0.3134 | 0.1564 | 821.0000 |
| pp-cem-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | kunduri22_test01 | 0.9443 | 0.1924 | 0.1288 | 0.1000 | 1045.0000 |
| pp-cem-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | lucchi_pp | 0.9269 | 0.4201 | 0.3265 | 0.2871 | 64.0000 |
| pp-cem-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | me2-pyra_test01 | 0.9082 | 0.2394 | 0.1765 | 0.1429 | 86.0000 |
| pp-cem-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | muller21_high_c2 | 0.6028 | 0.0382 | 0.0293 | 0.0066 | 1059.0000 |
| pp-cem-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | muller21_high_c4 | 0.6414 | 0.0470 | 0.0382 | 0.0064 | 759.0000 |
| pp-cem-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | muller21_low_c3 | 0.3498 | 0.0192 | 0.0154 | 0.0030 | 373.0000 |
| pp-cem-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | openorganelle_jrc_jurkat-1_recon-1_test1 | 0.8403 | 0.3391 | 0.2971 | 0.1436 | 156.0000 |
| pp-cem-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | openorganelle_jrc_macrophage-2_recon-1_test1 | 0.9189 | 0.3756 | 0.3099 | 0.2112 | 206.0000 |
| pp-cem-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9450 | 0.2748 | 0.1957 | 0.1561 | 1588.0000 |
| pp-cem-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | salivary_gland | 0.3069 | 0.0032 | 0.0029 | 0.0000 | 773.0000 |
| pp-cem-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | c_elegans | 0.7366 | 0.2054 | 0.1683 | 0.0650 | 108.0000 |
| pp-cem-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | fly_brain | 0.9226 | 0.6334 | 0.6241 | 0.4400 | 34.0000 |
| pp-cem-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | glycolytic_muscle | 0.8783 | 0.2781 | 0.2273 | 0.1020 | 116.0000 |
| pp-cem-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | han24_neg1 | 0.9337 | 0.4784 | 0.4282 | 0.2989 | 157.0000 |
| pp-cem-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | han24_pos1 | 0.9235 | 0.5047 | 0.4840 | 0.2795 | 110.0000 |
| pp-cem-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | hela_cell | 0.8311 | 0.2269 | 0.1898 | 0.0620 | 121.0000 |
| pp-cem-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | jiang25_vol0 | 0.8299 | 0.2860 | 0.2504 | 0.0796 | 922.0000 |
| pp-cem-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | kunduri22_test01 | 0.9481 | 0.2854 | 0.2142 | 0.1520 | 326.0000 |
| pp-cem-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | lucchi_pp | 0.9278 | 0.3217 | 0.2313 | 0.2132 | 99.0000 |
| pp-cem-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | me2-pyra_test01 | 0.8975 | 0.1937 | 0.1455 | 0.1053 | 115.0000 |
| pp-cem-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | muller21_high_c2 | 0.6379 | 0.0299 | 0.0236 | 0.0017 | 583.0000 |
| pp-cem-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | muller21_high_c4 | 0.6739 | 0.0243 | 0.0198 | 0.0000 | 487.0000 |
| pp-cem-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | muller21_low_c3 | 0.4807 | 0.0116 | 0.0090 | 0.0011 | 279.0000 |
| pp-cem-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | openorganelle_jrc_jurkat-1_recon-1_test1 | 0.8332 | 0.3012 | 0.2550 | 0.1330 | 145.0000 |
| pp-cem-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | openorganelle_jrc_macrophage-2_recon-1_test1 | 0.9088 | 0.2372 | 0.1843 | 0.1134 | 260.0000 |
| pp-cem-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9419 | 0.3329 | 0.2659 | 0.1802 | 592.0000 |
| pp-cem-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | salivary_gland | 0.3695 | 0.0031 | 0.0025 | 0.0000 | 550.0000 |
| pp-joint-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | c_elegans | 0.7340 | 0.2479 | 0.2152 | 0.0704 | 111.0000 |
| pp-joint-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | fly_brain | 0.9168 | 0.6683 | 0.6992 | 0.4823 | 27.0000 |
| pp-joint-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | glycolytic_muscle | 0.8798 | 0.4058 | 0.3641 | 0.2217 | 73.0000 |
| pp-joint-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | han24_neg1 | 0.9525 | 0.5521 | 0.4682 | 0.3804 | 48.0000 |
| pp-joint-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | han24_pos1 | 0.9507 | 0.5730 | 0.5116 | 0.4097 | 17.0000 |
| pp-joint-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | hela_cell | 0.8253 | 0.2218 | 0.1778 | 0.0853 | 182.0000 |
| pp-joint-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | jiang25_vol0 | 0.9023 | 0.4246 | 0.3399 | 0.2751 | 810.0000 |
| pp-joint-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | kunduri22_test01 | 0.9440 | 0.4816 | 0.3830 | 0.3228 | 206.0000 |
| pp-joint-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | lucchi_pp | 0.9230 | 0.4552 | 0.3647 | 0.3182 | 50.0000 |
| pp-joint-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | me2-pyra_test01 | 0.9173 | 0.2469 | 0.1778 | 0.1439 | 85.0000 |
| pp-joint-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | muller21_high_c2 | 0.9212 | 0.4528 | 0.3897 | 0.2838 | 44.0000 |
| pp-joint-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | muller21_high_c4 | 0.9449 | 0.5702 | 0.5116 | 0.3941 | 28.0000 |
| pp-joint-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | muller21_low_c3 | 0.9378 | 0.6237 | 0.5816 | 0.4732 | 72.0000 |
| pp-joint-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | openorganelle_jrc_jurkat-1_recon-1_test1 | 0.8695 | 0.4938 | 0.4722 | 0.2823 | 20.0000 |
| pp-joint-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | openorganelle_jrc_macrophage-2_recon-1_test1 | 0.9224 | 0.4258 | 0.3494 | 0.2756 | 54.0000 |
| pp-joint-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9493 | 0.5117 | 0.4219 | 0.3587 | 415.0000 |
| pp-joint-Clean-C0_100k-cellpose | PP3_3DLink_Backfill | salivary_gland | 0.2237 | 0.0015 | 0.0014 | 0.0000 | 433.0000 |
| pp-joint-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | c_elegans | 0.7118 | 0.1650 | 0.1414 | 0.0291 | 83.0000 |
| pp-joint-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | fly_brain | 0.9034 | 0.5696 | 0.5806 | 0.3067 | 14.0000 |
| pp-joint-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | glycolytic_muscle | 0.7742 | 0.1437 | 0.1178 | 0.0311 | 124.0000 |
| pp-joint-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | han24_neg1 | 0.9514 | 0.4802 | 0.4023 | 0.2996 | 143.0000 |
| pp-joint-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | han24_pos1 | 0.9512 | 0.4832 | 0.4178 | 0.2992 | 81.0000 |
| pp-joint-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | hela_cell | 0.8379 | 0.2323 | 0.1935 | 0.0792 | 123.0000 |
| pp-joint-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | jiang25_vol0 | 0.8957 | 0.3585 | 0.2903 | 0.2026 | 691.0000 |
| pp-joint-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | kunduri22_test01 | 0.9444 | 0.3534 | 0.2707 | 0.2004 | 167.0000 |
| pp-joint-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | lucchi_pp | 0.9272 | 0.5009 | 0.4348 | 0.3200 | 33.0000 |
| pp-joint-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | me2-pyra_test01 | 0.9181 | 0.2150 | 0.1513 | 0.1218 | 101.0000 |
| pp-joint-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | muller21_high_c2 | 0.9225 | 0.3340 | 0.2775 | 0.1638 | 102.0000 |
| pp-joint-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | muller21_high_c4 | 0.9459 | 0.3905 | 0.3129 | 0.2318 | 66.0000 |
| pp-joint-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | muller21_low_c3 | 0.9361 | 0.4077 | 0.3390 | 0.2404 | 91.0000 |
| pp-joint-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | openorganelle_jrc_jurkat-1_recon-1_test1 | 0.8699 | 0.3981 | 0.3522 | 0.2145 | 36.0000 |
| pp-joint-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | openorganelle_jrc_macrophage-2_recon-1_test1 | 0.9221 | 0.3291 | 0.2751 | 0.1519 | 30.0000 |
| pp-joint-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9517 | 0.3756 | 0.3001 | 0.2178 | 136.0000 |
| pp-joint-Clean-C0_100k-panoptic | PP3_3DLink_Backfill | salivary_gland | 0.1150 | 0.0000 | 0.0000 | 0.0000 | 157.0000 |
