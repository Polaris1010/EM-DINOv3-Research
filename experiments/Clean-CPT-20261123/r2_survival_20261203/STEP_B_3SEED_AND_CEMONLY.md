# Step B BoundaryFlow 三 decoder seed 与 CEM-only

联合模型共用验证锁参、CEM/ME2 监督流、预算与训练裁剪。CEM-only 模型沿用只看 CEM-val 的锁参。三 seed 只重复下游优化。

| 方法 | 数据集 | n seeds | Dice | PQ | AP75 | MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| C0_Frozen_HeadDB | cem_validation/ALL | 3 | 0.6351 ± 0.0366 | 0.5496 ± 0.0430 | 0.4436 ± 0.0406 | 1.4975 ± 0.1645 |
| C0_Frozen_HeadDB | mb1/ALL | 3 | 0.7575 ± 0.0025 | 0.5349 ± 0.0065 | 0.4074 ± 0.0091 | 4.0232 ± 0.1217 |
| C0_Frozen_HeadDB | me2/ALL_10_VOLUME | 3 | 0.9233 ± 0.0009 | 0.7146 ± 0.0016 | 0.5709 ± 0.0020 | 12.2647 ± 0.1355 |
| C0_Frozen_HeadDB | me2/ALL_11_VOLUME | 3 | 0.9180 ± 0.0007 | 0.7001 ± 0.0013 | 0.5606 ± 0.0018 | 11.3038 ± 0.1244 |
| C0_Frozen_HeadDB | me2/ALL_8_SUBSET | 3 | 0.9105 ± 0.0010 | 0.6841 ± 0.0010 | 0.5403 ± 0.0017 | 14.5031 ± 0.1911 |
| C0_LoRA4_HeadDB | cem_validation/ALL | 3 | 0.6191 ± 0.0355 | 0.5601 ± 0.0196 | 0.4572 ± 0.0233 | 1.5229 ± 0.0918 |
| C0_LoRA4_HeadDB | mb1/ALL | 3 | 0.7618 ± 0.0051 | 0.5393 ± 0.0089 | 0.4106 ± 0.0129 | 4.0902 ± 0.1667 |
| C0_LoRA4_HeadDB | me2/ALL_10_VOLUME | 3 | 0.9245 ± 0.0018 | 0.7156 ± 0.0004 | 0.5724 ± 0.0005 | 11.9207 ± 0.1300 |
| C0_LoRA4_HeadDB | me2/ALL_11_VOLUME | 3 | 0.9191 ± 0.0018 | 0.7010 ± 0.0005 | 0.5616 ± 0.0006 | 10.9870 ± 0.1159 |
| C0_LoRA4_HeadDB | me2/ALL_8_SUBSET | 3 | 0.9115 ± 0.0020 | 0.6848 ± 0.0005 | 0.5409 ± 0.0006 | 14.0668 ± 0.1408 |
| C1_Frozen_HeadDB | cem_validation/ALL | 3 | 0.6514 ± 0.0212 | 0.5665 ± 0.0108 | 0.4631 ± 0.0080 | 1.4830 ± 0.0608 |
| C1_Frozen_HeadDB | mb1/ALL | 3 | 0.7540 ± 0.0012 | 0.5360 ± 0.0053 | 0.4080 ± 0.0086 | 4.2606 ± 0.1567 |
| C1_Frozen_HeadDB | me2/ALL_10_VOLUME | 3 | 0.9237 ± 0.0011 | 0.7150 ± 0.0005 | 0.5722 ± 0.0007 | 12.0940 ± 0.0378 |
| C1_Frozen_HeadDB | me2/ALL_11_VOLUME | 3 | 0.9180 ± 0.0010 | 0.7002 ± 0.0004 | 0.5613 ± 0.0007 | 11.1504 ± 0.0333 |
| C1_Frozen_HeadDB | me2/ALL_8_SUBSET | 3 | 0.9103 ± 0.0013 | 0.6842 ± 0.0008 | 0.5409 ± 0.0014 | 14.2825 ± 0.0602 |
| C1_LoRA4_HeadDB | cem_validation/ALL | 3 | 0.6659 ± 0.0007 | 0.5721 ± 0.0103 | 0.4702 ± 0.0112 | 1.4945 ± 0.0287 |
| C1_LoRA4_HeadDB | mb1/ALL | 3 | 0.7651 ± 0.0063 | 0.5443 ± 0.0082 | 0.4189 ± 0.0117 | 4.0409 ± 0.1122 |
| C1_LoRA4_HeadDB | me2/ALL_10_VOLUME | 3 | 0.9255 ± 0.0007 | 0.7171 ± 0.0014 | 0.5740 ± 0.0018 | 11.7969 ± 0.0793 |
| C1_LoRA4_HeadDB | me2/ALL_11_VOLUME | 3 | 0.9197 ± 0.0006 | 0.7021 ± 0.0012 | 0.5631 ± 0.0015 | 10.8788 ± 0.0735 |
| C1_LoRA4_HeadDB | me2/ALL_8_SUBSET | 3 | 0.9118 ± 0.0007 | 0.6859 ± 0.0013 | 0.5427 ± 0.0015 | 13.8949 ± 0.1074 |

### 配对差值与双侧检验

| 左组减右组 | 数据集 | 指标 | 平均 Δ | paired t p | Wilcoxon p |
| --- | --- | --- | ---: | ---: | ---: |
| C1_Frozen_HeadDB − C0_Frozen_HeadDB | mb1/ALL | dice | -0.0035 | 0.1846 | 0.5000 |
| C1_Frozen_HeadDB − C0_Frozen_HeadDB | mb1/ALL | PQ | +0.0010 | 0.5854 | 0.7500 |
| C1_Frozen_HeadDB − C0_Frozen_HeadDB | mb1/ALL | AP75 | +0.0006 | 0.8204 | 1.0000 |
| C1_Frozen_HeadDB − C0_Frozen_HeadDB | mb1/ALL | MAE | +0.2374 | 0.0714 | 0.2500 |
| C1_Frozen_HeadDB − C0_Frozen_HeadDB | me2/ALL_10_VOLUME | dice | +0.0004 | 0.7789 | 1.0000 |
| C1_Frozen_HeadDB − C0_Frozen_HeadDB | me2/ALL_10_VOLUME | PQ | +0.0004 | 0.7491 | 1.0000 |
| C1_Frozen_HeadDB − C0_Frozen_HeadDB | me2/ALL_10_VOLUME | AP75 | +0.0013 | 0.4629 | 0.5000 |
| C1_Frozen_HeadDB − C0_Frozen_HeadDB | me2/ALL_10_VOLUME | MAE | -0.1707 | 0.1660 | 0.2500 |
| C1_Frozen_HeadDB − C0_Frozen_HeadDB | me2/ALL_11_VOLUME | dice | +0.0000 | 0.9635 | 1.0000 |
| C1_Frozen_HeadDB − C0_Frozen_HeadDB | me2/ALL_11_VOLUME | PQ | +0.0001 | 0.9301 | 1.0000 |
| C1_Frozen_HeadDB − C0_Frozen_HeadDB | me2/ALL_11_VOLUME | AP75 | +0.0008 | 0.5893 | 0.5000 |
| C1_Frozen_HeadDB − C0_Frozen_HeadDB | me2/ALL_11_VOLUME | MAE | -0.1534 | 0.1734 | 0.2500 |
| C1_Frozen_HeadDB − C0_Frozen_HeadDB | me2/ALL_8_SUBSET | dice | -0.0002 | 0.8845 | 1.0000 |
| C1_Frozen_HeadDB − C0_Frozen_HeadDB | me2/ALL_8_SUBSET | PQ | +0.0001 | 0.9229 | 1.0000 |
| C1_Frozen_HeadDB − C0_Frozen_HeadDB | me2/ALL_8_SUBSET | AP75 | +0.0006 | 0.7415 | 0.7500 |
| C1_Frozen_HeadDB − C0_Frozen_HeadDB | me2/ALL_8_SUBSET | MAE | -0.2206 | 0.2012 | 0.2500 |
| C1_Frozen_HeadDB − C0_Frozen_HeadDB | cem_validation/ALL | dice | +0.0163 | 0.4476 | 1.0000 |
| C1_Frozen_HeadDB − C0_Frozen_HeadDB | cem_validation/ALL | PQ | +0.0168 | 0.4632 | 0.5000 |
| C1_Frozen_HeadDB − C0_Frozen_HeadDB | cem_validation/ALL | AP75 | +0.0195 | 0.4092 | 0.5000 |
| C1_Frozen_HeadDB − C0_Frozen_HeadDB | cem_validation/ALL | MAE | -0.0144 | 0.8483 | 1.0000 |
| C1_LoRA4_HeadDB − C0_LoRA4_HeadDB | mb1/ALL | dice | +0.0033 | 0.1771 | 0.2500 |
| C1_LoRA4_HeadDB − C0_LoRA4_HeadDB | mb1/ALL | PQ | +0.0050 | 0.3000 | 0.5000 |
| C1_LoRA4_HeadDB − C0_LoRA4_HeadDB | mb1/ALL | AP75 | +0.0083 | 0.2305 | 0.2500 |
| C1_LoRA4_HeadDB − C0_LoRA4_HeadDB | mb1/ALL | MAE | -0.0493 | 0.5650 | 1.0000 |
| C1_LoRA4_HeadDB − C0_LoRA4_HeadDB | me2/ALL_10_VOLUME | dice | +0.0010 | 0.2795 | 0.2500 |
| C1_LoRA4_HeadDB − C0_LoRA4_HeadDB | me2/ALL_10_VOLUME | PQ | +0.0014 | 0.2253 | 0.2500 |
| C1_LoRA4_HeadDB − C0_LoRA4_HeadDB | me2/ALL_10_VOLUME | AP75 | +0.0016 | 0.2458 | 0.2500 |
| C1_LoRA4_HeadDB − C0_LoRA4_HeadDB | me2/ALL_10_VOLUME | MAE | -0.1238 | 0.4115 | 0.5000 |
| C1_LoRA4_HeadDB − C0_LoRA4_HeadDB | me2/ALL_11_VOLUME | dice | +0.0005 | 0.5381 | 1.0000 |
| C1_LoRA4_HeadDB − C0_LoRA4_HeadDB | me2/ALL_11_VOLUME | PQ | +0.0010 | 0.3358 | 0.2500 |
| C1_LoRA4_HeadDB − C0_LoRA4_HeadDB | me2/ALL_11_VOLUME | AP75 | +0.0015 | 0.2003 | 0.2500 |
| C1_LoRA4_HeadDB − C0_LoRA4_HeadDB | me2/ALL_11_VOLUME | MAE | -0.1082 | 0.4258 | 0.5000 |
| C1_LoRA4_HeadDB − C0_LoRA4_HeadDB | me2/ALL_8_SUBSET | dice | +0.0003 | 0.7171 | 1.0000 |
| C1_LoRA4_HeadDB − C0_LoRA4_HeadDB | me2/ALL_8_SUBSET | PQ | +0.0011 | 0.3679 | 0.2500 |
| C1_LoRA4_HeadDB − C0_LoRA4_HeadDB | me2/ALL_8_SUBSET | AP75 | +0.0018 | 0.1627 | 0.2500 |
| C1_LoRA4_HeadDB − C0_LoRA4_HeadDB | me2/ALL_8_SUBSET | MAE | -0.1719 | 0.3531 | 0.5000 |
| C1_LoRA4_HeadDB − C0_LoRA4_HeadDB | cem_validation/ALL | dice | +0.0468 | 0.1545 | 0.2500 |
| C1_LoRA4_HeadDB − C0_LoRA4_HeadDB | cem_validation/ALL | PQ | +0.0120 | 0.2011 | 0.2500 |
| C1_LoRA4_HeadDB − C0_LoRA4_HeadDB | cem_validation/ALL | AP75 | +0.0130 | 0.2604 | 0.5000 |
| C1_LoRA4_HeadDB − C0_LoRA4_HeadDB | cem_validation/ALL | MAE | -0.0284 | 0.5842 | 0.7500 |
| C0_LoRA4_HeadDB − C0_Frozen_HeadDB | mb1/ALL | dice | +0.0043 | 0.3507 | 0.5000 |
| C0_LoRA4_HeadDB − C0_Frozen_HeadDB | mb1/ALL | PQ | +0.0043 | 0.3492 | 0.5000 |
| C0_LoRA4_HeadDB − C0_Frozen_HeadDB | mb1/ALL | AP75 | +0.0032 | 0.4501 | 0.5000 |
| C0_LoRA4_HeadDB − C0_Frozen_HeadDB | mb1/ALL | MAE | +0.0670 | 0.1415 | 0.2500 |
| C0_LoRA4_HeadDB − C0_Frozen_HeadDB | me2/ALL_10_VOLUME | dice | +0.0012 | 0.4888 | 0.7500 |
| C0_LoRA4_HeadDB − C0_Frozen_HeadDB | me2/ALL_10_VOLUME | PQ | +0.0010 | 0.4218 | 0.5000 |
| C0_LoRA4_HeadDB − C0_Frozen_HeadDB | me2/ALL_10_VOLUME | AP75 | +0.0015 | 0.3354 | 0.5000 |
| C0_LoRA4_HeadDB − C0_Frozen_HeadDB | me2/ALL_10_VOLUME | MAE | -0.3440 | 0.1156 | 0.2500 |
| C0_LoRA4_HeadDB − C0_Frozen_HeadDB | me2/ALL_11_VOLUME | dice | +0.0011 | 0.4682 | 0.7500 |
| C0_LoRA4_HeadDB − C0_Frozen_HeadDB | me2/ALL_11_VOLUME | PQ | +0.0009 | 0.4026 | 0.5000 |
| C0_LoRA4_HeadDB − C0_Frozen_HeadDB | me2/ALL_11_VOLUME | AP75 | +0.0010 | 0.4402 | 0.5000 |
| C0_LoRA4_HeadDB − C0_Frozen_HeadDB | me2/ALL_11_VOLUME | MAE | -0.3168 | 0.1121 | 0.2500 |
| C0_LoRA4_HeadDB − C0_Frozen_HeadDB | me2/ALL_8_SUBSET | dice | +0.0010 | 0.5469 | 0.7500 |
| C0_LoRA4_HeadDB − C0_Frozen_HeadDB | me2/ALL_8_SUBSET | PQ | +0.0008 | 0.4503 | 0.5000 |
| C0_LoRA4_HeadDB − C0_Frozen_HeadDB | me2/ALL_8_SUBSET | AP75 | +0.0007 | 0.6259 | 0.7500 |
| C0_LoRA4_HeadDB − C0_Frozen_HeadDB | me2/ALL_8_SUBSET | MAE | -0.4363 | 0.1076 | 0.2500 |
| C0_LoRA4_HeadDB − C0_Frozen_HeadDB | cem_validation/ALL | dice | -0.0160 | 0.0723 | 0.2500 |
| C0_LoRA4_HeadDB − C0_Frozen_HeadDB | cem_validation/ALL | PQ | +0.0104 | 0.6521 | 0.7500 |
| C0_LoRA4_HeadDB − C0_Frozen_HeadDB | cem_validation/ALL | AP75 | +0.0136 | 0.5184 | 0.5000 |
| C0_LoRA4_HeadDB − C0_Frozen_HeadDB | cem_validation/ALL | MAE | +0.0254 | 0.6575 | 0.7500 |
| C1_LoRA4_HeadDB − C1_Frozen_HeadDB | mb1/ALL | dice | +0.0111 | 0.0699 | 0.2500 |
| C1_LoRA4_HeadDB − C1_Frozen_HeadDB | mb1/ALL | PQ | +0.0083 | 0.0758 | 0.2500 |
| C1_LoRA4_HeadDB − C1_Frozen_HeadDB | mb1/ALL | AP75 | +0.0109 | 0.0328 | 0.2500 |
| C1_LoRA4_HeadDB − C1_Frozen_HeadDB | mb1/ALL | MAE | -0.2197 | 0.0149 | 0.2500 |
| C1_LoRA4_HeadDB − C1_Frozen_HeadDB | me2/ALL_10_VOLUME | dice | +0.0018 | 0.0332 | 0.2500 |
| C1_LoRA4_HeadDB − C1_Frozen_HeadDB | me2/ALL_10_VOLUME | PQ | +0.0020 | 0.1446 | 0.2500 |
| C1_LoRA4_HeadDB − C1_Frozen_HeadDB | me2/ALL_10_VOLUME | AP75 | +0.0018 | 0.2606 | 0.2500 |
| C1_LoRA4_HeadDB − C1_Frozen_HeadDB | me2/ALL_10_VOLUME | MAE | -0.2971 | 0.0473 | 0.2500 |
| C1_LoRA4_HeadDB − C1_Frozen_HeadDB | me2/ALL_11_VOLUME | dice | +0.0016 | 0.0231 | 0.2500 |
| C1_LoRA4_HeadDB − C1_Frozen_HeadDB | me2/ALL_11_VOLUME | PQ | +0.0019 | 0.1274 | 0.2500 |
| C1_LoRA4_HeadDB − C1_Frozen_HeadDB | me2/ALL_11_VOLUME | AP75 | +0.0018 | 0.1800 | 0.2500 |
| C1_LoRA4_HeadDB − C1_Frozen_HeadDB | me2/ALL_11_VOLUME | MAE | -0.2716 | 0.0470 | 0.2500 |
| C1_LoRA4_HeadDB − C1_Frozen_HeadDB | me2/ALL_8_SUBSET | dice | +0.0015 | 0.0493 | 0.2500 |
| C1_LoRA4_HeadDB − C1_Frozen_HeadDB | me2/ALL_8_SUBSET | PQ | +0.0017 | 0.2226 | 0.2500 |
| C1_LoRA4_HeadDB − C1_Frozen_HeadDB | me2/ALL_8_SUBSET | AP75 | +0.0018 | 0.2147 | 0.2500 |
| C1_LoRA4_HeadDB − C1_Frozen_HeadDB | me2/ALL_8_SUBSET | MAE | -0.3876 | 0.0564 | 0.2500 |
| C1_LoRA4_HeadDB − C1_Frozen_HeadDB | cem_validation/ALL | dice | +0.0145 | 0.3605 | 0.5000 |
| C1_LoRA4_HeadDB − C1_Frozen_HeadDB | cem_validation/ALL | PQ | +0.0056 | 0.2839 | 0.2500 |
| C1_LoRA4_HeadDB − C1_Frozen_HeadDB | cem_validation/ALL | AP75 | +0.0071 | 0.1143 | 0.2500 |
| C1_LoRA4_HeadDB − C1_Frozen_HeadDB | cem_validation/ALL | MAE | +0.0115 | 0.8060 | 1.0000 |

精确双侧 Wilcoxon 在三个有效 seed 对下的最小 p 值为 0.25。配对 t 检验依赖差值分布假设。所有 p 值均为未校正的探索性结果。

### CEM-only 及外部参照

| 模型 | 评测 | dice | iou | PQ | SQ | RQ | AP50 | AP75 | MAE | sep_rate | ms_per_slice | peak_gib |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CEMOnly_C0_HeadDB | mb1/ALL | 0.7595 | 0.6581 | 0.5493 | 0.8009 | 0.6415 | 0.5222 | 0.4230 | 4.5191 | 0.2813 | 272.8368 | 1.5144 |
| CEMOnly_C0_HeadDB | me2/ALL_11_VOLUME | 0.7822 | 0.6967 | 0.5485 | 0.7832 | 0.6528 | 0.5401 | 0.4078 | 13.4576 | 0.5733 | 1052.9412 | 2.1720 |
| CEMOnly_C0_HeadDB | cem_validation/ALL | 0.6508 | 0.5816 | 0.5669 | 0.6815 | 0.6540 | 0.5931 | 0.4756 | 1.4861 | 0.7598 | 57.3338 | 1.5144 |
| CEMOnly_C0_HeadDB | me2/ALL_10_VOLUME | 0.7747 | 0.6888 | 0.5487 | 0.7809 | 0.6530 | 0.5421 | 0.4036 | 14.6318 | 0.5732 | 366.7538 | 1.5144 |
| CEMOnly_C0_HeadDB | me2/ALL_8_SUBSET | 0.8323 | 0.7513 | 0.5889 | 0.7982 | 0.7031 | 0.5826 | 0.4334 | 14.9496 | 0.5733 | 1052.9412 | 2.1720 |
| CEMOnly_C1_HeadDB | mb1/ALL | 0.7587 | 0.6633 | 0.5471 | 0.7880 | 0.6409 | 0.5243 | 0.4227 | 4.0981 | 0.2371 | 290.0684 | 1.5144 |
| CEMOnly_C1_HeadDB | me2/ALL_11_VOLUME | 0.7984 | 0.7126 | 0.5606 | 0.7989 | 0.6635 | 0.5484 | 0.4175 | 12.4436 | 0.5695 | 1081.2796 | 2.1572 |
| CEMOnly_C1_HeadDB | cem_validation/ALL | 0.6770 | 0.6093 | 0.5809 | 0.6949 | 0.6648 | 0.6057 | 0.4853 | 1.3759 | 0.7486 | 67.8531 | 1.5144 |
| CEMOnly_C1_HeadDB | me2/ALL_10_VOLUME | 0.7924 | 0.7061 | 0.5620 | 0.7979 | 0.6650 | 0.5514 | 0.4140 | 13.5087 | 0.5693 | 399.0247 | 1.5144 |
| CEMOnly_C1_HeadDB | me2/ALL_8_SUBSET | 0.8462 | 0.7655 | 0.5999 | 0.8124 | 0.7124 | 0.5898 | 0.4425 | 13.2383 | 0.5695 | 1081.2796 | 2.1572 |
| CEM-only Clean-C0 / Head D | mb1/ALL | 0.7640 | 0.6620 | 0.5183 | 0.7927 | 0.6121 | 0.4890 | 0.3848 | 7.1166 | 0.3326 | 207.9895 | 1.8562 |
| CEM-only Clean-C0 / Head D | me2/ALL_10_VOLUME | 0.7815 | 0.6950 | 0.5297 | 0.7795 | 0.6322 | 0.5140 | 0.3790 | 21.3787 | 0.6130 | 271.7754 | 1.8562 |
| CEM-only Clean-C1 / Head D | mb1/ALL | 0.7596 | 0.6626 | 0.5134 | 0.7755 | 0.6105 | 0.4892 | 0.3770 | 6.5044 | 0.2633 | 205.3150 | 1.8562 |
| CEM-only Clean-C1 / Head D | me2/ALL_10_VOLUME | 0.7766 | 0.6927 | 0.5276 | 0.7846 | 0.6244 | 0.5091 | 0.3827 | 20.9492 | 0.5754 | 267.5189 | 1.8562 |
| μSAM2 APG | mb1/ALL | 0.6565 | 0.5468 | 0.4940 | 0.7979 | 0.5653 | 0.4519 | 0.3906 | 5.9754 | 0.1696 | 467.0526 | 2.1667 |
| μSAM2 APG | me2/ALL_10_VOLUME | 0.8065 | 0.7210 | 0.6096 | 0.7830 | 0.7233 | 0.6054 | 0.4665 | 5.0575 | 0.8025 | 699.6413 | 2.1970 |
| μSAM2 APG | me2/ALL_11_VOLUME | 0.8120 | 0.7284 | 0.6051 | 0.7885 | 0.7145 | 0.5956 | 0.4646 | 4.7727 | 0.8023 | 1453.7170 | 2.1970 |
| μSAM2 APG | me2/ALL_8_SUBSET | 0.8158 | 0.7315 | 0.6091 | 0.7985 | 0.7166 | 0.5958 | 0.4657 | 5.1440 | 0.8023 | 1453.7170 | 2.1970 |
