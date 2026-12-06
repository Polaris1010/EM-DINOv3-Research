# 原生 3D 统一评测

原生体积级指标使用现有 VolumeScore。逐切片指标使用原 Context 评分器。ME2 的 8 子集行先在子集内对卷等权，再对子集等权。TEM-100 单独保留在 2D 基准。

冠军 seed 20261015 由已归档 CEM-val PQ 选出（0.5797）。PP3 使用既有 ME2-val 链接参数，gap1 的新增桥接阈值只使用 jiang25_vol2。
Joint 系列使用 ME2-train 标签。CEM-only HeadDB 没有用 ME2 标签做监督适配，其 PP3 链接继承了 ME2-val 锁参，且已有审计记录 Jurkat、Macrophage 同采集候选。这些行保留监督和调参暴露差异。

| 模型 | MB-1 体积 | ME2 体积 |
| --- | ---: | ---: |
| 官方 μSAM2 3D AIS | 6/6 | 11/11 |
| 官方 μSAM2 3D APG | 6/6 | 0/11 |
| 官方 MitoNet-v1 3D | 6/6 | 11/11 |
| 旧 Joint C0 / Head D + PP3 | 6/6 | 11/11 |
| Joint C0 Frozen + HeadDB + PP3 | 6/6 | 11/11 |
| CEM-only C1 + HeadDB + PP3 | 6/6 | 11/11 |
| Joint C1 LoRA4 + HeadDB + PP3 | 6/6 | 11/11 |
| Joint C1 LoRA4 + HeadDB + PP3_gap1 | 6/6 | 11/11 |
| nnU-Net v2 原生 3D | 待补 | 待补 |

## 原生 3D 汇总

| 模型 | 汇总范围 | Dice3D | PQ3D | AP50_3D | AP75_3D | MAE3D | seconds_per_volume | peak_gib |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 官方 MitoNet-v1 3D | MB1_6_VOLUMES | 0.7303 | 0.4726 | 0.4608 | 0.3643 | 25.1667 | 64.9233 | 0.7695 |
| 官方 MitoNet-v1 3D | ME2_11_VOLUMES | 0.4539 | 0.1006 | 0.0772 | 0.0437 | 182.4545 | 381.4208 | 1.9395 |
| 官方 MitoNet-v1 3D | ME2_10_VOLUMES | 0.4128 | 0.0895 | 0.0699 | 0.0371 | 195.9000 | 226.9640 | 1.1484 |
| 官方 MitoNet-v1 3D | ME2_8_SUBSETS | 0.5456 | 0.1275 | 0.0976 | 0.0573 | 187.6458 | 461.5796 | 2.2032 |
| 旧 Joint C0 / Head D + PP3 | MB1_6_VOLUMES | 0.7504 | 0.3334 | 0.3037 | 0.1963 | 146.0000 | — | — |
| 旧 Joint C0 / Head D + PP3 | ME2_11_VOLUMES | 0.9284 | 0.4869 | 0.4188 | 0.3272 | 163.5455 | — | — |
| 旧 Joint C0 / Head D + PP3 | ME2_10_VOLUMES | 0.9295 | 0.5109 | 0.4429 | 0.3456 | 171.4000 | — | — |
| 旧 Joint C0 / Head D + PP3 | ME2_8_SUBSETS | 0.9239 | 0.4620 | 0.3911 | 0.3046 | 208.8125 | — | — |
| 官方 μSAM2 3D AIS | MB1_6_VOLUMES | 0.6372 | 0.3985 | 0.3739 | 0.3039 | 53.3333 | 409.1227 | 7.7340 |
| 官方 μSAM2 3D AIS | ME2_11_VOLUMES | 0.9062 | 0.5110 | 0.4731 | 0.3450 | 154.0909 | 1337.0379 | 7.7962 |
| 官方 μSAM2 3D AIS | ME2_10_VOLUMES | 0.9028 | 0.5277 | 0.4955 | 0.3585 | 165.4000 | 606.7418 | 7.7932 |
| 官方 μSAM2 3D AIS | ME2_8_SUBSETS | 0.9083 | 0.5337 | 0.4999 | 0.3635 | 116.9792 | 1483.4975 | 7.7666 |
| 官方 μSAM2 3D APG | MB1_6_VOLUMES | 0.6351 | 0.4356 | 0.3999 | 0.3403 | 72.3333 | 1629.7005 | 7.2904 |
| Joint C0 Frozen + HeadDB + PP3 | MB1_6_VOLUMES | 0.7400 | 0.3211 | 0.2836 | 0.1889 | 130.0000 | 183.6876 | 1.4290 |
| Joint C0 Frozen + HeadDB + PP3 | ME2_11_VOLUMES | 0.9298 | 0.4600 | 0.3853 | 0.3021 | 125.0909 | 973.9112 | 1.6998 |
| Joint C0 Frozen + HeadDB + PP3 | ME2_10_VOLUMES | 0.9309 | 0.4795 | 0.4043 | 0.3175 | 130.3000 | 355.3803 | 1.6430 |
| Joint C0 Frozen + HeadDB + PP3 | ME2_8_SUBSETS | 0.9251 | 0.4459 | 0.3720 | 0.2908 | 163.0417 | 1163.0642 | 1.7203 |
| CEM-only C1 + HeadDB + PP3 | MB1_6_VOLUMES | 0.7429 | 0.3281 | 0.2960 | 0.1936 | 130.6667 | 170.8328 | 1.4316 |
| CEM-only C1 + HeadDB + PP3 | ME2_11_VOLUMES | 0.8018 | 0.2880 | 0.2432 | 0.1631 | 254.0000 | 871.5968 | 1.7033 |
| CEM-only C1 + HeadDB + PP3 | ME2_10_VOLUMES | 0.7909 | 0.2932 | 0.2500 | 0.1689 | 272.1000 | 348.3440 | 1.6465 |
| CEM-only C1 + HeadDB + PP3 | ME2_8_SUBSETS | 0.8575 | 0.3268 | 0.2755 | 0.1850 | 230.0000 | 1027.1721 | 1.7246 |
| Joint C1 LoRA4 + HeadDB + PP3 | MB1_6_VOLUMES | 0.7508 | 0.3133 | 0.2803 | 0.1833 | 138.1667 | 217.4892 | 1.4362 |
| Joint C1 LoRA4 + HeadDB + PP3 | ME2_11_VOLUMES | 0.9294 | 0.4660 | 0.3935 | 0.3053 | 119.6364 | 1067.5689 | 1.7125 |
| Joint C1 LoRA4 + HeadDB + PP3 | ME2_10_VOLUMES | 0.9308 | 0.4870 | 0.4138 | 0.3213 | 124.0000 | 388.0255 | 1.6555 |
| Joint C1 LoRA4 + HeadDB + PP3 | ME2_8_SUBSETS | 0.9243 | 0.4543 | 0.3828 | 0.2963 | 153.7708 | 1276.5427 | 1.7338 |
| Joint C1 LoRA4 + HeadDB + PP3_gap1 | MB1_6_VOLUMES | 0.7508 | 0.3191 | 0.2863 | 0.1877 | 126.8333 | 221.3542 | 1.4362 |
| Joint C1 LoRA4 + HeadDB + PP3_gap1 | ME2_11_VOLUMES | 0.9294 | 0.4731 | 0.4016 | 0.3120 | 116.5455 | 1101.3858 | 1.7358 |
| Joint C1 LoRA4 + HeadDB + PP3_gap1 | ME2_10_VOLUMES | 0.9308 | 0.4941 | 0.4221 | 0.3283 | 121.0000 | 393.4765 | 1.6555 |
| Joint C1 LoRA4 + HeadDB + PP3_gap1 | ME2_8_SUBSETS | 0.9243 | 0.4611 | 0.3905 | 0.3026 | 148.7708 | 1320.2519 | 1.7658 |

## 同步逐切片 2D 汇总

| 模型 | 汇总范围 | dice | iou | PQ | SQ | RQ | AP50 | AP75 | MAE | sep_rate | ms_per_slice |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 官方 MitoNet-v1 3D | MB1_6_VOLUMES | 0.7283 | 0.6503 | 0.5425 | 0.7077 | 0.6437 | 0.5536 | 0.4162 | 3.3255 | 0.2388 | 171.5672 |
| 官方 MitoNet-v1 3D | ME2_11_VOLUMES | 0.4825 | 0.4223 | 0.1878 | 0.4940 | 0.2242 | 0.1677 | 0.1257 | 37.1736 | 0.1359 | 879.8768 |
| 官方 MitoNet-v1 3D | ME2_10_VOLUMES | 0.4507 | 0.3939 | 0.1613 | 0.4675 | 0.1923 | 0.1427 | 0.1069 | 40.7159 | 0.1015 | 582.6667 |
| 官方 MitoNet-v1 3D | ME2_8_SUBSETS | 0.5556 | 0.4902 | 0.2068 | 0.5741 | 0.2484 | 0.1812 | 0.1347 | 44.5214 | 0.1474 | 1094.2114 |
| 旧 Joint C0 / Head D + PP3 | MB1_6_VOLUMES | 0.7487 | 0.6544 | 0.5609 | 0.7504 | 0.6757 | 0.5719 | 0.4341 | 3.0512 | 0.3468 | — |
| 旧 Joint C0 / Head D + PP3 | ME2_11_VOLUMES | 0.9204 | 0.8617 | 0.7031 | 0.8546 | 0.8112 | 0.7040 | 0.5748 | 8.1318 | 0.7280 | — |
| 旧 Joint C0 / Head D + PP3 | ME2_10_VOLUMES | 0.9256 | 0.8684 | 0.7167 | 0.8577 | 0.8263 | 0.7212 | 0.5856 | 8.7714 | 0.7268 | — |
| 旧 Joint C0 / Head D + PP3 | ME2_8_SUBSETS | 0.9140 | 0.8514 | 0.6899 | 0.8523 | 0.7978 | 0.6849 | 0.5570 | 9.8830 | 0.7120 | — |
| 官方 μSAM2 3D AIS | MB1_6_VOLUMES | 0.6315 | 0.5527 | 0.4845 | 0.7042 | 0.5458 | 0.4583 | 0.3942 | 4.5347 | 0.2852 | 595.1023 |
| 官方 μSAM2 3D AIS | ME2_11_VOLUMES | 0.8959 | 0.8264 | 0.6765 | 0.8393 | 0.7899 | 0.6801 | 0.5381 | 5.0979 | 0.8343 | 2756.2111 |
| 官方 μSAM2 3D AIS | ME2_10_VOLUMES | 0.8969 | 0.8262 | 0.6869 | 0.8383 | 0.8048 | 0.6968 | 0.5469 | 5.4227 | 0.8378 | 1303.8324 |
| 官方 μSAM2 3D AIS | ME2_8_SUBSETS | 0.8986 | 0.8294 | 0.6797 | 0.8438 | 0.7917 | 0.6817 | 0.5395 | 5.5370 | 0.8388 | 3207.6364 |
| 官方 μSAM2 3D APG | MB1_6_VOLUMES | 0.6338 | 0.5488 | 0.5204 | 0.7268 | 0.5925 | 0.5040 | 0.4356 | 5.0420 | 0.2493 | 2489.2748 |
| Joint C0 Frozen + HeadDB + PP3 | MB1_6_VOLUMES | 0.7384 | 0.6452 | 0.5520 | 0.7480 | 0.6579 | 0.5518 | 0.4231 | 3.3742 | 0.3159 | 262.6782 |
| Joint C0 Frozen + HeadDB + PP3 | ME2_11_VOLUMES | 0.9222 | 0.8645 | 0.6574 | 0.8536 | 0.7592 | 0.6370 | 0.5158 | 11.4454 | 0.6006 | 2059.6160 |
| Joint C0 Frozen + HeadDB + PP3 | ME2_10_VOLUMES | 0.9274 | 0.8714 | 0.6665 | 0.8566 | 0.7691 | 0.6476 | 0.5203 | 12.4142 | 0.5866 | 833.7336 |
| Joint C0 Frozen + HeadDB + PP3 | ME2_8_SUBSETS | 0.9155 | 0.8539 | 0.6513 | 0.8512 | 0.7544 | 0.6289 | 0.5069 | 13.6030 | 0.5832 | 2543.0455 |
| CEM-only C1 + HeadDB + PP3 | MB1_6_VOLUMES | 0.7385 | 0.6437 | 0.5548 | 0.7678 | 0.6582 | 0.5474 | 0.4230 | 3.7093 | 0.3148 | 247.3607 |
| CEM-only C1 + HeadDB + PP3 | ME2_11_VOLUMES | 0.8001 | 0.7164 | 0.5370 | 0.7997 | 0.6341 | 0.5156 | 0.3975 | 12.7150 | 0.4696 | 1858.8235 |
| CEM-only C1 + HeadDB + PP3 | ME2_10_VOLUMES | 0.7940 | 0.7096 | 0.5355 | 0.7984 | 0.6322 | 0.5149 | 0.3915 | 13.8037 | 0.4545 | 823.8808 |
| CEM-only C1 + HeadDB + PP3 | ME2_8_SUBSETS | 0.8509 | 0.7722 | 0.5761 | 0.8150 | 0.6824 | 0.5560 | 0.4246 | 12.6188 | 0.5015 | 2271.6045 |
| Joint C1 LoRA4 + HeadDB + PP3 | MB1_6_VOLUMES | 0.7450 | 0.6458 | 0.5368 | 0.7585 | 0.6462 | 0.5321 | 0.3980 | 3.4769 | 0.2960 | 302.1726 |
| Joint C1 LoRA4 + HeadDB + PP3 | ME2_11_VOLUMES | 0.9211 | 0.8633 | 0.6565 | 0.8523 | 0.7584 | 0.6366 | 0.5139 | 10.8893 | 0.6206 | 2259.7362 |
| Joint C1 LoRA4 + HeadDB + PP3 | ME2_10_VOLUMES | 0.9266 | 0.8707 | 0.6659 | 0.8555 | 0.7685 | 0.6473 | 0.5190 | 11.8060 | 0.6106 | 913.1092 |
| Joint C1 LoRA4 + HeadDB + PP3 | ME2_8_SUBSETS | 0.9139 | 0.8518 | 0.6519 | 0.8498 | 0.7552 | 0.6309 | 0.5077 | 12.8099 | 0.6089 | 2790.5229 |
| Joint C1 LoRA4 + HeadDB + PP3_gap1 | MB1_6_VOLUMES | 0.7451 | 0.6458 | 0.5366 | 0.7585 | 0.6460 | 0.5318 | 0.3978 | 3.4740 | 0.2954 | 307.3024 |
| Joint C1 LoRA4 + HeadDB + PP3_gap1 | ME2_11_VOLUMES | 0.9211 | 0.8633 | 0.6567 | 0.8523 | 0.7587 | 0.6369 | 0.5143 | 10.8697 | 0.6205 | 2329.0140 |
| Joint C1 LoRA4 + HeadDB + PP3_gap1 | ME2_10_VOLUMES | 0.9266 | 0.8707 | 0.6662 | 0.8555 | 0.7688 | 0.6477 | 0.5194 | 11.7843 | 0.6105 | 925.8198 |
| Joint C1 LoRA4 + HeadDB + PP3_gap1 | ME2_8_SUBSETS | 0.9139 | 0.8518 | 0.6522 | 0.8498 | 0.7555 | 0.6312 | 0.5081 | 12.7808 | 0.6088 | 2881.1460 |

## 重点卷逐切片指标

| 模型 | 汇总范围 | dice | iou | PQ | SQ | RQ | AP50 | AP75 | MAE | sep_rate | ms_per_slice |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 官方 MitoNet-v1 3D | jiang25_vol0 | 0.1744 | 0.0978 | 0.0595 | 0.6379 | 0.0895 | 0.0477 | 0.0119 | 85.4300 | 0.1452 | 395.6010 |
| 官方 MitoNet-v1 3D | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9418 | 0.8901 | 0.2408 | 0.8114 | 0.2967 | 0.1761 | 0.1253 | 95.9062 | 0.0601 | 1593.7215 |
| 旧 Joint C0 / Head D + PP3 | jiang25_vol0 | 0.9018 | 0.8214 | 0.6101 | 0.8396 | 0.7266 | 0.5718 | 0.4377 | 45.4600 | 0.6774 | — |
| 旧 Joint C0 / Head D + PP3 | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9495 | 0.9039 | 0.7537 | 0.8687 | 0.8673 | 0.7670 | 0.6233 | 3.8516 | 0.8685 | — |
| 官方 μSAM2 3D AIS | jiang25_vol0 | 0.8292 | 0.7086 | 0.5624 | 0.8091 | 0.6949 | 0.5336 | 0.3701 | 20.0800 | 0.6290 | 961.7621 |
| 官方 μSAM2 3D AIS | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9546 | 0.9133 | 0.7654 | 0.8591 | 0.8909 | 0.8041 | 0.6472 | 5.0859 | 0.9361 | 986.8220 |
| Joint C0 Frozen + HeadDB + PP3 | jiang25_vol0 | 0.9037 | 0.8245 | 0.6153 | 0.8451 | 0.7280 | 0.5734 | 0.4440 | 40.5500 | 0.5645 | 752.0962 |
| Joint C0 Frozen + HeadDB + PP3 | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9510 | 0.9066 | 0.7704 | 0.8726 | 0.8826 | 0.7912 | 0.6513 | 9.7773 | 0.8518 | 931.2708 |
| CEM-only C1 + HeadDB + PP3 | jiang25_vol0 | 0.8579 | 0.7514 | 0.5297 | 0.7721 | 0.6860 | 0.5236 | 0.2926 | 24.8100 | 0.4032 | 755.1943 |
| CEM-only C1 + HeadDB + PP3 | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9427 | 0.8917 | 0.7582 | 0.8694 | 0.8720 | 0.7738 | 0.6372 | 14.0898 | 0.8653 | 908.2728 |
| Joint C1 LoRA4 + HeadDB + PP3 | jiang25_vol0 | 0.9036 | 0.8244 | 0.6265 | 0.8448 | 0.7417 | 0.5903 | 0.4573 | 38.7500 | 0.6774 | 841.4970 |
| Joint C1 LoRA4 + HeadDB + PP3 | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9503 | 0.9053 | 0.7754 | 0.8714 | 0.8896 | 0.8024 | 0.6561 | 9.1445 | 0.8672 | 1027.2778 |
| Joint C1 LoRA4 + HeadDB + PP3_gap1 | jiang25_vol0 | 0.9036 | 0.8244 | 0.6279 | 0.8451 | 0.7431 | 0.5921 | 0.4592 | 38.5100 | 0.6774 | 852.5650 |
| Joint C1 LoRA4 + HeadDB + PP3_gap1 | openorganelle_jrc_mus-kidney_recon-1_test1 | 0.9503 | 0.9053 | 0.7754 | 0.8714 | 0.8896 | 0.8024 | 0.6561 | 9.1289 | 0.8672 | 1037.5915 |

## 官方 μSAM2 参数

- ais · μSAM 2.0.1（distribution metadata 1.7.5）
  - `get_predictor_and_segmenter(model_type: str = 'hvit_t_cells', checkpoint: Union[str, os.PathLike, NoneType] = None, device: Union[str, torch.device, NoneType] = None, segmentation_mode: Optional[str] = None, is_tiled: bool = False, ndim: int = 2, **kwargs) -> Tuple[object, object]`
  - `automatic_instance_segmentation(predictor, segmenter, input_path: Union[str, os.PathLike, numpy.ndarray], output_path: Union[str, os.PathLike, NoneType] = None, embedding_path: Union[str, os.PathLike, NoneType] = None, model_type: str = 'hvit_t_cells', checkpoint: Union[str, os.PathLike, NoneType] = None, key: Optional[str] = None, ndim: Optional[int] = None, tile_shape: Optional[tuple] = None, halo: Optional[tuple] = None, mode: str = 'sparse', device: Union[str, torch.device, NoneType] = None, verbose: bool = True, batch_size: Optional[int] = 1, devices: Union[str, torch.device, Sequence[Union[str, torch.device]], NoneType] = None, num_prefetch_workers: int = 4, num_write_workers: int = 2, norm_bounds: Optional[Tuple[numpy.ndarray, numpy.ndarray]] = None, **generate_kwargs) -> numpy.ndarray`
  - `UniSAM2InstanceSegmentation.generate(mode: str = 'sparse', **kwargs) -> numpy.ndarray`
  - 两个入口均指定 `ndim=3`。由官方 API 按体积尺寸自动决定 tiling。后处理阈值和默认 `mode='sparse'` 均沿用发布实现。
  - c_elegans：tile_shape=None，halo=None
  - fly_brain：tile_shape=None，halo=None
  - glycolytic_muscle：tile_shape=None，halo=None
  - han24_neg1：tile_shape=[4, 512, 512]，halo=[2, 128, 128]
  - han24_pos1：tile_shape=[4, 512, 512]，halo=[2, 128, 128]
  - hela_cell：tile_shape=None，halo=None
  - jiang25_vol0：tile_shape=[4, 512, 512]，halo=[2, 128, 128]
  - kunduri22_test01：tile_shape=[4, 512, 512]，halo=[2, 128, 128]
  - lucchi_pp：tile_shape=[4, 512, 512]，halo=[2, 128, 128]
  - me2-pyra_test01：tile_shape=[4, 512, 512]，halo=[2, 128, 128]
  - muller21_high_c2：tile_shape=[4, 512, 512]，halo=[2, 128, 128]
  - muller21_high_c4：tile_shape=[4, 512, 512]，halo=[2, 128, 128]
  - muller21_low_c3：tile_shape=[4, 512, 512]，halo=[2, 128, 128]
  - openorganelle_jrc_jurkat-1_recon-1_test1：tile_shape=[4, 512, 512]，halo=[2, 128, 128]
  - openorganelle_jrc_macrophage-2_recon-1_test1：tile_shape=[4, 512, 512]，halo=[2, 128, 128]
  - openorganelle_jrc_mus-kidney_recon-1_test1：tile_shape=[4, 512, 512]，halo=[2, 128, 128]
  - salivary_gland：tile_shape=[4, 512, 512]，halo=[2, 128, 128]
  - HeLa 试跑 74.6 秒，峰值显存 7.71 GiB。
- apg · μSAM 2.0.1（distribution metadata 1.7.5）
  - `get_predictor_and_segmenter(model_type: str = 'hvit_t_cells', checkpoint: Union[str, os.PathLike, NoneType] = None, device: Union[str, torch.device, NoneType] = None, segmentation_mode: Optional[str] = None, is_tiled: bool = False, ndim: int = 2, **kwargs) -> Tuple[object, object]`
  - `automatic_instance_segmentation(predictor, segmenter, input_path: Union[str, os.PathLike, numpy.ndarray], output_path: Union[str, os.PathLike, NoneType] = None, embedding_path: Union[str, os.PathLike, NoneType] = None, model_type: str = 'hvit_t_cells', checkpoint: Union[str, os.PathLike, NoneType] = None, key: Optional[str] = None, ndim: Optional[int] = None, tile_shape: Optional[tuple] = None, halo: Optional[tuple] = None, mode: str = 'sparse', device: Union[str, torch.device, NoneType] = None, verbose: bool = True, batch_size: Optional[int] = 1, devices: Union[str, torch.device, Sequence[Union[str, torch.device]], NoneType] = None, num_prefetch_workers: int = 4, num_write_workers: int = 2, norm_bounds: Optional[Tuple[numpy.ndarray, numpy.ndarray]] = None, **generate_kwargs) -> numpy.ndarray`
  - `AutomaticPromptGenerator.generate(candidate_threshold: Union[float, Sequence[float], NoneType] = None, foreground_threshold: Optional[float] = None, n_iter: Optional[int] = None, dt: Optional[float] = None, sigma: Optional[float] = None, spacing: Optional[tuple] = None, min_candidate_size: Optional[int] = None, score_threshold: Optional[float] = None, max_overlap: Optional[float] = None, min_size: Optional[int] = None, max_size_factor: Optional[float] = None, refinement: Optional[str] = 'default', refinement_kwargs: Optional[Dict[str, Any]] = None, multimasking: bool = True, n_objects_per_pass: int = 16, early_stop_patience: Optional[int] = 2, propagation_waves: int = 1, batch_size: int = 64, n_threads: int = 8, verbose: bool = False, pbar_init: Optional[Callable] = None, pbar_update: Optional[Callable] = None) -> numpy.ndarray`
  - 两个入口均指定 `ndim=3`。由官方 API 按体积尺寸自动决定 tiling。后处理阈值和默认 `mode='sparse'` 均沿用发布实现。
  - c_elegans：tile_shape=None，halo=None
  - fly_brain：tile_shape=None，halo=None
  - glycolytic_muscle：tile_shape=None，halo=None
  - hela_cell：tile_shape=None，halo=None
  - lucchi_pp：tile_shape=[4, 512, 512]，halo=[2, 128, 128]
  - salivary_gland：tile_shape=[4, 512, 512]，halo=[2, 128, 128]
  - HeLa 试跑 460.5 秒，峰值显存 7.71 GiB。

APG 范围判定

HeLa 原生 3D APG 实测 460.5 秒，峰值显存 7.71 GiB。将默认分块的含 halo 帧数按试跑速率外推，并按六卡及最长单卷估算，ME2 附加墙钟约 31.85 小时。预测速度受组织实例密度影响。按两小时约束仅完成 MB-1 六卷。
