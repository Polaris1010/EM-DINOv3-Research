# Wave B mechanism comparison

Joint runs complete 7/7. CEM-only runs complete 0/2.

The joint runs use decoder seed 20261014, 40,000 optimizer updates and an effective batch of four. MB-1 uses seven equal-weight groups. ME2 includes 10-volume, 11-volume, and eight-subset averages. HQ-5nm has 20 unlabelled FOVs. The CSV includes per-group and per-volume rows and efficiency measurements.

| Protocol | Model | Dataset | Dice | IoU | PQ | SQ | RQ | AP50 | AP75 | MAE | Sep rate | ms/slice | Peak GiB | Square holes |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reference | Joint Clean-C0 / Head D (f8fc49c) | mb1 ALL | 0.7679 | 0.6728 | 0.5186 | 0.7685 | 0.6184 | 0.4974 | 0.3867 | 7.1514 | 0.2874 | 211.0828 | 1.8564 | — |
| reference | Joint Clean-C0 / Head D (f8fc49c) | me2 ALL_10_VOLUME | 0.9199 | 0.8623 | 0.6905 | 0.8489 | 0.8013 | 0.6888 | 0.5454 | 19.2718 | 0.9380 | 270.9918 | 1.8564 | — |
| reference | Joint Clean-C0 / Head D (f8fc49c) | hq ALL | — | — | — | — | — | — | — | — | — | 1472.5542 | 1.8564 | 0.0000 |
| reference | Joint Clean-C0 / Head D (f8fc49c) | cem_validation ALL | 0.5876 | 0.5138 | 0.5101 | 0.6466 | 0.5943 | 0.5266 | 0.4033 | 2.3101 | 0.7989 | 43.9560 | 1.8447 | — |
| reference | Joint Clean-C0 / Head D (f8fc49c) | me2 ALL_11_VOLUME | 0.9149 | 0.8554 | 0.6777 | 0.8463 | 0.7869 | 0.6728 | 0.5368 | 17.6742 | 0.9378 | 770.7032 | 1.8564 | — |
| reference | Joint Clean-C0 / Head D (f8fc49c) | me2 ALL_8_SUBSET | 0.9069 | 0.8430 | 0.6563 | 0.8432 | 0.7643 | 0.6423 | 0.5105 | 23.1067 | 0.9378 | 770.7032 | 1.8564 | — |
| reference | Joint Clean-C1 / Head D (f8fc49c) | mb1 ALL | 0.7481 | 0.6464 | 0.4911 | 0.7561 | 0.5901 | 0.4667 | 0.3499 | 7.9353 | 0.2614 | 205.3967 | 1.8564 | — |
| reference | Joint Clean-C1 / Head D (f8fc49c) | me2 ALL_10_VOLUME | 0.9214 | 0.8634 | 0.6912 | 0.8513 | 0.8011 | 0.6878 | 0.5456 | 18.9902 | 0.9388 | 269.6007 | 1.8564 | — |
| reference | Joint Clean-C1 / Head D (f8fc49c) | hq ALL | — | — | — | — | — | — | — | — | — | 1479.5505 | 1.8564 | 0.0000 |
| reference | Joint Clean-C1 / Head D (f8fc49c) | cem_validation ALL | 0.6096 | 0.5384 | 0.5145 | 0.6501 | 0.5951 | 0.5288 | 0.4179 | 2.3468 | 0.7933 | 43.1771 | 1.8447 | — |
| reference | Joint Clean-C1 / Head D (f8fc49c) | me2 ALL_11_VOLUME | 0.9160 | 0.8560 | 0.6778 | 0.8481 | 0.7865 | 0.6716 | 0.5364 | 17.4261 | 0.9386 | 758.3826 | 1.8564 | — |
| reference | Joint Clean-C1 / Head D (f8fc49c) | me2 ALL_8_SUBSET | 0.9083 | 0.8440 | 0.6566 | 0.8453 | 0.7641 | 0.6414 | 0.5100 | 22.7463 | 0.9386 | 758.3826 | 1.8564 | — |
| reference | μSAM2 APG | mb1 ALL | 0.6565 | 0.5468 | 0.4940 | 0.7979 | 0.5653 | 0.4519 | 0.3906 | 5.9754 | 0.1696 | 467.0526 | 2.1667 | — |
| reference | μSAM2 APG | me2 ALL_10_VOLUME | 0.8065 | 0.7210 | 0.6096 | 0.7830 | 0.7233 | 0.6054 | 0.4665 | 5.0575 | 0.8025 | 699.6413 | 2.1970 | — |
| reference | μSAM2 APG | hq ALL | — | — | — | — | — | — | — | — | — | 2705.2694 | 2.1970 | 0.0000 |
| reference | μSAM2 APG | me2 ALL_11_VOLUME | 0.8120 | 0.7284 | 0.6051 | 0.7885 | 0.7145 | 0.5956 | 0.4646 | 4.7727 | 0.8023 | 1453.7170 | 2.1970 | — |
| reference | μSAM2 APG | me2 ALL_8_SUBSET | 0.8158 | 0.7315 | 0.6091 | 0.7985 | 0.7166 | 0.5958 | 0.4657 | 5.1440 | 0.8023 | 1453.7170 | 2.1970 | — |
| reference | CEM-only Clean-C0 / Head D | mb1 ALL | 0.7640 | 0.6620 | 0.5183 | 0.7927 | 0.6121 | 0.4890 | 0.3848 | 7.1166 | 0.3326 | 207.9895 | 1.8562 | — |
| reference | CEM-only Clean-C0 / Head D | me2 ALL_10_VOLUME | 0.7815 | 0.6950 | 0.5297 | 0.7795 | 0.6322 | 0.5140 | 0.3790 | 21.3787 | 0.6130 | 271.7754 | 1.8562 | — |
| reference | CEM-only Clean-C0 / Head D | hq ALL | — | — | — | — | — | — | — | — | — | 1720.8366 | 1.8562 | 0.0000 |
| reference | Joint_C0_FrozenDINO_RAG | mb1 ALL | 0.7679 | 0.6728 | 0.5267 | 0.7663 | 0.6295 | 0.5099 | 0.3919 | 4.1651 | 0.1974 | 263.2918 | 1.4991 | — |
| reference | Joint_C0_FrozenDINO_RAG | me2 ALL_11_VOLUME | 0.9153 | 0.8557 | 0.6246 | 0.8326 | 0.7353 | 0.6052 | 0.4562 | 9.7117 | 0.4386 | 1044.7021 | 2.1572 | — |
| reference | Joint_C0_FrozenDINO_RAG | hq ALL | — | — | — | — | — | — | — | — | — | 1179.1535 | 1.4991 | 0.0000 |
| reference | Joint_C0_FrozenDINO_RAG | cem_validation ALL | 0.5876 | 0.5138 | 0.5081 | 0.6499 | 0.5931 | 0.5227 | 0.3982 | 1.8660 | 0.4693 | 57.9508 | 1.4991 | — |
| reference | Joint_C0_FrozenDINO_RAG | me2 ALL_10_VOLUME | 0.9203 | 0.8626 | 0.6319 | 0.8340 | 0.7443 | 0.6143 | 0.4567 | 10.5169 | 0.4385 | 362.5395 | 1.4991 | — |
| reference | Joint_C0_FrozenDINO_RAG | me2 ALL_8_SUBSET | 0.9074 | 0.8435 | 0.6214 | 0.8316 | 0.7324 | 0.6001 | 0.4537 | 12.1347 | 0.4386 | 1044.7021 | 2.1572 | — |
| joint | Exp2B_RoPE512_HeadD | mb1 ALL | 0.6679 | 0.5617 | 0.4221 | 0.6914 | 0.5153 | 0.3966 | 0.2839 | 6.8888 | 0.1313 | 201.6148 | 1.8597 | — |
| joint | Exp2B_RoPE512_HeadD | me2 ALL_11_VOLUME | 0.9213 | 0.8639 | 0.6927 | 0.8524 | 0.8000 | 0.6889 | 0.5519 | 12.7740 | 0.9345 | 869.2448 | 2.1723 | — |
| joint | Exp2B_RoPE512_HeadD | hq ALL | — | — | — | — | — | — | — | — | — | 998.6394 | 1.8597 | 0.0000 |
| joint | Exp2B_RoPE512_HeadD | cem_validation ALL | 0.5337 | 0.4633 | 0.4478 | 0.5862 | 0.5194 | 0.4562 | 0.3527 | 2.1803 | 0.7654 | 44.5730 | 1.3410 | — |
| joint | Exp2B_RoPE512_HeadD | me2 ALL_10_VOLUME | 0.9274 | 0.8720 | 0.7076 | 0.8561 | 0.8163 | 0.7072 | 0.5626 | 13.8818 | 0.9347 | 294.8709 | 1.8597 | — |
| joint | Exp2B_RoPE512_HeadD | me2 ALL_8_SUBSET | 0.9137 | 0.8516 | 0.6728 | 0.8489 | 0.7801 | 0.6613 | 0.5269 | 16.3764 | 0.9345 | 869.2448 | 2.1723 | — |
| joint | Exp2C_DualFOV_HeadD | mb1 ALL | 0.7459 | 0.6533 | 0.5069 | 0.7442 | 0.6058 | 0.4899 | 0.3779 | 6.3098 | 0.1916 | 645.1292 | 1.3608 | — |
| joint | Exp2C_DualFOV_HeadD | me2 ALL_11_VOLUME | 0.9180 | 0.8587 | 0.6761 | 0.8485 | 0.7839 | 0.6683 | 0.5340 | 16.5501 | 0.9380 | 2264.8564 | 2.1726 | — |
| joint | Exp2C_DualFOV_HeadD | hq ALL | — | — | — | — | — | — | — | — | — | 3371.1960 | 1.3608 | 0.0000 |
| joint | Exp2C_DualFOV_HeadD | cem_validation ALL | 0.6417 | 0.5700 | 0.5384 | 0.6724 | 0.6231 | 0.5571 | 0.4324 | 2.1579 | 0.7598 | 124.3410 | 1.3608 | — |
| joint | Exp2C_DualFOV_HeadD | me2 ALL_10_VOLUME | 0.9233 | 0.8656 | 0.6885 | 0.8511 | 0.7979 | 0.6838 | 0.5427 | 18.0339 | 0.9382 | 822.8383 | 1.3608 | — |
| joint | Exp2C_DualFOV_HeadD | me2 ALL_8_SUBSET | 0.9104 | 0.8466 | 0.6528 | 0.8452 | 0.7596 | 0.6356 | 0.5050 | 21.5339 | 0.9380 | 2264.8564 | 2.1726 | — |
| joint | Exp3A_HeadDB_BoundaryFlow | mb1 ALL | 0.7596 | 0.6652 | 0.5421 | 0.7733 | 0.6375 | 0.5222 | 0.4178 | 4.0758 | 0.2432 | 270.9920 | 1.5144 | — |
| joint | Exp3A_HeadDB_BoundaryFlow | me2 ALL_11_VOLUME | 0.9172 | 0.8589 | 0.7000 | 0.8513 | 0.8100 | 0.7018 | 0.5600 | 11.3816 | 0.9080 | 1218.7575 | 2.1720 | — |
| joint | Exp3A_HeadDB_BoundaryFlow | hq ALL | — | — | — | — | — | — | — | — | — | 1190.0508 | 1.5144 | 1.0000 |
| joint | Exp3A_HeadDB_BoundaryFlow | cem_validation ALL | 0.6001 | 0.5296 | 0.5103 | 0.6339 | 0.5957 | 0.5293 | 0.4070 | 1.6785 | 0.7151 | 65.8279 | 1.5144 | — |
| joint | Exp3A_HeadDB_BoundaryFlow | me2 ALL_10_VOLUME | 0.9223 | 0.8658 | 0.7143 | 0.8543 | 0.8259 | 0.7199 | 0.5701 | 12.3481 | 0.9082 | 425.0909 | 1.5144 | — |
| joint | Exp3A_HeadDB_BoundaryFlow | me2 ALL_8_SUBSET | 0.9095 | 0.8468 | 0.6836 | 0.8481 | 0.7932 | 0.6787 | 0.5394 | 14.6308 | 0.9080 | 1218.7575 | 2.1720 | — |
| joint | Exp3B_HeadE_FlowMetricRAG | mb1 ALL | 0.7671 | 0.6693 | 0.5314 | 0.7707 | 0.6375 | 0.5175 | 0.3944 | 3.9714 | 0.2707 | 347.8153 | 1.3415 | — |
| joint | Exp3B_HeadE_FlowMetricRAG | me2 ALL_11_VOLUME | 0.9145 | 0.8537 | 0.6724 | 0.8412 | 0.7863 | 0.6696 | 0.5205 | 9.4893 | 0.7491 | 1496.5007 | 2.1727 | — |
| joint | Exp3B_HeadE_FlowMetricRAG | hq ALL | — | — | — | — | — | — | — | — | — | 1621.6065 | 1.3415 | 0.0000 |
| joint | Exp3B_HeadE_FlowMetricRAG | cem_validation ALL | 0.6098 | 0.5377 | 0.5153 | 0.6439 | 0.6013 | 0.5332 | 0.4108 | 1.7482 | 0.6145 | 74.5807 | 1.3415 | — |
| joint | Exp3B_HeadE_FlowMetricRAG | me2 ALL_10_VOLUME | 0.9198 | 0.8610 | 0.6846 | 0.8438 | 0.8000 | 0.6846 | 0.5271 | 10.2739 | 0.7491 | 520.9467 | 1.3415 | — |
| joint | Exp3B_HeadE_FlowMetricRAG | me2 ALL_8_SUBSET | 0.9073 | 0.8425 | 0.6581 | 0.8386 | 0.7719 | 0.6497 | 0.5021 | 12.2637 | 0.7491 | 1496.5007 | 2.1727 | — |
| joint | Exp4A_LoRA_Top4_HeadD_C0 | mb1 ALL | 0.7626 | 0.6698 | 0.5182 | 0.7605 | 0.6194 | 0.5012 | 0.3857 | 6.9576 | 0.2535 | 222.9038 | 1.5231 | — |
| joint | Exp4A_LoRA_Top4_HeadD_C0 | me2 ALL_11_VOLUME | 0.9174 | 0.8585 | 0.6817 | 0.8495 | 0.7906 | 0.6764 | 0.5407 | 16.7493 | 0.9380 | 960.4825 | 2.1811 | — |
| joint | Exp4A_LoRA_Top4_HeadD_C0 | hq ALL | — | — | — | — | — | — | — | — | — | 941.7396 | 1.5231 | 0.0000 |
| joint | Exp4A_LoRA_Top4_HeadD_C0 | cem_validation ALL | 0.5809 | 0.5083 | 0.5118 | 0.6514 | 0.5943 | 0.5269 | 0.4102 | 2.1724 | 0.8045 | 59.2847 | 1.5231 | — |
| joint | Exp4A_LoRA_Top4_HeadD_C0 | me2 ALL_10_VOLUME | 0.9227 | 0.8657 | 0.6944 | 0.8526 | 0.8047 | 0.6921 | 0.5494 | 18.2539 | 0.9382 | 343.3194 | 1.5231 | — |
| joint | Exp4A_LoRA_Top4_HeadD_C0 | me2 ALL_8_SUBSET | 0.9096 | 0.8465 | 0.6606 | 0.8465 | 0.7682 | 0.6462 | 0.5149 | 21.8792 | 0.9380 | 960.4825 | 2.1811 | — |
| joint | Exp4A_LoRA_Top4_HeadD_C1 | mb1 ALL | 0.7694 | 0.6763 | 0.5220 | 0.7712 | 0.6207 | 0.5012 | 0.3902 | 7.0736 | 0.2800 | 225.9239 | 1.5231 | — |
| joint | Exp4A_LoRA_Top4_HeadD_C1 | me2 ALL_11_VOLUME | 0.9182 | 0.8591 | 0.6810 | 0.8496 | 0.7894 | 0.6752 | 0.5399 | 17.1160 | 0.9395 | 968.8610 | 2.1811 | — |
| joint | Exp4A_LoRA_Top4_HeadD_C1 | hq ALL | — | — | — | — | — | — | — | — | — | 969.8491 | 1.5231 | 0.0000 |
| joint | Exp4A_LoRA_Top4_HeadD_C1 | cem_validation ALL | 0.6288 | 0.5585 | 0.5152 | 0.6549 | 0.5978 | 0.5301 | 0.4162 | 2.2297 | 0.7933 | 59.1637 | 1.5231 | — |
| joint | Exp4A_LoRA_Top4_HeadD_C1 | me2 ALL_10_VOLUME | 0.9240 | 0.8670 | 0.6943 | 0.8532 | 0.8037 | 0.6911 | 0.5492 | 18.6542 | 0.9398 | 347.6721 | 1.5231 | — |
| joint | Exp4A_LoRA_Top4_HeadD_C1 | me2 ALL_8_SUBSET | 0.9105 | 0.8471 | 0.6598 | 0.8466 | 0.7671 | 0.6450 | 0.5134 | 22.3212 | 0.9395 | 968.8610 | 2.1811 | — |
| joint | Exp4B_Context2p5D_HeadD | mb1 ALL | 0.7653 | 0.6707 | 0.5134 | 0.7603 | 0.6156 | 0.4959 | 0.3761 | 7.0651 | 0.2755 | 616.1144 | 1.3741 | — |
| joint | Exp4B_Context2p5D_HeadD | me2 ALL_11_VOLUME | 0.9211 | 0.8639 | 0.6877 | 0.8514 | 0.7963 | 0.6840 | 0.5473 | 17.3379 | 0.9387 | 2470.2245 | 2.1719 | — |
| joint | Exp4B_Context2p5D_HeadD | hq ALL | — | — | — | — | — | — | — | — | — | 1649.9920 | 1.3407 | 0.0000 |
| joint | Exp4B_Context2p5D_HeadD | cem_validation ALL | 0.6117 | 0.5372 | 0.5020 | 0.6497 | 0.5834 | 0.5119 | 0.3983 | 2.4997 | 0.8045 | 66.5494 | 1.3407 | — |
| joint | Exp4B_Context2p5D_HeadD | me2 ALL_10_VOLUME | 0.9262 | 0.8709 | 0.7003 | 0.8545 | 0.8099 | 0.6993 | 0.5560 | 18.9014 | 0.9389 | 950.3103 | 1.3741 | — |
| joint | Exp4B_Context2p5D_HeadD | me2 ALL_8_SUBSET | 0.9134 | 0.8519 | 0.6664 | 0.8483 | 0.7740 | 0.6535 | 0.5210 | 22.6550 | 0.9387 | 2470.2245 | 2.1719 | — |

## Paired protocol deltas against Joint Clean-C0 / Head D

| Run | Reference | MB-1 ΔPQ | ME2 10-volume ΔPQ | MB-1 ΔAP75 | ME2 ΔAP75 | ME2 Δsep rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Exp2B_RoPE512_HeadD | Joint C0/D | -0.0965 | +0.0172 | -0.1027 | +0.0172 | -0.0033 |
| Exp2C_DualFOV_HeadD | Joint C0/D | -0.0117 | -0.0020 | -0.0088 | -0.0027 | +0.0002 |
| Exp3A_HeadDB_BoundaryFlow | Joint C0/D | +0.0236 | +0.0238 | +0.0312 | +0.0247 | -0.0298 |
| Exp3B_HeadE_FlowMetricRAG | Joint C0/D | +0.0129 | -0.0059 | +0.0078 | -0.0183 | -0.1889 |
| Exp4A_LoRA_Top4_HeadD_C0 | Joint C0/D | -0.0004 | +0.0040 | -0.0010 | +0.0041 | +0.0002 |
| Exp4A_LoRA_Top4_HeadD_C1 | Joint C1/D | +0.0309 | +0.0032 | +0.0402 | +0.0036 | +0.0010 |
| Exp4B_Context2p5D_HeadD | Joint C0/D | -0.0051 | +0.0098 | -0.0105 | +0.0107 | +0.0009 |

## Mechanism readout

- Exp2B_RoPE512_HeadD changed MB-1 PQ by -0.0965 and ME2 PQ by +0.0172. The benchmark changes diverged or were tied.
- Exp2C_DualFOV_HeadD changed MB-1 PQ by -0.0117 and ME2 PQ by -0.0020. PQ decreased in both benchmarks.
- Exp3A_HeadDB_BoundaryFlow changed MB-1 PQ by +0.0236 and ME2 PQ by +0.0238. PQ increased in both benchmarks.
- Exp3B_HeadE_FlowMetricRAG changed MB-1 PQ by +0.0129 and ME2 PQ by -0.0059. The benchmark changes diverged or were tied.
- Exp4A_LoRA_Top4_HeadD_C0 changed MB-1 PQ by -0.0004 and ME2 PQ by +0.0040. The benchmark changes diverged or were tied.
- Exp4A_LoRA_Top4_HeadD_C1 changed MB-1 PQ by +0.0309 and ME2 PQ by +0.0032. PQ increased in both benchmarks.
- Exp4B_Context2p5D_HeadD changed MB-1 PQ by -0.0051 and ME2 PQ by +0.0098. The benchmark changes diverged or were tied.
- Exp3B minus the matched frozen-feature RAG yielded +0.0048 MB-1 PQ and +0.0526 ME2 PQ.

The top two are selected by equal-weight MB-1 and ME2 ten-volume PQ, with AP75 as a tie-breaker. At most one LoRA initialization can represent Exp4A. This is an exploratory choice using the reported benchmarks. CEM-only confirms label-source transfer on those same benchmarks. The ME2 image exposure of the original Clean-CPT backbones follows their documented manifest.

The matched Joint_C0_FrozenDINO_RAG run reuses the original joint Head D weights with the same RAG topology and a fixed 64-dimensional projection of frozen final-layer tokens. It is a new control. Exp3A adds boundary supervision and a boundary veto; Exp3B learns a 32-dimensional instance embedding along with its flow head.

The 512 arm sees four times as many input pixels per draw and changes the inference window. Its comparison holds the sample centers and updates fixed. LoRA includes the adapted variant of both initial backbones. The 2.5D arm uses adjacent z planes where native volumes permit.
