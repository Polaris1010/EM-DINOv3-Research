# Step A 面积过滤、BoundaryFlow 与 RAG

跨组条件使用历史模型和验证锁参。A1/A2 使用相同的 foreground/flow 参数与 Exp3A 最小面积阈值。如历史 A3 的 forecast/flow 锁参也发生变化，A2b 使用 A3 基础三元组供纯 RAG 对照。

| 模型 | 评测 | dice | iou | PQ | SQ | RQ | AP50 | AP75 | MAE | sep_rate | ms_per_slice | peak_gib |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A0_HeadD_Base | mb1/ALL | 0.7679 | 0.6728 | 0.5186 | 0.7685 | 0.6184 | 0.4974 | 0.3867 | 7.1514 | 0.2874 | 211.0828 | 1.8564 |
| A0_HeadD_Base | me2/ALL_10_VOLUME | 0.9199 | 0.8623 | 0.6905 | 0.8489 | 0.8013 | 0.6888 | 0.5454 | 19.2718 | 0.9380 | 270.9918 | 1.8564 |
| A0_HeadD_Base | cem_validation/ALL | 0.5876 | 0.5138 | 0.5101 | 0.6466 | 0.5943 | 0.5266 | 0.4033 | 2.3101 | 0.7989 | 43.9560 | 1.8447 |
| A0_HeadD_Base | me2/ALL_11_VOLUME | 0.9149 | 0.8554 | 0.6777 | 0.8463 | 0.7869 | 0.6728 | 0.5368 | 17.6742 | 0.9378 | 770.7032 | 1.8564 |
| A0_HeadD_Base | me2/ALL_8_SUBSET | 0.9069 | 0.8430 | 0.6563 | 0.8432 | 0.7643 | 0.6423 | 0.5105 | 23.1067 | 0.9378 | 770.7032 | 1.8564 |
| A1_HeadD_MinAreaOnly | mb1/ALL | 0.7679 | 0.6728 | 0.5186 | 0.7685 | 0.6184 | 0.4974 | 0.3867 | 7.1514 | 0.2874 | 200.8929 | 1.8562 |
| A1_HeadD_MinAreaOnly | me2/ALL_11_VOLUME | 0.9149 | 0.8554 | 0.6777 | 0.8463 | 0.7869 | 0.6728 | 0.5368 | 17.6742 | 0.9378 | 779.6167 | 2.1570 |
| A1_HeadD_MinAreaOnly | cem_validation/ALL | 0.5876 | 0.5138 | 0.5101 | 0.6466 | 0.5943 | 0.5266 | 0.4033 | 2.3101 | 0.7989 | 44.3790 | 1.8445 |
| A1_HeadD_MinAreaOnly | me2/ALL_10_VOLUME | 0.9199 | 0.8623 | 0.6905 | 0.8489 | 0.8013 | 0.6888 | 0.5454 | 19.2718 | 0.9380 | 271.8612 | 1.8562 |
| A1_HeadD_MinAreaOnly | me2/ALL_8_SUBSET | 0.9069 | 0.8430 | 0.6563 | 0.8432 | 0.7643 | 0.6423 | 0.5105 | 23.1067 | 0.9378 | 779.6167 | 2.1570 |
| A2_HeadDB_NoRAG | mb1/ALL | 0.7596 | 0.6652 | 0.5214 | 0.7727 | 0.6141 | 0.4952 | 0.3949 | 6.8753 | 0.2607 | 206.2199 | 1.4991 |
| A2_HeadDB_NoRAG | me2/ALL_11_VOLUME | 0.9172 | 0.8589 | 0.6815 | 0.8504 | 0.7890 | 0.6747 | 0.5398 | 17.6631 | 0.9380 | 855.8447 | 2.1572 |
| A2_HeadDB_NoRAG | cem_validation/ALL | 0.6001 | 0.5296 | 0.4990 | 0.6331 | 0.5823 | 0.5149 | 0.3968 | 2.2369 | 0.7709 | 49.7459 | 1.4991 |
| A2_HeadDB_NoRAG | me2/ALL_10_VOLUME | 0.9223 | 0.8658 | 0.6944 | 0.8532 | 0.8034 | 0.6907 | 0.5482 | 19.2514 | 0.9382 | 302.9154 | 1.4991 |
| A2_HeadDB_NoRAG | me2/ALL_8_SUBSET | 0.9095 | 0.8468 | 0.6599 | 0.8472 | 0.7662 | 0.6441 | 0.5133 | 23.0575 | 0.9380 | 855.8447 | 2.1572 |
| A3_HeadDB_Full_BoundaryVetoRAG | mb1/ALL | 0.7596 | 0.6652 | 0.5421 | 0.7733 | 0.6375 | 0.5222 | 0.4178 | 4.0758 | 0.2432 | 270.9920 | 1.5144 |
| A3_HeadDB_Full_BoundaryVetoRAG | me2/ALL_11_VOLUME | 0.9172 | 0.8589 | 0.7000 | 0.8513 | 0.8100 | 0.7018 | 0.5600 | 11.3816 | 0.9080 | 1218.7575 | 2.1720 |
| A3_HeadDB_Full_BoundaryVetoRAG | cem_validation/ALL | 0.6001 | 0.5296 | 0.5103 | 0.6339 | 0.5957 | 0.5293 | 0.4070 | 1.6785 | 0.7151 | 65.8279 | 1.5144 |
| A3_HeadDB_Full_BoundaryVetoRAG | me2/ALL_10_VOLUME | 0.9223 | 0.8658 | 0.7143 | 0.8543 | 0.8259 | 0.7199 | 0.5701 | 12.3481 | 0.9082 | 425.0909 | 1.5144 |
| A3_HeadDB_Full_BoundaryVetoRAG | me2/ALL_8_SUBSET | 0.9095 | 0.8468 | 0.6836 | 0.8481 | 0.7932 | 0.6787 | 0.5394 | 14.6308 | 0.9080 | 1218.7575 | 2.1720 |

| 左组 | 右组 | 评测 | ΔPQ | ΔAP75 | ΔMAE |
| --- | --- | --- | ---: | ---: | ---: |
| A1_HeadD_MinAreaOnly | A0_HeadD_Base | mb1/ALL | +0.0000 | +0.0000 | +0.0000 |
| A1_HeadD_MinAreaOnly | A0_HeadD_Base | me2/ALL_11_VOLUME | +0.0000 | +0.0000 | +0.0000 |
| A1_HeadD_MinAreaOnly | A0_HeadD_Base | cem_validation/ALL | +0.0000 | +0.0000 | +0.0000 |
| A1_HeadD_MinAreaOnly | A0_HeadD_Base | me2/ALL_10_VOLUME | +0.0000 | +0.0000 | +0.0000 |
| A1_HeadD_MinAreaOnly | A0_HeadD_Base | me2/ALL_8_SUBSET | +0.0000 | +0.0000 | +0.0000 |
| A2_HeadDB_NoRAG | A1_HeadD_MinAreaOnly | mb1/ALL | +0.0028 | +0.0082 | -0.2761 |
| A2_HeadDB_NoRAG | A1_HeadD_MinAreaOnly | me2/ALL_11_VOLUME | +0.0038 | +0.0030 | -0.0111 |
| A2_HeadDB_NoRAG | A1_HeadD_MinAreaOnly | cem_validation/ALL | -0.0111 | -0.0065 | -0.0733 |
| A2_HeadDB_NoRAG | A1_HeadD_MinAreaOnly | me2/ALL_10_VOLUME | +0.0039 | +0.0028 | -0.0204 |
| A2_HeadDB_NoRAG | A1_HeadD_MinAreaOnly | me2/ALL_8_SUBSET | +0.0036 | +0.0029 | -0.0491 |
| A3_HeadDB_Full_BoundaryVetoRAG | A2_HeadDB_NoRAG | mb1/ALL | +0.0207 | +0.0230 | -2.7996 |
| A3_HeadDB_Full_BoundaryVetoRAG | A2_HeadDB_NoRAG | me2/ALL_11_VOLUME | +0.0185 | +0.0203 | -6.2815 |
| A3_HeadDB_Full_BoundaryVetoRAG | A2_HeadDB_NoRAG | cem_validation/ALL | +0.0113 | +0.0102 | -0.5583 |
| A3_HeadDB_Full_BoundaryVetoRAG | A2_HeadDB_NoRAG | me2/ALL_10_VOLUME | +0.0199 | +0.0219 | -6.9033 |
| A3_HeadDB_Full_BoundaryVetoRAG | A2_HeadDB_NoRAG | me2/ALL_8_SUBSET | +0.0237 | +0.0260 | -8.4267 |
| A3_HeadDB_Full_BoundaryVetoRAG | A0_HeadD_Base | mb1/ALL | +0.0236 | +0.0312 | -3.0757 |
| A3_HeadDB_Full_BoundaryVetoRAG | A0_HeadD_Base | me2/ALL_11_VOLUME | +0.0223 | +0.0232 | -6.2926 |
| A3_HeadDB_Full_BoundaryVetoRAG | A0_HeadD_Base | cem_validation/ALL | +0.0002 | +0.0037 | -0.6316 |
| A3_HeadDB_Full_BoundaryVetoRAG | A0_HeadD_Base | me2/ALL_10_VOLUME | +0.0238 | +0.0247 | -6.9237 |
| A3_HeadDB_Full_BoundaryVetoRAG | A0_HeadD_Base | me2/ALL_8_SUBSET | +0.0273 | +0.0289 | -8.4759 |
