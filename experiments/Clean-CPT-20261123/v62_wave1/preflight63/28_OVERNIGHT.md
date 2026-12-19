# Overnight CPT and downstream snapshot

|Run|Completed updates|Last rank 0 FP32 loss|Complete checkpoints|
|---|---:|---:|---|
|C00/formal|30000|14.718000411987305|10000,20000,30000|
|C10/formal|30000|14.766910552978516|10000,20000,30000|
|C01-aug/smoke|200|16.646217346191406||
|C01-aug/formal|30000|14.748461723327637|10000,20000,30000|
|C01/smoke|200|pending||
|C11/smoke|200|pending||

## Matched 2k internal volumes

|Run|Dice3D|PQ3D|
|---|---:|---:|
|N0_jiang25_vol2|0.775341|0.086638|
|N0_muller21_high_c1|0.742320|0.064881|
|N1_jiang25_vol2|0.782887|0.081272|
|N1_muller21_high_c1|0.871378|0.185229|
|N2_jiang25_vol2|0.858777|0.215719|
|N2_muller21_high_c1|0.868314|0.319632|
|N3_jiang25_vol2|0.855644|0.185222|
|N3_muller21_high_c1|0.887181|0.305741|

## Five regimes

Kidney, Han24 and Kunduri are training sources. Jiang and Müller are internal validation. The shared readout is the P0 Head D. Matched historical heads are reported separately. New CPT checkpoints use the frozen P0 readout, so their Dice measures transfer. Cross-volume register probes classify applied synthetic transformations. T1a searches polarity, T1b contrast and T1c both. Calibration uses eight central windows per volume without GT. The tri-plane smoke compares equal and resolution-weighted intersection distillation on real train volumes, a mechanism approximation rather than a full Manekko reproduction.

|Run|Volume|Split|Dice|
|---|---|---|---:|
|C00_10000|openorganelle_jrc_mus-kidney_recon-1_test0|train|0.922220|
|C00_10000|han24_pos2|train|0.873419|
|C00_10000|jiang25_vol2|val|0.715075|
|C00_10000|muller21_high_c1|val|0.220032|
|C00_10000|kunduri22_train02|train|0.877481|
|C00_20000|openorganelle_jrc_mus-kidney_recon-1_test0|train|0.915635|
|C00_20000|han24_pos2|train|0.796103|
|C00_20000|jiang25_vol2|val|0.714858|
|C00_20000|muller21_high_c1|val|0.100973|
|C00_20000|kunduri22_train02|train|0.878926|
|C00_30000|openorganelle_jrc_mus-kidney_recon-1_test0|train|0.915868|
|C00_30000|han24_pos2|train|0.843844|
|C00_30000|jiang25_vol2|val|0.746293|
|C00_30000|muller21_high_c1|val|0.115108|
|C00_30000|kunduri22_train02|train|0.898851|
|C01-aug_10000|openorganelle_jrc_mus-kidney_recon-1_test0|train|0.919133|
|C01-aug_10000|han24_pos2|train|0.896746|
|C01-aug_10000|jiang25_vol2|val|0.733327|
|C01-aug_10000|muller21_high_c1|val|0.307454|
|C01-aug_10000|kunduri22_train02|train|0.902622|
|C01-aug_20000|openorganelle_jrc_mus-kidney_recon-1_test0|train|0.920550|
|C01-aug_20000|han24_pos2|train|0.849372|
|C01-aug_20000|jiang25_vol2|val|0.739332|
|C01-aug_20000|muller21_high_c1|val|0.114569|
|C01-aug_20000|kunduri22_train02|train|0.903813|
|C01-aug_30000|openorganelle_jrc_mus-kidney_recon-1_test0|train|0.921082|
|C01-aug_30000|han24_pos2|train|0.873508|
|C01-aug_30000|jiang25_vol2|val|0.739103|
|C01-aug_30000|muller21_high_c1|val|0.086664|
|C01-aug_30000|kunduri22_train02|train|0.904951|
|C10_10000|openorganelle_jrc_mus-kidney_recon-1_test0|train|0.922400|
|C10_10000|han24_pos2|train|0.854815|
|C10_10000|jiang25_vol2|val|0.643630|
|C10_10000|muller21_high_c1|val|0.220625|
|C10_10000|kunduri22_train02|train|0.833999|
|C10_20000|openorganelle_jrc_mus-kidney_recon-1_test0|train|0.909098|
|C10_20000|han24_pos2|train|0.767698|
|C10_20000|jiang25_vol2|val|0.662553|
|C10_20000|muller21_high_c1|val|0.097251|
|C10_20000|kunduri22_train02|train|0.756477|
|C10_30000|openorganelle_jrc_mus-kidney_recon-1_test0|train|0.891243|
|C10_30000|han24_pos2|train|0.801613|
|C10_30000|jiang25_vol2|val|0.715115|
|C10_30000|muller21_high_c1|val|0.064795|
|C10_30000|kunduri22_train02|train|0.786547|
|Clean-C0_100k|openorganelle_jrc_mus-kidney_recon-1_test0|train|0.941153|
|Clean-C0_100k|han24_pos2|train|0.924243|
|Clean-C0_100k|jiang25_vol2|val|0.821521|
|Clean-C0_100k|muller21_high_c1|val|0.428049|
|Clean-C0_100k|kunduri22_train02|train|0.930741|
|Clean-C0_100k_shared|openorganelle_jrc_mus-kidney_recon-1_test0|train|0.925445|
|Clean-C0_100k_shared|han24_pos2|train|0.890754|
|Clean-C0_100k_shared|jiang25_vol2|val|0.787675|
|Clean-C0_100k_shared|muller21_high_c1|val|0.124227|
|Clean-C0_100k_shared|kunduri22_train02|train|0.895851|
|Clean-C1_100k|openorganelle_jrc_mus-kidney_recon-1_test0|train|0.940543|
|Clean-C1_100k|han24_pos2|train|0.927213|
|Clean-C1_100k|jiang25_vol2|val|0.832292|
|Clean-C1_100k|muller21_high_c1|val|0.328496|
|Clean-C1_100k|kunduri22_train02|train|0.931047|
|Clean-C1_100k_shared|openorganelle_jrc_mus-kidney_recon-1_test0|train|0.923217|
|Clean-C1_100k_shared|han24_pos2|train|0.899933|
|Clean-C1_100k_shared|jiang25_vol2|val|0.797125|
|Clean-C1_100k_shared|muller21_high_c1|val|0.092071|
|Clean-C1_100k_shared|kunduri22_train02|train|0.916261|
|P0|openorganelle_jrc_mus-kidney_recon-1_test0|train|0.933891|
|P0|han24_pos2|train|0.868350|
|P0|jiang25_vol2|val|0.814858|
|P0|muller21_high_c1|val|0.190309|
|P0|kunduri22_train02|train|0.879893|

## Shared Head D results

All arms use the same P0 Head D. C10 uses the spacing-aware rotary encoding at inference. These scores measure frozen head transfer and include the inference coordinate change. The two validation volumes are internal. The five-volume mean also includes three training sources.

|Arm|Step|Kidney|Han24|Jiang|Müller|Kunduri|Mean|Internal validation|Seconds|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|C00|10000|0.922220|0.873419|0.715075|0.220032|0.877481|0.721645|0.467553|567|
|C10|10000|0.922400|0.854815|0.643630|0.220625|0.833999|0.695094|0.432128|586|
|C01-aug|10000|0.919133|0.896746|0.733327|0.307454|0.902622|0.751856|0.520390|568|
|C00|20000|0.915635|0.796103|0.714858|0.100973|0.878926|0.681299|0.407916|562|
|C10|20000|0.909098|0.767698|0.662553|0.097251|0.756477|0.638615|0.379902|609|
|C01-aug|20000|0.920550|0.849372|0.739332|0.114569|0.903813|0.705527|0.426950|559|
|C00|30000|0.915868|0.843844|0.746293|0.115108|0.898851|0.703993|0.430701|581|
|C10|30000|0.891243|0.801613|0.715115|0.064795|0.786547|0.651863|0.389955|600|
|C01-aug|30000|0.921082|0.873508|0.739103|0.086664|0.904951|0.705062|0.412884|575|

Training log elapsed seconds at update 30000 were 26610 for C00, 26697 for C10 and 29585 for C01-aug. These omit final checkpoint serialization. C01-aug passed 200 updates before training. All three arms have complete 10k, 20k and 30k receipts. C01 and C11 only ran the 200-update GRL engineering smoke.
