# 零训练 3D 修复对比

冻结 C1 LoRA4 seed 20261015。3A 使用 NoRAG 碎片，IoA ≥ 0.1、余弦 ≥ 0.5、边界 ≥ 0.5 且界面支持至少 4 点时互斥。加权版按吸引和排斥强度降序处理。3B 物理 EDT 原始峰与平滑 h-maxima 对照，沿用验证集锁参。3C 在 XY 面积缩小 2 倍后用最近邻恢复 ID，原网格有效区评分。HeLa 和肌肉分别为 15 和 18 nm，单列为额外尺度对照。

|卷|组|方法|Dice3D|PQ3D|间距 ZYX nm|
|---|---|---|---:|---:|---|
|c_elegans|3A|PP3|0.728150|0.225310||
|c_elegans|3A|IoA|0.727999|0.229330||
|c_elegans|3A|IoA_mutex|0.727703|0.231314||
|c_elegans|3A|weighted_mutex|0.727894|0.235641||
|fly_brain|3A|PP3|0.917337|0.649636||
|fly_brain|3A|IoA|0.917363|0.656082||
|fly_brain|3A|IoA_mutex|0.917363|0.649544||
|fly_brain|3A|weighted_mutex|0.917363|0.649544||
|glycolytic_muscle|3A|PP3|0.834903|0.303528||
|glycolytic_muscle|3A|IoA|0.835026|0.312944||
|glycolytic_muscle|3A|IoA_mutex|0.834760|0.205015||
|glycolytic_muscle|3A|weighted_mutex|0.834977|0.285195||
|han24_neg1|3A|PP3|0.957143|0.568506||
|han24_neg1|3A|IoA|0.957563|0.398417||
|han24_neg1|3A|IoA_mutex|0.957563|0.570791||
|han24_neg1|3A|weighted_mutex|0.957563|0.572138||
|han24_pos1|3A|PP3|0.955848|0.584659||
|han24_pos1|3A|IoA|0.956117|0.389965||
|han24_pos1|3A|IoA_mutex|0.956117|0.586974||
|han24_pos1|3A|weighted_mutex|0.956117|0.590982||
|hela_cell|3A|PP3|0.830573|0.218970||
|hela_cell|3A|IoA|0.830622|0.225952||
|hela_cell|3A|IoA_mutex|0.830622|0.215412||
|hela_cell|3A|weighted_mutex|0.830622|0.228414||
|jiang25_vol0|3A|PP3|0.904039|0.441315||
|jiang25_vol0|3A|IoA|0.904155|0.427352||
|jiang25_vol0|3A|IoA_mutex|0.904104|0.439935||
|jiang25_vol0|3A|weighted_mutex|0.904154|0.439300||
|lucchi_pp|3A|PP3|0.918430|0.401756||
|lucchi_pp|3A|IoA|0.918115|0.503255||
|lucchi_pp|3A|IoA_mutex|0.918115|0.503255||
|lucchi_pp|3A|weighted_mutex|0.918115|0.503255||
|muller21_high_c2|3A|PP3|0.922391|0.464068||
|muller21_high_c2|3A|IoA|0.922450|0.445615||
|muller21_high_c2|3A|IoA_mutex|0.922428|0.447105||
|muller21_high_c2|3A|weighted_mutex|0.922446|0.503125||
|openorganelle_jrc_mus-kidney_recon-1_test1|3A|PP3|0.949865|0.524909||
|openorganelle_jrc_mus-kidney_recon-1_test1|3A|IoA|0.950280|0.628281||
|openorganelle_jrc_mus-kidney_recon-1_test1|3A|IoA_mutex|0.950270|0.626129||
|openorganelle_jrc_mus-kidney_recon-1_test1|3A|weighted_mutex|0.950276|0.677537||
|salivary_gland|3A|PP3|0.274967|0.003029||
|salivary_gland|3A|IoA|0.275868|0.003269||
|salivary_gland|3A|IoA_mutex|0.275859|0.003223||
|salivary_gland|3A|weighted_mutex|0.275872|0.003264||
|c_elegans|3B|physical_raw|0.717430|0.096910|(24, 24, 24)|
|c_elegans|3B|physical_smooth|0.723889|0.217002|(24, 24, 24)|
|fly_brain|3B|physical_raw|0.916178|0.331800|(12, 12, 12)|
|fly_brain|3B|physical_smooth|0.916817|0.606499|(12, 12, 12)|
|glycolytic_muscle|3B|physical_raw|0.833370|0.013079|(18, 18, 18)|
|glycolytic_muscle|3B|physical_smooth|0.837838|0.230719|(18, 18, 18)|
|han24_neg1|3B|physical_raw|0.958666|0.157679|(30.0, 8.0, 8.0)|
|han24_neg1|3B|physical_smooth|0.959019|0.493210|(30.0, 8.0, 8.0)|
|han24_pos1|3B|physical_raw|0.956276|0.120814|(30.0, 8.0, 8.0)|
|han24_pos1|3B|physical_smooth|0.956868|0.518838|(30.0, 8.0, 8.0)|
|hela_cell|3B|physical_raw|0.824258|0.078737|(15, 15, 15)|
|hela_cell|3B|physical_smooth|0.824767|0.200727|(15, 15, 15)|
|jiang25_vol0|3B|physical_raw|0.894249|0.082872|(40.0, 15.0, 15.0)|
|jiang25_vol0|3B|physical_smooth|0.896350|0.378602|(40.0, 15.0, 15.0)|
|lucchi_pp|3B|physical_raw|0.915506|0.074334|(5, 5, 5)|
|lucchi_pp|3B|physical_smooth|0.916007|0.343581|(5, 5, 5)|
|muller21_high_c2|3B|physical_raw|0.921253|0.043524|(16.0, 16.0, 16.0)|
|muller21_high_c2|3B|physical_smooth|0.921850|0.523635|(16.0, 16.0, 16.0)|
|openorganelle_jrc_mus-kidney_recon-1_test1|3B|physical_raw|0.953763|0.077769|(8.0, 8.0, 8.0)|
|openorganelle_jrc_mus-kidney_recon-1_test1|3B|physical_smooth|0.954061|0.667356|(8.0, 8.0, 8.0)|
|salivary_gland|3B|physical_raw|0.287562|0.000000|(15, 15, 15)|
|salivary_gland|3B|physical_smooth|0.291301|0.001870|(15, 15, 15)|
|glycolytic_muscle|3C|PP3_native|0.834942|0.308190||
|glycolytic_muscle|3C|PP3_2x|0.146198|0.005583||
|glycolytic_muscle|3C|PP3_gap1_native|0.834994|0.312321||
|glycolytic_muscle|3C|PP3_gap1_2x|0.146753|0.005583||
|hela_cell|3C|PP3_native|0.830526|0.212857||
|hela_cell|3C|PP3_2x|0.629321|0.111742||
|hela_cell|3C|PP3_gap1_native|0.830562|0.229110||
|hela_cell|3C|PP3_gap1_2x|0.630013|0.120542||
|lucchi_pp|3C|PP3_native|0.918151|0.489048||
|lucchi_pp|3C|PP3_2x|0.925125|0.624141||
|lucchi_pp|3C|PP3_gap1_native|0.918151|0.493706||
|lucchi_pp|3C|PP3_gap1_2x|0.925125|0.632288||
|openorganelle_jrc_mus-kidney_recon-1_test1|3C|PP3_native|0.950091|0.633335||
|openorganelle_jrc_mus-kidney_recon-1_test1|3C|PP3_2x|0.923219|0.371880||
|openorganelle_jrc_mus-kidney_recon-1_test1|3C|PP3_gap1_native|0.950098|0.639475||
|openorganelle_jrc_mus-kidney_recon-1_test1|3C|PP3_gap1_2x|0.923222|0.374838||
