# Matched Head D formal benchmarks
Gauss stride 120. Semantics use the original fixed foreground threshold. Instance settings are locked using 175 CEM validation examples, with 100 Jiang25 validation planes at equal domain weight for Joint. MB-1 uses seven groups and ME2 uses ten test volumes with valid masks. CEM validation includes tuning samples. HQ has no GT. Metric arms use manifest XY spacing where available, 5 nm on HQ and native RoPE for missing spacing.

|HeadD|mb1_dice|mb1_PQ|me2_dice|me2_PQ|cem_validation_dice|cem_validation_PQ|hq_hole_ratio|hq_square_holes|
|---|---|---|---|---|---|---|---|---|
|C00_30000_cem|0.749261|0.509405|0.732347|0.499713|0.649014|0.545620|0.002136|0.000000|
|C01-aug_30000_cem|0.748487|0.499320|0.764026|0.513744|0.634984|0.530770|0.003627|0.000000|
|C10-v2_10000_cem|0.731737|0.485500|0.690841|0.456987|0.644387|0.550546|0.001805|0.000000|
|C00_30000_joint|0.717227|0.464808|0.921488|0.688346|0.619741|0.524399|0.001793|0.000000|
|C10_30000_joint|0.672871|0.439951|0.919644|0.686050|0.674531|0.564436|0.001430|0.000000|
|C10_30000_cem|0.717107|0.473238|0.697960|0.462870|0.697999|0.594396|0.001253|0.000000|
|C11_30000_cem|0.710003|0.453327|0.775083|0.507794|0.647381|0.552437|0.002055|0.000000|

Completed 7/7.
