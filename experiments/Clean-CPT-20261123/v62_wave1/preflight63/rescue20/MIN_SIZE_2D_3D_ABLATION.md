# Cellpose physical area and D4 physical volume

No external calibration. 2D stopped before re-inference because both Joint validation caches are absent. 3D tuning uses Jiang25 and Müller only.

|Head D|fg|iterations|min area (px)|cached maps|
|---|---:|---:|---:|---:|
|C00_30000_cem|0.45|200|32|175|
|C01-aug_30000_cem|0.55|200|32|175|
|Clean-C0_100k|0.55|200|32|175|
|C00_30000_joint|0.55|200|32|0|
|C10_30000_joint|0.55|200|32|0|

Physical area equals pixel count times dx times dy. Per-image calibrated spacing is required. No uniform CEM pixel size was assumed. Locked 3D parameters and volume quantiles are recorded in mve_three_tracks/lock.json, gt_quantiles.csv and internal_d4.csv. The 3D rule maximizes mean internal PQ subject to FN not increasing by more than 1% relative per model-volume. The calibrated comparison is saved separately until all 17 volumes per arm have passed.
