# 8k on two internal development volumes

Original logs, smoke receipts, protocol JSON and per-volume metrics are in archive_v34. The scorer receipt lacks semantic intersection and marginal counts, so Precision and Recall require rescoring. PP3 fitting used the recorded fixed thresholds. The smoke stage repeated four windows in memory. The 8k stage repeatedly loaded new CEM/ME2 crops and generated flow targets, and A05 encoded four neighboring ME2 slices. Component-level timing and exact encoder invocation counts were not instrumented. The small equal-weight change and opposite per-volume directions do not isolate anisotropy.

|Arm|Volume|Dice3D|IoU3D derived|PQ3D|SQ|RQ|AP50|AP75|VI split|VI merge|Count MAE|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|A0|jiang25_vol2|0.87814|0.78276|0.41371|0.80777|0.51217|0.34424|0.25132|2.05811|1.49474|698.00000|
|A0|muller21_high_c1|0.90671|0.82933|0.39739|0.79849|0.49767|0.33127|0.23741|1.11219|1.90159|142.00000|
|A05|jiang25_vol2|0.88243|0.78960|0.38925|0.80334|0.48454|0.31973|0.22714|2.21849|1.43793|696.00000|
|A05|muller21_high_c1|0.91350|0.84076|0.42364|0.80551|0.52593|0.35679|0.25227|1.05698|1.81745|111.00000|
