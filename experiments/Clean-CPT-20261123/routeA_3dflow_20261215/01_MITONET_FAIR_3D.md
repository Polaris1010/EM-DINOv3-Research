# MitoNet-v1 native and manual polarity

The archived native and counterfactual runs use uint8, matching ZYX shapes, orthogonal trackers and consensus. The six-row CSV reports four retrospectively identified inversions plus two unchanged controls. No test-independent classifier has been validated. The adapted series is a manual reference.

|ME2 scope|Native Dice3D|Manual Dice3D|Native PQ3D|Manual PQ3D|
|---|---:|---:|---:|---:|
|10 volumes|0.4128|0.7571|0.0895|0.1915|
|11 volumes|0.4539|0.7669|0.1006|0.1933|

Source: archived step 1, see 01_MITONET_POLARITY_AUDIT.md. The four adapted volumes are the three Müller tests and Jurkat. Do not compare Dice directly with semantic IoU. The paths run_context.official_volume and final3d.official use axis trackers and tracker consensus. prepare_raw copies native slices.
