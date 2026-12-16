# v3.5 frozen relation sampling

The sample manifest was built once before model inference from 606 deterministic 256-pixel windows. Each volume contributes up to 48 adjacent-slice windows. Each task balances labels inside the same window and fixed grid offset. Relationship samples are stratified by a coarse bin of the larger object's visible crop voxel count. The negative contact candidate must have different IDs that actually touch in the native crop. These negatives are spatially close. Their texture is not explicitly matched, and local counts do not measure whole-instance volumes. The same selected pairs are used for all three encoders.

Layer 23, native input, AUROC by source and task.

| Development volume | Task | Pairs | P0 | Clean-C0 | Clean-C1 |
|---|---|---:|---:|---:|---:|
| Jiang25 | Contact | 12 | .4167 | .6389 | .6111 |
| Müller | Contact | 118 | .6797 | .7015 | .6946 |
| Jiang25 | Cross Z | 94 | .7972 | .6075 | .6410 |
| Müller | Cross Z | 84 | .6882 | .7721 | .7789 |
| Jiang25 | Same instance | 306 | .8148 | .8878 | .8915 |
| Müller | Same instance | 92 | .7788 | .8020 | .7694 |

Numbers are sampled pairs, which can share instances. In particular 12 Jiang pairs give low precision for comparisons. The CSV gives AP, Precision and Recall. The random comparator has AUROC 0.5 and AP equal to the positive fraction within each distance-matched task. Scale 129 denotes downsample-to-128 followed by input upsampling to 256, for comparison with 128 input and feature-grid interpolation. Current results do not show a stable contact advantage for Clean-C1. Physical-scale conclusions remain subject to spacing provenance.
