# Frontier baselines

MB-1 uses 2,595 views and gives equal weight to seven groups. The locked MitoEM 2.0 comparison uses 5,102 valid planes and gives equal weight to ten test volumes. Han24 scores use the published validity mask. HQ-5nm reports internal holes on 20 unlabeled FOVs.

| Model | Split | N | Dice | IoU | PQ | SQ | RQ | ms/slice | Peak GiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dinov2-panoptic | mb1 | 2595 | 0.7239 | 0.6171 | 0.4606 | 0.7270 | 0.5649 | 237.2514 | 1.8691 |
| dinov2-panoptic | me2 | 5102 | 0.6531 | 0.5687 | 0.4067 | 0.6756 | 0.4960 | 306.7491 | 1.8691 |
| dinov2-panoptic | hq | 20 | — | — | — | — | — | 1556.8797 | 1.8691 |
| wave-p0-panoptic | mb1 | 2595 | 0.7503 | 0.6515 | 0.5061 | 0.7638 | 0.6067 | 200.8577 | 1.8660 |
| wave-p0-panoptic | me2 | 5102 | 0.6947 | 0.6119 | 0.4452 | 0.7169 | 0.5410 | 250.6794 | 1.8660 |
| wave-p0-panoptic | hq | 20 | — | — | — | — | — | 1322.5479 | 1.8660 |
| wave-cleanc0-panoptic | mb1 | 2595 | 0.7714 | 0.6715 | 0.4993 | 0.7785 | 0.6007 | 201.5423 | 1.8660 |
| wave-cleanc0-panoptic | me2 | 5102 | 0.7968 | 0.7061 | 0.4897 | 0.7588 | 0.6045 | 245.9704 | 1.8660 |
| wave-cleanc0-panoptic | hq | 20 | — | — | — | — | — | 1364.6490 | 1.8660 |
| wave-cleanc1-panoptic | mb1 | 2595 | 0.7581 | 0.6623 | 0.5091 | 0.7528 | 0.6126 | 201.9710 | 1.8660 |
| wave-cleanc1-panoptic | me2 | 5102 | 0.7849 | 0.6948 | 0.4946 | 0.7608 | 0.6030 | 249.0879 | 1.8660 |
| wave-cleanc1-panoptic | hq | 20 | — | — | — | — | — | 1338.5500 | 1.8660 |
| wave-cleanc1-cellpose | mb1 | 2595 | 0.7596 | 0.6626 | 0.5134 | 0.7755 | 0.6105 | 205.3150 | 1.8562 |
| wave-cleanc1-cellpose | me2 | 5102 | 0.7766 | 0.6927 | 0.5276 | 0.7846 | 0.6244 | 267.5189 | 1.8562 |
| wave-cleanc1-cellpose | hq | 20 | — | — | — | — | — | 1467.9201 | 1.8562 |
| mitonet2d | mb1 | 2595 | 0.7122 | 0.6155 | 0.4666 | 0.7393 | 0.5626 | 29.2498 | 0.7991 |
| mitonet2d | me2 | 5102 | 0.5517 | 0.5097 | 0.3429 | 0.5221 | 0.3966 | 45.1305 | 1.1004 |
| mitonet2d | hq | 20 | — | — | — | — | — | 154.4273 | 1.5993 |
| microsam2-ais | mb1 | 2595 | 0.5005 | 0.4078 | 0.3377 | 0.6328 | 0.3872 | 1036.4227 | 1.0116 |
| microsam2-ais | me2 | 5102 | 0.8119 | 0.7160 | 0.5619 | 0.7887 | 0.6761 | 1511.7889 | 1.0116 |
| microsam2-ais | hq | 20 | — | — | — | — | — | 3284.5129 | 1.0116 |
| omniem | mb1 | 2595 | 0.6511 | 0.5513 | 0.3793 | 0.6805 | 0.4641 | 772.2274 | 5.0872 |
| omniem | me2 | 5102 | 0.5045 | 0.4588 | 0.2748 | 0.4654 | 0.3334 | 926.3754 | 5.0872 |
| omniem | hq | 20 | — | — | — | — | — | 3262.2471 | 5.0872 |
| dinov2-cellpose | mb1 | 2595 | 0.7306 | 0.6262 | 0.4752 | 0.7731 | 0.5682 | 247.8361 | 1.8598 |
| dinov2-cellpose | me2 | 5102 | 0.6435 | 0.5635 | 0.4285 | 0.7017 | 0.5026 | 327.0004 | 1.8598 |
| dinov2-cellpose | hq | 20 | — | — | — | — | — | 1697.4897 | 1.8598 |
| mitonet3d | mb1 | 2595 | 0.7411 | 0.6607 | 0.5463 | 0.7309 | 0.6435 | 91.4681 | 1.0063 |
| mitonet3d | me2 | 5102 | 0.4507 | 0.3939 | 0.1613 | 0.4675 | 0.1923 | 363.5479 | 1.4183 |
| mitonet3d | hq | 20 | — | — | — | — | — | 131.0869 | 1.8065 |
| sam3 | mb1 | 2595 | 0.0086 | 0.0086 | 0.0086 | 0.0086 | 0.0086 | 285.0688 | 5.2786 |
| sam3 | me2 | 5102 | 0.0772 | 0.0772 | 0.0772 | 0.0772 | 0.0772 | 267.3640 | 5.2623 |
| sam3 | hq | 20 | — | — | — | — | — | 1008.9834 | 5.2623 |
| wave-p0-cellpose | mb1 | 2595 | 0.7328 | 0.6311 | 0.4911 | 0.7832 | 0.5833 | 203.8905 | 1.8562 |
| wave-p0-cellpose | me2 | 5102 | 0.6974 | 0.6093 | 0.4590 | 0.7497 | 0.5438 | 267.1915 | 1.8562 |
| wave-p0-cellpose | hq | 20 | — | — | — | — | — | 1438.5079 | 1.8562 |
| wave-cleanc0-cellpose | mb1 | 2595 | 0.7640 | 0.6620 | 0.5183 | 0.7927 | 0.6121 | 207.9895 | 1.8562 |
| wave-cleanc0-cellpose | me2 | 5102 | 0.7815 | 0.6950 | 0.5297 | 0.7795 | 0.6322 | 271.7754 | 1.8562 |
| wave-cleanc0-cellpose | hq | 20 | — | — | — | — | — | 1720.8366 | 1.8562 |
| microsam1-ais | mb1 | 2595 | 0.6955 | 0.6093 | 0.5030 | 0.7446 | 0.5840 | 241.0265 | 4.3829 |
| microsam1-ais | me2 | 5102 | 0.5192 | 0.4599 | 0.3617 | 0.5715 | 0.4255 | 269.9712 | 4.3829 |
| microsam1-ais | hq | 20 | — | — | — | — | — | 656.7594 | 4.3829 |
| microsam2-apg | mb1 | 2595 | 0.6565 | 0.5468 | 0.4940 | 0.7979 | 0.5653 | 467.0526 | 2.1667 |
| microsam2-apg | me2 | 5102 | 0.8065 | 0.7210 | 0.6096 | 0.7830 | 0.7233 | 699.6413 | 2.1970 |
| microsam2-apg | hq | 20 | — | — | — | — | — | 2705.2694 | 2.1970 |
| nnunet-watershed | mb1 | 2595 | 0.7087 | 0.6210 | 0.5161 | 0.7427 | 0.5920 | 177.0201 | 2.7896 |
| nnunet-watershed | me2 | 5102 | 0.5225 | 0.4589 | 0.3982 | 0.5440 | 0.4611 | 253.4347 | 0.3236 |
| nnunet-watershed | hq | 20 | — | — | — | — | — | 1105.9033 | 0.3393 |
| nnunet-cc | mb1 | 2595 | 0.7087 | 0.6210 | 0.5006 | 0.7385 | 0.5773 | 168.6594 | 2.7896 |
| nnunet-cc | me2 | 5102 | 0.5225 | 0.4589 | 0.3578 | 0.5354 | 0.4205 | 237.0815 | 0.3236 |
| nnunet-cc | hq | 20 | — | — | — | — | — | 1072.7919 | 0.3393 |

## Job outcomes

- `dinov2-panoptic` · complete
- `wave-p0-panoptic` · complete
- `wave-cleanc0-panoptic` · complete
- `wave-cleanc1-panoptic` · complete
- `wave-cleanc1-cellpose` · complete
- `mitonet2d` · complete
- `microsam2-ais` · complete
- `omniem` · complete
- `dinov2-cellpose` · complete
- `mitonet3d` · complete
- `sam3` · complete
- `wave-p0-cellpose` · complete
- `wave-cleanc0-cellpose` · complete
- `microsam1-ais` · complete
- `microsam2-apg` · complete
- `nnunet-watershed` · complete
- `nnunet-cc` · complete
- `biomedparse-v2` · auth_required

Training exposure and checkpoint provenance are recorded in [BASELINE_AUDIT.md](BASELINE_AUDIT.md).
