# nnU-Net-BC preparation

The MitoEM 2.0 implementation builds three semantic classes using a three-voxel boundary target. Its paper describes seeded 3D watershed over the foreground probability and boundary map. This baseline differs from W1's six-neighbor inter-instance contact target. References are the [official trainer](https://github.com/pliu-ai/MitoEM2.0/blob/main/mitoem2/training/nnunet_trainer.py) and [MitoEM 2.0 benchmark paper](https://www.nature.com/articles/s41597-026-07731-0).

The audit reads the locked 12+2 IDs and verifies raw/label dimensions and integer IDs, checks valid-mask presence, and reports provisional or verified spacing. No default unit spacing is written. Planning, patch sizing, and trainer smoke remain pending while source spacing and valid-mask export are reconciled. The baseline receives ME2 supervision only, while W0/W1 receive ME2 and CEM supervision. Neither internal validation volume supports an independent-acquisition claim.
