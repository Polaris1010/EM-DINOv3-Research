# Local Zarr spacing verification

All sizes below are for the exact 12+2 MitoVerse overlay inputs used by this smoke, in array ZYX order. The original Zarr attributes list voxel_nm in XYZ, and shape_zyx explicitly names the array ordering. The baseline writes the same xyz spacing to SimpleITK converted from nm to mm. No image is resampled at export.

| Volume | Split | Zarr shape ZYX | Attribute XYZ nm | Baseline ZYX nm |
|---|---|---|---|---|
| han24_neg0 | train | 265×1204×1204 | 8,8,30 | 30,8,8 |
| han24_pos0 | train | 362×1756×1650 | 8,8,30 | 30,8,8 |
| han24_pos2 | train | 281×1343×1243 | 8,8,30 | 30,8,8 |
| jiang25_vol1 | train | 100×1000×1000 | 15,15,40 | 40,15,15 |
| jiang25_vol2 | val | 100×1000×1000 | 15,15,40 | 40,15,15 |

Han agrees with the acquisition spacing described in the [MitoEM 2.0 paper](https://www.nature.com/articles/s41597-026-07731-0). The local Jiang grids identify the MitoLE H5s and agree with the [Jiang brainstem source acquisition](https://pmc.ncbi.nlm.nih.gov/articles/PMC11955265/). The benchmark paper gives 8×8×30 nm for ME2-Stem. Do not transfer that release-level number onto these source Zarrs without establishing a conversion. The smoke uses the source-grid geometry.

The bounded smoke exports one nonempty crop per case, honors Han validity using nnU-Net's ignore label, and uses the released trainer's binary contour construction rather than substituting the F3 contact target. The locked validation volumes remain internal. This crop smoke is an engineering check and cannot estimate full-volume model performance. [MitoEM 2.0 trainer](https://github.com/pliu-ai/MitoEM2.0/blob/main/mitoem2/training/nnunet_trainer.py)
