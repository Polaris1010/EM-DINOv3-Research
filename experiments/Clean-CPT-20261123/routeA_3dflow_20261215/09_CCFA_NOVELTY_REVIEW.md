# Preliminary evidence review

[Omnipose](https://pmc.ncbi.nlm.nih.gov/articles/PMC9636021/) already addresses complex morphology with distance fields. [u-Segment3D](https://www.nature.com/articles/s41592-025-02887-w) already constructs three-dimensional consensus from two-dimensional segmentations. A flow field, distance transform, or orthogonal fusion alone offers weak novelty.

1. Test whether a 2D section and the 3D field projection disagree enough to damage learning. Compare shared XY and separate auxiliary outputs at fixed budget. Reject the explanation if disagreement concentrates only in near-zero projections, or if decoupling does not improve validation separation under a matched-capacity control.
2. Test physical consistency independently of model capacity. Contrast fixed K, spacing conditioning and fixed physical offsets with identical targets and tracking. If gains disappear after matching unique observations and voxel spacing, the evidence favors context coverage.

The [MitoEM 2.0 paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13785588/) describes a three-class boundary target for nnU-Net. Before comparing, audit its official implementation and splits. Full prior-art coverage and venue recommendations remain pending. No claim of novelty.
