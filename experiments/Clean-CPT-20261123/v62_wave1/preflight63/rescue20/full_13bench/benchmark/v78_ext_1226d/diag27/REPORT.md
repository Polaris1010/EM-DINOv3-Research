# Matched P0 and Clean-C0 diagnostics, 27 December 2026

Fixed R11 FG1 models, seed 20261015, ME2-10, V15. Post hoc descriptive evidence only. No training, threshold tuning or model selection. All 20 probability replays reproduced both locked score views (TP, FP, FN and PQ within 1e-8). See [per-volume changes](paired.csv), [phenotypes](phenotypes.csv) and [token observations](cosines.csv).

Of 3,516 GT IDs, 547 changed from TP to FN and 62 from FN to TP, a net loss of 485. Both models matched 1,596 and both missed 1,311. Net FN by comparing the full FN populations can include changes in the error type of shared failures. The transition view below excludes those shared failures.

| First applicable label | Lost | Recovered | Net |
|---|---:|---:|---:|
| Matched before final filtering |7|8|-1|
| B support below half GT |1|3|-2|
| No candidate or D excludes every candidate or marker removed |0|0|0|
| Majority coverage of two adjacent GT IDs by one prediction |447|20|427|
| Fragmentation |2|1|1|
| No overlap after filtering |2|0|2|
| Other unmatched overlap |88|30|58|

For each unmatched GT use the prediction with greatest intersection. Merge requires at least half of each GT covered by the same ID and direct face adjacency inside valid ROI. 375 of 447 lost merge cases have B support over at least 90 percent of GT. Fragmentation requires multiple predictions jointly covering half the GT but none covering half individually. Seed absence means no passing voxel inside the GT after B and C, D and the size filter, tested separately. Surviving seeds may be shared. These are GT-level phenotypes, not counts of independent merge events or proofs of causal mechanisms.

## Paired frozen layer 23

Sample native valid different-ID face contacts deterministically. Retain four token centers mapping to IDs A,A,B,B, at most one sample per unordered pair per axis. Use the same resampled inputs and 160 by 192 windows for both encoders. XY comparisons use neighboring distinct tokens, Z comparisons use equal-step resampled layers mapped from consecutive native planes. The within control averages the two matching-ID comparisons. This measures sampled local frozen representations, not the complete set of fused sliding-window features. Thin contacts can be excluded. Axis observations are correlated.

Across ten equally weighted volumes, cross-ID cosine changed from 0.89765 to 0.84995. XY decreased 0.11331 and Z increased 0.00772. The within-minus-cross margin changed by +0.00985 overall and -0.00275 in the lost-merge subset. Stem has only three usable XY samples. The measurements do not establish general cross-membrane homogenization or a causal role of any specific head. No test-derived action was taken.
