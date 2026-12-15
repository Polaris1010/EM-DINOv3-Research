# Foreground invariance

The historical E2_veto retained only same-vote edges accepted in the replay. Subsequent removal of small or short components changes the evaluated foreground. MB-1 Dice3D increased from 0.75073 to 0.77511 while VI_merge increased from 2.04946 to 2.07846. The latter equals the historical PP3 value only if compared with the corresponding original row. Do not infer an isolated linking gain.

The current replay uses C1 joint seed 20261015 without RAG. O0_filtered keeps the original output. O0_retain restores any removed pixels with independent slice-fragment IDs. O1 assigns each fragment to the highest overlap nonzero GT ID, with the smaller ID winning ties. All zero-overlap fragments remain independent. O4 assigns foreground overlaps to GT IDs and keeps residual false positives separately. O3 checks GT identity. O0_retain, O1 and O4 must have identical packed foreground SHA256 and Dice. These assignments are diagnostic and do not provide a proven mathematical optimum. O2 and O5 still require the real feature/link and instance paths.

VI_split = H(prediction | GT), VI_merge = H(GT | prediction) in bits on the valid foreground union, retaining unilateral background. Positive overlaps count even a single voxel. ID changes count adjacent scored layers with a change in dominant matched prediction. Any-hit recall is not matched recall at IoU 0.5.
