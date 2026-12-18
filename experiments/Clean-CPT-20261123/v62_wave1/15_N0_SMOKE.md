# Full-plan N0 engineering gate

12 full training cases passed data integrity and fingerprint extraction. The plan was frozen before the two internal development cases were added. All 14 were exported and preprocessed. Split IDs were checked against split_audit.csv. The 3D full-resolution PlainConvUNet uses batch 2, patch 80×160×192 ZYX, Z-score normalization and 16×11.5×11.5 nm planned spacing.

The .98 v62_gate run logged 200 optimization steps and 5 validation batches. Train loss 0.5381, validation loss 0.3041. Finite gradient norms ranged from 0.315556 to 3.323093. Peak reserved memory 7.2910 GiB. Wall time 466.96 s including setup and data unpacking, epoch time 210.45 s. Validation minibatch pseudo Dice 0.4591 and 0.1516 correspond to interior and contour. These are not full-volume metrics. This smoke checkpoint is separate from the matched screening schedule.

Server sources relative to the run directory: plan2.log, smoke.log, N0_SMOKE.json, bc_full2/nnUNet_results/Dataset962_BCFull/Smoke__nnUNetPlans__3d_fullres/fold_0/checkpoint_final.pth.

Checkpoint SHA-256 `973e4164496f0f3d052853dc3da41305bd25fb39a66a27b0b7de53981d028cd4`.

This entry supersedes preprocessing progress in 13 and 14. Whole-volume segmentation, frozen-backbone integration and the matched N0–N3 performance comparison remain separate gates.
