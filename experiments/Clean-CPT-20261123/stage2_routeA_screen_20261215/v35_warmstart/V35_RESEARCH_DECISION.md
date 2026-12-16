# v3.5.1 paired continuation

Raw-Skip is the default following the completed 2×2 experiment. Mean PQ3D was 0.40555 / 0.40644 / 0.39303 / 0.39668 for A0 / A0.5 / A0-NR / A05-NR. Removing the skip lowered mean PQ3D by 0.01114. The earlier A1/A2 run repeated four windows, including two ME2 windows with 3D labels. Its reconstruction failed the internal quality gate. It establishes that the short engineering check did not generalize across the development volume.

W0/W1 use the A0.5 8k checkpoint with per-tensor equality and SHA checks. W1 adds an independent 3D contact boundary head and retains the old output paths. Both runs reset AdamW, use constant LR 1e-5, and use the original paired 2+2 draw schedule. The 3D loss uses a fixed BCE positive weight estimated from the 4,000 ME2 windows of the prescribed 2k continuation. Soft Dice is computed on valid ME2 voxels if the batch contains positives. Valid negatives remain in BCE even if the batch has no positives. Unseen or invalid neighboring voxels do not create contact targets. The reported boundary AUROC is histogram-based, with foreground non-contact voxels as its negative population.

At the first W0 step-0 replay on .97, Jiang25 PQ3D was 0.385946 vs 0.389245 in the archived .94 result. This stopped optimizer entry. The archived A0.5 implementation is replaying on .97 for comparison. W1 passed the same-window unchanged shared-logit check and remains gated on W0. Use both internal development volumes for acceptance and keep test results for historical diagnosis only.

The three research questions remain open. The v3.4 relation probe used adjacent patch centers and only two valid cross-Z samples. The expanded v3.5 probe matches displacement by task and uses within-window instance size buckets. Contact negatives require a true touching label pair within the crop. It does not establish whole-instance size matching or acquisition-independent generalization.

| .97 resource | job | log in v35_warmstart |
|---|---|---|
| GPU 0 | historical implementation step-0 replay | step0_replay.log |
| GPU 1 | W1 waiting on paired acceptance | W1.log |
| GPU 2 | expanded frozen probes | probe_v2.log |
| GPU 3 | matched OFP/OFN/O5 historical replay | foreground_oracle.log |
| CPU | contact target census | boundary_stats.log |
| CPU | nnU-Net-BC input inspection | nnunet_audit2.log |

No 40k or SSL job was started.
