# Route A and B • first evidence checkpoint

Baseline 120275b on codex/argon-results-20261122. See 00_ASSET_MANIFEST.json for source hashes. New outputs are staged independently. No checkpoint changes.

|Status|Scope|Finding|
|---|---|---|
|VERIFIED_COMPLETED|Previous diagnostics|255 archived Oracle rows and 82 repair rows. Both final tables supersede the four-volume snapshot.|
|VERIFIED_COMPLETED|3A|PP3 → weighted mutex PQ3D was 0.30037 → 0.31755 on MB-1 six volumes and 0.51669 → 0.55662 on five selected ME2 volumes. Inspect Lucchi++ and kidney contributions before generalizing.|
|VERIFIED_COMPLETED|3B|Raw EDT peaks → smoothed h-maxima gave 0.09914 → 0.26673 and 0.09653 → 0.51633 respectively. The latter nearly matches PP3 on these five volumes.|
|VERIFIED_COMPLETED|3C|Half-resolution Gap1 raised Lucchi++ from 0.49371 to 0.63229. Plain PP3 kidney fell from 0.63333 to 0.37188. Keep native inputs.|
|VERIFIED_COMPLETED|A-NoRawSkip|The earlier 40k experiment matched crop hashes and froze the encoder. Its CEM decoder, training regime and CC instances differ from Joint HeadDB. It cannot establish a general causal claim.|
|VERIFIED_COMPLETED|Route B pilot|14 selected train/validation windows per encoder, four layers. No test-label selection.|
|RUNNING|0B–D at launch|Read fixed.log and gt_probe.log. Partial CSV files are snapshots until all designated volumes pass.|
|UNVERIFIED|Acquisition isolation|Jurkat and Macrophage share acquisition identifiers with CPT candidates. Müller dHash zero did not establish identical raw images. No strict acquisition isolation claim.|
|PLANNED|Training|Hold 40k. Verify spacing, full object geometry and conflict before freezing protocol. The split has 13 usable training volumes and one official validation volume. The local unsplit Pyra source requires ROI coordinates and stays outside training.|

Direct MitoNet and μSAM2 runs use released weights. Joint uses supervised CEM and ME2. Comparison with ME2-only nnU-Net requires separate disclosure. No new pretraining.
