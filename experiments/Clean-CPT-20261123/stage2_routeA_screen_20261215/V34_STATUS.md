# v3.4 execution record

A0 and A05 completed 8,000 updates. Both internal development volumes have final metrics. The two new arms use the same HeadDB and retain the decoder input channel layout. The Raw-Skip input is zero at both resolutions and its convolution parameters are removed. The original raw-enabled runs and weights remain in their original directories.

| Host | Job | Log |
|---|---|---|
| .94 | A0 and A05, completed | A0.log, A05.log |
| .94 | A0-NR, GPU 0 | A0-NR.log |
| .94 | A05-NR, GPU 1 | A05-NR.log |
| .94 | Frozen relation probes, GPU 2 queue | probe.log |
| .98 | Continuous-weights comparison | v34_robust/offline.log |

The revised decoder comparison uses bioimage-cpp 0.10.0 under the MIT license. Explicit observed edges carry attractive, repulsive or low-confidence scores. Missing edges are excluded from the graph. Independent F3 starts from six-neighbor GT contact boundaries and receives voxel perturbations, with a different perturbation denominator from affinity edges. The local edge-veto controls use no degree-based premerge. Since their binary edge sets are disjoint, these controls can reduce to connected components. Use Mutex Watershed to measure component-level mutex constraints. Synthetic probabilities are stress-test inputs.

The screened pair probes balance positive and negative counts within each ROI and use fixed geometric offsets per task. They do not yet match instance volumes. The contact task uses adjacent patch-center IDs as a contact proxy. Interpret AUROC and AP within this sampling protocol. The current relation margin columns are within-minus-between and within-minus-fg_bg, both cosine differences.

Both validation volumes are internal. The axis, physical spacing, and acquisition-level audits are still incomplete. No 40k run is included.
