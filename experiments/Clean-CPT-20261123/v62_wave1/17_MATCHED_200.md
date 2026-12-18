# Paired N0 to N3 smoke results

The four runs passed the 200-iteration check. The initialization hash of CNN parameters and the 200 augmented image batch hashes agreed across arms. These checks cover image tensors, not separate hashes of every target. Each arm evaluated five validation minibatches. AMP step skips were not measured separately. Wall time starts after backbone loading.

| Arm | Validation loss | First projection change (L2) | Mean absolute logit effect | Seconds | Peak reserved GiB |
|---|---:|---:|---:|---:|---:|
| N0 | 0.45249 | NA | NA | 448.7 | 7.29 |
| N1 | 0.45933 | 0.045588672161102295 | 0.0001092025195248425 | 450.0 | 9.22 |
| N2 | 0.46015 | 0.023629851639270782 | 8.006834832485765e-05 | 450.0 | 9.22 |
| N3 | 0.46143 | 0.02002606727182865 | 6.503696931758896e-05 | 450.0 | 9.22 |

The logit effect measures the first validation batch with the fusion path enabled versus bypassed on the same trained CNN. A nonzero effect confirms that the feature path influences prediction. It does not establish a segmentation benefit.

## Independent original N0 smoke checkpoint

| Internal volume | GT instances | Predictions | Dice3D | PQ3D | MAE3D |
|---|---:|---:|---:|---:|---:|
| jiang25_vol2 | 719 | 43483 | 0.624190 | 0.003934 | 42764 |
| muller21_high_c1 | 359 | 27393 | 0.000000 | 0.000000 | 27034 |

Müller has no measured overlap despite many predictions. The present result cannot identify the reason. The paired evaluation records direct voxel intersection before and after watershed and checks the scorer against a direct Dice calculation. It uses the unchanged engineering decoder described in [16_FUSION_GATE.md](16_FUSION_GATE.md). Development cases are internal. No test-set selection, long training or SSL was performed.

Server commands from the experiment directory are `python -B check_matched.py a` and `bash start_volumes.sh` on each of the two hosts. Per-arm outputs go to `v62_pair_N{0,1,2,3}_{volume}/DONE.json`. Paired full-volume results are pending at this snapshot.
