# N0–N3 engineering checks

The original N0 checkpoint passed the training smoke described in [15_N0_SMOKE.md](15_N0_SMOKE.md). The two development volumes are internal. They are excluded from training.

## Frozen feature path

The three models use P0, Clean-C0 and Clean-C1 respectively. Each receives the CNN's augmented Z-score input repeated across three channels per XY slice. Frozen BF16 ViT-L/16 features from blocks 5, 11, 17 and 23 enter two residual gates at CNN strides 4 and 8. The first attempt with half-precision fusion returned zero projection gradients after gate opening. The corrected projection and sampling path uses FP32. The output is cast back to the CNN dtype.

Each model passed three forward/backward checks on the central training patches of jiang25_vol1 and muller21_high_c3, including a flip. At initialization the maximum absolute deviation from the N0 checkpoint was zero across all deep supervision outputs. No backbone gradient or parameter version change was detected. Step 2 first-projection gradient norms were 3.66e-12, 4.11e-11 and 4.40e-11. Each run reserved up to 9.236 GiB. These checks used cross-entropy on two patches and establish numerical connectivity only.

## Paired training check

Four fresh runs use the full nnU-Net training loss, seed 20261015, identical CNN initialization and the same 12+2 split. They are separate from the original N0 smoke checkpoint. At iteration 50 the first projection weight change norms were 0.001762, 0.001284 and 0.001147, respectively. The logs share the same input hash at this iteration. The final check compares all 200 input hashes, CNN initialization, finite losses and a held-out output difference with fusion bypassed. The step counter tracks training iterations. AMP optimizer skips are not independently counted.

Run from the server experiment directory with `bash start_matched.sh a matched.py`. Receipts live in `v62_N{0,1,2,3}_a/`. After all receipts exist use `python -B check_matched.py a`. The job logs use the same names with a .log suffix. No long training run was authorized by these checks.

## N0 development reconstruction

The engineering decoder uses interior class probability alone above 0.5, with connected seed voxels above 0.8 and boundary probability below 0.2. The boundary condition is redundant at that seed threshold under three-class softmax. Watershed uses boundary minus interior, with no small-instance filtering. No threshold was tuned. Raw instance counts quantify reconstruction failure under this protocol and cannot establish the capacity of a fully trained N0.

Jiang25 produced 43,483 predicted instances for 719 GT instances. Dice3D reached 0.62419 but PQ3D was 0.00393. Over-segmentation is severe. The whole-volume check and minibatch pseudo Dice use different masks and aggregation rules. Neither establishes an advantage for frozen feature fusion.
