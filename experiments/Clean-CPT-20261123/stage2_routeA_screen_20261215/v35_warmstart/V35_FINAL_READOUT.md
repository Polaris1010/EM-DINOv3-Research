# v3.5.1 readout

## Matched continuation

W0 and W1 both completed 2,000 updates from the same A0.5 checkpoint. The corrected contextual step-0 gate reproduced both historical volume metrics. The original A0.5 validation runner also matched every archived slice-fragment voxel on .97. The first W0 attempt omitted the K=5 context through an arm-name check, as recorded in V35_CONTEXT_FIX.md.

|Internal volume|W0 PP3 Dice / PQ|W1 PP3 Dice / PQ|W1 F3 PQ unfiltered|W1 F3 PQ 128 voxels|
|---|---|---|---:|---:|
| Jiang25 | .87863 / .37105 | .87819 / .36748 | .05815 | .23734 |
| Müller | .91605 / .42479 | .91541 / .41963 | .19912 | .30238 |

Mean PQ is .39792 for W0 PP3, .39356 for W1 PP3, and .26986 for filtered W1 F3. The auxiliary head's gradient was nonzero at the logged checkpoints, including batches with no positive contact label. Completion time was 901.75 s for W0 and 1010.17 s for W1.

## Boundary calibration and decision

Boundary AUROC/AP against non-contact foreground was .4310/.00183 on Jiang and .3489/.00605 on Müller. Median probabilities at contact/non-contact foreground were .3831/.3972 and .3718/.4106. At .50, contact recall was .1000 and .0528. A lower threshold cannot correct the ranked ordering. No threshold search or additional training was run. Use the full calibration CSV to distinguish probability ranking from bulk sparsity.

|Internal volume|O0 GT/GT|O1 GT/predicted boundary|O2 predicted foreground/GT|O3 predicted/predicted|
|---|---:|---:|---:|---:|
| Jiang25 | .71063 | .56571 | .24734 | .23734 |
| Müller | .99958 | .49748 | .33738 | .30238 |

This table uses the same 128-voxel filter for every row. For predicted foreground and boundary, the filter removed 6,428 of 7,795 Jiang instances and 377 of 745 Müller instances. The PQ change after filtering therefore includes fragment removal. The GT-intervention rows are diagnostic only. Full unfiltered and filtered statistics are archived.

**Decision:** close the current native-contact F3 branch at 2k. It did not add value to the matched PP3 control, and its predicted boundary ranking is weak. Keep Raw-Skip as default. No 8k F3, 40k or SSL escalation.

## Relation and scale

The expanded frozen probe offers no stable contact advantage for Clean-C1. Contact AUROC decreased relative to Clean-C0 on both volumes, while cross-Z AUROC improved modestly relative to Clean-C0 on both. Jiang has only 12 contact pairs and its cross-Z result is below P0. More geometry-controlled contact coverage would be needed to separate representation quality from probe sampling. Current evidence does not justify a new SSL objective. If scale work resumes, first compare decoder-scale behavior on matched inputs with the backbone frozen. Physical spacing remains unverified for five of the 14 development inputs.

## Historical foreground controls

The matched OFP/OFN/O5 replay reproduced historical O5 PQ on each completed volume. The CSV snapshot contains MB-1 six volumes and ME2 ten volumes. Pyra and the ME2-11 rollup are pending in this replay. Compare all rows at fixed flow and linking settings. These GT interventions never set any train or test thresholds.

|Scope|OFP|OFN|O5|
|---|---:|---:|---:|
|MB-1 six volumes|.42944|.50193|.72240|
|ME2 ten volumes|.63791|.57657|.71217|
