# MB-1 fixed-protocol comparison

R15.2 MitoNet v1 uses the STAR Methods adapter with C2 on C. elegans and the prespecified parameters on the other five volumes. TEM uses T1 for all 100 images. The exact publication implementation is unverified. The original R15 results remain separate. IB and ZIB use R7-V0 and R7-2D-V0. The two μSAM2 entries retain their native postprocessing.

Each entry uses the same case list, ground-truth counts and full-sample scoring definitions. Training exposure, model input context and computational budgets differ. These results come from previously examined benchmarks. The comparisons are descriptive. For the six AIS volumes, only the historical scoring receipts could be verified. PQ was checked using SQ and the integer counts.

Three downstream seeds are reported as mean ± sample standard deviation for IB and ZIB. Single-weight baselines have one score. The six 3D volumes include salivary gland. TEM scores are means over 100 independently scored 2D images. All7 gives each 3D volume one vote and all TEM images together one vote. It is a project-defined mixed-dimensional average. All aggregation precedes rounding.

## MB-1-3D6

| Method | PQ | mSA | Dice |
|---|---:|---:|---:|
| MitoNet-PaperSpec | 0.5022 | 0.3372 | 0.7711 |
| IB | 0.5214 ± 0.0037 | 0.3434 ± 0.0079 | **0.7865 ± 0.0039** |
| ZIB | **0.5227 ± 0.0140** | **0.3455 ± 0.0168** | 0.7857 ± 0.0056 |
| uSAM2-AIS | 0.3985 | 0.2721 | 0.6372 |
| uSAM2-APG | 0.4356 | 0.3006 | 0.6351 |

## TEM-100

| Method | PQ | mSA | Dice |
|---|---:|---:|---:|
| MitoNet-PaperSpec | 0.5748 | 0.3928 | **0.8244** |
| IB | 0.5976 ± 0.0023 | 0.4117 ± 0.0008 | 0.8115 ± 0.0066 |
| ZIB | 0.6066 ± 0.0345 | 0.4212 ± 0.0331 | 0.8081 ± 0.0196 |
| uSAM2-AIS | 0.5485 | 0.3635 | 0.7314 |
| uSAM2-APG | **0.6122** | **0.4324** | 0.7272 |

## MB-1-All7

| Method | PQ | mSA | Dice |
|---|---:|---:|---:|
| MitoNet-PaperSpec | 0.5126 | 0.3451 | 0.7787 |
| IB | 0.5323 ± 0.0034 | 0.3531 ± 0.0069 | **0.7901 ± 0.0041** |
| ZIB | **0.5347 ± 0.0169** | **0.3563 ± 0.0192** | 0.7889 ± 0.0040 |
| uSAM2-AIS | 0.4199 | 0.2852 | 0.6507 |
| uSAM2-APG | 0.4608 | 0.3194 | 0.6483 |

## Reading the results

Bold indicates the highest observed mean for the stated metric. The ordering does not establish statistical significance. The main method remains IB. ZIB is an extension. The 3D and 2D columns should be considered separately when interpreting All7.

[MitoNet Table 1 and STAR Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC9883049/) · [Per-seed results](mb1_fair_by_seed.csv) · [Numeric cross-checks](mb1_fair_checks.csv)
