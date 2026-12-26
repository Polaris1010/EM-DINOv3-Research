# v7.8 paired 10k and locked external evaluation · 2026-12-27

The four added runs reached 10,000 steps. Pair receipts match at 200, 2,000, 6,000 and 10,000 steps. The first seed (20261015) compares P0 R11 to Clean-C0 R11 and R01+C9 to R01. Seed 20261016 pairs Clean-C0 R11 and its C9 variant. See [internal results](../../research/v78_clean/paired_1226c/internalD.csv) for all 44 model-case pairs, both volume rules.

[External per-volume results](volumes.csv) and [macro results](macro.csv) cover all 80 model-volume pairs on MB-1 six volumes and ME2 ten volumes. Pyra test remains pending and is excluded here. These exposed tests are descriptive only. No external tuning or selection. ME2 is in-domain. APG uses hvit_s_em_mito without fine-tuning, with possible Lucchi image overlap. See [defaults](apg_defaults.json) and [receipts](apg_receipts.json).

V0 retains all final predictions. V15 deletes predicted IDs smaller than 15 million cubic nanometres. No GT filtering. IoU matching uses >= 0.50, mSA averages ten thresholds through 0.95. Volume means retain zero PQ. Undefined SQ is excluded only from SQ and its denominator is SQ_n. Counts are summed.

| Model | Dataset | Volume rule | PQ | mSA | Dice | SQ | RQ | TP | FP | FN |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| N0_10k | MB1-6 | V0 | 0.3695 | 0.2253 | 0.6599 | 0.7598 | 0.4503 | 345 | 2110 | 323 |
| N0_10k | MB1-6 | V15 | 0.4112 | 0.2623 | 0.6512 | 0.7750 | 0.4905 | 276 | 835 | 392 |
| N0_10k | ME2-10 | V0 | 0.4350 | 0.2466 | 0.8907 | 0.8203 | 0.5290 | 2431 | 3155 | 1085 |
| N0_10k | ME2-10 | V15 | 0.5116 | 0.3090 | 0.8881 | 0.8248 | 0.6180 | 2109 | 1247 | 1407 |
| R11_FG1_10k | MB1-6 | V0 | 0.4696 | 0.3001 | 0.7829 | 0.7903 | 0.5700 | 398 | 1201 | 270 |
| R11_FG1_10k | MB1-6 | V15 | 0.5069 | 0.3300 | 0.7805 | 0.8043 | 0.6048 | 319 | 344 | 349 |
| R11_FG1_10k | ME2-10 | V0 | 0.4045 | 0.2280 | 0.9191 | 0.8222 | 0.4909 | 1979 | 1734 | 1537 |
| R11_FG1_10k | ME2-10 | V15 | 0.4613 | 0.2753 | 0.9162 | 0.8259 | 0.5564 | 1658 | 626 | 1858 |
| C9_FG1_10k | MB1-6 | V0 | 0.4660 | 0.2993 | 0.7788 | 0.8028 | 0.5624 | 393 | 1354 | 275 |
| C9_FG1_10k | MB1-6 | V15 | 0.4997 | 0.3273 | 0.7750 | 0.8167 | 0.5919 | 308 | 387 | 360 |
| C9_FG1_10k | ME2-10 | V0 | 0.4075 | 0.2316 | 0.9183 | 0.8244 | 0.4944 | 2116 | 2070 | 1400 |
| C9_FG1_10k | ME2-10 | V15 | 0.4785 | 0.2899 | 0.9157 | 0.8288 | 0.5757 | 1769 | 681 | 1747 |
| P0_FG1_10k | MB1-6 | V0 | 0.4780 | 0.3101 | 0.7296 | 0.8298 | 0.5752 | 423 | 2653 | 245 |
| P0_FG1_10k | MB1-6 | V15 | 0.5086 | 0.3363 | 0.7249 | 0.8463 | 0.6012 | 340 | 1311 | 328 |
| P0_FG1_10k | ME2-10 | V0 | 0.4819 | 0.2848 | 0.9098 | 0.8240 | 0.5833 | 2483 | 2097 | 1033 |
| P0_FG1_10k | ME2-10 | V15 | 0.5442 | 0.3413 | 0.9071 | 0.8284 | 0.6546 | 2143 | 876 | 1373 |
| APG | MB1-6 | V0 | 0.4356 | 0.3006 | 0.6351 | 0.8353 | 0.5048 | 273 | 481 | 395 |
| APG | MB1-6 | V15 | 0.4243 | 0.2866 | 0.6268 | 0.8437 | 0.4857 | 234 | 374 | 434 |
| APG | ME2-10 | V0 | 0.3781 | 0.1968 | 0.8569 | 0.7841 | 0.4770 | 2270 | 4249 | 1246 |
| APG | ME2-10 | V15 | 0.4123 | 0.2214 | 0.8383 | 0.7890 | 0.5169 | 1907 | 2416 | 1609 |

Update on 27 December. N0 Pyra and N0 ME2-11 are now included in the CSVs. See [paired ME2-10 diagnostics](diag27/REPORT.md).
