# v7.7 interim results · 25 December 2026

All three external baselines finished all 17 volumes. The six BCD arms stopped before the 200-update gate. Their absence from [the combined table](ALL_MODELS.csv) is intentional.

Each cell gives mSA / PQ3D / Dice3D. Higher is better. ME2-10 excludes Pyra. ME2-11 averages all volumes. ME2-8 averages volumes within each of eight subsets and gives each subset equal weight. MB1-6 excludes TEM-100 and retains salivary_gland with zero instance scores for all three models.

| Cohort | MitoNet-v1 ZS | MitoNet-v1 ME2 FT | μSAM2 AIS |
|---|---|---|---|
| ME2-10 | .0854 / .1757 / .4808 | .1078 / .2172 / .5485 | .3318 / .5461 / .9063 |
| ME2-11 | .0868 / .1802 / .5044 | .1033 / .2112 / .5668 | .3223 / .5317 / .8979 |
| ME2-8 | .1167 / .2374 / .6240 | .0852 / .1840 / .5308 | .3463 / .5616 / .8970 |
| Pyra | .1013 / .2252 / .7406 | .0585 / .1507 / .7501 | .2278 / .3871 / .8146 |
| MB1-6 | .2634 / .4346 / .6723 | .0347 / .0999 / .2600 | .2721 / .3985 / .6372 |

Fine-tuning improved ME2-11 PQ by 0.0310 but reduced ME2-8 PQ by 0.0534. The three Beta cases all had zero PQ before fine-tuning. Giving Beta three votes instead of one changes the interpretation. MB1-6 PQ declined by 0.3347.

## Scope and checks

These are nonblind results. FT used one seed, ME2 train only, valid-mask loss, 16 patches per official validation volume, and full-network updates. Of 2,000 updates, step 1,400 had the best sampled validation Dice (0.805389). This is a local adaptation. ZS and FT share the three-axis pipeline, with a local spacing-dependent median kernel, confidence 0.5 and minimum size 500. μSAM2 used hvit_s_em_mito with automatic 3D AIS. Treat ME2 as in-domain for FT and AIS. MitoNet has CEM supervision and prior Lucchi exposure limits strict OOD claims for AIS.

ZS and AIS used the project VolumeScore and ten-threshold matching. FT also ran the official v24576012 reference scorer on 17/17 cases. Direct official rescoring remains unverified for ZS and AIS. The archived queue is the latest source snapshot. Run verify_tables.py to check denominators, PQ identities and aggregate arithmetic. This check does not rescore masks. Resource columns are inference seconds, reserved GPU GiB and process high-water RSS GiB. RSS can include earlier volumes. Aggregate counts are means.

## Paired training status

The [manifest](../../research/v77_official_me2_cem/DATA_MANIFEST.json) lists 27 ME2 train, 11 validation and 11 excluded test cases. All 38 development volumes were prepared. The CEM training index contains 20,447 samples. N0, P0 FG1, C0 FG0, C0 FG1, C7 and C9 each completed 22 updates with the same input, target and source sequence hash prefix 9d2a8a2e7b54858c. The loader exhausted 512 attempts on me2-pyra_train04. No 200-step approval or 10k result exists.

A read-only check of the packed valid mask found 1,429,591 fully valid origins among 7,204,520 possible placements of a 175 × 275 × 242 crop on the 938 × 356 × 356 grid. This rules out an empty set of geometrically valid windows. It does not establish eligibility under forced foreground sampling. A sampler repair should preserve the validity guard and check both sampling modes before retrying.

Combined CSV SHA-256 6b081c885f20ead6a6dc02b117007cd4e6030d59955da6d6cc15c52ca4acc6a8
