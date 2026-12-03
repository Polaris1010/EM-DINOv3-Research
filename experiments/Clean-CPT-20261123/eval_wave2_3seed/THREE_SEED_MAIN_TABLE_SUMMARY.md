# Clean-CPT three-seed main table

Heads were trained with batch 4 and 40,000 updates. Encoder weights were frozen.
Each seed uses the historical draw rule with its own seed. Postprocessing was selected only on the same 175 CEM-val views.
Means and sample SDs are over seeds 20261014, 20261015 and 20261016. MB-1 uses seven-group equal weighting. Local MitoEM 2.0 test uses ten-volume equal weighting, 5,102 scored planes and Han24 annotation masks.
Clean-CPT exclusion is established at registered MitoVerse volume ID level. Full upstream P0 and CEM per-image provenance is incomplete.

| Encoder | Head | MB-1 Dice | MB-1 PQ | Muscle Dice | Muscle PQ | CEM PQ | External Dice | External PQ | HQ square holes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean-C0_100k | Head C | 0.76455 ± 0.00615 | 0.49833 ± 0.00134 | 0.81876 ± 0.04227 | 0.38355 ± 0.05139 | 0.47943 ± 0.03432 | 0.78425 ± 0.01110 | 0.49764 ± 0.00719 | 0.00000 ± 0.00000 |
| Clean-C0_100k | Head D | 0.76764 ± 0.00362 | 0.51853 ± 0.00244 | 0.82738 ± 0.02286 | 0.41273 ± 0.01617 | 0.52069 ± 0.03196 | 0.78144 ± 0.00250 | 0.52705 ± 0.00447 | 0.00000 ± 0.00000 |
| Clean-C1_100k | Head C | 0.75770 ± 0.00131 | 0.50651 ± 0.00820 | 0.84438 ± 0.01322 | 0.40702 ± 0.01089 | 0.54826 ± 0.01791 | 0.78883 ± 0.01294 | 0.50157 ± 0.00844 | 0.00000 ± 0.00000 |
| Clean-C1_100k | Head D | 0.76131 ± 0.00150 | 0.51506 ± 0.00193 | 0.84752 ± 0.01580 | 0.41779 ± 0.02605 | 0.54527 ± 0.02762 | 0.79100 ± 0.01876 | 0.53484 ± 0.01155 | 0.00000 ± 0.00000 |
| P0 | Head C | 0.73040 ± 0.02000 | 0.48096 ± 0.02181 | 0.84041 ± 0.04824 | 0.41009 ± 0.06992 | 0.57473 ± 0.01330 | 0.72457 ± 0.02590 | 0.45514 ± 0.00935 | 0.33333 ± 0.57735 |
| P0 | Head D | 0.72655 ± 0.01428 | 0.48375 ± 0.00700 | 0.87514 ± 0.02046 | 0.45625 ± 0.02641 | 0.59166 ± 0.00711 | 0.71799 ± 0.02260 | 0.47785 ± 0.02060 | 0.00000 ± 0.00000 |

Figures use seed 20261014. HQ Dice/PQ are unavailable. Primus instance PQ uses connected components. Group D uses the two Clean-C0 heads and the nominal 128-pixel grid.
The PNGs and their review ZIP are stored on the research server.
