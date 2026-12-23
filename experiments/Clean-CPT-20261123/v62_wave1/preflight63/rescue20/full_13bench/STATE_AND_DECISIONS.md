# v7.5 | 2026-12-23 01:56:09.029277+00:00

2130123 reference, aa5307e published audit. Freeze external scores. ME2 12 train + Jiang25/Muller development only. No CPT or B/C.

S7/G3/G5 interpolate FP32 BCD logits between CNN and fused decoder outputs at each scale. G5 EMA 0.99; auxiliary 0.1; C/D low-D contour (includes outer) x6. No external routing.

## Training

['S7', 504, 1.88229, 13.49, 1.13, '200 paired PASS']

['G3', 504, 1.85125, 14.18, 1.134, '200 paired PASS']

['G5', 473, 2.4283, 9.88, 1.257, '200 paired PASS']

## D1 | partner 3 FG1, 2 FG0, 1 P0. Locked pure ME2 parameters.

model volume Dice PQ SQ RQ bridge Split Merge

D1_1_H000 jiang25_vol2 0.86917 0.54879 0.79347 0.69163 0.1 168 154

D1_1_H000 muller21_high_c1 0.92928 0.71296 0.83419 0.85468 0.32331 193 163

D1_1_H001 jiang25_vol2 0.87044 0.56254 0.79644 0.70632 0.10952 150 160

D1_1_H001 muller21_high_c1 0.92974 0.64068 0.83672 0.7657 0.42857 171 127

D1_1_H010 jiang25_vol2 0.86917 0.54879 0.79347 0.69163 0.1 168 154

D1_1_H010 muller21_high_c1 0.92928 0.71526 0.83527 0.85632 0.31955 193 164

D1_1_H011 jiang25_vol2 0.87042 0.55785 0.7976 0.69941 0.11429 148 160

D1_1_H011 muller21_high_c1 0.92974 0.60682 0.8324 0.729 0.47744 142 110

D1_1_H100 jiang25_vol2 0.86881 0.54629 0.79808 0.68451 0.1 163 148

D1_1_H100 muller21_high_c1 0.7328 0.70331 0.83665 0.84062 0.32331 189 167

D1_1_H101 jiang25_vol2 0.86267 0.55036 0.80202 0.68621 0.10952 142 137

D1_1_H110 jiang25_vol2 0.86881 0.54629 0.79808 0.68451 0.1 163 148

D1_1_H111 jiang25_vol2 0.86255 0.54598 0.80275 0.68015 0.11429 140 138

D1_2_H000 jiang25_vol2 0.86917 0.54879 0.79347 0.69163 0.1 168 154

D1_2_H000 muller21_high_c1 0.92928 0.71296 0.83419 0.85468 0.32331 193 163

D1_2_H001 jiang25_vol2 0.8706 0.55671 0.79645 0.699 0.10476 159 160

D1_2_H001 muller21_high_c1 0.93025 0.6584 0.83372 0.78971 0.40602 176 136

D1_2_H010 jiang25_vol2 0.86922 0.54884 0.79355 0.69163 0.1 168 154

D1_2_H010 muller21_high_c1 0.92928 0.7149 0.83485 0.85632 0.32331 193 164

D1_2_H011 jiang25_vol2 0.87064 0.55665 0.79636 0.699 0.10476 159 161

D1_2_H011 muller21_high_c1 0.93026 0.63618 0.82653 0.76971 0.42857 162 126

D1_2_H100 jiang25_vol2 0.89008 0.56289 0.81048 0.69452 0.1 147 109

D1_2_H100 muller21_high_c1 0.93398 0.72676 0.83746 0.86782 0.32331 188 166

D1_2_H101 jiang25_vol2 0.88968 0.57166 0.8142 0.70211 0.10476 132 99

D1_2_H110 jiang25_vol2 0.89008 0.56289 0.81048 0.69452 0.1 147 109

D1_2_H111 jiang25_vol2 0.8897 0.57216 0.81406 0.70285 0.10476 132 100

D1_3_H000 jiang25_vol2 0.86917 0.54879 0.79347 0.69163 0.1 168 154

D1_3_H000 muller21_high_c1 0.92928 0.71296 0.83419 0.85468 0.32331 193 163

D1_3_H001 jiang25_vol2 0.87254 0.56433 0.79573 0.7092 0.1 154 154

D1_3_H001 muller21_high_c1 0.9302 0.6254 0.83562 0.74843 0.5 155 114

D1_3_H010 jiang25_vol2 0.86917 0.54879 0.79347 0.69163 0.1 168 154

D1_3_H010 muller21_high_c1 0.92928 0.71296 0.83419 0.85468 0.32331 193 163

D1_3_H011 jiang25_vol2 0.87254 0.56317 0.79606 0.70745 0.1 154 155

D1_3_H011 muller21_high_c1 0.93021 0.57215 0.83611 0.6843 0.59398 109 89

D1_3_H100 jiang25_vol2 0.89091 0.56548 0.81177 0.69661 0.1 157 123

D1_3_H100 muller21_high_c1 0.62742 0.71333 0.83774 0.85149 0.32331 191 169

D1_3_H101 jiang25_vol2 0.89135 0.58061 0.81538 0.71208 0.10476 135 113

D1_3_H110 jiang25_vol2 0.89091 0.56548 0.81177 0.69661 0.1 157 123

D1_3_H111 jiang25_vol2 0.89142 0.57906 0.81564 0.70995 0.10476 135 114

## D2/D3 | contact-enriched windows; normalized by dz/dxy. AP = average precision. Preliminary linear probes with iteration warnings cannot release M2.

Clean-C0_100k.csv {'volume': 'jiang25_vol2', 'layer': 'gray', 'task': 'D2', 'count': '680140', 'positive': '8617', 'AUROC': '0.510586932783946', 'AP': '0.013132616294115312', 'R1': None, 'R5': None}

Clean-C0_100k.csv {'volume': 'jiang25_vol2', 'layer': '5', 'task': 'D2', 'count': '680140', 'positive': '8617', 'AUROC': '0.6181319829180025', 'AP': '0.023358491260441608', 'R1': None, 'R5': None}

Clean-C0_100k.csv {'volume': 'jiang25_vol2', 'layer': '11', 'task': 'D2', 'count': '680140', 'positive': '8617', 'AUROC': '0.6265324385456466', 'AP': '0.019714487871009895', 'R1': None, 'R5': None}

Clean-C0_100k.csv {'volume': 'jiang25_vol2', 'layer': '17', 'task': 'D2', 'count': '680140', 'positive': '8617', 'AUROC': '0.7407622817287827', 'AP': '0.030378012882975987', 'R1': None, 'R5': None}

Clean-C0_100k.csv {'volume': 'jiang25_vol2', 'layer': '23', 'task': 'D2', 'count': '680140', 'positive': '8617', 'AUROC': '0.7568748202068326', 'AP': '0.02652287165211312', 'R1': None, 'R5': None}

Clean-C0_100k.csv {'volume': 'muller21_high_c1', 'layer': 'gray', 'task': 'D2', 'count': '393805', 'positive': '1699', 'AUROC': '0.6702611612569587', 'AP': '0.01628288882284347', 'R1': None, 'R5': None}

Clean-C0_100k.csv {'volume': 'muller21_high_c1', 'layer': '5', 'task': 'D2', 'count': '393805', 'positive': '1699', 'AUROC': '0.4995601444957676', 'AP': '0.004761135000989642', 'R1': None, 'R5': None}

Clean-C0_100k.csv {'volume': 'muller21_high_c1', 'layer': '11', 'task': 'D2', 'count': '393805', 'positive': '1699', 'AUROC': '0.5491580925791808', 'AP': '0.004949747983270289', 'R1': None, 'R5': None}

Clean-C0_100k.csv {'volume': 'muller21_high_c1', 'layer': '17', 'task': 'D2', 'count': '393805', 'positive': '1699', 'AUROC': '0.5859058620462226', 'AP': '0.005358843731145227', 'R1': None, 'R5': None}

Clean-C0_100k.csv {'volume': 'muller21_high_c1', 'layer': '23', 'task': 'D2', 'count': '393805', 'positive': '1699', 'AUROC': '0.5716354058708231', 'AP': '0.004941542672154096', 'R1': None, 'R5': None}

Clean-C0_100k_jiang25_vol2_dense.csv {'model': 'Clean-C0_100k', 'volume': 'jiang25_vol2', 'layer': 'gray', 'n': '9396676', 'contact': '12556', 'roc': '0.5097352663026127', 'ap': '0.001387541280833454'}

Clean-C0_100k_jiang25_vol2_dense.csv {'model': 'Clean-C0_100k', 'volume': 'jiang25_vol2', 'layer': '5', 'n': '9396676', 'contact': '12556', 'roc': '0.6450797580244341', 'ap': '0.003034212660095882'}

Clean-C0_100k_jiang25_vol2_dense.csv {'model': 'Clean-C0_100k', 'volume': 'jiang25_vol2', 'layer': '11', 'n': '9396676', 'contact': '12556', 'roc': '0.6292062562774994', 'ap': '0.002252286425673989'}

Clean-C0_100k_jiang25_vol2_dense.csv {'model': 'Clean-C0_100k', 'volume': 'jiang25_vol2', 'layer': '17', 'n': '9396676', 'contact': '12556', 'roc': '0.7245262989813716', 'ap': '0.0033227384322766203'}

Clean-C0_100k_jiang25_vol2_dense.csv {'model': 'Clean-C0_100k', 'volume': 'jiang25_vol2', 'layer': '23', 'n': '9396676', 'contact': '12556', 'roc': '0.7325289252106046', 'ap': '0.003144582608762053'}

P0.csv {'volume': 'jiang25_vol2', 'layer': 'gray', 'task': 'D2', 'count': '680140', 'positive': '8617', 'AUROC': '0.510586932783946', 'AP': '0.013132616294115312', 'R1': None, 'R5': None}

P0.csv {'volume': 'jiang25_vol2', 'layer': '5', 'task': 'D2', 'count': '680140', 'positive': '8617', 'AUROC': '0.6035383515002903', 'AP': '0.021986079428255187', 'R1': None, 'R5': None}

P0.csv {'volume': 'jiang25_vol2', 'layer': '11', 'task': 'D2', 'count': '680140', 'positive': '8617', 'AUROC': '0.647485046277064', 'AP': '0.02517123728954452', 'R1': None, 'R5': None}

P0.csv {'volume': 'jiang25_vol2', 'layer': '17', 'task': 'D2', 'count': '680140', 'positive': '8617', 'AUROC': '0.6366301792787031', 'AP': '0.021302884375030976', 'R1': None, 'R5': None}

P0.csv {'volume': 'jiang25_vol2', 'layer': '23', 'task': 'D2', 'count': '680140', 'positive': '8617', 'AUROC': '0.6666257278539981', 'AP': '0.034982287776591056', 'R1': None, 'R5': None}

P0.csv {'volume': 'muller21_high_c1', 'layer': 'gray', 'task': 'D2', 'count': '393805', 'positive': '1699', 'AUROC': '0.6702611612569587', 'AP': '0.01628288882284347', 'R1': None, 'R5': None}

P0.csv {'volume': 'muller21_high_c1', 'layer': '5', 'task': 'D2', 'count': '393805', 'positive': '1699', 'AUROC': '0.49010729843514733', 'AP': '0.00454589886208564', 'R1': None, 'R5': None}

P0.csv {'volume': 'muller21_high_c1', 'layer': '11', 'task': 'D2', 'count': '393805', 'positive': '1699', 'AUROC': '0.6257627008866958', 'AP': '0.00587721175199459', 'R1': None, 'R5': None}

P0.csv {'volume': 'muller21_high_c1', 'layer': '17', 'task': 'D2', 'count': '393805', 'positive': '1699', 'AUROC': '0.6064605756823988', 'AP': '0.0056407002078404', 'R1': None, 'R5': None}

P0.csv {'volume': 'muller21_high_c1', 'layer': '23', 'task': 'D2', 'count': '393805', 'positive': '1699', 'AUROC': '0.5209717219893756', 'AP': '0.004572421222720883', 'R1': None, 'R5': None}

P0.csv {'volume': 'jiang25_vol2', 'layer': '5', 'task': 'fg', 'count': '18432', 'positive': '9216', 'AUROC': '0.8509450488620335', 'AP': '0.8348564420256437', 'R1': None, 'R5': None}

P0.csv {'volume': 'muller21_high_c1', 'layer': '5', 'task': 'fg', 'count': '16528', 'positive': '8264', 'AUROC': '0.9426506218084901', 'AP': '0.9428728108755859', 'R1': None, 'R5': None}

P0.csv {'volume': 'jiang25_vol2', 'layer': '5', 'task': 'identity', 'count': '23896', 'positive': '11948', 'AUROC': '0.5618444138975622', 'AP': '0.552419937702499', 'R1': None, 'R5': None}

P0.csv {'volume': 'muller21_high_c1', 'layer': '5', 'task': 'identity', 'count': '18700', 'positive': '9350', 'AUROC': '0.5875499213589179', 'AP': '0.581045731870041', 'R1': None, 'R5': None}

P0.csv {'volume': 'jiang25_vol2', 'layer': '5', 'task': 'contact', 'count': '314', 'positive': '157', 'AUROC': '0.6359690048277821', 'AP': '0.6271185233723551', 'R1': None, 'R5': None}

P0.csv {'volume': 'muller21_high_c1', 'layer': '5', 'task': 'contact', 'count': '3148', 'positive': '1574', 'AUROC': '0.5587295295696104', 'AP': '0.5406893075630986', 'R1': None, 'R5': None}

P0.csv {'volume': 'jiang25_vol2', 'layer': '5', 'task': 'crossZ', 'count': '7212', 'positive': '3606', 'AUROC': '0.6482419453126897', 'AP': '0.6185524632140597', 'R1': None, 'R5': None}

P0.csv {'volume': 'muller21_high_c1', 'layer': '5', 'task': 'crossZ', 'count': '3316', 'positive': '1658', 'AUROC': '0.5621523235662599', 'AP': '0.551833243316022', 'R1': None, 'R5': None}

P0.csv {'volume': 'jiang25_vol2', 'layer': '11', 'task': 'fg', 'count': '18432', 'positive': '9216', 'AUROC': '0.9270155047192987', 'AP': '0.9231574037748189', 'R1': None, 'R5': None}

P0.csv {'volume': 'muller21_high_c1', 'layer': '11', 'task': 'fg', 'count': '16528', 'positive': '8264', 'AUROC': '0.9818127430092523', 'AP': '0.9804030910720771', 'R1': None, 'R5': None}

P0.csv {'volume': 'jiang25_vol2', 'layer': '11', 'task': 'identity', 'count': '23896', 'positive': '11948', 'AUROC': '0.7273479758677515', 'AP': '0.7306506130693644', 'R1': None, 'R5': None}

P0.csv {'volume': 'muller21_high_c1', 'layer': '11', 'task': 'identity', 'count': '18700', 'positive': '9350', 'AUROC': '0.6435525980153851', 'AP': '0.6416695340248387', 'R1': None, 'R5': None}

P0.csv {'volume': 'jiang25_vol2', 'layer': '11', 'task': 'contact', 'count': '314', 'positive': '157', 'AUROC': '0.6241226824617632', 'AP': '0.5703935928260685', 'R1': None, 'R5': None}

P0.csv {'volume': 'muller21_high_c1', 'layer': '11', 'task': 'contact', 'count': '3148', 'positive': '1574', 'AUROC': '0.6245335979036729', 'AP': '0.598325642636168', 'R1': None, 'R5': None}

P0.csv {'volume': 'jiang25_vol2', 'layer': '11', 'task': 'crossZ', 'count': '7212', 'positive': '3606', 'AUROC': '0.5689421464010959', 'AP': '0.5620067302025701', 'R1': None, 'R5': None}

P0.csv {'volume': 'muller21_high_c1', 'layer': '11', 'task': 'crossZ', 'count': '3316', 'positive': '1658', 'AUROC': '0.5433277773008304', 'AP': '0.5398296105714506', 'R1': None, 'R5': None}

P0.csv {'volume': 'jiang25_vol2', 'layer': '17', 'task': 'fg', 'count': '18432', 'positive': '9216', 'AUROC': '0.926052693967466', 'AP': '0.9204578769714685', 'R1': None, 'R5': None}

P0.csv {'volume': 'muller21_high_c1', 'layer': '17', 'task': 'fg', 'count': '16528', 'positive': '8264', 'AUROC': '0.9791727189578376', 'AP': '0.9768060358272472', 'R1': None, 'R5': None}

P0.csv {'volume': 'jiang25_vol2', 'layer': '17', 'task': 'identity', 'count': '23896', 'positive': '11948', 'AUROC': '0.8010812029003261', 'AP': '0.8122915616495981', 'R1': None, 'R5': None}

P0.csv {'volume': 'muller21_high_c1', 'layer': '17', 'task': 'identity', 'count': '18700', 'positive': '9350', 'AUROC': '0.6713625325288113', 'AP': '0.6776023025895678', 'R1': None, 'R5': None}

P0.csv {'volume': 'jiang25_vol2', 'layer': '17', 'task': 'contact', 'count': '314', 'positive': '157', 'AUROC': '0.6902105562091769', 'AP': '0.6417261006606736', 'R1': None, 'R5': None}

P0.csv {'volume': 'muller21_high_c1', 'layer': '17', 'task': 'contact', 'count': '3148', 'positive': '1574', 'AUROC': '0.6393805631214995', 'AP': '0.6184504868055541', 'R1': None, 'R5': None}

P0.csv {'volume': 'jiang25_vol2', 'layer': '17', 'task': 'crossZ', 'count': '7212', 'positive': '3606', 'AUROC': '0.5185666860156963', 'AP': '0.5356320614331087', 'R1': None, 'R5': None}

P0.csv {'volume': 'muller21_high_c1', 'layer': '17', 'task': 'crossZ', 'count': '3316', 'positive': '1658', 'AUROC': '0.5224242660143966', 'AP': '0.5035172233734435', 'R1': None, 'R5': None}

P0.csv {'volume': 'jiang25_vol2', 'layer': '23', 'task': 'fg', 'count': '18432', 'positive': '9216', 'AUROC': '0.9224371968964', 'AP': '0.9136918748856553', 'R1': None, 'R5': None}

P0.csv {'volume': 'muller21_high_c1', 'layer': '23', 'task': 'fg', 'count': '16528', 'positive': '8264', 'AUROC': '0.9697831553881635', 'AP': '0.9671430906239894', 'R1': None, 'R5': None}

P0.csv {'volume': 'jiang25_vol2', 'layer': '23', 'task': 'identity', 'count': '23896', 'positive': '11948', 'AUROC': '0.7089653592080579', 'AP': '0.7130668651279949', 'R1': None, 'R5': None}

P0.csv {'volume': 'muller21_high_c1', 'layer': '23', 'task': 'identity', 'count': '18700', 'positive': '9350', 'AUROC': '0.6572556035345591', 'AP': '0.6573726987920201', 'R1': None, 'R5': None}

P0.csv {'volume': 'jiang25_vol2', 'layer': '23', 'task': 'contact', 'count': '314', 'positive': '157', 'AUROC': '0.6776339810945678', 'AP': '0.6286376285001417', 'R1': None, 'R5': None}

P0.csv {'volume': 'muller21_high_c1', 'layer': '23', 'task': 'contact', 'count': '3148', 'positive': '1574', 'AUROC': '0.6461543926157105', 'AP': '0.6193422859056914', 'R1': None, 'R5': None}

P0.csv {'volume': 'jiang25_vol2', 'layer': '23', 'task': 'crossZ', 'count': '7212', 'positive': '3606', 'AUROC': '0.5606747428101744', 'AP': '0.5747906921526015', 'R1': None, 'R5': None}

P0.csv {'volume': 'muller21_high_c1', 'layer': '23', 'task': 'crossZ', 'count': '3316', 'positive': '1658', 'AUROC': '0.5566473405981308', 'AP': '0.5353607036169763', 'R1': None, 'R5': None}D1 interim (internal, original unmasked pipeline): switching D alone improves Jiang PQ but worsens Muller PQ and seed bridges. Do not infer final mechanism. Hold M2 pending convergence and matched probes.

## v7.6 | internal intervention and identity audit 01 2026-12-23T02:21:01.253030+00:00

CCFA-Skills v0.13.0 (mikubaka88/CCFA-Skills local SKILL.md, single manual review, no independent agents or scores). Each stage below applies ccf-idea-reviewer, ccf-literature-searcher, ccf-experiment-designer, ccf-integrity-auditor and ccf-idea-optimizer in that order.

D0/D1. Attribute unmatched objects before inferring split or merge mechanisms. [EM proofreading](https://arxiv.org/pdf/1708.02599) detects and repairs errors, here the question is where transfer changes matching. Compare identical border rules across four models. Exclusive overlap components account for 1-PQ once, seed and filter flags overlap. D0 8/8, Müller contact FN 53 to 142 of 242, isolated FN 9 to 5 of 117. D1 48/48 uses original preprocessing, swapped models are diagnostic only. Prioritize contact attribution with complete context.

M1-A. Residual utility after discrete decoding is the testable contribution. [TIGER](https://arxiv.org/pdf/2606.15765) already supervises counterfactual routing with rerouting and pixel loss. [MALIS](https://proceedings.neurips.cc/paper_files/paper/2009/hash/68d30a9594728bc39aa24be94b319d21-Abstract.html) and [constrained MALIS](https://arxiv.org/pdf/1709.02974) supervise maximin connectivity. [Structured PQ](https://arxiv.org/pdf/2106.03188) differentiates a partition surrogate. Compare same frozen teacher local on/off against pixel utility, contact voting, confidence and disagreement with equal feature budgets. Pilot intervenes at final BCD logit difference, not hidden residual gates. Teacher saw training sources. Matched offline fit 8/1260 nonzero, all Jiang, no valid nonzero held-source transfer test. Discard oof.csv (neutral/negative labels transposed), use oof_checked.csv only for diagnostics. Expand context, check truncation, repeated checkpoints and grouped cross-fitting before promotion.

M1-B/D3. Test competition beyond fixed-coordinate similarity. [Voxel embeddings](https://arxiv.org/abs/1909.09872) learn descriptors for graph partitioning and [Sli2Vol+](https://arxiv.org/abs/2411.13873) propagates annotations via object-aware correspondence. Compare B0-B5 under GT-free physical candidate search. Enriched B5 AUROC 0.719/0.604 vs B0 0.760/0.577 lacks agreement. Keep separate from dense measures. Explicitly validate field exits vs true ends and branch/shift strata before fusion. D3 C0-P0 layer 5 contact AUROC -9.10/+0.62 pp and layer 23 +6.03/+1.47. Some linear fits reached iteration limit. No replicated 3 pp contact loss established. Hold M2 pending uncertainty and source checks. No CPT or benchmark B/C.


### v7.6 M1-A intervention check 02
Same five CCFA workflows and version as audit 01. Test the added value of a true local intervention over output splicing, given TIGER's routing precedent. Wider output-splice pilot at 2k/6k/10k yielded 261 records, 217 truncated, 44 complete, 12 nonzero from six region keys. Pixel loss sign disagreed 0/12, contact vote proxy 1/12. Both context and samples changed, so differences from 4/9 earlier cannot identify a causal context effect. Do not promote the predictor. In research/v76/hidden.py replace mixed skips by their own unfused values at physical convolution centers inside the box at stages 2 and 3, assert exact equality outside, allow decoder propagation. Require on-logit agreement below 1e-5. hscore.py records all eight outcome differences and flags affected components crossing crop edges. No independent teacher cross-fit yet. Check sign stability and support per source before gate training. Historical benchmark data excluded from research.

### v7.6 allocation update 2026-12-23 03:36 UTC
Only .94, .95, .99. Previous .99 timeout superseded by pinned SSH success. Preserve current queues. On .99 GPU 0/1/2 use the same center-restricted training-only candidate proposals for 2k/6k/10k. Estimate censoring by source separately. This sensitivity check changes the sampling frame, not an independent validation set. Keep GPU 3 unassigned under 11-slot budget.

## v7.6 seed audit 03 2026-12-23T04:08:10.469743+00:00

Same CCFA-Skills v0.13.0 manual workflow. ccf-idea-reviewer limits the claim to whether the marginal effect of a frozen residual on instance matching is predictable. ccf-literature-searcher checked the above TIGER, MALIS, constrained MALIS and structured PQ papers alongside [Power Watershed](https://arxiv.org/abs/2610.38516), [seeded forests](https://proceedings.neurips.cc/paper_files/paper/2019/file/49af6c4e558a7569d80eee2e035e2bd7-Paper.pdf), [PH priors](https://arxiv.org/abs/1901.10244) and [TopoMTD](https://www.sciencedirect.com/science/article/pii/S0031320326016614). Widest paths, topology supervision, differentiable partitioning and counterfactual routing all have precedents. No priority claim. The testable distinction is the change in BCD seed connectivity induced by a localized foundation residual at fixed weights and its predictive value for matched PQ across sources.

ccf-experiment-designer. Native-grid labels.build reproduces training label semantics on the common scoring grid. Border zero suppression applies to B before markers and support for every arm. O bits substitute B/C/D respectively. S markers use one constrained peak per GT inside foreground, prefer non-contour core, otherwise maximum available D_GT. Missing support means no marker, disconnected support gets one marker total. In S10 GT only changes expansion support. All S arms retain predicted D terrain. Oracle only. VI includes background in bits. Stages 0/1/2/3/4 correspond to raw, size-filtered, support-clipped markers, watershed and physical filtering. Counts overlap, no additive attribution. Thin shell and shortest box side are proxies. D6 uses a common bounded monotone logit fit per model minimizing equal-window foreground distance MSE on training patches, H raw and K calibrated. Keep thresholds unchanged.

ccf-integrity-auditor. Hidden intervention pilot 247 rows, 217 truncated, 30 intact including 12 nonzero (9 positive and 3 negative) at six region keys. Two of twelve signs differ from pixel and two from local PQ. Repeated steps are clustered. Center pilot failed import resolution for decode, then isolated module path in center_ok.py and reused the cached first cases. Old GPU snapshots are historical. Kappa pilot uses a bounded 15x33x33 box, 26 connectivity and pre-filter endpoint connection, not final watershed correctness. Repeated pairs share PQ and must not inflate sample counts. ccf-idea-optimizer keeps both sparse utility and continuous bottleneck as candidates only. M2 held. Benchmarks isolated from research decisions.


### v7.6 evidence snapshot 04 2026-12-23T04:13:37.103768+00:00

Paired training traces confirmed equal input and supervision hashes for first 7087 updates. G3 8103, S7 8248, G5 7087 at capture. Snapshot grad is projection gradient, not global. Existing relay_v2 runs 10k then 2k on the same internal pair only. No promotion or selection.

Müller O000→O001 PQ by model (GT distance changes marker and terrain together). N0 .7171→.8276, P0 .6210→.8411, FG0 .6398→.8468, FG1 .5825→.8493. FG1 contact FN 142→2 of 242. At support-clipped marker stage, 177/242 FG1 contact GT share at least one marker with another GT vs 115 for N0. No FG1 contact GT has zero markers. Shared overlap is not sufficient evidence of a final merge. In Jiang25 O111 .7475 for all models shows even perfect channels retain decoder limitations. GT interventions cannot rank models.

M1-B uses stride-16 tokens interpolated to 4-pixel samples, up to 16 grid samples per token area. Query count is not independent sample count. Median nominal search candidates at 256 square are 13 and 5. Original negative margin AUROC .4095/.5131 vs reverse .5905/.4869, no consistent gain. Displacement is prediction displacement conditional on match, not GT velocity. Texture matching remains unresolved. Kappa bounded pilot lacks intact different-ID pairs, so no bridge or training claim. Prioritize complete neighborhoods.

- jiang25_vol2 H 16
- jiang25_vol2 K 1
- jiang25_vol2 O 32
- jiang25_vol2 S 12
- muller21_high_c1 H 11
- muller21_high_c1 O 26
- muller21_high_c1 S 4
