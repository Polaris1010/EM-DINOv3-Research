from pathlib import Path
import csv,json,datetime
v=Path(__file__).resolve().parent
u=v.parents[1]
s=u/'STATE_AND_DECISIONS.md'
assert s.is_file()
title='## v7.6 | internal intervention and identity audit 01'
assert title not in s.read_text()
with s.open('a') as f:
 print('\n'+title,datetime.datetime.now(datetime.timezone.utc).isoformat(),file=f)
 print("""
CCFA-Skills v0.13.0 (mikubaka88/CCFA-Skills local SKILL.md, single manual review, no independent agents or scores). Each stage below applies ccf-idea-reviewer, ccf-literature-searcher, ccf-experiment-designer, ccf-integrity-auditor and ccf-idea-optimizer in that order.

D0/D1. Attribute unmatched objects before inferring split or merge mechanisms. [EM proofreading](https://arxiv.org/pdf/1708.02599) detects and repairs errors, here the question is where transfer changes matching. Compare identical border rules across four models. Exclusive overlap components account for 1-PQ once, seed and filter flags overlap. D0 8/8, Müller contact FN 53 to 142 of 242, isolated FN 9 to 5 of 117. D1 48/48 uses original preprocessing, swapped models are diagnostic only. Prioritize contact attribution with complete context.

M1-A. Residual utility after discrete decoding is the testable contribution. [TIGER](https://arxiv.org/pdf/2606.15765) already supervises counterfactual routing with rerouting and pixel loss. [MALIS](https://proceedings.neurips.cc/paper_files/paper/2009/hash/68d30a9594728bc39aa24be94b319d21-Abstract.html) and [constrained MALIS](https://arxiv.org/pdf/1709.02974) supervise maximin connectivity. [Structured PQ](https://arxiv.org/pdf/2106.03188) differentiates a partition surrogate. Compare same frozen teacher local on/off against pixel utility, contact voting, confidence and disagreement with equal feature budgets. Pilot intervenes at final BCD logit difference, not hidden residual gates. Teacher saw training sources. Matched offline fit 8/1260 nonzero, all Jiang, no valid nonzero held-source transfer test. Discard oof.csv (neutral/negative labels transposed), use oof_checked.csv only for diagnostics. Expand context, check truncation, repeated checkpoints and grouped cross-fitting before promotion.

M1-B/D3. Test competition beyond fixed-coordinate similarity. [Voxel embeddings](https://arxiv.org/abs/1909.09872) learn descriptors for graph partitioning and [Sli2Vol+](https://arxiv.org/abs/2411.13873) propagates annotations via object-aware correspondence. Compare B0-B5 under GT-free physical candidate search. Enriched B5 AUROC 0.719/0.604 vs B0 0.760/0.577 lacks agreement. Keep separate from dense measures. Explicitly validate field exits vs true ends and branch/shift strata before fusion. D3 C0-P0 layer 5 contact AUROC -9.10/+0.62 pp and layer 23 +6.03/+1.47. Some linear fits reached iteration limit. No replicated 3 pp contact loss established. Hold M2 pending uncertainty and source checks. No CPT or benchmark B/C.
""",file=f)
with (u/'EXPERIMENT_REGISTRY.csv').open('a') as f:
 w=csv.writer(f)
 for k,n,t in [('D0',8,'internal border paired'),('B',2,'enriched windows'),('A',1260,'offline incomplete OOF, no validation claim')]:
  w.writerow(['v76_'+k,n,'','','',t])
print(s)

