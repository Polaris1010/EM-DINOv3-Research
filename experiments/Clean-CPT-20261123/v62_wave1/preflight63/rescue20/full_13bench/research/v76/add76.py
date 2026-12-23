from pathlib import Path
import datetime,json,csv
v=Path(__file__).parent;u=v.parents[1];a=v.parent/'v75'
with (u/'STATE_AND_DECISIONS.md').open('a') as f:
 print('\n## v7.6 seed audit 03',datetime.datetime.now(datetime.timezone.utc).isoformat(),file=f)
 print("""
Same CCFA-Skills v0.13.0 manual workflow. ccf-idea-reviewer limits the claim to whether the marginal effect of a frozen residual on instance matching is predictable. ccf-literature-searcher checked the above TIGER, MALIS, constrained MALIS and structured PQ papers alongside [Power Watershed](https://arxiv.org/abs/2610.38516), [seeded forests](https://proceedings.neurips.cc/paper_files/paper/2019/file/49af6c4e558a7569d80eee2e035e2bd7-Paper.pdf), [PH priors](https://arxiv.org/abs/1901.10244) and [TopoMTD](https://www.sciencedirect.com/science/article/pii/S0031320326016614). Widest paths, topology supervision, differentiable partitioning and counterfactual routing all have precedents. No priority claim. The testable distinction is the change in BCD seed connectivity induced by a localized foundation residual at fixed weights and its predictive value for matched PQ across sources.

ccf-experiment-designer. Native-grid labels.build reproduces training label semantics on the common scoring grid. Border zero suppression applies to B before markers and support for every arm. O bits substitute B/C/D respectively. S markers use one constrained peak per GT inside foreground, prefer non-contour core, otherwise maximum available D_GT. Missing support means no marker, disconnected support gets one marker total. In S10 GT only changes expansion support. All S arms retain predicted D terrain. Oracle only. VI includes background in bits. Stages 0/1/2/3/4 correspond to raw, size-filtered, support-clipped markers, watershed and physical filtering. Counts overlap, no additive attribution. Thin shell and shortest box side are proxies. D6 uses a common bounded monotone logit fit per model minimizing equal-window foreground distance MSE on training patches, H raw and K calibrated. Keep thresholds unchanged.

ccf-integrity-auditor. Hidden intervention pilot 247 rows, 217 truncated, 30 intact including 12 nonzero (9 positive and 3 negative) at six region keys. Two of twelve signs differ from pixel and two from local PQ. Repeated steps are clustered. Center pilot failed import resolution for decode, then isolated module path in center_ok.py and reused the cached first cases. Old GPU snapshots are historical. Kappa pilot uses a bounded 15x33x33 box, 26 connectivity and pre-filter endpoint connection, not final watershed correctness. Repeated pairs share PQ and must not inflate sample counts. ccf-idea-optimizer keeps both sparse utility and continuous bottleneck as candidates only. M2 held. Benchmarks isolated from research decisions.
""",file=f)
with (u/'EXPERIMENT_REGISTRY.csv').open('a') as f:
 w=csv.writer(f)
 for p in a.glob('*10k/trace.jsonl'):
  row=json.loads(p.read_text().splitlines()[-1]);w.writerow([p.parent.name,row['update'],row['loss'],'',row['seconds']/row['update'],'snapshot'])
 for name in ('O','S','H','K'):
  w.writerow(['v76_'+name,len(list((v/'seed76').glob('*_'+name+'*.json'))),'','','','partial paired internal evaluation'])
for f in ['conv','kappa','finalcenter2000','h1_3','o1_0','dist1']:print(f,(v/(f+'.log')).read_text()[-180:])

