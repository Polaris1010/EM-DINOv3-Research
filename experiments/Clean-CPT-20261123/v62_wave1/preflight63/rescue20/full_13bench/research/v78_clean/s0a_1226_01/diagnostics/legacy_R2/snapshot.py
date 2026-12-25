import json,csv,hashlib,datetime
from pathlib import Path
w=Path(__file__).parent;u=w.parents[2]
now=datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(f):return json.loads(f.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
with (w/'r2_initial_hashes.csv').open('x') as f:
 wri=csv.writer(f);wri.writerow(['file','sha256'])
 for g in ['*.py','*.sh','*/iteration_200.pth']:
  for x in w.glob(g):wri.writerow([x.relative_to(w),sha(x)])
with (u/'EXPERIMENT_REGISTRY.csv').open('a') as f:
 wr=csv.writer(f)
 for m in ['C7','C8','C9']:
  tr=(w/(m+'_FG1_10k')/'trace.jsonl').read_text().splitlines()
  r=json.loads(tr[-2]);print(m,r['update'],r['seconds'],r['loss'],r['data_sha'][:12])
  wr.writerow(['R2_'+m,r['update'],r['loss'],'',r['seconds']/r['update'],now+' paired 200 PASS; training'])
 for p in sorted(w.glob('*10000*border.json')):
  r=read(p);print(p.name,round(r['Dice3D'],5),round(r['PQ3D'],5))
 for i in [2,3]:
  root=w/f'stage{i}'
  rs=[r for p in (root/'score').glob('*.json') for r in read(p)]
  ok=[x for x in rs if x.get('censored')==False]
  print('D9',i,len(list(root.glob('*.npz'))),len(rs),len(ok),sum(abs(x['delta']['PQ3D'])>1e-8 for x in ok))
  wr.writerow(['R2_stage'+str(i),len(rs),'','','',now+' provisional raw events'])
 wr.writerow(['R2_D7',32,'','','','paired internal PASS'])
 wr.writerow(['R2_D8',8,'','','','strict and sensitivity paired'])
with (u/'STATE_AND_DECISIONS.md').open('a') as f:
 print("""
### R2 early review D (insufficient evidence) — """+now+"""
D7 internal border locked, T00/T10/T01/T11 FG1 Müller .58250/.84384/.58310/.84928. Shapley seed +26.38pp and terrain +0.30pp. N0 seed +10.66pp. Jiang FG1 +2.16pp and +0.015pp. GT interventions diagnostic only.
D8 contact paired net failures +89/242 vs +4/245. Union 6-face/seed clusters (34,56) percentile bootstrap intervals [23.76,41.37] and [-1.52,3.00] pp. Strict loss of exclusive seed 54 new FN/74 Müller, 4/6 Jiang. Shared in both models 53/115 new FN Müller. Categories overlap. Sensitivity 69/84 lost exclusive. Confounding and spatial dependence remain.
C6 training-only fixed scale/affine, C7 6x 20nm neighbor, C8 D CNN bypass, C9 surrogate 9-cube critical hinge paired from packed BCD contacts, no raw ID proof. D9 stage 2/3 training windows enriched, no independent event claim. CPU scoring skips already completed outputs after empty record printing error. R3 validated local cut only. Await complete identity and matching signs, matched controls. No formal TCCT release.
Prior art checked at abstract or excerpt level only. Betti matching arXiv 2211.15272 spatial barcode correspondence, Hu NeurIPS 2019 persistence, homotopy warping NeurIPS 2022, TopoSeg ICCV 2023 structural maps and adaptive sampling, Learned Watershed ICCV 2017 seeded assignment. Candidate contribution requires incremental predictive value of local residual intervention beyond direct structural supervision. No originality claim. Formula/code verification pending.
""",file=f)
