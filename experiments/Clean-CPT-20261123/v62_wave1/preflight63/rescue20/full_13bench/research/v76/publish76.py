from pathlib import Path
import csv,datetime,json,collections
v=Path(__file__).parent;u=v.parents[1]
rows=list(csv.DictReader((v/'training_snapshot.csv').open()))
for name in set(r['run'] for r in rows):
 with (v/(name+'_paired.csv')).open('x') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(r for r in rows if r['run']==name)
by=collections.Counter()
for p in (v/'seed76').glob('*.json'):
 x=json.loads(p.read_text());by[x['volume'],x['arm'][0]]+=1
with (u/'STATE_AND_DECISIONS.md').open('a') as f:
 print('\n### v7.6 evidence snapshot 04', datetime.datetime.now(datetime.timezone.utc).isoformat(),file=f)
 print("""
Paired training traces confirmed equal input and supervision hashes for first 7087 updates. G3 8103, S7 8248, G5 7087 at capture. Snapshot grad is projection gradient, not global. Existing relay_v2 runs 10k then 2k on the same internal pair only. No promotion or selection.

Müller O000→O001 PQ by model (GT distance changes marker and terrain together). N0 .7171→.8276, P0 .6210→.8411, FG0 .6398→.8468, FG1 .5825→.8493. FG1 contact FN 142→2 of 242. At support-clipped marker stage, 177/242 FG1 contact GT share at least one marker with another GT vs 115 for N0. No FG1 contact GT has zero markers. Shared overlap is not sufficient evidence of a final merge. In Jiang25 O111 .7475 for all models shows even perfect channels retain decoder limitations. GT interventions cannot rank models.

M1-B uses stride-16 tokens interpolated to 4-pixel samples, up to 16 grid samples per token area. Query count is not independent sample count. Median nominal search candidates at 256 square are 13 and 5. Original negative margin AUROC .4095/.5131 vs reverse .5905/.4869, no consistent gain. Displacement is prediction displacement conditional on match, not GT velocity. Texture matching remains unresolved. Kappa bounded pilot lacks intact different-ID pairs, so no bridge or training claim. Prioritize complete neighborhoods.
""",file=f)
 for key,n in sorted(by.items()):print('-',*key,n,file=f)
with (u/'EXPERIMENT_REGISTRY.csv').open('a') as f:
 w=csv.writer(f)
 for key,n in sorted(by.items()):w.writerow(['v76_'+'_'.join(key),n,'','','','snapshot 04'])
print(by)

