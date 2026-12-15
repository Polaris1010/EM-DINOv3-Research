from pathlib import Path
import json,csv,statistics
D=Path(__file__).resolve().parent
p=D.parent/'routeA_3dflow_20261215'
v=json.loads((p/'_split.json').read_text(encoding='utf8'))['volumes']
split={s:[x['id'] for x in v if x['split']==s and x['me2']!='ME2-Pyra'] for s in ['train','val','test']}
k='muller21_high_c1'
split['train'].remove(k);split['val'].append(k)
split['test'].append('me2-pyra_test01')
assert list(map(len,split.values()))==[12,2,11] and len(set(sum(split.values(),[])))==25
(D/'splits_final.json').write_text(json.dumps([dict(train=split['train'],val=split['val'])],indent=2))
(D/'02_DATA_ISOLATION_AUDIT.md').write_text("""# Development split
Historical overlay has 14 train entries including an unsplit Pyra source. Exclude that source. Reserve the first isotropic Müller high-resolution training ID in manifest order, muller21_high_c1, alongside official jiang25_vol2. This is an internal development holdout. Prior exploratory studies used it. No test comparison is used to rank candidate splits. Unique volume IDs do not prove acquisition independence. Jurkat and macrophage training and test crops share parent reconstructions. Müller hash collisions do not establish identical raw pixels. CEM and acquisition-level ROI intersections remain unresolved. Do not claim blind evaluation.""")
rows=list(csv.DictReader((p/'05_FEATURE_DIAGNOSTICS.csv').open()))
with (D/'ROUTEB_FEATURE_RELATION_ANALYSIS.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['model','layer','condition','paired_volumes','within_minus_between','foreground_minus_background','dice'])
 for key in sorted({(r['model'],r['layer'],r['condition']) for r in rows}):
    a=[r for r in rows if (r['model'],r['layer'],r['condition'])==key and all(r[k] for k in ['within','between','fg_bg'])]
    if a:w.writerow([*key,len(a),*[statistics.mean(float(r['within'])-float(r[k]) for r in a) for k in ['between','fg_bg']],statistics.mean(float(r['dice']) for r in a)])
