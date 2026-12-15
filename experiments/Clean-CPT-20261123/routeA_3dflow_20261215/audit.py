from pathlib import Path
import csv,json,hashlib,statistics as st,ast
D=Path(__file__).resolve().parent
repo=D.parents[2]
diag=D.parent/'r2_survival_20261203/diag_3d_20261214'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def dump(n,a):(D/n).write_text(json.dumps(a,indent=1,ensure_ascii=False),encoding='utf8')
paths=['START_HERE.md','AGENTS.md','docs/PROJECT_STATE.md','docs/NEW_WINDOW_HANDOFF.md','docs/ARGON_RESULTS_INDEX.md','docs/MV4C_input_provenance_report.md','experiments/registry.yaml']
paths+= [p.relative_to(repo).as_posix() for p in (repo/'experiments').rglob('*.md') if p.name.startswith(('STEP_A_','STEP_B_','STEP_D_','ME2_SSL_OVERLAP','FINAL_3D_','FOLLOWUP_SUMMARY','RECIPE_AUDIT','MITONET_OFFICIAL_3D_FINAL'))]
assets={}
for p in paths:
 f=repo/p
 assets[p]=hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else None
 print(p, (f.read_text(encoding='utf-8-sig').splitlines() or [''])[0][:60] if f.exists() else 'missing')
dump('00_ASSET_MANIFEST.json',assets)
a=read(D/'_attrs.json')
m=[]
for r in read(D/'_split.json')['volumes']:
 k=r['id'];q=a[k]
 if r['me2']=='ME2-Pyra':continue
 s=q['voxel_nm']
 assert len(s)==3 and s[0]==s[1] and min(s)>0
 m.append(dict(dataset='ME2',volume_id=k,split=r['split'],acquisition_id=k.split('_test')[0] if k.startswith('openorganelle') else None,spacing_zyx_nm=s[::-1],source='Zarr mitoverse.voxel_nm XYZ; shape_zyx',native_shape=q['shape_zyx'],valid_mask='mask' if k.startswith('han24') else None,verified=len(set(s))==1,zarr=r['zarr']))
ab=rows(D/'step3_ablation_metrics.csv')
for r in read(repo/'experiments/MB-1/MB1_benchmark_manifest.json')['entries']:
 if r['shape_zyx'][0]<=1:continue
 k=r['id'];s=next(ast.literal_eval(x['spacing_zyx_nm']) for x in ab if x['volume']==k and x['method']=='physical_smooth')
 m.append(dict(volume_id=k,dataset='MB1',split='test',acquisition_id=None,spacing_zyx_nm=s,native_shape=r['shape_zyx'],source='3B spacing used; TIFF Z provenance under review',verified=False,valid_mask=None))
m.append(dict(volume_id='ME2-Pyra',dataset='ME2',split='test',native_shape=[500,4096,4096],source='Pyra backfill, independent test ROI metadata pending',spacing_zyx_nm=None,acquisition_id=None,verified=False,valid_mask=None))
for r in m:r.update(axis_order='ZYX',evaluated_shape=r['native_shape'],resampling_history='native grid; prior conversions unverified')
assert len(m)==31
dump('01_SPACING_MANIFEST.json',m)
(D/'01_SPACING_MANIFEST.md').write_text('# ZYX nm | provisional metadata\n\n'+'\n'.join(f"- {r['volume_id']} ({r['split']}) {r['spacing_zyx_nm']} verified={r['verified']}" for r in m),encoding='utf8')
p=rows(D/'step1_baseline_sanity.csv')
with (D/'01_MITONET_FAIR_3D.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['volume','native_dice','manual_dice','native_pq','manual_pq','invert'])
 for r in p:
  if r['model']=='ais' or not r['inverted_Dice3D']:continue
  k=r['volume'];inv='jurkat' in k or 'muller21' in k
  w.writerow([k,r['Dice3D'],r['inverted_Dice3D' if inv else 'Dice3D'],r['PQ3D'],r['inverted_PQ3D' if inv else 'PQ3D'],inv])
for subset in ['MB1','ME2']:
 keys={r['volume_id'] for r in m if r['dataset']==subset}
 for method in sorted(set(x['method'] for x in ab)):
  vals=[float(x['PQ3D']) for x in ab if x['volume'] in keys and x['method']==method]
  if vals:print(subset,method,len(vals),round(st.mean(vals),5))
