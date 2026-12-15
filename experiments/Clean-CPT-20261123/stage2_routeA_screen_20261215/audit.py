from pathlib import Path
import json,csv,hashlib,statistics
d=Path(__file__).resolve().parent
a=d/'archive'
p=d.parent/'routeA_3dflow_20261215'
for n,h in json.loads((a/'DIAGNOSTICS_READY.json').read_text()).items():assert hashlib.sha256((a/n).read_bytes()).hexdigest()==h,n
def read(f):return list(csv.DictReader(f.open(encoding='utf-8-sig')))
r=read(a/'02_ORACLE_PER_VOLUME.csv')+read(a/'02_CONTROLS.csv')
assert len(set((x['method'],x['volume']) for x in r))==136
mb={x['volume_id'] for x in json.loads((p/'01_SPACING_MANIFEST.json').read_text()) if x['dataset']=='MB1'}
me={x['volume'] for x in r}-mb
assert len(mb)==6 and len(me)==11
for k in mb|me:
 b={x['method']:x for x in r if x['volume']==k}
 assert float(b['O3']['PQ3D'])==1
 for key in ['foreground_sha256','Dice3D']:assert len({b[i][key] for i in ['O0_retain','O1','O4','O4_keep_spill']})==1
assert len(read(a/'01_AXES.csv')+read(a/'01_AXES_rest.csv'))==40
assert len(read(a/'03_CONTACT_PAIRS.csv'))==27
assert len(read(p/'05_FEATURE_DIAGNOSTICS.csv'))==2016
assert len(read(p/'04_2D_3D_FLOW_CONFLICT.csv'))==52
assert len([x for x in read(p/'03_GT_FLOW_ORACLE.csv') if '#' in x['volume'] and x['method']=='F0'])==56
s='# Stage 1 reconciliation\n\nVERIFIED_COMPLETED. All receipt hashes passed. 17 volumes, 40 axis rows, 9 pairs, 56 singles, 52 flow comparisons, 2016 feature rows. O3 passed. O0 retained, O1 and both O4 variants agree on foreground SHA and Dice.\n\n|PQ3D|MB1|ME10|ME11|Pyra|\n|---|---|---|---|---|\n'
py={k for k in me if 'pyra' in k}
for t in ['O0_filtered','O0_retain','O1','O2','O3','O4_keep_spill','O5']:
 s+='|'+t+'|'+''.join('%.6f|'%statistics.mean(float(x['PQ3D']) for x in r if x['method']==t and x['volume'] in keys) for keys in [mb,me-py,me,py])+'\n'
print(s)
(d/'00_STAGE1_RECONCILIATION.md').write_text(s,encoding='utf8')
