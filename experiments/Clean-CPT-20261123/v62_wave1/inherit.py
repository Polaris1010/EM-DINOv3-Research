import csv,json,hashlib,ast
from pathlib import Path
from collections import Counter
d=Path(__file__).resolve().parent
s=d.parent/'stage2_routeA_screen_20261215'
r=s/'v35_warmstart/receipts'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def table(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(n,rows):
    with (d/n).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
m=d.parent/'clean_cpt_manifest.json'
manifest=read(m)
v=manifest['mitoverse']['volumes']
ids={x['volume_id'] for x in v}
allrows=table(d.parents[2]/'evidence/Data-Expansion-20261021/mitoverse_membership.csv')
pool={x['volume_id'] for x in allrows if x['retained_ssl']=='True'}
assert len(allrows)==len({x['volume_id'] for x in allrows})==212
assert len(pool)==153 and len(ids)==len(v)==119 and ids<=pool
assert pool-ids==set(manifest['excluded_mitoverse'])
assert all(x['axis_order']=='ZYX' and x['voxel_size_unit']=='nm' and min(x['voxel_size'])>0 for x in v)
spl=read(s/'splits_final.json')[0]
assert len(set(spl['train']))==12 and set(spl['val'])=={'jiang25_vol2','muller21_high_c1'}
assert not set(spl['val'])&(ids|set(spl['train']))
cases=read(r/'nnunet_bc_smoke/cases.json')
earlier={x['volume']:x for x in table(r/'NNUNET_BC_INPUT_AUDIT_v2.csv')}
assert len(cases)==14 and set(x['case'] for x in cases)==set(spl['train']+spl['val'])
rows=[]
for x in cases:
    k=x['case']
    a=earlier[k]
    assert k in spl[x['role']] and list(reversed(ast.literal_eval(a['native_voxel_metadata'])))==x['spacing_zyx_nm']
    rows.append(dict(volume=k,role=x['role'],zyx_nm=x['spacing_zyx_nm'],shape=a['shape_zyx'],dtype=a['dtype'],label=a['label_dtype'],mask=a['has_validity_mask'],ssl_same_id=k in ids))
write('split_audit.csv',rows)
o=table(r/'FOREGROUND_FP_FN_ORACLE.csv')
assert len(o)==51 and len(set(x['volume'] for x in o))==17
p=table(r/'RELATION_PROBE_V2.csv')
assert len(p)==288 and all(None not in x for x in p)
write('prior_probe.csv',[x for x in p if x['layer']=='23'])
print('manifest SHA256',hashlib.sha256(m.read_bytes()).hexdigest())
print(len(allrows),len(pool),len(ids),sum(x['legal_slices'] for x in v),len(ids&set(spl['train'])),Counter(x['method'] for x in o))
print('CEM',manifest['cem']['collections'],manifest['cem']['images'])
