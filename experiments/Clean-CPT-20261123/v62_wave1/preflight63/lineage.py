import csv,json,re
from collections import Counter
from pathlib import Path
root=Path(__file__).resolve().parent
repo=root.parents[3]
def read(p):return json.loads((repo/p).read_text(encoding='utf8'))
allv=read('configs/pretrain/pretrain_all_mitoverse.json')['volumes']
d=read('experiments/D12/mitoverse_pool.json')
m=read('experiments/Clean-CPT-20261123/clean_cpt_manifest.json')
def by(rows):return {r['volume_id']:r for r in rows}
allv=by(allv);old=by(d['volumes']);clean=by(m['mitoverse']['volumes'])
reject={r['volume_id']:'|'.join(r['reasons']) for r in d['excluded']}
assert len(allv)==212 and len(old)==153 and len(clean)==119
assert set(allv)-set(old)==set(reject) and set(old)-set(clean)==set(m['excluded_mitoverse'])
def parent(k):return re.sub('_(crop|test|train)[0-9]+$','',k) if k.startswith('openorganelle_') else k
v=list(csv.DictReader((root.parent/'split_audit.csv').open()))
assert not set(clean)&{x['volume'] for x in v if x['role']=='val'}
data=[]
for k,r in allv.items():
    a=old.get(k,{})
    b=clean.get(k,{})
    data.append(dict(id=k,source=r['source_dataset'],parent_proxy=parent(k),original_z=r['shape'][0],d12_z=a.get('legal_slices',0),clean_z=b.get('legal_slices',0),d12='retained' if a else reject[k],clean='retained' if b else ('excluded_cellmap_test_parent' if a else 'excluded_before_clean'),acquisition_status=b.get('acquisition_status',''),related_12plus2='|'.join(x['volume'] for x in v if parent(k)==parent(x['volume']))))
def emit(name,rows):
    with (root/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
emit('lineage212.csv',data)
rows=[]
for s in sorted(set(x['source'] for x in data)):
    sub=[x for x in data if x['source']==s]
    rows.append(dict(source=s,original=len(sub),d12=sum(x['d12']=='retained' for x in sub),clean=sum(x['clean']=='retained' for x in sub),clean_slices=sum(x['clean_z'] for x in sub)))
emit('lineage_sources.csv',rows)
print(Counter(x['d12'] for x in data),[sum(x[k] for x in data) for k in ('original_z','d12_z','clean_z')])
print([x['id'] for x in data if x['clean']=='retained' and x['related_12plus2']])
