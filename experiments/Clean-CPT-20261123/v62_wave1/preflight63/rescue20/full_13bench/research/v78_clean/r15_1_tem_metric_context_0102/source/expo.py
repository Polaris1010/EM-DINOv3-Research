from core import *
from collections import Counter
import numpy as np
e=tab(R/'fairness/exposure_matrix.csv');u=tab(R/'fairness/units.csv')
log('F6','start','Verify ID evidence at checkpoint level using actual supervised lists','Resampling, alternative names and acquisition overlap can escape UID comparison',[R/'fairness/exposure_matrix.csv',R/'fairness/units.csv'])
t=[x for x in e if x['dataset']=='TEM-100']
assert len(t)==len(set((x['method'],x['sample']) for x in t))==800
assert len(e)==len(set((x['method'],x['sample']) for x in e))==936 and len(u)==len(set((x['method'],x['case']) for x in u))==144
ids={a['sample'] for a in t}
assert len(ids)==100
C=B.parents[7]
man=read(C/'clean_cpt_20261123/clean_cpt_manifest.json')
cem=read(C/'cem_mitolab_three_20261118/manifest.json')
sup=[g+'/'+r[0] for g in sorted(set(cem['groups'])-set(cem['validation'])) for r in cem['groups'][g]]
assert len(sup)==20447
cpt=[g['name'] for g in man['cem']['groups']]+[g['volume_id'] for g in man['mitoverse']['volumes']]
train=[];actual={}
for m in ['H','PIB','IB','ZIB','PH']:
 for i in [15,16,17]:
  n=m+'-'+str(i)
  f=ck(n).parent/'trace.jsonl'
  if m=='PH' and i!=17:f=V/'training'/n/'trace.jsonl'
  if not f.exists():
   train.append(dict(model=n,status='NO_TRACE'));continue
  rows=[json.loads(l) for l in f.open() if '"cem"' in l]
  src=[s for r in rows for s in r.get('source',[])]
  matched=[j for j in [15,16,17] if src==[sup[o] for o in np.random.default_rng(20261000+j).permutation(len(sup))[:5000]]]
  actual[n]=set(src)
  train.append(dict(model=n,status='recorded' if len(src)==5000 else 'limited',sha=sha(f),steps=len(rows),keys=len(src),unique=len(set(src)),sample_seed=matched,Wei_H=sum('MitoEM-H' in s for s in src),Wei_R=sum('MitoEM-R' in s for s in src),TEM_ID=sum(any(i in s for i in ids) for s in src),signature=hashlib.sha256(json.dumps(src).encode()).hexdigest()))
write('f1/trace.csv',train)
print([(a['model'],a['status'],a.get('sample_seed'),a.get('Wei_H')) for a in train])
ledger=tab(R/'fairness/sources.csv')
for d in ledger:d.update(checked_r151='2027-01-02',limit='protocol or provenance evidence, no guarantee of image-level exclusion')
ledger+=[dict(source='CEM exposure check',url='https://www.ebi.ac.uk/empiar/EMPIAR-11037/',evidence='R11 cem10.py:7-13 and 10k trace metadata, not image reads',checked_r151='2027-01-02',limit='Identifier screen only'),dict(source='MitoNet model release',url='https://zenodo.org/records/6861565',evidence='v1 distribution, not a byte identity certificate for the article',checked_r151='2027-01-02')]
write('f6/source_ledger.csv',ledger)
for r in t:
 key=r['sample'];m=r['method'];r['checked']='2027-01-02';r['exact_cpt_uid']=any(key in g for g in cpt)
 r['exact_cem_uid']=any(key in g for g in sup)
 r['trace_matching_seeds']=[n for n in actual if n.startswith(m+'-') and any(key in item for item in actual[n])] if m in ['H','PIB','IB','ZIB'] else 'NA'
 r['parent_evidence']='UNKNOWN for renamed, cropped or resampled images'
 if m=='PIB':r['ssl']='P0 natural image upstream, exact coverage UNKNOWN'
 if m in ('uSAM2-AIS','uSAM2-APG'):r['ssl']='UNKNOWN loader does not prove exposure'
 r['cpt_screen_scope']='Clean only' if m in ['IB','ZIB','H'] else 'NOT_APPLICABLE'
write('f6/tem_exposure.csv',t)
out=[]
for m in sorted({r['method'] for r in e}):
 sub=[r for r in t if r['method']==m]
 out.append(dict(method=m,n=len(sub),unique=len({r['sample'] for r in sub}),uid_match_Clean=sum(r['exact_cpt_uid'] for r in sub) if m in ['IB','ZIB','H'] else None,uid_match_CEM_list=sum(r['exact_cem_uid'] for r in sub) if m in ['IB','ZIB','H','PIB'] else None,context=sub[0]['input'],exposure='parent overlap UNKNOWN',prior='historical external scores inspected',source=sub[0]['reference']))
write('f6/exposure_delta.csv',out)
print(out[0])
log('F6','end','800 distinct method/image keys but 100 images, 936 sample keys, 144 units','Different source names cannot certify a separate acquisition',['f6/tem_exposure.csv','f1/trace.csv','f6/source_ledger.csv'],'INCONCLUSIVE','No exhaustive upstream per-image history','disclose potential exposure, retain every image')

