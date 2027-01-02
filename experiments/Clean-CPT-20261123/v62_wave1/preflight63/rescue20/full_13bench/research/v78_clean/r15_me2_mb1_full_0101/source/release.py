from tables import *
from review import log
import statistics
def status():
 for name,dd in [('TEM_COMPLETE',['TEM-100']),('ME2_11_COMPLETE',['ME2-10','Pyra']),('MB1_ALL7_COMPLETE',['TEM-100','MB-1-3D6'])]:
  p=[x for x in tab(J/'key_counts.csv') if x['track'] in dd]
  if len(p)==len(dd) and all(i['views']==i['verified'] for i in p) and not (X/name).exists():
   save(X/name,dict(targets=p,audit=sha(J/'second_recompute.csv')))
def per_pyra():
 return [dict(model=r['model'],view=r['view'],PQ=fmt(r['PQ']),mSA=fmt(r['mSA']),Dice=fmt(r['Dice'])) for r in load(Q/'per_case.csv') if r['case']==pyra]
def effects_table():
 head=[]
 for d in ['ME2-10','ME2-11','ME2-8','MB-1-3D6','TEM-100','MB-1-All7']:
  head.append(dict(Dataset=d,IB_R7_R0=effect(d,'IB R7-R0'),H_R7_R0=effect(d,'H R7-R0'),I=effect(d,'interaction'),IB_H=effect(d,'IB-H R7-V0'),IB_PIB=effect(d,'IB-PIB R7-V0'),ZIB_IB=effect(d,'ZIB-IB R7-V0')))
 write(P/'pq_contrasts.csv',head)
 return head
def numbers():
 rows=[]
 for ds in ['ME2-10','ME2-11','MB-1-3D6']:
  for v in views:
   r=one('IB',ds,v)
   rows.append(dict(dataset=ds,view=v,small_GT=pm(r,'smallN'),small_TP=pm(r,'smallTP'),small_pool=pm(r,'small_recall_pool'),small_macro=pm(r,'small_macro'),small_src=pm(r,'small_groups'),merge_FN=pm(r,'merge_FN'),split_FN=pm(r,'split_FN'),bgFP=pm(r,'bgFP')))
 write(P/'sizes.csv',rows)
 return rows
def compare():
 rows=[]
 for ds in ['ME2-11','ME2-8','MB-1-3D6','TEM-100','MB-1-All7']:
  for key in main:
   group=[a for a in native if one(a,ds).get(key)!=None]
   if not group:continue
   best=max(group,key=lambda a:one(a,ds)[key])
   for m in ['IB','ZIB']:
    val=one(m,ds).get(key)
    if val!=None:rows.append(dict(dataset=ds,metric=key,method=m,reference=best,available=len(group),delta_pp=100*(val-one(best,ds)[key]),status='description only'))
 write(Q/'native_gaps.csv',rows)
