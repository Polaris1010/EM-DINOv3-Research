import csv, itertools
from statistics import mean
from pathlib import Path
allrows=list(csv.DictReader(open(Path(__file__).resolve().parent.parent/'wave_r11_seed17_1229/external_error_receipts.csv')))
data={}
for r in allrows:
 if r['model'].split('-')[0] not in ('H','IB'):continue
 z={k:float(r[k]) if r[k] else 0 for k in 'GT pred TP FP FN PQ SQ RQ mSA Dice bgFP miss merge split mergeVI splitVI'.split()}
 z['other']=z['FP']-z['bgFP'];z['partial']=z['FN']-z['miss']
 z['clean']=z['PQ']*(z['GT']+z['pred'])/(z['GT']+z['pred']-z['bgFP'])
 data[r['model'],r['case'],r['view']]=z
mkeys=sorted(set(k for m,k,v in data if not k.startswith('me2-')))
ekeys=sorted(set(k for m,k,v in data if k.startswith('me2-')))
vws=['V0','C2b','V15']
def vals(k,v):
 for i in [15,16,17]:
  a,b=[data[f'{m}-{i}',k,v] for m in ('H','IB')]
  d={f:b[f]-a[f] for f in a};d['q']=d['SQ']*(a['RQ']+b['RQ'])/2;d['r']=d['RQ']*(a['SQ']+b['SQ'])/2;d['b']=d['PQ']-d['clean']
  yield a,b,d
import os,json,hashlib
from collections import Counter
os.chdir(Path(__file__).resolve().parent)
seeds=[15,16,17]
def save(n,rs):
 with open(n+'.csv','w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def get(m,k,v):
 return json.loads(Path(f'{m}_{k}.json').read_text())['results'][v]
def avg(rows):
 return {key:mean(r[key] for r in rows) for key in rows[0] if type(rows[0][key]) in [int,float]}
def contrib(a,b,d):
 T=(a['TP']+b['TP'])/2;Q=(a['PQ']+b['PQ'])/2; S=(a['SQ']+b['SQ'])/2
 N=a['GT']+(a['pred']+b['pred'])/2
 assert a['GT']==b['GT'] and min(a['TP'],b['TP'])>0
 co=dict(tp_pp=100*(2*S-Q)*d['TP']/N,sq_pp=100*2*T*d['SQ']/N,bg_pp=-100*Q*d['bgFP']/N,overlap_fp_pp=-100*Q*d['other']/N)
 assert abs(sum(co.values())-100*d['PQ'])<1e-9
 return co,-100*Q/N
def compute():
 assert len(data)==288 and len(mkeys)==6 and len(ekeys)==10
 rows=[];trows=[];errors=[];deltas=[]
 for v in vws:
  for k in mkeys+ekeys:
   for i,(a,b,d) in zip(seeds,vals(k,v)):
    ds='MB-1' if k in mkeys else 'ME2-10'
    c,w=contrib(a,b,d)
    key=dict(dataset=ds,case=k,view=v,seed=i)
    rows.append(dict(**key,GT=a['GT'],H=a['PQ'],IB=b['PQ'],delta_pp=d['PQ']*100,**c,sq_term_pp=d['q']*100,rq_term_pp=d['r']*100,remove_all_bg_delta_pp=d['clean']*100,**{'delta_'+f:d[f] for f in 'TP FP FN bgFP other miss partial merge split mergeVI splitVI Dice mSA'.split()}))
    if k not in mkeys:continue
    z=[]
    for arm,r in [('H',a),('IB',b)]:
     obj=get(f'{arm}-{i}',k,v)
     assert all(abs(r[f]-x)<1e-9 for f,x in obj['check'].items())
     fp=Counter(obj['fp']);fn=Counter(obj['fn'])
     assert sum(fp.values())==r['FP'] and sum(fn.values())==r['FN']
     er={**{'fp_'+t:fp[t] for t in ['background','weak_overlap','satellite','cofragment','single']},**{'fn_'+t:fn[t] for t in ['miss','split','merge','both','other']}}
     errors.append(dict(**key,arm=arm,**er))
     z.append((obj['gt'],er))
    (h,aa),(ib,bb)=z
    assert set(h)==set(ib) and all(h[g][-1]==ib[g][-1] for g in h)
    trans=Counter()
    for g in h:
     hx,ix=h[g][0],ib[g][0]
     st='Kept' if hx==ix=='TP' else 'Lost' if hx=='TP' else 'Gained' if ix=='TP' else 'Neither'
     trans[st]+=1
     trows.append(dict(**key,gt=g,voxels=h[g][-1],state=st,H=hx,IB=ix))
    assert sum(trans.values())==a['GT'] and trans['Gained']-trans['Lost']==d['TP']
    ee={f:bb[f]-aa[f] for f in aa}
    cc={f+'_pp':ee[f]*w for f in aa if f.startswith('fp_')}
    assert abs(sum(cc.values())-c['bg_pp']-c['overlap_fp_pp'])<1e-9
    deltas.append(dict(**key,**{k:trans[k] for k in ('Kept','Lost','Gained','Neither')},**ee,**cc))
 assert len(trows)==668*9 and len(deltas)==54
 save('paired',rows);save('gt_transitions',trows);save('failure_counts',errors);save('failure_deltas',deltas)
 def summary(rs,sets):
  result=[]
  for v in vws:
   for k in sets:
    rr=[r for r in rs if r['view']==v and k in (r['case'],r['dataset'])]
    avgrow=avg(rr);avgrow.pop('seed')
    assert len(rr)==3*len(set(x['case'] for x in rr))
    result.append(dict(scope=k,view=v,n_cases=len(rr)//3,**avgrow))
  return result
 sm=summary(rows,mkeys+ekeys+['MB-1','ME2-10']);save('by_case',sm)
 fm=summary(deltas,mkeys+['MB-1']);save('failure_means',fm)
 for r in fm:
  print(r['view'],r['scope'],*[round(r[k],2) for k in 'Lost Gained fp_background fp_weak_overlap fp_satellite fp_cofragment fp_single fn_miss fn_split fn_merge fn_both fn_other fp_weak_overlap_pp fp_satellite_pp fp_cofragment_pp fp_single_pp'.split()])
if __name__=='__main__':compute()
