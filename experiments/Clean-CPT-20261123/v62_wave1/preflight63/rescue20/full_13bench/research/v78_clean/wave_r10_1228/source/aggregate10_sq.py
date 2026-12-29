from regions10 import *
import pandas as pd
from pathlib import Path
FOLD=Y/'factorial'
VAL=Y/'validation'
models=old+jobs
def save(df,p):
 q=p.with_suffix('.new');df.to_csv(q,index=False,na_rep='NA');q.replace(p)
def compute():
 morph=pd.read_csv(Q/'attribution/morphology.csv')
 assert len(morph)==3347 and morph.small.sum()==894 and (morph.small*morph.complete).sum()==407
 save(morph,A/'morphology.csv')
 allrows=[];allids=[];refs=[];reg=[]
 for k in V:
  pairs=None
  if (A/(k+'.npz')).is_file():
   with np.load(A/(k+'.npz')) as z:pairs=z['pairs']
  for m in models:
   p=(Q if m in old else Y)/'score'/(m+'_'+k+'.json')
   ready=p.exists()
   if ready:
    rows=read(p)
    assert len(rows)==2 and rows[0]['marker']==rows[1]['marker']
    assert {r['volume'] for r in rows}=={'V0','V15'}
   rf=A/(m+'_'+k+'.regions')
   if rf.exists():reg.extend(read(rf))
   for v in ['V0','V15']:
    row=dict(model=m,case=k,source=k.split('_')[0],volume=v,status='R9' if m in old else 'R10' if ready else 'NA')
    allrows.append(row)
    if not ready:continue
    r,=[t for t in rows if t['volume']==v]
    assert all(row[n]==r[n] for n in ['model','case','volume','source'])
    row.update(r);row['otherFP']=r['FP']-r['bgFP']
    assert r['TP']+r['FN']==r['GT']
    x=pd.DataFrame(attrs(m,k,v))
    for c in ['id','tp','n','other','BCD','BC','B','FG']:x[c]=x[c].astype(int)
    x['peak']=(x.dmax.astype(float)>.25).astype(int)
    x['bcpeak']=(x.BCD>0).astype(int)
    x['seeds']=x.kept.map(lambda t:len(ast.literal_eval(t)))
    x['has_marker']=(x.seeds>0).astype(int)
    x['unique_only']=((x.seeds>0)&(x.other==0)).astype(int)
    x['shared_marker']=(x.other>0).astype(int)
    x=x.merge(morph[['case','id','small','complete','contact']],on=['case','id'],validate='1:1')
    assert len(x)==r['GT'] and x.tp.sum()==r['TP'] and (x.small==(x.n<r['K'])).all()
    assert abs(x.shared_marker.mean()-r['shared'])<1e-8
    row['exclusive']=x.unique_only.mean()
    row['multi_post']=(x.seeds>1).mean()
    row['peakRate']=x.peak.mean()
    for key,q in [('small',x[x.small==1]),('large',x[x.small==0]),('completeSmall',x[(x.small==1)&(x.complete==1)]),('cutSmall',x[(x.small==1)&(x.complete==0)])]:
     row[key+'_n']=len(q)
     for c in ['peak','bcpeak','has_marker','tp']:
      row[key+'_'+c]=q[c].mean()
      row[key+'_'+c+'_count']=q[c].sum()
    if pairs is not None:
     hit=set(x.id[x.tp==1])
     row['touchPairs']=len(pairs);row['pairRecovered']=rate(sum(int(i in hit and j in hit) for i,j in pairs),len(pairs))
    allids.append(x)
 df=pd.DataFrame(allrows)
 assert len(df)==352 and not df.duplicated(['model','case','volume']).any()
 ids=pd.concat(allids,ignore_index=True)
 save(ids,A/'seed_stages.csv')
 save(df,VAL/'per_case.csv')
 if reg:save(pd.DataFrame(reg),A/'regions.csv')
 src=df.groupby(['model','volume','source'],as_index=False).mean(numeric_only=True)
 save(src,VAL/'by_source.csv')
 def summary(t,n):
  mm=t.groupby(['model','volume'],as_index=False).mean(numeric_only=True)
  counts=df.groupby(['model','volume']).PQ.count()
  mm['n_case']=[counts[m,v] for m,v in zip(mm.model,mm.volume)]
  mm.loc[mm.n_case<11,[i for i in mm.columns if i not in ['model','volume','n_case']]]=np.nan
  save(mm,VAL/f'macro{n}.csv')
  return mm
 ma=summary(src,8);summary(df,11)

 sums=df.groupby(['model','volume'],as_index=False)[['TP','FP','FN','bgFP','GT','small_n','small_peak_count','small_tp_count']].sum(min_count=11)
 sums['pooledPeak']=sums.small_peak_count/sums.small_n
 sums['pooledSmallRecall']=sums.small_tp_count/sums.small_n
 save(sums,VAL/'pooled.csv')
 trans=[]
 for i,j in [('H','HN'),('HN','IB'),('H','IB'),('PH','PIB'),('IB','ZIB')]:
  for sd in ['-15','-16']:
   u=ids[ids.model==i+sd];w=ids[ids.model==j+sd]
   if u.empty or w.empty:continue
   key=['case','view','id','small','complete','n']
   sub=key+['model','tp','block','relax','FG','B','BC','BCD','dmax','dBCmax','kept','shared_marker','unique_only','failure','deleted','match','graph']
   t=u[sub].merge(w[sub],on=key,validate='1:1')
   assert len(t)<=min(len(w),len(u))
   t['transition']=np.array(['Neither','Gained','Lost','Kept'])[2*t.tp_x+t.tp_y]
   t['pair']=j+'-'+i
   t['seed']=sd[1:]
   trans.append(t)
 if trans:
  tr=pd.concat(trans,ignore_index=True)
  save(tr,A/'gt_transitions.csv')
  save(tr.groupby(['pair','seed','case','view','small','complete','transition','block_x','block_y','failure_x','failure_y'],dropna=False).size().reset_index(name='count'),A/'transition_counts.csv')
 print('views',df.PQ.count(),'gt views',len(ids),'regions',len(reg),flush=True)
 return df,src,ma,sums

def effects(t):
 out=[];check=[]
 for level,d in zip(['case','source','macro8','macro11'],[t[0],t[1],t[2],pd.read_csv(VAL/'macro11.csv')]):
  for key,group in d.groupby(['volume']+([level] if level in ['source','case'] else [])):
   for sd in ['15','16']:
    for metric in 'PQ mSA Dice SQ RQ recall small small_peak small_bcpeak small_has_marker large_tp completeSmall_tp cutSmall_tp bgFP otherFP TP FP FN shared exclusive zero multi multi_post merge split pairRecovered pq_no_bg'.split():
     if metric not in d:continue
     scale=1 if metric in 'TP FP FN merge split bgFP otherFP'.split() else 100
     tab={r['model'].split('-')[0]:r[metric] for _,r in group.iterrows() if r.model.endswith(sd)}
     h,p,u,v,n,i,j,z=[tab[a] for a in ['H','PH','HM','PHM','HN','IB','PIB','ZIB']]
     aa=(i-h)-(j-p); bb=(i-j)-(h-p)
     meta0=dict(level=level,view=key[0],key=key[-1] if len(key)>1 else level,seed=sd,metric=metric)
     if np.isfinite(aa):
      assert abs(aa-bb)<1e-8
      if np.isfinite(n):assert abs(i-h-((n-h)+(i-n)))<1e-8
      else:assert metric=='SQ' and sd=='15', (meta0,n)
      check.append(dict(**meta0,first=aa,reverse=bb,error=aa-bb,chain=i-h-(n-h)-(i-n)))
     for k,val in {'HN-H':n-h,'IB-HN':i-n,'IB-H':i-h,'PIB-PH':j-p,'ZIB-IB':z-i,'H-PH':h-p,'HM-PHM':u-v,'IB-PIB':i-j,'I':aa,'backbone':((h-p)+(i-j))/2,'supervision':((i-h)+(j-p))/2,'HN-HM':n-u,'IB-HM':i-u,'ZIB-H':z-h,'ZIB-HM':z-u,'PIB-PHM':j-v}.items():
      out.append(dict(**meta0,contrast=k,value=scale*val,unit='pp' if scale==100 else 'count'))
 a=pd.DataFrame(out)
 avg=a.groupby(['level','view','key','metric','contrast','unit'],as_index=False).value.mean()
 avg['seed']='mean'
 avg.loc[a.groupby(['level','view','key','metric','contrast','unit']).value.count().to_numpy()!=2,'value']=np.nan
 a=pd.concat([a,avg])
 save(a,FOLD/'effects.csv')
 save(pd.DataFrame(check,columns=['level','view','key','seed','metric','first','reverse','error','chain']),FOLD/'interaction_check.csv')
 sub=a[a.level=='source'].dropna(subset=['value'])
 pairs=[]
 for (v,sd,met,c),ss in sub.groupby(['view','seed','metric','contrast']):
  vec=ss.value.to_numpy();tol=1e-8*(100 if ss.unit.iloc[0]=='pp' else 1)
  for idx,k in enumerate(ss.key):

   pairs.append(dict(view=v,seed=sd,metric=met,contrast=c,n=len(vec),win=(vec>tol).sum(),tie=(abs(vec)<=tol).sum(),loss=(vec< -tol).sum(),exclude=k,value=np.delete(vec,idx).mean() if len(vec)>1 else None))
 save(pd.DataFrame(pairs),FOLD/'leave_one_out.csv')
 return a
if __name__=='__main__':
 data=compute();effects(data);print(data[2][['model','volume','PQ','small','small_peak']].dropna().to_string(index=False))

