from interfaces_cpu import *
import sys,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.preprocessing import StandardScaler
import warnings
supp=sys.argv[1]=='supp'
P='supp_' if supp else 'prior_'
def output(df,n):
 df.to_csv(W/(P+n+'.csv'),index=False,mode='x')
df=pd.concat([pd.read_csv(((W/"boundary_check" if c in [V[3],V[7]] else W) if supp else O)/(c+'.csv')) for c in V],ignore_index=True)
assert not df.duplicated(['model','case','pred']).any()
if supp:
 df['diam']=(6*df.nm3/np.pi)**(1/3)
 old=pd.concat([pd.read_csv(O/(c+'.csv')) for c in V],ignore_index=True)
 assert df[old.columns].equals(old)
 output(df,'descriptors')
 x0=df[['nm3','vox','diam']].to_numpy()
 x2=df.loc[:,'Bmean':'trunc'].to_numpy()
 x0=np.column_stack((x0,x2))
else:x0=df[['B','B90','D','Dmax','C']].to_numpy()
src=sorted(set(df.source))
def getfeatures(back):
 z=[]
 for c in V:
  path=W/(c+'.'+back+'.npy')
  if not supp and not path.exists():path=O/path.name
  z.append(np.load(path))
 return np.concatenate(z)
features={k:getfeatures(k) for k in (['P0','Clean'] if supp else ['vit'])}
def one(task):
 m,lab,variant,layer,pool=task
 idx=(df.model==m).values;tab=df[idx].reset_index(drop=True)
 y=(tab.keep if lab=='T2' else tab.tp>0).values.astype(int)
 good=((tab.keep==0)|(tab.tp>0)).values if lab=='T1' else np.ones(len(y),bool)
 keep=tab.keep.values>0; small=tab.small.values>0;smgt=tab.smallGT.values>0
 source=tab.source.values;case=tab.case.values;tp=tab.tp.values>0
 iou=tab.iou.values;st=tab.smallTP.values
 K=tab.GT.values
 I={c:np.where(case==c)[0] for c in V}
 assert sum(map(len,I.values()))==len(y)
 arr=[]
 if variant not in ['V1','S1']:arr.append(x0[idx].astype('d'))
 if variant in ['V1','S2+V1']:arr.append(features['vit'][idx].astype('d'))
 if variant in ['P0','Clean']:arr.append(features[variant][idx,pool,[5,11,17,23].index(layer)].astype('d'))
 def predict(train,test):
  tr=train&good;L=[];R=[]
  for A in arr:
   sc=StandardScaler().fit(A[tr]);f=np.sqrt(min(1.,32/A.shape[1]))
   L.append(sc.transform(A[tr])*f);R.append(sc.transform(A[test])*f)
  model=LogisticRegression(C=1,max_iter=600,tol=1e-5).fit(np.hstack(L),y[tr])
  assert model.n_iter_[0]<600
  return model.predict_proba(np.hstack(R))[:,1]
 def evaluate(p,c,cut):
  j=I[c];n=K[j[0]];r=j[p[j]>=cut];a=tab.iloc[j[0]]
  return dict(case=c,source=a.source,PQ=2*iou[r].sum()/(n+len(r)),base=a.base,TP=tp[r].sum(),pred=len(r),recall=tp[r].sum()/n,drec=(tp[r].sum()-tp[j].sum())/n,smallN=a.smallN,smallLost=st[j].sum()-st[r].sum(),bg_kept=(~keep[r]).sum(),deleted=len(j)-len(r))
 def optimize(p,train):
  cuts=np.unique(p[train])
  score=np.zeros(len(cuts));safe=np.ones(len(cuts),bool)
  for j in I.values():
   if not train[j[0]]:continue
   a=j[np.argsort(p[j])];l=np.searchsorted(p[a],cuts)
   value=(iou[a].sum()-np.r_[0,np.cumsum(iou[a])][l])*2/(K[a[0]]+len(a)-l)
   score+=value/(4 if source[a[0]]=='pyra' else 1)
   safe&=np.r_[0,np.cumsum(tp[a])][l]<=.01*K[a[0]]
  # baseline with all retained always available. midpoint for a tie-free cut.
  v=np.where(safe,score,-np.inf);k=v.argmax()
  return v[k],(cuts[k]+cuts[k-1])/2 if k else -1e20
 meta=dict(model=m,task=lab,feature=variant,layer=layer,pool=(['max','top3'][pool] if layer else '-'))
 pred=np.zeros(len(y));views=[];roc=[];curve=[]
 for hold in src:
  test=source==hold;train=~test
  if variant=='S1':
   _,cut,col=max((*optimize(tab[col].values,train),col) for col in ['nm3','vox'])
   pred[test]=tab[col].values[test]

  else:
   col=variant
   inn=np.zeros(len(y))
   sources=[i for i in src if i!=hold]
   for r in range(2):
    val=np.isin(source,sources[r::2]);inn[val]=predict(train&~val,val)
   _,cut=optimize(inn,train)
   pred[test]=predict(train,test)
  for c in set(case[test]):
   views.append(dict(meta,threshold=cut,basis=col,**evaluate(pred,c,cut)))
   if not supp and variant!='S1':
    for t in np.arange(0,1.001,.025):curve.append(dict(meta,cut=t,**evaluate(pred,c,t)))
 for name,sel in [('all',good),('small',good&small),('smallGT',good&small&(~keep|smgt)),('stemSmall',good&small&(~keep|smgt)&(source=='stem'))]:
  for s in ['all']+src:
   l=sel if s=='all' else sel&(source==s)
   a,b=y[l],pred[l]
   if len(np.unique(a))==2:auc,ap=roc_auc_score(a,b),average_precision_score(a,b)
   else:auc,ap=np.nan,np.nan
   roc.append(dict(meta,group=name,source=s,N=len(a),pos=a.sum(),auc=auc,ap=ap))
 print(task,flush=True)
 return views,roc,curve
if __name__=='__main__':
 variants=[('S123',0,0)]+list(itertools.product(['P0','Clean'],[5,11,17,23],[0,1])) if supp else [(k,0,0) for k in ('S1','S2','V1','S2+V1')]
 jobs=[(m,t,*v) for m in ['H-16','HM-16'] for t in (['T1','T2','T3'] if supp else ['T2']) for v in variants]
 out=[[],[],[]]
 with ProcessPoolExecutor(20) as pool:
  for result in pool.map(one,jobs):
   for l,rows in zip(out,result):l.extend(rows)
 views,r,curve=map(pd.DataFrame,out)
 for a,name in zip([views,r,curve],['cases','roc','curve']):
  if len(a):output(a,name)
 items=[]
 for x,p in views.groupby(['model','task','feature','layer','pool']):
  assert len(p)==11
  vals=p.groupby('source')[['PQ','base']].mean().mean()
  z=p[p.source=='stem'].iloc[0]
  j=dict(zip(['model','task','feature','layer','pool'],x))
  b=r
  for k,v in j.items():b=b[b[k]==v]
  for g in ['all','small','smallGT','stemSmall']:
   a=b[b.group==g];k=a[a.source=='all'].iloc[0]
   j[g+'ROC']=k.auc;j[g+'AP']=k.ap
   j[g+'MacroROC']=a[a.source!='all'].auc.mean();j[g+'MacroAP']=a[a.source!='all'].ap.mean()
  items.append(dict(j,base=vals.base,PQ=vals.PQ,gain=100*(vals.PQ-vals.base),stem=100*z.drec,small= -100*p.smallLost.sum()/p.smallN.sum(),stemSmall=-100*z.smallLost/z.smallN,smallN=p.smallN.sum(),lost=p.smallLost.sum(),deleted=p.deleted.sum()))
 res=pd.DataFrame(items)
 for m,t in res.groupby(['model','task']).groups:
  ii=(res.model==m)&(res.task==t);f=res[ii]
  base=f[f.feature==('S123' if supp else 'S2')].PQ.iloc[0]
  res.loc[ii,'vfm']=100*(f.PQ-base)
  if supp:
   for k,row in f[f.feature=='Clean'].iterrows():
    res.loc[k,'cpt']=100*(row.PQ-f[(f.feature=='P0')&(f.layer==row.layer)&(f.pool==row.pool)].PQ.iloc[0])
 output(res,'summary')
 print(res[['model','task','feature','layer','pool','allROC','allAP','PQ','gain','stem','small']].round(5).to_string(index=False))

