from interfaces_cpu import *
import pandas as pd
from sklearn.metrics import roc_auc_score
def to(data,name):
 pd.DataFrame(data).to_csv(name+'.csv',mode='x',index=False)
def ap(a,b):
 a=a[::-1];b=b[::-1];u=a.cumsum()
 return np.sum(a*(u/np.maximum(1,u+b.cumsum())))/u[-1]
hs={c:np.load(c+'.hist.npz') for c in V}
z=[];ub=[];a=[]
for c in V+['pool']:
 names=[c] if c in V else V
 h=sum(hs[n]['h'] for n in names);s=sum(hs[n]['s'] for n in names)
 for i,key in enumerate(['outer','touch','interior','neck']):
  y=h[i];q=np.searchsorted(y.cumsum(),np.array([.1,.25,.5,.75,.9])*y.sum())/65535
  z.append(dict(case=c,group=key,N=y.sum(),mean=s[i]/y.sum(),p10=q[0],p25=q[1],p50=q[2],p75=q[3],p90=q[4],low=y[:19661].sum()/y.sum(),ap=ap(h[1],y) if i>=2 else None,prior=h[1].sum()/(h[1].sum()+y.sum()) if i>=2 else None))
 for kind in ['separated','merged','other','outer','alltouch']:
  x=np.hstack([np.load(n+'.bound.npz')[l] for n in names for l in (['merged','separated','other'] if kind=='alltouch' else [kind])])
  r=dict(case=c,group=kind,N=x.shape[1])
  if x.shape[1]:
   for name,values in zip('BCD',x):r[name]=values.mean(dtype='d');r[name+'50']=np.median(values)
   r['Clow']=(x[1]<.3).mean()
  ub.append(r)
  del x
to(z,'face_distribution');to(ub,'boundary_voxels')
d=pd.concat([pd.read_csv(c+'.contrast.csv') for c in V]);to(d,'raw_contrast')
for (ca,pair,group),u in d.groupby(['case','pair','group']):
 a.append(dict(case=ca,pair=pair,group=group,**{j:np.average(u[j],weights=u.N) for j in ['dark','gradient','flank','nullDark','nullGradient','nullFlank']}))
df=pd.DataFrame(a)
to(df,'contrast_pairs')
q=[]
for c in V+['pool']:
 for name,k in df.groupby('group'):
  x=k[k.case==c] if c!='pool' else k
  if not len(x):continue
  q.append(dict(case=c,group=name,n=len(x),dark=x.dark.mean(),control=x.nullDark.mean(),gap=(x.dark-x.nullDark).mean(),fraction=(x.dark>x.nullDark).mean(),grad=x.gradient.mean(),control_grad=x.nullGradient.mean(),auc=roc_auc_score([1]*len(x)+[0]*len(x),np.r_[x.dark,x.nullDark])))
to(q,'contrast_summary')
for data in (z,ub,q):
 f=pd.DataFrame(data)
 print(f[f.case=='pool'].round(5).to_string(index=False))

