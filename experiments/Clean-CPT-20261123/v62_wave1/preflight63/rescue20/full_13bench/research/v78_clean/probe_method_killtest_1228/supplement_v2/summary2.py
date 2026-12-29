from interfaces_cpu import *
import pandas as pd
from sklearn.metrics import roc_auc_score
def to(data,name):
 pd.DataFrame(data).to_csv(name+'.csv',mode='x',index=False)
def ap(a,b):
 a=a[::-1];b=b[::-1];u=a.cumsum()
 return np.sum(a*(u/np.maximum(1,u+b.cumsum())))/u[-1]
def faces():
 hs={c:np.load(c+'.narrow.npz') for c in V}
 z=[]
 for c in V+['pool']:
  names=[c] if c in V else V
  h=sum(hs[n]['h'] for n in names);s=sum(hs[n]['s'] for n in names)
  for i,key in enumerate(['outer','touch','interior','neck']):
   y=h[i];q=np.searchsorted(y.cumsum(),np.array([.1,.25,.5,.75,.9])*y.sum())/65535
   z.append(dict(case=c,group=key,N=y.sum(),mean=s[i]/max(1,y.sum()),p10=q[0],p25=q[1],p50=q[2],p75=q[3],p90=q[4],low=y[:19661].sum()/max(1,y.sum()),ap=ap(h[1],y) if i>=2 and y.sum() else None,prior=h[1].sum()/(h[1].sum()+y.sum()) if i>=2 else None))
 to(z,'neck_distribution')
 print(pd.DataFrame(z).tail(4).round(5).to_string(index=False))
def matrix():
 x=pd.concat([pd.read_csv(c+'.'+k+'.csv') for k in ['O00','O10_contact','O10_outer','O10_all','O01','O11'] for c in V])
 assert len(x)==132 and not x.duplicated(['case','mode','view']).any()
 x['source']=x.case.str.split('_').str[0]
 to(x,'oracle_cases')
 out=[]
 for f,y in x.groupby('view'):
  for agg,z in [('macro8',y.groupby(['mode','source']).mean(numeric_only=True).groupby('mode').mean()),('macro11',y.groupby('mode').mean(numeric_only=True))]:
   z['gain']=100*(z.PQ-z.loc['O00','PQ'])
   z.loc['I']=z.loc['O11']-z.loc['O10_all']-z.loc['O01']+z.loc['O00']
   out.append(z.reset_index().assign(view=f,agg=agg))
   if agg=='macro8':print(f,z[['PQ','gain','shared','merge','split']].round(5).to_string())
 to(pd.concat(out),'oracle_macro')
if __name__=='__main__':
 if not Path('neck_distribution.csv').exists():faces()
 if all(Path(c+'.'+k+'.csv').exists() for k in ['O00','O10_contact','O10_outer','O10_all','O01','O11'] for c in V):matrix()

