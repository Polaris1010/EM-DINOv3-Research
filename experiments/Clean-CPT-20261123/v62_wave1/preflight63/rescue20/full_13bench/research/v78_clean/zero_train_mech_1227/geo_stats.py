from core import *
from scipy.stats import rankdata
import pandas as pd
G=U/'geometry'
rows=[];summ=[]
def corr(x,y):
 if len(x)<2 or np.ptp(x)<1e-10 or np.ptp(y)<1e-10:return None
 return float(np.corrcoef(x,y)[0,1])
for k in V:
 if not (G/(k+'.npy')).exists():continue
 z=pd.read_csv(G/(k+'.csv'))
 t=z[z.complete==1]
 s=t.sum(numeric_only=True).to_dict()
 r=dict(case=k,all=len(z),complete=len(t),excluded=1-len(t)/len(z),bad_inst=int((t.bad>0).sum()),bad_rate=s['bad']/s['n'],bad_peak=t.maxerr.max(),clipbad=s['clipbad'],clippeak=t.clipmax.max())
 for n in ['fg','touch','xy','z','mixed']:
  r[n]=int(s[n])
  for variant in ['own','phys']:r[n+variant]=rate(s[n+variant],s[n])
 for model in ['P','15','16']:
  r[model+'bc_rate']=rate(s[model+'conf'],s[model+'bc'])
  for field in ['lost','blind']:r[model+field]=rate(s[model+field],s['center'])
 summ.append(r)
 a=np.load(G/(k+'.npy'))
 K=math.ceil(15e6/np.prod(spacing(k)))
 for flag in [1,0]:
  sub=a[a[:,3]==flag]
  if not len(sub):continue
  i,j,size,_,direction,d2,d3,p0,f,g=sub.T
  pid=np.minimum(i,j)*1e7+np.maximum(i,j)
  strata=np.floor(d3/.05)*32+np.digitize(size,[K/2,K,2*K])*4+direction
  x=d2-d3
  for name,y in zip(['P','15','16','15-P','16-P','15-16'],[p0-d3,f-d3,g-d3,f-p0,g-p0,f-g]):
   df=pd.DataFrame(dict(x=x,y=y,s=strata,p=pid))
   pair=df.groupby('p')[['x','y']].mean()
   cl=df.groupby('s')[['x','y']]
   xx,yy=(df[['x','y']]-cl.transform('mean')).values.T
   good=(cl.transform('std').fillna(0)>1e-10).all(axis=1)
   rows.append(dict(case=k,contact=flag,model=name,n=len(x),pairs=len(pair),pearson=corr(x,y),spearman=corr(rankdata(x),rankdata(y)),pair_r=corr(pair.x,pair.y),pair_s=corr(rankdata(pair.x),rankdata(pair.y)),within=corr(xx[good],yy[good]),coverage=mean(good),constant_groups=len(set(strata[~good]))))
if rows:table(G/'G2.csv',rows)
table(G/'G1.csv',summ)
