from pathlib import Path
exec((Path(__file__).parent/'d7.py').read_text().split('def edges')[0])
from scipy.special import expit
xs=[];ys=[]
for f in sorted((A/'paired').glob('*-10000.npz')):
 assert all(i not in f.name for i in val)
 p=np.load(f);l=p['lab'];z=expit(p['on'][2])
 assert z.shape==l.shape
 ok=(l&4096)>0
 xs.append(z[ok][::13]);ys.append((l[ok]&4095)[::13]/4095)
x=np.concatenate(xs);y=np.concatenate(ys)
a,b=np.polyfit(x,y,1)
assert a>0
print(len(xs),x.size,a,b)
v,e,h=probs(models[3]);v=v.copy();v[mask]=0
for label,scale,offset in [('scale',np.dot(x,y)/np.dot(x,x),0.),('affine',a,b)]:
 z,_=reconstruct([v,e,(h*float(scale)+float(offset)).clip(0,1)],(fg,c,d,t),sp)
 q=stats(z);q.update(cal=label,slope=float(scale),offset=float(offset),N=len(x),volume=k)
 print(label,k,q['PQ3D'])
 dump(out/('c6_'+label+'_'+k+'.json'),q)
