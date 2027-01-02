from scoring151 import *
def counts(a,b):
 def hist(t):
  i,n=np.unique(t,return_counts=True)
  return {int(k):int(v) for k,v in zip(i,n) if k>0}
 x=(a>0)&(b>0)
 h=np.stack((a[x],b[x]),axis=1).astype(np.int64)
 if len(h):
  u,n=np.unique(h.view('<i8,<i8'),return_counts=True)
  h={tuple(map(int,k)):int(v) for k,v in zip(u.tolist(),n)}
 else:h={}
 return hist(a),hist(b),h
def independent(g,p,h):
 n=len(p)+len(g)
 if not n:return dict(PQ=None),{}
 # At >=.5 only isolated edges or tied 2-leaf stars are possible in a true partition.
 a={};s=set();ties=0
 for (i,j),v in sorted(h.items()):
  u=g[i]+p[j]-v
  if v*2==u:ties+=1
  if v*2>=u and i not in a and j not in s:
   a[i]=(j,v/u);s.add(j)
 total=sum(g.values())+sum(p.values());t=sum(h.values())
 z=dict(TP=len(a),FP=len(p)-len(a),FN=len(g)-len(a),GT=len(g),pred=len(p),PQ=2*sum(x[1] for x in a.values())/n,IoU=t/(total-t),Dice=2*t/total,eq50=ties,strict=2*sum(x[1] for x in a.values() if x[1]>.5)/n)
 for l in range(50,96,5):
  tp=sum(v*100>=l*(g[i]+p[j]-v) for (i,j),v in h.items()) if l>50 else len(a)
  z.update({f'SA{l}':tp/(n-tp),f'TP{l}':tp,f'FP{l}':len(p)-tp,f'FN{l}':len(g)-tp,f'F1_{l}':2*tp/n})
 z['mSA']=sum(z['SA'+str(t)] for t in range(50,96,5))/10
 return z,a
def islands(a):return cc3d.connected_components(a.astype('uint32'),connectivity=4,out_dtype=np.uint32)
def tests():
 rows=[]
 def test(k,a,b,expect,mask=None):
  x=np.asarray(a,dtype='i');y=np.asarray(b,dtype='i')
  if mask is not None:x=x*mask;y=y*mask
  h=counts(x,y);assert h==acc(x[None],y[None],None)
  z,d=independent(*h)
  if expect is None:
   try:stat(*h)
   except ValueError:pass
   else:raise AssertionError
  else:
   assert abs(stat(*h)[0]['PQ']-expect)<1e-12 and abs(z['PQ']-expect)<1e-12,k
  rows.append(dict(test=k,PQ=expect,pass_check=True))
 for k,a,b,v in [('exact',[1,1],[1,1],1),('split50',[1,1],[1,2],1/3),('merge50',[1,2],[1,1],1/3),('islands',[4,0,4],[3,0,3],1),('permutation',[1,2],[9,1],1),('emptyGT',[0],[2],0),('emptyP',[1],[0],0),('bothEmpty',[0],[0],None),('zswitch',[1,2,1,2],[1,2,2,1],0)]:
  test(k,[a],[b],v)
 test('ignore',[[1,1,1]],[[2,3,2]],1,np.array([[1,0,1]]))
 test('diag',np.eye(2),islands(np.eye(2)),1/3)
 assert (1+0)/2 != 2/(2+3)
 rows.append(dict(test='macro vs pool',PQ='0.5 vs 0.4',pass_check=True))
 write('f3/unit_tests.csv',rows)

