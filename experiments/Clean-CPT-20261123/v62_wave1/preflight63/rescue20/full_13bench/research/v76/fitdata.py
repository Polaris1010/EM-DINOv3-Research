from matchset import *
import matchset,concurrent.futures
def describe(ref,a,b,y,bb,c,q,h,u,v):
 r=(slice(None),)+bb
 dif=local_loss(b[r][q][:,h],y[r][q][:,h])-local_loss(a[r][q][:,h],y[r][q][:,h])
 w=np.ones_like(dif);w[1:]+=5*((y[r][q][1][h]>.5)&(y[r][q][2][h]<.25))
 m=(slice(None),)+box(c,[5,12,12],a.shape[1:])
 x,z=expit(a[m]),expit(b[m])
 feat=[x,z,x-z,abs(x-z)]
 vec=np.concatenate([agg(t,axis=(1,2,3)) for t in feat for agg in (np.mean,np.std)])
 for key,div in [('cnn',[4,4,4]),('frozen',[1,16,16])]:
  feature=ref[key]
  select=feature[(slice(None),)+box(np.array(c)//div,[1,1,1],feature.shape[1:])]
  vec=np.r_[vec,select.mean((1,2,3))]
 return dict(center=c,vector=vec.tolist(),dis=float(abs(x-z).mean()),conf=float(abs(x-.5).mean()),pixel=float(dif.mean()),contact=float((dif*w).mean()),vote=float(((expit(10*dif)-.5)*w).mean()),delta={k:u[k]-v[k] for k in ('TP','FP','FN','sum_matched_IoU','PQ3D','Split','Merge','foreground')})
matchset.describe=describe
if __name__=='__main__':
 (A/'matchset').mkdir(exist_ok=True)
 with concurrent.futures.ProcessPoolExecutor(3) as ex:list(ex.map(work,sorted((A/'paired').glob('*.npz'))))
 (A/'matchset/DONE').touch()

