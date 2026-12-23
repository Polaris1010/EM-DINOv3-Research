from probe import *
import collections
torch.set_num_threads(2)
rng=np.random.default_rng(1912)
def balanced(hit,allowed,bins,n=96):
 ix=[]
 for j in np.unique(bins[allowed]):
  q=[np.flatnonzero(allowed&(bins==j)&(hit==t)) for t in (0,1)]
  m=min(n,len(q[0]),len(q[1]))
  for a in q:ix.extend(rng.choice(a,m,replace=False))
 return np.array(ix,int)
def run(name):
 enc=load_enc(name,out)
 data=collections.defaultdict(list)
 f=(out/(name+'.csv')).open('x')
 w=csv.writer(f);w.writerow(['volume','layer','task','count','positive','AUROC','AP','R1','R5'])
 for k in split['val']+split['train']:
  dz=collections.defaultdict(list)
  for z,img,ids,ok,sp in sample(k):
   n=img.shape[-1]
   x=torch.from_numpy(img).cuda()
   x=(x-x.mean((1,2),keepdim=True))/x.std((1,2),keepdim=True).clamp_min(1e-6)
   with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
    feats=enc.get_intermediate_layers(x[:,None].repeat(1,3,1,1),n=layers)
   a,b=ids
   size=np.unique(a,return_inverse=True,return_counts=True)
   bins=np.floor(np.log2(size[2][size[1].reshape(a.shape)]+1)/2)
   both=(a>0)&(b>0)&ok.all(0)
   idx=np.flatnonzero(both)
   if len(idx):
    dz['y'].append((a!=b).flat[idx])
    dz['gray'].append(abs(img[0]-img[1]).flat[idx]/(sp[0]/sp[1]))
   pairs={}
   for task,step in [('contact',1),('identity',16),('crossZ',0),('fg',-1)]:
    if step>0:
     other=np.roll(a,-step,1)
     mask=ok[0]&np.roll(ok[0],-step,1)&(a>0)&(other>0)
     mask[:,-step:]=False
     target=a!=other
    elif step==0:mask=both;target=a!=b
    else:mask=ok[0];target=a>0
    ii=balanced(target,mask,bins if step>=0 else bins*0)
    if len(ii):pairs[task]=(ii,step,target.flat[ii])
   exec_features(feats,idx,n,sp,dz,pairs,data,k,a,b,ok,w)
  print(k,len(dz['y']),flush=True)
  if dz['y']:
   y=np.concatenate(dz['y'])
   for l,v in dz.items():
    if l!='y':w.writerow([k,l,'D2',len(y),sum(y),*metric(y,np.concatenate(v))])
  f.flush()
 fit(data,w)
 f.close()

