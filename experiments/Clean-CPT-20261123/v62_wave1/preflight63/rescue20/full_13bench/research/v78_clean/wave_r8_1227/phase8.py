from base8 import *
import infer as prev
from plan import stamp
import inspect
phases=['A','Bxy','ABAB','ABBA']
m='16'
def shift(j,z):
 return prev.shift(j,z//4)
def root(m,k,j):return rel('A'+str(phases.index(j)),k)
def fingerprint(m,k,j):return digest([prev.fingerprint(m,k,j),sha(Path(__file__)),4])
def exposure():
 rows=[]
 for k in [V[0],V[3],V[-1]]:
  assert any(w in k for w in ['beta','mossy','stem'])
  r=read(prev.root(m,k,'A')/'ready')
  im=img(k)
  for j in phases:
   for level,s in [(2,4),(3,8)]:
    seen={}
    for z0 in r['grid'][0]:
     zz=np.arange(z0,z0+80,s)
     seq=[int(shift(j,z)[0]>0) for z in zz]
     for z,t in zip(zz,seq):assert seen.setdefault(z,t)==t
     coexist=mean([len(set(seq[p:p+4]))==2 for p in range(len(seq)-3)])
     if j=='ABBA' and s==4:assert coexist==1 and mean(seq)==.5
     rows.append(dict(case=k,variant=j,level=level,z0=z0,z=zz.tolist(),phase=''.join('AB'[x] for x in seq),B=mean(seq),A=1-mean(seq),mixed=coexist,switch=mean(np.diff(seq)!=0),incomplete=len(seq)%4/len(seq),consistent=True,source_z=[(l+.5)*props(k)['shape_after_cropping_and_before_resampling'][0]/len(im)-.5+props(k)['bbox_used_for_cropping'][0][0] for l in zz]))
 table(Y/'abba/phase_exposure.csv',rows)
exposure()
gpu=claim(3)
gpu.U=Y
import torch
os.environ.pop('EM_STAGE2_RMS_CAP',None)
assert sha(ck(m))==read(U/'protocol.json')['weights'][m]['sha']
net=gpu.model(m)
s=inspect.getsource(prev.alternate).replace(' f=net.fusion',' if not feature:\n  feature.append(digest([stamp(x.float().cpu().numpy()) for p in parts for x in p]))\n f=net.fusion')
env=dict(vars(prev),shift=shift,root=root,fingerprint=fingerprint,torch=torch)
exec(s,env)
exec(inspect.getsource(prev.run),env)
assert net.vit.patch_embed.proj.stride==(16,16)
with torch.inference_mode():
 for j in phases:
  for k in [V[-1],V[3],V[0]]:
   assert net.cnn.encoder.strides[0][0]==1
   assert [int(np.prod(np.array(net.cnn.encoder.strides)[:i+1,0])) for i in [2,3]]==[4,8]
   env['feature']=feature=[]
   path=root(m,k,j)
   if j in phases[:2]:
    old=prev.root(m,k,j);a=read(old/'ready')
    assert a['key']==prev.fingerprint(m,k,j)
    ref=np.pad(img(k),[(0,0),(0,8),(0,8)],mode='reflect')
    with torch.autocast('cuda',dtype=torch.bfloat16):
     env['alternate'](net,torch.from_numpy(ref[None,None,:80,:160,:192].copy()).cuda(),[(0,0,0)],ref,j)
    path.mkdir()
    for i in range(3):(path/f'{i}.npy').symlink_to(old/f'{i}.npy')
    dump(path/'ready',dict(a,reused=True))
   else:
    env['run'](net,m,k,j)
   dump(path/'feature.json',dict(first_windows=feature,grid=read(path/'ready')['grid'],input=sha(T/(k+'.npy'))))
   print(k,j,'PASS')
