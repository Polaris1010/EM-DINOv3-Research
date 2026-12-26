from pathlib import Path
import os,sys,json,csv
sys.path.insert(0,os.getcwd())
from real_fusion import load_enc,torch,np,F
w=Path(__file__).parent
sys.path.insert(0,str(Path(os.environ['f'])/'v76/ME2_official_dev_23_11'))
import revised_sources as s
net=load_enc('Clean-C0_100k',w)
assert tuple(net.patch_embed.proj.stride)==(16,16)
keys=json.load(open(Path(os.environ['r'])/'DATA_MANIFEST.json'))['fold']['train']
assert keys==s.fold['train']
rng=np.random.default_rng(20261015)
@torch.inference_mode()
def replay(x,k,z,sp):
 x=torch.as_tensor(x.copy(),device='cuda',dtype=torch.float32)
 x=(x-x.mean())/x.std().clamp_min(1e-6)
 shifts=[(0,0),(8,0),(0,8)]
 inp=torch.cat([x[:,y:y+192,a:a+192] for a,y in shifts])
 f=net.get_intermediate_layers(inp[:,None].expand(-1,3,-1,-1),n=[23])[0].float().reshape(3,4,12,12,-1)
 for i,(dx,dy) in enumerate(shifts[1:],1):
  # A token centres, cropped to common interior. No wrapping.
  y,a=torch.meshgrid(torch.arange(2,10,device='cuda'),torch.arange(2,10,device='cuda'),indexing='ij')
  grid=torch.stack(((a-dx/16+.5)/6-1,(y-dy/16+.5)/6-1),-1)
  B=F.grid_sample(f[i].permute(0,3,1,2),grid.expand(4,-1,-1,-1),align_corners=False).permute(0,2,3,1)
  A=f[0,:,2:10,2:10]
  d=((A-B)/2).mean(0)
  energy=d.square().mean().item()
  for pattern in ['AAAA','ABAB','ABBA','BAAB']:
   signed=A.new_tensor([1 if t=='A' else -1 for t in pattern])[:,None,None,None]
   seq=torch.where(signed>0,A,B)
   coeff=signed if pattern!='AAAA' else A.new_tensor([1,-1,-1,1])[:,None,None,None]
   err=((seq*coeff).mean(0)-d).square().mean().item()
   yield [k,z,z+3,sp[0]/np.sqrt(sp[1]*sp[2]),3*sp[0],dx,dy,pattern,energy,err/energy if energy>0 else 'NA']
with (w/'phase.csv').open('x') as file:
 out=csv.writer(file)
 out.writerow(['case','native_z0','native_z3','anisotropy','z_span_nm','dx','dy','pattern','signal_energy','contamination_ratio'])
 for k in keys:
  r=s.cases[k];sp=list(map(float,r['header_spacing_nm_zyx'].split('×')))
  paths=s.paths(k)
  im=s.nib.load(paths[0])
  mask=s.nib.load(paths[-1]) if r['mask'] else None
  n=0
  for _ in range(128):
   if min(im.shape[:2])<200 or im.shape[2]<4:break
   x,y,z=[rng.integers(0,a-b+1) for a,b in zip(im.shape,(200,200,4))]
   sl=np.s_[x:x+200,y:y+200,z:z+4]
   if mask is not None and not np.all(np.asarray(mask.dataobj[sl])>0):continue
   raw=np.asarray(im.dataobj[sl],dtype=np.float32).transpose(2,1,0)
   if raw.std()==0:continue
   out.writerows(replay(raw,k,z,sp));file.flush();n+=1
   if n==4:break
  print(k,n,flush=True)
print('COMPLETE')
