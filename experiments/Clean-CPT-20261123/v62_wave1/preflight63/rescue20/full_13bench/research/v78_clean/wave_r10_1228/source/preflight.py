from fix8 import *
import torch
sys.path.insert(0,os.getcwd())
import real_fusion as rf
sys.path.append(str(rf.B/'frontier_baselines_20261202/envs/nnunet/lib/python3.11/site-packages'))
os.environ.update(nnUNet_preprocessed=str(R/'prepared'),nnUNet_raw=str(rf.D/'bc_full2/nnUNet_raw'),nnUNet_results=str(Y/'tmp'))
sys.argv=['dry','N2','IB-15_FG1_10k']
__file__=str(R/'train77.py')
out=Y/'audit'
getbox8=None
def sampler(cls):pass
exec((Y/'source/loader10.py').read_text())
secure_loader()
assert sorted(fold['train'])==rs.fold['train'] and sorted(fold['val'])==rs.fold['val']
from batchgeneratorsv2.transforms.spatial.spatial import SpatialTransform
import inspect
print(inspect.getsource(SpatialTransform._apply_to_segmentation)[:1050])
import cem10
import loss10
import torch.nn.functional as F
torch.manual_seed(100)
torch.set_num_threads(2)
for k in rs.fold['train']:
 t=np.load(T/(k+'_seg.npy'),mmap_mode='r')[0]
 ids=np.load(Y/'cache'/(k+'.npy'),mmap_mode='r')
 loc=tuple(slice((i-min(i,s))//2,(i-min(i,s))//2+min(i,s)) for i,s in zip(t.shape,[80,160,192]))
 a=torch.from_numpy(np.stack([t[loc],ids[loc]]).astype('f4'))[None]
 grid=F.affine_grid(torch.tensor([[[.97,.03,0.,0.],[-.03,.97,0.,0.],[0.,0.,1.,0.]]]),a.size(),align_corners=False)
 orig=F.grid_sample(a[:,:1],grid,mode='nearest',align_corners=False)
 paired=F.grid_sample(a,grid,mode='nearest',align_corners=False)
 assert torch.equal(orig,paired[:,:1])
 assert torch.equal((orig.int()&4096)>0,paired[:,1:]>0)
print('ME2 paired nearest 27/27')
for i in [0,4999]:
 ids,t=cem10.draw(i,True)
 assert np.array_equal((t&4096)>0,ids>0)
 assert not (t[loss10.touch(torch.from_numpy(ids)[None],torch.ones_like(torch.from_numpy(ids)[None]).bool(),True)[0].numpy()]&4095).any()
print('CEM examples PASS')
dump(Y/'status/loader_ok',dict(count=27,loader=sha(out/'loader.json')))

