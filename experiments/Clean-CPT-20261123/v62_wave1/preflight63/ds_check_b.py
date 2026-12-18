from alignment import *
sys.path.append(str(B/'frontier_baselines_20261202/envs/nnunet/lib/python3.11/site-packages'))
from batchgeneratorsv2.transforms.utils.deep_supervision_downsampling import DownsampleSegForDSTransform
from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
torch.set_num_threads(2)
torch.manual_seed(20261015)
scales=list(1/np.cumprod(cfg['architecture']['arch_kwargs']['strides'],axis=0)[:-1])
transform=DownsampleSegForDSTransform(ds_scales=[s.tolist() for s in scales])
loss=DC_and_CE_loss({'batch_dice':False,'smooth':1e-5,'do_bg':False,'ddp':False},{},ignore_label=3,dice_class=MemoryEfficientSoftDiceLoss)
target=torch.randint(0,3,(1,*patch),dtype=torch.int16)
target[:,:,:80,:]=3
outputs=transform(segmentation=target)['segmentation']
for scale,y in zip(scales,outputs):
    assert list(y.shape[1:])==[round(s*n) for s,n in zip(scale,patch)]
    assert (y==3).float().mean()==.5
    x=torch.randn((1,3,*y.shape[1:]),requires_grad=True)
    l=loss(x,y[None].long())
    l.backward()
    mask=(y==3)[None].expand_as(x)
    assert torch.isfinite(l) and x.grad[mask].abs().max()==0 and x.grad[~mask].abs().max()>0
    print('PASS',list(y.shape),float(l.detach()),flush=True)
