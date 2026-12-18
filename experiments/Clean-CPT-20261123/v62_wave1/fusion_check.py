"""Full planned CNN and frozen XY feature integration. Engineering runs only."""
import os,json,sys,time,hashlib,random,pickle
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from interfaces import Fusion
D=Path(__file__).resolve().parent
B=D.parents[2]
W=B/'clean_cpt_20261123/eval_wave1_seed20261014'
pre=D/'bc_full2/nnUNet_preprocessed/Dataset962_BCFull'
dataset=pre/'nnUNetPlans_3d_fullres'
ck=next((D/'bc_full2/nnUNet_results').glob('*/Smoke*/fold_0/checkpoint_final.pth'))
cfg=json.loads((pre/'nnUNetPlans.json').read_text())['configurations']['3d_fullres']
patch=tuple(cfg['patch_size'])
assert patch==(80,160,192)
def base():
    from dynamic_network_architectures.architectures.unet import PlainConvUNet
    a=cfg['architecture']['arch_kwargs'].copy()
    a.update(conv_op=nn.Conv3d,norm_op=nn.InstanceNorm3d,nonlin=nn.LeakyReLU)
    model=PlainConvUNet(input_channels=1,num_classes=3,deep_supervision=True,**a)
    assert hashlib.sha256(ck.read_bytes()).hexdigest()=='973e4164496f0f3d052853dc3da41305bd25fb39a66a27b0b7de53981d028cd4'
    model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['network_weights'],strict=True)
    return model.cuda()
def load_enc(model,out):
    sys.path.insert(0,str(W))
    import wave_train_v1 as wave
    wave.ROOT=out
    _,build,_,info=wave.configure(model,'cellpose')
    net,_=build('cellpose')
    print('weight',model,info['encoder_sha256'])
    return net.enc.requires_grad_(False).eval()
class Integrated(nn.Module):
    def __init__(self,cnn,vit):
        super().__init__()
        self.cnn=cnn
        self.vit=vit
        self.fusion=Fusion([128,256]).cuda()
    def train(self,mode=True):
        super().train(mode)
        self.vit.eval()
        return self
    def forward(self,x):
        b,_,z,h,w=x.shape
        assert h%16==w%16==0 and not self.vit.training
        parts=[]
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            for t in x.transpose(1,2).reshape(-1,1,h,w).split(16):
                parts.append(self.vit.get_intermediate_layers(t.repeat(1,3,1,1),n=[5,11,17,23]))
        tok=[torch.cat(t).reshape(b,z,h//16*(w//16),1024).float() for t in zip(*parts)]
        skips=list(self.cnn.encoder(x))
        coords=[]
        for level in [2,3]:
            # Odd kernels, symmetric padding and stride 2 mean centers at index i * 2**level.
            coords.append(torch.stack(torch.meshgrid(*[torch.arange(k,device=x.device,dtype=torch.float32)*2**level for k in skips[level].shape[2:]],indexing='ij'),-1))
        # Avoid FP16 underflow when the zero-initialized gates have just opened.
        with torch.autocast('cuda',enabled=False):
            mixed=self.fusion(tok,[v.float() for v in skips[2:4]],(h//16,w//16),coords)
        skips[2:4]=[v.to(s.dtype) for v,s in zip(mixed,skips[2:4])]
        return self.cnn.decoder(skips)
def smoke(model,out):
    out.mkdir()
    torch.cuda.set_per_process_memory_fraction(.80)
    torch.backends.cudnn.benchmark=False
    torch.manual_seed(20261015)
    enc=load_enc(model,out)
    frozen=[p._version for p in enc.parameters()]
    cnn=base()
    torch.manual_seed(20261015)
    net=Integrated(cnn,enc).train()
    opt=torch.optim.SGD([p for p in net.parameters() if p.requires_grad],lr=.001,momentum=.99,nesterov=True)
    split=json.loads((pre/'splits_final.json').read_text())[0]
    names=['jiang25_vol1','muller21_high_c3']
    assert set(names)<=set(split['train'])
    def crop(k,suffix):
        x=np.load(dataset/(k+suffix+'.npy'),mmap_mode='r')
        start=(np.array(x.shape[1:])-patch)//2
        assert min(start)>=0
        sl=tuple(slice(i,i+d) for i,d in zip(start,patch))
        return x[(0,*sl)]
    x=torch.as_tensor(np.stack([crop(k,'') for k in names]),device='cuda')[:,None].float()
    y=torch.as_tensor(np.stack([crop(k,'_seg') for k in names]),device='cuda').long()
    print('input',x.shape,y.unique(return_counts=True))
    assert (y==1).any()
    records=[]
    scaler=torch.amp.GradScaler('cuda',init_scale=128)
    for i in range(3):
        opt.zero_grad(set_to_none=True)
        start=time.time()
        a=x.flip(-1) if i==1 else x
        b=y.flip(-1) if i==1 else y
        with torch.autocast('cuda',dtype=torch.float16):
            if not i:
                with torch.no_grad():ref=cnn(a)
            pred=net(a)
            if not i:
                diff=max(float((v-u).abs().max()) for v,u in zip(pred,ref))
                assert diff==0,diff
                del ref
            loss=F.cross_entropy(pred[0],b,ignore_index=3)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        assert not any(p.requires_grad or p.grad is not None for p in enc.parameters())
        grad=float(net.fusion.gates.grad.norm())
        proj=float(net.fusion.reduce[0].weight.grad.norm())
        assert 0<grad<float('inf') and (i==0 or 0<proj<float('inf')),(grad,proj)
        torch.nn.utils.clip_grad_norm_(net.parameters(),12,error_if_nonfinite=True)
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize()
        records.append(dict(step=i+1,loss=float(loss),gate=grad,projection=proj,seconds=time.time()-start))
        print(records[-1])
    assert frozen==[p._version for p in enc.parameters()]
    (out/'PASS.json').write_text(json.dumps(dict(model=model,zero_gate_max_abs=diff,steps=records,peak_reserved=torch.cuda.max_memory_reserved()/2**30,trainable=sum(p.numel() for p in net.parameters() if p.requires_grad)),indent=2))
if __name__=='__main__':smoke(sys.argv[1],D/sys.argv[2])
