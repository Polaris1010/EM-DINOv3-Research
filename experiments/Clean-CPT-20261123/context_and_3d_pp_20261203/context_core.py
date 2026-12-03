"""Native-grid adaptation of Meta's non-parametric segmentation tracking notebook."""
from collections import deque
from itertools import product
import math

import numpy as np
import torch
from torch.nn import functional as F

RADIUS, TOPK, TEMPERATURE = 12, 5, .2


@torch.inference_mode()
def encode(net,image):
    """Stitch final normalized spatial tokens using patch-aligned native tiles."""
    h,w=image.shape
    gh,gw=math.ceil(h/16),math.ceil(w/16)
    pad=np.pad(image,((0,16*max(16,gh)-h),(0,16*max(16,gw)-w)),mode="reflect")
    ph,pw=pad.shape
    ypos=sorted(set(range(0,ph-255,128))|{ph-256})
    xpos=sorted(set(range(0,pw-255,128))|{pw-256})
    coords=list(product(ypos,xpos))
    ramp=torch.arange(16,dtype=torch.float32,device="cuda")-7.5
    weights=torch.exp(-(ramp[:,None].square()+ramp[None,:].square())/(2*4**2))
    out=torch.zeros((ph//16,pw//16,1024),device="cuda")
    for i in range(0,len(coords),16):
        batch=coords[i:i+16]
        raw=np.stack([pad[y:y+256,x:x+256] for y,x in batch]).astype(np.float32)
        x=torch.from_numpy((raw/255-.5)/.25).cuda()[:,None].expand(-1,3,-1,-1)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            tokens,=net.enc.get_intermediate_layers(x,n=[23],reshape=True)
        assert tokens.shape[1:]==(1024,16,16)
        for (y,x),f in zip(batch,F.normalize(tokens.float(),dim=1).permute(0,2,3,1)):
            out[y//16:y//16+16,x//16:x//16+16]+=f*weights[...,None]
    return F.normalize(out[:gh,:gw],dim=-1).to(torch.bfloat16).contiguous()


def to_patch(data, shape, valid=None):
    h,w=data.shape
    ph,pw=shape
    padding=(0,pw*16-w,0,ph*16-h)
    img=torch.as_tensor(np.ascontiguousarray(data),device="cuda",dtype=torch.float32)[None,None]
    if valid is None:
        return F.avg_pool2d(F.pad(img,padding,mode="replicate"),16)[0,0]
    mask=torch.as_tensor(np.ascontiguousarray(valid),device="cuda",dtype=torch.float32)[None,None]
    area=F.avg_pool2d(F.pad(mask,padding),16)
    mass=F.avg_pool2d(F.pad(mask*img,padding),16)
    return (mass/area.clamp_min(1e-6))[0,0]


def to_image(p, shape):
    h,w=p.shape
    return F.interpolate(p[None,None],(h*16,w*16),mode="bilinear",align_corners=False)[0,0,:shape[0],:shape[1]].cpu().numpy()


@torch.inference_mode()
def transfer(current, refs, tile=8):
    """Circular-neighbourhood top-k matching. Keep all ties at the kth score."""
    h,w,d=current.shape
    previous=torch.stack([f for f,_ in refs])
    probability=torch.stack([p for _,p in refs])
    result=torch.empty((h,w),device=current.device,dtype=torch.float32)
    for y,x in product(range(0,h,tile),range(0,w,tile)):
        sy,sx=max(0,y-RADIUS),max(0,x-RADIUS)
        ey,ex=min(h,y+tile+RADIUS),min(w,x+tile+RADIUS)
        ly,lx=min(tile,h-y),min(tile,w-x)
        query=current[y:y+ly,x:x+lx].reshape(-1,d)
        key=previous[:,sy:ey,sx:ex].reshape(-1,d)
        dots=(query@key.T).float()
        qy,qx=torch.meshgrid(torch.arange(y,y+ly,device=current.device),
                             torch.arange(x,x+lx,device=current.device),indexing="ij")
        ky,kx=torch.meshgrid(torch.arange(sy,ey,device=current.device),
                             torch.arange(sx,ex,device=current.device),indexing="ij")
        near=((qy.flatten()[:,None]-ky.flatten())**2+(qx.flatten()[:,None]-kx.flatten())**2<=RADIUS**2)
        dots=dots.view(len(query),len(refs),-1).masked_fill_(~near[:,None,:],-torch.inf).flatten(1)
        split=dots.topk(min(TOPK,dots.shape[1]),dim=1).values[:,-1:]
        dots.masked_fill_(dots < split,-torch.inf)
        p=probability[:,sy:ey,sx:ex].reshape(-1,1)
        result[y:y+ly,x:x+lx]=((dots/TEMPERATURE).softmax(dim=1)@p).reshape(ly,lx)
    return result


class Guided:
    def __init__(self, period):
        self.period=period
        self.last=deque(maxlen=7)
        self.anchor=None
        self.frames=0

    def update(self,z,feat,mask=None,valid=None):
        if self.anchor is None or (self.period is not None and (z-self.anchor_z)>=self.period and mask is not None):
            if mask is None:
                return None
            self.anchor=(feat,to_patch(mask,feat.shape[:2],valid))
            self.anchor_z=z
            self.last.clear()
            self.frames+=1
            return None
        p=transfer(feat,[self.anchor,*self.last])
        self.last.append((feat,p))
        return p


class Bootstrap:
    def __init__(self):
        self.last=deque(maxlen=3)

    def update(self,feat,base):
        patch=to_patch(base,feat.shape[:2])
        prior=to_image(transfer(feat,self.last),base.shape) if self.last else base
        self.last.append((feat,patch))
        return prior
