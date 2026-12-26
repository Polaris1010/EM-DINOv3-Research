import torch
from torch.nn import functional as F
import numpy as np
from collections import Counter

def sampling(keys,mode):
    assert mode in ('S0','S1')
    assert len(keys)==len(set(keys))==27
    groups=[k.split('_train')[0] for k in keys]
    counts=Counter(groups)
    assert len(counts)==8 and all(k.startswith('me2-') and k.endswith(tuple('0123456789')) and '_train' in k for k in keys)
    if mode=='S0':
        return None  # preserve original uniform draw and RNG
    w=np.array([counts[g]**(-.5) for g in groups])
    return w/w.sum()

def distance(p,y,ok,mode):
    # p post-sigmoid, y unpacked BCD. Call separately per supervised scale.
    assert mode in ('L0','L1')
    e=F.smooth_l1_loss(p[:,2].float(),y[:,2].float(),reduction='none')
    valid=ok.bool()
    assert valid.shape==e.shape
    if mode=='L0':
        return (ok*e).sum()/ok.sum().clamp_min(1)
    fg=y[:,0]>.5
    masks=torch.stack((valid&fg,valid&~fg))
    n=masks.flatten(1).sum(1)
    loss=(masks*e).flatten(1).sum(1)/n.clamp_min(1)
    return loss.sum()/(n>0).sum().clamp_min(1)
