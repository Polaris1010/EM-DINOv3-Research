"""Matched PP3 ablations and native boundary-veto watershed."""
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed
import torch

from breakthrough import HERE, PREVIOUS
from final3d import GapLink, Link, VolumeScore, load_head, open_me2, score, volumes, write


HEADD = {"native_joint":"c1_joint_20261015", "native_cem":"c1_cem", "norag_c0":"c0_joint"}


def parse(path):
    return json.loads(path.read_text(encoding="utf-8"))


def array(work, name, shape, dtype):
    return np.lib.format.open_memmap(work / f"{name}.npy", mode="w+", shape=shape, dtype=dtype)


def spacing_of(volume):
    native = volume.spacing
    return (tuple(native), "recorded_nm") if native is not None else ((1.,1.,1.), "unit_voxel_spacing_unknown")


def edge_counts(labels, boundary):
    """Accumulate sums at six-connected interfaces without a dense adjacency table."""
    edges = defaultdict(lambda: [0., 0])
    for axis in range(3):
        labels_axis = np.moveaxis(labels, axis, 0)
        boundary_axis = np.moveaxis(boundary, axis, 0)
        for i in range(len(labels_axis)-1):
            left, right = labels_axis[i:i+2]
            keep = (left>0) & (right>0) & (left!=right)
            if not keep.any():
                continue
            a, b = left[keep].astype(np.uint64), right[keep].astype(np.uint64)
            packed = (np.minimum(a,b)<<32) | np.maximum(a,b)
            keys, inv, counts = np.unique(packed, return_inverse=True, return_counts=True)
            support = (boundary_axis[i][keep]+boundary_axis[i+1][keep])*0.5
            sums = np.bincount(inv, weights=support)
            for key, val, n in zip(keys, sums, counts):
                key=int(key)
                pair=(key>>32,key&0xffffffff)
                edges[pair][0]+=float(val)
                edges[pair][1]+=int(n)
    return {k:s/n for k,(s,n) in edges.items()}


def remap(counts, edges, t_veto, min_vol):
    parent = np.arange(len(counts), dtype=np.uint32)
    blocked = defaultdict(set)
    members = {}
    for (a,b), value in edges.items():
        if value >= t_veto:
            blocked[a].add(b)
            blocked[b].add(a)
    def root(a):
        while a != int(parent[a]):
            parent[a]=parent[parent[a]]
            a=int(parent[a])
        return a
    for (a,b), value in sorted(edges.items(),key=lambda v:(v[1],v[0])):
        if value>=t_veto:
            break
        a,b=root(a),root(b)
        if a==b:
            continue
        left,right=members.get(a,{a}),members.get(b,{b})
        if any(blocked[k]&right for k in left):
            continue
        parent[b]=a
        members[a]=left|right
        members.pop(b,None)
    inverse=np.array([root(i) for i in range(len(parent))],dtype=np.uint32)
    sizes=np.zeros(len(parent),dtype=np.int64)
    np.add.at(sizes,inverse,counts)
    return np.where(sizes[inverse]>=min_vol,inverse,0).astype(np.uint32)


def watershed_components(fg,boundary,spacing,alpha,t_fg,work):
    """Use independent foreground components as bounded EDT/watershed domains."""
    shape=fg.shape
    mask=array(work,"foreground",shape,"bool")
    for z in range(shape[0]):
        mask[z]=fg[z]>t_fg
    components=array(work,"components",shape,"int32")
    n=ndi.label(mask,output=components)
    proposal=array(work,"proposal",shape,"uint32")
    offset=0
    for index,roi in enumerate(ndi.find_objects(components,max_label=n),1):
        if roi is None:
            continue
        owned=components[roi]==index
        core=(fg[roi]*(1-alpha*boundary[roi])>t_fg)&owned
        # A false border supplies a background sample to EDT at every crop boundary.
        dist=ndi.distance_transform_edt(np.pad(core,1),sampling=spacing)[1:-1,1:-1,1:-1]
        maximal=(dist>0)&(dist==ndi.maximum_filter(dist,size=3,mode="constant"))
        markers,num=ndi.label(maximal)
        if not num:
            pos=np.flatnonzero(owned)[0]
            markers.flat[pos]=1
            num=1
        local=watershed(-dist,markers,mask=owned).astype(np.uint32)
        dest=proposal[roi]
        dest[owned]=local[owned]+offset
        offset+=num
    tallies=np.zeros(offset+1,dtype=np.int64)
    for plane in proposal:
        ids,count=np.unique(plane,return_counts=True)
        tallies[ids]+=count
    return proposal,tallies,edge_counts(proposal,boundary)


def head_planes(arm,volume,work,with_links):
    from context_core import encode
    from heads_decode import decoded_grid
    from run_context import smooth
    from wave_b_eval import predict
    net, params=load_head(HEADD[arm],work)
    need_native=arm.startswith("native_")
    shape=volume.shape
    fg,bnd=(array(work,n,shape,"float32") for n in ("fg","bnd")) if need_native else (None,None)
    fragments=array(work,"fragments",shape,"uint32") if with_links else None
    locked=parse(PREVIOUS/"pp3_lock.json")
    links={"norag_pp3":Link(*locked["base"]),
           "norag_gap1":GapLink(locked["base"],locked["gap_iou"],locked["gap_boundary"])} if with_links else {}
    def read(z):
        return predict(net,np.asarray(volume.raw[z]))[0]
    first=center=read(0)
    last=read(min(shape[0]-1,1))
    for z in range(shape[0]):
        if need_native:
            fg[z],bnd[z]=center[0],center[3]
        if with_links:
            smoothed=smooth((first,center,last),"middle_heavy","cellpose")
            _,ids=next(decoded_grid("cellpose",smoothed[:3],[params[:3]]))
            fragments[z]=ids
            features=encode(net,np.asarray(volume.raw[z])).float().cpu().numpy()
            links["norag_pp3"].add(z,ids,features)
            links["norag_gap1"].add_gap(z,ids,features,smoothed[3])
        first,center,last=center,last,read(z+2) if z+2<shape[0] else last
        if (z+1)%50==0:
            print("forward",volume.key,z+1,shape[0],flush=True)
    return fg,bnd,fragments,links


def link_score(volume,work,target,fragments,links,started):
    previous_score=0.
    for name,link in links.items():
        mapping=link.finish()
        pred=array(work,name,volume.shape,"uint32")
        for z,source in enumerate(fragments):
            pred[z]=mapping[z][source]
        before=perf_counter()
        score(volume,pred,target/name/f"{volume.key}.json",before-started-previous_score,
              torch.cuda.max_memory_reserved()/2**30)
        previous_score+=perf_counter()-before
    return previous_score


def fit_native(arm, volume, fg, bnd, work):
    assert volume.key=="jiang25_vol2"
    spacing, flag=spacing_of(volume)
    rows=[]
    for alpha,t_fg in product((.35,.65),(.45,.55)):
        proposal,counts,edges=watershed_components(fg,bnd,spacing,alpha,t_fg,work)
        for veto,minimum in product((.25,.45),(64,128)):
            lut=remap(counts,edges,veto,minimum)
            meter=VolumeScore()
            for z in volume.score_indices:
                gt,valid=volume.gt(z)
                meter.add(gt,lut[proposal[z]],valid)
            row={"alpha":alpha,"t_fg":t_fg,"t_veto":veto,"min_vol_3d":minimum,**meter.result()}
            rows.append(row)
            print("validation",arm,row["PQ3D"],alpha,t_fg,veto,minimum,flush=True)
        del proposal
    best=max(rows,key=lambda r:(r["PQ3D"],-r["MAE3D"]))
    write(HERE/"locks"/f"{arm}.json",{"volume":volume.key,"spacing":spacing,"spacing_source":flag,
                                      "selected":best,"validation_grid":rows})


def native_score(arm,volume,fg,bnd,work,target,started,previous_score):
    lock=parse(HERE/"locks"/f"{arm}.json")
    assert lock["volume"]=="jiang25_vol2"
    p=lock["selected"]
    spacing,flag=spacing_of(volume)
    labels,counters,edges=watershed_components(fg,bnd,spacing,p["alpha"],p["t_fg"],work)
    lut=remap(counters,edges,p["t_veto"],p["min_vol_3d"])
    class Linked:
        def __getitem__(self,z):
            return lut[labels[z]]
    score(volume,Linked(),target/"pp5"/f"{volume.key}.json",perf_counter()-started-previous_score,
          torch.cuda.max_memory_reserved()/2**30,spacing=spacing,spacing_source=flag)


def nnunet_pp3(volume,work,target,started):
    from context_core import encode
    from frontier_nnunet import NN, predictor
    assert (NN/"locked_watershed.json").is_file(), "Historical nnU-Net validation lock required"
    infer=predictor("watershed")
    frozen,_=load_head("c1_cem",work)
    link=Link(*parse(PREVIOUS/"pp3_base.json")["base"])
    fragments=array(work,"fragments",volume.shape,"uint32")
    for z in range(volume.shape[0]):
        image=np.asarray(volume.raw[z])
        _,ids=infer(image)
        fragments[z]=ids
        link.add(z,ids,encode(frozen,image).float().cpu().numpy())
        if (z+1)%50==0:
            print("nnunet",volume.key,z+1,volume.shape[0],flush=True)
    link_score(volume,work,target,fragments,{"nnunet_pp3":link},started)


def run(arm,key,work,target):
    torch.cuda.reset_peak_memory_stats()
    started=perf_counter()
    if key=="validation":
        import mitoem2_indomain as me
        volume=open_me2(me.splits()[1],"me2_val")
        fg,bnd,_,_=head_planes(arm,volume,work,False)
        fit_native(arm,volume,fg,bnd,work)
    else:
        available=volumes({key})
        volume=next(available)
        if arm=="nnunet":
            nnunet_pp3(volume,work,target,started)
        else:
            fg,bnd,fragments,links=head_planes(arm,volume,work,True)
            previous_score=link_score(volume,work,target,fragments,links,started)
            if arm.startswith("native_"):
                native_score(arm,volume,fg,bnd,work,target,started,previous_score)
    volume.close()
    write(target/f"{key}.json",{"arm":arm,"volume":key,"status":"complete"})
