"""Frozen DINOv3 context propagation and orthogonal-plane ablation runner."""
import argparse
from collections import defaultdict, deque
from itertools import product
import json
import os
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys

import numpy as np
from scipy import ndimage
import torch

HERE=Path(__file__).resolve().parent
FRONTIER=Path(os.environ.get("CTX_FRONTIER",HERE.parents[2]))
WAVEB=FRONTIER/"experiments/Clean-CPT-20261123/instance_topology_20261203/waveB_mechanisms"
sys.path[:0]=[str(FRONTIER),str(WAVEB),str(FRONTIER/"mitoem2_indomain_vs_usam2")]
from context_core import Bootstrap, Guided, encode, to_image
from topology import Link, VolumeScore
from volumes import benchmark_volumes, isotropic, open_me2, prepare_raw


def gpu_guard(gpu):
    uuid,free,total=map(str.strip,subprocess.check_output(
        ["nvidia-smi","-i",str(gpu),"--query-gpu=uuid,memory.free,memory.total","--format=csv,noheader,nounits"],text=True).split(","))
    apps=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid","--format=csv,noheader"],text=True).splitlines()
    assert uuid==os.environ["CUDA_VISIBLE_DEVICES"] and uuid not in {a.strip() for a in apps}
    assert int(free)>=int(total)-500 and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(min(12288,int(free)-3072)/int(total),device=0)
    print("isolated gpu",gpu,uuid,"available MiB",free,flush=True)


def load_model(run, backbone, arm, regime):
    import frontier_eval
    import wave_train_v1 as wave
    previous=wave.ROOT
    wave.ROOT=run/"model_read_receipt"
    try:
        trainer,build,_,cfg=wave.configure(backbone,arm)
    finally:
        wave.ROOT=previous
    network,_=build(arm)
    directory=previous if regime=="cem" else FRONTIER/"joint_cem_me2_20261202"
    d=directory/"runs"/backbone/arm
    trained=trainer.read(d/"trained.json")
    lock=trainer.read(d/"locked.json")
    sha=trainer.sha(d/"best.pt")
    assert sha==trained["weights_sha256"]==(lock["weights_sha256"] if regime=="joint" else lock["lineage"]["weights_sha256"])
    assert trained["step"]==40000 and trained["batch"]==4 and trained["seed"]==20261014
    network.head.load_state_dict(torch.load(d/"best.pt",weights_only=True,map_location="cpu"),strict=True)
    from model import atomic
    atomic(run/"weights.json",{"backbone_sha256":cfg["encoder_sha256"],"head_sha256":sha,
                                "inherited_postprocess":lock["params"],"regime":regime})
    return network.eval(),tuple(lock["params"])


@torch.inference_mode()
def xy(net,arm,image):
    from heads_decode import predict
    return predict(net,image,arm)


def parts(maps,arm,params):
    from heads_decode import decoded_grid
    return next(decoded_grid(arm,maps,[params]))[1]


def scores(fg,ids,gt,valid):
    import frontier_eval as fe
    sem=fe.metrics.semantic(fe.metrics.confusion(fg,gt,valid))
    if valid is not None:
        gt,ids=np.where(valid,gt,0),np.where(valid,ids,0)
    fe._decomposition.clear()
    ins=fe.instance_repeat.score(gt,ids)
    touch,sep=fe.metrics.touching(gt,ids)
    decomp={"SQ":float(ins["PQ"]), "RQ":1. if ins["n_gt"]==ins["n_pred"]==0 else 0.}|fe._decomposition
    return dict(dice=sem["dice"],iou=sem["iou"],PQ=ins["PQ"],**decomp,
                AP50=ins["AP_50"],AP75=ins["AP_75"],MAE=abs(ins["n_gt"]-ins["n_pred"]),
                touching_pairs=int(touch),separated_pairs=int(sep))


def smooth(triplet, kind, arm):
    a,b,c=triplet
    if kind=="middle_heavy":
        out=.25*a+.5*b+.25*c
    else:
        out=np.median(np.stack(triplet),axis=0)
    if arm=="panoptic":
        out[1]=b[1]  # preserve the native center detections in Head C
    return out


def triplets(net,arm,raw,depth):
    def read(z):
        return xy(net,arm,np.asarray(raw[z]))
    a=b=read(0)
    c=read(1) if depth>1 else b
    for z in range(depth):
        yield z,(a,b,c)
        a,b,c=b,c,read(z+2) if z+2<depth else c


def orthogonal(net,arm,raw,cache):
    # Float32 native-axis semantic mosaics. Neither rescaling nor reusing the
    # plane-specific instance offsets across coordinate systems is necessary.
    out=[]
    for axis,name in ((1,"xz"),(2,"yz")):
        src=raw.swapaxes(0,axis) if axis==1 else raw.transpose(2,0,1)
        dest=np.lib.format.open_memmap(cache/(name+".npy"),mode="w+",shape=src.shape,dtype=np.float32)
        for i in range(src.shape[0]):
            dest[i]=xy(net,arm,np.asarray(src[i]))[0]
        dest.flush()
        out.append(dest)
        print("completed",name,src.shape,flush=True)
    return out


def fused(maps,ortho,z,weight):
    out=maps.copy()
    out[0]=weight*maps[0]+.5*(1-weight)*(ortho[0][:,z,:]+ortho[1][:,z,:].T)
    return out


def dice(mask,gt,valid):
    mask=mask if valid is None else mask & valid
    gt=gt>0 if valid is None else (gt>0)&valid
    total=np.count_nonzero(mask)+np.count_nonzero(gt)
    return 2*np.count_nonzero(mask & gt)/total if total else 1.


def temporary(root,key):
    p=root/"cache"/key
    if p.is_dir():
        shutil.rmtree(p)
    p.mkdir(parents=True)
    return p


def lock_protocol(run,net,arm,params,mode):
    import mitoem2_indomain as me
    from model import atomic
    save=run/"pp_locked.json"
    if save.is_file():
        return json.loads(save.read_text())
    volume=open_me2(me.splits()[1],"me2_val")
    assert volume.key=="jiang25_vol2" and volume.shape[0]==100
    work=temporary(run,"me2_val")
    boot=Bootstrap()
    p={}
    if mode=="pp":
        raw=prepare_raw(volume,work)
        ortho=orthogonal(net,arm,raw,work)
    else:
        raw=volume.raw
        ortho=None
    method=defaultdict(list)
    weight=defaultdict(list)
    blend=defaultdict(list)
    full=np.lib.format.open_memmap(work/"instances.npy",mode="w+",shape=volume.shape,dtype=np.uint32) if mode=="pp" else None
    links={option:Link(*option) for option in product((.10,.25),(.50,.70),(64,128))} if mode=="pp" else {}
    for z,near in triplets(net,arm,raw,volume.shape[0]):
        image=np.asarray(raw[z])
        gt,valid=volume.gt(z)
        if mode=="pp":
            current=smooth(near,"middle_heavy",arm)
            for name in ("middle_heavy","median"):
                method[name].append(dice(smooth(near,name,arm)[0]>.5,gt,valid))
            for ratio in (1/3,.50):
                weight[ratio].append(dice(fused(current,ortho,z,ratio)[0]>.5,gt,valid))
        else:
            current=near[1]
        feat=encode(net,image)
        prior=boot.update(feat,near[1][0])
        for alpha in (0.,.25,.50):
            blend[alpha].append(dice(((1-alpha)*current[0]+alpha*prior)>.5,gt,valid))
        if links:
            ids=parts(current,arm,params)
            full[z]=ids
            feature=feat.float().cpu().numpy()
            for v in links.values():
                v.add(z,ids,feature)
        if z in (0,24,49,74,99):
            print("validation",z+1,"/100",flush=True)
    p["alpha"]=max(blend,key=lambda k:(mean(blend[k]),-k))
    p["alpha_dice"]={str(k):mean(v) for k,v in blend.items()}
    if links:
        # Link tuning uses centered weighted PP1 as the fixed upstream input.
        p["z_filter"]="middle_heavy"
        p["z_filter_dice"]={k:mean(v) for k,v in method.items()}
        p["xy_weight"]=max(weight,key=lambda k:(mean(weight[k]),k))
        p["orthoval_dice"]={str(k):mean(v) for k,v in weight.items()}
        lp={}
        for option,v in links.items():
            mapping=v.finish()
            meter=VolumeScore()
            for z in volume.score_indices:
                gt,valid=volume.gt(z)
                meter.add(gt,mapping[z][full[z]],valid)
            lp[option]=meter.result()["PQ3D"]
        p["link"]=max(lp,key=lambda k:(lp[k],k))
        p["link_validation"]={str(k):v for k,v in lp.items()}
    p["val"]=volume.key
    atomic(save,p)
    del image,raw,ortho,full
    # The shared NAS may retain a .nfs entry until the last mmap view closes.
    shutil.rmtree(work,ignore_errors=True)
    volume.close()
    return p


def context_volume(net,arm,params,p,volume,work):
    choices={f"GT_{value or 'first'}":Guided(value) for value in (None,16,32)}
    boot=Bootstrap()
    rows=[]
    indices=set(volume.score_indices)
    for z in range(volume.shape[0]):
        image=np.asarray(volume.raw[z])
        feat=encode(net,image)
        maps=xy(net,arm,image)
        prev=boot.update(feat,maps[0])
        if z not in indices:
            for guidance in choices.values():
                guidance.update(z,feat)
            continue
        gt,valid=volume.gt(z)
        for name,guidance in choices.items():
            candidate=guidance.update(z,feat,gt>0,valid)
            if candidate is not None:
                fg=to_image(candidate,image.shape)>.5
                ids=ndimage.label(fg,structure=np.ones((3,3),bool))[0].astype(np.uint32)
                rows.append(dict(variant=name,z=z,**scores(fg,ids,gt,valid)))
        mod=maps.copy()
        mod[0]=(1-p["alpha"])*maps[0]+p["alpha"]*prev
        rows.append(dict(variant="Bootstrap_HeadD",z=z,**scores(mod[0]>.5,parts(mod,arm,params),gt,valid)))
        rows.append(dict(variant="Bootstrap_HeadD_base",z=z,**scores(maps[0]>.5,parts(maps,arm,params),gt,valid)))
        if (z+1)%50==0:
            print("context",volume.key,z+1,volume.shape[0],flush=True)
    return rows, {"gt_support_frames":{k:c.frames for k,c in choices.items()}}, []


def postprocess_volume(net,arm,params,p,volume,work):
    depth=volume.shape[0]
    raw=prepare_raw(volume,work)
    ortho=orthogonal(net,arm,raw,work)
    apply_iso=isotropic(volume)
    merged=np.lib.format.open_memmap(work/"linked_inputs.npy",mode="w+",shape=volume.shape,dtype=np.uint32)
    link=Link(*p["link"])
    boot=Bootstrap()
    score_indices=set(volume.score_indices)
    rows=[]
    for z,near in triplets(net,arm,raw,depth):
        image=np.asarray(raw[z])
        feat=encode(net,image)
        smoothed=smooth(near,p["z_filter"],arm)
        mean3=fused(smoothed,ortho,z,p["xy_weight"])
        previous=boot.update(feat,near[1][0])
        contextual=smoothed.copy()
        contextual[0]=(1-p["alpha"])*smoothed[0]+p["alpha"]*previous
        ids=parts(smoothed,arm,params)
        merged[z]=ids
        link.add(z,ids,feat.float().cpu().numpy())
        if z in score_indices:
            gt,valid=volume.gt(z)
            modes={"PP0_Base2D":near[1],"PP1_ZSmooth":smoothed,"PP2_Ortho_all":mean3,
                   "PP2_Ortho_iso":mean3 if apply_iso else smoothed,"PP4_ContextProp":contextual}
            reused={}
            for name,maps in modes.items():
                key=id(maps)
                if key not in reused:
                    pred=ids if maps is smoothed else parts(maps,arm,params)
                    reused[key]=scores(maps[0]>.5,pred,gt,valid)
                rows.append(dict(variant=name,z=z,**reused[key]))
        if (z+1)%50==0:
            print("slice",volume.key,z+1,depth,flush=True)
    del image,raw,ortho
    mapping=link.finish()
    meter=VolumeScore()
    linked=np.lib.format.open_memmap(work/"pp3_instances.npy",mode="w+",shape=volume.shape,dtype=np.uint32)
    for z in range(depth):
        linked[z]=mapping[z][merged[z]]
        if z not in score_indices:
            continue
        gt,valid=volume.gt(z)
        pred=np.asarray(linked[z])
        rows.append(dict(variant="PP3_3DLink_Backfill",z=z,**scores(pred>0,pred,gt,valid)))
        meter.add(gt,pred,valid)
    linked.flush()
    dest=work.parent.parent/"instances3d"
    dest.mkdir(exist_ok=True)
    (work/"pp3_instances.npy").replace(dest/(volume.key+".npy"))
    return rows, {"spacing_zyx":volume.spacing,"iso_enabled":apply_iso,
                  "backfill_edges":link.backfilled_edges}, [dict(variant="PP3_3DLink_Backfill",**meter.result())]


def official_volume(model,volume,work):
    raw=prepare_raw(volume,work)
    engine,consensus,cfg=model.engine,model.consensus,model.config
    trackers={axis:engine.infer_on_axis(raw,axis)[1] for axis in engine.axes}
    pred,_,_=next(consensus(trackers,None,cfg))
    assert pred.shape==volume.shape
    score=VolumeScore()
    for z in volume.score_indices:
        gt,valid=volume.gt(z)
        score.add(gt,pred[z],valid)
    return [],{"model":"official orthoplane"},[dict(variant="Official_MitoNet_v1_3D",**score.result())]


@torch.inference_mode()
def run(mode,regime,backbone,arm):
    import frontier_eval
    from model import atomic
    tag="-".join((mode,regime,backbone,arm))
    out=HERE/"runs"/tag
    out.mkdir(parents=True,exist_ok=True)
    if mode=="official":
        from frontier_models import MitoNet3D
        model=MitoNet3D()
    else:
        net,params=load_model(out,backbone,arm,regime)
        preview=np.zeros((225,241),dtype=np.uint8)
        base=xy(net,arm,preview)
        feat=encode(net,preview)
        queue=Bootstrap()
        queue.update(feat,base[0])
        assert queue.update(feat,base[0]).shape==preview.shape
        ids=parts(base,arm,params)
        assert np.isfinite(scores(base[0]>.5,ids,np.zeros_like(preview),None)["PQ"])
        print("model and propagation smoke passed",flush=True)
        p=lock_protocol(out,net,arm,params,mode)
    results=out/"volumes"
    results.mkdir(exist_ok=True)
    seen=[]
    for volume in benchmark_volumes():
        receipt=results/(volume.key+".json")
        if not receipt.exists():
            print("starting",mode,volume.key,volume.shape,volume.spacing,flush=True)
            work=temporary(out,volume.key)
            if mode=="pp":
                rows,info,v=postprocess_volume(net,arm,params,p,volume,work)
            elif mode=="context":
                rows,info,v=context_volume(net,arm,params,p,volume,work)
            else:
                rows,info,v=official_volume(model,volume,work)
            atomic(receipt,{"split":volume.split,"group":volume.group,"volume":volume.key,
                            "n":len(volume.score_indices),"details":info,"slices":rows,"native_3d":v})
            shutil.rmtree(work,ignore_errors=True)
            print("completed volume",volume.key,flush=True)
        seen.append((volume.split,len(volume.score_indices)))
        volume.close()
    assert len(seen)==17 and sum(n for s,n in seen if s=="mb1")==2495 and sum(n for s,n in seen if s=="me2")==5602
    atomic(out/"DONE.json",{"name":tag,"volumes":len(seen),"scores":seen})


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("context","pp","official","existing"))
    p.add_argument("regime",choices=("cem","joint","official"))
    p.add_argument("backbone",choices=("P0","Clean-C0_100k","Clean-C1_100k","official"))
    p.add_argument("arm",choices=("panoptic","cellpose","official"))
    p.add_argument("gpu",type=int,choices=range(4))
    a=p.parse_args()
    torch.set_num_threads(2)
    gpu_guard(a.gpu)
    if a.mode=="existing":
        import wave_b as previous
        assert a.arm=="cellpose" and a.backbone=="Clean-C1_100k"
        previous.ARMS={"History_Exp4B_CleanC1":("z",a.backbone)}
        previous.HERE=HERE/"historical_reproduction"
        previous.gpu_guard=lambda _:None
        sys.argv=["wave_b.py","History_Exp4B_CleanC1","joint",str(a.gpu)]
        previous.main()
    else:
        run(a.mode,a.regime,a.backbone,a.arm)


if __name__=="__main__":
    main()
