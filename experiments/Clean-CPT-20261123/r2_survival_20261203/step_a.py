"""Zero-fit area and boundary-RAG decoupling using the existing two readouts."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from scipy import ndimage as ndi
import torch

from r2_common import HERE, cases, fe, historical, read, summarize_rows, wb
from wave_b_eval import decoded, predict


class NoAffinity:
    kind="boundary"

    def __init__(self,network):
        self.network=network

    def __call__(self,images,context,affinity=False):
        return self.network(images,context,affinity=False)


def missed(image,gt,p,fg,z):
    lab,source=np.searchsorted(np.unique(gt),gt),np.unique(gt)
    if source[0]!=0:
        lab+=1
    rows=[]
    for k,box in enumerate(ndi.find_objects(lab),1):
        if box is None:
            continue
        clipped=tuple(slice(max(0,s.start-8),min(n,s.stop+8)) for s,n in zip(box,lab.shape))
        mask=lab[clipped]==k
        size=int(mask.sum())
        recall=float(fg[clipped][mask].mean())
        outer=ndi.binary_dilation(mask,iterations=8)&~ndi.binary_dilation(mask,iterations=3)&(lab[clipped]==0)
        values=image[clipped][mask]
        bg=image[clipped][outer]
        diff=float(abs(values.mean()-bg.mean())) if bg.size else None
        rows.append(dict(z=int(z),instance=k,area_px=size,recall=recall,missed=recall<.10,
                         gray_contrast=diff,snr=diff/max(float(bg.std()),1.) if bg.size else None,
                         probability_mean=float(p[clipped][mask].mean()),
                         probability_p90=float(np.percentile(p[clipped][mask],90))))
    return rows


@torch.inference_mode()
def evaluate(model_kind):
    from heads_decode import predict as baseline_predict, decoded_grid
    from model import atomic
    d=HERE/"step_a"/model_kind
    d.mkdir(parents=True,exist_ok=True)
    if (d/"DONE.json").exists():
        return
    boundary=model_kind=="headDB"
    net,draws,locked=historical(boundary,d)
    if boundary:
        net=NoAffinity(net)
    from r2_common import JOINT,WAVEB
    p0=tuple(read(JOINT/"runs/Clean-C0_100k/cellpose/locked.json")["params"])
    p3=tuple(read(WAVEB/"runs/joint/Exp3A_HeadDB_BoundaryFlow/locked.json")["params"])
    matched=(p0[0],p0[1],p3[2])
    tags={"A2_HeadDB_NoRAG":matched} if boundary else {"A1_HeadD_MinAreaOnly":matched}
    if boundary and tuple(p3[:2])!=p0[:2]:
        tags["A2b_HeadDB_NoRAG_Exp3AFlowLock"]=tuple(p3[:3])
    atomic(d/"weights_and_locks.json",dict(p0=p0,p3=p3,A1_A2=matched,bridge=bool(len(tags)>1)))
    for tag in tags:
        (d/tag/"cases").mkdir(parents=True,exist_ok=True)
    for c in cases(draws.reader):
        files={t:d/t/"cases"/f"{c.split}__{c.key}.jsonl" for t in tags}
        names={t for t,p in files.items() if not p.exists()}
        if not names:
            continue
        active={t:files[t].with_suffix(".part") for t in names}
        seen={}
        for t,p in active.items():
            seen[t]=set()
            if p.exists() and c.group!="salivary_gland":
                seen[t]={json.loads(line)["z"] for line in p.open()}
            elif p.exists():
                p.unlink()
        diag=[]
        for key,z,image,gt,valid,_ in c.planes:
            changed=[t for t in sorted(names) if int(z) not in seen[t]]
            if not changed:
                continue
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start=time.perf_counter()
            if boundary:
                maps,_=predict(net,image)
            else:
                maps=baseline_predict(net,image,"cellpose")
            torch.cuda.synchronize()
            enc_ms=(time.perf_counter()-start)*1000
            fg=maps[0]>.5
            if c.group=="salivary_gland":
                diag.extend(missed(image,gt,maps[0],fg,z))
            for t in changed:
                start=time.perf_counter()
                pred=next(decoded_grid("cellpose",maps[:3],[tags[t]]))[1]
                torch.cuda.synchronize()
                ms=enc_ms+(time.perf_counter()-start)*1000
                stats=fe.score_plane(fg,pred,gt,valid)
                row=dict(split=c.split,group=c.group,case=key,z=int(z),ms_per_slice=ms,
                         peak_gib=torch.cuda.max_memory_allocated()/2**30,**stats)
                with active[t].open("a",buffering=1) as f:
                    f.write(json.dumps(row,allow_nan=False)+"\n")
            if (int(z)+1)%100==0:
                print(model_kind,c.key,int(z)+1,flush=True)
        if diag:
            fe.write_csv(d/"salivary_instances.csv",diag)
        for t in names:
            active[t].replace(files[t])
        print(model_kind,"completed",c.split,c.key,flush=True)
    for t in tags:
        summarize_rows(d/t)
    atomic(d/"DONE.json",dict(arms=list(tags),notes="Frozen source checkpoints, no grid search"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",choices=("headD","headDB"))
    p.add_argument("gpu",type=int)
    args=p.parse_args()
    torch.set_num_threads(2)
    wb.gpu_guard(args.gpu)
    evaluate(args.model)
