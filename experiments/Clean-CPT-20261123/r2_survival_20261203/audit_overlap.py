"""Compare the actual CPT image manifest with the eleven ME2 test volumes."""
from functools import lru_cache
import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
FRONTIER=ROOT/"frontier_baselines_20261202"
CTX=FRONTIER/"experiments/Clean-CPT-20261123/context_and_3d_pp_20261203"
sys.path[:0]=[str(FRONTIER),str(CTX),str(FRONTIER/"mitoem2_indomain_vs_usam2"),
             str(ROOT/"clean_cpt_20261123/eval_wave1_seed20261014")]
from volumes import benchmark_volumes
from mitoem2_indomain import splits


def value(x,*keys):
    return next((x[k] for k in keys if k in x and x[k] not in (None,"")),None)


def acquisition(id, attrs):
    tag=value(attrs,"acquisition_id","acquisition","acquisition_name","canonical_acquisition")
    if isinstance(tag,dict):
        tag=value(tag,"id","name")
    if isinstance(tag,str):
        return re.sub(r"[^a-z0-9]","",tag.lower())
    jrc=re.search(r"(jrc[-_][a-z0-9-]+)[-_]recon[-_]([a-z0-9-]+?)(?:[-_](?:crop|test|train|val)|$)",id,re.I)
    if jrc:
        return re.sub(r"[^a-z0-9]","",jrc.group(1).lower())+"recon"+jrc.group(2).lower()
    return None


def thumbnails(a):
    gray=np.asarray(a,dtype=np.float32)
    q0,q1=np.percentile(gray[::4,::4],[1,99])
    gray=np.clip((gray-q0)/max(q1-q0,1),0,1)
    source=Image.fromarray((gray*255).astype(np.uint8))
    rots=(source.transpose(k) for k in (Image.Transpose.ROTATE_90,Image.Transpose.ROTATE_180,Image.Transpose.ROTATE_270))
    for im in (source,*rots):
        for ar in (im,im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)):
            small=np.asarray(ar.resize((9,8),Image.Resampling.LANCZOS),dtype=np.int16)
            bits=np.packbits((np.diff(small,axis=1)>0).ravel())
            yield bits,np.asarray(ar.resize((64,64),Image.Resampling.BILINEAR),dtype=np.float32)


def correlation(a,b):
    p,q=a-a.mean(),b-b.mean()
    return float(np.sum(p*q)/max(np.linalg.norm(p)*np.linalg.norm(q),1e-7))


def oriented(array,index):
    arr=np.rot90(np.asarray(array),index//2)
    return arr[:,::-1] if index%2 else arr


def samples(z,n):
    return [z[i] for i in np.unique(np.linspace(0,len(z)-1,min(len(z),n)).round().astype(int))]


def main():
    import frontier_eval as fe
    import zarr
    from model import atomic
    p=ROOT/"clean_cpt_20261123/clean_cpt_manifest.json"
    cfg=json.loads(p.read_text())
    volumes=cfg["mitoverse"]["volumes"]
    assert len(volumes)==119
    eligible=[]
    records=[]
    arrays={}
    allowed={}
    for r in volumes:
        path=(ROOT.parent/r["local_path"]).resolve()
        g=zarr.open_group(str(path),mode="r")
        data=g[r["image_array_path"]]
        assert list(data.shape)==r["shape"]
        attrs=dict(g.attrs)|dict(data.attrs)
        ident=r["volume_id"]
        arrays[ident]=data
        tags=dict(acquisition=acquisition(ident,attrs),organism=value(attrs,"species","organism","species_name"),
                  tissue=value(attrs,"tissue","organ","biological_sample"),voxel_size=r.get("voxel_size"),source_path=r["local_path"])
        zs=[i for a,b in r["allowed_z"] for i in range(a,b)]
        allowed[ident]=set(zs)
        selected=samples(zs,7)
        for z in selected:
            for orient,(bits,thumb) in enumerate(thumbnails(data[z])):
                eligible.append((ident,z,orient,bits,thumb))
        records.append(dict(volume=ident,**tags,sampled_z=selected))
    bitref=np.stack([x[3] for x in eligible])
    pop=np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(1)
    tests={r["id"]:r for r in splits()[2]}
    by_id={r["volume"]:r for r in records}
    pairs=[]
    collisions=[]
    reportrows=[]
    for case in benchmark_volumes():
        if case.split!="me2":
            case.close()
            continue
        row=tests.get(case.key,{})
        attrs=dict(getattr(case.raw,"attrs",{}))|row
        raw_file=("MitoVerse_data/"+row["zarr"]) if "zarr" in row else "ME2 official Pyra test asset"
        acq=acquisition(case.key,attrs)
        selected=samples(case.score_indices,30)
        minimum={}
        confirmed=set()
        similar=set()
        for z in selected:
            native=np.asarray(case.raw[z])
            bits,thumb=next(thumbnails(native))
            ds=pop[bitref^bits].sum(axis=1)
            for i,d in enumerate(ds):
                ident=eligible[i][0]
                minimum[ident]=min(minimum.get(ident,65),int(d))
            for i in np.flatnonzero(ds<=4):
                ident,train_z,orient,_,other=eligible[int(i)]
                corr=correlation(thumb,other)
                if corr>=.98:
                    other_native=oriented(arrays[ident][train_z],orient)
                    equal=other_native.shape==native.shape and np.array_equal(other_native,native)
                    (confirmed if equal else similar).add(ident)
                else:
                    equal=False
                collisions.append(dict(test=case.key,test_z=z,cpt=ident,cpt_z=train_z,orientation=orient,
                                       dhash=int(ds[i]),ncc=corr,exact_pixels=equal))
        same=[]; exact=[]
        for ident,rec in by_id.items():
            same_path=rec["source_path"].rstrip("/")==raw_file.rstrip("/")
            same_asset=same_path or ident==case.key
            if (same_asset and allowed[ident].intersection(case.score_indices)) or ident in confirmed:
                level="存在无标签图像重叠（同资产有交集或像素完全一致）"
                exact.append(ident)
            elif same_asset or (acq and rec["acquisition"]==acq):
                level="同源不同块（范围待核）"
                same.append(ident)
            elif ident in similar:
                level="高相似样本，图像重叠待核"
            else:
                level="本次核查未检出重叠"
            pairs.append(dict(test=case.key,cpt=ident,classification=level,
                              hash_distance=minimum[ident],test_acquisition=acq,cpt_acquisition=rec["acquisition"],
                              test_path=raw_file,cpt_path=rec["source_path"],test_species=value(attrs,"species","organism"),
                              cpt_species=rec["organism"],test_tissue=value(attrs,"tissue","organ"),
                              cpt_tissue=rec["tissue"],test_spacing=case.spacing,cpt_spacing=rec["voxel_size"]))
        reportrows.append((case.key,acq,selected,min(minimum.values()),exact,same,sorted(similar-confirmed)))
        case.close()
        print("audit",case.key,reportrows[-1][-3:],flush=True)
    assert len(reportrows)==11 and len(pairs)==119*11
    fe.write_csv(HERE/"me2_ssl_overlap_pairs.csv",pairs)
    if collisions:
        fe.write_csv(HERE/"me2_ssl_hash_candidates.csv",collisions)
    atomic(HERE/"overlap_sampling.json",dict(overlap_version=2,cpt=records,tests=reportrows,hash_threshold=4,ncc_threshold=.98))
    lines=["# ME2 与 MitoVerse CPT 图像暴露审计","","119 个 CPT 卷 × 11 个 ME2 测试卷。"
           "CPT 只抽清单允许的 Z，最多七层。每个测试卷最多抽三十个有效层。"
           "64-bit dHash 考虑四旋转及镜像，候选先核对 64×64 灰度 NCC，再核对原始像素。"
           "同采集 ID 无坐标证明时列为范围待核。未检出属于本次资产与抽样核查的结果，"
           "判断范围为 MitoVerse 的无标签 CPT 图像。","",
           "| ME2 卷 | 采集 ID | 最小 dHash 距离 | 确认图像重叠 | 同采集候选 | 近似图像待查 |",
           "| --- | --- | ---: | --- | --- | --- |"]
    for ident,a,_,distance,exact,same,similar in reportrows:
        lines.append(f"| {ident} | {a or '未知'} | {distance} | {', '.join(exact) or '无检出'} | {', '.join(same) or '无检出'} | {', '.join(similar) or '无检出'} |")
    path=HERE/"ME2_SSL_OVERLAP_AUDIT.md"
    path.write_text("\n".join(lines)+"\n",encoding="utf-8")
    (HERE/"D1_DONE.READY").touch()


if __name__=="__main__":
    main()
