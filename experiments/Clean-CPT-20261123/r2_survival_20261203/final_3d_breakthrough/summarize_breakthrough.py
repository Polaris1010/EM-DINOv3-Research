"""Publish atomic per-volume results, completed scopes, and coverage."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean
import sys
from time import sleep

HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/"final_3d_unification"
M3=("Dice3D","PQ3D","AP50_3D","AP75_3D","MAE3D","seconds_per_volume","peak_gib")
M2=("dice","iou","PQ","SQ","RQ","AP50","AP75","MAE","sep_rate","ms_per_slice")
BASELINES={"mitonet","ais","apg","old_headd","c0_joint","c1_cem","c1_joint_20261015","c1_joint_20261015_gap1"}
NEW={"native_joint":{"norag_pp3","norag_gap1","pp5"},"native_cem":{"norag_pp3","norag_gap1","pp5"},
     "norag_c0":{"norag_pp3","norag_gap1"},"nnunet":{"nnunet_pp3"}}


def atomic_csv(name,rows,fields):
    target=HERE/name
    temp=target.with_suffix(".pending")
    with temp.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    temp.replace(target)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def archived():
    with (PREVIOUS/"final_3d_unification_metrics.csv").open(encoding="utf-8",newline="") as f:
        for row in csv.DictReader(f):
            if row["scope"]=="volume" and row["model"] in BASELINES:
                yield {k:v for k,v in row.items() if v!=""}


def averaged(rows):
    result={}
    for key in (*M3,*M2):
        values=[float(r[key]) for r in rows if r.get(key) is not None]
        if values:
            result[key]=mean(values)
    return result


def totals(records):
    grouped=defaultdict(list)
    for r in records:
        grouped[r["model"]].append(r)
    for model,rows in grouped.items():
        mb=[r for r in rows if r["split"]=="mb1"]
        me=[r for r in rows if r["split"]=="me2"]
        for scope,n,selected in (("MB1_6_VOLUMES",6,mb),("ME2_11_VOLUMES",11,me),
            ("ME2_10_VOLUMES",10,[r for r in me if r["group"]!="ME2-Pyra"])):
            if len(selected)==n:
                yield dict(model=model,scope=scope,volumes=n,**averaged(selected))
        if len(me)==11:
            subsets=defaultdict(list)
            for r in me:
                subsets[r["group"]].append(r)
            assert len(subsets)==8
            yield dict(model=model,scope="ME2_8_SUBSETS",volumes=11,**averaged(
                [averaged(v) for v in subsets.values()]))


def md_table(rows,keys):
    result=["| 模型 | 范围 | "+" | ".join(keys)+" |","| --- | --- | "+" | ".join(["---:"]*len(keys))+" |"]
    for r in rows:
        vals=[f"{float(r[k]):.4f}" if r.get(k) is not None else "—" for k in keys]
        result.append("| "+" | ".join([r["model"],r["scope"],*vals])+" |")
    return result


def summarize():
    data=list(archived())
    apg=[]
    for p in sorted((HERE/"receipts"/"apg").glob("*.json")):
        row=read(p)
        assert row["split"]=="me2" and p.stem==row["volume"]
        apg.append(row|dict(model="apg",scope="volume"))
    data+=apg
    for arm,variants in NEW.items():
        for variant in sorted(variants):
            for p in sorted((HERE/"receipts"/arm/variant).glob("*.json")):
                data.append(read(p)|dict(model=f"{arm}/{variant}",scope="volume"))
    counts=Counter((r["model"],r["split"]) for r in data)
    assert len({(r["model"],r["volume"]) for r in data})==len(data)
    done=all(counts[(f"{arm}/{v}","mb1")]==6 and counts[(f"{arm}/{v}","me2")]==11
             for arm,variants in NEW.items() for v in variants)
    total=list(totals(data))
    fields=("model","scope","split","volume","group","volumes","scored_planes",*M3,*M2,"spacing_source","score_seconds")
    atomic_csv("usam2_apg_me2_per_volume.csv",apg,fields)
    atomic_csv("final_3d_breakthrough_metrics.csv",total+data,fields)
    lines=["# 3D 双轨评测","",
        f"快跑组覆盖 {'完成' if done else '进行中'}。官方 APG ME2 完成 {len(apg)}/11 卷。",
        "每卷使用既有 VolumeScore 和 Context 逐切片评分器及既有有效区。主表对卷等权，"
        "ME2 八子集在子集内、子集间分别等权。TEM-100 为独立 2D 图像集。","",
        "Track 1 关闭 2D RAG，沿用二维 flow 阈值和既有 3D 链接阈值。"
        "Track 2 只在 jiang25_vol2 以 PQ3D 选参。前景连通域内执行 EDT 和分水岭。"
        "记录体素间距的卷使用物理间隔，缺失元数据的卷以单位体素计算并在 CSV 标识。",
        "Track 3 复用 CEM-MitoLab 的 nnU-Net v2 2D 权重，以历史验证锁定的二维分水岭及 Clean-C1 亲和特征执行 PP3。"
        "若从头训练 3D fullres，每折 250,000 updates，按单卡 0.3–1.5 秒/update 的预算假设约 21–104 GPU 小时/折，"
        "不含数据准备。当前未做训练测速。","",
        "## 原生 3D 评分","",*md_table(total,M3),"","## 同步 2D 评分","",*md_table(total,M2),
        "","## 重点卷","",*md_table([r|{"scope":r["volume"]} for r in data if
            "mus-kidney" in r["volume"] or r["volume"]=="jiang25_vol0"],("Dice3D","PQ3D","MAE3D","dice","PQ","sep_rate"))]
    tmp=HERE/"FINAL_3D_BREAKTHROUGH_SUMMARY.pending"
    tmp.write_text("\n".join(lines)+"\n",encoding="utf-8")
    tmp.replace(HERE/"FINAL_3D_BREAKTHROUGH_SUMMARY.md")
    return done,len(apg),{m:{s:counts[(m,s)] for s in ("mb1","me2")} for m in
                         sorted({r["model"] for r in data})}


if __name__=="__main__":
    while True:
        done,apg,live=summarize()
        print(json.dumps({"fast_ready":done,"apg_me2":apg,"coverage":live},ensure_ascii=False),flush=True)
        if done:
            (HERE/"FAST_READY").touch()
            if apg==11:
                (HERE/"ALL_DONE.READY").touch()
                break
        if "--watch" not in sys.argv:
            break
        sleep(30)
