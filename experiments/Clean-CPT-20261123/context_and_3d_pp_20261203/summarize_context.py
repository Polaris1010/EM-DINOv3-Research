"""Volume-level, held-out aggregate, and native-3D reporting."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys
import time

from schedule import HERE,TASKS

FRONTIER=HERE.parents[2]
WAVEB=HERE.parent/"instance_topology_20261203/waveB_mechanisms"
sys.path.insert(0,str(WAVEB))
from wave_b_summary import baselines

METRICS=("dice","iou","PQ","SQ","RQ","AP50","AP75","MAE","sep_rate")
ORDER=("PP0_Base2D","PP1_ZSmooth","PP2_Ortho_iso","PP2_Ortho_all","PP3_3DLink_Backfill","PP4_ContextProp")
VOLUMES=("jrc_mus-kidney","muller21_low_c3","salivary_gland","jiang25_vol0")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csvread(path):
    with path.open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def csvwrite(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    pending=path.with_suffix(".pending")
    with pending.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fields)
        w.writeheader()
        w.writerows(rows)
    pending.replace(path)


def packed(run,record):
    groups=defaultdict(list)
    for row in record["slices"]:
        groups[row["variant"]].append(row)
    from volumes import SPACING_REFERENCES
    evidence=SPACING_REFERENCES.get(record["volume"])
    if evidence and "PP2_Ortho_all" in groups and record["details"].get("spacing_zyx") is None:
        groups["PP2_Ortho_iso"]=groups["PP2_Ortho_all"]
        record["details"].update(spacing_zyx=evidence[0],iso_enabled=True,spacing_source=evidence[1])
    core={k:record[k] for k in ("split","group","volume")}
    for method,rows in groups.items():
        m={k:mean(float(r[k]) for r in rows) for k in METRICS if k!="sep_rate"}
        touching=sum(r["touching_pairs"] for r in rows)
        separated=sum(r["separated_pairs"] for r in rows)
        yield dict(run=run,variant=method,n=len(rows),**core,**m,seq_spacing=record["details"].get("spacing_zyx"),
                   iso_enabled=record["details"].get("iso_enabled"),spacing_source=record["details"].get("spacing_source"),
                   touching_pairs=touching,
                   separated_pairs=separated,sep_rate=separated/touching if touching else None,
                   gt_support_frames=record["details"].get("gt_support_frames",{}).get(method))


def macro(rows,group):
    metrics={}
    for k in METRICS:
        values=[float(r[k]) for r in rows if r.get(k) not in (None,"")]
        if values:
            metrics[k]=mean(values)
    for k in ("touching_pairs","separated_pairs"):
        metrics[k]=sum(int(r.get(k) or 0) for r in rows)
    return dict(run=rows[0]["run"],variant=rows[0]["variant"],split=rows[0]["split"],group=group,
                volume=group,n=sum(int(r["n"]) for r in rows),**metrics)


def expand(rows):
    runs=defaultdict(list)
    for r in rows:
        runs[r["run"],r["variant"],r["split"]].append(r)
    total=[]
    for (_,_,split),group in runs.items():
        if split=="mb1":
            if len(group)==6:
                total.append(macro(group,"MB1_6_VOLUMES"))
        elif split=="me2":
            ten=[r for r in group if "pyra" not in r["volume"].casefold()]
            if len(ten)==10:
                total.append(macro(ten,"ME2_10_VOLUMES"))
            if len(group)==11:
                total.append(macro(group,"ME2_11_VOLUMES"))
                subsets=defaultdict(list)
                for r in group:
                    subsets[r["group"]].append(r)
                assert len(subsets)==8
                per=[macro(m,k) for k,m in subsets.items()]
                total.extend([*per,macro(per,"ME2_8_SUBSETS")])
    return total


def references():
    out=[]
    for name,rows in baselines():
        if name.startswith("Joint Clean-C1") or name.startswith("CEM-only"):
            continue
        out+= [dict(r,run=name,variant="archived",volume=r["group"]) for r in rows
               if r["split"] in ("mb1","me2")]
        mb=[r for r in out if r["run"]==name and r["split"]=="mb1" and r["group"] not in ("TEM-100","ALL")]
        assert len(mb)==6
        out.append(macro(mb,"MB1_6_VOLUMES"))
    for regime in ("joint","cem"):
        for arm in ("panoptic","cellpose"):
            path=(FRONTIER/"joint_cem_me2_20261202/results"/("Clean-C0_100k-"+arm) if regime=="joint" else
                  FRONTIER/"results"/("wave-cleanc0-"+arm))
            tem=next(r for r in csvread(path/"summary.csv") if r["split"]=="mb1" and r["group"]=="TEM-100")
            out.append(dict(tem,run=f"pp-{regime}-Clean-C0_100k-{arm}",variant="PP0_TEM100_2D",volume="TEM-100"))
    for ident,path in (
        ("History_Exp4B_CleanC0",WAVEB/"runs/joint/Exp4B_Context2p5D_HeadD/metrics.csv"),
        ("History_Exp4B_CleanC1",HERE/"historical_reproduction/runs/joint/History_Exp4B_CleanC1/metrics.csv"),
    ):
        if path.exists():
            rows=[dict(r,run=ident,variant="2.5D",volume=r["group"]) for r in csvread(path/"metrics.csv" if path.is_dir() else path)
                  if r["split"] in ("mb1","me2")]
            out.extend(rows)
            out.append(macro([r for r in rows if r["split"]=="mb1" and r["group"] not in ("TEM-100","ALL")],
                             "MB1_6_VOLUMES"))
    return out


def fmt(v):
    return "—" if v in (None,"") else f"{float(v):.4f}"


def table(rows,native=False):
    fields=("Dice3D","PQ3D","AP50_3D","AP75_3D","MAE3D") if native else METRICS
    line=["| 实验 | 档位 | 分组 / 卷 | "+" | ".join(fields)+" |",
          "| --- | --- | --- | "+" | ".join(["---:"]*len(fields))+" |"]
    for r in rows:
        name=r.get("volume",r["group"])
        line.append("| "+" | ".join([r["run"],r["variant"],name,*[fmt(r.get(k)) for k in fields]])+" |")
    return line


def summarize():
    rows,raw=[],[]
    complete=0
    for directory in sorted((HERE/"runs").glob("*")):
        complete+=int((directory/"DONE.json").exists())
        for p in sorted((directory/"volumes").glob("*.json")):
            v=read(p)
            rows.extend(packed(directory.name,v))
            raw.extend(dict(x,run=directory.name,volume=v["volume"],group=v["group"],split=v["split"],
                            **v["details"]) for x in v["native_3d"])
    totals=expand(rows)
    ref=references()
    csvwrite(HERE/"context_and_3d_pp_all_metrics.csv",rows+totals+ref)
    if raw:
        csvwrite(HERE/"metrics_3d_volume_level.csv",raw)
    status=f"原生体积评测已完成 {complete}/8 个 worker。训练复现单独计。"
    text=["# DINOv3 Context 与 3D 后处理","","## 当前状态","",status,"",
          "仓库和本地历史引用中定位到 Wave B Exp4B 的可训练 2.5D Context。复用已有 Clean-C0 结果。"
          "Clean-C1 使用相同上下文结构、联合训练划分和预算独立复现。"
          "Mask2Former 和 UPerNet 未找到现成的 EM Context 权重。",
          "",
          "Meta 传播保留归一化末层特征、半径 12 圆形邻域、Top-5 带并列、温度 0.2 和首标签切片常驻。"
          "GT 提示组保留最近 7 层，提示层排除在评分外，输出二值概率与其 8 连通域实例。"
          "与 Head D 自举分开报告。首层无历史预测时，自举等于当前头预测。",
          "",
          "PP1 对前景及轴向位移做 0.25/0.50/0.25 加权，保留 Head C 的当前中心热图。"
          "PP2 只融合前景概率，实例生成使用 XY 坐标下的中心和偏移或流场。"
          "明确三轴体素尺寸且最大与最小之比不超过 1.25 的卷进入 iso 组。"
          "PP3 和 PP4 都建立在 PP1 上。PP3 移除单层及尺寸过小的 3D 实例并回填跨层链接 ID。"
          "PP4 用三层预测进行概率传播。正交权重、链接门槛及 alpha 只在 ME2 验证卷确定。",
          "",
          "逐切片 PQ、SQ、RQ 和 AP 使用既有指标实现。3D 使用原生实例 ID，AP 为固定 IoU 下的匹配数除以实例并集。"
          "基准汇总对分组或卷等权；Sep rate 为逐卷分开接触对数除以 GT 接触对数，汇总按组等权。",
          "", "## Context 传播", ""]
    report_groups={"MB1_6_VOLUMES","ME2_10_VOLUMES","ME2_11_VOLUMES","ME2_8_SUBSETS"}
    text+=table([r for r in totals+ref if r["group"] in report_groups and
                 (r["run"].startswith(("context","History")) or r["variant"]=="archived")])
    text+=["","## PP0–PP4", ""]
    text+=table(sorted([r for r in totals+ref if r["run"].startswith("pp-") and
                        r["group"] in report_groups|{"TEM-100"}],key=lambda r:(r["run"],r["group"],r["variant"])))
    text+=["","## 重点卷",""]
    focus=[r for r in rows if r["run"].startswith("pp-") and any(x in r["volume"] for x in VOLUMES)]
    text+=table(focus)
    base={(r["run"],r["volume"]):r for r in focus if r["variant"]=="PP0_Base2D"}
    text+=["","| 实验 | 卷 | PP3−PP0 ΔPQ | PP3−PP0 ΔMAE |","| --- | --- | ---: | ---: |"]
    for r in focus:
        key=r["run"],r["volume"]
        if r["variant"]=="PP3_3DLink_Backfill" and key in base:
            text.append(f"| {key[0]} | {key[1]} | {r['PQ']-base[key]['PQ']:+.4f} | {r['MAE']-base[key]['MAE']:+.4f} |")
    text+=["","## 正交面启用的卷","",
           "| 卷 | 体素间距 Z/Y/X | iso 组启用 |",
           "| --- | --- | --- |"]
    by={r["volume"]:r for r in rows if r["variant"]=="PP2_Ortho_iso"}
    text.extend(f"| {k} | {v.get('seq_spacing') or '未知'} | {bool(v.get('iso_enabled'))} |" for k,v in sorted(by.items()))
    text+=["","## 原生 3D 指标", ""]
    text+=table(raw,True)
    pending=HERE/"CONTEXT_AND_3DPP_SUMMARY.pending"
    pending.write_text("\n".join(text)+"\n",encoding="utf-8")
    pending.replace(HERE/"CONTEXT_AND_3DPP_SUMMARY.md")
    historic=(HERE/"historical_reproduction/runs/joint/History_Exp4B_CleanC1/DONE.json").exists()
    return complete,historic


def archive():
    dest=HERE/"validation_checkout"
    base=FRONTIER/"joint_cem_me2_20261202/publication_checkout"
    if not (dest/".git").exists():
        subprocess.run(["git","clone","--no-hardlinks","--branch","codex/argon-results-20261122",str(base),str(dest)],check=True)
    out=dest/"experiments/Clean-CPT-20261123/context_and_3d_pp_20261203"
    out.mkdir(parents=True,exist_ok=True)
    for path in [*HERE.glob("*.py"),*HERE.glob("*.md"),*HERE.glob("*.csv")]:
        assert 0<path.stat().st_size<2_000_000 and ("/opt/"+"data/") not in path.read_text(encoding="utf-8")
        shutil.copyfile(path,out/path.name)
    subprocess.run([sys.executable,"scripts/validate_repository.py"],cwd=dest,check=True)


if __name__=="__main__":
    once="--watch" not in sys.argv
    while True:
        done=summarize()
        print("finished",done,flush=True)
        if done==(8,True):
            archive()
            (HERE/"ALL_DONE.READY").touch()
            break
        if once:
            break
        time.sleep(180)
