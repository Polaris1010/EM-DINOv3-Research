"""Publish incremental R2 evidence, paired statistics, and final validation receipt."""
from collections import defaultdict
import fcntl
import json
import math
from pathlib import Path
import shutil
from statistics import mean,median,stdev
import subprocess
import sys
import time

from scipy.stats import ttest_rel, wilcoxon

from r2_common import HERE, ROOT, FRONTIER, WAVEB, fe, read, read_csv, with_rates
from wave_b_summary import baselines

FIELDS=("dice","iou","PQ","SQ","RQ","AP50","AP75","MAE","sep_rate","ms_per_slice","peak_gib")
SCOPES=(("mb1","ALL"),("me2","ALL_10_VOLUME"),("me2","ALL_11_VOLUME"),("me2","ALL_8_SUBSET"),
        ("cem_validation","ALL"))
SEEDS=(20261014,20261015,20261016)
BASE="A0_HeadD_Base"
FULL="A3_HeadDB_Full_BoundaryVetoRAG"
HIST=WAVEB/"runs/joint/Exp3A_HeadDB_BoundaryFlow"


def atomic_text(path,lines):
    stage=path.with_suffix(".pending")
    stage.write_text("\n".join(lines)+"\n",encoding="utf-8")
    stage.replace(path)


def save(name,rows):
    if rows:
        fe.write_csv(HERE/name,rows)


def fmt(x):
    if x in (None,""):
        return "—"
    x=float(x)
    return f"{x:.4f}" if math.isfinite(x) else "—"


def row_table(rows, fields=FIELDS):
    out=["| 模型 | 评测 | "+" | ".join(fields)+" |",
         "| --- | --- | "+" | ".join(["---:"]*len(fields))+" |"]
    for r in rows:
        out.append("| "+" | ".join([str(r["model"]),r["split"]+"/"+r["group"],*[fmt(r.get(k)) for k in fields]])+" |")
    return out


def main_rows(rows):
    return [r for r in rows if (r["split"],r["group"]) in SCOPES]


def tag(path, model, source, **extra):
    if not path.exists():
        return []
    return [dict(with_rates(row),model=model,source=source,**extra) for row in read_csv(path)]


def step_a(base):
    groups={
        BASE:[dict(with_rates(x),model=BASE,source="f8fc49c") for x in base["Joint Clean-C0 / Head D (f8fc49c)"]],
        FULL:tag(HIST/"metrics.csv",FULL,"Wave B"),
    }
    for x in (HERE/"step_a").glob("*/*/metrics.csv"):
        groups[x.parent.name]=tag(x,x.parent.name,"R2 locked zero-fit")
    sequence=(BASE,"A1_HeadD_MinAreaOnly","A2_HeadDB_NoRAG",FULL)
    ordered=[t for t in (*sequence,"A2b_HeadDB_NoRAG_Exp3AFlowLock") if t in groups]
    rows=[x for t in ordered for x in groups[t]]
    save("step_a_exp3a_decoupling.csv",rows)
    header=["# Step A 面积过滤、BoundaryFlow 与 RAG","","跨组条件使用历史模型和验证锁参。"
            "A1/A2 使用相同的 foreground/flow 参数与 Exp3A 最小面积阈值。"
            "如历史 A3 的 forecast/flow 锁参也发生变化，A2b 使用 A3 基础三元组供纯 RAG 对照。",""]
    header+=row_table(main_rows(rows))
    header+=["","| 左组 | 右组 | 评测 | ΔPQ | ΔAP75 | ΔMAE |",
             "| --- | --- | --- | ---: | ---: | ---: |"]
    edges=list(zip(sequence[1:],sequence))
    edges.append((FULL,sequence[0]))
    if "A2b_HeadDB_NoRAG_Exp3AFlowLock" in groups:
        edges.append((FULL,"A2b_HeadDB_NoRAG_Exp3AFlowLock"))
    for a,b in edges:
        if a not in groups or b not in groups:
            continue
        index={(r["split"],r["group"]):r for r in main_rows(groups[b])}
        for r in main_rows(groups[a]):
            key=r["split"],r["group"]
            old=index[key]
            vals=[float(r[k])-float(old[k]) for k in ("PQ","AP75","MAE")]
            header.append(f"| {a} | {b} | {'/'.join(key)} | {vals[0]:+.4f} | {vals[1]:+.4f} | {vals[2]:+.4f} |")
    atomic_text(HERE/"STEP_A_EXP3A_DECOUPLING.md",header)
    return rows, all(t in groups for t in sequence)


def step_b(base):
    rows=tag(HIST/"metrics.csv","C0_Frozen_HeadDB","Wave B",decoder_seed=SEEDS[0],domain="joint")
    rows+=tag(WAVEB/"runs/cem/Exp3A_HeadDB_BoundaryFlow/metrics.csv","CEMOnly_C0_HeadDB","Wave B",
              decoder_seed=SEEDS[0],domain="cem")
    for path in sorted((HERE/"step_b").glob("*/metrics.csv")):
        a,b,domain,s=path.parent.name.split("_")
        name=f"CEMOnly_{a}_HeadDB" if domain=="cem" else f"{a}_{b}_HeadDB"
        rows.extend(tag(path,name,"R2",decoder_seed=int(s.removeprefix("seed")),domain=domain))
    save("step_b_3seed_and_cemonly.csv",rows)
    joint=[r for r in rows if r["domain"]=="joint"]
    j=defaultdict(dict)
    for r in main_rows(joint):
        j[r["model"],r["split"],r["group"]][r["decoder_seed"]]=r
    header=["# Step B BoundaryFlow 三 decoder seed 与 CEM-only","",
            "联合模型共用验证锁参、CEM/ME2 监督流、预算与训练裁剪。"
            "CEM-only 模型沿用只看 CEM-val 的锁参。三 seed 只重复下游优化。","",
            "| 方法 | 数据集 | n seeds | Dice | PQ | AP75 | MAE |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for (name,split,group),values in sorted(j.items()):
        rr=[]
        for k in ("dice","PQ","AP75","MAE"):
            numbers=[float(r[k]) for r in values.values()]
            rr.append(f"{mean(numbers):.4f} ± {stdev(numbers):.4f}" if len(numbers)>1 else f"{numbers[0]:.4f}")
        header.append("| "+" | ".join([name,split+"/"+group,str(len(values)),*rr])+" |")
    comparisons=(
        ("C1_Frozen_HeadDB","C0_Frozen_HeadDB"),("C1_LoRA4_HeadDB","C0_LoRA4_HeadDB"),
        ("C0_LoRA4_HeadDB","C0_Frozen_HeadDB"),("C1_LoRA4_HeadDB","C1_Frozen_HeadDB"),
    )
    header+=["","### 配对差值与双侧检验","",
             "| 左组减右组 | 数据集 | 指标 | 平均 Δ | paired t p | Wilcoxon p |",
             "| --- | --- | --- | ---: | ---: | ---: |"]
    stats=[]
    for a,b in comparisons:
        for split,scope in SCOPES:
            l,r=j[a,split,scope],j[b,split,scope]
            if not all(k in l and k in r for k in SEEDS):
                continue
            for metric in ("dice","PQ","AP75","MAE"):
                x,y=[[float(d[k][metric]) for k in SEEDS] for d in (l,r)]
                dx=[v-w for v,w in zip(x,y)]
                pt=ttest_rel(x,y).pvalue if stdev(dx)>0 else (1. if dx[0]==0 else None)
                pw=wilcoxon(dx,method="exact",alternative="two-sided").pvalue if any(dx) else 1.
                stats.append(dict(left=a,right=b,split=split,group=scope,metric=metric,mean_delta=mean(dx),
                                  seed_deltas=dx,paired_t_p=pt,wilcoxon_p=pw,n=3))
                header.append(f"| {a} − {b} | {split}/{scope} | {metric} | {mean(dx):+.4f} | {fmt(pt)} | {fmt(pw)} |")
    save("step_b_paired_statistics.csv",stats)
    header+=["","精确双侧 Wilcoxon 在三个有效 seed 对下的最小 p 值为 0.25。"
             "配对 t 检验依赖差值分布假设。所有 p 值均为未校正的探索性结果。","",
             "### CEM-only 及外部参照",""]
    cem=[r for r in rows if r["domain"]=="cem"]
    ref=[]
    for name,candidate in (("CEM-only Clean-C0 / Head D","wave-cleanc0-cellpose"),
                           ("CEM-only Clean-C1 / Head D","wave-cleanc1-cellpose")):
        values=tag(FRONTIER/"results"/candidate/"summary.csv",name,"Wave 1")
        for v in values:
            if v["split"]=="me2" and v["group"]=="ALL":
                v["group"]="ALL_10_VOLUME"
        ref.extend(values)
    ref.extend(dict(with_rates(r),model="μSAM2 APG",source="Frontier") for r in base["μSAM2 APG"])
    header+=row_table(main_rows(cem+ref))
    atomic_text(HERE/"STEP_B_3SEED_AND_CEMONLY.md",header)
    return rows+ref,len({(r["model"],r["decoder_seed"]) for r in joint})==12 and len({r["model"] for r in cem})==2


def diagnostics():
    out=["| 模型 | 组别 | 实例数 | 面积 px P25 / P50 / P75 | SNR P50 | 灰度对比 P50 | 实例平均前景概率 P50 |",
         "| --- | --- | ---: | --- | ---: | ---: | ---: |"]
    for arm in ("headD","headDB"):
        path=HERE/"step_a"/arm/"salivary_instances.csv"
        if not path.exists():
            continue
        import numpy as np
        rows=read_csv(path)
        for fail in ("True","False"):
            selected=[x for x in rows if x["missed"]==fail]
            if not selected:
                continue
            size=np.percentile([int(x["area_px"]) for x in selected],[25,50,75])
            stats=[]
            for k in ("snr","gray_contrast","probability_mean"):
                a=[float(r[k]) for r in selected if r[k]]
                stats.append(fmt(median(a)) if a else "—")
            out.append(f"| {arm} | {'漏检' if fail=='True' else '已检出'} ({len(selected)/len(rows):.1%}) | {len(selected)} | "
                       +" / ".join(f"{q:.0f}" for q in size)+" | "+" | ".join(stats)+" |")
    return out


def step_d(a,b):
    base=ROOT/"clean_cpt_20261123/pyra_full_benchmark_20261130"
    rows=[]
    for name in ("nnunet-cc","nnunet-watershed"):
        rows+=tag(FRONTIER/"results"/name/"summary.csv",name,"Frontier")
    for endpoint in ("mitoem2_with_pyra_per_seed.csv","pyra_test_by_seed.csv"):
        choices=(base/"single_host_recovery"/endpoint,base/endpoint)
        file=next((p for p in choices if p.exists()),None)
        if file:
            for r in read_csv(file):
                values={k:r.get(k,r.get(k.capitalize())) for k in FIELDS}
                values["sep_rate"]=float(r["separated_pairs"])/float(r["touching_pairs"]) if float(r.get("touching_pairs") or 0) else None
                group={"8-subset macro":"ALL_8_SUBSET","11-volume macro":"ALL_11_VOLUME"}.get(
                    r.get("aggregation"),r.get("volume"))
                rows.append(dict(model=r["model"]+" / "+r["head"],decoder_seed=r["seed"],source="Pyra backfill",
                                 split="me2",group=group,n=r.get("n",5602 if "macro" in r.get("aggregation","") else 500),**values))
    if not any(r["source"]=="Pyra backfill" for r in rows):
        raise FileNotFoundError("18-readout Pyra per-seed report not found")
    save("MASTER_TABLE_2D_20261203.csv",rows+a+b)
    lines=["# Step D 统一 2D 主表","","明细表保留来源、模型、seed、卷和汇总范围。"
           "ME2 十卷和含 Pyra 的十一卷与八子集分别列出。来源未提供的指标留空。",""]
    view=[dict(r,group="ALL_10_VOLUME" if r["split"]=="me2" and r["group"]=="ALL" else r["group"])
          for r in rows if str(r["model"]).startswith("nnunet")]
    lines+=row_table(main_rows(view),("dice","PQ","AP75","MAE"))
    lines+=["","### Salivary gland 漏检诊断","",
            "沿用语义阈值 0.5。实例 Recall < 10% 为漏检，灰度 SNR 为实例与 3–8 px 背景环均值差除以背景标准差。",""]
    lines+=diagnostics()
    atomic_text(HERE/"STEP_D_MASTER_TABLE_2D.md",lines)


def archive():
    checkout=HERE/"validation_checkout"
    if not (checkout/".git").exists():
        base=FRONTIER/"joint_cem_me2_20261202/publication_checkout"
        subprocess.run(["git","clone","--no-hardlinks","--branch","codex/argon-results-20261122",str(base),str(checkout)],check=True)
    dest=checkout/HERE.relative_to(ROOT)
    dest.mkdir(parents=True,exist_ok=True)
    for f in [*HERE.glob("*.py"),*HERE.glob("*.csv"),*HERE.glob("*.md")]:
        assert 0<f.stat().st_size<2_000_000 and ("/opt/"+"data/") not in f.read_text(encoding="utf-8")
        shutil.copyfile(f,dest/f.name)
    subprocess.run([sys.executable,"scripts/validate_repository.py"],cwd=checkout,check=True)


def main():
    lock=(HERE/"summary.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    watch="--watch" in sys.argv
    while True:
        originals=dict(baselines())
        a,ready_a=step_a(originals)
        b,ready_b=step_b(originals)
        try:
            step_d(a,b)
            ready_d=True
        except FileNotFoundError as e:
            print(str(e),flush=True)
            ready_d=False
        d1=(HERE/"D1_DONE.READY").exists() and read(HERE/"overlap_sampling.json").get("overlap_version")==2
        final=ready_a and ready_b and ready_d and d1
        summary=["# R2 Survival Phase 1","",f"- Step A 完成 {ready_a}",f"- Step B 完成 {ready_b}",
                 f"- D1 图像暴露审计完成 {d1}",f"- D2/D3 主表可用 {ready_d}","",
                 "所有新训练使用 B4_S40k。测试保持 2D，模型和后处理按配置锁定。","",
                 "[Step A](STEP_A_EXP3A_DECOUPLING.md) · [Step B](STEP_B_3SEED_AND_CEMONLY.md)"]
        if d1:
            summary.append("[D1 审计](ME2_SSL_OVERLAP_AUDIT.md)")
        if ready_d:
            summary.append("[D2/D3 主表](STEP_D_MASTER_TABLE_2D.md)")
        atomic_text(HERE/"R2_SURVIVAL_PHASE1_SUMMARY.md",summary)
        print("phase readiness",ready_a,ready_b,d1,ready_d,flush=True)
        if final:
            archive()
            (HERE/"ALL_DONE.READY").touch()
            break
        if not watch:
            break
        time.sleep(180)


if __name__=="__main__":
    main()
