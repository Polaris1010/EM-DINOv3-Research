"""Assemble, validate and archive the ablation after all eight jobs finish."""
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from run_ablation import ARMS, BASELINE, FRONTIER, HERE, JOINT, MATRIX

FIELDS = ("dice","iou","PQ","SQ","RQ","AP50","AP75","MAE")
DATASETS = (("mb1","ALL","MB-1"),("me2","ALL_10_VOLUME","ME2 10 卷"),
            ("me2","ALL_11_VOLUME","ME2 11 卷"),("me2","ALL_8_SUBSET","ME2 8 子集"),
            ("cem_validation","ALL","CEM-val"),("hq","ALL","HQ-5nm"))
LABEL = {"panoptic":"Head C (Panoptic-DeepLab)","cellpose":"Head D (MultiScale-Cellpose)"}


def completed():
    return [(arm,variant) for arm in ARMS for variant in MATRIX
            if (HERE/variant/"runs"/BASELINE/arm/"DONE.json").is_file()]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    stage = path.with_suffix(".partial")
    with stage.open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,keys)
        writer.writeheader()
        writer.writerows(rows)
    stage.replace(path)


def pick(rows, split, group):
    return next(r for r in rows if r["split"] == split and r["group"] == group)


def baseline_metrics(arm):
    from wave_b_summary import aggregate
    old = JOINT/"results"/(BASELINE+"-"+arm)
    source = csv_rows(old/"summary.csv")
    pick(source,"me2","ALL")["group"] = "ALL_10_VOLUME"
    mapping = {row["id"]:row["me2"] for row in
               read(FRONTIER.parent.parent/"MitoVerse_data/splits/mitoem2.0.json")["volumes"]
               if row["split"] == "test"}
    pyra = "me2-pyra_test01"
    groups = [r for r in source if r["split"] == "me2" and r["group"] in mapping]
    groups.append(pick(csv_rows(old/"pyra_stage/summary.csv"),"me2",pyra))
    mapping[pyra] = "ME2-Pyra"
    assert len(groups) == 11 and sum(int(row["n"]) for row in groups) == 5602
    subsets = [aggregate([r for r in groups if mapping[r["group"]] == name],name)
               for name in sorted(set(mapping.values()))]
    assert len(subsets) == 8
    return source + [groups[-1],aggregate(groups,"ALL_11_VOLUME"), *subsets,aggregate(subsets,"ALL_8_SUBSET")]


def training(arm, variant, run, batch, steps):
    r = read(run/"trained.json")
    assert r["batch"] == batch and r["step"] == steps and r["exposures"] == batch*steps
    p = read(run/"resolved_ablation.json") if variant != "B4_S40k" else {}
    return dict(head=arm,variant=variant,measurement="historical" if not p else "new",
                batch_size=batch,grad_accum=p.get("grad_accum",1),fit_steps=steps,total_samples=batch*steps,
                seconds=r["seconds"],peak_reserved_gib=r["peak_reserved"]/2**30,
                physical_gpu=p.get("physical_gpu",r["gpu"]),host=p.get("host"),lr=r["lr"],
                seed=r["seed"],weights_sha256=r["weights_sha256"])


def fmt(value):
    return "—" if value in ("",None) else f"{float(value):.4f}"


def build_report():
    train_rows, metrics, per_milestone = [], {}, []
    for arm in ARMS:
        metrics[arm,"B4_S40k"] = baseline_metrics(arm)
        train_rows.append(training(arm,"B4_S40k",JOINT/"runs"/BASELINE/arm,4,40000))
        for variant,(batch,steps) in MATRIX.items():
            run = HERE/variant/"runs"/BASELINE/arm
            train_rows.append(training(arm,variant,run,batch,steps))
            metrics[arm,variant] = csv_rows(run/"metrics.csv")
            per_milestone.extend(dict(row,head=arm,variant=variant) for row in csv_rows(run/"cem_milestones.csv"))
    selection = ("B4_S40k","B8_S40k","B4_S80k","B8_S80k","B16_S40k")
    timeline = []
    for (arm,variant), rows in metrics.items():
        timeline.extend(dict(row,head=arm,variant=variant,stage="final") for row in rows)
    timeline.extend(dict(row,stage="checkpoint_40000") for row in per_milestone
                    if MATRIX[row["variant"]][1] == 80000 and row["checkpoint_steps"] == "40000")
    write_csv(HERE/"ablation_batch_steps_all_metrics.csv",timeline)
    write_csv(HERE/"ablation_batch_steps_training.csv",train_rows)
    report = [
        "# 实际基线为 Batch 4 × 40,000 updates，共 160,000 样本",
        "",
        "历史基线源自 f8fc49c。Head C/D 均冻结同一 Clean-C0 100k 骨干。"
        "CEM/ME2 采样各占一半，两个流按绝对索引生成并在所有组间共享。"
        "AdamW、学习率、warmup 与增强沿用原配置。Cosine 随各自的预算展开。",
        "",
    ]
    for arm in ARMS:
        report += [f"## {LABEL[arm]}","",
                   "| 训练组 | 评测集 | Dice | IoU | PQ | SQ | RQ | AP50 | AP75 | MAE | HQ 方孔数 |",
                   "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for variant in selection:
            for split, group, name in DATASETS:
                row = pick(metrics[arm,variant],split,group)
                cells = [fmt(row.get(k)) for k in FIELDS]+[str(row.get("square_holes") or "—")]
                report.append("| "+" | ".join([variant,name,*cells])+" |")
        report += ["", "### 等样本量比较", "",
                   "| 总样本 | 对照（左减右） | MB-1 ΔDice | MB-1 ΔPQ | ME2 10 卷 ΔPQ | ME2 11 卷 ΔPQ | ME2 8 子集 ΔPQ | CEM-val ΔPQ |",
                   "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for samples, left, right in ((320000,"B8_S40k","B4_S80k"),(640000,"B16_S40k","B8_S80k")):
            deltas = [float(pick(metrics[arm,left],split,group)[k])-float(pick(metrics[arm,right],split,group)[k])
                      for split,group,k in (("mb1","ALL","dice"),("mb1","ALL","PQ"),("me2","ALL_10_VOLUME","PQ"),
                                            ("me2","ALL_11_VOLUME","PQ"),("me2","ALL_8_SUBSET","PQ"),
                                            ("cem_validation","ALL","PQ"))]
            report.append("| "+" | ".join([f"{samples:,}",f"{left} − {right}",*[f"{d:+.4f}" for d in deltas]])+" |")
            a,b = deltas[1:3]
            if a*b < 0:
                conclusion = "MB-1 和 ME2 的选择方向不同"
            elif a > 0 and b > 0:
                conclusion = "较大 batch 的 PQ 在两个基准均更高"
            elif a < 0 and b < 0:
                conclusion = "较多 optimizer updates 的 PQ 在两个基准均更高"
            else:
                conclusion = "至少一项 PQ 持平"
            report.append(f"| {samples:,} | {conclusion} | | | | | | |")
        report += ["","### 80k 训练中的 CEM-val","",
                   "| 训练组 | 更新步数 | Dice | PQ | AP75 | MAE |",
                   "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for row in per_milestone:
            if row["head"] == arm and row["group"] == "ALL" and MATRIX[row["variant"]][1] == 80000:
                report.append("| "+" | ".join([row["variant"],row["checkpoint_steps"],
                                                *[fmt(row[k]) for k in ("dice","PQ","AP75","MAE")]])+" |")
        report.append("")
    report += [
        "## 评测口径", "",
        "MB-1 含 TEM-100。ME2 含 Han 有效区及独立列出的 Pyra。HQ-5nm 记录 20 张视野的方孔。"
        "各 checkpoint 用同一 CEM-val 175 张和 ME2-val 100 层等权锁参。"
        "40k 中点为 80k cosine 日程的中点。CEM-val 是开发指标。",
        "",
        "训练秒数为共卡调度下的实际墙钟时间，独占卡耗时可有差异。",
    ]
    (HERE/"ABLATION_BATCH_STEPS_SUMMARY.md").write_text("\n".join(report)+"\n",encoding="utf-8")


def archive():
    checkout = HERE/"validation_checkout"
    branch = "codex/argon-results-20261122"
    candidates = (JOINT/"publication_checkout",FRONTIER/"archive_repo")
    source = next(path for path in candidates if (path/".git").exists())
    if not (checkout/".git").exists():
        subprocess.run(["git","clone","--no-hardlinks","--branch",branch,str(source),str(checkout)],check=True)
    dest = checkout/"experiments/Clean-CPT-20261123/ablation_batch_steps_20261203"
    dest.mkdir(parents=True,exist_ok=True)
    keep = ("run_ablation.py","ablation_eval.py","summarize_ablation.py","PROTOCOL.md",
            "ABLATION_BATCH_STEPS_SUMMARY.md","ablation_batch_steps_all_metrics.csv","ablation_batch_steps_training.csv")
    for name in keep:
        artifact = HERE/name
        assert artifact.suffix in {".md",".csv",".py"} and 0 < artifact.stat().st_size < 2_000_000
        assert ("/opt/"+"data/") not in artifact.read_text(encoding="utf-8")
        shutil.copyfile(artifact,dest/name)
    subprocess.run([sys.executable,"scripts/validate_repository.py"],cwd=checkout,check=True)


def main():
    with (HERE/"summarize.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        last = None
        while len(done := completed()) < 8:
            if len(done) != last:
                print(f"{len(done)}/8 evaluations complete",flush=True)
                last = len(done)
            time.sleep(120)
        build_report()
        archive()
        (HERE/"ALL_DONE.READY").write_text("8/8 evaluations and repository validation complete\n",encoding="utf-8")
        print("Eight evaluations and repository validation complete",flush=True)


if __name__ == "__main__":
    main()
