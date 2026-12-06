"""Build the native-volume and slice tables from validated per-volume receipts."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CTX = ROOT/"frontier_baselines_20261202/experiments/Clean-CPT-20261123/context_and_3d_pp_20261203"
METRICS_3D = ("Dice3D","PQ3D","AP50_3D","AP75_3D","MAE3D","seconds_per_volume","peak_gib")
METRICS_2D = ("dice","iou","PQ","SQ","RQ","AP50","AP75","MAE","sep_rate","ms_per_slice")
LABELS = {
    "ais": "官方 μSAM2 3D AIS", "apg": "官方 μSAM2 3D APG",
    "mitonet": "官方 MitoNet-v1 3D", "old_headd": "旧 Joint C0 / Head D + PP3",
    "c0_joint": "Joint C0 Frozen + HeadDB + PP3",
    "c1_cem": "CEM-only C1 + HeadDB + PP3",
    "c1_joint_20261015": "Joint C1 LoRA4 + HeadDB + PP3",
    "c1_joint_20261015_gap1": "Joint C1 LoRA4 + HeadDB + PP3_gap1",
}
GUIDE = {"mb1":(6,2495),"me2":(11,5602),"me2_10":(10,5102),"me2_groups":(8,5602)}
SCOPES = {"mb1":"MB1_6_VOLUMES","me2":"ME2_11_VOLUMES",
          "me2_10":"ME2_10_VOLUMES","me2_groups":"ME2_8_SUBSETS"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def historical(tag):
    directory = CTX/"runs"/tag/"volumes"
    for path in sorted(directory.glob("*.json")):
        r = read(path)
        native = r["native_3d"][0]
        row = {key:r[key] for key in ("volume","split","group")}
        slices = [s for s in r["slices"] if s["variant"]=="PP3_3DLink_Backfill"]
        if slices:
            assert len(slices)==r["n"]
            row |= {key:mean(s[key] for s in slices) for key in METRICS_2D if key in slices[0]}
            n = sum(s["touching_pairs"] for s in slices)
            row["sep_rate"] = sum(s["separated_pairs"] for s in slices)/n if n else None
        yield row | native


def average(records):
    return {key:mean(values) if values else None for key in METRICS_3D + METRICS_2D
            if (values := [r[key] for r in records if r.get(key) is not None]) or any(key in r for r in records)}


def groups(rows):
    for scope, (expected, planes) in GUIDE.items():
        records = [r for r in rows if r["split"] == ("mb1" if scope == "mb1" else "me2")]
        if scope=="me2_10":
            records = [r for r in records if r["group"]!="ME2-Pyra"]
        if sum(r["scored_planes"] for r in records) != planes:
            continue
        if scope=="me2_groups":
            by_group=defaultdict(list)
            for r in records:
                by_group[r["group"]].append(r)
            records = [average(v) for v in by_group.values()]
        assert len(records)==expected, (scope,len(records))
        yield {"scope":SCOPES[scope], "scored_planes":planes, "units":expected, **average(records)}


def render(records, fields):
    lines = ["| 模型 | 汇总范围 | " + " | ".join(fields) + " |",
             "| --- | --- | " + " | ".join(["---:"]*len(fields)) + " |"]
    for row in records:
        name = LABELS.get(row["model"], row["model"])
        values = [f"{row[k]:.4f}" if row.get(k) is not None else "—" for k in fields]
        lines.append("| " + " | ".join([name, row["scope"], *values]) + " |")
    return lines


def main():
    arms=defaultdict(dict)
    for model, tag in (("mitonet","official-official-official-official"),
                       ("old_headd","pp-joint-Clean-C0_100k-cellpose")):
        arms[model].update((r["volume"],r) for r in historical(tag))
    for file in sorted((HERE/"runs").glob("*/receipts/**/*.json")):
        arm=file.relative_to(HERE/"runs").parts[0]
        if file.parent.name=="PP3_gap1":
            arm += "_gap1"
        r=read(file)
        arms[arm][r["volume"]]=r
    per_volume=[]
    aggregate=[]
    for arm, mapping in arms.items():
        rows=list(mapping.values())
        per_volume += [r|{"model":arm,"scope":"volume"} for r in rows]
        aggregate += [row|{"model":arm} for row in groups(rows)]
    full=aggregate+per_volume
    assert full
    fields=list(dict.fromkeys(k for r in full for k in r))
    with (HERE/"final_3d_unification_metrics.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(full)
    coverage=[f"| {label} | {sum(r['split']=='mb1' for r in arms[key].values())}/6 | "
              f"{sum(r['split']=='me2' for r in arms[key].values())}/11 |" for key,label in LABELS.items()]
    lines=["# 原生 3D 统一评测","",
           "原生体积级指标使用现有 VolumeScore。逐切片指标使用原 Context 评分器。"
           "ME2 的 8 子集行先在子集内对卷等权，再对子集等权。TEM-100 单独保留在 2D 基准。",
           "",
           "冠军 seed 20261015 由已归档 CEM-val PQ 选出（0.5797）。"
           "PP3 使用既有 ME2-val 链接参数，gap1 的新增桥接阈值只使用 jiang25_vol2。",
           "Joint 系列使用 ME2-train 标签。CEM-only HeadDB 没有用 ME2 标签做监督适配，"
           "其 PP3 链接继承了 ME2-val 锁参，且已有审计记录 Jurkat、Macrophage 同采集候选。"
           "这些行保留监督和调参暴露差异。",
           "",
           "| 模型 | MB-1 体积 | ME2 体积 |","| --- | ---: | ---: |",*coverage,
           "| nnU-Net v2 原生 3D | 待补 | 待补 |","",
           "## 原生 3D 汇总","",*render(aggregate,METRICS_3D),
           "","## 同步逐切片 2D 汇总","",*render(aggregate,METRICS_2D),
           "","## 重点卷逐切片指标","",
           *render([r|{"scope":r["volume"]} for r in per_volume if any(
                   name in r["volume"] for name in ("mus-kidney","jiang25_vol0"))],METRICS_2D),
           "","## 官方 μSAM2 参数",""]
    for arm in ("ais","apg"):
        records = [read(p) for p in sorted((HERE/"runs"/arm/"work").glob("*/api.json"))]
        if not records:
            continue
        api = records[0]
        lines += [f"- {arm} · μSAM {api['micro_sam_version']}（distribution metadata {api['distribution_version']}）",
                  f"  - `get_predictor_and_segmenter{api['get_predictor_and_segmenter']}`",
                  f"  - `automatic_instance_segmentation{api['automatic_instance_segmentation']}`",
                  f"  - `{api['segmenter']}.generate{api['generate']}`",
                  "  - 两个入口均指定 `ndim=3`。由官方 API 按体积尺寸自动决定 tiling。"
                  "后处理阈值和默认 `mode='sparse'` 均沿用发布实现。"]
        for p in sorted((HERE/"runs"/arm/"work").glob("*/api.json")):
            r=read(p)
            lines += [f"  - {p.parent.name}：tile_shape={r['tile_shape']}，halo={r['halo']}"]
        pilot=HERE/"runs"/arm/"work/hela_cell/resources.json"
        if pilot.exists():
            resources=read(pilot)
            lines.append(f"  - HeLa 试跑 {resources['seconds']:.1f} 秒，峰值显存 {resources['peak']:.2f} GiB。")
    for name in ("apg_me2_approved.json","apg_me2_deferred.json"):
        plan=HERE/name
        if plan.exists():
            lines+=["","APG 范围判定","",read(plan)["reason"]]
    (HERE/"FINAL_3D_UNIFICATION_SUMMARY.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(coverage))


if __name__=="__main__":
    main()
