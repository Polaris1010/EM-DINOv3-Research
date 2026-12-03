"""Assemble the Wave B tables and choose the two mechanisms for CEM-only."""
import argparse
import csv
import json
import os
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
FRONTIER = Path(os.environ.get("WAVEB_FRONTIER", HERE.parents[3]))
ARMS = (
    "Exp2B_RoPE512_HeadD", "Exp2C_DualFOV_HeadD", "Exp3A_HeadDB_BoundaryFlow",
    "Exp3B_HeadE_FlowMetricRAG", "Exp4A_LoRA_Top4_HeadD_C0",
    "Exp4A_LoRA_Top4_HeadD_C1", "Exp4B_Context2p5D_HeadD",
)
COUNTS = ("touching_pairs", "separated_pairs", "square_holes")
PRIMARY = ("dice", "iou", "PQ", "SQ", "RQ", "AP50", "AP75", "MAE", "sep_rate",
           "ms_per_slice", "peak_gib", "square_holes")
TOTALS = ("ALL", "ALL_10_VOLUME", "ALL_11_VOLUME", "ALL_8_SUBSET", "all")


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    stage = path.with_suffix(".tmp")
    with stage.open("w", newline="") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(rows)
    stage.replace(path)


def publish_json(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(path)


def aggregate(rows, name):
    assert rows
    result = dict(split=rows[0]["split"], group=name, n=sum(int(r["n"]) for r in rows))
    for key in rows[0]:
        if key in result:
            continue
        vals = [float(r[key]) for r in rows if r.get(key) not in ("", None)]
        if not vals:
            continue
        if key in COUNTS:
            result[key] = int(sum(vals))
        elif key == "peak_gib":
            result[key] = max(vals)
        elif key == "ms_per_slice":
            result[key] = sum(float(r[key])*int(r["n"]) for r in rows if r.get(key) not in ("",None))/result["n"]
        else:
            result[key] = mean(vals)
    return result


def with_rates(row):
    if row.get("touching_pairs") not in (None, ""):
        count = float(row["touching_pairs"])
        return row | {"sep_rate": float(row["separated_pairs"])/count if count else None}
    return row


def pick(rows, split, group):
    return next(x for x in rows if x["split"] == split and x["group"] == group)


def baselines():
    root = FRONTIER/"joint_cem_me2_20261202/results"
    mapping = {}
    with (FRONTIER.parent.parent/"MitoVerse_data/splits/mitoem2.0.json").open() as f:
        for row in json.load(f)["volumes"]:
            if row["split"] == "test":
                mapping[row["id"]] = row["me2"]
    mapping["me2-pyra_test01"] = "ME2-Pyra"
    specs = (
        ("Joint Clean-C0 / Head D (f8fc49c)", root/"Clean-C0_100k-cellpose", "pyra_stage"),
        ("Joint Clean-C1 / Head D (f8fc49c)", root/"Clean-C1_100k-cellpose", "pyra_stage"),
        ("μSAM2 APG", FRONTIER/"results/microsam2-apg", FRONTIER/"pyra_backfill_20261202/runs/microsam2-apg"),
        ("CEM-only Clean-C0 / Head D", FRONTIER/"results/wave-cleanc0-cellpose", None),
    )
    result = []
    for name, directory, pyra in specs:
        rows = read_csv(directory/"summary.csv")
        pick(rows, "me2", "ALL")["group"]="ALL_10_VOLUME"
        if pyra is not None:
            volumes = [r for r in rows if r["split"] == "me2" and r["group"] in mapping]
            file = directory/pyra if isinstance(pyra,str) else pyra
            volumes.append(pick(read_csv(file/"summary.csv"),"me2","me2-pyra_test01"))
            assert len(volumes) == 11 and sum(int(r["n"]) for r in volumes) == 5602
            subsets = [aggregate([r for r in volumes if mapping[r["group"]] == group], group)
                       for group in sorted(set(mapping.values()))]
            rows.extend([volumes[-1], aggregate(volumes,"ALL_11_VOLUME"), *subsets, aggregate(subsets,"ALL_8_SUBSET")])
        result.append((name,rows))
    return result


def complete(domain, arms):
    result = []
    for arm in arms:
        d = HERE/"runs"/domain/arm
        if (d/"DONE.json").is_file():
            result.append((arm, read_csv(d/"metrics.csv")))
    return result


def rank(primary):
    scored = []
    for arm, rows in primary:
        a, b = pick(rows, "mb1", "ALL"), pick(rows, "me2", "ALL_10_VOLUME")
        scored.append(dict(arm=arm, mechanism="Exp4A" if arm.startswith("Exp4A") else arm,
                           macro_pq=.5*(float(a["PQ"])+float(b["PQ"])),
                           macro_ap75=.5*(float(a["AP75"])+float(b["AP75"]))))
    ranking = sorted(scored, key=lambda r:(-r["macro_pq"], -r["macro_ap75"], r["arm"]))
    top = list({k:next(r for r in ranking if r["mechanism"] == k)
                for k in dict.fromkeys(r["mechanism"] for r in ranking)}.values())[:2]
    return ranking, top


def number(row, key):
    value = row.get(key)
    return "—" if value in ("",None) else f"{float(value):.4f}"


def finalize():
    primary = complete("joint", ARMS)
    if len(primary) != len(ARMS):
        print(f"Joint results {len(primary)}/{len(ARMS)}", flush=True)
        return False
    ranking, winners = rank(primary)
    publish_json(HERE/"CEM_ONLY_SELECTION.json", {"ranked":ranking, "selected":[r["arm"] for r in winners],
                                                  "score":"equal weight MB-1 seven group PQ and ME2 10-volume PQ; AP75 tie-break"})
    names = [r["arm"] for r in winners]
    followups = complete("cem", names)
    base = baselines()
    frozen_rag = complete("joint", ["Joint_C0_FrozenDINO_RAG"])
    base.extend(frozen_rag)
    data = [(domain, name, rows) for domain, pairs in (("reference",base),("joint",primary),("cem",followups))
            for name, rows in pairs]
    details = [with_rates(row) | {"arm":name, "protocol":domain}
               for domain, name, rows in data for row in rows]
    write_csv(HERE/"waveB_all_metrics.csv", details)
    reference = dict(base)["Joint Clean-C0 / Head D (f8fc49c)"]
    report = [
        "# Wave B mechanism comparison", "",
        f"Joint runs complete {len(primary)}/{len(ARMS)}. CEM-only runs complete {len(followups)}/{len(names)}.",
        "",
        "The joint runs use decoder seed 20261014, 40,000 optimizer updates and an effective batch of four. "
        "MB-1 uses seven equal-weight groups. ME2 includes 10-volume, 11-volume, and eight-subset averages. "
        "HQ-5nm has 20 unlabelled FOVs. The CSV includes per-group and per-volume rows and efficiency measurements.",
        "",
        "| Protocol | Model | Dataset | Dice | IoU | PQ | SQ | RQ | AP50 | AP75 | MAE | Sep rate | ms/slice | Peak GiB | Square holes |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for domain,name,rows in data:
        for row in rows:
            if row["group"] in TOTALS:
                report.append("| " + " | ".join([domain, name, row["split"]+" "+row["group"]]+
                                                [number(with_rates(row), k) for k in PRIMARY])+" |")
    report.extend(["", "## Paired protocol deltas against Joint Clean-C0 / Head D", "",
                   "| Run | Reference | MB-1 ΔPQ | ME2 10-volume ΔPQ | MB-1 ΔAP75 | ME2 ΔAP75 | ME2 Δsep rate |",
                   "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for arm, rows in primary:
        corresponding = dict(base)["Joint Clean-C1 / Head D (f8fc49c)"] if arm.endswith("_C1") else reference
        values = []
        for split,group,metric in (("mb1","ALL","PQ"),("me2","ALL_10_VOLUME","PQ"),("mb1","ALL","AP75"),
                                   ("me2","ALL_10_VOLUME","AP75"),("me2","ALL_10_VOLUME","sep_rate")):
            r,b = (with_rates(pick(s,split,group)).get(metric) for s in (rows,corresponding))
            values.append("—" if r is None or b is None else f"{float(r)-float(b):+.4f}")
        report.append("| " + " | ".join([arm, "Joint C1/D" if arm.endswith("_C1") else "Joint C0/D", *values])+" |")
    report.extend(["", "## Mechanism readout", ""])
    for arm, rows in primary:
        corresponding = dict(base)["Joint Clean-C1 / Head D (f8fc49c)"] if arm.endswith("_C1") else reference
        m, e = (float(pick(rows,*s)["PQ"]) - float(pick(corresponding,*s)["PQ"])
                for s in (("mb1","ALL"),("me2","ALL_10_VOLUME")))
        clause = ("PQ increased in both benchmarks." if min(m,e)>0 else
                  "PQ decreased in both benchmarks." if max(m,e)<0 else
                  "The benchmark changes diverged or were tied.")
        report.append(f"- {arm} changed MB-1 PQ by {m:+.4f} and ME2 PQ by {e:+.4f}. {clause}")
    if frozen_rag:
        metric = dict(primary)["Exp3B_HeadE_FlowMetricRAG"]
        raw = frozen_rag[0][1]
        deltas = [float(pick(metric,*group)["PQ"])-float(pick(raw,*group)["PQ"])
                  for group in (("mb1","ALL"),("me2","ALL_10_VOLUME"))]
        report.append(f"- Exp3B minus the matched frozen-feature RAG yielded {deltas[0]:+.4f} MB-1 "
                      f"PQ and {deltas[1]:+.4f} ME2 PQ.")
    for arm, rows in followups:
        old = dict(base)["CEM-only Clean-C0 / Head D"]
        deltas = [float(pick(rows,*group)["PQ"])-float(pick(old,*group)["PQ"])
                  for group in (("mb1","ALL"),("me2","ALL_10_VOLUME"))]
        report.append(f"- CEM-only {arm} changed MB-1 PQ by {deltas[0]:+.4f} and ME2 PQ by {deltas[1]:+.4f} "
                      "relative to the CEM-only reference.")
    report.extend(["", "The top two are selected by equal-weight MB-1 and ME2 ten-volume PQ, with AP75 as a tie-breaker. "
                   "At most one LoRA initialization can represent Exp4A. This is an exploratory choice using the "
                   "reported benchmarks. CEM-only confirms label-source transfer on those same benchmarks. "
                   "The ME2 image exposure of the original Clean-CPT backbones follows their documented manifest.",
                   "", "The matched Joint_C0_FrozenDINO_RAG run reuses the original joint Head D weights with "
                   "the same RAG topology and a fixed 64-dimensional projection of frozen final-layer tokens. "
                   "It is a new control. Exp3A adds boundary supervision and a boundary veto; Exp3B learns "
                   "a 32-dimensional instance embedding along with its flow head.",
                   "", "The 512 arm sees four times as many input pixels per draw and changes the inference window. "
                   "Its comparison holds the sample centers and updates fixed. LoRA includes the adapted variant "
                   "of both initial backbones. The 2.5D arm uses adjacent z planes where native volumes permit."])
    file = HERE/"WAVEB_COMPARISON_SUMMARY.md"
    stage = file.with_suffix(".tmp")
    stage.write_text("\n".join(report)+"\n", encoding="utf-8")
    stage.replace(file)
    if len(followups) == len(names) and len(frozen_rag) == 1:
        publish_json(HERE/"DONE.json", {"joint":len(primary), "cem":len(followups), "selected":names})
        return True
    return False


if __name__ == "__main__":
    finalize()
