"""Evaluate all methods with the Wave 1 image lists and metric implementations."""
import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
BASE = OUT.parent
WAVE = BASE / "clean_cpt_20261123/eval_wave1_seed20261014"
HEADS = BASE / "decoder_heads_benchmark_20261123"
CAVITY = BASE / "decoder_cavity_inst_20261123"
PAPER = BASE / "mitonet_paper_20261119"
sys.modules.setdefault("frontier_eval",sys.modules[__name__])
sys.path[:0] = [str(WAVE), str(HEADS), str(CAVITY)]
sys.path.extend(str(PAPER / p) for p in ("deps", "empanada-main"))

from bench_inputs import datasets
import evaluate_new as metrics
import instance_repeat
from summarize import cavity as summarize_cavities


@dataclass
class Case:
    split: str
    group: str
    key: str
    planes: object


def benchmark_cases():
    for split, group, key, planes in datasets():
        if split in ("mb1", "hq"):
            yield Case(split, group, key, planes)
    import zarr
    config = json.loads((BASE.parent / "MitoVerse_data/splits/mitoem2.0.json").read_text())

    def read_planes(row):
        source = zarr.open_group(str(BASE.parent / "MitoVerse_data" / row["zarr"]), mode="r")
        assert source["img"].shape == source["mito"].shape
        if row["id"].startswith("han24"):
            assert "mask" in source
        for z in range(source["img"].shape[0]):
            valid = np.asarray(source["mask"][z]) != 0 if "mask" in source else None
            if valid is None or valid.any():
                yield row["id"], z, np.asarray(source["img"][z]), np.asarray(source["mito"][z]), valid, True

    for row in config["volumes"]:
        if row["split"] == "test":
            yield Case("me2", row["me2"], row["id"], read_planes(row))


# Record SQ/RQ from the same Hungarian matching passed into the official Wave 1
# PQ function. PQ/AP/F1 are still calculated by the unmodified implementation.
_official = instance_repeat.official_metrics
_decomposition = {}


def capture_match():
    ap, f1, pq = _official()

    def capture(**args):
        result = pq(**args)
        values = np.asarray(args["matched_ious"])
        values = values[values >= .5]
        tp = len(values)
        n, m = len(args["gt_matched"]), len(args["pred_matched"])
        fp, fn = len(args["pred_unmatched"])+m-tp, len(args["gt_unmatched"])+n-tp
        sq = float(values.sum() / (tp + 1e-5))
        rq = tp / (tp + .5*(fp+fn)) if tp+fp+fn else 1.
        if not (tp+fp+fn):
            sq = float(result)
        assert np.isclose(sq*rq, result)
        _decomposition.update(SQ=sq, RQ=rq)
        return result

    return ap, f1, capture


instance_repeat.official_metrics = capture_match


def score_plane(foreground, ids, gt, valid):
    foreground = np.asarray(foreground, dtype=bool)
    ids = np.asarray(ids)
    assert ids.shape == foreground.shape and ids.dtype.kind in "uib" and not (ids < 0).any()
    if gt is None:
        return metrics.hq_row(foreground)
    assert foreground.shape == gt.shape
    semantic = metrics.semantic(metrics.confusion(foreground, gt, valid))
    if valid is not None:
        assert valid.shape == gt.shape and valid.any()
        gt, ids, foreground = np.where(valid, gt, 0), np.where(valid, ids, 0), foreground & valid
    cavity, _ = metrics.interior(metrics.gt_maps(gt), foreground)
    result = instance_repeat.score(gt, ids)
    together, separated = metrics.touching(gt, ids)
    return dict(semantic=semantic, cavity=cavity, instances=dict(
        PQ=float(result["PQ"]), SQ=_decomposition["SQ"], RQ=_decomposition["RQ"],
        AP50=float(result["AP_50"]), AP75=float(result["AP_75"]),
        F1_50=float(result["F1_50"]), F1_75=float(result["F1_75"]),
        MAE=int(abs(result["n_gt"]-result["n_pred"])),
        touching_pairs=int(together), separated_pairs=int(separated)))


def jsonl(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle]


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    stage = path.with_suffix(".pending")
    with stage.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)
    stage.replace(path)


def summarize(out, expected=None, totals=None):
    rows = [row for path in sorted((out/"cases").glob("*.jsonl")) for row in jsonl(path)]
    assert len({(r["split"], r["case"], r["z"]) for r in rows}) == len(rows)
    if expected is None:
        expected = {"mb1": (2595, 7), "me2": (5102, 10), "hq": (20, None)}
    totals = totals or {}
    final = []
    for split, (n, groups) in expected.items():
        subset = [r for r in rows if r["split"] == split]
        assert len(subset) == n, (split, len(subset), n)
        grouped = defaultdict(list)
        for r in subset:
            grouped[r["case"] if split=="me2" else r["group"]].append(r)
        if groups is not None:
            assert len(grouped) == groups, (split, list(grouped))
        summary = []
        for name, group in sorted(grouped.items()):
            value = dict(split=split, group=name, n=len(group))
            if split == "hq":
                value.update(hole_ratio=statistics.mean(x["hole_ratio"] for x in group),
                             square_holes=sum(x["square_holes"] for x in group))
            else:
                value.update({k: statistics.mean(v["semantic"][k] for v in group)
                              for k in ("dice","iou")})
                value.update(summarize_cavities(group))
                for k in group[0]["instances"]:
                    function = sum if k.endswith("_pairs") else statistics.mean
                    value[k] = function(v["instances"][k] for v in group)
            value["ms_per_slice"] = statistics.mean(v["ms_per_slice"] for v in group)
            value["peak_gib"] = max(v["peak_gib"] for v in group)
            summary.append(value)
        total = dict(split=split, group=totals.get(split, "ALL"), n=n)
        for k in summary[0]:
            if k in total:
                continue
            values = [r[k] for r in summary if r.get(k) is not None]
            if not values:
                total[k] = None
            elif k.endswith("_pairs") or k == "square_holes":
                total[k] = sum(values)
            elif k == "peak_gib":
                total[k] = max(values)
            elif split == "hq" and k == "hole_ratio" or k == "ms_per_slice":
                total[k] = sum(r[k]*r["n"] for r in summary)/n
            else:
                total[k] = statistics.mean(values)
        final.extend([*summary, total])
    write_csv(out/"summary.csv", final)


def synchronize():
    torch.cuda.synchronize()


@torch.inference_mode()
def evaluate(name, smoke, *, cases=None, shard_dir=None):
    from frontier_models import model
    torch.set_num_threads(2)
    assert torch.cuda.device_count() == 1
    out = OUT/"results"/name
    case_root = out/"cases" if shard_dir is None else shard_dir
    case_root.mkdir(parents=True, exist_ok=True)
    predictor = model(name, out)
    limits = {}
    for case in benchmark_cases() if cases is None else cases:
        dest = case_root/f"{case.split}__{case.key}.jsonl"
        if dest.exists() and not smoke:
            continue
        planes = case.planes
        is_volume = hasattr(predictor, "volume") and case.split != "hq"
        if is_volume:
            planes = list(planes)
            if smoke:
                planes = planes[:1]
            if not planes:
                continue
            torch.cuda.reset_peak_memory_stats()
            synchronize()
            start = time.perf_counter()
            # The 3D adapter reads the entire native stack including unscored Han planes.
            predictions = predictor.volume(case, planes, smoke)
            synchronize()
            volume_ms = (time.perf_counter()-start)*1000/len(planes)
            volume_peak = torch.cuda.max_memory_allocated()/2**30
        stage = dest.with_suffix(".part")
        previous = jsonl(stage) if stage.exists() and not smoke else []
        seen = {(r["case"],r["z"]) for r in previous}
        assert len(seen)==len(previous)
        with (stage if not smoke else out/"smoke.jsonl").open("a" if not smoke else "w", buffering=1) as f:
            for key, z, image, gt, valid, _ in planes:
                if (key,z) in seen:
                    continue
                if is_volume:
                    fg, ids = predictions[z]
                    elapsed, peak = volume_ms, volume_peak
                else:
                    torch.cuda.reset_peak_memory_stats()
                    synchronize()
                    start = time.perf_counter()
                    fg, ids = predictor(image)
                    synchronize()
                    elapsed = (time.perf_counter()-start)*1000
                    peak = torch.cuda.max_memory_allocated()/2**30
                result = score_plane(fg, ids, gt, valid)
                f.write(json.dumps(dict(split=case.split, group=case.group, case=key, z=int(z),
                                        ms_per_slice=elapsed, peak_gib=peak, **result), allow_nan=False)+"\n")
                limits[case.split] = limits.get(case.split, 0) + 1
                if smoke:
                    return
        if stage.exists():
            stage.replace(dest)
            print(name, case.split, case.key, "done", flush=True)
    if shard_dir is None:
        summarize(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--smoke", action="store_true")
    options = parser.parse_args()
    evaluate(options.model, options.smoke)
