"""Existing-checkpoint 3D benchmark with disk-backed, per-volume inference."""
import argparse
from importlib.metadata import version
import inspect
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
R2 = HERE.parent
FRONTIER = ROOT / "frontier_baselines_20261202"
CTX = FRONTIER / "experiments/Clean-CPT-20261123/context_and_3d_pp_20261203"
sys.path[:0] = [str(CTX), str(R2), str(FRONTIER)]

from topology import Link, VolumeScore, intersections
from volumes import benchmark_volumes, open_me2, prepare_raw
import run_context  # initializes the shared benchmark import paths
import frontier_eval  # loads the registered Wave 1 data and scorer paths

ARMS = {
    "c0_joint": ("C0", "Frozen", "joint", 20261014),
    "c1_cem": ("C1", "Frozen", "cem", 20261014),
    **{f"c1_joint_{seed}": ("C1", "LoRA4", "joint", seed) for seed in (20261014, 20261015, 20261016)},
}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def volumes(selected):
    for volume in benchmark_volumes():
        if volume.key in selected:
            yield volume
        volume.close()


def gpu_guard(index):
    import subprocess
    def read(*args):
        return subprocess.check_output(["nvidia-smi", *args, "--format=csv,noheader,nounits"],
                                       text=True).splitlines()
    item, used = (s.strip() for s in read("-i", str(index), "--query-gpu=uuid,memory.used")[0].split(","))
    assert item == os.environ["CUDA_VISIBLE_DEVICES"] and int(used) < 500
    assert item not in set(read("--query-compute-apps=gpu_uuid"))
    assert torch.cuda.device_count() == 1


def official(mode, image, work):
    if mode == "mitonet":
        from frontier_models import MitoNet3D
        model = MitoNet3D()
        trackers = {axis: model.engine.infer_on_axis(image, axis)[1] for axis in model.engine.axes}
        prediction, _, _ = next(model.consensus(trackers, None, model.config))
        assert prediction.shape == image.shape
        return prediction
    import micro_sam
    import tempfile
    from micro_sam.v2.automatic_segmentation import _resolve_tiling
    from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation, get_predictor_and_segmenter
    from micro_sam.v2.util import get_model_names
    assert "hvit_s_em_mito" in get_model_names()
    predictor, segmenter = get_predictor_and_segmenter(
        model_type="hvit_s_em_mito", device="cuda", segmentation_mode=mode, ndim=3,
    )
    tile, halo, tiled = _resolve_tiling(image.shape, None, None, with_z_axis=True, embedding_path=None)
    config = {
        "micro_sam_version": micro_sam.__version__, "distribution_version": version("micro_sam"),
        "get_predictor_and_segmenter": str(inspect.signature(get_predictor_and_segmenter)),
        "automatic_instance_segmentation": str(inspect.signature(automatic_instance_segmentation)),
        "segmenter": type(segmenter).__name__,
        "generate": str(inspect.signature(segmenter.generate)),
        "mode": mode, "ndim": 3, "tile_shape": tile, "halo": halo, "tiled": tiled,
        "shape": image.shape, "postprocess_overrides": {},
    }
    write(work / "api.json", config)
    tempfile.tempdir = str(work)
    result = automatic_instance_segmentation(
        predictor, segmenter, image, ndim=3, model_type="hvit_s_em_mito", device="cuda",
    )
    assert result.shape == image.shape and result.dtype.kind in "ui"
    return result


class GapLink(Link):
    """Allow a single missing plane for isolated, boundary-compatible endpoints."""

    def __init__(self, params, gap_iou, boundary_limit):
        super().__init__(*params)
        self.depth_two = None
        self.last_boundary = None
        self.gap_iou = gap_iou
        self.boundary_limit = boundary_limit
        self.gap_edges = 0

    def add_gap(self, z, ids, features, boundary):
        middle = self.previous
        older = self.depth_two
        old_boundary = self.last_boundary
        super().add(z, ids, features)
        if older and middle and older[0][0] == z - 2 and middle[0] == z - 1:
            (_, old_ids, old_nodes, old_sizes, old_desc), old_edge = older
            _, _, new_nodes, new_sizes, new_desc = self.previous
            _, middle_ids, middle_nodes, _, _ = middle
            middle_roots = {self.root(node) for node in middle_nodes.values()}
            eligible = []
            for (a, b), overlap in intersections(old_ids, ids).items():
                first, last = self.root(old_nodes[a]), self.root(new_nodes[b])
                if first == last or first in middle_roots or last in middle_roots:
                    continue
                iou = overlap / (old_sizes[a] + new_sizes[b] - overlap)
                if iou >= self.gap_iou and float(old_desc[a] @ new_desc[b]) >= self.cosine:
                    shared = (old_ids == a) & (ids == b)
                    if (middle_ids[shared] > 0).any():
                        continue
                    barrier = np.maximum(np.maximum(old_edge[shared], boundary[shared]), old_boundary[shared])
                    if float(barrier.mean()) < self.boundary_limit:
                        eligible.append((iou, first, last))
            used = set()
            for _, a, b in sorted(eligible, reverse=True):
                if a not in used and b not in used:
                    self.parent[max(a, b)] = min(a, b)
                    used.update((a, b))
                    self.gap_edges += 1
        self.depth_two = (middle, old_boundary) if middle else None
        self.last_boundary = boundary


def load_head(variant, local):
    from r2_common import WAVEB, builder, read
    from step_b import BoundaryLoRA
    from wave_b import System
    from model import sha
    base, kind, domain, seed = ARMS[variant]
    reference = (WAVEB / "runs/joint/Exp3A_HeadDB_BoundaryFlow" if variant == "c0_joint"
                 else R2 / "step_b" / f"{base}_{kind}_{domain}_seed{seed}")
    trained, locked = (read(reference / f"{name}.json") for name in ("trained", "locked"))
    weights = reference / "best.pt"
    assert trained["step"] == 40000 and sha(weights) == trained["weights_sha256"] == locked["weights_sha256"]
    _, build, cfg = builder(local, f"Clean-{base}_100k", seed)
    model, _ = build("cellpose")
    net = BoundaryLoRA(model) if kind == "LoRA4" else System(model, "boundary")
    net.restore(torch.load(weights, map_location="cpu", weights_only=True))
    write(local / "lineage.json", {"head_sha256": trained["weights_sha256"], "encoder_sha256": cfg["encoder_sha256"],
                                   "headdb_params": locked["params"], "seed": seed})
    return net.eval(), tuple(locked["params"])


def pp3_maps(net, params, volume, work, links):
    from context_core import encode
    from wave_b_eval import decoded, predict
    from run_context import smooth
    merged = np.lib.format.open_memmap(work / "input_ids.npy", mode="w+", dtype="uint32", shape=volume.shape)
    depth = volume.shape[0]
    def read(z):
        return predict(net, np.asarray(volume.raw[z]))
    a = b = read(0)
    c = read(min(1, depth - 1))
    for z in range(depth):
        maps = smooth((a[0], b[0], c[0]), "middle_heavy", "cellpose")
        ids = next(decoded(maps, b[1], "boundary", [params]))[1]
        merged[z] = ids
        features = encode(net, np.asarray(volume.raw[z])).float().cpu().numpy()
        for link in links.values():
            if isinstance(link, GapLink):
                link.add_gap(z, ids, features, maps[3])
            else:
                link.add(z, ids, features)
        a, b, c = b, c, read(z+2) if z+2 < depth else c
        if (z+1) % 25 == 0:
            print("slice", volume.key, z+1, depth, flush=True)
    return merged


def pp3_variants(net, params, volume, work, lock, variant):
    links = {"PP3": Link(*lock["base"])}
    if variant == "c1_joint_20261015":
        links["PP3_gap1"] = GapLink(lock["base"], lock["gap_iou"], lock["gap_boundary"])
    fragments = pp3_maps(net, params, volume, work, links)
    for name, link in links.items():
        mapping = link.finish()
        pred = np.lib.format.open_memmap(work / f"{name}.npy", mode="w+", dtype="uint32", shape=volume.shape)
        for z in range(volume.shape[0]):
            pred[z] = mapping[z][fragments[z]]
        pred.flush()
        yield name, pred, getattr(link, "gap_edges", 0)


def calibrate_gap(net, params, target):
    import mitoem2_indomain as me
    volume = open_me2(me.splits()[1], "me2_val")
    assert volume.key == "jiang25_vol2" and len(volume.score_indices) == 100
    lock = json.loads((HERE/"pp3_base.json").read_text(encoding="utf-8"))
    options = {(i, b): GapLink(lock["base"], i, b) for i in (.15, .25) for b in (.35, .50)}
    work = target/"validation"
    work.mkdir(parents=True, exist_ok=True)
    fragments = pp3_maps(net, params, volume, work, options)
    grid = []
    for (i, b), link in options.items():
        mapping = link.finish()
        meter = VolumeScore()
        for z in volume.score_indices:
            gt, valid = volume.gt(z)
            meter.add(gt, mapping[z][fragments[z]], valid)
        grid.append({"gap_iou": i, "gap_boundary": b, "bridges": link.gap_edges, **meter.result()})
    best = max(grid, key=lambda row: (row["PQ3D"], row["gap_iou"], -row["gap_boundary"]))
    write(HERE/"pp3_lock.json", lock | {"gap_iou": best["gap_iou"], "gap_boundary": best["gap_boundary"],
                                      "val": volume.key, "grid": grid})
    volume.close()


def score(volume, pred, receipt, seconds, peak, **extra):
    from run_context import scores
    native = VolumeScore()
    rows = []
    start = perf_counter()
    for z in volume.score_indices:
        gt, valid = volume.gt(z)
        ids = np.asarray(pred[z])
        native.add(gt, ids, valid)
        rows.append(scores(ids > 0, ids, gt, valid))
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if not k.endswith("_pairs")}
    touch = sum(r["touching_pairs"] for r in rows)
    sep = sum(r["separated_pairs"] for r in rows)
    write(receipt, {"group": volume.group, "split": volume.split, "volume": volume.key, **native.result(), **mean,
                    "touching_pairs": touch, "separated_pairs": sep,
                    "sep_rate": sep / touch if touch else None,
                    "seconds_per_volume": seconds, "peak_gib": peak,
                    "ms_per_slice": 1000 * seconds / len(rows) if seconds is not None else None,
                    "score_seconds": perf_counter() - start, **extra})


@torch.inference_mode()
def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("arm")
    parser.add_argument("gpu", type=int)
    parser.add_argument("keys", nargs="+")
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    gpu_guard(args.gpu)
    mode = args.arm
    target = HERE / "runs" / mode
    target.mkdir(parents=True, exist_ok=True)
    head = load_head(mode, target / ("model_" + str(os.getpid()))) if mode in ARMS else None
    if args.keys == ["calibrate"]:
        calibrate_gap(*head, target)
        return
    for volume in volumes(set(args.keys)):
        receipt = target/"receipts"/f"{volume.key}.json"
        if head is None and receipt.is_file():
            continue
        if head is not None:
            options = ("PP3","PP3_gap1") if mode=="c1_joint_20261015" else ("PP3",)
            if all((target/"receipts"/name/f"{volume.key}.json").is_file() for name in options):
                continue
        work = target / "work" / volume.key
        work.mkdir(parents=True, exist_ok=True)
        print("start", mode, volume.key, volume.shape, flush=True)
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        if head is None:
            if mode == "score_existing":
                prediction = Path(os.environ["FINAL3D_EXISTING"]) / (volume.key+".npy")
                score(volume, np.load(prediction,mmap_mode="r"), target/"receipts"/f"{volume.key}.json", None, None)
                continue
            path = work / "prediction.npy"
            if not path.is_file():
                raw = prepare_raw(volume, work)
                pred = official(mode, raw, work)
                np.save(path, pred)
                del pred, raw
                torch.cuda.synchronize()
                write(work / "resources.json", {"seconds": perf_counter()-start,
                      "peak": torch.cuda.max_memory_reserved()/2**30, "host_peak_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20})
            else:
                assert (work / "resources.json").is_file()
            resources = json.loads((work/"resources.json").read_text())
            score(volume, np.load(path,mmap_mode="r"), target/"receipts"/f"{volume.key}.json",
                  resources["seconds"], resources["peak"])
        else:
            lock = json.loads((HERE/("pp3_lock.json" if mode=="c1_joint_20261015" else "pp3_base.json")).read_text())
            excluded_seconds = 0.0
            for variant, pred, edges in pp3_variants(*head, volume, work, lock, mode):
                torch.cuda.synchronize()
                begin_score = perf_counter()
                score(volume, pred, target/"receipts"/variant/f"{volume.key}.json",
                      begin_score-start-excluded_seconds, torch.cuda.max_memory_reserved()/2**30, gap_edges=edges)
                excluded_seconds += perf_counter() - begin_score
        print("done", mode, volume.key, flush=True)


if __name__ == "__main__":
    main()
