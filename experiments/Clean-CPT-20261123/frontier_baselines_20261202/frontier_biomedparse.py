"""Benchmark official v2 native 3D predictions with the Wave 1 slice scorer."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy import ndimage
import zarr

from biomedparse_smoke import ENV, HF_HOME, MODEL, SOURCE, TOKENIZER_REF
from frontier_eval import BASE, benchmark_cases, score_plane, summarize
import frontier_queue as queue


OUT = queue.output("biomedparse-v2")
EXPECTED = {"mb1": (2495, 6), "me2": (5102, 10)}
SHA256 = "6ea0bee43b983a7490e0b48689add96440c4405ca4b50b9f2fe21d5d03fd9440"
OFFICIAL_WORKER = """
import json, runpy, sys, time
import torch
resource, script = sys.argv[1:3]
sys.argv = sys.argv[2:]
start = time.perf_counter()
runpy.run_path(script, run_name='__main__')
torch.cuda.synchronize()
with open(resource, 'w') as log:
    json.dump(dict(seconds=time.perf_counter()-start, peak_gib=torch.cuda.max_memory_allocated()/2**30), log)
"""


def native_images(case, data_root):
    if case.split == "mb1":
        rows = list(case.planes)
        assert [row[1] for row in rows] == list(range(len(rows)))
        return np.stack([row[2] for row in rows]), rows
    manifest = json.loads((data_root / "splits/mitoem2.0.json").read_text())
    row = next(row for row in manifest["volumes"] if row["split"] == "test" and row["id"] == case.key)
    return zarr.open_group(str(data_root / row["zarr"]), mode="r")["img"][:], case.planes


def evaluate(case, gpu_env):
    key = f"{case.split}__{case.key}"
    scored = OUT / "cases" / f"{key}.jsonl"
    if scored.is_file():
        return
    directory = OUT / "native_3d" / key
    inputs, predictions = directory / "inputs", directory / "predictions"
    inputs.mkdir(parents=True, exist_ok=True)
    input_path = inputs / "volume.npz"
    resources = directory / "resources.json"
    predicted = predictions / input_path.name
    imgs, rows = native_images(case, BASE.parent / "MitoVerse_data")
    assert imgs.ndim == 3 and 0 <= imgs.min() <= imgs.max() <= 255, (key, imgs.dtype)
    shape = imgs.shape
    if not predicted.is_file() or not resources.is_file():
        if not input_path.is_file():
            staged = input_path.with_suffix(".incoming.npz")
            np.savez_compressed(staged, imgs=imgs, text_prompts={"1": "mitochondria"})
            staged.replace(input_path)
        command = [str(ENV / "bin/python"), "-u", "-c", OFFICIAL_WORKER, str(resources),
                   "inference.py", "--input_dir", str(inputs), "--output_dir", str(predictions),
                   "--checkpoint", str(MODEL), "--slice_batch_size", "4"]
        subprocess.run(command, cwd=SOURCE, env=gpu_env, check=True)
    del imgs
    with np.load(predicted) as output:
        labels = output["segs"]
    assert labels.shape == shape and set(np.unique(labels)).issubset({0, 1}), (key, shape, labels.shape)
    resource = json.loads(resources.read_text())
    stage = scored.with_suffix(".pending")
    with stage.open("w", encoding="utf-8") as log:
        for ident, z, _, gt, valid, _ in rows:
            fg = labels[z] > 0
            ids, _ = ndimage.label(fg)
            result = score_plane(fg, ids, gt, valid)
            log.write(json.dumps(dict(split=case.split, group=case.group, case=ident, z=int(z),
                                      ms_per_slice=1000 * resource["seconds"] / shape[0],
                                      peak_gib=resource["peak_gib"], **result), allow_nan=False) + "\n")
    stage.replace(scored)
    print(f"BiomedParse {key} scored", flush=True)


def main():
    assert (OUT / "official_3d_smoke/SMOKE_OK.json").is_file()
    assert TOKENIZER_REF.is_file()
    with MODEL.open("rb") as source:
        assert hashlib.file_digest(source, "sha256").hexdigest() == SHA256
    (OUT / "cases").mkdir(exist_ok=True)
    index, uuid = next(iter(queue.gpu_idle()))
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    gpu_env = os.environ | {"HF_HOME": str(HF_HOME), "HF_HUB_OFFLINE": "1"}
    import socket
    host = socket.gethostname()
    queue.change("biomedparse-v2", "running", host=host, gpu=index, pid=os.getpid())
    failures = {}
    for case in benchmark_cases():
        if case.split not in EXPECTED or "tem100" in case.group.lower().replace("-", "").replace("_", ""):
            continue
        try:
            evaluate(case, gpu_env)
        except (OSError, RuntimeError, ValueError, AssertionError, subprocess.CalledProcessError) as error:
            failures[f"{case.split}/{case.key}"] = str(error)
            print(f"BiomedParse failed {case.split}/{case.key}: {error}", flush=True)
    if failures:
        queue.write_json(OUT / "failures.json", failures)
        queue.change("biomedparse-v2", "failed", host=host, gpu=index)
        queue.archive_status()
        raise RuntimeError(f"Failed to process {len(failures)} native volumes")
    summarize(OUT, expected=EXPECTED, totals={"mb1": "ALL_6_VOLUMES"})
    queue.change("biomedparse-v2", "complete", host=host, gpu=index)
    queue.archive_status()


if __name__ == "__main__":
    main()
