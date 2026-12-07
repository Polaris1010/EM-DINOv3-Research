"""Zero-training benchmark jobs for official APG and HeadDB decoders."""
import argparse
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "final_3d_unification"
sys.path.insert(0, str(PREVIOUS))
from final3d import gpu_guard, official, prepare_raw, score, volumes, write


def run_apg(volume, work, receipt):
    prediction = work / "prediction.npy"
    resources = work / "resources.json"
    if not (prediction.is_file() and resources.is_file()):
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        raw = prepare_raw(volume, work)
        ids = official("apg", raw, work)
        temporary = prediction.with_suffix(".pending")
        with temporary.open("wb") as f:
            np.save(f, ids)
        temporary.replace(prediction)
        torch.cuda.synchronize()
        write(resources, {
            "seconds": perf_counter()-start, "peak": torch.cuda.max_memory_reserved()/2**30,
            "host_peak_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
        })
    stats = json.loads(resources.read_text(encoding="utf-8"))
    score(volume, np.load(prediction, mmap_mode="r"), receipt, stats["seconds"], stats["peak"])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm")
    parser.add_argument("gpu", type=int)
    parser.add_argument("volume")
    args = parser.parse_args()
    torch.set_num_threads(2)
    gpu_guard(args.gpu)
    arm, key = args.arm, args.volume
    work = HERE / "work" / arm / key
    work.mkdir(parents=True, exist_ok=True)
    target = HERE / "receipts" / arm
    target.mkdir(parents=True, exist_ok=True)
    receipt = target / f"{key}.json"
    if receipt.exists():
        return
    print("start", arm, key, flush=True)
    if arm == "apg":
        available = volumes({key})
        volume = next(available)
        assert volume.split == "me2"
        write(work / "input.json", {"volume": key, "shape": volume.shape})
        run_apg(volume, work, receipt)
        volume.close()
    else:
        from fast_tracks import run
        run(arm, key, work, target)
    print("done", arm, key, flush=True)


if __name__ == "__main__":
    main()
