"""Start the CC baseline from the final checkpoint as soon as training finishes."""
import time
import zipfile

import frontier_queue as queue
from frontier_omniem_resume import job


CHECKPOINT = (queue.ROOT / "training/nnunet/results/Dataset712_CEMMitoLab"
              / "nnUNetTrainer__nnUNetPlans__2d/fold_all/checkpoint_final.pth")


def checkpoint_ready():
    if not CHECKPOINT.is_file():
        return False
    try:
        with zipfile.ZipFile(CHECKPOINT) as contents:
            return bool(contents.namelist())
    except (OSError, zipfile.BadZipFile):
        return False


def main():
    name = "nnunet-cc"
    if (queue.output(name) / "summary.csv").is_file():
        return
    queue.change(name, "waiting_checkpoint", checkpoint=CHECKPOINT.name)
    queue.log("Waiting for final nnU-Net checkpoint")
    deadline = time.monotonic() + 24 * 3600
    while time.monotonic() < deadline:
        if (queue.output(name) / "summary.csv").is_file():
            return
        if checkpoint_ready():
            idle = list(queue.gpu_idle())
            if idle:
                gpu, uuid = idle[0]
                interpreter = queue.ROOT / "envs/nnunet/bin/python"
                ok = job(name, interpreter, "", gpu, uuid, queue.ROOT / "logs/nnunet-cc-parallel.log")
                queue.archive_status()
                if not ok:
                    raise RuntimeError("nnU-Net CC evaluation failed")
                return
        time.sleep(30)
    raise TimeoutError("No ready checkpoint and idle GPU within 24 hours")


if __name__ == "__main__":
    main()
