"""Two-host Wave 2 scheduler. CUDA uses only locally idle GPUs 1-3."""
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
HOST = socket.gethostname().split(".")[0]
ARM = {"mira-4090-8": "panoptic", "mira-4090-7": "cellpose"}[HOST]
SEEDS = (20261015, 20261016)
PRIORITY = ("Clean-C0_100k", "Clean-C1_100k")
ARMS = ("panoptic", "cellpose")
GPU_QUERY = ["nvidia-smi", "-q", "-x", "-i", "1,2,3"]


def idle_cards(raw):
    out = {}
    nodes = ET.fromstring(raw).findall("gpu")
    assert len(nodes) == 3
    for card, n in enumerate(nodes, 1):
        used = int(n.findtext("fb_memory_usage/used").split()[0])
        procs = n.findall("processes/process_info")
        if used < 500 and not procs:
            out[card] = n.findtext("uuid")
    return out


def shareable_wave2_cards(raw):
    """Identify cards with room for one more job and only this run's primary worker."""
    out = {}
    nodes = ET.fromstring(raw).findall("gpu")
    assert len(nodes) == 3
    for card, node in enumerate(nodes, 1):
        if card == 3:
            continue
        free = int(node.findtext("fb_memory_usage/free").split()[0])
        processes = node.findall("processes/process_info")
        if free < 10240 or len(processes) != 1:
            continue
        record = processes[0]
        if record.findtext("type") != "C":
            continue
        pid = int(record.findtext("pid"))
        try:
            memberships = Path(f"/proc/{pid}/cgroup").read_text().splitlines()
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if any(line.split(":", 2)[-1] == "/system.slice/clean-wave2-3seed.service"
               for line in memberships):
            out[card] = node.findtext("uuid")
    return out


def done(seed, model, arm):
    return (ROOT / str(seed) / "runs" / model / arm / "evaluated.json").is_file()


def p0_lock(seed, arm):
    return ROOT / f".p0-{arm}-{seed}.lock"


def cmd_for(seed, model, arm, gpu):
    parts = [sys.executable, "-u", str(ROOT / "wave2_job.py"), str(seed), model, arm, str(gpu)]
    return parts


def log(*args):
    print(time.strftime("%FT%TZ", time.gmtime()), *args, flush=True)


def start(actions, uuid, file):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    return subprocess.Popen(
        ["/bin/bash", "-c", 'set -e; for phase in smoke train eval; do "$@" "$phase"; done'
         if actions[0] == "train" else 'exec "$@"', "wave2", *actions[1:]],
        env=env, stdout=file, stderr=subprocess.STDOUT, cwd=ROOT,
    )


def snapshot():
    return idle_cards(subprocess.check_output(GPU_QUERY))


def schedule(first):
    # Interleave backbones so the first batch covers both Clean-C0 and Clean-C1.
    todo = [(seed, model) for seed in SEEDS for model in PRIORITY] + [
        (seed, "P0") for seed in SEEDS]
    active = {}
    failed = set()
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    all_finished = lambda: all(done(s, m, a) for m in (*PRIORITY, "P0") for a in ARMS for s in SEEDS)
    log("READY", "host", HOST, "pid", os.getpid(), "arm", ARM, "initial idle", sorted(first))
    available = first
    while True:
        for gpu, (task, process, file) in list(active.items()):
            exit_status = process.poll()
            if exit_status is None:
                continue
            file.close()
            del active[gpu]
            log("EXIT", gpu, task, exit_status)
            if exit_status:
                failed.add(task)
        missing = [t for t in todo if not done(*t, ARM)
                   and t not in failed and not any(x[0] == t for x in active.values())]
        if not missing and not active and failed:
            raise RuntimeError(f"failed jobs: {sorted(failed)}")
        for gpu, uuid in sorted(available.items()):
            if gpu in active:
                continue
            task = next(iter(missing), None)
            if task is None:
                continue
            missing.remove(task)
            seed, model = task
            file = (logs / f"{ARM}_{model}_{seed}.log").open("a")
            process = start(["train", *cmd_for(seed, model, ARM, gpu)], uuid, file)
            active[gpu] = task, process, file
            log("START", "GPU", gpu, task, "pid", process.pid)
        if not missing and not active and ARM == "cellpose":
            log("LOCAL_DONE")
            return
        if not active and all_finished() and ARM == "panoptic":
            if (ROOT / "ALL_DONE.READY").exists():
                return
            if available:
                gpu, uuid = sorted(available.items())[0]
                # This card is only held for this pipeline until the figures finish.
                with (logs / "qualitative.log").open("a") as file:
                    interpreter = ROOT.parent.parent / "mv4_official_mitonet_20261014/venv/bin/python"
                    process = start(["figures", str(interpreter), "-u", str(ROOT / "wave2_qualitative.py")], uuid, file)
                    log("FIGURES_START", gpu, process.pid)
                    assert process.wait() == 0, "see logs/qualitative.log"
                subprocess.run([sys.executable, "-u", str(ROOT / "wave2_finalize.py")],
                               cwd=ROOT, check=True)
                log("ALL_DONE.READY")
                return
        time.sleep(30)
        available = snapshot()


if __name__ == "__main__":
    with (ROOT / f".worker-{HOST}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        first = idle_cards(Path(sys.argv[1]).read_bytes())
        schedule(first)
