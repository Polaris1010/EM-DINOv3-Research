"""Run the validation-locked CEM-only follow-ups when all joint runs finish."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

from wave_b_summary import FRONTIER, HERE, finalize


def ready_gpus():
    data = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.used",
                                    "--format=csv,noheader,nounits"], text=True)
    busy = set(subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid",
                                       "--format=csv,noheader"], text=True).splitlines())
    for row in data.splitlines():
        idx, uuid, used = [x.strip() for x in row.split(",")]
        if idx in {"0","1","2","3"} and int(used) < 500 and uuid not in busy:
            yield idx, uuid


def main():
    host = socket.gethostname().split(".")[0]
    assert host in {"mira-4090-7","mira-4090-8"}, host
    logs = HERE/"logs"
    logs.mkdir(exist_ok=True)
    lock = (HERE/"followup.scheduler.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    print(f"followup watcher {host} pid={os.getpid()}", flush=True)
    processes = {}
    while True:
        try:
            finished = finalize()
        except (OSError, ValueError, AssertionError, StopIteration) as exc:
            print(f"aggregation retry: {type(exc).__name__}: {exc}", flush=True)
            finished = False
        if finished:
            archive()
            (HERE/"ALL_DONE.READY").touch()
            return
        selection = HERE/"CEM_ONLY_SELECTION.json"
        if selection.is_file():
            busy = {idx for idx,p in processes.values() if p.poll() is None}
            ready = iter([(idx,uuid) for idx,uuid in ready_gpus() if idx not in busy])
            for arm in json.loads(selection.read_text())["selected"]:
                if (HERE/"runs"/"cem"/arm/"DONE.json").exists():
                    continue
                if arm in processes:
                    code = processes[arm][1].poll()
                    if code is not None:
                        print("CEM run stopped", arm, code, flush=True)
                        return
                    continue
                available = next(ready, None)
                if not available:
                    break
                idx, uuid = available
                with (logs/f"cem-{arm}.log").open("a") as out:
                    p = subprocess.Popen([sys.executable,"-u",str(HERE/"wave_b.py"),arm,"cem",idx],
                                         env=os.environ | {"CUDA_VISIBLE_DEVICES":uuid},
                                         stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
                processes[arm] = idx, p
                print("CEM follow-up", host, idx, arm, p.pid, flush=True)
        time.sleep(90)


def archive():
    branch = "codex/argon-results-20261122"
    checkout = HERE/"validation_checkout"
    if not checkout.is_dir():
        repo = os.environ.get("WAVEB_VALIDATION_REPO", str(FRONTIER/"archive_repo"))
        subprocess.run(["git","-c","safe.directory="+repo,"clone","--no-hardlinks",
                        "--branch",branch,repo,str(checkout)],check=True)
    relative = Path("experiments/Clean-CPT-20261123/instance_topology_20261203/waveB_mechanisms")
    dest = checkout/relative
    dest.mkdir(parents=True,exist_ok=True)
    files = ["wave_b.py","wave_b_eval.py","wave_b_summary.py","wave_b_followup.py","WAVEB_COMPARISON_SUMMARY.md",
             "waveB_all_metrics.csv","CEM_ONLY_SELECTION.json","DONE.json","PROTOCOL.md"]
    for name in files:
        source = HERE/name
        assert source.suffix in {".md",".csv",".py",".json"} and 0 < source.stat().st_size < 2_000_000
        assert ("/opt/" + "data/") not in source.read_text(encoding="utf-8")
        shutil.copyfile(source,dest/name)
    subprocess.run([sys.executable,"scripts/validate_repository.py"],cwd=checkout,check=True)
    print("lightweight archive validated", str(relative), flush=True)


if __name__ == "__main__":
    main()
