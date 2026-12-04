"""Bound shared CUDA lanes to GPUs whose only owner is another R2 worker."""
import csv
import os
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
KNOWN={str(HERE/"step_a.py"),str(HERE/"step_b.py")}
SHARED_CAP_MIB=5120


def query(fields,apps=False):
    option="--query-compute-apps=" if apps else "--query-gpu="
    out=subprocess.check_output(["nvidia-smi",option+fields,"--format=csv,noheader,nounits"],text=True)
    return [tuple(s.strip() for s in row) for row in csv.reader(out.splitlines())]


def own_worker(pid):
    try:
        argv=(Path("/proc")/pid/"cmdline").read_bytes().decode(errors="replace").split(chr(0))
    except OSError:
        return False
    return bool(KNOWN.intersection(argv))


def shared_slots():
    apps={}
    for uuid,pid in query("gpu_uuid,pid",apps=True):
        apps.setdefault(uuid,[]).append(pid)
    for number,uuid,free,total in query("index,uuid,memory.free,memory.total"):
        owners=apps.get(uuid,[])
        if number in {"0","1","2","3"} and len(owners)==1 and own_worker(owners[0]) and int(free)>=10240:
            yield number,uuid,total


def worker_guard(index):
    import wave_b
    if os.environ.get("R2_SHARED_GPU")!="1":
        wave_b.gpu_guard(index)
        return
    import torch
    visible=os.environ.get("CUDA_VISIBLE_DEVICES")
    value=next((r for r in shared_slots() if r[:2]==(str(index),visible)),None)
    if value is None:
        raise SystemExit(75)
    assert torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(SHARED_CAP_MIB/int(value[2]),device=0)
    print(f"R2 shared physical GPU {index} cap {SHARED_CAP_MIB} MiB",flush=True)
