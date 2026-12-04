"""Idle-only dual-host queue with shared per-job leases."""
import fcntl
import itertools
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
WAVE=ROOT/"frontier_baselines_20261202/experiments/Clean-CPT-20261123/instance_topology_20261203/waveB_mechanisms"
SEEDS=(20261014,20261015,20261016)
A=[("step_a.py",kind) for kind in ("headD","headDB")]
B=[("step_b.py",a,b,"joint",str(seed)) for a,b,seed in itertools.product(("C0","C1"),("Frozen","LoRA4"),SEEDS)
   if (a,b,seed)!=("C0","Frozen",20261014)]
CEM=("step_b.py","C1","Frozen","cem",str(SEEDS[0]))


def idle():
    mem=next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
             if line.startswith("MemAvailable:"))
    if mem<16*1024*1024 or os.getloadavg()[0]>.90*os.cpu_count():
        return []
    csv=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.used",
                                  "--format=csv,noheader,nounits"],text=True).splitlines()
    busy=set(subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid","--format=csv,noheader"],
                                    text=True).splitlines())
    return [(i,uuid) for i,uuid,used in (tuple(map(str.strip,row.split(","))) for row in csv)
            if i in {"0","1","2","3"} and int(used)<500 and uuid not in busy]


def path(task):
    if task[0]=="step_a.py":
        return HERE/"step_a"/task[1]
    a,b,d,s=task[1:]
    return HERE/"step_b"/f"{a}_{b}_{d}_seed{s}"


def main():
    name=socket.gethostname().split(".")[0]
    assert name in ("mira-4090-8","mira-4090-7")
    logs=HERE/"logs"
    logs.mkdir(exist_ok=True)
    with (logs/f"{name}.lock").open("a") as scheduler:
        fcntl.flock(scheduler,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print("READY",name,os.getpid(),flush=True)
        active={}
        while True:
            for g,(proc,lease,key,location) in list(active.items()):
                ret=proc.poll()
                if ret is None:
                    continue
                if ret:
                    (location/"FAILED.json").write_text(f'{{"exit_code":{ret}}}\n')
                print("EXIT",key,g,ret,flush=True)
                lease.close()
                del active[g]
            devices=[d for d in idle() if d[0] not in active]
            cem_source=WAVE/"runs/cem/Exp3A_HeadDB_BoundaryFlow/locked.json"
            tasks=A+B+([CEM] if cem_source.exists() else [])
            for task in tasks:
                if not devices:
                    break
                out=path(task)
                out.mkdir(parents=True,exist_ok=True)
                if any((out/f).exists() for f in ("DONE.json","FAILED.json")):
                    continue
                lease=(out/"job.lock").open("a")
                try:
                    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    lease.close()
                    continue
                i,uuid=devices.pop(0)
                key=out.name
                with (logs/(key+".log")).open("a") as f:
                    proc=subprocess.Popen([sys.executable,"-u",str(HERE/task[0]),*task[1:],i],
                                          stdout=f,stderr=subprocess.STDOUT,start_new_session=True,
                                          env=os.environ|{"CUDA_VISIBLE_DEVICES":uuid},pass_fds=(lease.fileno(),))
                active[i]=proc,lease,key,out
                print("START",key,i,proc.pid,flush=True)
            if all(any((path(t)/f).exists() for f in ("DONE.json","FAILED.json")) for t in A+B+[CEM]) and not active:
                return
            time.sleep(45)


if __name__=="__main__":
    main()
