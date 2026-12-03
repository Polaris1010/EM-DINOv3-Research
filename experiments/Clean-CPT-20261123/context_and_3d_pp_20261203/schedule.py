"""Isolated per-host queue. It uses idle GPUs only and never displaces a worker."""
import fcntl
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
TASKS={
    "mira-4090-8":[("pp","joint","Clean-C0_100k","panoptic"),("context","cem","Clean-C0_100k","cellpose"),
                   ("pp","cem","Clean-C0_100k","cellpose"),("existing","joint","Clean-C1_100k","cellpose"),
                   ("official","official","official","official")],
    "mira-4090-7":[("pp","joint","Clean-C0_100k","cellpose"),("pp","cem","Clean-C0_100k","panoptic"),
                   ("context","cem","P0","cellpose"),("context","cem","Clean-C1_100k","cellpose")],
}


def idle():
    gpu_rows=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.used",
                                       "--format=csv,noheader,nounits"],text=True)
    active={i.strip() for i in subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid",
                                                        "--format=csv,noheader"],text=True).splitlines()}
    for row in gpu_rows.splitlines():
        index,uuid,used=map(str.strip,row.split(","))
        if int(used)<500 and uuid not in active and index in {"0","1","2","3"}:
            yield index,uuid


def done(task):
    if task[0]=="existing":
        return (HERE/"historical_reproduction/runs/joint/History_Exp4B_CleanC1/DONE.json").exists()
    return (HERE/"runs"/"-".join(task)/"DONE.json").exists()


def main():
    host=socket.gethostname().split(".")[0]
    logdir=HERE/"logs"
    logdir.mkdir(exist_ok=True)
    repair="--resume-pp" in sys.argv
    tasks=TASKS[host]
    label=host
    if repair:
        assert host=="mira-4090-7"
        tasks=[t for group in TASKS.values() for t in group if t[0]=="pp"]
        label+=".pp-resume"
    with (logdir/(label+".lock")).open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print(host,"scheduler PID",os.getpid(),flush=True)
        active={}
        failed=set()
        while True:
            for task,(gpu,process) in list(active.items()):
                code=process.poll()
                if code is None:
                    continue
                print("EXIT",process.pid,gpu,task,code,flush=True)
                del active[task]
                if code != 0:
                    failed.add(task)
            pending=[t for t in tasks if t not in active and t not in failed and not done(t)]
            if not pending and not active:
                print("STOP",f"failed workers {sorted(failed)}",flush=True)
                break
            taken={gpu for gpu,_ in active.values()}
            wave=HERE.parent/"instance_topology_20261203/waveB_mechanisms"
            # Leave two local slots for the already-authorized CEM-only Wave B jobs.
            reserve={"0","2"} if host=="mira-4090-8" and not (wave/"ALL_DONE.READY").exists() else set()
            available=[(gpu,uuid) for gpu,uuid in idle() if gpu not in reserve|taken]
            for task,(gpu,uuid) in zip(pending,available):
                with (logdir/("-".join(task)+".log")).open("a") as log:
                    proc=subprocess.Popen([sys.executable,"-u",str(HERE/"run_context.py"),*task,gpu],
                                          env=os.environ|{"CUDA_VISIBLE_DEVICES":uuid},stdout=log,
                                          stderr=subprocess.STDOUT,start_new_session=True)
                active[task]=gpu,proc
                print("START",proc.pid,gpu,task,flush=True)
            time.sleep(45)


if __name__=="__main__":
    main()
