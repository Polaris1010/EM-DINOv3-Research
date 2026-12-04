"""Add one bounded Step B lane on each card already dedicated to Reviewer #2."""
import fcntl
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from queue_r2 import A,B,CEM,HERE,path
from r2_slots import shared_slots


def main():
    host=socket.gethostname().split(".")[0]
    with (HERE/"logs"/f"parallel-{host}.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print("READY",host,os.getpid(),flush=True)
        occupied={}
        while True:
            for gpu,(p,lease,out) in list(occupied.items()):
                result=p.poll()
                if result is None:
                    continue
                if result not in (0,75):
                    (out/"FAILED.json").write_text(f'{{"exit_code":{result}}}\n')
                print("EXIT",out.name,gpu,result,flush=True)
                lease.close()
                del occupied[gpu]
            tasks=[*B,CEM]
            if all(any((path(t)/s).exists() for s in ("DONE.json","FAILED.json")) for t in tasks) and not occupied:
                break
            # Let the primary queue acquire both A lanes first.
            prior=all((path(t)/"weights_and_locks.json").exists() or (path(t)/"DONE.json").exists() for t in A)
            free_mem=next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                          if line.startswith("MemAvailable:"))
            if prior and free_mem>=16*1024*1024 and os.getloadavg()[0]<.85*os.cpu_count():
                cards=iter([(gpu,uuid) for gpu,uuid,_ in shared_slots() if gpu not in occupied])
                for task in tasks:
                    from queue_r2 import WAVE
                    if task==CEM and not (WAVE/"runs/cem/Exp3A_HeadDB_BoundaryFlow/locked.json").exists():
                        continue
                    out=path(task)
                    if any((out/s).exists() for s in ("DONE.json","FAILED.json")):
                        continue
                    out.mkdir(parents=True,exist_ok=True)
                    lease=(out/"job.lock").open("a")
                    try:
                        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        lease.close()
                        continue
                    slot=next(cards,None)
                    if slot is None:
                        lease.close()
                        break
                    gpu,uuid=slot
                    with (HERE/"logs"/f"{out.name}.log").open("a") as log:
                        proc=subprocess.Popen([sys.executable,"-u",str(HERE/task[0]),*task[1:],gpu],
                                              stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
                                              env=os.environ|{"CUDA_VISIBLE_DEVICES":uuid,"R2_SHARED_GPU":"1"},
                                              pass_fds=(lease.fileno(),))
                    occupied[gpu]=proc,lease,out
                    print("START_SHARED",out.name,gpu,proc.pid,flush=True)
            time.sleep(45)


if __name__=="__main__":
    main()
