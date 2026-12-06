"""Host-owned volume jobs on idle GPUs. Each artifact has a single writer."""
import csv
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import sleep


HERE=Path(__file__).resolve().parent
HOST=socket.gethostname().split(".")[0]
ARGS=json.loads((HERE/"queue_plan.json").read_text(encoding="utf-8"))
LOGS=HERE/"logs"


def query(field):
    values=subprocess.check_output(["nvidia-smi",field,"--format=csv,noheader,nounits"],text=True)
    return [tuple(s.strip() for s in row) for row in csv.reader(values.splitlines())]


def gpu_slots(active):
    owners={r[0] for r in query("--query-compute-apps=gpu_uuid")}
    return [(i,u) for i,u,m in query("--query-gpu=index,uuid,memory.used")
            if i in ("1","2","3") and i not in active and u not in owners and int(m)<500]


def ready(arm, key):
    arm=arm.removesuffix("_mb")
    path=HERE/"runs"/arm/"receipts"
    if arm.startswith(("c0_","c1_")):
        return (path/"PP3"/f"{key}.json").exists() and (
            arm!="c1_joint_20261015" or (path/"PP3_gap1"/f"{key}.json").exists())
    return (path/f"{key}.json").exists()


def enabled(arm):
    if arm=="c1_joint_20261015":
        return (HERE/"pp3_lock.json").is_file()
    if arm=="apg":
        return (HERE/"apg_me2_approved.json").is_file()
    return True


def main():
    # Local filesystem flock protects against a duplicate scheduler on this host.
    with Path(f"/tmp/final_3d_unification_{HOST}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        active={}
        pending=[tuple(job) for job in ARGS["hosts"][HOST]]
        while pending or active:
            for gpu,(job,process,log) in list(active.items()):
                code=process.poll()
                if code is None:
                    continue
                log.close()
                print("exit",gpu,*job,code,flush=True)
                del active[gpu]
            pending=[job for job in pending if not ready(*job) and not (
                job[0]=="apg" and (HERE/"apg_me2_deferred.json").is_file())]
            for gpu,uuid in gpu_slots(active):
                job=next((j for j in pending if enabled(j[0])),None)
                if job is None:
                    break
                pending.remove(job)
                arm,key=job
                log=(LOGS/f"queue-{HOST}-{arm}-{key}.log").open("a")
                command=[ARGS["micro"] if arm in ("ais","apg","apg_mb") else sys.executable,
                         "-u",str(HERE/"final3d.py"),arm.removesuffix("_mb"),gpu,key]
                if arm=="mitonet":
                    base=HERE.parents[3]/"mv4_official_mitonet_20261014/venv"
                    extra=next(Path(sys.executable).resolve().parents[1].glob("lib/python*/site-packages"),None)
                    if extra is None:
                        extra=next(Path(sys.executable).parents[1].glob("lib/python*/site-packages"))
                    bridge=("import pathlib,runpy,sys;sys.path.append(sys.argv.pop(1));"
                            "p=sys.argv.pop(1);sys.path.insert(0,str(pathlib.Path(p).parent));"
                            "runpy.run_path(p,run_name='__main__')")
                    command=[str(base/"bin/python"),"-u","-c",bridge,str(extra),str(HERE/"final3d.py"),arm,gpu,key]
                env=os.environ|{"CUDA_VISIBLE_DEVICES":uuid,"PYTHONUTF8":"1","PYTHONDONTWRITEBYTECODE":"1",
                    "OMP_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"2","MKL_NUM_THREADS":"2",
                    "MICROSAM_CACHEDIR":ARGS["micro_cache"]}
                process=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL,start_new_session=True)
                active[gpu]=job,process,log
                print("start",gpu,process.pid,*job,flush=True)
            sleep(20)
        print("host queue drained",flush=True)


if __name__=="__main__":
    main()
