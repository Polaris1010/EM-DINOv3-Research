"""Persistent queue with fixed per-volume ownership and disjoint GPU lanes."""
import csv
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import sleep


HERE = Path(__file__).resolve().parent
HOST = socket.gethostname().split(".")[0]


def free(index, uuid):
    current = subprocess.check_output(
        ["nvidia-smi", "-i", index, "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
    )
    active = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"], text=True
    ).splitlines()
    return int(current.strip()) < 500 and uuid not in active


def main():
    lane = sys.argv[1]
    cfg = json.loads((HERE/"assignment.json").read_text(encoding="utf-8"))
    spec = cfg["hosts"][HOST][lane]
    index, uuid = spec["index"], spec["uuid"]
    jobfile = HERE/"plans"/(HOST + "-" + lane + ".json")
    print("ready", HOST, lane, "GPU", index, "PID", os.getpid(), flush=True)
    while not jobfile.exists():
        sleep(10)
    jobs = json.loads(jobfile.read_text(encoding="utf-8"))
    for arm, key in jobs:
        receipt = HERE/"receipts"/arm/f"{key}.json"
        if receipt.exists():
            continue
        if arm.startswith("native_") and key != "validation":
            lock = HERE/"locks"/f"{arm}.json"
            while not lock.exists():
                sleep(10)
        interpreter = cfg["interpreters"]["apg" if arm=="apg" else "nnunet" if arm=="nnunet" else "head"]
        env=os.environ | {"CUDA_VISIBLE_DEVICES":uuid, "PYTHONUTF8":"1", "PYTHONDONTWRITEBYTECODE":"1",
                          "OMP_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"2","MKL_NUM_THREADS":"2",
                          "MICROSAM_CACHEDIR":cfg["micro_cache"]}
        dest = HERE/"logs"/f"{arm}-{key}.log"
        for attempt in (1,2):
            while not free(index, uuid):
                sleep(45)
            with dest.open("a") as logs:
                p=subprocess.Popen([interpreter,"-u",str(HERE/"breakthrough.py"),arm,index,key],env=env,
                    stdout=logs,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
                print("start",index,p.pid,arm,key,attempt,flush=True)
                result=p.wait()
            print("exit",index,arm,key,result,flush=True)
            if result==0 and receipt.is_file():
                break
            if attempt==1:
                sleep(15)
        else:
            failure = HERE/"errors"/f"{arm}-{key}.json"
            failure.parent.mkdir(exist_ok=True)
            failure.write_text(json.dumps({"arm":arm,"volume":key,"status":result})+"\n")
    print("drained", HOST, lane, flush=True)


if __name__ == "__main__":
    main()
