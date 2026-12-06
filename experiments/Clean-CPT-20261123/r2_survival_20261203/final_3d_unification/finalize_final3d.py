"""Finalize lightweight tables after the host-owned inference queues finish."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import sleep

from summarize_final3d import HERE, main, read


def coverage(arm, variant=""):
    directory=HERE/"runs"/arm/"receipts"
    if variant:
        directory/=variant
    rows=[read(p) for p in directory.glob("*.json")]
    return {split:sum(r["split"]==split for r in rows) for split in ("mb1","me2")}


def validate():
    base=HERE.parent/"validation_checkout"
    checkout=HERE/"validation_checkout"
    if not (checkout/".git").is_dir():
        subprocess.run(["git","clone","--no-hardlinks",str(base),str(checkout)],check=True)
    target=checkout/HERE.relative_to(HERE.parents[3])
    target.mkdir(parents=True,exist_ok=True)
    for file in (*HERE.glob("*.py"), *HERE.glob("*.md"), *HERE.glob("*.csv"), *HERE.glob("pp3_*.json"),
                 *HERE.glob("apg_me2_*.json")):
        raw=file.read_bytes()
        assert 0<len(raw)<2_000_000 and (b"/opt/"+b"data/") not in raw, file.name
        shutil.copyfile(file,target/file.name)
    proc=subprocess.run([sys.executable,"scripts/validate_repository.py"],cwd=checkout,
                        text=True,capture_output=True,check=True)
    (HERE/"validation_result.json").write_text(proc.stdout,encoding="utf-8")
    print(proc.stdout,flush=True)


if __name__=="__main__":
    while True:
        names={
            "AIS":coverage("ais"),"APG":coverage("apg"),"C0":coverage("c0_joint","PP3"),
            "C1":coverage("c1_joint_20261015","PP3"),"gap1":coverage("c1_joint_20261015","PP3_gap1"),
            "CEM":coverage("c1_cem","PP3"),"MitoNet_2D":coverage("mitonet"),
        }
        main()
        print(json.dumps(names),flush=True)
        complete=all(v=={"mb1":6,"me2":11} for k,v in names.items() if k!="APG")
        decision=(HERE/"apg_me2_deferred.json").exists()
        complete &= names["APG"]=={"mb1":6,"me2":0 if decision else 11}
        if complete:
            validate()
            (HERE/"ALL_DONE.READY").touch()
            break
        if "--watch" not in sys.argv:
            break
        sleep(90)
