"""Finalize already scored failed runs from a private, validated shard snapshot."""
import json
from pathlib import Path
import shutil

from r2_common import HERE, read, summarize_rows
from model import atomic

for run in sorted((HERE/"step_b").glob("*")):
    if ((run/"DONE.json").exists() or not (run/"FAILED.json").exists()
            or not (run/"trained.json").exists()):
        continue
    inputs=sorted((run/"cases").glob("*.jsonl"))
    if len(inputs)!=167:
        print("wait for remaining shards",run.name,len(inputs),flush=True)
        continue
    recovery=HERE/"recovered_scores"/run.name
    vault=recovery/"cases"
    vault.mkdir(parents=True,exist_ok=True)
    try:
        for p in inputs:
            unique={}
            for line in p.read_text().splitlines():
                row=json.loads(line)
                key=row["split"],row["case"],row["z"]
                prior=unique.get(key)
                if prior is not None:
                    ignored={"ms_per_slice","peak_gib"}
                    assert {k:v for k,v in row.items() if k not in ignored}=={
                        k:v for k,v in prior.items() if k not in ignored},(p.name,key,"conflicting scores")
                else:
                    unique[key]=row
            (vault/p.name).write_text("".join(json.dumps(r)+"\n" for r in unique.values()))
        summarize_rows(recovery, include_hq=True)
        trained=read(run/"trained.json")
        temp=run/"metrics.recovered.tmp"
        shutil.copyfile(recovery/"metrics.csv",temp)
        temp.replace(run/"metrics.csv")
        atomic(run/"DONE.json",dict(recovered_scoring=True,weights_sha256=trained["weights_sha256"],
                                    counts=dict(mb1=2595,me2=5602,cem_validation=1424,hq=20)))
        print("RECOVERED",run.name,flush=True)
    except (AssertionError,ValueError,OSError) as exc:
        print("NEEDS_REVIEW",run.name,str(exc),flush=True)
