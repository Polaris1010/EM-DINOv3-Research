"""Aggregate the 18 completed seed/readout combinations without modifying Wave 1."""
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import statistics
from datetime import datetime, timezone
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
WAVE1 = ROOT.parent / "eval_wave1_seed20261014"
sys.path.insert(0,str(WAVE1))
from wave_train_v1 import MODELS
from wave_finalize import gather

SEEDS=(20261014,20261015,20261016)
ARMS=(("panoptic","Head C"),("cellpose","Head D"))


def read(path):
    with path.open(newline="",encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    part=path.with_suffix(".tmp")
    with part.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    part.replace(path)


def numbers(row, omit):
    result={}
    for k,v in row.items():
        if k in omit or v in (None,""):
            continue
        try:
            x=float(v)
        except (ValueError,TypeError):
            continue
        if math.isfinite(x):
            result[k]=x
    return result


def aggregate(records, ids):
    groups=defaultdict(list)
    for row in records:
        groups[tuple(row[k] for k in ids)].append(row)
    result=[]
    for key,rows in sorted(groups.items()):
        assert {r["seed"] for r in rows}==set(SEEDS) and len(rows)==3,(key,len(rows))
        values=defaultdict(list)
        for row in rows:
            for name,val in numbers(row,(*ids,"seed","n")).items():
                values[name].append(val)
        record=dict(zip(ids,key))
        record["n_seeds"]=3
        for k,v in sorted(values.items()):
            if len(v)==3:
                record[k+"_mean"]=statistics.mean(v)
                record[k+"_sd"]=statistics.stdev(v)
        result.append(record)
    return result


def paired(rows):
    result=[]
    by={(r["seed"],r["model"],r["head"]):r for r in rows}
    for a,b in (("Clean-C0_100k","P0"),("Clean-C1_100k","P0"),("Clean-C1_100k","Clean-C0_100k")):
        for _,head in ARMS:
            for metric in sorted(numbers(by[SEEDS[0],a,head],("seed","model","head"))):
                deltas=[by[s,a,head][metric]-by[s,b,head][metric] for s in SEEDS]
                result.append(dict(model=a,reference=b,head=head,metric=metric,
                                  **{str(s):d for s,d in zip(SEEDS,deltas)},
                                  mean=statistics.mean(deltas),sample_sd=statistics.stdev(deltas)))
    return result


def main():
    assert not (ROOT/"ALL_DONE.READY").exists()
    per_seed,mb,me=[],[],[]
    locks=[]
    for seed in SEEDS:
        base=WAVE1 if seed==SEEDS[0] else ROOT/str(seed)
        for m in MODELS:
            for arm,head in ARMS:
                d=base/"runs"/m/arm
                ev=json.loads((d/"evaluated.json").read_text())
                t=json.loads((d/"trained.json").read_text())
                assert ev["examples"]==175 and ev["encoder_sha256"]==MODELS[m][1]
                assert t["seed"]==seed and t["batch"]==4 and t["step"]==40000 and t["frozen_encoder_verified"]
                lock=json.loads((d/"locked.json").read_text())
                locks.append(set(map(tuple,lock["examples"])))
                groups,r=gather(d,arm,m,head)
                external=[x for x in read(d/"mitoem2_by_volume.csv") if x["partition"]=="test"]
                assert len(external)==10 and sum(int(x["n"]) for x in external)==5102
                ext=[numbers(x,("n",)) for x in external]
                allrow={f"{x['split']}.{k}":v for x in groups if x["group"]=="ALL"
                        for k,v in numbers(x,("n",)).items()}
                for k in ext[0]:
                    allrow["mitoem2."+k]=statistics.mean(x[k] for x in ext)
                mainrow=numbers(r,("seed","model","head"))
                per_seed.append(dict(seed=seed,model=m,head=head,**(allrow|mainrow)))
                mb.extend(dict(seed=seed,**x) for x in groups if x["split"]=="mb1")
                me.extend(dict(seed=seed,model=m,head=head,**x) for x in external)
    assert all(x==locks[0] for x in locks) and len(locks[0])==175
    main_agg=aggregate(per_seed,("model","head"))
    outmb=aggregate(mb,("model","head","group"))
    outme=aggregate(me,("model","head","partition","subset","volume"))
    delta=paired(per_seed)
    for fname,records in (("per_seed_all.csv",per_seed),("summary_mean_sd.csv",main_agg),
                          ("paired_deltas.csv",delta),("mb1_by_group_3seed.csv",outmb),
                          ("mitoem2_by_volume_3seed.csv",outme)):
        write(ROOT/fname,records)
    panels=read(ROOT/"QUALITATIVE_MANIFEST.csv")
    assert {f:sum(x["family"]==f for x in panels) for f in "ABCD"}=={"A":8,"B":10,"C":8,"D":4}
    with zipfile.ZipFile(ROOT/"qualitative_panels_review_20261130.zip") as z:
        assert z.testzip() is None and len(z.namelist())==31
    table=["# Clean-CPT three-seed main table","",
           "Heads were trained with batch 4 and 40,000 updates. Encoder weights were frozen.",
           "Each seed uses the historical draw rule with its own seed. Postprocessing was selected only on the same 175 CEM-val views.",
           "Means and sample SDs are over seeds 20261014, 20261015 and 20261016. MB-1 uses seven-group equal weighting. "
           "Local MitoEM 2.0 test uses ten-volume equal weighting, 5,102 scored planes and Han24 annotation masks.",
           "Clean-CPT exclusion is established at registered MitoVerse volume ID level. Full upstream P0 and CEM per-image provenance is incomplete.",
           "",
           "| Encoder | Head | MB-1 Dice | MB-1 PQ | Muscle Dice | Muscle PQ | CEM PQ | External Dice | External PQ | HQ square holes |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in main_agg:
        keys=("Dice","PQ","muscle_Dice","muscle_PQ","CEM_val_PQ","mitoem2.Dice","mitoem2.PQ","HQ_square_holes")
        vals=[f"{r[k+'_mean']:.5f} ± {r[k+'_sd']:.5f}" for k in keys]
        table.append("| "+" | ".join([r["model"],r["head"],*vals])+" |")
    table.extend(["","Figures use seed 20261014. HQ Dice/PQ are unavailable. Primus instance PQ uses connected components. "
                  "Group D uses the two Clean-C0 heads and the nominal 128-pixel grid.",
                  "The PNGs and their review ZIP are stored on the research server."])
    (ROOT/"THREE_SEED_MAIN_TABLE_SUMMARY.md").write_text("\n".join(table)+"\n",encoding="utf-8")
    data={"status":"complete","seeds":list(SEEDS),"readouts":len(per_seed),"panels":len(panels),
          "git_push":"awaiting user confirmation","completed_utc":datetime.now(timezone.utc).isoformat()}
    tmp=ROOT/"DONE.tmp"
    tmp.write_text(json.dumps(data,indent=2)+"\n")
    tmp.replace(ROOT/"DONE.json")
    (ROOT/"ALL_DONE.READY").touch(exist_ok=False)


if __name__=="__main__":
    main()
