"""Paths, frozen-model access and locked scoring for Reviewer #2 phase one."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
FRONTIER=ROOT/"frontier_baselines_20261202"
JOINT=FRONTIER/"joint_cem_me2_20261202"
WAVEB=FRONTIER/"experiments/Clean-CPT-20261123/instance_topology_20261203/waveB_mechanisms"
sys.path[:0]=[str(FRONTIER),str(WAVEB),str(FRONTIER/"mitoem2_indomain_vs_usam2")]
import frontier_eval as fe
import wave_b as wb
from wave_b_eval import get_pyra
from wave_b_summary import aggregate, with_rates, read_csv


def read(p):
    return json.loads(p.read_text())


def builder(out,backbone,seed=20261014):
    import wave_train_v1 as wave
    old=wave.ROOT
    wave.ROOT=out
    try:
        trainer,build,_,cfg=wave.configure(backbone,"cellpose")
        cfg["seed"]=seed
    finally:
        wave.ROOT=old
    return trainer,build,cfg


def historical(require_boundary,out):
    import torch
    from model import sha
    arm="Exp3A_HeadDB_BoundaryFlow"
    folder=WAVEB/"runs/joint"/arm if require_boundary else JOINT/"runs/Clean-C0_100k/cellpose"
    trainer,build,cfg=builder(out,"Clean-C0_100k")
    draws=wb.Draws("boundary" if require_boundary else "base","joint",trainer)
    net,_=build("cellpose")
    path=folder/"best.pt"
    locked=read(folder/"locked.json")
    digest=sha(path)
    assert digest==read(folder/"trained.json")["weights_sha256"]==locked["weights_sha256"]
    state=torch.load(path,map_location="cpu",weights_only=True)
    if require_boundary:
        net=wb.System(net,"boundary")
        net.restore(state)
    else:
        net.head.load_state_dict(state)
    return net.eval(),draws,tuple(locked["params"])


def cases(reader):
    import bench_inputs
    bench_inputs.cem_read=reader
    yield from (c for c in fe.benchmark_cases() if c.split!="hq")
    for split,group,key,planes in bench_inputs.datasets():
        if split=="cem_validation":
            yield fe.Case(split,group,key,planes)
    key,_,planes=get_pyra()
    yield fe.Case("me2","ME2-Pyra",key,planes)


def summarize_rows(out, include_hq=False):
    expected={"mb1":(2595,7),"me2":(5602,11),"cem_validation":(1424,None)}
    if include_hq:
        expected["hq"]=(20,None)
    fe.summarize(out,expected=expected)
    rows=read_csv(out/"summary.csv")
    for r in rows:
        if r["split"]=="me2" and r["group"]=="ALL":
            r["group"]="ALL_11_VOLUME"
    groups=[r for r in rows if r["split"]=="me2" and r["group"]!="ALL_11_VOLUME"]
    mapping={r["id"]:r["me2"] for r in wb.me.splits()[2]}|{"me2-pyra_test01":"ME2-Pyra"}
    ten=[r for r in groups if "pyra" not in r["group"]]
    subsets=[aggregate([r for r in groups if mapping[r["group"]]==group],group) for group in sorted(set(mapping.values()))]
    assert sum(int(r["n"]) for r in ten)==5102 and len(subsets)==8
    result=rows+[aggregate(ten,"ALL_10_VOLUME"),*subsets,aggregate(subsets,"ALL_8_SUBSET")]
    fe.write_csv(out/"metrics.csv",[with_rates(x) for x in result])
