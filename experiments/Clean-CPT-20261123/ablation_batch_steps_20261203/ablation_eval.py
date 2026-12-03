"""Score final checkpoints and the 80k checkpoint pair with the Joint protocol."""
from collections import defaultdict
import hashlib
from itertools import product
from statistics import mean

import numpy as np
import torch


@torch.inference_mode()
def lock_parameters(net, arm, reader, validation, cfg, out, digest):
    import bench_inputs
    from frontier_eval import instance_repeat, write_csv
    from heads_decode import decoded_grid, predict
    from mitoem2_indomain import source
    from model import atomic, read

    lock = out/"locked.json"
    if lock.exists():
        record = read(lock)
        assert record["weights_sha256"] == digest and record["me2_validation"] == "jiang25_vol2"
        return tuple(record["params"])
    samples = [(group,key) for group,keys in bench_inputs.cem_items()
               for key,_ in sorted(keys,key=lambda r:hashlib.sha256(("20261014/"+r[0]).encode()).hexdigest())[:6]]
    assert len(samples) == len(set(samples)) == 175
    val = source(validation)
    assert validation["id"] == "jiang25_vol2" and val["img"].shape[0] == 100
    options = list(product(*cfg["grid"][arm]))
    grid = defaultdict(lambda:defaultdict(list))

    def score(split, group, image, gt):
        maps = predict(net,image,arm)
        for params,ids in decoded_grid(arm,maps,options):
            result = instance_repeat.score(gt,ids)
            grid[params][split,group].append((result["PQ"],result["AP_75"]))

    for group,key in samples:
        score("cem",group,*reader(group,key))
    for z in range(100):
        score("me2",validation["id"],np.asarray(val["img"][z]),np.asarray(val["mito"][z]))
    rows = []
    for params,groups in grid.items():
        assert [sum(len(vals) for (key,_),vals in groups.items() if key == split)
                for split in ("cem","me2")] == [175,100]

        def metric(split,j):
            return mean(mean(row[j] for row in scores) for (key,_),scores in groups.items() if key == split)

        c,m = metric("cem",0),metric("me2",0)
        rows.append(dict(params=params,cem_PQ=c,me2_PQ=m,PQ=.5*(c+m),
                         AP75=.5*(metric("cem",1)+metric("me2",1))))
    assert len(rows) == len(options)
    rows.sort(key=lambda r:(-r["PQ"],-r["AP75"],r["params"]))
    write_csv(out/"validation_grid.csv",rows)
    atomic(lock,dict(params=rows[0]["params"],weights_sha256=digest,cem_examples=samples,
                     me2_validation=validation["id"],me2_planes=100,domain_weights=[.5,.5]))
    return rows[0]["params"]


def run_evaluation(arm,variant,build,run,cfg,val,reader):
    import bench_inputs
    import frontier_eval as evaluator
    import frontier_models
    from heads_decode import decoded_grid, predict
    from mitoem2_indomain import splits
    from model import atomic, read, sha
    from wave_b_eval import get_pyra
    from wave_b_summary import aggregate, read_csv
    from run_ablation import MATRIX

    if (run/"DONE.json").exists():
        return
    bench_inputs.cem_read = reader
    fit_steps = MATRIX[variant][1]
    final = read(run/"trained.json")
    assert final["step"] == fit_steps and final["frozen_encoder_verified"]
    net, _ = build(arm)
    net.eval()
    milestones = [(fit_steps,run/"best.pt",final["weights_sha256"])]
    if fit_steps == 80000:
        middle = read(run/"checkpoint_step40000.json")
        milestones.insert(0,(40000,run/"model_step40000.pt",middle["weights_sha256"]))
    cem_rows = []

    for step,path,digest in milestones:
        assert sha(path) == digest
        final_step = step == fit_steps
        out = run/f"step{step}"
        out.mkdir(exist_ok=True)
        net.head.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
        params = lock_parameters(net,arm,reader,val,cfg,out,digest)

        def infer(image):
            maps = predict(net,image,arm)
            return maps[0] > cfg["inference"]["semantic_threshold"], next(decoded_grid(arm,maps,[params]))[1]

        def cases():
            if final_step:
                yield from evaluator.benchmark_cases()
                yield evaluator.Case("me2","ME2-Pyra",pyra_key,pyra_planes)
            for split,group,key,planes in bench_inputs.datasets():
                if split == "cem_validation":
                    yield evaluator.Case(split,group,key,planes)

        expected = {"cem_validation":(1424,None)}
        if final_step:
            pyra_key, _, pyra_planes = get_pyra()
            expected |= {"mb1":(2595,7),"me2":(5602,11),"hq":(20,None)}
        frontier_models.model = lambda _name, _out:infer
        evaluator.OUT = run
        evaluator.evaluate(out.name,False,cases=cases(),shard_dir=out/"cases")
        evaluator.summarize(out,expected=expected)
        scores = read_csv(out/"summary.csv")
        cem_rows.extend(dict(row,checkpoint_steps=step) for row in scores if row["split"] == "cem_validation")
        if final_step:
            total = next(r for r in scores if r["split"] == "me2" and r["group"] == "ALL")
            total["group"] = "ALL_11_VOLUME"
            by_volume = [r for r in scores if r["split"] == "me2" and r is not total]
            mapping = {r["id"]:r["me2"] for r in splits()[2]} | {pyra_key:"ME2-Pyra"}
            subgroups = [aggregate([r for r in by_volume if mapping[r["group"]] == name],name)
                         for name in sorted(set(mapping.values()))]
            ten = [r for r in by_volume if r["group"] != pyra_key]
            assert len(subgroups) == 8 and sum(int(r["n"]) for r in ten) == 5102
            scores.extend([aggregate(ten,"ALL_10_VOLUME"), *subgroups, aggregate(subgroups,"ALL_8_SUBSET")])
            evaluator.write_csv(run/"metrics.csv",scores)
    evaluator.write_csv(run/"cem_milestones.csv",cem_rows)
    atomic(run/"DONE.json",dict(checkpoint_steps=[item[0] for item in milestones],
                               counts=dict(mb1=2595,me2=5602,cem_validation=1424,hq=20)))
