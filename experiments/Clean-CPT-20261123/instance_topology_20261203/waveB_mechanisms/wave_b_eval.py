"""Full native-grid evaluation and validation-locked postprocessing for Wave B."""
from collections import defaultdict
import hashlib
from itertools import product
import json
import math
from statistics import mean
import time

import numpy as np
import torch
from torch.nn import functional as F

from wave_b import FRONTIER, SEED, crop, me, normalize


@torch.inference_mode()
def predict(net, image, neighbors=None):
    size, stride = (512, 248) if net.kind == "large" else (256, 120)
    th, tw = image.shape
    yy = range(0, stride * max(0, math.ceil((th-size)/stride)) + 1, stride)
    xx = range(0, stride * max(0, math.ceil((tw-size)/stride)) + 1, stride)
    placements = list(product(yy, xx))
    axis = np.arange(size, dtype=np.float32) - (size-1)/2
    gauss = np.exp(-(axis[:, None]**2 + axis[None, :]**2) / (2*(size/4)**2)).astype(np.float32)
    low_weight = gauss.reshape(size//4, 4, size//4, 4).mean((1, 3))
    count = np.zeros((th, tw), np.float32)
    out = np.zeros((4 if net.kind == "boundary" else 3, th, tw), np.float32)
    vecs = None
    grid = (math.ceil(th/4), math.ceil(tw/4))
    n_batch = 4 if net.kind in ("large", "dual", "z", "metric") else 8
    for i in range(0, len(placements), n_batch):
        tiles = placements[i:i+n_batch]
        images = torch.from_numpy(np.stack([normalize(crop(image,y,x,size)) for y,x in tiles])).cuda()[:, None]
        context = {}
        if net.kind == "dual":
            context = torch.from_numpy(np.stack([normalize(crop(image,y-128,x-128,512))
                                                 for y,x in tiles])).cuda()[:, None]
        elif net.kind == "z" and neighbors is not None:
            context = {j: torch.from_numpy(np.stack([normalize(crop(n,y,x,size)) for n in neighbors])).cuda()
                       for j, (y,x) in enumerate(tiles)}
        maps, vectors = net(images, context, affinity=True)
        maps = maps.float()
        maps[:, 0].sigmoid_()
        if net.kind == "boundary":
            maps[:, 3].sigmoid_()
        maps = maps.cpu().numpy()
        if vectors is not None:
            if net.kind == "metric":
                vectors = F.avg_pool2d(vectors.float(), 4)
            else:
                vectors = F.interpolate(vectors, (size//4, size//4), mode="bilinear", align_corners=False)
            vectors = F.normalize(vectors.float(), dim=1).cpu().numpy()
            if vecs is None:
                vecs = np.zeros((vectors.shape[1], *grid), np.float32)
        for j, (y,x) in enumerate(tiles):
            h, w = min(size, th-y), min(size, tw-x)
            out[:, y:y+h, x:x+w] += maps[j, :, :h, :w] * gauss[:h, :w]
            count[y:y+h, x:x+w] += gauss[:h, :w]
            if vectors is not None:
                sy, sx = y//4, x//4
                gh, gw = min(size//4, grid[0]-sy), min(size//4, grid[1]-sx)
                vecs[:, sy:sy+gh, sx:sx+gw] += vectors[j, :, :gh, :gw] * low_weight[:gh, :gw]
    assert count.min() > 0
    out /= count
    if vecs is not None:
        vecs /= np.maximum(np.sqrt(np.einsum("chw,chw->hw", vecs, vecs)), 1e-6)
    return out, vecs


def interfaces(ids, foreground, boundary, vecs):
    """Gather evidence on 4-neighbor interfaces and across <=2 foreground gap pixels."""
    h, w = ids.shape
    n = int(ids.max()) + 1
    edge_ids, barriers = [], []
    sy, sx = np.nonzero(ids[2::4, 2::4])
    sample = ids[2+4*sy, 2+4*sx]
    proto = np.zeros((vecs.shape[0], n), np.float32)
    for channel, plane in enumerate(vecs):
        proto[channel] = np.bincount(sample, weights=plane[sy,sx], minlength=n)
    norm = np.linalg.norm(proto, axis=0)
    np.divide(proto, norm[None], out=proto, where=norm[None] > 0)
    for axis in (0, 1):
        for offset in (1, 2, 3):
            regions = [(slice(k, h-offset+k), slice(None)) if axis == 0 else
                       (slice(None), slice(k, w-offset+k)) for k in range(offset+1)]
            a, b = ids[regions[0]], ids[regions[-1]]
            keep = (a > 0) & (b > 0) & (a != b)
            for j, r in enumerate(regions):
                keep &= foreground[r] >= .4
                if 0 < j < offset:
                    keep &= ids[r] == 0
            if not keep.any():
                continue
            first, last = a[keep].astype(np.int64), b[keep].astype(np.int64)
            edge_ids.append(np.minimum(first,last)*n + np.maximum(first,last))
            barriers.append(np.maximum.reduce([boundary[r][keep] for r in regions]) if boundary is not None
                            else np.zeros(len(first), np.float32))
    if not edge_ids:
        return n, []
    keys, inv, cnt = np.unique(np.concatenate(edge_ids), return_inverse=True, return_counts=True)
    bnd = np.bincount(inv, weights=np.concatenate(barriers)) / cnt
    sim = np.einsum("cn,cn->n", proto[:,keys//n], proto[:,keys%n])
    return n, [(int(k//n),int(k%n),s,b,int(c)) for k,s,b,c in zip(keys,sim,bnd,cnt)]


def merge(ids, graph, cosine_min, boundary_max):
    n, edges = graph
    if not edges:
        return ids
    parent = list(range(n))
    members = {}
    forbidden = defaultdict(set)
    for a,b,s,bnd,count in edges:
        if count >= 4 and (s < cosine_min or bnd >= boundary_max):
            forbidden[a].add(b)
            forbidden[b].add(a)

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a,b,s,bnd,count in sorted(edges, key=lambda e: (-e[2], e[3], e[0], e[1])):
        if count < 4 or s < cosine_min or bnd >= boundary_max:
            continue
        ra, rb = root(a), root(b)
        if ra == rb:
            continue
        aa, bb = members.get(ra, {ra}), members.get(rb, {rb})
        if any(forbidden[m] & bb for m in aa):
            continue
        parent[rb] = ra
        members[ra] = aa | bb
        members.pop(rb, None)
    return np.array([root(k) for k in range(n)], dtype=np.int32)[ids]


def decoded(maps, vectors, kind, settings):
    from heads_decode import decoded_grid
    configurations = sorted(set(tuple(p[:3]) for p in settings))
    for base, ids in decoded_grid("cellpose", maps[:3], configurations):
        variants = [tuple(p) for p in settings if tuple(p[:3]) == base]
        if kind not in {"boundary", "metric", "frozen_rag"}:
            yield base, ids
            continue
        graph = interfaces(ids, maps[0], maps[3] if kind == "boundary" else None, vectors)
        for params in variants:
            yield params, merge(ids, graph, params[3], params[4])


def calibrate(net, run, draws, cfg, digest):
    from bench_inputs import cem_items
    from frontier_eval import instance_repeat, write_csv
    from model import atomic
    find = run / "locked.json"
    if find.exists():
        locked = json.loads(find.read_text())
        assert locked["weights_sha256"] == digest and locked["domain"] == draws.domain
        return tuple(locked["params"])
    selected = [(group, key) for group, keys in cem_items()
                for key,_ in sorted(keys, key=lambda r:hashlib.sha256(f"{SEED}/{r[0]}".encode()).hexdigest())[:6]]
    assert len(selected) == len(set(selected)) == 175
    options = list(product(*cfg["grid"]["cellpose"]))
    if net.kind == "boundary":
        options = [p+(.55,b) for p in options for b in (.30,.50)]
    elif net.kind in ("metric", "frozen_rag"):
        options = [p+(s,1.) for p in options for s in (.65,.80)]
    grid = defaultdict(lambda: defaultdict(list))

    def accumulate(domain, group, image, truth, valid=None, neighbors=None):
        maps, vecs = predict(net, image, neighbors)
        if valid is not None:
            truth = np.where(valid, truth, 0)
        for params, ids in decoded(maps, vecs, net.kind, options):
            score = instance_repeat.score(truth, ids if valid is None else np.where(valid,ids,0))
            grid[params][domain,group].append((score["PQ"],score["AP_75"]))

    for group,key in selected:
        accumulate("cem", group, *draws.reader(group,key))
    if draws.domain == "joint":
        source = me.source(draws.val)
        assert source["img"].shape[0] == 100
        for z in range(100):
            near = get_neighbors(source["img"], z) if net.kind == "z" else None
            accumulate("me2", draws.val["id"], np.asarray(source["img"][z]), np.asarray(source["mito"][z]),
                       np.asarray(source["mask"][z]) != 0 if "mask" in source else None, near)
    rows = []
    for params, parts in grid.items():
        assert sum(len(v) for (d,_),v in parts.items() if d == "cem") == 175
        domains = sorted({d for d,_ in parts})
        def score(d,j):
            return mean(mean(s[j] for s in values) for (tag,_),values in parts.items() if tag == d)
        rows.append(dict(params=params, PQ=mean(score(d,0) for d in domains),
                         AP75=mean(score(d,1) for d in domains), **{d+"_PQ":score(d,0) for d in domains}))
    rows.sort(key=lambda r:(-r["PQ"], -r["AP75"], r["params"]))
    assert len(rows) == len(options)
    write_csv(run / "validation_grid.csv", rows)
    locked = dict(params=rows[0]["params"], weights_sha256=digest, domain=draws.domain,
                  cem_views=selected, me2_validation=draws.val["id"] if draws.domain == "joint" else None)
    atomic(find, locked)
    return tuple(locked["params"])


def get_neighbors(stack, z, length=None):
    length = stack.shape[0] if length is None else length
    return tuple(np.asarray(stack[q]) for q in (max(0,z-1), min(length-1,z+1)))


def get_pyra():
    import frontier_pyra_backfill as py
    header = json.loads((py.OUTPUT/"label_memmap.json").read_text())
    for entry in header.values():
        entry["shape"] = tuple(entry["shape"])
    prepared = json.loads((py.SOURCE/"prepared.json").read_text())
    gt, roi = (np.memmap(py.SOURCE/(name+".nii"), mode="r", **header[name]) for name in ("gt","mask"))
    raw = np.load(py.SOURCE/"raw_native_uint8.npy", mmap_mode="r")
    assert raw.shape == (500,4096,4096) and len(prepared["annotated_z"]) == 500
    def planes():
        for z in prepared["annotated_z"]:
            lab = np.asarray(gt[:,:,z])
            valid = np.asarray(roi[:,:,z]) > 0
            if prepared["transpose_xy"]:
                lab, valid = lab.T, valid.T
            yield py.CASE, z, raw[z], lab, valid, True
    return py.CASE, raw, planes()


@torch.inference_mode()
def evaluate(run, net, draws, cfg, reference=None):
    import bench_inputs
    from frontier_eval import Case, benchmark_cases, score_plane, summarize, write_csv
    from model import atomic, sha
    if (run / "DONE.json").exists():
        return
    net.eval()
    weights_dir = reference if reference is not None else run
    checkpoint = weights_dir / "best.pt"
    trained = json.loads((weights_dir / "trained.json").read_text())
    assert trained["step"] == 40000 and trained["weights_sha256"] == sha(checkpoint)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if reference is not None:
        net.head.load_state_dict(weights)
    else:
        net.restore(weights)
    del weights
    bench_inputs.cem_read = draws.reader
    params = calibrate(net, run, draws, cfg, trained["weights_sha256"])
    pyra_key, pyra_raw, pyra_planes = get_pyra()
    all_cases = list(benchmark_cases())
    all_cases.extend(Case(s,g,k,p) for s,g,k,p in bench_inputs.datasets() if s == "cem_validation")
    all_cases.append(Case("me2", "ME2-Pyra", pyra_key, pyra_planes))
    volumes = {r["id"]:r for r in draws.test}
    mb = {r["id"]:r for r in bench_inputs.read(bench_inputs.MB/"MB1_benchmark_manifest.json")["entries"]}
    save = run / "cases"
    save.mkdir(exist_ok=True)
    for case in all_cases:
        dest = save / f"{case.split}__{case.key}.jsonl"
        if dest.exists():
            continue
        stack, length = None, None
        if net.kind == "z":
            if case.key in volumes:
                stack = me.source(volumes[case.key])["img"]
            elif case.key == pyra_key:
                stack = pyra_raw
            elif case.key in mb and case.group.casefold().replace("-","").replace("_","") != "tem100":
                row = mb[case.key]
                if "tem" not in case.key.lower():
                    stack = bench_inputs.Planes(row["image_path"], row["shape_zyx"])
                    length = row["shape_zyx"][0]
        pending = dest.with_suffix(".partial")
        seen = set()
        if pending.exists():
            with pending.open() as f:
                seen = {json.loads(line)["z"] for line in f}
        with pending.open("a", buffering=1) as f:
            for key,z,image,gt,valid,_ in case.planes:
                if int(z) in seen:
                    continue
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                begin = time.perf_counter()
                neighbors = get_neighbors(stack,z,length) if stack is not None else None
                maps,vectors = predict(net,image,neighbors)
                fg = maps[0] > cfg["inference"]["semantic_threshold"]
                ids = next(decoded(maps,vectors,net.kind,[params]))[1] if gt is not None else fg.astype(np.uint8)
                torch.cuda.synchronize()
                elapsed = 1000 * (time.perf_counter()-begin)
                result = score_plane(fg,ids,gt,valid)
                f.write(json.dumps(dict(split=case.split,group=case.group,case=key,z=int(z),
                                        ms_per_slice=elapsed,peak_gib=torch.cuda.max_memory_allocated()/2**30,
                                        **result), allow_nan=False)+"\n")
                del maps, vectors, ids
        if isinstance(stack, bench_inputs.Planes):
            stack.close()
        pending.replace(dest)
        print("evaluated", case.split, case.key, flush=True)
    summarize(run, expected={"mb1":(2595,7),"me2":(5602,11),"hq":(20,None),"cem_validation":(1424,None)})
    import csv
    with (run/"summary.csv").open() as f:
        scores = list(csv.DictReader(f))
    me_rows = [x for x in scores if x["split"] == "me2" and x["group"] != "ALL"]
    me_all = next(x for x in scores if x["split"] == "me2" and x["group"] == "ALL")
    me_all["group"] = "ALL_11_VOLUME"
    mapping = {r["id"]:r["me2"] for r in draws.test} | {pyra_key:"ME2-Pyra"}
    from wave_b_summary import aggregate, with_rates
    ten = [r for r in me_rows if r["group"] != pyra_key]
    subsets = [aggregate([r for r in me_rows if mapping[r["group"]] == name], name)
               for name in sorted(set(mapping.values()))]
    assert len(subsets) == 8 and sum(int(r["n"]) for r in ten) == 5102
    header = scores + [aggregate(ten, "ALL_10_VOLUME"), *subsets, aggregate(subsets, "ALL_8_SUBSET")]
    write_csv(run/"metrics.csv", [with_rates(row) for row in header])
    atomic(run/"DONE.json", {"counts":{"mb1":2595,"me2":5602,"hq":20,"cem_validation":1424},
                             "weights_sha256":trained["weights_sha256"]})
