"""Wave B training with the locked joint Head D draw ledger."""
import argparse
import contextlib
import hashlib
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from scipy import ndimage as ndi
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
FRONTIER = Path(os.environ.get("WAVEB_FRONTIER", HERE.parents[3]))
sys.path[:0] = [str(FRONTIER), str(FRONTIER / "mitoem2_indomain_vs_usam2")]
import mitoem2_indomain as me

SEED, STEPS, BATCH = 20261014, 40000, 4
ARMS = {
    "Exp2B_RoPE512_HeadD": ("large", "Clean-C0_100k"),
    "Exp2C_DualFOV_HeadD": ("dual", "Clean-C0_100k"),
    "Exp3A_HeadDB_BoundaryFlow": ("boundary", "Clean-C0_100k"),
    "Exp3B_HeadE_FlowMetricRAG": ("metric", "Clean-C0_100k"),
    "Exp4A_LoRA_Top4_HeadD_C0": ("lora", "Clean-C0_100k"),
    "Exp4A_LoRA_Top4_HeadD_C1": ("lora", "Clean-C1_100k"),
    "Exp4B_Context2p5D_HeadD": ("z", "Clean-C0_100k"),
}


def gpu_guard(index):
    row = subprocess.check_output(["nvidia-smi", "-i", str(index),
                                   "--query-gpu=uuid,memory.used,memory.total",
                                   "--format=csv,noheader,nounits"], text=True)
    uuid, used, total = [x.strip() for x in row.split(",")]
    active = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid",
                                      "--format=csv,noheader"], text=True).splitlines()
    assert uuid == os.environ["CUDA_VISIBLE_DEVICES"] and int(used) < 500
    assert uuid not in [x.strip() for x in active] and torch.cuda.device_count() == 1
    cap_mib = min(16384, int(total) - int(used) - 3072)
    torch.cuda.set_per_process_memory_fraction(cap_mib / int(total))
    print(f"physical GPU {index} {uuid}, {used} MiB initially used, cap {cap_mib} MiB", flush=True)


def normalize(raw):
    return (raw.astype(np.float32) / 255 - .5) / .25


def numbered(labels, valid):
    values, inv = np.unique(labels[valid], return_inverse=True)
    ids = np.full(labels.shape, -1, np.int32)
    ids[valid] = inv.ravel() + (int(values[0] != 0) if len(values) else 0)
    return ids


def crop(array, y, x, size, ignore=None):
    h, w = array.shape[-2:]
    starts = (max(y, 0), max(x, 0))
    ends = (min(y + size, h), min(x + size, w))
    padding = ((starts[0] - y, y + size - ends[0]),
               (starts[1] - x, x + size - ends[1]))
    region = np.asarray(array[starts[0]:ends[0], starts[1]:ends[1]])
    if ignore is None:
        return np.pad(region, padding, mode="reflect")
    return np.pad(region, padding, constant_values=ignore)


def plane_crop(volume, z, y, x, size, ignore=None):
    class Section:
        shape = volume.shape[-2:]
        def __getitem__(self, key):
            return volume[(z,) + key]
    return crop(Section(), y, x, size, ignore)


def boundary_targets(ids):
    valid = ids >= 0
    boundary = np.zeros(ids.shape, bool)
    contact = np.zeros(ids.shape, bool)
    for a, b in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        different = valid[a] & valid[b] & (ids[a] != ids[b])
        touching = different & (ids[a] > 0) & (ids[b] > 0)
        boundary[a] |= different
        boundary[b] |= different
        contact[a] |= touching
        contact[b] |= touching
    return ndi.binary_dilation(boundary) & valid, ndi.binary_dilation(contact) & (ids > 0)


class Draws:
    def __init__(self, kind, domain, trainer):
        import heads_data
        from wave_cem_replay import patch
        from heads_targets import instance_target
        self.reader, replay = patch(trainer, heads_data)
        self.cem = replay()
        self.kind, self.domain, self.target = kind, domain, instance_target
        train, self.val, self.test, self.excluded = me.splits()
        self.groups = [me.source(row) for row in train] if domain == "joint" else []
        assert self.cem.image_count == 20447
        self.protocol = dict(seed=SEED, updates=STEPS, effective_batch=BATCH, domain=domain,
                             draw_schedule=["cem", "me2", "cem", "me2"] if self.groups else ["cem"] * 4,
                             cem_manifest_sha=self.cem.prefix_sha, me2_train_ids=[r["id"] for r in train] if self.groups else [],
                             num_train_planes=self.cem.image_count + sum(g["img"].shape[0] for g in self.groups))

    def draw(self, index):
        is_cem = self.domain == "cem" or index % 2 == 0
        i = index if self.domain == "cem" else index // 2
        context = None
        if is_cem:
            _, group, name, _, y, x, fy, fx = self.cem.draws[i]
            raw, ids = self.cem.crop(i)
            if self.kind in ("large", "dual"):
                image, labels = self.reader(group, name)
                larger = crop(image, y-128, x-128, 512)
                if self.kind == "dual":
                    context = larger
                else:
                    valid = crop(np.ones(image.shape, bool), y-128, x-128, 512, False)
                    lab = crop(labels, y-128, x-128, 512, 0)
                    raw, ids = larger, numbered(lab, valid)
        else:
            rng = np.random.default_rng(np.random.SeedSequence([SEED, i, 1]))
            volume = int(rng.integers(len(self.groups)))
            g = self.groups[volume]
            depth, h, w = g["img"].shape
            for _ in range(512):
                z, y, x = map(int, (rng.integers(depth), rng.integers(h-255), rng.integers(w-255)))
                region = np.s_[z, y:y+256, x:x+256]
                valid = np.asarray(g["mask"][region]) != 0 if "mask" in g else np.ones((256, 256), bool)
                if valid.any():
                    break
            else:
                raise RuntimeError(f"no valid ME2 tile for draw {i}")
            fy, fx = int(rng.integers(2)), int(rng.integers(2))
            raw, ids = np.asarray(g["img"][region]), numbered(np.asarray(g["mito"][region]), valid)
            if self.kind in ("large", "dual"):
                larger = plane_crop(g["img"], z, y-128, x-128, 512)
                if self.kind == "dual":
                    context = larger
                else:
                    labels = plane_crop(g["mito"], z, y-128, x-128, 512, 0)
                    known = plane_crop(g["mask"], z, y-128, x-128, 512, 0) != 0 if "mask" in g else (
                        (np.arange(y-128, y+384)[:, None] >= 0) &
                        (np.arange(y-128, y+384)[:, None] < h) &
                        (np.arange(x-128, x+384)[None, :] >= 0) &
                        (np.arange(x-128, x+384)[None, :] < w))
                    raw, ids = larger, numbered(labels, known)
            elif self.kind == "z":
                context = np.stack([np.asarray(g["img"][nz, y:y+256, x:x+256])
                                    for nz in (max(0, z-1), min(depth-1, z+1))])
        if not is_cem or self.kind == "large":
            raw, ids = self.flip(raw, fy, fx), self.flip(ids, fy, fx)
        if context is not None:
            context = self.flip(context, fy, fx)
        labels = np.ascontiguousarray(ids)
        boundary, contact = boundary_targets(labels) if self.kind == "boundary" else (None, None)
        return (np.where(ids >= 0, normalize(raw), 0), labels, self.target("cellpose", labels),
                None if context is None else np.ascontiguousarray(normalize(context)), boundary, contact)

    @staticmethod
    def flip(a, y, x):
        return a[..., ::-1 if y else 1, ::-1 if x else 1]


class LoRA(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.in_features = original.in_features
        self.out_features = original.out_features
        self.down = nn.Linear(original.in_features, 8, bias=False, device=original.weight.device)
        self.up = nn.Linear(8, original.out_features, bias=False, device=original.weight.device)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.original(x) + 2 * self.up(self.down(x))


class Gate(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.inputs = inputs
        self.weight = nn.Conv2d(1024 * inputs, 1024, 1, groups=1024)

    def forward(self, center, first, last=None):
        if self.inputs == 2:
            # Interleave streams within each channel's convolution group.
            pair = torch.stack((center, first), dim=2).flatten(1, 2)
            return center + self.weight(pair).sigmoid() * first
        neighbors = .5 * (first + last) - center
        triple = torch.stack((center, first, last), dim=2).flatten(1, 2)
        return center + self.weight(triple).sigmoid() * neighbors


class System(nn.Module):
    def __init__(self, base, kind):
        super().__init__()
        self.kind = kind
        self.enc, self.head = base.enc, base.head
        self.extra = nn.ModuleDict()
        if kind in ("dual", "z"):
            self.extra["gates"] = nn.ModuleList(Gate(2 if kind == "dual" else 3) for _ in range(4))
        if kind == "boundary":
            self.extra["boundary"] = nn.Conv2d(32, 1, 1)
        if kind in ("boundary", "frozen_rag"):
            rng = np.random.default_rng(20261014)
            projection = np.linalg.qr(rng.standard_normal((1024, 64)))[0].astype(np.float32)
            self.register_buffer("affinity_projection", torch.from_numpy(projection), persistent=False)
        if kind == "metric":
            self.extra["embedding"] = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1),
                                                    nn.GroupNorm(8, 32), nn.GELU(), nn.Conv2d(32, 32, 1))
        if kind == "lora":
            for block in self.enc.blocks[20:24]:
                for name in ("qkv", "proj"):
                    setattr(block.attn, name, LoRA(getattr(block.attn, name)))
        self.extra.cuda()
        if kind in ("boundary", "frozen_rag"):
            self.affinity_projection = self.affinity_projection.cuda()

    def features(self, x):
        self.enc.eval()
        ctx = contextlib.nullcontext() if self.kind == "lora" else torch.no_grad()
        with ctx, torch.autocast("cuda", dtype=torch.bfloat16):
            feats = self.enc.get_intermediate_layers(x.repeat(1, 3, 1, 1), n=[5, 11, 17, 23], reshape=True)
        assert len(feats) == 4 and all(f.shape[-2:] == (x.shape[-2] // 16, x.shape[-1] // 16) for f in feats)
        return feats

    def forward(self, x, context, affinity=False):
        feats = self.features(x)
        if self.kind == "dual":
            macro = self.features(F.interpolate(context, (256, 256), mode="bilinear", align_corners=False))
            feats = [g(f.float(), F.interpolate(c[:, :, 4:12, 4:12].float(), (16, 16),
                                               mode="bilinear", align_corners=False))
                     for g, f, c in zip(self.extra["gates"], feats, macro)]
        if self.kind == "z" and context:
            idx = torch.tensor(list(context), device=x.device)
            n = len(idx)
            neighbors = self.features(torch.cat([torch.stack([pair[j] for pair in context.values()])[:, None]
                                                 for j in range(2)]))
            feats = [f.float().index_copy(0, idx, g(f[idx].float(), other[:n].float(), other[n:].float()))
                     for g, f, other in zip(self.extra["gates"], feats, neighbors)]
        if self.kind == "large" and self.training:
            from torch.utils.checkpoint import checkpoint
            decoded = checkpoint(self.head.decoder, feats, x, use_reentrant=False)
        else:
            decoded = self.head.decoder(feats, x)
        maps = [self.head.fg(decoded), self.head.flow(decoded)]
        vectors = None
        if self.kind == "boundary":
            maps.append(self.extra["boundary"](decoded))
        if affinity and self.kind in ("boundary", "frozen_rag"):
            vectors = F.normalize((feats[-1].float().permute(0, 2, 3, 1) @
                                   self.affinity_projection).permute(0, 3, 1, 2))
        if self.kind == "metric":
            vectors = F.normalize(self.extra["embedding"](decoded), dim=1)
        return torch.cat(maps, dim=1), vectors

    def groups(self, lr):
        groups = [{"params": list(self.head.parameters()) + list(self.extra.parameters()), "base_lr": lr}]
        if self.kind == "lora":
            groups.append({"params": [p for p in self.enc.parameters() if p.requires_grad], "base_lr": 1e-4})
        return groups

    def state(self):
        return {"head": self.head.state_dict(), "extra": self.extra.state_dict(),
                "lora": {k: p for k, p in self.enc.named_parameters() if p.requires_grad}}

    def restore(self, data):
        self.head.load_state_dict(data["head"])
        self.extra.load_state_dict(data["extra"])
        current = dict((k, p) for k, p in self.enc.named_parameters() if p.requires_grad)
        assert current.keys() == data["lora"].keys()
        with torch.no_grad():
            for k, p in current.items():
                p.copy_(data["lora"][k])


def metric_loss(embeddings, ids):
    terms = []
    for embedding, labels in zip(embeddings, ids):
        keep = labels > 0
        if not bool(keep.any()):
            continue
        keys, inverse, count = torch.unique(labels[keep], return_inverse=True, return_counts=True)
        points = embedding[:, keep].T.contiguous()
        centers = points.new_zeros(len(keys), points.shape[-1]).index_add(0, inverse, points) / count[:, None]
        distances = (points - centers[inverse]).norm(dim=1)
        pull = (distances - .3).relu().square()
        pull = (points.new_zeros(len(keys)).index_add(0, inverse, pull) / count).mean()
        push = (1.2 - torch.pdist(centers)).relu().square().mean() if len(keys) > 1 else pull * 0
        terms.append(pull + push)
    return torch.stack(terms).mean() if terms else embeddings.sum() * 0


def train(run, net, draws, cfg, helper, probe_steps):
    from model import atomic, semantic, sha
    from train_heads import safe_save
    from heads_targets import init_diffusion
    run.mkdir(parents=True, exist_ok=True)
    if (run / "trained.json").exists() and not probe_steps:
        return
    init_diffusion()
    cfg_opt = cfg["optimizer"]
    groups = net.groups(cfg["heads"]["cellpose"]["lr"])
    opt = torch.optim.AdamW(groups, betas=tuple(cfg_opt["betas"]), weight_decay=cfg_opt["weight_decay"])
    frozen = {k: v for k, v in net.enc.state_dict().items()
              if k not in {n for n, p in net.enc.named_parameters() if p.requires_grad}}
    encoder_hash = helper.state_hash(frozen)
    protocol = draws.protocol | dict(encoder_sha256=cfg["encoder_sha256"], kind=net.kind,
                                     size=512 if net.kind == "large" else 256,
                                     microbatch=1 if net.kind == "large" else 4)
    atomic(run / "protocol.json", protocol)
    start, spent = 0, 0.
    ck = run / "state.pt"
    if ck.exists() and not probe_steps:
        state = torch.load(ck, map_location="cpu", weights_only=True)
        assert state["protocol"] == protocol
        net.restore(state["weights"])
        opt.load_state_dict(state["optimizer"])
        start, spent = state["step"], state["seconds"]
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
    net.train()
    net.enc.eval()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    end = probe_steps or STEPS
    recent = []
    result = json.loads((run/"progress.json").read_text()) if start == end else None
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = [pool.submit(draws.draw, start * BATCH + j) for j in range(BATCH)] if start < end else []
        for step in range(start, end):
            samples = [row.result() for row in pending]
            if step + 1 < end:
                pending = [pool.submit(draws.draw, (step + 1) * BATCH + j) for j in range(BATCH)]
            image, labels, flow, contexts, bnd, contact = zip(*samples)
            image = torch.from_numpy(np.stack(image)).cuda()[:, None]
            labels = torch.from_numpy(np.stack(labels)).cuda()
            target = torch.from_numpy(np.stack(flow)).cuda()
            valid, fg = labels >= 0, labels > 0
            opt.zero_grad(set_to_none=True)
            n = protocol["microbatch"]
            preds, embs = [], []
            for i in range(0, BATCH, n):
                if net.kind == "dual":
                    context = torch.from_numpy(np.stack(contexts[i:i+n])).cuda()[:, None]
                else:
                    context = {j: torch.from_numpy(a).cuda() for j, a in enumerate(contexts[i:i+n]) if a is not None}
                out, emb = net(image[i:i+n], context)
                preds.append(out)
                if emb is not None:
                    embs.append(emb)
            out = torch.cat(preds)
            assert out.shape == (4, 4 if net.kind == "boundary" else 3, *labels.shape[-2:])
            weight = fg.float()
            terms = {"foreground": semantic(out[:, 0], fg.float(), valid)}
            if net.kind == "boundary":
                weight = weight + torch.from_numpy(np.stack(contact)).cuda()
                terms["boundary"] = semantic(out[:, 3], torch.from_numpy(np.stack(bnd)).cuda().float(), valid)
            terms["flow"] = cfg["cellpose"]["flow_weight"] * (
                ((out[:, 1:3] - target).square() * weight[:, None]).sum() / (2 * weight.sum().clamp_min(1)))
            if net.kind == "metric":
                terms["embedding"] = metric_loss(torch.cat(embs), labels)
            loss = sum(terms.values())
            loss.backward()
            assert all(p.grad is None for p in net.enc.parameters() if not p.requires_grad)
            params = [p for group in groups for p in group["params"]]
            torch.nn.utils.clip_grad_norm_(params, 12, error_if_nonfinite=True)
            for group in opt.param_groups:
                warm = min(1, (step + 1) / cfg_opt["warmup_updates"])
                minimum = cfg_opt["min_lr_multiplier"]
                group["lr"] = group["base_lr"] * warm * (minimum + (1-minimum)*.5*(1+math.cos(math.pi*step/STEPS)))
            opt.step()
            val = float(loss.detach())
            assert math.isfinite(val)
            recent.append(val)
            number = step + 1
            if number == 1 or number % (10 if probe_steps else 100) == 0 or number == end:
                result = dict(step=number, seconds=spent+time.monotonic()-t0,
                              loss=float(np.median(recent[-100:])), exposures=number*BATCH,
                              peak_gib=torch.cuda.max_memory_allocated()/2**30,
                              reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                              terms={k: float(v.detach()) for k, v in terms.items()})
                atomic(run / "progress.json", result)
                print(json.dumps(result), flush=True)
            if number % 2500 == 0 and not probe_steps and number < end:
                safe_save(dict(weights=net.state(), optimizer=opt.state_dict(), protocol=protocol, step=number,
                               seconds=spent+time.monotonic()-t0, rng=torch.get_rng_state(),
                               cuda_rng=torch.cuda.get_rng_state()), ck)
    assert encoder_hash == helper.state_hash(frozen) and cfg["encoder_sha256"] == sha(Path(cfg["encoder"]))
    if net.kind == "lora":
        assert any(p.grad is not None and bool(p.detach().ne(0).any())
                   for k, p in net.enc.named_parameters() if p.requires_grad and k.endswith("up.weight"))
    if probe_steps:
        atomic(run / "SMOKE_PASS.json", result | {"frozen_weights_verified": True})
    else:
        weights = run / "best.pt"
        safe_save(net.state(), weights)
        atomic(run / "trained.json", result | {"weights_sha256": sha(weights), "frozen_weights_verified": True})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=(*ARMS, "Joint_C0_FrozenDINO_RAG"))
    parser.add_argument("domain", choices=("joint", "cem"))
    parser.add_argument("gpu", type=int, choices=range(4))
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    gpu_guard(args.gpu)
    reference = args.arm == "Joint_C0_FrozenDINO_RAG"
    kind, backbone = ("frozen_rag", "Clean-C0_100k") if reference else ARMS[args.arm]
    run = HERE / "runs" / args.domain / args.arm
    run.mkdir(parents=True, exist_ok=True)
    import wave_train_v1 as wave
    wave.ROOT = run
    trainer, build, _, cfg = wave.configure(backbone, "cellpose")
    draws = Draws(kind, args.domain, trainer)
    def new_system():
        base, helper = build("cellpose")
        return System(base, kind), helper
    if reference:
        from wave_b_eval import evaluate
        net, _ = new_system()
        old = FRONTIER/"joint_cem_me2_20261202/runs/Clean-C0_100k/cellpose"
        evaluate(run, net, draws, cfg, reference=old)
        return
    probe = run / "smoke"
    if not (probe / "SMOKE_PASS.json").exists():
        net, helper = new_system()
        train(probe, net, draws, cfg, helper, 12)
        from wave_b_eval import predict
        central = np.full((391, 407), 127, np.uint8)
        with torch.inference_mode():
            result = predict(net.eval(), central, (central, central) if kind == "z" else None)
        assert result[0].shape[-2:] == central.shape and np.isfinite(result[0]).all()
        del net, result
        torch.cuda.empty_cache()
    if args.smoke_only:
        return
    net, helper = new_system()
    train(run, net, draws, cfg, helper, 0)
    from wave_b_eval import evaluate
    evaluate(run, net, draws, cfg)


if __name__ == "__main__":
    sys.modules["wave_b"] = sys.modules[__name__]
    main()
