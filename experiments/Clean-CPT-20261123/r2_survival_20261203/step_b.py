"""Frozen and top-four-LoRA BoundaryFlow with paired decoder seeds."""
import argparse
import json
import os
import shutil

import torch

from r2_common import HERE, WAVEB, builder, read, wb
from wave_b_eval import evaluate


class BoundaryLoRA(wb.System):
    def __init__(self,base):
        super().__init__(base,"boundary")
        for block in self.enc.blocks[20:24]:
            for name in ("qkv","proj"):
                setattr(block.attn,name,wb.LoRA(getattr(block.attn,name)))

    def features(self,x):
        self.enc.eval()
        with torch.autocast("cuda",dtype=torch.bfloat16):
            feats=self.enc.get_intermediate_layers(x.repeat(1,3,1,1),n=[5,11,17,23],reshape=True)
        assert len(feats)==4 and all(f.shape[-2:]==(16,16) for f in feats)
        return feats

    def groups(self,lr):
        adapters=[p for p in self.enc.parameters() if p.requires_grad]
        assert len(adapters)==16
        return super().groups(lr)+[{"params":adapters,"base_lr":1e-4}]


def run(backbone,kind,domain,seed):
    from model import atomic,sha
    variant=f"{backbone}_{kind}_{domain}_seed{seed}"
    original=HERE/"step_b"/variant
    repair=os.environ.get("R2_REPAIR_PYRA")=="1"
    out=(HERE/"pyra_rescore"/variant) if repair else original
    out.mkdir(parents=True,exist_ok=True)
    if (original/"DONE.json").exists():
        return
    if repair:
        assert (original/"trained.json").is_file()
        for name in ("best.pt","trained.json","smoke"):
            path=out/name
            if not path.exists():
                path.symlink_to(original/name)
        (out/"cases").mkdir(exist_ok=True)
        for source_file in (original/"cases").glob("*.jsonl"):
            target=out/"cases"/source_file.name
            if "me2-pyra_test01" in source_file.name or (target.exists() and not target.is_symlink()):
                continue
            try:
                keys=set()
                for line in source_file.read_text().splitlines():
                    row=json.loads(line)
                    key=(row["split"],row["case"],row["z"])
                    if key in keys:
                        raise ValueError(f"duplicate slice {key}")
                    keys.add(key)
                if not keys:
                    raise ValueError("empty shard")
            except (ValueError,KeyError) as error:
                if target.is_symlink():
                    target.unlink()
                print("rescore damaged shard",source_file.name,error,flush=True)
            else:
                if not target.exists():
                    target.symlink_to(source_file)
    trainer,build,cfg=builder(out,f"Clean-{backbone}_100k",seed)
    draws=wb.Draws("boundary",domain,trainer)
    draws.protocol.update(decoder_seed=seed,method=kind,training_inputs="shared fixed seed 20261014")
    source=WAVEB/"runs"/domain/"Exp3A_HeadDB_BoundaryFlow/locked.json"
    locked=read(source)
    assert locked["domain"]==domain
    atomic(out/"design.json",dict(backbone=backbone,kind=kind,domain=domain,decoder_seed=seed,
                                  protocol=draws.protocol,inherited_postprocess=locked["params"],
                                  source_lock_sha256=sha(source)))

    def system():
        base,helper=build("cellpose")
        return (BoundaryLoRA(base) if kind=="LoRA4" else wb.System(base,"boundary")),helper

    smoke=out/"smoke"
    if not (smoke/"SMOKE_PASS.json").exists():
        probe,helper=system()
        wb.train(smoke,probe,draws,cfg,helper,12)
        if kind=="LoRA4":
            assert all(p.grad is not None for p in probe.enc.parameters() if p.requires_grad)
            assert any(p.detach().ne(0).any() for n,p in probe.enc.named_parameters()
                       if p.requires_grad and n.endswith("up.weight"))
        del probe
        torch.cuda.empty_cache()
    net,helper=system()
    wb.train(out,net,draws,cfg,helper,0)
    saved=read(out/"trained.json")
    if kind=="LoRA4":
        state=torch.load(out/"best.pt",map_location="cpu",weights_only=True)
        changes=[p for n,p in state["lora"].items() if n.endswith("up.weight")]
        assert len(changes)==8 and all(p.ne(0).any() for p in changes)
    atomic(out/"locked.json",dict(params=locked["params"],weights_sha256=saved["weights_sha256"],
                                 domain=domain,inherited_from="matching Wave B BoundaryFlow validation lock",
                                 validation_sources=["CEM-val"] if domain=="cem" else ["CEM-val","ME2-val"]))
    evaluate(out,net,draws,cfg)
    if repair:
        for name in ("metrics.csv","DONE.json"):
            temporary=original/(name+".pyra_repair")
            shutil.copyfile(out/name,temporary)
            temporary.replace(original/name)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("backbone",choices=("C0","C1"))
    p.add_argument("kind",choices=("Frozen","LoRA4"))
    p.add_argument("domain",choices=("joint","cem"))
    p.add_argument("seed",type=int,choices=(20261014,20261015,20261016))
    p.add_argument("gpu",type=int)
    a=p.parse_args()
    torch.set_num_threads(2)
    from r2_slots import worker_guard
    worker_guard(a.gpu)
    run(a.backbone,a.kind,a.domain,a.seed)
