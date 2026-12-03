"""Fixed-data batch size and optimizer-update ablation of Joint Clean-C0."""
import argparse
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys

HERE = Path(__file__).resolve().parent
FRONTIER = Path(os.environ.get("ABLATION_FRONTIER", HERE.parents[2]))
JOINT = FRONTIER/"joint_cem_me2_20261202"
WAVEB = FRONTIER/"experiments/Clean-CPT-20261123/instance_topology_20261203/waveB_mechanisms"
BASELINE = "Clean-C0_100k"
ARMS = ("panoptic", "cellpose")
MATRIX = {"B8_S40k":(8,40000), "B4_S80k":(4,80000),
          "B8_S80k":(8,80000), "B16_S40k":(16,40000)}
sys.path[:0] = [str(JOINT), str(FRONTIER), str(WAVEB)]


def gpu_guard(index):
    import torch
    uuid, free, total = map(str.strip, subprocess.check_output(
        ["nvidia-smi","-i",str(index),"--query-gpu=uuid,memory.free,memory.total",
         "--format=csv,noheader,nounits"],text=True).split(","))
    data = subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid",
                                    "--format=csv,noheader"],text=True)
    for item in data.splitlines():
        card, pid = map(str.strip,item.split(","))
        if card == uuid:
            cmd = (Path("/proc")/pid/"cmdline").read_bytes().split(b"\0")
            assert any(arg.endswith(b"/waveB_mechanisms/wave_b.py") for arg in cmd), (index,pid)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == uuid and torch.cuda.device_count() == 1
    assert int(free) >= 10*1024
    limit = 6*1024
    torch.cuda.set_per_process_memory_fraction(limit/int(total), device=0)
    print(f"{socket.gethostname()} GPU {index} {uuid} free {free} MiB cap {limit} MiB",flush=True)


def configured(arm, variant, gpu):
    import numpy as np
    import joint_cem_me2 as joint

    old = JOINT/"runs"/BASELINE/arm
    history = json.loads((old/"trained.json").read_text())
    prior = json.loads((old/"protocol.json").read_text())
    assert (history["batch"],history["step"],history["exposures"],history["lr"]) == (4,40000,160000,.0001)
    assert prior["seed"] == 20261014 and prior["draw_schedule"] == ["cem","me2","cem","me2"]
    joint.HERE = HERE/variant
    trainer, build, run, cfg, val, reader = joint.configure(BASELINE,arm,gpu)
    from heads_data import CEMDraws
    from heads_targets import instance_target
    from mixture import C
    from model import atomic, read, sha
    assert sha(old/"best.pt") == history["weights_sha256"]
    assert cfg["encoder_sha256"] == prior["encoder_sha256"]
    assert cfg["heads"][arm]["steps"] == 40000 and cfg["heads"][arm]["batch"] == 4
    joint_draws = trainer.CEMDraws
    batch, steps = MATRIX[variant]
    protocol = read(run/"protocol.json")
    assert protocol["global_draw_sha256"] == prior["global_draw_sha256"]
    cfg["heads"] = cfg["heads"] | {arm:cfg["heads"][arm] | {"batch":batch,"steps":steps}}
    atomic(run/"resolved_ablation.json", protocol | dict(
        batch_size=batch, grad_accum=1, fit_steps=steps, total_samples=batch*steps,
        optimizer=cfg["optimizer"], learning_rate=cfg["heads"][arm]["lr"], cosine_horizon=steps,
        actual_reference={"batch_size":4,"fit_steps":40000,"total_samples":160000},
        cem_continuation="historical CEMDraws.generate using seed and absolute CEM stream index",
        observer_steps=[40000,80000] if steps == 80000 else [40000],
        host=socket.gethostname(), physical_gpu=gpu))

    class Continuation(CEMDraws):
        def __init__(self):
            self.groups = read(C/"manifest.json")
            self.collections = sorted(set(self.groups["groups"])-set(self.groups["validation"]))

        def full(self, g, n):
            return reader(g,n)

    class ExactJoint(joint_draws):
        def __init__(self):
            super().__init__()
            self.continuation = Continuation()
            for idx in (0,6,54,108,111,112,13793,79999,159999):
                before = self.cem.crop(idx)
                after = self.continuation.generate(idx)
                assert all(np.array_equal(a,b) for a,b in zip(before,after)), idx

        def sample(self, actual_arm, index):
            offset = index//2
            if index%2 or offset < len(self.cem.draws):
                return super().sample(actual_arm,index)
            raw, labels = self.continuation.generate(offset)
            return raw, labels, instance_target(actual_arm, labels)

    trainer.CEMDraws = ExactJoint
    save = trainer.safe_save
    milestone = run/"model_step40000.pt"

    def commit(payload,destination):
        if steps == 80000 and destination.name == "state.pt" and payload.get("step") == 40000:
            save(payload["weights"],milestone)
            atomic(run/"checkpoint_step40000.json",dict(step=40000,weights_sha256=sha(milestone)))
        save(payload,destination)

    trainer.safe_save = commit
    return trainer, build, run, cfg, val, reader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm",choices=ARMS)
    parser.add_argument("variant",choices=MATRIX)
    parser.add_argument("gpu",choices=range(4),type=int)
    args = parser.parse_args()
    gpu_guard(args.gpu)
    trainer, build, run, cfg, val, reader = configured(args.arm,args.variant,args.gpu)
    if not (run/"smoke_pass.json").exists():
        trainer.train(args.arm,True)
    if not (run/"trained.json").exists():
        trainer.train(args.arm,False)
    from ablation_eval import run_evaluation
    run_evaluation(args.arm,args.variant,build,run,cfg,val,reader)


if __name__ == "__main__":
    sys.modules["run_ablation"] = sys.modules[__name__]
    main()
