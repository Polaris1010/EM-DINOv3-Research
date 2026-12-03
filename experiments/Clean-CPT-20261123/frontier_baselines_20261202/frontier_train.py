"""Train the original Wave 1 heads on a frozen official DINOv2 ViT-L/14."""
import argparse
import os
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn.functional import interpolate

from frontier_eval import BASE, OUT, HEADS

TRAIN = OUT / "training/dinov2"
DINO = BASE.parent / "DINOv2/dinov2"
WEIGHT = DINO / "dinov2_vitl14_pretrain.pth"


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = torch.hub.load(str(DINO), "dinov2_vitl14", source="local", pretrained=False)
        self.backbone.load_state_dict(torch.load(WEIGHT, weights_only=True, map_location="cpu"), strict=True)

    def get_intermediate_layers(self, image, n, reshape=True):
        assert image.shape[-2:] == (256,256) and reshape
        # Keep the physical 256-px field of view while accommodating 14-px tokens.
        image = interpolate(image, size=(252,252), mode="bilinear", align_corners=False)
        features = self.backbone.get_intermediate_layers(image, n=n, reshape=True, norm=True)
        return [interpolate(f, size=(16,16), mode="bilinear", align_corners=False) for f in features]


def configure(arm):
    import heads_model
    import heads_targets
    import train_heads
    import heads_data
    import evaluate_heads
    import wave_train_v1
    from wave_cem_replay import patch

    sys.path.insert(0,str(wave_train_v1.REGISTRY/"src"))
    import mv_probe
    TRAIN.mkdir(parents=True,exist_ok=True)
    cfg = dict(heads_model.CONFIG, encoder=str(WEIGHT), encoder_sha256=train_heads.sha(WEIGHT))
    assert cfg["seed"] == 20261014 and cfg["heads"][arm]["batch"] == 4
    assert cfg["heads"][arm]["steps"] == 40000
    heads_model.CONFIG = train_heads.CONFIG = evaluate_heads.CONFIG = cfg
    train_heads.OUT = evaluate_heads.OUT = TRAIN
    heads_targets.OUT = TRAIN/arm
    heads_targets.OUT.mkdir(exist_ok=True)
    train_heads.gpu_guard = lambda: int(os.environ["FRONTIER_PHYSICAL_GPU"])
    val_reader, _ = patch(train_heads, heads_data)
    evaluate_heads.cem_read = val_reader

    def build(actual_arm):
        assert actual_arm == arm
        encoder = Encoder().cuda()
        torch.manual_seed(cfg["seed"])
        head = heads_model.PanopticHead() if arm == "panoptic" else heads_model.FlowHead()
        return heads_model.System(encoder,head.cuda()), mv_probe

    train_heads.build = build
    return train_heads, evaluate_heads, cfg, build


def train(arm):
    trainer, _, _, _ = configure(arm)
    path = TRAIN/arm
    if not (path/"smoke_pass.json").exists():
        trainer.train(arm,True)
    if not (path/"trained.json").exists():
        trainer.train(arm,False)


def dino_predictor(arm):
    trainer, ev, cfg, build = configure(arm)
    path = TRAIN/arm
    assert trainer.read(path/"trained.json")["step"] == 40000
    net, _ = build(arm)
    net.head.load_state_dict(torch.load(path/"best.pt",weights_only=True,map_location="cpu"))
    net.eval()
    prior_out = ev.OUT
    ev.OUT = path
    for name in ("config.json","heads_decode.py"):
        (path/name).write_bytes((HEADS/name).read_bytes())
    lock = ev.choose(arm, lambda image: ev.predict(net,image,arm), path)
    ev.OUT = prior_out

    def predict(image):
        maps = ev.predict(net,image,arm)
        return maps[0] > cfg["inference"]["semantic_threshold"], next(ev.decoded_grid(arm,maps,[lock]))[1]

    return predict


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("panoptic","cellpose"))
    options = parser.parse_args()
    train(options.arm)
