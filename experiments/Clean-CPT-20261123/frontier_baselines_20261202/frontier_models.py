"""Native prediction adapters. The evaluator alone sees benchmark annotations."""
from functools import partial
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from frontier_eval import BASE, HEADS, OUT, WAVE

AUDIT = WAVE.parent / "mitonet_external_audit_20261130"
WAVE_NAMES = {"p0": "P0", "cleanc0": "Clean-C0_100k", "cleanc1": "Clean-C1_100k"}


def joined(ids):
    ids = np.asarray(ids)
    return ids > 0, ids


def wave_model(encoder, arm):
    import wave_train_v1 as wave
    from heads_decode import decoded_grid, predict

    trainer, build, run, config = wave.configure(encoder, arm)
    folder = run/arm
    trained = trainer.read(folder/"trained.json")
    lock = trainer.read(folder/"locked.json")
    assert trained["seed"] == 20261014 and trained["step"] == 40000 and trained["batch"] == 4
    assert trained["weights_sha256"] == lock["lineage"]["weights_sha256"] == trainer.sha(folder/"best.pt")
    network, _ = build(arm)
    network.head.load_state_dict(torch.load(folder/"best.pt", weights_only=True, map_location="cpu"))
    network.eval()

    def infer(image):
        maps = predict(network, image, arm)
        return maps[0] > config["inference"]["semantic_threshold"], next(decoded_grid(arm,maps,[lock["params"]]))[1]

    return infer


class MitoNet2D:
    def __init__(self):
        sys.path.insert(0, str(AUDIT))
        import mitonet_external_audit as source
        self.legacy, _, _, self.options = source.engines()
        from infer import mitonet
        self.infer = mitonet(self.options)

    def __call__(self, image):
        return joined(self.infer(image))


class MitoNet3D(MitoNet2D):
    def __init__(self):
        super().__init__()
        self.engine, self.consensus, self.config = self.legacy.official(self.options)

    def volume(self, case, planes, smoke):
        if case.group == "TEM-100":
            return {z: self(image) for _, z, image, _, _, _ in planes}
        if case.split == "me2" and not smoke:
            import zarr
            directory = BASE.parent/"MitoVerse_data"
            rows = json.loads((directory/"splits/mitoem2.0.json").read_text())["volumes"]
            row = next(row for row in rows if row["id"] == case.key and row["split"] == "test")
            volume = zarr.open_group(str(directory/row["zarr"]), mode="r")["img"][:]
        else:
            volume = np.stack([image for _, _, image, _, _, _ in planes])
        if smoke:
            # Exercise official XY at native size without committing a 3D score.
            self.engine.infer_on_axis(volume, "xy")
            return {z: self(image) for _, z, image, _, _, _ in planes}
        trackers = {axis: self.engine.infer_on_axis(volume, axis)[1] for axis in self.engine.axes}
        pred, _, _ = next(self.consensus(trackers, None, self.config))
        assert pred.shape == volume.shape
        return {z: joined(pred[z]) for _, z, *_ in planes}


def micro(version, name, mode):
    if version == 2:
        from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation, get_predictor_and_segmenter
        from micro_sam.v2.util import get_model_names
        assert name in get_model_names()
        weights = {}
        inference_options = {"model_type": name, "device": "cuda"}
    else:
        from micro_sam.v1.automatic_segmentation import automatic_instance_segmentation, get_predictor_and_segmenter
        from micro_sam.v1.util import get_sam_model

        weights = {}
        inference_options = {}
        checkpoint_dir = os.environ.get("FRONTIER_MICROSAM1_WEIGHTS")
        if checkpoint_dir:
            root = Path(checkpoint_dir)
            predictor, state = get_sam_model(
                model_type=name, device="cuda", return_state=True,
                checkpoint_path=root / "vit_l.pt", decoder_path=root / "vit_l_decoder.pt",
            )
            weights = {"predictor": predictor, "state": state}
    predictor, segmenter = get_predictor_and_segmenter(
        model_type=name, device="cuda", segmentation_mode=mode, **weights,
    )

    def infer(image):
        segments = automatic_instance_segmentation(
            predictor, segmenter, image, ndim=2, verbose=False, **inference_options,
        )
        return joined(np.asarray(segments, dtype=np.int64))

    return infer


def tile_starts(n, size, stride):
    values = list(range(0, max(1,n-size+1), stride))
    return list(dict.fromkeys([*values,max(0,n-size)]))


def tile_instances(image, forward, size=1008, stride=896):
    result = np.zeros(image.shape, dtype=np.int32)
    visited = np.zeros(image.shape, dtype=bool)
    last_id = 0
    for y in tile_starts(image.shape[0],size,stride):
        for x in tile_starts(image.shape[1],size,stride):
            area = np.s_[y:y+size,x:x+size]
            local = forward(image[area])
            target, overlap = result[area], visited[area]
            assigned = set()
            for identifier in np.unique(local):
                if identifier == 0:
                    continue
                foreground = local == identifier
                visible = foreground & overlap
                values, counts = np.unique(target[visible & (target>0)], return_counts=True)
                label = 0
                if counts.size:
                    winner = int(counts.argmax())
                    candidate = int(values[winner])
                    if counts[winner] >= .5*max(1,visible.sum()) and candidate not in assigned:
                        label = candidate
                if not label:
                    last_id += 1
                    label = last_id
                target[foreground & (target == 0)] = label
                assigned.add(label)
            overlap[:] = True
    return joined(result)


def sam3():
    from PIL import Image
    source = BASE.parent/"SAM3/sam3"
    sys.path.insert(0,str(source))
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    local = source/"checkpoints/sam3.pt"
    network = build_sam3_image_model(checkpoint_path=str(local), load_from_HF=False, device="cuda")
    processor = Sam3Processor(network)

    def tile(image):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            state = processor.set_image(Image.fromarray(image.astype(np.uint8)).convert("RGB"))
            output = processor.set_text_prompt(state=state,prompt="mitochondria")
        masks = output["masks"].detach().bool().cpu().numpy()
        scores = output["scores"].detach().float().cpu().numpy().ravel()
        labels = np.zeros(image.shape,dtype=np.int32)
        for i in np.argsort(-scores,kind="stable"):
            mask = masks[i].reshape(image.shape)>0
            labels[mask & (labels==0)] = int(i)+1
        return labels

    return partial_tile(tile)


def partial_tile(tile):
    return lambda image: tile_instances(image,tile)


def omniem():
    from omniem import OmniEM
    folder = OUT/"assets/omniem"
    network = OmniEM.load(str(folder/"model_mito-seg-ViT-L-2D.yaml"),
                          backbone=str(folder/"backbone_emdino_v1.pt"),
                          head=str(folder/"head_mito-seg-ViT-L-2D.pt"),device="cuda")
    from scipy.ndimage import label

    def tile(image):
        assert image.min() >= 0 and image.max() <= 255
        raw = np.asarray(image,dtype=np.float32)/255.
        if image.dtype.kind == "f" and image.max() <= 1:
            raw = np.asarray(image,dtype=np.float32)
        labels = network.run(raw,axes="yx",conform="pad",dtype="uint8").detach().cpu().numpy().reshape(image.shape)
        assert labels.shape==image.shape
        return label(labels>0,structure=np.ones((3,3),dtype=np.uint8))[0]

    return partial_tile(tile)


def model(name, out):
    if name.startswith("wave-"):
        _, encoder, arm = name.split("-")
        return wave_model(WAVE_NAMES[encoder], arm)
    if name == "mitonet2d":
        return MitoNet2D()
    if name == "mitonet3d":
        return MitoNet3D()
    if name == "sam3":
        return sam3()
    if name == "microsam1-ais":
        return micro(1,"vit_l_em_organelles","ais")
    if name.startswith("microsam2-"):
        return micro(2,"hvit_s_em_mito",name.rsplit("-",1)[1])
    if name == "omniem":
        return omniem()
    if name.startswith("dinov2-"):
        from frontier_train import dino_predictor
        return dino_predictor(name.rsplit("-",1)[1])
    if name.startswith("nnunet-"):
        from frontier_nnunet import predictor
        return predictor(name.rsplit("-",1)[1])
    raise ValueError(name)
