"""Official 2D nnU-Net v2 trained on the same CEM-MitoLab train cases."""
import argparse
from collections import defaultdict
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries, watershed
import tifffile
import torch

from frontier_eval import OUT, score_plane

NN = OUT/"training/nnunet"
ID = "Dataset712_CEMMitoLab"
RAW = NN/"raw"/ID


def environment():
    for name, leaf in (("nnUNet_raw","raw"),("nnUNet_preprocessed","preprocessed"),("nnUNet_results","results")):
        path = NN/leaf
        path.mkdir(parents=True,exist_ok=True)
        os.environ[name] = str(path)
    os.environ["nnUNet_n_proc_DA"] = "8"


def files():
    from mixture import C, ROOT
    data = json.loads((C/"manifest.json").read_text())
    source = ROOT/"MitoNet/dataset/EMPIAR-11037/cem_mitolab"
    for group, items in sorted(data["groups"].items()):
        if group not in data["validation"]:
            for name, *_ in items:
                yield group, name, source/group/"images"/name, source/group/"masks"/name


def png(path, data):
    stage = path.with_suffix(".partial")
    Image.fromarray(data).save(stage, format="PNG")
    stage.replace(path)


def prepare():
    environment()
    cases = list(files())
    assert len(cases)==20447 and len({(g,n) for g,n,_,_ in cases})==20447
    (RAW/"imagesTr").mkdir(parents=True,exist_ok=True)
    (RAW/"labelsTr").mkdir(exist_ok=True)
    for n, (group,name,img,gt) in enumerate(cases):
        key = f"cem_{n:05}"
        x, y = RAW/"imagesTr"/f"{key}_0000.png",RAW/"labelsTr"/f"{key}.png"
        if x.exists() and y.exists():
            continue
        image, ids = tifffile.imread(img),tifffile.imread(gt)
        assert image.dtype==np.uint8 and image.shape==ids.shape and image.ndim==2
        if not x.exists():
            png(x,image)
        if not y.exists():
            labels = (ids>0).astype(np.uint8)
            labels[(ids>0) & find_boundaries(ids,connectivity=1,mode="inner")]=2
            png(y,labels)
        if n%1000==0:
            print("CEM export",n,flush=True)
    (RAW/"dataset.json").write_text(json.dumps(dict(channel_names={"0":"nonCT"},
          labels={"background":0,"mitochondria interior":1,"mitochondria boundary":2},
          numTraining=len(cases),file_ending=".png",overwrite_image_reader_writer="NaturalImage2DIO"),indent=2))
    (NN/"training_cases.json").write_text(json.dumps([(g,n) for g,n,_,_ in cases]))


def train():
    environment()
    assert (RAW/"dataset.json").is_file()
    checkpoint = NN/"results"/ID/"nnUNetTrainer__nnUNetPlans__2d/fold_all/checkpoint_final.pth"
    if checkpoint.is_file():
        return
    def launch(entry, *args):
        # Resolve the installed entry point with its own interpreter. This also
        # works when a conda environment has been relocated to a shared mount.
        code = ("import sys; from importlib.metadata import entry_points; "
                "name=sys.argv.pop(1); entry,=entry_points(group='console_scripts',name=name); entry.load()()")
        subprocess.run([sys.executable,"-c",code,entry,*args],check=True)

    if not (NN/"preprocessed"/ID/"nnUNetPlans_2d").is_dir():
        launch("nnUNetv2_plan_and_preprocess","-d","712","-c","2d","-np","8","--verify_dataset_integrity")
    launch("nnUNetv2_train","712","2d","all",
           *(["--c"] if checkpoint.with_name("checkpoint_latest.pth").is_file() else []))
    assert checkpoint.is_file()


def decode(planes, mode, parameters):
    t_fg, t_border, minimum = parameters
    fg, border = planes[1]+planes[2]>t_fg, planes[2]
    if mode == "cc":
        ids, _ = ndi.label(fg,np.ones((3,3),dtype=np.uint8))
    else:
        seeds,_ = ndi.label(fg & (border < t_border),np.ones((3,3),dtype=np.uint8))
        ids = watershed(border,seeds,mask=fg).astype(np.int32)
    sizes = np.bincount(ids.ravel())
    ids[sizes[ids]<minimum] = 0
    return fg,ids


def predictor(mode):
    environment()
    from bench_inputs import cem_items
    from mixture import ROOT
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    folder = NN/"results"/ID/"nnUNetTrainer__nnUNetPlans__2d"
    network = nnUNetPredictor(device=torch.device("cuda"),verbose=False,verbose_preprocessing=False,
                              allow_tqdm=False,use_mirroring=False)
    network.initialize_from_trained_model_folder(str(folder),("all",),checkpoint_name="checkpoint_final.pth")

    def probabilities(image):
        _, values = network.predict_single_npy_array(np.array(image[None,None]),{"spacing":[999,1,1]},
                                                       None,None,True)
        values = np.asarray(values).reshape(3,*image.shape)
        assert np.isfinite(values).all()
        return values

    lock = NN/f"locked_{mode}.json"
    if lock.exists():
        params = tuple(json.loads(lock.read_text())["params"])
    else:
        options = list(product((.4,.5,.6),(.25,.4,.55) if mode=="watershed" else (1.,),(16,32)))
        seen, values = [], {option:defaultdict(list) for option in options}
        source = ROOT/"MitoNet/dataset/EMPIAR-11037/cem_mitolab"
        for group, items in cem_items():
            chosen = sorted(items,key=lambda entry:hashlib.sha256(("20261014/"+entry[0]).encode()).hexdigest())[:6]
            for key,_ in chosen:
                image = tifffile.imread(source/group/"images"/key)
                gt = tifffile.imread(source/group/"masks"/key)
                scores = probabilities(image)
                import instance_repeat
                for option in options:
                    _, ids = decode(scores,mode,option)
                    record = instance_repeat.score(gt,ids)
                    values[option][group].append((record["PQ"],record["AP_75"]))
                seen.append((group,key))
        assert len(seen)==175
        leaderboard = [(p,*[statistics.mean(statistics.mean(x[k] for x in items)
                       for items in groups.values()) for k in (0,1)]) for p,groups in values.items()]
        params = min(leaderboard,key=lambda r:(-r[1],-r[2],r[0]))[0]
        lock.write_text(json.dumps(dict(params=params,validation_cases=seen,grid=leaderboard),indent=2))
    return lambda image: decode(probabilities(image),mode,params)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("prepare","train"))
    (prepare if parser.parse_args().action=="prepare" else train)()
