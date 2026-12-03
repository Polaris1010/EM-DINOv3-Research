"""Read the same native volumes and valid regions used by the frozen-head benchmark."""
from dataclasses import dataclass
from pathlib import Path
import json
import re

import numpy as np


@dataclass
class Volume:
    split: str
    group: str
    key: str
    raw: object
    truth: object
    valid: object
    shape: tuple
    spacing: tuple | None
    score_indices: tuple

    def gt(self,z):
        valid=self.valid[z] if self.valid is not None else None
        return self.truth[z], np.asarray(valid)!=0 if valid is not None else None

    def close(self):
        for x in (self.raw,self.truth,self.valid):
            if hasattr(x,"close"):
                x.close()


def spacing(*records):
    for record in records:
        if record is None:
            continue
        xy,z=record.get("spacing_yx_nm"),record.get("z_spacing_nm")
        if isinstance(z,(int,float)) and z>0 and isinstance(xy,(tuple,list)) and len(xy)==2:
            return float(z),float(xy[0]),float(xy[1])
        for key,val in record.items():
            if not re.search(r"(resolution|voxel_size|voxel_nm|spacing|pixel_size)",str(key),re.I):
                continue
            if isinstance(val,dict) and set(val)>={"z","y","x"}:
                val=[val[k] for k in "zyx"]
            if isinstance(val,(tuple,list)) and len(val)==3 and all(isinstance(v,(float,int)) and v>0 for v in val):
                return tuple(map(float,val))
    return None


# The local EMPIAR manifest records only XY for Lucchi++; EPFL documents the
# source FIB-SEM test crop as 5 nm isotropic. No other missing z value is imputed.
SPACING_REFERENCES={"lucchi_pp":((5.,5.,5.),"https://www.epfl.ch/labs/cvlab/data/data-em/")}


def isotropic(volume):
    return volume.spacing is not None and max(volume.spacing)/min(volume.spacing)<=1.25


class OnDisk:
    def __init__(self,file,header,transpose=False):
        header=header|{"shape":tuple(header["shape"])}
        self.array=np.memmap(file,mode="r",**header)
        self.transpose=transpose

    def __getitem__(self,z):
        a=np.asarray(self.array[:,:,z])
        return a.T if self.transpose else a


def open_me2(row,split="me2"):
    import mitoem2_indomain as me
    z=me.source(row)
    raw=z["img"]
    valid=z["mask"] if "mask" in z else None
    available=tuple(i for i in range(raw.shape[0]) if valid is None or np.asarray(valid[i]).any())
    return Volume(split,row["me2"],row["id"],raw,z["mito"],valid,tuple(raw.shape),
                  spacing(row,dict(raw.attrs),dict(z.attrs)),available)


def benchmark_volumes():
    import bench_inputs as bi
    import frontier_pyra_backfill as py
    import mitoem2_indomain as me

    for row in bi.read(bi.MB/"MB1_benchmark_manifest.json")["entries"]:
        if "tem" in row["dataset"].lower():
            continue
        shape=tuple(row["shape_zyx"])
        raw,gt=[bi.Planes(row[k],shape) for k in ("image_path","label_path")]
        resolution=spacing(row) or SPACING_REFERENCES.get(row["id"],(None,None))[0]
        yield Volume("mb1",row["dataset"],row["id"],raw,gt,None,shape,resolution,tuple(range(shape[0])))
    for r in me.splits()[2]:
        yield open_me2(r)
    header=json.loads((py.OUTPUT/"label_memmap.json").read_text())
    prepared=json.loads((py.SOURCE/"prepared.json").read_text())
    raw=np.load(py.SOURCE/"raw_native_uint8.npy",mmap_mode="r")
    assert raw.shape==(500,4096,4096) and len(prepared["annotated_z"])==500
    labels,mask=(OnDisk(py.SOURCE/(key+".nii"),header[key],prepared["transpose_xy"]) for key in ("gt","mask"))
    yield Volume("me2","ME2-Pyra",py.CASE,raw,labels,mask,tuple(raw.shape),spacing(prepared),tuple(prepared["annotated_z"]))


def prepare_raw(volume, cache):
    path=cache/"raw.npy"
    first=np.asarray(volume.raw[0])
    dest=np.lib.format.open_memmap(path,mode="w+",shape=volume.shape,dtype=first.dtype)
    for z in range(volume.shape[0]):
        image=np.asarray(volume.raw[z])
        assert image.dtype==first.dtype, (volume.key,image.dtype)
        dest[z]=image
    dest.flush()
    return dest
