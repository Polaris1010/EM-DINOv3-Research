"""Decide the authorized APG scope from its completed native 3D pilot."""
import json
import math
from pathlib import Path
import sys
from time import sleep


HERE=Path(__file__).resolve().parent
pilot=HERE/"runs/apg/work/hela_cell/resources.json"
while not pilot.exists():
    sleep(30)

from final3d import benchmark_volumes, write
from micro_sam.v2.automatic_segmentation import _resolve_tiling


def encoded_frames(shape):
    tile,halo,tiled=_resolve_tiling(shape,None,None,with_z_axis=True,embedding_path=None)
    if not tiled:
        return shape[0],tile,halo
    counts=[math.ceil(size/t) for size,t in zip(shape,tile)]
    depth=sum(min(shape[0],(z+1)*tile[0]+halo[0])-max(0,z*tile[0]-halo[0]) for z in range(counts[0]))
    return depth*counts[1]*counts[2],tile,halo


me2=[]
seconds=json.loads(pilot.read_text())["seconds"]
api=json.loads((pilot.parent/"api.json").read_text())
rate=seconds/encoded_frames(api["shape"])[0]
for vol in benchmark_volumes():
    if vol.split=="me2":
        frames,tile,halo=encoded_frames(vol.shape)
        me2.append(dict(volume=vol.key,shape=vol.shape,tile_shape=tile,halo=halo,
                        effective_frames=frames,estimated_seconds=frames*rate))
    vol.close()
assert len(me2)==11
estimate=max(max(v["estimated_seconds"] for v in me2),sum(v["estimated_seconds"] for v in me2)/6)
resources=json.loads(pilot.read_text())
reason=(f"HeLa 原生 3D APG 实测 {seconds:.1f} 秒，峰值显存 {resources['peak']:.2f} GiB。"
        f"将默认分块的含 halo 帧数按试跑速率外推，并按六卡及最长单卷估算，"
        f"ME2 附加墙钟约 {estimate/3600:.2f} 小时。预测速度受组织实例密度影响。")
limited=estimate>7200
reason += "按两小时约束仅完成 MB-1 六卷。" if limited else "预计两小时内可完成，安排 ME2 十一卷。"
write(HERE/("apg_me2_deferred.json" if limited else "apg_me2_approved.json"),
      dict(reason=reason,pilot=resources,estimated_seconds=estimate,volumes=me2))
print(reason,flush=True)
