"""Import only hash-verified author weights from the parallel Zenodo download."""
import json
import os
from pathlib import Path
import shutil
import time

import pooch

ROOT = Path(__file__).resolve().parent
os.environ["MICROSAM_CACHEDIR"] = str(ROOT/"assets/micro_cache")
from micro_sam.util import models

source = ROOT/"assets/micro_fetch"
entries = {"vit_l_em_organelles":"vit_l.pt", "vit_l_em_organelles_decoder":"vit_l_decoder.pt"}
end = time.monotonic()+2700
while time.monotonic()<end:
    if all((source/name).is_file() and not (source/(name+".aria2")).exists() for name in entries.values()):
        break
    time.sleep(20)
else:
    raise TimeoutError("Zenodo files are incomplete")
registry = models()
for key, name in entries.items():
    path = source/name
    checksum = registry.registry[key]
    assert pooch.hashes.hash_matches(str(path),checksum), (name,checksum)
    destination = registry.abspath/key
    if not destination.is_file():
        stage = destination.with_suffix(".verified-copy")
        shutil.copyfile(path,stage)
        stage.replace(destination)
marker = ROOT/"assets/microsam1.retry.json"
stage = marker.with_suffix(".verified-pending")
stage.write_text(json.dumps({"status":"ready","verified":"official registry xxh128"}))
stage.replace(marker)
print("Imported official MicroSAM1 encoder and decoder",flush=True)
