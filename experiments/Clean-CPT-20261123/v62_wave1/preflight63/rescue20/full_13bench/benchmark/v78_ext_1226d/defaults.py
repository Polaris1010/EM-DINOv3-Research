from micro_sam.v2.automatic_prompt_generation import default_prompt_generation
import json,inspect,hashlib,os
from pathlib import Path
from importlib.metadata import version
k='hvit_s_em_mito'
params=default_prompt_generation(k,is_volume=True)
print(params)
d=Path(os.environ['y'])
with (d/'apg_defaults.json').open('x') as out:
 json.dump(dict(model=k,ndim=3,mode='apg',package=version('micro_sam'),parameters=params,source=inspect.getsourcefile(default_prompt_generation),hash=hashlib.sha256(Path(inspect.getsourcefile(default_prompt_generation)).read_bytes()).hexdigest()),out,default=str)
