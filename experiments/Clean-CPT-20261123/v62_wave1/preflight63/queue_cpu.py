import time,sys,subprocess,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
def launch(d):
    if (d/'DECODED').exists():return
    with (d/'decode.jsonl').open('x') as f,(d/'decode.err').open('x') as e:
        subprocess.run([sys.executable,'-Bu','decode.py',str(d)],stdout=f,stderr=e,check=True)
    (d/'DECODED').touch(exist_ok=False)
with ThreadPoolExecutor(max_workers=3) as pool:
    jobs={}
    for _ in range(900):
        for p in Path('.').glob('map_*/READY'):
            if p.parent not in jobs:jobs[p.parent]=pool.submit(launch,p.parent)
        for d,f in jobs.items():
            if f.done():f.result()
        if len(jobs)>=13:break
        time.sleep(10)
    for f in jobs.values():f.result()
