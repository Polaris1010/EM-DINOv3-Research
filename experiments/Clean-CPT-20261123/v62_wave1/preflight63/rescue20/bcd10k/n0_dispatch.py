from relay import R,read,job,memory,idle,py,models,B
import os,time,threading
assert os.uname().nodename=='mira-4090-5'
os.environ['PYTHONPATH']=str(B/'decoder_cavity_inst_20261123')
dest=R/'external'/models[0]/py
while not dest.exists():
    if any((R/'external'/n/'salivary_gland').exists() for n in models):break
    if memory()>420 and idle(3) and len(list((R/'external'/models[3]).glob('*/done.json')))>=15:
        print(time.ctime(),'idle GPU3 and memory',memory(),flush=True)
        job(3,models[0],py)
        break
    threading.Event().wait(45)
