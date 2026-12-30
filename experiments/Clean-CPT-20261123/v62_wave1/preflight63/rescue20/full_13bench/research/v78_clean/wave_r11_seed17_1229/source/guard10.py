from base8 import *
def state(m,stage,**kw):dump(Y/'status'/(m+'.progress'),dict(model=m,time=time.time(),host=host(),pid=os.getpid(),stage=stage,**kw))
def device(m):
 import gpu
 uid=os.environ['CUDA_VISIBLE_DEVICES']
 assert uid.startswith('GPU-') and host()==os.environ['NODE11']
 assert subprocess.check_output(['nvidia-smi','-i',os.environ['CARD11'],'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()==uid
 assert not subprocess.check_output(['nvidia-smi','-i',uid,'--query-compute-apps=pid','--format=csv,noheader']).strip()
 gpu.uid=uid;gpu.init()
 assert gpu.torch.cuda.device_count()==1 and '4090' in gpu.torch.cuda.get_device_name()
 props=gpu.torch.cuda.get_device_properties(0)
 if hasattr(props,'uuid'):assert str(props.uuid).lower().replace('gpu-','')==uid[4:].lower()
 state(m,'RUNNING',uuid=uid)
 return gpu
