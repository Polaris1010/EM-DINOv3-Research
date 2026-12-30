import time,os,sys,subprocess,hashlib
from pathlib import Path
out=Path(os.environ['out'])
assert Path.cwd()==out and not os.getenv('CUDA_VISIBLE_DEVICES')
while Path('/proc/1309267').exists() and len(list(out.glob('*.result')))<429:
 time.sleep(15)
def call(name,log):
 with open(log,'w') as g:subprocess.run([sys.executable,name+'.py'],stdout=g,stderr=subprocess.STDOUT,check=True)
call('compile_internal','aggregate.log')
assert len(list(out.glob('*.result')))==429
call('validate_all','validation.log')
call('report','report.log')
print('REPORT_READY',flush=True)
