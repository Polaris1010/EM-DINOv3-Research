import os,time,sys,subprocess,fcntl
from pathlib import Path
x=Path(__file__).resolve().parent
assert os.environ['CUDA_VISIBLE_DEVICES']==''
f=(x/'aggregate.lock').open('a')
fcntl.flock(f,fcntl.LOCK_NB|fcntl.LOCK_EX)
while not (x/'seal_cpu.log').read_text().splitlines()[-1].startswith('END '):
 if list((x/'errors').glob('*.json')):raise RuntimeError('see errors')
 time.sleep(10)
assert len(list((x/'records').glob('*.pkl')))==110 and (x/'FEATURE_OK').is_file()
for name in ['evaluate','report']:
 subprocess.run([sys.executable,'-Bu',str(x/(name+'.py'))],check=True)
print('CHECK REPORT',time.ctime())
