from utility import *
import concurrent.futures,psutil
(A/'labels').mkdir(exist_ok=True)
def jobs():
 with concurrent.futures.ProcessPoolExecutor(4) as ex:
  list(ex.map(label,[x for x in sorted((A/'paired').glob('*.npz')) if not (A/'labels'/(x.stem+'.json')).exists()]))
if __name__=='__main__':
 jobs()
 if not (A/'paired/READY').exists() and psutil.pid_exists(3538794):
  psutil.Process(3538794).wait()
 jobs()
 assert (A/'paired/READY').exists()
 (A/'labels/DONE').touch()

