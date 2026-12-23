from wideutil import *
import concurrent.futures,psutil
(A/'expanded').mkdir(exist_ok=True)
def jobs():
 with concurrent.futures.ProcessPoolExecutor(3) as ex:
  list(ex.map(label,[x for x in sorted((A/'wide').glob('*.npz')) if not (A/'expanded'/(x.stem+'.json')).exists()]))
if __name__=='__main__':
 jobs()
 if not (A/'wide/READY').exists() and psutil.pid_exists(3539071):
  psutil.Process(3539071).wait()
 jobs()
 assert (A/'wide/READY').exists()
 (A/'expanded/DONE').touch()

