from flow import *
while True:
 complete=[(m,k) for m,k in man if (X/'rows'/(m+'_'+k+'.json')).exists()]
 if len(complete)==110:break
 if list((X/'audit').glob('*.err')):
  dump(X/'PARTIAL',dict(reason='check failed worker receipts',keys=len(complete)))
  raise SystemExit(2)
 time.sleep(20)
for n in ['compare','report']:
 subprocess.run([sys.executable,'-Bu',str(X/(n+'.py'))],check=True)
print('report ready',time.ctime())
