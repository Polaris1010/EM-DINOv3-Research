from dispatch import *
assert node in ('97','99','95') and os.environ['CUDA_VISIBLE_DEVICES']==''
def done(m):return (X/'rows'/(m+'_'+pyra+'.json')).is_file()
def run(m,score):
 path=X/'logs'/(('score_' if score else 'dec_')+m)
 print(m,path,time.time())
 with path.open('ab') as f:sp.run([sys.executable,'-Bu','source/'+('pyscore.py' if score else 'pydecode.py'),m],cwd=X,stdout=f,stderr=f)
while not all(done(m) for m in models+native):
 todo=[]
 for m in models+native:
  if done(m):continue
  d=X/'pred'/('py_'+m)
  sc=m in native[:3] or (d/('READY' if m in native else 'DECODE')).is_file()
  if sc and node=='97' and not (X/'locks'/('score_'+m)).exists() and budget()['safe']>165:todo.append((m,True))
  if not sc and m in models and (d/'READY').is_file() and node=='99' and not (X/'locks'/('dec_'+m)).exists() and budget()['safe']>=255:
   if all((X/'locks'/('historical_'+str(i))/'DONE').exists() for i in range(4)):todo.append((m,False))
 if todo:run(*todo[0])
 else:time.sleep(45)
