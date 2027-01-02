from hist import *
def main(keys):
 for k in keys:
  assert k in ref.keys
  if budget()['safe']<60:
   while budget()['safe']<60:time.sleep(30)
  g,ok,sp,_=ref.gt14(k)
  for m in native+models:
   a=time.time()
   try:
    if m in native:base(m,k,g,ok,sp)
    else:hist(m,k,g,ok,sp)
    print(m,k,round(time.time()-a,1))
   except Exception:traceback.print_exc()
   gc.collect()
  del g,ok
if __name__=='__main__':
 i,n=map(int,sys.argv[1:]);keys=(ref.mb+ref.me)[i::n]
 execute('historical_'+str(i),56,lambda:main(keys))
