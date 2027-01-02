from large import *
sys.path.insert(0,str(T/'me2_24576012_r2'));import testset as ts
text=(A/'source/compute.py').read_text()
exec(text[text.index('def marker_info('):text.index('index={(r')])
def score(m):
 out=X/'rows'/(m+'_'+pyra+'.json')
 if out.exists():return
 d=X/'pred'/('py_'+m)
 if m in models:
  done=read(d/'DECODE')
  for k,v in done['parts'].items():assert sha(d/(k+'.json'))==v
  q=restore(d/'strong.json')
  assert sha(d/'lut.npy')==done['lut']
  lut=np.load(d/'lut.npy')
 elif m==native[-1]:assert sha(d/'ids.npy')==read(d/'READY')['hash']
 else:assert (T/'v77_official_me2_cem'/['zs','ft','ais'][native.index(m)]/(pyra+'.json')).exists()
 g=ts.load24(pyra,'instances');mask=ts.load24(pyra,'mask')
 ok=mask>0 if mask is not None else np.ones(g.shape,bool)
 del mask
 if m in native[:3]:base(m,pyra,g,ok,ts.spacing(pyra));return
 rr=[]
 for view in (['R0-V0','R7-V0','R7-V15'] if m in models else ['native']):
  a=restore(d/(view+'.json')) if m in models else np.load(d/'ids.npy',mmap_mode='r')
  assert a.shape==g.shape and a.max()<2**32
  z,e=stat(*acc(g,a,ok),math.ceil(15e6/np.prod(ts.spacing(pyra))))
  assert z['GT']==33
  if m in models:
   if not view.endswith('V15'):h,t,n=marker_info(g,ok,q,a,lut if view.startswith('R7') else None)
   z.update(shared_count=h,shared_rate=h/z['GT'],merged_seed_pairs=n,post_ws_6conn_resplit_count=t,post_ws_6conn_resplit_rate=t/n if n else None)
  rr.append(dict(model=m,case=pyra,view=view,pred_sha=ref.stamp(a),evidence=e,**z))
  del a
 pub(out,dict(m=m,k=pyra,views=rr,gt=[ref.stamp(g),ref.stamp(ok)],spacing=ts.spacing(pyra),origin='R15',sha=sha(d/'READY')))
if __name__=='__main__':
 m=sys.argv[1];assert m in models+native
 execute('score_'+m,145,lambda:score(m))
