from infer import *
strides=json.load(open(T.parent/'nnUNetPlans.json'))['configurations']['3d_fullres']['architecture']['arch_kwargs']['strides']
rows=[]
for k in V:
 for m in ['P','15','16']:
  a=read(root(m,k,'A')/'ready')
  for j in ['ABAB','ABBA']:
   b=read(root(m,k,j)/'ready')
   assert a['grid']==b['grid']
   r=dict(case=k,model=m,config=j,same_bcd=a['sha']==b['sha'],same_marker=read(result(m,k,'A'))['info']['marker']==read(result(m,k,j))['info']['marker'])
   for i in (2,3):
    dz=int(np.prod([q[0] for q in strides[:i+1]]))
    z=[l+h for h in b['grid'][0] for l in range(0,80,dz)]
    r['stage'+str(i)]=sum(shift(j,v)[0]>0 for v in z)/len(z)
   rows.append(r)
   if m=='15':print(k[4:],j,round(r['stage2'],3),int(r['same_bcd']),int(r['same_marker']))
table(U/'abba/phase_exposure.csv',rows)
print(Counter((r['config'],r['same_bcd'],r['stage2']==0) for r in rows))
