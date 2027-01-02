from pre import *
r=X/'resources'
plan=tab(r/'memory_plan.csv')
if not any(a['phase']=='halo store' for a in plan):
 for a,b,c in [('halo store',281.25,'M1 omitted from initial peak estimate. Local uint64 halo store retained through multicut and relabel in bioimage_py 0.2.2. M2 maps only this store.'),('M1 upper estimate',559.25,'Conservative envelope counting fully touched pages; observations in trace, not actual peak.'),('M2 store',281.25,'Local disk mapping only. Native auto slabs and ordering retained. File pages count toward pressure.')]:
  plan.append(dict(method='APG',phase=a,shape='8000x8x768x768',dtype='uint64',copies=1,GiB=b,notes=c))
 write(r/'memory_plan.csv',plan)
rows=[]
for k in ['lucchi_pp','me2-stem_test01']:
 a=read(r/('m2_'+k)/'test')
 assert a['both'] and a['equal'] and a['bijection']
 rows.append(dict(case=k,hash=a['hash'],reference=a['reference'],reference_input=a['input'],same_foreground=a['both'],same_ID=a['equal'],bijection=a['bijection'],labels=a['nlabels'],z_boundary_same=a['boundary'],seconds=a['seconds'],store=a['storage_hash'],library=a['meta']['code']))
write(r/'apg_equivalence.csv',rows)
print([(k['case'],k['hash']==k['reference']) for k in rows])
