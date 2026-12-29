from base8 import *
A=Y/'abba'
def readrows(p):return list(csv.DictReader(p.open()))
import re
e=readrows(A/'phase_exposure.csv')
paths=[]
for row in e:
 native=[float(x) for x in re.findall(r'float64\((.*?)\)',row['source_z'])]
 zz=json.loads(row['z'])
 assert len(zz)==len(native)
 for z,n,ph in zip(zz,native,row['phase']):
  paths.append(dict(case=row['case'],variant=row['variant'],level=row['level'],start=row['z0'],resZ=z,phase=ph,encoding=int(z)//4,xy=8 if ph=='B' else 0,cnnZWeight=1,nominalNativeZ=n,left=math.floor(n),rightFraction=n%1))
table(A/'sampling_path.csv',paths)
r=[]
for j in range(4):
 for k in (V[0],V[3],V[-1]):
  m='A'+str(j);d=rel(m,k)
  q=read(d/'feature.json')
  ex=[x for x in e if x['case']==k and x['variant']==['A','Bxy','ABAB','ABBA'][j]]
  obs={f'L{l}_{a}':np.mean([float(x[a]) for x in ex if x['level']==l]) for l in ('2','3') for a in ('A','B','mixed','switch','incomplete')}
  for x in read(scorefile(m,k)):
   orig=read(scorefile('A0',k))[int(x['volume']=='V15')]
   r.append(dict(**x,**obs,input_sha=q['input'],feature_sample=q['first_windows'],probs=read(d/'ready')['sha'],netFp=x['FP']-orig['FP']))
table(A/'abba_stride4_results.csv',r)
h=readrows(U/'fusion/per_case.csv')
deltas=[]
for vol in ['V0','V15']:
 for m in ['A0','A1','A2','A3']:
  s=[x for x in r if x['volume']==vol and x['model']==m]
  print(vol,m,[round(x['PQ'],5) for x in s],round(np.mean([x['PQ'] for x in s]),5))
  for x in s:
   k=x['case']
   a0=next(y for y in r if y['volume']==vol and y['case']==k and y['model']=='A0')
   a3=next(y for y in r if y['volume']==vol and y['case']==k and y['model']=='A3')
   old=next(y for y in h if y['volume']==vol and y['case']==k and y['model']=='16' and y['variant']=='unit')
   deltas.append(dict(case=k,volume=vol,model=m,original=float(old['PQ']),reader=a0['PQ']-float(old['PQ']),phase=x['PQ']-a0['PQ'],A3minus_this=a3['PQ']-x['PQ']))
table(A/'paired.csv',deltas)
