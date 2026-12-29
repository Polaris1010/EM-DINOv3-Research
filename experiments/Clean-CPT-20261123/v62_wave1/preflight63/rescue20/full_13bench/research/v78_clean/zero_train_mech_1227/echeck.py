from pre import *
G=U/'abba'
assert read(G/'review_ready')['sha']==sha(G/'metrics.csv')
a=list(csv.DictReader((G/'macro.csv').open()))
for s in ['E1','E2']:
 stat=[]
 for m in ['P','C0']:
  for p in [1,2,3]:
   x={t['method']:float(t['centerAP' if s=='E1' else 'weightedAP']) for t in a if t['model']==m and float(t['phase'])==p}
   stat.append((m,p,x['dual']-x['A'] if s=='E1' else x['ABBA']-x['ABAB']))
 audit(s,'INCONCLUSIVE',str(stat)+' source macro delta AP. Adjacent endpoints frequently share a token; identity ceiling uncertain. ABBA compared to equally costly ABAB. No change to E3.',sha(U/'probe7.py'),sha(G/'macro.csv'))
assert all((G/f'round{i}.json').exists() for i in range(4))
for k in V:
 s=img(k).shape
 assert min(s)>=80 and s[1]>=160 and s[2]>=192
dump(U/'status/E3release',dict(time=time.time(),sha=sha(G/'metrics.csv')))
