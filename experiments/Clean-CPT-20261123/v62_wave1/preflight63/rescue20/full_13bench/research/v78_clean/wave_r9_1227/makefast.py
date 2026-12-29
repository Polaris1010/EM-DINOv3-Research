from base8 import *
s=(Y/'v9.py').read_text().replace("i==3 and host()=='97'","0<=i<4 and (host()=='99' or i<3)").replace("owner='HM-15'","owner=jobs[i+(4 if host()=='97' else 0)]").replace('if device:return','return')
(Y/'vfast.py').open('x').write(s)
s=(Y/'extfast.py').read_text().replace('if first and any(good(x) for x in jobs):sys.exit()',"""if k=='salivary_gland' and (i!=0 or mem()<210):continue
  if sum((work(u,v)/'READY').exists() and not scored(u,v).exists() for u in arms for v in keys)>=22:timewait(45);sys.exit()""")
s=s.replace("reverse=not first","reverse=True")
(Y/'xfast.py').open('x').write(s)
for n in ['xfast','vfast','release_eval']:
 compile((Y/(n+'.py')).read_text(),n,'exec')
print('PASS')
