from pathlib import Path
import ast,os,csv,json,math,itertools,time
from collections import Counter,defaultdict
from statistics import mean
from concurrent.futures import ProcessPoolExecutor
B=Path(os.environ['b']);D=Path(os.environ['d'])
assert os.environ['CUDA_VISIBLE_DEVICES']==''
M=['H-15','HM-15','H-16','HM-16']
V=['me2-'+x+'_val01' for x in 'beta jurkat macro mossy podo sperm stem'.split()]+['me2-pyra_val0'+str(i) for i in range(1,5)]
def read(p):
 with p.open() as f:return list(csv.DictReader(f))
def write(n,r):
 with (D/n).open('x',newline='') as o:
  w=csv.DictWriter(o,fieldnames=list(dict.fromkeys(k for x in r for k in x)));w.writeheader();w.writerows(r)
def load(m,c,v):
 assert m in M and c in V and v in ['V0','V15']
 a=read(B/'attribution'/f'{m}_{c}_{v}.csv')
 s=next(x for x in json.loads((B/'score'/f'{m}_{c}.json').read_text()) if x['volume']==v)
 g={};t={};p=defaultdict(dict);S={}
 for i in a:
  j=int(i['id']);g[j]=ast.literal_eval(i['edges']);S[j]=set(ast.literal_eval(i['kept']))
  if int(i['tp']):t[j]=int(i['match'])
  for k,h in g[j].items():p[k][j]=h
 assert len(a)==s['GT'] and len(t)==s['TP'] and len(p)+s['bgFP']==s['pred']
 return s,g,t,p,S,{int(i['id']):int(i['n']) for i in a}
def macro(z,col):
 d=defaultdict(list)
 for r in z:
  if r.get(col)==None:return None
  d[r['case'].split('_')[0]].append(r[col])
 return mean(mean(h) for h in d.values())
def top(y):return min(y,key=lambda i:(-y[i],i))
def groups(v):return itertools.combinations(sorted(v),2)
