from pathlib import Path
import csv,json,sys,psutil,collections
w=Path(__file__).parent
t=sys.argv[1]
def events(dr):
 assert (dr/'score/READY').exists()
 result={}
 for f in sorted((dr/'score').glob('*.json')):
  for row in json.loads(f.read_text()):
   key=f.stem.rsplit('-',1)[0],row['kind'],tuple(row['center'])
   assert key not in result
   result[key]=row
 return result
def signed(r):
 if r.get('empty'):return 'empty'
 if r['censored']:return 'cut'
 u=r['delta']['PQ3D']
 return 'zero' if abs(u)<=1e-8 else ('+' if u>0 else '-')
def delta(r):
 return r.get('delta',{}).get('PQ3D','')
if t!='10000':
 pid=int(sys.argv[2])
 if psutil.pid_exists(pid):psutil.Process(pid).wait()
 assert (w/f'replay{t}.lock/DONE').exists()
rows=[]
for stage in [2,3]:
 r=events(w/f'stage{stage}')
 e=r if t=='10000' else events(w/f'paired{t}_s{stage}')
 assert e.keys()==r.keys()
 for key,a in r.items():
  b=e[key];i,j=signed(a),signed(b)
  rows.append([key[0],key[1],*key[2],stage,t,i,j,delta(a),delta(b),i==j if i in '+-' and j in '+-' else 'NA'])
 print(stage,collections.Counter((row[7],row[8]) for row in rows if row[5]==stage))
with (w/f'stability_{t}.csv').open('x') as out:
 c=csv.writer(out);c.writerow('training_window proposal z y x stage step at10k at_step delta10k delta_step same_nonzero_sign'.split());c.writerows(rows)
