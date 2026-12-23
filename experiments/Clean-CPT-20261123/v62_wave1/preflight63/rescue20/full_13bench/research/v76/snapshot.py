from pathlib import Path
import csv,json,collections,math
v=Path(__file__).parent
s=v/'seed76'
def save(name,rows):
 if not rows:return
 with (v/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
  w.writeheader();w.writerows(rows)
scores=[]
for path in sorted(s.glob('*.json')):
 q=json.loads(path.read_text())
 for z in ['contact','isolated']:q[z+'_rate']=q[z+'_FN']/q[z+'_N']
 scores.append(q)
save('d46_snapshot.csv',scores)
print('scored',len(scores))
for q in scores:
 if q['arm'] in ['O000','O001','O010','O011','O111']:print(q['volume'][:4],q['model'][:4],q['arm'],round(q['PQ3D'],4),q['contact_FN'],q['isolated_FN'])
rows=[];paired={}
for f in s.glob('stages*.csv'):
 parts=f.stem.split('_');volume='_'.join(parts[1:-1]);m=int(parts[-1])
 tab=collections.defaultdict(dict)
 for r in csv.DictReader(f.open()):tab[int(r['stage'])][int(r['gt'])]=r
 if len(tab)!=5:continue
 paired[volume,m]=tab
 for stage,z in tab.items():
  for t in (0,1):
   hits=[i for i,r in z.items() if int(r['touch'])==t]
   degree=collections.Counter(min(2,int(z[i]['degree'])) for i in hits)
   g=collections.Counter(p for i in hits for p in z[i]['ids'].split(';') if p)
   row=dict(volume=volume,model_index=m,stage=stage,touch=t,N=len(hits),none=degree[0],one=degree[1],many=degree[2],shared_GT=sum(int(z[i]['shared'])>0 for i in hits),segments_crossing_within_stratum=sum(x>1 for x in g.values()),overlap_lost=sum(not int(z[i]['degree']) and int(tab[stage-1][i]['degree'])>0 for i in hits) if stage else 0,match_lost=sum(int(z[i]['matched'])<int(tab[stage-1][i]['matched']) for i in hits) if stage else 0,unmatched=sum(not int(z[i]['matched']) for i in hits))
   rows.append(row)
   if volume.startswith('mul') and t and m in (0,3):print(m,stage,degree,row['shared_GT'],row['unmatched'])
save('d5_snapshot.csv',rows)
# Within-GT comparisons exactly match volume, size, density, thickness proxy, elongation and Z extent.
pair=[]
for (vol,m),t in paired.items():
 if not m or (vol,0) not in paired:continue
 b=paired[vol,0];assert set(t[4])==set(b[4])
 for i,r in t[4].items():
  keys=['touch','vox','nearby','min_bbox_nm','elong','z_nm']
  assert all(r[j]==b[4][i][j] for j in keys)
  pair.append(dict(volume=vol,model_index=m,gt=i,**{j:r[j] for j in keys},delta_match=int(r['matched'])-int(b[4][i]['matched']),delta_shared=int(int(t[2][i]['shared'])>0)-int(int(b[2][i]['shared'])>0),delta_zero=int(int(t[2][i]['degree'])==0)-int(int(b[2][i]['degree'])==0)))
save('d5_paired.csv',pair)
ks=list(csv.DictReader((v/'kappa_pilot.csv').open()))
for same in (True,False):
 x=[r for r in ks if (r['gt1']==r['gt2'])==same and r['censored']=='False']
 print('same',same,len(x),len(set((r['source'],r['gt1'],r['gt2']) for r in x)),sum(float(r['dkappa'])!=0 for r in x),sum(float(r['dPQ'])!=0 for r in x),sum(float(r['dbridge'])!=0 for r in x),sum(float(r['dfragment'])!=0 for r in x))

