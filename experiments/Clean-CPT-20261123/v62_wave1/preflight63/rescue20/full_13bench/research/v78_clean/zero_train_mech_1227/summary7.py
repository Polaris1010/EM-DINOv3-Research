from plan import *
import pandas as pd
dest=U/'fusion'
fixed=defaultdict(set);direct=defaultdict(set)
for r in csv.DictReader((dest/'fixed.csv').open()):
 a=tuple(sorted((int(r['gt1']),int(r['gt2']))))
 fixed[r['case']].add(a)
 if r['direct_contact']=='1':direct[r['case']].add(a)
def pairs(r):return set(map(tuple,r))
def new(q,p):
 hit=set(p['match']);ch=set(q['match'])
 return {e for e in pairs(q['major']) if set(e)<=hit and not set(e)<=ch}
def components(edges):
 parent={}
 def find(x):
  while parent.setdefault(x,x)!=x:
   parent[x]=parent[parent[x]];x=parent[x]
  return x
 for a,b,n in edges:parent[find(a)]=find(-b)
 g=defaultdict(set);p=defaultdict(set)
 for i in parent:(g if i>0 else p)[find(i)].add(abs(i))
 return {tuple(sorted(g[i])) for i in g if len(g[i])>1 or len(p[i])>1}
def get(m,k,j):
 path=result(m,k,j)
 return read(path) if path.exists() else None
def build():
 results=[];switch=[];registry=[];coh=[];miss=[]
 for k in V:
  p=get('P',k,'unit')
  for m in M:
   for j in order(m):
    a=get(m,k,j);ori=base(m,j);b=get(m,k,ori)
    h=key(m,k,j);st=U/'status'
    status='scored' if a else 'cached' if j=='unit' or (root(m,k,j)/'ready').exists() else 'failed' if (st/(h+'.fail')).exists() else 'claimed' if (U/'locks'/h).exists() else 'waiting'
    registry.append(dict(model=m,case=k,config=j,key=fingerprint(m,k,j),status=status,score=sha(result(m,k,j)) if a else None))
    if not (a and b and p):continue
    for vol in ['V0','V15']:
     q=a[vol];baseq=b[vol];hit=set(q['match']);old=set(baseq['match'])
     gtids=set(map(int,q['gt']));contact=set(q['contact'])
     cov=set(a['post']['covered']);bcov=set(b['post']['covered'])
     shared=pairs(a['post']['shared_pairs'])
     merges=new(q,p[vol])
     faces={tuple(map(int,x.split('_'))):y for x,y in a['interfaces'].items()}
     if m=='15' and j=='unit' and vol=='V15':
      if merges!=fixed[k] or merges&faces.keys()!=direct[k]:miss.append(dict(case=k,extra=str(merges-fixed[k]),lost=str(fixed[k]-merges)))

     t=dict(**a['info'],volume=vol,**q['metrics'],new_vs_P=len(merges),new_direct=len(merges&faces.keys()),new_shared=len(merges&shared),raw_shared_rate=rate(a['pre']['shared'],len(gtids)),shared_rate=rate(a['post']['shared'],len(gtids)),zero=len(gtids-cov),lost_seed=len(bcov-cov),at_risk=len(bcov),gained_seed=len(cov-bcov),missing_risk=len(gtids-bcov))
     for label,l,r0 in [('pair',pairs(q['merge_pairs']),pairs(baseq['merge_pairs'])),('splitID',set(q['split']),set(baseq['split'])),('cluster',components(q['edges']),components(baseq['edges'])),('majority',pairs(q['major']),pairs(baseq['major']))]:
      t.update({label:len(l),label+'_new':len(l-r0),label+'_gone':len(r0-l),label+'_net':len(l)-len(r0)})
     for label,ids in [('contact',contact),('isolated',gtids-contact),('small',{int(x) for x,n in q['gt'].items() if n<t['K']}),('large',{int(x) for x,n in q['gt'].items() if n>=t['K']})]:
      t[label+'_n']=len(ids);t[label+'_recall']=rate(len(ids&hit),len(ids))
     for mode,subset in [('all',fixed[k]),('direct',direct[k])]:
      cnt=Counter()
      for pair in subset:
       s=set(pair)
       reason='already' if s<=old else 'restored' if s<=hit else 'persistent' if pair in pairs(q['major']) else 'broken' if pair not in shared and pair in pairs(b['post']['shared_pairs']) else 'other'
       cnt[reason]+=1
       if mode=='all':switch.append(dict(case=k,model=m,config=j,volume=vol,i=pair[0],j=pair[1],direct=pair in direct[k],state=reason,shared=pair in shared,hit=s<=hit))
      for field in ['already','restored','persistent','broken','other']:t[mode+'_'+field]=cnt[field]
     for mode,sub in [('all',faces.keys()),('fixed',direct[k]),('new',merges&faces.keys())]:
      group=[faces[e] for e in sub]
      for col in ['low','dpass','passed','independent','B','C','D']:
       t[mode+'_'+col]=mean([u[col] for u in group])
       t[mode+'_'+col+'_voxel']=rate(sum(u[col]*u['n'] for u in group),sum(u['n'] for u in group))
     results.append(t)

 table(U/'registry.csv',registry)
 table(dest/'per_case.csv',results);table(dest/'flips.csv',switch)
 dump(dest/'differences.json',miss)
 if not results:return
 x=pd.DataFrame(results)
 x['source']=x.case.str.split('_').str[0]
 groups=['model','variant','volume']
 for n,df in [('case11',x),('source8',x.groupby(groups+['source']).mean(numeric_only=True).reset_index())]:
  q=df.groupby(groups).mean(numeric_only=True);q['denom']=df.groupby(groups).size()
  tmp=dest/(n+'.tmp');q.to_csv(tmp);tmp.replace(dest/(n+'.csv'))
 out=[]
 for (m,j,vol),df in x.groupby(groups):
  others=([base(m,j)]+(['ABAB','Bxy','unit'] if j=='ABBA' else [])+(['a008'] if j=='an008' else []))
  for b in others:
   if j==b:continue
   other=x[(x.model==m)&(x.variant==b)&(x.volume==vol)]
   c=df.merge(other,on=['source','case'],suffixes=('','_b'))
   if not len(c):continue
   for col in ['PQ','mSA','fgDice','Dice','shared_rate','merge','split']:
    delta=(c[col]-c[col+'_b']).groupby(c.source).mean()
    out.append(dict(model=m,variant=j,volume=vol,baseline=b,metric=col,n=len(delta),cases=len(c),win=sum(delta>0),tie=sum(delta==0),loss=sum(delta<0),delta=delta.mean(),by=delta.to_json(),leaveone=(delta.sum()-delta).div(len(delta)-1).to_json() if len(delta)>1 else None,minimum=delta.min(),maximum=delta.max()))
 table(dest/'effects.csv',out)
 print(time.ctime(),len(results),len(miss))
if __name__=='__main__':build()
