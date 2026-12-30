from base8 import *
import statistics as st,traceback,datetime
variants=['V0','C2b','V15']
arms=[m.split('-')[0] for m in jobs]
models=[a+'-'+str(s) for a in arms for s in (15,16,17)]
def ms(x):return f'{st.mean(x):.4f} ± {st.stdev(x):.4f}'
def avg(rows,col):
 v=defaultdict(list)
 for r in rows:v[r['source']].append(float(r[col]))
 assert len(v)==8
 return st.mean(st.mean(q) for q in v.values())
def inside():
 data=[];seen=set();a={}
 for m in models:
  for k in V:
   p=scorefile(m,k)
   if not p.is_file():continue
   rows=read(p)
   assert len(rows)==3
   for r in rows:
    j=m,k,r['variant']
    assert r['model']==m and r['case']==k and j not in seen and j[2] in variants
    assert r['TP']+r['FN']>0 and all(0<=r[c]<=1 for c in ['PQ','mSA','Dice','shared'])
    seen.add(j);data.append(r)
  for v in variants:
   rows=[r for r in data if r['model']==m and r['variant']==v]
   if len(rows)!=11:continue
   stem=next(r for r in rows if 'stem_' in r['case'])
   a[m,v]=dict(**{c:avg(rows,c) for c in ('PQ','mSA','Dice','shared')},StemPQ=stem['PQ'],StemSmallRecall=stem['small'],bgFP=sum(r['bgFP'] for r in rows))
 table(Y/'internal_3seed_by_volume.csv',data)
 result=[]
 for arm in arms:
  for v in variants:
   sub=[a[f'{arm}-{s}',v] for s in (15,16,17) if (f'{arm}-{s}',v) in a]
   r=dict(arm=arm,variant=v,n_seeds=len(sub))
   for c in ['PQ','mSA','Dice','shared','StemPQ','StemSmallRecall','bgFP']:
    for s in [15,16,17]:r[c+str(s)]=a.get((f'{arm}-{s}',v),{}).get(c,'NA')
    if len(sub)==3:
     val=[x[c] for x in sub];r[c+'_mean']=st.mean(val);r[c+'_sd']=st.stdev(val)
    else:r[c+'_mean']=r[c+'_sd']='NA'
   result.append(r)
 table(Y/'internal_3seed_summary.csv',result)
 return a,len(seen)
def paired(a):
 if len(a)!=63:return False
 for m in jobs:
  p=path(m)
  if not (Y/'status'/('roll11_'+m+'.ok')).exists():return False
  assert read(p/'DONE.json')['actual']==10000 and read(p/'encoder_initial.json')==read(p/'encoder_final.json')
  assert read(p/'config10000.json')==meta(m)
  if not m.startswith('HN-') and any(a[m,v]['PQ']<=0 for v in variants):raise ValueError(m+' missing valid matches')
  for i in [200,2000,6000,10000]:
   for n in [f'paired{i}.json',f'ids{i}.json']:
    assert read(path(jobs[0])/n)==read(p/n)
   assert (p/f'iteration_{i}.pth').is_file()
 return True
def internal_text(a,n):
 t=['# R11 · 第三种子配对复核','',f'内部已核算 {n}/693 个评分视图。前两种子来自 R9/R10。按八来源平均后计算三种子均值和样本标准差，Pyra 仅四个验证块。bgFP 为每颗种子 11 卷合计。','',
 '|组|协议|种子数|PQ3D|mSA|Dice|Stem PQ|Stem 小实例召回|bgFP|共享种子率|','|---|---|---|---|---|---|---|---|---|---|']
 for arm in arms:
  for v in variants:
   sub=[a[f'{arm}-{s}',v] for s in (15,16,17) if (f'{arm}-{s}',v) in a]
   t.append('|'+ '|'.join([arm,v,str(len(sub))]+[ms([r[c] for r in sub]) if len(sub)==3 else 'NA' for c in ['PQ','mSA','Dice','StemPQ','StemSmallRecall','bgFP','shared']])+'|')
 t+=['','## IB 的同种子配对差值（PQ3D，pp）','']
 for v in variants:
  for q in ['H','PIB','ZIB']:
   if all((f'{m}-{i}',v) in a for m in ['IB',q] for i in (15,16,17)):
    d=[100*(a[f'IB-{i}',v]['PQ']-a[f'{q}-{i}',v]['PQ']) for i in [15,16,17]]
    t.append(f'- {v} IB − {q} {ms(d)}，逐种子 '+', '.join(f'{v0:+.4f}' for v0 in d))
 t+=['','## HN 检查','']
 for i in [15,16,17]:
  p=a.get((f'HN-{i}','V0'))
  if p:
   rs=[next(r for r in read(scorefile(f'HN-{i}',k)) if r['variant']=='V0') for k in V]
   t.append(f"- HN-{i} V0 PQ {p['PQ']:.5f}，零匹配卷 {sum(r['TP']==0 for r in rs)}/11，空预测卷 {sum(r['TP']+r['FP']==0 for r in rs)}/11。")
 return t
def external():
 import xdata as ex
 folder=ex.ext
 keys=ex.keys
 assert len(keys)==16 and 'salivary_gland' in keys and not any('pyra' in k.lower() for k in keys)
 if not (Y/'status/B_ready').exists():
  dump(folder/'manifest.json',dict(keys=keys,models=jobs,weights={m:ex.good(m) for m in jobs}))
  dump(Y/'status/B_ready',dict(time=time.time()))
 prior=[a+'-'+str(i) for a in ['IB','H','PIB','ZIB','HN'] for i in [15,16]]
 W=Path(os.environ['w'])/'external';Q=Path(os.environ['b'])/'external'
 baselines=['MitoNet-ZS','MitoNet-FT','uSAM2-AIS','uSAM2-APG']
 data={}
 groups={'MB1':[k for k in keys if k in ex.mbdata.M],'ME2-10':[k for k in keys if k not in ex.mbdata.M]}
 assert [len(x) for x in groups.values()]==[6,10]
 def add(r,origin):
  m,k,v=r['model'],r['case'],r['view']
  j=m,k,v
  assert k in keys and j not in data
  data[j]=dict(model=m,case=k,view=v,dataset='MB1' if k in groups['MB1'] else 'ME2-10',origin=origin,**{f:r.get(f) for f in 'PQ mSA Dice SQ RQ TP FP FN pred bgFP'.split()})
 for r in csv.DictReader((W/'comparison/by_volume.csv').open()):
  if r['case'] in keys and r['model'] in baselines and r['view']=='native':add(r,'native')
 for m,k in itertools.product(prior+jobs,keys):
  if m in prior:
   p=(Q if m.startswith('H-') else W)/'score'/(m+'_'+k+'.json')
   if p.exists():
    for r in read(p):
     assert (m,k)==(r['model'],r['case'])
     if r['view'] in ['V0','V15']:add(r,'archive')
  p=ex.scored(m,k)
  if p.exists():
   for r in read(p):
    assert (m,k)==(r['model'],r['case'])
    add(r,'new' if m in jobs else 'C2b replay')
 table(Y/'external_3seed_by_volume.csv',list(data.values()))
 t=['','## 外评（固定 10k，仅记录）','','|数据|模型|口径|完整种子|PQ3D|mSA|Dice|','|---|---|---|---|---|---|---|']
 res=[];exact={};ok=True
 for d,ks in groups.items():
  for arm in arms+baselines:
   native=arm in baselines
   target=1 if native or arm in ['PH','HM'] else 3
   for v in (['native'] if native else variants):
    seeds=[arm] if native else [arm+'-'+str(i) for i in ([17] if target==1 else [15,16,17])]
    complete=[m for m in seeds if all((m,k,v) in data for k in ks)]
    if target!=len(complete):ok=False
    rec=dict(dataset=d,arm=arm,view=v,n=len(complete),expected=target,cases=len(ks))
    line=[]
    for f in ['PQ','mSA','Dice','SQ','RQ','TP','FP','FN','pred','bgFP']:
     vals=[]
     for m in complete:
      q=[float(data[m,k,v][f]) for k in ks if data[m,k,v][f] not in ('','NA',None,'None')]
      if not q:continue
      val=st.mean(q) if f in ['PQ','mSA','Dice','SQ','RQ'] else sum(q)
      vals.append(val);rec[f+'_'+m[-2:]]=val
     if len(vals)==target:
      rec[f+'_mean']=st.mean(vals)
      rec[f+'_sd']=st.stdev(vals) if target==3 else None
      if f=='PQ':exact[d,arm,v]=st.mean(vals)
      line.append(ms(vals) if target==3 else f'{vals[0]:.4f}')
     else:line.append('NA')
    res.append(rec)
    t.append('|'+'|'.join([d,arm,v,str(len(complete))]+line[:3])+'|')
 table(Y/'external_3seed_summary.csv',res)
 t+=['','### C2b 对原生后处理的 PQ 差值（pp）','']
 for d in groups:
  for r in baselines:
   if (d,r,'native') in exact and (d,'IB','C2b') in exact:
    t.append(f"- {d} IB − {r} {100*(exact[d,'IB','C2b']-exact[d,r,'native']):+.3f}")
 for d in groups:
  for arm in ('H','PIB','ZIB'):
   for v in variants:
    if (d,arm,v) in exact and (d,'IB',v) in exact:
     t.append(f"- {d} {v} IB − {arm} {100*(exact[d,'IB',v]-exact[d,arm,v]):+.3f} pp")
 t+=['','PH、HM 外评仅第 17 种子。原生基线保留各自后处理。汇总表的计数按卷合计，SQ 仅有匹配时计入。']
 return t,ok and all((Y/'status'/('ext11_'+m+'.ok')).exists() for m in jobs)
def run():
 a,n=inside()
 text=internal_text(a,n)
 done=False
 if paired(a):
  if not (Y/'status/A_PASS').exists():dump(Y/'status/A_PASS',dict(time=time.time(),views=n))
  more,done=external();text+=more
 else:text+=['','外评未放行。待七组 10k、逐卷结果与种子内配对检查完成。']
 p=Y/'tmp/REPORT.new';p.write_text('\n'.join(text)+'\n');p.replace(Y/'REPORT.md')
 print(time.ctime(),n,'complete',done)
 if done:
  files=[Y/n for n in ['REPORT.md','gpu_dispatch.log','internal_3seed_summary.csv','internal_3seed_by_volume.csv','external_3seed_summary.csv','external_3seed_by_volume.csv','protocol.json']]
  files+=sorted((Y/'source').rglob('*.py'))+sorted((Y/'score').glob('*.json'))+sorted((Y/'external/score').glob('*.json'))
  (Y/'SHA256SUMS').write_text(''.join(sha(f)+'  '+str(f.relative_to(Y))+'\n' for f in files))
  dump(Y/'STOP_QUEUE',dict(time=time.time()))
  dump(Y/'ALL_DONE',dict(sha=sha(Y/'SHA256SUMS'),internal=n,time=time.time()))
 return done
if __name__=='__main__':
 while True:
  try:
   if run():break
  except Exception:traceback.print_exc()
  time.sleep(100)
