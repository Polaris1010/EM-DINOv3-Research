from aggregate10_sq import *
from review10 import review
import traceback
def status():
 s=[]
 for m in old:
  s.append(dict(model=m,state='R9_REUSE',checkpoint=read(Y/'audit'/('anchor_'+m+'.json'))['checkpoint'],views=22))
 for m in jobs:
  x=read(Y/'status'/(m+'.json'))
  loc=path(m)/'trace.jsonl'
  row=dict(model=m,state=x['stage'],host=x['host'],index=x['index'],uuid=x.get('uuid'),pid=x['pid'],checked=x['time'],other_pid=x.get('other_pid'),session=x.get('session',''),step=0,views=sum(2*scorefile(m,k).exists() for k in V),ready=sum((rel(m,k)/'ready').exists() for k in V))
  if loc.is_file():
   for line in subprocess.check_output(['tail','-n','3',str(loc)],text=True).splitlines():
    try:r=json.loads(line)
    except ValueError:continue
    row.update(step=r['update'],seconds=r['seconds'],peak=r['peak_allocated_GiB'])
  s.append(row)
 table(Y/'registry.csv',s)
 return s[len(old):]
def history():
 chk=[]
 for m in models:
  for v in ['V0','V15']:
   ps=Q if m in old else Y
   scores=defaultdict(list)
   for k in V:
    fn=ps/'score'/f'{m}_{k}.json'
    if not fn.exists():continue
    x,=[item for item in read(fn) if item['volume']==v]
    scores[k.split('_')[0]].append(x['PQ'])
   vals=list(itertools.chain(*scores.values()))
   if len(vals)==11:
    chk.append(dict(model=m,volume=v,PQ8=mean([mean(x) for x in scores.values()]),PQ11=mean(vals)))
 table(Y/'audit/recompute.csv',chk)
 for n in ['8','11']:
  ref={(x['model'],x['volume']):x for x in csv.DictReader((VAL/f'macro{n}.csv').open())}
  for x in chk:assert abs(float(ref[x['model'],x['volume']]['PQ'])-x['PQ'+n])<1e-10
 return len(chk)
def dynamics():
 points=[100,200,2000,6000,10000]
 stats=[];summ=[];checks=[]
 for m in jobs:
  tr=path(m)/'trace.jsonl'
  if not tr.exists():continue
  rec=[]
  with tr.open() as fh:
   for ln in fh:
    if not ln.endswith('\n'):break
    r=json.loads(ln);i=r['update'];rec.append(r)
    assert i==len(rec)==r['actual']
    if not r.get('dynamics'):continue
    t=r['dynamics']
    for j,stage in enumerate(t['stage']):
     xx=np.asarray(stage)
     a,c=xx[:,3],xx[:,5];assert np.array_equal(a*(1 if j else .5),c)
     stats.append(dict(model=m,step=i,domain=r['domain'],segment=0 if i<=2000 else 1 if i<=6000 else 2,stage=j+2,CNN=xx[:,1].mean(),raw=a.mean(),effective=c.mean(),rho=(c/xx[:,1].clip(1e-8)).mean(),gate=t['gates'][j],gate_grad=t['grad'][j],projection=t['out'][j][0],proj_grad=t['out'][j][1],peak=r['peak_allocated_GiB'],elapsed=r['seconds']))
  for n in points:
   if len(rec)<n:continue
   if n==100:
    if (path(m)/'prefix100.json').exists():checks.append(dict(model=m,step=n,**read(path(m)/'prefix100.json')))
    continue
   if not (path(m)/f'ids{n}.json').exists():continue
   r=read(path(m)/f'paired{n}.json')
   assert r==read(Q/'training'/('PH-15' if m.endswith('15') else 'H-16')/f'paired{n}.json')
   checks.append(dict(model=m,step=n,**r,idsha=read(path(m)/f'ids{n}.json')))
  for lo,hi in [(0,2000),(2000,6000),(6000,10000)]:
   for domain in ['me2','cem']:
    ll=[a['terms'] for a in rec[lo:hi] if a['domain']==domain]
    if not ll:continue
    for j,arr in enumerate(np.moveaxis(np.asarray(ll),1,0)):
     assert np.isfinite(arr).all()
     if j or domain=='cem' or m.startswith('HN'):assert not arr[:,4].any()

     summ.append(dict(model=m,domain=domain,lo=lo+1,hi=min(hi,len(rec)),level=j,n=len(arr),touch_empty=(arr[:,5]==0).mean(),hbg_empty=(arr[:,7]==0).mean(),excluded_ratio=rate(arr[:,6].sum(),arr[:,5:7].sum()),**dict(zip(read(Y/'source/resolved_config.json')['columns'],arr.mean(0)))))
 for n,rows in [('paired_hashes',checks),('dynamics',stats),('loss_terms',summ)]:
  table(Y/'training'/(n+'.csv'),rows)
 for sd in ['15','16']:
  for n in points[1:]:
   hashes={r['idsha'] for r in checks if r['model'].endswith(sd) and r['step']==n}
   assert len(hashes)<=1
 return checks
def show(v):
 return 'NA' if pd.isna(v) else f'{v:.5f}'
def sums(s,final=False):
 m8=pd.read_csv(VAL/'macro8.csv').set_index(['model','volume'])
 pool=pd.read_csv(VAL/'pooled.csv').set_index(['model','volume'])
 def item(m,v='V0',measure='PQ'):return m8.loc[(m,v),measure]
 def av(g,v='V0',measure='PQ'):return np.mean([item(g+'-'+i,v,measure) for i in ['15','16']])
 def peaks(g):return np.mean([pool.loc[(g+'-'+i,'V0'),'pooledPeak'] for i in ['15','16']])
 a=max(av('H'),av('HM'))+.02
 b=max(av('H','V15'),av('HM','V15'))+.015
 p=peaks('H')
 t=['# R10 内部验证','',time.strftime('%F %T UTC',time.gmtime())+' · '+('计算已收齐，见验收项' if final else 'PARTIAL')+' · S2 置信度过滤配对证据 PENDING','',
 '## 主指标与复用范围','八来源等权。Pyra 四块先平均，V0 为主。小实例宏召回仅含六个有分母来源，峰值过门按 894 个实例池化。','',
 '|模型|状态|视图|V0 PQ|V15 PQ|V0 mSA|Dice|小实例召回|峰值通过|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
 for m in models:
  row=next((r for r in s if r['model']==m),dict(state='R9 复用',views=22))
  t.append('|'+m+'|'+row['state']+'|'+str(row['views'])+'|'+'|'.join(map(show,[item(m),item(m,'V15'),item(m,'V0','mSA'),item(m,'V0','Dice'),item(m,'V0','small'),pool.loc[(m,'V0'),'pooledPeak']]))+'|')
 t+=['',f'IB 双种子门槛为 V0 ≥ {a:.7f}、V15 ≥ {b:.7f}、小实例峰值通过 ≥ {p:.7f}。程序使用未舍入值。','',
 '## 四格与交互','|视图|种子|H|PH|IB|PIB|原骨干差 pp|新骨干差 pp|交互 pp|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
 for v in ['V0','V15']:
  for seed in ['15','16','mean']:
   h,ph,i,j=[av(g,v) if seed=='mean' else item(g+'-'+seed,v) for g in ['H','PH','IB','PIB']]
   t.append('|'+v+'|'+seed+'|'+'|'.join(map(show,[h,ph,i,j,100*(h-ph),100*(i-j),100*(i-j-h+ph)]))+'|')
 t+=['','## 监督变化与小实例','HM-16 相对 H-16 的小实例峰值通过在六来源宏平均下降 %.3f pp，在 894 个 ID 池化下降 %.3f pp。两者分母不同。'%((item('H-16','V0','small_peak')-item('HM-16','V0','small_peak'))*100,(pool.loc[('H-16','V0'),'pooledPeak']-pool.loc[('HM-16','V0'),'pooledPeak'])*100)]
 if final:
  tr=pd.read_csv(A/'gt_transitions.csv')
  eff=pd.read_csv(FOLD/'effects.csv',dtype={'seed':str})
  t+=['','|V0 对比|seed|PQ pp|小实例 Lost|Gained|净恢复|','|---|---|---:|---:|---:|---:|']
  for (c,sd),j in tr[(tr['view']=='V0')&(tr.small==1)].groupby(['pair','seed']):
   a1,a2=c.split('-');g=sum(j.transition=='Gained');l=sum(j.transition=='Lost')
   assert len(j)==894 and g-l==sum(j.tp_y-j.tp_x)
   t.append(f'|{c}|{sd}|{100*(item(a1+"-"+str(sd))-item(a2+"-"+str(sd))):+.3f}|{l}|{g}|{g-l}|')
  q=eff[(eff.level=='source')&(eff.metric=='PQ')&(eff['view']=='V0')&(eff.contrast=='I')]
  t+=['','|来源|交互 15 pp|交互 16 pp|均值 pp|','|---|---:|---:|---:|']
  for k,j in q.groupby('key'):
   t.append('|'+k+'|'+'|'.join(show(j[j.seed==i].value.iloc[0]) for i in ['15','16','mean'])+'|')
  vec=q[q.seed=='mean'].value
  ok=(av('IB')>=a and av('IB','V15')>=b and peaks('IB')>=p)

  risk=av('IB',measure='small')<av('H',measure='small') or any(pool.loc[('IB-'+sd,'V0'),'pooledSmallRecall']<pool.loc[('H-'+sd,'V0'),'pooledSmallRecall'] for sd in ('15','16'))
  gain=all(item('IB-'+sd)>item('H-'+sd) and item('PIB-'+sd)>=item('PH-'+sd) and float(q[q.seed==sd].value.mean())>0 for sd in ('15','16')) and min(vec.sum()-vec)>0
  t+=['','## 裁决',f'预设性能与峰值门槛满足 {ok}。小实例召回风险 {risk}。跨骨干放大证据满足保守条件 {gain}。最不利来源交互为 {vec.min():+.3f} pp，最不利留一来源均值为 {min((vec.sum()-vec)/7):+.3f} pp。','仅建议申请第三种子复核。' if ok and not risk else '暂不建议追加第三种子。','HN 是联合干预，Peak 只有给定 HN 后的增量。ZIB 同时减小梯度总量。节点与组别绑定，两种子只支持内部初筛。']
 else:t+=['','新增干预、逐 ID 恢复与损伤、交互及第三种子建议待完整配对。失配或早期分数不能触发替换。进度见 registry.csv。']
 t+=['','## 可比边界','[OHEM](https://arxiv.org/abs/1604.03540) 已研究在线挑选困难样本。[ICI](https://arxiv.org/abs/2304.06229) 已覆盖实例等权与中心监督。[Neven 等](https://arxiv.org/abs/1906.11109) 第 5 页给出种子图回归。[3D U-Net](https://arxiv.org/abs/1606.06650) 研究了稀疏切片监督。[BiCC](https://arxiv.org/abs/2609.30223) 讨论实例均衡与假阳性的权衡。有限检索无法主张组件首创。本试验识别配方与骨干的交互，无法分离 HN 内两项。','', '原生验证网格按有效正 ID 逐实例生成量化 D，接触双侧置零，XY/Z 各自去重且可交叠。核心候选断裂指核心内 26 邻域联合候选多连通分量。B 和 FG 同通道。历史 H-15 按 R9 记录复用。无外评。']
 q=Y/'tmp/report.new';q.write_text('\n'.join(t)+'\n');q.replace(Y/'REPORT.md')
if __name__=='__main__':
 ss=status();print('verified macro rows',history());sums(ss);dump(Y/'PARTIAL',dict(missing='8 new 10k + 176 new views and final checks',time=time.time()))

