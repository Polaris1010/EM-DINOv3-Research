from ext10 import *
import math,csv,datetime,traceback
from statistics import mean
out=ext/'comparison'/'native'
z=F.parent/'benchmark'
old={'MitoNet-ZS':'zs','MitoNet-FT':'ft','uSAM2-AIS':'ais'}
refs=list(old)+['uSAM2-APG']
groups={m:[m] for m in refs+arms}
pairs={m+'-avg':[m+'-15',m+'-16'] for m in ('IB','PIB','HN','ZIB')}
groups.update(pairs)
sets={'MB1-6':keys[:6],'ME2-10':keys[6:]}
assert set(keys[:6])==set(mbdata.M)
metrics='mSA PQ Dice IoU SQ RQ F150 F175 recall'.split()
counts='TP FP FN pred GT'.split()
def save(n,rows):
 p=out/n
 t=p.with_suffix('.part')
 with t.open('w',newline='') as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
 t.replace(p)
def run():
 data={};gt={};problems=[]
 def add(m,k,v,r,p):
  a=dict(model=m,case=k,dataset='MB1-6' if k in mbdata.M else 'ME2-10',view=v)
  a.update({i:r.get(i) for i in metrics})
  for i in ('TP','FP','FN'):a[i]=int(r[i])
  a['pred']=a['TP']+a['FP'];a['GT']=a['TP']+a['FN']
  assert a['GT']==gt.setdefault(k,a['GT']) and a['GT']>0,(k,m,a['GT'],gt[k])
  a['recall']=a['TP']/a['GT']
  if not a['TP']:a['SQ']=None
  for i in metrics:
   if a[i] is None and i=='SQ':continue
   assert math.isfinite(a[i]) and 0<=a[i]<=1.000001,(m,k,i,a[i])
  assert abs(a['PQ']-a['RQ']*(a['SQ'] or 0))<1e-6 and abs(a['RQ']-2*a['TP']/(a['pred']+a['GT']))<1e-6,(k,m,a)
  assert (m,k,v) not in data
  data[m,k,v]=dict(a,receipt=str(p),sha256=sha(p),method='native' if m in refs else v,reference_checked=r.get('reference_checked','NA'))
 for k in keys:
  for m,folder in old.items():
   p=z/'v77_official_me2_cem'/folder/(k+'.json')
   r=read(p)
   assert r['volume']==k and r['model']==folder
   assert abs(mean(r['SA'+str(i)] for i in range(50,100,5))-r['mSA'])<1e-8
   r.update(PQ=r['PQ3D'],Dice=r['Dice3D'],IoU=r['IoU3D'],F150=r['F1_50'],F175=r['F1_75'])
   add(m,k,'native',r,p)
  for m in ['uSAM2-APG']+arms:
   apg=m=='uSAM2-APG'
   p=z/'v78_ext_1226d'/'val'/('APG_'+k)/'BCD.json' if apg else scored(m,k)
   if not p.is_file():continue
   rr=read(p)
   assert len(rr)==2
   if not apg:assert rr[0]['pre_filter']==rr[1]['pre_filter'] and rr[0]['marker']==rr[1]['marker']
   for r in rr:
    if apg and r['volume']!='V0': continue
    assert r['case']==k and r['model']==('APG' if apg else m)
    assert r['K']==math.ceil(15e6/np.prod(mbdata.sp78[k] if k in mbdata.M else ts.spacing(k))),(k,m,r['K'])
    if abs(r['PQ']-r['referencePQ'])>1e-6:problems.append([m,k,r['PQ'],r['referencePQ']])
    add(m,k,'native' if apg else r['view'],r,p)
 assert not problems,problems
 assert len([1 for m,k,v in data if m in refs and v=='native'])==64
 save('by_volume.csv',list(data.values()))
 done=sum(m in arms and v=='V0' for m,k,v in data)
 def available(m,ks,v):
  return [k for k in ks if all((a,k,v) in data for a in groups[m])]
 def row(m,d,v,ks):
  cells=[data[a,k,v] for a in groups[m] for k in ks]
  a=dict(dataset=d,view=v,model=m,n=len(ks),target=len(sets[d]),seeds=len(groups[m]),cases='|'.join(ks))
  for i in metrics:
   vals=[r[i] for r in cells if r[i]!=None]
   a[i]=mean(vals) if vals else None
   if i=='SQ':a['SQ_defined']=len(vals)
  for i in counts:a[i]=sum(r[i] for r in cells)/len(groups[m]) if cells else None
  return a
 now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')
 lines=['# R10 外评同卷对照',f'北京时间 {now}，R10 已评分 {done}/128，{2*done}/256 个视图。仅统计 MB-1 六卷和 ME2 十卷。','',
 '各卷等权。avg 先按种子计算，再取两种子均值。TP/FP/FN 为组内合计，双种子行取两次合计的均值。无 TP 的 SQ 缺失。mSA 取 IoU ≥ 0.50 至 0.95 十档的 TP/(TP+FP+FN) 平均。','',
 '各方法使用各自的后处理。MitoNet 3D ZS/FT（min_size=500）及 μSAM2 AIS/APG 均只列原生结果。R10 的 V0 关闭最终体积过滤，V15 仅对 R10 的预测实例施加 15M nm³ 过滤。GT 不过滤。','',
 'R10 同时给出预指定 IB 与其他组的 V0 和 V15，不按外评择优。外部模型数据暴露不同，历史 ZS 与 AIS 没有官方复核标记。按同一批卷对比，不作共同零样本声明。','']
 def emit(title,rows):
  lines.extend(['## '+title,'','|模型|mSA|PQ3D|Dice|SQ|RQ|TP|FP|FN|','|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
  for r in rows:
   def fmt(i):
    if r[i]==None:return 'NA'
    return ('%.4f'%r[i] if i in metrics else '%g'%r[i])
   lines.append('|'+r['model'].replace('uSAM2','μSAM2')+' ('+r['view']+')|'+'|'.join(fmt(i) for i in 'mSA PQ Dice SQ RQ TP FP FN'.split())+'|')
  lines.append('')
 mac=[]
 for d,ks in sets.items():
  full=[];seeds=[]
  for m in refs+list(pairs)+arms:
   for v in (['native'] if m in refs else ['V0','V15']):
    sub=available(m,ks,v)
    a=row(m,d,v,sub if sub==ks else [])
    a.update(completed=len(sub),missing='|'.join(k for k in ks if k not in sub))
    mac.append(a)
    if sub==ks:(seeds if m in arms else full).append(a)
  emit(f'{d} 同卷对照（只列齐卷结果）',full)
  emit(f'{d} R10 分种子',seeds)
 save('macro.csv',mac)
 if done==128:
  assert len(mac)==56 and len(data)==320 and all(r['n']==r['target'] for r in mac)
 lines.append('计算进度详见 macro.csv 的 completed 和 target。')
 a=out/'REPORT.tmp'
 a.write_text('\n'.join(lines)+'\n');a.replace(out/'REPORT.md')
 print(now,done,'reference PQ differences',problems[:4],flush=True)
 return done
if __name__=='__main__':
 while True:
  if run()==128 or 'loop' not in sys.argv:break
  time.sleep(60)
