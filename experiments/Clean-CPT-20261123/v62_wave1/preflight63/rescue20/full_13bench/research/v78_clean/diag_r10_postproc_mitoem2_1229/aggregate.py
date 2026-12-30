from pathlib import Path
import numpy as np, json,hashlib,itertools,csv,os
from statistics import mean
from collections import Counter
from base8 import V,Y,U,E,O,B,sha,read,table,dump

X=Path(__file__).resolve().parent
assert os.environ['CUDA_VISIBLE_DEVICES']==''
R9=Path(os.environ['b'])
A=['V0','V_vox64','V1','V3','V5','V10','V15']
D=['B0','B1','B2','B3']
arms=['H','HM','IB','PIB']
models=[m+'-'+j for m in arms for j in ['15','16']]
allkeys=list(itertools.product(models,V))
r={};checks=[]
metrics=['PQ','mSA','Dice','small','TP','FP','FN','GT','bgFP','merge','split','shared']
def eq(a,b):
 if a is None or b is None:return a is b
 return float(a).hex()==float(b).hex()
for m,k in allkeys:
 z=X/'rows'/(m+'_'+k+'.json')
 if not z.exists():continue
 data=read(z)
 assert (data['model'],data['case'])==(m,k) and data['anchor']
 assert [t['variant'] for t in data['rows']]==A+D
 ref=(Y if 'IB' in m else R9)/'score'/z.name
 hist=read(ref)
 for t in data['rows']:
  v=t['variant'];r[m,k,v]=dict(model=m,level='case',case=k,source=k.split('_')[0][4:],**t)
  assert t['TP']+t['FN']==t['GT']
  assert t['bgFP']<=t['FP']
  for f in ['PQ','mSA','Dice','shared']:assert 0<=t[f]<=1
  if v in ('V0','V15'):
   hh=hist[0 if v=='V0' else 1]
   ok=all(eq(t[f],hh[f]) for f in metrics)
   assert ok and hh['marker']==data['marker'] and hh['volume']==v
   checks.append(dict(model=m,case=k,variant=v,marker=data['marker'],identical=ok,metrics='|'.join(metrics),sha256=sha(ref)))
 for f in ['bgFP','TP','FP','merge','split']:
  a=[r[m,k,v][f] for v in A[:1]+A[2:]]
  if f!='FP':assert a==sorted(a,reverse=True)
 assert len(set(r[m,k,v]['shared'] for v in A+['B1','B3']))==1
 assert r[m,k,'B3']['bgFP']<=r[m,k,'B1']['bgFP']
print('keys',len(r)//11,'anchors',len(checks))
if len(checks)!=176:raise SystemExit(2)
table(X/'anchor_audit.csv',checks)
sources=sorted(set(k.split('_')[0][4:] for k in V))
assert len(sources)==8
macro={};pairs={};fields=['PQ','mSA','Dice','shared','small','stemPQ','stemSmall','bgFP','merge','split','TP','FP','FN','GT','smallN','smallTP']
def avg(a):
 l=[b for b in a if b is not None]
 return mean(l) if l else None
for track,labels in [('track_a_vcurve',A),('track_b_mitoem2_postproc',D)]:
 rows=[]
 for m,v in itertools.product(models,labels):
  ts=[r[m,k,v] for k in V]
  stem=r[m,'me2-stem_val01',v]
  for t in ts:
   if t['source']=='stem':t.update(stemPQ=t['PQ'],stemSmall=t['small'])
  rows.extend(ts)
  out=dict(model=m,variant=v,level='macro8',case='ALL',source='ALL',cases=11,sources=8,stemPQ=stem['PQ'],stemSmall=stem['small'])
  for f in ['PQ','mSA','Dice','shared','small']:
   ss=[avg(t[f] for t in ts if t['source']==s) for s in sources]
   out[f]=avg(ss)
   if f=='small':out['smallSources']=sum(t!=None for t in ss)
  for f in ['bgFP','merge','split','TP','FP','FN','GT','smallN','smallTP']:
   out[f]=sum(t[f] for t in ts)
  assert out['GT']==3347 and out['smallN']==894
  rows.append(out);macro[m,v]=out
 table(X/(track+'.csv'),rows)
 for arm,v in itertools.product(arms,labels):
  l=[macro[arm+'-'+j,v] for j in ['15','16']]
  pairs[arm,v]=dict(arm=arm,variant=v,**{f:avg(t[f] for t in l) for f in fields})
table(X/'paired_summary.csv',list(pairs.values()))
def diff(m,v,t,f):return pairs[m,v][f]-pairs[m,t][f]
def points(d):return f'{d*100:+.2f}'
def tab(names):return ['| '+' | '.join(names)+' |','|'+'|'.join(['---']*len(names))+'|']
def row(*v):return '| '+' | '.join(map(str,v))+' |'
def fmt(x):return f'{x:.4f}'
a=pairs
def point(m,v,f='PQ'):return a[m,v][f]
def gain(m,v,t,f='PQ'):return points(diff(m,v,t,f))
def num(x):return f'{x:g}'
def counts(m,v,t):return num(diff(m,v,t,'bgFP'))
w={v:[m for m in arms if m!='IB' and point('IB',v)<=point(m,v)] for v in A}
seed_w={j:[(v,m) for v in A for m in ['H','HM','PIB'] if macro['IB-'+j,v]['PQ']<=macro[m+'-'+j,v]['PQ']] for j in ['15','16']}
def ranges(z):return '、'.join(z) if z else '无'
top=lambda f:max(A,key=lambda v:point('IB',v,f))
L=['# R10 内部验证 · 实例过滤与分水岭对照','',
'**复现**　8 个模型 × 11 卷，V0 与 V15 共 176 条回执，标记哈希和 12 项统计逐项一致。44 条 H/HM 输入沿用 R9 复用链，其中 H-15 的原始缓存来自 R8。没有网络前向、训练、外部测试或阈值刷新。','',
'**口径**　历史 V0 已剔除小于 20 体素的种子。Track A 完全沿用该规则，V0 只关闭最终实例删除。Track B 按本次文字定义另算无种子过滤的 B0，两者不可混用。最终 64 体素过滤在 A 中晚于六连通重标号，在 B1 中早于重标号。','',
'**IB 双种子均值**　B1 相比历史 V0、V15 的 PQ3D 差值分别为 '+gain('IB','B1','V0')+'、'+gain('IB','B1','V15')+' pp。Stem 小实例召回差值分别为 '+gain('IB','B1','V0','stemSmall')+'、'+gain('IB','B1','V15','stemSmall')+' pp。','',
'**跨阈值对照**　IB 在 '+str(sum(not w[v] for v in A))+'/7 个点同时领先其他三组。未同时领先的点为 '+ranges([v+'（'+','.join(w[v])+'）' for v in A if w[v]])+'。按单种子和 3 个对照逐点检查，seed 15、16 分别未胜出 '+str(len(seed_w['15']))+'/21、'+str(len(seed_w['16']))+'/21 次。仅限描述性比较。','',
'**解码路径**　IB 的 B1−B2 为 '+gain('IB','B1','B2')+' pp。B2 同时改变前景、种子 B 阈值、D 条件与地形。这一差值衡量整条 BCD 与 BC 路径的差异，无法单独识别 D 的贡献。B2 按给定阈值实施，保留历史 26 邻域种子和 6 邻域分水岭，未声称与上游其他版本逐位相同。','',
'## Track A · 八来源 PQ3D','']+tab(['组']+A)
for m in arms:L.append(row(m,*[fmt(point(m,v)) for v in A]))
L+=['','## IB 的保真度与误检','']+tab(['过滤','PQ3D','mSA','Dice','Stem PQ','Stem 小实例召回','bgFP','Merge','Split','共享种子率'])
def line(m,v):
 t=a[m,v]
 return [*(fmt(t[f]) for f in ['PQ','mSA','Dice','stemPQ','stemSmall']),*(num(t[f]) for f in ['bgFP','merge','split']),fmt(t['shared'])]
for v in A:L.append(row(v,*line('IB',v)))
L+=['','下面只描述相对 V0 的实测折衷。没有预先指定误检和召回的兑换比例，因此不把验证集单点最高值定为最终阈值。','']
for v in ['V_vox64','V1','V3','V5','V10','V15']:
 L.append('- '+v+' 相对 V0，IB 的 PQ3D '+gain('IB',v,'V0')+' pp，Stem 小实例召回 '+gain('IB',v,'V0','stemSmall')+' pp，bgFP 减少 '+num(-diff('IB',v,'V0','bgFP'))+'。')
L+=['','## Track B · 分水岭与双过滤','']+tab(['组','方案','PQ3D','mSA','Dice','Stem PQ','Stem 小实例召回','bgFP','Merge','Split','共享种子率'])
for m,v in itertools.product(arms,D):L.append(row(m,v,*line(m,v)))
L+=['','## 净变化（pp）','']+tab(['组','B1−V0','B1−V15','B1−B0','B1−B2','B3−B1','B1−V0 Stem PQ','B1−V0 Stem 小召回','B1−V15 Stem 小召回'])
for m in arms:
 L.append(row(m,*[gain(m,'B1',v) for v in ['V0','V15','B0','B2']],gain(m,'B3','B1'),gain(m,'B1','V0','stemPQ'),gain(m,'B1','V0','stemSmall'),gain(m,'B1','V15','stemSmall')))
L+=['','## 可复核口径','',
'逐卷对每个种子独立打分。先平均 Pyra 的四个内部块，再对八个来源等权，最后对两个种子等权。bgFP、Merge、Split 为每个种子 11 卷计数总和的双种子均值。Merge/Split 表示重叠图中一对多关系，不能直接解释为错误例数。共享率以全部有效 GT 为分母，使用最终体积过滤前的标记。','',
'小实例按 GT 在有效区内体积小于 15M nm³ 固定定义。Stem 小实例共 678 个。每卷先整卷匹配再计算小实例召回。无分母记空白。所有删除按原生网格预测体素数计算，GT 不做大小过滤。B3 在 B1 重标号后只删体积小于 15M nm³、平均 B 小于 0.75 且最大 D 小于 0.35 的实例。','',
'输出含逐卷、分种子八来源宏均、双种子摘要及锚点清单。重建实例后按预测 ID 保留集合复用完整交叠图，逐阈值重新匹配，保留 IoU 等号和历史平局规则。']
assert sum(t['smallN'] for t in [r['IB-16','me2-stem_val01','V0']])==678
tmp=X/'report.new'
tmp.write_text(chr(10).join(L)+chr(10));tmp.replace(X/'REPORT.md')
dump(X/'protocol.json',dict(workers=7,cuda=False,models=models,validation=V,seed_connectivity=26,ws_connectivity=6,cc=6,B0=[.85,.5,.25,.50,0,0],B1=[.85,.5,.25,.50,20,64],B2=[.95,.5,None,.60,20,64],B3='B1 plus small, meanB<.75 and maxD<.35',historical_seed_min=20,order=['seedB>','C<','D>','FG>','minSeed','minFinal'],score=sha(O/'score.py'),decoder=sha(B/'decode.py'),history=sha(E/'scores8.py')))
print('checked',len(r),len(pairs))
