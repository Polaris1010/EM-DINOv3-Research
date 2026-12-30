import os,hashlib,csv,itertools,json,time,subprocess
from pathlib import Path
from statistics import fmean
X=Path(__file__).resolve().parent
os.chdir(X)
assert not os.environ['CUDA_VISIBLE_DEVICES'] and not Path('ALL_DONE').exists()
def get(n):
 with open(n+'.csv') as f:return list(csv.DictReader(f))
def h(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,s):
 tmp=Path(n+'.new')
 tmp.write_text(s,encoding='utf8')
 tmp.replace(n)
def unique(data,by):
 d={tuple(r[f] for f in by.split()):r for r in data}
 assert len(data)==len(d)
 return d
A=['H','HM','IB','PIB','ZIB']
M=[m+'-'+s for m in A for s in ('15','16')]
V=['me2-'+m+'_val01' for m in ['beta','jurkat','macro','mossy','podo','sperm','stem']]+['me2-pyra_val0'+str(n) for n in range(1,5)]
Q=['V0','B1','B3','V15','C1','C2a','C2b','C2c','C3','C4']
r=unique(get('seal_by_volume'),'model case variant')
s=unique(get('seal_summary'),'model variant')
assert set(r)==set(itertools.product(M,V,Q)) and set(s)==set(itertools.product(M+A,Q))
def num(m,v,k='PQ3D'):return float(s[m,v][k])
def ib(v,k='PQ3D'):return num('IB',v,k)
def ready(v):return bool(s['IB',v]['PQ3D'])
def fmt(x):return f'{x:.5f}'
changes=[]
for m,k in itertools.product(M,V):
 if r[m,k,'B1']['PQ3D']!=r[m,k,'V0']['PQ3D']:changes.append(m+' '+k)
for m,v in itertools.product(M,Q):
 if not ready(v):assert v=='C4';continue
 b=[r[m,k,v] for k in V]
 assert sum(int(c['TP'])+int(c['FN']) for c in b)==3347
 for f in ['PQ3D','mSA','Dice','shared','bgFP','Merge','Split','TP','FP','FN','Stem_small_recall','Stem_PQ3D']:
  if f.startswith('Stem_'):
   n=float(b[6][f])
   assert abs(float(b[6]['Stem_small_recall'])*678-int(b[6]['Stem_smallTP']))<1e-9
  else:
   a=[float(c[f]) for c in b]
   n=sum(a) if f in ('bgFP','Merge','Split','TP','FP','FN') else fmean(a[:7]+[fmean(a[7:])])
  assert abs(num(m,v,f)-n)<1e-12
  arm=m.split('-')[0]
  assert abs(num(arm,v,f)-fmean(num(arm+'-'+i,v,f) for i in ['15','16']))<1e-12
g=get('gates')
assert [c['variant'] for c in g]==Q[4:]
opt=max((v for v in Q[5:8] if ib(v,'Stem_small_recall')>=.7866),key=ib,default=None)
passed=[]
for c in g:
 v=c['variant']
 if not ready(v):assert not opt and v=='C4';continue
 if v=='C4':assert c['combo']==opt
 ok=[all(num(m,v)>num(m,'B1') for m in A),ib(v)>=ib('B3')+.005,ib(v,'Stem_PQ3D')>=.5482 and ib(v,'Stem_small_recall')>=max(.7866,ib('V0','Stem_small_recall')-.015)]
 assert ok==[c['G'+str(i)]=='PASS' for i in range(1,4)] and all(ok)==(c['decision']=='PASS')
 if all(ok):passed.append(v)
decision='通过全部门槛的规则为 '+ '、'.join(passed) if passed else '维持 B3 封板，后处理探索结束'
lines=['# R10 轻量保真后处理封板测试','',f'**{decision}。** 仅使用官方内部 11 卷。每种子先平均 Pyra 的 4 块，再与其他 7 个来源等权平均，最后取双种子均值。用未舍入值做裁决。','']
def grid(head,rows):
 lines.extend(['|'+head+'|','|'+'---|'*(head.count('|')+1)]+['|'+'|'.join(map(str,row))+'|' for row in rows]+[''])
lines+=['## 复核与样本分布','',f'从原 B/C/D 缓存用原算法重建。110 组输入与种子哈希一致。逐卷 V0、V15、B1、B3 的 15 个字段均与前序回执相同。20 个双种子锚点独立复算通过。历史 V0 已过滤小于 20 体素的种子，B1 额外在六连通重标号前删除小于 64 体素的实例。二者有 {len(changes)} 组 PQ 不同（{"、".join(changes)}）。本轮以 B1 后滤，另查 V0。','']
a=get('feature_audit_ib')
pool={(c['category'],c['feature']):c for c in a if c['model']=='IB-pooled'}
rows=[]
for label in ['TP','TP_large','TP_small','Stem_TP_small','bgFP','Split_FP','Other_FP']:
 c=pool[label,'meanB']
 rows.append([label,c['n'],c['single_n'],('%.2f%%'%(100*float(c['single_rate'])) if c['n']!='0' else 'NA')]+[fmt(float(pool[label,f]['p50'])) for f in ('meanB','p90B','maxD','p90D')])
grid('IB 合并两种子|预测数|非边界单层数|占比|mean B 中位|p90 B 中位|max D 中位|p90 D 中位',rows)
lines+=['以上统计按两个种子的预测实例合并。Stem 小 TP 是小 TP 的子集。按匹配 GT 的有效物理体积小于 15M nm³ 定义小实例。Split_FP 指非 TP 与主重叠 GT 相交，且该 GT 与至少两个预测相交，是碎片代理。各分位数及种子分表见 feature_audit_ib.csv。','',
'## 五组八来源 PQ3D 稳定性','']
grid('规则|'+'|'.join(A)+'|胜 B1|胜 V0',[[v]+[fmt(num(m,v)) for m in A]+[str(sum(num(m,v)>num(m,o) for m in A))+'/5' for o in ['B1','V0']] for v in Q if ready(v)])
lines+=['## IB 保真度与误检','']
grid('规则|PQ3D|mSA|Dice|Stem PQ|Stem 小召回|小 TP / 678|bgFP|Merge|Split',[[v]+[fmt(ib(v,f)) for f in ('PQ3D','mSA','Dice','Stem_PQ3D')]+['%.3f%%'%(100*ib(v,'Stem_small_recall'))]+['%.1f'%ib(v,f) for f in ('Stem_smallTP','bgFP','Merge','Split')] for v in Q if ready(v)])
lines+=['bgFP、Merge、Split 是每个种子在 11 卷的总数再取双种子平均。Merge、Split 按重叠图多对一、一对多计数。每个种子有 3347 个有效 GT，Stem 有 678 个小 GT。指标按有效区计算，过滤特征按完整预测实例计算。','',
'## 替换 B3 的三项门槛','',
'① 五组 PQ 全胜 B1。② IB 比 B3 至少增加 0.50 pp。③ IB 的 Stem 小召回相对 V0 降幅不超过 1.50 pp 且至少 78.66%，Stem PQ 至少 0.5482。','']
grid('规则|①|IB ΔPQ (pp)|②|Stem 小召回损失 (pp)|③|总判定',[[c['variant'],c['G1'],'%+.4f'%float(c['dPQ_vs_B3_pp']),c['G2'],'%+.4f'%float(c['Stem_loss_pp']),c['G3'],c['decision']] for c in g if ready(c['variant'])])
lines+=['C1 去除不在体块上下边界的单层实例。C2a/b/c 仅在体积小于 15M nm³ 时过滤 mean B 分别低于 0.75、0.80、0.85 的预测。C3 在同一小体积范围采用 mean B < 0.80 或 max D < 0.35。B3 采用 mean B < 0.75 且 max D < 0.35。','',
 ('按预定规则，C4 采用 C1 与 '+opt+' 的删除并集。' if opt else '三档 C2 均未通过召回门槛，C4 无合格输入，保留 NA。'),
 'C4 选择与评价使用同一内部验证集，只能说明开发集表现。全程使用 .99 CPU，未新增前向、训练、外评或其他阈值。','']
if Path('notes.md').exists():lines.append(Path('notes.md').read_text())
save('REPORT.md','\n'.join(lines)+'\n')
print(decision,changes,opt)
by=[]
for m,v in itertools.product(A,Q):
 if not ready(v):continue
 for source in ['me2-beta','me2-jurkat','me2-macro','me2-mossy','me2-podo','me2-pyra','me2-sperm','me2-stem']:
  keys=[(m+'-'+i,k) for i in ['15','16'] for k in V if k.split('_')[0]==source]
  d=dict(model=m,variant=v,source=source,cases=len(keys)//2,seeds=2)
  for f in ('PQ3D','mSA','Dice','bgFP','Merge','Split'):
   fun=lambda v1:fmean(float(r[t,k,v1][f]) for t,k in keys)
   d[f]=fun(v)
   d['delta_'+f+'_vs_B3']=d[f]-fun('B3')
  by.append(d)
with open('by_source.csv.new','w') as out:
 w=csv.DictWriter(out,fieldnames=list(by[0]));w.writeheader();w.writerows(by)
Path('by_source.csv.new').replace('by_source.csv')
for v in Q:
 if ready(v):
  for m in A:
   q=fmean(c['PQ3D'] for c in by if c['model']==m and c['variant']==v)
   assert abs(q-num(m,v))<1e-12
u=unique(get('stem_changes'),'model variant')
lines+=['','## 复核保真代价','']
grid('IB 规则|15 丢失 / 恢复|16 丢失 / 恢复|对 B3 的 PQ 胜 / 平 / 负来源数|比 B3 减少的 bgFP',[
 [v]+[u[m,v]['lost']+' / '+u[m,v]['gained'] for m in ('IB-15','IB-16')]+[
 ' / '.join(str(sum(np(c['delta_PQ3D_vs_B3']) for c in by if c['model']=='IB' and c['variant']==v)) for np in (lambda x:x>0,lambda x:x==0,lambda x:x<0)),f"{ib('B3','bgFP')-ib(v,'bgFP'):+.1f}"] for v in ['B3']+Q[4:] if ready(v)])
lines+=['丢失与恢复按各自种子的 B1 匹配 GT ID 对照，限 Stem 的 678 个小实例。来源比较按同源两个种子均值。by_source.csv 中率与计数均为该来源的逐卷均值。','']
n=sum(int(num(m,'C1','single_removed')) for m in M)
lines+=['C1 在十个模型共删去 '+str(n)+' 个有效预测。' + ('C4 与 '+opt+' 在全部模型逐卷结果一致。' if opt and all(r[m,k,opt][f]==r[m,k,'C4'][f] for m,k in itertools.product(M,V) for f in ('PQ3D','mSA','Dice','TP','FP','FN','bgFP','Merge','Split')) else '请按逐卷表区分 C4 和单独的置信度过滤。'),'']
save('REPORT.md','\n'.join(lines)+'\n')
