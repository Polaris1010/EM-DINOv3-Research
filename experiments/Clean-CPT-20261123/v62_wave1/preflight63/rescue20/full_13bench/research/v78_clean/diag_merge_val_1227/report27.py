from base import *
R=U/'pairs'
out=['# Clean-C0 vs P0 · R11 FG1 · 10k · seed 20261015','']
def show(title,rows,cols):
 out.extend(['','## '+title,'',' | '.join(cols),' | '.join(['---']*len(cols))])
 for a in rows:
  out.append(' | '.join('NA' if a.get(c) is None else f'{a[c]:.5f}' if isinstance(a[c],float) else str(a[c]) for c in cols))
def mean(x):return float(np.mean(x)) if len(x) else None
def ratio(x,n):return x/n if n else None
def read(p):return json.load(p.open())
def data(file):
 return [{k:float(v) if k not in ['case','model','scope','domain','sha'] and v else v for k,v in row.items()} for row in csv.DictReader((U/file).open())]
def save(name,r):table(U/(name+'.csv'),r)
val=[k for k in V if 'beta' in k or 'mossy' in k]
me=[k for k in keys if k not in mb78.M]
mb=[k for k in keys if k in mb78.M]
assert len(me)==10 and len(mb)==6
groups={'VAL11':V,'ME2-10':me,'MB1-6':mb,'ME2-11':me+[ts.pyra]}
X={k:read(R/(k+'.json')) for k in allkeys if (R/(k+'.json')).exists()}
P=[t for a in X.values() for t in a['pairs']]
save('pairs_by_id',P)
stats=[];dist=[]
for label,cases in list(groups.items())+[(k,[k]) for k in allkeys]:
 if not all(k in X for k in cases):continue
 a=[t for t in P if t['case'] in cases]
 n=[t for t in a if t['group']=='new']
 s=[t for t in n if t['stage']=='shared_seed']
 x=sum(t['xy'] for t in n);z=sum(t['z'] for t in n)
 stats.append(dict(case=label,adj=sum(X[k]['adj'] for k in cases),new=len(n),both=len(a)-len(n),shared=len(s),raw_shared=sum(t['raw_shared'] for t in n),ws=sum(t['stage']=='ws_bridge' for t in n),one=sum(t['stage']=='one_missing' for t in n),none=sum(t['stage']=='both_missing' for t in n),cut=sum(t['xy_break'] for t in s),cut_rate=mean([t['xy_break'] for t in s]),XY=x,Z=z,z_share=ratio(z,x+z),mean_z=mean([t['z_frac'] for t in n])))
 for group in ['new','both']:
  for j in range(2):
   li=[]
   for k in cases:
    with np.load(R/(k+'.npz')) as f:
     if group+str(j) in f:li.append(f[group+str(j)])
   if not li:continue
   b,c,d=np.concatenate(li,axis=1).astype(float)

   for ch,w in zip('BCD',[b,c,d]):
    dist.append(dict(case=label,group=group,model=['P0','C0'][j],channel=ch,n=w.size,mean=mean(w),**{'p'+str(q):float(np.percentile(w,q)) for q in [10,25,50,75,90]},low=mean(c<.30),gray=mean((c>=.30)&(c<.50)),high=mean(c>=.50),dpass=mean(d>.25)))
save('bridge',stats);save('contact',dist)
jobs=[tag(j,k,c,d) for k in allkeys for j in range(2) for c,d in (configs if k in V else configs[:1])]
rows=[r for p in jobs if p.exists() for r in read(p)['rows']]
save('individual',rows)
avg=[]
for name,li in [('VAL11',V),('SUB8',V),('beta+mossy',val)]+list(groups.items())[1:]:
 for j in ['P0','C0']:
  for c,d in configs:
   for vol in ['V0','V15']:
    a=[x for x in rows if x['case'] in li and x['model']==j and x['C']==c/100 and x['D']==d/100 and x['volume']==vol]
    if len(a)!=len(li):continue
    w=[.25 if name=='SUB8' and 'pyra' in x['case'] else 1 for x in a]
    avg.append(dict(case=name,model=j,C=c/100,D=d/100,volume=vol,n=len(li),**{m:float(np.average([x[m] for x in a],weights=w)) if all(x[m]!=None for x in a) else None for m in 'PQ Dice SQ RQ mSA TP FP FN merge split'.split()}))
save('aggregate',avg)
out.append(f'已核验 {sum(p.exists() for p in jobs)}/166 个模型×卷×配置，接触对 {len(X)}/28 卷。缺失不补零。仅内部验证扫阈值，外部固定 V15。')
show('接触对统计',stats,'case adj new both raw_shared shared ws one none cut cut_rate XY Z z_share'.split())
show('界面概率',dist,'case group model channel n mean p10 p25 p50 p75 p90 low gray high dpass'.split())
show('阈值扫描及固定外评（计数列为卷均值）',avg+[x for x in rows if x['case'] in val],'case model C D volume PQ Dice mSA TP FP FN'.split())
show('训练损失（step 单步，其余为最近200步分类平均）',data('loss.csv'),'model step scope domain n L_B L_C L_D'.split())
if (U/'feature.csv').exists():
 a=data('feature.csv');ff=[]
 assert [x['sha'] for x in a if x['model']=='0']==[x['sha'] for x in a if x['model']=='1']
 for j in ['0','1']:
  for l in [5,11,17,23,2,3]:
   sub=[x for x in a if x['model']==j and x['layer']==l]
   ff.append(dict(model=['P0','C0'][int(j)],layer=l,n=len(sub),**{q:mean([x[q] for x in sub if x[q]!='']) for q in 'mean std p95 variance cnn ratio gate'.split()}))
 save('feature_mean',ff)
 show('相同窗口特征（5/11/17/23 token，2/3 为融合残差）',ff,list(ff[0]))
out.extend(['','## 口径与边界',
'直接相邻的不同有效正 ID 计一对。P0 双方均以 IoU≥0.50 一对一命中，C0 同一 V15 实例各覆盖两者至少一半且未双命中，计 new。both 为双方模型均双命中。仅支持接触对分析，不等于净 FN 数。',
'种子 B>0.85、C<0.50、D>0.25，26 连通。raw_shared 未删小种子，shared 为删 <20 后共有标记。ws 表示各有独立标记但最终被同一个实例多数覆盖，不证明算法合并了两枚标记。one/none 表示一侧/双侧无标记。cut 是 shared 在原始种子上改为逐层 8 连通后无共享路径的数量，未重做大小过滤。XY/Z 按面数，非物理面积。',
'接触体素取相邻面的两个端点，每对内去重。low/gray/high 为 C<0.3、[0.3,0.5)、≥0.5，dpass 为 D>0.25。特征统计为各卷对角线 25/50/75% 三个固定窗口的等权均值，ratio 为门控残差平均 L2 / CNN 平均 L2。'])
p=U/'REPORT.md'
t=U/'snapshot.tmp'
t.write_text('\n'.join(out)+'\n');t.replace(p)
