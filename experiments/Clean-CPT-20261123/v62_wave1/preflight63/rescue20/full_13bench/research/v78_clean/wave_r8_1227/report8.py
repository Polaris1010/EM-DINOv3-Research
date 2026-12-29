from record8 import *
A=Y/'abba';G=Y/'geometry';L=Y/'validation';T8=Y/'training'
def rows(p):return list(csv.DictReader(p.open()))
def pick(r,**keys):return [x for x in r if all(x[k]==str(v) for k,v in keys.items())]
def avg(r,k):
 d=[float(x[k]) for x in r if x[k]!='']
 return np.mean(d) if d else None
def mac(r,k):return float(np.mean([avg(pick(r,source=s),k) for s in sorted(set(x['source'] for x in r))]))
def val(v):
 if isinstance(v,(float,np.floating)):return f'{v:.5g}' if abs(v)<.0001 else f'{v:.5f}'
 return 'NA' if v is None else str(v)
out=[]
def say(s):out.append(s+'\n')
def show(h,r):
 say('| '+' | '.join(h.split())+' |\n|'+'---|'*len(h.split())+'\n'+'\n'.join('| '+' | '.join(map(val,a))+' |' for a in r))
def pair(p,m):
 a=pick(p,model=m)
 return {x['volume']:x for x in a}
for f in [8,11]:
 r=rows(L/f'macro{f}.csv')
 say(f'## {f} 等权。小实例召回无分母时仅统计有定义来源，分母见 CSV。计数为宏均值。')
 tab=[]
 for m in ['origN','origP','orig15','orig16']+jobs:
  p=pair(r,m)
  tab.append([m]+[float(p[v][k]) for v in ('V0','V15') for k in 'PQ mSA Dice recall shared bgFP small'.split()])
 show('模型 PQ0 mSA0 Dice0 Recall0 共种0 背景FP0 小召0 PQ15 mSA15 Dice15 Recall15 共种15 背景FP15 小召15',tab)
 if f==8:
  print('8macro')
  for x in tab:print(x[0],*(round(t,4) for t in x[1:]))
say('## 配对差，以百分点计。顺序为 C4−P4、M4−C4、C3−C4、H−C4、C4−历史 C0。八来源不等同八次独立训练。')
tab=[]
for v in ['V0','V15']:
 for group in ['CPT15','CPT16','CPTmean','interaction15','Mask','tau3','half','fix15','fix16']:
  p=pick(rows(L/'paired_effects.csv'),volume=v,group=group)
  t=pick(p,metric='PQ')
  z=[100*float(x['without']) for x in t]
  tab.append([v,group]+[100*float(pick(p,metric=k)[0]['macro8']) for k in ['PQ','Dice','shared']]+['/'.join(t[0][k] for k in ['win','tie','loss']),min(z),max(z)])
show('口径 对照 ΔPQ ΔDice Δ共享 胜平负 留一最低 留一最高',tab)
say('## Stage 2 末段，6001–10000。幅度为逐样本 RMS 比的均值，门梯度取绝对值。H 的固定乘数不算触发。')
tab=[]
for m in jobs:
 sel=dict(model=m,layer='stage2',end=10000)
 d=pick(rows(T8/'fusion_dynamics.csv'),**sel)[0]
 g=pick(rows(T8/'gradient_dynamics.csv'),**sel)[0]
 p=pair(rows(L/'macro8.csv'),m)
 tab.append([m]+[float(d[k]) for k in ('raw','effective','sampleHit')]+[float(g[k]) for k in ('gate','g_grad','weight')]+[float(p['V0']['shared']),float(p['V0']['PQ']),float(p['V15']['PQ'])])
show('模型 原始 有效 触发 Gate Gate梯度 输出权重 共享 PQ0 PQ15',tab)
say('## 几何 Oracle 独立诊断。G0 沿用接触归零、体素 EDT 逐实例归一。G1 和 G2 用物理 EDT，阈值对应 46.945 nm。后缀 bc 表示 C4-15 的预测 B/C。')
tab=[]
for m in ['G0','G1','G2','G0bc','G1bc','G2bc']:
 p=pick(rows(G/'oracle_comparison.csv'),model=m)
 u=pick(p,volume='V0')
 assert len(p)==22
 tab.append([m,mac(u,'PQ'),mac(pick(p,volume='V15'),'PQ'),mac(u,'zero'),mac(u,'shared'),mac(u,'multi')])
show('Oracle PQ0 PQ15 无种子 共享 多种子',tab)
print('oracle',[(t[0],round(t[1],4),round(t[2],4)) for t in tab])
r=pick(rows(G/'zero_seed_risk.csv'),g=1,complete=1)
show('完整实例 n 最小nm P05 中位 P95 D失败 BC失败 过滤后失败',[[x['case']]+[float(x[k]) for k in 'n min q05 q50 q95 Dzero BCzero filtered_zero'.split()] for x in r])
say('仅完整对象的经验必要条件 R < 120 nm，仅对应 D 门，不能保证满足 B/C 和 20 体素过滤。1433 个截断或无效邻接实例单列，其峰值按可见域计算，不能当作完整对象。G1/G2 过门集合相同，分水岭地形的并列值可能不同。单侧约束容许全零输出。若未来检验物理上界，应保留能独立定位实例中心的三维监督。')
say('## 相位对照，绝对重采样 Z 的 floor(z/4) 定相。每层整数裁剪、最近中心一次读出。原读出差与相位增量分列在 abba/paired.csv。特征哈希仅为首批窗口抽检。')
t=rows(A/'abba_stride4_results.csv')
assert len(t)==24
tab=[]
for m in ['A0','A1','A2','A3']:
 for v in ['V0','V15']:
  p=pick(t,model=m,volume=v)
  tab.append([m,v]+[float(x['PQ']) for x in p]+[avg(p,k) for k in 'PQ mSA Dice shared zero L2_mixed L3_mixed'.split()])
show('方法 口径 Beta Mossy Stem 均PQ mSA Dice 共享 无种子 S2互补 S3互补',tab)
say('A3 只在 Mossy 超过 A2。三卷、单一种子、固定头和读出代价均限制外推。')
say('## 核查边界')
say('V0 与 V15 使用同一分水岭。先删小于 20 体素种子，最终 V15 删除小于 ceil(15000000/体素体积) 的预测，然后在官方有效域评分。merge/split 统计任意重叠多对一或一对多，strongMerge 另要求每个 GT 至少一半被覆盖，clusters 是复杂重叠连通分量。无背景误检 PQ 仅作诊断。')
(Y/'audit/tables.md').write_text('\n'.join(out))
