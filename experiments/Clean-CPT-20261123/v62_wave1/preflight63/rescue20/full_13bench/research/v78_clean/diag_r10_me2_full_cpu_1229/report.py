from aggregate import *
def report():
 lines=['# R10 内部 11 卷 · MitoEM 2.0 候选后处理移植','',
 '同一模型固定 B/C/D 概率。主表先在每种子内把 Pyra 四块等权合为一票，再做八来源等权，最后对两个种子取均值。小召回指有分母的六来源宏平均，池化分母每种子 894。Stem 分母 678。计数为每种子 11 卷之和的两种子均值。','']
 def grid(h,data):
  lines.extend(['|'+h+'|','|'+'---|'*(h.count('|')+1)]+['|'+'|'.join(map(str,r))+'|' for r in data]+[''])
 def q(m,v):return agg[8,m,v]
 def gain(m,v,w,f='PQ'):return (q(m,v)[f]-q(m,w)[f])*(1 if f in counts else 100)
 def fm(x):return f'{x:.5f}'
 vv=paths+['V0','V15','B0','B1','B2','B3','C2b']
 lines+=['## 1. 主要权衡','']
 grid('组|流程|PQ3D|mSA|Dice|Stem PQ|Stem 小召回|六源小召回|池化小召回|bgFP',
 [[m,v]+[fm(q(m,v)[f]) for f in ('PQ','mSA','Dice','Stem_PQ','Stem_small','small','small_pool')]+[q(m,v)['bgFP']] for m in ['IB','ZIB'] for v in vv])
 lines+=['## 2. 同模型成对变化','',
 '下表为前者减后者。比例为百分点。丢失和恢复按各 GT ID 在整卷匹配后计算，计数先按种子求和。','']
 tr=rows(X/'transition_counts.csv')
 dr=[]
 for m,c in itertools.product(A,controls):
  v,w=c.split(':')
  t=[r for r in tr if r['model'].split('-')[0]==m and r['contrast']==c]
  assert len(t)==22
  ls,gn=[sum(int(i[f]) for i in t)/2 for f in ('Lost','Gained')]
  assert gn-ls==gain(m,v,w,'TP')
  dr.append([m,v+'−'+w]+['%+.3f'%gain(m,v,w,f) for f in ['PQ','mSA','small','Stem_small','TP','FP']]+[ls,gn])
 grid('组|对比|ΔPQ|ΔmSA|Δ小召回|ΔStem 小召回|ΔTP|ΔFP|丢失|恢复',dr)
 lines+=['## 3. IB 相对 H 与 PIB','',
 '表中为八来源等权 PQ3D 的差，单位为百分点。最差来源按两种子均值计算。按种子、逐卷、逐来源和两种宏口径的完整差值见 paired_effects.csv，原始差值未乘 100。','']
 eff=rows(X/'paired_effects.csv')
 tab=[]
 for v,m in itertools.product(paths,['H','PIB']):
  dif=lambda i:100*(q('IB'+i,v)['PQ']-q(m+i,v)['PQ'])
  subset={r['unit']:float(r['PQ'])*100 for r in eff if r['model']=='IB' and r['other']==m and r['after']==v and r['seed']=='mean' and r['unit'] in sources}
  assert len(subset)==8 and abs(fmean(subset.values())-dif(''))<1e-9
  worst=min(subset,key=subset.get)
  tab.append([v,m]+['%+.3f'%dif(j) for j in ['-15','-16','']]+[sum(x>0 for x in subset.values()),worst,'%+.3f'%subset[worst]])
 grid('流程|IB 减|15|16|均值|正来源数|最低来源|最低增量',tab)
 lines+=['## 对照解读与反例','']
 for m in ['IB','ZIB']:
  delta15=gain(m,'D500','V15','Stem_small')
  lines+=[f'- {m} 的 D500 相对 V15，Stem 小召回 {delta15:+.2f} pp，六来源小召回 {gain(m,"D500","V15","small"):+.2f} pp，PQ {gain(m,"D500","V15"):+.2f} pp，bgFP {gain(m,"D500","V15","bgFP"):+.1f}。']
 for v,w in [('MR500','M500'),('DR500','D500'),('D64','M64'),('D500','M500'),('DR500','MR500'),('B3','B1'),('C2b','B3')]:
  changes=[gain(m,v,w) for m in A]
  lines+=[f'- {v} 相对 {w} 有 {sum(j>0 for j in changes)}/5 组 PQ 提升，范围为 {min(changes):+.3f} 至 {max(changes):+.3f} pp。']
 lines+=['','## 封板门槛旁观核对','',
 '仅检查条件，不参与原方案选择，不修改 C2b。① 五组同时胜 B1，② IB 胜 B3 至少 0.50 pp，③ IB 的 Stem 小召回损失不超过 1.50 pp、至少 78.66% 且 Stem PQ 至少 0.5482。','']
 def gate(v):
  flags=[all(gain(m,v,'B1')>0 for m in A),gain('IB',v,'B3')>=.5,gain('IB','V0',v,'Stem_small')<=1.5 and q('IB',v)['Stem_small']>=.7866 and q('IB',v)['Stem_PQ']>=.5482]
  return [v]+['PASS' if f else 'FAIL' for f in flags+[all(flags)]]
 grid('流程|①|②|③|总判定',[gate(v) for v in paths+['C2b']])
 n=sum(not j['D']['stages']['V0_partition_same'] for j in trace.values())
 lines+=['## 实现、复现与证据边界','',
 f'110 组均复用历史内部概率。前序没有可用的完整 B1/B2 实例图，按原始网格重放两臂。660 个逻辑评分键对应 220 次初始分水岭、220 次精修分水岭与 220 个仅 F500 的评分。验证与合成自检另计。440 个分水岭结果均来自 CPU，无新模型前向。',
 '',
 f'V0 有 20 体素种子过滤，B0 没有。D64 与 B1 的 110 个实例哈希对齐。B1 和 V0 的首体素顺序六连通分区有 {n} 个键不同。M64 与 B2 逐卷 15 项字段相等，旧 B2 未存逐体素结果，不能声称对历史原图做了哈希核对。匹配为有效区 IoU ≥ 0.50；SQ 无 TP 时缺失。共享种子率在过滤后的初始 marker 上计算，精修后另报 R_shared。耗时是单臂开始到该输出就绪的累计时间，峰值是进程运行峰值。','',
 '官方论文的自动后处理位于人工校对之前，按需精修。批处理从三类 softmax 取 interior 和 boundary，本项目直接映射自身已激活的 B 和 C。M64 支持域 B>0.60，D64 为 B>0.50。两者种子和地形也不同，差值不能单独归因给 D。500 为体素数，15M 为 nm³。各臂在完整预测网格清理后，才在共同有效区匹配，不过滤 GT。','',
 'R 为全卷强制适配，使用各臂自己的原始支持域。灰度膨胀冲突处大 ID 优先，不改原始候选编号。EDT 使用无 sampling 的体素距离。R 的差值包含膨胀、竞争、EDT 与清理顺序，不能单归因于 EDT。','']
 url='https://github.com/pliu-ai/MitoEM2.0/blob/'+verify['commit']+'/mitoem2/postprocessing/'
 lines+=['参考 [MitoEM 2.0 论文](https://www.nature.com/articles/s41597-026-07731-0) 的候选生成段落和固定提交的 '+ '、'.join('['+n+']('+url+n+')' for n in ['bc_watershed.py','refine_instances.py','mask_cc3d.py'])+'。这里评估的是同一内部概率上的后处理移植，不报告官方网络、排行榜或人工校对结果。','']
 if (X/'interpretation.md').exists():lines.insert(1,(X/'interpretation.md').read_text())
 p=X/'REPORT.tmp'
 p.write_text('\n'.join(lines))
 p.replace(X/'REPORT.md')
if __name__=='__main__':
 collect();summary();report()
