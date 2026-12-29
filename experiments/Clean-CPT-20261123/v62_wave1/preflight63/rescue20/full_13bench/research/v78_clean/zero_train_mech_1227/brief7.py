from plan import *
import pandas as pd
d=U/'fusion'
q=pd.read_csv(d/'per_case.csv')
assert not q.duplicated(['key','volume']).any()
q['src']=q.case.str.partition('_')[0]
t=pd.read_csv(U/'registry.csv')
assert len(q)==2*(t.status=='scored').sum()
out=['# R7 · PARTIAL · '+time.strftime('%F %T UTC',time.gmtime()),'','固定权重，内部验证。残差幅度、距离监督和相位三条机制均待完整配对与交叉复核。当前最强反例为低幅种子在不同来源上出现相反的合并变化。下一步仅核查统一分母下的双向干预。','',f'已复算 {len(q)//2}/440 键。F0 与幅度对照共享 44 键。E3 最近中心读出独立于历史读出。','', '## 完整组合','模型 | 配置 | 体积 | PQ 八来源 | PQ 11例 | mSA 八来源 | Dice 八来源 | 共享种子率 八来源','---|---|---|---:|---:|---:|---:|---:']
for nm,r in q.groupby(['model','variant','volume']):
 if len(r)!=11:continue
 assert set(r.case)==set(V)
 z=r.groupby('src')[['PQ','mSA','Dice','shared_rate']].mean().mean()
 out.append('|'.join(nm)+'|'+ '|'.join(f'{v:.6f}' for v in [z.PQ,r.PQ.mean(),z.mSA,z.Dice,z.shared_rate]))
out+=['','## 数据与限制','15、10、16、P 分别为 Clean-C0 R11 seed15、R10、R11 seed16 和 P0 R11 seed15。V0 只关闭最终过滤。按来源绑定 Pyra。未完成组合留在 registry.csv，不跨来源填补。','仅使用内部数据。历史工作树 HEAD 无法核实。检查 audit/stage_reviews.jsonl 和协议哈希。尚未授权训练。']
p=U/'REPORT.md'
tmp=p.with_suffix('.new')
tmp.write_text('\n'.join(out)+'\n')
tmp.replace(p)
