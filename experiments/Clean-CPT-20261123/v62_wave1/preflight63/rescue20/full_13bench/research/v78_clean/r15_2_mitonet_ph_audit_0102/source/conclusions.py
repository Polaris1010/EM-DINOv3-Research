from core import *
import statistics as st
summary=read('summary.json')
a=Path('audit_report.md')
text=a.read_text()
assert '## 配对结果的解释' not in text
def val(dec,m,policy='native'):
 return next(r for r in tab('ph_2x2x2_factorial.csv') if r['policy']==policy and r['metric']==m and r['decoder']==dec)
def num(m,dec='R7',policy='native'):return float(val(dec,m,policy)['mean'])
b=num('delta_IB')-num('delta_PIB')
a0=num('delta_H')-num('delta_PH')
assert abs(b-a0-num('ESZ'))<1e-9
rows=[]
for d in ('R0','R7'):
 for ty,aa,bb in [('E_base','H','PH'),('E_IB','IB','PIB'),('S_P0','PIB','PH'),('S_Clean','IB','H')]:
  for pol in ('native','split4'):
   data=[r for r in tab('f5/by_source.csv') if r['decoder']==d and r['policy']==pol]
   def by(name):return {r['source']:r for r in data if r['metric']=='delta_'+name}
   x=by(aa);y=by(bb);assert len(x)==len(y)==8
   q={s:float(x[s]['mean'])-float(y[s]['mean']) for s in x}
   loo=[st.mean(v for t,v in q.items() if t!=s) for s in x]
   seeds=[st.mean(float(x[s][k])-float(y[s][k]) for s in x) for k in ('seed15','seed16','seed17')]
   rows.append(dict(decoder=d,policy=pol,contrast=ty,mean=st.mean(seeds),std=st.stdev(seeds),positive=sum(v>1e-8 for v in q.values()),leave_low=min(loo),leave_high=max(loo),seed15=seeds[0],seed16=seeds[1],seed17=seeds[2]))
write('f5/context_simple_effects.csv',rows)
summary['context_simple_effects']=rows
summary['ph_pixel_error']=max(float(r['error']) for r in tab('audit/ph_pixel_check.csv'))
summary['AP_caution']='TP/(TP+FP+FN) at threshold in local tables. Historical implementation not certified.'
summary['measurement_scope']='Local archive only, original history unchanged. No training. .98 GPU 0 for MitoNet, .98 GPU 1 for PH, .97/.98 CPU.'
save('summary.json',summary)
t=f"""
## 配对结果的解释

MB-1 六卷原始差距约 8.87 pp，其中指定协议带来 6.76 pp 的净恢复。TEM 同一操作仅回收 0.56 pp，余下约 9.52 pp 的成因未能识别。C. elegans 的单票恢复了前景 IoU，但实例匹配仍落后。Glycolytic muscle 的 PQ 低于 R15，是协议统一并非逐卷改善的反例。论文、旧值、PaperSpec 三列均保留，不按成绩替换主表。

R7 下，EM-CPT 对复制导致的降幅缓解量在基础监督为 {a0:.3f} pp，在 IB 监督为 {b:.3f} pp。两者之差为 {b-a0:.3f} pp。三种子均负，去掉任一来源后均负，拆岛后为 {num('ESZ','R7','split4'):.3f} pp。两因素均有缓解迹象，但三阶未呈现正向叠加。R0 三阶为 {num('ESZ','R0'):.3f} pp，seed 16 方向相反。不能把 R7 单一口径推断成解码无关的确定机制。详见 f5/context_simple_effects.csv。

两卡分别运行，GPU 0 用于 MitoNet，GPU 1 用于 PH。所有新增工作均在独立输出路径，历史文件按只读方式调用。本机包中的审核记录只支持核查本轮访问，未对其他任务或整机作一致性保证。SHA256SUMS.txt 覆盖正式交付与预测文件，排除临时缓存、进程锁、运行日志、校验表自身与状态标记。
"""
a.write_text(text+t)
print('PASS',summary['ph_pixel_error'])
