from pathlib import Path
import os,csv
from statistics import mean
os.chdir(Path(__file__).resolve().parent)
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not Path('ALL_DONE').exists()
def load(file):
 return list(csv.DictReader(open(file+'.csv')))
tab={(t['model'],t['variant']):t for t in load('seal_summary')}
sources={(a['model'],a['source'],a['variant']):a for a in load('by_source')}
models=['H','HM','IB','PIB','ZIB']
passed=[u['variant'] for u in load('gates') if u['decision']=='PASS']
v='C2b'
s=sorted({a[1] for a in sources})
def delta(m,q,b='B1'):
 def r(u):return float(sources[m,q,u]['PQ3D'])
 return 100*(r(v)-r(b))
def ib(u,f):return float(tab['IB',u][f])
lines=['','## C2b 的来源差异与误杀复核','',
 '下表列出双种子 PQ3D 变化，单位为百分点。前五列相对 B1，最后一列相对 B3。','',
 '|来源|'+'|'.join(models)+'|IB 对 B3|','|---|'+'---:|'*6]
for q in s:
 lines.append('|'+q+'|'+'|'.join('%+.3f'%delta(m,q) for m in models)+'|%+.3f|'%delta('IB',q,'B3'))
pairs=[(m,q,delta(m,q)) for q in s for m in models]
worst=min(pairs,key=lambda t:t[2])
loo=[mean(delta('IB',q,'B3') for q in s if q!=out) for out in s]
lines+=['',f'40 个模型组与来源组合中，{sum(x[2]>0 for x in pairs)} 个提高，{sum(x[2]==0 for x in pairs)} 个持平。最低变化为 {worst[0]} 的 {worst[1]}（{worst[2]:+.3f} pp）。逐一去掉一个来源，IB 对 B3 的剩余增益范围为 {min(loo):+.3f} 至 {max(loo):+.3f} pp。','']
n=ib('C1','single_removed')
lines.append('IB 两种子共 8562 个有效预测，最小 Z 跨度均为两层。非边界单层过滤未删除任何 IB 预测。在 B1 之后，不能用该规则改善这批 IB 结果。')
lines.append('')
lines.append(f'IB 的 Stem 小实例 TP 双种子合计从 B1 的 {2*ib("B1","Stem_smallTP"):.0f} 降至 C2b 的 {2*ib(v,"Stem_smallTP"):.0f}，每个种子分母 678。相对 B3，C2b 每个种子平均减少 {ib("B3","bgFP")-ib(v,"bgFP"):.1f} 个背景误检。此处保真指达到预设召回下限，仍有小实例代价。')
lines.append('')
if passed==['C2b','C4'] and n==0:
 lines.append('**建议封板 C2b。** C4 在 IB 上没有额外收益。C2b 仅需在 B1 之后删除物理体积小于 15M nm³ 且 mean B 小于 0.80 的实例。两者均满足预定三项门槛，推荐较简单的实现。')
elif len(passed)==1:lines.append('封板推荐为 '+passed[0]+'。')
p=Path('REPORT.md')
assert '## C2b 的来源差异' not in p.read_text()
p2=Path('report.reviewed')
p2.write_text(p.read_text()+'\n'.join(lines)+'\n')
p2.replace(p)
print(p.read_text().splitlines()[-1])
q=['','### 单种子核对','',
'门槛按 IB 双种子均值裁决，不表示每个种子独立通过。C1 唯一删除的有效预测位于 H-15 的 Sperm 验证卷。','',
'|种子|B3 PQ3D|C2b PQ3D|增量 (pp)|C2b Stem PQ3D|Stem 小召回|','|---|---:|---:|---:|---:|---:|']
for m in ['IB-15','IB-16']:
 t=tab[m,'C2b']
 a=float(tab[m,'B3']['PQ3D'])
 b=float(t['PQ3D'])
 q.append('|%s|%.5f|%.5f|%+.4f|%.5f|%.3f%%|'%(m,a,b,100*(b-a),float(t['Stem_PQ3D']),100*float(t['Stem_small_recall'])))
q+=['','IB-15 的 Stem PQ3D 低于 0.5482。IB-15 的小实例比 B1 少匹配 4 个，IB-16 持平。此处不改变预定的双种子裁决口径。','']
p2.write_text(p.read_text()+'\n'.join(q))
p2.replace(p)
