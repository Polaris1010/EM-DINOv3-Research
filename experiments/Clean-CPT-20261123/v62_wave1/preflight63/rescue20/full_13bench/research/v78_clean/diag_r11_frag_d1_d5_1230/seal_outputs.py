from pathlib import Path
import pandas as pd,hashlib,datetime,sys,json,os
a=Path(__file__).resolve().parent
assert (a/'validation.log').read_text().find('PASS: 99 replay keys')>=0
assert not (a/'ALL_DONE').exists()
r=pd.read_csv(a/'d6_td_curve.csv');z=r[r.seed=='mean'].set_index(['arm','t_D'])
assert len(z)==10
s=(a/'REPORT.md').read_text()
assert 'GO' in s and 'D5' in s
def pct(v):return f'{v*100:.2f}%'
def show(arm,t):
 x=z.loc[(arm,t)]
 return f"PQ {x.PQ:.4f}、共享率 {pct(x.shared)}、Stem 小实例召回 {pct(x.StemRecall)}"
if '## 结果复核与限制' not in s:
 s+=f"""
## 结果复核与限制

IB 在 D 门 0.25 时为 {show('IB',.25)}，提高到 0.40 时为 {show('IB',.4)}。H 在 0.25 和 0.30 的八来源 PQ 分别为 {z.loc[('H',.25)].PQ:.4f} 和 {z.loc[('H',.3)].PQ:.4f}。共享种子减少不能单独代表匹配改善。当前 0.25 的正式参数不变。

IB 新增有效拆分的 445 次 D 岛中，换回 H 的 D 并保留 IB 的 B/C 时，436 次的两主块峰点在原 GT 内重新连通。保留 IB 的 D 而换回 H 的 B/C 时，438 次仍不连通，另 7 次至少一端不满足条件。仅限固定峰点的条件路径，不是整卷解码收益。主表覆盖 99 个 H/HN/IB 模型卷及三种视图的缓存回放，D6 的 330 个键包含原阈值。同 GT Oracle 另有 66 个视图，IB 的 C2b 基线另计 33 个。重建和统计在 CPU 上完成，只有两类 D5 逻辑回归拟合，未更新模型权重。

空间探针只使用有配对的内部验证样本，不能外推到未覆盖的来源。原实例池化特征与固定窗口特征不能代表本次盆地坐标，补提没有改变任何分割预测。阶段间复用了逐 GT 稀疏结果。D6 另对每个完整模型卷加载一次概率，并在同进程内派生五档和适用的 D4，未为每档重复加载。
"""
 (a/'REPORT.tmp').write_text(s,encoding='utf8');(a/'REPORT.tmp').replace(a/'REPORT.md')
def sha(f):
 h=hashlib.sha256()
 with open(f,'rb') as fp:
  for b in iter(lambda:fp.read(1<<20),b''):h.update(b)
 return h.hexdigest()
files=sorted(f for f in a.iterdir() if f.is_file() and not f.name.startswith('.') and f.name not in ('SHA256SUMS','ALL_DONE','seal.log') and not f.name.endswith('.tmp'))
assert all((a/n) in files for n in ['d1_d4_summary.csv','d5_probe.csv','d6_td_curve.csv','REPORT.md','d4_sources.csv','new_bulk_by_id.csv','validation.log'])
(a/'SHA256SUMS.tmp').write_text(''.join(f'{sha(f)}  {f.name}\n' for f in files))
(a/'SHA256SUMS.tmp').replace(a/'SHA256SUMS')
import subprocess
subprocess.run(['sha256sum','--check','--quiet','SHA256SUMS'],cwd=a,check=True)
(a/'ALL_DONE.tmp').write_text(json.dumps(dict(date=datetime.datetime.now(datetime.timezone.utc).isoformat(),validated=len(files),D6=330,D4=66,D5_pairs=263,D5_sources=7,D5_excluded='Sperm no eligible positive; Pyra val04 no matched pair',sha256=sha(a/'SHA256SUMS'))))
(a/'ALL_DONE.tmp').replace(a/'ALL_DONE')
print((a/'ALL_DONE').read_text())
