from pre import *
from plan import *
import paired7
import pandas as pd
D=U/'fusion'
def check():
 t=pd.read_csv(U/'registry.csv')
 assert t.key.nunique()==len(t)==440 and (t.status=='scored').all()
 q=pd.read_csv(D/'per_case.csv')
 assert len(q)==880 and not q.duplicated(['key','volume']).any()
 assert not read(D/'differences.json')
 for m in M:
  for j in order(m):
   for k in V:
    key0=fingerprint(m,k,j)
    rec=read(result(m,k,j));h=rec['info']
    assert h['key']==key0 and sha(result(m,k,j))==t[t.key==key0].score.item()
    r=q[q.key==key0]
    assert len(r)==2 and set(r.volume)=={'V0','V15'} and set(r.marker)=={h['marker']} and len(h['marker'])==64
    for v in ['V0','V15']:
     a=rec[v]['metrics']
     assert a['TP']+a['FP']==a['pred'] and a['TP']+a['FN']==a['GT']
     assert abs(a['PQ']-r[r.volume==v].PQ.item())<1e-7
 q['src']=q.case.str.partition('_')[0]
 for tag in ['source8','case11']:
  tab=pd.read_csv(D/(tag+'.csv'))
  assert len(tab)==80
  for s in tab.itertuples():
   sub=q[(q.model==s.model)&(q.variant==s.variant)&(q.volume==s.volume)]
   assert len(sub)==11 and sub.src.nunique()==8
   pq=sum(r.PQ*(.25 if 'pyra' in r.case and tag=='source8' else 1) for r in sub.itertuples())/s.denom
   assert abs(pq-s.PQ)<1e-9
 paired7.build()
 return q
def finish(q):
 effects=pd.read_csv(D/'paired_macro.csv')
 out=[]
 for m,j,b in [('15','a008','unit'),('10','a005','unit'),('16','up','unit'),('P','up','unit')]+[(m,'ABBA',b) for m in ['P','15','16'] for b in ['A','Bxy','ABAB','unit']]:
  for v in ['V0','V15']:
   e=effects[(effects.model==m)&(effects.volume==v)&(effects.config==j)&(effects.ref==b)].set_index('metric')
   assert e.loc['PQ','n']==8
   out.append('|'.join([m,j,b,v]+[f"{e.loc[h,'delta']*100:+.3f}" for h in ['PQ','mSA','fgDice','shared_rate']]+['%d/%d/%d'%(e.loc['PQ','positive'],8-e.loc['PQ','positive']-e.loc['PQ','negative'],e.loc['PQ','negative'])]))
 g=pd.read_csv(U/'geometry/G1.csv')
 a=pd.read_csv(U/'geometry/G2.csv')
 assert len(g)==11 and g.clipbad.sum()==0
 assert all(read(U/'geometry'/(k+'.audit'))['bad']==0 for k in V)
 assert len(pd.read_csv(U/'abba/vector_energy.csv'))==12288
 assert len(pd.read_csv(U/'abba/phase_ranges.csv'))==66
 for stage in ['S0','F0','F1','F2','G0','G1','G2','E0','E1','E2','E3']:
  assert any(r['stage']==stage and r['status']!='OPEN' for r in map(json.loads,(U/'audit/stage_reviews.jsonl').read_text().splitlines()))
 assert (U/'geometry/labelgrid.csv').exists()
 return out
def save(out):
 p=U/'REPORT.md'
 txt=p.read_text()
 msg=['','## 预登记比较的八来源等权差值，各项以百分点计','模型|干预|参照|体积|ΔPQ|ΔmSA|Δ前景 Dice|Δ共享率|PQ胜平负','---|---|---|---|---:|---:|---:|---:|---']+out
 msg+=['','界面以同一 GT 对两侧去重，独立簇及新增消失见 fusion/per_case.csv。逐来源剔除见 effects.csv，来源重抽样区间见 paired_macro.csv。主终点 V0。E3 的单位倍率比较包括读出与滑窗变化，纯相位比较限定最近中心读出。']
 msg+=['','完整实例 1914/3347。独立最大值归一化后 1896 个实例出现过反转，共享截断 187.78 nm 时未发现反转。Sperm 无可分析的完整实例接触体素，相关性 NA。Pyra val01 已制缓存有效域比 prep77.py 的九体素保护方案多 1345689 个体素，复现以缓存为准，历史生成版本待核实。CEM 仅核查代码。','文献边界：[LayerScale](https://openaccess.thecvf.com/content/ICCV2021/papers/Touvron_Going_Deeper_With_Image_Transformers_ICCV_2021_paper.pdf) 讨论残差尺度，[BOE-ViT](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Jiang_BOE-ViT_Boosting_Orientation_CVPR_2025_supplemental.pdf) 包含采样相位处理，[Omnipose](https://pmc.ncbi.nlm.nih.gov/articles/PMC9636021/) 研究距离与边界。以上均不能提供此处机制的因果证据。','历史代码版本、非独立接触簇及网格变化限制归因，保留 PARTIAL，未放行训练。']
 tmp=p.with_suffix('.verify')
 tmp.write_text(txt+'\n'.join(msg)+'\n')
 tmp.replace(p)
 audit('FINAL','INCONCLUSIVE','440 score keys, 880 paired views, recomputed case11/source8. Historical HEAD and preprocessing provenance unresolved. Review directional effects before advancing.',{'protocol':sha(U/'protocol.json')},{'report':sha(p),'effects':sha(D/'paired_macro.csv')})
if __name__=='__main__':
 for ix in range(850):
  if (U/'registry.csv').exists() and (pd.read_csv(U/'registry.csv').status=='scored').sum()==440 and not subprocess.run(['tmux','has-session','-t','=r7watch'],capture_output=True).returncode==0:
   guard('finalcheck7')
   save(finish(check()))
   print('INCONCLUSIVE',time.ctime());break
  timewait(120)
