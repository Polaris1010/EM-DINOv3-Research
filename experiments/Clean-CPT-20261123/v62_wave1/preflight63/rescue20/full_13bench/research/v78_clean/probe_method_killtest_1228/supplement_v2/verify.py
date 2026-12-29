from interfaces_cpu import *
import pandas as pd,hashlib
s=pd.read_csv('supp_summary.csv');a=pd.read_csv('supp_cases.csv')
idx=['model','task','feature','layer','pool']
x=a.groupby(idx+['source']).PQ.mean().groupby(level=list(range(5))).mean()
assert np.allclose(s.set_index(idx).PQ.sort_index(),x.sort_index(),atol=1e-12,rtol=0)
o=pd.read_csv('oracle_cases.csv')
t=o.groupby(['view','source','mode']).PQ.mean().unstack()
t['interaction']=t.O11-t.O01-t.O10_all+t.O00
t.to_csv('oracle_sources.csv',mode='x')
assert len(t)==16 and (t.O01>t.O00).all()
s2=pd.read_csv('comparison.csv')
assert np.allclose(s2.VFM,(s2.C0_PQ-s2.S_PQ)*100) and np.allclose(s2.CPT,(s2.C0_PQ-s2.P0_PQ)*100)
for c in V:
 root=W/'boundary_check' if c in [V[3],V[7]] else W
 N=len(read(root/(c+'.csv')))
 for back in ['Clean','P0']:
  a1=np.load(c+'.'+back+'.npy',mmap_mode='r')
  assert a1.shape==(N,2,4,2048) and np.isfinite(a1).all()
print('audited',len(s),len(a),len(t))
with Path('SUPPLEMENT_REPORT.md').open('a') as f:
 f.write("""
## 结论与反证

1. H-16 T2 的 S123 为 0.61435，弱于原五特征 S2 的 0.64487。强基线不能仅看特征数。H-16 T2 的八个 Clean 设置均未比 S123 提高 2 pp，最高 0.62838，且对应 P0 为 0.63654。HM-16 存在过线组合，未在 H-16 一致复现。T3 上两组模型 16 个配对中，Clean 全部低于 P0。当前结果不支持以 EM-CPT 专属拒识作为主方法。阈值来自内部七源交叉出分，折外分类排序与最终删例效益可能不同。
2. Outer−Touching 只有 0.0343。几何细颈处的 C 均值高于普通内部。合并组暗带对照差为正，但 Beta 与 Stem 占 141/178 对，不能声称所有界面均可见。该证据不足以支持普遍 C 失明。
3. O01 比 O00 提升 V0 18.09 pp、V15 10.78 pp，两种口径均为 8/8 来源正向。O10_all 的 V0 降 0.29 pp、V15 升 4.23 pp，且共享种子降低同时出现更多预测接触多个 GT 和 GT 接触多个预测的事件。I 的正负随过滤切换，不能归为普遍互补或高度冗余。下一项可证伪问题是固定相同 B、C 和支持域，将 D 的种子与地形作用分开时，净收益是否仍集中于种子。需在单独授权后复核。当前均为 Oracle 诊断，不是新模型实际可得的提升。
""")
files=['REPORT.md','SUPPLEMENT_REPORT.md','comparison.csv','supp_summary.csv','supp_cases.csv','supp_descriptors.csv','supp_roc.csv','oracle_macro.csv','oracle_cases.csv','oracle_sources.csv','resampling.csv','boundary_voxels.csv','contrast_summary.csv','neck_distribution.csv','prior_summary.csv','prior_cases.csv','token_stats.csv']
with Path('checksums.sha256').open('x') as f:
 for name in files:f.write(hashlib.sha256(Path(name).read_bytes()).hexdigest()+'  '+name+'\n')

