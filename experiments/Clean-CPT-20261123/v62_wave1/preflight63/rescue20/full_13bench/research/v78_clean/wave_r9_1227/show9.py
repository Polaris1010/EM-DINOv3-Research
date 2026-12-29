from verify9 import *
import statistics
def v(a,k):return float(a[k]) if a.get(k) else float('nan')
def n(x):return f'{x:.4f}' if np.isfinite(x) else 'NA'
def pct(x):return f'{100*x:+.2f}' if np.isfinite(x) else 'NA'
def md(header,d):
 return '\n'.join(['|'+'|'.join(str(t) for t in k)+'|' for k in [header.split(),['---']*len(header.split())]+d])
def show(N):
 r=rows(L/f'macro{N}.csv')
 t={(x['model'],x['view']):x for x in r}
 return md('模型 V0-PQ V15-PQ mSA₀ Dice₀ Recall₀ 小Recall₀ 共享率 bgFP₀ 合并₀ 拆分₀',[[m,n(v(t[m,'V0'],'PQ')),n(v(t[m,'V15'],'PQ'))]+[n(v(t[m,'V0'],k)) for k in 'mSA Dice recall small shared bgFP merge split'.split()] for m in refs+models])
def eff():
 e=rows(F9/'effects.csv')
 r={(x['effect'],x['seed'],x['view']):x for x in e if x['metric']=='PQ'}
 a=[]
 for k in 'CPT_K CPT_M Mask_C Mask_P backbone Mask I H_C4 PH_P4 CPT_interface mask_interface'.split():
  z=r[k,'avg' if k!='mask_interface' else '15','V0']
  loo=[float(t['delta']) for t in rows(F9/'leave_one_out.csv') if t['metric']=='PQ' and t['view']=='V0' and t['effect']==k and t['seed']==z['seed']]
  a.append([k]+[pct(v(r.get((k,s,f),{}),'macro8')) for f in vs for s in ('15','16','avg')]+['/'.join(z[i] for i in ['pos','tie','neg']),pct(min(loo))+'~'+pct(max(loo))])
 return md('PQ差(pp) V0-15 V0-16 V0-均 V15-15 V15-16 V15-均 V0胜平负 V0留一',a)
def pair():
 s=rows(A/'size_effects.csv')
 er=rows(A/'error_clusters.csv')
 d=[]
 for r in s:
  if not (r['size']=='small' and r['scope']=='all' and r['dimension']=='all'):continue
  k,m,f=r['K'],r['M'],r['view']
  y=next(i for i in s if i['K']==k and i['view']==f and i['size']=='small' and i['scope']=='macro_common')
  def counts(b):
   return ' '.join(i['category']+'='+i['Lost']+'/'+i['Gained'] for i in er if i['K']==k and i['view']==f and i['size']=='small' and i['source']=='pooled' and i['tag']==b and int(i['Lost'])+int(i['Gained']))
  d.append([k+'→'+m,f,'/'.join(r[i] for i in ['Kept','Lost','Gained','Neither']),pct(float(r['delta'])),pct(float(y['delta'])),counts('first'),counts('err')])
 return md('方向 过滤 保/失/得/双败 池化pp 六来源pp 首关失/得 终态失/得',d)
def extab():
 e=rows(Y/'external/summary.csv')
 return md('模型 数据集 卷数 PQ₀ PQ₁₅ mSA₀ mSA₁₅ Dice₀ Dice₁₅',[[m,k,e0['n']]+[n(v(z,f)) for f in ('PQ','mSA','Dice') for z in (e0,e1)] for m,k in itertools.product(models,['MB1','ME2-10']) for e0,e1 in [[next(x for x in e if x['model']==m and x['dataset']==k and x['view']==a) for a in vs]]])
def dy():
 a=rows(Y/'training/dynamics.csv')
 return md('模型 2k前 2k–6k 6k后 末段原幅 末段Gate 末段P95',[[m]+[n(v(x,'ratio')) for x in r]+[n(v(r[-1],k)) for k in ('rawRatio','gate','p95')] for m in models for r in [[i for i in a if i['model']==m and i['domain']=='all' and i['layer']=='2']]])
if __name__=='__main__':
 for a in sys.argv[1:]:print({'8':lambda:show(8),'11':lambda:show(11),'eff':eff,'pair':pair,'ext':extab,'dy':dy}[a]())
