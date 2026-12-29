from core import *
def data(f):
 return {(i['model'],i['view'],i['case']):{k:float(x) if x else None for k,x in i.items() if k not in ('model','case','view')} for i in read(D/f)}
a,b,o=map(data,['hm_vs_h_v0_v15_breakdown.csv','fn_geometry_anatomy.csv','oracle_counterfactual_pq.csv'])
def fmt(r,k,dec=2):
 return '/'.join(f'{r[f]:.{dec}f}' if r[f]!=None else 'NA' for f in k.split())
def table(h,X):
 return '\n'.join('|'+'|'.join(str(i) for i in r)+'|' for r in [h.split(),['---']*len(h.split())]+X)
models=['H-15','HM-15','H-16','HM-16']
idx=[(m,v,'macro8') for v in ('V0','V15') for m in models]
def A():
 return table('模型 口径 TP bgFP(微/其余) SplitFP(微/其余) 合并/低IoU FN PQ',[[m,v,fmt(t,'TP'),fmt(t,'bgTiny bgLarge'),fmt(t,'splitTiny splitLarge'),fmt(t,'merge low'),fmt(t,'FN'),fmt(t,'PQ',5)] for m,v,_ in idx for t in [a[m,v,_]]])
def diff():
 return table('HM−H TP bgFP SplitFP 合并/低 FN 微背景/其余pp 微拆分/其余pp 合并低pp 匹配净pp ΔPQpp',[[m[-2:]+v,fmt(t,'TP'),fmt(t,'bgFP'),fmt(t,'split'),fmt(t,'merge low'),fmt(t,'FN'),fmt(t,'bgTiny_pp bgLarge_pp',3),fmt(t,'splitTiny_pp splitLarge_pp',3),round(t['merge_pp']+t['low_pp'],3),round(t['IoU_sum_pp']+t['TP_pp'],3),round(100*t['PQ'],3)] for m,v,c in idx if m.startswith('HM') for t in [a['HM-H-'+m[-2:],v,c]]])
def B():
 return table('模型 口径 FN宏均(合/拆/低/漏) 池化(合/拆/低/漏) 合中同标记 XY/Z/混/无接触 断XY/Z/平',[[m,v,fmt(r,'merge split low miss'),fmt(t,'merge split low miss',0),int(t['shareConfirmed']),fmt(t,'XY Z both noncontact',0),fmt(t,'breakXY breakZ breaktie',0)] for m,v,c in idx for r,t in [(b[m,v,c],b[m,v,'pooled'])]])
def signals():
 pairs=read(D/'pairs.csv');sf=read(D/'breaks.csv')
 return table('模型 直接界面对 界面BCD 核心BCD 界面C低/D高/全过 断口BCD',[[m,len(r)]+['/'.join(f'{mean(float(x[f+k]) for x in rr):.3f}' for k in ks) if rr else 'NA' for f,rr,ks in [('edge',r,'BCD'),('core',r,'BCD'),('edge',r,['Clow','Dhigh','pass']),('break',s,'BCD')]] for m in M for r,s in [([x for x in pairs if x['model']==m and x['edgeN']],[x for x in sf if x['model']==m and x['view']=='V0' and x['pure']=='1'])]])
keys=['O1','O2','O3','O4','O5tiny','O5','O6']
def C():
 return table('模型 口径 PQ O1 O2 O3 O4 O5微 O5全 O6 O3严格 O4纯',[[m,v,fmt(t,'PQ',4)]+[fmt(t,i+'_pp') for i in keys+['O3_major','O4_pure']] for m,v,c in idx for t in [o[m,v,c]]])
def sources():
 r=[]
 for c in sorted({i.split('_')[0] for i in V}):
  d=[c[4:]]
  for v in ['V0','V15']:
   for m in ['H-16','HM-16']:
    t=o[m,v,c];w=max(keys,key=lambda i:t[i+'_pp'])
    d.append(w+' '+fmt(t,w+'_pp'))
  r.append(d)
 return table('来源 H16-V0 HM16-V0 H16-V15 HM16-V15',r)
if __name__=='__main__':
 for f in [A,diff,B,signals,C,sources]:print(f())

