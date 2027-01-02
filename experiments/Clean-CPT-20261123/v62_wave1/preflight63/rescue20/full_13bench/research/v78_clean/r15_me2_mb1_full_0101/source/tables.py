from draw import *
def load(p):
 t=tab(p)
 for r in t:
  for k,x in r.items():
   if x=='':r[k]=None
   else:
    try:r[k]=float(x)
    except:pass
 return t
def fmt(y):
 return 'NA' if y is None else f'{y:.4f}'
def pm(r,k):
 return fmt(r.get(k))+(' ± '+fmt(r[k+'_sd']) if r.get(k+'_sd')!=None else '')
def render(name,rows,cols,note):
 write(P/(name+'.csv'),rows)
 def tex(s):return str(s).replace('_',r'\_').replace('±',r'$\pm$').replace('μ',r'$\mu$').replace('%',r'\%')
 def one(r,k):
  s=tex(r.get(k,'NA'));winner=max((float(x[k].split()[0]) if x[k]!='NA' else -100 for x in rows),default=0) if k not in cols[:2] and name.startswith('table1') and k!='Coverage' else None
  return r'\textbf{'+s+'}' if winner!=None and s!='NA' and float(s.split()[0])==winner else s
 lines=[r'\begin{table*}[t]',r'\centering\scriptsize',r'\caption{'+tex(note)+'}',r'\resizebox{\textwidth}{!}{\begin{tabular}{ll'+'r'*(len(cols)-2)+'}',r'\hline',' & '.join(map(tex,cols))+r'\\ \hline']
 for r in rows:lines.append(' & '.join(one(r,k) for k in cols)+r'\\')
 lines.extend([r'\hline\end{tabular}}',r'\end{table*}'])
 (P/(name+'.tex')).write_text('\n'.join(lines)+'\n')
def markdown(rr):
 cols=list(rr[0])
 return '\n'.join(['|'+'|'.join(cols)+'|','|'+'|'.join(['---']*len(cols))+'|']+['|'+'|'.join(str(r[k]) for k in cols)+'|' for r in rr])
po=load(Q/'summary.csv');ef=load(Q/'paired_effects.csv')
def one(m,d,v='R7-V0'):
 v='native' if m in native else v.replace('-V0','-2D-V0') if d=='TEM-100' else v
 return next(x for x in po if x['arm']==m and x['view']==v and x['dataset']==d)
def table(ds,methods,long=False):
 a=[]
 for m in methods:
  z=dict(Method=m,Protocol='native' if m in native else 'R7-V0')
  if long:
   z.update(Protocol='native 2D' if m in native else 'center 2D')
   z['Coverage']=' / '.join(f"{one(m,d)['coverage']:.0f}:{one(m,d)['target']:.0f}" for d in ds)
  for d in ds:
   for k in main:z[d+' '+k]=pm(one(m,d),k)
  a.append(z)
 return a
def effect(ds,e,k='PQ',scale=100):
 a=[r.get(k) for r in ef if r['dataset']==ds and r['effect']==e]
 if len(a)!=3 or None in a:return 'NA'
 return f'{mean(a)*scale:+.2f} ± {stdev(a)*scale:.2f}'
def delta(e,ds):
 return [dict(Dataset=d,Effect=e,PQ=effect(d,e),mSA=effect(d,e,'mSA'),Dice=effect(d,e,'Dice')) for d in ds]
def diffs():
 out=[]
 for d in sets.keys()|{'MB-1-All7'}:
  for m in families[4:]:
   x=one(m,d,'R0-V0');y=one(m,d)
   a=[r for r in ef if r['effect']==m+' R7-R0' and r['dataset']==d]
   val=[json.loads(r['by_source']) for r in a if r.get('by_source')]
   w='NA'
   if len(val)==3:
    p=[mean(z[k] for z in val) for k in val[0]]
    w='/'.join(str(sum(s for s in t)) for t in ([q>1e-8 for q in p],[abs(q)<=1e-8 for q in p],[q< -1e-8 for q in p]))
   out.append(dict(Dataset=d,Method=m,R0=pm(x,'PQ'),R7=pm(y,'PQ'),Delta_pp=effect(d,m+' R7-R0'),W_T_L=w,Interaction_pp=effect(d,'interaction') if m=='IB' else ''))
 return sorted(out,key=lambda x:(x['Dataset'],x['Method']))
def fig3():
 rr=[];parts=[];ds=['ME2-11','MB-1-3D6']
 for d in ds:
  for v in views:
   r=one('IB',d,v)
   for i in ['small','other']:
    for k in ['recall','precision']:
     for how in ['pool','macro']:
      n=i+'_'+k+'_'+how
      gt=k=='recall';small='smallN' if gt else 'small_pred'
      count=r.get(small)
      if i=='other' and count!=None:count=r['GT' if gt else 'pred']-count
      rr.append(dict(dataset=d,view=v,size=i,type=k,aggregate=how,mean=r.get(n),sd=r.get(n+'_sd'),n_seeds=r['seeds'],denominator_seed_mean=count,macro_groups_seed_mean=r.get(i+'_'+k+'_n')))
   parts.append(dict(dataset=d,view=v,GT=pm(r,'GT'),pred=pm(r,'pred'),bgFP=pm(r,'bgFP'),merge_FN=pm(r,'merge_FN'),split_FN=pm(r,'split_FN'),fragment_FP=pm(r,'fragment_FP')))
 write(P/'fig3_data.csv',rr)
 write(P/'structure.csv',parts)
 fig,axs=plt.subplots(2,2,figsize=(9,5.6),sharey=True)
 for ii,d in enumerate(ds):
  for jj,k in enumerate(['recall','precision']):
   ax=axs[ii,jj];ax.set_title(d+'    '+k.capitalize(),loc='left',fontweight='bold')
   for j,v in enumerate(views):
    sub=[r for r in rr if r['dataset']==d and r['view']==v and r['type']==k]
    xx=np.arange(4)+(j-1)*.24
    b=[q['mean'] if q['mean']!=None else np.nan for q in sub]
    ax.bar(xx,b,width=.22,color=['#557293','#0E897E','#C77A34'][j],label=v,yerr=[q['sd'] or 0 for q in sub],error_kw={'lw':.8,'capsize':2})
   ax.set_ylim(0,1.04);ax.set_xticks(range(4),['Small\npooled','Small\nmacro','Other\npooled','Other\nmacro'])
   ax.grid(axis='y',lw=.5,alpha=.22)
 axs[0,0].legend(ncol=3,frameon=False,bbox_to_anchor=(.6,1.4),loc='upper left')
 fig.tight_layout();emit(fig,'fig3')
def paper():
 chosen=native+['IB','ZIB']
 t1=table(['ME2-11','ME2-8','MB-1-3D6'],chosen)
 t1b=table(['MB-1-3D6','TEM-100','MB-1-All7'],chosen,True)
 t1c=table(['ME2-10','Pyra'],chosen)
 cap='Downstream seeds are summarized by mean and sample SD (n=3). Baselines are single checkpoints with native postprocessing. Scores are descriptive. Bold indicates the highest displayed value in a column.'
 render('table1',t1,list(t1[0]),'Full-volume scores. '+cap)
 render('table1b',t1b,list(t1b[0]),'Six volumes, independent 2D images and supplementary mixed seven-unit means. Coverage gives completed and expected seed-samples. '+cap)
 write(P/'table_mb1_full.csv',t1b)
 render('table1c',t1c,list(t1c[0]),'Ten volumes and the held-out Pyra volume. '+cap)
 t2=diffs()
 render('table2',t2,list(t2[0]),'Paired changes in PQ from R0 to R7, in percentage points. Wins, ties and losses use source means. Interaction compares the decoder response of IB and H.')
 a=[r for e in ['IB-H R7-V0','IB-PIB R7-V0','ZIB-IB R7-V0','interaction'] for r in delta(e,list(sets)+['MB-1-All7'])]
 render('paired',a,list(a[0]),'Matched contrasts, in percentage points.')
 b=[r for e in [m+' V15-V0' for m in families[4:]] for r in delta(e,list(sets)[:5])]
 render('volume',b,list(b[0]),'Sensitivity to final physical volume filtering after R7, in percentage points.')
 fig3()
 return [t1,t1b,t1c,t2,a,b]
if __name__=='__main__':paper()
