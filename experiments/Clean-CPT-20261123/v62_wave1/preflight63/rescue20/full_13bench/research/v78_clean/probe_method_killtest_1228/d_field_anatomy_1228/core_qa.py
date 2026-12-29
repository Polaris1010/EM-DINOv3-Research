from audit import *
def core():
 d=pd.concat([post(c+'.cores') for c in V])
 assert not d.duplicated(['model','case','id']).any()
 d['source']=source(d)
 d['gateZero']=(d.gateCC==0)
 d['low']=(d.p50<=.25)
 d['multipleLocalPeaks']=d.peakCC>=2
 d['disconnected']=d.gateCC>=2
 d['fragmented']=(d.gateCC>=2).where(d.coreGTCC==1)
 d['twoHistPeaks']=(d.histPeaks==2)
 h=d.groupby(['model','case'])[['gateZero','low','multipleLocalPeaks','disconnected','fragmented','twoHistPeaks']].mean().reset_index()
 h['source']=source(h)
 z=h.groupby(['model','source']).mean(numeric_only=True).groupby('model').mean()
 z['N']=d.groupby('model').size()
 output('core_modes_case',h);output('core_modes',z.reset_index())
 print(z.round(5).to_string())
 y=post('peak_per_gt')
 assert np.array_equal(y.groupby(['case','model']).size().sort_index().values,d.groupby(['case','model']).size().sort_index().values)
 a=post('errors_per_case')
 counts=a[a.region=='Small'].groupby('model').N.sum()
 assert (counts==894).all()
 subset=post('errors_by_source')
 sources=subset[subset.region=='Small'].source.unique()
 o=subset[(subset.region.isin(['Small','Large']))&subset.source.isin(sources)].groupby(['model','region']).mean(numeric_only=True)
 output('size_common_sources',o.reset_index())
 print(o[['meanD','passD']].round(4))
 z=post('histogram_D');z=z[z.region=='Core'].copy()
 z['source']=source(z)
 z['freq']=z['count']/z.groupby(['case','model'])['count'].transform('sum')
 z=z.groupby(['model','source','lower','upper']).freq.mean().groupby(['model','lower','upper']).mean().reset_index()
 output('core_hist_macro',z)
 print(z.pivot(index='model',columns='lower',values='freq').round(3).to_string())
def roi():
 rows=[]
 for c,k in [(V[3],'T10_all'),(V[3],'T01_all'),(V[7],'T01_all')]:
  for x,y in zip(read(W/('roi_'+c+'.'+k+'.csv')),read(W/(c+'.'+k+'.csv'))):
   assert x['view']==y['view']
   rows.append(dict(case=c,mode=k,view=x['view'],same_marker=x['hash']==y['hash'],**{q:float(x[q])-float(y[q]) for q in ['PQ','shared','bgFP','merge','split','TP','FP','FN']}))
 output('roi_sensitivity',pd.DataFrame(rows))
 print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':
 if all((W/(c+'.cores.csv')).exists() for c in V):core()
 if (W/('roi_'+V[7]+'.T01_all.csv')).exists():roi()

