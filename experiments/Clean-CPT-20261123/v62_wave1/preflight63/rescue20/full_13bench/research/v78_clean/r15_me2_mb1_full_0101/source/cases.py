from draw import *
from large import restore,sparse
sys.path.insert(0,str(T/'me2_24576012_r2'));import testset as ts
import colorsys
def crop(k,kind):
 m='IB-16'
 v=rec(m,k)
 if len(v)<3:return
 a,b=[r['evidence'] for r in v[:2]]
 hit=lambda r:set(map(int,r['hit']))
 eligible=set(a['split'])&hit(b)-hit(a) if kind=='recover' else set(b['merge'])&hit(a)-hit(b)
 if not eligible and k!=pyra:return
 sp=v[0]['K']
 if k==pyra:
  g=ts.load24(k,'instances');ok=ts.load24(k,'mask')>0;spacing=ts.spacing(k)
 else:g,ok,spacing,_=ref.gt14(k)
 edge=set()
 footprint=nd.generate_binary_structure(3,1)
 for z in range(0,len(g),10):
  s=slice(max(z-1,0),z+11)
  a1=g[s];mask=ok[s]
  for face in (a1[:,0],a1[:,-1],a1[:,:,0],a1[:,:,-1]):edge.update(map(int,np.unique(face)))
  if not mask.all():
   u=nd.binary_dilation(~mask,structure=footprint)&mask
   edge.update(map(int,np.unique(a1[u])))
 edge.update(map(int,np.unique(g[0])));edge.update(map(int,np.unique(g[-1])))
 sizes=dict(a['g'])
 eligible-=edge
 if not eligible and k==pyra:eligible=set(sizes)-edge;kind='complete reference, target unavailable'
 if not eligible:return
 med=st.median(sizes[i] for i in eligible);i=min(eligible,key=lambda j:(abs(sizes[j]-med),j))
 areas=[np.count_nonzero((s==i)&o) for s,o in zip(g,ok)];z=int(np.argmax(areas))
 y,x=np.argwhere(g[z]==i).T
 width=min(*g.shape[1:],int(max(140,np.ptp(y)+64,np.ptp(x)+64)))
 l,t=[int(np.clip((int(q.max())+int(q.min())-width)//2,0,n-width)) for q,n in zip([x,y],g.shape[1:][::-1])]
 region=(z,slice(t,t+width),slice(l,l+width));label=g[region].copy();mask=ok[region].copy()
 del g,ok
 if k==pyra:im=np.load(raw,mmap_mode='r')[region].copy()
 elif k in mb:im=ref.mbdata.load78(k,True)[region].copy()
 else:im=ts.load24(k,'image')[region].copy()
 if k==pyra:
  d=X/'pred'/('py_'+m)
  markers=np.load(d/'lut.npy')[restore(d/'strong.json')[region]]
 else:
  d=ref.path14(m,k)
  b,c,dd=[np.load(d/f'{j}.npy',mmap_mode='r') for j in range(3)]
  q,n=nd.label((b>.85)&(c<.50)&(dd>.25),np.ones((3,3,3)),output=np.int32)
  ref.drop(q,20)
  u,_=nd.label((q>0)|((b>.90)&(c<.20)&(dd>.20)),np.ones((3,3,3)),output=np.int32)
  markers=np.where(q[region]>0,u[region],0)
  del b,c,dd,q,u
 np.save(P/('markers_'+k+'.npy'),markers)
 panels=[]
 for model,view in [('H-16','R0-V0'),(m,'R0-V0'),(m,'R7-V0')]:
  if k==pyra:
   d=X/'pred'/('py_'+model)
   pr=restore(d/(view+'.json'))[region].copy()
  else:pr=np.load(X/'pred'/(model+'_'+k+'_'+view+'.npy'),mmap_mode='r')[region].copy()
  panels.append(pr)
 d=X/'pred'/('py_'+m) if k==pyra else ref.path14(m,k)
 dist=np.load(d/'2.npy',mmap_mode='r')[region].copy()
 f=P/('case_'+k+'.npz')
 np.savez(f,raw=im,gt=label,valid=mask,H=panels[0],IB=panels[1],R7=panels[2],D=dist)
 return dict(case=k,gt=i,reason=kind,xyz=[l,t,z],crop=width,spacing=spacing,size=sizes[i],median=med,candidate_count=len(eligible),sha=sha(f),seed=20261016)
def color(j):return colorsys.hsv_to_rgb((j*.618033989)%1,.68,.94)
def draw(im,gl,mask,p):
 out=np.zeros((*gl.shape,3));seen=set()
 for s in sorted(np.unique(p[p>0]),key=lambda i:-int((p==i).sum())):
  vals,counts=np.unique(gl[(p==s)&mask&(gl>0)],return_counts=True)
  idx=int(vals[np.argmax(counts)]) if len(vals) else 0
  if idx and idx not in seen:out[p==s]=color(idx);seen.add(idx)
  elif idx:out[p==s]=np.array(color(idx))*.55
  else:out[p==s]=(.68,.68,.68)
 out[~mask]=.13
 return out
def render():
 cases=[]
 for k in ['glycolytic_muscle','c_elegans',pyra]:
  cases.append(crop(k,'recover') or dict(case=k,reason='no eligible complete recovery'))
 for k in sorted(ref.me):
  z=crop(k,'lost-merge')
  if z:cases.append(z);break
 else:cases.append(dict(case='ME2-10',reason='no eligible complete lost-merge'))
 write(P/'case_index.csv',cases)
 fig,axs=plt.subplots(4,7,figsize=(14,8.4))
 for i,r in enumerate(cases):
  k=r['case'];axs[i,0].set_ylabel(k.replace('me2-','').replace('_',' '),fontsize=8)
  for j,a in enumerate(axs[i]):
   a.set(xticks=[],yticks=[]);a.spines[:].set_visible(False)
   if i==0:a.set_title(['Image','Ground truth','H · R0','IB · R0','IB · R7','IB · D','R7 markers'][j])
  if 'gt' not in r:
   axs[i,1].text(0,.5,r['reason'])
   continue
  d=np.load(P/('case_'+k+'.npz'));im,g,valid=d['raw'],d['gt'],d['valid']
  spacing=r['spacing'];l,t,z=r['xyz'];w=r['crop']
  labels=np.load(P/('markers_'+k+'.npy'))
  imgs=[im]+[draw(im,g,valid,d[b]) for b in ['gt','H','IB','R7']]+[d['D'],draw(im,g,valid,labels)]
  for j,(a,ar) in enumerate(zip(axs[i],imgs)):
   a.imshow(ar,cmap='magma' if j==5 else 'gray',interpolation='nearest',aspect=spacing[1]/spacing[2],**(dict(vmin=0,vmax=1) if j==5 else {}))
  nm=10**int(math.floor(math.log10(w*spacing[2]/3)))
  r['scale_nm']=nm
  axs[i,0].plot([w*.06,w*.06+nm/spacing[2]],[.9*w]*2,color='white',lw=2)
  axs[i,0].text(w*.06,.85*w,str(nm)+' nm',color='white',size=7,bbox={'facecolor':'black','alpha':.6,'edgecolor':'none'})
 write(P/'case_index.csv',cases)
 fig.subplots_adjust(hspace=.12,wspace=.035);emit(fig,'fig2_internal')
if __name__=='__main__':render()
