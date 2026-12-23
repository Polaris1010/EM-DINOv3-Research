from runprobe import *
def exec_features(feats,idx,n,sp,dz,pairs,data,k,a,b,ok,w):
 for l,t in zip(layers,feats):
  h=n//16
  def at(ii):
   xy=torch.as_tensor(np.stack([ii%n,ii//n],1),device='cuda').float()
   return F.grid_sample(t.transpose(1,2).reshape(2,-1,h,h).float(),(2*(xy+.5)/n-1)[None,None].expand(2,-1,-1,-1),align_corners=False,padding_mode='border')[:,:,0].transpose(1,2)
  if len(idx):
   dz[l].append(torch.cat([(1-F.cosine_similarity(*at(j),dim=-1))/(sp[0]/sp[1]) for j in np.array_split(idx,1+len(idx)//2048)]).cpu().numpy())
  for task,(ii,s,y) in pairs.items():
   p,q=at(ii)
   if s>0:q=at(ii+s)[0]
   X=(p if s<0 else (q-p).abs()).cpu().numpy().astype('f2')
   data[l,task,k].append((X,y))
  if k in split['val']:
   common=np.intersect1d(a[ok[0]],b[ok[1]])
   common=common[common>0]
   if len(common)<2:continue
   def means(v,num):
    return F.normalize(torch.stack([at(rng.choice(np.flatnonzero((v==c)&ok[num]),32))[num].mean(0) for c in common]))
   rank=(-(means(a,0)@means(b,1).T)).argsort().argsort().diag().cpu().numpy()
   for tag,sel in [('small',[(a==c).sum()<512 for c in common]),('thin',[ndi.distance_transform_edt(a==c).max()<6 for c in common])]:
    if any(sel):w.writerow([k,l,tag,len(rank[sel]),'','','',np.mean(rank[sel]==0),np.mean(rank[sel]<5)])
def fit(data,w):
 for l in layers:
  for task in ['fg','identity','contact','crossZ']:
   def pool(keys):
    rows=sum([data[l,task,k] for k in keys],[])
    if rows:return [np.concatenate(v) for v in zip(*rows)]
   tr=pool(split['train'])
   if not tr:continue
   model=LogisticRegression(max_iter=300).fit(*tr)
   for k in split['val']:
    test=pool([k])
    if test:
     x,y=test
     w.writerow([k,l,task,len(y),int(y.sum()),*metric(y,model.decision_function(x))])
import runprobe
runprobe.exec_features=exec_features
runprobe.fit=fit
for name in ('P0','Clean-C0_100k','Clean-C1_100k'):
 rng=np.random.default_rng(1912)
 runprobe.rng=rng
 run(name)

