from pathlib import Path
exec((Path(__file__).parent/'d7.py').read_text().split('mask=np.load')[0])
w=A/'R2'
rows=list(csv.DictReader(open(w/'d8_identity.csv')))
def get(m):return {int(x['gt']):x for x in rows if x['model']==str(m) and x['volume']==k and x['mode']=='strict'}
x,y=get(0),get(3)
p={i:i for i in x}
def root(i):
 while p[i]!=i:i=p[i]
 return i
def join(i,j):p[root(i)]=root(j)
for ax in range(3):
 a=gt.swapaxes(ax,0)
 for l,r in zip(a,a[1:]):
  ok=(l>0)&(r>0)&(l!=r)
  for n in np.unique(l[ok].astype('i8')*2**32+r[ok]):join(int(n)>>32,int(n)%2**32)
for h in [x,y]:
 for i,r in h.items():
  for j in r['partners'].split(','):
   if j:join(i,int(j))
rng=np.random.default_rng(722)
data=defaultdict(lambda:np.zeros(5))
for i,r in x.items():
 if r['touch']=='0':continue
 a=int(r['matched'])-int(y[i]['matched'])
 loss=int(r['exclusive'])>int(y[i]['exclusive'])
 data[root(i)]+=np.array([1,a,loss,loss*a,int(a>0)])
q=np.stack(list(data.values()))
bs=q[rng.integers(0,len(q),(3000,len(q)))].sum(1)
result=dict(volume=k,clusters=len(q),largest=int(q[:,0].max()),counts=q.sum(0).tolist(),interval=np.quantile(bs[:,1]/bs[:,0],[.025,.975]).tolist(),labels={i:root(i) for i in x})
print(k,len(q),result['largest'],result['interval'])
dump(w/(k+'_cluster.json'),result)
