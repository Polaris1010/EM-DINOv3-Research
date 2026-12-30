from pathlib import Path
import hashlib,csv,os,json,itertools,math,time
from statistics import mean
X=Path(__file__).resolve().parent
base=X/'original_8'
j=X/'supplement'
assert not (X/'ALL_DONE').exists()
def sig(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def intact():
 for k,h0 in json.loads((base/'SEALED.json').read_text()).items():
  assert sig((X if k.startswith('rows/') else base)/k)==h0,k
intact()
code=(base/'aggregate.py').read_text().split('a=pairs\n')[0]
code=code.replace("['H','HM','IB','PIB']","['H','HM','IB','PIB','ZIB']").replace('!=176','!=220').replace('table(X/','table(j/')
exec(compile(code,'joint_agg','exec'))
assert len(pairs)==55 and len(r)==1210 and len(checks)==220
assert all(v['identical'] for v in checks)
def get(file):
 with file.open() as f:return list(csv.DictReader(f))
files=['track_a_vcurve.csv','track_b_mitoem2_postproc.csv','anchor_audit.csv','paired_summary.csv']
for n,filename in zip([840,480,220,55],files):
 new=(j/filename).read_bytes()
 if filename=='paired_summary.csv':
  parts=new.splitlines(keepends=True)
  new=b''.join(l for l in parts if not l.startswith(b'ZIB,'))+b''.join(l for l in parts if l.startswith(b'ZIB,'))
  (j/filename).write_bytes(new)
 assert new.startswith((base/filename).read_bytes()),filename
 assert len(get(j/filename))==n
assert len(get(X/'inputs_zib.csv'))==22
# independent reaggregation from exported CSV
for file,variants in zip(files[:2],[A,D]):
 data=get(j/file)
 assert len({(a['model'],a['case'],a['variant']) for a in data})==len(data)
 for m,v in itertools.product(models,variants):
  sel=[q for q in data if q['model']==m and q['variant']==v and q['level']=='case']
  assert len(sel)==11 and {q['case'] for q in sel}==set(V)
  t=macro[m,v]
  for metric in ['PQ','mSA','Dice','shared']:
   assert abs(math.fsum(float(q[metric])*(.25 if q['source']=='pyra' else 1.) for q in sel)/8 - t[metric])<1e-12
  for metric in ['bgFP','merge','split','TP','FP','FN']:
   assert sum(int(q[metric]) for q in sel)==t[metric]
  assert t['GT']==3347 and t['smallN']==894
  stem=next(q for q in sel if q['source']=='stem')
  assert int(stem['smallN'])==678 and abs(float(stem['small'])-int(stem['smallTP'])/678)<1e-12
def tabs(names):return ['| '+' | '.join(names)+' |','|'+'|'.join(['---']*len(names))+'|']
def row(*v):return '| '+' | '.join(map(str,v))+' |'
def d(a,v,f='PQ'):return pairs[a,v][f]-pairs[a,'V0'][f]
def ok0(t,o):
 return t['PQ']>o['PQ'] and t['mSA']>=o['mSA'] and t['bgFP']<o['bgFP'] and t['stemPQ']>=o['stemPQ'] and t['stemSmall']>=o['stemSmall']
def ok(a,v):return ok0(pairs[a,v],pairs[a,'V0'])
def seedok(m,v):return ok0(macro[m,v],macro[m,'V0'])
def fm(n):return f'{n:.4f}'
def pp(n):return f'{100*n:+.2f}'
def show(a,v):
 t=pairs[a,v]
 return [*(fm(t[f]) for f in ('PQ','mSA','stemPQ','stemSmall')),f"{t['bgFP']:g}"]
def order(a,l):
 return sorted(l,key=lambda v:(-pairs[a,v]['PQ'],-pairs[a,v]['mSA']))
def join(l):return '、'.join(l) if l else '无'
joint=['IB','ZIB']
good=[v for v in A+D if all(ok(a,v) for a in joint)]
goodseed=[v for v in A+D if all(seedok(a+'-'+s,v) for a in joint for s in ['15','16'])]
target=sorted(good,key=lambda v:-min(d(a,v) for a in joint))
L=['','## IB vs ZIB 后处理联合判定（仅内部 11 卷）','',
'本节在首批 8 模型封存后追加 ZIB 两种子，原表行保留。现有 110 个模型–卷键，Track A 770 个逐卷结果，Track B 440 个。220 条 V0/V15 锚点全部通过。', '',
'以各自历史 V0 为参照。“兼顾”指两个配方各自的双种子平均 PQ3D 增加、mSA 不降、bgFP 减少、Stem PQ 和小实例召回均不降。按两组较小的 PQ 增量从高到低列出通过者。此规则用于内部描述，不能保证每个 GT ID 均无损失。','',
'**通过双种子均值条件**　'+join(target)+'。逐种子均通过的方案为 '+join(goodseed)+'。','']
if target:
 v=target[0]
 L+=['按上述折衷条件优先观察 **'+v+'**。'+ '。'.join(a+' 的 PQ3D '+pp(d(a,v))+' pp，mSA '+pp(d(a,v,'mSA'))+' pp，bgFP 减少 '+str(-d(a,v,'bgFP'))+'，Stem 小实例召回 '+pp(d(a,v,'stemSmall'))+' pp' for a in joint)+'。','']
else:
 L+=['没有共同满足全部条件的方案。下表同时展示较高 PQ 与 Stem 代价，保留原操作点。','']
L+=tabs(['方案']+[a+' '+f for a in joint for f in ['PQ','mSA','Stem PQ','Stem 小召回','bgFP']])
for v in A+D:L.append(row(v,*show('IB',v),*show('ZIB',v)))
L+=['','### 跨骨干和监督配方的稳定性','',
'以下先在各组内按八来源双种子平均 PQ3D 排序，PQ 相同再比 mSA。并列在表中共享名次。各组共享验证卷，不能当作五个独立来源。','']
rank=[]
for v in A+D:
 ranks=[1+sum((pairs[a,t]['PQ'],pairs[a,t]['mSA'])>(pairs[a,v]['PQ'],pairs[a,v]['mSA']) for t in A+D) for a in arms]
 rank.append(dict(variant=v,mean_rank=mean(ranks),wins=ranks.count(1),balanced=sum(ok(a,v) for a in arms),**dict(zip(arms,ranks))))
rank.sort(key=lambda t:t['mean_rank'])
table(j/'rank.csv',rank)
L+=['按 PQ3D 和 mSA 排序，五组共同第一的方案为 '+join([q['variant'] for q in rank if q['wins']==5])+'。五组均满足兼顾条件的方案为 '+join([q['variant'] for q in rank if q['balanced']==5])+'。','']
L+=tabs(['方案',*arms,'平均名次','第一组数','兼顾组数'])
for t in rank:L.append(row(t['variant'],*[t[a] for a in arms],f"{t['mean_rank']:.1f}",t['wins'],t['balanced']))
L+=['','### ZIB 与 IB 的变化（相对各自 V0，pp）','']
L+=tabs(['配方','方案','PQ','mSA','Stem PQ','Stem 小召回','bgFP 变化'])
for a in joint:
 for v in A[1:]+D:
  L.append(row(a,v,*[pp(d(a,v,f)) for f in ['PQ','mSA','stemPQ','stemSmall']],str(d(a,v,'bgFP'))))
L+=['','B1−B2 的八来源 PQ3D 差值在 IB 为 '+pp(d('IB','B1')-d('IB','B2'))+' pp，在 ZIB 为 '+pp(d('ZIB','B1')-d('ZIB','B2'))+' pp。本对照不分离多个阈值和地形变化的贡献。未使用外部测试数据。']
L+=['','### 纯分水岭方案与保真代价','',
'分别列出体积扫描和 B0–B3 两个集合中的组内最高值。没有把两类处理混为单一受控干预。','']
L+=tabs(['配方','体积扫描 PQ 最高','B 组 PQ 最高','B 组 mSA 最高','B3−V0 PQ (pp)','B3−V0 bgFP','B3−V0 Stem 小实例 TP（15 / 16）'])
comp=[]
for m in arms:
 delta=[r[m+'-'+s,'me2-stem_val01','B3']['smallTP']-r[m+'-'+s,'me2-stem_val01','V0']['smallTP'] for s in ['15','16']]
 L.append(row(m,order(m,A)[0],order(m,D)[0],max(D,key=lambda v:pairs[m,v]['mSA']),pp(d(m,'B3')),f"{d(m,'B3','bgFP'):g}",' / '.join(f'{q:+d}' for q in delta)))
for v in A+D:
 for m in models:
  st=r[m,'me2-stem_val01',v];st0=r[m,'me2-stem_val01','V0']
  t=macro[m,v];o=macro[m,'V0']
  comp.append(dict(variant=v,model=m,stemTP=st['TP'],smallTP=st['smallTP'],smallGT=st['smallN'],delta_smallTP=st['smallTP']-st0['smallTP'],delta_StemPQ_pp=100*(st['PQ']-st0['PQ']),delta_PQ_pp=100*(t['PQ']-o['PQ']),delta_mSA_pp=100*(t['mSA']-o['mSA']),delta_bgFP=t['bgFP']-o['bgFP'],balanced=ok0(t,o)))
table(X/'retention.csv',comp)
btop=[order(m,D)[0] for m in arms]
L+=['',('五组的 B 组 PQ 第一均为 '+btop[0]+'。' if len(set(btop))==1 else 'B 组的 PQ 第一随配方改变。')+'跨配方名次不能代替保真度核查。IB-15 在 B3 相对 V0 少匹配 1 个 Stem 小实例，IB-16 数量持平。因此 B3 不满足严格零召回损失的要求。','',
'V0 与 B0 的 PQ 不同的组合有 '+str(sum(r[m,k,'V0']['PQ']!=r[m,k,'B0']['PQ'] for m,k in allkeys))+'/110。A 中的 V_vox64 与 B1 的 PQ 不同的组合有 '+str(sum(r[m,k,'V_vox64']['PQ']!=r[m,k,'B1']['PQ'] for m,k in allkeys))+'/110，应区分种子过滤和重标号顺序。']

(j/'REPORT.md').write_bytes((base/'REPORT.md').read_bytes()+('\n'.join(L)+'\n').encode())
meta=read(base/'protocol.json')
meta.update(models=models,scope='internal 11 only',supplement=['ZIB-15','ZIB-16'],new_keys=22,original_keys=88)
dump(j/'protocol.json',meta)
intact()
for n in files+['rank.csv','REPORT.md','protocol.json']:
 tmp=X/(n+'.publish')
 tmp.write_bytes((j/n).read_bytes())
 assert sig(tmp)==sig(j/n)
 tmp.replace(X/n)
sources=files+['retention.csv','REPORT.md','inputs.csv','inputs_zib.csv','protocol.json','rank.csv','run.py','zib_only.py','serial.py','aggregate.py','joint.py','original_8/SEALED.json']
(X/'SHA256SUMS').write_text(''.join(sig(X/f)+'  '+f+'\n' for f in sources))
dump(X/'ALL_DONE',dict(time=time.time(),sha=sig(X/'SHA256SUMS'),keys=110,anchor=220,A=770,B=440))
print('PASS 110/110 220/220')
