from report27 import *
joint=[]
for name,cases in [('VAL11',V)]+[(k,[k]) for k in V]:
 if not all(k in X for k in cases):continue
 for g in ['new','both']:
  for j in range(2):
   count=Counter()
   for k in cases:
    with np.load(R/(k+'.npz')) as f:
     if g+str(j) not in f:continue
     b,c,d=f[g+str(j)]
     m=(b>.85)&(c<.5)&(d>.25)
     count.update(dict(total=len(b),passing=int(m.sum()),gray=int((m&(c>=.3)).sum()),midD=int((m&(d<=.35)).sum())))
   if count:
    joint.append(dict(case=name,group=g,model=['P0','C0'][j],**count,frac=ratio(count['passing'],count['total']),blocked_C30=ratio(count['gray'],count['passing']),blocked_D35=ratio(count['midD'],count['passing'])))
save('joint_gate',joint)
show('界面体素联合过门及其中能被单项变更拦截的比例（外部仅记录当前门）',[x for x in joint if x['case'] in list(V)+['VAL11']],list(joint[0]))
lines=['','## 主要观察']
for x in stats:
 if x['case'] in val+['VAL11'] and x['new']:
  lines.append(f"- {x['case']} 新增合并 {x['new']} 对，其中 {x['shared']} 对共享保留种子，断开 Z 后 {x['cut']} 对不再共享。该实验只改变连通性，未重做最终打分。")
for name in ['VAL11','SUB8']+val:
 for j in ['C0','P0']:
  a=[r for r in (rows if name in V else avg) if r['case']==name and r['model']==j and r['volume']=='V15']
  if len(a)==6:
   lines.append(f"- {name} {j} 的 V15 PQ 基准 {a[0]['PQ']:.5f}，仅 C 改 0.30 变化 {100*(a[2]['PQ']-a[0]['PQ']):+.3f} pp，仅 D 改 0.35 变化 {100*(a[4]['PQ']-a[0]['PQ']):+.3f} pp。")
lines.append('- 三个单步均为 CEM。末 200 步 Clean-C0 的 C/D 均值 0.56523/0.00869，P0 为 0.56823/0.00882，未见整体收敛滞后。融合 2 级残差比值 50.58 vs 2.83，3 级 1.36 vs 1.80。尺度异常有待受控实验验证，不能据此认定因果。')
t.write_text('\n'.join(out[:3]+lines+out[3:])+'\n');t.replace(p)
