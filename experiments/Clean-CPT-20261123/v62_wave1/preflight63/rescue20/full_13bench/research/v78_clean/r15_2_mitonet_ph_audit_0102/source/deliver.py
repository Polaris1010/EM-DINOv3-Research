from core import *
import math
from statistics import mean
m=read('audit/s6_mito.json');assert m['status']=='PASS'
cfg=read('s0_mitonet_param_diff.json')
v=tab('per_volume.csv');tem=tab('tem_100.csv')
cl=tab('mitonet_42cell_reconciliation.csv')
meta=tab('s0_metadata.csv');checks=tab('audit/factor_recount.csv')
fac=tab('ph_2x2x2_factorial.csv')
gaps=tab('gap_decomposition.csv')
assert len(cl)==len({(r['case'],r['metric']) for r in cl})==42
assert len(meta)==len({r['case'] for r in meta})==109
assert len(checks)==76 and max(float(j['max_error']) for j in checks)<1e-8
assert len(tab('audit/f5ph_receipts.csv'))==33 and len(tab('audit/f5prev_receipts.csv'))==99
assert read('audit/ph_gate.json')['passed']
assert len(tab('f5/pair_hashes.csv'))==165
w=read('audit/ph_gate.json')['weights']
assert all(sha(ck(j))==h for j,h in w.items())
assert all(sha(f)==s for f,s in cfg['scripts'].items())
assert sha(MM/'assets/MitoNet_v1.pth')==cfg['weight_sha']
assert all(sha(ck(r['model']).parent/'config.json')==r['cfg_sha'] and sha(ck(r['model']).parent/'DONE.json')==r['receipt'] for r in tab('audit/ph_comparison.csv'))
for p in (A/'f5/per_plane.csv',A/'f5/pair_hashes.csv',A/'f3/paper_cells.csv',A/'f3/m5_diagnostic.csv',R/'tem/manifest_100.csv',R/'source/scoring.py'):
 assert p.is_file()
# Keep software evidence and CSV-derived numeric fields explicit.
mstat=read('beta_audit.json')['results']
keys=['case','mode','PQ','IoU','F1_50','F1_75','AP50','AP75','mSA','pred_cnt','gt_cnt']
def sel(row):
 return {k:(float(row[k]) if k not in ('case','mode') else row[k]) for k in keys if row.get(k)}
def val(row):
 return {k:float(t) if k not in ('dataset','official_scoring','metric','unit','policy','decoder') and t!='' else t for k,t in row.items()}
modes=[sel(r) for r in tem[:4]+v if r['mode'][:1]!='B']
bet=[dict(case=q['metrics']['case'],mode=q['metrics']['mode'],pred=q['metrics']['pred'],gt=q['metrics']['GT'],iou=q['metrics']['IoU'],best=q.get('best',{}).get('IoU'),best_direct=q.get('best_exact',{}).get('IoU'),n_pred=q['pred']['n'],n_gt=q['gt']['n'],overlays=q.get('images',[])) for q in mstat]
assert len(bet)==4
assert {r['case']:r['pred'] for r in bet if r['mode']=='BETA'}=={'me2-beta_test0'+str(i+1):a for i,a in enumerate([85,226,55])}
row15=tab(A/'f5/summary.csv')
diff=[]
for r in row15:
 k=r['arm']+'_'+r['context']
 s=next(i for i in fac if i['metric']==k and i['decoder']==r['view'][:2] and i['policy']==r['GTpolicy'])
 diff.append(abs(float(s['mean'])-float(r['PQ'])))
assert max(diff)<1e-8
q=tab('f5/pair_hashes.csv')
p=tab('per_image.csv')+v
cost=dict(PH_seconds=sum(float(i['seconds']) for i in q),PH_peak_GiB=max(float(i['peak']) for i in q),mito_seconds=sum(float(i['seconds']) for i in p),mito_peak_reserved_GiB=max(read(X/'pred'/i['mode']/(i['case']+'.json'))['peak_GiB'] for i in p))
gpus=read('resources/98_b.json')['gpu']
audit=[
 ('S0','PASS','PH-15/16/17 10k and 9 paired controls, seed + CNN + paired hashes + SGD + 7500/2500 and no cap. 109 metadata rows.'),
 ('S1','PASS','Beta 3 full predictions plus one predeclared grey control. 144 transforms. 9 PNG files validated on node.'),
 ('S2','PASS','400 image keys. T4 NO_PIXEL_SIZE_METADATA. T0 partitions exactly equal to R15.'),
 ('S3','PASS','8 3D MB-1 predictions. User PaperSpec on local Empanada, historical version identity unverified.'),
 ('S4','PASS','Five sensitivity variants plus wheel proxy. True historical scoring share unknown.'),
 ('S5','PASS','495 cached pairs + 165 new pairs. 54 primary planes, three paired seeds.'),
 ('S6','PASS','Checks from masks and integer tables and raw PH scoring receipts. No outcome-based changes. No training, pushes or previous-tree writes.'),
 ('S7','PASS','Checksum verification required before completion flag.')]
write('audit/stages.csv',[dict(stage=a,status=b,detail=c) for a,b,c in audit])
d=dict(run='R15.2',start=cfg['start'],end_before_manifest=time.strftime('%F %T UTC',time.gmtime()),elapsed_before_manifest=time.time()-1798881642,nodes=['98','97','95','99'],compute=['98','97'],gpu_A=gpus[0]['uuid'],gpu_B=gpus[1]['uuid'],protection='No access to .94, .96 or service port. No signals. Read-only historical paths. No training or Git operations.',PH_GATE='PASS',T4=cfg['T4'],status='COMPUTATION_COMPLETE',publication_identity='UNVERIFIED',tem_mb1=modes,beta=bet,decomposition=[val(q) for q in gaps],factorial=[val(r) for r in fac if r['policy']=='native'],cost=cost,mito_check=m,ph_max_abs=max(float(j['max_error']) for j in checks),historical_F5_delta=max(diff),reproduction=dict(display_matches=sum(t['within_display']=='True' for t in cl),cells=42))
save('summary.json',d)
lines=[]
def line(t=''):lines.append(t)
def table(h,rows):
 line();line('| '+' | '.join(h)+' |');line('|'+'---|'*len(h))
 for row in rows:line('| '+' | '.join(str(x) for x in row)+' |')
 line()
line('# R15.2 冻结复现与上下文析因审核')
line('全程冻结推理。PH 三种子门禁通过。审计范围为本轮命令与只读输入，未接触 .94、.96 和受保护服务。未改写 R14、R15、R15.1 或主表。计算通过不代表论文模型与全部历史细节已经等同。')
line('## S0–S3 复现范围')
line('MitoNet_v1 MD5 为 '+cfg['md5']+'。R15 本地三向推理已启用，置信度 0.50、NMS 核 3、最小轴跨度 4。PaperSpec 使用 0.30、核 7、最小跨度 8。中心 0.1，原尺度 PointRend 2 步，每步 2 倍，IoU/IoA 0.25。逐卷中值宽度、尺寸、投票和精确运行文件见 s0_mitonet_param_diff.json。')
line('按指定参数移植到本地 Empanada。PaperSpec 逐轴和合并后均采用对应尺寸与跨度，局部实现用高 IoU 图连通组及原迭代合并，边门槛 0.01，组阈值 0.75，像素单票仍要求至少两个检测，重叠大于 100 体素合并。该实现不能证明与作者当年代码、数据和权重逐位相同。首次加载时 TorchScript 不支持整模块 requires_grad_，在首个预测前改用 eval 与 no_grad。')
line('TEM 全部 100 张缺可验证的物理像素尺寸，T4 不适用。AP 栏采用本地固定阈值对象 Jaccard，论文 AP 实现未核实。TEM 按图等权，计数列为每图均值，完整计数见 tem_100.csv。')
table(keys,[[r[t] if t in keys[:2] else round(r[t],6) for t in keys] for r in modes])
line('本地 T0 百图掩码逐像素相同，C0 复现 R15 指标。与原表 42 格中仅有 '+str(d['reproduction']['display_matches'])+' 格落入展示精度范围，不能以数值相近证明协议相同。以 T1 和 C2 代表论文规格，降采样和投票对照不作模型选择。')
line('## Beta 三卷')
table(['卷','配置','预测数','预测前景','GT 前景','IoU','同形最高','48 变换最高'],[[r['case'],r['mode'],r['pred'],r['n_pred'],r['n_gt'],r['iou'],r['best_direct'],r['best']] for r in bet])
line('每卷包含 8 个原形变换与 40 个异形置换。后者按整数中心平移、无限零背景并集计分，未缩放。检查不覆盖任意平移或非刚性配准。预测前景极少，最高 IoU 仍很低，支持当前模型与协议在 Beta 上实际失效，未见简单轴序错误的证据。Beta01 单次对照仅将原始零灰度置为 147，失败仍在。按 GT 面积最大的三层作图，每卷三张均有 GT，重叠为零。图像在服务器以 PNG 解码、轮廓计数和像素交集验收，无人工阅片。')
line('## S4 计分差与未知项')
table(['范围','论文','R15','PaperSpec','差距 pp','协议 pp','评分代理 pp','剩余 pp'],[[r['dataset']]+[round(float(r[k]),7) for k in ['Paper','R15','PaperSpec','gap_pp','protocol_pp','scoring_proxy_pp','residual_proxy_pp']] for r in gaps[:2]])
line('正差代表缩小论文减本地的差距。评分代理在同一 PaperSpec 输出上使用最大 IoU 匹配与 Empanada 0.1.7 的 epsilon。发表版计分贡献无法唯一识别。严格未分配量为论文减 PaperSpec，不重复加计评分敏感性。历史五种诊断及联合代理见 audit/matcher_sensitivity.csv，新增对照见 audit/matcher_PaperSpec.csv。')
line('## S5 真实上下文与复制上下文')
line('三种子，55 面均推理。沿用 R15.1 的 54 面共同分母，Jurkat z=638 历史双空不进入主表。每卷先平均，四个 Pyra 块再平均，八来源等权。原 ID 为主，split4 仅检查截面多岛。E 表示 P0 到 Clean，S 表示基础监督到 IB，Z 表示 REAL 到 REPEAT，主效应与二阶交互在其他因子上平均。三阶交互为 (ΔIB−ΔPIB)−(ΔH−ΔPH)。正交互仅描述相对变化。')
table(['解码','指标','单位','均值','样本标准差','正来源','去一来源最小','最大'],[[r['decoder'],r['metric'],r['unit'],round(r['mean'],6),round(r['std'],6),r['positive'] if r['unit']=='pp' else '—',round(r['loo_min'],5),round(r['loo_max'],5)] for r in d['factorial']])
line('重复使用的平面与种子不构成独立来源。内部上下文实验不估计 TEM 缺失邻层的反事实成绩。')
line('## S6–S7 复算与成本')
line('新 MitoNet 412 个样本从标签和预测重新编码整数交叠并与原始评分 JSON 核对，最大差 '+str(m['max_abs'])+'。PH 新增 330 个输入、660 个原 ID 评分视图，另列 660 个拆岛视图。自有模型从原始评分回执按平面权重重算，最大差 '+str(d['ph_max_abs'])+'。硬件为 .98 两张 RTX 4090，CPU 评分在 .97 与 .98。各步成本和显存见 summary.json。')
line('依据 [MitoNet Table 1 与 STAR Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC9883049/)、[Empanada 2D](https://empanada.readthedocs.io/en/latest/tutorials/2d_tutorial.html) 与 [发布权重](https://zenodo.org/records/6861565)。')
Path('audit_report.md').write_text('\n'.join(lines)+'\n')
print('PASS',d['reproduction'],cost)
