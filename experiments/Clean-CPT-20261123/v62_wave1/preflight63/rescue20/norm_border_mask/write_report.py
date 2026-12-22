from entry_gate import *
import csv,datetime
from pathlib import Path
root=out.parent
base=root/'full10k_three_tracks'
gate=decide()
if (out/'gate.json').exists():assert read(out/'gate.json')==gate
else:
 with (out/'gate.json').open('x') as f:json.dump(gate,f,indent=2)
rows=[]
for n in names:
 for k in keys:
  a,b,c,d,e=scores(n,k)
  for t,w in zip(('orig','new','same_support_clean','padded_orig','padded_new'),(a,b,c,d,e)):
   rows.append(dict(model=n,volume=k,condition=t,**w))
def csvfile(name,rows):
 with open(out/name,'x') as f:
  x=csv.DictWriter(f,fieldnames=list(rows[0]));x.writeheader();x.writerows(rows)
csvfile('internal.csv',rows)
def tab(head,body):
 return '|'+head+'|\n|'+'---|'*(head.count('|')+1)+'\n'+'\n'.join('|'+'|'.join(str(v) for v in r)+'|' for r in body)+'\n'
def fmt(v):
 return '%.5f / %.5f'%(v['Dice'],v['PQ'])
lines=['# 边界连通零值归一化与 D4 诊断','内部验证判定 **'+('通过' if gate['pass'] else '未通过，不启动外部新推理')+'**。单 seed，历史外部结果已暴露，仅作描述性比较。历史 CSV、正式评分器和模型均未修改。','## 内部验证','使用标准非零包围盒和历史预处理网格。逐张 XY 四连通，找与图像外框相连的零体素。裁剪框内占比严格大于 5% 时从均值、标准差估计中剔除它们。所有体素仍做同一仿射变换，未改变 GT、裁剪、插值或网络。Jiang25 原卷不触发，复用原输出。Müller 原卷自身存在不规则零外场，不能作为纯无填充样本。','不规则孔径仅由输入几何和灰度生成，不读取 GT。在原有框内对外圈置零，使边界连通零值约占 73%。保留原网格，不扩展画布。原卷、填充原法和填充新法比较时使用同一保留区域。完整实例体积先过滤，再按该区域评分。表格内为 Dice3D / PQ3D。',tab('模型|卷|原卷旧|原卷新|保留区未填充|填充旧|填充新',[[n,k,*map(fmt,scores(n,k))] for n in names for k in keys]),tab('卷|原卷零占比|填充零占比|填充旧均值/SD|填充新均值/SD',[[k,'%.4f%%'%(read(out/(k+'_clean_mask.json'))['fraction']*100),'%.4f%%'%(read(out/(k+'_pad_orig.json'))['fraction']*100),*['%.3f / %.3f'%(x['mu'],x['sd']) for x in [read(out/(k+'_pad_'+t+'.json')) for t in ('orig','mask')]]] for k in keys]),'工程判据由本次诊断设定，不是统计显著性检验。原卷两指标允许至多 0.005 绝对下降。每个模型至少一个卷受到 ≥0.01 PQ 冲击，填充新法两指标相对旧法均不得下降超过 0.005，且对 ≥0.01 损失恢复至少一半。详细判断见 norm_border_mask/gate.json。']
lines+=['## MB-1 六卷','旧结果从已锁定统计和历史 done.json 读取。外部 GT 未用于选阈值。若门禁失败，所有新结果留空，不用旧结果填补。']
mb=['c_elegans','fly_brain','glycolytic_muscle','hela_cell','lucchi_pp','salivary_gland']
models=['N0cos29_10k','FG1_P0cos29_10k','N2cos29_10k','FG1_BF26_6k','FG1_BF26_10k']
idx={(x['model'],x['volume']):x for x in csv.DictReader(open(base/'speed99/cached_3d_by_volume.csv'))}
ext=[]
for n in models:
 for k in mb:
  x=idx.get((n,k)) or read(base/'volumes'/(n+'_'+k)/'done.json')
  old=dict(Dice=float(x['Dice3D']),PQ=float(x['PQ3D']))
  new=read(out/(n+'_'+k+'_external_mask')/'score.json')['full'] if gate['pass'] else {}
  ext.append(dict(model=n,volume=k,old_Dice=old['Dice'],old_PQ=old['PQ'],new_Dice=new.get('Dice'),new_PQ=new.get('PQ')))
csvfile('mb1_status.csv',ext)
lines+=[tab('模型|卷|旧 Dice3D|旧 PQ3D|新 Dice3D|新 PQ3D',[[r['model'],r['volume'],*['—' if v is None else '%.5f'%v for v in list(r.values())[2:]]] for r in ext])]
lines+=['## 误检计数拆分','norm_border_mask/fp_breakdown.csv 保存诊断快照。full_lt1000 / full_lt128 按完整预测 ID 体积，roi_lt1000 / roi_lt128 按有效区内体积。cross_roi_fp 为在 ROI 内外均有体素的未匹配 ID 数，含较大的残留实例，与前两组可重叠。未用于修改匹配或评分。']
fp=list(csv.DictReader(open(out/'fp_breakdown.csv')))
lines+=['已核对 %d 行。下表为 FG1_BF26_10k。'%len(fp),tab('卷|FP|完整 <1000|完整 <128|ROI <1000|ROI <128|跨界 FP',[[r['volume'],*list(r.values())[4:]] for r in fp if r['model']=='FG1_BF26_10k' and ('han24' in r['volume'] or 'pyra' in r['volume'])])]
lines+=['## D4 多 GT 重叠与接触面','../prepare_bc_v2.py:8–15,56–65 先合并非零 ID，在 XY 二值轮廓周围做 1×7×7 扩张，前景优先，只有外圈背景可取类别 2。类别 3 为 ignore。../fusion_check.py:17–24 和 full29.py:13,26 采用三类互斥 softmax 输出，背景、前景、外轮廓。nnUNetTrainer.py:389–423 的训练损失为 CE + SoftDice，各权重 1，Dice 排除背景，按分辨率做深监督。没有距离、中心或独立接触头。','external23.py:97–102,241–281 与 int29.py 的 score() 在原网格上用 p>0.95 且 b<0.5 生成 26 连通 marker，去掉小于 20 体素种子，在 p>0.6 的前景以 −p 为地形分水岭，去除小于 64 体素实例、六连通重标号，再用 ceil(15000000/voxel_nm3) 过滤。因 softmax，p>0.95 已保证 b<0.05，现有 b 条件恒成立。','下表按 N2cos29_10k 统计。任意正重叠至少两个 GT 计一次多重重叠，可能包括少量擦边。直接接触另要求面邻接的不同 GT 两端落入同一预测实例。概率按接触面两端计，非唯一体素。']
diag=[]
for k in keys:
 a=read(out/f'N2cos29_10k_{k}_clean_orig/score.json')['contacts']
 b=read(out/(k+'_allfaces.json'))
 diag.append(dict(volume=k,**a,**{'all_'+i:v for i,v in b.items()}))
csvfile('d4_contacts.csv',diag)
lines+=[tab('卷|多重重叠|含直接接触|界面端点|轮廓中位|轮廓 P90|轮廓最大|内部轮廓中位|前景中位|种子占比',[[x['volume'],x['merge'],x['direct'],x['endpoints'],*['%.6f'%x[t] for t in ['b50','b90','bmax','interior_b50','p50','seed_frac']]] for x in diag]),'已合并区域天然受 p>0.6 选择约束，轮廓概率上限约为 0.4。为避免选择偏差，以下独立统计所有六邻接 GT 接触面，包括 D4 没有预测为前景的位置。桥接指接触面两侧属于同一个保留种子。',tab('卷|接触面|接触对|轮廓中位|轮廓≥0.5|同种子面|被同种子跨越的接触对',[[x['volume'],x['all_faces'],x['all_pairs'],'%.5f'%x['all_b50'],'%.2f%%'%(100*x['all_b_ge05']),x['all_bridge_faces'],x['all_bridge_pairs']] for x in diag]),'轮廓在部分界面有响应，但训练目标没有明确区分接触实例，且不少接触面在分水岭之前已共用种子。优先验证保留实例 ID 的接触监督和逐实例距离场，例如 BCD。仅改当前 b<0.5 条件不足以检验全部问题。尚未证明 BCD 一定有效。未启动训练。','## 文件','脚本、概率与逐卷证据位于 norm_border_mask/，含 internal.csv、fp_breakdown.csv、mb1_status.csv、d4_contacts.csv、*_allfaces.csv、*_clean_orig/interfaces.csv。原 D4 复算只读 fg.npy 和 edge.npy。初次两个 Jiang25 填充推理进程缺少模式实参，在首个 forward 前退出，保留日志，补齐 on 后运行。']
with open(root/'REPORT_BORDER_NORM_AND_D4.md','x') as f:f.write('\n\n'.join(lines)+'\n')
print('REPORT COMPLETE',gate)
