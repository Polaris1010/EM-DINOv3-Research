from core import *
from statistics import mean
from collections import defaultdict,Counter
def md(p,s):
 p=Path(p);p.parent.mkdir(exist_ok=True);p.write_text(s.strip()+'\n')
def grid(headers,rows):
 return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in [headers,['---']*len(headers)]+list(rows))
def end(stage,hyp,alt,inp,dec,lim,after):
 if not any(r['stage']==stage and r['action']=='end' for r in map(json.loads,open('audit/stage_reviews.jsonl'))):log(stage,'end',hyp,alt,inp,dec,lim,after)
md('f1/train_contract.md','''# CEM 输入和监督合同
按实际训练入口复核 15 组，包含 R8 复用 H-15、R9 H/PH、R10 IB/PIB/ZIB 和 R11 对应组。每组 2,500 个 CEM 更新步，每步两张，5,000 个样本键。逐组签名见 trace.csv。CEM 的输入来自二维实例标注样本，源分组排除验证清单。训练时不从前后图读取邻层。
 
R11 source/cem10.py 第 31–55 行与实际 patched 训练入口的 train_step 共同决定输入。两张灰度图各缩放到 160×192，图像用双线性插值，标签用最近邻，单图按总体标准差标准化，下限 1e−6。Z 维复制 80 层填充 [2,1,80,160,192]。CEM 分支接管该步数据，ME2 增强的开关不改变这一替换。最高分辨率仅层 40 监督，39 无监督。各低分辨率沿用各自中心层。B/C 保留。H、PH 有原始 D，IB、PIB 保留 CEM D 及困难背景和接触项，Peak 只在 ME2 启用。ZIB 的 CEM 基础 D 只保留可信零值，仍有困难背景与接触监督。
 
以 seed 17 采样键的固定摘要选 32 个，离线运行原批处理函数。2,560 个层面与同图中心完全相等，邻层最大差为零。CNN 入口与切片展平、灰度复制三通道的 VFM 入口由加载张量和源码重建，未记录训练中间激活。fusion_check.py 第 43–51 行和 preflight63/real_fusion.py 第 1–10 行对应展平与接口。合成编码 2×80 顺序通过。未调用优化器或执行训练集模型前向。行号、原行和源哈希见 train_path.csv，逐层与输入统计见 tensor_checks.csv、input_checks.csv。训练期间是否曾接触某张同源测试图另见 F6。''')
md('f2/cem_tem_diff.md','''# 复制方式相符，尺度与处理顺序不同
R15 source/temrun.py 第 5–34 行、tem/protocol_2d.yaml 和 source/scoring.py 的 solve2 为运行依据。TEM 是 100 张独立 uint8 灰度图，每图全视野，输入与标签各有 100 个唯一文件摘要。原发行极性，未根据 GT 裁剪或再缩放。逐图原生 XY 标准化，标准差下限 1e−8，必要时零填充，再切 160×192 重叠窗口。两张滑窗一批，BF16 推理，沿 Z 重复同图 80 层，取零基 40。中心 logits 以 FP32 高斯加权合并后 sigmoid，仅 B 做原黑边门控。无 Z 平均，无拼图。VFM 与 CNN 使用相同物理中心，VFM 独立复制灰度通道。
 
CEM 同样使用复制输入和中心 40，但先缩放整图再归一化。32 图上比较缩放后标准化与标准化后缩放，平均绝对差 0.037433。先复制再归一化与反序最大差 9.54e−6。前一项是预处理顺序的受控对照，并非 TEM 的实际缩放。TEM 发行前缩放与原生物理像素大小未逐图证实。训练见过这种 Z 构造，尚不能据此推论真实上下文可由同图替代。
 
R0 在中心平面用 B>0.85、C<0.50、D>0.25，8 连通，少于 20 像素才删。R7 在原标记与 B>0.90、C<0.20、D>0.20 的并集上只统一 ID。以 B>0.50 为域，−D 为地形，四邻域分水岭，逐 ID 四连通重标，无体积过滤。2,400 个自有视图从概率重建均与原掩码一致。另核 400 个外部原生标签，不对其套用 R7。MitoNet ZS 复用历史 Engine2d 结果，FT 用同接口独立权重。μSAM2 为 1.7.5 的 hvit_s_em_mito，ndim=2，各走 AIS、APG 原生模式。脚本按可用 API 清理状态，未取证每次运行的内存内容。全部 1,600 个输入复用，未再次推理。''')
q=tab('f3/paper_cells.csv')
pub=[]
for k,g in itertools.groupby(q,lambda x:x['row']):
 pub.append([k]+[f"{float(x['P']):.3f} / {float(x['L']):.5f} / {float(x['P_minus_L_pp']):+.2f}" for x in g])
t=grid(['基准','IoU','F1@50','F1@75','AP@50*','AP@75*','PQ'],pub)
sl=tab('f3/slice_comparison.csv')
s={(r['model'],r['case'],r['view']):r for r in sl}
volume=[]
for r in tab(R/'metrics/per_case.csv'):
 if r['dataset']!='MB-1-3D6':continue
 key=r['model'],r['case'],r['view']
 tmp=dict(r,AP50=r['SA50'],AP75=r['SA75'],reason='locked mask unavailable for slice evaluation' if key not in s else '')
 tmp.update(s.get(key,dict(M0=r['PQ'],M4='NOT_RECONSTRUCTIBLE',status='RECEIPT_ONLY')))
 volume.append(tmp)
assert len(volume)==240 and len(s)==222
write('f3/per_volume.csv',volume)
sub=[]
for key in sorted(set((r['arm'],r['view']) for r in volume)):
 a=[r for r in volume if (r['arm'],r['view'])==key]
 def avg(k):return mean(float(x[k]) for x in a)
 ok=a[0]['status']=='DIAGNOSTIC'
 sub.append(dict(arm=key[0],view=key[1],volume=avg('M0'),slices=avg('M4') if ok else None,delta_pp=(avg('M4')-avg('M0'))*100 if ok else None,split4=avg('M4_split4') if ok else None,missing_slices=sum(int(x['empty']) for x in a) if ok else None,n=len(a)))
write('f3/m4_summary.csv',sub)
t2=grid(list(sub[0]),[[f'{v:.5f}' if isinstance(v,float) else v if v!=None else 'NA' for v in x.values()] for x in sub])
md('f3/mitonet_reproduction.md',f'''# MitoNet 对账
[Table 1、Figure 4 与 STAR Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC9883049/) 的 Table 1 是本表数字来源。每格为原文、项目本地、原文减本地的百分点。三维用原始逐卷回执，二维用 100 张图独立匹配后等权。*本地 AP 栏按 Empanada 0.1.7 的 TP/(TP+FP+FN)，无排序插值。未确认发表版本与它逐项一致。这里的差值描述两套实际管线，不能作匹配误差估计。
 
{t}
 
六卷显示值总和 3.140，均值 0.523333，与 ZS 本地 0.434609 相差 8.8724 pp。TEM 差 10.08065 pp。单格三位数的舍入不确定度为 ±0.05 pp。Figure 4 的分组统计不能替换 Table 1。未取得可验证的同版 S1/S6 全表、作者预测和对应的发表版评分脚本。未作 M6 数值填补。
 
## 固定预测
12 项合成测试通过。2,800 个 TEM 视图的原始与独立整数交叠及接受配对一致。将平面加一个单层深度不改变任何识别分数。对 ZS，逐图 PQ 0.569194，改成逐图匹配后池化为 0.528000。聚合可改变排名，ZS 从领先 AIS 与 H-R7 变为落后两者。0.50 从含等号改成严格大于时得到 0.569141，拆开四连通岛为 0.562077，后者已改变分区。TEM 历史 ZS Dice 0.818267 可核对，逐图前景 IoU 均值 0.722997，不能从平均 Dice 转换。
 
本地 [MitoNet v1 发布档](https://zenodo.org/records/6861565) MD5 与权重相符。Empanada 0.1.7 评分代码位置见 wheel.json。按其最大总 IoU 指派、≥0.5 筛选与 SQ 分母加 1e−5 的规则，在同一原始整数交叠上独立实现近似对照。ZS 平均 PQ 0.569192988，较本地低 0.000052 pp。贪心、最大基数和最大总 IoU 在这批 ZS 样本上给出相同 PQ。最大个例和所有 FT 结果见 m5_diagnostic.csv。此项为 APPROX，未用原始 RLE 实例文件或确认发表版实现。正式 O−L 与 P−O 两项均未知。不能把数项敏感性相加，也没有依据将剩余差直接分给权重或输入。
 
## 体数据评价单位
{t2}
 
每卷先对有定义切片取均值，再对六卷及相应种子等权。双空不计入均值，missing_slices 按模型卷视图计双空次数，非缺文件。逐片默认保留原始 ID，split4 同时将两侧断开的岛分开。逐片改变了评价单位。没有 MitoNet ZS、FT、AIS 的六卷最终像素分区，不能用别的二维推理结果代替。三维预测保留的 222 个视图已独立重计，整卷误差上限 2.23e−16。 
   
## 协议差异
论文三正交推理，六卷按 C. elegans、Fly、HeLa、Glycolytic、Salivary、Lucchi++ 顺序的中值队列为 3/3/5/5/7/7，置信度 0.3，最小体素 500/500/800/3000/1000/5000，最小跨度 8，C. elegans 和 Salivary 使用单票但要求至少两次检出，其余双票。历史项目包装器在 v77_official_me2_cem/baseline.py 第 18–29 行和 mitonet_v1_orthoplane_20261120/protocol_0.json，按间距取核且上限 5，置信度 0.5，最小 500，跨度 4。跟踪/融合、ROI、极性和 Lucchi++ 同版划分一致性尚未逐项独立证明。ZS 在 C. elegans、HeLa 与原表差距较大，但在肌肉卷方向相反。TEM 本地不二次缩放。论文版输入、权重与代码未能完整复原。以上是可检验差异，未定量归因。''')
end('F3','同预测二维与单层三维完全一致，三维可重算 222/240，文献六卷显示值均值 0.523333','发表版预测、匹配器和协议不完整，输入及后处理均可能改变结果',['f3/m5_diagnostic.csv','f3/slice_comparison.csv','f3/paper_cells.csv','f3/unit_tests.csv'],'INCONCLUSIVE','M4 ZS/FT/AIS and M6 unavailable','留存文献差异并独立核对摘要')

