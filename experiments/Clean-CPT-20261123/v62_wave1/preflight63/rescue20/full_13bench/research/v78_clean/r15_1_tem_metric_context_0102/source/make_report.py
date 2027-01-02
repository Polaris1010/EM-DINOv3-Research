from pathlib import Path
conclusion=Path('f5/conclusion.txt').read_text().strip()
from core import *
from statistics import mean
from collections import defaultdict,Counter
def md(p,s):
 p=Path(p);p.parent.mkdir(exist_ok=True);p.write_text(s.strip()+'\n')
def grid(headers,rows):
 return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in [headers,['---']*len(headers)]+list(rows))
def end(stage,hyp,alt,inp,dec,lim,after):
 if not any(r['stage']==stage and r['action']=='end' for r in map(json.loads,open('audit/stage_reviews.jsonl'))):log(stage,'end',hyp,alt,inp,dec,lim,after)
from statistics import stdev
P=Path('f5')
z=tab(P/'summary.csv');effects=tab(P/'effects.csv');per=tab(P/'per_seed.csv')
def at(m,v='R7',pol='native',s='mean'):
 return next(t for t in effects if t['GTpolicy']==pol and t['seed']==s and t['metric']==m and t['view']==v+'-2D-V0')
def score(r,c,m,pol='native',metric='PQ'):
 q=next(t for t in z if t['arm']==m and t['context']==c and t['view']==r+'-2D-V0' and t['GTpolicy']==pol)
 return f"{float(q[metric]):.5f} ± {float(q[metric+'_sd']):.5f}"
t=[];contrast=[];latex=[]
for r in ['R0','R7']:
 for m in ['H','PIB','IB']:
  a,b=[score(r,c,m) for c in ['REAL','REPEAT']]
  e=at('Delta_'+m,r)
  delta=f"{float(e['pp']):+.3f} ± {float(e['sd']):.3f}"
  t.append([r,m,a,b,delta])
  latex.append(' & '.join([r,m,a,b,delta]).replace('±',r'$\pm$')+r' \\')
 for metric in ['CPT_REAL','CPT_REPEAT','I_context','I_IB']+(['I_decode'] if r=='R7' else []):
  x=at(metric,r)
  contrast.append([r,metric]+[f"{float(at(metric,r,s=j)['pp']):+.3f}" for j in ['15','16','17']]+[f"{float(x['pp']):+.3f} ± {float(x['sd']):.3f}",x['positive']+'/'+x['tie']+'/'+x['negative'],f"{float(x['low']):+.3f} to {float(x['high']):+.3f}",f"{float(at(metric,r,'split4')['pp']):+.3f}"])
t1=grid(['解码','组','REAL PQ2D','REPEAT PQ2D','差值 pp'],t)
t2=grid(['解码','效应','15','16','17','平均 ± SD','正/平/负来源','去一来源范围','拆岛后均值'],contrast)
md('paper/table_context.tex',r"""% Mean and sample SD over three seeds. Matched planes, equal source weights.
\begin{tabular}{llrrr}
\hline
Decoder & Model & Real & Repeat & Difference (pp) \\
\hline
"""+'\n'.join(latex)+r"""
\hline
\end{tabular}""")
isle=tab(P/'gt_islands.csv')
n=sum(int(r['GT']) for r in isle);u=sum(int(r['multi']) for r in isle)
cost=tab(P/'cost.csv');tot=sum(float(r['seconds']) for r in cost);peak=max(float(r['peak_reserved_GiB']) for r in cost)
ne=sum(int(r['main_calls']) for r in cost);ne0=sum(int(r['selfcheck_calls']) for r in cost)
q=tab(P/'coverage.csv')
assert [(x['case'],x['z'],x['double_empty']) for x in q if x['common']=='False']==[('me2-jurkat_val01','638','72')]
print(t1,t2,sep='\n')
geo=f'共有 {n} 个 GT 截面身份，其中 {u} 个含多个四连通岛（{100*u/n:.2f}%）。这一分母不重复计算不同模型和种子。'
coststr=f'节点 .98 三张 RTX 4090 各负责一颗种子。990 个逻辑输入，{ne:,} 次批前向，另有 {ne0} 次同输入自检。累计配对段耗时 {tot/3600:.3f} 卡时，单卡峰值预留显存 {peak:.2f} GiB，不含权重装载和另机 CPU 评分。CPU 评分在 .97，六卷逐片复算在 .99。'
print(geo,coststr)
facts=f"""全 XY 取 11 卷各 5 面。所有 495 对输入均通过模型权重、两支中心输入和概率文件哈希校验。主分析 1,980 个视图和拆岛敏感性 1,980 个视图全部返回。Jurkat 网络层 638 在所有模型、解码和输入上均为双空。原实现双空无定义，36 个主视图及 36 个敏感性视图保留 NA，不补零，不另挑平面。55 面严格全分母的均值不可定义，下表使用相同的 54 个有效面，Jurkat 为 4 面均值。先按卷平均，再对 Pyra 四块取均值，八来源等权，再报三种子样本标准差。{geo}"""
meth="""两组共用已有强度和空间变换。REAL 用真实 80 层，REPEAT 复制零基 40 的中心面，CNN 和冻结 VFM 同步替换。每组只对中心输出作逆 XY 映射、二维解码、匹配。两支哈希记录网络输入及其通道重排，不是中间层激活。固定 XY tile、顺序、BF16、FP32 融合及黑边。所有网格映射见 planes.csv。相邻层可能已参与共享预处理，效应仅适用于变换后移除 Z 的操作。
 
原生 GT 按三维身份保留。拆岛只改变该平面的 GT 标注粒度。共享率和缺种率分母为有标签的 GT 截面数。有效拆分要求至少两个预测各覆盖 GT 面积的 10%，合并指一个预测覆盖至少两个 GT 各 50% 以上。结构事件可重叠。没有沿用物理体积阈值。
 
Delta 为 REPEAT 减 REAL。CPT 为 IB 减 PIB。I_context 为两个 CPT 之差，I_IB 为 IB 与 H 的 Delta 之差，I_decode 为 IB 在 R7 和 R0 的 Delta 之差。计算时逐面配对后聚合。独立实现按面直接赋权复核。重复种子与邻近面不能视为独立来源。cluster_sensitivity.csv 以来源为簇整体重抽 10,000 次，固定 20270102，仅描述八来源敏感性。缺少 PH，无法识别完整的三因素交互。"""
md(P/'context_report.md',f"""# 真实邻层与中心复制
 
{facts}
 
{t1}
 
{t2}
 
{conclusion}
 
{meth}
 
{coststr}
 
![各来源配对效应](context.png)
 
绘图数据在 source_effects.csv，逐种子网格在 per_seed.csv，逐卷与逐面分母在 per_case.csv、per_plane.csv、coverage.csv。""")

doc=Path('f3/mitonet_reproduction.md').read_text()
head="""# R15.1 二维迁移与 Z 上下文审计
 
**PARTIAL。** 保留 IB + R7-V0 及既有主表。全部本地 F5 输入和评分已完成。作者预测和发表时评分器未得到验证，MitoNet ZS、FT、AIS 的 18 份三维实例分区缺失。以下数值用于审计。未训练、未追加外部推理、未改旧结果、未操作 .94。
 
## 1　CEM 和 TEM
 
训练与推理均采用 Z=80 同图复制，取零基中心 40。32 个固定训练样本的 2,560 个层面与中心最大绝对差为 0。CEM 先缩放再标准化，TEM 保留原生 XY 后按窗口推理。训练见过复制输入，无法据此判定与真实 Z 等价。
 
## 2　MitoNet 论文差距
 
TEM 报告 0.670，本地 0.569194，差 10.08065 pp。论文六卷显示值均值为 0.523333，对本地 0.434609，差 8.87241 pp。任务单引用的 6.52 pp 有算术错误。单纯维数标签的可验证贡献为 0。按本地 Empanada 0.1.7 的匹配和数值稳定项复算仅变动 −0.000052 pp。未确认论文同版，不能量化正式评分器贡献和所剩比例。完整 42 格见后附表。
 
## 3　改变聚合与评价单位
 
TEM 的 MitoNet ZS 从逐图 0.569194 变为池化 0.528000，低于改用池化后的 AIS 0.538670 与 H-R7 0.534293。固定同一预测的二维和深度 1 三维匹配最大差为零。MB-1 六卷 IB-R7 从整卷 0.521409 变为逐片后卷均 0.595932，ZIB-R7 从 0.522674 到 0.596839，两者顺序保持。V15 下二者按逐片评价时顺序反转。逐片结果仅作诊断。"""+"""
 
## 4　正文与方法对账
 
R15 共 6,944 个汇总字段和 1,540 个表图及文本核查点通过。TEM 上 IB−PIB、IB−H、R7−R0、解码交互为 +20.23、+6.35、+9.66、+8.94 pp。IB 在 ME2-11、ME2-8、MB-1 六卷、TEM、All7 分别为 0.5784、0.5611、0.5214、0.5976、0.5323。AIS 在 ME2-8 领先 IB 0.05656 pp。官方发布包 v24576012 中 evaluation/reference_metrics.py 的实例匹配部分直接使用完整整数交叠表。628 个可复算视图的阈值优先与最大总 IoU 分配均给出相同 TP，PQ 最大差低于 1.6e−15。未重跑官方训练或裁块流程。
 
MitoEM 2.0 的 90 个论文单元与项目协议不同。μSAM2 未找到 18 项完全同条件原文值，二者均没有适用的直接复现匹配率。51 个历史三维基线键只确认逐卷回执。特别是 MitoNet ZS 在 Beta 三卷分别有 85、226、55 个预测，前景 IoU 均为 0。没有像素分区来确认是定位、极性、模型或记录问题。保留零分，禁止据此宣称弱基线已被公平超越。
 
## 5　内部配对实验
"""
tail=f"""## 6　证据边界与资源
     
{coststr}
 
R15 冻结快照有 1,871/1,872 个输入、3,479/3,480 个视图，TEM 2,800/2,800。APG Pyra 在签收快照缺失，ME2-11 和 ME2-8 保留 NA，未检查实时进程或分片。复用曝光台账 936 个方法样本、144 个方法单元，TEM 800 行对应 100 张图。未发现 TEM 名称直接命中，不能排除同源或改名。既往测试已曝光。原生输入、监督来源、推理成本不相同。
 
本地执行证据见 audit/checks.csv、audit/stage_reviews.jsonl 与 STATUS.json。f4/release_sensitivity.csv 是固定输入分配对照，f4/me2_native_crosswalk.csv 是不可直接归因的近似并列。其余证据见各阶段目录。"""
md('EXECUTIVE_SUMMARY.md',head+'\n'+t1+'\n\n'+conclusion+'\n\n'+tail)
md('REPORT.md',head+'\n'+(P/'context_report.md').read_text().replace('# 真实邻层与中心复制','').replace('(context.png)','(f5/context.png)')+'\n\n'+tail+'\n\n## 附录　论文与本地逐格对账\n\n'+doc.split('\n',1)[1])

