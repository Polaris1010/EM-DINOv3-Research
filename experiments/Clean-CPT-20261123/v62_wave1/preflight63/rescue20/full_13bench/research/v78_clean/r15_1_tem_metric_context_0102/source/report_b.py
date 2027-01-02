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
import re
a=tab('f4/per_seed.csv')
idx={(r['dataset'],r['model'],r['view']):r for r in a}
def pq(d,m,s,v):
 return float(idx[d,m+'-'+str(s),'R'+str(v)+('-2D' if d=='TEM-100' else '')+'-V0']['PQ'])
checks=[]
report=(R/'REPORT.md').read_text()
for line in report.splitlines():
 p=line.strip('|').split('|')
 if p[0]=="---" or len(p)!=7 or not p[1].startswith(('+','-')):continue
 d=p[0];b=[]
 for j in [15,16,17]:
  h,i,l,z=[pq(d,m,j,7) for m in ('H','IB','PIB','ZIB')]
  di=i-pq(d,'IB',j,0);dh=h-pq(d,'H',j,0)
  b.append([100*v for v in [di,dh,di-dh,i-h,i-l,z-i]])
 for f,g,x in zip(['IB_R7_R0','H_R7_R0','I','IB_H','IB_PIB','ZIB_IB'],zip(*b),p[1:]):
  mu,sd=map(float,x.split(' ± '));ok=abs(mu-mean(g))<=.005 and abs(sd-stdev(g))<=.005
  checks.append(dict(table='REPORT paired',method='paired',item=d+' '+f,value=x,recomputed=mean(g),sd=stdev(g),verdict='MATCH' if ok else 'MISMATCH'))
print('report pairs',len(checks))
assert len(checks)==36
text=(R/'paper/results_en.md').read_text()
for d,m,r,field,want in [('ME2-11','IB',7,'PQ','0.5784'),('ME2-8','IB',7,'PQ','0.5611'),('Pyra','IB',7,'PQ','0.3339'),('Pyra','uSAM2-AIS',7,'PQ','0.3871'),('ME2-11','IB',0,'split_FN','158.3'),('ME2-11','IB',7,'split_FN','114.0'),('ME2-11','IB',0,'merge_FN','280.0'),('ME2-11','IB',7,'merge_FN','436.3'),('MB-1-3D6','IB',0,'PQ','0.4959'),('MB-1-3D6','IB',7,'PQ','0.5214'),('TEM-100','IB',7,'PQ','0.5976'),('TEM-100','uSAM2-APG',7,'PQ','0.6122'),('MB-1-All7','IB',7,'PQ','0.5323')]:
 w=mean(float(idx[d,m+'-'+str(i),'R'+str(r)+('-2D' if d=='TEM-100' else '')+'-V0'][field]) for i in (15,16,17)) if m=='IB' else float(idx[d,m,'native'][field])
 checks.append(dict(table='results_en',method=m,item=d+' R'+str(r)+' '+field,value=want,recomputed=w,verdict='MATCH' if want in text and round(w,len(want.split('.')[1]))==float(want) else 'MISMATCH'))
for i in [15,16,17]:
 x=idx['MB-1-3D6','IB-'+str(i),'R7-V15']
 assert int(x['smallN'])==113 and int(x['smallTP'])==0
 checks.append(dict(table='results_en',method='IB-'+str(i),item='MB1-3D6 V15 small',value='0/113',recomputed='0/113',verdict='MATCH'))
write('f4/text_checks.csv',checks)
assert all(r['verdict']=='MATCH' for r in checks)
data=tab('f4/r15_recomputed.csv')
t=tab('f4/paper_crosswalk.csv')
sa=tab('f4/manuscript_check.csv')+tab('f4/extended_check.csv')+checks
for f in ('manuscript_check','extended_check','text_checks'):
 print(f,len(tab('f4/'+f+'.csv')))
allrows=[]
for file in ('f3/paper_cells','f4/paper_crosswalk','f4/r15_recomputed','f4/manuscript_check','f4/extended_check','f4/text_checks'):
 for i,r in enumerate(tab(file+'.csv'),2):
  allrows.append(dict(file=file,line=i,**r))
write('paper/table_metrics.csv',allrows)
z=[dict(origin='R15',metric=f,n=len(v),match=sum(r['verdict']=='MATCH' for r in v)) for f in sorted(set(q['metric'] for q in data)) for v in [[r for r in data if r['metric']==f]]]
write('f4/check_counts.csv',z)
print('max error',max(abs(float(x['error'])) for x in data))
md('f4/errata_proposed.md','''# 勘误候选与论断边界
## 确认的算术问题
任务单中的 MitoNet 六卷参考均值 0.499833 应为 0.523333。对应本地 0.434609 的差距是 +8.8724 pp。该均值由原文显示值计算，原文没有直接报告此六卷均值。无需改写 R15 的本地结果。
## 直接核验
R14 的 576 个视图与 R15 对应记录对齐。R15 逐样本重算后，6,944 个可比汇总字段、654 个主表及图 2 核查点、834 个增补表图与排版核查点、52 项报告配对统计与正文核查均通过。各组分母指核查点，同一底层观测可被多次核查。见 check_counts.csv 和 text_checks.csv。未提交的最终稿未受检。ME2-8 的 AIS 比 IB 高 0.05656 pp，不支持 IB 领先。ME2-11 的 IB 增量约 +0.26 pp，正交互主要来自 H 退化。IB 的拆分相关 FN 与合并相关 FN 走向相反。MB-1 六卷 V15 小召回每个 seed 均为 0/113。
## 口径差异与未知
[MitoEM 2.0 Table 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC13785588/) 涉及按来源训练或微调、语义 IoU 与指定实例分配指标。9 行×10 栏登记为 DIFFERENT_PROTOCOL。R15 的原生处理、全卷 PQ 和十阈值 mSA 无逐格等价性。MitoNet-FT 在本地两库关联同一项目冻结权重，不作为论文通用权重或按每个来源单独微调的复现。未从单一权重外推新微调表现。
 
[μSAM 自动分割接口](https://computational-cell-analytics.github.io/micro-sam/micro_sam/v2/automatic_segmentation.html) 中须区分 AIS、APG 和 AMG。项目的 μSAM2 指 micro_sam 1.7.5 v2 路径。TEM 两种模式指向同一 hvit_s_em_mito 引用，未在现有作者资料中定位完全同版、同数据、同协议的 18 个目标值，记录 NOT_REPORTED。并非 18 次复现失败。历史 AIS 三维只有回执的键无法证明每卷模型字节与实际默认参数。单帧自动模式不等于交互分割。不能用原版 micro-SAM 或名称相近的论文替代。
 
R14/R15 本地归档提交分别经只读 git log 核为 a7cd5e7ff360323347981e8b44a64facb473fdfc 和 4ee50da627b6d02f2115d0394ba8a5e0a7c0df7d。未查询远端。''')
md('f6/fairness.md','''# 数据曝光核查
现有 R15 的样本层级 936 键和评测单元层级 144 键均唯一。TEM 切片审计保留八种方法 × 100 张相同图像，不作独立的 800 张图统计。tem_exposure.csv 分列 SSL、监督、微调、开发与既往评分，exposure_delta.csv 给出此次新增的名称比对。
 
自有模型 15 份监督轨迹各含 5,000 个不同键。20,447 个 CEM 候选监督样本和实际轨迹中无直接 TEM UID 命中。Clean 的 CPT 比对仅到已有集合名与卷名。不同名、重采样或裁块仍可能来自同一父体。H、IB、ZIB 使用相同领域骨干来源，PIB 采用自然图初始化但同样有下游 ME2 和 CEM 监督。Wei-H 的实际抽样每种子为 958、965、932，Wei-R 为 694、674、680。必须披露 Pyra 与 Wei/MitoEM-H 的关联风险，不能从集合名推出空间相交或严格独立。Lucchi++ 的修订及父采集关系也未完全排除。
 
MitoNet 的公共 CEM 来源、训练留出和项目 FT 分列。μSAM2 的加载器证明可用数据集，不能证明实际 checkpoint 使用了每个样本。TEM 原生 2D 与重复输入中心读出只有单图信息，计算预算、语料、尺度和后处理仍不同。无新增人工提示。测试结果之前已经查看，本轮只复算，保留全部样本，不宣称首次盲测、同预算、严格零样本或同采集排除。依据见 source_ledger.csv 与 f4/baseline_identity.csv。''')
md('paper/methods_tem_en.md','''We evaluated each TEM image independently on its released grid. Each image was standardized before tiling. For our frozen models the same image supplied all 80 axial positions of both branches. We combined center-plane logits at index 40 across overlapping tiles before applying the sigmoid. An eight-connected strong marker required B > 0.85, C < 0.50, D > 0.25 and at least 20 pixels. R7 unified identities across permitted bridges without adding marker pixels. We applied four-connected watershed on negative D within B > 0.50 and relabeled connected components within each instance. No volume threshold was applied. The comparison methods retained their own automatic single-image pipelines. We matched once per image and averaged the 100 image scores with equal weight. We report sample standard deviations over three downstream seeds only for our methods. The seven-unit macro-average gives the TEM mean the weight of one volume and is supplementary.''')
md('paper/limitations_en.md','''These previously inspected evaluations characterize frozen pipelines. Differences in pretraining exposure, downstream supervision, scale, native postprocessing and compute remain. The absence of matching image identifiers cannot establish acquisition-level independence. Our six-volume MitoNet comparison uses archived receipts and differs from the published protocol. We could not attribute the publication gap to a unique cause. Replicating a TEM image supplies no real axial information. The internal paired experiment estimates the effect of replacing neighboring planes after shared preprocessing and cannot establish what additional sections would have shown for TEM. R7 was selected during internal exploration. The three seeds repeat downstream optimization only.''')
md('paper/corrections.md','''Use 0.52333 as the derived equal-weight mean of the six displayed MitoNet PQ values. Retain 0.43461 as the locally observed value. Retain the independent TEM image mean. Label the comparison as descriptive and disclose the native pipelines. Do not rank IB above AIS on ME2-8 or report a complete Pyra APG comparison from this snapshot. R15 figures and tables remain unchanged.''')
end('F4','6944 comparable summaries, 1488 table/figure checks and 52 report checks agree. No change in R15 headline values','Independent agreement cannot restore missing original predictions or prove identical publication conditions',['f4/paper_crosswalk.csv','f4/text_checks.csv','f4/r15_recomputed.csv','f4/extended_check.csv'],'PASS','External protocol comparability undetermined','preserve formal tables and state limitations')

