from summarize import *
def read(fn):
 with open(fn+'.csv',encoding='utf8') as f:return list(csv.DictReader(f))
def lookup(fn):return {(r['scope'],r['view']):r for r in read(fn)}
a=lookup('by_case')
b=lookup('failure_means')
def f(r,cols,num=2):return [f'{float(r[x]):+.{num}f}' for x in cols.split()]
def tab(t,h,rs):
 return '## '+t+'\n\n| '+' | '.join(h.split())+' |\n|'+':---|'+'---:|'*(len(h.split())-1)+'\n'+''.join('| '+' | '.join(row)+' |\n' for row in rs)+'\n'
text=Path('method.md').read_text(encoding='utf8')
text+=tab('两库分数差与四项贡献，单位 pp','库 协议 H-PQ IB-PQ ΔPQ TP项 SQ项 零重叠FP项 有重叠FP项 去全部背景后ΔPQ',[[k,v,format(float(a[k,v]['H']),'.4f'),format(float(a[k,v]['IB']),'.4f')]+f(a[k,v],'delta_pp tp_pp sq_pp bg_pp overlap_fp_pp remove_all_bg_delta_pp') for k in ['ME2-10','MB-1'] for v in vws])
text+=tab('MB-1 原始分数及变化，H → IB','卷名 GT V0 C2b V15',[[k,str(int(float(a[k,'V0']['GT'])))]+[f"{float(a[k,v]['H']):.4f} → {float(a[k,v]['IB']):.4f} ({float(a[k,v]['delta_pp']):+.2f} pp)" for v in vws] for k in mkeys])
text+=tab('预测和匹配变化，三种子均值','卷 口径 ΔTP Δ背景FP Δ重叠FP Δ完全漏检 Lost Gained',[[k,v]+f(a[k,v],'delta_TP delta_bgFP delta_other delta_miss',1)+[f'{float(b[k,v][c]):.1f}' for c in ('Lost','Gained')] for k in mkeys for v in vws])
text+=tab('互斥 FP 和 FN 诊断计数变化，三种子均值','卷 口径 背景FP 弱重叠FP 附加FP 同GT碎片候选FP 其他FP 完全漏检 拆分FN 合并FN 混合FN 其他FN',[[k,v]+f(b[k,v],'fp_background fp_weak_overlap fp_satellite fp_cofragment fp_single fn_miss fn_split fn_merge fn_both fn_other',1) for k in mkeys for v in vws])
text+=tab('MB-1 各类 FP 对卷均分差的算术贡献，单位 pp','协议 背景 弱重叠 已匹配GT附加预测 未匹配GT碎片候选 其他',[[v]+f(b['MB-1',v],'fp_background_pp fp_weak_overlap_pp fp_satellite_pp fp_cofragment_pp fp_single_pp',3) for v in vws])
text+=tab('ME2-10 逐卷分数差，单位 pp','卷名 V0 C2b V15',[[k]+[f(a[k,v],'delta_pp')[0] for v in vws] for k in ekeys])
text+=Path('findings.md').read_text(encoding='utf8')
Path('REPORT.md').write_text(text,encoding='utf8')
