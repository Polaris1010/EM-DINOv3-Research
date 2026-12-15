import csv,statistics as st
from pathlib import Path
D=Path(__file__).resolve().parent
def rows(n):return list(csv.DictReader((D/(n+'.csv')).open(encoding='utf-8-sig')))
def write(n,s):
 print(s[:480])
 (D/(n+'.md')).write_text(s+'\n',encoding='utf8')
def avg(a,k):return st.mean(float(r[k]) for r in a if r[k]!='')
a=rows('05_FEATURE_DIAGNOSTICS')
assert len(a)==2016
for name,conds in [('POLARITY_FEATURE_ANALYSIS',['original','invert','contrast','bright']),('SCALE_FEATURE_ANALYSIS',['original','scale75','interp75','scale50','interp50']),('RAWSKIP_INTERVENTION',['original','raw_zero','raw_invert','raw_contrast','raw_highpass'])]:
 text='# '+name+'\n\n14 个训练或验证卷各一个 256 像素窗口，按卷等权。固定 Wave 1 Head D。各层使用相同的完整解码器 Dice。仅对有效区评分。\n\n|骨干|干预|层|余弦|关系变化|Dice|概率变化|\n|---|---|---|---|---|---|---|\n'
 for model in ['P0','Clean-C0_100k','Clean-C1_100k']:
    for c in conds:
        for layer in ['5','11','17','23']:
            b=[r for r in a if r['model']==model and r['condition']==c and r['layer']==layer]
            assert len(b)==14
            text+=f'|{model}|{c}|{layer}|'+''.join(f'{avg(b,k):.5f}|' for k in ('cosine','relation_shift','dice','prob_shift'))+'\n'
 write('05_'+name,text)
write('05_FEATURE_DIAGNOSTICS','''# 冻结特征诊断
每卷取中间切片上按行扫描的中位前景坐标附近裁块。结果只描述这些选定窗口。模型之间使用相同空间位置。特征余弦与关系变化涵盖全窗，实例对使用有效 patch 众数。缺少可比对时留空。尺度组保持视野不变，在特征网格上插值回原尺寸。interp 对照先将图像缩小再恢复。所有非 raw 干预仅改变编码器输入，raw 干预仅改变解码器灰度支路。见三个 05 分表。不得由局部干预推断重新训练删除跳连后的净收益。''')
b=rows('04_2D_3D_FLOW_CONFLICT')
write('04_2D_3D_FLOW_CONFLICT',f"""# 二维与三维方向初筛
当前快照 {len(b)} 个训练实例。每个面内四连通截面单独扩散。排除二维或投影范数不超过 1e-5 的方向。三维投影近零比例单列。各实例等权平均余弦 {avg(b,'cos'):.4f}，超过 90° 比例 {avg(b,'gt90'):.4%}。有效像素加权超过 90° 比例 {sum(int(r['n'])*float(r['gt90']) for r in b)/sum(int(r['n']) for r in b):.4%}。样本按 ID 筛选，未覆盖全部形态，不能推断共享梯度必然有害。""")
a=rows('03_GT_FLOW_ORACLE')
b=[r for r in a if '#' in r['volume'] and r['method']=='F0']
write('03_GT_FLOW_ORACLE',f"""# GT 重建首轮诊断
当前 {len(b)} 个真实独立裁出的完整连通实例，F0 平均 PQ3D {avg(b,'PQ3D'):.4f}。单实例裁剪无法检验相邻实例粘连。每卷最多取 4 个不触边、至少 500 体素、外接盒不超过 13 万体素的实例。Han 掩膜边缘仍须核对。只作可行性检查。

中心取离物理坐标中位点最近的前景体素。面邻接扩散权重与间距平方成反比，迭代 2 倍盒边长之和。物理梯度归一化，步长为最小间距的 0.65 倍，除以逐轴间距后做三线性欧拉追踪。最大位移低于 0.001 体素或耗尽同样步数即停止。终点按 26 邻接聚类。F1 为逐实例 EDT 的 h-maxima 盆地近似，F2 为六邻接亲和，F3 为接触及外边界内核分水岭。

合成环 F0 PQ3D 为 0.6559。停滞点被误判为新中心，故暂停以此追踪器训练。noise 为 0.05 高斯方向扰动，missing 为独立随机 5% 置零，boundary 为边界 5% 置零。尚需连续遮挡和真实接触群测试。""")
