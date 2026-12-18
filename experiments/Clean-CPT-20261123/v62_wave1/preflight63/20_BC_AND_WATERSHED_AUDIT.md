# BC 核查

[官方训练器](https://github.com/pliu-ai/MitoEM2.0/blob/main/mitoem2/training/nnunet_trainer.py) 先二值化实例，再调用 seg_to_instance_bd(tsz_h=3)，轮廓与前景重合位置还原为 1。当前 target 同样保留前景并在背景标外圈，另处理 ignore。尚未逐元素对齐 connectomics 的具体版本。bc_fixture.csv 记录五项合成测试。接触双实例产生一个 D0 种子，保留 ID 的独立候选可识别 180 个界面体素。无种子时预测为空。未替换旧标签。

- D0 采用 p>0.5，种子 p>0.8 且 b<0.2，六邻接，能量 b−p。三类 softmax 使此处 b 条件冗余。
- D1 在 D0 后移除小于 128 体素实例。
- D4 按[官方脚本实际入口](https://github.com/pliu-ai/MitoEM2.0/blob/main/mitoem2/postprocessing/bc_watershed.py)复写 p>0.6、p>0.95 且 b<0.5、26 邻接种子最少 20、负前景能量、实例最少 64，再以 skimage 六邻接替代 cc3d 重标。尚未与官方二进制逐体素对照。联合改变不能解释为单一过滤增益。

decode_snapshot.csv 中分位数顺序为 min/P10/P50/P90/P99/max，p_in_out 单独为内外各 P1/P50/P95/P99 的 65535 倍整数。split 和 merge 统计多重非零重叠，fragment_size 为所有预测标签体积分布。
