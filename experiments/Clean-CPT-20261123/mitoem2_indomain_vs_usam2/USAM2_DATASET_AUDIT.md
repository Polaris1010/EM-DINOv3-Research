# μSAM2 `hvit_s_em_mito` 监督数据核查

已核对本地 `BASELINE_AUDIT.md`、官方 `micro-sam` 源码 `63f3de0615b59db0bf1c28c6bf5d392e260afda6` 的 `train_em_mito.py`、`generalist_loader.py` 和模型注册表。模型名对应 EM 线粒体专用 Hiera-S。入口将 `dataset_choice` 固定为 `em_mito`，该加载器登记了 **23 个监督数据分支**。公开证据支持下面的配方清单。发布权重没有公开逐样本训练账本，分支覆盖、采集重叠和逐像素重叠分别记录。 [官方训练入口](https://github.com/computational-cell-analytics/micro-sam/blob/63f3de0615b59db0bf1c28c6bf5d392e260afda6/finetuning/v2/generalist/em_organelles/train_em_mito.py) · [官方加载器](https://github.com/computational-cell-analytics/micro-sam/blob/63f3de0615b59db0bf1c28c6bf5d392e260afda6/micro_sam/v2/datasets/generalist_loader.py) · [模型注册表](https://computational-cell-analytics.github.io/micro-sam/micro_sam/v2/util.html)

## 源码确认的 23 个分支

“未核实”表示公开源码未提供可与目标 benchmark 逐采集关联的完整索引。相同组织、物种或技术不算重叠。

| 分支 | 数据来源和模态 | MB-1 七组 | MitoEM 2.0 | CEM-MitoLab |
|---|---|---|---|---|
| `mitolab` | CEM-MitoLab，2D EM 图块，按来源组分训练和验证 | 逐图交集未核实 | 明确从 CEM 分支排除了 Wei H/R、Jurkat、Macrophage 同名源组 | **直接使用**同一标签资产。使用非空图块，并剔除源码列出的来源组 |
| `densecell_mito` | DenseCell 人血小板，3D SBF-SEM | 未见匹配采集 ID | 未见匹配采集 ID | 未核实 |
| `lucchi` | Lucchi 小鼠海马，3D FIB-SEM | **直接重叠 Lucchi++**。MB-1 的 `lucchi_pp` 是加载器标注的 Lucchi train volume。源码使用前 140 层作为监督训练，其余作为验证 | 未见匹配采集 ID | 未核实 |
| `microns_pinky_mito` | MICrONS Pinky 拼接卷 `vol19–vol34`，小鼠视觉皮层，3D ssTEM | 未见匹配采集 ID | 未见匹配采集 ID | 未核实 |
| `mitoem` | Wei 2020 Human/Rat 皮层，3D ssTEM | 未见匹配采集 ID | ME2-Pyra 来自旧 MitoEM-H 体系。源码使用 MitoEM 原始 train 卷的 ROI。与 Pyra 官方测试 ROI 的逐体素交集未核实 | 原始 Wei H/R 源在 CEM-MitoLab 中有条目，在 `mitolab` 分支被排除 |
| `mitoemv2` | Beta、Jurkat、Macro、Podo、Sperm、Stem，3D FIB-SEM 或 SBF-SEM | 未见匹配采集 ID | **直接使用六个官方 train 划分**；Beta、Macro、Podo、Sperm、Stem 使用各自 val，Jurkat 从 train 尾段做 val。该分支没有 Pyra 或 test | Jurkat 和 Macro 出现在 CEM 源组排除表，精确图块交集待查 |
| `mitoemv2_mossy` | Han24 小鼠小脑苔藓纤维，3D ssSEM | 未见匹配采集 ID | **直接使用** `neg0`、`pos0` 训练，`pos2` 验证。我们的测试是 `neg1`、`pos1`，该分支未列入这两卷 | 未核实 |
| `probtem` | ProbTEM 小鼠骨骼肌，2D TEM | 与 TEM-100 和 Glycolytic muscle 的精确采集、图像交集待查 | 未见匹配采集 ID | 未核实 |
| `uro_cell` | UroCell 小鼠膀胱，3D FIB-SEM | 未见匹配采集 ID | 未见匹配采集 ID | 未核实 |
| `vnc` | 果蝇腹神经索，ssTEM 体数据以单层读入 | 与 Fly brain 共有物种。源码的腹神经索来源未显示同采集 | 未见匹配采集 ID | 未核实 |
| `mitoverse_xiao18` | MitoVerse Xiao 2018 小鼠听觉皮层，3D ssSEM | 未见匹配采集 ID | 未见匹配采集 ID | 未核实 |
| `mitoverse_haberl18` | MitoVerse Haberl 2018 CDeep3M 小鼠脑，3D SBF-SEM | 未见匹配采集 ID | 未见匹配采集 ID | 未核实 |
| `mitoverse_microns1` | MitoVerse MICrONS phase 1 小鼠视觉皮层，3D ssTEM | 未见匹配采集 ID | 未见匹配采集 ID | 未核实 |
| `cellmap_mito` | CellMap 线粒体标注裁块，3D FIB-SEM，按采集卷划分 | 训练侧 `index.json` 待查 | Podo 同属 CellMap 来源。与 Podo 或其他 OpenOrganelle 测试采集的交集须核对训练侧 `index.json` | 源采集和裁块交集待查 |
| `human_organoids_mito` | 患者来源结直肠癌类器官，3D FIB-SEM | 未见匹配采集 ID | 未见匹配采集 ID | 未核实 |
| `asem_mito` | ASEM 培养细胞，3D FIB-SEM。训练用 46、58 和小卷 2E | 训练卷与 MB-1 HeLa 的采集 ID 待核 | 未见匹配采集 ID | 未核实 |
| `brain_pfibsem_mito` | 小鼠脑，3D PFIB-SEM，参考和噪声配对 | 未见匹配采集 ID | 未见匹配采集 ID | 未核实 |
| `snemi_mito` | SNEMI3D 小鼠新皮层，3D ssSEM | 未见匹配采集 ID | 未见匹配采集 ID | 未核实 |
| `u2os_fibsem_mito` | U2-OS 细胞的 2D FIB-SEM 切片 | 未见匹配采集 ID | 未见匹配采集 ID | 未核实 |
| `hela_stard3_mito` | HeLa STARD3 对照和干预体积，3D FIB-SEM | 与 MB-1 HeLa 共享细胞系，未证实同采集 | 未见匹配采集 ID | 未核实 |
| `parlakgul_fasting_liver_mito` | Parlakgul 禁食小鼠肝脏，3D FIB-SEM | 未见匹配采集 ID | 未见匹配采集 ID | CEM 分支剔除了两个 Parlakgul2020 视频组；与此 3D 卷的采集关联待查 |
| `aive_mito` | AIVE 细胞和肌肉组织，3D FIB-SEM | 与 Glycolytic muscle 的采集 ID 待核 | 未见匹配采集 ID | 未核实 |
| `mito_segem` | MitoSegEM 小鼠睾丸及脑干，3D SBF-SEM（EMPIAR-12535） | 未见匹配采集 ID | **与 ME2-Stem 共享 Jiang 2025 脑干来源。** 训练脑干裁块与 `jiang25_vol0` 的坐标交集待查 | CEM 中名为 `segem2015` 的组已排除，无法仅按名称确认与 MitoSegEM 等同 |

## 适用的对照结论

- **MB-1** 已确认 Lucchi++ 直接训练暴露。C. elegans、Fly brain、Glycolytic muscle、HeLa、Salivary gland 和 TEM-100 未确认直接暴露，仍需完整采集索引。 [官方 MB-1](https://www.ebi.ac.uk/empiar/EMPIAR-10982/)
- **ME2** 已确认在官方 train/val 上做过监督适配，并且有大量额外来源。官方 ME2 test 没有作为同名 `test` 传给上述 ME2 加载器。MitoSegEM 的脑干来源与 ME2-Stem 同为 Jiang 2025，而 CellMap 衍生裁块、MitoSegEM 脑干裁块和旧 MitoEM-H ROI 的精确暴露范围仍待坐标清单。 [ME2 来源与划分](https://doi.org/10.1038/s41597-026-07731-0) · [MitoSegEM 发布](https://www.ebi.ac.uk/empiar/EMPIAR-12535/)
- **同域适配实验**只回答 Clean-C0 的两个冻结头获得本地 ME2 train 标注后，固定测试卷上的指标变化。μSAM2 使用的标签集、初始化、模型结构、训练预算和参数选择数据均有差别。
