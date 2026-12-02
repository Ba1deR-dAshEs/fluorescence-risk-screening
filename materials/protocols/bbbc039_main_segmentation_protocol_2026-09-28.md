# BBBC039 作为正式 SEG 主数据的准备与锁定协议

状态：只准备原始数据、完整视野预处理与五角色清单；**没有训练、选择风险、任务断点测试或终点测试**。

## 数据身份与取代关系

- 正式 SEG 主数据改为 [BBBC039v1](https://bbbc.broadinstitute.org/BBBC039)：200 张 U2OS Hoechst 荧光核图，每张 520×696、16-bit TIFF；官方说明约 23,000 个手工标注细胞核。每张图是一个视野、一个化合物；元数据提供 plate ID 和官方 training/validation/test 名单。
- BBBC038 不删除，保留在原路径作为历史分析与探索材料。BBBC039 与 BBBC038 有少量图像重叠，**不能把二者直接合并为训练/外部测试而声称独立**；若以后使用 BBBC038 作外部域，需逐图去重。
- BBBC039 是荧光显微镜数据，但官方并未将其定义为 photon-limited 数据。主论文若用它证明低光子条件，须另有低光子采集或预注册的噪声压力实验支撑；本准备步骤未人工加噪。

## 预处理与独立单元

源文件固定在 `data/raw/bbbc039/{images,masks,metadata}.zip`，保留原始 16-bit 图像。模型输入为**完整视野**，每图按 1 与 99.8 百分位线性归一到 [0,1]；不在准备阶段中心裁剪。PNG 掩码的颜色 1/2/3 不是实例 ID。按[数据作者提供的解码示例](https://gist.github.com/jccaicedo/15e811722fca51e3ae90e8b43057f075)，对首通道每种非零颜色分别做 8-连通域标记，得到逐核实例矩阵；同时输出二值前景。实例数为质量检查而非终点测试结果。

独立划分单位是 `(plate_id, well, site)` 对应的完整视野；不要把同一图像的裁块分到不同角色。plate ID 用于平衡划分和后续分域报告，**不是宣称不同 plate 一定是完全独立实验域**。如果训练期产生裁块，先锁定其父视野角色，再仅在对应角色内裁块。

## 五角色与冻结边界

保留官方 50 张 `test.txt` **原样为 locked_test**。只在官方 training 的 100 张中，按 plate 近似均衡分出 80 张模型训练与 20 张模型验证；只在官方 validation 的 50 张中，按 plate 近似均衡分出 20 张任务风险断点与 30 张终点校准。固定种子 0，数量如下：

| 角色 | 张数 | 允许用途 |
|---|---:|---|
| model_train | 80 | 训练模型；其派生裁块仅用于训练 |
| model_validation | 20 | 选择模型 × uncertainty × aggregation，冻结任务风险；不学习终点 adapter |
| task_risk_checkpoint | 20 | 冻结风险后的第一次 selective decision，仅检查任务误差及排序；不再搜索组合 |
| endpoint_calibration | 30 | 用固定预测、冻结风险、域 ID、observable 与端点误差标签拟合低自由度 adapter/回退 |
| locked_test | 50 | 方法全部冻结后仅运行一次第二次 endpoint decision；不反馈调参 |

这是在现有 200 张数据上的可执行划分，**并不等于每个 plate、每种罕见表型都有足够样本**。准备检查显示：训练、模型验证、任务断点、终点校准、锁定测试分别覆盖 20、17、14、18、18 个 plate；30 张终点校准图横跨 18 个 plate，**绝不能逐 plate 拟合自由参数**。`plate_id` 可以作为可追溯分组和域差异描述；若 adapter 需要 `domain_id`，须预先定义更粗的域或采用强收缩/全局回退，并仅在校准资料上拟合。模型训练实际仅 80 张，需在模型验证集上评估方差和过拟合。若主要实例漏检终点或域内样本不足，应在打开 locked_test 之前补独立数据或缩小结论，不得看测试结果后重新划分。

## 复现产物与检查

生成脚本：`analysis/dataset_prep/prepare_bbbc039_five_roles.py`。产物：`data/processed/segmentation/bbbc039_v1/` 全视野输入、二值前景与实例标签；`data/metadata/segmentation/bbbc039_v1/five_role_manifest_seed0.csv` 包含官方来源角色、plate、well/site、五角色、原始成员哈希与实例数；`preparation_summary.json` 包含三个原始 ZIP 的 SHA-256、角色计数和锁定测试未变检查。实际解码总计 23,615 个实例；有 3 张零实例图，分别落在训练、模型验证和终点校准，均保留并在后续指标计算时显式处理空真值。无效 archive、图像/掩码 ID 不一致、非预期尺寸或 dtype、角色计数错误时脚本直接失败。

下一步是**先检查三任务数据角色与端点测量的可评价性，再运行新训练**；本文件不授权提前查看 locked_test 的模型或端点结果。
