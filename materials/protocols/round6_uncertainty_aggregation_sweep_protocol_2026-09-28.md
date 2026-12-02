# 第六轮 validation uncertainty × aggregation 全组合平扫

本步骤仅使用已经训练完成的 seed 0 权重和五角色划分中的 `val`。不重训练、不修改风险公式、不运行任务风险断点或终点适配，也不读取其三个保留角色的图像或标签。

## 候选范围

每任务 8 个模型，覆盖当前正式定义文件实现的全部组合；已暂停的 `segmentation_risk_defs_v2.py` 不纳入。

| 任务 | uncertainty 数 | aggregation 数 | 每模型组合 | 总组合 |
|---|---:|---:|---:|---:|
| SEG | 2 | 11 | 22 | 176 |
| DEN | 3 | 4 | 12 | 96 |
| SR | 6 | 6 | 36 | 288 |
| 合计 | | | | 560 |

SEG：entropy、prob_var；聚合为 naive_mean、foreground_mean、topk_mean、boundary_mean、foreground_topk、boundary_topk、mixed_topk_boundary、mixed_pixel_topk_boundary、boosted_boundary_topk、global_boundary_quota_topk、touching_topk。

DEN：tta_variance、tta_consistency_l1、mc_dropout_variance；聚合为 naive_mean、topk_mean、gradient_mean、gradient_topk。

SR：tta_variance、tta_consistency_l1、mc_dropout_variance、tta_hf_consistency_l1、lr_reconstruction_consistency、sr_hybrid_consistency_lr；聚合为 naive_mean、topk_mean、gradient_mean、gradient_topk、edge_mean、edge_topk。gradient 与 edge 若按当前实现产生相同结果仍保留为独立命名候选，后续报告时不能当作两份独立证据。

参数沿用当前定义默认值：top-k 10%、boundary width 3、混合 alpha 0.7、beta 1、boundary quota 0.3、touching distance 2、gradient percentile 75。SR 高频 TTA 的现有 wrapper 漏传 `reference_image` 已补为 `pred`，只是修复函数调用，不改变定义。

## 推理与评价单位

- canonical prediction 始终为 Dropout 关闭时的 identity 单次模型输出；不使用 TTA 或 MC 平均替换图像预测。
- 用 256×256 的确定性覆盖切片推理完整视野，重叠处等权平均。SR/FMD 不把中心裁剪当作整张图。
- TTA 在每个切片内进行、逆变换后拼回原始坐标，拼接后按现有定义计算不确定性。DEN/SR 各 8 个 TTA；MC 8 次，只启用现有 Dropout 模块。SEG 只使用现有概率不确定性，不额外添加 TTA 定义。
- `pred`、`input`、`gt`、不确定性图保存在各模型的 validation cache；SEG 额外保留原实例标签，供后续终点评价使用。本步骤不执行终点检测。
- SEG 共 20 个 validation FOV；DEN 40 张图、12 个保守 FOV 组；SR 46 张图、23 个 Cell 组。首先生成原始图像级表，再在同 FOV/Cell 组内等权平均 risk/error/quality，禁止把切片或同 Cell 信号级别当作独立样本。
- 任务误差：SEG `1-Dice`；DEN/SR L1。质量：SEG Dice；DEN/SR PSNR。每个组合记录 Pearson、Spearman、nAURC 20–100%、50/70/90%覆盖率的误差与质量、域内结果及宏平均域结果。
- 无有效 Dropout 的 MC 组合标记 `n/a`；风险恒定/相关性不可计算的组合标记 `degenerate`。不伪造相关系数，也不把这些组合当作有效排序。
- 平扫仅生成候选结果，**不自动利用后续 checkpoint/test 选最优组合**。平扫完毕后再按 validation 结果进行组合选择与冻结，随后才进入独立任务风险断点。

## 记录与检查

入口 `scripts/run_round6_uq_sweep.py`；冻结运行计划、定义/划分/权重哈希在 `round6结果/uq_sweep/uq_sweep_plan.json`，实时状态在 `uq_sweep_status.json`。缓存可恢复，但哈希不一致时拒绝复用；正式运行与 smoke 输出隔离。

`python3 -m unittest scripts.test_round6_uq_sweep` 验证 70 类任务定义组合的聚合与原函数一致，并验证全视野拼接、TTA 逆坐标与小图 padding。三任务各一个真实 validation 样本的 MPS 冒烟已通过；正式执行需覆盖全部 validation 样本与 24 模型。
