# 第六轮：validation 冻结选择后，checkpoint 测试全部对照组合

本协议对应用户明确要求：此处 test 指 `task_risk_checkpoint`，不是最终终点 `locked_test`。先冻结 validation 选择与阈值，再测试全部 24 个模型、560 个组合。未重新训练或修改 uncertainty/risk 定义。

## 冻结规则与配对

在全部三元组合中最大化 validation 的 **约70%接受率下的 Dice/PSNR**，不先选模型。接受的 FOV/Cell 组数按 round(0.7×组数) 取整。成绩差异 ≤1e−9 当作并列，随后比较 nAURC 20–100% 和 Spearman；同模型同聚合、选择指标完全等效的 SEG entropy/prob_var 保留有界 prob_var。

已在 checkpoint 推理前写入 `round6结果/task_risk_checkpoint_sweep/validation_frozen_selection.json`：

- SEG：InstanSeg × prob_var × touching_topk。
- DEN：Restormer × tta_consistency_l1 × topk_mean。
- SR：nnUNet × tta_consistency_l1 × topk_mean。

同时冻结所有 560 个候选的 validation 指标、50/70/90%风险阈值、validation error 的75%分位、23个可用模型各自的 validation 胜出配对，以及定义/权重/划分/表格哈希。DEN NAFNet 的退化模型保留作对照，不作为主配对候选；MC不可用组合保留 n/a。

## 测试边界

- 只加载 checkpoint 的图像/标签：SEG 20张/20 FOV组，DEN 40张/12保守FOV组，SR 44张/22 Cell组。
- train、val、checkpoint、endpoint-calibration、locked-test 的样本和组身份互斥在冻结时检查；同FOV/Cell成员不当作独立重复。
- full-FOV 覆盖切片、identity canonical prediction、TTA和MC设置、不确定性与聚合参数均保持与 validation 相同；risk不改变图像预测。
- 全部组合都是预先列出的对照。结果表标记 `is_frozen_primary`、`is_validation_model_winner`，其他组合不得根据 checkpoint 成绩升级为主方法。
- checkpoint 是本轮内部独立角色，不等同于真实外部数据域，也不等同于终点盲测。

## 两种独立报告

1. **固定覆盖率的回顾性排序评价**：在 checkpoint 按冻结风险方向从低到高排序，报告50/70/90%的Dice/PSNR、任务误差和收益，以及全覆盖Pearson/Spearman、nAURC和分域表现。排序时不使用GT；GT只用于事后计算误差，不改变风险。此覆盖率评价不声称绝对阈值已迁移。
2. **validation绝对阈值直接迁移**：使用各候选已冻结的validation阈值，不从checkpoint重新估计阈值，报告实际接受率、质量、误差、误差降低比例与false confidence。高误差阈值也冻结为validation error q75。无接受样本时误差/质量记为不可评价，而不是0。

主配对额外报告2000次FOV/Cell组级bootstrap的70%覆盖率质量增益及误差降低95%区间（seed 6001）。这仅度量测试采样不确定性，不代替多训练种子稳健性。

## 输出与后续

入口为 `scripts/run_round6_checkpoint_sweep.py`；先执行 `--freeze-only`，再运行 GPU checkpoint sweep。计划与状态在结果文件夹中的 `checkpoint_sweep_plan.json`、`checkpoint_sweep_status.json`。

总对照结果：`all_checkpoint_candidate_summary.csv`；主配对结果：`frozen_primary_checkpoint_results.csv`；逐域主配对：`frozen_primary_checkpoint_domains.csv`；其余模型的validation配对测试：`validation_model_winners_checkpoint_results.csv`。完整预测与图像级/组级表均分类保存。

完成后审计冻结时间先于推理、样本角色、阈值原样迁移、缓存到误差表一致性与全部560个条目。未经用户确认，不进入终点adapter拟合，不运行endpoint-calibration或locked-test，不更新论文。
