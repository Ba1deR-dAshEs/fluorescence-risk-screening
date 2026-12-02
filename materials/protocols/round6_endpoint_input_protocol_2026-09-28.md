# 第六轮终点适配输入准备协议

2026-09-28：用户确认沿用 validation 选出的三组风险，不用 checkpoint 最优对照替换。原冻结文件 `round6结果/task_risk_checkpoint_sweep/validation_frozen_selection.json`保持不变。

## 当前执行边界

1. 复核模型权重、不确定性/风险定义、五角色清单与原冻结哈希。
2. 以五角色 manifest 建立统一样本入口，按独立组保留风险和图像来源；训练及未运行 locked-test 的数值留空，不把未知值记成零。
3. 仅在 endpoint-calibration 内固定三折按域分层交叉验证。同FOV/Cell的通道、重复帧或信号级别不能跨折；划分只读取标识与成员数量，不读取风险、任务误差、终点标签。
4. 运行三个冻结模型的 calibration 完整视野预测及当前定义的风险。沿用 val/checkpoint 的256重叠切片拼接、identity确定性输出；不重新训练，不用TTA平均结果代替固定预测。
5. 原 validation、checkpoint 主配对数据只链接已有缓存，不重新执行、不改变角色。calibration 数据可以学习后续adapter；val/checkpoint 不加入adapter拟合。
6. locked-test只读取已固定的ID清单，不加载图像或标签，也不产生预测。保持一次最终报告边界。

## 本步骤没有做的事情

没有提取终点误差、选择observable、训练学习机制、调阈值、选择adapter或运行最终测试。`endpoint_status=not_measured`是明确的未完成状态，不是正常零误差。统一表中记录的 task_error 仍为SEG的1−Dice或DEN/SR的L1，不是 endpoint_error。

下一步在独立的测量规则协议中处理：SEG实例计数与完整目标漏检；DEN预测时可用ROI和固定强信号规则与评价参考区域的区别；SR线状结构与点状CCPs分开的可评价条件。旧代码仅用于参考，不能混入第六轮的新预测和标签。

校准集独立组数为30/18/34；DEN每域仅3组，不能因此自由拟合每域高参数模型。SEG许多plate也只有1–2个校准FOV。后续须保留共享低自由度学习、层级收缩、域不可估计标记与frozen-risk回退，不保证每域改善。

## 文件

`round6结果/endpoint_stage/endpoint_input_plan.json`冻结入口与划分；`calibration_inner_fold_assignments.csv`是三折成员；`unified_sample_master.csv`是五角色主表；`calibration_predictions/`和`calibration_metrics/`是新运行的输入；`independent_input_audit.json`是独立复算审计。
