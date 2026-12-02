# 第六轮训练入口与冻结边界

状态：三任务五角色数据已生成并通过读取/分组检查；seed 0、50-epoch 的全部 24 个模型训练已完成（各任务 8 个，失败 0 个），24 份 summary 与 24 份 best_model 均已核对。代表模型的最佳验证指标：SEG UD-Mamba Dice 0.9593（epoch 39），DEN Restormer PSNR 37.3312 dB（epoch 46），SR nnUNet PSNR 32.0908 dB（epoch 50）。这均是**模型验证指标，不是风险筛选或终点收益**。训练固定计划与运行状态分别在 `round6结果/training_sweep_seed0_plan.json`、`round6结果/training_sweep_seed0_status.json`，逐模型日志在 `round6结果/logs/`。现已启动仅使用 validation 的 uncertainty × aggregation 全组合平扫，详见 `round6_uncertainty_aggregation_sweep_protocol_2026-09-28.md` 与 `round6结果/uq_sweep/uq_sweep_status.json`。**本轮尚未执行任务风险断点、终点 adapter 或锁定测试。**

## 五角色与独立组

固定文件为 `data/splits/round6/<task>/five_role_seed6.json` 和对应 `role_manifest_seed6.csv`。只有 `train`、`val` 可进入模型拟合与选择。`task_risk_checkpoint`、`endpoint_calibration`、`locked_test` 在训练阶段不读取。

| 任务 | 独立组定义 | train | val | task-risk | endpoint-calibration | locked-test |
|---|---|---:|---:|---:|---:|---:|
| SEG / BBBC039 | plate + well/site 的完整 FOV | 80 | 20 | 20 | 30 | 50 |
| DEN / FMD | 相同配置/显微方式下的 FOV；BPAE B/G/R 同编号保守合组 | 48 | 12 | 12 | 18 | 30 |
| SR / BioSR | 结构类别 + Cell ID；同一细胞两个信号级别同组 | 91 | 23 | 22 | 34 | 58 |

SEG 数字为图像数；DEN/SR 数字为独立组数，样本数分别是 400 与 456。共同设计约为 40/10/10/15/25，使终点校准少于锁定测试。SEG 官方 50 张 test 图原样保持为 locked-test。SR 使用 CCPs、F-actin、Microtubules、ER；`F-actin_Nonlinear` 不并入这一轮主队列。SR 训练可混合四种结构，但线状和点状终点须分别评价。

## 训练入口的实际修改

- 原 `scripts/train_baseline_{segmentation,denoising,super_resolution}_models.py` 的默认路径改为第六轮数据/划分，输出改到 `round6结果/training/`，按模型、种子、学习率等命名，避免覆盖旧实验。
- `datasets/processed_datasets.py` 支持完整视野的确定性验证切片，替代验证时只看中心 256×256 的做法。训练切片只在已分配的训练父视野内部随机产生；验证切片覆盖整张图，不跨角色共享。
- SR 合并索引为 `data/splits/round6/super_resolution/combined_sample_index.csv`，引用原处理数组，不复制原始图像。
- 每个训练输出含 `best_model.pt`、`summary.json`。模型选择仅以本轮 `val` 表现进行；后续 uncertainty-source × aggregation 仍须单独在 `val` 选择，不能用 task-risk checkpoint 反复优化。

## 解释边界

- FMD 的跨通道同场景关系采用保守合组，仍缺完整物理采集 provenance；不把 400 张当作 400 个独立视野。
- BBBC039、FMD、BioSR 均曾用于前几轮探索。因此第六轮 locked-test 仅对**第六轮新训练与规则冻结**而言不参与拟合，不能称为此前从未见过的外部盲测。
- DEN 终点校准仅 18 个独立场景组，不足以逐细域自由拟合；必须使用低自由度/收缩/回退。
- SR 的 ER 是按信号级别匹配的 raw/GT 配对，其他三个结构使用 single GT；分结构验证不可以被总体 PSNR 隐藏。
- 论文低光子范围仍需明确：BBBC039 官方未定义为 photon-limited，本轮并未人为加噪。
