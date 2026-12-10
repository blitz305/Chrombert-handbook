# ChromBERT Engineering Handbook

本手册汇总围绕 ChromBERT 染色质调控基础模型开展的架构剖析、统一评测方法、性能优化实验、故障排障记录与工程规范，提供可直接复用的命令、源码定位与实测证据，支撑模型训练、微调、推理与轻量化迭代。手册同步收录已验证有效的改进与未达预期的尝试，明确记录方案取舍依据与适用边界。

当前参考基线为 Cistrome-Human-6K（hg38 / 1 kb，8 层 8 头，`d_model=768`，`d_ff=3072`，6,391 条轨道；上游固定提交 `1058900`，Benchmark 提交 `5bd890b`，单卡 `NVIDIA A100-PCIE-40GB`）。五项下游任务的端到端性能与资源总表见[统一 Benchmark 评测体系](./benchmark.md#1-原版基线总览)。

## 目录

### Part 1. 环境与快速上手

- [onboarding](./onboarding.md) - 容器环境规格、`$BENCHMARK_WORKSPACE` 目录契约、常用命令速查与实验运行规范

### Part 2. 模型架构与统一评测

- [architecture](./architecture.md) - Cistrome-Human-6K 输入表征、张量维度流、核心模块源码索引与 `variants.py` 运行时注入机制
- [benchmark](./benchmark.md) - 五任务原版基线总览、端到端计时/显存/Profiler 测量口径与数据防泄漏划分审计

### Part 3. 性能分析与优化实验

- [experiments/](./experiments/README.md) - 算子优化与消融实验索引及状态约定
  - [EXP-001](./experiments/EXP-001-gelu-builtin.md) - **编码器 FFN 内置 tanh GELU 替换**：消除 9-kernel 逐元素读写与 `torch.pow(x, 3)` 隐式 FP32 升精度，BF16 训练提速 29.7%–34.1%、峰值显存减半

### Part 4. 排障与失败复盘

- [postmortems/](./postmortems/README.md) - 训练失活与故障诊断档案及实验前检查清单
  - [PM-001](./postmortems/PM-001-gep-header-dead-relu.md) - **GEP 从头微调预测头 `Conv2d+ReLU` 失活**：定位 `GeneralHeader` 单通道卷积全负输出触发 dead ReLU 坍缩的逐层复跑、梯度与参数互换证据

### Part 5. 工程决策与演进路线

- [decisions/](./decisions/README.md) - 关键工程不变量、技术选型权衡与重审触发条件
  - [ADR-001](./decisions/ADR-001-runtime-patch-over-fork.md) - **上游源码零修改与运行时变体注入**：通过 `ExitStack + patch` 隔离实验变体与上游参考实现
- [roadmap](./roadmap.md) - ChromBERT-Lite 接入、GEP 失活修复、大 batch 推理、多窗口合批与架构消融计划

### Part 6. 贡献与校验

- [contributing/](./contributing/README.md) - 文件命名、元数据约定、证据分级标准、安全脱敏规则及实验/复盘/决策模板

## 按任务速查

| 下游任务 | 任务定义与防泄漏审计 | 相关实验（EXP） | 已知问题与复盘（PM） | 相关决策（ADR） |
| --- | --- | --- | --- | --- |
| **GEP** | [benchmark §4.1](./benchmark.md#41-gep--成纤维细胞到成肌细胞的表达变化) | [EXP-001](./experiments/EXP-001-gelu-builtin.md) | [PM-001](./postmortems/PM-001-gep-header-dead-relu.md)（预测头坍缩） | [ADR-001](./decisions/ADR-001-runtime-patch-over-fork.md) |
| **EZH2** | [benchmark §4.2](./benchmark.md#42-ezh2--ezh2-结合位点的-h3k27me3-分类) | [EXP-001](./experiments/EXP-001-gelu-builtin.md) | — | [ADR-001](./decisions/ADR-001-runtime-patch-over-fork.md) |
| **Cistrome** | [benchmark §4.3](./benchmark.md#43-cistrome--maz--k562-结合信号补全) | [EXP-001](./experiments/EXP-001-gelu-builtin.md) | — | [ADR-001](./decisions/ADR-001-runtime-patch-over-fork.md) |
| **eQTL** | [benchmark §4.4](./benchmark.md#44-eqtl--肺组织变异分类) | [EXP-001](./experiments/EXP-001-gelu-builtin.md) | — | [ADR-001](./decisions/ADR-001-runtime-patch-over-fork.md) |
| **STARR-seq** | [benchmark §4.5](./benchmark.md#45-starr-seq--ep300crebbp-扰动调控活性预测) | [EXP-001](./experiments/EXP-001-gelu-builtin.md) | — | [ADR-001](./decisions/ADR-001-runtime-patch-over-fork.md) |

> 本地多条件检索示例：`python3 scripts/search_handbook.py --task gep --status open` 或 `python3 scripts/search_handbook.py 显存 总体方差`

## 近期更新

- 2026-11-23：完成五项下游任务统一 Benchmark 接入与防泄漏划分审计、内置 GELU 对照（[EXP-001](./experiments/EXP-001-gelu-builtin.md)）与 GEP 预测头失活定位（[PM-001](./postmortems/PM-001-gep-header-dead-relu.md)）。

## 参与贡献

欢迎通过 Issue 或 Pull Request 补充新的实验台账、故障复盘、模型架构解读或纠正既有错漏。编写规范、模板及提交前校验命令（`python3 scripts/check_handbook.py`）见[协作规范与记录模板](./contributing/README.md)。
