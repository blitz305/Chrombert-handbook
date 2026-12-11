# ChromBERT Engineering Handbook

本手册汇总围绕 ChromBERT 染色质调控基础模型开展的架构剖析、统一评测方法、性能优化实验、故障排障记录与工程规范，为模型训练、微调、推理与轻量化迭代提供可复现的工程参考。除已验证有效的改进外，手册同样留存失败尝试与边界案例，明确记录关键技术取舍及适用条件。

当前参考基线为人类 hg38 1 kb 分辨率的 6K 轨道预训练模型（8 层 Transformer，6,391 条染色质调控轨道），五项下游任务的原版基准耗时、显存与质量指标统一在单卡 A100 上完成评测，汇总于[统一 Benchmark 评测体系](./benchmark.md#1-原版基线总览)。

## 目录

### Part 1. 环境与快速上手

- [onboarding](./onboarding.md) - 实验容器环境、共享工作区约定、常用命令与模型改造上手流程

### Part 2. 模型架构与统一评测

- [architecture](./architecture.md) - 模型输入表征、张量维度流向、核心源码定位与运行时变体注入机制
- [benchmark](./benchmark.md) - 五项下游任务的原版基线、参数总表、防泄漏审计与 Profiler 剖析指南

### Part 3. 性能分析与优化实验

- [experiments/](./experiments/README.md) - 算子优化与消融实验索引及状态约定
  - [EXP-001](./experiments/EXP-001-gelu-builtin.md) - **编码器 FFN 内置 GELU 替换**：消除手写公式的多步逐元素读写与隐式 FP32 升精度，BF16 训练提速约 30%、峰值显存减半
  - [EXP-002](./experiments/EXP-002-layernorm-builtin.md) - **内置 LayerNorm 单因素替换**，五项任务提速，eQTL AUROC 下降 7.52 个百分点

### Part 4. 排障与失败复盘

- [postmortems/](./postmortems/README.md) - 训练失活与故障诊断档案及实验前检查清单
  - [PM-001](./postmortems/PM-001-gep-header-dead-relu.md) - **GEP 从头微调预测头失活**：定位单通道卷积输出全负触发 ReLU 死亡坍缩的逐层诊断与参数互换证据

### Part 5. 工程决策与演进路线

- [decisions/](./decisions/README.md) - 关键工程不变量、技术选型权衡与重审触发条件
  - [ADR-001](./decisions/ADR-001-runtime-patch-over-fork.md) - **上游源码零修改与运行时注入**：在保持官方代码库洁净的前提下隔离实验变体与参考基线
- [roadmap](./roadmap.md) - 轻量化模型接入、预测头失活修复、高吞吐推理与架构消融计划

### Part 6. 贡献与校验

- [contributing/](./contributing/README.md) - 文档分层写作规范、命名与元数据约定、脱敏规则及记录模板

## 按任务速查

| 下游任务 | 任务定义与防泄漏审计 | 相关实验（EXP） | 已知问题与复盘（PM） | 相关决策（ADR） |
| --- | --- | --- | --- | --- |
| **GEP** | [benchmark §4.1](./benchmark.md#41-gep--成纤维细胞到成肌细胞的表达变化) | [EXP-001](./experiments/EXP-001-gelu-builtin.md) · [EXP-002](./experiments/EXP-002-layernorm-builtin.md) | [PM-001](./postmortems/PM-001-gep-header-dead-relu.md)（预测头坍缩） | [ADR-001](./decisions/ADR-001-runtime-patch-over-fork.md) |
| **EZH2** | [benchmark §4.2](./benchmark.md#42-ezh2--ezh2-结合位点的-h3k27me3-分类) | [EXP-001](./experiments/EXP-001-gelu-builtin.md) · [EXP-002](./experiments/EXP-002-layernorm-builtin.md) | — | [ADR-001](./decisions/ADR-001-runtime-patch-over-fork.md) |
| **Cistrome** | [benchmark §4.3](./benchmark.md#43-cistrome--maz--k562-结合信号补全) | [EXP-001](./experiments/EXP-001-gelu-builtin.md) · [EXP-002](./experiments/EXP-002-layernorm-builtin.md) | — | [ADR-001](./decisions/ADR-001-runtime-patch-over-fork.md) |
| **eQTL** | [benchmark §4.4](./benchmark.md#44-eqtl--肺组织变异分类) | [EXP-001](./experiments/EXP-001-gelu-builtin.md) · [EXP-002](./experiments/EXP-002-layernorm-builtin.md) | — | [ADR-001](./decisions/ADR-001-runtime-patch-over-fork.md) |
| **STARR-seq** | [benchmark §4.5](./benchmark.md#45-starr-seq--ep300crebbp-扰动调控活性预测) | [EXP-001](./experiments/EXP-001-gelu-builtin.md) · [EXP-002](./experiments/EXP-002-layernorm-builtin.md) | — | [ADR-001](./decisions/ADR-001-runtime-patch-over-fork.md) |

> 本地多条件检索示例：`python3 scripts/search_handbook.py --task gep --status open` 或 `python3 scripts/search_handbook.py 显存 总体方差`

## 近期更新

- 2026-11-23：完成五项下游任务统一 Benchmark 接入与防泄漏划分审计、内置 GELU 对照（[EXP-001](./experiments/EXP-001-gelu-builtin.md)）与 GEP 预测头失活定位（[PM-001](./postmortems/PM-001-gep-header-dead-relu.md)）。

## 参与贡献

欢迎通过 Issue 或 Pull Request 补充新的实验台账、故障复盘、模型架构解读或纠正既有错漏。编写规范、模板及提交前校验命令（`python3 scripts/check_handbook.py`）见[协作规范与记录模板](./contributing/README.md)。
