# ChromBERT Engineering Handbook

ChromBERT 是面向染色质调控研究的预训练基础模型，核心提供三类生物学能力：**表征学习**（编码基因组区间、调控因子与细胞语境的统一语义）、**下游功能预测**（支持染色质结合补全、变异功能判定、增强子扰动效应与基因表达变化等任务）以及**调控因子可解释性分析**（通过因子嵌入偏移识别驱动细胞状态转换或位点分化的关键调控因子）。围绕该模型开展的一切算子加速、显存压缩与架构轻量化改造，都必须同时守住**预测精度**与**调控因子可解释性**两道验收底线。

本手册汇总围绕 ChromBERT 开展的架构剖析、模型改造接入、统一评测基准、通用工程方法、性能优化实验与故障复盘，为训练、微调、推理与轻量化迭代提供可复现的工程参考。当前参考基线为人类 hg38 1 kb 分辨率的 6K 轨道预训练模型（8 层 Transformer，6,391 条染色质调控轨道），五项标准下游任务的原版基线汇总于[统一 Benchmark 评测体系](./benchmark.md#1-原版基线总览)。

## 目录

### Part 1. 环境与开发上手

- [onboarding](./onboarding.md) - 实验容器环境、生信依赖工具、共享工作区目录规范、常用运行命令与安全规范
- [development](./development.md) - 模型改造接入路径、运行时变体注入机制与标准开发验证流程

### Part 2. 模型架构与统一评测

- [architecture](./architecture.md) - ChromBERT 分层架构规格、论文八大下游任务全景、张量维度流与核心源码索引
- [benchmark](./benchmark.md) - 五项标准任务的原版基线、配置参数总表、数据防泄漏审计、验收口径与四任务量化可解释性评测体系

### Part 3. 通用工程知识

- [knowledge/](./knowledge/README.md) - 从优化实践与排障经验中提炼的可迁移工程方法论
  - [profiling](./knowledge/profiling.md) - **Profiler 性能剖析指南**：采样模式选择、算子瓶颈速查与峰值显存拆解思路
  - [gpu-compute-precision](./knowledge/gpu-compute-precision.md) - **GPU 计算与混合精度机制**：算子融合、BF16 隐式升精度陷阱、主权重配合与算子替换数值边界
  - [training-stability](./knowledge/training-stability.md) - **模型训练稳定性与激活失活排查**：ReLU 死亡四步定位法、训练缓解与结构根治边界及多种子评估原则

### Part 4. 性能分析与优化实验

- [experiments/](./experiments/README.md) - 优化实验记录索引、适用范围分类与状态约定
  - [EXP-001](./experiments/EXP-001-gelu-builtin.md) - **编码器 FFN 内置 GELU 替换**：消除手写公式的多步逐元素读写与隐式 FP32 升精度，BF16 训练提速约 30%、峰值显存减半
  - [EXP-002](./experiments/EXP-002-layernorm-builtin.md) - **内置 LayerNorm 单因素替换**：五项任务训练与推理均提速约 6%–9%，但 eQTL AUROC 下降 7.52 个百分点，当前保留为专项对照

### Part 5. 排障与失败复盘

- [postmortems/](./postmortems/README.md) - 训练失活与故障诊断档案及实验前检查清单
  - [PM-001](./postmortems/PM-001-gep-header-dead-relu.md) - **GEP 从头微调预测头失活**：定位单通道卷积输出全负触发 ReLU 死亡坍缩的逐层诊断与参数互换证据

### Part 6. 工程决策与演进路线

- [decisions/](./decisions/README.md) - 关键工程不变量、技术选型权衡与重审触发条件
  - [ADR-001](./decisions/ADR-001-runtime-patch-over-fork.md) - **上游源码零修改与运行时注入**：在保持官方代码库洁净的前提下隔离实验变体与参考基线
- [roadmap](./roadmap.md) - 轻量化模型接入、预测头失活修复、高吞吐推理与架构消融计划

### Part 7. 贡献与校验

- [contributing/](./contributing/README.md) - 文档分层写作规范、命名与标签体系、脱敏规则及记录模板

## 按任务速查

| 下游任务 | 任务定义与防泄漏审计 | 相关实验（EXP） | 已知问题与复盘（PM） | 相关决策（ADR） |
| --- | --- | --- | --- | --- |
| **GEP** | [benchmark §4.1](./benchmark.md#41-gep--成纤维细胞到成肌细胞的表达变化) | [EXP-001](./experiments/EXP-001-gelu-builtin.md) · [EXP-002](./experiments/EXP-002-layernorm-builtin.md) | [PM-001](./postmortems/PM-001-gep-header-dead-relu.md)（预测头坍缩，已缓解） | [ADR-001](./decisions/ADR-001-runtime-patch-over-fork.md) |
| **EZH2** | [benchmark §4.2](./benchmark.md#42-ezh2--ezh2-结合位点的-h3k27me3-分类) | [EXP-001](./experiments/EXP-001-gelu-builtin.md) · [EXP-002](./experiments/EXP-002-layernorm-builtin.md) | — | [ADR-001](./decisions/ADR-001-runtime-patch-over-fork.md) |
| **Cistrome 结合信号补全** | [benchmark §4.3](./benchmark.md#43-cistrome-结合信号补全--maz--k562) | [EXP-001](./experiments/EXP-001-gelu-builtin.md) · [EXP-002](./experiments/EXP-002-layernorm-builtin.md) | — | [ADR-001](./decisions/ADR-001-runtime-patch-over-fork.md) |
| **eQTL** | [benchmark §4.4](./benchmark.md#44-eqtl--肺组织变异分类) | [EXP-001](./experiments/EXP-001-gelu-builtin.md) · [EXP-002](./experiments/EXP-002-layernorm-builtin.md) | — | [ADR-001](./decisions/ADR-001-runtime-patch-over-fork.md) |
| **STARR-seq** | [benchmark §4.5](./benchmark.md#45-starr-seq--ep300crebbp-扰动调控活性预测) | [EXP-001](./experiments/EXP-001-gelu-builtin.md) · [EXP-002](./experiments/EXP-002-layernorm-builtin.md) | — | [ADR-001](./decisions/ADR-001-runtime-patch-over-fork.md) |

> 本地多条件检索示例：`python3 scripts/search_handbook.py --tag operator` 或 `python3 scripts/search_handbook.py --task gep --status mitigated`

## 近期更新

- 2026-12-17：定版 `gep` 5 轮 `seed=43` 非坍缩配置并新增全量 `gep-full` 里程碑配置（提交 `f96268c`），新版镜像 `gep` 首轮验收通过（Pearson `0.1808` / R² `+0.0316`），[PM-001](./postmortems/PM-001-gep-header-dead-relu.md) 状态更新为 `mitigated`。
- 2026-12-16：评测框架升级至 `chrombert-benchmark:v1.1.0`（PyTorch 2.2.2 / CUDA 12.1 / FlashAttention 2.4.3，提交 `a7a44ee`），完成全阶段统一 BF16 AMP、验证集最优权重评测、推理批大小扩容、eQTL 三种子统计与四项微调任务标准化量化可解释性体系接入（详见 [onboarding](./onboarding.md) 与 [benchmark §5](./benchmark.md#5-标准化可解释性量化评测体系)）。
- 2026-12-11：完成内置 LayerNorm 单因素替换全任务 BF16 对照（[EXP-002](./experiments/EXP-002-layernorm-builtin.md)）。
- 2026-11-23：完成五项下游任务统一 Benchmark 接入与防泄漏划分审计、内置 GELU 对照（[EXP-001](./experiments/EXP-001-gelu-builtin.md)）与 GEP 预测头失活定位（[PM-001](./postmortems/PM-001-gep-header-dead-relu.md)）。

## 参与贡献

欢迎通过 Issue 或 Pull Request 补充新的优化实验记录、故障复盘、通用工程知识或纠正既有错漏。编写规范、标签体系、模板及提交前校验命令（`python3 scripts/check_handbook.py`）见[协作规范与记录模板](./contributing/README.md)。
