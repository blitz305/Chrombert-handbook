---
id: ADR-001
title: 上游源码零修改，采用运行时注入管理实验变体
date: 2026-11-23
status: accepted
deciders: [ChromBERT Engineering Team]
---

# ADR-001：上游源码零修改，采用运行时注入管理实验变体

## 背景与问题

在围绕 ChromBERT 开展算子融合、混合精度与预测头排查时，需要长期维持「原版基线随时可复现」「不同实验变体可通过一条命令切换对比」「保留同步上游 `TongjiZhanglab/ChromBERT` 的能力」三项要求。若直接修改 `ChromBERT/chrombert/`，极易污染参考实现并产生大量手工分支冲突。

## 决策驱动因素

1. `benchmark.py launch` 打包时从 Git 导出固定上游提交 `10589002597a9ef06613ed41b6ee83e8dd565c25`，必须保证基线行为不可漂移。
2. 新算子必须 100% 兼容官方发布的预训练与下游权重（`state_dict` 键名不变）。
3. 同一套 Benchmark 代码需要同时支持 `original`、`gelu-builtin`、`gelu-tf32`、`gelu-bf16`、`gelu-layernorm` 等多种组合消融。

## 备选方案

1. **方案 A：直接修改 `chrombert/` 源码并插入全局 `if/else` 环境变量开关** — 污染上游包，且易在异常退出时泄漏状态。
2. **方案 B：每套实验维护独立的 Git 分支修改源码** — 组合爆炸、跨分支同步成本高，不利于自动打包对照。
3. **方案 C：保持 `chrombert/` 零修改，在 `benchmarks/variants.py` 内通过 `ExitStack + unittest.mock.patch` 实现上下文级运行时注入**。

## 最终决策与理由

采用 **方案 C**。

- 在 `benchmarks/variants.py` 中集中注册所有实验变体，通过上下文管理器在任务执行期间临时替换目标类（如 `feed_forward.GELU`、`sublayer.LayerNorm`、`residual_block.LayerNorm`），任务结束或异常时由 `ExitStack` 自动还原。
- `BuiltinLayerNorm` 显式保留原版的 `a_2`、`b_2` 参数命名与 `eps=1e-6` 属性，直接加载官方 checkpoint 无需键名映射。
- `git status` 可随时验证 `ChromBERT/chrombert/` 保持零修改，CPU 回归单测（`benchmarks/tests/test_contracts.py`）保障注入与恢复契约。

## 正负面后果

- **正面**：彻底隔离实验代码与上游模型源码；支持 9 种单因素及组合变体一键对比；官方权重零成本零样本迁移。
- **负面 / 局限**：运行时 monkey-patch 适合算子替换、精度上下文与超参级微调，不适合改动网络拓扑或训练流水线结构的大改型实验。

## 重审触发条件

当进入 [Roadmap P0/P3](../roadmap.md) 的**拓扑重构级实验**（例如接入 4 层 3K 结构的 **ChromBERT-Lite**、修改注意力机制或重训预训练任务）时，应切换为通过 `benchmarks/model_sources.py` 的正式模型来源接口注册独立模型定义，而非强行使用 monkey-patch。


> 导航：[返回总目录](../README.md) · [decisions/](./README.md) · 协作规范：[contributing/](../contributing/README.md)