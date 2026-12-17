# 优化实验记录

本目录按时间顺序与编号（`EXP-NNN`）记录围绕 ChromBERT 开展的算子优化、架构改造、训练推理策略与任务特异性实验。每条记录均须关联代码提交、对照基线与客观指标，并在标签中注明优化适用范围（`operator` / `architecture` / `training` / `task-specific`）；未达预期的尝试同样留档或关联至[排障与失败复盘](../postmortems/README.md)，从中提炼的可迁移方法论归入[通用工程知识](../knowledge/README.md)。

## 状态定义

| 状态 | 含义 |
| --- | --- |
| `adopted` | 经全量/正式基准验证有效且质量无损，纳入当前默认推荐路线 |
| `partial` | 部分任务有效，或在特定路径存在已知边界/副作用，待进一步优化与验证 |
| `rejected` | 指标显著受损或收益不如替代方案，明确放弃（保留完整对照证据） |
| `running` / `proposed` | 正在测试或已完成实验设计待安排测试 |
| `superseded` | 曾采用但已被更新组合方案取代 |

## 全部实验索引

| 编号 | 日期 | 优化层级 | 变体 | 覆盖任务 | 状态 | 核心结论 | 代码提交 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [EXP-001](./EXP-001-gelu-builtin.md) | 2026-11-20–27 | 算子级（`operator`） | `gelu-builtin` | 全部 5 项 | `adopted` | BF16 微调训练耗时 −29.7%–34.1%、峰值显存 −47.6%–51.1%，推理 −10.3%–18.8%，预测质量稳定 | `ecd32b9` |
| [EXP-002](./EXP-002-layernorm-builtin.md) | 2026-12-11 | 算子级（`operator`） | `original-layernorm` | 全部 5 项 | `partial` | 训练耗时下降 6.3%–9.3%，推理耗时下降 5.7%–9.1%，eQTL AUROC 下降 7.52 个百分点 | `5bd890b`、`171f049` |

> 导航：[返回总目录](../README.md) · 首篇实验：[EXP-001](./EXP-001-gelu-builtin.md) · 通用知识：[knowledge/](../knowledge/README.md) · 故障复盘：[postmortems/](../postmortems/README.md)
