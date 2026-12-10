# 失败尝试与踩坑复盘总览

本目录将所有**模型坍缩、测速污染、精度反效果与工程踩坑**作为一等档案永久保留。每篇复盘均明确写出复现条件、硬证据、已排除的假设和可执行的规避方案，避免后来成员在同一个问题上重复消耗数小时 GPU 机时。

## 状态与严重度约定

| 字段 | 取值说明 |
| --- | --- |
| `status` | `open`（根因/位置已确认，尚未彻底修复）· `mitigated`（已定位原因并有绕过/修复方案待落地）· `resolved`（已通过机制或复测解决）· `wontfix`（明确不修复的边界情况） |
| `severity` | `high`（影响训练收敛或端到端基准可信度）· `medium`（抵消部分优化收益或增加排障成本）· `low`（轻微体验问题） |

## 全部复盘档案索引

| 编号 | 首次发现 | 状态 | 严重度 | 受影响范围 | 核心问题与一句话根因 |
| --- | --- | --- | --- | --- | --- |
| [PM-001](./PM-001-gep-header-dead-relu.md) | 2026-11-19 | `open` | `high` | `gep-all`、`gep-sampled` | GEP 从头微调坍缩为常数；`GeneralHeader` `Conv2d(1,1,(1,768)) + ReLU` 输出全落负半轴导致 dead ReLU，梯度归零 |

## 实验前检查清单

1. **跑任何计时对照前**：确认由 `benchmark.py launch` 队列锁独占整张 GPU，不手动向运行中显卡启动辅助容器。
2. **看到 GEP 微调指标为 0 或验收容差报错**：不要重跑多卡浪费机时，直接检查 `GeneralHeader` 卷积后 `ReLU` 的正值激活比例（[PM-001](./PM-001-gep-header-dead-relu.md)）。
3. **看到 eQTL / STARR 指标异常偏高**：优先核查 `split_manifest.json` 是否误用了教程重叠划分而非区间隔离正式配置（见 [benchmark §4](../benchmark.md#4-五项下游任务规格与防泄漏审计)）。


> 导航：[返回总目录](../README.md) · 首篇复盘：[PM-001](./PM-001-gep-header-dead-relu.md) · 工程决策：[decisions/](../decisions/README.md)