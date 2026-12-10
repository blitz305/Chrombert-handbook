# 工程决策记录总览

本目录参照 [adr/madr](https://github.com/adr/madr) 轻量化决策记录规范，集中保存项目中最重要、且长期影响基线与协作方式的工程决定——重点回答**“当时为什么这样选、放弃了哪些备选方案、代价是什么、什么条件下应该推翻重审”**，防止团队成员更替后反复踩坑或无意回退基线约定。

## 全部 ADR 索引

| 编号 | 日期 | 状态 | 决策主题 | 核心结论 |
| --- | --- | --- | --- | --- |
| [ADR-001](./ADR-001-runtime-patch-over-fork.md) | 2026-11-23 | `accepted` | 上游源码零修改与实验变体管理 | 不直接改 `chrombert/`，全部算子与精度实验经 `benchmarks/variants.py` 运行时注入 |


> 导航：[返回总目录](../README.md) · 首条决策：[ADR-001](./ADR-001-runtime-patch-over-fork.md) · 协作规范：[contributing/](../contributing/README.md)