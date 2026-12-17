---
id: EXP-NNN
title: <简短清晰的实验标题>
date: YYYY-MM-DD
author: <姓名或 GitHub ID>
status: proposed
tasks: [gep, ezh2, cistrome, eqtl, starr]
variant: <benchmarks/variants.py 中注册的变体名>
baseline_ref: <对照基线 run_id 或 EXP 编号>
git_commit: <短哈希>
hardware: 1x A100-PCIE-40GB
tags: [operator, keyword1, keyword2]  # 必选分类标签：operator / architecture / training / task-specific
---

# EXP-NNN：<实验标题>

> **TL;DR**：<一句话总结改动内容、核心收益/损失数据、以及是否建议采纳（如 `adopted` / `rejected`）。>

## 1. 动机与改动

- **问题 / 瓶颈**：<引用 Profiler 数据或前置 EXP / PM 证据>
- **具体改动**：<涉及文件、参数或运行时注入细节；确认是否保持 `chrombert/` 上游源码零改动>
- **对照条件**：<硬件、软件版本、是否关闭 Profiler、复用哪份 SHA-256 划分与随机种子>

## 2. 端到端结果对照

### 2.1 计算成本与显存占用

| 任务 | 训练耗时（基线 → 实验） | 推理耗时（基线 → 实验） | 训练峰值显存（GiB） | 推理峰值显存（GiB） | 归档 `run_id` |
| --- | ---: | ---: | ---: | ---: | --- |
| <任务名> | <s → s> | <s → s> | <GiB → GiB> | <GiB → GiB> | `<run_id>` |

### 2.2 预测质量与可解释性核对

| 任务 | 比较范围 | 主要指标（基线 → 实验） | 补充指标 / 逐样本一致性 | 验收状态 |
| --- | --- | --- | --- | --- |
| <任务名> | <样本数 / 口径> | <指标变化> | <平均绝对差 / 排名重合等> | <通过 / 未通过> |

## 3. 机制归因与 Profiler 证据

- <结合 `profile-only` 的纯 GPU kernel 耗时与峰值存活显存拆解，解释收益或回退原因>

## 4. 结论、边界与下一步

- **采纳结论**：<是否进入默认推荐变体>
- **发现的新问题 / 后续动作**：<若暴露故障或数值异常，链接新建 `../postmortems/PM-NNN-*.md`；若形成长期规范，链接 `../decisions/ADR-NNN-*.md`>
