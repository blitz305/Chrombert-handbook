---
id: PM-001
title: GEP 从头微调预测头 Conv2d+ReLU 失活（dead ReLU 坍缩）
date: 2026-11-23
updated: 2026-11-27
status: open
severity: high
tasks: [gep-all, gep-sampled]
git_commit: 5bd890b
tags: [collapse, dead-relu, general-header, gep, finetune]
---

# PM-001：GEP 从头微调预测头 `Conv2d+ReLU` 失活（dead ReLU 坍缩）

> **TL;DR**：从官方预训练权重 `hg38_6k_1kb_pretrain.ckpt` 从头微调 GEP（默认 `gep_zero_inflation=False`，使用 `GeneralHeader`）时，在全量（`gep-all`）与 20% 抽样（`gep-sampled`）及多个算子变体下均坍缩为近常数输出。逐层复跑与参数互换实验已将失活位置精确锁定在 `GeneralHeader` 的 `nn.Conv2d(1, 1, (1, 768))` → `nn.ReLU()`（所有 768 个特征全落负半轴导致梯度归零），且已排除数据标签与手写 GELU 两项假设；具体触发失活的训练步区间及最佳修复超参尚待验证。

## 1. 现象与影响范围

| 运行条件 | 样本规模 | 观察到的坍缩输出 | 预测指标与验收状态 |
| --- | --- | --- | --- |
| `gep-all`（`original`，profile） | 1,965 测试基因 | **1,964 / 1,965** 基因预测完全相同（`−0.01154963`），末尾单样本批相差 `1.49 × 10^-8` | 第 1/2 轮验证 Pearson `0.000951 / −0.000643`；测试 Pearson `−0.008034`，CSV 与 TorchMetrics 差 `1.02 × 10^-5 > 10^-6` 验收失败 |
| `gep-sampled`（`original`） | 393 测试基因 | **392 / 393** 基因输出常数 `−0.0183361210`（极差 `1.86 × 10^-8`），仅末尾 `ENSG00000176678` 略偏 | 测试 RMSE `0.644445`（劣于训练集均值参照 `0.644387`），R² `−0.000265`，验收未通过 |
| `gep-sampled`（`gelu-builtin`） | 393 测试基因 | **392 / 393** 基因输出常数 `−0.0179981701`（极差 `1.12 × 10^-8`） | 测试 RMSE `0.644439`，R² `−0.000248`，验收未通过 |

在 `gep-sampled` 误差拆解中，两版误差主要集中在明显上调（`label > 1`，19 基因，RMSE ~`2.054`，占总平方误差 `49.1%`）与明显下调组（`label < −1`，19 基因，RMSE ~`1.358`，占 `21.5%`）。

## 2. 失活层源码解剖（`[源码实证]`）

在 `chrombert/finetune/model/gep_ft_model.py:L33-L50` 中，当前默认配置 `gep_zero_inflation=False`，因此 `ChromBERTGEP` 实例化的是 `GeneralHeader`（`chrombert/finetune/model/utils/general_header.py:L20-L42`）：

```text
[B, 6391, 768] (PoolFlankWindow 输出)
  → CistromeEmbeddingManager → [B, F, 768] → permute → [B, 768, F]
  → res1(F → 1024) → res2(1024 → 768) → unsqueeze → [B, 1, 768, 768]
  → nn.Conv2d(1, 1, (1, 768)) → [B, 1, 768, 1]
  → nn.ReLU()                  ← 失活卡点！若 768 通道全部 ≤ 0，输出恒为 0
  → view [B, 768] → res3(768 → 256) → fc(256 → 1)
```

一旦 `Conv2d(1, 1, (1, 768))` 对所有输入基因的 768 个特征都输出负值，`nn.ReLU()` 不仅把不同基因的表示全部抹平为零向量（后续 `res3 + fc` 只能输出仅由偏置决定的常数），同时彻底切断向 `Conv2d` 及前方残差块/编码器的全部反向梯度。

## 3. 诊断过程与硬证据（`[实验验证]`）

1. **A100 逐层复跑（31 个基因，全量 checkpoint）**：逐条复现预测结果，在 `GeneralHeader.activation` 入口处采集的 `31 × 768` 个卷积输出值**全部为负**，范围 **`−2.841` 至 `−0.696`**，正值个数为 `0`。
2. **AdamW 优化器状态检查**：全量 checkpoint 中 `conv.weight` 的二阶矩 `exp_avg_sq` 仍非零，但一阶矩 `exp_avg` 最大绝对值已衰减至 **`5.6 × 10^-45`**——证明训练早期曾收到过有效梯度，随后进入全负死区并停止更新。
3. **同一历史单批反向梯度测试**：
   - 原版 `ReLU`：`conv.weight` 梯度范数 = **`0`**，`res1` 线性层梯度范数 = **`0`**。
   - 仅将 `activation` 临时替换为 `LeakyReLU(0.01)`：`conv.weight` 梯度范数立刻恢复至 **`0.0683`**，`res1` 梯度范数恢复至 **`0.0923`**。
4. **11 个基因上的参数互换实验**（对比全量坍缩 checkpoint 与官方可用 checkpoint `gep_fibroblast_to_myoblast.ckpt`）：

| 卷积前特征来源 | `Conv2d` 权重来源 | 每个基因的卷积正值数 | 结论 |
| --- | --- | ---: | --- |
| 历史全量 checkpoint | 历史全量 checkpoint | **0** | 失活状态 |
| 历史全量 checkpoint | 官方微调 checkpoint | **290–355** | 历史特征本身仍有区分度 |
| 官方微调 checkpoint | 历史全量 checkpoint | **691–743** | 历史卷积对官方特征未全负 |
| 官方微调 checkpoint | 官方微调 checkpoint | **5–11** | 正常工作的稀疏激活 |

5. **训练前缀追踪（`seed 55`，`gep_training_diagnosis_20261123`）**：从预训练权重重跑全量前 512 批期间未观测到整批正值比例归零，说明失活发生在更靠后的训练阶段或由特定学习率/数据批次组合诱发。

## 4. 已排除的假设

- **假设 1（已排除）：数据标签或样本对齐错误** — 同一份划分与测试输入直接加载官方微调权重 `gep_fibroblast_to_myoblast.ckpt` 时，在 50 基因小样本取得 Pearson **`0.74686`**（Spearman `0.56395`、R² `0.50995`），在固定 512 基因清单取得 Pearson **`0.43970`**。
- **假设 2（已排除）：手写 GELU 精度或数值问题导致坍缩** — 换用 `gelu-builtin`（[EXP-001](../experiments/EXP-001-gelu-builtin.md)）后仍然坍缩在 `−0.01800`。

## 5. 当前规避与后续根治计划

- **当前规避**：GEP 算子加速与数值精度对照统一在固定 512 基因清单上使用官方微调权重 `gep_fibroblast_to_myoblast.ckpt` 评估推理；从头微调仅用于验证训练阶段耗时与显存占用，**不引用坍缩模型的因子排名作生物学结论**。
- **根治验证计划（见 [Roadmap P0](../roadmap.md)）**：在 `gep-sampled` 上记录全轮 `conv` 输出正值比例轨迹，单变量对照 `LeakyReLU(0.01)` / `GELU` 替换 `GeneralHeader.activation`、降低 `lr` / 调整 warmup，以及对比 `gep_zero_inflation=True`（`GepHeader`）。


> 导航：[返回总目录](../README.md) · [postmortems/](./README.md) · 工程决策：[decisions/](../decisions/README.md)