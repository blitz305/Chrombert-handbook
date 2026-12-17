---
id: EXP-002
title: 内置 LayerNorm 单因素替换（original-layernorm）
date: 2026-12-11
status: partial
tasks: [gep, ezh2, cistrome, eqtl, starr]
variant: original-layernorm
baseline_ref: original
git_commit: [5bd890b, 171f049]
hardware: 1x A100-PCIE-40GB
tags: [operator, layernorm, bf16, kernel-fusion, vram]
---

# EXP-002：内置 LayerNorm 单因素替换（`original-layernorm`）

> **结论**　保留手写 GELU，将编码器和下游残差块的手写 LayerNorm 换为 `F.layer_norm`。五项 BF16 对照均提速，四项微调训练耗时下降 **6.3%–9.3%**、峰值已分配显存下降 **2.9%–4.9%**，推理耗时下降 **5.7%–9.1%**。同一划分下，eQTL 的 AUROC 从 **0.89288 降至 0.81764**，当前保留为对照变体。

## 本页目录

- [1. 动机与改动](#1-动机与改动)
- [2. 五项下游任务端到端对照](#2-五项下游任务端到端对照)
- [3. LayerNorm 核函数与精度分析](#3-layernorm-核函数与精度分析)
- [4. 结论与实验边界](#4-结论与实验边界)

## 1. 动机与改动

EXP-001 的 Profiler 采样发现，8 层编码器在一次前向中执行 16 次 LayerNorm，手写实现对应 112 次 CUDA kernel 启动。本次在原版 GELU 上替换 LayerNorm，检验内置融合算子对整次训练、推理和预测质量的影响。 [EXP-001 §4](./EXP-001-gelu-builtin.md#4-遗留瓶颈与下一步导向)

| 项目 | `original` | `original-layernorm` |
| --- | --- | --- |
| 替换范围 | 编码器 `SublayerConnection` 和下游 `ResidualBlock` 使用手写 LayerNorm | 通过 `benchmarks/variants.py` 在两处注入 `F.layer_norm` |
| FFN 激活 | 手写 tanh GELU | 手写 tanh GELU |
| 归一化轴 | 输入的最后一维，编码器对每条轨道的 768 个特征独立计算 | 同左 |
| 参数 | 缩放 `a_2`、偏移 `b_2`，`eps=1e-6` | 沿用参数键名及形状。调用内置算子前将输入 dtype 对齐至 `a_2.dtype` |

**对照条件**　数据来自 `verified_results/<task>/<variant>/full/`。两边均关闭 Profiler，使用同种 A100 PCIe 40 GB 与上游模型提交 `1058900`，PyTorch 2.0.1、CUDA 11.7、FlashAttention 2.3.2、Lightning 2.0.4。逐任务核对了输入校验和与划分 CSV 的 SHA-256，两边均一致。GEP、EZH2 和 eQTL 的两次运行使用同一张物理卡，训练及推理使用 BF16 混合精度。Cistrome 补全任务和 STARR-seq 的归档来自两张同型号卡，推理以 BF16 权重运行。STARR-seq 的训练使用 BF16 AMP，原版全量配置未记录随机种子，变体记录为 42。 [统一 Benchmark](../benchmark.md#2-统一测量与验收口径)

**代码溯源**　按归档 `config.json` 的代码 SHA-256 核对，GEP、EZH2、eQTL 的原版基线匹配本地 `5bd890b`，变体匹配 `171f049`。Cistrome 补全任务和 STARR-seq 的变体匹配 `5bd890b`，其原版是更早的归档，以源运行编号和 `benchmark_code_sha256` 定位。三个同卡任务的 BF16 autocast 分别由旧版运行开关和新版默认路径启用。

## 2. 五项下游任务端到端对照

### 2.1 计算成本与显存占用（`original → original-layernorm`）

耗时取 `full/result/metrics.json` 中各阶段的 `wall_seconds`，显存取 `torch_peak_allocated_bytes` 并换算为 GiB。变化率按未四舍五入的值计算。

| 任务 | 训练耗时（s） | 推理耗时（s） | 训练峰值显存（GiB） | 推理峰值显存（GiB） |
| --- | ---: | ---: | ---: | ---: |
| **GEP**（20% 分层抽样） | 2,334.53 → **2,172.95**（−6.9%） | 82.35 → **77.02**（−6.5%） | 16.678 → **15.856**（−4.9%） | 0.9746 → 0.9754（+0.1%） |
| **EZH2** | 587.47 → **545.93**（−7.1%） | 34.46 → **31.31**（−9.1%） | 8.773 → **8.419**（−4.0%） | 0.5561 → 0.5551（−0.2%） |
| **Cistrome 结合信号补全**（25 万区间） | — | 5,409.77 → **5,101.29**（−5.7%） | — | 0.3255 → 0.3255（0.0%） |
| **eQTL** | 190.53 → **172.80**（−9.3%） | 11.97 → **10.93**（−8.7%） | 3.225 → **3.133**（−2.9%） | 1.5485 → 1.5433（−0.3%） |
| **STARR-seq** | 2,014.53 → **1,886.75**（−6.3%） | 16.29 → **14.96**（−8.2%） | 4.925 → **4.734**（−3.9%） | 0.5025 → 0.5036（+0.2%） |

eQTL 的训练耗时相对降幅最大（9.3%），GEP 的训练显存绝对减少量最大（0.822 GiB）。推理峰值显存基本持平。Cistrome 补全任务的推理少用 308.48 s，是本批次最大的推理绝对时间差，来自同型号不同卡的两次运行。

### 2.2 预测质量与可解释性核对

十个全量归档的退出码均为 `0`，`status.json` 均记录 `verified: true`。按逐样本 CSV 核对了行身份和标签，并重算下表的主要分类、相关和误差指标，结果与 `check.json` 一致。

| 任务 | 比较范围 | 主要指标（`original → original-layernorm`） | 逐样本与可解释性核对 |
| --- | --- | --- | --- |
| **GEP** | 393 个从头微调的测试基因 | RMSE `0.644434 → 0.644434`，R² `−0.000232 → −0.000232` | 两版 393 条预测逐项相等，其中 392 条为同一数值，预测头仍呈近常数输出 |
| **EZH2** | 1,101 个测试区间 | AUROC `0.85874 → 0.85641`，AUPRC `0.84498 → 0.84158` | 0.5 阈值下 17 条分类翻转。经典组、非经典组 Top 10 分别重合 10/10、8/10 |
| **Cistrome 结合信号补全** | 250,000 个固定测试区间 | AUROC `0.988643 → 0.988661`，AUPRC `0.732746 → 0.732975` | 179,049 条概率逐项相等（71.62%），平均绝对差 `0.000125` |
| **eQTL** | 305 条区间隔离测试变异 | AUROC `0.89288 → 0.81764`，AUPRC `0.88713 → 0.80476` | 0.5 阈值下 47 条分类翻转，平均概率绝对差 `0.15454` |
| **STARR-seq** | 721 个成对测试位点 | 扰动差值 Pearson `0.44640 → 0.41911`，RMSE `0.54244 → 0.54035` | 扰动效应的线性相关下降，点预测误差略降 |

GEP 的数值验收确认了结果可以复算。两版从头微调都延续了 [PM-001](../postmortems/PM-001-gep-header-dead-relu.md) 记录的预测坍缩。另查 `fixed_checkpoint_512/`，加载同一官方微调权重直接推理时，512 个基因的 Pearson 为 `0.44079 → 0.44019`，RMSE 为 `0.65491 → 0.65517`，逐基因预测的平均绝对差为 `0.001304`。固定权重推理与从头微调分别解读。

### 2.3 全量运行归档

源运行编号取自 `source_manifest.json`。在每个编号下可通过 `result/config.json`、`result/metrics.json`、`result/check.json` 和 `result/test_predictions.csv` 复查对照。

| 任务 | `original` | `original-layernorm` |
| --- | --- | --- |
| GEP | `official_gep-sampled_original-bf16_20261130_122301_kkb7p3pm` | `official_gep_original-layernorm_20261211_150250_8vk694my` |
| EZH2 | `official_ezh2_original-bf16_20261130_112801_beeq8pjk` | `official_ezh2_original-layernorm_20261211_141501_6zpj7ggz` |
| Cistrome 结合信号补全 | `official_cistrome-sampled_20261120_150336_w2npyhs5` | `official_cistrome-sampled_original-layernorm_20261130_135214_cscsn4eh` |
| eQTL | `official_eqtl_original-bf16_20261130_111812_s7v8mfen` | `official_eqtl_original-layernorm_20261211_140004_givgsqe0` |
| STARR-seq | `official_starr_20261123_140910_743dcwli` | `official_starr_original-layernorm_20261130_115101_xker17_q` |

## 3. LayerNorm 核函数与精度分析

手写版先算均值和样本标准差，再用 `std + eps` 作分母。内置算子使用总体方差，分母为 `sqrt(var + eps)`。两者都沿最后一维计算，随后用 `a_2` 缩放、用 `b_2` 偏移。更换算子同时改变了方差估计方式、`eps` 的放置和局部 dtype 路径。参数键名兼容可以复用已有权重，预测数值仍需实测。

取 EZH2 两份 `inference_trace.json` 的第 5–8 批。按 `EZH2/encoder` 区间定位 CPU 算子，再用 `correlation` 关联对应 CUDA kernel。四批各执行 16 次编码器 LayerNorm，共 64 次。

| 指标（四批合计） | 手写 LayerNorm | 内置 LayerNorm |
| --- | ---: | ---: |
| 每次归一化计算的 kernel 启动数 | 7 | 1 |
| 归一化 kernel 累计 GPU 时间（ms） | 12.042 | 2.893 |
| 内置归一化前的额外转换 kernel | — | 64 次，合计 1.977 ms |
| 整个编码器的 kernel 启动数 | 1,168 | 848 |

手写版把均值、标准差和后续逐元素运算分别提交。内置版由一个 `vectorized_layer_norm_kernel<float, float>` 完成归一化。计入内置归一化前的转换，这部分 GPU 时间仍由 12.042 ms 降到 4.870 ms。该值来自局部 Profiler 窗口，整次推理的收益见 §2.1。

Profiler 源运行编号为 `official_ezh2_profile-only_original-bf16_20261130_110910_yt2k7mbw` 和 `official_ezh2_profile-only_original-layernorm_20261211_140512_x8fk7tg6`。

## 4. 结论与实验边界

本批次的算子证据支持减少 kernel 启动和逐元素计算开销，五项归档的端到端耗时也都下降。eQTL 同时观察到 **7.52 个百分点的 AUROC 降幅**，因此当前保留 `original-layernorm` 作专项验证。待在同一评测提交下用多个种子重复 eQTL 微调，并补同权重推理对照，判断质量差异主要来自推理数值路径还是训练过程。Cistrome 补全任务和 STARR-seq 的收益引用时应保留跨卡口径，STARR-seq 的质量差异还需在固定种子的对照下复核。

> 导航：[返回总目录](../README.md) · [优化实验记录](./README.md) · [统一 Benchmark](../benchmark.md)
