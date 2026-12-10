# 模型架构与源码导读

本页结合 *Cell Genomics*（2026）论文设计与上游源码，梳理 ChromBERT 基线模型规格、张量维度流向、核心源码位置及运行时变体注入机制。

## 本页目录

- [1. 基线模型规格](#1-基线模型规格)
- [2. 论文八大下游任务与 Benchmark 覆盖映射](#2-论文八大下游任务与-benchmark-覆盖映射)
- [3. 端到端张量维度流](#3-端到端张量维度流)
- [4. 关键源码模块索引](#4-关键源码模块索引)
- [5. 运行时变体注入机制](#5-运行时变体注入机制)

## 1. 基线模型规格

| 维度 | 规格说明（Cistrome-Human-6K） | 依据来源 |
| --- | --- | --- |
| 预训练数据 | 6,391 条 ChIP-seq / DNase-seq / ATAC-seq 实验轨道，覆盖 991 个转录调控因子与 76 类组蛋白修饰 | 论文设计 |
| 基因组与区间 | hg38 按 1 kb 划分，剔除黑名单并保留多轨道有峰区域，共 2,137,894 个 1 kb 区间 | 论文设计 |
| 输入离散化 | 每条轨道在区间内的信号离散为 5 档状态；位置编码用于标识实验轨道身份（无序列位置含义） | 论文设计 |
| 预训练目标 | 随机挑选 15% 轨道状态按 BERT 80/10/10 策略掩码，使用 focal loss 缓解正负不平衡 | 论文设计 |
| 编码器超参 | 8 层编码器、8 头注意力、隐藏维 768、前馈内层维度 3072 | 源码核实 |
| 归一化位置 | Pre-LN 残差结构：在进入注意力或前馈子层之前先执行层归一化 | 源码核实 |
| 默认微调冻结 | 冻结嵌入层与前 6 层编码器，默认仅解冻末 2 层参与微调反传 | 源码核实 |

![ChromBERT 总体架构与下游迁移框架](./assets/chrombert-framework.png)

*ChromBERT 预训练与下游微调/可解释性总体框架（来自论文设计）。*

## 2. 论文八大下游任务与 Benchmark 覆盖映射

对照论文 STAR Methods 与仓库 `downstream_tasks.md` 梳理的 8 项任务，当前已有 5 项接入统一 Benchmark：

| 任务 | 论文输入与预测目标 | 代码实现入口 | Benchmark 状态 |
| --- | --- | --- | --- |
| **1. Hi-C 补全** | 5 kb Hi-C 插值 + 区域 TRN 相似度 + 距离衰减 `(1+Dg)^(-0.75)` → 1 kb Micro-C 矩阵 | 论文描述 3 层 `13×13` 2D CNN；上游仓库未见专用训练入口 | 未接入（待补充实现） |
| **2. Cistrome 补全** | 目标因子 + 细胞 DNase/RNA prompt + 区间向量 → 结合概率 | `prompt_ft_model.py` / `chrombert_imputation.py` | **已接入**（`cistrome`, `cistrome-sampled`） |
| **3. eQTL 精细定位** | ChromBERT 1 kb 区间表征 + 冻结 DNABERT-2 替代等位序列 → 变异二分类 | `ChromBERTPromptDNA`（`prompt_dna_model.py`） | **已接入**（`eqtl`, `eqtl-official`） |
| **4. 野生型增强子活性** | HCT116 单区间去除组蛋白/可及性轨道 → STARR-seq 连续活性 | `general_ft_model.py`（`kind="regression"`） | 未单独拆出（与任务 5 共享框架） |
| **5. STARR-seq 扰动效应** | 野生型与 EP300/CREBBP 置零扰动两路输入，以差值预测调控效应 | `general_ft_model.py` + `perturbation=True` | **已接入**（`starr`） |
| **6. EZH2 分类** | EZH2 结合区间移除 203 条 H3K27me3 轨道 → 经典/非经典二分类 | `general_ft_model.py` + `ignore="h3k27me3"` | **已接入**（`ezh2`） |
| **7a. GEP 表达变化** | TSS 及左右各 4 个 1 kb 区间（共 9 窗口）max pooling → `log1p(TPM)` 差 | `ChromBERTGEP`（`gep_ft_model.py`）+ `PoolFlankWindow` | **已接入**（`gep-all`, `gep-sampled`, `gep`） |
| **7b. 染色质可及性变化** | 单 1 kb 区间回归两状态 `log2(1+signal)` 差值 | `general_ft_model.py` | 未接入（低优先） |

## 3. 端到端张量维度流

以下为当前已接入 Benchmark 的 5 项任务在模型内部的核心张量形状流转（全轨道长度 6,391；EZH2 排除 H3K27me3 后为 6,188；STARR-seq 仅保留 TF 后为 3,334）：

```mermaid
flowchart LR
    IN["离散轨道输入<br/>input_ids, position_ids<br/>[B, L]"] --> EMB["BERTEmbedding<br/>token + pos emb<br/>[B, L, 768]"]
    EMB --> ENC["8× EncoderTransformerBlock<br/>Pre-LN + FlashAttn + FFN(768→3072→768)<br/>[B, L, 768]"]

    ENC -->|"EZH2 / STARR-seq"| CEM["CistromeEmbeddingManager<br/>matmul(normalized_mtx_mask)<br/>[B, F, 768]"]
    CEM --> GH["GeneralHeader<br/>permute → [B, 768, F]<br/>res1(F→1024) → res2(1024→768)<br/>Conv2d(1,1,(1,768)) + ReLU → [B, 768]<br/>res3(768→256) → fc(256→dim_out)"]

    ENC -->|"GEP (TSS ±4 共 9 窗口)"| PFW["PoolFlankWindow<br/>9 窗口串行(默认)或合批<br/>max pool → [B, L, 768]"] --> CEM

    ENC -->|"eQTL 双路融合"| EQ1["ChromBERT 路<br/>GeneralHeader(return_emb=True)<br/>输出 [B, 768]"]
    SEQ["1,000 bp 替代等位序列<br/>seq_alt"] --> DNAB["冻结 DNABERT-2-117M<br/>+ AdapterExternalEmb (2×ResBlock)<br/>输出 [B, 768]"]
    EQ1 --> PH["PromptHeader<br/>concat [B, 1536] → 4×ResidualBlock → Linear(64→1)"]
    DNAB --> PH

    ENC -->|"Cistrome 补全"| PRM["PromptFTModel<br/>拼接目标因子 + DNase prompt + 区间向量 → PromptHeader"]
```

## 4. 关键源码模块索引

| 模块 | 仓库相对路径与行号 | 核心实现细节与工程影响 |
| --- | --- | --- |
| 编码器主干 | `chrombert/base/model.py:L8-L83` | `freeze(trainable=2)` 仅解冻末两层；`attn_weight` 仅控制是否返回注意力矩阵，不影响主计算。 |
| 手写 GELU | `chrombert/base/utils/gelu.py:L6-L12` | BF16 下 `torch.pow(x, 3)` 触发 autocast 隐式升精度为 FP32（见 [EXP-001](./experiments/EXP-001-gelu-builtin.md)）。 |
| FFN 子层 | `chrombert/base/utils/feed_forward.py:L5-L16` | 手写 GELU 输出 FP32 时，迫使降维层 `w_2` 前插入整张量 FP32 → BF16 拷贝。 |
| 手写 LayerNorm | `chrombert/base/utils/layer_norm.py:L5-L17`<br>`chrombert/finetune/model/utils/layer_norm.py` | 保留 `a_2`、`b_2` 命名；前向计算无偏样本标准差，单次拆成 7 个逐元素 CUDA kernel（8 层共 112 次启动）。 |
| 编码器残差连接 | `chrombert/base/utils/sublayer.py:L5-L24` | Pre-LN 模式：先执行层归一化再送入子层，随后叠加残差 Dropout。 |
| 因子聚合管理 | `chrombert/finetune/model/utils/emb_manager.py:L5-L41` | 读取轨道掩码矩阵按因子归一化，通过矩阵乘将轨道维聚合为调控因子维 `F`。 |
| 通用预测头 | `chrombert/finetune/model/utils/general_header.py:L6-L43` | 经两层残差块压缩至 768 通道后接单通道卷积与 ReLU；全负输出会触发不可逆失活（见 [PM-001](./postmortems/PM-001-gep-header-dead-relu.md)）。 |
| GEP 预测头选择 | `chrombert/finetune/model/gep_ft_model.py:L33-L50` | 默认关闭零膨胀选项，因此直接实例化通用预测头而非专用 `GepHeader`。 |
| 多窗口池化 | `chrombert/finetune/model/utils/pool_flank_window.py:L7-L47` | 默认串行循环 9 次编码器；源码第 39–43 行预留了 `parallel_embedding=True` 展平合批分支（待实测耗时与显存变化）。 |
| 预测头残差块 | `chrombert/finetune/model/utils/residual_block.py:L5-L26` | 单块包含线性层、ReLU、线性层、LayerNorm、Dropout、跳跃连接与尾部 ReLU。 |
| eQTL 双路模型 | `chrombert/finetune/model/prompt_dna_model.py:L11-L64`<br>`chrombert/finetune/model/utils/prompt_header.py:L5-L39` | 序列适配器、ChromBERT 特征头与融合头合计串联 **8 层双 ReLU 残差块**。 |

## 5. 运行时变体注入机制

为了在不修改上游模型源码的前提下受控对比算子与精度策略（参见 [ADR-001](./decisions/ADR-001-runtime-patch-over-fork.md)），Benchmark 框架在每次任务运行上下文内通过运行时打补丁的方式临时替换目标类，任务正常结束或异常退出时自动还原原类；替换后的归一化模块严格保留原版权重键名，从而可直接加载官方预训练与任务权重。

### 运行时注入挂载点

| 替换维度 | 上游挂载目标 | 注入实现 / 上下文 | 权重兼容约定 |
| --- | --- | --- | --- |
| **GELU 激活** | `chrombert.base.utils.feed_forward.GELU` | `partial(torch.nn.GELU, approximate="tanh")` | 无可学习参数 |
| **LayerNorm 归一化** | `chrombert.base.utils.sublayer.LayerNorm`<br>`chrombert.finetune.model.utils.residual_block.LayerNorm` | `BuiltinLayerNorm`（内部调用 `F.layer_norm`；未开 autocast 时显式将输入对齐参数精度） | 保留 `a_2`、`b_2` 键名与 `eps=1e-6`，100% 兼容官方 `state_dict` |
| **TF32 矩阵乘** | 全局后端开关（`_tf32_matmul`） | `torch.set_float32_matmul_precision("high")` | 仅影响算子精度，不改权重 |
| **BF16 混合精度** | 推理循环、eQTL 训练前向及可解释性提取（`autocast_context`） | `torch.autocast("cuda", dtype=torch.bfloat16)` | 仅透传前向计算精度 |

### 已注册变体清单

| 变体名 | 内置 tanh GELU | 内置 `F.layer_norm` | TF32 矩阵乘 | BF16 `autocast` 透传 | 主要用途 / 状态 |
| --- | :---: | :---: | :---: | :---: | --- |
| `original` | — | — | — | — | 官方原版基线 |
| `gelu-builtin` | ✓ | — | — | — | 第一阶段全量采纳方案（`--gelu builtin` 别名） |
| `gelu-tf32` | ✓ | — | ✓ | — | TF32 矩阵乘对照变体 |
| `gelu-bf16` | ✓ | — | — | ✓ | BF16 `autocast` 变体 |
| `gelu-layernorm` | ✓ | ✓ | — | — | 内置 LayerNorm 变体 |
| `gelu-tf32-layernorm` | ✓ | ✓ | ✓ | — | 组合对照预留 |
| `gelu-bf16-layernorm` | ✓ | ✓ | — | ✓ | BF16 `autocast` + 内置 LayerNorm 组合变体 |
| `original-bf16` | — | — | — | ✓ | 单因素对照预留（保留手写 GELU/LayerNorm） |
| `original-layernorm` | — | ✓ | — | — | 单因素对照预留（仅替换 LayerNorm） |


> 导航：[返回总目录](./README.md) · 上一章：[onboarding](./onboarding.md) · 下一章：[benchmark](./benchmark.md)