# 模型架构与源码导读

> **证据分级约定**：本页严格区分 **`[论文设计]`**（*Cell Genomics* 2026 论文正文与 STAR Methods）、**`[源码实证]`**（逐行核对上游提交 `1058900` 与 `benchmarks` 提交 `5bd890b`）和 **`[待验证]`**，避免将根据函数命名作出的推测混同为源码事实。

## 本页目录

- [1. 基线模型规格](#1-基线模型规格cistrome-human-6k)
- [2. 论文八大下游任务与 Benchmark 覆盖映射](#2-论文八大下游任务与-benchmark-覆盖映射)
- [3. 端到端张量维度流](#3-端到端张量维度流源码实证)
- [4. 关键源码模块索引](#4-关键源码模块索引源码实证)
- [5. `benchmarks/variants.py` 运行时注入机制](#5-benchmarksvariantspy-运行时注入机制)

## 1. 基线模型规格（`Cistrome-Human-6K`）

| 维度 | 规格说明 | 证据等级 |
| --- | --- | --- |
| 预训练数据 | Cistrome-Human-6K：6,391 条 ChIP-seq / DNase-seq / ATAC-seq 实验轨道（覆盖 991 个转录调控因子与 76 类组蛋白修饰） | `[论文设计]` |
| 基因组与区间 | hg38 按 1 kb 划分，剔除 blacklist 并保留 >2 条轨道有峰的区域，共 `2,137,894` 个 1 kb 区间 | `[论文设计]` |
| 输入离散化 | 每条轨道在区间内的信号离散为 5 档状态；位置编码用于标识实验轨道身份（无序列位置含义） | `[论文设计]` |
| 预训练目标 | 随机挑选 15% 轨道状态按 BERT 80/10/10 策略掩码，使用 focal loss 缓解正负不平衡 | `[论文设计]` |
| 编码器超参 | `num_layers = 8`、`num_attention_heads = 8`、`hidden_dim = 768`、`d_ff = 3072`（`4 × hidden_dim`） | `[源码实证]` |
| 归一化位置 | 采用 **Pre-LN** 残差结构：`SublayerConnection.forward` 先执行 `self.norm(x)`，再进入 Attention 或 FFN 子层 | `[源码实证]` |
| 默认微调冻结 | `ChromBERT.freeze(trainable=2)` 冻结 `BERTEmbedding` 与前 6 层 Transformer，仅解冻末 2 层参与反传 | `[源码实证]` |

![ChromBERT 总体架构与下游迁移框架](./assets/chrombert-framework.png)

*`[论文设计]` ChromBERT 预训练与下游微调/可解释性总体框架（与第 3 节 `[源码实证]` 张量维度流互为补充）。*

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

## 3. 端到端张量维度流（`[源码实证]`）

以下为当前已接入 Benchmark 的 5 项任务在模型内部的核心张量形状流转（以 6K 全轨道 `L=6391` 为例；EZH2 排除 H3K27me3 后 `L=6188`，STARR-seq 仅保留 TF 后 `L=3334`）：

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

## 4. 关键源码模块索引（`[源码实证]`）

| 模块 | 仓库相对路径与行号 | 核心实现细节与工程影响 |
| --- | --- | --- |
| 编码器主干 | `chrombert/base/model.py:L8-L83` | `freeze(trainable=2)` 仅解冻末两层 Transformer；`attn_weight` 仅控制是否额外返回注意力矩阵，不影响主计算。 |
| 手写 GELU | `chrombert/base/utils/gelu.py:L6-L12` | `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * torch.pow(x, 3))))`。BF16 下 `pow(x, 3)` 触发 autocast 隐式升为 FP32（见 [EXP-001](./experiments/EXP-001-gelu-builtin.md)）。 |
| FFN 子层 | `chrombert/base/utils/feed_forward.py:L5-L16` | `self.w_2(self.dropout(self.activation(self.w_1(x))))`。手写 GELU 输出 FP32 时，迫使 `w_2` 前插入整张量 `FP32 → BF16` 拷贝。 |
| 手写 LayerNorm | `chrombert/base/utils/layer_norm.py:L5-L17`<br>`chrombert/finetune/model/utils/layer_norm.py` | 保留 `a_2`、`b_2` 参数名；前向计算 `mean` 与**无偏样本标准差** `x.std(-1, keepdim=True) + eps`，单次调用拆成 7 个逐元素 CUDA kernel（8 层编码器共 112 次启动）。 |
| 编码器残差连接 | `chrombert/base/utils/sublayer.py:L5-L24` | Pre-LN 模式：`y = sublayer(self.norm(x))`，再加残差 dropout。 |
| 因子聚合管理 | `chrombert/finetune/model/utils/emb_manager.py:L5-L41` | 读取 `hg38_6k_mask_matrix.tsv` 按因子归一化，经矩阵乘将轨道维度 `datasets` 聚合为调节因子维度 `F`。 |
| 通用预测头 | `chrombert/finetune/model/utils/general_header.py:L6-L43` | 经 `res1(F→1024)`、`res2(1024→768)` 后，在 `[B, 1, 768, 768]` 上做 `Conv2d(1, 1, (1, 768))` 接 `ReLU`。若 768 通道全落负半轴则发生不可逆 dead ReLU（见 [PM-001](./postmortems/PM-001-gep-header-dead-relu.md)）。 |
| GEP 预测头选择 | `chrombert/finetune/model/gep_ft_model.py:L33-L50` | 当 `gep_zero_inflation=False`（当前默认）时直接实例化 `GeneralHeader`，而非 `GepHeader`。 |
| 多窗口池化 | `chrombert/finetune/model/utils/pool_flank_window.py:L7-L47` | 默认 `parallel_embedding=False` 串行循环 9 次编码器；源码第 39–43 行已预留 `parallel_embedding=True` 展平合批分支（`[待验证]` 耗时与显存变化）。 |
| 预测头残差块 | `chrombert/finetune/model/utils/residual_block.py:L5-L26` | 每块结构为 `fc1 → ReLU → fc2 → LayerNorm → Dropout + shortcut → ReLU`。 |
| eQTL 双路模型 | `chrombert/finetune/model/prompt_dna_model.py:L11-L64`<br>`chrombert/finetune/model/utils/prompt_header.py:L5-L39` | `AdapterExternalEmb`（2 块）+ `GeneralHeader(return_emb=True)`（2 块）+ `PromptHeader`（4 块）合计串联 **8 层双 ReLU `ResidualBlock`**。 |

## 5. `benchmarks/variants.py` 运行时注入机制

为在不修改上游 `chrombert/` 源码的前提下进行受控消融（[ADR-001](./decisions/ADR-001-runtime-patch-over-fork.md)），`benchmarks/variants.py` 通过 `ExitStack` 与 `unittest.mock.patch` 在任务上下文内注入算子替换，并在退出或异常时自动恢复原类：

- **GELU 替换**：patch `chrombert.base.utils.feed_forward.GELU` 为 `partial(torch.nn.GELU, approximate="tanh")`。
- **LayerNorm 替换**：以 `BuiltinLayerNorm`（保留 `a_2`/`b_2`/`eps` 参数名，内部调 `torch.nn.functional.layer_norm`，未开 autocast 时显式将 `x` 对齐 `a_2.dtype`）同时 patch `chrombert.base.utils.sublayer.LayerNorm` 与 `chrombert.finetune.model.utils.residual_block.LayerNorm`，保持与官方 checkpoint `state_dict` 100% 键名兼容。
- **精度上下文**：`_tf32_matmul()` 切换 `torch.set_float32_matmul_precision("high")`；`autocast_context()` 向推理循环、eQTL 训练前向及可解释性提取透传 `torch.autocast("cuda", dtype=torch.bfloat16)`。

### 已注册变体清单（`benchmarks/variants.py`）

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