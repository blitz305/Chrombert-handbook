# 模型架构与源码导读

本页结合 *Cell Genomics*（2026）论文设计与上游源码，系统梳理 ChromBERT 的输入表征、编码器架构、预训练与微调策略、论文八大下游任务全景、端到端张量流向以及核心源码定位。模型改造与运行时变体注入机制见[模型改造与接入指南](./development.md)，五项任务的统一基线与验收口径见[统一 Benchmark 评测体系](./benchmark.md)。

## 本页目录

- [1. 模型架构与设计规格](#1-模型架构与设计规格)
- [2. 论文八大下游任务全景](#2-论文八大下游任务全景)
- [3. 端到端张量维度流](#3-端到端张量维度流)
- [4. 关键源码模块索引](#4-关键源码模块索引)

## 1. 模型架构与设计规格

### 1.1 数据输入与表征

与面向碱基字符的 DNA 语言模型不同，ChromBERT 的单个样本对应一个 1 kb 基因组区间在数千条表观遗传实验轨道上的联合信号快照。模型输入序列的每一个位置代表一条具体的实验轨道（而非碱基坐标顺序），对应词元表示该轨道在此区间内的离散信号强度等级，位置编码则用于唯一标识实验轨道身份。

| 项目 | 基线规格（Cistrome-Human-6K） |
| --- | --- |
| 基因组与区间粒度 | 人类 hg38 参考基因组按 1 kb 切分，剔除黑名单并保留多轨道有峰区域，共 2,137,894 个参考区间 |
| 预训练轨道规模 | 6,391 条 ChIP-seq、DNase-seq 与 ATAC-seq 实验轨道，涵盖 991 个转录调控因子与 76 类组蛋白修饰 |
| 信号离散化与位置编码 | 每条轨道在区间内的信号离散为 5 档状态；轨道位置编码表征实验来源与因子身份，不携带碱基顺序假设 |

### 1.2 编码器架构与参数规模

ChromBERT 骨干采用标准的 Pre-LN Transformer 编码器，在每一层内部先做层归一化再进入注意力或前馈子层，并借助 FlashAttention 处理长度超过六千的轨道序列。官方人类 6K 预训练主干权重（`hg38_6k_1kb_pretrain.ckpt`）共包含 **56.89 M** 参数：

| 规格维度 | 基线配置与实测参数量 |
| --- | --- |
| 编码器结构 | 8 层 `EncoderTransformerBlock`、8 头自注意力（FlashAttention）、隐藏维 768、前馈内层维度 3,072（tanh 近似 GELU） |
| 残差与归一化 | Pre-LN 残差连接（先层归一化、再经子层与 Dropout、最后叠加残差） |
| 主干总参数量 | **56.89 M**（`56,894,976`） |
| 嵌入层参数量 | **4.92 M**（`4,916,736`，含词元嵌入与轨道位置嵌入） |
| 编码器参数量 | **51.98 M**（`51,978,240`，单层 `6.50 M` / `6,497,280`） |
| 默认微调解冻参数 | **12.99 M**（`12,994,560`，仅解冻末 2 层编码器，占预训练主干约 22.8%；另含下游任务预测头参数） |

### 1.3 预训练目标

预训练阶段采用面向多轨道表观信号的掩码自监督重建目标：随机挑选 15% 的轨道信号状态，按 BERT 80/10/10 策略替换为掩码标记、随机状态或保持原值，要求模型依据其余上下文轨道推断被掩盖轨道的信号等级。针对全基因组范围内染色质结合峰天然稀疏导致的极度类别不平衡，损失函数选用 focal loss 以强化难分正例的梯度权重。

### 1.4 微调冻结与因子聚合策略

下游迁移阶段遵循「保留通用染色质语义、局部适配具体任务」的原则，由两项核心机制衔接主干与预测头：

- **分层冻结策略**：默认冻结嵌入层与前 6 层编码器，仅放开末 2 层编码器（`freeze(trainable=2)`）与下游任务预测头参与反向传播，在控制显存与过拟合风险的同时允许顶层表征适配目标生物学语境。
- **轨道到调控因子聚合**：进入通用预测头与可解释性提取前，先由 `CistromeEmbeddingManager` 按归一化掩码矩阵将 6,391 条实验轨道输出加权聚合为 991 个调控因子维度的语义表示，从而在统一表示空间上同时支撑下游定量预测与因子级可解释性排序。

![ChromBERT 总体架构与下游迁移框架](./assets/chrombert-framework.png)

*ChromBERT 预训练与下游微调及调控因子可解释性总体框架（来自论文设计）。*

## 2. 论文八大下游任务全景

对照论文 STAR Methods 与上游仓库梳理的 8 项代表性下游任务，涵盖三维基因组补全、跨细胞结合预测、非编码变异定位、增强子扰动及细胞命运转换五大场景。其中大部分任务不仅产出定量预测，还配套基于调控因子嵌入的可解释性分析：

| 下游任务 | 生物学目标 | 模型输入与输出 | 可解释性分析与生物学意义 | 代码入口与 Benchmark 状态 |
| --- | --- | --- | --- | --- |
| **1. Hi-C 染色质交互补全** | 将低分辨率 5 kb Hi-C 接触图补全为 1 kb Micro-C 高分辨率交互图谱 | 输入：5 kb Hi-C 双线性插值、预训练区域 TRN 嵌入余弦相似度与距离衰减图；输出：1 kb O/E 接触矩阵（三层 `13×13` 2D CNN） | 无单独因子排序；区域 TRN 相似度通道用于验证三维基因组接触与局部调控网络的协同关联 | 论文描述实现，上游仓库未见专用训练入口；未接入 |
| **2. Cistrome 结合信号补全（MAZ × K562）** | 在新细胞类型或未测实验条件下补全特定调控因子的全基因组结合图谱 | 输入：1 kb 区间表征 + 目标调控因子提示 + 细胞 DNase 或 RNA 提示；输出：目标因子结合概率 | 侧重跨细胞条件预测与细胞特异性结合验证（bulk 与单细胞场景均可泛化） | `prompt_ft_model.py`；**已接入**（`cistrome`） |
| **3. eQTL 精细定位** | 从强连锁候选位点中识别真正具备调控功能的因果非编码变异 | 输入：变异所在 1 kb 染色质区间表征 + 冻结 DNABERT-2 编码的 1,000 bp 替代等位序列；输出：因果变异二分类概率 | 比较正负例位点上各调控因子的嵌入偏移（embedding shift），定位可能受该变异扰动的结合因子 | `prompt_dna_model.py`；**已接入**（`eqtl`） |
| **4. 野生型增强子活性预测** | 基于转录因子结合背景定量预测参考增强子的内源转录激活能力 | 输入：HCT116 单 1 kb 区间（剔除组蛋白修饰与可及性轨道，仅保留 TF）；输出：对数 STARR-seq 连续活性 | 排除开放性与组蛋白捷径信号，使模型聚焦转录因子组合对增强子活性的直接驱动 | `general_ft_model.py`（回归）；未单独拆出（与任务 5 同框架） |
| **5. STARR-seq 扰动效应预测** | 评估关键共激活因子（如 EP300/CREBBP）失活对增强子活性的因果影响 | 输入：原始野生型轨道与目标因子置零后的虚拟扰动轨道；输出：两路预测活性及其差值 | 在实测活性下降的增强子上比较扰动前后的共因子嵌入位移，识别与目标因子协同作用的辅助调控因子 | `general_ft_model.py` + `perturbation`；**已接入**（`starr`） |
| **6. EZH2 位点功能分类** | 区分经典抑制型（伴随 H3K27me3 修饰）与非经典型 EZH2 结合位点 | 输入：EZH2 结合区间（移除全部 203 条 H3K27me3 轨道防标签泄漏）；输出：经典/非经典二分类概率 | 分别聚合两类位点的平均因子嵌入，按各因子与 EZH2 的余弦相似度及组间差值排序，发现两类通路的特异性共因子 | `general_ft_model.py` + `ignore`；**已接入**（`ezh2`） |
| **7a. 基因表达变化预测（GEP）** | 预测细胞转分化（如成纤维细胞向成肌细胞）过程中的基因表达量变化 | 输入：TSS 中心及左右各 4 个参考 1 kb 窗口（共 9 窗分别编码后做最大池化）；输出：`log1p(TPM)` 表达差值 | 对比上调组与表达稳定组的调控因子平均嵌入余弦相似度（由低到高排序），识别驱动细胞状态转换的关键调控因子 | `gep_ft_model.py` + `PoolFlankWindow`；**已接入**（`gep`） |
| **7b. 染色质可及性变化预测** | 预测细胞状态转换过程中局部顺式调控元件的染色质开放度变化 | 输入：单 1 kb 参考区间（合并峰区与 TSS 周边背景）；输出：`log2(1+signal)` 可及性差值 | 对比开放度显著上升组与稳定组的因子嵌入差异，可与表达变化任务的因子排序联合定位核心主调控因子 | `general_ft_model.py`；未接入（低优先） |

已接入 Benchmark 的五项任务的具体配置、样本划分、防泄漏审计与实测基线，详见[统一 Benchmark 评测体系](./benchmark.md)。

## 3. 端到端张量维度流

以下展示当前已接入 Benchmark 的五项任务在模型内部的核心张量形状流转（全轨道长度 6,391；EZH2 排除 H3K27me3 后为 6,188；STARR-seq 仅保留转录调控因子后为 3,334）：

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

    ENC -->|"Cistrome 结合信号补全"| PRM["PromptFTModel<br/>拼接目标因子 + DNase prompt + 区间向量 → PromptHeader"]
```

## 4. 关键源码模块索引

| 模块 | 仓库相对路径与行号 | 核心实现细节与工程注意点 |
| --- | --- | --- |
| 编码器主干 | `chrombert/base/model.py:L8-L83` | `freeze(trainable=2)` 仅解冻末两层；`attn_weight` 仅控制是否返回注意力矩阵，不影响主计算。 |
| 手写 GELU | `chrombert/base/utils/gelu.py:L6-L12` | 使用手写多项式公式实现 tanh 近似 GELU，在混合精度下会触发隐式精度提升（性能剖析见 [EXP-001](./experiments/EXP-001-gelu-builtin.md)）。 |
| FFN 子层 | `chrombert/base/utils/feed_forward.py:L5-L16` | 两层线性变换串联 GELU 与 Dropout；激活输出精度变化会直接影响降维层 `w_2` 的输入拷贝行为。 |
| 手写 LayerNorm | `chrombert/base/utils/layer_norm.py:L5-L17`<br>`chrombert/finetune/model/utils/layer_norm.py` | 保留 `a_2`、`b_2` 命名；前向计算无偏样本标准差，单次归一化拆分为多步逐元素运算（对照结果见 [EXP-002](./experiments/EXP-002-layernorm-builtin.md)）。 |
| 编码器残差连接 | `chrombert/base/utils/sublayer.py:L5-L24` | Pre-LN 模式：先执行层归一化再送入子层，随后叠加残差 Dropout。 |
| 因子聚合管理 | `chrombert/finetune/model/utils/emb_manager.py:L5-L41` | 读取轨道掩码矩阵按因子归一化，通过矩阵乘将轨道维聚合为调控因子维 `F`。 |
| 通用预测头 | `chrombert/finetune/model/utils/general_header.py:L6-L43` | 经两层残差块压缩至 768 通道后接单通道卷积与 ReLU；全负输出会触发不可逆失活（故障诊断见 [PM-001](./postmortems/PM-001-gep-header-dead-relu.md)）。 |
| GEP 预测头选择 | `chrombert/finetune/model/gep_ft_model.py:L33-L50` | 默认关闭零膨胀选项，因此直接实例化通用预测头而非专用 `GepHeader`。 |
| 多窗口池化 | `chrombert/finetune/model/utils/pool_flank_window.py:L7-L47` | 默认串行循环 9 次编码器；源码第 39–43 行预留了 `parallel_embedding=True` 展平合批分支（待实测验证）。 |
| 预测头残差块 | `chrombert/finetune/model/utils/residual_block.py:L5-L26` | 单块包含线性层、ReLU、线性层、LayerNorm、Dropout、跳跃连接与尾部 ReLU。 |
| eQTL 双路模型 | `chrombert/finetune/model/prompt_dna_model.py:L11-L64`<br>`chrombert/finetune/model/utils/prompt_header.py:L5-L39` | 序列适配器、ChromBERT 特征头与融合头合计串联 8 层双 ReLU 残差块。 |

> 导航：[返回总目录](./README.md) · 上一章：[development](./development.md) · 下一章：[benchmark](./benchmark.md)
