# 待探索线索与路线图

本页汇总从前期性能剖析、算子实验与架构梳理中沉淀出的高价值探索方向，按预期收益与排查紧迫性分为 P0 至 P3 四级。所有改进均须在[统一 Benchmark 评测体系](./benchmark.md)下按相同划分、预测精度与量化可解释性双重标准实测裁决。

## 优先级排序的工程探索清单

| 优先级 | 方向 | 已有实测线索 / 依据 | 下一步最小验证设计 |
| --- | --- | --- | --- |
| **P0** | **新镜像与统一口径全任务基线重测** | 评测框架已升级至 `chrombert-benchmark:v1.1.0`（提交 `f96268c`），其中 `gep`（5 轮 `seed=43`）已在新镜像下完成首轮非坍缩验收（Pearson `0.1808` / R² `+0.0316`），其余四项任务与 `gep-full` 尚无新版全量基线。 | 在 `chrombert-benchmark:v1.1.0` 下补跑 `ezh2`、`cistrome`、`eqtl`、`starr` 与 `gep-full` 的 `original` 完整模式与 `check` 验收，替换历史基线并复测 `gelu-builtin`。 |
| **P0** | **GEP 预测头结构性根治（消除种子依赖）**（[PM-001](./postmortems/PM-001-gep-header-dead-relu.md)） | 实测证实 `lr=5e-5` 加梯度裁剪 `1.0` 在 `seed=43` 下稳定收敛，但在 `seed=42` 下仍于第 0 轮中途失活；`gep` 与 `gep-full` 两级评测配置已定版缓解。 | 在必然复现失活的 `seed=42` 上单变量对照 `LeakyReLU(0.01)` / `GELU` 替换 `GeneralHeader.activation` 或切换 `GepHeader`，确认跨种子稳定不坍缩后彻底关闭 `PM-001`。 |
| **P0** | **接入轻量化模型 ChromBERT-Lite**（4 层 8 头 / 3K 轨道） | 消除前馈层算子瓶颈后，自注意力已占主要阶段 GPU 耗时的 **43%–47%**。将编码器层数与输入轨道数同步减半，有望同时压低耗时、显存与存储开销。 | 在五任务固定划分上同口径对比 3K 模型的预测精度、四任务量化可解释性与资源成本（EZH2 与 STARR-seq 需按 3K 轨道表重对齐掩码）；通过 `benchmarks/model_sources.py` 接入 3K 权重与矩阵。 |
| **P1** | **多种子与新镜像下复核 LayerNorm 变体**（[EXP-002](./experiments/EXP-002-layernorm-builtin.md)） | 旧环境单种子对照中 `original-layernorm` 全任务提速 5.7%–9.3%，但 eQTL AUROC 下降 7.52 个百分点，需区分单种子训练波动与算子数值路径影响。 | 在新版 `eqtl` 三种子（`42 / 43 / 44`）与 `warmup_ratio=0.1` 口径下复测 `original-layernorm` 与 `gelu-layernorm`，同步用 `compare-interpretability` 检验调控因子表征一致性。 |
| **P2** | **GEP 九窗口合批编码** | 4 批样本串行调用编码器 36 次耗时达 `3,574 ms`，源码中已预留将九窗口展平合批前向的开关（尚待验证实际耗时与显存变化）。 | 固定基因清单对比 `parallel_embedding=False` 与 `True` 的训练/推理耗时、显存增量与预测误差（`pool_flank_window.py:L39-L43`）。 |
| **P2** | **STARR-seq 内存内生成扰动** | 双数据加载器分别读取野生型与扰动型输入，4 批推理采样中数据等待累计 `81–152 ms`；预实验已核实内存即时置零与双读取在 721 位点对上 token 0 差异。 | 保留两次模型前向，仅将扰动读取改为内存即时置零，实测全测试集端到端加速。 |
| **P3** | **模型架构与预训练策略消融** | 围绕模型结构与预训练目标开展系统消融：评估层数、宽度与头数冗余度，对比掩码策略、TF 输入表征改进、预训练数据规模与蒸馏压缩。 | 高成本预训练或消融先在 `gep`、`ezh2` 或 4 层小模型筛选假设，通过后再做全量验证。 |

## 近期已并入基准框架

| 完成项 | 代码提交 | 核心变更 |
| --- | --- | --- |
| **标准评测镜像升级与兼容回退** | `a306839` | 离线派生 `chrombert-benchmark:v1.1.0`（PyTorch 2.2.2+cu121 / CUDA 12.1 / FlashAttention 2.4.3.post1 / Lightning 2.5.1 / BEDTools 2.30.0），在 `tasks/eqtl.py` 自动检测 `Triton 2.2.0` 并将冻结 DNABERT-2 回退至内置 PyTorch 注意力 |
| **统一 BF16 AMP、选权、多种子与推理批大小** | `c4fbe3d` | 移除 `cistrome` / `starr` 的 `.bfloat16()` 权重转换并全阶段统一 BF16 AMP；训练任务统一采用验证集最优权重评测；`cistrome` 推理批大小提升至 32（其余任务扩容至 8–16）；`eqtl` 升级为 3 种子 + `warmup_ratio=0.1` |
| **GEP 5 轮收敛定版与 `gep-full` 里程碑配置** | `f96268c` | 将 `gep` 定版为 `seed=43` / 5 epochs / `lr=5e-5` / 梯度裁剪 `1.0`（首轮验收消除坍缩，测试 Pearson `0.1808` / R² `+0.0316`），并新增全量 15,720 / 1,965 / 1,965 基因的 `gep-full` 里程碑评测配置 |
| **四任务标准化量化可解释性体系** | `a7a44ee` | 将 `gep`、`ezh2`、`eqtl`、`starr` 纳入统一的参考因子面板评分、跨运行一致性对比（`compare-interpretability`）、多种子稳定度统计与 `check` 自动复算验收，并全程记录验证历史轨迹 |

> 导航：[返回总目录](./README.md) · 上一章：[benchmark](./benchmark.md) · 优化实验记录：[experiments/](./experiments/README.md)
