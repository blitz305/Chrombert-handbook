# 待探索线索与路线图

本页汇总从前期 Profiler 分析、算子实验与论文/源码梳理中沉淀出的高价值优化线索，按「预期收益 × 排查紧迫性」分为 `P0–P3` 四级。所有改进均须在 [统一 Benchmark 评测体系](./benchmark.md) 下按相同划分与验收标准实测裁决。

## 优先级排序的工程探索清单

| 优先级 | 方向 | 已有实测线索 / 依据 | 下一步最小验证设计 |
| --- | --- | --- | --- |
| **P0** | **接入轻量化模型 ChromBERT-Lite**（4 层 8 头 / 3K 轨道） | 在内置 GELU 与 LayerNorm 落地后，自注意力已占主要阶段 GPU 耗时的 **43%–47%**。ChromBERT-Lite 将编码器层数与输入轨道序列长度同步减半，有望同时压低耗时、显存与存储开销。 | 通过 `benchmarks/model_sources.py` 接入 3K 权重、信号矩阵与元数据（EZH2/STARR 需按 3K 轨道表重对齐掩码），在五任务固定划分上同口径对比精度、可解释性与资源成本。 |
| **P0** | **修复 GEP 预测头 dead ReLU 坍缩**（[PM-001](./postmortems/PM-001-gep-header-dead-relu.md)） | 已排除 GELU 与 LayerNorm 根因；在历史失活 checkpoint 上临时改 `LeakyReLU(0.01)` 已实证卷积梯度从 `0` 恢复至 `0.0683`。 | 先在 `gep-sampled` 上单变量对照：① `GeneralHeader.activation` 换为 `LeakyReLU(0.01)` 或 `GELU`；② 降低学习率/延长 warmup；③ 启用 `gep_zero_inflation=True`（`GepHeader`）。记录各步卷积输出正值比例轨迹。 |
| **P1** | **规避纯 BF16 推理外层冗余 `autocast`** | Cistrome / STARR 模型权重本已转为 `bfloat16`，再套 `torch.autocast("cuda", bfloat16)` 会触发 `F.layer_norm` 强升 FP32 并在 `Wqkv`/`w_1` 前新增 `3.00 ms/窗口` `_to_copy` 开销与 +9–21 MiB 显存。 | 在 `variants.py` / `runner.py` 检测模型主干权重为 `torch.bfloat16` 时自动跳过外层 `autocast`，在 `cistrome-sampled` 与 `starr` 复测推理耗时、显存及逐区间数值一致性。 |
| **P1** | **Cistrome 推理增大 `batch_size`** | 消除算子瓶颈后，250,000 次 `batch_size=1` 串行内核启动与 CPU 同步成为主要墙钟耗时，而当前推理峰值显存仅 **0.260 GiB**（40 GB A100 余量极大）。 | 固定 25 万抽样清单，对比 `batch_size = 1 / 8 / 32 / 64` 的吞吐、显存峰值与逐区间输出误差。 |
| **P2** | **GEP 九窗口合批编码** | 4 批串行调用编码器 36 次耗时 `3,574 ms`；源码 `pool_flank_window.py:L39-L43` 已内置 `parallel_embedding=True` 展平合批分支（尚未验证）。 | 固定相同基因清单对比 `parallel_embedding=False` vs `True` 的训练/推理耗时、显存增量与逐基因预测误差。 |
| **P2** | **STARR-seq 内存内生成扰动** | 双 DataLoader 分别读取野生型与扰动型输入，在 4 批推理采样中 `data_wait` 累计 `81–152 ms`；此前预实验已核实内存改写与双读取在 721 位点对上 token 0 差异。 | 保留两次模型前向，仅将扰动读取改为内存即时置零，实测全测试集端到端加速。 |
| **P3** | **模型架构与预训练策略消融** | 围绕模型结构与预训练目标开展系统消融：评估 Transformer 层数/宽度/头数冗余度、masking 策略对组合染色质关系学习的影响、TF 输入表征改进、预训练数据规模与蒸馏压缩。 | 高成本预训练/消融先在 `gep-sampled`、`ezh2` 或 4 层小模型筛选假设，通过后再做全量验证。 |


> 导航：[返回总目录](./README.md) · 上一章：[benchmark](./benchmark.md) · 实验台账：[experiments/](./experiments/README.md)