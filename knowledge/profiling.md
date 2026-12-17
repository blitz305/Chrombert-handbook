# Profiler 性能剖析指南

做性能优化时，标准节奏是先运行完整模式拿到可信的端到端耗时与显存，再借助 Profiler 回答两个核心问题：**时间到底花在哪些算子上**、**显存峰值时刻究竟被哪些张量占着**。

## 本页目录

- [1. 采样模式选择：日常用 profile-only 即可](#1-采样模式选择日常用-profile-only-即可)
- [2. 结果排查顺序：按步打开三类产物](#2-结果排查顺序按步打开三类产物)
- [3. 读数注意事项与深度拆解思路](#3-读数注意事项与深度拆解思路)

## 1. 采样模式选择：日常用 `profile-only` 即可

评测框架提供三种 Profiler 采集模式，日常定位算子与显存瓶颈几乎只需要 **`profile-only`**：

- **`profile-only`（最常用）**：复用一次已验收基线的划分和权重，几分钟就能出结果。训练只跑完第 1 次参数更新即停（仅采集最后 1–2 个微批次）；推理最多跑 8 批，前 4 批预热，只记录第 5–8 批。五项标准任务全部支持。
- **`profile`**：跑完整端到端流程的同时顺带采一小段 trace（支持 GEP、EZH2 训推全流程，以及 Cistrome 结合信号补全、eQTL 推理）。
- **`smoke-profile`**：仅用于 eQTL 极小样本（16 条）快速验证采集流程本身是否正常。

> **注意**：开启 Profiler 会引入明显的追踪开销，**绝不能拿 `profile` 或 `profile-only` 的运行时间去做端到端速度对比**；正式测速一律使用 `--mode full`（参见 [统一测量与验收口径](../benchmark.md#2-统一测量与验收口径)）。

对比原版与优化变体时，基于同一份已验收基线各跑一次 `profile-only`：

```bash
# 1. 采集原版基线的局部 trace
python3 benchmarks/benchmark.py launch ezh2 --mode profile-only \
  --from-run "$BENCHMARK_WORKSPACE/runs/benchmark/<verified_baseline_run>" \
  --workspace "$BENCHMARK_WORKSPACE" --gpu <IDLE_GPU_ID>

# 2. 采集优化变体的局部 trace（同划分、同权重，直接对比）
python3 benchmarks/benchmark.py launch ezh2 --mode profile-only \
  --variant gelu-builtin \
  --from-run "$BENCHMARK_WORKSPACE/runs/benchmark/<verified_baseline_run>" \
  --workspace "$BENCHMARK_WORKSPACE" --gpu <IDLE_GPU_ID>
```

## 2. 结果排查顺序：按步打开三类产物

运行结束后，框架会自动对编码器、注意力、前馈层、激活层、预测头与数据加载等待分段计时。进入结果目录后按下面顺序排查即可：

1. **先看 `training_operators.txt` / `inference_operators.txt`（直观的文本汇总表）**
   - 文件前半段按模块汇总了各部分的调用次数和耗时，能立刻看出主要开销落在注意力、前馈层、预测头还是数据读取。
   - 文件后半段列出了最耗时的前 25 个底层算子，扫一眼即可识别常见性能问题：

| 在 Top-25 算子或模块表里看到 | 通常意味着什么问题 |
| --- | --- |
| `ampere_sgemm` 排在最前面 | 矩阵乘没有走 BF16 Tensor Core，掉回了慢速 FP32（检查训练或推理是否漏开混合精度） |
| 大量 `aten::copy_` 或 `_to_copy` | 前后算子精度不一致，触发了整张量的隐式 `BF16 ↔ FP32` 拷贝 |
| 单个激活或归一化拆出多个 `mul` / `add` / `pow` | 算子未融合，反复读写显存（例如 [EXP-001](../experiments/EXP-001-gelu-builtin.md) 中的手写 GELU） |
| `data_wait` 耗时明显偏高 | GPU 在等 DataLoader 读盘或 CPU 预处理 |

2. **再看 `metrics.json` 里的 `profiling` 字段**
   - 除了结构化的模块耗时外，该字段还记录了传进前馈激活层的真实张量精度和形状（`gelu_inputs`），可直接核实模型实际跑在 `bfloat16` 还是意外升成了 `float32`。

3. **需要细查时间线时，打开 `training_trace.json` / `inference_trace.json`**
   - 直接把文件拖进浏览器里的 `https://ui.perfetto.dev`（或 Chrome 地址栏输入 `chrome://tracing`），即可看到按时间排列的 CPU / GPU 彩色时间轴，直观定位 GPU 空转气泡或某一步突然拉长的原因。

## 3. 读数注意事项与深度拆解思路

- **模块耗时会嵌套重叠，不能直接相加**：算子表里 `encoder` 的耗时已经包含内部的 `attention` 与 `feed_forward`，而 `feed_forward` 又包含 `ffn_gelu`；评估占比时切勿将父子模块直接求和。
- **精算单个模块触发了哪些 GPU kernel**：文字汇总表会把全网所有的乘法、加法混在一起统计。需要精拆某个模块的具体核函数开销时，可从 `trace.json` 筛出该模块时间窗口内发起的 CPU 算子，再按 PyTorch 记录的配对编号（`correlation`）关联对应的 GPU kernel 耗时（实践示例见 [EXP-001 §3.1](../experiments/EXP-001-gelu-builtin.md#31-算子融合与-bf16-隐式升精度连锁效应) 与 [EXP-002 §3](../experiments/EXP-002-layernorm-builtin.md#3-layernorm-核函数与精度分析)）。
- **定位显存峰值时刻的主要占用来源**：训练期间显存随前反向动态起伏，单看峰值数字无法知道是谁占用了显存。可按时间顺序回放 `trace.json` 中的显存分配与释放事件（`[memory]`），在总分配量达到最高峰的一刻统计尚未释放的大块张量，就能精确区分反向激活保留、临时拷贝缓冲与梯度占用（实践示例见 [EXP-001 §3.2](../experiments/EXP-001-gelu-builtin.md#32-训练峰值显存大幅下降的精确拆解)）。

> 导航：[返回总目录](../README.md) · [knowledge/](./README.md) · 下一篇：[gpu-compute-precision](./gpu-compute-precision.md) · 统一评测：[benchmark](../benchmark.md)
