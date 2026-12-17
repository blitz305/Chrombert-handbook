# 模型改造与接入指南

本页面向计划对 ChromBERT 进行算子优化、模块替换或架构重构的开发者，说明如何在不改动上游参考代码的前提下接入新模型变体，并走通本地单测、同划分基线对照、量化可解释性比对与结果归档的完整验证流程。

## 本页目录

- [1. 改造接入方式选择](#1-改造接入方式选择)
- [2. 运行时变体注入机制](#2-运行时变体注入机制)
- [3. 标准开发与验证流程](#3-标准开发与验证流程)
- [4. 实验归档与合并清单](#4-实验归档与合并清单)

## 1. 改造接入方式选择

围绕 ChromBERT 开展的所有模型改造均遵守「上游模型源码目录零修改」原则（设计依据见 [ADR-001](./decisions/ADR-001-runtime-patch-over-fork.md)），从而确保官方原版基线与历史权重随时可复现。依据改动幅度，开发入口分为两条清晰路径：

- **局部算子或模块替换**：适用于替换激活函数、归一化层、预测头局部组件等不改变网络整体拓扑的实验。通过评测框架的运行时变体注入机制集中注册，无需维护独立代码分支。
- **网络拓扑或输入词表重构**：适用于接入轻量化模型（例如 4 层 3K 轨道结构）、修改注意力机制或重建预训练词表与数据管线的大改型实验。通过正式的模型来源接口注册独立模型定义，并配合新任务配置接入评测。

| 改造类型 | 典型场景 | 代码接入位置 | 运行调用方式 |
| --- | --- | --- | --- |
| **局部算子 / 模块替换** | 替换激活函数、归一化层、预测头局部组件 | `benchmarks/variants.py`（继承 `ComparisonVariant` 并注册至 `VARIANTS`） | `--variant <新变体名> --from-run <原版基线目录>` |
| **网络拓扑 / 词表重构** | 接入 4 层 3K 轻量化模型、修改注意力结构或输入表征 | `benchmarks/model_sources.py`（注册至 `MODEL_SOURCES`）+ `benchmarks/configs/*.json` | `benchmark.py launch <新配置名> --mode full` |

## 2. 运行时变体注入机制

评测框架已将全部五项任务的训练、推理与可解释性提取统一固定在 **BF16 混合精度（AMP）** 下执行（统一保留 FP32 主权重并由 `torch.autocast` 调度，不再额外将模型整体转为 BF16 权重）；因此，运行时变体机制只聚焦于 ChromBERT 基础模型自身的算子与模块改造。当启动器激活某个变体时，会在任务运行上下文内临时替换目标类，并在正常结束或异常退出时自动恢复上游原始定义。

为避免破坏官方检查点兼容性，凡涉及可学习参数的替换模块，必须严格沿用原版参数键名与数值偏置约定，确保官方预训练权重与下游任务权重可以直接零转换加载。

### 运行时注入挂载点

| 替换维度 | 上游挂载目标 | 注入实现 / 上下文 | 权重兼容约定 |
| --- | --- | --- | --- |
| **GELU 激活** | `chrombert.base.utils.feed_forward.GELU` | `partial(torch.nn.GELU, approximate="tanh")` | 无可学习参数 |
| **LayerNorm 归一化** | `chrombert.base.utils.sublayer.LayerNorm`<br>`chrombert.finetune.model.utils.residual_block.LayerNorm` | `BuiltinLayerNorm`（将输入对齐 `a_2.dtype` 后调用 `F.layer_norm`） | 保留 `a_2`、`b_2` 键名与 `eps=1e-6`，100% 兼容官方 `state_dict` |

### 已注册变体清单

| 变体名 | 内置 tanh GELU | 内置 `F.layer_norm` | 主要用途与实测记录 |
| --- | :---: | :---: | --- |
| `original` | — | — | 官方原版模型基线（手写 GELU + 手写 LayerNorm） |
| `gelu-builtin` | ✓ | — | 内置 tanh GELU 替换（`--gelu builtin` 为兼容别名，见 [EXP-001](./experiments/EXP-001-gelu-builtin.md)） |
| `original-layernorm` | — | ✓ | 单因素对照：保留原版 GELU，仅替换为内置 `F.layer_norm`（见 [EXP-002](./experiments/EXP-002-layernorm-builtin.md)） |
| `gelu-layernorm` | ✓ | ✓ | 组合对照：内置 tanh GELU + 内置 `F.layer_norm` |

## 3. 标准开发与验证流程

新增任何模型变体或架构改造后，按以下四步完成从本地验证到正式基准验收的完整流程：

1. **执行本地 CPU 接口与回归单测**：提交 GPU 任务前先在本地运行 CPU 单元测试，几秒内即可校验新变体的挂载逻辑、异常还原行为以及归档、复算与可解释性接口是否完好。
2. **开展轻量预检与冒烟验证**：先执行环境与输入校验预检，必要时在支持冒烟模式（`smoke`）的任务（`eqtl`、`starr`）上验证前反向、预测导出与可解释性提取畅通，避免直接占用整卡长时间无效运行。
3. **复用同环境原版基线运行端到端对照**：在独占单卡上指定一份**同一镜像与同一软件栈**下已验收的原版基线归档目录，运行完整模式并完成独立复算验收。启用 `--from-run` 且基线含可解释性归档时，运行器会自动在 `metrics.json` 中记录与基线的因子排名和嵌入一致性比对；也可随时用独立命令对比任意两次归档（验收与可解释性口径见 [benchmark §2](./benchmark.md#2-统一测量与验收口径) 与 [§5](./benchmark.md#5-标准化可解释性量化评测体系)）。
4. **按需采集局部 Profiler 归因**：若观察到耗时、显存或数值表现与预期不符，基于同一基线运行局部性能剖析定位算子瓶颈与峰值显存来源（详见 [Profiler 性能剖析指南](./knowledge/profiling.md)）。

```bash
# 1. 本地 CPU 接口与回归单测
PYTHONPATH=benchmarks python3 -B -m unittest discover -s benchmarks/tests -v

# 2. 复用同环境已验收原版基线划分，运行完整端到端对照（关闭 Profiler）
python3 benchmarks/benchmark.py launch ezh2 --mode full \
  --variant <new-variant> \
  --from-run "$BENCHMARK_WORKSPACE/runs/benchmark/<verified_baseline_run>" \
  --workspace "$BENCHMARK_WORKSPACE" --gpu <IDLE_GPU_ID>

# 3. 独立复算指标与可解释性验收
python3 benchmarks/benchmark.py check "$BENCHMARK_WORKSPACE/runs/benchmark/<new_run_dir>"

# 4. 独立量化对比基线与变体的调控因子排名与嵌入一致性
python3 benchmarks/benchmark.py compare-interpretability \
  "$BENCHMARK_WORKSPACE/runs/benchmark/<verified_baseline_run>" \
  "$BENCHMARK_WORKSPACE/runs/benchmark/<new_run_dir>"

# 5. 仅在需要算子与显存归因时采集局部 Profiler trace
python3 benchmarks/benchmark.py launch ezh2 --mode profile-only \
  --variant <new-variant> \
  --from-run "$BENCHMARK_WORKSPACE/runs/benchmark/<verified_baseline_run>" \
  --workspace "$BENCHMARK_WORKSPACE" --gpu <IDLE_GPU_ID>
```

## 4. 实验归档与合并清单

无论改造结果是全任务通过、部分任务受限还是最终放弃，均需沉淀为可追溯的团队记录：

- **记录归档**：性能与精度对照归入 [优化实验记录](./experiments/README.md)（`EXP-NNN`）；若暴露训练坍缩、精度回退或环境缺陷，归入 [故障与失败复盘](./postmortems/README.md)（`PM-NNN`）；若确立新的长期工程边界，归入 [工程决策记录](./decisions/README.md)（`ADR-NNN`）；具备跨任务迁移价值的方法论提炼至 [通用工程知识](./knowledge/README.md)。
- **提交前校验**：新增或修改手册文档后，在手册仓库根目录执行 `python3 scripts/check_handbook.py` 确保退出码为 `0`，再在独立分支或 Fork 仓库发起合并请求（详细模板与标签规范见 [协作规范与记录模板](./contributing/README.md)）。

> 导航：[返回总目录](./README.md) · 上一章：[onboarding](./onboarding.md) · 下一章：[architecture](./architecture.md)
