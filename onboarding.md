# 运行环境与快速上手

本页记录 ChromBERT 评测与实验使用的服务器环境、共享工作区目录约定、常用运行与验收命令以及日常运行规范。

## 本页目录

- [1. 标准运行环境与硬件基线](#1-标准运行环境与硬件基线)
- [2. 共享工作区目录契约](#2-共享工作区目录契约)
- [3. 常用命令](#3-常用命令)
- [4. 单次运行归档目录结构](#4-单次运行归档目录结构)
- [5. 模型改造上手流程](#5-模型改造上手流程)
- [6. 运行与安全规范](#6-运行与安全规范)

## 1. 标准运行环境与硬件基线

| 项目 | 当前约定规格 |
| --- | --- |
| 运行主机 | 实验室 GPU 服务器（`zhanglab4`） |
| 正式评测显卡 | `1× NVIDIA A100-PCIE-40GB`（单卡独占运行，禁止同卡混跑） |
| 容器与软件栈 | 实验室固定 Docker 镜像：`PyTorch 2.0.1`、`CUDA 11.7`、`FlashAttention 2.3.2`、`Lightning 2.0.4` |
| 任务附加工具 | `EZH2` 与 `Cistrome` 依赖 `BEDTools`；`check` 在宿主机缺依赖时自动借用 CPU 容器复核 |
| 固定上游提交 | `10589002597a9ef06613ed41b6ee83e8dd565c25`（打包时由 Git 导出并记录） |

## 2. 共享工作区目录契约

运行 Benchmark 前，在仓库根目录设置共享工作区环境变量（所有资产与运行包均以**只读**方式挂载进实验容器）：

```bash
export BENCHMARK_WORKSPACE=/absolute/path/to/shared/chrombert
```

| 子目录 | 用途与内容 |
| --- | --- |
| `$BENCHMARK_WORKSPACE/assets/hg38_1kb/` | 信号矩阵 HDF5（`hg38_6k_1kb.hdf5`，~12.75–13.40 GiB）<br>参考 BED 与轨道元数据<br>预训练与官方任务权重、`dnabert2-117m` 离线快照<br>UCSC `hg38ToHg19.over.chain.gz`、Cistrome 25 万抽样清单 `MAZ_K562_sample250k_ids.csv` |
| `$BENCHMARK_WORKSPACE/cache/` | 从官方 `demo.tar.gz` 提取的中间输入缓存（如 `cache/official-gep/`、`cache/official-demo/`） |
| `$BENCHMARK_WORKSPACE/bundles/` | 每次运行生成的不可变运行包（含导出的上游模型源码、配置与依赖校验） |
| `$BENCHMARK_WORKSPACE/runs/benchmark/` | 每次运行的完整归档目录（配置、划分、预测、权重、Profiler trace、验收记录与日志） |

如需首次从官方 `demo.tar.gz` 准备输入缓存，可按 `benchmarks/README.md` 执行提取与审计：

```bash
python3 benchmarks/benchmark.py extract-gep "$BENCHMARK_WORKSPACE/cache/demo.tar.gz" \
  --destination "$BENCHMARK_WORKSPACE/cache/official-gep"

python3 benchmarks/benchmark.py extract-demo "$BENCHMARK_WORKSPACE/cache/demo.tar.gz" \
  --destination "$BENCHMARK_WORKSPACE/cache/official-demo"
```

## 3. 常用命令

所有评测与验收均从 `ChromBERT` 仓库根目录经 `benchmarks/benchmark.py` 统一入口执行。

### 3.1 环境预检与正式基线运行

```bash
# 1. 环境与输入 SHA-256 预检（检查缺失文件、依赖、GPU 型号及软件版本，不跑训练）
python3 benchmarks/benchmark.py launch ezh2 --mode preflight \
  --workspace "$BENCHMARK_WORKSPACE" --gpu <IDLE_GPU_ID>

# 2. 运行正式端到端基线（默认 --mode full，关闭 Profiler，后台 Docker 容器执行）
python3 benchmarks/benchmark.py launch ezh2 --mode full \
  --workspace "$BENCHMARK_WORKSPACE" --gpu <IDLE_GPU_ID>
```

### 3.2 运行优化变体对照与 Profiler 采样

运行优化变体或采集性能剖析时，统一复用已归档的基线运行目录，以确保数据划分、软硬件环境与基线完全对齐：

```bash
# 3. 复用基线划分，运行优化变体全流程端到端对照
python3 benchmarks/benchmark.py launch ezh2 --mode full \
  --variant gelu-builtin \
  --from-run "$BENCHMARK_WORKSPACE/runs/benchmark/<baseline_run_dir>" \
  --workspace "$BENCHMARK_WORKSPACE" --gpu <IDLE_GPU_ID>

# 4. 仅采集小窗口 Profiler trace（有训练的任务在首次优化器更新后停止，推理至多 8 批）
python3 benchmarks/benchmark.py launch ezh2 --mode profile-only \
  --variant gelu-builtin \
  --from-run "$BENCHMARK_WORKSPACE/runs/benchmark/<baseline_run_dir>" \
  --workspace "$BENCHMARK_WORKSPACE" --gpu <IDLE_GPU_ID>

# 5. 短跑模式（当前支持 eqtl、starr：每划分 16 条记录，训练 1 轮）
python3 benchmarks/benchmark.py launch eqtl --mode smoke \
  --workspace "$BENCHMARK_WORKSPACE" --gpu <IDLE_GPU_ID>
```

### 3.3 结果验收与 CPU 回归测试

```bash
# 6. 独立复算指标验收（可传入运行目录或其 result/ 子目录）
python3 benchmarks/benchmark.py check "$BENCHMARK_WORKSPACE/runs/benchmark/<run_dir>"

# 7. CPU 契约与回归单测（需 NumPy、pandas、SciPy、scikit-learn）
PYTHONPATH=benchmarks python3 -B -m unittest discover -s benchmarks/tests -v
```

## 4. 单次运行归档目录结构

每次通过 `benchmark.py launch` 启动的运行都会在 `$BENCHMARK_WORKSPACE/runs/benchmark/<run_id>/` 生成以下标准产物：

| 文件 / 路径 | 说明 |
| --- | --- |
| `exit_code` | 容器退出码（成功为 `0`） |
| `run.log` | 完整标准输出与错误日志 |
| `result/status.json` | 运行状态与验收标记（`verified` 等） |
| `result/config.json` | 本次生效配置、随机种子、变体元数据及实际可见物理 GPU UUID |
| `result/metrics.json` | 阶段墙钟耗时、推理吞吐、GPU 峰值已分配/预留显存、CPU RSS 峰值、输入/产物体积 |
| `result/split_manifest.json` | 数据来源、样本计数、重叠审计及划分 SHA-256（eQTL / STARR-seq 等） |
| `result/splits/` | 持久化保存的训练/验证/测试划分清单 |
| `result/test_predictions.csv` | 逐样本测试预测值与真实标签 |
| `result/regulator_rankings.csv` | 可解释性因子排名（`ezh2`、`gep-all`、`gep-sampled`） |
| `result/check.json` | 独立复算验收结果（逐行匹配检查 + `1e-6` 容差核验） |
| `result/*_trace.json` / `*_operators.txt` | Profiler 模式产出的时间线与算子统计（仅 `profile` / `profile-only`） |

## 5. 模型改造上手流程

无论计划替换局部算子还是重构网络结构，都遵循同一套低侵入接入与闭环验证流程：

1. **按改动幅度选定接入方式**：所有改造均保持上游模型源码目录零修改。仅替换局部激活函数、归一化层或预测头模块时，通过运行时变体注入接入；涉及增减编码器层数、裁剪轨道词表或重构网络拓扑时，通过独立模型来源接口注册。
2. **先跑本地 CPU 契约单测**：提交 GPU 任务前，先执行一遍 CPU 回归测试，几秒内即可确认新变体的挂载、异常还原与评测接口未破坏既有契约。
3. **小样本冒烟与同划分基线对照**：先用短跑模式或抽样任务验证前反向与预测导出畅通，再指定一份已验收的全 BF16 原版基线归档运行完整对照并执行自动复算验收；若发现耗时或显存异常，再用局部 Profiler 定位具体算子与存活张量。
4. **无论成败归档入库**：经基准验证有效的改进新增实验台账，遇到训练坍缩、精度异常或环境踩坑新增排障复盘，确立长期工程边界时新增决策记录。

| 改造类型 | 典型场景 | 代码接入位置 | 运行调用方式 |
| --- | --- | --- | --- |
| **局部算子 / 模块替换** | 替换激活函数、归一化层、预测头局部组件 | `benchmarks/variants.py`（继承 `ComparisonVariant` 并注册至 `VARIANTS`） | `--variant <新变体名> --from-run <original_基线目录>` |
| **网络拓扑 / 词表重构** | 接入 4 层 3K 轻量化模型、修改注意力结构或输入表征 | `benchmarks/model_sources.py`（注册新模型来源）+ `benchmarks/configs/*.json` | 按新增配置名执行 `benchmark.py launch` |

## 6. 运行与安全规范

1. **严禁同卡混跑**：正式计时对照必须独占整张空闲 GPU，统一经带 GPU 队列锁的官方启动入口拉起，严禁在实验进行中向同一张卡手动启动诊断容器。
2. **严禁直接修改上游模型源码**：局部算子对比一律通过运行时变体注入实现，网络结构重构通过模型来源接口接入（参见 [ADR-001](./decisions/ADR-001-runtime-patch-over-fork.md)），保证历史基线与官方权重随时可复现。
3. **分支与合并规范**：新增实验代码或手册记录统一在独立分支或个人 Fork 仓库上完成后发起合并请求，合并前确认本地校验通过；个人临时连接脚本与草稿文件不纳入版本库。
4. **文档脱敏与资产隔离规范**：手册仓库严禁提交任何密码、Token、真实公网连接信息或受控原始数据；大体积模型权重、信号矩阵与原始 trace 一律留存服务器工作区，文档中仅引用运行编号与校验摘要。


> 导航：[返回总目录](./README.md) · 下一章：[architecture](./architecture.md)