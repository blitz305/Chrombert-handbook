# 运行环境与快速上手

本页记录 ChromBERT 评测与实验使用的服务器环境、共享工作区目录约定、常用运行与验收命令以及日常运行规范。

## 本页目录

- [1. 标准运行环境与硬件基线](#1-标准运行环境与硬件基线)
- [2. 共享工作区目录契约](#2-共享工作区目录契约benchmark_workspace)
- [3. 常用命令](#3-常用命令)
- [4. 单次运行归档目录结构](#4-单次运行归档目录结构)
- [5. 运行与安全规范](#5-运行与安全规范)

## 1. 标准运行环境与硬件基线

| 项目 | 当前约定规格 |
| --- | --- |
| 运行主机 | 实验室 GPU 服务器（`zhanglab4`） |
| 正式评测显卡 | `1× NVIDIA A100-PCIE-40GB`（单卡独占运行，禁止同卡混跑） |
| 容器与软件栈 | 实验室固定 Docker 镜像：`PyTorch 2.0.1`、`CUDA 11.7`、`FlashAttention 2.3.2`、`Lightning 2.0.4` |
| 任务附加工具 | `EZH2` 与 `Cistrome` 依赖 `BEDTools`；`check` 在宿主机缺依赖时自动借用 CPU 容器复核 |
| 固定上游提交 | `10589002597a9ef06613ed41b6ee83e8dd565c25`（打包时由 Git 导出并记录） |

## 2. 共享工作区目录契约（`$BENCHMARK_WORKSPACE`）

运行 Benchmark 前，在仓库根目录设置共享工作区环境变量（所有资产与运行包均以**只读**方式挂载进实验容器）：

```bash
export BENCHMARK_WORKSPACE=/absolute/path/to/shared/chrombert
```

| 子目录 | 用途与内容 |
| --- | --- |
| `$BENCHMARK_WORKSPACE/assets/hg38_1kb/` | 信号矩阵 HDF5（`hg38_6k_1kb.hdf5`，~12.75–13.40 GiB）、参考 BED、轨道元数据、预训练与官方任务权重、`dnabert2-117m` 离线快照、UCSC `hg38ToHg19.over.chain.gz`、Cistrome 25 万抽样清单 `MAZ_K562_sample250k_ids.csv` |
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

所有对比变体（如 `gelu-builtin`、`gelu-bf16`、`gelu-layernorm`、`gelu-bf16-layernorm`）必须通过 `--from-run` 指定一个**已归档的基线运行目录**，以复用经过哈希核对的数据划分并校验硬件/软件环境一致性：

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

# 7. CPU 合同与回归单测（需 NumPy、pandas、SciPy、scikit-learn；当前 22/22 全部通过）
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

## 5. 运行与安全规范

1. **严禁同卡混跑**：正式计时对照必须独占整张空闲 GPU，统一经 `benchmark.py launch`（带 GPU 队列锁）启动，严禁在实验进行中手动向同一张卡拉起诊断容器。
2. **严禁直接修改上游模型源码**：算子与混合精度对比实验一律通过 `benchmarks/variants.py` 运行时注入（见 [ADR-001](./decisions/ADR-001-runtime-patch-over-fork.md)），确保所有历史基线与官方 checkpoint 随时可复现。
3. **分支同步规范**：代码与文档仓库同步统一使用 `git pull --ff-only` / `git merge --ff-only` 保持线性提交历史；个人临时连接脚本与草稿文件不纳入版本库。
4. **文档脱敏规范**：本手册仓库严禁提交任何密码、Token（如 GitHub PAT / API Key）、公网 IP / SSH 端口或受控原始数据文件；大体积二进制产物（`.ckpt`、`.h5`、`trace.json`）一律留在服务器 `$BENCHMARK_WORKSPACE`，仅在文档中引用 `run_id` 与校验值。


> 导航：[返回总目录](./README.md) · 下一章：[architecture](./architecture.md)