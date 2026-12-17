# 运行环境与快速上手

本页记录 ChromBERT 评测使用的服务器与容器环境、生信依赖工具、共享工作区目录规范、常用运行命令及日常安全规范。如需新增算子优化变体或修改模型结构，请参阅[模型改造与接入指南](./development.md)。

## 本页目录

- [1. 标准运行环境与依赖工具](#1-标准运行环境与依赖工具)
- [2. 共享工作区目录规范](#2-共享工作区目录规范)
- [3. 常用命令](#3-常用命令)
- [4. 单次运行归档目录结构](#4-单次运行归档目录结构)
- [5. 运行与安全规范](#5-运行与安全规范)

## 1. 标准运行环境与依赖工具

### 1.1 硬件与容器基线

正式评测默认运行在基于官方 `chrombert:v1.1.0` 离线派生的 `chrombert-benchmark:v1.1.0` 镜像中（定义见 `benchmarks/Dockerfile.v1.1.0`），仅额外拷贝 `bedtools v2.30.0` 可执行文件，无需联网即可重建并保证区间交集结果一致。启动器默认分配 64 GiB 共享内存并关闭容器外网访问，可通过 `--image` / `--shm-size` 或环境变量 `BENCHMARK_IMAGE` / `BENCHMARK_SHM_SIZE` 按需覆写。

| 项目 | 当前约定规格 |
| --- | --- |
| 运行主机 | 实验室 GPU 服务器（`zhanglab4`） |
| 正式评测显卡 | `1× NVIDIA A100-PCIE-40GB`（单卡独占运行，禁止同卡混跑） |
| 标准运行镜像 | `chrombert-benchmark:v1.1.0`（离线派生自官方 `chrombert:v1.1.0`，内置 `bedtools v2.30.0`） |
| 核心软件栈 | `Python 3.9.21`、`PyTorch 2.2.2+cu121`、`CUDA 12.1`、`FlashAttention 2.4.3.post1`、`Lightning 2.5.1`、`TorchMetrics 1.7.0`、`Triton 2.2.0`、`Transformers 4.28.1` |
| 固定上游提交 | `10589002597a9ef06613ed41b6ee83e8dd565c25`（打包时由 Git 导出并记录） |
| 独立复算回退 | 宿主机缺少科学计算依赖时，`check` 与 `compare-interpretability` 自动借用标准镜像在 CPU 容器中复核 |

> **兼容说明**：PyTorch 2.2.2 绑定的 `Triton 2.2.0` 移除了 `tl.dot(..., trans_b=...)` 参数；在不改动只读共享资产目录的前提下，`benchmarks/tasks/eqtl.py` 会在加载冻结的外部 DNABERT-2 编码器时自动检测该接口并回退至 DNABERT-2 内置 PyTorch 注意力路径。该回退仅影响冻结的 DNA 序列分支，不影响 ChromBERT 主干的 FlashAttention 2.4.3 加速路径。

如需在离线环境中重建标准评测镜像，可在仓库根目录执行：

```bash
docker build --pull=false -f benchmarks/Dockerfile.v1.1.0 -t chrombert-benchmark:v1.1.0 benchmarks
```

### 1.2 生信与数据依赖工具

除常规深度学习框架外，ChromBERT 的数据预处理、特征读取与结果导出依赖以下生物信息学与大规模矩阵工具：

| 工具 / 库 | 形态 | 核心功能 | 在 ChromBERT 中的具体用途 |
| --- | --- | --- | --- |
| **BEDTools** | 命令行工具 | 对基因组区间（BED / Peak 文件）执行排序、合并与重叠交集运算 | 将实验窄峰文件与人类 1 kb 参考区间表做合并和交集对齐（`merge` / `intersect`），生成 EZH2、Cistrome 结合信号补全及染色质可及性等任务的监督标签 |
| **pybbi**（`bbi`） | Python 库 | 按基因组坐标高效批量读取 BigWig / BigBed 连续信号轨道并计算区间均值 | 在染色质可及性变化等任务准备数据时，提取各 1 kb 参考区间的 DNase / ATAC BigWig 信号强度与全局均值 |
| **pyBigWig**（含 `bioframe`） | Python 库 | 读取参考基因组染色体长度并读写标准 BigWig 信号轨道 | 在 Cistrome 结合信号补全脚本中，将全基因组 1 kb 预测结合概率导出为可直接可视化的 BigWig 文件 |
| **pyfaidx** | Python 库 | 为大规模参考基因组 FASTA 建立轻量随机索引（`.fai`） | 在 eQTL 精细定位任务中，按变异坐标实时切片提取以变异为中心的 1,000 bp 参考与替代等位 DNA 序列 |
| **h5py** | Python 库 | 对超大 HDF5 科学数据文件执行按索引随机切片读取 | 训练与推理时按样本编号按需读取约 13 GiB 的 6K 染色质信号矩阵及预计算嵌入缓存，避免整表载入内存 |

## 2. 共享工作区目录规范

运行 Benchmark 前，在仓库根目录设置共享工作区环境变量（所有静态资产与运行包均以**只读**方式挂载进实验容器）：

```bash
export BENCHMARK_WORKSPACE=/absolute/path/to/shared/chrombert
```

| 子目录 | 来源 | 核心文件与格式 | 用途说明 |
| --- | --- | --- | --- |
| `$BENCHMARK_WORKSPACE/assets/hg38_1kb/` | 人工预置（只读） | `hg38_6k_1kb.hdf5`（HDF5，约 13 GiB）<br>`hg38_6k_1kb_region.bed`（BED）、`config/hg38_6k_meta.json`（JSON）、`config/hg38_6k_factors_list.txt`（TXT）<br>`checkpoint/*.ckpt`（PyTorch 权重）、`checkpoint/dnabert2-117m/`（离线模型目录）<br>`other/hg38.fa` 与 `.fai`（FASTA / 索引）、`config/hg38ToHg19.over.chain.gz`（Chain）<br>`demo/prompt_imputation/MAZ_K562_sample250k_ids.csv`（CSV） | 存放全部共享静态资产：1 kb 全基因组 6K 染色质信号矩阵、参考区间与调控因子元数据、预训练与官方任务权重、离线 DNABERT-2 权重、hg38 参考基因组、坐标转换链以及 Cistrome 结合信号补全的 25 万固定抽样清单 |
| `$BENCHMARK_WORKSPACE/cache/` | 首次脚本提取 | `demo.tar.gz`（官方原始压缩包）<br>`official-gep/`、`official-demo/`（解包后的任务 CSV / BED 输入表） | 缓存官方演示数据包及解包生成的下游任务输入表；当资产目录未预置对应任务表时，通过一次性的提取脚本准备 |
| `$BENCHMARK_WORKSPACE/bundles/` | 运行自动生成（只读归档） | 按次生成的不可变运行包目录（固定 Git 提交导出的 `chrombert/` 源码、`task.json`、官方 Notebook 快照与输入哈希清单） | 锁定单次评测的代码与输入版本并以只读方式挂载进容器，保证历史实验可随时精确复现 |
| `$BENCHMARK_WORKSPACE/runs/benchmark/` | 运行自动生成 | 按 `<run_id>` 组织的结果目录（`run.log`、`exit_code`、`docker_image` 及 `result/` 下的配置、划分、预测、权重、验收与 trace 文件） | 持久化归档每次评测与剖析的完整产物，具体文件说明见第 4 节 |

如需首次从官方 `demo.tar.gz` 准备任务输入缓存，可执行以下命令提取并校验：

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

运行优化变体或采集性能剖析时，统一复用已归档的同环境基线运行目录，以确保数据划分、软硬件环境与基线完全对齐：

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

# 5. 冒烟模式（当前支持 eqtl、starr：每划分 16 条记录，训练 1 轮，单种子）
python3 benchmarks/benchmark.py launch eqtl --mode smoke \
  --workspace "$BENCHMARK_WORKSPACE" --gpu <IDLE_GPU_ID>
```

### 3.3 结果验收、可解释性对比与 CPU 回归测试

```bash
# 6. 独立复算指标与可解释性验收（可传入运行目录或其 result/ 子目录）
python3 benchmarks/benchmark.py check "$BENCHMARK_WORKSPACE/runs/benchmark/<run_dir>"

# 7. 量化对比两次归档的调控因子排名与嵌入一致性（支持 gep / ezh2 / eqtl / starr）
python3 benchmarks/benchmark.py compare-interpretability \
  "$BENCHMARK_WORKSPACE/runs/benchmark/<baseline_run_dir>" \
  "$BENCHMARK_WORKSPACE/runs/benchmark/<candidate_run_dir>"

# 8. CPU 接口与回归单测（需 NumPy、pandas、SciPy、scikit-learn）
PYTHONPATH=benchmarks python3 -B -m unittest discover -s benchmarks/tests -v
```

## 4. 单次运行归档目录结构

每次通过 `benchmark.py launch` 启动的运行都会在 `$BENCHMARK_WORKSPACE/runs/benchmark/<run_id>/` 生成以下标准产物：

| 文件 / 路径 | 说明 |
| --- | --- |
| `exit_code` | 容器退出码（成功为 `0`） |
| `run.log` | 完整标准输出与错误日志（含逐次验证指标打印） |
| `docker_image` | 本次实际使用的镜像名称与 SHA-256 摘要 |
| `result/status.json` | 运行状态与验收标记（`complete` / `verified` 等） |
| `result/config.json` | 本次生效配置、随机种子、变体元数据、软件栈版本及实际可见物理 GPU UUID |
| `result/metrics.json` | 阶段墙钟耗时、推理吞吐、GPU 峰值已分配/预留显存、CPU RSS 峰值、验证历史轨迹、多种子汇总与可解释性量化汇总 |
| `result/split_manifest.json` | 数据来源、样本计数、重叠审计及划分 SHA-256（eQTL / STARR-seq） |
| `result/splits/` | 持久化保存的训练/验证/测试划分清单 |
| `result/checkpoints/` | 验证集最优权重（单种子 `tutorial-best-validation.ckpt` / `tutorial-selected.ckpt`；多种子 `seed-*-selected.ckpt`）及按配置保留的末轮权重 |
| `result/test_predictions*.csv` | 逐样本测试预测值与真实标签（`eqtl` 按种子输出 `test_predictions_seed_{42,43,44}.csv`） |
| `result/regulator_rankings*.csv`<br>`result/regulator_means*.npz` | 四项微调任务（`gep`、`ezh2`、`eqtl`、`starr`）的可解释性调控因子排名表与分组均值嵌入压缩包（`eqtl` 按种子分别归档） |
| `result/check.json` | 独立复算验收结果（预测逐行匹配与 `1e-6` 容差核验、多种子统计及可解释性汇总复算） |
| `result/*_trace.json` / `*_operators.txt` | Profiler 模式产出的时间线与算子统计（仅 `profile` / `profile-only`） |

## 5. 运行与安全规范

1. **严禁同卡混跑**：正式计时对照必须独占整张空闲 GPU，统一经带 GPU 队列锁的官方启动入口执行，严禁在实验进行中向同一张卡手动启动诊断容器。
2. **严禁直接修改上游模型源码**：局部算子对比一律通过运行时变体注入实现，网络结构重构通过模型来源接口接入（详见[模型改造与接入指南](./development.md)与 [ADR-001](./decisions/ADR-001-runtime-patch-over-fork.md)），保证历史基线与官方权重随时可复现。
3. **分支与合并规范**：新增实验代码或手册记录统一在独立分支或个人 Fork 仓库上完成后发起合并请求，合并前确认本地校验通过；个人临时连接脚本与草稿文件不纳入版本库。
4. **文档脱敏与资产隔离规范**：手册仓库严禁提交任何密码、Token、真实公网连接信息或受控原始数据；大体积模型权重、信号矩阵与原始 trace 一律留存服务器工作区，文档中仅引用运行编号与校验摘要。

> 导航：[返回总目录](./README.md) · 下一章：[development](./development.md) · 模型架构：[architecture](./architecture.md)
