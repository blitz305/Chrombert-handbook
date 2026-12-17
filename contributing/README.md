# 协作规范与记录模板

本页规定 ChromBERT Engineering Handbook 的文件命名、元数据字段、证据分级、安全脱敏规范与提交前校验流程。

## 1. 文件命名与存放规范

| 文档类型 | 存放路径 | 命名规范 | 模板 |
| --- | --- | --- | --- |
| 优化实验记录 | `experiments/` | `EXP-NNN-<short-slug>.md`（顺序递增编号） | [experiment.md](./templates/experiment.md) |
| 故障与失败复盘 | `postmortems/` | `PM-NNN-<short-slug>.md` | [postmortem.md](./templates/postmortem.md) |
| 工程决策记录 | `decisions/` | `ADR-NNN-<short-slug>.md` | [adr.md](./templates/adr.md) |
| 通用工程知识 | `knowledge/` | `<topic-slug>.md`（按主题沉淀可迁移方法论） | — |
| 顶层常青参考 | 仓库根目录 `*.md` | 优先在 `onboarding` / `development` / `architecture` / `benchmark` / `roadmap` 迭代，新增顶层章节需经 PR 评审 | — |

每次新增 `EXP` / `PM` / `ADR` 文件后，须同步更新对应子目录的 `README.md` 索引表；如需调整全书路由，同步更新根目录 [README.md](../README.md)。

## 2. 写作规范

1. **先给结论再展证据**：每篇文档标题后紧跟 3 行以内 TL;DR 摘要，直接写清改动内容、核心结果与是否采纳。
2. **阅读叙述与工程规格分层**：开场导言、动机背景与机理解释保持流畅自然的中文技术叙述，不在正文句中堆砌模块路径、超参键值对或哈希串；源码位置、参数配置、命令与对比数据统一收进结构化表格或独立代码块。
3. **数据可溯源、未验证项明示**：正文中出现的关键指标须对应明确的代码提交、配置文件、运行编号与验收状态，并区分「全量/正式基准」「固定权重对照」「采样 Profiler」；尚未实测的推测用自然语言注明「待实测验证」，不将猜测写成源码事实。
4. **内部跳转保持相对路径**：全部跨文件引用统一使用带 `.md` 后缀的相对路径（如 `../postmortems/PM-001-gep-header-dead-relu.md`），保证在 GitHub 网页端与本地编辑器中均可直接跳转；服务器运行编号与上游源码行号使用行内代码标注，不写本地无法解析的断链。

## 3. YAML Frontmatter 字段约定

| 文档类型 | 必填字段 | 状态 / 枚举取值 | 建议选填字段 |
| --- | --- | --- | --- |
| `EXP-NNN-*.md` | `id`、`title`、`date`、`status`、`tasks`、`variant`、`git_commit` | `status`：`proposed \| running \| adopted \| partial \| rejected \| superseded` | `baseline_ref`、`hardware`、`tags` |
| `PM-NNN-*.md` | `id`、`title`、`date`、`status`、`severity`、`tasks` | `status`：`open \| mitigated \| resolved \| wontfix`<br>`severity`：`high \| medium \| low` | `updated`、`git_commit`、`tags` |
| `ADR-NNN-*.md` | `id`、`title`、`date`、`status` | `status`：`proposed \| accepted \| deprecated \| superseded` | `deciders` |

### 分类标签约定（`tags`）

为便于在记录增多后快速按维度筛选，新增 `EXP` 与 `PM` 时须在 Frontmatter 的 `tags` 字段中包含至少一个标准分类标签，再补充具体技术关键词（如 `gelu`、`layernorm`、`dead-relu`、`vram`）：

| 记录类型 | 分类维度 | 标准标签 | 适用范围 |
| --- | --- | --- | --- |
| **优化实验（`EXP`）** | 通用模型优化 | `operator` | 算子级优化：激活函数、归一化层、核函数融合、精度路径等 |
| **优化实验（`EXP`）** | 通用模型优化 | `architecture` | 架构级优化：层数或轨道裁剪、轻量化结构、注意力机制改造等 |
| **优化实验（`EXP`）** | 通用模型优化 | `training` | 训练与推理策略：学习率调度、批大小、并行化与显存管理等 |
| **优化实验（`EXP`）** | 任务特异性优化 | `task-specific` | 仅面向特定下游任务的专用优化（配合 `tasks` 字段定位具体任务） |
| **故障复盘（`PM`）** | 问题技术层级 | `infra` | 基础设施层：GPU 独占与队列、Docker 镜像、CUDA 与系统工具依赖 |
| **故障复盘（`PM`）** | 问题技术层级 | `data` | 数据层：输入格式、坐标对齐、数据划分泄漏与预处理逻辑 |
| **故障复盘（`PM`）** | 问题技术层级 | `model` | 模型层：算子数值稳定性、网络结构缺陷、参数初始化与激活失活 |
| **故障复盘（`PM`）** | 问题技术层级 | `execution` | 执行层：训练循环、反向传播、推理流程与运行时注入机制 |
| **故障复盘（`PM`）** | 问题技术层级 | `evaluation` | 评测层：指标复算、阈值口径、可解释性排名提取与验收校验 |

上述标签可直接配合 `scripts/search_handbook.py --tag <tag>` 检索，无需额外配置。

## 4. 安全与脱敏规范

提交任何文档前必须确认：
- **禁止敏感凭据**：不包含任何密码、SSH 私钥、GitHub Token（`ghp_` / `github_pat_`）、API Key（`sk-` / `AKIA`）。
- **禁止真实内网/公网连接信息**：不包含实验室服务器真实公网 IP 或非标准 SSH 端口，服务器统一使用主机名（如 `zhanglab4`）或环境变量 `$BENCHMARK_WORKSPACE` 指代。
- **禁止大体积二进制入库**：不向文档仓库提交 `.ckpt`、`.h5`、`.csv` 大表或 `trace.json`，图件统一压缩后放入 `assets/`。

## 5. 实验归档与提交流程

完成一次 Benchmark 运行或排障诊断后，按以下步骤补充记录：

1. **整理运行产物**：从 `$BENCHMARK_WORKSPACE/runs/benchmark/<run_id>/result/` 核对 `config.json`、`metrics.json`、`check.json` 与 `split_manifest.json`（失败或异常运行保留对应报错片段与诊断输出）。
2. **按模板编写并更新索引**：基于 `contributing/templates/` 中对应模板新增 `EXP` / `PM` / `ADR` 文档，确认是否需要联动更新既有复盘或决策记录，并同步补充对应目录 `README.md` 与根目录 `README.md` 索引。
3. **运行本地校验脚本**：提交前在仓库根目录执行校验脚本：

```bash
python3 scripts/check_handbook.py
```

脚本退出码为 `0` 后，在独立分支或个人 Fork 仓库提交并发起 Pull Request（多人并行新增记录时，按合并进 `main` 前的最新编号顺延以避免编号冲突）。

## 6. 本地检索与 Git 提交前校验

1. **多条件本地检索**：使用零依赖脚本 [`scripts/search_handbook.py`](../scripts/search_handbook.py) 按任务、状态、标签和中文关键词过滤：

```bash
python3 scripts/search_handbook.py --tag operator
python3 scripts/search_handbook.py --tag model --status mitigated
python3 scripts/search_handbook.py --task gep 预测头
```

2. **首次克隆后启用提交前校验**：仓库内置 `.githooks/pre-commit`，每次 `git commit` 前自动运行 `check_handbook.py` 拦截断链、孤儿文档、未引用图件和敏感信息泄漏。首次克隆后执行一次即可启用：

```bash
git config core.hooksPath .githooks
```

3. **版本追溯与里程碑打标**：每次实验记录在 Frontmatter 中绑定 `ChromBERT` 仓库的 `git_commit` 与服务器 `run_id`；当某轮多任务基准完成全量验收时，可在手册仓库打里程碑标签（如 `v0.1-baseline`、`v0.2-bf16-layernorm`）。

> 导航：[返回总目录](../README.md) · 决策记录：[decisions/](../decisions/README.md) · 实验模板：[experiment.md](./templates/experiment.md)
