# 协作规范与记录模板

本页规定 ChromBERT Engineering Handbook 的文件命名、元数据字段、证据分级、安全脱敏规范与提交前校验流程。

## 1. 文件命名与落位规则

| 文档类型 | 存放路径 | 命名规范 | 模板 |
| --- | --- | --- | --- |
| 实验台账 | `experiments/` | `EXP-NNN-<short-slug>.md`（顺序递增编号） | [experiment.md](./templates/experiment.md) |
| 失败/踩坑复盘 | `postmortems/` | `PM-NNN-<short-slug>.md` | [postmortem.md](./templates/postmortem.md) |
| 工程决策记录 | `decisions/` | `ADR-NNN-<short-slug>.md` | [adr.md](./templates/adr.md) |
| 顶层常青参考 | 仓库根目录 `*.md` | 优先在既有章节迭代，新增顶层章节需经 PR 评审 | — |

每次新增 `EXP` / `PM` / `ADR` 文件后，须同步更新对应子目录的 `README.md` 索引表；如需调整全书路由，同步更新根目录 [README.md](../README.md)。

## 2. 写作规范

1. **先给结论再展证据**：每篇文档标题后紧跟 3 行以内 `> **TL;DR**：...`，直接写清改动、核心结果与是否采纳。
2. **数据必须可溯源**：正文中出现的关键指标必须对应明确的 `git_commit`、配置文件、`run_id` 与验收状态（`check.json`）；明确区分「全量/正式基准验收」「固定权重对照」「采样 Profiler」「已作废的污染运行」。
3. **显式标注证据等级**：涉及模型行为与机理解释时，区分 `[论文设计]`、`[源码实证]`、`[实验验证]` 与 `[待验证]`，禁止把由函数名推测的行为写成源码事实。
4. **内部跳转保持相对路径**：全部跨文件引用统一使用带 `.md` 后缀的相对路径（如 `../postmortems/PM-001-gep-header-dead-relu.md`），以保证在 GitHub 网页端与本地 Markdown 编辑器中均可直接跳转。服务器归档目录与 `ChromBERT` 源码行号请使用行内代码标注（如 `` `official_ezh2_20261123_151649_crzotig2` ``），避免写入无法在文档仓库本地解析的断链。

## 3. YAML Frontmatter 字段约定

- **`EXP-NNN-*.md`** 必填键：`id`、`title`、`date`、`status`（`proposed | running | adopted | partial | rejected | superseded`）、`tasks`、`variant`、`git_commit`（建议补充 `baseline_ref`、`hardware`、`tags`）。
- **`PM-NNN-*.md`** 必填键：`id`、`title`、`date`、`status`（`open | mitigated | resolved | wontfix`）、`severity`（`high | medium | low`）、`tasks`（建议补充 `updated`、`git_commit`、`tags`）。
- **`ADR-NNN-*.md`** 必填键：`id`、`title`、`date`、`status`（`proposed | accepted | deprecated | superseded`）（建议补充 `deciders`）。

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

脚本退出码为 `0` 后再执行 `git commit` 或发起 Pull Request。

## 6. 本地检索与 Git 门禁配置

1. **多条件本地检索**：使用零依赖脚本 [`scripts/search_handbook.py`](../scripts/search_handbook.py) 按任务、状态、标签和中文关键词过滤：

```bash
python3 scripts/search_handbook.py --task gep --status open
python3 scripts/search_handbook.py --tag layernorm 总体方差
```

2. **首次克隆后启用提交前门禁**：仓库内置 `.githooks/pre-commit`，每次 `git commit` 前自动运行 `check_handbook.py` 拦截断链、孤儿文档、未引用图件和敏感信息泄漏。首次克隆后执行一次即可启用：

```bash
git config core.hooksPath .githooks
```

3. **版本追溯与里程碑打标**：每次实验记录在 Frontmatter 中绑定 `ChromBERT` 仓库的 `git_commit` 与服务器 `run_id`；当某轮多任务基准全量验收收口时，可在手册仓库打里程碑标签（如 `v0.1-baseline`、`v0.2-bf16-layernorm`）。

> 导航：[返回总目录](../README.md) · 决策记录：[decisions/](../decisions/README.md) · 实验模板：[experiment.md](./templates/experiment.md)
