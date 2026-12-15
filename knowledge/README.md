# 通用工程知识

本模块从 ChromBERT 具体的优化实验与故障复盘中提炼具备跨任务、跨模型迁移价值的通用工程方法论，按技术主题而非单次运行组织。具体实验数值与运行归档仍留存于 [优化实验记录](../experiments/README.md) 与 [失败复盘](../postmortems/README.md)，本目录通过引用与其保持双向关联。

## 主题索引

| 知识主题 | 覆盖范围 | 当前文档 | 关联实践来源 |
| --- | --- | --- | --- |
| **性能分析方法** | PyTorch Profiler 采样模式、算子瓶颈速查表、时间线查看与显存峰值回放拆解 | [profiling](./profiling.md) | [EXP-001](../experiments/EXP-001-gelu-builtin.md) · [EXP-002](../experiments/EXP-002-layernorm-builtin.md) |
| **GPU 计算与精度机制** | 算子核函数融合、BF16 自动混合精度隐式类型提升与显存带宽瓶颈分析 | 待提炼 | [EXP-001](../experiments/EXP-001-gelu-builtin.md) · [EXP-002](../experiments/EXP-002-layernorm-builtin.md) |
| **模型训练稳定性机制** | 参数初始化、预测头激活失活排查与梯度传播诊断方法 | 待提炼 | [PM-001](../postmortems/PM-001-gep-header-dead-relu.md) |

> 导航：[返回总目录](../README.md) · 首篇指南：[profiling](./profiling.md) · 优化实验：[experiments/](../experiments/README.md)
