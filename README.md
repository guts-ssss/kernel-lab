# Kernel Lab

面向 AI 编程代理的计算算子研发 Skill，通过独立实验、渐进验证和可复现证据，推动算子优化与交付。适用于 CUDA、Triton、TileLang 等项目，复用项目已有的编译、测试和性能测量工具。

## 工作方式

明确目标与基线 → 测量瓶颈 → 独立实验 → 快速筛选 → 完整验收 → 验证实际调用入口。

- **探索可追溯**：保留源码快照、实验结果和失败原因，支持继续研究与组合改进。
- **收益有依据**：分别评估正确性、数值误差、延迟和显存，对照上一合格版本与固定初始基线。
- **交付有门槛**：区分实验 `trial_001` 与合格版本 `version_001`，通过必要验证后才计为交付。
- **任务可续接**：记录运行状态、证据位置和下一步工作，支持跨会话恢复。

## 使用

在支持 Skill 的代理中加载本仓库，并给出目标算子、输入范围、硬件和验收要求，例如：

> 用 $kernel-lab 优化这个算子的前向和反向。固定当前实现为基线，降低延迟，保持现有数值精度要求和显存上限，并保留可复现的实验记录。

## 文档

- [开发流程](SKILL.md)
- [测量与验收](references/evaluation.md)
- [实验记录与续接](references/records.md)
- [轨迹复用与可视化监控工具 (`cklab`)](references/cklab-tooling.md)

## 配套工具 (`cklab`)

本分支新增了零依赖参考工具链 `cklab/`，把 `kernel-lab` 的证据门禁与外部谱系搜索（参考 CompoundingKernel, arXiv:2611.19230v1）、**跨任务可复用轨迹知识库（Trajectory Playbook）** 以及 **Trial & Version 关系流程图监控面板**整合在一起：

- **外部谱系档案 (`cklab/archive.py`)**：不可变源码快照 + append-only `ledger.jsonl` + 原子重建只读 `archive.sqlite`（带 SQLite authorizer 写拦截），支持 Warm Restart 与三比较角色追溯。
- **外置验证与可执行发布审计 (`cklab/verifier.py`, `cklab/release_checker.py`)**：静态/运行时反作弊、独立高精度 Golden 误差幅度+方向漂移双门、非对齐/极端分布鲁棒性门、L2 Flush 交替配对计时、独立显存峰值计量与四阶段封存激活。
- **跨任务轨迹蒸馏与检索 (`cklab/playbook.py`)**：从已完成的优化账本蒸馏 `winning_transition`、`stepping_stone` 与 `anti_pattern` 卡片，支持按硬件/算子族/瓶颈检索、严格污染隔离（`exclude_task_ids`）与跨任务闭环置信度回写。
- **Trial & Version 关系流程图监控面板 (`cklab/monitor.py`, `cklab/monitor_ui.html`)**：支持实时本地 HTTP 轮询与单文件 HTML 导出，同时兼容 `cklab` 账本与经典 `kernel-lab/campaign-state@1` JSON，展示 `derives`、`sealed_as`、`release_chain`、`informs`、`rolled_back` 五类关系边、三角色检查器、逐 Shape 指标与源码 Diff。

```bash
# 运行单元测试与 release_checker 正负例验证
python3 -m unittest discover -s tests -v

# 启动实时 Trial/Version 关系监控面板（或加 --export-html 导出单文件）
python3 -m cklab.cli monitor --runs-dir runs --playbook-dir playbook --port 8776
```
