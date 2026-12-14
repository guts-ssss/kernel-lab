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
- [自主运行 Skill 协议 (`cklab` Zero-Command Skill)](references/cklab-skill.md)
- [跨 Agent 框架零命令复用 Prompt 模板](references/agent-prompts.md)

## 配套工具 (`cklab`)

本分支新增了生产级参考工具链 `cklab/`（v0.2.0），把 `kernel-lab` 的证据门禁与外部谱系搜索（参考 CompoundingKernel, arXiv:2611.19230v1）、**跨任务可复用轨迹知识库（Trajectory Playbook）**、**弹性 HyperPod 多卡抢占接力队列** 以及 **Trial & Version 关系流程图监控面板**整合在一起：

- **外部谱系档案 (`cklab/archive.py`)**：不可变源码快照 + append-only `ledger.jsonl` + 原子重建只读 `archive.sqlite`（带 SQLite authorizer 写拦截），支持 Warm Restart、三比较角色追溯与编译自修复后的原子哈希同步。
- **外置验证与可执行发布审计 (`cklab/verifier.py`, `cklab/release_checker.py`)**：静态/运行时反作弊、独立高精度 Golden 误差幅度+方向漂移双门、非对齐/极端分布鲁棒性门、L2 Flush 交替配对计时、独立显存峰值计量与四阶段封存激活。
- **跨任务轨迹蒸馏与防负迁移门控 (`cklab/playbook.py`)**：从已完成账本蒸馏 `winning_transition`（`min_win_speedup=1.10` 质量门）、`stepping_stone` 与 `anti_pattern` 卡片；默认开启 `strict_dtype_match=True`（防 NVFP4/FP8/BF16 跨精度串味）、`suppress_high_hurt=True`（高伤卡自动退场）、`diversify_source_tasks=True`（分散来源任务）、紧凑 Top-5 预算以及 `playbook-doctor` / `playbook-merge` 运维工具。
- **高可靠性搜索与 Blackwell/CUTLASS 4.4 契约 (`cklab/search.py`, `cklab/hyperpod.py`)**：Top-4 精英父节点固定防淘汰、最慢工作负载优先排序、1× 自动编译/JIT 自修复、Blackwell SM100/CUTLASS 4.4 API 契约注入，以及弹性多卡 `FSxPoolEvaluator`（`>=1` 卡即开工、抢占接力、按 `active_requests` 救回孤儿请求、退出必释放）。
- **3 命令极速生产上手 (`cklab/scaffold.py`, `cklab/cli.py`)**：`init-task` 一键生成 `cklab.yaml + spec.py + baseline.py`（支持 `forward / fwd_bwd / quant_gemm / attention` 4 类模板及 `from_torch_module` 10 行接入）→ `run` 一键拉卡、搜索、每轮刷新 `monitor.html`、审计、蒸馏并 `try/finally` 自动停卡 → `status` / `cleanup` 一屏巡检与零残留兜底。
- **Trial & Version 关系流程图监控面板 (`cklab/monitor.py`, `cklab/monitor_ui.html`)**：支持实时本地 HTTP 轮询与单文件 HTML 导出，同时兼容 `cklab` 账本与经典 `kernel-lab/campaign-state@1` JSON，展示 `derives`、`sealed_as`、`release_chain`、`informs`、`rolled_back` 五类关系边、三角色检查器、逐 Shape 指标与源码 Diff。

**外部基准验证亮点（NVIDIA SOL-ExecBench · B300 实测 + B200 `sm_100a` 编译核验）**：

- **Stage A 受控配对 A/B（6 道未见 Quant 盲测题，16 trials/题，零任务提示）**：引入三道通用防负迁移门控后，**6/6 全胜** `no_playbook`（B300 Raw SOL 均值 `0.8010 -> 0.8718`，`+0.0708`；保守 B200×1.25 `0.7632 -> 0.8417`，`+0.0785`；试次通过率 `54.2% -> 72.9%`；中位仅 4 个 trial 追平并超越对照组 16-trial 终点）。
- **Quant 全量 33/33 提交包**：33/33 全解（0 fallback）、33/33 官方 10/50 CUPTI 审计、33/33 B200 `sm_100a` 编译通过；B300 Raw 均分 **`0.74821`（#21/66）**、保守 B200×1.25 均分 **`0.70549`（#24/66）**；3 波滚雪球递增 `0.6572 -> 0.7259 -> 0.7610`（`+0.1038`）。

```bash
# 运行单元测试与 release_checker 正负例验证
python3 -m unittest discover -s tests -v

# 3 命令极速生产上手
python3 -m cklab.cli init-task ./my_op --template forward --name my_fused_op --dtype bf16
python3 -m cklab.cli run ./my_op --gpus 2 --trials 16 --workspace infra-flex
python3 -m cklab.cli status ./my_op/runs/my_fused_op_run
python3 -m cklab.cli cleanup --workspace infra-flex

# 启动实时 Trial/Version 关系监控面板（或加 --export-html 导出单文件）
python3 -m cklab.cli monitor --runs-dir runs --playbook-dir playbook --port 8776
```
