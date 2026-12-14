# Cross-Framework Reusable Agent Prompts for `kernel-lab`

Use these prompts directly in **Codex**, **Claude Code**, **Cursor / Windsurf**, **OpenHands / SWE-Agent**, or any shell-capable agent framework. Only replace the `<...>` placeholders (or simply paste a kernel file path / function name).

## 1. Shortest Prompt (when `$kernel-lab` Skill is installed, e.g. Codex / Claude Code)

```text
使用 $kernel-lab 优化目标算子：<目标文件路径与函数名，例如 path/to/op.py::my_kernel>
要求：
1. 自动分析目标算子，生成独立任务目录（固定基线 + FP64 金标 + 边界鲁棒用例）并直接启动优化，不需要我手工执行命令；
2. 立即打开并给我可点击的实时自动刷新可视化监控链接（Trial/Version 关系图），每轮自动同步进度；
3. 复用并反哺共享 Trajectory Playbook，严格执行数值双门禁、显存上限与 release_checker 审计；
4. 目标硬件：<B300 / B200 / 本地 CUDA>，预算：<例如 16 trials，infra-flex 1-2 卡>，结束后必须自动停卡并确认 0 残留 GPU；
5. 最后给出实测加速比、最优机制说明、封存内核路径，以及可视化最终链接。
```

## 2. Framework-Agnostic Universal Prompt (Cursor / Claude Code / OpenHands / LangGraph / Any Agent)

```text
你现在作为自主 GPU Kernel 优化工程师，使用 `kernel-lab`（内置 `cklab` 运行时）完成目标算子的端到端优化，禁止让我手工跑命令，全程自主闭环执行。

[目标算子]
- 目标位置：<repo/file.py::symbol 或算子说明>
- 关注输入形状与精度：<例如 M in {16, 256, 2048}, N=4096, bf16 / fp8 / nvfp4>
- 优化目标：<前向 / 前向+反向 / 降低延迟且峰值显存不高于基线>
- 运行环境与预算：<本地 GPU (--device cuda) 或 HyperPod infra-flex (--gpus 1 --workspace infra-flex)，max_trials=16>

[kernel-lab 技能位置]
- 优先读取本机已安装的 `~/.codex/skills/kernel-lab/SKILL.md`（若本地未安装则先克隆 `https://github.com/guts-ssss/kernel-lab` 分支 `feat/cklab-trajectory-playbook-monitor` 并阅读其 `SKILL.md`）。
- 共享经验库目录：`${CKLAB_PLAYBOOK_DIR:-./playbook}`（不存在时自动初始化并写入 Blackwell 硬件课）。

[强制执行流程]
1. 读懂目标算子并自动创建独立任务目录（`cklab.yaml`、`baseline.py`、`spec.py`：含主负载、非对齐/边界鲁棒负载、独立 FP64 金标），绝不在验收通过前直接改坏原仓库文件。
2. 调用内置 `scripts/kernel-lab run <task_dir>`（或 `python3 -m cklab.cli run <task_dir>`）启动全自动优化；启动后**第一时间**把自动开启的实时可视化链接（`share_url` 与/或 `local_url`，支持实时自动刷新 Trial/Version 流程图）发给我，让我能边跑边看。
3. 保持防负迁移 Playbook 检索（`strict_dtype_match=True`、`suppress_high_hurt=True`）、1× 编译自修复、严格双门禁与 `release_checker` 审计全部开启；优化结束后自动将高质量轨迹蒸馏回共享经验库。
4. 无论成功还是中途报错，退出前必须确认所有派生 GPU Worker 已停止且 `cklab cleanup --dry-run` 返回 `zero_remaining: true`。
5. 最终交付：实时/终版可视化链接、通过 `audit` 的最优版本加速比与逐 shape 对比、显存与数值误差报告、获胜优化机制总结，以及封存源码路径（若我允许再合回目标仓库并跑单测）。
```

## 3. System / Project Instruction Snippet (for `AGENTS.md` / `CLAUDE.md` / `.cursorrules`)

```markdown
When asked to optimize a GPU kernel with `kernel-lab`:
- Load `<kernel_lab_skill_dir>/SKILL.md` and run the full lifecycle autonomously via its bundled `cklab` engine (`scripts/kernel-lab run`, never asking the user to manually execute setup/search/monitor CLI commands).
- Auto-start `LiveMonitorSession` (enabled by default in `cklab run`) and immediately report the clickable auto-refreshing monitor URL (`share_url` / `local_url`) before waiting for search completion.
- Always preserve frozen baseline + FP64 golden verification, shared Trajectory Playbook distillation, and guaranteed GPU worker cleanup (`cklab cleanup --dry-run` -> `zero_remaining: true`).
```
