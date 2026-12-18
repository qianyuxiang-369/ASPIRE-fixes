# ASPIRE 实验报告归档索引 (`reports/`)

本目录按 **Benchmark** 分文件夹存放各阶段受控实验报告，统一保留**日期、版本号、Suite/Task 范围与底座模型**，避免后续不同 Benchmark 的报告混淆。

## 目录结构与命名规范

```text
reports/
├── README.md
├── analysis/           # 跨基准分析与阶段汇报材料
├── libero-pro/
│   └── 2026-12-06_v1.0_libero_goal_swap_deepseek-flash.md
├── robosuite/          # 预留
├── robocasa365/
│   ├── 2026-12-06_v0.1_smoke_adapter-setup.md
│   └── 2026-12-07_v1.0_atomic_seen_5tasks_groupA_deepseek-flash.md
├── s2_tabletop/        # Tabletop S2 可达性、Phase 2 原语与回归报告
└── behavior-1k/        # 预留
```

- **文件命名**：`<YYYY-MM-DD>_v<Major>.<Minor>_<suite>_<model>.md`
- **报告头部字段**：固定记录 `Benchmark`、`Suite`、`Version`、`Date`、`Base Model`、`Run Roots` 与核心结果摘要。
