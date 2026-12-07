# 三项目代码说明索引

本目录把原先的合订本拆成三份**各自独立**的代码说明，分别对应一个本地项目。每份都可单独阅读，不依赖另外两份。
另有一份跨项目对照 `04`，专门比较 tddo 与 2Stage 的建模决策变量、约束和算法。

| 文档 | 对应项目 | 本地路径 | 版本基线 | 行数 |
|---|---|---|---|---|
| [`01_tddo_代码结构说明.md`](01_tddo_代码结构说明.md) | tddo（卡车—无人机联合配送） | `D:/无人机论文复现` | `4394c04` | 737 |
| [`02_or-research_代码结构说明.md`](02_or-research_代码结构说明.md) | or-research（运筹研究方法论 Skill） | `C:/Users/Admin/.workbuddy/skills/or-research` | `655187b` | 284 |
| [`03_2StageTDEVRPsolver_代码结构说明.md`](03_2StageTDEVRPsolver_代码结构说明.md) | 2StageTDEVRPsolver（月表两阶段路径） | `C:/Users/Admin/Desktop/研二上/月表/01_已完成论文_月表生存能耗两阶段路径规划/代码/2StageTDEVRPsolver` | `ec017ae`（工作区有未提交改动） | 499 |
| [`04_tddo与2Stage建模对照.md`](04_tddo与2Stage建模对照.md) | 跨项目对照：决策变量 / 约束 / 算法 | 以上两个项目 | 同上 | 新建 |

## 三者的关系（一句话版）

- `or-research` 是**方法论与流程层**：入口分诊、8 阶段门、OR 工件、统计与地图模块。
- `tddo` 是**领域求解器**：`Instance → 两阶段初始解 → ALNS → 评估器 → Solution`，小算例用 Gurobi 对照。
- `2StageTDEVRPsolver` 是**另一条研究线的求解器**：先 `Z_E`、再在能耗容忍下 `Z_T`，物理模型独立。
- 代码依赖：只有 `tddo → or-research/amap` 是真实文件调用（`subprocess`）；`tddo ↔ 2Stage` 仅共享 ALNS 范式，互不 import。

## 阅读顺序建议

1. 想快速理解“研究怎么做”：先读 `02_or-research`。
2. 想看一个完整的领域求解器工程：读 `01_tddo`。
3. 想看两阶段目标/严格物理评估/Gurobi 对照：读 `03_2StageTDEVRPsolver`。
4. 想对照两个求解器的建模差异（变量/约束/算法）：读 `04_tddo与2Stage建模对照`。

## 说明

- 三份文档均为**只读分析**产物，没有修改任何被测代码。
- 合订本仍保留在 `../代码功能说明_三仓库.md`，用于跨项目对照；内容与这三份同源。
- `2StageTDEVRPsolver` 的 `src/solver_common.py`、`src/two_stage_alns_vns.py` 当前有未提交改动，文档描述以工作区为准。
