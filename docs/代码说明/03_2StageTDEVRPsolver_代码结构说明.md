# 2StageTDEVRPsolver 代码结构说明

> 项目路径：`C:/Users/Admin/Desktop/研二上/月表/01_已完成论文_月表生存能耗两阶段路径规划/代码/2StageTDEVRPsolver`
> 版本基线：commit `ec017ae`（`清理 node_modules 依赖、过程图表、论文手稿并修正 README 与 .gitignore`）
> 工作区状态：`src/solver_common.py`、`src/two_stage_alns_vns.py` 有未提交改动；另有若干 `experiments/*.py` 未跟踪。
> 分析对象：`src/` 23 个文件、`experiments/` 45 个脚本、`tests/` 5 个测试文件
> 分析方式：只读；未修改任何被测代码。

## 0. 文档说明

本文是 2StageTDEVRPsolver 的**独立**代码说明。项目解决的是“月表时变光照环境下，先最小化生存总能耗、再最小化运输时间”的两阶段车辆路径问题：

- 第一阶段最小化 `Z_E`（式15），得到严格可行的 `E*`；
- 第二阶段在 `Z_E ≤ (1+ε)E*`（式31）下最小化 `Z_T`（式16）；
- 物理模型（连续绕障、明暗界线推移、牵引/热管理能耗、充电与 SOC）由 `RouteEvaluator` 严格传播。

**与其他两个项目的关系（简述）**：
- 与 `tddo`：互不引用；共享 `alns` 库与 State/Operator/SA/VNS 的范式。
- 与 `or-research`：不调用其脚本；只在研究流程/统计口径层面同源。

**深度边界**：`src/` 做到逐文件、逐函数/方法；`experiments/` 与 `tests/` 做到逐文件（职责、入口、产物）。

---

## 1. 结构、流程与逐文件说明

本节先说明问题定位与入口，再给出两阶段执行流程，最后按“物理评估 → 预处理 → 目标/状态 → 求解契约 → 算法 → 算子/邻域 → 精确模型 → 生成/绘图”的顺序逐文件展开。

**目录结构（顶层）**：

```text
2StageTDEVRPsolver/
├── configs/            # two_stage_default.json（参数口径记录，求解器不读取）
├── data/
│   ├── formal_instances/   # 正式算例
│   ├── experiment_3_2/     # 3.2 实验算例
│   ├── candidates_N10/     # 3.3 候选算例
│   └── micro_*             # 微型算例与矩阵
├── src/                # 23 个文件：评估、预处理、目标、状态、ALNS/VNS、Gurobi、绘图
├── experiments/        # 45 个论文实验/对照/绘图脚本
├── tests/              # 5 个测试文件
├── docs/               # 代码复用映射、实验报告、实施计划
├── paper_figures/      # 论文图与复现脚本
├── result/ outputs/    # 结果与导出
├── framework.txt       # 代码框架 ↔ 论文章节映射
└── requirements.txt
```

**`src/` 分层速查**：

| 层 | 模块 | 职责 |
|---|---|---|
| 物理评估 | `evaluator` | 明暗界线、牵引/热管理能耗、SOC、充电、载荷 |
| 预处理 | `preprocessor` | 多环形山连续最短避障距离（切线可见图 + Dijkstra） |
| 目标/状态 | `objective/two_stage_objective/two_stage_state/solver_common` | 人民币加权、两阶段评分、ALNS 状态与统一结果 |
| 算法 | `alns_baseline/alns_ts/alns_vns/two_stage_alns_vns/two_stage_alns_baseline` | 单阶段基线、TS/VNS 强化、两阶段主求解 |
| 算子/邻域 | `weighted_operators/local_search/initial_solution` | 破坏/修复、四邻域、初始解构造 |
| 精确模型 | `gurobi_*` | 直接弧/两索引/完整动态模型与多目标封装 |
| 辅助 | `generator/visualizer` | 算例生成、2D/3D 绘图 |

### 1.1 定位与入口

**问题**：月表运输中，车辆在光照区/阴影区的速度与热管理功耗不同；明暗界线随时间向西移动（`X_s(t)=X_shadow_start - v_term·t`），同一条边在不同出发时刻可能处于不同光照。优化顺序是**先最小化生存总能耗 `Z_E`（式15），再在 `Z_E ≤ (1+ε)E*` 下最小化总运输时间 `Z_T`（式16）**，连接约束为式(31)。

**入口**：

| 入口 | 签名 | 用途 |
|---|---|---|
| `src.alns_vns.solve` | `(instance_path, matrix_path, config=None, seed=42)` | 对外统一入口（兼容旧脚本 `ALNSVNSSolver`） |
| `src.two_stage_alns_vns.solve` | 同上 | 两阶段实现本体 |
| `src.two_stage_alns_baseline` | `TwoStageALNSSolver` | 无 VNS 强化的两阶段 ALNS 基线 |
| `src.alns_baseline.solve` | `(instance_path, matrix_path, config=None, seed=42)` | 单阶段 ALNS 基线 |
| `src.alns_ts.solve` | 同上 | ALNS + 禁忌搜索强化 |
| `src.gurobi_solver.solve` / `gurobi_two_stage` / `gurobi_three_index_two_stage` / `gurobi_full_model` | 各自 `solve` | Gurobi 精确对照（不同模型粒度） |
| `experiments/run_section_3_2_two_stage.py` 等 | CLI | 论文 3.2–3.4 实验 |

### 1.2 执行流程（`TwoStageALNSVNSSolver.solve`）

```text
instance.json + matrix.json
        │
        ▼
RouteEvaluator（读参数/节点/矩阵；evaluate_solution → FleetEvaluation）
        │
        ▼
阶段一 initial：multistart_regret3_initial_solution（构造目标改成“能耗优先”）
        │
        ▼
TwoStageState(stage="survival")：score = Z_E + physical_penalty
        │
        ▼
ALNS + VNS（阶段一 4 个破坏算子 / 阶段二 5 个；修复算子统一 4 个，修复后 vns.improve）
        │
        ▼
StageTrackingAcceptance：分别维护 best_physical / best_archive
        │
        ▼
E* = stage1 best_archive.total_energy；E_limit=(1+ε)E*
        │
        ▼
阶段二 TwoStageState(stage="efficiency", e_star=E*)：score = Z_T + 越界惩罚 + physical_penalty
        │
        ▼
ALNS + VNS（起温 ×0.5；5 破坏）
        │
        ▼
_orient_routes_for_energy：同时间下反转路线以降能耗
        │
        ▼
SolveResult（路线、Z_T、Z_E、距离、收敛历史、严格校验、metadata）
```

**两阶段参数**（`TwoStageSolverConfig`）：
- `stage1_iterations=1000`、`stage2_iterations=1000`；
- `epsilon=0.1`；`energy_overrun_penalty=1e6`、`power=1`；
- `base: SolverConfig`（`iterations=1000`、`early_stopping_enabled=True`、`min_iterations=300`、`patience=200`、`rtol=1e-4`、`T0=1e5`、`T_end=100`、`cooling=0.995`、`operator_decay=0.8`、`vns_max_rounds=3`、`vns_candidates=30`、`initial_multistart_count=10`、`regret_noise=0.05`）。

**停止规则**：有墙钟 deadline → `TimeLimitOrIterations`；否则早停开 → `MaxIterationsOrConvergence`（至少 300 轮）；否则 `MaxIterations`。

**验收**：`StageTrackingAcceptance.__call__` 先让基础 SA 决定接受，再对 `best/current/candidate` 调 `observe`；归档按**真实阶段目标**排序（不是带惩罚的搜索分），平局时：第二阶段比能耗更小，第一阶段比时间更小。

### 1.3 `src/` 逐文件

#### 1.3.1 `src/evaluator.py` — 严格物理评估器

**依赖**：`json`、`dataclasses`；无第三方库。
**调用方**：所有 solver/state/experiments。

| 成员 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `EdgeResult`（frozen） | `distance, travel_time, energy, light_distance, shadow_distance, traction_energy, thermal_energy` | — | 单条有向边的物理结果 |
| `RouteEvent`（frozen） | `node_id, arrival_time, departure_time, arrival_energy, departure_energy, departure_load, event_type` | — | 可审计的到发状态 |
| `RouteEvaluation` | 上述聚合字段 + `events, edges` | `as_legacy_tuple()` | 单路线结果；不可行时元组返回 `inf,inf,inf,False` |
| `FleetEvaluation` | `total_energy/time/distance, feasible, violations, missing/duplicate, route_results` | — | 车队级结果 |
| `RouteEvaluator.__init__` | `(instance_path, matrix_path)` | — | 读实例与矩阵；建 `node_id→matrix_index`；缓存 `params/nodes/depot/customer/station`；`X_shadow_start` 默认 100 |
| `reset_queues` | `()` | `None` | 兼容 no-op（8.19 模型无充电排队） |
| `shadow_boundary_x` | `(time_value)` | `float` | `X_s(t)=X_shadow_start - v_term·t` |
| `is_shadow` | `(node_id, time_value)` | `bool` | 节点 `x > X_s(t)+tol` 为阴影区（界线以东） |
| `_distance` | `(i_id,j_id)` | `float` | 查矩阵；缺节点抛 `ValueError` |
| `calculate_edge` | `(i_id,j_id,departure_time,departure_load)` | `EdgeResult` | 式(5)–(13)：光照段/阴影段、追击/迎面相遇、牵引能耗、热管理能耗 |
| `_calc_edge_physics` | `(i_id,j_id,current_time,current_weight)` | `(dist,time,energy)` | 向后兼容：总质量→载荷后调用 `calculate_edge` |
| `_infeasible` | `(result, reason)` | `RouteEvaluation` | 标记不可行 |
| `evaluate_route_detailed` | `(route)` | `RouteEvaluation` | 逐边传播：时间、电量、载荷；到站 SOC≥SOC_min·E_max；服务热耗；充电站补到 E_max；客户重复/连续重复/仓库位置校验 |
| `evaluate_solution` | `(routes)` | `FleetEvaluation` | 车队级：车辆数上限、逐路线、缺失/重复客户 |
| `evaluate_route` | `(route)` | `(E,T,D,feasible)` | 旧元组接口 |

`calculate_edge` 的关键物理：
- `delta_x = x_j - x_i`；`v_x = v_light·|delta_x|/distance`（沿边的东西向速度分量）。
- 起点在阴影（`is_shadow(i,t)`）或界线已在起点西侧（`boundary_gap<0`）→ 全阴影，`light_distance=0`。
- 否则：西行（`delta_x<0`）是**同向追击** `relative_speed=v_term-v_x`；东行/南北是**迎面相遇** `v_term+v_x`；`encounter_time=max(0,boundary_gap)/relative_speed`；`light_distance=min(distance, v_light·encounter_time)`。
- `travel_time = light/v_light + shadow/v_shadow`。
- 牵引能耗：`m·g_moon·C_r·distance·1000 / (3.6e6·η_mech)`（kWh）。
- 热管理：`light·P_cool/v_light + shadow·P_heat/v_shadow`。

**边界**：路线必须 depot 起止、中间不能有 depot、不能连续重复节点、客户不能重复；到站先判 SOC 再服务/充电；充电无排队、瞬间按 `r_c` 补到 `E_max`；`num_vehicles` 是路线槽上限，空路线 `[0,0]` 允许。

#### 1.3.2 `src/preprocessor.py` — 多环形山连续最短避障距离

**定位**：把“绕多个不重叠圆”的连续最短路径问题，转成**切线可见图 + Dijkstra**，替代早期的“逐圆独立增量近似”。

| 方法 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `__init__` | `(instance_path)` | — | 读实例；`load_instance` |
| `load_instance` | `()` | `None`（写入 `self.data/self.nodes/self.craters`） | 读实例；depot/customers/stations 合并按 id 排序；craters 单独存 |
| `_point_to_segment_distance` | `(px,py,x1,y1,x2,y2)` | `float` | 点到线段最短距离 |
| `_calculate_detour` | `(node_i,node_j,crater)` | `float` | 单圆切线+圆弧绕行（式1–3） |
| `_point_circle_tangencies` | `(point,circle)` | `[(x,y),...]` | 外部点到圆的两切点 |
| `_circle_circle_tangencies` | `(first,second)` | `[((x1,y1),(x2,y2)),...]` | 两圆公切线（外/内）切点对 |
| `_segment_clear` | `(first,second,circles,tol=1e-8)` | `bool` | 线段是否避开所有圆内部（相切/边界允许） |
| `_global_shortest_detour` | `(node_i,node_j)` | `float` | 构建可见图（起终点、各圆切点、圆弧边）并 Dijkstra；无圆或直线可见则返回欧氏距离 |
| `build_matrix` | `()` | `None`（写入 `self.distance_matrix`） | 全节点对距离矩阵，保留 4 位小数；矩阵位置按 `nodes` 顺序 |
| `export_matrix` | `(output_filename="distance_matrix.json")` | `np.ndarray`（同时写 JSON） | 写 `{node_ids, matrix}` 供 evaluator 使用 |

**边界**：圆必须互不重叠（生成器保证）；`_segment_clear` 用 `distance < r - tol` 判“进入开圆盘”，相切不算穿；可见图节点去重容差 1e-7。

#### 1.3.3 `src/two_stage_objective.py` — 两阶段目标与连接约束

| 成员 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `TwoStageObjectiveConfig` | `epsilon=0.1, energy_overrun_penalty=1e6, power=1, missing=1e12, duplicate=1e12, infeasible_route=1e11` | `__post_init__` 校验 | 两阶段配置 |
| `TwoStageScore` | `stage, search_score, primary_value, total_energy, total_time, energy_limit, energy_overrun, physical_penalty` | `physical_feasible`、`energy_budget_feasible` | 可审计评分 |
| `TwoStageObjective.energy_limit` | `(e_star)` | `(1+ε)·e_star` | 式(31) 上界 |
| `TwoStageObjective.score` | `(stage, total_energy, total_time, *, e_star=None, physical_penalty=0)` | `TwoStageScore` | 阶段一：`E+penalty`；阶段二：`T + penalty·overrun^power + physical_penalty`；`overrun=max(0,E-limit)` |

**关键设计**：物理可行性与能耗预算**分开**：阶段二允许候选暂时超预算（软惩罚），但只把 `archive_feasible`（物理可行且预算可行）的解放进归档。

#### 1.3.4 `src/two_stage_state.py` — 两阶段 ALNS 状态

| 成员 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `_StageObjectiveProxy` | `owner` | `metric_value(E,T)` | 兼容旧修复算子：阶段一 `1·E+0·T`，阶段二 `0·E+1·T`（再走 `TwoStageObjective.score`） |
| `TwoStageState.__init__` | `(routes, evaluator, objective_engine, stage="survival", e_star=None, unassigned=None)` | — | 校验 stage/e_star；`objective_config` 代理；`_evaluate()` |
| `_physical_penalty` | `(fleet)` | `float` | 缺失/重复客户/不可行路线罚 |
| `_evaluate` | `()` | `None` | 全量评估：`total_energy/time/distance`、`is_feasible`、`stage_score`、`energy_limit/overrun`、`archive_feasible` |
| `objective` | `()` | `float` | `stage_score.search_score` |
| `copy` | `()` | `TwoStageState` | 深拷贝 |
| `with_routes` | `(routes, unassigned=None)` | `TwoStageState` | 重建 |
| `with_changed_route` | `(route_index, route, unassigned=None, route_result=None)` | `TwoStageState` | **增量评估**：只重算变更路线，复用其余 `RouteEvaluation`；重算车队汇总/缺失/重复 |

**边界**：`stage=="efficiency"` 必须给 `e_star`；`archive_feasible = is_feasible and energy_budget_feasible`；阶段一没有 `energy_limit`（None）。

#### 1.3.5 `src/solver_common.py` — 统一求解契约

| 成员 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `SolverConfig` | 见下 | `__post_init__` 大量校验 | 算法无关配置 + 各方法参数 |
| `SearchHistory` | `objective/energy/time/distance` 列表 | — | 每个外层 ALNS 迭代记录一次最优可行序列 |
| `SolveResult` | `algorithm, seed, routes, objective, total_energy/time/distance, solve_time, feasible, missing/duplicate, station_visits, active_vehicles, minimum_soc_kwh, history, metadata` | `to_dict()`、`export_json(path)` | 统一结果 |
| `WeightedState` | `(routes, evaluator, objective_config, unassigned=None)` | `objective/copy/with_routes/with_changed_route` | 单阶段人民币加权目标的状态 |
| `build_initial_state` | `(evaluator, objective)` | `WeightedState` | 空 depot-depot 路线 + 全部客户未分配 |
| `result_from_state` | `(algorithm, seed, state, started_at, history=None, metadata=None)` | `SolveResult` | 重新评估并转统一结果 |

`SolverConfig` 关键字段：`iterations=2500`、`early_stopping_enabled=False`（3.2 保留固定轮数）、`T0=1e5`、`T_end=100`、`cooling=0.995`、`operator_decay=0.8`、`time_limit=3600`、`ts_max_steps=12`、`ts_candidates=30`、`ts_tenure 7–15`、`vns_max_rounds=3`、`vns_candidates=30`、`initial_multistart_count=10`、`regret_noise=0.05`、`gurobi_*`、`heuristic_time_limit_seconds=0.0`。

#### 1.3.6 `src/alns_baseline.py` — 单阶段 ALNS 基线

| 成员 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `TrackingAcceptance` | `(base_accept, history)` | `__call__(rng,best,current,candidate)` | 包装 SA，记录最优可行物理指标 |
| `StableSimulatedAnnealing` | `(start_temperature, end_temperature, cooling_factor)` | `__call__(...)` | 指数 SA；候选更优时避免 `exp` 溢出 |
| `MaxIterationsOrConvergence` | `(max_iterations, min_iterations, patience, relative_tolerance)` | `__call__(...)->bool`；`completed_iterations` | 硬上限或停滞窗口停止 |
| `BaselineALNSSolver` | `(instance_path, matrix_path, config=None, destroy_operators=None, repair_operators=None, initial_solution_builder=None, initial_routes=None, initial_construction_seconds=None, initial_rng_state=None)` | `solve(seed=None)` | 用 `alns` 库跑单阶段；支持共享初始解 |
| `_repair_operators` | `()` | `Sequence[Callable]` | 扩展点（TS/VNS 覆盖） |
| `_metadata` | `()` | `dict` | 结果元数据 |
| `solve`（模块级） | `(instance_path, matrix_path, config=None, seed=42)` | `SolveResult` | 统一入口 |

#### 1.3.7 `src/alns_ts.py` / `src/two_stage_alns_baseline.py` / `src/alns_vns.py`

| 文件 | 内容 |
|---|---|
| `alns_ts.py` | `ALNSTabuSolver(BaselineALNSSolver)`：`_repair_operators()` 给每个修复包一层 `TabuSearchIntensifier.improve`；`_metadata` 加 TS 统计；模块级 `solve` |
| `two_stage_alns_baseline.py` | `TwoStageALNSSolver(TwoStageALNSVNSSolver)`：阶段一/二都用通用破坏库；`_wrap_repairs` 直接返回修复，不接 VNS；用于“两阶段 vs 两阶段+VNS”消融 |
| `alns_vns.py` | 兼容入口：从 `two_stage_alns_vns` 导入 `TwoStageALNSVNSSolver/TwoStageSolverConfig/solve`，并 `ALNSVNSSolver = TwoStageALNSVNSSolver` |

#### 1.3.8 `src/two_stage_alns_vns.py` — 两阶段 ALNS-VNS 主体

| 成员 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `_default_two_stage_base_config` | `()` | `SolverConfig` | 两阶段默认：1000 轮、早停开、最少 300 轮 |
| `TimeLimitOrIterations` | `(deadline, max_iterations)` | `__call__(rng,best,current)->bool` | 墙钟或轮数停止 |
| `TwoStageSolverConfig` | `base, stage1_iterations=1000, stage2_iterations=1000, epsilon=0.1, penalty=1e6, power=1` | `__post_init__` 校验 | 两阶段配置 |
| `StageTrackingAcceptance` | `(base_accept, history, stage)` | `observe(state)`、`_record()`、`__call__(...)` | 维护 `best_physical`/`best_archive`；记录历史 |
| `TwoStageALNSVNSSolver.__init__` | `(instance_path, matrix_path, config=None, *, initial_routes=None)` | — | 建 `RouteEvaluator`、`TwoStageObjective`、两个 VNS |
| `_stage1_destroy_operators` | `()` | `list[Callable]` | random + temporal_related + shadow_extreme + redundant_station |
| `_stage2_destroy_operators` | `()` | `list[Callable]` | random + worst + temporal_related + shadow_extreme + redundant_station |
| `_stage1_construction_objective` | `()`（static） | `ObjectiveConfig` | `energy=1.0, time=1e-9`，让 Regret-3 排序偏向能耗 |
| `_initial_state` | `(rng)` | `TwoStageState` | 有 `initial_routes` 则复用并恢复未分配客户；否则 multistart Regret-3；`stage="survival"` |
| `_wrap_repairs` | `(operators, vns)`（static） | `list[Callable]` | 每个修复后接 `vns.improve` |
| `_run_stage` | `(initial, rng, *, stage, iterations, destroy_operators, vns)` | `(acceptance, result, history)` | 配 `ALNS(rng)`、RouletteWheel `[5,2,1,0]`、SA（阶段二起温×0.5）、停止规则；`algorithm.iterate` |
| `_orient_routes_for_energy` | `(state)` | `TwoStageState` | 对每条路线尝试反转内部顺序；若时间不变且能耗下降则接受 |
| `_result_from_state` | `(state, seed, started_at, history, metadata)`（static） | `SolveResult` | 重算车队；`objective=total_time`；统计 station visits/active vehicles/min SOC |
| `solve` | `(seed=None)` | `SolveResult` | 两阶段主流程；阶段一无严格可行解 → `RuntimeError`；合并两段历史；写 metadata |
| `solve`（模块级） | `(instance_path, matrix_path, config=None, seed=42)` | `SolveResult` | 对外入口 |

**关键逻辑**：
- 阶段一必须产生 `best_archive`（物理可行），否则无法定义 `E*`，直接报错。
- 阶段二初始解 = 阶段一 `best_archive.routes`，`e_star=E*`；`unassigned=[]`。
- 阶段二只输出 `archive_feasible` 的解（物理+预算），搜索过程中允许超预算（软惩罚）。
- 收尾 `_orient_routes_for_energy` 只在“时间不变”时降能耗，不破坏阶段二目标。

#### 1.3.9 `src/weighted_operators.py` — 单阶段人民币目标的破坏/修复算子

| 函数 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `_removal_count` | `(rng, population_size)` | `int` | 15%–30% 破坏规模，带小 N 下限 |
| `_assigned_customers` | `(state)` | `list[int]` | 已分配客户 |
| `_remove_customers` | `(state, removals)` | `WeightedState` | 移除并保留未分配列表 |
| `_feasible_metric` | `(state)` | `float` | 不含覆盖罚的货币指标（插入比较用） |
| `_route_metric` | `(state, route_result)` | `float` | 单路线货币指标 |
| `_route_shadow_cost` | `(state, route, result)` | `float` | 阴影行驶/服务暴露折合元 |
| `random_removal` | `(state, rng)` | `WeightedState` | 随机移除 |
| `worst_monetary_removal` | `(state, rng)` | `WeightedState` | 移除边际货币成本最大者 |
| `temporal_relatedness_removal` | `(state, rng)` | `WeightedState` | 空间/到达时间/阴影状态/载荷相关 |
| `shadow_extreme_removal` | `(state, rng)` | `WeightedState` | 移除阴影暴露成本最大者 |
| `redundant_station_removal` | `(state, rng)` | `WeightedState` | 删除“加成本但不保 SOC 可行”的充电访问 |
| `_candidate_states_for_node` | `(state, node_id)` | `list[WeightedState]` | 枚举可行插入；必要时才搜充电 |
| `_predict_charging_routes` | `(state, route)` | `WeightedState` | 修复首个 SOC 违约边，循环到安全上限 |
| `greedy_weighted_insertion` | `(state, rng)` | `WeightedState` | 反复取全局最便宜插入 |
| `regret2_weighted_insertion` | `(state, rng)` | `WeightedState` | Regret-2 |
| `regret_k_weighted_insertion` | `(state, rng, k=3, noise_fraction=0.0)` | `WeightedState` | 并行 Regret-k，可带种子噪声 |
| `light_priority_insertion` | `(state, rng)` | `WeightedState` | 货币增量 + 阴影暴露引导项 |
| `charging_predictive_insertion` | `(state, rng)` | `WeightedState` | 插入并就地修复预测的 SOC 违约 |
| `DEFAULT_DESTROY_OPERATORS` | 3 个 | — | random/worst/temporal |
| `DEFAULT_REPAIR_OPERATORS` | 2 个 | — | greedy/regret2 |
| `IMPROVED_REPAIR_OPERATORS` | 3 个 | — | greedy/regret2/charging_predictive |

**边界**：`LIGHT_GUIDANCE_WEIGHT=0.25`、`MAX_PREDICTED_STATION_INSERTIONS=2`；插入比较用 `_feasible_metric`（不含覆盖罚），避免罚项淹没真实增量。

#### 1.3.10 `src/local_search.py` — 邻域、禁忌与 VNS

| 成员 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `_customer_positions` | `(state)` | `[(route,pos,node),...]` | 客户位置 |
| `sample_neighbor` | `(state, rng, neighborhood)` | `(state, signature) \| None` | 四邻域采样：`relocate/swap/two_opt/station_edit`；`station_edit` 随机删站或插站（避免插在同站旁形成零长访问） |
| `NEIGHBORHOODS` | `("two_opt","relocate","swap","station_edit")` | — | 邻域顺序 |
| `TabuSearchIntensifier` | `config` | `improve(state,rng)`、`metadata()` | 短时禁忌：每步采样 30 个候选，禁忌表 + aspiration，tenure 7–15 |
| `VariableNeighborhoodSearch` | `config` | `improve(state,rng)`、`metadata()` | VND：最多 3 轮，每邻域 30 候选；邻域改进即重置索引；全邻域无改进 → shaking 随机邻域重启 |
| `_physical_feasible` | `(state)`（static） | `bool` | `state.is_feasible` |
| `_archive_feasible` | `(state)`（static） | `bool` | 物理可行且（阶段二）预算可行 |

**边界**：VNS 返回的是“本次调用见过的最优可行状态”，不保证单调；shaking 后仍回到 `best` 而不是 `working`。

#### 1.3.11 `src/initial_solution.py` — 初始解构造

| 函数 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `greedy_initial_solution` | `(evaluator, objective, rng, config)` | `WeightedState` | 原贪婪构造；Regret-2 仅作失败兜底 |
| `regret2_initial_solution` | `(evaluator, objective, rng, config)` | `WeightedState` | 全程并行 Regret-2，从空路线构造 |
| `multistart_regret3_initial_solution` | `(evaluator, objective, rng, config)` | `WeightedState` | 多次带噪声 Regret-3，取最优可行；`config.initial_multistart_count` / `regret_noise_fraction` |

**调用关系**：`two_stage_alns_vns._initial_state` 用 `multistart_regret3`，并传入“能耗优先”的 `ObjectiveConfig`；`alns_baseline` 可通过 `initial_solution_builder` 注入。
**边界**：构造失败可能留下 `unassigned`；两阶段入口会从路线反推缺失客户并合并。

#### 1.3.12 `src/objective.py` — 单阶段人民币加权目标

| 成员 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `ObjectiveConfig` | `energy_cost_yuan_per_kwh=1050, time_cost_yuan_per_vehicle_hour=4050, missing=1e12, duplicate=1e12, infeasible_route=1e11` | `metric_value(E,T)`、`evaluate(E,T,missing,duplicate,infeasible)` | 月表任务等效成本；罚项 |
| `ObjectiveBreakdown` | `energy_cost_yuan, time_cost_yuan, penalty_yuan, total_yuan` | `total` 属性 | 可审计分解 |

**边界**：这是“单阶段基线”的口径，**不是**两阶段目标；两阶段用 `TwoStageObjective`（纯 `Z_E` / `Z_T` + 预算惩罚）。

#### 1.3.13 Gurobi 模型族

| 文件 | 类/入口 | 定位 | 关键点 |
|---|---|---|---|
| `gurobi_solver.py`（961 行） | `GurobiDirectSolver`、模块级 `solve` | 8.19 常规场景的**直接弧模型**（式14–43） | 变量 `x[i,j,k]` 弧、`visit`、`active`、`Qout`、`arc_payload`、`A/D` 到发时刻、`u/uout` 电量；`_build_arcs` 含空路线；`_assert_conventional_scenario` 拒绝动态场景；`_time_horizon` 数据推导上界；`_set_mip_start` 用 ALNS 构造解热启动；`_extract_routes` 沿弧追踪；`_collect_multiobjective_passes`/`_optimize` 记录 gap 序列；`solve` 求解后**严格重评估**导出路线 |
| `gurobi_original.py`（24 行） | `solve` | 兼容旧脚本的模块级入口 | 默认执行原始完整模型 |
| `gurobi_two_stage.py`（247 行） | `GurobiTwoStageSolver(GurobiTwoIndexExperimentalSolver)` | 两阶段 ε-约束基准（3.3） | 先 `Ze`，再在 `Ze≤(1+ε)E*` 下 `Zt`；`_stage_gap` 读单目标 gap |
| `gurobi_three_index_two_stage.py`（333 行） | `GurobiThreeIndexTwoStageSolver(GurobiDirectSolver)` | 常规全光照场景的三索引两阶段 | 三遍：能耗 → 时间 → 同时间能耗 tie-break；每阶段独立时限 |
| `gurobi_multiobjective.py`（118 行） | `_RawZeZtMixin`、`GurobiDirectMultiObjectiveSolver`、`GurobiTwoIndexMultiObjectiveSolver` | 原生字典序多目标 | 把临时加权目标替换为原始 `Ze/Zt`；输出多目标 pass 元数据 |
| `gurobi_two_index_experimental.py`（380 行） | `GurobiTwoIndexExperimentalSolver(GurobiDirectSolver)` | 二维载荷流 + 补给站克隆简化模型 | `station_clone_count`；排除零距离克隆弧；最少车队割；`_set_two_index_mip_start` 映射到全局唯一克隆；`_extract_routes` 分解 depot 路径 |
| `gurobi_two_index_solver.py`（20 行） | `GurobiTwoIndexSolver(GurobiDirectSolver)` | 已退役名字的兼容别名 | 始终构建原始三索引模型 |
| `gurobi_full_model.py`（818 行） | `GurobiFullModelSolver`、`GurobiFullMultiObjectiveSolver`、`GurobiFullEpsilonSolver` | 第一章完整动态三索引（式18–45） | 密集内部节点 ID + 补给站克隆；`_clip_light` 式(5) 两情形；`_arc_profile` 每条弧的光/影剖面；PWL/indicator 服务光照逻辑；原生多目标或 ε 序列；`_build_result` 统一结果 |

**共同边界**：所有 Gurobi 结果都用 `RouteEvaluator` 严格重算；`gurobi_total_wall_limit_seconds`/`export_grace` 是诊断用端到端预算，正式 3.3 默认关闭（3600 s 只作用于 `optimize()`）；Windows 中文路径用 `model_str`/ASCII 临时目录规避。

**`GurobiDirectSolver` 方法清单**（`gurobi_solver.py`）：
| 方法 | 参数 → 返回 | 作用 |
|---|---|---|
| `__init__` | `(instance_path, matrix_path, config=None, initial_routes=None, initial_construction_seconds=None, use_minimum_fleet_cut=False, use_time_state=True, use_path_ordering=False)` → `None` | 存路径/配置；建 evaluator；选择是否用时间状态/路径规范化 |
| `_build_arcs` | `()` → `list[(i,j)]` | 所有合法有向弧（含空路线 `start→end`） |
| `_assert_conventional_scenario` | `()` → `None` | 拒绝动态场景，避免静默求解替代模型 |
| `_distance` | `(i,j)` → `float` | 矩阵距离 |
| `edge_energy_coefficients` | `(i,j)` → `(fixed, payload_coef)` | 边能耗 = `fixed + payload_coef·Qout_i`（kWh） |
| `_time_horizon` | `()` → `float` | 数据推导的安全时间上界 |
| `_build_model` | `(actual_seed)` → `gp.Model` | 建式(14)–(43) 全部变量/约束 |
| `_set_mip_start` | `(x, actual_seed)` → `None` | 用 ALNS 构造解做纯 MIP warm start |
| `_extract_routes` | `(x)` → `list[list[int]]` | 从虚拟起点沿弧追踪到虚拟终点 |
| `_relative_gap` | `(incumbent, bound)`（static） → `float` | Gurobi 风格相对 gap |
| `_safe_model_float` | `(model, attribute)`（static） → `float \| None` | 安全读取数值属性 |
| `_collect_multiobjective_passes` | `(model)`（static） → `list[dict]` | 收集多目标每 pass 的目标值/界 |
| `_optimize` | `(model)` → `None` | 优化；可选持久化 incumbent/bound gap 序列 |
| `_effective_optimizer_time_limit` | `(build_seconds)` → `float` | 预留导出时间后的有效时限 |
| `solve` | `(seed=None)` → `SolveResult` | 建模/求解/导出/严格重评估 |

**`GurobiFullModelSolver` 方法清单**（`gurobi_full_model.py`）：
| 方法 | 参数 → 返回 | 作用 |
|---|---|---|
| `__init__` | `(instance_path, matrix_path, config, station_clone_count=None, zt_tolerance=...)` | 完整动态模型配置 |
| `_build_index_sets` | `()` → `None` | 密集内部节点 ID + 补给站安全克隆 |
| `_build_arcs` | `()` → `list[(i,j)]` | 合法弧；排除零长克隆↔克隆环 |
| `_distance` / `_time_horizon` | `(i,j)` / `()` | 距离/时间上界 |
| `_configure_model` | `(model, actual_seed, horizon)` → `None` | 统一 Gurobi 控制参数 |
| `_clip_light` | `(distance, departure, xi, params, dx)` → `float` | 式(5) 及其两情形在某一时刻的光照距离 |
| `_arc_profile` | `(i,j,distance,horizon)` → `dict` | 每条弧的光/影剖面 |
| `_add_service_light_logic` | `(model, B, y, light, shadow, horizon)` → `None` | 节点服务状态与移动界线在 `B_i^k` 处关联（PWL/indicator） |
| `_build_model` | `(actual_seed)` → `gp.Model` | 建第一章 MILP |
| `_status_name` / `_safe_float` / `_json_number` | 状态/属性/数值 | 状态名、非有限值转 JSON 字符串 |
| `_extract_routes` | `(x)` → `list[list[int]]` | 解路径 |
| `_build_result` | `(model, x, actual_seed, started, method, metadata, routes_override=None)` → `SolveResult` | 统一结果 |
| `_set_native_objectives` | `(model, total_energy, total_time, epsilon)` → `None` | 原生字典序或 ε 序列目标 |
| `_collect_passes` | `(model)` → `list[dict]` | 多目标每 pass 属性 |
| `solve` | `(seed=None, solve_method="...", epsilon=0.1)` → `SolveResult` | 原生多目标或 ε 序列求解 |

**`GurobiThreeIndexTwoStageSolver`**：`__init__`（阶段时限/tie-break/zt_tol）、`_status_name`、`_gap`、`_bound`、`_remaining`、`_requested_limit`、`_empty_result`、`solve`（能耗→时间→同时间能耗 tie-break 三遍）。
**`GurobiTwoIndexExperimentalSolver`**：`__init__`（`station_clone_count`）、`_build_two_index_arcs`、`_minimum_vehicle_count`、`_build_model`、`_set_two_index_mip_start`、`_extract_routes`、`solve`。
**`GurobiTwoStageSolver`**：`_status_name`、`_stage_gap`、`solve(seed, epsilon)`（先 Ze 后 ε 约束 Zt）。

#### 1.3.14 `src/generator.py` / `src/visualizer.py`

| 文件 | 内容 |
|---|---|
| `generator.py` | `LunarInstanceGenerator(map_size, num_customers, num_stations, num_craters, num_vehicles, latitude_deg)`：`generate_craters`（不覆盖主站、互不重叠）、`_is_in_crater`、`generate_customers`、`generate_stations`（避开陨石坑）、`verify_energy_feasibility`（Energy Island Check）、`export_to_json` |
| `visualizer.py` | `LunarVisualizer(instance_path)`：`_setup_fonts`（中英文字体）、`_get_intersected_crater`、`_draw_shortest_arc_path`（切线-圆弧）、`plot_routes`（2D）、`plot_3d_space_time_routes`（时空 3D） |

**边界**：生成器保证陨石坑不重叠（preprocessor 的可见图前提）；visualizer 的圆弧绘制与 preprocessor 的几何口径需保持一致（同一 crater 半径/圆心）。

### 1.4 `experiments/` 与 `tests/`（逐文件职责）

> 2Stage 的 `experiments/` 有 40+ 个脚本，按论文小节/对照目的分组。它们不是库入口，均以 `python experiments/xxx.py` 运行，读 `data/formal_instances` 等，写 `result/`/`outputs/`/`paper_figures/`。

**A. 3.2 两阶段主实验**

| 文件 | 职责 |
|---|---|
| `run_section_3_2_two_stage.py` | 3.2 完整两阶段 ALNS-VNS 实验（典型算例/多算例） |
| `run_typical_two_stage_test.py` | 典型算例 10 种子两阶段测试 |
| `exp_stage2_unified_warmstart_all_16sets.py` | 阶段二统一初始解 + 能耗界的 16 算例实验 |

**B. 3.3 算法/精确对照**

| 文件 | 职责 |
|---|---|
| `run_section_3_3_alns_10seeds.py` | ALNS / ALNS-VNS 多种子 |
| `run_section_3_3_two_stage.py` | 两阶段正式对照 |
| `run_section_3_3_gurobi_full_vs_alnsvns.py` | 完整三索引 Gurobi vs 两阶段 ALNS-VNS |
| `run_section_3_3_n10_alns.py` / `run_section_3_3_n10_gurobi.py` | N=10 的 ALNS / Gurobi |
| `run_all_10_candidates_*.py`（alns/gurobi_3600s/sequential/unified） | 10 个候选算例的统一/串行/分算法 runner |
| `build_table_3_3_alns_comparison.py` | 只做后处理，重建 3.3 逐算例对照表 |
| `run_full_heuristic_comparison.py` | 全启发式对比 |
| `test_gurobi_*.py`（conventional_multiobjective/selected/n5_consistency/n5_two_scenes/simplified_n50_gap5/three_index_two_stage） | 各种 Gurobi 模型一致性/规模测试 |
| `ablation_gurobi_bound_convergence.py` | Gurobi 下界/gap 收敛消融 |
| `ablation_three_index_path_ordering.py` | 三维路径规范化消融 |
| `run_gurobi_full_12runs.py` / `run_gurobi_n20_clone4.py` | 完整三索引串行/N=20 重试 |
| `verify_equal_time_energy.py` | 等时间/不同能耗审计 |
| `exp_crater_detour_pursuit_audit.py` | 环形山绕行 + 追击相遇耦合的全算例审计 |
| `test_westbound_shadow_penetration.py` | 西行阴影→光照穿透开关的影响 |

**C. 等时间/严格截止对照**

| 文件 | 职责 |
|---|---|
| `run_equal_time_all_16sets.py` | 16 算例等时间预算 |
| `run_direction2_sp_shortened_all_16sets.py` | Direction-2：SP-HALNS 缩短到 ALNS 时间 |
| `run_strict_deadline_all_16sets.py` | 严格墙钟：SP-HALNS 在 ALNS 结束时刻截断 |
| `run_A_to_S_on_sphalns_seed.py` | 用 sphalns_seed 跑 A→S |
| `export_table2_equal_time.py` / `export_table3_direction2.py` / `export_table4_strict_deadline.py` | 附录表 2/3/4 导出 |
| `run_table7_strictly_aligned_table6.py` | 表 7 与表 6 最优种子严格对齐 |
| `rerun_c20_heuristics_tiebreak.py` / `rerun_gurobi_n10_conventional_epsilon.py` | C20 重跑/tie-break；N=10 ε 重跑 |
| `run_cross_experiment_all_16sets.py` | 跨输入 16 算例基准 |

**D. 3.4 灵敏度与绘图**

| 文件 | 职责 |
|---|---|
| `run_section_3_4_two_stage.py` | 3.4 灵敏度（最大物资装载量/纬度/能耗牺牲容忍度） |
| `plot_section_3_4_paper.py` / `plot_section_3_4_sensitivity_suite.py` | 3.4 灵敏度图（后处理） |
| `journal_plotting.py` / `journal_plotting_lib.py` | 期刊级绘图库 |
| `plot_figure2_network.py` / `plot_figure2_network_v2.py` | 图 2 网络/时变状态传播 |
| `paper_figures/Fig2_月表科研站运输网络/plot_figure2_network.py` 等 | 论文图目录内的复现脚本 |
| `run_reviewer1_supplements.py` | 审稿人 1 补充实验 |

**`tests/`**：

| 文件 | 守门对象 |
|---|---|
| `test_two_stage.py` | 两阶段目标/状态协议 |
| `test_model_819.py` | 8.19 物理模型 |
| `test_section_3_3_schedule.py` | 3.3 调度口径 |
| `test_single_stage_algorithms.py` | 单阶段 1–5 步回归 |
| `test_gurobi_formulation.py` | 禁止把 Gurobi 调用路由到二索引模型 |

### 1.5 2Stage 的数据流与边界

**输入**：
- `instance.json`：`depot{id,x,y}`、`customers[{id,x,y,demand,service_time}]`、`stations[{id,x,y}]`、`parameters{M_0,g_moon,C_r,eta_mech,P_cool,P_heat,v_light,v_shadow,v_term,Q_max,E_max,SOC_min,r_c,num_vehicles,X_shadow_start,...}`。
- `matrix.json`：`node_ids`（物理 ID 顺序）、`matrix`（n×n 距离，**单位 km**——`micro_distance_matrix.json` 中 (10,50)→(30,70) 的值为 28.2843，与 km 网格欧氏距离一致；`calculate_edge` 里 `distance*1000` 转米后代入 `F·d/3.6e6` 正确）。
- 预处理：`preprocessor.DistanceMatrixBuilder` 生成绕障矩阵。

**输出**：`SolveResult` → `to_dict()` / `export_json()`；`SearchHistory` 四列；`metadata` 含 `epsilon/e_star/energy_limit/stage1_best_energy/stage2_best_time/final_energy/overrun/两段初始路线/VNS 统计/两段迭代数`。

**边界**：
1. 阶段一必须严格可行，否则无法进入阶段二（`RuntimeError`）。
2. 阶段二允许搜索中越预算，但最终只输出 `archive_feasible`；`_orient_routes_for_energy` 只在时间不变时降能耗。
3. 评估器要求 depot 起止、中间无 depot、客户不重复、到站 SOC ≥ `SOC_min·E_max`、载荷 ≤ `Q_max`、充电站按 `r_c` 补到 `E_max`。
4. Gurobi 模型族对场景有限制（常规全光照/动态），`_assert_conventional_scenario` 会拒绝不匹配场景，避免“静默求解替代模型”。
5. 2Stage 工作区有未提交改动，`src/two_stage_alns_vns.py` / `solver_common.py` 的实际行为以工作区为准；若要与论文表格对账，应固定 commit。

---

## 2. 核实记录与待确认项

### 2.1 已核实

| 事项 | 位置 | 结论 |
|---|---|---|
| 距离矩阵单位 | `data/micro_distance_matrix.json` + `evaluator.calculate_edge` | **km**：`map_size=100` 的 km 网格，(10,50)→(30,70) 值为 28.2843，与欧氏距离一致；`distance*1000` 转米后代入 `F·d/3.6e6` 正确 |
| 预处理返回约定 | `src/preprocessor.py` | `load_instance`/`build_matrix` 返回 `None`，结果写入 `self`；`export_matrix` 返回矩阵并写 JSON |
| 阶段一失败处理 | `TwoStageALNSVNSSolver.solve` | 阶段一没有严格可行解时直接 `RuntimeError`，不会用不可行解定义 `E*` |

### 2.2 仍需作者确认

| 事项 | 位置 | 说明 |
|---|---|---|
| 工作区与 HEAD 的差异 | `src/solver_common.py`、`src/two_stage_alns_vns.py` | 当前为 `M`；论文表格对账前应固定 commit 或提交改动 |
| 生成器与评估器的参数口径 | `src/generator.py` vs `data/formal_instances/*` | 生成器默认参数（`E_max=100`、`v_shadow=5` 等）与部分数据文件（如 `micro_instance.json` 的 `E_max=60`）不同；正式实验以数据文件为准，但需确认没有混用 |

---

## 3. 运行入口速查

```bash
python experiments/run_section_3_2_two_stage.py
python experiments/run_section_3_3_two_stage.py
python experiments/run_section_3_4_two_stage.py
python experiments/run_typical_two_stage_test.py
python -m pytest tests -q
```
