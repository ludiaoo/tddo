# tddo 与 2StageTDEVRPsolver 建模对照

> 本文只做建模层面的对照：决策变量、约束、算法三块。两份独立的逐文件说明见同目录 `01_`、`03_`。
> 证据来源：本项目 `docs/工程手册.md`、`docs/笔记/约束逐条翻译.md`、`src/`，以及 2Stage 项目
> `C:/Users/Admin/Desktop/研二上/月表/01_已完成论文_月表生存能耗两阶段路径规划/代码/2StageTDEVRPsolver/`。
> 两个项目**互不引用代码**，只在 ALNS / State / Operator / SA / VNS 的范式与统计纪律上同源。

## 0. 一句话定位

| | tddo | 2StageTDEVRPsolver |
|---|---|---|
| 场景 | 地面卡车—无人机协同配送（mFSTSP / TDDO 变体） | 月表时变光照下的生存—效率两阶段路径规划 |
| 优化对象 | **单目标**成本：`Z = 电费 + 油费 + 司机工时` | **字典序双目标**：先 `min Z_E`（式15），再在 `Z_E ≤ (1+ε)E*` 下 `min Z_T`（式16） |
| 物理来源 | 路网距离矩阵 + 直线飞行 + 时空禁飞区 | 明暗界线推移 + 追击/迎面相遇 + 牵引/热管理能耗 + 充电 SOC |
| 求解格局 | ALNS 主解 + Gurobi 小规模定标 | 两阶段 ALNS-VNS 主解 + 7 个 Gurobi 模型族对照 |

---

## 1. 决策变量

### 1.1 tddo

**文献符号**（`docs/工程手册.md` §2.2）：

| 类型 | 变量 | 含义 |
|---|---|---|
| 0-1 | `x^k_ij` / `y^k_ij` / `α^k_ij` | 卡车走 i→j / 无人机**自飞** i→j / 卡车**载着**无人机走 i→j |
| 0-1 | `w^k_i` | 卡车 k 在 i **起飞或回收**（同一个 0-1 承担两件事——问题根源） |
| 0-1 | `z^start_ih / z^end_ih / δ_ih / s_ih` | 禁飞区的时空判定，`s = γ·δ` |
| 0-1 | `p^k_ij / u^k_i` | 序关系 / MTZ 位置 |
| 连续 | `q_ijh` | McCormick 辅助，线性化绕行双线性项（式75–78） |
| 连续≥0 | `T^T_i / T^D_i` | 卡车 / 无人机到达 i 的时刻 |
| 连续≥0 | `F^k_i / G^k_i` | 卡车到达 i 时的派件 / 取件车载量 |
| 连续≥0 | `f^a_i / g^a_i / f^t_i / g^t_i` | 无人机到达 i 时 / 交接后的派件、取件在机量 |
| 连续≥0 | `e^k_i` | 累计能耗 |

**代码落地**：
- `src/milp.py:103-138` 原模型：`x, y, ec, wl, wr, al, u, Tt/Td/TtEnd, F/G/fa/ga/ft, E`。
  代码层其实已把 `w` 拆成 `wl/wr`，但 `lr_once: wl+wr≤1`（L193）仍禁止同点先降后起。
- `src/milp_hs.py:95-129` W1 换电模型：再拆三类为到达/出发两侧——`Ta/Td`、`fa_in/fa_out`、
  `ga_in/ga_out`、`Ein/Eout`，共享其余变量。拆分是必要的：朴素的删 `lr_once` 无效
  （还耦合着 `lr_truck_visit`、`Td_zero_at_launch`、`fa/ga/ft` 递推）。
- 启发式侧 `src/solution.py:33-87`：`Sortie = (launch, recover, customers)`，其中 `launch/recover`
  是 **nodes 位置下标**、`customers` 是**客户编号**；`Route = (truck, nodes=[0,...,0], sorties)`；
  `Solution = routes`。两套编号的锚点转换由 `route_to_specs/route_from_specs` 负责，
  后者会静默丢弃失效架次——`adapt_tddo.py` 的"端点离最近停靠 >80m 报警"就是防这个。

### 1.2 2Stage

**直接弧三索引**（`src/gurobi_solver.py:157-234`，式14–43）：

| 变量 | 域 | 含义 |
|---|---|---|
| `x[i,j,k]` | {0,1} | 弧选择，含空路线 `start→end` |
| `y[i,k]` (=visit) | {0,1} | 服务点 i 由车 k 访问 |
| `active[k]` | {0,1} | `1 − x[start,end,k]` |
| `Qout[i,k]` | [0,Q_max] | 离开 i 的载荷 |
| `z[i,j,k]` (=arc_payload) | [0,Q_max] | `Qout_i·x_ijk` 的精确 McCormick 线性化 |
| `A[i,k]/D[i,k]` | [0,horizon] | 到 / 发时刻（无时间模型时换 MTZ `order`） |
| `u/uout[i,k]` | [0,E_max] | 到 / 发电量 |
| `first_service_node[k]` | int | 可选，路径规范化 |

**完整动态三索引**（`src/gurobi_full_model.py:255-265,354-388`，式18–45）：节点密集编号，
补给站按 `station_clone_count = 客户数+1` 克隆（支持同站重复访问，克隆序约束 L290-297，
排除零长克隆弧 L96-102）。新增 `B[i,k]` 服务开始时刻、`service_light/shadow[i,k]` 服务明暗、
`light_raw/light_arc[i,j,k]` 弧光照距离（PWL / 0-1 step / 常数三分支 L363-380）、`payload_arc`。

**两索引实验模型**（`src/gurobi_two_index_experimental.py:139-146`）：去掉车辆索引 k，
`x[i,j]`、弧载荷 `w[i,j]`、`station_visit`、`order`、`u/uout` 按节点而非 (节点,车)；每站默认 3 克隆。

### 1.3 关键差异

- **tddo 的变量围绕"车—机同步"**：多出 `y/α/w` 与两套载荷流，复杂度在**异构协同**。
- **2Stage 的变量围绕"时间—光照耦合"**：多出到发时刻、电量、光照剖面，复杂度在**时变物理**。
- **McCormick 两处用途不同**：tddo 的 `q` 线性化禁飞绕行双线性项；2Stage 的 `z` 线性化
  载荷 × 弧选择。都是"精确求解必须付出"的代价。

---

## 2. 约束

### 2.1 tddo：79 条，分两半处理

按 `docs/工程手册.md` §2.4 与 `docs/笔记/约束逐条翻译.md`：

| 族 | 编号 | 负责方 |
|---|---|---|
| 路径 | (2)–(12) 出入仓、流守恒、`α+y≤1`、消子环 | **结构自动** |
| 访问 | (16)–(19) 每客户恰被一个"车—机"对访问 | **结构自动** |
| 序列 | (44)–(49) 起终点、不重复访问、序关系 | **结构自动** |
| 部分载荷 | (50)(51)(69)–(72) | **结构自动** |
| 禁飞 | (13)–(15)(32)–(34) | 显式 `service_ok` / `drone_leg` |
| 同步 | (20)–(21) 起降发生在卡车在位时 | 显式 `DRONE_BUSY` / `LR_SAME_NODE` |
| 时刻 | (22)–(31) 卡车递推（≥，须等机）、无人机递推、rendezvous | 显式逐段推进 |
| 时间窗 | (35)–(38) `T_i + τ_ij ≤ l_j`（**不是** `T_j ≤ l_j`） | 显式，易错 |
| 能耗 | (39)–(43) 逐段累加、起飞清零、≤ `η·E_max` | 显式 |
| 载荷 | (52)–(68)(73) 双向载荷递推、容量 | 显式，最易错 |
| 目标 | (74)–(79) 三项成本 + McCormick | 启发式直接算 (74)；`q` 只有 MILP 需要 |

**为什么一半"结构自动"**：解的表示把"谁服务谁、在哪个位置起降"直接写进数据结构
（§1.1），流守恒、唯一访问、起降点在卡车路径上无从违反。剩下显式检查的只有 5 类，
对应 `src/evaluator.py:27-36` 的 8 种违约码（`TW_TRUCK/TW_DRONE/SOC/CAP_TRUCK/CAP_DRONE/NFZ/DRONE_BUSY/LR_SAME_NODE/BATTERY`）。

**目标 (74)** 三项：无人机电费〔段载荷 ×(直线+绕行距)× 电价，`E=d·(e·L+b)`〕、
卡车油费〔路网距 × 油耗 × 油价〕、司机工时费〔回仓时刻 × 时薪，占 68–79%〕。
绕行项 `Σ_h d_ijh(z_end − z_start)` 在 MILP 侧用 `q` 做 McCormick 线性化。

**`w_i` 问题（M9.15 / M9.16）**：单个 `w_i` 同时表示起飞与回收，使递推 (23) 拿卡车到达时刻
当起飞基准（机还没落地），模型内部不自洽；`src/evaluator.py:136-143` 直接判 `LR_SAME_NODE`
不可行。放开 hotswap 是零资本改动，但效果显著：
- M9.15：成本 −2.26%（16/16 算例、140/20 种子，p=6.4e−18）；第二架机净贡献仅 −0.68%（c*=0.37 $/架/班次）。
- M9.16：4/4 个 10 客户算例的**已证明最优值被打破**，分别低 4.33% / 0.56% / 0.18% / 0.17%。
结论：**"一车多机"不是杠杆，变量定义才是。**

### 2.2 2Stage：物理层 + 两层目标

**直接弧模型**（`src/gurobi_solver.py:245-455`）：式17–20 客户覆盖 / 车库出入 / 入出流 = visit /
车辆序对称；式21–26 载荷传播 + indicator `load[j]=到达载荷+需求` + `z` 上下界；
式27–43 客户 `D=A+service_time`、站 `D=A+(E_max−u)/r_c`、SOC∈[SOC_min·E_max, E_max]
（到/发/返库）、客户耗 `P_cool·τ`、站满电、时间/电量 indicator 传播。
边能耗 = `fixed + 系数·z`（全光照式11/13 的仿射形式）。

**完整动态模型**（`src/gurobi_full_model.py:276-432`）：式18–21 覆盖 / 流 / 克隆序；
式22–27 big-M 载荷；式28–34、43–44 A/B/D 与服务明暗；`_clip_light`/`_arc_profile`（L160-211）
实现式(5) 两情形生成 PWL 光照剖面；
`travel = d/v_shadow + (1/v_light − 1/v_shadow)·arc_light`；
`energy = 牵引(M0·x + payload_arc) + P_heat·d/v_shadow·x + (P_cool/v_light − P_heat/v_shadow)·arc_light`。

**两阶段目标与连接**（`src/two_stage_objective.py:80-138`）：`Z_E`（式15）、`Z_T`（式16），
式(31) `E_limit = (1+ε)·E*`，`overrun = max(0, E − limit)`；阶段一 score = `E + 物理罚`，
阶段二 score = `T + 1e6·overrun + 物理罚`。Gurobi 侧显式 ε 序列为
`total_energy ≤ (1+ε)E* + 1e-8` 后最小化 ZT 再做同时间能耗 tie-break（L713-749）；
原生多目标优先级 2/1/0、Ze reltol=ε（L550-556）。

**物理层**（`src/evaluator.py:96-162,206-277`）：
- 明暗界线 `X_s(t) = X_shadow_start − v_term·t`，节点 `x > X_s(t)+tol` 为阴影。
- 西行是**同向追击** `v_term − v_x`，东行/南北是**迎面相遇** `v_term + v_x`；
  `light_distance = min(d, v_light·gap/v_rel)`；`travel = light/v_light + shadow/v_shadow`。
- 牵引 `m·g_moon·C_r·d·1000/(3.6e6·η_mech)`；热耗 `light·P_cool/v_light + shadow·P_heat/v_shadow`。
- 逐边传播 SOC ≥ `SOC_min·E_max`、Q ≤ `Q_max`、服务热耗按服务时刻明暗、站按 `r_c` 瞬充至 `E_max`（无排队）。
- 距离矩阵单位 **km**（`calculate_edge` 里 `distance*1000` 转米后代入公式）。

**物理可行与预算为何分开**：阶段二搜索必须允许暂时越过 ε 预算，否则界把邻域锁死；
所以预算违反走软惩罚，只有 `archive_feasible = 物理可行 ∧ 预算可行` 的解才进归档。
物理罚由严格评估器独立给出，不混进目标值。

### 2.3 关键差异

| | tddo | 2Stage |
|---|---|---|
| 约束来源 | 文献模型式(2)–(79)，以组合结构为主 | 物理推导式(1)–(16)，以连续物理传播为主 |
| 不可行处理 | 违约码，启发式早期判定 | 软惩罚 + 严格归档，搜索中允许暂时越界 |
| 时间窗 | 有，客户 `e_i/l_i` | 无，但**时间本身改变边的物理性质**（明暗界线） |
| 目标结构 | 三项加权求和 | 字典序双目标 + ε 连接约束 |

---

## 3. 算法

### 3.1 tddo

**ALNS**（`src/alns.py`、`src/operators.py`）：
- 破坏 4 种：`random / worst (WORST_WINDOW=1.0) / related (NFZ_DISCOUNT=0.6) / shuffle`。
- 修复 4 种：`random / truck（末尾二次转换）/ drone / equal`。
- 候选粗排 `TOP_K=6`、`fast=True` 早退、`_keeps_all` 防丢架次。
- SA：`exp(−Δ/T)`，四档权重 +2/+1/+0.5/×0.9，`WEIGHT_FLOOR=0.05`，
  `T0=Δ_med/ln2`，`α=(1e−3)^(1/iters)`；停滞 200 次 `_kick`（移除 50% 插回、抬温到 0.2·T0，
  超 1.3×最优则退回）。
- 初始解 `build_initial` 两阶段：按 slack 最小追加卡车路线 → 按 slack 改派架次（前驱/后继锚点）。
- 局部搜索 `local_search.polish_anchors` 四邻域平移起降锚点，只接受严格降成本。

**精确侧**：**只有 Gurobi 一个后端**（`pyproject.toml` gurobipy==13.0.3，`milp.py`/`milp_hs.py`
都用 `gp.Model`）。`milp.py` 原模型（不建 NFZ/悬停、MTZ 消子环、limit 900s、`fix` 钉解做 IIS 诊断）；
`milp_hs.py` W1 换电模型（到达/出发拆分、默认 `allow_hotswap=True`、limit 300s、含电池库存与 `tight_ft`）。
> 澄清：HiGHS 双后端属于 **or-research** 项目的 `milp_lab.py`，不是 tddo。

**实验数字**：16 算例 n=10/25/50/100、K=2–14；2000 轮 × 10 种子；
Saving 32.5–68.7%，均值 51.4%；10 客户 4 例 Gurobi 全证最优 gap 0%，
ALNS gap 0/0/0.004/1.22%，MILP 13–254s；100 客户 ALNS 124–187s；PSO +13.3%；参数消融 +1.76%。

### 3.2 2Stage

**主流程**（`src/two_stage_alns_vns.py:407-481`）：
1. 阶段一：multistart Regret-3 初始解（构造权重 `energy=1, time=1e−9`，L200-206），
   目标 `Z_E + 物理罚`，取 `E* = best_archive.total_energy`，`E_limit = (1+ε)E*`。
2. 阶段二：从 `best_archive.routes` 起，`e_star=E*`，目标 `Z_T + 越界罚 + 物理罚`。
3. 收尾 `_orient_routes_for_energy`：仅在时间不变时反转路线降能耗，不破坏阶段二目标。
4. 阶段一无严格可行解 → `RuntimeError`（不能用不可行解定义 E*）。

**算子与参数**：
- 阶段一 4 破坏 = random + temporal_related + shadow_extreme + redundant_station（L181-188）；
  阶段二 5 破坏再加 worst（L190-198）。
- 修复 4 = greedy / regret2 / charging_predictive / light_priority，每个后接 `vns.improve`（L257-290）。
- VNS 四邻域 `two_opt / relocate / swap / station_edit`，3 轮 × 30 候选，失败 shaking；
  TS 30 候选、tenure 7–15。
- SA `T0=1e5 / T_end=100 / cooling=0.995 / decay=0.8`，RouletteWheel `[5,2,1,0]`，
  每阶段 1000 轮、早停 ≥300、ε=0.1、阶段二起温 ×0.5。
- 归档按**真实阶段主目标**排序（不是带罚的搜索分），平局时阶段二比能耗、阶段一比时间。

**消融**：`alns_baseline.py` 单阶段（1050 元/kWh、4050 元/车时）、
`alns_ts.py` 修复包禁忌、`two_stage_alns_baseline.py` 两阶段无 VNS、`alns_vns.py` 兼容别名。

**Gurobi 模型族**：`gurobi_solver.py` 直接弧 MILP(14–43) 仅常规全光照
（`v_term=0` 且全节点受照，L103-113），可证全局最优；`gurobi_two_index_experimental.py`
两索引简化 + 站克隆；`gurobi_two_stage.py` 两索引 ε 两阶段；
`gurobi_three_index_two_stage.py` 三索引三遍（能耗→时间→同时间能耗）；
`gurobi_multiobjective.py` 原生字典序 Ze/Zt；`gurobi_full_model.py` 完整动态(18–45)
常规/推移两场景皆可；`gurobi_original.py`/`gurobi_two_index_solver.py` 为兼容别名。
所有模型结果都经 `RouteEvaluator` 严格重评估（L917-935）。

### 3.3 关键差异

| | tddo | 2Stage |
|---|---|---|
| 搜索单/多阶段 | 单阶段单目标 | 两阶段字典序，阶段一产出阶段二的预算 |
| 破坏算子 | 4 种，固定 | 阶段一 4 / 阶段二 5，按阶段切换 |
| 精确模型用途 | 小规模定标 + 反证建模假设 | 多粒度模型族互相验证（直接弧/两索引/完整动态） |
| 解的合法性 | 结构自动 + 违约码 | 严格物理评估器 + 软罚归档 |

---

## 4. 共同点

1. **严格评估器是单一事实来源**：tddo 的 `evaluate()`、2Stage 的 `RouteEvaluator`，
   启发式与精确解的结果都回到同一个评估器复算；2Stage 更是强制 Gurobi 结果重评估。
2. **状态增量评估**：tddo 的算子用 `fast=True` 早退；2Stage 的 `with_changed_route` 只重算变更路线。
3. **精确解只做定标**：都不声称大规模最优；tddo 10 客户 gap 0，2Stage 直接弧仅常规场景可证最优。
4. **罚项不淹没真实增量**：tddo 用 `_keeps_all` 防丢架次；2Stage 插入比较用不含覆盖罚的 `_feasible_metric`，
   归档按真实主目标排序。
5. **负结果被保留**：tddo 的 PSO +13.3%、12 组学习型算子全负；2Stage 的 VNS 不保证单调、
   shaking 后回到 `best` 而非 `working`——都写进文档而不是藏起来。
