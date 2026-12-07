# tddo 代码结构说明

> 项目路径：`D:/无人机论文复现`
> 版本基线：commit `4394c04`（`fix(ci): 补齐 scipy 依赖并修正容器内命令`）
> 分析对象：`src/` 30 个模块、`scripts/` 45 个脚本、`tests/` 31 个测试文件
> 分析方式：只读；未修改任何被测代码。

## 0. 文档说明

本文是 tddo 的**独立**代码说明，不依赖其他文档即可阅读。目标是回答四个问题：

1. 这个项目由哪些层组成，数据从哪里来到哪里去；
2. 每个 `.py` 文件负责什么，类/函数接受什么参数、返回什么、关键逻辑是什么；
3. 模块之间谁调用谁，哪些约束由“表示层”保证、哪些由评估器检查；
4. 哪些边界条件、历史坑和已知风险会影响结果。

**与其他两个项目的关系（简述）**：
- 与 `or-research`：无 Python `import` 依赖；`scripts/export_web.py` 通过 `subprocess` 调用 `or-research/amap/scripts/` 出图。
- 与 `2StageTDEVRPsolver`：互不引用；只共享 `python-alns` + State/Operator/SA/VNS 的算法范式。

**深度边界**：`src/` 做到逐文件、逐函数/类；`scripts/` 与 `tests/` 是实验驱动与守门层，做到逐文件（职责、入口、产物），不逐个私有 helper 展开。

---

## 1. 架构与逐文件说明

本节先给出分层与数据流，再按“数据接入 → 评估 → 解与初始解 → 搜索 → 精确求解 → 界面”的顺序逐文件展开。

**目录结构（顶层）**：

```text
tddo/
├── configs/            # config.toml（车队/能耗/成本/生成规则/ALNS）、instances.toml
├── data/
│   ├── raw/mFSTSP/     # 原始底图（83 MB，未入版本控制）
│   ├── instances/      # 24 个算例 JSON（16 基准 + 8 天河）
│   └── tianhe/         # 天河底图矩阵与抓取元数据
├── src/                # 30 个模块：数据、评估、解、搜索、MILP、CLI、可视化
├── scripts/            # 45 个实验/诊断/绘图/构建/训练脚本
├── tests/              # 31 个测试文件（341 项）
├── results/            # CSV、图、解 JSON
├── docs/               # 项目书、工程手册、设计笔记
├── pyproject.toml      # 打包与 `tddo` 命令注册
└── Dockerfile
```

**分层速查**：

| 层 | 模块 | 职责 |
|---|---|---|
| 数据接入 | `instance/io/io_tianhe/generator/env/amap` | 原始 CSV → `BaseProblem` → `Instance`；密钥/高德矩阵 |
| 物理与评估 | `geometry/distance/energy/cache/evaluator` | 绕行几何、能耗、时刻表、违约清单 |
| 解与构造 | `solution/initial/local_search` | 解结构、两阶段初始解、锚点平移 |
| 搜索 | `operators/alns/pso/intervention/qselect/nfz_ops/ml/*` | 破坏-修复、ALNS 主循环、PSO 对照、ML 扩展 |
| 精确求解 | `milp/milp_hs` | Gurobi 小算例精确解（不含禁飞区） |
| 界面 | `cli/visualizer/style` | 命令行、路线图、论文配色 |

### 1.1 分层与数据流

```text
configs/config.toml + configs/instances.toml
        │
        ├─ data/raw/mFSTSP/*.csv ──► src/io.py ──► BaseProblem
        │                                   │
        └─ 生成规则 ──► src/generator.py ───┴──► Instance（f,g,tw,nfz,K,params）
                                                   │
             ┌─────────────────────────────────────┼──────────────────────────┐
             ▼                                     ▼                          ▼
   src/initial.build_initial            src/alns.solve                src/milp.solve_milp
   （两阶段构造）                        （ALNS 主循环）                （nfz=() 的精确解）
             │                                     │                          │
             └──────────────► src/evaluator.evaluate ◄─────────────────────────┘
                              （GeometryCache + distance + energy）
                                     │
                         成本 / 违约清单 / RouteEval
                                     │
              ┌──────────────────────┼─────────────────────────┐
              ▼                      ▼                         ▼
     results/*.csv/json      src/visualizer（路线图）   scripts/export_web → amap HTML
```

四条主路径：

1. **算例生成（离线）**：`python -m src.generator` → `data/instances/set*.json`。
2. **启发式求解**：`tddo solve` / `scripts.run_alns` / `scripts.bench` → `Solution` + JSON/CSV。
3. **精确对照**：`scripts.run_milp` / `milp_hotswap` → `MilpResult` → 评估器复算。
4. **可视化**：`scripts.plot_routes`（matplotlib）或 `scripts.export_web`（高德）。

### 1.2 数据与实例层

#### 1.2.1 `src/__init__.py`

- 职责：包标记，模块文档字符串为“卡车-多无人机双向配送（时空禁飞区）复现”。
- 无函数/类。

#### 1.2.2 `src/instance.py` — 实例数据结构与单位换算

**依赖**：`numpy`、`dataclasses`、`math`。
**调用方**：`io`、`generator`、`evaluator`、`alns`、`operators`、`milp`、`visualizer` 等几乎所有模块。

| 成员 | 签名（参数） | 返回/副作用 | 作用与关键逻辑 |
|---|---|---|---|
| `LB_TO_KG` | 常量 `0.45359237` | — | 磅→千克；入口统一 SI 的第一道换算 |
| `KMH_TO_MS` | 常量 `1/3.6` | — | km/h→m/s |
| `to_local_xy` | `(lat, lon, lat0, lon0)` | `(x, y)` 米 | 以 `(lat0,lon0)` 为原点的局部切平面投影；用子午圈/卯酉圈曲率半径，误差 <0.05%（20 km 内） |
| `Node`（frozen dataclass） | `idx, kind, lat, lon, x, y` | — | `kind` 为 `"depot"`/`"customer"`；`x/y` 是局部平面坐标 |
| `TimeWindow`（frozen） | `e, l`（秒） | `width()` → 秒 | 客户时间窗；`e` 最早、`l` 最晚服务时刻 |
| `NFZ`（frozen） | `cx, cy, r, t_start, t_end, label=""` | `contains(x,y)`→bool；`active_at(t)`→bool | 圆形时空禁飞区：空间固定圆 + 固定时段；`contains` 含边界（+1e-9） |
| `BaseProblem`（frozen） | `name, city, nodes, truck_dist_m, truck_time_s, parcel_kg` | `n_nodes`/`n_customers` 属性；`drone_dist_m()`→`(n+1,n+1)` | 未注入取件/时间窗/禁飞区的底图；卡车矩阵是**有向路网**，无人机矩阵是欧氏距离 |
| `FleetParams`（frozen） | 见下 | `from_config(cfg)`→`FleetParams` | 车队/能耗/成本参数；配置里 lb、km/h、kW 在入口换算 |
| `Instance`（dataclass） | `set_id, base, f, g, tw, nfz, n_trucks, params, seed, allow_drones=True, allow_detour=True` | `n_customers`/`customers`/`drone_dist_m()`/`total_delivery_kg()`/`total_pickup_kg()`/`describe()` | 可直接喂给求解器的算例；两个布尔开关承载 Table 3 对照 |

`FleetParams` 字段：`drone_speed, drone_capacity, drone_battery, eta_soc, truck_capacity, launch_time, recovery_time, service_time, e_drone, b, e_truck, c_drone, c_truck, c_customer, drones_per_truck=1, allow_hotswap=False, e_hover=0.0, spare_batteries=-1, battery_mass_kg=0.0, swap_time=0.0`。
`from_config` 的换算：`drone_speed_kmh→m/s`、`drone_payload_lb/truck_capacity_lb→kg`、`hover_power_kw→kWh/s`（除以 3600）。

**调用关系**：`io.load_base_problem` 构造 `BaseProblem`；`generator.build_instance` 构造 `Instance`；`evaluator` 读 `Instance.params/base/tw/nfz`。
**边界/注意**：节点 0 必须是 depot；`tw` 长度等于客户数（节点 1..n）；`f/g` 长度等于节点数且 depot 为 0；`allow_drones=False` 与 `allow_detour=False` 是**收紧**而非删除禁飞区。

#### 1.2.3 `src/io.py` — 原始算例与配置读取

**依赖**：`pandas`、`tomllib`、`numpy`、`instance`。
**调用方**：`cli`、`generator`、`scripts.build_tianhe`、`visualizer`。

| 函数 | 签名（参数） | 返回 | 作用与关键逻辑 |
|---|---|---|---|
| `_clean_columns` | `(df)` | `DataFrame` | 列名 `strip` 并去掉前导 `%`（mFSTSP 列名带 `%` 前缀与空格） |
| `load_config` | `(path=DEFAULT_CONFIG)` | `dict` | 读 TOML；默认 `configs/config.toml` |
| `load_sets` | `(path=DEFAULT_SETS)` | `list[dict]` | 读 `configs/instances.toml` 的 `sets` |
| `load_problems_index` | `(data_root=DEFAULT_DATA_ROOT)` | `DataFrame` | 读 `problems_info.csv`（100 个基础算例索引） |
| `load_locations` | `(problem_dir)` | `(list[Node], list[float])` | 读 `tbl_locations.csv`；按列位置取 `nodeID/nodeType/lat/lon/parcel`；校验编号 0..n 连续、0 号为 depot；以 depot 为原点投影；depot 包裹重量置 0 |
| `load_truck_matrix` | `(problem_dir, n_nodes)` | `(dist[n,n], time[n,n])` | 读 `tbl_truck_travel_data_PG.csv`；校验行数 = n²、无缺失 OD；对角线置 0 |
| `load_base_problem` | `(problem_name, city, data_root=...)` | `BaseProblem` | 组合 locations + truck matrix + parcel 重量；目录不存在抛 `FileNotFoundError` |
| `dump_json` | `(obj, path)` | `None` | `json.dump(ensure_ascii=False, indent=2)`，供生成器落盘 |

**边界**：`load_locations` 用**列位置**而不是列名，防止列名清洗不彻底；`parcel_lb[0] = 0` 覆盖原始 `-1`。

#### 1.2.4 `src/io_tianhe.py` — 广州天河真实路网装载器

| 函数 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `list_tianhe_bases` | `()` | `list[str]` | 列出 `data/tianhe` 下的底图名（`set01` 形式） |
| `load_tianhe_base` | `(name, data_dir=None)` | `BaseProblem` | 读天河底图 JSON（节点、矩阵、元数据），组装为 `BaseProblem` |

**调用关系**：`generator.build_instance` 在 `set_cfg["source"]=="tianhe"` 时调用。
**边界**：天河算例的卡车矩阵来自 OSM 最短路（有向，含单行线）；坐标仍为经纬度，`Node.x/y` 由 depot 原点投影得到。

#### 1.2.5 `src/generator.py` — 算例生成（论文语境的取件/时间窗/禁飞区）

**依赖**：`io`、`instance`、`numpy`、`math`。
**调用方**：`cli._cmd_solve`、`visualizer.main`、`scripts.build_tianhe`、`scripts.scale_bench`。

| 函数 | 签名（参数） | 返回 | 作用与关键逻辑 |
|---|---|---|---|
| `_round_to` | `(step_lb, value_lb)` | `float` | 按 `step` 向上取整（lb 域） |
| `_make_pickup` | `(base, rng, ratio_lo, ratio_hi, step_lb)` | `np.ndarray` | 取件需求 `g_i ~ U(ratio_lo,ratio_hi)·f_i`，向上取整；depot 为 0 |
| `_make_time_windows` | `(base, rng, offset, spread_h, width_range)` | `tuple[TimeWindow,...]` | `e_i = offset·τ(depot→i) + U(spread_lo,spread_hi) 小时`；窗宽 `U(width_lo,width_hi)` 分钟；按客户顺序返回 |
| `_make_nfz` | `(base, rng, n_target, radius_range=(250,600), start_range=(1,2), duration_range=(1.2,2.2))` | `tuple[NFZ,...]` | 每个禁飞区以客户点为种子、圆心偏移 0.25–0.55r（保证区内至少一个客户、圆心不压节点）；半径绝对米；时段以班次起点为基准；圆心距 depot > r+500 m；最多 300 次重试/个 |
| `_fleet_size` | `(total_kg, capacity_kg, slack, lo, hi)` | `int` | `ceil(total·slack/capacity)` 后夹到 `[lo,hi]` |
| `build_instance` | `(set_cfg, cfg, base=None)` | `Instance` | 生成 f/g/tw/nfz/K；`base` 为空时按 `problems`/`source` 读底图；`K = max(容量下界, 时间窗所需路线数)`，再加 `extra_trucks` |
| `instance_to_dict` | `(inst)` | `dict` | 全 SI 单位序列化：节点、需求、时间窗、禁飞区、卡车矩阵、参数 |
| `main` | `()` | `None` | 遍历 `instances.toml`，为每条生成 JSON 到 `data/instances/` |

**关键逻辑**：
- 随机种子 `seed = generation.seed + set_id`，保证算例可复现。
- 时间窗越过 `day_length_h` 直接抛错（防止生成不可行算例）。
- 禁飞区数量 `clamp(round(n_customers / nfz_per_customers), nfz_count_min, nfz_count_max)`。
- 车队规模先按容量算，再用 `initial.routes_needed_by_windows` 修正（M4 的教训：只按容量会少车）。

**边界**：`_make_nfz` 可能生成少于 `n_target` 个（重试耗尽），调用方不补。

> **单位链条已核对**：`io.load_locations` 返回的确实是 lb（注释也写“按原始 lb”），但 `io.load_base_problem` 在构造 `BaseProblem` 时执行了 `parcel_kg=tuple(v * LB_TO_KG for v in parcel_lb)`（`io.py` 第 136 行），因此 `generator` 拿到的 `base.parcel_kg` **已经是 kg**，不存在 2.2 倍偏差。此前担心的“lb 直入生成器”不成立。

#### 1.2.6 `src/env.py` — `.env` 读取与密钥脱敏

| 函数 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `parse_env_text` | `(text)` | `dict[str,str]` | 解析 `KEY=VALUE`、`export`、引号、行尾注释、UTF-8 BOM；解析失败行跳过 |
| `load_env` | `(path=None, *, override=False)` | `dict[str,str]` | 读 `.env` 写入 `os.environ`；`override=False` 时不覆盖已有环境变量 |
| `get` | `(name, default=None)` | `str \| None` | 首次调用懒加载 `.env`，再取环境变量 |
| `require` | `(name, purpose)` | `str` | 缺失时抛 `RuntimeError`，提示去 `.env` 填哪一项 |
| `mask` | `(value, keep=2)` | `str` | 日志脱敏：只留首尾各 `keep` 位 |
| `env_file_status` | `()` | `dict` | 返回 `{exists, keys}`，**只报键名不报值** |

**优先级**：进程环境变量 > `.env` > 调用处默认值。
**调用方**：`amap`、`cli._cmd_doctor`、`scripts.amap_check`、`scripts.export_web`。

#### 1.2.7 `src/amap.py` — 高德距离矩阵最小封装

| 函数 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `_tlat/_tlon` | `(x,y)` | `float` | GCJ-02 偏移的中间量 |
| `wgs84_to_gcj02` | `(lon, lat)` | `(lon, lat)` | WGS-84 → GCJ-02（中国境内坐标加偏） |
| `_query` | `(origins, dest, key, retries)` | `list[(dist,time)]` | 调 `/v3/distance`；单个目的地、多个起点 |
| `distance_matrix` | `(latlon, key=None, sleep=0.0, verbose=False)` | `(dist[n,n], time[n,n])` | WGS-84 序列 → 有向矩阵，**第 1 维起点、第 2 维终点**（与 `_matrices` 一致）；每批最多 100 个起点；失败重试 |

**边界**：高德返回的是**驾车距离/时间**，含实时路况；与 OSM 自由流口径不可混用（README §4.4 已声明）。

### 1.3 几何、距离、能耗与评估

#### 1.3.1 `src/geometry.py` — 圆形禁飞区几何（纯数学）

| 成员 | 签名 | 返回 | 作用与要点 |
|---|---|---|---|
| `Detour`（frozen） | `extra, path, straight, arc_angle, feasible, tangent_a=None, tangent_b=None` | — | 单个圆对航段的影响；`extra = path - straight` |
| `_sub/_norm/_dist/_wrap` | 向量/角度工具 | — | `_wrap` 归一到 `(-π, π]` |
| `point_in_circle` | `(p, c, r)` | `bool` | 点是否在圆内（含边界）；对应论文 `γ` |
| `segment_min_distance` | `(p, q, c)` | `float` | 圆心到**线段**的最短距离（投影夹到 [0,1]） |
| `segment_intersects_circle` | `(p, q, c, r)` | `bool` | 线段与圆盘是否有交集（端点在内也算） |
| `detour_around_circle` | `(p, q, c, r)` | `Detour` | 切线 + 圆弧最短绕行；两端切线长 `sqrt(d²-r²)`；圆弧角 `θ = Δ - βp - βq`；端点在内返回 `feasible=False`（不硬算） |
| `zone_active_overlap` | `(t_from, t_to, z_start, z_end)` | `bool` | 飞行区间与禁飞时段是否相交 |
| `total_detour` | `(p, q, zones)` | `(extra, ok)` | 多圆叠加：`Σ_h d_ijh`；任一圆不可行则 `ok=False` |

**调用方**：`distance.drone_leg`、`cache.GeometryCache`、`nfz_ops`、`tests/test_geometry.py`。
**边界**：`total_detour` 只在测试与旧路径中使用；主求解路径走 `GeometryCache.leg`（逐圆累加）。

#### 1.3.2 `src/distance.py` — 把几何接到算例上

| 成员 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `FlightLeg`（frozen） | `distance, detour, feasible, blocked_by=()` | `straight()` 属性 = `distance-detour` | 一段无人机飞行的结果 |
| `node_xy` | `(base, i)` | `(x,y)` | 取节点局部平面坐标 |
| `truck_leg` | `(base, i, j)` | `(dist_m, time_s)` | 直接查有向路网矩阵 |
| `drone_distance` | `(base, i, j)` | `float` | 欧氏直线距离 |
| `service_ok` | `(node, t, zones)` | `(bool, blocked_labels)` | 节点在时刻 t 能否起降（Fig.3 的 γ·δ） |
| `drone_leg` | `(base, zones, i, j, t_depart, t_arrive, allow_detour=True)` | `FlightLeg` | 先判两端起降；再对每个**时段相交且穿圆**的禁飞区累加绕行；`allow_detour=False` 时穿圆即不可飞 |
| `drone_flight_time` | `(leg, speed_ms)` | `float` | `distance / speed`（含绕行） |

**关键区分**：`service_ok`（节点禁飞）与 `drone_leg` 的绕行判定是**两套判据**，不能合并；`disable_detour` 只关后者。
**边界**：`drone_flight_time` 在主路径未被调用（`evaluator` 直接除速度），属工具函数。

#### 1.3.3 `src/energy.py` — 能耗与成本

| 函数 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `drone_energy` | `(distance_m, payload_kg, params)` | `kWh` | 式(39)：`d_km·(e_drone·L + b)` |
| `sortie_energy` | `(legs, params)` | `kWh` | 逐段累加；`legs=[(dist,payload),...]` |
| `sortie_energy_ok` | `(energy_kwh, params)` | `bool` | `≤ η_SoC·E_max`（+1e-12） |
| `drone_cost` | `(energy_kwh, params)` | `$` | `energy·c_drone` |
| `truck_cost` | `(distance_m, params)` | `$` | `km·e_truck·c_truck` |
| `driver_cost` | `(finish_time_s, params)` | `$` | `finish_time·c_customer` |
| `mandatory_truck_distance` | `(inst)` | `m` | 所有客户“全卡车直服”的往返距离之和；仅诊断用 |

**边界**：`b` 按 kWh/km 实现（论文 Table 2 标 kWh 是笔误，注释已说明）；`sortie_energy/sortie_energy_ok/drone_cost/mandatory_truck_distance` 在主路径中由 `evaluator` 内联或仅测试使用。

#### 1.3.4 `src/cache.py` — 静态几何缓存

**目的**：把与时间无关的几何一次性算好，评估器内循环只查表。剖析显示 `_fly_sortie` 占 76%、`service_ok` 83.8 万次、`point_in_circle` 670 万次。

| 成员 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `GeometryCache.__init__` | `(inst)` | — | 建 `zones`、签名 `sig=(id(base), 各禁飞区几何+时段)`、节点坐标、`node→[zone]`、`f/g/tw/truck` 的纯 Python 元组 |
| `GeometryCache.of` | `(inst)`（classmethod） | `GeometryCache` | 取实例缓存；`nfz` 对象身份变了才重建（`cur.zones is inst.nfz`） |
| `_pair` | `(i,j)` | `(straight, ((zone_idx, extra, geom_ok),...))` | 只收录与线段相交的圆；`math.hypot` 保证与 `point_in_circle` 浮点一致 |
| `straight` | `(i,j)` | `float` | 直线距离 |
| `service_ok` | `(i,t)` | `(bool, blocked_labels)` | 只查内含该节点的圆 |
| `leg` | `(i,j,t_depart,t_arrive,allow_detour=True)` | `FlightLeg` | 与 `distance.drone_leg` 语义一致；先两端起降，再按 zone 下标顺序判绕行/禁飞 |

**优化点**：`f_list/g_list/tw_e/tw_l/truck_d/truck_t` 用 tuple 而非 numpy（numpy 标量索引慢 3–4 倍）。
**`[冗余]`**：`__init__` 中 `f_list/g_list/tw_e/tw_l/truck_d/truck_t` 被赋值了两遍（第 72–78 行与第 80–87 行），第二次覆盖第一次；行为无影响，可删除一段。
**边界**：缓存只放静态量；`allow_detour` 是运行时开关，不进缓存。

#### 1.3.5 `src/evaluator.py` — 解 → 时刻表 + 载荷流 + 成本 + 违约

**依赖**：`cache`、`distance.truck_leg`、`energy`、`solution`。
**调用方**：`initial.assign_sorties`、`alns.solve`、`operators`、`pso.decode`、`local_search`、`cli`、`milp`（复核）。

| 成员 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `RouteEval`（dataclass） | `truck, feasible, violations, truck_distance, drone_distance, drone_energy, finish_time, n_sorties, waiting_time, wait_drone, wait_window, sortie_windows, hover_time, hover_recov, hover_window, hover_energy` | `cost(inst)` → `$` | 单条路线的评估结果；`cost = c_drone·drone_energy + truck_cost + driver_cost` |
| `EvalResult`（dataclass） | `routes, structure_errors` | `feasible` 属性；`all_violations()` | 整解结果；`feasible = 无结构错且每条路线可行` |
| `_simulate_route` | `(inst, route, fast=False)` | `RouteEval` | 沿卡车路径推进，同时推进架次；`fast=True` 遇违约立即返回 |
| `_fly_sortie` | `(inst, route, s, start_node, t_start, ev, g, fast=False)` | `(t_arrive, energy, ok)` | 模拟一个架次：起飞点 → 客户序列 → 回收点；逐段能耗、时间窗、载荷、SOC |
| `_straight` | `(inst,i,j)` | `float` | 欧氏距离；主路径未使用（缓存 `g.straight` 取代），仅测试/遗留 |
| `evaluate` | `(inst, sol, check_structure=True, fast=False)` | `(EvalResult, total_cost)` | 逐路线评估 + 结构校验；总成本为各路线 `cost` 之和 |

**`_simulate_route` 的关键逻辑**（按代码顺序）：
1. 初始装载 `F = Σ f(c)`（本路线所有客户，含无人机客户）；若 `spare_batteries>=0` 再加电池重量；超卡车容量 → `CAP_TRUCK`。
2. 逐位置 `pos`：
   - 客户点：`t += service_time`，`F -= f[i]`，`G += g[i]`。
   - 起飞：检查“同点既回收又起飞”（`LR_SAME`，除非 `allow_hotswap`）、在飞架次数（`DRONE_BUSY`）、电池库存（`BATTERY`）；`active.append(recover)`；换电耗时（同点先落地再起飞时）；`launch_time`；调用 `_fly_sortie`；`F -= 无人机客户的派件`。
   - 前往下一节点：累加卡车距离；`t_no_wait = t + τ`；若下一节点是客户且 `t_no_wait > l` → `TW_TRUCK`（**用不等候到达判迟到**）。
   - 回收：从 `active` 移除；无人机先到 → 记 `hover_recov`（`e_hover>0` 时计电并复核 SOC）；卡车先到 → 等待 `ta-t`；`recovery_time`；`G += 无人机客户的取件`。
   - 早到窗口 → 等到 `e`（`wait_window`）。
   - 容量：`F+G > truck_capacity` → `CAP_TRUCK`；`F<0` → 装载错误。
3. `finish_time = t`。

**`_fly_sortie` 的关键逻辑**：
- 起飞点 `service_ok`；起飞载荷 `payload_f=Σf(customers)` 超无人机容量 → `CAP_DRONE`。
- 航段序列 `customers + [recover_node]`；每段 `leg = g.leg(cur,nxt,t,est,allow_detour)`；不可飞 → `NFZ`。
- 能耗按**该段机上载荷** `payload_f + payload_g` 累加；`cur = nxt`（漏这句会把每段都算成从起点出发，历史 bug）。
- 到客户：迟到 → `TW_DRONE`；早到 → 悬停等待（`hover_window`，`e_hover>0` 计电）；`payload_f -= f[c]`、`payload_g += g[c]`；容量复核；`service_time`。
- 结束：`energy > η·E_max` → `SOC`；`payload_f != 0` → `CAP_DRONE`（回收时仍有派件）。

**边界**：`check_structure=False` 用于单路线试算（否则“客户未服务”必然报错）；`fast=True` 的早退不改变决策，因为调用方只在 `feasible` 时读成本；`e_hover=0` 时与论文式(39) 逐位一致。

### 1.4 解表示与初始解

#### 1.4.1 `src/solution.py` — 解的表示与结构校验

| 成员 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `Sortie`（frozen） | `launch, recover, customers` | `__post_init__` 校验 | `launch/recover` 是 `Route.nodes` 的**位置下标**；`recover>launch`、至少一个客户、客户不重复 |
| `Route` | `truck, nodes=[0,0], sorties=[]` | `served_customers()`、`sortie_at_launch(pos)`、`sortie_at_recover(pos)` | 一辆卡车的完整方案；`nodes` 含首尾 depot |
| `Solution` | `routes=[]` | `served_customers()` | 整解 |
| `route_to_specs` | `(route)` | `[(launch_node, recover_node, customers),...]` | 位置下标 → **节点编号**锚点；算子内部统一用这个表示（位置会随增删平移） |
| `route_from_specs` | `(truck, nodes, specs)` | `Route` | 节点编号 → 位置下标；锚点不在路径/位置冲突/空客户 → **静默丢弃该架次** |
| `validate_structure` | `(sol, inst)` | `list[str]` | 只查形状：首尾 depot、路径内客户不重复、架次位置不越界、不在 depot 起降、同一位置不被多架次占用、无人机客户不重复、客户不同时被卡车与无人机服务、所有客户被服务、无多余编号 |
| `solution_to_dict` | `(sol)` | `dict` | 落盘；全部 `int()`，避免 numpy.int64 触发 `TypeError` |
| `solution_from_dict` | `(d)` | `Solution` | 反序列化 |

**结构性保证**：起降必须在路径位置 → 卡车在场、只能在停靠点起飞、流守恒等约束由表示层保证，评估器不再显式检查。
**边界**：`route_from_specs` 的静默丢弃是多个历史 bug 的来源；算子侧用 `_keeps_all` 兜底（见 1.5.1）。

#### 1.4.2 `src/initial.py` — 两阶段初始可行解（论文 Algorithm 2）

| 函数 | 签名 | 返回 | 作用与关键逻辑 |
|---|---|---|---|
| `_arrival` | `(t, travel, e)` | `float` | `max(t+travel, e)`，早到等到窗口开启 |
| `slack_first_routes` | `(inst, max_routes)` | `list[list[int]]` | 阶段一：从未服务客户中反复选 **slack 最小**（`l-arr`）且追加后不迟到、不超容量者；装不下就收车开新路线；最多 `max_routes` 条 |
| `_to_sorties` | `(nodes, specs)` | `(sorties, ok)` | 节点编号锚点 → 位置下标；锚点已不在路径/位置冲突 → `ok=False` |
| `assign_sorties` | `(inst, route)` | `Route` | 阶段二：按 slack 从小到大尝试把客户改派给无人机；锚点 = 前驱（起飞）/后继（回收）；优先并入同锚点架次；用 `evaluate(check_structure=False)` 全链路校验；可行则删除该客户并生成架次 |
| `routes_needed_by_windows` | `(inst, cap=99)` | `int` | 只按时间窗+容量跑阶段一，估计最少路线数（生成器定 K 用） |
| `build_initial` | `(inst)` | `(Solution, cost, notes)` | 阶段一 + 阶段二；`max_routes = n_trucks+2`；记录超车队规模/违约提示 |
| `ordered_routes` | `(inst, order, max_routes)` | `list[list[int]] \| None` | 按**给定客户顺序**尾部追加（PSO 解码用）；单独一条也放不下 → `None` |

**关键设计**：阶段二锚点按**节点编号**记录，最后统一翻译成位置下标；否则每删一个客户，后续下标平移会让架次挂错节点（历史 bug：无人机在仓库起降）。
**简化**：阶段一只查时间窗 + 派件总量，取件容量留给 `evaluate` 复核；阶段二每个客户单独成架次，不主动合并同锚点客户（但会并入已存在的同锚点架次）。

#### 1.4.3 `src/local_search.py` — 锚点平移（M9.13）

| 函数 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `polish_anchors` | `(inst, sol, max_passes=3)` | `(Solution, cost)` | 对每个架次的 `(launch,recover)` 做四邻域平移（起/降各前后一格），保持 `launch<recover`、不在 depot、不被其它架次占用；只接受**严格降成本**且结构不变（架次数不减少）的移动 |

**动机**：ALNS 的破坏-修复没有直接改“起降锚点”的动作，而 `wait_drone` 占等待的 32–61%。
**调用关系**：`alns.solve(..., polish="anchors"/"anchors_cur")` 在刷新最优时调用。
**复杂度**：每架次 4 次评估，一次 pass 约 `4×架次数`，可忽略。

### 1.5 搜索层

#### 1.5.1 `src/operators.py` — 破坏/修复算子与候选生成

**依赖**：`evaluator`、`solution`、`ml`（`state`/`features`/`screen`）、`numpy`、`math`。
**调用方**：`alns.solve`、`pso`（间接）、`nfz_ops`。

模块级常量（均可用环境变量覆盖）：

| 常量 | 默认 | 作用 |
|---|---|---|
| `TOP_K` | 6 | 卡车插入时每条路线粗排后真正评估的位置数 |
| `DRONE_TOPK` | 0 | >0 时无人机候选先粗排（0=全量） |
| `SORTIE_SPAN` | 1 | 新建架次允许跨的卡车段数（1=相邻节点） |
| `NFZ_DISCOUNT` | 0.6 | `related` 中禁飞区 2r 内客户的距离折扣 |
| `WORST_WINDOW` | 1.0 | `worst` 候选窗系数（1=严格前 k） |
| `SCREEN_TOP_M` | 5 | ML 预筛保留的候选数 |
| `SCREEN_FALLBACK` | 0.05 | 随机兜底比例 |
| `SCREEN_MIN_N` | 100 | 小于该客户数不启用预筛 |

| 成员 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `Removal`（dataclass） | `sol, removed` | — | 破坏结果：新解 + 被移除客户 |
| `_route_eval` | `(inst, route)` | `(feasible, cost)` | 单路线评估，带记忆化（`_MEMO_CAP=120000`） |
| `_route_eval_ev` | `(inst, route)` | `RouteEval` | 带 `RouteEval` 的记忆化版本（ML 特征需要 `finish/waiting` 等精确量） |
| `_keeps_all` | `(base, trial, new)` | `bool` | 候选路线必须“装进新客户且原有客户一个不少”；防 `route_from_specs` 静默丢架次 |
| `_clone` | `(sol)` | `Solution` | 深拷贝 |
| `remove_customers` | `(sol, targets)` | `(Solution, removed)` | 彻底移除客户；锚点失效的整段架次客户一并进入 `removed` |
| `served_map` | `(sol)` | `dict[c→(route_idx,"truck"/"drone")]` | 客户服务归属 |
| `_all_customers` | `(sol)` | `list[int]` | 解中全部客户 |
| `destroy_random` | `(inst,sol,rng,ratio=0.3)` | `Removal` | 随机移除 `round(ratio·n)` 个 |
| `_saving_if_removed` | `(inst,sol,c)` | `float` | 粗估移除 c 的节省：卡车看距离差，无人机看航段长度差 |
| `destroy_worst` | `(inst,sol,rng,ratio=0.3)` | `Removal` | 按节省额降序取前 k；`WORST_WINDOW>1` 时在窗内随机 |
| `_related_score` | `(inst,seed,c)` | `float` | 与种子点欧氏距离；禁飞区 2r 内乘 `NFZ_DISCOUNT` |
| `destroy_related` | `(inst,sol,rng,ratio=0.3)` | `Removal` | 以随机种子为中心，取相关度最高的 k 个 |
| `destroy_truck_shuffle` | `(inst,sol,rng,ratio=0.3)` | `Removal` | 随机打乱一条卡车路线的内部顺序；锚点失效的架次整段移除 |
| `DESTROY` | dict | — | `random/worst/related/shuffle` |
| `_truck_candidates` | `(inst,sol,c)` | `[(delta,new_sol),...]` | 所有可行卡车插入位置：每路线按距离增量粗排取 `TOP_K`，再真实评估；可开新路线（受 `n_trucks` 限制） |
| `_get_screen` | `()` | `LightGBMScreen \| None` | 懒加载预筛模型；失败退回 `None` |
| `_drone_candidates` | `(inst,sol,c,rng=None)` | `[(delta,new_sol),...]` | 分派：`DRONE_TOPK>0` → pruned；`screen` 且 `n≥SCREEN_MIN_N` → screen；否则 full |
| `_anchor_pairs` | `(route)` | 生成器 `(k, p, q)` | 枚举新建架次的锚点对；`SORTIE_SPAN>1` 可跨段 |
| `_drone_dist` | `(inst,i,j)` | `float` | 直线距离（预筛代理量） |
| `_drone_candidates_pruned` | `(inst,sol,c)` | `[(delta,new_sol),...]` | 构造 trial 前按“架次长度增量”粗排；全局前 K + 每路线第一名（安全网） |
| `_drone_candidates_full` | `(inst,sol,c,mode)` | `[(delta,new_sol),...]` | `off/collect` 共用：并入已有架次（任意位置）/ 新建架次；全量评估；collect 记录特征+标签 |
| `_drone_candidates_screen` | `(inst,sol,c,rng=None)` | `[(delta,new_sol),...]` | 候选生成规则与 full 一致，只评估 `LightGBMScreen.select` 选出的 top-m + 随机兜底 |
| `_apply_repair` | `(inst,sol,removed,rng,prefer)` | `Solution \| None` | 通用修复：按 `removed` 顺序逐个插入；`prefer` 为 `truck/drone/any`；池空则退回两者合并；全失败 → `None` |
| `repair_random` | `(inst,rem,rng)` | `Solution \| None` | 随机顺序 + 随机候选 |
| `repair_truck_first` | `(inst,rem,rng)` | `Solution \| None` | 先卡车插入，再做“二次转换”：把值得的卡车客户改成同车架次 |
| `repair_drone_first` | `(inst,rem,rng)` | `Solution \| None` | 优先无人机候选 |
| `repair_equal` | `(inst,rem,rng)` | `Solution \| None` | 卡车+无人机候选合并取最小 Δcost |
| `REPAIR` | dict | — | `random/truck/drone/equal` |

**关键逻辑**：
- 卡车候选先按**距离增量**粗排（O(1)），只对前 `TOP_K` 做完整评估；无人机候选在 `off` 模式全量评估，`screen` 模式两级筛（线性门 + LightGBM）。
- `_drone_candidates_full` 与 `_drone_candidates_screen` 的**候选生成骨架必须一致**，否则 hit-rate 失真；代码注释已明确要求同步修改。
- 所有修复路径都用 `_keeps_all` 防止“客户消失但成本更低”的假改进。

**边界**：`allow_drones=False` 时无人机候选为空（Truck-only）；`SORTIE_SPAN` 增大会扩大候选空间但可能破坏“相邻锚点”的原始语义。

**记忆化细节（已核对）**：`_route_eval` 的键是 `(route.truck, tuple(route.nodes), tuple((launch,recover,customers)))`，存在 `inst._route_memo`；满 `_MEMO_CAP=120000` 时整体清空。`_route_eval_ev` 另存 `inst._route_memo_ev`（同一个键、完整 `RouteEval`），供 ML 特征复用。因为 `disable_*` 用 `dataclasses.replace` 生成新 `Instance`，缓存天然随实例隔离，不会跨开关串味。

#### 1.5.2 `src/alns.py` — ALNS 主循环（论文 Algorithm 1）

| 成员 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `ALNSResult`（dataclass） | `best, best_cost, initial_cost, history, weights_destroy, weights_repair, iterations, t0_used, restarts, tune` | `saving` 属性 | 求解结果；`saving=(initial-best)/initial` |
| `_apply_bias` | `(w, bias)` | `None`（原地） | 按偏置缩放权重，再归一到均值 1.0；下限 `WEIGHT_FLOOR` |
| `_get_qnet` | `()` | `QNet \| None` | 懒加载 `models/dqn/q.json`；缺失退回轮盘赌 |
| `_ucb_pick` | `(rng, names, cnt, rew, t, c=0.5)` | `str` | UCB1：未试过优先，之后 `平均回报 + c·sqrt(log(t+2)/cnt)` |
| `_roulette` | `(rng, weights)` | `str` | 按权重轮盘赌（下限 `WEIGHT_FLOOR`） |
| `disable_nfz` | `(inst)` | `Instance` | `replace(nfz=())`；退化到标准 VRPD（绕行+节点禁飞同时关） |
| `disable_drones` | `(inst)` | `Instance` | `replace(allow_drones=False)`；Truck-only；**K 不变** |
| `disable_detour` | `(inst)` | `Instance` | `replace(allow_detour=False)`；禁飞区仍生效，穿圆不可飞（收紧） |
| `_calibrate_t0` | `(inst, sol, cost, rng, samples=40)` | `float` | 用初始解上随机 destroy+repair 的**正增量中位数**标定：`T0=Δ_med/ln2`；无样本退回 300 |
| `_kick` | `(inst, best, best_cost, rng, frac=0.5)` | `(Solution, cost)` | 停滞时随机移除一半再随机插回；若成本 >1.3×最优则退回最优 |
| `solve` | 见下 | `ALNSResult` | 主循环 |

`solve` 参数：`inst, seed=0, *, use_nfz=True, use_drone=True, use_detour=True, iters=None(2000), t0=None, alpha=None, ratio=None, max_no_improve=None(200), tune=True, trace=None, op_policy="adaptive", fixed_pair=None, init_sol=None, interv_policy=None, interv_every=50, accept="sa", selector="tier", degree="uniform", ucb_value=False, polish="off"`。

**主循环流程**：
1. 按 `use_nfz/use_drone/use_detour` 改写 `Instance`。
2. 初始解：`build_initial(inst)`；或 `init_sol`（诊断路径）；不可行 → `RuntimeError`。
3. 初温：`tune=True` 时 `_calibrate_t0`，否则 300。
4. 每轮：
   - 可选周期干预（`_intervene`）：把状态交给策略，回收 `q/temp_mult/bias_d/bias_r`；`q_override` 持续到下次干预。
   - 选算子：`fixed_pair` / `uniform` / `ucb` / `dqn` / 轮盘赌（`tier` 默认）。
   - 破坏率：`q_override` > `ratio` > `degree=="big"`（6% 概率 0.5–0.6，否则 0.1–0.4）> `tune` 的 U(0.1,0.4) > 论文固定 0.3。
   - 破坏 → 修复 → `evaluate`。
   - 接受：`accept="sa"` 用 `exp(-Δ/T)`；`accept="rel"` 用相对劣化 `Δ/best` 与 `T/initial`。
   - 四档权重：`best +2 / improve +1 / accepted +0.5 / rejected ×0.9`，下限 `WEIGHT_FLOOR`。
   - 降温：`T *= alpha`；`alpha = (1e-3)^(1/iters)`（tune）或 0.99。
   - `trace` 回调记录状态-动作-结果。
   - 停滞：`tune` 时数“多久没刷新最优”，达到 `max_no_improve` 执行 `_kick` 并抬温到 `T0·0.2`；否则回退到最优。
5. 返回 `best`、`best_cost`、历史、权重、`t0_used`、`restarts`。

**与论文的刻意偏差**：权重下限（防算子饿死）；初温按 Δ 标定；破坏率随机；停滞真扰动；降温与预算挂钩。
**边界**：`tune=False` 复原论文参数（T0=300、固定 30%、回退到最优），用于消融；`init_sol` 路径不重新构造初始解，直接评估给定解。

#### 1.5.3 `src/pso.py` — PSO 对照（Table 3 的 PSO 列）

| 成员 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `PSOResult` | `best, best_cost, history, iterations, decodes, failed_decodes` | — | PSO 结果 |
| `_route_cost` | `(inst, nodes)` | `(feasible, cost)` | 单路线评估（无架次） |
| `decode` | `(inst, x)` | `(Solution \| None, cost)` | random-key → 解：`argsort(x)` 得到客户顺序；逐个插入所有路线所有位置（每路线按距离增量取 `TOP_K=3` 评估），连同开新路线取最小 Δ；超过 `n_trucks` → 失败；最后 `assign_sorties` 改派无人机；整体不可行 → `(None, PENALTY)` |
| `solve_pso` | `(inst, seed=0, *, iters=None(2000), swarm=20)` | `PSOResult` | 标准 PSO：`rounds=iters//swarm`；`w` 线性 0.9→0.4；`C1=C2=2.05`；`V_MAX=0.25`；越界裁剪到 [0,1]；解码次数 = `swarm×(rounds+1)` |

**边界**：`PENALTY=1e6`；解码是确定函数（无随机），保证同 key 同解；`decode` 第 2 步只算卡车插入，无人机由第 3 步统一加，以与 ALNS 初始解同规则。

#### 1.5.4 `src/intervention.py` — 周期性有界干预（M9.6）

| 函数 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `validate` | `(act)` | `dict \| None` | 裁剪 `q∈[0.05,0.4]`、`temp_mult∈[0.75,1.35]`、`bias_*∈[-0.15,0.15]`；丢弃非法字段/未知算子 |
| `random_policy` | `(seed)` | `Callable[[state],act]` | 从有界动作空间**独立均匀**采样；零智能对照 |
| `rule_policy` | `()` | 同上 | 三段式：早段（<30%）小步降温偏高效修复；中段均衡；后段（>65%）大破坏+加热逃逸 |
| `make_policy` | `(kind, seed=0)` | `Callable \| None` | `none/off`→None；`random`/`rule` |

**边界**：默认 `interv_policy=None`，主循环一次都不调用，保证历史结果逐位一致；温度乘子是“相对原退火曲线的有界调制”，不是连乘。

#### 1.5.5 `src/qselect.py` — DQN 式算子选择（M9.10）

| 成员 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `state_vector` | `(it, iters, cur_over_best, no_improve, T, n_routes, n_sorties, drone_served, n_customers, nfz, restarts)` | `list[float]`（10 维） | 训练与推理共用，避免特征错位；`T/T_REF` 归一（`T_REF=300`） |
| `QNet.__init__` | `(coefs, intercepts)` | — | 从 sklearn MLP 导出的权重，纯 numpy 前向 |
| `QNet.load` | `(path)`（classmethod） | `QNet` | 读 JSON 权重 |
| `QNet.q_values` | `(state)` | `np.ndarray` | 逐层 ReLU 前向 |
| `QNet.pick` | `(state, rng, eps)` | `str`（`"destroy|repair"`） | ε-贪心；`A_INDEX` 映射 16 个动作 |

**边界**：模型缺失 → `alns._get_qnet()` 返回 None，主循环退回轮盘赌；`DQN_EPS=0.1`。

#### 1.5.6 `src/nfz_ops.py` — 禁飞区感知破坏算子候选池（M9.7）

**定位**：LLM 提案的 7 个破坏算子，**默认不加载**；只通过 `scripts.eval_nfz_ops` 启用，保证 Table 3/golden 不受影响。

| 函数 | 签名 | 返回 | 机制假设 |
|---|---|---|---|
| `_legs` | `(sol)` | `dict[c→(前驱,后继)]` | 客户服务航段两端 |
| `_crossings` | `(inst, xy, c, legs, *, time_only)` | `int` | 客户两条相邻航段穿过几个（时段重叠的）禁飞圆 |
| `_pick_by_score` | `(sol, scores, ratio, rng)` | `Removal` | 按分数降序取 k，带随机化 |
| `nfz_ring` | `(inst,sol,rng,ratio)` | `Removal` | 环带移除：圆周外侧 0.8–1.6r 的客户 |
| `nfz_cross` | `(inst,sol,rng,ratio)` | `Removal` | 穿圆腿移除（纯空间） |
| `nfz_cross_time` | `(inst,sol,rng,ratio)` | `Removal` | 时空交叉移除（只算时段重叠） |
| `nfz_anchor` | `(inst,sol,rng,ratio)` | `Removal` | 脆弱锚点整段移除 |
| `nfz_worst_detour` | `(inst,sol,rng,ratio)` | `Removal` | 绕行最重移除 |
| `nfz_cluster` | `(inst,sol,rng,ratio)` | `Removal` | 以禁飞区中心为种子的空间簇 |
| `nfz_route_reset` | `(inst,sol,rng,ratio)` | `Removal` | 受影响最重路线整段重排 |
| `CANDIDATES` | dict | — | 7 个算子注册表 |

**边界**：全部满足“O(n) 或 O(n·|Z|)、不调用 evaluate、只用 `remove_customers`”的接口约束；不得读文件/依赖 ratio 之外状态。

#### 1.5.7 `src/ml/__init__.py`、`state.py`、`features.py`、`screen.py`

**`ml/__init__.py`**：导出 `state` 的常量与函数（`MODE_OFF/COLLECT/SCREEN`、`set_mode`、`get_mode`、`next_step`、`record`、`bump` 等）。

**`ml/state.py`** — 运行时开关：

| 函数 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `set_mode` | `(mode, *, sink=None, ctx=None)` | `None` | 设置 `off/collect/screen`；`sink` 是 collect 的记录回调 |
| `get_mode` | `()` | `str` | 当前模式 |
| `next_step` | `()` | `int` | 候选生成器每进入一次自增，用于分组 |
| `current_step` | `()` | `int` | 当前组号 |
| `record` | `(row)` | `None` | collect 模式把一行候选记录交给 sink |
| `bump` | `(key, n=1)` | `None` | 计数器 |
| `counters` | `()` | `dict` | 读计数器 |
| `reset_counters` | `()` | `None` | 清零 |

**`ml/features.py`** — 无人机插入候选的廉价特征（v3 O(1)）：
- `FEATURE_NAMES`：`kind, k_sortie, pos, pos_rel, f_c, g_c, sortie_f, sortie_g, load...`（完整字段以实现为准）。
- `_leg_nfz(pa,pb,zones)`：航段穿圆数。
- `route_ctx(inst,r)`：每条路线算一次的上下文（含每个架次的前缀数组）。
- `drone_candidate_features(...)`：返回与 `FEATURE_NAMES` 一一对应的元组；全 O(1)，不做路线仿真。

**`ml/screen.py`** — 两级预筛：
- `LightGBMScreen.__init__(model_dir)`：读 `meta.json`、`feas.txt`、`delta.txt`；校验特征名；`num_threads=1`；读线性门参数。
- `available(model_dir)`：检查 lightgbm 与三个模型文件。
- `_linear_gate(X)`：标准化后 `sigmoid(Xw+b) ≥ threshold`，返回通过的下标；无线性门返回 None。
- `score(X)`：`(p_feas, delta_hat)`。
- `select(X, m)`：先过线性门；按 Δ 预测升序 + 可行性降序取前 m；不足用 p 最高补；返回全局下标。

**边界**：模型缺失/特征不一致/lightgbm 不可用 → 调用方退回全量评估；`screen` 只对 `n_customers≥SCREEN_MIN_N` 启用，小算例打分开销反而更贵。

### 1.6 精确求解层

#### 1.6.1 `src/milp.py` — 简化 MILP（Gurobi）

**定位**：小算例精确解，验证 ALNS 是否达到最优。**不建模禁飞区、不建模悬停**；`inst.nfz` 必须为空，否则 `ValueError`。

| 成员 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `MilpResult`（dataclass） | `cost, bound, gap, cpu, status, solution, n_vars, n_cons, breakdown` | — | 精确解结果；`breakdown` 三项成本分解 |
| `solve_milp` | `(inst, *, time_limit=900, mip_gap=0.0, verbose=False, allow_drone=True, allow_hotswap=False, fix=None)` | `MilpResult` | 建模型、求解、抽取 `Solution`、评估器复算 |
| `_pin` | `(m, sol, inst, x, y, wl, wr)` | `None` | 把 `sol` 的路径弧/无人机弧/起降标志钉死，其余二元变量置 0（`fix` 诊断） |
| `_val` | `(v, key, tol=0.5)` | `bool` | 取二元变量值（容差） |
| `_extract` | `(inst, m, x, y, wl, wr)` | `Solution` | MILP 解 → 项目解结构 |

**模型要点**（模块 docstring 已列）：
- 变量：`x[k,i,j]` 卡车弧、`y[k,i,j]` 无人机弧、`wl/wr[k,i]` 起飞/回收、`al[k,i]` 在飞标志、`u` MTZ 序、`Tt/Td` 时刻、`F/G/fa/ga/ft` 载荷、`E/ec` 能耗。
- 约束族：路径流守恒 + MTZ 去子环；`serve_once` 右端为 `1+Σwr`（回收点不算“服务”）；无人机流守恒；起降耦合；时间同步；时间窗；载荷；SOC。
- `TtEnd[k]` 单独表示返仓时刻（避免与出发时刻共用变量导致时序矛盾）；`allow_hotswap` 时放开 `wl+wr≤1` 并改三处。
- `M_TIME=1e5`、`M_LOAD=1e3`、`M_ENERGY=10`。

**`[冗余]`**：`solve_milp` 函数体开头连续两个字符串字面量（第 69、70 行），第二个是无效语句（no-op），不影响运行。
**边界**：`allow_drone=False` 把 `y/wl/wr` 上界置 0，得到 Truck-only 精确解；`fix` 只做可行性校验，不做优化。

#### 1.6.2 `src/milp_hs.py` — 可表达“同节点换电”的 MILP（W1）

**定位**：与 `milp.py` 并存的另一套模型；核心是把变量按“到达/出发”拆开。

| 成员 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `HsResult` | `cost, bound, gap, cpu, status, solution, n_vars, n_cons` | — | 换电模型结果 |
| `solve_milp_hs` | `(inst, *, time_limit=300, mip_gap=0.0, verbose=False, allow_hotswap=True, fix=None, tight_ft=False)` | `HsResult` | 求解“到达/出发拆分”模型 |
| `_pin` | 同 `milp._pin` | — | 钉死解做校验 |
| `_extract` | 同 `milp._extract` | `Solution` | 解映射 |

**拆分**：
- `Ta[k,i]`（到达时刻）/ `Td[k,i]`（出发时刻）：原模型强制 `Td=0`，会抹掉落地时刻，卡车不再等机。
- `fai/fao`、`gai/gao`：到达/出发载荷，原模型一个 `fa` 既要在回收点归零又要等于新架次装载。
- `Ein/Eout`：到达/出发电量，原模型在起飞点清零会跳过上一架次最后一段 SOC 检查。

**等价性闸门**：`allow_hotswap=False` 时必须与原模型同最优值（`tests/test_milp_hs.py::test_与原模型等价`）。
**边界**：`inst.nfz` 必须为空；`tight_ft` 控制 `ft` 的收紧方式。

### 1.7 界面与可视化

#### 1.7.1 `src/cli.py` — 命令行入口（薄封装）

| 函数 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `_json_default` | `(obj)` | JSON 可序列化对象 | numpy 标量 → Python 标量；其他类型报错 |
| `_version` | `()` | `str` | `importlib.metadata.version("tddo")`，失败回退 `0.1.0` |
| `_delegate` | `(module, argv)` | `int` | 临时改写 `sys.argv`，导入模块并调用 `main()`；捕获 `SystemExit` |
| `_cmd_doctor` | `(args)` | `int` | 检查依赖、配置/数据、`.env`、Gurobi 许可证；`--strict` 缺失返回 1 |
| `_cmd_solve` | `(args)` | `int` | 读配置/算例 → `build_instance` → `alns.solve` → `evaluate` 复核 → 写 `results/cli_solution_set<id>.json`；不可行返回 2 |
| `build_parser` | `()` | `ArgumentParser` | 子命令 `doctor/solve/bench/baseline/export-web/check`；委托类用 `REMAINDER` |
| `main` | `(argv=None)` | `int` | 委托命令先分流（避免 argparse 吞掉 `--help`），否则解析并执行 |

**输出 JSON 字段**：`set/instance/city/seed/iters/n_customers/n_trucks/initial_cost/best_cost/recheck_cost/saving_pct/feasible/violations/cost_breakdown/routes[]`；每条路线含 `truck_nodes`、`sorties[]`（`launch_pos/recover_pos/launch_node/recover_node/customers/sequence`）、距离、能耗、完工时刻、架次数、可行性。

#### 1.7.2 `src/visualizer.py` — 静态网络/路线图（论文 Fig.8 风格）

| 函数 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `_draw_nfz` | `(inst, ax, labels=False)` | `None` | 鲑鱼粉实心圆（无描边、无文字） |
| `_setup_axes` | `(inst, ax, title=None, square=False)` | `None` | 统一坐标范围；`square=True` 把短边补到长边 |
| `plot_network` | `(inst, ax=None, title=None, legend=True)` | `Axes` | 节点 + 仓库（小菱形）+ 禁飞区 |
| `solution_legend_handles` | `(inst, sol)` | `list` | Nodes / Truck k / Drone k / Depot / No-Fly Zone |
| `generic_route_legend_handles` | `(inst)` | `list` | 多面板车队规模不同时的通用图例 |
| `attach_legend` | `(ax, inst, sol, font_size=...)` | `None` | 图例挂坐标区右侧外，避免遮挡 |
| `plot_solution` | `(inst, sol, ax=None, title=None, legend=False, font_size=...)` | `Axes` | 卡车实线（每车一色）+ 无人机同色虚线（起飞→客户序列→回收） |
| `plot_all` | `(instances, path)` | `Path` | 4×4 总览图，底部共享图例 |
| `_network_legend_handles` | `(inst)` | `list` | 网络图图例 |
| `main` | `()` | `None` | 生成 `results/figs/` 下的网络图 |

#### 1.7.3 `src/style.py` — 论文同款配色/画风

| 成员 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `PALETTE` | 5 色 | — | `#7FC3C3/#BCBCDA/#EF8B4C/#82AAD2/#93BC80` |
| `ROUTES` | tab10 色 | — | 路线图分色 |
| `NFZ_FILL/NFZ_EDGE/CUSTOMER/DEPOT/GRID` | 常量 | — | 禁飞区/节点/仓库/网格颜色 |
| `_FONT_SERIF/_FONT_SANS` | 字体回退列表 | — | Times New Roman + Microsoft YaHei；中文不能用 SimSun 小字号 |
| `apply` | `(font_size=..., grid=True)` | `None` | 套用 rcParams：白底、四边细脊线、Times+雅黑、浅灰网格 |
| `line` | `(ax, x, y, i, *, label=None, dashed=False)` | `None` | 细线 + 小方块标记 |
| `route_color` | `(i)` | `str` | 第 i 条路线的颜色 |

### 1.8 TDDO `scripts/`（45 个实验/诊断/绘图脚本）

> 这一层是**实验驱动**，不是库 API。每个脚本都有 `main()` 与 `argparse`，通过 `python -m scripts.xxx` 运行；`cli.py` 将 `bench/baseline/export-web/check` 委托给其中四个。下表按用途分组，给出职责与主要产物。

**A. 求解与批量实验**

| 文件 | 职责 | 关键入口/产物 |
|---|---|---|
| `run_alns.py` | 16 算例跑 ALNS / Truck-only / Without-detour 三列 | `results/table3_like.csv` |
| `bench.py` | 多进程批量 ALNS（`ProcessPoolExecutor`，Windows 需模块级 worker） | 逐行落盘 CSV，支持中断续跑 |
| `bench_pso.py` | 并行跑 PSO 对照列 | PSO CSV |
| `run_pso.py` | 在 ALNS 结果上补 PSO 列 | `table3_with_pso.csv` |
| `run_milp.py` | 10 客户 MILP vs ALNS | `results/milp_check.csv` |
| `milp_hotswap.py` | 换电放松下的 MILP 精确解 | 两臂对照 CSV |
| `milp_ft_check.py` | `ft` 逐架次口径诊断 | 诊断表 |
| `summarize_bench.py` | 汇总并行实验，产 Table 3 与四行消融 | `table3_v2.csv` |
| `reproduce.py` | 一键按顺序跑 M6–M7 全部实验（`--quick` 小轮数） | 全套结果 |
| `sensitivity.py` | 复刻论文 Fig.9–12 四组灵敏度 + 变体构造 + 逐点缓存 | 灵敏度 CSV/图 |
| `robustness.py` | 换电耗时/悬停功率/电池库存单参数总表 | 稳健性表 |
| `scale_bench.py` / `scale_fig.py` | 10–500 客户固定 50 轮压测与曲线 | `results/scale_bench.md` |
| `battery_effect.py` / `hover_effect.py` / `hover_split.py` | E 项电池库存、B 项悬停计价与悬停时间拆分 | 效应表/图 |
| `spatial_check.py` / `dist_check.py` | 空间聚簇/数据分布敏感性 | 诊断表 |
| `equal_capital.py` | 等资本对照与盈亏平衡 | 分析表 |
| `tianhe_effect.py` | 主结论搬到天河真实路网重跑 | 天河对照表 |

**B. 诊断与探针**

| 文件 | 职责 |
|---|---|
| `check_geometry.py` | 统计 16 算例“绕行/节点禁飞”两条通道的占比 |
| `diag_detour.py` / `probe_detour.py` / `probe_placement.py` | Without-detour 幅度归因、摆放方式诊断 |
| `probe_operator.py` / `probe_drl.py` | 算子选择可学性、状态-动作优势分布（不训练） |
| `wait_diag.py` | 等待时间结构（司机工时大头） |
| `native_check.py` | 还原 mFSTSP 原生形态，检验换电结论 |
| `operator_ablation.py` | `related`/`worst` 内部策略消融 |
| `eval_nfz_ops.py` | 7 个 LLM 禁飞区算子的三关评测 |

**C. 数据构建、训练与地图**

| 文件 | 职责 |
|---|---|
| `build_tianhe.py` | 西雅图算例缩放搬到天河 + 真实路网重算卡车矩阵 |
| `amap_check.py` | 高德距离 vs 天河路网距离交叉校验 |
| `export_web.py` | 解 → `docs/web/solution_set<N>.json` → 调 `or-research/amap` 出 payload/HTML；卡车段 Dijkstra 最短路，WGS84→GCJ02 |
| `collect_candidates.py` | 采集无人机插入候选特征+标签（M9.1 训练集） |
| `train_screen.py` / `train_dqn.py` | 训练 LightGBM 预筛 / Fitted-Q 算子选择器 |

**D. 绘图与文档**

| 文件 | 职责 |
|---|---|
| `paper_figs.py` / `paper_figs_zh.py` | 论文四张图 A–D；中文标注版 |
| `compare_fig8.py` | 论文 Fig.8 vs 本项目算例对照 |
| `plot_routes.py` | 10/25/50/100 各取一例 2×2 路线图（带缓存） |
| `style_preview.py` | 配色/画风与论文原图并排核对 |
| `build_docs.py` | Markdown（含 LaTeX）→ 自包含 HTML（MathML，不依赖 CDN） |

**E. 自检**

| 文件 | 职责 |
|---|---|
| `golden_check.py` | 固定 `(算例,种子,轮数)` 的 ALNS 成本逐位回归 |
| `project_check.py` | 项目状态自检（产物完整性、默认口径） |

### 1.9 TDDO `tests/`（31 个测试文件）

| 测试文件 | 守门对象 |
|---|---|
| `test_geometry.py` | 切线+圆弧公式（手算构型、对称解、相切退化、采样不侵入） |
| `test_distance_energy.py` | 距离/航段/能耗式(39)与 SOC |
| `test_evaluator.py` | 时刻、载荷、能耗、禁飞四类检查（玩具算例手算） |
| `test_initial.py` | 两阶段初始解可行性与客户完整性 |
| `test_operators.py` | 破坏/修复与主循环 |
| `test_alns_params.py` | `tune=True/False` 行为差异 |
| `test_cache.py` | 缓存与原实现一致性 |
| `test_milp.py` / `test_milp_hs.py` | MILP 与评估器逐项对账；换电模型等价性 |
| `test_parallel_relax.py` | `allow_hotswap` 与 `SORTIE_SPAN` |
| `test_multi_drone.py` | 一车多机 |
| `test_battery.py` / `test_hover.py` / `test_swap.py` | 电池库存/悬停/换电耗时 |
| `test_drone_topk.py` | 无人机候选预筛 |
| `test_local_search.py` | 锚点平移 |
| `test_pso.py` | 解码确定性、可行性、可重复 |
| `test_ml.py` / `test_qselect.py` / `test_intervention.py` | ML 开关关掉逐位一致、DQN、干预 |
| `test_operator_ablation.py` / `test_sensitivity.py` / `test_scale.py` | 消融/灵敏度/压测口径 |
| `test_generator.py` / `test_io.py` / `test_tianhe.py` / `test_export_web.py` | 算例构造、原始数据接入、天河、网页几何 |
| `test_ortools_baseline.py` | OR-Tools 目标口径与评估器一致 |
| `test_cli.py` / `test_env.py` / `test_style.py` | CLI 透传、`.env`、配色渲染 |

### 1.10 TDDO 的关键边界与已知风险

1. **MILP 不含禁飞区/悬停**：只与 `use_nfz=False` 的 ALNS 对照；不能当完整模型下界。
2. **`route_from_specs` 静默丢弃架次**：所有候选路径必须过 `_keeps_all`；新增算子若绕过它，会复发“客户消失但成本更低”。
3. **时间窗语义**：卡车用“不等候到达”判迟到，早到等待；无人机早到悬停。论文 (35) 字面禁止早到，这里做了等价放宽。
4. **悬停默认不计电**：`e_hover=0` 与论文式(39) 逐位一致；开启后悬停时间会进入 SOC 复核。
5. **`b` 的单位**：按 kWh/km 实现（论文标 kWh 是笔误）。
6. **需求单位**：`io.load_base_problem` 已把 lb 乘 `LB_TO_KG` 转 kg，`generator` 用的是 kg；此前的担心不成立（见 1.2.5 的核对说明）。
7. **`cache.py` 重复初始化**：无行为影响，可清理。

---

## 2. 核实记录与待确认项

### 2.1 已核实（原疑点，现排除）

| 事项 | 位置 | 结论 |
|---|---|---|
| `BaseProblem.parcel_kg` 单位 | `io.load_base_problem` 第 136 行 | 构造时执行 `v * LB_TO_KG`，**已是 kg**；`generator` 直接使用无 2.2 倍偏差 |
| `operators._route_eval` 记忆化键 | `src/operators.py` 第 63–100 行 | 键为 `(truck, nodes, sorties)`，存在 `inst._route_memo`，满 12 万条清空；`replace()` 产生新实例，缓存不跨开关 |
| `scripts/` 数量 | `scripts/` | 实际 45 个 `.py`；README 写 44，差 1 |

### 2.2 仍需作者确认

| 事项 | 位置 | 说明 |
|---|---|---|
| 需求数据的生成规则来源 | `configs/config.toml`、`generator.py` | 需求/时间窗/禁飞区为自定规则，论文未给；结论只能做算例内相对比较 |

---

## 3. 运行入口速查

```bash
tddo doctor
tddo solve --set 104 --iters 300 --seed 0
tddo bench --sets 104 --seeds 3 --iters 1000
tddo baseline
tddo export-web --set 112
tddo check
python -m src.generator          # 重新生成 16 个基准算例
pytest -q -m "not slow"          # 快速测试
```
