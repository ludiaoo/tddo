# ALNS 机制整理（论文骨架 + tddo 实现）

> 对应 Zeng et al. (2026) §4（Algorithm 1–2、4.1–4.4）与 §5 的参数设置。
> 本文同时记录本项目 `src/` 的实际实现：论文给骨架，代码给细节。
> 这里的“两阶段初始构造”是 Algorithm 2 的开局方法，不是 `Z_E → Z_T` 的两阶段优化。

## 0. 一句话

**先按 slack-first 构造可行卡车路线，再把部分客户改派成无人机架次；之后用 ALNS 反复“破坏—修复”，按模拟退火接受，并按历史表现给算子加权。**

核心链路：

```text
Instance
  → build_initial（两阶段构造：卡车路线 → 无人机架次）
  → 全量 evaluate
  → 选算子 → 破坏 → 修复 → evaluate → SA 接受
  → 权重更新 / 降温 / 停滞扰动
  → Solution
```

---

## 1. 解的表示（算子都依赖它）

| 层 | 结构 | 含义 |
|---|---|---|
| `Solution` | `list[Route]` | 一个卡车车队的完整方案 |
| `Route` | `truck`, `nodes`, `sorties` | `nodes` 是卡车路径首尾含仓库的节点序列；`sorties` 是该车的无人机架次 |
| `Sortie` | `launch`, `recover`, `customers` | `launch/recover` 是 `nodes` 的**位置下标**，`customers` 是客户编号 |

这种表示让“无人机在卡车停靠点起降”“客户只服务一次”“车—机流守恒”由数据结构保证；但位置下标会随增删平移，所以算子内部统一先用 `route_to_specs` 转成 `(起降节点编号, 起降节点编号, 客户元组)`，再用 `route_from_specs` 写回。这是历史 bug 的高发点。

---

## 2. 初始解构造（`build_initial`，Algorithm 2）

入口：`src/initial.py:build_initial`。

```text
max_routes = n_trucks + 2          # 允许暂超车队规模，但记录提示
raw_routes = slack_first_routes(...)
for r in raw_routes:
    if allow_drones: r = assign_sorties(...)
sol = Solution(routes)
res, cost = evaluate(inst, sol)    # 全解校验；主循环前必须可行
```

`build_initial` 返回 `(解, 成本, 提示)`；`alns.solve` 里若 `res.feasible=False`，直接 `RuntimeError`，不让退火在不可行域里乱走。

### 2.1 阶段一：`slack_first_routes`，松弛优先建卡车路线

```
U_rem ← 全部未服务客户
while U_rem 非空 且 路线数 < max_routes:
    route ← [仓库], t ← 0, f_total ← 0
    while U_rem 非空:
        对每个 c：
            arr = max(t + truck_time(末节点, c, t), e_c)
            若 arr > l_c 或 f_total + f_c > Q_truck：跳过
            slack = l_c − arr
        取 slack 最小的客户追加到 route 末尾
        若没有可行客户：break
    route ← route + [仓库]
```

关键点：

- `slack` 是“离时间窗上界还剩多久”，越小越紧；先安置最不灵活的客户，等价 MRV。
- 可行性只查**时间窗 + 派件容量**；取件带来的容量增量留给后面 `evaluate` 复核。
- 装不进就收车返仓、开新路线；`max_routes=n_trucks+2` 允许略超 K，超了写入 `notes`，不直接判死。
- 有 B2 时变剖面时，`truck_time(i,j,t)` 按出发时刻查表。

### 2.2 阶段二：`assign_sorties`，把卡车客户改派给无人机

```
for route in truck_routes:
    specs ← []
    loop:
        按卡车路径推进，算每个客户 slack，从小到大排序
        for c in 排序后的客户:
            p ← c 在路径上的前驱；q ← 后继
            若 p 或 q 是仓库：跳过
            优先并入已有 (p,q) 架次；否则新建 (p,q,c)
            删除 c 后重建 Route，调 evaluate(check_structure=False)
            若可行：接受该改派，break
        若一轮没有改派：结束
```

关键点：

- 锚点一律先按**节点编号**存，最后 `_to_sorties` 才翻译成位置下标；否则删点后下标平移会把架次挂错节点。
- 合并规则：同锚点对 `(p,q)` 的多个客户可以并入同一架次；实现里会先尝试合并，再尝试新建。
- 校验是四点全链路：载荷、时间、序列、能耗；不通过就换下一个客户。
- 与现实论文变体一致：仓库不能当起降点（约束 6/7）。

### 2.3 PSO 共用解码器

`ordered_routes(inst, order, max_routes)` 与阶段一同规则，但客户顺序由 PSO 粒子给出，不再按 slack 挑。这样 PSO 与 ALNS 比的是搜索能力，而非解码器强弱。

---

## 3. ALNS 主循环（`src/alns.py:solve`）

```text
初始解 → 标定 T0 → 重复 iters 次:
  1. 选破坏算子 d、修复算子 r
  2. rem ← d(sol, ratio)
  3. cand ← r(inst, rem)
  4. 若 cand 可行：算 Δ，按 SA 接受并更新 best
  5. 四档打分：best +2 / improve +1 / accepted +0.5 / rejected ×0.9
  6. T ← αT
  7. 连续 200 轮没刷新 best → 停滞扰动
```

### 3.1 算子选择

默认轮盘赌：权重越大越容易被选。`WEIGHT_FLOOR=0.05` 防止算子饿死（论文无下限，早期运气差的算子会永久失活）。

实验用可选选择器：

| 入口 | 做法 | 用途 |
|---|---|---|
| `selector="ucb"` | UCB1：平均回报 + 探索奖励 | 防止高分算子过早垄断 |
| `selector="dqn"` | 从 `models/dqn/q.json` 加载 Q 网，ε=0.1 | DRL 选算子实验 |
| `op_policy="uniform"` | 16 个算子等概率 | 采无选择偏差的轨迹 |
| `fixed_pair="d|r"` | 固定一对算子 | 单算子消融 |

### 3.2 破坏率与温度

| 项 | 论文 | 本项目默认 `tune=True` |
|---|---|---|
| 初温 | 固定 300 | `Δ_med / ln2`：40 次随机破坏修复的正增量中位数，使中位上升步接受率约 50% |
| 降温 | `α=0.99` | `α=(1e-3)^(1/iters)`，末温固定为 `T0×1e-3` |
| 破坏率 | 固定 30% | 每轮 `U(10%, 40%)` |
| 停滞 | 回退到最优 | 随机移除 50% 再插回；温度抬回 `0.2·T0`；扰动后若成本 > 1.3×最优则退回 |

`tune=False` 复原论文参数，用于消融；实测三处修正合计带来约 **+1.76%** 配对改进，12/16 算例为正。

### 3.3 接受准则

默认模拟退火：

```text
Δ = cost(cand) − cost(cur)
Δ < 0                   → 必接受
否则 rand < exp(−Δ/T)   → 接受
否则                     → 拒绝
```

可选 `accept="rel"`：用 `Δ/best_cost` 与 `T/initial_cost` 比较，使不同量级算例的接受阈值可比。

状态分四档，只更新被选中的两个算子：

| 状态 | 权重 |
|---|---|
| `best`：刷新全局最优 | +2 |
| `improve`：改善当前但未破纪录 | +1 |
| `accepted`：接受但未改善 | +0.5 |
| `rejected` / 不可行 | ×0.9 |

---

## 4. 四个破坏算子（`src/operators.py`）

共同入口与铁律：

- 四个函数签名都是 `(inst, sol, rng, ratio)`，返回的 `Removal(sol, removed)` 里 `removed` 是**实际被移除的客户集合**，不只是最初点名的 k 个。
- 先用 `served_map(sol)` 收集所有在服务的客户（卡车点和无人机点都算），`k = max(1, round(ratio·n))`，且 `k ≤ n`。主循环默认 `ratio ~ U(0.10, 0.40)`。
- **整段移除**：一旦选中某架次的服务客户，或选中其起飞/回收锚点所在节点，该 sortie 服务的全部客户都进入待修复集。`remove_customers` 还会把 `route_from_specs` 因位置冲突静默丢弃的客户兜底捡回，避免“删 8 个、丢 17 个”。

| 注册名 | 函数 | 选择规则 | 主要作用 |
|---|---|---|---|
| `random` | `destroy_random` | 无偏好均匀抽样 | 多样化、跳出局部最优 |
| `worst` | `destroy_worst` | 按“移除节省额”降序 | 剔除高成本节点 |
| `related` | `destroy_related` | 随机种子点的近邻 | 成片移除、改变绕行结构 |
| `shuffle` | `destroy_truck_shuffle` | 打乱一条卡车路线内部顺序 | 扰动路线形态与锚点 |

### 4.1 `random`：均匀随机移除

```text
custs ← sorted(served_map(sol))
k     ← max(1, round(ratio * |custs|))
picked ← rng.choice(custs, size=min(k, |custs|), replace=False)
new_sol, removed ← remove_customers(sol, picked)
```

不计算任何代价或相似度；`removed` 可能大于 k，因为锚点失效会连带整段架次。

### 4.2 `worst`：按移除节省额贪心

节省额 `_saving_if_removed(inst, sol, c)`：

- 卡车客户：设前驱 `a`、后继 `b`，用卡车距离矩阵计算
  `saving = d(a,c) + d(c,b) − d(a,b)`（`base.truck_dist_m`，静态口径，不做时变查表）。
- 无人机客户：找到所在架次，拼成飞行序列 `[p] + customers + [q]`，其中 `p/q` 是卡车锚点节点；计算删除 `c` 前后的欧氏折线长度差。
- 两者都是粗排代理，不是真实 Δcost；真实成本只在修复后的完整 `evaluate` 里算。

选择规则：

```text
sav   ← [(c, saving(c)) for c in custs]，按 saving 降序
win   ← min(n, max(k, round(k * WORST_WINDOW)))
若 win == k：取 sav[:k]                         # 默认 WORST_WINDOW=1.0
否则：        在 sav[:win] 中随机抽 k 个（不重复）
```

`WORST_WINDOW > 1` 用来牺牲一点贪心换多样性；默认值 1.0 严格取前 k，保持与历史结果逐位一致。

### 4.3 `related`：空间近邻成片移除

```text
seed  ← rng.choice(custs)
score(c) ← 欧氏距离(c, seed)
           × (NFZ_DISCOUNT  若 c 落在任一禁飞区的 2r 内)
           × 1.0           否则
picked ← score 最小的 k 个客户
```

默认 `NFZ_DISCOUNT = 0.6`：禁飞区 `2r` 内的客户共享同一条绕行约束，逐个改效果差，压低距离权重让它们排在近邻前面、成片移除。设为 `1.0` 时退化为纯欧氏距离；本项目默认值即历史行为。

### 4.4 `shuffle`：打乱一条卡车路线

```text
cand ← [i for i, r in enumerate(sol.routes) if len(r.nodes) >= 4]
idx  ← rng.choice(cand)                        # 只动一条路线
perm ← rng.permutation(r.nodes[1:-1])           # 仓库固定在首尾
new_nodes ← [DEPOT] + perm + [DEPOT]
pos ← {节点: 新下标}
对每个 sortie (p, q, cust)：
    保留 iff p ∈ pos 且 q ∈ pos 且 pos[q] − pos[p] == len(cust)+1
    否则 dropped.extend(cust)
new_sol ← Solution(other_routes + [重建路线])
若 dropped 非空：再调用 remove_customers 收集连带掉落
```

注意：

- 该算子的 `ratio` 参数**未被使用**；扰动强度由被选中路线的内部点数决定。
- 保留条件是“起降锚点仍在、且新路径上两者之间正好排下该架次的客户数”；否则架次位置语义失效，整段移除。
- 它改的是同一条路线内部的访问顺序，常能把卡在局部最优的锚点组合重新洗牌。

---

## 5. 四个修复算子（`src/operators.py`）

共同约定：输入是破坏返回的 `Removal.sol` 与 `rem.removed`，输出是**可行且结构完整**的 `Solution`；任一步找不到候选就返回 `None`，主循环记为 rejected。`truck / drone / equal` 共用 `_apply_repair` 驱动，`random` 单独实现。

### 5.1 候选生成：卡车通道 `_truck_candidates`

```text
for 每条路线 r:
    before ← _route_eval(inst, r)                    # 不可行则跳过
    for 每个插入间隙 k in [0, len(r.nodes)-2]:
        coarse ← d(a,c) + d(c,b) − d(a,b)            # a=r.nodes[k], b=r.nodes[k+1]
    按 coarse 升序取前 TOP_K=6 个间隙:
        trial ← route_from_specs(r.truck, 插入 c 后的 nodes, specs)
        若 _keeps_all(r, trial, c) 且完整评估可行:
            记录 (真实 Δcost = cost(trial) − before_cost, 新 Solution)
若车队未满: 追加 [DEPOT, c, DEPOT] 新路线候选
所有候选按真实 Δcost 升序返回
```

粗排用卡车距离矩阵，只用来决定“试哪 6 个位置”；最终排序用完整 `evaluate` 的真实成本增量，两者不可混同。

### 5.2 候选生成：无人机通道 `_drone_candidates`

默认 `off` 模式对每个候选都完整评估，与历史行为逐位一致：

1. **并入已有架次**：对每个 `(p, q, cust)`，在 `cust` 的 `0 … len(cust)` 个位置插入 `c`。
2. **新建架次**：由 `_anchor_pairs` 枚举卡车路径上的 `(p, q)`，仓库节点排除，已有锚点对跳过；默认 `SORTIE_SPAN=1`，即只允许相邻两点起飞/回收。

每个 trial 都要过 `_keeps_all` 和完整 `evaluate`，最后按真实 Δcost 升序返回。`SORTIE_SPAN>1` 允许跨多段卡车路段，使两架无人机真正可能并行在飞；默认 1 保持历史口径。

两条可选预筛路径：

- `DRONE_TOPK>0` 且 `off`：构造 trial 前先用直线距离增量粗排，取全局前 K 名 + **每条路线各自的第一名**作为安全网，避免候选全落在同一条路线。
- ML `screen`：客户数 ≥ `ML_SCREEN_MIN_N`（默认 100）时用 LightGBM 打可行性/成本分，取前 `ML_SCREEN_TOP_M`（默认 5）+ 5% 随机兜底；模型缺失自动退回全量。`collect` 模式仍全量评估，只额外记录特征与标签。

`_keeps_all` 是硬检查：新客户必须在解里，且原路线服务的客户一个都不能少。它堵住 `route_from_specs` 在锚点位置冲突时静默丢弃整段架次的问题。

### 5.3 公共驱动 `_apply_repair`

```text
order ← rem.removed                       # 按破坏返回顺序，不重排、不按成本排序
cur ← rem.sol
for c in order:
    truck ← _truck_candidates(inst, cur, c)
    drone ← _drone_candidates(inst, cur, c, rng)
    pool ← {"truck": truck,
            "drone": drone,
            "any":   truck + drone}[prefer]
    若 pool 为空: pool ← truck + drone
    若仍为空: return None
    cur ← (min(pool) if prefer == "any" else pool[0])[1]
return cur
```

`truck` / `drone` 两个通道内部都已按 Δcost 升序，所以 `pool[0]` 就是最小增量；`any` 合并后需要重新取最小值。

### 5.4 四个注册名逐一说明

| 注册名 | 函数 | 做法 |
|---|---|---|
| `random` | `repair_random` | 打乱待插顺序；每个客户从**合并池**里随机抽一个方案，不取最小 |
| `truck` | `repair_truck_first` | 先走卡车最小增量；全部插回后再做“卡车客户 → 同车无人机架次”的二次转换 |
| `drone` | `repair_drone_first` | 优先无人机最小增量；无人机池为空才退回合并池 |
| `equal` | `repair_equal` | 卡车与无人机候选合并，直接取全局最小 Δcost |

`random` 不调用 `_apply_repair`：

```text
order ← shuffle(rem.removed)
for c in order:
    pool ← _truck_candidates + _drone_candidates
    if 空: return None
    cur ← pool[rng.integers(len(pool))][1]
```

它**不按成本选**，因此能主动接受较差插入，是四个修复算子中唯一的随机通道。

`truck` 的二次转换是在 `_apply_repair(prefer="truck")` 之后加的内嵌局部搜索：

```text
while 仍有改进:
  for 每条路线 r:
    for 每个非首尾卡车客户 c:
       p, q ← c 在 r.nodes 上的前驱、后继
       跳过 p/q 为仓库、或同 (p,q) 已有架次的情况
       trial ← 删除 c + 新建架次 (p, q, (c,))
       要求 _keeps_all、完整评估可行、且 strict cost < before_cost
       接受后跳出，重新扫描
```

只有**严格降本**才接受；`allow_drones=False` 时整段转换直接跳过。它使纯卡车修复也能自发产生无人机架次，属于修复算子内部的局部改进，而不是主循环里的独立局部搜索。

### 5.5 性能细节

- `_route_eval` 用 `_simulate_route(..., fast=True)`：遇首个违约立即返回，不构造 `EvalResult`。
- 按路线签名做记忆化，上限 12 万条；未改动的路线不重复评估。
- 卡车粗排 `TOP_K=6`：两端测试显示缩到 1 劣化 14.84%，放宽到 12 无收益且慢 51%。

---

## 6. 局部搜索与可选干预

- **锚点平移**（`src/local_search.py:polish_anchors`，默认关）：刷新全局最优时，对每个架次的 `launch/recover` 做四邻域平移，只接受成本严格下降且不丢架次的移动。用来修复“卡车早到回收点干等”的问题。
- **周期干预**（`interv_policy`）：默认 `None`，零开销；实验里可注入破坏率目标、温度乘子、算子偏置。温度是相对原退火曲线的有界调制，不是对当前温度连乘。

---

## 7. 退化开关

| 函数 | 含义 | 可行域 |
|---|---|---|
| `disable_nfz` | 清空 `inst.nfz`，节点禁飞与几何绕行同时关闭 | 变大，退化为标准 VRPD |
| `disable_drones` | `allow_drones=False`，初始解不做改派、修复不产生无人机候选；车队 K 不变 | 变小，无人机闲置 |
| `disable_detour` | 禁飞区仍生效，但穿圆航段直接禁飞 | 变小，对应 Table 3 的 Without-detour |

只关绕行、保留节点禁飞，会得到论文没有的“第三种模型”，不能当作论文对照组。

---

## 8. 与论文和另一个两阶段项目的关系

| 说法 | 在这里的含义 |
|---|---|
| Zeng / tddo 的“两阶段” | Algorithm 2 的两阶段**初始解构造**：先卡车路线，后无人机架次 |
| tddo 的优化模型 | 单目标、单阶段：`min 电费 + 油费 + 司机工时` |
| 2StageTDEVRPsolver | 另一个项目：先 `min Z_E`，再在 `Z_E ≤ (1+ε)E*` 下 `min Z_T` |

不要把这些“两阶段”混用。tddo 没有 `E*`、没有 ε 预算、没有字典序双目标。

---

## 9. 已确认的实现偏差与 PSO 口径

- **时间窗允许早到等待**：论文 (35) 字面禁止，本项目允许早到后等到窗口开启；等待与推迟出发物理等价，不改变可行域。
- **`F/G/f/g` 按连续量处理**：论文标成整数变量；本项目按 kg 连续量，避免把货物不可分割写进模型。
- **PSO 对照**：学习因子 `2.05`、惯性权重 `0.9 → 0.4`、与 ALNS 同预算；粒子用 random-key 解码，种群 20 × 101 轮 = 2020 次解码，对应 ALNS 的 2000 次迭代。

## 10. 代码索引

| 功能 | 文件 |
|---|---|
| 初始构造 | [`src/initial.py`](../../src/initial.py) |
| 破坏/修复算子 | [`src/operators.py`](../../src/operators.py) |
| 主循环、选择、接受、权重 | [`src/alns.py`](../../src/alns.py) |
| 锚点平移 | [`src/local_search.py`](../../src/local_search.py) |
| 结构转换 | [`src/solution.py`](../../src/solution.py) |
| 可行性/成本 | [`src/evaluator.py`](../../src/evaluator.py) |
