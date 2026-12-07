# or-research 代码结构说明

> 项目路径：`C:/Users/Admin/.workbuddy/skills/or-research`
> 版本基线：commit `655187b`（`docs: add GitHub Pages demo ...`）
> 分析对象：`SKILL.md`、`scripts/`、`scripts/algotemplates/`、`amap/`、`tests/`
> 分析方式：只读；未修改任何被测文件。

## 0. 文档说明

本文是 or-research Skill 的**独立**代码说明。它不是传统意义上的“库”，而是“**文档规程 + 可执行工件**”的组合：

- `SKILL.md` 规定入口分诊、交付路线、六环节、八检查点与硬红线；
- `scripts/study.py` 把流程落成 8 阶段门状态机；
- 其余脚本提供数据画像、MILP 实验、求解器调优、统计与算法模板；
- `amap/` 是内置的地图可视化模块（不求解、不改数）。

**与其他两个项目的关系（简述）**：
- `tddo` 通过 `subprocess` 调用本 Skill 的 `amap/` 模块出图；
- `2StageTDEVRPsolver` 不调用本 Skill 的脚本，只在方法论层面同源。

**深度边界**：按“入口/命令/模块”展开；`study.py` 覆盖全部子命令与关键 helper，算法模板覆盖四个引擎的公开方法，`amap` 覆盖客户端与出图脚本。

---

## 1. 结构、流程与脚本

本节先说明 Skill 的定位与目录，再给出 8 阶段门的执行流程，最后逐个脚本展开。

### 1.1 定位与入口

`SKILL.md` 是唯一入口（约 510 行），frontmatter 的 `name: or-research` 与 `description` 决定何时被加载。它不是库，而是**一套固定步骤的执行器**：

- **四种入口分诊（E1–E4）**：场景+数据 / 场景无数据 / 数据无场景 / 只有一句 idea；分诊结果写进 `00_问题界定.md §0`。
- **四条交付路线（M1）**：求解器直用 / 自研算法 / 完整研究 / 业务方案；不同路线裁剪不同检查点。
- **六环节对外交付 + 八个工程检查点**：需求与数据契约 → 建模 → 算法与求解 → 结果验证 → 灵敏度 → 交付。
- **硬红线 35 条**：没有基线不报提升、没有最优性证书不写“最优”、加速不许改解、不改他人仓库等。

### 1.2 目录结构

```text
or-research/
├── SKILL.md                 # 入口：分诊、路线、六环节、检查点、工具、红线
├── README.md                # 对外介绍/安装
├── references/              # 20 篇领域参考（运筹内核、模型库、算法手册、统计、写作…）
├── scripts/
│   ├── study.py             # 8 阶段门状态机（init/status/ask/pass/reopen/decisions）
│   ├── data_profile.py      # 数据画像
│   ├── milp_lab.py          # MILP 模型实验室（solve/compare/check/demo）
│   ├── solver_bench.py      # 求解器参数档实验台
│   ├── expstats.py          # gap 表/性能剖面/透视
│   ├── paired_stats.py      # 配对符号检验
│   └── algotemplates/       # ALNS/SA/TS/GA 引擎 + TSP 示例 + 自测
├── amap/                    # 高德底图可视化模块（内置，不独立成 skill）
│   ├── MODULE.md
│   ├── assets/amap_client.py, map_template.html
│   └── scripts/adapt_tddo.py, build_map.py
└── tests/test_repo.py       # 仓库级最小测试（不联网/不需 Gurobi/key）
```

### 1.3 执行流程（8 阶段门）

`study.py` 的 `STAGES` 固定 8 个阶段（索引 0–7），`state.json` 是跨会话唯一进度依据：

| # | 阶段 | 文档 | 过门最低要求（摘要） |
|---|---|---|---|
| 0 | 问题界定与需求澄清 | `00_问题界定.md` | 入口分诊 + 数据契约六项 + 画像四项 + 清洗留痕 |
| 1 | 可行解与校验器 | `01_可行解.md` | 具体可行解 + 不调求解器的独立校验器 + 初始上下界 |
| 2 | 数学模型 | `02_模型卡.md` | 符号化 MILP + 两套 formulation + 实测 LP 松弛 |
| 3 | 数据与基线 | `03_算例与基线.md` | 来源可复现、参考值标 OPT/BKS/LB、硬件时限 |
| 4 | 精确求解与可信度 | `04_精确解与下界.md` | `LB≤z_IP`、六字段诊断、小规模枚举一致 |
| 5 | 算法设计 | `05_算法设计.md` | 增量评价、调参不在测试集、适用条件 |
| 6 | 结果验证与灵敏度 | `06_计算实验.md` | 口径先定、超时单列、效应量、失败案例 |
| 7 | 方案交付与结论 | `07_交付与结论.md` | 结论分级、执行清单、复现包 |

命令：

```bash
python scripts/study.py init <研究名> --root <父目录> --idea "<原话>"
python scripts/study.py ask 0 --study <目录>       # 打印本阶段决策点
python scripts/study.py pass 0 --note "..." --decision "E1=场景+数据" --rationale "..." --study <目录>
python scripts/study.py status --study <目录>
python scripts/study.py reopen 2 --note "..." --study <目录>
python scripts/study.py decisions --study <目录>   # Stage 7 汇总复述
```

`pass` 的守门（已读代码确认）：
- 只能确认当前门（`idx == state["current"]`），否则需 `--force`；
- 至少一条用户决策（`--decision`），只有 `[AI 建议]` 会被拦；
- 同一编号不能既是用户决策又是 AI 建议；
- 空骨架检查：用 `init` 时冻结的骨架快照比对，正文增量 <20 字符视为未填写；
- Stage 0 还检查“入口专项产出”（只填分诊不填产出 = 没过门）。

### 1.4 脚本逐文件

#### 1.4.1 `scripts/study.py`（1460 行）— 阶段门状态机

| 函数 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `now` | `()` | `str` | 当前时间戳（写入 state/文档） |
| `stage_meta` | `(state, idx)` | `dict` | 阶段名/文件名以 `state.json` 为准（兼容旧目录） |
| `_route_of` | `(state)` | `str` | 取 M1 交付形态留痕 |
| `skeleton` | `(idx, idea)` | `str` | 生成阶段文档骨架（含决策表/判据） |
| `load_state` / `save_state` | `(study)` / `(study, state)` | `dict` / `None` | 读写 `state.json` |
| `cmd_init` | `(args)` | `int` | 建 8 个阶段文档 + `data/results/figures` + `state.json` |
| `cmd_status` | `(args)` | `int` | 打印当前门、判据、进度、路线、合成算例标记 |
| `mark_doc` | `(study, state, idx, line, status)` | `None` | 在文档判据行打勾/标记 |
| `parse_choices` | `(items, stage)` | `list[dict]` | 解析 `编号=选择`，校验编号属于该阶段 |
| `fill_decisions` | `(study, state, idx, choices, rationale)` | `None` | 把用户决策与理由写回决策表 |
| `reset_decisions` | `(study, state, idx)` | `None` | `reopen` 时清空旧决策 |
| `cmd_ask` | `(args)` | `int` | 打印该阶段 4–6 个决策点，供一次性提问 |
| `cmd_decisions` | `(args)` | `int` | 汇总 8 阶段决策与理由 |
| `cmd_pass` | `(args)` | `int` | 收尾确认当前门并留痕（见 1.3 守门） |
| `cmd_reopen` | `(args)` | `int` | 回退到指定阶段，清空该阶段决策 |
| `main` | `()` | `int` | argparse 子命令分发 |

**边界**：`SCHEMA=2`；`state["current"] >= len(STAGES)` 表示 8 道门已全确认，只能 `reopen`；`--force` 会留痕 `forced=True`。

#### 1.4.2 `scripts/milp_lab.py` — MILP 模型实验室

| 成员 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `Model` | `spec, path` | — | 从 JSON 构建模型：变量、目标、约束、边界 |
| `Model.nvars/nnz` | 属性 | `int` | 变量数/非零数 |
| `Model.integrality` | `(relaxed=False)` | `list[int]` | 0=连续，1=整数/0-1；`relaxed=True` 全 0（只切 integrality） |
| `Model.c` | `(negate=False)` | `list[float]` | 目标系数（最大化时取负） |
| `Model.evaluate` | `(x)` | `dict` | 独立校验：目标值、缺失变量、边界/整数/约束违反、最差约束、`feasible` |
| `load_model` | `(path)` | `Model` | 读 JSON |
| `solve_scipy` | `(m, relaxed, time_limit, gap)` | `dict` | HiGHS（scipy.optimize.linprog/milp）求解 |
| `solve_gurobi` | `(m, relaxed, time_limit, gap)` | `dict` | Gurobi 求解（可用时优先） |
| `solve` | `(m, solver, relaxed, time_limit, gap)` | `dict` | 分派 scipy/gurobi |
| `print_solve` | `(m, r, show_solution)` | `None` | 打印状态/目标/界/gap |
| `save_result` | `(path, m, r)` | `None` | 结果落盘 |
| `cmd_solve` | `(args)` | `int` | `solve` 子命令 |
| `cmd_compare` | `(args)` | `int` | 强弱 formulation 对比：LP 界、整数解、integrality gap、节点数 |
| `_lp_is_integral` | `(m, lp)` | `bool \| None` | LP 解是否已整数 |
| `cmd_check` | `(args)` | `int` | 用 `Model.evaluate` 独立校验解文件 |
| `cmd_demo` | `(args)` | `int` | 生成 p-median 强弱样例 JSON |
| `main` | `()` | `int` | 子命令分发 |

**模型 JSON 格式**：`{"name","sense","vars":{name:{type,obj,lb,ub}},"cons":[{"name","terms":{var:coef},"lb","ub"}]}`。
**边界**：`compare` 若 LP 界超过整数解会报警（模型写错）；`check` 不依赖求解器；`milp_lab` 是全 Skill 唯一需要 numpy+scipy 的脚本。

#### 1.4.3 `scripts/solver_bench.py` — 求解器调优实验台

| 函数 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `_gurobi` | `()` | 模块 | 延迟导入 gurobipy |
| `run_once` | `(m, gp, params, time_limit, gap, threads, seed)` | `dict` | 单次求解：状态、目标、界、gap、时间、节点数、解 |
| `main` | `()` | `int` | CLI：`--list`、模型路径、`--profiles`、`--threads`、`--repeat`、`--out` |

七个内置档：`baseline/presolve/cuts/mipfocus_feas/mipfocus_bound/symmetry/numeric`。
**报警条件**：目标值不一致且有档证到最优（换答案）；全部限时截断（只能比 incumbent）；存在 TIMEOUT 行（时间只是“到此为止”）。
**边界**：只在 M1=求解器直用时使用；`--threads` 比参数时固定，判断能否解时用生产配置（0=自动）。

#### 1.4.4 `scripts/data_profile.py` — 数据画像

| 函数 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `read_table` | `(path, sep=None, max_rows=None)` | `(header, rows, encoding, delimiter)` | 编码/分隔符兜底（utf-8-sig/utf-8/gb18030/gbk/latin-1） |
| `is_missing` | `(v)` | `bool` | 缺失 token 集合 |
| `parse_number` | `(v)` | `float \| None` | 数值解析 |
| `numeric_prefix` | `(v)` | `float \| None` | 从 `240cm/3 支/¥18` 取数字 |
| `parse_date` | `(v)` | `datetime \| None` | 多格式日期解析 |
| `infer_type` | `(values)` | `str` | int/float/date/str |
| `quantile` | `(sorted_vals,q)` | `float` | 分位数 |
| `check_rule` | `(rule, header, rows)` | `(text, checked, violations, samples)` | 单条 `列 运算符 值` 规则检查 |
| `explain_missing` | `(header, rows, targets, max_groups)` | `list` | 找“另一列能完全解释某列缺失”的条件字段 |
| `profile` | `(path, header, rows, enc, sep, keys, timecol, rules)` | `(markdown, n_issues)` | 生成画像报告 |
| `main` | `(argv)` | `int` | CLI：`--key/--time/--rule/--out/--max-rows` |

**输出**：编码/分隔符、行×列、类型与缺失率、分位数、IQR 外点、主键/整行重复、日期覆盖与断档、缺失结构、规则违规、量级异常（最大值/P95 倍数）、单位混用机械判据（×10/×100 命中≥3 个）。
**边界**：只报事实，不替你决定删不删；无法解析的值单独报，不静默丢值。

#### 1.4.5 `scripts/expstats.py` — 实验统计

| 函数 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `read_csv` | `(path)` | `list[dict]` | 读结果 CSV |
| `load_refs` | `(args, rows)` | `dict[str,float]` | 读参考值（OPT/BKS/LB） |
| `is_done` | `(status)` | `bool` | 完成状态集合 |
| `gap_pct` | `(obj, ref, maximize)` | `float` | `(obj-ref)/ref`（最大化取反） |
| `collect` | `(rows, args)` | `list[dict]` | 统一字段/过滤/超时标记 |
| `fmt` | `(v, nd, pct)` | `str` | 表格格式化 |
| `cmd_gap` / `cmd_table` / `cmd_profile` | `(args)` | `int` | gap 表 / 结果透视 / 性能剖面 |
| `main` | `()` | `int` | 子命令分发 |

**边界**：gap 表单列超时；对“优于参考值”的行报警（参考值过期或解不可行）。

#### 1.4.6 `scripts/paired_stats.py` — 配对符号检验

| 函数 | 签名 | 返回 | 作用 |
|---|---|---|---|
| `natural` | `(s)` | 排序键 | `seed2` 排在 `seed10` 前 |
| `parse_where` | `(items)` | `list[(col,val)]` | 解析 `--where` |
| `row_matches` | `(r,col,want)` | `bool` | 行过滤 |
| `load` | `(path,key_cols,value_col,wheres)` | `({key:value}, dup, total)` | 配对键→指标；报重复键/总行数 |
| `sign_test_p` | `(better,worse)` | `float` | 双侧精确二项检验（p=0.5），去并列 |
| `main` | `()` | `int` | CLI：`--keys/--value/--expect-n` |

**边界**：口径混用 exit 2；`--expect-n` 不符 exit 3；A/B 独有行数必须报，内连接静默丢行视为事故。

#### 1.4.7 `scripts/algotemplates/` — 通用算法骨架

| 文件 | 内容 |
|---|---|
| `base.py` | `Problem` 适配器基类（`initial/evaluate/is_feasible/copy/destroy_ops/repair_ops/neighbor/moves/apply/delta/move_key`）；`Trace`（当前解+历史最优、面积、steps_to）；`Result`（`summary`）；`fmt_hist` |
| `alns.py` | `ALNS` 引擎：`_roulette`、`_calibrate_t0`（初始接受率≈80%）、`_cooling`、`run`；`_accept`、`_update` |
| `sa.py` | `SA` 引擎：`_calibrate_t0`、`run`（Metropolis + 可选 reheat） |
| `ts.py` | `TabuSearch`：`_sample_moves`、`_perturb`、`run`（禁忌表/ aspiration / 频率惩罚 / 多样化） |
| `ga.py` | `GA`：`_ox`（顺序交叉）、`_pmx`（部分匹配交叉）、`_crossover`、`_mutate`、`_signature`、`_repair`、`_local_search`（memetic）、`_init_population`、`_select`、`run` |
| `demo_tsp.py` | `TSP(Problem)` 完整适配器：最近邻初始、destroy/repair、2-opt 增量 |
| `selftest.py` | 三项自测：`check_delta`（增量 vs 全量）、`check_feasibility`（与独立校验器）、`check_determinism`（同种子可复现）；含**故意写错的 delta 负对照** |

**接入契约**：继承 `Problem` 实现 3–6 个必需方法，不改引擎；`delta` 默认全量重算，性能敏感处必须重写为 O(1)/O(n)；`move_key` 应重写为规范化形式，否则等价移动不被禁忌识别。

#### 1.4.8 `amap/` — 高德地图可视化模块

| 文件 | 内容 |
|---|---|
| `amap/assets/amap_client.py` | `_parse_env_file`、`load_env`（环境变量优先）、`load_key`、`load_js_keys`；`Client`（限速/重试/计数）；`pois_around`（周边 POI）；`normalize_pois`（过滤/去重/到仓距离）；`stratified_pick`（按距离分层抽样）；`distance_matrix`（全量有向矩阵，带缓存/manifest）；`manifest`（矩阵数值 SHA256）；`mercator`、`choose_zoom`、`shift_center`、`staticmap` |
| `amap/scripts/adapt_tddo.py` | `km_between`、`path_km`、`convert_route`（卡车路径/架次 → 地图路线，端点离最近停靠 >80 m 报警）、`convert_solution`（整解→payload）、`main` |
| `amap/scripts/build_map.py` | `collect_points`（仓/门店/路径/停靠/航段/禁飞区）、`main`（payload→静态底图→自包含 HTML；`--no-js` 零凭据） |
| `amap/assets/map_template.html` | 方案切换、逐条显隐、架次子行、禁飞区、双底图回退 |
| `amap/MODULE.md` / `references/pitfalls.md` | payload 全字段、五关校验、七类坑 |

**五条硬规则**：`path` 必须是真实驾车折线（无人机航段才直线）；坐标全链路 GCJ-02 不转换；架次起降点是 `nodes` 位置下标，画前换 `nodes[pos]`；业务 key 永不进页面；出图前过五关（矩阵无零值/路网÷直线 1.15–1.75/线贴道路/图与报表同口径/grep 无 key）。
**边界**：地图模块只画已有解，**不求解、不算距离、不修改任何数字**；图上数字与 CSV 不一致时先查口径，不许让地图凑报表。

### 1.5 or-research 的数据流与边界

```text
用户场景/数据/idea
   │
   ├─ E1–E4 分诊 ──► 00_问题界定.md（数据契约 D1–D6）
   │
   ├─ data_profile.py ──► data/raw/_profile.md（客观画像）
   │
   ├─ 建模 ──► 02_模型卡.md ──► milp_lab.py（LP 界/整数解/check）
   │
   ├─ 算法 ──► algotemplates/（Problem 适配）──► 05_算法设计.md
   │
   ├─ 实验 ──► expstats.py / paired_stats.py ──► 06_计算实验.md
   │
   └─ 交付 ──► 07_交付与结论.md + amap（如需地图）
```

**边界**：
- 不接管既有项目、不改他人仓库、不改原文模型/数字；所有产物落在 `init` 新建的研究目录。
- 合成数据不得声称实际效益；没有下界不写“接近最优”；没有证书不写“最优”。
- 加速不许改解：同模型、同 gap 目标下各参数档 `ObjVal` 相对差 ≤1e-6。
- `amap` 是内置模块，不是独立 Skill；仍受阶段门与“不产生/不修改数字”约束。

---

## 2. 核实记录与待确认项

### 2.1 已核实

| 事项 | 位置 | 结论 |
|---|---|---|
| `milp_lab.Model` 默认边界 | `scripts/milp_lab.py` 第 77–82 行 | `bin: [0,1]`；`int: [0,INF]`；`cont: [-INF,INF]`；约束默认 `[-INF,INF]` |
| `tests/test_repo.py` 覆盖 | `tests/` | 只做结构/示例/密钥/可运行检查，不覆盖数值 |
| 唯一第三方依赖 | `scripts/milp_lab.py` | 只有它需要 `numpy + scipy`；其余脚本与 `algotemplates/` 纯标准库 |

### 2.2 仍需作者确认

| 事项 | 位置 | 说明 |
|---|---|---|
| `study.py --force` 的留痕字段 | `cmd_pass` 后半段 | 强制过门的具体字段未逐行读完；不影响正常路径 |
| 门禁强度 | `study.py` | 已有实测证据表明部分阶段只校验“文档增量 + 决策记录”，属于形式门而非内容门；使用时应自行加严 |

---

## 3. 运行入口速查

```bash
SKILL_DIR="C://Users//Admin//.workbuddy//skills//or-research"
python "$SKILL_DIR/scripts/study.py" init <研究名> --root <父目录> --idea "<原话>"
python "$SKILL_DIR/scripts/study.py" ask 0 --study <目录>
python "$SKILL_DIR/scripts/study.py" pass 0 --note "..." --decision "E1=场景+数据" --study <目录>
python "$SKILL_DIR/scripts/data_profile.py" data/raw/orders.csv --key order_id --time created_at
python "$SKILL_DIR/scripts/milp_lab.py" demo --out ./lab
python "$SKILL_DIR/scripts/algotemplates/selftest.py"
```
