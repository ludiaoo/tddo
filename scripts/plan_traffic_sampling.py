"""为时变交通采样生成“任务相关”的 OD 清单。

不查 N² 全 OD，而是只查：
1. 仓库 ↔ 每个客户（双向）；
2. 现有解（`results/solutions/setXX.json`）里卡车实际经过的相邻节点对；
3. 若没有解文件，用 `build_initial` 构造一条可行解，取其中的卡车弧。

这样采样量由“这个算例实际会走的边”决定，而不是由客户数的平方决定。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from src.generator import build_instance
from src.initial import build_initial
from src.io import PROJECT_ROOT, load_config, load_sets
from src.io_tianhe import load_tianhe_base
from src.solution import solution_from_dict

TIANHE = PROJECT_ROOT / "data" / "tianhe"
SOLUTIONS = PROJECT_ROOT / "results" / "solutions"

# 与 scripts/build_tianhe.MAPPING 对应：天河 set101→源 set01，依此类推
SOURCE_OF = {101: 1, 102: 5, 103: 9, 104: 13}


def _route_pairs(routes) -> list[tuple[int, int]]:
    pairs = []
    for route in routes:
        nodes = list(route.nodes if hasattr(route, "nodes") else route)
        pairs.extend(zip(nodes, nodes[1:]))
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--set", type=int, default=101, help="天河算例编号 101–104")
    ap.add_argument("--cap", type=int, default=300, help="OD 对上限（按使用频次排序）")
    ap.add_argument("--out", default="", help="输出路径")
    args = ap.parse_args()

    cfg = load_config()
    sets = {s["id"]: s for s in load_sets()}
    if args.set not in sets:
        raise SystemExit(f"未知算例 {args.set}")
    set_cfg = sets[args.set]
    base_name = str(set_cfg.get("base") or "")
    if not base_name:
        raise SystemExit(f"set{args.set} 不是天河算例（缺 base 字段）")
    base = load_tianhe_base(base_name)
    n = base.n_nodes

    counts: Counter[tuple[int, int]] = Counter()
    # 1) 仓库 ↔ 客户（双向）
    for c in range(1, n):
        counts[(0, c)] += 1000
        counts[(c, 0)] += 1000

    # 2) 现有解里的卡车弧
    src = SOURCE_OF.get(args.set)
    sol_path = SOLUTIONS / f"set{src:02d}.json" if src else None
    if sol_path is not None and sol_path.is_file():
        raw = json.loads(sol_path.read_text(encoding="utf-8"))
        sol = solution_from_dict(raw.get("solution", raw))
        for p in _route_pairs(sol.routes):
            counts[p] += 100
        source = str(sol_path.relative_to(PROJECT_ROOT))
    else:
        inst = build_instance(set_cfg, cfg)
        sol, _, _ = build_initial(inst)
        for p in _route_pairs(sol.routes):
            counts[p] += 100
        source = "build_initial"

    # 去掉自环，按频次降序，截断
    items = [(p, c) for p, c in counts.items() if p[0] != p[1]]
    items.sort(key=lambda x: (-x[1], x[0]))
    picked = [p for p, _ in items[: args.cap]]

    out = Path(args.out) if args.out else TIANHE / f"od_set_{base_name}.json"
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    payload = {
        "base": base_name,
        "set_id": args.set,
        "source": source,
        "n_nodes": n,
        "cap": args.cap,
        "n_od": len(picked),
        "od": [[int(i), int(j)] for i, j in picked],
        "nodes": [
            {"id": int(nd.idx), "lat": float(nd.lat), "lon": float(nd.lon)}
            for nd in base.nodes
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"OD 清单：{len(picked)} 对（cap={args.cap}），来源 {source}")
    print(f"已写出 {out.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
