"""B2 时变交通剖面构建：路段速度分段 → OD 时间剖面。

本脚本只做“离线预计算”，不把网络依赖带进求解器。三种输入：

1. `synthetic`：用静态矩阵 × 时段拥堵系数，生成完整图近似剖面。
   用途是打通运行时链路、写测试，不代表真实路况。
2. `edge-json`：读取 `{node_ids, edges, speeds_ms}`，对每个时段跑一次最短路，
   生成 `(n,n,S)` 剖面。这是高德/实测数据的标准落盘格式。
3. `amap-etd`：预留接口。高德 `/v4/etd/driving` 需要企业开发者权限；
   当前 key 返回 `10012 INSUFFICIENT_PRIVILEGES`，故只做显式报错，不静默退化。

用法：
    python -m scripts.build_traffic_profile --base set01 --provider synthetic
    python -m scripts.build_traffic_profile --base set01 --provider edge-json \
        --edge-json data/tianhe/edge_speeds_set01.json

输出：`data/tianhe/traffic_<base>.json`，可由 `instances.toml` 的
`traffic_profile` 字段挂到算例上（见 `src/generator.build_instance`）。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from src.io import PROJECT_ROOT
from src.io_tianhe import load_tianhe_base
from src.traffic import (
    build_profile_from_edge_speeds,
    build_synthetic_profile,
)

TIANHE = PROJECT_ROOT / "data" / "tianhe"


def _peak_factors(n_slices: int, slice_min: float, peak: float) -> list[float]:
    """双峰拥堵系数：以班次起点为 0，早高峰约 2 h、晚高峰约 6.5 h。"""
    factors = []
    for s in range(n_slices):
        hour = (s + 0.5) * slice_min / 60.0
        morning = math.exp(-((hour - 2.0) ** 2) / (2 * 1.2 ** 2))
        evening = math.exp(-((hour - 6.5) ** 2) / (2 * 1.5 ** 2))
        factors.append(1.0 + peak * (morning + 0.7 * evening))
    return factors


def _load_edge_json(path: Path, n_nodes: int) -> tuple[list[int], list[tuple[int, int, float]], np.ndarray]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    node_ids = [int(v) for v in raw["node_ids"]]
    edges = [(int(u), int(v), float(d)) for u, v, d in raw["edges"]]
    speeds = np.asarray(raw["speeds_ms"], dtype=float)
    if len(node_ids) != n_nodes:
        raise SystemExit(f"node_ids 长度 {len(node_ids)} != 算例节点数 {n_nodes}")
    if speeds.ndim != 2 or speeds.shape[0] != len(edges):
        raise SystemExit(f"speeds_ms 必须是 (E,S)，实际 {speeds.shape}，E={len(edges)}")
    return node_ids, edges, speeds


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default="set01", help="天河底图名，如 set01/set05/set09/set13")
    ap.add_argument("--provider", choices=("synthetic", "edge-json", "amap-etd"), default="synthetic")
    ap.add_argument("--slices", type=int, default=32, help="时段数（默认 32 × 15 min = 8 h）")
    ap.add_argument("--slice-min", type=float, default=15.0, help="每个时段多少分钟")
    ap.add_argument("--peak", type=float, default=0.6, help="synthetic 的高峰附加倍率")
    ap.add_argument("--edge-json", default="", help="edge-json 输入路径")
    ap.add_argument("--out", default="", help="输出路径（默认 data/tianhe/traffic_<base>.json）")
    args = ap.parse_args()

    base = load_tianhe_base(args.base)
    slice_s = float(args.slice_min) * 60.0
    out = Path(args.out) if args.out else TIANHE / f"traffic_{args.base}.json"
    if not out.is_absolute():
        out = PROJECT_ROOT / out

    if args.provider == "amap-etd":
        raise SystemExit(
            "高德 /v4/etd/driving 需要企业开发者权限；当前 key 返回 10012 "
            "INSUFFICIENT_PRIVILEGES，无法拉取未来 7 天路况。\n"
            "可先用 `--provider synthetic` 或 `--provider edge-json`；"
            "拿到企业 key 后再接 ETD 取数。"
        )

    if args.provider == "synthetic":
        factors = _peak_factors(args.slices, args.slice_min, args.peak)
        profile = build_synthetic_profile(
            base.truck_time_s, factors, slice_s=slice_s,
            label=f"{args.base}-synthetic", 
        )
        profile.meta.update({
            "source": "synthetic",
            "base": args.base,
            "peak": args.peak,
            "note": "完整图近似：只放大静态矩阵，不重算最短路；仅用于链路验证",
        })
    else:
        if not args.edge_json:
            raise SystemExit("--provider edge-json 需要 --edge-json 路径")
        node_ids, edges, speeds = _load_edge_json(Path(args.edge_json), base.n_nodes)
        profile = build_profile_from_edge_speeds(
            base.n_nodes, node_ids, edges, speeds,
            slice_s=slice_s, label=f"{args.base}-edge",
            meta={"source": str(args.edge_json), "base": args.base},
        )

    profile.save(out)
    tau = profile.times_s
    diff = np.diff(tau, axis=2)
    fifo_ok = bool((diff >= -slice_s).all())
    print(profile.describe())
    print(f"FIFO 检查：{'通过' if fifo_ok else '仍有违反'}")
    print(f"已写出 {out.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
