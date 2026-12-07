"""典型日聚合：原始高德快照 → 路段速度分段 → OD 时间剖面。

输入：`data/tianhe/traffic_raw/<base>/<date>.jsonl`（由 `snapshot_amap_traffic.py` 采集）
输出：
  - `data/tianhe/edge_speeds_<base>.json`：`{node_ids, edges, speeds_ms}`，可直接喂
    `scripts.build_traffic_profile --provider edge-json`
  - `data/tianhe/traffic_<base>.json`：如果加了 `--build-profile`，顺手生成 OD 剖面

聚合口径：
1. 每条 Amap step 的 `speed = step_distance / step_duration`；
2. 把 step 折线（GCJ-02 → WGS-84）按 25 m 采样，匹配 40 m 内的 OSM 有向边（含方向夹角过滤）；
3. 同一 (slot, edge) 按匹配长度加权平均，跨 7 天自然平均；
4. 未观测边回退自由流（道路等级限速 × `SPEED_FACTOR`）；
5. 用 `choose_merge_factor` 检查 15/30/45/60 min 的合并误差，选“能合并到最大且 p90 误差 ≤10%”的粒度。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from src.amap import gcj02_to_wgs84
from src.instance import to_local_xy
from src.io import PROJECT_ROOT
from src.io_tianhe import load_tianhe_base
from src.traffic import (
    build_profile_from_edge_speeds,
    choose_merge_factor,
    merge_slices,
)
from scripts.build_tianhe import SPEED_FACTOR, _largest_scc, _snap, load_graph

RAW = PROJECT_ROOT / "data" / "tianhe" / "traffic_raw"
TIANHE = PROJECT_ROOT / "data" / "tianhe"


def _seg_dist(px, py, ax, ay, bx, by) -> float:
    vx, vy = bx - ax, by - ay
    wx, wy = px - ax, py - ay
    l2 = vx * vx + vy * vy
    if l2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / l2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _bearing(ax, ay, bx, by) -> float:
    return math.degrees(math.atan2(bx - ax, by - ay)) % 180.0


def _angle_diff(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


class GraphIndex:
    def __init__(self) -> None:
        coord, raw_edges = load_graph()
        keep, idx = _largest_scc(
            len({e[0] for e in raw_edges} | {e[1] for e in raw_edges}), raw_edges
        )
        self.coord = coord
        self.keep = keep
        self.idx = idx

        # (iu,iv) 去重，保留最短边（与 build_tianhe._matrices 同口径）
        best: dict[tuple[int, int], tuple[float, float]] = {}
        for u, v, d, spd in raw_edges:
            iu, iv = idx.get(u), idx.get(v)
            if iu is None or iv is None or not (keep[iu] and keep[iv]):
                continue
            key = (iu, iv)
            if key not in best or d < best[key][0]:
                best[key] = (float(d), float(spd))
        self.u = np.array([k[0] for k in best], dtype=np.int64)
        self.v = np.array([k[1] for k in best], dtype=np.int64)
        self.length = np.array([val[0] for val in best.values()], dtype=float)
        self.free_ms = np.array([val[1] / 3.6 * SPEED_FACTOR for val in best.values()], dtype=float)

        g = int(max(self.u.max(), self.v.max())) + 1
        self.node_x = np.full(g, np.nan)
        self.node_y = np.full(g, np.nan)
        lat0, lon0 = 23.140, 113.360
        for osmid, (lat, lon) in coord.items():
            k = idx.get(osmid)
            if k is None or not keep[k]:
                continue
            x, y = to_local_xy(lat, lon, lat0, lon0)
            self.node_x[k], self.node_y[k] = x, y
        self.ax = self.node_x[self.u]
        self.ay = self.node_y[self.u]
        self.bx = self.node_x[self.v]
        self.by = self.node_y[self.v]
        self.mid = np.column_stack([(self.ax + self.bx) / 2.0, (self.ay + self.by) / 2.0])
        self.tree = cKDTree(self.mid)

    def node_ids_for(self, base) -> list[int]:
        pts = np.array([[n.lat, n.lon] for n in base.nodes])
        snapped, _ = _snap(pts, self.coord, self.keep, self.idx)
        return [int(self.idx[o]) for o in snapped]

    def match_step(self, step: dict, slot: int, radius_m: float,
                   sum_v: np.ndarray, sum_w: np.ndarray) -> int:
        dur = float(step.get("duration", 0.0) or 0.0)
        dist = float(step.get("distance", 0.0) or 0.0)
        if dur <= 0 or dist <= 0:
            return 0
        speed = dist / dur  # m/s
        raw = (step.get("polyline") or "").split(";")
        pts = []
        for token in raw:
            if "," not in token:
                continue
            lon, lat = token.split(",", 1)
            wlon, wlat = gcj02_to_wgs84(float(lon), float(lat))
            pts.append(to_local_xy(wlat, wlon, 23.140, 113.360))
        if len(pts) < 2:
            return 0

        hit = 0
        for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
            seg_len = math.hypot(x2 - x1, y2 - y1)
            if seg_len <= 1e-6:
                continue
            samples = max(1, int(seg_len // 25.0))
            w = seg_len / samples
            b = _bearing(x1, y1, x2, y2)
            for k in range(samples):
                t = (k + 0.5) / samples
                px, py = x1 + t * (x2 - x1), y1 + t * (y2 - y1)
                for j in self.tree.query_ball_point([px, py], radius_m):
                    j = int(j)
                    d = _seg_dist(px, py, self.ax[j], self.ay[j], self.bx[j], self.by[j])
                    if d > radius_m:
                        continue
                    eb = _bearing(self.ax[j], self.ay[j], self.bx[j], self.by[j])
                    if _angle_diff(b, eb) > 60.0:
                        continue
                    sum_v[slot, j] += speed * w
                    sum_w[slot, j] += w
                    hit += 1
        return hit


def _load_raw(raw_dir: Path) -> tuple[list[dict], list[str], int]:
    records: list[dict] = []
    dates: set[str] = set()
    for path in sorted(raw_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except Exception:
                continue
            rec["_date"] = str(rec.get("date", path.stem))
            rec["_file"] = path.name
            dates.add(rec["_date"])
            records.append(rec)
    return records, sorted(dates), len(records)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default="set01")
    ap.add_argument("--raw-dir", default="", help="默认 data/tianhe/traffic_raw/<base>")
    ap.add_argument("--interval-min", type=float, default=15.0)
    ap.add_argument("--hours", type=float, default=12.0, help="任务窗口长度（默认 12 h：08:00–20:00）")
    ap.add_argument("--radius-m", type=float, default=40.0, help="step 折线到边的匹配半径")
    ap.add_argument("--max-merge", type=int, default=2, help="最大合并倍率（默认 2 → 15/30 min）")
    ap.add_argument("--tolerance", type=float, default=0.10, help="合并的 p90 相对误差上限")
    ap.add_argument("--edge-out", default="")
    ap.add_argument("--build-profile", action="store_true")
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir) if args.raw_dir else RAW / args.base
    if not raw_dir.is_dir():
        raise SystemExit(f"原始目录不存在：{raw_dir}")
    records, dates, n = _load_raw(raw_dir)
    s_max = int(round(args.hours * 60.0 / args.interval_min))
    records = [r for r in records if 0 <= int(r["slot"]) < s_max]
    if not records:
        raise SystemExit(f"{raw_dir} 没有窗口内（0–{s_max-1} 段）的可用记录")
    if len(dates) < 7:
        print(f"⚠ 当前只有 {len(dates)} 天（{', '.join(dates)}）；典型日建议 7 天非节假日")

    base = load_tianhe_base(args.base)
    g = GraphIndex()
    e_count = len(g.u)
    sum_v = np.zeros((s_max, e_count))
    sum_w = np.zeros((s_max, e_count))

    hits = 0
    for rec in records:
        slot = int(rec["slot"])
        for step in rec.get("steps") or []:
            hits += g.match_step(step, slot, args.radius_m, sum_v, sum_w)

    values = np.divide(sum_v, sum_w, out=np.zeros_like(sum_v), where=sum_w > 0)
    counts = sum_w.copy()
    # 未观测边回退自由流
    for s in range(s_max):
        miss = counts[s] <= 0
        values[s, miss] = g.free_ms[miss]

    if len(dates) >= 7:
        factor, stats = choose_merge_factor(
            values, counts, max_factor=args.max_merge, tolerance=args.tolerance
        )
    else:
        factor, stats = 1, {1: {"p50": 0.0, "p90": 0.0, "n_obs": int((counts > 0).sum())}}
    merged_v, merged_c = merge_slices(values, counts, factor)
    # 合并后仍未被观测的边回退自由流（merge_slices 对空组会返回 0）
    for s in range(merged_v.shape[0]):
        miss = merged_c[s] <= 0
        merged_v[s, miss] = g.free_ms[miss]
    slice_s = args.interval_min * 60.0 * factor

    node_ids = g.node_ids_for(base)
    edge_payload = {
        "base": args.base,
        "node_ids": node_ids,
        "edges": [
            [int(g.u[i]), int(g.v[i]), float(g.length[i])] for i in range(e_count)
        ],
        # 每个时段一行，每行 E 条边的速度（m/s）
        "speeds_ms": merged_v.tolist(),
        "meta": {
            "source": str(raw_dir.relative_to(PROJECT_ROOT)),
            "dates": dates,
            "n_records": n,
            "n_step_hits": hits,
            "interval_min_raw": args.interval_min,
            "merge_factor": factor,
            "slice_s": slice_s,
            "merge_stats": stats,
            "radius_m": args.radius_m,
            "n_edges": e_count,
            "note": "未观测边回退自由流；GCJ-02→WGS-84 后匹配 OSM 边",
        },
    }
    edge_out = Path(args.edge_out) if args.edge_out else TIANHE / f"edge_speeds_{args.base}.json"
    if not edge_out.is_absolute():
        edge_out = PROJECT_ROOT / edge_out
    edge_out.parent.mkdir(parents=True, exist_ok=True)
    edge_out.write_text(json.dumps(edge_payload, ensure_ascii=False), encoding="utf-8")

    print(f"记录 {n} 条 / {len(dates)} 天；step 匹配命中 {hits}")
    print(f"粒度：{args.interval_min:g} min × {factor} = {slice_s/60:g} min，共 {len(merged_v)} 段")
    print("合并误差：", {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in stats.items()})
    print(f"已写出 {edge_out.relative_to(PROJECT_ROOT)}")

    if args.build_profile:
        profile = build_profile_from_edge_speeds(
            base.n_nodes, node_ids,
            [(int(g.u[i]), int(g.v[i]), float(g.length[i])) for i in range(e_count)],
            merged_v.T,  # (E,S)
            slice_s=slice_s, label=f"{args.base}-typical",
            meta={"source": str(edge_out.relative_to(PROJECT_ROOT)), "dates": dates},
        )
        out = TIANHE / f"traffic_{args.base}.json"
        profile.save(out)
        print(f"已写出 {out.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
