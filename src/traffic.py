"""时变交通：路段速度分段 → OD 时间剖面（B2）。

## 这个模块解决什么

tddo 的原始口径是**静态**卡车时间矩阵：`BaseProblem.truck_time_s[i][j]` 与出发时刻无关。
B2 的目标是把它换成 `τ_ij(t)`：同一对节点在不同出发时刻有不同的行驶时间。

数据链路分两段：

1. **离线**：高德/实测得到路段速度 `v_e(s)`（第 s 个时段），对每个时段用
   `length_e / v_e(s)` 跑一次最短路，得到 `(n, n, S)` 的 OD 时间剖面；
2. **在线**：评估器按“卡车到达当前节点的时刻”查 `τ_ij(t)`，不再查静态矩阵。

本模块只负责第 2 段的**数据结构与查表**，以及第 1 段的通用组装函数；
高德取数与 OSM 边匹配放在 `scripts/build_traffic_profile.py`，避免把网络依赖带进求解器。

## FIFO

时变网络必须满足 FIFO：晚出发不能早到。剖面在时段边界上做**线性插值**，
并要求相邻时段满足 `τ[s+1] - τ[s] >= -slice_s`（否则到达时刻会倒退）。
`enforce_fifo` 负责把违反的段夹平；`travel_time` 用线性插值，保证到达时刻单调。

## 与静态口径的关系

`truck_time_profile=None` 时，`Instance.truck_time` / `GeometryCache.truck_time`
回退到静态矩阵，历史结果逐位不变。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class TruckTimeProfile:
    """`(n, n, S)` 的 OD 行驶时间剖面，按出发时刻线性插值。

    `times_s[i, j, s]` 是在第 s 个时段起点出发、从 i 到 j 的行驶时间（秒）。
    第 s 个时段的起点是 `t0_s + s * slice_s`。
    """

    times_s: np.ndarray
    slice_s: float = 900.0
    t0_s: float = 0.0
    label: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        arr = np.asarray(self.times_s, dtype=float)
        if arr.ndim != 3:
            raise ValueError(f"times_s 必须是 (n,n,S)，实际 {arr.shape}")
        n, m, s = arr.shape
        if n != m or n < 2:
            raise ValueError(f"times_s 前两维必须是同一个 n>=2，实际 {arr.shape}")
        if s < 1:
            raise ValueError("times_s 至少要有 1 个时段")
        if not np.isfinite(arr).all():
            raise ValueError("times_s 含非有限值（存在不可达 OD）")
        if (arr < 0).any():
            raise ValueError("times_s 不能为负")
        if self.slice_s <= 0:
            raise ValueError("slice_s 必须为正")
        object.__setattr__(self, "times_s", arr)

    # ------------------------------------------------------------ 查询
    @property
    def n_nodes(self) -> int:
        return int(self.times_s.shape[0])

    @property
    def n_slices(self) -> int:
        return int(self.times_s.shape[2])

    def _slice_float(self, t: float) -> float:
        return (float(t) - float(self.t0_s)) / float(self.slice_s)

    def travel_time(self, i: int, j: int, t: float) -> float:
        """在时刻 `t` 从 i 出发到 j 的行驶时间（秒）；时段间线性插值。"""
        x = self._slice_float(t)
        last = self.n_slices - 1
        if x <= 0.0:
            return float(self.times_s[i, j, 0])
        if x >= last:
            return float(self.times_s[i, j, last])
        s = int(x)
        frac = x - s
        a = float(self.times_s[i, j, s])
        b = float(self.times_s[i, j, s + 1])
        return a + (b - a) * frac

    def arrival_time(self, i: int, j: int, t: float) -> float:
        """在时刻 `t` 从 i 出发、到达 j 的时刻。"""
        return float(t) + self.travel_time(i, j, t)

    # ------------------------------------------------------------ 序列化
    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "slice_s": float(self.slice_s),
            "t0_s": float(self.t0_s),
            "n_nodes": self.n_nodes,
            "n_slices": self.n_slices,
            "times_s": self.times_s.tolist(),
            "meta": self.meta,
        }

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "TruckTimeProfile":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            times_s=np.asarray(raw["times_s"], dtype=float),
            slice_s=float(raw.get("slice_s", 900.0)),
            t0_s=float(raw.get("t0_s", 0.0)),
            label=str(raw.get("label", "")),
            meta=dict(raw.get("meta") or {}),
        )

    def describe(self) -> str:
        t = self.times_s
        return (
            f"{self.label or 'traffic'} | {self.n_nodes} 节点 × {self.n_slices} 时段"
            f"（{self.slice_s/60:.0f} min/段）| τ {t.min():.1f}–{t.max():.1f} s"
        )


def enforce_fifo(times_s: np.ndarray, slice_s: float) -> np.ndarray:
    """把剖面修成 FIFO：相邻时段 `τ[s+1] >= τ[s] - slice_s`。

    线性插值时到达时刻 `A(t)=t+τ(t)`，其斜率 `1 + (τ[s+1]-τ[s])/slice_s`；
    只要上式成立，`A(t)` 就单调不减，晚出发不会早到。
    """
    tau = np.array(times_s, dtype=float, copy=True)
    s_count = tau.shape[2]
    for s in range(1, s_count):
        floor = tau[:, :, s - 1] - float(slice_s)
        tau[:, :, s] = np.maximum(tau[:, :, s], floor)
    return tau


def build_profile_from_edge_speeds(
    n_nodes: int,
    target_indices,
    edges,
    edge_speeds_ms: np.ndarray,
    *,
    slice_s: float = 900.0,
    t0_s: float = 0.0,
    label: str = "",
    meta: dict | None = None,
) -> TruckTimeProfile:
    """路段速度剖面 → OD 时间剖面（每个时段跑一次静态最短路）。

    参数
    ----
    n_nodes : 算例节点数（`BaseProblem.n_nodes`）
    target_indices : 长度 n_nodes 的图节点下标；第 k 个算例节点对应的图节点
    edges : 长度为 E 的 `(u, v, length_m)`，u/v 是图节点下标
    edge_speeds_ms : `(E, S)`，第 s 时段每条边的速度（m/s）
    slice_s / t0_s : 时段长度与起点
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    u = np.asarray([e[0] for e in edges], dtype=np.int64)
    v = np.asarray([e[1] for e in edges], dtype=np.int64)
    length = np.asarray([float(e[2]) for e in edges], dtype=float)
    speed = np.asarray(edge_speeds_ms, dtype=float)
    if speed.ndim != 2 or speed.shape[0] != len(edges):
        raise ValueError(f"edge_speeds_ms 必须是 (E,S)，实际 {speed.shape}，E={len(edges)}")
    if speed.shape[1] < 1:
        raise ValueError("至少需要一个时段")
    if (speed <= 0).any():
        raise ValueError("边速度必须为正")

    target = np.asarray(list(target_indices), dtype=np.int64)
    if target.shape != (n_nodes,):
        raise ValueError(f"target_indices 长度必须是 {n_nodes}，实际 {target.shape}")

    graph_n = int(max(u.max(initial=0), v.max(initial=0))) + 1
    s_count = speed.shape[1]
    times = np.empty((n_nodes, n_nodes, s_count), dtype=float)

    for s in range(s_count):
        w = length / speed[:, s]
        mat = csr_matrix((w, (u, v)), shape=(graph_n, graph_n))
        dist = dijkstra(mat, directed=True, indices=target)
        block = dist[:, target]
        if not np.isfinite(block).all():
            bad = int((~np.isfinite(block)).sum())
            raise ValueError(f"第 {s} 时段有 {bad} 个不可达 OD（检查图连通性/单行线）")
        times[:, :, s] = block

    times = enforce_fifo(times, slice_s)
    return TruckTimeProfile(
        times_s=times, slice_s=slice_s, t0_s=t0_s, label=label,
        meta=dict(meta or {}),
    )


def build_synthetic_profile(
    static_times_s: np.ndarray,
    factors,
    *,
    slice_s: float = 900.0,
    t0_s: float = 0.0,
    label: str = "synthetic",
) -> TruckTimeProfile:
    """用一组时段拥堵系数放大静态矩阵，供开发和测试使用。

    `factors[s]` 是第 s 个时段的行程时间倍率（1.0 = 自由流）。
    这是**完整图**近似：不做最短路重算，只用于验证运行时链路，不代表真实路况。
    """
    base = np.asarray(static_times_s, dtype=float)
    if base.ndim != 2 or base.shape[0] != base.shape[1]:
        raise ValueError(f"static_times_s 必须是 (n,n)，实际 {base.shape}")
    f = np.asarray(list(factors), dtype=float)
    if f.ndim != 1 or len(f) < 1 or (f <= 0).any():
        raise ValueError("factors 必须是非空正数序列")
    times = base[:, :, None] * f[None, None, :]
    times = enforce_fifo(times, slice_s)
    return TruckTimeProfile(times_s=times, slice_s=slice_s, t0_s=t0_s, label=label,
                            meta={"source": "synthetic", "factors": f.tolist()})


def merge_slices(values: np.ndarray, counts: np.ndarray, factor: int) -> tuple[np.ndarray, np.ndarray]:
    """把相邻 `factor` 个时段按样本数加权合并；用于“粒度按数据稳定性再定”。

    `values`/`counts` 形状 `(S, E)`。合并后形状 `(ceil(S/factor), E)`。
    """
    v = np.asarray(values, dtype=float)
    c = np.asarray(counts, dtype=float)
    if v.shape != c.shape or v.ndim != 2:
        raise ValueError(f"values/counts 必须是同形 (S,E)，实际 {v.shape}/{c.shape}")
    if factor < 1:
        raise ValueError("factor 必须 >= 1")
    s_count, e_count = v.shape
    out_s = (s_count + factor - 1) // factor
    out_v = np.zeros((out_s, e_count), dtype=float)
    out_c = np.zeros((out_s, e_count), dtype=float)
    for k in range(out_s):
        lo, hi = k * factor, min((k + 1) * factor, s_count)
        cw = c[lo:hi].sum(axis=0)
        sw = (v[lo:hi] * c[lo:hi]).sum(axis=0)
        out_c[k] = cw
        out_v[k] = np.divide(sw, cw, out=np.zeros_like(sw), where=cw > 0)
    return out_v, out_c


def choose_merge_factor(
    values: np.ndarray,
    counts: np.ndarray,
    *,
    max_factor: int = 4,
    tolerance: float = 0.10,
) -> tuple[int, dict]:
    """选“能合并到最大、且误差不超过 tolerance”的粒度。

    返回 `(factor, stats)`；`stats[k]` 是合并到 k 后的 p50/p90 相对误差。
    若连 factor=1 都超差（不应发生），返回 1。
    """
    base_v = np.asarray(values, dtype=float)
    base_c = np.asarray(counts, dtype=float)
    stats: dict[int, dict] = {}
    best = 1
    for factor in range(1, max_factor + 1):
        merged, _ = merge_slices(base_v, base_c, factor)
        # 把合并值还原到原始时段，计算观测单元的误差
        expanded = np.repeat(merged, factor, axis=0)[: base_v.shape[0]]
        mask = base_c > 0
        if mask.any():
            rel = np.abs(expanded[mask] - base_v[mask]) / np.maximum(base_v[mask], 1e-9)
            p50 = float(np.percentile(rel, 50))
            p90 = float(np.percentile(rel, 90))
        else:
            p50 = p90 = 0.0
        stats[factor] = {"p50": p50, "p90": p90, "n_obs": int(mask.sum())}
        if p90 <= tolerance:
            best = factor
    return best, stats
