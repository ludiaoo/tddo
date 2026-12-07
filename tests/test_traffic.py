"""时变交通剖面（B2）的守门测试：FIFO、插值、TDSP、静态回退。"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.cache import GeometryCache
from src.evaluator import evaluate
from src.instance import BaseProblem, FleetParams, Instance, Node, TimeWindow
from src.solution import Route, Solution
from src.traffic import (
    TruckTimeProfile,
    build_profile_from_edge_speeds,
    build_synthetic_profile,
    choose_merge_factor,
    enforce_fifo,
    merge_slices,
)


def _params(**kw) -> FleetParams:
    base = dict(
        drone_speed=10.0, drone_capacity=4.536, drone_battery=0.78, eta_soc=0.8,
        truck_capacity=136.08, launch_time=0.0, recovery_time=0.0, service_time=0.0,
        e_drone=5e-4, b=0.05, e_truck=0.35, c_drone=0.15, c_truck=1.3, c_customer=0.0063,
    )
    base.update(kw)
    return FleetParams(**base)


def _inst(coords, *, profile=None) -> Instance:
    n = len(coords)
    nodes = tuple(
        Node(idx=i, kind="depot" if i == 0 else "customer", lat=0, lon=0,
             x=float(x), y=float(y))
        for i, (x, y) in enumerate(coords)
    )
    d = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            d[i, j] = math.dist(coords[i], coords[j])
    base = BaseProblem(
        name="toy", city="toy", nodes=nodes,
        truck_dist_m=d, truck_time_s=d / 10.0,
        parcel_kg=tuple(0.0 for _ in range(n)),
    )
    return Instance(
        set_id=0, base=base,
        f=np.array([0.0] + [10.0] * (n - 1)),
        g=np.zeros(n),
        tw=tuple(TimeWindow(0.0, 100000.0) for _ in range(n - 1)),
        nfz=(), n_trucks=1, params=_params(), seed=0,
        truck_time_profile=profile,
    )


def test_线性插值_端点与中点():
    static = np.array([[0.0, 100.0], [100.0, 0.0]])
    profile = build_synthetic_profile(static, [1.0, 2.0, 1.5], slice_s=60.0)
    assert profile.travel_time(0, 1, 0.0) == pytest.approx(100.0)
    assert profile.travel_time(0, 1, 60.0) == pytest.approx(200.0)
    # 90 s 位于第 1、2 时段中点；tau2 = max(150, 200-60) = 150，故 (200+150)/2 = 175
    assert profile.travel_time(0, 1, 90.0) == pytest.approx(175.0)


def test_FIFO_晚出发不会早到():
    static = np.array([[0.0, 100.0], [100.0, 0.0]])
    # 最后一档从 200 掉到 100，FIFO 修复后应得到非减的到达曲线
    profile = build_synthetic_profile(static, [1.0, 2.0, 1.0], slice_s=60.0)
    arrivals = [profile.arrival_time(0, 1, t) for t in range(0, 181, 5)]
    assert all(b >= a - 1e-9 for a, b in zip(arrivals, arrivals[1:]))


def test_enforce_fifo_只夹平越界段():
    tau = np.array([[[100.0, 100.0, 100.0]]])
    fixed = enforce_fifo(tau, 60.0)
    assert fixed.tolist() == [[[100.0, 100.0, 100.0]]]
    tau2 = np.array([[[100.0, 200.0, 50.0]]])
    fixed2 = enforce_fifo(tau2, 60.0)
    assert fixed2[0, 0, 2] == pytest.approx(140.0)


def test_剖面落盘与读取(tmp_path):
    static = np.array([[0.0, 100.0], [100.0, 0.0]])
    profile = build_synthetic_profile(static, [1.0, 1.5], slice_s=900.0, label="t")
    path = profile.save(tmp_path / "p.json")
    got = TruckTimeProfile.load(path)
    assert got.label == "t"
    assert got.slice_s == 900.0
    np.testing.assert_allclose(got.times_s, profile.times_s)


def test_边速度到OD剖面():
    # 0 -> 1 长度 100 m；两个时段速度 10 / 5 m/s
    edges = [(0, 1, 100.0), (1, 0, 100.0)]
    speeds = np.array([[10.0, 5.0], [10.0, 5.0]])
    profile = build_profile_from_edge_speeds(
        2, [0, 1], edges, speeds, slice_s=60.0,
    )
    assert profile.travel_time(0, 1, 0.0) == pytest.approx(10.0)
    assert profile.travel_time(0, 1, 60.0) == pytest.approx(20.0)


def test_无剖面时静态回退且评估成本不变():
    inst = _inst([(0, 0), (1000, 0)])
    route = Route(truck=0, nodes=[0, 1, 0], sorties=[])
    sol = Solution([route])
    _, cost_static = evaluate(inst, sol)
    # 静态 100 s + 100 s，服务 0；成本 = 油费 + 司机工时
    assert inst.truck_time(0, 1, 0.0) == pytest.approx(100.0)
    assert cost_static > 0

    cache = GeometryCache.of(inst)
    assert cache.truck_time(0, 1, 0.0) == pytest.approx(100.0)


def test_有剖面时评估按出发时刻变慢():
    inst = _inst([(0, 0), (1000, 0)])
    static = inst.base.truck_time_s
    profile = build_synthetic_profile(static, [3.0, 3.0], slice_s=900.0)
    inst2 = _inst([(0, 0), (1000, 0)], profile=profile)
    route = Route(truck=0, nodes=[0, 1, 0], sorties=[])
    ev1, cost1 = evaluate(inst, Solution([route]))
    ev2, cost2 = evaluate(inst2, Solution([route]))
    assert ev1.routes[0].finish_time == pytest.approx(200.0)
    assert ev2.routes[0].finish_time == pytest.approx(600.0)
    assert cost2 > cost1


def test_换剖面后缓存重建():
    inst = _inst([(0, 0), (1000, 0)])
    c1 = GeometryCache.of(inst)
    profile = build_synthetic_profile(inst.base.truck_time_s, [2.0], slice_s=900.0)
    inst.truck_time_profile = profile
    c2 = GeometryCache.of(inst)
    assert c1 is not c2
    assert c2.truck_time(0, 1, 0.0) == pytest.approx(200.0)


def test_MILP_拒绝时变剖面():
    pytest.importorskip("gurobipy")
    from src.milp import solve_milp

    inst = _inst([(0, 0), (1000, 0)])
    inst.truck_time_profile = build_synthetic_profile(
        inst.base.truck_time_s, [1.5], slice_s=900.0
    )
    with pytest.raises(ValueError, match="时变交通"):
        solve_milp(inst, time_limit=1.0)


def test_合并时段_加权平均():
    values = np.array([[10.0, 100.0], [20.0, 200.0], [30.0, 300.0], [40.0, 400.0]])
    counts = np.ones_like(values)
    merged, mc = merge_slices(values, counts, 2)
    np.testing.assert_allclose(merged, [[15.0, 150.0], [35.0, 350.0]])
    np.testing.assert_allclose(mc, [[2.0, 2.0], [2.0, 2.0]])


def test_粒度选择_平稳序列可合并_突变序列不合并():
    stable = np.tile(np.array([10.0, 20.0]), (8, 1))
    c = np.ones_like(stable)
    factor, stats = choose_merge_factor(stable, c, max_factor=4, tolerance=0.10)
    assert factor == 4
    assert stats[4]["p90"] == pytest.approx(0.0)

    jump = np.array([[10.0], [10.0], [10.0], [40.0], [40.0], [40.0], [10.0], [10.0]])
    factor2, stats2 = choose_merge_factor(jump, np.ones_like(jump), max_factor=4, tolerance=0.10)
    # 3 段一组刚好把 10/40/10 分开，不产生混合误差；4 段一组会混合，故不选 4
    assert factor2 == 3
    assert stats2[4]["p90"] > 0.10


def test_GCJ02_逆变换可回环():
    from src.amap import gcj02_to_wgs84, wgs84_to_gcj02

    lon, lat = 113.357338, 23.1309738
    back = gcj02_to_wgs84(*wgs84_to_gcj02(lon, lat))
    assert back[0] == pytest.approx(lon, abs=1e-6)
    assert back[1] == pytest.approx(lat, abs=1e-6)


def test_高德路径规划发送前转_GCJ02(monkeypatch):
    """`driving_route` 收 WGS-84，发请求前必须转 GCJ-02。

    漏转会让每个查询点整体偏约 600 m（2026-12-07 实测 48 个端点平均偏 628 m）
    → 返回的 polyline 落在别的街上，边匹配随之全错。这是采集链路的致命 bug，
    当时靠"高德路径端点与算例节点偏移"才发现，故留回归测试。
    """
    import json as _json
    import urllib.parse

    from src import amap

    seen = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, *a):
            return _json.dumps(
                {"status": "1", "route": {"paths": [{"distance": "1", "duration": "1", "steps": []}]}}
            ).encode()

    def _fake(url, timeout=0):
        seen["url"] = url
        return _Resp()

    monkeypatch.setattr(amap.urllib.request, "urlopen", _fake)
    amap.driving_route((113.357338, 23.1309738), (113.36, 23.135), key="dummy")

    q = urllib.parse.parse_qs(urllib.parse.urlparse(seen["url"]).query)
    lon, lat = map(float, q["origin"][0].split(","))
    assert (lon, lat) == pytest.approx(amap.wgs84_to_gcj02(113.357338, 23.1309738), abs=1e-5)
    assert abs(lon - 113.357338) > 1e-3  # 确实平移了，而不是原样发出
