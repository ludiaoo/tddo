"""`src.amap.distance_matrix` 的方向回归测试。

历史 bug（2026-12-07 修复）：查询方向是「起点 i → 终点 j」，但结果被写进
`dist[j, i]`，导致整张矩阵转置。在含单行线的路网上，这等于求解一个镜像问题，
而且与 OSM 侧 `_matrices` 的 `dist[from][to]` 约定不一致。

本测试用「方向敏感」的假响应锁住约定：`dist[i][j]` 必须是 i→j 的值。
"""

from __future__ import annotations

import pytest

from src import amap


@pytest.fixture()
def fake_api(monkeypatch):
    """把 WGS→GCJ 变成恒等，并让 `_query` 返回只依赖经度差的距离。"""
    monkeypatch.setattr(amap, "wgs84_to_gcj02", lambda lon, lat: (lon, lat))

    def fake_query(origins, dest, key, retries=3):
        # 距离 = (终点经度 − 起点经度) × 1e6 + 5000，时间固定 60 s。
        # 该函数对方向敏感：d(a→b) = −d(b→a) + 10000。
        return [((dest[0] - o[0]) * 1e6 + 5000.0, 60.0) for o in origins]

    monkeypatch.setattr(amap, "_query", fake_query)
    return fake_query


def test_矩阵方向是起点到终点(fake_api):
    pts = [(113.35, 23.13), (113.36, 23.13), (113.37, 23.14)]
    dist, tim = amap.distance_matrix(pts, key="test-key")

    # 0→1：经度差 +0.01 → +10000 + 5000
    assert dist[0, 1] == pytest.approx(15000.0)
    # 1→0：反向，必须是 −5000，而不是又拿到 15000
    assert dist[1, 0] == pytest.approx(-5000.0)
    assert tim[0, 1] == pytest.approx(60.0)
    # 对角线为 0（自身不作为起点查询）
    assert dist.diagonal().tolist() == [0.0, 0.0, 0.0]


def test_矩阵不对称_不是被转置两次(fake_api):
    pts = [(113.35, 23.13), (113.40, 23.13)]
    dist, _ = amap.distance_matrix(pts, key="test-key")
    # 若发生二次转置，这两个值会互换
    assert dist[0, 1] > 0
    assert dist[1, 0] < 0
