"""修复 `base_*_amap.json` 的矩阵方向错误（一次性数据修补，可重入）。

背景
----
`src/amap.py` 的 `distance_matrix` 早期把「起点 i → 终点 j」的结果写进了
`dist[j, i]`，与 OSM 侧 `_matrices` 返回的 `dist[from][to]` 约定相反。
结果是 4 个 `_amap` 变体的卡车矩阵整体被转置：在含单行线的路网上，
这等于在解一个镜像问题（距离与时间都错）。

本脚本把已落盘的 4 个文件按转置修正（**不重新请求高德**，保留原快照时刻），
并在 `meta` 里打标，避免重复转置。

用法
----
    python -m scripts.fix_amap_matrix_orientation            # 就地修复
    python -m scripts.fix_amap_matrix_orientation --dry-run   # 只看差异
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TIANHE = ROOT / "data" / "tianhe"
BACKUP = ROOT / ".tmp" / "backup_amap_before_fix"
TAG = "from_to"


def fix_one(path: Path, *, dry_run: bool) -> str:
    data = json.loads(path.read_text(encoding="utf-8"))
    meta = data.get("meta") or {}
    if meta.get("matrix_orientation") == TAG:
        return "已修复，跳过"

    dist = np.array(data["truck"]["dist_m"], dtype=float)
    tim = np.array(data["truck"]["time_s"], dtype=float)
    if dist.shape[0] != dist.shape[1]:
        return f"形状异常 {dist.shape}，跳过"

    n = len(dist)
    asym_before = np.abs(dist - dist.T)[dist > 0]
    dist_t, tim_t = dist.T.copy(), tim.T.copy()
    np.fill_diagonal(dist_t, 0.0)
    np.fill_diagonal(tim_t, 0.0)
    changed = int((np.abs(dist_t - dist) > 1e-9).sum())

    msg = (f"{path.name}: n={n} 改动元素 {changed}/{n * n} "
           f"不对称度中位 {np.median(asym_before):.3f}")
    if dry_run:
        return msg + "（dry-run，未写盘）"

    BACKUP.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, BACKUP / path.name)

    data["truck"]["dist_m"] = dist_t.tolist()
    data["truck"]["time_s"] = tim_t.tolist()
    meta["matrix_orientation"] = TAG
    meta["orientation_fixed_at"] = "2026-12-07"
    meta["orientation_note"] = "原文件为 [dest][origin]，已转置为 [origin][dest]"
    data["meta"] = meta
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return msg + f" → 已写回（备份 {BACKUP.name}/）"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    files = sorted(TIANHE.glob("base_*_amap.json"))
    if not files:
        raise SystemExit("没找到 base_*_amap.json")
    for p in files:
        print(fix_one(p, dry_run=args.dry_run))


if __name__ == "__main__":
    main()
