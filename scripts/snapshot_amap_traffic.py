"""高德交通快照采集：按固定 OD 清单、固定时段，把“当前路况”逐条落盘。

高德没有历史路况回放，`/v4/etd/driving` 又要企业权限；所以“典型日”只能
**从今天起，在真实时段反复采样**。本脚本只做采集，不做聚合。

数据落盘：
    data/tianhe/traffic_raw/<base>/<YYYY-MM-DD>.jsonl

每行一条 OD 快照（含 step 的 distance/duration/polyline/tmcs），可断点续跑：
同一 `(date, slot, i, j)` 已存在就跳过。

用法：
    # 采当前时段一次（cron / 任务计划程序调用这个）
    python -m scripts.snapshot_amap_traffic --base set01 --once

    # 本地连续跑 7 天（需保持机器不休眠）
    python -m scripts.snapshot_amap_traffic --base set01 --loop --days 7
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta
from pathlib import Path

from src.amap import driving_route
from src.env import get
from src.io import PROJECT_ROOT

RAW = PROJECT_ROOT / "data" / "tianhe" / "traffic_raw"
TIANHE = PROJECT_ROOT / "data" / "tianhe"


def _slot_of(now: datetime, start_hour: float, interval_min: float, hours: float) -> int | None:
    start = now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(hours=start_hour)
    minutes = (now - start).total_seconds() / 60.0
    if minutes < 0 or minutes >= hours * 60.0:
        return None
    return int(minutes // interval_min)


def _slot_start(day: datetime, slot: int, start_hour: float, interval_min: float) -> datetime:
    return day.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(
        hours=start_hour, minutes=slot * interval_min
    )


def _load_done(path: Path) -> set[tuple[int, int, int]]:
    """当日文件里已采过的 `(slot, i, j)`。

    键必须带 slot：否则 slot 0 采满后整天的 OD 都被判为“已完成”，
    后续 31 段会全部跳过（曾导致每天只有 24 条而不是 768 条）。
    """
    done: set[tuple[int, int, int]] = set()
    if not path.is_file():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
            done.add((int(rec.get("slot", -1)), int(rec["i"]), int(rec["j"])))
        except Exception:
            continue
    return done


def _read_od(path: Path) -> tuple[dict, list[tuple[int, int]], dict[int, tuple[float, float]]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    od = [(int(i), int(j)) for i, j in raw["od"]]
    nodes = {int(n["id"]): (float(n["lon"]), float(n["lat"])) for n in raw["nodes"]}
    return raw, od, nodes


def sample_once(base: str, od_path: Path, *, start_hour: float, interval_min: float,
                hours: float, max_od: int, pause: float, dry_run: bool = False) -> int:
    now = datetime.now()
    slot = _slot_of(now, start_hour, interval_min, hours)
    if slot is None:
        print(f"{now:%H:%M} 不在采样窗口（start={start_hour:g}:00）")
        return 0
    raw, od, nodes = _read_od(od_path)
    out_dir = RAW / base
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{now:%Y-%m-%d}.jsonl"
    done = _load_done(out_path)
    key = get("AMAP_KEY")
    if not key:
        raise SystemExit("缺少 AMAP_KEY，请先配置 .env")

    picked = [(i, j) for i, j in od if (slot, i, j) not in done][:max_od]
    print(f"{now:%Y-%m-%d %H:%M} slot={slot} | 待采 {len(picked)} / 总 {len(od)} | {out_path.name}")
    if dry_run:
        print("dry-run：不请求高德")
        return 0

    ok = 0
    for i, j in picked:
        o, d = nodes[i], nodes[j]
        try:
            path = driving_route(o, d, key=key)
            steps = [
                {
                    "distance": float(s.get("distance", 0.0)),
                    "duration": float(s.get("duration", 0.0)),
                    "polyline": s.get("polyline", ""),
                    "tmcs": [x.get("status", "未知") for x in (s.get("tmcs") or [])],
                }
                for s in (path.get("steps") or [])
            ]
            rec = {
                "ts": now.isoformat(timespec="seconds"),
                "date": now.strftime("%Y-%m-%d"),
                "slot": slot,
                "i": i, "j": j,
                "distance": float(path.get("distance", 0.0)),
                "duration": float(path.get("duration", 0.0)),
                "steps": steps,
            }
            with out_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            ok += 1
        except Exception as exc:
            print(f"  ({i},{j}) 失败：{type(exc).__name__}: {exc}")
        time.sleep(pause)
    print(f"  完成 {ok}/{len(picked)}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default="set01", help="天河底图名")
    ap.add_argument("--od-set", default="", help="OD 清单（默认 data/tianhe/od_set_<base>.json）")
    ap.add_argument("--start-hour", type=float, default=8.0,
                    help="采样窗口起点（默认 8:00，对齐配送班次 t=0）")
    ap.add_argument("--hours", type=float, default=12.0, help="窗口长度（默认 12 h：08:00–20:00）")
    ap.add_argument("--interval-min", type=float, default=15.0, help="时间粒度（默认 15 min）")
    ap.add_argument("--max-od", type=int, default=100000, help="单次最多采多少个 OD（调试用）")
    ap.add_argument("--pause", type=float, default=0.34, help="请求间隔秒（默认 0.34 ≈ 3 QPS）")
    ap.add_argument("--once", action="store_true", help="只采当前时段一次")
    ap.add_argument("--loop", action="store_true", help="连续运行，直到 --days 结束")
    ap.add_argument("--days", type=int, default=7, help="--loop 时采集多少天")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    od_path = Path(args.od_set) if args.od_set else TIANHE / f"od_set_{args.base}.json"
    if not od_path.is_absolute():
        od_path = PROJECT_ROOT / od_path
    if not od_path.is_file():
        raise SystemExit(f"OD 清单不存在：{od_path}；先跑 scripts.plan_traffic_sampling")

    if args.once or not args.loop:
        return 0 if sample_once(
            args.base, od_path, start_hour=args.start_hour, interval_min=args.interval_min,
            hours=args.hours, max_od=args.max_od, pause=args.pause, dry_run=args.dry_run,
        ) >= 0 else 1

    end = datetime.now() + timedelta(days=args.days)
    print(f"连续采集到 {end:%Y-%m-%d %H:%M}（{args.days} 天，{args.interval_min:g} min/段）")
    while datetime.now() < end:
        sample_once(
            args.base, od_path, start_hour=args.start_hour, interval_min=args.interval_min,
            hours=args.hours, max_od=args.max_od, pause=args.pause, dry_run=args.dry_run,
        )
        now = datetime.now()
        slot = _slot_of(now, args.start_hour, args.interval_min, args.hours)
        if slot is None:
            # 窗口外：睡到明天窗口起点
            tomorrow = (now + timedelta(days=1)).replace(
                hour=0, minute=0, second=0, microsecond=0
            ) + timedelta(hours=args.start_hour)
            wait = max(60.0, (tomorrow - now).total_seconds())
        else:
            nxt = _slot_start(now, slot + 1, args.start_hour, args.interval_min)
            wait = max(5.0, (nxt - now).total_seconds() + 1.0)
        print(f"  下次 {datetime.now() + timedelta(seconds=wait):%H:%M:%S}（睡 {wait/60:.1f} min）")
        time.sleep(wait)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
