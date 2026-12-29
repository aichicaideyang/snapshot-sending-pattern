"""Audit script 78's phase forecasts and exact group membership from its saved CSVs."""

import argparse
import csv
import importlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


BASE = importlib.import_module("73_shanghai_snapshot_trigger")
S = BASE.SECOND
P = 30 * S
AM, PM = BASE.SESSIONS.values()
N, M = (AM[1] - AM[0]) // P, (PM[1] - PM[0]) // P
K = 10  # five minutes at either end of each session
TOLS = (0, S, 3 * S // 2, 2 * S)
DEFAULT = Path("results/78_shanghai_refresh_groups/3/continuous")


def wrap(x):
    return (x + P // 2) % P - P // 2


def center(values):
    """Median after unwrapping around the circular mean. Each observation has one vote."""
    if not len(values):
        return None
    z = np.exp(2j * np.pi * values / P).mean()
    if abs(z) < 1e-10:
        return None
    origin = round(np.angle(z) * P / (2 * np.pi))
    return int(origin + np.median(wrap(values - origin))) % P


def edge(times):
    valid = times[times >= 0]
    return center(valid) if len(valid) >= K // 2 else None


def at_times(events, phase, first=0):
    """Independent count using closed lookup intervals, not script 78's nearest slot."""
    times = np.asarray(events, dtype=np.int64)
    expected = PM[0] + np.arange(first, M) * P + phase
    # No matching a calibration observation to the validation period.
    times = times[times >= PM[0] + first * P]
    return np.array([np.count_nonzero(np.searchsorted(times, expected + tol, side="right")
                                     > np.searchsorted(times, expected - tol)) for tol in TOLS])


def read(source):
    with (source / "by_stock.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    ids = {r["stock_id"]: i for i, r in enumerate(rows)}
    if not rows or len(ids) != len(rows):
        raise ValueError("Expected a nonempty script 78 by_stock.csv with unique stock IDs")
    if any(sum(int(r[k]) for k in ("test_single", "test_missing", "test_multiple")) != M
           for r in rows):
        raise ValueError("Expected 234 PM cycles from a full-day script 78 run")
    groups = np.array([int(r["group_id"] or 0) for r in rows])
    sizes = Counter(groups)
    review = {g: dict(group_id=g, size=size, times=0, same=0, extra_group=0, extra_unassigned=0,
                      raw_only=0, incomplete=0) for g, size in sorted(sizes.items()) if g and size > 1}
    # -1 denotes a missing candidate, -2 more than one distinct time for that stock.
    grid = np.full((len(rows), N + M), -1, dtype=np.int64)
    test = [[] for _ in rows]
    train_n = np.zeros(len(rows), dtype=int)
    prev = -1
    with (source / "by_time.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            t = BASE.parse_ns(r["time"])
            if t <= prev:
                raise ValueError("by_time.csv must contain one row per increasing timestamp")
            prev = t
            members = [ids[s] for s in r["candidate_members"].split("|")]
            if r["part"] == "train" and AM[0] <= t < AM[1]:
                col = (t - AM[0]) // P
                train_n[members] += 1
            elif r["part"] == "test" and PM[0] <= t < PM[1]:
                col = N + (t - PM[0]) // P
                for i in members:
                    test[i].append(t)
                marked = Counter(groups[members])
                raw = Counter(groups[ids[s]] for s in r["raw_members"].split("|"))
                for g, n in marked.items():
                    if g not in review:
                        continue
                    if n < sizes[g]:
                        reason = "raw_only" if raw[g] == sizes[g] else "incomplete"
                    elif n == len(members):
                        reason = "same"
                    elif any(other and other != g for other in marked):
                        reason = "extra_group"
                    else:
                        reason = "extra_unassigned"
                    review[g]["times"] += 1
                    review[g][reason] += 1
            else:
                raise ValueError("Use the full-day continuous output from script 78")
            grid[members, col] = np.where(grid[members, col] == -1, t % P, -2)
    for i, r in enumerate(rows):
        if train_n[i] != int(r["train_events"]) or len(test[i]) != int(r["test_events"]):
            raise ValueError("by_stock.csv and by_time.csv disagree on event counts")
    return rows, groups, grid, test, list(review.values())


def pair_counts(groups, grid):
    """Compare exact matches among pairs with one candidate each in the same PM cycle."""
    _, names, counts = np.unique(groups, return_inverse=True, return_counts=True)
    keep = (groups > 0) & (counts[names] > 1)
    stock, cycle = np.nonzero((grid >= 0) & keep[:, None])
    phase = grid[stock, cycle]
    group_cycle = names[stock] * M + cycle

    def pairs(keys):
        multiplicity = np.unique(keys, return_counts=True)[1].astype(np.int64)
        return int((multiplicity * (multiplicity - 1) // 2).sum())

    within, possible = pairs(group_cycle * P + phase), pairs(group_cycle)
    return dict(within=within, possible=possible, expected=pairs(groups[keep]) * M,
                between=pairs(cycle * P + phase) - within, other=pairs(cycle) - possible)


def phases(rows, grid, test):
    """Fit shifts from the first K PM cycles only. Never reassign the AM groups."""
    original = np.zeros(len(TOLS), dtype=int)
    predicted = np.zeros((3, len(TOLS)), dtype=int)
    known, mismatch = 0, 0
    offsets = [[], [], []]
    calibration = {}
    stocks = []
    for i, (row, values, events) in enumerate(zip(rows, grid, test)):
        edges = [edge(x) for x in (values[:K], values[N-K:N], values[N:N+K], values[-K:])]
        info = dict(stock_id=row["stock_id"], group_id=row["group_id"])
        for j, name in enumerate(("am_drift_s", "lunch_shift_s", "pm_drift_s")):
            x, y = edges[j:j + 2]
            info[name] = None
            if x is not None and y is not None:
                delta = wrap(y - x)
                offsets[j].append(delta)
                info[name] = delta / S
        stocks.append(info)
        if not row["phase_ns"]:
            continue
        known += 1
        phase = int(row["phase_ns"])
        hits = at_times(events, phase)
        old = [int(row[f"fixed_{tol // 1_000_000}ms"]) for tol in TOLS]
        mismatch += int(hits.tolist() != old)
        original += hits
        if edges[2] is not None:
            calibration[i] = wrap(edges[2] - phase)
            info["calibration_s"] = calibration[i] / S
    common = center(np.array(list(calibration.values()), dtype=np.int64))
    if common is not None:
        common = wrap(common)
    for i, shift in calibration.items():
        phase = int(rows[i]["phase_ns"])
        for j, (name, delta) in enumerate(zip(("am", "common", "stock"), (0, common, shift))):
            if delta is not None:
                hits = at_times(test[i], (phase + delta) % P, K)
                predicted[j] += hits
                stocks[i][name + "_within_2s"] = hits[-1]
    lines = ["1 上午时点预测下午  精确/±1/±1.5/±2s命中数="
             + "/".join(map(str, original)) + f"  分母={known * M}  与78不符股票={mismatch}"]
    for name, deltas in zip(("上午首尾", "午间前后", "下午首尾"), offsets):
        values = np.asarray(deltas, dtype=np.int64)
        c = center(values)
        if c is None:
            lines.append(f"{name}  无可估计的共同偏移")
        else:
            near = int((abs(wrap(values - c)) <= S).sum())
            lines.append(f"{name}  中心偏移={wrap(c) / S:+.3f}s  偏移落在中心±1s={BASE.ratio(near, len(values))}")
    if calibration:
        denominator = len(calibration) * (M - K)
        offset = "n/a" if common is None else f"{common / S:+.3f}s"
        lines.append(f"2 13:00–13:05 校准  统一偏移={offset}  股票={len(calibration)}")
        for j, tol in enumerate(TOLS[1:], 1):
            rates = "/".join("n/a" if i == 1 and common is None else f"{n / denominator:.2%}"
                             for i, n in enumerate(predicted[:, j]))
            lines.append(f"13:05后 ±{tol / S:g}s  上午原值/统一平移/逐股校准={rates}  分母={denominator}")
    else:
        lines.append("2 无法估计统一偏移，跳过校准比较。")
    return pd.DataFrame(stocks), lines


def run(source, out):
    if out.resolve() == source.resolve():
        raise ValueError("Choose a different directory to preserve the script 78 files")
    rows, groups, grid, test, reviews = read(source)
    stocks, lines = phases(rows, grid, test)
    p = pair_counts(groups, grid[:, N:])
    lines.append(f"3 同轮各有一个候选  组内股票对同刻={BASE.ratio(p['within'], p['possible'])}  "
                 f"跨组={BASE.ratio(p['between'], p['other'])}  "
                 f"组内可比覆盖={BASE.ratio(p['possible'], p['expected'])}")
    columns = ["group_id", "size", "times", "same", "extra_group", "extra_unassigned",
               "raw_only", "incomplete"]
    table = pd.DataFrame(reviews, columns=columns)
    totals = table.sum()
    full = totals.same + totals.extra_group + totals.extra_unassigned
    lines.extend([
        f"4 多股组时刻  原成员候选到齐={BASE.ratio(full, totals.times)}  "
        f"原成员原始快照到齐={BASE.ratio(full + totals.raw_only, totals.times)}",
        f"完全相同={totals.same}  齐且另有其他组={totals.extra_group}  齐且只多未分股={totals.extra_unassigned}  "
        f"仅原始快照齐={totals.raw_only}  原始也不齐={totals.incomplete}",
    ])
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "by_group.csv", index=False)
    stocks.to_csv(out / "by_stock.csv", index=False)
    report = "\n".join(lines) + "\n"
    (out / "diagnosis.txt").write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"Saved to {out}")
    return stocks, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=DEFAULT,
                        help="The full-day continuous results directory from script 78")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or Path("results/79_shanghai_refresh_check") / args.source.parent.name
    try:
        run(args.source, out)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
