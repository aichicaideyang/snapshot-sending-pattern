"""Check every member's refreshes against frozen script 83 groups, without a queue leader."""

import argparse
import csv
import importlib
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import numpy as np


SCAN = importlib.import_module("83_shanghai_head_scan")
MS, PERIOD, SECOND = SCAN.MS, SCAN.PERIOD, SCAN.SECOND
stamp, join = SCAN.stamp, SCAN.join
EMPTY = SCAN.EMPTY


def read_rosters(source, feeds):
    """Use the complete training membership, never the list seen in a validation round."""
    groups, assigned = {}, {}
    with (source / "groups.csv").open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            g = int(row["group_id"])
            members = tuple(map(int, row["template"].split("|")))
            seed = int(row["seed"])
            if (g in groups or seed not in members or len(members) < 2
                    or len(members) != int(row["size"]) or len(set(members)) != len(members)
                    or any(s in assigned for s in members)):
                raise ValueError(f"{source}: inconsistent group {g}")
            # 83 writes a first-seen fallback if no complete training order was observed.
            groups[g] = (members, seed, int(row["template_hits"]) > 0)
            assigned.update(dict.fromkeys(members, g))
            for part, feed in feeds.items():
                if (feed.expected != int(row[part + "_expected"])
                        or len(feed.tracks.get(seed, EMPTY)) != int(row[part + "_events"])):
                    raise ValueError(f"{source}: check CSV, session and --tol-ms for group {g}")
    if not groups:
        raise ValueError(f"No groups in {source}")
    # Where available, also check all individual event counts, including non-leaders.
    path = source / "by_stock.csv"
    if path.is_file():
        with path.open(newline="", encoding="utf-8-sig") as f:
            seen = set()
            for row in csv.DictReader(f):
                s = int(row["stock_id"])
                if s in seen or int(row["group_id"] or 0) != assigned.get(s, 0):
                    raise ValueError(f"{source}: inconsistent stock {s}")
                seen.add(s)
                for part, feed in feeds.items():
                    if int(row[part + "_events"]) != len(feed.tracks.get(s, EMPTY)):
                        raise ValueError(f"{source}: {part} candidate count differs for {s}")
            if seen != set().union(*(feed.tracks for feed in feeds.values())):
                raise ValueError(f"{source}: different stock universe from input")
    return groups


class Index:
    """Preserve market-wide arrival ranks, even for records from other native times."""

    def __init__(self, feed):
        self.feed = feed
        order = feed.by_time[np.argsort(feed.stock[feed.by_time], kind="stable")]
        ids, first = np.unique(feed.stock[order], return_index=True)
        self.raw = dict(zip(map(int, ids), np.split(order, first[1:])))
        self.rank = np.cumsum(feed.full, dtype=np.int64)

    def group_rows(self, members):
        rows = np.concatenate([self.raw.get(s, EMPTY) for s in members])
        return rows[np.argsort(self.feed.time[rows], kind="stable")]


def always_together(tracks, span):
    """All stocks must have the same nonzero count and match at every ordinal."""
    if not len(tracks[0]) or any(len(t) != len(tracks[0]) for t in tracks):
        return False
    return bool(np.all(np.ptp(np.stack(tracks), axis=0) <= span))


def majority_windows(times, size, span):
    """Return disjoint [i,j) slices and the mask of ALL leftover candidates.

    83 separates two full candidates for a stock by at least 15s. With spans
    <=1s, each row contributes a distinct stock. Any all-member match is
    necessarily a strict majority and cannot conflict with another full match.
    """
    outside = np.ones(len(times), dtype=bool)
    if len(times) < size // 2 + 1:
        return [], outside
    starts = np.flatnonzero(np.r_[True, times[1:] != times[:-1]])
    ends = np.searchsorted(times, times[starts] + span, side="right")
    candidates = [(i, j) for i, j in zip(starts, ends) if 2 * (j - i) > size]
    candidates.sort(key=lambda p: (p[0] - p[1], times[p[1] - 1] - times[p[0]], p[0]))
    windows = []
    for i, j in candidates:
        if outside[i:j].all():
            windows.append((i, j))
            outside[i:j] = False
    return sorted(windows), outside


def raw_window(feed, rows, times, low, high, span):
    """Freeze one interval by coverage alone, then return all its group rows in arrival order.

    Checking each missing stock independently on either side can silently double
    the allowed spread. Every admissible window starts between high-span and low.
    """
    a, b = np.searchsorted(times, [high - span, low + span + 1])
    around = times[a:b]
    stocks = feed.stock[rows[a:b]]
    best, coverage = EMPTY, 0
    for start in np.unique(around[around <= low]):
        i, j = np.searchsorted(around, [start, start + span + 1])
        n = len(set(stocks[i:j].tolist()))
        if n > coverage:
            best, coverage = rows[a + i:a + j], n
    return np.sort(best)


def order_status(members, sequence, known):
    """An earlier duplicate may be an ordinary update. Flag matches that need to skip one."""
    first = tuple(dict.fromkeys(sequence))
    if len(first) != len(members):  # raw_window contains only group members
        return "missing"
    if not known:
        return "no_reference"
    if first == members:
        return "first_match"
    remaining = iter(sequence)
    return "later_match" if all(s in remaining for s in members) else "mismatch"


def nearest_row(feed, rows, target):
    if not len(rows):
        return None
    times = feed.time[rows]
    i = np.searchsorted(times, target)
    if i == len(rows) or (i and target - times[i - 1] <= times[i] - target):
        i -= 1
    return rows[i]


def exception(index, writers, group, part, kind, time, stock, candidate=None):
    feed = index.feed
    rows = index.raw.get(stock, EMPTY)
    raw = nearest_row(feed, rows, time)
    if candidate is None:
        candidate = nearest_row(feed, rows[feed.full[rows]], time)

    def fields(row):
        if row is None:
            return ["", "", ""]
        return [stamp(feed.time[row]), (feed.time[row] - time) / MS, feed.source[row]]

    writers["exceptions"].writerow([group, part, kind, stamp(time), stock, *fields(raw),
                                    *fields(candidate)])


def check_group(index, group, members, seed, part, span, writers, order_known=True):
    feed = index.feed
    rows = index.group_rows(members)
    times = feed.time[rows]
    full = rows[feed.full[rows]]
    t = feed.time[full]
    windows, outside = majority_windows(t, len(members), span)
    roster = set(members)
    off = Counter(feed.stock[full[outside]].tolist())
    missed, absent = Counter(), Counter()
    counts = dict(expected=feed.expected, candidates=len(full), outside=int(outside.sum()),
                  rounds=len(windows), full=0, raw_all=0, missed=0, raw_only=0, absent=0,
                  seed_missing=0, full_adjacent=0, raw_adjacent=0, bad_gaps=0,
                  order_known=int(order_known), raw_ordered=0, later_match=0, mismatch=0,
                  no_reference=0)
    for pos in full[outside]:
        exception(index, writers, group, part, "outside", feed.time[pos], int(feed.stock[pos]), pos)

    anchors = []
    for i, j in windows:
        selected = np.sort(full[i:j])  # row numbers are ordered by clock, not time
        ordered = feed.stock[selected].tolist()
        low, high = t[i], t[j - 1]
        anchor = t[(i + j - 1) // 2]
        gap = anchor - anchors[-1] if anchors else None
        anchors.append(anchor)
        if gap is not None and abs(gap - PERIOD) > feed.tol:
            counts["bad_gaps"] += 1
        missing = roster.difference(ordered)
        if len(ordered) + len(missing) != len(members):
            raise ValueError("Repeated stock in one full-candidate window")
        # Both tests use the very same rows, including non-candidates and repeated stocks.
        raw_rows = raw_window(feed, rows, times, low, high, span)
        sequence = feed.stock[raw_rows].tolist()
        raw_missing = roster.difference(sequence)
        status = order_status(members, sequence, order_known)
        same_order = status in ("first_match", "later_match")
        counts["raw_ordered"] += int(same_order)
        if status in ("later_match", "mismatch", "no_reference"):
            counts[status] += 1
        if status in ("later_match", "mismatch"):
            writers["order_issues"].writerow([
                group, part, stamp(anchor), status, join(members), join(sequence),
                join(feed.source[raw_rows]), join(stamp(x) for x in feed.time[raw_rows])])
        counts["full"] += int(not missing)
        counts["raw_all"] += int(not raw_missing)
        counts["missed"] += len(missing)
        counts["absent"] += len(raw_missing)
        counts["raw_only"] += len(missing - raw_missing)
        counts["seed_missing"] += int(seed in missing)
        missed.update(missing)
        absent.update(raw_missing)
        for stock in sorted(missing):
            kind = "absent" if stock in raw_missing else "raw_only"
            exception(index, writers, group, part, kind, anchor, stock)

        first, last = selected[0], selected[-1]
        between = last - first + 1 - len(selected)
        other_full = index.rank[last] - index.rank[first] + 1 - len(selected)
        if not missing:
            counts["full_adjacent"] += int(other_full == 0)
            counts["raw_adjacent"] += int(between == 0)
        # Save row identity when a stock occurs twice. A stock ID alone cannot
        # identify which arrival won the independent, per-stock time vote.
        repeated = len(sequence) > len(roster) - len(raw_missing)
        writers["rounds"].writerow([
            group, part, stamp(anchor), "" if gap is None else gap / SECOND,
            stamp(low), stamp(high), (high - low) / MS, len(ordered), len(members),
            int(not missing), int(not raw_missing), join(sorted(missing - raw_missing)),
            join(sorted(raw_missing)), int(seed in missing), between, other_full,
            feed.source[first], feed.source[last], join(ordered), join(sequence), status,
            int(same_order) if order_known else "",
            join(stamp(t0) for t0 in feed.time[raw_rows]) if repeated else "",
            join(feed.source[raw_rows]) if repeated else "",
            join(np.searchsorted(raw_rows, selected) + 1) if repeated else ""])

    # Keep synchrony distinct from cadence: a common skipped cycle need not
    # break synchrony, but must never count towards uninterrupted coverage.
    sync = always_together([feed.tracks.get(s, EMPTY) for s in members], span)
    if sync != (bool(windows) and not counts["outside"] and not counts["missed"]):
        raise ValueError(f"Sequence and window checks disagree for group {group} in {part}")
    complete = (bool(windows) and len(windows) == feed.expected and not counts["bad_gaps"]
                and anchors[0] - feed.start < PERIOD + feed.tol
                and feed.end - anchors[-1] <= PERIOD + feed.tol)
    counts.update(observed_sync=int(sync), complete=int(complete), paced_sync=int(sync and complete),
                  complete_all_full=int(complete and not counts["missed"]),
                  complete_all_raw=int(complete and not counts["absent"]),
                  complete_raw_ordered=int(complete and counts["raw_ordered"] == len(windows)),
                  always_adjacent=int(sync and counts["raw_adjacent"] == len(windows)))
    counts["complete_first_ordered"] = int(counts["complete_raw_ordered"] and not counts["later_match"])
    for s in members:
        n = len(feed.tracks.get(s, EMPTY))
        writers["by_stock"].writerow([group, part, s, n, n - off[s], off[s], missed[s],
                                      missed[s] - absent[s], absent[s]])
    return counts


HEADERS = {
    "rounds": ["group_id", "part", "time", "gap_s", "first_time", "last_time", "spread_ms",
               "selected", "size", "all_full", "all_raw", "raw_only", "absent", "seed_missing",
               "intervening_rows", "intervening_full", "first_csv_record", "last_csv_record", "arrival_order",
               "raw_arrival_order", "order_status", "all_raw_ordered",
               "raw_exchange_times", "raw_csv_records", "candidate_positions"],
    "order_issues": ["group_id", "part", "time", "order_status", "reference", "raw_arrival_order",
                     "csv_records", "exchange_times"],
    "exceptions": ["group_id", "part", "kind", "time", "stock_id", "nearest_raw", "raw_delta_ms",
                   "raw_record", "nearest_candidate", "candidate_delta_ms", "candidate_record"],
    "by_stock": ["group_id", "part", "stock_id", "candidates", "with_majority", "outside",
                 "missed", "raw_only", "absent"],
}


def report(groups, feeds, span, out):
    out.mkdir(parents=True, exist_ok=True)
    totals = {part: Counter() for part in feeds}
    day = Counter()
    results = []
    with ExitStack() as stack:
        writers = {}
        for name, fields in HEADERS.items():
            f = stack.enter_context((out / (name + ".csv")).open("w", newline=""))
            writers[name] = csv.writer(f)
            writers[name].writerow(fields)
        for g, (members, seed, known) in groups.items():
            checks = []
            for part, index in feeds.items():
                counts = check_group(index, g, members, seed, part, span, writers, known)
                totals[part].update(counts)
                checks.append(counts)
                results.append(dict(group_id=g, size=len(members), seed=seed, part=part, **counts))
            for k in ("observed_sync", "paced_sync", "always_adjacent", "complete_all_raw", "complete_raw_ordered"):
                passed = int(all(c[k] for c in checks))
                day[k] += passed
                for result in results[-len(checks):]:
                    result["both_" + k] = passed
    with (out / "by_group.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    a, b = totals["train"], totals["test"]
    n = len(groups)
    return [
        f"  极差≤{span // MS}ms  始终同步 建组段={a['observed_sync']}/{n}  "
        f"验证段={b['observed_sync']}/{n}  两段都同步={day['observed_sync']}/{n}  "
        f"两段同步且30秒完整={day['paced_sync']}/{n}  两段同步且每次连续到达={day['always_adjacent']}/{n}",
        f"    验证段 多数时点={b['rounds']}/{b['expected']}  全量候选到齐={b['full']}/{b['rounds']}  "
        f"原始快照到齐={b['raw_all']}/{b['rounds']}  参考股候选缺席={b['seed_missing']}轮  "
        f"未跟随多数的候选={b['outside']}/{b['candidates']}",
        f"    验证段 缺候选={b['missed']}股次（仅原始有={b['raw_only']}  原始也缺={b['absent']}）  "
        f"全量到齐时 仅看全量连续={b['full_adjacent']}/{b['full']}  全记录连续={b['raw_adjacent']}/{b['full']}",
        f"    验证段 30秒轮次完整={b['complete']}/{n}组  其中每轮全量候选到齐={b['complete_all_full']}组  "
        f"每轮原始快照到齐={b['complete_all_raw']}组（此行忽略轮外候选）",
        f"    验证段 同一批{b['rounds']}轮  到齐={b['raw_all']}  到齐且同序={b['raw_ordered']}"
        f"（其中需跳过同股早到记录={b['later_match']}）  到齐但乱序={b['mismatch']}  到齐无参考={b['no_reference']}",
        f"    验证段 有参考顺序={b['order_known']}/{n}组  轮次完整且每轮到齐={b['complete_all_raw']}组  "
        f"轮次完整且每轮到齐同序={b['complete_raw_ordered']}组（只取首次出现={b['complete_first_ordered']}组）",
    ]


def run(path, source, out, spans=(0, 20), session="continuous", order="auto",
        tol_ms=2000, chunk_size=200000):
    if (not spans or not all(0 <= x <= 1000 for x in spans)
            or not 0 <= tol_ms < 3000 or chunk_size < 1):
        raise ValueError("Use spans 0..1000ms, tolerance 0..2999ms and a positive chunk size")
    variants = [source] if (source / "groups.csv").is_file() else [
        source / name for name in ("20ms", "0ms") if (source / name / "groups.csv").is_file()]
    if not variants:
        raise ValueError(f"Missing script 83 groups.csv under {source}")
    if out.resolve() in {p.resolve() for p in [source, source.parent, *variants]}:
        raise ValueError("Choose a separate output directory")
    data, ordering = SCAN.read_feed(path, session, order, chunk_size)
    bounds = SCAN.intervals(data.ns.to_numpy())
    feeds = {part: SCAN.Feed(data, limits, tol_ms * MS)
             for part, limits in zip(("train", "test"), bounds)}
    if not all(len(feed.stock) for feed in feeds.values()):
        raise ValueError("Need data in both segments used by 83")
    del data
    rosters = {v.name: read_rosters(v, feeds) for v in variants}
    indices = {part: Index(feed) for part, feed in feeds.items()}
    lines = [f"到达顺序={ordering}  建组段={stamp(bounds[0][0])[:8]}～{stamp(bounds[0][1])[:8]}  "
             f"验证段={stamp(bounds[1][0])[:8]}～{stamp(bounds[1][1])[:8]}  30秒容差=±{tol_ms}ms"]
    for label, groups in rosters.items():
        stocks = sum(len(m) for m, _, _ in groups.values())
        lines.append(f"83的{label}名单  固定{len(groups)}组  {stocks}股")
        for span in dict.fromkeys(spans):
            lines.extend(report(groups, indices, span * MS, out / label / f"span_{span}ms"))
    text = "\n".join(lines) + "\n"
    (out / "diagnosis.txt").write_text(text, encoding="utf-8")
    print(text, end="")
    print(f"Saved to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=Path("../data/3.csv"))
    parser.add_argument("--source", type=Path, help="Script 83 results root or a single roster folder")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--span-ms", type=int, nargs="+", default=[0, 20],
                        help="Maximum time difference between earliest and latest group members")
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument("--order", choices=("auto", "clock", "file"), default="auto")
    parser.add_argument("--tol-ms", type=int, default=2000, help="Same 30s tolerance used by script 83")
    parser.add_argument("--chunk-size", type=int, default=200000)
    args = parser.parse_args()
    source = args.source or Path("results/83_shanghai_head_scan") / args.path.stem / args.session
    out = args.out or Path("results/85_shanghai_group_sync") / args.path.stem / args.session
    try:
        run(args.path, source, out, args.span_ms, args.session, args.order, args.tol_ms, args.chunk_size)
    except (KeyError, ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
