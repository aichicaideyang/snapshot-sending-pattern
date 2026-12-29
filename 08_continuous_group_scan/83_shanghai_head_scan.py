"""Walk Shanghai refresh queues from raw timestamps and replay the lists out of sample."""

import argparse
import csv
import importlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

BASE = importlib.import_module("73_shanghai_snapshot_trigger")
SECOND, STEP, stamp = BASE.SECOND, BASE.STEP, BASE.stamp
PERIOD = 10 * STEP
MS = 1_000_000
EMPTY = np.empty(0, dtype=np.int64)
NORMAL, WEAK, EXTRA, SPLIT, DOUBLE = range(5)
SIGNAL = ("3s", "unclear", "off_grid_or_sparse", "weaker_3s", "same_time_twice")


def read_feed(path, session, order, chunk_size):
    """Read no quote fields. Keep integer clocks exact, including above 2**53."""
    header = pd.read_csv(path, nrows=0).columns
    types = {"stock_id": "int64", "time": "string"}
    if not set(types).issubset(header):
        raise ValueError("Required columns: stock_id, time")
    if order != "file" and "clock" in header:
        types["clock"] = "int64"
    elif order == "clock":
        raise ValueError("--order clock requires a clock column")
    parts = []
    with pd.read_csv(path, usecols=list(types), dtype=types, chunksize=chunk_size) as reader:
        for frame in reader:
            index, distinct = pd.factorize(frame.pop("time"))
            if (index < 0).any():
                raise ValueError("Missing time")
            t = np.array([BASE.parse_ns(x) for x in distinct], dtype=np.int64)[index]
            frame["ns"] = t
            keep = np.zeros(len(t), dtype=bool)
            for name, (start, end) in BASE.SESSIONS.items():
                if session in ("continuous", name):
                    keep |= (start <= t) & (t < end)
            if keep.any():
                parts.append(frame[keep])
    if not parts:
        raise ValueError("No snapshots in selected sessions")
    data = pd.concat(parts)
    if "clock" in data:
        data.sort_values("clock", kind="stable", inplace=True)
    return data, "clock" if "clock" in data else "file"


def intervals(times):
    active = [(a, b) for a, b in BASE.SESSIONS.values() if ((times >= a) & (times < b)).any()]
    if len(active) == 2:
        return active
    a, b = active[0]
    mid = a + (b - a) // (2 * PERIOD) * PERIOD
    return [(a, mid), (mid, b)]


def nearest(sorted_times, targets):
    """Indices of nearest observations, preferring the earlier one on ties."""
    right = np.searchsorted(sorted_times, targets)
    left = np.maximum(right - 1, 0)
    right = np.minimum(right, len(sorted_times) - 1)
    return np.where(abs(sorted_times[right] - targets) < abs(sorted_times[left] - targets),
                    right, left)


def local_signal(t, repeated):
    """Compare both neighbors of a close doublet against the local ordinary cadence."""
    hits = np.zeros(len(t), dtype=np.int8)
    strength = np.zeros(len(t), dtype=np.int32)
    for step in (-4, -3, -2, -1, 1, 2, 3, 4):
        target = t + step * STEP
        error = abs(t[nearest(t, target)] - target)
        match = error <= 200 * MS
        hits += match
        # More matches matter most. Finer residuals distinguish similar milliseconds.
        strength += np.where(match, 2001 - error // MS, 0).astype(np.int32)
    signal = np.select([hits == 0, hits == 1], [EXTRA, WEAK], NORMAL).astype(np.int8)
    left = np.flatnonzero(np.diff(t) <= STEP // 2)
    right = left + 1
    # Two near-identical 3s fits are weak evidence. Let recurrence and other
    # stocks' independent breaks decide, instead of choosing by the last digit.
    equal = ((hits[left] == hits[right])
             & (abs(strength[left] - strength[right]) <= 20 * hits[left].astype(int)))
    signal[left[equal]] = signal[right[equal]] = WEAK
    better = np.where(strength[left] > strength[right], left, right)[~equal]
    worse = np.where(strength[left] > strength[right], right, left)[~equal]
    signal[better] = NORMAL
    signal[worse] = SPLIT
    signal[repeated] = DOUBLE
    return signal, hits


def choose_events(t, signal, votes, tol):
    """Score each stock independently of any proposed roster. Never round its times."""
    strong = signal >= EXTRA
    other = votes - strong.astype(int)
    support = strong | ((signal == WEAK) & (other > 0))
    if len(t) < 2 or not support.any():
        return np.zeros(len(t), dtype=bool), np.zeros(len(t), dtype=np.int16)
    anchors = t[support]
    bonus = np.zeros(len(t), dtype=np.int16)
    for delta in (-PERIOD, PERIOD):
        target = t + delta
        error = abs(anchors[nearest(anchors, target)] - target)
        bonus += np.select([error == 0, error <= min(200 * MS, tol), error <= tol],
                           [5, 4, 2], 0).astype(np.int16)
    # An ordinary row cannot start a 30s chain just because 30 is a multiple of 3.
    eligible = ((strong & ((bonus > 0) | (other > 0)))
                | ((signal == WEAK) & (bonus > 0) & (other > 0))
                | ((signal == NORMAL) & (bonus > 0) & (other >= 2)))
    corroboration = np.minimum(6, np.floor(np.log2(1 + other))).astype(np.int16)
    score = np.array([0, 2, 6, 9, 12])[signal] + 2 * corroboration + bonus
    score[~eligible] = 0
    selected = np.zeros(len(t), dtype=bool)
    # Sliding competition avoids splitting close candidates across fixed 30s buckets.
    # A tie stays unresolved. An isolated time after a missing round can restart.
    positions = np.flatnonzero(eligible)
    ts = t[positions]
    start = np.searchsorted(ts, ts - PERIOD // 2, "right")
    stop = np.searchsorted(ts, ts + PERIOD // 2)
    selected[positions[stop - start == 1]] = True
    for i in np.flatnonzero(stop - start > 1):
        nearby = positions[start[i]:stop[i]]
        best = nearby[score[nearby] >= score[positions[i]]]
        if len(best) == 1:
            selected[positions[i]] = True
    # At the open/close the local 3s neighborhood is truncated. A weak isolated
    # print less than one return away from a recurring chain can be a false extra.
    events = t[selected]
    confirmed = recurring_times(events, tol)
    if len(confirmed):
        distance = abs(t - confirmed[nearest(confirmed, t)])
        isolated = (distance > 0) & (distance < PERIOD - tol)
        selected[isolated & (signal <= EXTRA)] = False
    return selected, score


def recurring_times(events, tol):
    if len(events) < 2:
        return EMPTY
    links = abs(np.diff(events) - PERIOD) <= tol
    return events[np.r_[links, False] | np.r_[False, links]]


class Feed:
    """One discovery or validation segment. Row indices are in arrival order."""

    def __init__(self, data, bounds, tol):
        self.start, self.end = bounds
        self.expected = (self.end - self.start) // PERIOD
        self.tol = tol
        keep = (data.ns >= self.start) & (data.ns < self.end)
        self.stock = data.stock_id.to_numpy()[keep]
        self.time = data.ns.to_numpy()[keep]
        self.source = data.index.to_numpy()[keep] + 2  # record number, including the header
        self.by_time = np.argsort(self.time, kind="stable")
        self.sorted_time = self.time[self.by_time]
        self.signal = np.zeros(len(self.time), dtype=np.int8)
        self.hits = np.zeros(len(self.time), dtype=np.int8)
        self.score = np.zeros(len(self.time), dtype=np.int16)
        self.full = np.zeros(len(self.time), dtype=bool)
        self.alternate = np.zeros(len(self.time), dtype=np.int64)
        self.tracks = {}
        if len(self.time):
            self._infer()

    def _infer(self):
        # Work on distinct stock/time pairs. Only the first occurrence casts a vote.
        by_stock = self.by_time[np.argsort(self.stock[self.by_time], kind="stable")]
        ids, starts = np.unique(self.stock[by_stock], return_index=True)
        series = {}
        for stock, rows in zip(ids, np.split(by_stock, starts[1:])):
            t, first, counts = np.unique(self.time[rows], return_index=True, return_counts=True)
            series[int(stock)] = unique = rows[first]
            self.signal[unique], self.hits[unique] = local_signal(t, counts > 1)
            # Repeated observations are retained in all ordered raw lists.
            if len(first) < len(rows):
                self.signal[rows] = np.repeat(self.signal[unique], counts)

        _, instant = np.unique(self.time, return_inverse=True)
        voters = np.concatenate(list(series.values()))
        votes = np.bincount(instant[voters[self.signal[voters] >= EXTRA]],
                            minlength=instant.max() + 1)
        for stock, rows in series.items():
            t, signal = self.time[rows], self.signal[rows]
            chosen, self.score[rows] = choose_events(t, signal, votes[instant[rows]], self.tol)
            self.tracks[stock] = events = t[chosen]
            self.full[rows[chosen]] = True
            recurring = recurring_times(events, self.tol)
            if len(recurring):
                alternate = recurring[nearest(recurring, t)]
                # A row that competed for the full refresh stays unresolved unless
                # another event won and also recurs on this stock's own 30s track.
                remove = ((signal == NORMAL) & (self.hits[rows] >= 2) & ~chosen
                          & (abs(t - alternate) <= PERIOD // 2))
                self.alternate[rows[remove]] = alternate[remove]

    def rows(self, time, window=0):
        # The band is centered on the seed, never extended by a neighbor.
        i, j = np.searchsorted(self.sorted_time, [time - window, time + window + 1])
        rows = self.by_time[i:j]
        return np.sort(rows) if window else rows

    def lists(self, time, window=0):
        rows = self.rows(time, window)
        return (tuple(self.stock[rows].tolist()),
                tuple(self.stock[rows[self.alternate[rows] == 0]].tolist()))


def join(values):
    return "|".join(map(str, values))


def agreement(head, other, window):
    """Compare independent full events. Missing evidence and conflicts are separate."""
    if not len(head) or not len(other):
        return 0, 0
    match = nearest(other, head)
    error = abs(head - other[match])
    mutual = nearest(head, other)[match] == np.arange(len(head))
    return int((error <= window).sum()), int((mutual & (error <= PERIOD // 2)).sum())


def compare(before, after):
    return (before[0] == after[0] and before[-1] == after[-1],
            set(before) == set(after), before == after)


def next_seed(feed, pos, pending):
    # Search the actual stream after the observed tail, wrapping at most once.
    if pending:
        for lo, hi in ((pos + 1, len(feed.stock)), (0, pos + 1)):
            for i in range(lo, hi):
                if int(feed.stock[i]) in pending:
                    return i
    return None


def discover(feed, window, min_common, support):
    """Walk the training stream. No group size or number of groups is supplied."""
    pending = set(feed.tracks)
    assigned, groups, walk = {}, [], []
    start = feed.by_time[0]
    while pending:
        head = int(feed.stock[start])
        pending.remove(head)
        track = feed.tracks[head]
        step = dict(seed=head, seed_time=stamp(feed.time[start]), events=len(track),
                    first="", raw="", clean="", second="", second_raw="", second_clean="",
                    gap_s="", near_30s="", group_id="", tail="", status="too_few", next_seed="")
        walk.append(step)
        if len(track):
            raw, clean = feed.lists(track[0], window)
            step.update(first=stamp(track[0]), raw=join(raw), clean=join(clean))
            if len(track) >= 2:
                raw2, clean2 = feed.lists(track[1], window)
                gap = track[1] - track[0]
                step.update(second=stamp(track[1]), second_raw=join(raw2), second_clean=join(clean2),
                            gap_s=gap / SECOND, near_30s=int(abs(gap - PERIOD) <= feed.tol))
        recurring = (abs(np.diff(track) - PERIOD) <= feed.tol).any()
        if len(track) >= min_common and not recurring:
            step["status"] = "no_30s_return"
        if len(track) >= min_common and recurring:
            counts = Counter()
            for t in track:
                rows = feed.rows(t, window)
                counts.update(feed.stock[rows[feed.full[rows]]].tolist())
            members = {head}
            for stock, hits in counts.items():
                if stock == head or hits < min_common:
                    continue
                matches, common = agreement(track, feed.tracks[stock], window)
                if matches >= min_common and matches >= support * common:
                    members.add(stock)
            # Do not conceal a contested assignment by splitting off leftovers.
            if members.intersection(assigned):
                step["status"] = "overlap"
            elif len(members) < 2:
                step["status"] = "no_peer"
            else:
                group = len(groups) + 1
                pending.difference_update(members)
                assigned.update(dict.fromkeys(members, group))
                # Freeze the most frequent complete training order. Retain the
                # first observed list separately, including possible outsiders.
                orders = Counter()
                seen = {}
                for t in track:
                    _, cleaned = feed.lists(t, window)
                    order = tuple(dict.fromkeys(s for s in cleaned if s in members))
                    seen.update(dict.fromkeys(order))
                    if len(order) == len(members):
                        orders[order] += 1
                template, frequency = orders.most_common(1)[0] if orders else (tuple(seen), 0)
                groups.append(dict(group_id=group, seed=head, size=len(members),
                                   template_first=template[0], template_last=template[-1],
                                   template=template, template_hits=frequency))
                first_rows = feed.rows(track[0], window)
                start = next(i for i in reversed(first_rows)
                             if feed.stock[i] in members and not feed.alternate[i])
                step.update(group_id=group, tail=int(feed.stock[start]), status="group")
        start = next_seed(feed, start, pending)
        if start is not None:
            step["next_seed"] = int(feed.stock[start])
    return groups, assigned, walk


METRICS = ("ends", "members", "order")
VERSIONS = ("raw", "clean")


def replay(feed, group, part, window, rounds, removals, removed_stocks=None):
    """Compare every actual event to its predecessor and independently to the template."""
    head, group_id, template = group["seed"], group["group_id"], group["template"]
    track = feed.tracks.get(head, EMPTY)
    result = dict(events=len(track), expected=feed.expected, pairs=0, bad_gaps=0, all_full=0,
                  removed=0, unclear=0, recovered=0, lost=0, first_issue="")
    for name in VERSIONS:
        for metric in METRICS:
            result[name + "_" + metric] = 0
            result[name + "_ref_" + metric] = 0
    prev, previous = None, None
    for t in track:
        rows = feed.rows(t, window)
        take = feed.alternate[rows] == 0
        raw = tuple(feed.stock[rows].tolist())
        clean = tuple(feed.stock[rows[take]].tolist())
        removed = rows[~take]
        unclear = rows[take & ~feed.full[rows]]
        missing_full = set(template) - set(feed.stock[rows[feed.full[rows]]])
        result["all_full"] += int(not missing_full)
        result["removed"] += len(removed)
        result["unclear"] += len(unclear)
        if removed_stocks is not None:
            removed_stocks.update(feed.stock[removed].tolist())
        for i in removed:
            removals.writerow([group_id, part, head, stamp(t), int(feed.stock[i]),
                               feed.source[i], stamp(feed.time[i]), int(feed.hits[i]), stamp(feed.alternate[i]),
                               (feed.alternate[i] - feed.time[i]) / MS])
        pair = prev is not None and abs(t - prev - PERIOD) <= feed.tol
        result["pairs"] += int(pair)
        result["bad_gaps"] += int(prev is not None and not pair)
        if pair:
            raw_same = set(previous[0]) == set(raw)
            clean_same = set(previous[1]) == set(clean)
            result["recovered"] += int(clean_same and not raw_same)
            result["lost"] += int(raw_same and not clean_same)
        details = [group_id, part, head, stamp(t), "" if prev is None else (t - prev) / SECOND,
                   int(pair), raw[0], raw[-1], clean[0], clean[-1], join(raw), join(clean), join(feed.stock[removed]),
                   join(feed.stock[unclear]), join(sorted(set(template) - set(clean))),
                   join(sorted(set(clean) - set(template))), join(sorted(missing_full))]
        for k, (name, current) in enumerate(zip(VERSIONS, (raw, clean))):
            for vs, prefix in [(previous[k] if pair else None, name + "_"),
                               (template, name + "_ref_")]:
                if vs is None:
                    details.extend([""] * len(METRICS))
                    continue
                for metric, flag in zip(METRICS, compare(vs, current)):
                    result[prefix + metric] += int(flag)
                    details.append(int(flag))
        rounds.writerow(details)
        if not result["first_issue"] and ((prev is not None and not pair) or clean != template):
            result["first_issue"] = stamp(t)
        prev, previous = t, (raw, clean)
    # Non-comparable rounds cannot make a group pass by shrinking the denominator.
    complete = (len(track) == feed.expected and len(track) >= 2 and not result["bad_gaps"]
                and track[0] - feed.start < PERIOD + feed.tol
                and feed.end - track[-1] <= PERIOD + feed.tol)
    result["complete"] = int(complete)
    result["full_sync"] = int(complete and result["all_full"] == len(track)
                              and all(len(feed.tracks.get(s, EMPTY)) == len(track) for s in template))
    for name in VERSIONS:
        result[name + "_stable_members"] = int(
            complete and result[name + "_members"] == len(track) - 1)
        for metric in METRICS:
            observed = group["template_hits"] or metric == "members"
            result[name + "_perfect_" + metric] = int(
                complete and observed and result[name + "_ref_" + metric] == len(track))
    return {part + "_" + k: v for k, v in result.items()}


def write_trace(path, groups, train, test):
    """Include ordinary prints and competing alternatives, not just selected events."""
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group_id", "part", "seed", "csv_record", "time", "previous_ms", "next_ms",
                         "local_3s_hits", "signal", "score", "selected", "full_gap_s"])
        for group in groups:
            stock = group["seed"]
            for part, feed in (("train", train), ("test", test)):
                rows = np.flatnonzero(feed.stock == stock)
                rows = rows[np.argsort(feed.time[rows], kind="stable")]
                gaps = np.diff(feed.time[rows]) / MS
                previous = None
                for j, i in enumerate(rows):
                    t = feed.time[i]
                    gap = (t - previous) / SECOND if feed.full[i] and previous is not None else ""
                    if feed.full[i]:
                        previous = t
                    writer.writerow([group["group_id"], part, stock, feed.source[i], stamp(t),
                                     gaps[j - 1] if j else "", gaps[j] if j < len(gaps) else "",
                                     feed.hits[i], SIGNAL[feed.signal[i]], feed.score[i], int(feed.full[i]), gap])


def describe(groups, stocks, window, removed):
    def total(field):
        return sum(g["test_" + field] for g in groups)

    n = len(groups)
    sizes = [g["size"] for g in groups]
    scale = f"{min(sizes)}/{np.median(sizes):g}/{max(sizes)}" if n else "-"
    lines = [
        f"±{window / MS:g}ms  建组={n}  已分={sum(sizes)}/{stocks}  "
        f"组大小最小/中位/最大={scale}  验证轮次完整={total('complete')}/{n}  "
        f"全员候选始终同步={total('full_sync')}/{n}",
        f"  验证时点={total('events')}/{total('expected')}  可比相邻={total('pairs')}  "
        f"间隔异常={total('bad_gaps')}  疑似3秒混入={total('removed')}条"
        f"（{len(removed)}股）  保留待判={total('unclear')}条  "
        f"成员由异变同/由同变异={total('recovered')}/{total('lost')}对",
    ]
    for version, label in zip(VERSIONS, ("原始", "排查后")):
        prefix = version + "_"
        pairs = "/".join(str(total(prefix + m)) for m in METRICS)
        perfect = "/".join(str(total(prefix + "perfect_" + m)) for m in METRICS)
        once = sum(g["test_" + prefix + "members"] > 0 for g in groups)
        high = sum(g["test_" + prefix + "members"] >= .9 * max(1, g["test_expected"] - 1)
                   for g in groups)
        stable = total(prefix + "stable_members")
        lines.append(f"  {label}  相邻首尾/成员/顺序={pairs}  成员重复至少一次/覆盖九成/整段={once}/{high}/{stable}组  "
                     f"整段符合建组首尾/成员/顺序={perfect}组")
    return lines


def write_scan(train, test, window, min_common, support, out):
    out.mkdir(parents=True, exist_ok=True)
    groups, assigned, walk = discover(train, window, min_common, support)
    pd.DataFrame(walk).to_csv(out / "walk.csv", index=False)
    ids = sorted(set(train.tracks) | set(test.tracks))
    status = {w["seed"]: w["status"] for w in walk}
    with (out / "by_stock.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["stock_id", "group_id", "status", "seed", "template_first"] + [
            p + "_" + k for p in ("train", "test")
            for k in ("events", "same", "comparable", "first_same", "first_comparable")])
        for stock in ids:
            group = assigned.get(stock)
            seed = groups[group - 1]["seed"] if group else None
            first = groups[group - 1]["template_first"] if group else None
            row = [stock, group, "assigned" if group else status.get(stock, "no_train"), seed, first]
            for feed in (train, test):
                own = feed.tracks.get(stock, EMPTY)
                row.append(len(own))
                for reference in (seed, first):
                    row.extend(agreement(feed.tracks.get(reference, EMPTY), own, window) if group else ("", ""))
            writer.writerow(row)

    removed = set()
    with (out / "rounds.csv").open("w", newline="") as f, (out / "removed.csv").open("w", newline="") as r:
        rounds, removals = csv.writer(f), csv.writer(r)
        rounds.writerow(["group_id", "part", "seed", "time", "gap_s", "near_30s",
                         "raw_first", "raw_last", "clean_first", "clean_last", "raw", "clean",
                         "removed", "unclear", "missing", "extra", "missing_full"] + [
            name + suffix + metric for name in VERSIONS for suffix in ("_", "_ref_")
            for metric in METRICS])
        removals.writerow(["group_id", "part", "seed", "seed_time", "stock_id", "csv_record", "time",
                           "local_3s_hits", "other_full_time", "delta_ms"])
        for group in groups:
            for part, feed in (("train", train), ("test", test)):
                group.update(replay(feed, group, part, window, rounds, removals,
                                    removed if part == "test" else None))
            group["template"] = join(group["template"])
    table = pd.DataFrame(groups) if groups else pd.DataFrame(columns=["group_id", "seed", "size", "template"])
    table.to_csv(out / "groups.csv", index=False)
    write_trace(out / "seed_trace.csv", groups, train, test)
    return describe(groups, len(ids), window, removed)


def run(path, out, session="continuous", order="auto", chunk_size=200000,
        windows=(0, 20), tol_ms=2000, min_common=20, support=.90):
    if (not windows or not all(0 <= x <= 1000 for x in windows) or not 0 < support <= 1
            or min_common < 2 or not 0 <= tol_ms < 3000 or chunk_size < 1):
        raise ValueError("Use window 0..1000ms, support in (0,1], min-common >= 2, "
                         "gap tolerance 0..2999ms and a positive chunk size")
    data, ordering = read_feed(path, session, order, chunk_size)
    a, b = intervals(data.ns.to_numpy())
    train, test = (Feed(data, bounds, tol_ms * MS) for bounds in (a, b))
    if not len(train.stock) or not len(test.stock):
        raise ValueError("Need data in both discovery and validation intervals")
    lines = [f"排序={ordering}  建组={stamp(a[0])[:8]}～{stamp(a[1])[:8]}  "
             f"验证={stamp(b[0])[:8]}～{stamp(b[1])[:8]}  每组期望={test.expected}轮  "
             f"30秒容差=±{tol_ms}ms  同刻门槛={min_common}次且≥{support:.1%}"]
    for ms in dict.fromkeys(windows):
        lines.extend(write_scan(train, test, ms * MS, min_common, support, out / f"{ms}ms"))
    report = "\n".join(lines) + "\n"
    (out / "diagnosis.txt").write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"Saved to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=Path("../data/3.csv"))
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument("--order", choices=("auto", "clock", "file"), default="auto")
    parser.add_argument("--chunk-size", type=int, default=200000)
    parser.add_argument("--window-ms", nargs="+", type=int, default=[0, 20],
                        help="Independent seed-centered half widths, default 0 20")
    parser.add_argument("--tol-ms", type=int, default=2000, help="Deviation from 30s")
    parser.add_argument("--min-common", type=int, default=20)
    parser.add_argument("--support", type=float, default=.90)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or Path("results/83_shanghai_head_scan") / args.path.stem / args.session
    try:
        run(args.path, out, args.session, args.order, args.chunk_size, args.window_ms,
            args.tol_ms, args.min_common, args.support)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
