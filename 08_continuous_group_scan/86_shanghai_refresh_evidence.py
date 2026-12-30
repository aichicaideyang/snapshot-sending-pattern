"""Cross-check fixed Shanghai groups by predicting each half from the other half."""

import argparse
import csv
import importlib
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


S = importlib.import_module("83_shanghai_head_scan")
MS, STEP, PERIOD, stamp = S.MS, S.STEP, S.PERIOD, S.stamp
UNKNOWN, ORDINARY, FULL, ORDER, DOUBLE = range(5)
LABEL = ("uncertain", "regular", "full", "order_only", "double_time")
EMPTY = S.EMPTY


@dataclass
class Event:
    center: int
    low: int
    high: int
    votes: int
    rows: dict


def rosters(path):
    groups, seen = {}, set()
    with (path / "groups.csv").open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            g = int(row["group_id"])
            names = tuple(map(int, row["template"].split("|")))
            if (g in groups or len(names) != int(row["size"]) or len(set(names)) != len(names)
                    or seen.intersection(names) or len(names) < 4):
                raise ValueError(f"Group {g} must contain at least four distinct, unshared stocks")
            seen.update(names)
            groups[g] = (names, int(row["template_hits"]) > 0)
    if not groups:
        raise ValueError("No groups in groups.csv")
    return groups


class Data:
    """Only local same-stock signals from 83. No cross-stock votes or selected events."""

    def __init__(self, frame, bounds):
        self.start, self.end = bounds
        frame = frame[(frame.ns >= self.start) & (frame.ns < self.end)]
        if frame.empty:
            raise ValueError("Empty validation interval")
        self.time = frame.ns.to_numpy()
        self.stock = frame.stock_id.to_numpy()
        self.record = frame.index.to_numpy() + 2
        self.by_time = np.argsort(self.time, kind="stable")
        self.sorted_time = self.time[self.by_time]
        self.signal = np.zeros(len(frame), dtype=np.int8)
        self.hits = np.zeros(len(frame), dtype=np.int8)
        self.label = np.zeros(len(frame), dtype=np.int8)
        self.peer = np.zeros(len(frame), dtype=np.int64)
        self.owner = np.zeros(len(frame), dtype=np.int32)
        ordered = self.by_time[np.argsort(self.stock[self.by_time], kind="stable")]
        ids, first = np.unique(self.stock[ordered], return_index=True)
        self.raw, self.evidence = {}, {}
        for s, rows in zip(ids, np.split(ordered, first[1:])):
            t, start, n = np.unique(self.time[rows], return_index=True, return_counts=True)
            signal, hits = S.local_signal(t, n > 1)
            self.signal[rows] = np.repeat(signal, n)
            self.hits[rows] = np.repeat(hits, n)
            self.raw[int(s)] = rows
            self.evidence[int(s)] = rows[start[signal >= S.EXTRA]]

    def slice(self, low, high):
        i, j = np.searchsorted(self.sorted_time, [low, high + 1])
        return self.by_time[i:j]


def anchors(data, voters, width, tol):
    """A vote uses this half only. Require at least a third and a nearby 30s return."""
    rows = np.concatenate([data.evidence.get(s, EMPTY) for s in voters])
    rows = rows[np.argsort(data.time[rows], kind="stable")]
    t = data.time[rows]
    starts = np.unique(t, return_index=True)[1]
    stops = np.searchsorted(t, t[starts] + width, "right")
    minimum = max(2, (len(voters) + 2) // 3)
    candidates = []
    for k in np.flatnonzero(stops - starts >= minimum):
        i, j = starts[k], stops[k]
        batch = rows[i:j]
        stocks, counts = np.unique(data.stock[batch], return_counts=True)
        if len(stocks) < minimum:
            continue
        # Two competing prints by a voter get one vote but cannot bracket a target.
        repeated = set(stocks[counts > 1])
        support = {int(data.stock[r]): r for r in batch if data.stock[r] not in repeated}
        center = int(t[i]) + (int(t[j - 1]) - int(t[i])) // 2
        candidates.append(Event(center, int(t[i]), int(t[j - 1]), len(stocks), support))
    # Keep the best supported compact interval locally. Don't chain adjacent windows.
    candidates.sort(key=lambda e: (-e.votes, e.high - e.low, e.low))
    selected = []
    for event in candidates:
        if all(abs(event.center - e.center) >= PERIOD // 2 for e in selected):
            selected.append(event)
    selected.sort(key=lambda e: e.center)
    times = np.array([e.center for e in selected], dtype=np.int64)
    confirmed = set(S.recurring_times(times, tol))
    return [e for e in selected if e.center in confirmed], len(selected) - len(confirmed)


def bracket(event, names, pos):
    """Use surrounding voters in frozen order; do not extrapolate across either end."""
    before = [event.rows[s] for s in names[:pos] if s in event.rows]
    after = [event.rows[s] for s in names[pos + 1:] if s in event.rows]
    if not before or not after or max(before) >= min(after):
        return None
    return max(before), min(after)


def decide(data, rows, bounds):
    """Keep same-time duplicates unresolved at row level and report order-only matches apart."""
    if not len(rows):
        return "missing", None
    strong = rows[data.signal[rows] >= S.EXTRA]
    if len(strong):
        if data.time[strong[0]] != data.time[strong[-1]]:
            return "ambiguous", None
        if len(strong) > 1:
            return "double_time", strong[0]
        return "full", strong[0]
    if bounds is not None:
        low, high = bounds
        inside = rows[(rows > low) & (rows < high)]
        if len(inside) == 1:
            return "order_only", inside[0]
    return "ambiguous", None


def predict(data, group, names, order_known, side, events, width, writers, counts):
    """For each target, score actual and phase-matched control windows before combining halves."""
    predictions = [dict() for _ in events]
    if not events:
        return predictions
    lows = np.array([e.high - width for e in events], dtype=np.int64)
    highs = np.array([e.low + width for e in events], dtype=np.int64)
    centers = np.array([e.center for e in events], dtype=np.int64)
    valid = (lows - STEP >= data.start) & (highs + STEP < data.end)
    for pos in range(1 - side, len(names), 2):
        stock = names[pos]
        rows = data.raw.get(stock, EMPTY)
        times = data.time[rows]
        nearest = S.nearest(centers, times)
        peer = centers[nearest]
        data.peer[rows] = peer
        allowed = (times >= lows[nearest]) & (times <= highs[nearest])
        follows_grid = (data.signal[rows] == S.NORMAL) & (data.hits[rows] >= 2)
        confirmed = np.zeros(len(events), dtype=bool)

        strong = times[data.signal[rows] >= S.EXTRA]
        for shift in (0, -STEP, STEP):
            a = times.searchsorted(lows + shift)
            b = times.searchsorted(highs + shift, "right")
            strong_present = strong.searchsorted(highs + shift, "right") > strong.searchsorted(lows + shift)
            label = "control" if shift else "actual"
            counts[label + "_n"] += int(valid.sum())
            counts[label + "_raw"] += int((valid & (b > a)).sum())
            counts[label + "_signal"] += int((valid & strong_present).sum())
            if shift:
                continue
            for j, event in enumerate(events):
                choices = rows[a[j]:b[j]]
                bounds = bracket(event, names, pos) if order_known else None
                reason, selected = decide(data, choices, bounds)
                counts["evaluated"] += 1
                counts[reason] += 1
                if selected is not None:
                    predictions[j][stock] = (int(data.time[selected]), reason)
                    if reason == "double_time":
                        data.label[choices[data.time[choices] == data.time[selected]]] = DOUBLE
                    elif reason == "order_only":
                        data.label[selected] = ORDER
                    else:
                        data.label[selected] = FULL
                    confirmed[j] = reason in ("double_time", "full")
                    if confirmed[j] and len(choices) > 1:
                        regular = ((data.signal[choices] == S.NORMAL) & (data.hits[choices] >= 2)
                                   & (data.time[choices] != data.time[selected]))
                        data.label[choices[regular]] = ORDINARY
                        counts["dual"] += int(regular.any())
                if reason != "full" or len(choices) > 1:
                    writers["review"].writerow([
                        group, side, stamp(event.center), event.votes, stock, reason,
                        "" if selected is None else stamp(data.time[selected]),
                        S.join(data.record[choices]), S.join(stamp(data.time[r]) for r in choices),
                        S.join(S.SIGNAL[data.signal[r]] for r in choices), S.join(data.hits[choices])])
        # An outsider must have its OWN distinct full-time evidence. Group
        # membership or a local 3s fit alone cannot turn it into an intrusion.
        regular = follows_grid & ~allowed & confirmed[nearest] & (abs(times - peer) <= PERIOD // 2)
        data.label[rows[regular]] = ORDINARY
    return predictions


def raw_span(times, stocks, size):
    """Shortest interval containing all distinct members, allowing multiple prints."""
    if len(times) < size:
        return None
    if len(times) == size:
        return int(times[-1] - times[0]) if len(set(stocks)) == size else None
    available = Counter()
    best, start = None, 0
    for right, s in enumerate(stocks):
        available[s] += 1
        while len(available) == size:
            spread = int(times[right] - times[start])
            best = spread if best is None else min(spread, best)
            left = stocks[start]
            available[left] -= 1
            if not available[left]:
                del available[left]
            start += 1
    return best


def compare_halves(data, group, names, halves, width, spans, counts, writers):
    """Both halves must predict each other. Never match a missing side to itself."""
    (left, a), (right, b) = halves
    other = np.array([e.center for e in right], dtype=np.int64)
    matched = []
    for i, first in enumerate(left):
        j = other.searchsorted(first.center - width)
        if j == len(other) or other[j] > first.center + width:
            continue
        second = right[j]
        matched.append((first, second))
        calls = {**a[i], **b[j]}
        counts["paired"] += 1
        missing = [s for s in names if s not in calls]
        weak = [s for s, (_, why) in calls.items() if why == "order_only"]
        # Using raw prints gives an optimistic comparison with the evidence-based calls.
        nearby = data.slice(min(first.low, second.low) - width, max(first.high, second.high) + width)
        batch = nearby[data.owner[nearby] == group]
        shortest = raw_span(data.time[batch], data.stock[batch], len(names))
        if shortest is not None:
            for span in spans:
                counts[f"raw_{span}"] += int(shortest <= span * MS)
        spread = None
        if not missing:
            stamps = [t for t, _ in calls.values()]
            spread = max(stamps) - min(stamps)
            for span in spans:
                if spread <= span * MS:
                    counts[f"with_order_{span}"] += 1
                    counts[f"local_{span}"] += int(not weak)
        writers["rounds"].writerow([
            group, stamp(first.center), stamp(second.center), first.votes, second.votes,
            len(names), len(calls), "" if shortest is None else shortest / MS,
            "" if spread is None else spread / MS,
            S.join(missing), S.join(weak)])
    return matched


def intrusions(data, paired, counts, writers):
    """Audit shared time and arrival interleaving separately. Do not change any labels."""
    for group, a, b in paired:
        low, high = min(a.low, b.low), max(a.high, b.high)
        supporting = list(a.rows.values()) + list(b.rows.values())
        if not supporting:
            continue
        start, stop = min(supporting), max(supporting)
        same_time = data.slice(low, high)
        same_time = same_time[data.owner[same_time] != group]
        inside = np.flatnonzero(data.owner[start:stop + 1] != group) + start
        shared = (same_time >= start) & (same_time <= stop)
        counts[group]["shared_regular"] += int(((data.label[same_time] == ORDINARY) & shared).sum())
        for key, rows in (("time", same_time), ("arrival", inside)):
            labels = data.label[rows]
            regular = int((labels == ORDINARY).sum())
            other = int((labels == FULL).sum())
            unknown = len(rows) - regular - other
            counts[group][key + "_regular"] += regular
            counts[group][key + "_other"] += other
            counts[group][key + "_unclear"] += unknown
            counts[group][key + "_rounds"] += int(regular > 0)
            if len(rows):
                writers["mixed"].writerow([
                    group, stamp(low), stamp(high), key, len(rows), regular, other, unknown,
                    data.record[start], data.record[stop], S.join(data.record[rows[labels == ORDINARY]]),
                    S.join(data.record[rows[labels == FULL]]),
                    S.join(data.record[rows[(labels != ORDINARY) & (labels != FULL)]])])


def rate(num, den):
    return f"{num / den:.2%}" if den else "n/a"


def summary(t, n, stock_count, expected, spans):
    def mix(key):
        return "/".join(str(t[key + "_" + k]) for k in ("regular", "other", "unclear"))

    def control(key):
        return "/".join(rate(t[k + "_" + key], t[k + "_n"]) for k in ("actual", "control"))

    return [
        f"固定={n}组 {stock_count}股  A/B半组定位={t['a']}/{t['b']}  "
        f"相互配对={t['paired']}/{n * expected}  未复现的半组时点={t['isolated']}",
        f"留出检验={t['evaluated']}/{stock_count * expected}股次  "
        f"有局部证据/同刻多条/仅顺序支持/不确定/无记录="
        f"{t['full']}/{t['double_time']}/{t['order_only']}/{t['ambiguous']}/{t['missing']}  "
        f"同股另有常规记录={t['dual']}",
        f"目标与前后3秒对照  原始命中={control('raw')}  有局部证据={control('signal')}",
        "全组跨度上限(ms)  " + " / ".join(map(str, spans)),
        "全组到齐（任意原始快照）  " + " / ".join(str(t[f"raw_{s}"]) for s in spans),
        "全组到齐（仅局部证据）  " + " / ".join(str(t[f"local_{s}"]) for s in spans),
        "全组到齐（加顺序支持）  " + " / ".join(str(t[f"with_order_{s}"]) for s in spans),
        f"组外记录（疑似常规/其他组全量候选/待判）  同一时间范围={mix('time')}  "
        f"到达队列中间={mix('arrival')}  两者重合的常规={t['shared_regular']}条  "
        f"有常规插入={t['arrival_rounds']}/{t['paired']}轮",
    ]


HEADERS = {
    "review": ["group_id", "anchor_half", "peer_time", "votes", "stock_id", "reason", "chosen_time",
               "csv_records", "times", "local_signal", "hits"],
    "rounds": ["group_id", "time_a", "time_b", "votes_a", "votes_b", "size", "identified",
               "min_raw_span_ms", "spread_ms", "missing_or_uncertain", "order_only"],
    "anchors": ["group_id", "half", "time", "start", "end", "votes", "half_size", "paired"],
    "mixed": ["group_id", "start_time", "end_time", "basis", "outside", "regular", "other_full",
              "unknown", "first_record", "last_record", "regular_records", "full_records", "uncertain_records"],
}


def write_labels(data, out):
    path = out / "labels.csv.gz"
    for i in range(0, len(data.time), 150000):
        s = slice(i, i + 150000)
        df = pd.DataFrame(dict(csv_record=data.record[s], stock_id=data.stock[s], group_id=data.owner[s],
                               time_ns=data.time[s], peer_ns=data.peer[s], hits=data.hits[s],
                               signal=np.array(S.SIGNAL)[data.signal[s]], label=np.array(LABEL)[data.label[s]]))
        df.to_csv(path, mode="a" if i else "w", header=not i, index=False,
                  compression={"method": "gzip", "compresslevel": 1})


def run(path, source, out, spans=(0, 20, 50, 100, 150, 200, 300), width_ms=300,
        tol_ms=2000, chunk_size=200000, order="auto", labels=True):
    if (not spans or min(spans) < 0 or max(spans) > width_ms or not 0 <= width_ms <= 1000
            or not 0 <= tol_ms < 3000 or chunk_size <= 0):
        raise ValueError("Use spans between 0 and width-ms (max 1000), tol-ms 0..2999, positive chunk size")
    if source.resolve() == out.resolve():
        raise ValueError("Choose an output directory separate from the script 83 input")
    spans = sorted(set(spans))
    width = width_ms * MS
    groups = rosters(source)
    frame, ordering = S.read_feed(path, "continuous", order, chunk_size)
    start, end = S.BASE.SESSIONS["pm"]
    data = Data(frame, (start, end))
    del frame
    expected = (end - start) // PERIOD
    stock_count = sum(len(m) for m, _ in groups.values())
    metrics = {g: Counter() for g in groups}
    out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        writers = {}
        for key, fields in HEADERS.items():
            stream = stack.enter_context((out / (key + ".csv")).open("w", newline=""))
            writers[key] = csv.writer(stream)
            writers[key].writerow(fields)
        paired = []
        for g, (names, known) in groups.items():
            counts = metrics[g]
            halves = []
            for stock in names:
                data.owner[data.raw.get(stock, EMPTY)] = g
            for side in (0, 1):
                voters = names[side::2]
                events, ignored = anchors(data, voters, width, tol_ms * MS)
                counts["ab"[side]] = len(events)
                counts["isolated"] += ignored
                decisions = predict(data, g, names, known, side, events, width, writers, counts)
                halves.append((events, decisions))
            matches = compare_halves(data, g, names, halves, width, spans, counts, writers)
            paired.extend((g, a, b) for a, b in matches)
            for side, (events, _) in enumerate(halves):
                valid = {p[side].center for p in matches}
                for event in events:
                    writers["anchors"].writerow([g, side, stamp(event.center), stamp(event.low), stamp(event.high),
                                                 event.votes, len(names[side::2]), int(event.center in valid)])
        intrusions(data, paired, metrics, writers)
    total = Counter()
    for c in metrics.values():
        total.update(c)
    keys = sorted(set(total) | {f"{key}_{s}" for key in ("raw", "local", "with_order") for s in spans})
    with (out / "groups.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group_id", "size", *keys])
        for g, c in metrics.items():
            writer.writerow([g, len(groups[g][0]), *(c[k] for k in keys)])
    if labels:
        write_labels(data, out)
    lines = [f"下午验证  名单={source.name}  到达顺序={ordering}  定位跨度≤{width_ms}ms  30秒容差±{tol_ms}ms"]
    lines.extend(summary(total, len(groups), stock_count, expected, spans))
    text = "\n".join(lines) + "\n"
    (out / "diagnosis.txt").write_text(text, encoding="utf-8")
    print(text, end="")
    print(f"Saved to {out}")
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=Path("../data/3.csv"))
    parser.add_argument("--source", type=Path, help="A single script 83 roster directory")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--span-ms", type=int, nargs="+", default=[0, 20, 50, 100, 150, 200, 300])
    parser.add_argument("--width-ms", type=int, default=300)
    parser.add_argument("--tol-ms", type=int, default=2000)
    parser.add_argument("--chunk-size", type=int, default=200000)
    parser.add_argument("--order", choices=("auto", "file", "clock"), default="auto")
    parser.add_argument("--no-labels", action="store_true", help="Omit the per-row compressed file")
    args = parser.parse_args()
    source = args.source or Path("results/83_shanghai_head_scan") / args.path.stem / "continuous/20ms"
    out = args.out or Path("results/86_shanghai_refresh_evidence") / args.path.stem / source.name
    try:
        run(args.path, source, out, args.span_ms, args.width_ms, args.tol_ms,
            args.chunk_size, args.order, not args.no_labels)
    except (KeyError, ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
