"""Find Shanghai refresh cohorts using exact exchange timestamps and held-out membership."""

import argparse
import csv
import importlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


REFRESH = importlib.import_module("75_shanghai_30s_refresh")
BASE = REFRESH.BASE
SECOND, STEP, PERIOD = BASE.SECOND, BASE.STEP, REFRESH.PERIOD
GRID_TOL = SECOND // 5
TOLERANCES = (0, SECOND, 3 * SECOND // 2, 2 * SECOND)
EMPTY = np.empty(0, dtype=np.int64)


def intervals(sessions):
    """Use two consecutive periods, never a gap or a comparison across lunch."""
    if len(sessions) == 2:
        return [("am", *BASE.SESSIONS["am"]), ("pm", *BASE.SESSIONS["pm"])]
    name = next(iter(sessions))
    start, end = BASE.SESSIONS[name]
    mid = start + (end - start) // (2 * PERIOD) * PERIOD
    return [(name, start, mid), (name, mid, end)]


def segment(sessions, period, stock):
    name, start, end = period
    origin = BASE.SESSIONS[name][0]
    t, labels, updates = sessions[name].get(stock, (EMPTY, EMPTY, None))
    a, b = np.searchsorted(t, [start - origin, end - origin])
    if updates is not None:
        i, j = np.searchsorted(updates, [start - origin, end - origin])
        updates = updates[i:j] + origin
    return t[a:b] + origin, labels[a:b], updates


def grid_phase(ts, state):
    """Center the densest 400ms arc modulo 3s. Require substantial grid support."""
    changed = ts[state == 1]
    sample = changed if len(changed) >= 20 else ts
    if len(sample) < 20:
        return None
    phase = np.sort(sample % STEP)
    circle = np.r_[phase, phase + STEP]
    counts = np.searchsorted(circle, phase + 2 * GRID_TOL, "right") - np.arange(len(phase))
    i = counts.argmax()
    center = int(circle[i + counts[i] // 2] % STEP)
    distance = abs((phase - center + STEP // 2) % STEP - STEP // 2)
    return center if (distance <= GRID_TOL).mean() >= .60 else None


def signals(ts, state, phase):
    """One vote per distinct stock-time. Preserve the row multiplicity separately."""
    times, first, count = np.unique(ts, return_index=True, return_counts=True)
    repeated = count > 1
    unchanged = state[first] == 2
    extra = repeated.copy()
    if phase is not None:
        slot, offset = np.divmod(times - phase + STEP // 2, STEP)
        distance = abs(offset - STEP // 2)
        extra |= distance > GRID_TOL
        # At a double print close to the grid, prefer the less aligned one.
        _, begin, sizes = np.unique(slot, return_index=True, return_counts=True)
        i = begin[sizes == 2]
        i = i[(distance[i] != distance[i + 1]) & (distance[i + 1] <= GRID_TOL)
              & (distance[i] <= GRID_TOL)]
        extra[i + (distance[i + 1] > distance[i])] = True
    return times, {
        "unchanged_or_duplicate": unchanged | repeated,
        "timing_extra": extra,
        "combined": unchanged | extra,
        "sparse": np.ones(len(times), dtype=bool),
    }


def block_counts(ts, start, n):
    return np.bincount((ts - start) // PERIOD, minlength=n)


def choose_signal(times, masks, start, n):
    """Choose once on training data. No 30s gap tolerance enters event selection."""
    def score(name):
        counts = block_counts(times[masks[name]], start, n)
        return (int((counts == 1).sum()), -int((counts > 1).sum()))
    options = [k for k in masks if k != "sparse" or len(times) <= 1.2 * n]
    return max(options, key=score)


def cadence(ts, state, events, ticks, end):
    """Separate the observable C cadence from a direct, event-to-snapshot check."""
    keep = np.ones(len(ts), dtype=bool)
    keep[np.searchsorted(ts, events)] = False  # remove at most one row per instant
    result = {}
    for name, times in [("c", ts[state == 1]), ("remaining", ts[keep])]:
        gaps = np.diff(times)
        residual = abs((gaps + STEP // 2) % STEP - STEP // 2)
        result[name + "_pairs"] = len(gaps)
        result[name + "_3s"] = int((abs(gaps - STEP) <= GRID_TOL).sum())
        result[name + "_multiple"] = int(((gaps >= STEP - GRID_TOL) & (residual <= GRID_TOL)).sum())
    if ticks is not None:
        # Only complete [update, update+3s] response intervals are observable.
        eligible = ticks[ticks + STEP < end]
        def responded(rows):
            next_time = np.r_[rows, end + STEP][np.searchsorted(rows, eligible)]
            return int((next_time <= eligible + STEP).sum())
        slots, sizes = np.unique(ticks // STEP, return_counts=True)
        first = np.searchsorted(ts, slots * STEP)
        stop = np.searchsorted(ts, (slots + 1) * STEP)
        counts = stop - first
        occupied = counts > 0
        last_update = ticks[sizes.cumsum() - 1]
        early = ts[stop[occupied] - 1] < last_update[occupied]
        result.update(updates=len(eligible), within_3s=responded(ts),
                      update_windows=len(slots), update_empty=int((counts == 0).sum()),
                      update_single=int((counts == 1).sum()), update_early=int(early.sum()),
                      within_3s_without_candidates=responded(ts[keep]))
    return result


def period_stats(train, test, start, n):
    """Test successive candidate gaps and a fixed phase separately, in integer ns."""
    error = abs(np.diff(test) - PERIOD)
    stats = dict(test_gaps=len(error), phase_ns=None, mode_ns=None, mode_hits=0)
    if len(train):
        phase = train % PERIOD
        values, counts = np.unique(phase, return_counts=True)
        stats["mode_hits"] = int(counts.max())
        if (counts == counts.max()).sum() == 1:
            stats["mode_ns"] = int(values[counts.argmax()])
        # Use an actual training phase close to the circular mean, never for grouping.
        center = np.exp(2j * np.pi * phase / PERIOD).mean()
        if abs(center) > 1e-10:
            mean = int(round(np.angle(center) * PERIOD / (2 * np.pi)))
            dist = abs((phase - mean + PERIOD // 2) % PERIOD - PERIOD // 2)
            stats["phase_ns"] = int(phase[dist.argmin()])
    fixed = np.full(n, PERIOD, dtype=np.int64)
    if stats["phase_ns"] is not None:
        delta = test - start - stats["phase_ns"]
        cycle = (delta + PERIOD // 2) // PERIOD
        valid = (cycle >= 0) & (cycle < n)
        np.minimum.at(fixed, cycle[valid], abs(delta[valid] - PERIOD * cycle[valid]))
    for tol in TOLERANCES:
        ms = tol // 1_000_000
        stats[f"gap_{ms}ms"] = int((error <= tol).sum())
        stats[f"fixed_{ms}ms"] = int((fixed <= tol).sum())
    return stats


def extract(sessions, periods, has_updates):
    ids = sorted(set().union(*sessions.values()))
    train, test = periods
    start, stop = train[1:]
    n = (stop - start) // PERIOD
    m = (test[2] - test[1]) // PERIOD
    def train_size(stock):
        ts = sessions[train[0]].get(stock, (EMPTY,))[0]
        return np.searchsorted(ts, stop - start)
    ids.sort(key=lambda s: (-train_size(s), s))
    rows, raw, candidates = [], [[], []], [[], []]
    for stock in ids:
        a, sa, _ = segment(sessions, train, stock)
        b, sb, ticks = segment(sessions, test, stock)
        phase = grid_phase(a, sa)
        ta, signals_a = signals(a, sa, phase)
        tb, signals_b = signals(b, sb, phase)
        method = choose_signal(ta, signals_a, start, n)
        x, y = ta[signals_a[method]], tb[signals_b[method]]
        for p, times, events in [(0, ta, x), (1, tb, y)]:
            raw[p].append(times)
            candidates[p].append(events)
        if has_updates and ticks is None:
            ticks = EMPTY
        train_counts = block_counts(x, start, n)
        test_counts = block_counts(y, test[1], m)
        rows.append(dict(
            stock_id=stock, rows=len(a) + len(b), train_rows=len(a), test_rows=len(b),
            grid_3s_ns=phase, method=method, train_events=len(x), test_events=len(y),
            first_train_time=BASE.stamp(x[0]) if len(x) else "",
            first_test_time=BASE.stamp(y[0]) if len(y) else "",
            train_single=int((train_counts == 1).sum()), test_single=int((test_counts == 1).sum()),
            test_missing=int((test_counts == 0).sum()), test_multiple=int((test_counts > 1).sum()),
            test_u=int((sb == 2).sum()), test_c=int((sb == 1).sum()),
            **cadence(b, sb, y, ticks, test[2]), **period_stats(x, y, test[1], m)))
    return rows, raw, candidates


def incidence(raw, events):
    """Binary timestamp x stock matrices. Compress the time axis without rounding."""
    instants, inverse = np.unique(np.concatenate(events), return_inverse=True)
    def matrix(indices, lengths):
        ptr = np.r_[0, np.cumsum(lengths)]
        values = np.ones(len(indices), dtype=np.int32)
        return csr_matrix((values, indices, ptr), shape=(len(raw), len(instants))).T.tocsr()
    marked = matrix(inverse.ravel(), list(map(len, events)))
    lookup = pd.Index(instants)
    matches = []
    for ts in raw:
        col = lookup.get_indexer(ts)
        matches.append(col[col >= 0])
    observed = matrix(np.concatenate(matches), list(map(len, matches)))
    return instants, marked, observed


def fit_groups(rows, shared, cycles, support, min_common):
    """Order by training volume. Every pair in a core must pass the exact-match test."""
    size = np.diag(shared)
    reliable = ((np.array([r["train_single"] for r in rows]) >= support * cycles)
                & (size >= min_common) & (size <= cycles / support))
    compatible = ((shared >= min_common)
                  & (shared >= support * np.maximum(size[:, None], size[None, :])))
    groups, conflict = [], set()
    for i in np.flatnonzero(reliable):
        # Only a group whose entire core is compatible can accept a new member.
        choices = [g for g, members in enumerate(groups) if compatible[i, members[0]]]
        matches = [g for g in choices if compatible[i, groups[g]].all()]
        if len(matches) == 1:
            groups[matches[0]].append(i)
        elif matches or choices:
            conflict.add(i)
        else:
            groups.append([i])
    return groups, conflict


def assign(rows, groups, conflict, shared, observed, support, min_common):
    """Keep raw-time suggestions out of fitted cores. Selection is training-only."""
    owner = {i: g for g, members in enumerate(groups) for i in members}
    anchors = np.array([members[0] for members in groups], dtype=int)
    ref_counts = np.diag(shared)[anchors]
    for i, row in enumerate(rows):
        hits = observed[anchors, i]
        own = shared[anchors, i]
        # Even a stock with many missing cycles can be tested against known schedules.
        possible = np.flatnonzero(
            ((hits >= min_common) & (hits >= support * ref_counts)) |
            ((own >= min_common) & (own >= support * row["train_events"])))
        row.update(group_id=None, suggestion=None, alternatives=len(possible), status="unresolved")
        if i in owner:
            g = owner[i]
            row.update(group_id=g + 1, status="anchor" if i == anchors[g] else "member")
        elif i in conflict or len(possible) > 1:
            row["status"] = "ambiguous"
            continue
        elif len(possible) == 1:
            g = possible[0]
            row.update(suggestion=g + 1, status="check_raw")
        else:
            continue
        row.update(anchor=rows[anchors[g]]["stock_id"], train_ref=int(ref_counts[g]),
                   train_exact=int(own[g]), train_any=int(hits[g]))


def check_members(rows, groups, marked, observed, events, raw, period):
    """Test suggestions and fitted members against exactly the same reference times."""
    if not groups:
        return
    anchors = [members[0] for members in groups]
    reference = marked[:, anchors].T
    totals = reference.sum(axis=1).A1
    exact = (reference @ marked).toarray()
    any_row = (reference @ observed).toarray()
    for i, row in enumerate(rows):
        group = row["group_id"] or row["suggestion"]
        if group is not None:
            g = group - 1
            row.update(test_ref=int(totals[g]), test_exact=int(exact[g, i]),
                       test_any=int(any_row[g, i]), test_raw_missing=int(totals[g] - any_row[g, i]))
            # Would an ordinary 3s stream also hit these timestamps?
            ref = events[anchors[g]]
            other = np.r_[ref - STEP, ref + STEP]
            other = other[(other >= period[1]) & (other < period[2])]
            row.update(control_3s=len(other),
                       control_hits=int(np.isin(other, raw[i]).sum()))


def as_ids(ids, indices):
    return "|".join(str(ids[i]) for i in indices)


def strict_sequences(out, rows, candidates, minimum):
    """Partition by identical entire training sequences, including the pattern of misses."""
    ids = [r["stock_id"] for r in rows]
    train, test = candidates
    def partition(series):
        groups = {}
        for i, times in enumerate(series):
            if len(times) >= minimum:
                groups.setdefault(times.tobytes(), []).append(i)
        return groups
    original, future = partition(train), partition(test)
    multi = same = 0
    with (out / "strict_groups.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["strict_id", "size", "members", "train_events", "test_ref_events",
                         "test_same_members"])
        for key, members in enumerate(original.values(), 1):
            anchor = members[0]
            for i in members:
                rows[i]["strict_id"] = key
            retained = future.get(test[anchor].tobytes()) == members
            multi += len(members) > 1
            same += len(members) > 1 and retained
            writer.writerow([key, len(members), as_ids(ids, members), len(train[anchor]),
                             len(test[anchor]), int(retained)])
    return (f"严格序列  至少{minimum}次  组数={len(original)}  多股组={multi}  "
            f"单股组={len(original) - multi}  股票={sum(map(len, original.values()))}/{len(rows)}  "
            f"验证成员不变的多股组={BASE.ratio(same, multi)}")


def inventory(path, ids, groups, periods, matrices):
    """Keep literal sets, including singletons and one-offs. Never union two sets."""
    expected = {tuple(members): g for g, members in enumerate(groups)}
    owners = {i: g for g, members in enumerate(groups) for i in members}
    anchors = {members[0]: g for g, members in enumerate(groups)}
    stock_sets = [set(members) for members in groups]
    sets = {}
    reviews = [dict(group_id=g + 1, anchor=ids[m[0]], size=len(m), members=as_ids(ids, m),
                    train_times=0, train_same=0, test_times=0, test_same=0, test_ref=0,
                    test_all_in_raw=0, test_raw_equal=0, first_difference="")
               for g, m in enumerate(groups)]
    cycles = (periods[1][2] - periods[1][1]) // PERIOD
    exact = np.zeros((len(groups), cycles), dtype=int)
    union = np.zeros_like(exact)
    by_cycle = []
    with (path / "by_time.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["part", "time", "set_id", "candidates", "observed",
                         "candidate_members", "raw_members"])
        for part, period, (times, marked, observed) in zip(("train", "test"), periods, matrices):
            starts = np.arange(period[1], period[2] + 1, PERIOD)
            bounds = np.searchsorted(times, starts)
            for t, left, right in zip(starts, bounds[:-1], bounds[1:]):
                by_cycle.append(dict(part=part, start=BASE.stamp(t)[:8], exact_times=right - left,
                                     candidate_votes=marked.indptr[right] - marked.indptr[left]))
            for i, t in enumerate(times):
                members = tuple(marked.indices[marked.indptr[i]:marked.indptr[i + 1]])
                actual = observed.indices[observed.indptr[i]:observed.indptr[i + 1]]
                stamp = BASE.stamp(t)
                if members not in sets:
                    sets[members] = dict(set_id=len(sets) + 1, size=len(members),
                                         members=as_ids(ids, members), train=0, test=0, first=stamp)
                entry = sets[members]
                entry[part] += 1
                writer.writerow([part, stamp, entry["set_id"], len(members), len(actual),
                                 entry["members"], as_ids(ids, actual)])
                matched = expected.get(members)
                for g in {owners[j] for j in members if j in owners}:
                    review = reviews[g]
                    review[part + "_times"] += 1
                    review[part + "_same"] += int(matched == g)
                    if part == "test":
                        cycle = (t - periods[1][1]) // PERIOD
                        union[g, cycle] += 1
                        exact[g, cycle] += int(matched == g)
                        if matched != g and not review["first_difference"]:
                            review["first_difference"] = stamp
                if part == "test":
                    for j in members:
                        if j in anchors:
                            g = anchors[j]
                            reviews[g]["test_ref"] += 1
                            reviews[g]["test_all_in_raw"] += int(stock_sets[g].issubset(actual))
                            reviews[g]["test_raw_equal"] += int(stock_sets[g] == set(actual))
    for g, review in enumerate(reviews):
        review["test_cycles"] = cycles
        review["test_empty_cycles"] = int((union[g] == 0).sum())
        review["test_perfect_cycles"] = int(((union[g] == 1) & (exact[g] == 1)).sum())
    pd.DataFrame(by_cycle).to_csv(path / "by_cycle.csv", index=False)
    pd.DataFrame(sets.values(), columns=["set_id", "size", "members", "train", "test", "first"]
                 ).to_csv(path / "exact_sets.csv", index=False)
    columns = ["group_id", "anchor", "size", "members", "train_times", "train_same",
               "test_times", "test_same", "test_ref", "test_all_in_raw", "test_raw_equal",
               "first_difference", "test_cycles", "test_empty_cycles", "test_perfect_cycles"]
    pd.DataFrame(reviews, columns=columns).to_csv(path / "groups.csv", index=False)
    recurring = sum(x["train"] > 0 and x["test"] > 0 for x in sets.values())
    return reviews, len(sets), recurring, [c["exact_times"] for c in by_cycle if c["part"] == "test"]


def trace(path, sessions, periods, rows, candidates, top):
    """Retain every original timestamp for the highest-volume training stocks."""
    with (path / "top_snapshots.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["stock_id", "part", "time", "state", "rows_at_time", "grid_error_s",
                         "timing_extra", "candidate_time", "previous_candidate_gap_s"])
        for i, row in enumerate(rows[:top]):
            for p, part in enumerate(("train", "test")):
                ts, state, _ = segment(sessions, periods[p], row["stock_id"])
                phase = row["grid_3s_ns"]
                unique, masks = signals(ts, state, phase)
                extras = set(unique[masks["timing_extra"]])
                events = candidates[p][i]
                gaps = dict(zip(events[1:], np.diff(events) / SECOND))
                votes = set(events)
                counts = Counter(ts)
                for t, label in zip(ts, state):
                    error = "" if phase is None else ((t - phase + STEP // 2) % STEP - STEP // 2) / SECOND
                    writer.writerow([row["stock_id"], part, BASE.stamp(t), ("?", "C", "U")[label],
                                     counts[t], error, int(t in extras), int(t in votes),
                                     gaps.get(t, "")])


def diagnosis(rows, reviews, sets, recurring, counts, strict, periods, support, minimum, fields,
              has_updates):
    ratio = BASE.ratio
    def total(field):
        return sum(row[field] for row in rows)
    m = (periods[1][2] - periods[1][1]) // PERIOD
    status = Counter(r["status"] for r in rows)
    multi = [g for g in reviews if g["size"] > 1]
    lines = [
        "训练 / 验证  " + " / ".join(BASE.stamp(a)[:8] + "–" + BASE.stamp(b)[:8]
                                  for _, a, b in periods),
        f"股票={len(rows)}  快照={total('rows')}  训练快照最多={rows[0]['stock_id']}  "
        f"字段={','.join(fields) or '无'}",
        f"1 变化快照间隔  3s±0.2s={ratio(total('c_3s'), total('c_pairs'))}  "
        f"3s正整数倍±0.2s={ratio(total('c_multiple'), total('c_pairs'))}",
        f"扣除候选后  3s正整数倍±0.2s={ratio(total('remaining_multiple'), total('remaining_pairs'))}",
    ]
    if has_updates:
        lines.append(f"含更新的3s窗口={total('update_windows')}  无快照={total('update_empty')}  "
                     f"单条={total('update_single')}  仅有最后更新前的快照={total('update_early')}")
        lines.append(f"逐笔更新后3s内  任意快照={ratio(total('within_3s'), total('updates'))}  "
                     f"扣除候选后={ratio(total('within_3s_without_candidates'), total('updates'))}")
    else:
        lines.append("未提供独立逐笔更新，无法检验每次更新后是否都推送。")
    lines.append(f"2 验证期每股每30s  恰好一次候选={ratio(total('test_single'), m * len(rows))}  "
                 f"空={total('test_missing')}  多次={total('test_multiple')}")
    available = sum(r["phase_ns"] is not None for r in rows)
    for label, key, denominator in [("相邻候选间隔", "gap", total("test_gaps")),
                                    ("训练时点预测", "fixed", m * available)]:
        lines.append(label + f"  分母={denominator}  " + "  ".join(
            f"±{tol / SECOND:g}s=" + REFRESH.percent(REFRESH.rate(total(f"{key}_{tol // 1_000_000}ms"),
                                                                  denominator))
            for tol in TOLERANCES))
    lines.extend([
        f"3 每轮不同候选time  最少/中位/最多={min(counts)}/{np.median(counts):g}/{max(counts)}  "
        f"两段不同候选名单合计={sets}  两段均出现={recurring}",
        strict,
        f"4 重复同刻  同刻支持率≥{support:.1%}  最少共同次数={minimum}  "
        f"总组数={len(reviews)}  多股组={len(multi)}  单股组={len(reviews) - len(multi)}  "
        f"已分={sum(g['size'] for g in reviews)}  待核={status['check_raw']}  "
        f"歧义={status['ambiguous']}  不足={status['unresolved']}",
        f"5 多股组验证  候选名单完全相同={ratio(sum(g['test_same'] for g in multi), sum(g['test_times'] for g in multi))}  "
        f"每轮仅一次且名单相同={ratio(sum(g['test_perfect_cycles'] for g in multi), m * len(multi))}  "
        f"全程通过组数={ratio(sum(g['test_perfect_cycles'] == m for g in multi), len(multi))}",
        f"参考股刷新时  原成员全部出现={ratio(sum(g['test_all_in_raw'] for g in multi), sum(g['test_ref'] for g in multi))}  "
        f"原始名单完全相同={ratio(sum(g['test_raw_equal'] for g in multi), sum(g['test_ref'] for g in multi))}",
    ])
    possible = [r for r in rows if r["status"] == "check_raw"]
    if possible:
        lines.append(f"待核股票  参考股每次刷新均有同刻快照="
                     f"{sum(r['test_ref'] >= minimum and r['test_raw_missing'] == 0 for r in possible)}/{len(possible)}  "
                     f"同刻={ratio(sum(r['test_any'] for r in possible), sum(r['test_ref'] for r in possible))}  "
                     f"前后3s={ratio(sum(r['control_hits'] for r in possible), sum(r['control_3s'] for r in possible))}")
    return "\n".join(lines) + "\n"


def run(path, out, session="continuous", chunk_size=100_000, state_cols=None,
        updates=None, support=.9, min_common=20, top=10):
    fields = state_cols
    if fields is None:
        header = pd.read_csv(path, nrows=0).columns
        fields = [c for c in BASE.STATE if c in header]
    if set(fields) & {"stock_id", "time", "clock"} or len(fields) != len(set(fields)):
        raise ValueError("Choose distinct numeric state columns, excluding stock_id, time and clock")
    sessions = REFRESH.read_sessions(path, fields, updates, chunk_size, session)
    periods = intervals(sessions)
    rows, raw, candidates = extract(sessions, periods, updates is not None)
    train = incidence(raw[0], candidates[0])
    _, marked, observed = train
    shared = (marked.T @ marked).toarray()
    cycles = (periods[0][2] - periods[0][1]) // PERIOD
    groups, conflict = fit_groups(rows, shared, cycles, support, min_common)
    assign(rows, groups, conflict, shared, (marked.T @ observed).toarray(), support, min_common)
    test = incidence(raw[1], candidates[1])
    check_members(rows, groups, test[1], test[2], candidates[1], raw[1], periods[1])
    out.mkdir(parents=True, exist_ok=True)
    strict = strict_sequences(out, rows, candidates, min_common)
    reviews, sets, recurring, counts = inventory(out, [r["stock_id"] for r in rows], groups,
                                                 periods, [train, test])
    trace(out, sessions, periods, rows, candidates, top)
    stock_table = pd.DataFrame(rows)
    for name in ("grid_3s_ns", "phase_ns", "mode_ns", "strict_id", "group_id", "suggestion", "anchor",
                 "train_ref", "train_exact", "train_any", "test_ref", "test_exact", "test_any",
                 "test_raw_missing", "control_3s", "control_hits"):
        stock_table[name] = pd.array(stock_table.get(name, [None] * len(rows)), dtype="Int64")
    for key in ("grid_3s", "phase", "mode"):
        stock_table[key + "_s"] = [f"{r[key + '_ns'] / SECOND:.9f}"
                                    if r[key + "_ns"] is not None else "" for r in rows]
    front = ["stock_id", "rows", "strict_id", "group_id", "suggestion", "status", "method",
             "grid_3s_s", "phase_s", "mode_s", "first_train_time", "first_test_time"]
    stock_table = stock_table[front + [k for k in stock_table if k not in front]]
    stock_table.to_csv(out / "by_stock.csv", index=False)
    report = diagnosis(rows, reviews, sets, recurring, counts, strict, periods, support, min_common,
                       fields, updates is not None)
    (out / "diagnosis.txt").write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"Saved to {out}")
    return stock_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=Path("../data/3.csv"))
    parser.add_argument("--session", choices=["continuous", "am", "pm"], default="continuous")
    parser.add_argument("--state-cols", nargs="+", help="Numeric fields, as in script 73")
    parser.add_argument("--updates", type=Path, help="Same-day independent stock_id,time update CSV")
    parser.add_argument("--support", type=float, default=.9, help="Training exact-match share")
    parser.add_argument("--min-common", type=int, default=20, help="Minimum exact training matches")
    parser.add_argument("--top", type=int, default=10, help="Training stocks to trace in full")
    parser.add_argument("--chunk-size", type=int, default=100_000)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not (.5 < args.support <= 1 and args.min_common >= 1 and args.top >= 0 and args.chunk_size > 0):
        parser.error("Require 0.5 < support <= 1, min-common >= 1, top >= 0 and chunk-size > 0")
    out = args.out or Path("results/78_shanghai_refresh_groups") / args.csv.stem / args.session
    try:
        run(args.csv, out, args.session, args.chunk_size, args.state_cols, args.updates,
            args.support, args.min_common, args.top)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
