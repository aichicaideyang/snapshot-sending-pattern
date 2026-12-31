"""Split Shanghai refresh groups by ordinary push times and test the split out of sample."""

import argparse
import csv
import importlib
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage


SYNC = importlib.import_module("85_shanghai_group_sync")
ORDER = importlib.import_module("87_shanghai_group_order")
S = SYNC.SCAN
MS, STEP, PERIOD = S.MS, S.STEP, S.PERIOD
PARTS = ("train", "test")


def regular_tracks(index, members, span):
    """Keep local 3s timing evidence away from inferred group refreshes."""
    feed = index.feed
    full = np.sort(np.concatenate([feed.tracks.get(s, S.EMPTY) for s in members]))
    windows, _ = SYNC.majority_windows(full, len(members), span)
    centers = np.asarray([full[(i + j - 1) // 2] for i, j in windows], dtype=np.int64)
    result = {}
    for s in members:
        rows = index.raw.get(s, S.EMPTY)
        ordinary = (~feed.full[rows] & (feed.signal[rows] == S.NORMAL) & (feed.hits[rows] >= 2))
        t = np.unique(feed.time[rows[ordinary]])
        if len(centers):
            t = t[abs(t - centers[S.nearest(centers, t)]) > span]
        # Do not count either side of a remaining ambiguous doublet as a regular vote.
        if len(t) > 1:
            close = np.diff(t) <= STEP // 2
            t = t[~(np.r_[False, close] | np.r_[close, False])]
        result[s] = t
    return result


def paired_errors(a, b, period):
    """Match at most once in either direction. Do not charge an absent update as a lag."""
    if not len(a) or not len(b):
        return S.EMPTY
    j = S.nearest(b, a)
    # Use opposite tie directions so a consistent exact half-period offset
    # remains observable, even if both stocks print every cycle.
    reverse = len(a) - 1 - S.nearest(-a[::-1], -b)
    delta = abs(a - b[j])
    return delta[(reverse[j] == np.arange(len(a))) & (delta <= period // 2)]


def evidence(indices, groups, span, widths):
    """Use the old group only to define a candidate universe and mask its full refreshes."""
    records, counts = [], {p: {} for p in PARTS}
    for parent, (members, _, _) in groups.items():
        regular = {p: regular_tracks(indices[p], members, span) for p in PARTS}
        for p in PARTS:
            counts[p].update({s: len(t) for s, t in regular[p].items()})
        for a, b in combinations(sorted(members), 2):
            row = dict(parent_id=parent, stock_a=a, stock_b=b)
            for p in PARTS:
                tracks = indices[p].feed.tracks
                full = paired_errors(tracks.get(a, S.EMPTY), tracks.get(b, S.EMPTY), PERIOD)
                normal = paired_errors(regular[p][a], regular[p][b], STEP)
                row[p + "_full_common"] = len(full)
                row[p + "_full_hits"] = int((full <= span).sum())
                row[p + "_common"] = len(normal)
                for ms in widths:
                    row[f"{p}_{ms}ms"] = int((normal <= ms * MS).sum())
            records.append(row)
    return pd.DataFrame(records), counts


def scores(pairs, part, ms, minimum):
    """Both clocks must have enough comparisons. A missing score cannot form a link."""
    n = pairs[part + "_common"]
    m = pairs[part + "_full_common"]
    regular = (pairs[f"{part}_{ms}ms"] / n).where(n >= minimum)
    full = (pairs[part + "_full_hits"] / m).where(m >= minimum)
    return regular, full


def partition(groups, pairs, ms, minimum, support):
    """Complete linkage prevents A-B and B-C from overriding incompatible A-C."""
    regular, full = scores(pairs, "train", ms, minimum)
    quality = np.minimum(regular, full).fillna(-1)
    children, assigned = {}, {}
    for parent, block in pairs.groupby("parent_id", sort=True):
        members = groups[parent][0]
        # scipy's condensed distance order is combinations(sorted(members), 2).
        block = block.sort_values(["stock_a", "stock_b"])
        distances = 1 - quality.loc[block.index].to_numpy()
        tree = linkage(distances, method="complete")
        labels = dict(zip(sorted(members), fcluster(tree, 1 - support, criterion="distance")))
        buckets = defaultdict(list)
        for s in members:
            buckets[labels[s]].append(s)
        for names in buckets.values():
            if len(names) < 2:
                continue
            child = len(children) + 1
            children[child] = (parent, tuple(names))
            assigned.update(dict.fromkeys(names, child))
    return children, assigned


def compare_widths(groups, pairs, widths, minimum, support, selected):
    rows = []
    for ms in widths:
        children, assigned = partition(groups, pairs, ms, minimum, support)
        if ms == selected:
            chosen = children, assigned
        a, b = pairs.stock_a.map(assigned), pairs.stock_b.map(assigned)
        kept = a.eq(b)
        apart = a.notna() & b.notna() & ~kept
        normal, full = scores(pairs, "test", ms, minimum)
        valid = normal.notna() & full.notna()
        passed = (normal >= support) & (full >= support)
        sizes = [len(names) for _, names in children.values()]
        rows.append(dict(regular_ms=ms, groups=len(children), assigned=len(assigned),
                         parents_split=sum(n > 1 for n in Counter(x[0] for x in children.values()).values()),
                         min_size=min(sizes, default=0), median_size=np.median(sizes) if sizes else 0,
                         max_size=max(sizes, default=0), kept_pairs=int(kept.sum()),
                         kept_testable=int((kept & valid).sum()), kept_pass=int((kept & passed).sum()),
                         split_testable=int((apart & valid).sum()), split_pass=int((apart & passed).sum())))
    return pd.DataFrame(rows), chosen


def check_split(sequence, parts, lookup, stats, kind):
    """Test an old mismatch with the same reference restricted to each child."""
    stats[kind + "_bad"] += 1
    if len(lookup) < len(set(sequence)):
        stats[kind + "_partial"] += 1
        # Dropping a pending stock may itself erase the mismatch. Only compare
        # the assigned subset if it is still out of order before splitting.
        sequence = [i for i in sequence if i in lookup]
        if not sequence or SYNC.order_status(tuple(sorted(lookup)), sequence, True) != "mismatch":
            return
        kind += "_subset"
        stats[kind + "_bad"] += 1
    split = defaultdict(list)
    for i in sequence:
        split[lookup[i]].append(i)
    if all(SYNC.order_status(ref, split[g], True) in ("first_match", "later_match")
           for g, ref in parts.items()):
        stats[kind + "_fixed"] += 1


def order_audit(groups, children, pairs, baseline):
    """Compare the very same old rounds and old reference, without discarding hard stocks.

    Use training events separately to learn templates for the new, independent 85 replay.
    """
    buckets = defaultdict(dict)
    for child, (parent, names) in children.items():
        buckets[parent][child] = names
    rows = defaultdict(list)
    with (baseline / "rounds.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            rows[int(row["group_id"])].append(row)
    templates, reports = {}, []
    pairs["order_tested"] = pairs["reversed"] = 0
    for parent, (members, _, known) in groups.items():
        events = ORDER.decode(rows.get(parent, []), list(map(str, members)), known)
        rank = {s: i for i, s in enumerate(members, 1)}
        parts = {g: tuple(rank[s] for s in names) for g, names in buckets[parent].items()}
        lookup = {i: g for g, part in parts.items() for i in part}
        counts = {g: Counter() for g in parts}
        block = pairs[pairs.parent_id == parent]
        a = block.stock_a.map(rank).to_numpy()
        b = block.stock_b.map(rank).to_numpy()
        left, right = np.minimum(a, b), np.maximum(a, b)
        reversed_count = np.zeros(len(a), dtype=int)
        stats = dict(parent_id=parent, size=len(members), children=len(parts),
                     assigned=len(lookup), unresolved=len(members) - len(lookup),
                     test_rounds=0, raw_bad=0, raw_fixed=0, raw_partial=0,
                     phase_tested=0, phase_bad=0, phase_fixed=0, phase_partial=0,
                     raw_subset_bad=0, raw_subset_fixed=0, phase_subset_bad=0, phase_subset_fixed=0)
        for e in events:
            phase = e["phase"]
            if e["part"] == "train":
                split = defaultdict(list)
                for i in phase:
                    if i in lookup:
                        split[lookup[i]].append(i)
                for g, seq in split.items():
                    if len(seq) == len(parts[g]) == len(set(seq)):
                        counts[g][tuple(seq)] += 1
                continue
            stats["test_rounds"] += 1
            if not known or e["missing"]:
                continue
            if e["status"] == "mismatch":
                check_split(e["raw"], parts, lookup, stats, "raw")
            if e["phase_status"] not in ("ordered", "mismatch"):
                continue
            stats["phase_tested"] += 1
            if e["phase_status"] == "mismatch":
                check_split(phase, parts, lookup, stats, "phase")
                position = np.empty(len(members) + 1, dtype=int)
                position[phase] = np.arange(len(members))
                reversed_count += position[left] > position[right]
        pairs.loc[block.index, "order_tested"] = stats["phase_tested"]
        pairs.loc[block.index, "reversed"] = reversed_count
        for g, counter in counts.items():
            order, hits = counter.most_common(1)[0] if counter else (parts[g], 0)
            templates[g] = (tuple(members[i-1] for i in order), hits)
        reports.append(stats)
    return templates, pd.DataFrame(reports)


def write_rosters(out, feeds, groups, children, templates, assigned, counts, pairs, minimum, support, ms):
    """Write a roster accepted by 85 and 87, retaining a row for every unassigned stock."""
    parent_of = {s: g for g, (names, _, _) in groups.items() for s in names}
    reg, full = scores(pairs, "train", ms, minimum)

    def endpoints(mask):
        subset = pairs.loc[mask]
        return set(subset.stock_a) | set(subset.stock_b)

    comparable = endpoints(reg.notna())
    same_normal = endpoints(reg >= support)
    linked = endpoints((reg >= support) & (full >= support))
    root = {}
    with (out / "groups.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group_id", "parent_id", "seed", "size", "template", "template_hits",
                         "train_expected", "train_events", "test_expected", "test_events"])
        for g, (names, hits) in templates.items():
            seed = max(names, key=lambda s: len(feeds["train"].tracks[s]))
            root[g] = seed
            writer.writerow([g, children[g][0], seed, len(names), S.join(names), hits,
                             *[v for p in PARTS for v in (feeds[p].expected,
                                                         len(feeds[p].tracks.get(seed, S.EMPTY)))]])
    ids = sorted(set().union(*(f.tracks for f in feeds.values())))
    with (out / "by_stock.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["stock_id", "parent_id", "group_id", "status", "seed", "train_events",
                         "test_events", "train_regular", "test_regular"])
        for s in ids:
            g = assigned.get(s)
            if g:
                why = "assigned"
            elif s not in parent_of:
                why = "outside_83"
            elif counts["train"][s] < minimum:
                why = "few_regular"
            elif s not in comparable:
                why = "few_common"
            elif s not in same_normal:
                why = "different_regular"
            elif s not in linked:
                why = "insufficient_full_agreement"
            else:
                why = "no_complete_link"
            writer.writerow([s, parent_of.get(s), g, why, root.get(g),
                             *[len(feeds[p].tracks.get(s, S.EMPTY)) for p in PARTS],
                             *[counts[p].get(s) for p in PARTS]])


def ratio(n, total):
    return f"{n}/{total} ({n/total:.2%})" if total else "0/0"


def describe(groups, children, assigned, pairs, orders, sensitivity, ms, span_ms, minimum, support):
    total = sum(len(members) for members, _, _ in groups.values())
    lines = [f"83 原组={len(groups)}组 {total}股  全量≤{span_ms}ms  常规≤{ms}ms  "
             f"两项各至少可比{minimum}次且一致率≥{support:.1%}",
             f"重分={len(children)}组  已分={len(assigned)}/{total}股  待定={total-len(assigned)}股  "
             f"拆为多个子组的原组={(orders.children > 1).sum()}/{len(groups)}",
             "常规容差试算（毫秒 → 组数 / 已分股票数）  " +
             "   ".join(f"{r.regular_ms} → {r.groups}/{r.assigned}" for r in sensitivity.itertuples())]
    for kind, label in (("kept", "同组"), ("split", "拆开"), ("pending", "涉及待定")):
        sub = pairs[pairs.relation == kind]
        passed = (sub.test_result == "same").sum()
        tested = (sub.test_result != "insufficient").sum()
        lines.append(f"验证段{label} {len(sub)}对  两项均过线={ratio(passed, tested)}对  常规同刻="
                     f"{ratio(sub[f'test_{ms}ms'].sum(), sub.test_common.sum())}  "
                     f"全量同刻={ratio(sub.test_full_hits.sum(), sub.test_full_common.sum())}  "
                     f"原组内到达逆序={ratio(sub.reversed.sum(), sub.order_tested.sum())}")
    for key, label in (("raw", "85原始"), ("phase", "87阶段")):
        bad, fixed, pending = (orders[f"{key}_{k}"].sum() for k in ("bad", "fixed", "partial"))
        lines.append(f"固定原窗口与参考顺序  {label}乱序={bad}轮  其中有待定股={pending}轮  "
                     f"无待定股的轮次中拆分后均同序={ratio(fixed, bad-pending)}")
        if pending:
            lines.append("  含待定股的轮次中，限定相同已分股票后，乱序变同序=" +
                         ratio(orders[key + "_subset_fixed"].sum(), orders[key + "_subset_bad"].sum()))
    return lines


def run(path, source=None, out=None, regular_ms=20, span_ms=700, minimum=20, support=.90,
        session="continuous", order="auto", tol_ms=2000, chunk_size=200000):
    if (not 0 <= regular_ms < 1500 or not 0 <= span_ms <= 1000 or minimum < 2
            or not 0 < support <= 1 or not 0 <= tol_ms < 3000 or chunk_size < 1):
        raise ValueError("Check regular-ms 0..1499, span-ms 0..1000, min-common >=2, "
                         "support (0,1], tol-ms 0..2999 and positive chunk-size")
    default = Path("results/83_shanghai_head_scan") / path.stem / session / "20ms"
    rebuild = source is None and not (default / "groups.csv").exists()
    source = source or default
    out = out or Path("results/88_shanghai_regular_groups") / path.stem / session / source.name
    roster = out / f"regular_{regular_ms}ms"
    baseline = out / "original" / f"span_{span_ms}ms"
    validation = roster / f"span_{span_ms}ms"
    if source.resolve() in (out.resolve(), roster.resolve(), baseline.resolve(), validation.resolve()):
        raise ValueError("Choose an output directory separate from the 83 roster")
    if not rebuild and not (source / "groups.csv").is_file():
        raise ValueError(f"Missing script 83 groups.csv under {source}")
    data, ordering = S.read_feed(path, session, order, chunk_size)
    feeds = {p: S.Feed(data, bounds, tol_ms * MS)
             for p, bounds in zip(PARTS, S.intervals(data.ns.to_numpy()))}
    del data
    if not all(len(f.stock) for f in feeds.values()):
        raise ValueError("Need data in both segments used by 83")
    if rebuild:
        parents, _, _ = S.discover(feeds["train"], 20 * MS, 20, .90)
        groups = {g["group_id"]: (g["template"], g["seed"], bool(g["template_hits"])) for g in parents}
        if not groups:
            raise ValueError("Script 83 found no 20ms training groups")
    else:
        groups = SYNC.read_rosters(source, feeds)
    indices = {p: SYNC.Index(f) for p, f in feeds.items()}
    widths = sorted({0, 20, 50, 100, 200, regular_ms})
    pairs, counts = evidence(indices, groups, span_ms * MS, widths)
    sensitivity, (children, assigned) = compare_widths(groups, pairs, widths, minimum, support, regular_ms)
    a, b = pairs.stock_a.map(assigned), pairs.stock_b.map(assigned)
    pairs["relation"] = np.select([a.isna() | b.isna(), a.eq(b)], ["pending", "kept"], "split")
    for p in PARTS:
        normal, full = scores(pairs, p, regular_ms, minimum)
        pairs[p + "_result"] = np.select(
            [normal.isna() | full.isna(), full < support, normal < support],
            ["insufficient", "different_full", "different_regular"], "same")

    # Both comparisons reuse exactly the same raw feed. The first one also fixes
    # the original windows for attribution of each previously observed inversion.
    before = SYNC.report(groups, indices, span_ms * MS, baseline)
    templates, orders = order_audit(groups, children, pairs, baseline)
    roster.mkdir(parents=True, exist_ok=True)
    write_rosters(roster, feeds, groups, children, templates, assigned, counts, pairs, minimum, support, regular_ms)
    sensitivity.to_csv(out / "sensitivity.csv", index=False)
    orders.to_csv(roster / "by_parent.csv", index=False)
    pairs.to_csv(roster / "pairs.csv", index=False)
    lines = [f"83 名单={'按默认 20ms 重建' if rebuild else source}  顺序={ordering}  "
             f"建组段={S.stamp(feeds['train'].start)[:8]}  验证段={S.stamp(feeds['test'].start)[:8]}"]
    lines.extend(describe(groups, children, assigned, pairs, orders, sensitivity,
                          regular_ms, span_ms, minimum, support))
    lines.append("原名单独立定位（85）")
    lines.extend(before)
    if children:
        new_groups = SYNC.read_rosters(roster, feeds)
        lines.append("新名单独立定位（85，分组与轮次分母有变化）")
        lines.extend(SYNC.report(new_groups, indices, span_ms * MS, validation))
    else:
        lines.append("本次没有满足两项条件的组，所有原组成员均列为待定，未运行新名单检验。")
    text = "\n".join(lines) + "\n"
    (out / "diagnosis.txt").write_text(text, encoding="utf-8")
    print(text, end="")
    print(f"Saved to {roster}")
    return roster


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=Path("../data/3.csv"))
    parser.add_argument("--source", type=Path, help="83 roster directory, default 20ms or rebuild it")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--regular-ms", type=int, default=20, help="Regular timestamp tolerance")
    parser.add_argument("--span-ms", type=int, default=700, help="Full refresh span and exclusion radius")
    parser.add_argument("--min-common", dest="minimum", type=int, default=20)
    parser.add_argument("--support", type=float, default=.90)
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument("--order", choices=("auto", "clock", "file"), default="auto")
    parser.add_argument("--tol-ms", type=int, default=2000)
    parser.add_argument("--chunk-size", type=int, default=200000)
    try:
        run(**vars(parser.parse_args()))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
