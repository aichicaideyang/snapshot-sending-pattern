"""Group stocks only when their entire observed full-refresh timestamp sequences match."""

import argparse
import importlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


A = importlib.import_module("90_shanghai_row_audit")
V, S = A.V, A.S
SESSIONS = V.SESSIONS
WIDTHS = (0, 20, 200, 700)  # Diagnostic pair counts only. Groups always require zero error.


def raw_tracks(path, chunk_size):
    """Run 90's exact decision rule without requiring its intermediate files."""
    names, frame = V.read_times(path, chunk_size)
    full, candidate = defaultdict(list), defaultdict(list)
    for bounds in SESSIONS.values():
        feed = S.Feed(frame, bounds, V.RETURN_MS * S.MS)
        if not len(feed.stock):
            continue
        order = feed.by_time[np.argsort(feed.stock[feed.by_time], kind="stable")]
        stocks, starts = np.unique(feed.stock[order], return_index=True)
        for stock, rows in zip(stocks, np.split(order, starts[1:])):
            s = int(stock)
            t, _, _, _, label, *_ = A.decide(feed, s, rows)
            full[s].append(t[label == "full"])
            candidate[s].append(feed.tracks[s])
        del feed
    return names, [{s: np.concatenate(parts) for s, parts in d.items()} for d in (full, candidate)]


def labeled_tracks(path, chunk_size):
    """Read the two kinds of time evidence directly from an existing script 90 export."""
    names, frames = set(), []
    types = dict(stock_id="int64", time="string", session="string", label="string", candidate_89="string")
    with pd.read_csv(path, usecols=list(types), dtype=types, chunksize=chunk_size) as reader:
        for frame in reader:
            names.update(frame.stock_id.unique().tolist())
            frame = frame[frame.session.isin(SESSIONS) &
                          ((frame.label == "full") | (frame.candidate_89 == "full"))].copy()
            if frame.empty:
                continue
            inv, values = pd.factorize(frame.pop("time"))
            if (inv < 0).any():
                raise ValueError("Missing full timestamp in labels")
            frame["ns"] = np.array([S.BASE.parse_ns(x) for x in values], dtype=np.int64)[inv]
            frames.append(frame)
    if not names:
        raise ValueError("No stocks in input")
    if not frames:
        return sorted(names), [{}, {}]
    records = pd.concat(frames)
    return sorted(names), [{int(s): np.unique(g.ns.to_numpy())
                            for s, g in records[records[key] == "full"].groupby("stock_id")}
                           for key in ("label", "candidate_89")]


def within(t, part):
    start, end = SESSIONS[part]
    return t[(t >= start) & (t < end)]


def complete(t, parts):
    """A shared omission preserves equality but must fail the full-session coverage check."""
    tol = V.RETURN_MS * S.MS
    for part in parts:
        start, end = SESSIONS[part]
        half = within(t, part)
        if (len(half) != (end - start) // S.PERIOD or half[0] - start >= S.PERIOD + tol
                or end - half[-1] > S.PERIOD + tol or np.any(abs(np.diff(half) - S.PERIOD) > tol)):
            return False
    return True


def exact_groups(tracks, parts):
    """Compare every nanosecond, in both directions. Empty sessions cannot confirm a group."""
    buckets = defaultdict(list)
    for stock, t in tracks.items():
        if all(len(within(t, part)) for part in parts):
            buckets[t.tobytes()].append(stock)
    groups = sorted((sorted(v) for v in buckets.values() if len(v) > 1), key=lambda g: (-len(g), g[0]))
    membership, records = {}, []
    expected = sum((SESSIONS[p][1] - SESSIONS[p][0]) // S.PERIOD for p in parts)
    for gid, members in enumerate(groups, 1):
        ref = tracks[members[0]]
        if any(not np.array_equal(ref, tracks[s]) for s in members):
            raise AssertionError("Group contains different full times")
        membership.update(dict.fromkeys(members, gid))
        records.append([gid, len(members), len(ref), expected, int(complete(ref, parts)),
                        A.stamp(ref[0]), A.stamp(ref[-1]), S.join(members)])
    return membership, records, groups


def pair_diagnostics(tracks, candidates, members):
    """Count all-round matches at several precisions and explain singleton splits.

    Full events selected by 83 for one stock are >=15s apart. Thus +/-700ms
    windows are disjoint, and a peer contributes at most once per event.
    """
    stocks = list(tracks)
    sizes = np.array([len(tracks[s]) for s in stocks], dtype=np.int64)
    counts = dict.fromkeys(WIDTHS, 0)
    examples = []
    if len(stocks) < 2:
        return counts, examples
    radius = WIDTHS[-1] * S.MS
    if any(np.any(np.diff(t) <= 2 * radius) for t in tracks.values()):
        raise ValueError("Overlapping full events. Use the original raw data or script 90 labels.")
    times = np.concatenate(list(tracks.values()))
    order = np.argsort(times)
    owners = np.repeat(np.arange(len(stocks)), sizes)[order]
    times = times[order]
    for i, stock in enumerate(stocks):
        t = tracks[stock]
        left = np.searchsorted(times, t - radius)
        right = np.searchsorted(times, t + radius, side="right")
        lengths = right - left
        # Enumerate nearby events only, without materializing a market-wide pair matrix.
        src = np.repeat(np.arange(len(t)), lengths)
        dest = np.arange(len(src)) + (left - np.cumsum(lengths) + lengths)[src]
        errors = abs(times[dest] - t[src])
        peers = owners[dest]
        for width in WIDTHS:
            hits = np.bincount(peers[errors <= width * S.MS], minlength=len(stocks))
            if width == 0:
                exact = hits
            counts[width] += int(((hits[i+1:] == len(t)) & (sizes[i+1:] == len(t))).sum())
        if stock in members:
            continue
        hits[i] = 0
        if not hits.any():
            continue
        # Rank by intersection / union with 700ms pairing. Break ties by
        # exact matches, then stock_id. This ranking never alters a group.
        ratio = hits / (sizes + len(t) - hits)
        best = np.flatnonzero(ratio == ratio.max())
        j = best[exact[best].argmax()]
        peer = stocks[j]
        other = tracks[peer]
        matches = peers == j
        ia, ib = src[matches], np.searchsorted(other, times[dest[matches]])
        shifted = t[ia] != other[ib]
        a_only, b_only = np.delete(t, ia), np.delete(other, ib)
        first = []
        if shifted.any():
            k = np.flatnonzero(shifted)[0]
            a, b = t[ia[k]], other[ib[k]]
            first.append((min(a, b), "shift", A.stamp(a), A.stamp(b), (b-a)/S.MS))
        if len(a_only):
            first.append((a_only[0], "stock_only", A.stamp(a_only[0]), "", ""))
        if len(b_only):
            first.append((b_only[0], "peer_only", "", A.stamp(b_only[0]), ""))
        examples.append([stock, peer, len(t), len(other), int(exact[j]), int(shifted.sum()),
                         len(a_only), len(b_only), int(np.isin(a_only, candidates[peer]).sum()),
                         int(np.isin(b_only, candidates[stock]).sum()), *min(first)[1:]])
    return counts, examples


GROUP_FIELDS = ["group_id", "size", "rounds", "expected", "complete", "first", "last", "stock_ids"]
REVIEW_FIELDS = ["stock_id", "peer", "stock_rounds", "peer_rounds", "same_time", "shift_within_700ms",
                 "stock_only", "peer_only", "stock_only_peer_candidate", "peer_only_stock_candidate",
                 "first_difference", "stock_time", "peer_time", "peer_minus_stock_ms"]


def write_scope(out, name, names, data):
    parts = tuple(SESSIONS) if name == "day" else (name,)
    full, candidates = [{s: (d.get(s, S.EMPTY) if name == "day" else within(d.get(s, S.EMPTY), name))
                         for s in names} for d in data]
    membership, groups, rosters = exact_groups(full, parts)
    cand_ids, cand_groups, _ = exact_groups(candidates, parts)
    eligible = {s: t for s, t in full.items() if all(len(within(t, p)) for p in parts)}
    counts, examples = pair_diagnostics(eligible, candidates, membership)
    if counts[0] != sum(row[1] * (row[1]-1) // 2 for row in groups):
        raise AssertionError("Pairwise and sequence comparisons disagree")
    by_stock = []
    for s in names:
        status = "grouped" if s in membership else "singleton"
        if s not in eligible:
            status = "missing_session" if len(full[s]) else "no_full"
        by_stock.append([s, membership.get(s), status, len(full[s]), int(complete(full[s], parts)),
                         cand_ids.get(s), len(candidates[s])])
    out.mkdir(parents=True, exist_ok=True)
    V.write_csv(out / "groups.csv", GROUP_FIELDS, groups)
    V.write_csv(out / "candidate_groups.csv", GROUP_FIELDS, cand_groups)
    V.write_csv(out / "by_stock.csv", ["stock_id", "group_id", "status", "full_n", "complete",
                                       "candidate_group_id", "candidate_n"], by_stock)
    V.write_csv(out / "differences.csv", REVIEW_FIELDS, examples)
    V.write_csv(out / "rounds.csv", ["group_id", "round", "time"],
                ([gid, i, A.stamp(t)] for gid, group in enumerate(rosters, 1)
                 for i, t in enumerate(full[group[0]], 1)))
    title = {"am": "上午", "pm": "下午", "day": "全天"}[name]
    sizes = [row[1] for row in groups]
    singletons = len(eligible) - len(membership)
    shifted_only = sum(row[6] == row[7] == 0 for row in examples)
    lines = [f"{title}  全量时刻完全一致={len(groups)}组  覆盖={len(membership)}/{len(names)}股  "
             f"单股={singletons}  缺全量证据={len(names)-len(eligible)}",
             f"  轮数及间隔也完整={sum(row[4] for row in groups)}组  "
             f"组大小最小/中位/最大={min(sizes)}/{np.median(sizes):g}/{max(sizes)}" if sizes
             else "  无多股组",
             f"  89全量候选对照={len(cand_groups)}组  覆盖={len(cand_ids)}股",
             f"  单股对照  仅时间偏移={shifted_only}  含单边记录={len(examples)-shifted_only}  "
             f"700ms内无重合={singletons-len(examples)}",
             "  逐轮同刻的股票对数  " + "  ".join(f"{w}ms={n}" for w, n in counts.items())]
    return lines


def run(path, out=None, chunk_size=200000):
    if chunk_size < 1:
        raise ValueError("Use a positive chunk size")
    columns = pd.read_csv(path, nrows=0).columns
    labeled = {"session", "candidate_89", "label"}.issubset(columns)
    names, data = (labeled_tracks if labeled else raw_tracks)(path, chunk_size)
    source = "from_90" if labeled else path.stem
    out = out or Path("results/91_shanghai_full_groups") / source
    lines = ["同组要求所有已识别全量时刻逐个相等（0ms）。正容差仅统计股票对，不参与分组。"]
    for name in ("am", "pm", "day"):
        lines.extend(write_scope(out / name, name, names, data))
    text = "\n".join(lines) + "\n"
    (out / "diagnosis.txt").write_text(text, encoding="utf-8")
    print(text, end="")
    print(f"Saved to {out}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=Path("../data/3.csv"),
                        help="Raw daily CSV or script 90 labels.csv.gz")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--chunk-size", type=int, default=200000)
    try:
        run(**vars(parser.parse_args()))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
