"""Estimate Shanghai refresh phases and group active stocks first, checking every full push."""

import argparse
import csv
import importlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


S = importlib.import_module("83_shanghai_head_scan")
SECOND, PERIOD, MS = S.SECOND, S.PERIOD, S.MS
SESSIONS = S.BASE.SESSIONS
OPEN = SESSIONS["am"][0] // SECOND
# Two returns in the same whole-second slot cannot differ by more than
# one second from a 30s interval. A wider error can admit a neighboring
# regular print (e.g. 28.5s later) at the edge of the observed session.
RETURN_MS = 1000


def read_times(path, chunk_size, include_outside=False):
    """Retain the complete stock universe, including names seen only outside trading hours."""
    names, frames = set(), []
    types = {"stock_id": "int64", "time": "string"}
    with pd.read_csv(path, usecols=list(types), dtype=types, chunksize=chunk_size) as reader:
        for frame in reader:
            names.update(frame.stock_id.unique().tolist())
            inv, values = pd.factorize(frame.pop("time"))
            if (inv < 0).any():
                raise ValueError("Missing time")
            ns = np.array([S.BASE.parse_ns(x) for x in values], dtype=np.int64)[inv]
            frame["ns"] = ns
            if include_outside:
                frames.append(frame)
                continue
            keep = np.zeros(len(ns), dtype=bool)
            for start, end in SESSIONS.values():
                keep |= (ns >= start) & (ns < end)
            if keep.any():
                frames.append(frame[keep])
    if not names:
        raise ValueError("No stocks in input")
    empty = pd.DataFrame(columns=["stock_id", "ns"], dtype="int64")
    return sorted(names), pd.concat(frames) if frames else empty


def extract(feed, stock, rows):
    """Prefer local cadence evidence. A sparse residual can still supply a tentative phase."""
    t, first, multiplicity = np.unique(feed.time[rows], return_index=True, return_counts=True)
    unique = rows[first]
    # Include even isolated selected events in the synchrony test. Removing
    # one extra event from a single stock could manufacture perfect agreement.
    full = feed.tracks[stock]
    recurring = S.recurring_times(full, feed.tol)
    # Count a stock/time only once. A repeated full timestamp is not by itself
    # evidence that the stock also had a regular update at the same instant.
    other = ~feed.full[unique] & (multiplicity == 1)
    regular = t[other & (feed.signal[unique] == S.NORMAL) & (feed.hits[unique] >= 2)]
    weak = False
    if not len(regular) and len(full):
        # Do not require two illiquid stocks to trade together. Retain isolated
        # residuals, except likely missed returns of the full refresh clock.
        residual = t[other]
        gap = abs(residual - full[S.nearest(full, residual)])
        offset = abs((gap + PERIOD // 2) % PERIOD - PERIOD // 2)
        regular = residual[(gap < PERIOD // 2) | (offset > feed.tol)]
        weak = bool(len(regular))
    leftover = t[~feed.full[unique] & ~np.isin(t, regular, assume_unique=True)]
    repeated = np.flatnonzero(multiplicity > 1)
    return dict(raw=len(rows), times=t, regular=regular, full=full, weak=weak,
                recurring=len(recurring), other=leftover,
                repeats={int(t[i]): int(multiplicity[i]) for i in repeated})


def session_profiles(frame, bounds, tolerance):
    feed = S.Feed(frame, bounds, tolerance)
    if not len(feed.stock):
        return {}
    order = feed.by_time[np.argsort(feed.stock[feed.by_time], kind="stable")]
    stocks, first = np.unique(feed.stock[order], return_index=True)
    return {int(s): extract(feed, int(s), rows)
            for s, rows in zip(stocks, np.split(order, first[1:]))}


def label(s):
    return "" if s is None else f"09:30:{s:02d}"


def estimate(times, period, band):
    """Accept one second or a single narrow cluster crossing a second, never a majority alone."""
    cycle = period * SECOND
    phase = (times - OPEN * SECOND) % cycle
    sec = phase // SECOND
    counts = np.bincount(sec, minlength=period)
    bins = np.flatnonzero(counts)
    winners = np.flatnonzero(counts == counts.max()) if len(times) else []
    mode = int(winners[0]) if len(winners) == 1 else None
    slot, center, width, limits = None, None, None, None
    if len(bins) == 1:
        slot = int(bins[0])
        center = int(np.median(phase))
        width = int(np.ptp(phase))
        limits = (int(phase.min()), int(phase.max()))
    elif len(bins) == 2 and bins[1] - bins[0] in (1, period - 1):
        # Wrap 02.990 and 00.010 across the end of the regular cycle, and
        # likewise 29.990 and 00.010 for the full cycle.
        edge = 0 if bins[1] - bins[0] == period - 1 else int(bins[1])
        delta = (phase - edge * SECOND + cycle // 2) % cycle - cycle // 2
        width = int(np.ptp(delta))
        if width <= band:
            slot = edge
            center = (edge * SECOND + int(np.median(delta))) % cycle
            limits = (edge * SECOND + int(delta.min()), edge * SECOND + int(delta.max()))
    if not len(times):
        status = "missing"
    elif len(times) == 1:
        status = "single"
    elif slot is None:
        status = "mixed"
    elif times[-1] - times[0] < cycle - SECOND:
        status = "one_cycle"
    else:
        status = "boundary" if len(bins) == 2 else "one_slot"
    return dict(counts=counts, seconds=sec, mode=mode, slot=slot, center=center,
                width=width, status=status, limits=limits)


def rate(n, total):
    return "" if not total else round(n / total, 6)


def fits(times, period, est, band):
    """Audit leftover records without promoting any of them to confirmed full pushes."""
    cycle = period * SECOND
    phase = (times - OPEN * SECOND) % cycle
    lo, hi = est["limits"]
    same_slot = (est["status"] == "one_slot") & (phase // SECOND == est["slot"])
    aligned = (phase - lo + cycle // 2) % cycle - cycle // 2 + lo
    return same_slot | (np.maximum(aligned, hi) - np.minimum(aligned, lo) <= band)


RESOLVED = ("one_slot", "boundary")


def summarize(stock, samples, band, scope="continuous"):
    """Require both clocks to be independently identifiable before any stock comparison."""
    row = dict(stock_id=stock, snapshots=sum(p["raw"] for p in samples.values()))
    row["regular_sparse_n"] = sum(len(p["regular"]) for p in samples.values() if p["weak"])
    row["full_recurring_n"] = sum(p["recurring"] for p in samples.values())
    hist, issues, estimates = [], [], {}
    if not row["snapshots"]:
        issues.append("outside_" + scope)
    for kind, period in (("regular", 3), ("full", 30)):
        series = np.concatenate([p[kind] for p in samples.values()]) if samples else S.EMPTY
        est = estimates[kind] = estimate(series, period, band)
        counts, mode, status = est["counts"], est["mode"], est["status"]
        if status in RESOLVED:
            if kind == "full" and not row["full_recurring_n"]:
                status = "no_30s_return"
            if kind == "regular" and len(series) == row["regular_sparse_n"]:
                # A second sparse sequence repeating only every 30s does not
                # independently establish which sequence is the ordinary clock.
                if estimate(series, 30, band)["slot"] is not None:
                    status = "only_30s"
        if status not in RESOLVED:
            issues.append(f"{kind}_{status}")
        slot = est["slot"] if status in RESOLVED else None
        row[kind + "_status"] = status
        row[kind + "_n"] = len(series)
        row[kind + "_first"] = S.stamp(series[0])[:8] if len(series) else ""
        fold = 3 if kind == "regular" else 60
        row[kind + "_time"] = label(int(series[0] // SECOND - OPEN) % fold) if len(series) else ""
        row[kind + "_mode"] = label(mode)
        row[kind + "_mode_share"] = rate(int(counts.max()), len(series))
        row[kind + "_off_mode_n"] = len(series) - int(counts.max()) if mode is not None else None
        row[kind + "_phase_s"] = slot
        row[kind + "_phase"] = label(slot)
        row[kind + "_center_ms"] = est["center"] / MS if slot is not None else None
        row[kind + "_width_ms"] = est["width"] / MS if est["width"] is not None else None
        row[kind + "_example"] = ""
        if status == "mixed":
            ref = mode if mode is not None else est["seconds"][0]
            row[kind + "_example"] = S.stamp(series[est["seconds"] != ref][0])
        if kind == "full":
            row["full_phase_plus_30"] = label(slot + 30 if slot is not None else None)
        else:
            for i, count in enumerate(counts):
                row[f"regular_{i}_n"] = int(count)
                row[f"regular_{i}_share"] = rate(int(count), len(series))
            row["regular_one_slot"] = int(np.count_nonzero(counts) == 1) if len(series) else ""
        for i, n in enumerate(counts):
            if n or kind == "regular":
                first = S.stamp(series[est["seconds"] == i][0]) if n else ""
                hist.append([stock, kind, i, label(i), int(n), len(series), rate(int(n), len(series)), first])

    row["other_n"] = sum(len(p["other"]) for p in samples.values())
    row["unexplained_n"], row["unexplained_example"] = None, ""
    if not issues:
        # Do not certify perfect agreement just by dropping all weak rows.
        other = np.concatenate([p["other"] for p in samples.values()])
        explained = fits(other, 3, estimates["regular"], band) | fits(other, 30, estimates["full"], band)
        row["unexplained_n"] = int((~explained).sum())
        if not explained.all():
            row["unexplained_example"] = S.stamp(other[~explained][0])
            issues.append("unexplained")
    row["review"] = "|".join(issues)
    row["ready"] = int(not issues)
    return row, hist


def compare_sessions(day, halves):
    """Attribute each daily mixed clock once. A single print cannot prove a shift."""
    for part, half in halves.items():
        for key in ("ready", "review", "group_id"):
            if key in half:
                day[f"{part}_{key}"] = half[key]
        for kind in ("regular", "full"):
            for field in ("status", "phase", "n", "mode_share", "off_mode_n", "example"):
                day[f"{part}_{kind}_{field}"] = half[f"{kind}_{field}"]
    for kind in ("regular", "full"):
        key = kind + "_status"
        source = ""
        if day[key] == "mixed":
            am, pm = halves["am"][key], halves["pm"][key]
            if am == pm == "mixed":
                source = "both"
            elif "mixed" in (am, pm):
                source = "am" if am == "mixed" else "pm"
            elif am in RESOLVED and pm in RESOLVED:
                source = "combined"
            else:
                source = "insufficient"
        day[kind + "_mixed_source"] = source


def compatible(a, b, kind, tolerance_ms):
    """Compare seconds, allowing small offsets across an integer or cycle boundary."""
    slot = kind + "_phase_s"
    if a[slot] == b[slot]:
        return True
    cycle_ms = 3000 if kind == "regular" else 30000
    diff = abs(a[kind + "_center_ms"] - b[kind + "_center_ms"])
    return min(diff, cycle_ms - diff) <= tolerance_ms


def unmatched(a, b, span):
    """Two selected full candidates of one stock are always separated by at least 15s."""
    return a[abs(a - b[S.nearest(b, a)]) > span]


def review_split(row, choices, tracks, raw, span):
    """Explain a rejected merge against the closest compatible earlier seed."""
    stock = row["stock_id"]
    t = tracks[stock]
    best = None
    for group in choices:
        seed = group["members"][0]["stock_id"]
        anchor = tracks[seed]
        missing = unmatched(anchor, t, span)
        extra = unmatched(t, anchor, span)
        score = (len(missing) + len(extra), -len(anchor))
        if best is None or score < best[0]:
            best = score, group, seed, missing, extra
    _, group, seed, missing, extra = best
    if len(missing) or len(extra):
        reason = "unmatched_full"
        first = min(x[0] for x in (missing, extra) if len(x))
    else:
        # The stock matches the seed but would make the group too wide.
        width = np.maximum(group["hi"], t) - np.minimum(group["lo"], t)
        reason = "group_span"
        first = tracks[seed][np.flatnonzero(width > span)[0]]
    return [stock, seed, reason, len(t) - len(extra), len(missing),
            len(unmatched(missing, raw[stock], span)), len(extra),
            len(unmatched(extra, raw[seed], span)), S.stamp(first)]


def partition(rows, tracks, raw, boundary_ms, span_ms):
    """Active seeds first. Every member must fit the entire group's observed full track."""
    span = span_ms * MS
    groups, splits = [], []

    def activity(r):
        return (r["regular_sparse_n"] - r["regular_n"], -r["regular_n"],
                -r["full_recurring_n"], r["stock_id"])

    for row in sorted(rows, key=activity):
        row.update(group_id=None, seed=None, size=None, role="unresolved")
        if not row["ready"]:
            continue
        t = tracks[row["stock_id"]]
        rejected = []
        for group in groups:
            seed = group["members"][0]
            if not (compatible(row, seed, "regular", boundary_ms)
                    and compatible(row, seed, "full", boundary_ms)):
                continue
            # Equal length + sorted one-to-one matches forbid extra rounds in
            # either direction. Do not compare just the intersection of rounds.
            if len(t) == len(group["lo"]):
                lo, hi = np.minimum(group["lo"], t), np.maximum(group["hi"], t)
                if np.all(hi - lo <= span):
                    group.update(lo=lo, hi=hi)
                    group["members"].append(row)
                    break
            rejected.append(group)
        else:
            if rejected:
                splits.append(review_split(row, rejected, tracks, raw, span))
            groups.append(dict(lo=t, hi=t, members=[row]))

    records = []
    for gid, group in enumerate(groups, 1):
        members = group["members"]
        seed = members[0]
        for i, row in enumerate(members):
            role = "singleton" if len(members) == 1 else ("member" if i else "seed")
            row.update(group_id=gid, seed=seed["stock_id"], size=len(members), role=role)
        records.append([gid, seed["stock_id"], len(members), label(seed["regular_phase_s"]),
                        label(seed["full_phase_s"]), seed["full_phase_plus_30"], len(group["lo"]),
                        int(np.max(group["hi"] - group["lo"])) / MS,
                        sum(bool(r["regular_sparse_n"]) for r in members),
                        S.join(r["stock_id"] for r in members)])
    return records, splits


def write_csv(path, header, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(records)


def report(rows, groups, splits, boundary_ms, span_ms, scope):
    ready = [r for r in rows if r["ready"]]
    sparse = [r for r in rows if r["regular_sparse_n"]]
    name = {"continuous": "全天", "am": "上午", "pm": "下午"}[scope]
    lines = [f"{name}逐股检查  共{len(rows)}股  跨秒总跨度上限={boundary_ms}ms"]
    for kind, name in (("regular", "常规"), ("full", "全量")):
        c = Counter(r[kind + "_status"] for r in rows)
        lines.append(f"{name}  唯一={c['one_slot']+c['boundary']}/{len(rows)}  "
                     f"同一秒位={c['one_slot']}  跨秒集中={c['boundary']}  多秒位={c['mixed']}  "
                     f"缺记录={c['missing']}  仅一次={c['single']}  "
                     f"周期证据不足={c['one_cycle']+c['no_30s_return']+c['only_30s']}")
    slots = Counter(r["regular_phase_s"] for r in rows)
    lines.append("常规秒位  " + "  ".join(f"{i}秒={slots[i]}股" for i in range(3)))
    lines.append(f"两项明确且无未解释记录={len(ready)}/{len(rows)}  待查={len(rows)-len(ready)}  "
                 f"其中有未解释记录={sum(bool(r['unexplained_n']) for r in rows)}")
    lines.append(f"用到稀疏常规记录={len(sparse)}股  其中通过={sum(r['ready'] for r in sparse)}股")
    if groups is not None:
        keys = {(r["regular_phase_s"], r["full_phase_s"]) for r in ready}
        sizes = [g[2] for g in groups if g[2] > 1]
        lines.append(f"通过股票的秒位组合={len(keys)}种  每轮全量跨度上限={span_ms}ms")
        lines.append(f"逐轮核对  多股组={len(sizes)}  覆盖={sum(sizes)}股  单股={len(groups)-len(sizes)}  "
                     f"最大组={max(sizes, default=0)}股  有同秒位队头但未通过同步检查={len(splits)}股")
    return "\n".join(lines) + "\n"


def session_report(rows, sessions):
    lines = []
    for part, name in (("am", "上午"), ("pm", "下午")):
        active = [r for r in sessions[part].values() if r["snapshots"]]
        lines.append(f"{name}  有记录={len(active)}股  通过={sum(r['ready'] for r in active)}股")
        for kind, title in (("regular", "常规"), ("full", "全量")):
            mixed = [r for r in active if r[kind + "_status"] == "mixed"]
            resolved = sum(r[kind + "_status"] in RESOLVED for r in active)
            one = sum(r[kind + "_off_mode_n"] == 1 for r in mixed)
            lines.append(f"  {title}  唯一={resolved}  mixed={len(mixed)}  其中仅1条偏离众数={one}")
    for kind, title in (("regular", "常规"), ("full", "全量")):
        c = Counter(r[kind + "_mixed_source"] for r in rows if r[kind + "_status"] == "mixed")
        lines.append(f"全天{title} mixed={sum(c.values())}  两段各自明确合并才混={c['combined']}  "
                     f"仅上午混={c['am']}  仅下午混={c['pm']}  两段都混={c['both']}  分段证据不足={c['insufficient']}")
    return "\n".join(lines) + "\n"


def analyze_scope(names, profiles, out, scope, boundary_ms, span_ms, audit_only, sessions=None):
    """Use the same gates and a fresh group assignment for each selected time range."""
    rows, histogram, tracks, raw = [], [], {}, {}
    for stock in names:
        samples = {p: d[stock] for p, d in profiles.items() if stock in d}
        row, hist = summarize(stock, samples, boundary_ms * MS, scope)
        if sessions is not None:
            compare_sessions(row, {p: d[stock] for p, d in sessions.items()})
        rows.append(row)
        histogram.extend(hist)
        if row["ready"] and not audit_only:
            tracks[stock] = np.concatenate([p["full"] for p in samples.values()])
            raw[stock] = np.concatenate([p["times"] for p in samples.values()])
    out.mkdir(parents=True, exist_ok=True)
    groups = splits = None
    header = ["stock_id", "ready", "review", "regular_status", "full_status",
              "regular_phase", "full_phase", "full_phase_plus_30", "regular_time", "full_time",
              "regular_0_n", "regular_1_n", "regular_2_n", "regular_n", "full_n"]
    if sessions is not None:
        header[5:5] = ["regular_mixed_source", "full_mixed_source", "am_ready", "pm_ready"]
    if not audit_only:
        groups, splits = partition(rows, tracks, raw, boundary_ms, span_ms)
        header[2:2] = ["group_id", "seed", "size", "role"]
        write_csv(out / "groups.csv",
                  ["group_id", "seed", "size", "regular_phase", "full_phase", "full_phase_plus_30",
                   "observed_rounds", "max_span_ms", "sparse_stocks", "stock_ids"], groups)
        write_csv(out / "sync_review.csv",
                  ["stock_id", "seed", "reason", "both", "seed_only", "stock_absent",
                   "stock_only", "seed_absent", "first_problem"], splits)
    header.extend(k for k in rows[0] if k not in header)
    write_csv(out / "by_stock.csv", header, ([r[k] for k in header] for r in rows))
    write_csv(out / "review.csv", header, ([r[k] for k in header] for r in rows if not r["ready"]))
    write_csv(out / "phase_counts.csv",
              ["stock_id", "kind", "phase_s", "time", "count", "total", "share", "first_example"], histogram)
    text = report(rows, groups, splits, boundary_ms, span_ms, scope)
    if sessions is not None:
        text += session_report(rows, sessions)
        print(text, end="")
    (out / "diagnosis.txt").write_text(text, encoding="utf-8")
    return {r["stock_id"]: r for r in rows}


def time_pages(names, profiles, out, band):
    """Write two offline files. Both open on the same stock, even if just one half is mixed."""
    summaries = {}
    for part, data in profiles.items():
        summaries[part] = {s: summarize(s, {part: data[s]} if s in data else {}, band, part)[0]
                           for s in names}

    def preference(stock):
        rows = [d[stock] for d in summaries.values()]
        mixed = [sum(r[k + "_status"] == "mixed" for k in ("regular", "full")) for r in rows]
        return (sum(bool(r["regular_n"] and r["full_n"]) for r in rows),
                min(mixed), sum(mixed), min(r["regular_n"] for r in rows), -stock)

    focus = max(names, key=preference)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    out.mkdir(parents=True, exist_ok=True)
    for part, title in (("am", "上午"), ("pm", "下午")):
        path = out / f"{part}_times.html"
        hours = " – ".join(S.stamp(t)[:5] for t in SESSIONS[part])
        page = template.replace("__PART__", title).replace("__HOURS__", hours)
        before, after = page.replace("__FOCUS__", str(focus)).split("__SERIES__")
        with path.open("w", encoding="utf-8") as f:
            f.write(before)
            # Parse just the chosen stock in the browser. Exact integer ns since
            # midnight fit JS numbers. Use ms when this loses no information.
            for stock in names:
                sample = profiles[part].get(stock, {})
                row = summaries[part][stock]
                unit = MS if np.all(sample.get("times", S.EMPTY) % MS == 0) else 1
                data = {key: (sample.get(key, S.EMPTY) // unit).tolist() for key in ("regular", "full", "other")}
                data.update(unit=unit, repeats=sample.get("repeats", {}), weak=sample.get("weak", False),
                            regular_status=row["regular_status"], full_status=row["full_status"])
                payload = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
                f.write(f'<script type="application/json" id="s{stock}">{payload}</script>\n')
            f.write(after)
        print(f"{title}  {path}")
    print(f"默认显示股票 {focus}，共 {len(names)} 只。")
    return out


def run(path, out=None, tol_ms=RETURN_MS, chunk_size=200000, boundary_ms=200, span_ms=700,
        audit_only=False, times_only=False, stock=None):
    if not 0 <= tol_ms < 3000 or chunk_size < 1 or not 0 <= boundary_ms < 1000 or not 0 <= span_ms <= 1000:
        raise ValueError("Use tol-ms 0..2999, boundary-ms 0..999, span-ms 0..1000 and positive chunk-size")
    names, frame = read_times(path, chunk_size)
    if stock is not None and stock not in names:
        raise ValueError(f"Unknown stock_id {stock}")
    if audit_only and (times_only or stock is not None):
        raise ValueError("Use --audit-only separately from --times-only or --stock")
    # Filter the export only after detection. The full feed supplies same-time evidence.
    profiles = {p: session_profiles(frame, bounds, tol_ms * MS) for p, bounds in SESSIONS.items()}
    del frame
    if times_only or stock is not None:
        folder = "times" if stock is None else f"stock_{stock}"
        out = out or Path("results/89_shanghai_stock_phases") / path.stem / folder
        return time_pages(names if stock is None else [stock], profiles, out, boundary_ms * MS)
    out = out or Path("results/89_shanghai_stock_phases") / path.stem / "continuous"
    if audit_only:
        out = out / "audit"
    sessions = {}
    for part, data in profiles.items():
        sessions[part] = analyze_scope(names, {part: data}, out / part, part, boundary_ms, span_ms, audit_only)
    analyze_scope(names, profiles, out, "continuous", boundary_ms, span_ms, audit_only, sessions)
    print(f"Saved to {out}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=Path("../data/3.csv"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--audit-only", action="store_true", help="Check individual clocks only, under audit/")
    parser.add_argument("--times-only", action="store_true", help="Write am_times.html and pm_times.html only")
    parser.add_argument("--stock", type=int, help="Export just this stock_id, implies --times-only")
    parser.add_argument("--boundary-ms", type=int, default=200, help="Total allowed cross-second jitter (200)")
    parser.add_argument("--span-ms", type=int, default=700, help="Maximum full group span per round (700)")
    parser.add_argument("--tol-ms", type=int, default=RETURN_MS, help="Tolerance for 30s returns (1000)")
    parser.add_argument("--chunk-size", type=int, default=200000)
    try:
        run(**vars(parser.parse_args()))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
