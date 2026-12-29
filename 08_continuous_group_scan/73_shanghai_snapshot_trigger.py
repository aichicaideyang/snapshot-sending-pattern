"""Check Shanghai snapshot timing on the original one-day CSV, before bucketing."""

import argparse
import csv
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


SECOND = 1_000_000_000
STEP = 3 * SECOND
SESSIONS = {
    "am": (34200 * SECOND, 41400 * SECOND),  # 09:30 to 11:30
    "pm": (46800 * SECOND, 53820 * SECOND),  # 13:00 to 14:57
}
STATE = ["cum_volume", "cum_amount", "last_price"] + [
    f"{side}{level}{field}"
    for side in ("bid", "ask") for level in range(1, 6) for field in ("p", "q")
]
LABELS = ("unknown", "changed", "unchanged")
TIME = re.compile(r"(\d{1,2})[.:](\d{2})[.:](\d{2})(?:[.:](\d{1,9}))?")


def parse_ns(value):
    match = TIME.fullmatch(str(value).strip())
    if match:
        h, m, s = map(int, match.groups()[:3])
        if h < 24 and m < 60 and s < 60:
            return ((h * 60 + m) * 60 + s) * SECOND + int((match[4] or "").ljust(9, "0"))
    raise ValueError(f"Invalid time {value!r}, expected HH:MM:SS[.fff] or HH.MM.SS[.fff]")


def stamp(ns):
    seconds, frac = divmod(int(ns), SECOND)
    return f"{seconds // 3600:02}:{seconds // 60 % 60:02}:{seconds % 60:02}.{frac:09}"


def spool(file, path, fields, chunk_size):
    """Index chunks by stock on disk. Neither CSV order nor unique timestamps are assumed."""
    index = defaultdict(list)
    types = {"stock_id": "int64", "time": "string", **dict.fromkeys(fields, "float64")}
    with pd.read_csv(path, usecols=list(types), dtype=types, chunksize=chunk_size) as reader:
        for chunk in reader:
            codes, unique = pd.factorize(chunk["time"])
            if (codes < 0).any():
                raise ValueError(f"{path}: missing time")
            times = np.array([parse_ns(t) for t in unique], dtype=np.int64)[codes]
            stocks = chunk["stock_id"].to_numpy()
            order = np.argsort(stocks, kind="stable")
            # All intraday nanoseconds are below 2**53, exact in this numeric buffer.
            rows = np.column_stack([times, chunk[fields].to_numpy(dtype="float64")])[order]
            ids, counts = np.unique(stocks[order], return_counts=True)
            pos = file.tell()
            for stock, count in zip(ids, counts):
                index[int(stock)].append((pos, int(count)))
                pos += int(count) * rows.shape[1] * rows.itemsize
            file.write(np.ascontiguousarray(rows))
    return index


def load_stock(file, blocks, width):
    rows = np.empty((sum(n for _, n in blocks), width), dtype=np.float64)
    i = 0
    for pos, n in blocks:
        file.seek(pos)
        file.readinto(rows[i:i + n])
        i += n
    return rows[np.argsort(rows[:, 0], kind="stable")]


def classify(values, counts):
    """Compare only unique endpoints. Missing fields cannot demonstrate equality."""
    labels = np.zeros(len(counts), dtype=np.int8)
    if values.shape[1] and len(values) > 1:
        left, right = values[:-1], values[1:]
        known = np.isfinite(left) & np.isfinite(right)
        changed = np.any(known & (left != right), axis=1)
        unique = (counts[1:] == 1) & (counts[:-1] == 1)
        labels[1:] = np.select([unique & changed, unique & known.all(axis=1)], [1, 2])
    return labels


def check_gaps(stock, session, rows, tol, hist, exceptions):
    ts, first, counts = np.unique(rows[:, 0].astype(np.int64), return_index=True,
                                  return_counts=True)
    state = classify(rows[first, 1:], counts)
    gaps = np.diff(ts)
    # Histogram on unrounded exchange times, independent of the 3s window test.
    for label, name in enumerate(LABELS):
        hist[name].update(gaps[state[1:] == label].tolist())
    residual = np.abs((gaps + STEP // 2) % STEP - STEP // 2)
    same = state[1:] == 2
    near_three = np.abs(gaps - STEP) <= tol
    stats = dict(
        rows=len(rows), instants=len(ts), duplicate_rows=len(rows) - len(ts),
        pairs=len(gaps), changed=int((state == 1).sum()), unchanged=int(same.sum()),
        unknown=int((state[1:] == 0).sum()),
        near_3s=int(near_three.sum()),
        changed_near_3s=int(((state[1:] == 1) & near_three).sum()),
        unchanged_near_3s=int((same & near_three).sum()),
        multiple_3s=int(((gaps >= STEP - tol) & (residual <= tol)).sum()),
        shorter_than_3s=int((gaps < STEP - tol).sum()),
        max_gap_s=int(gaps.max()) / SECOND if len(gaps) else None,
    )
    for sec in (30, 60):
        target = sec * SECOND
        near = np.abs(gaps - target) <= tol
        late = gaps > target + tol
        stats.update({
            f"exact_{sec}s": int((gaps == target).sum()),
            f"near_{sec}s": int(near.sum()),
            f"over_{sec}s": int(late.sum()),
            f"unchanged_near_{sec}s": int((same & near).sum()),
            f"unchanged_over_{sec}s": int((same & late).sum()),
        })
    for i in np.flatnonzero(counts > 1):
        exceptions.writerow([stock, session, "same_time", "", stamp(ts[i]), 0, counts[i], "unknown"])
    for i in np.flatnonzero(gaps > 30 * SECOND + tol):
        exceptions.writerow([stock, session, "over_30s", stamp(ts[i]), stamp(ts[i + 1]),
                             gaps[i] / SECOND, counts[i + 1], LABELS[state[i + 1]]])
    return stats, ts, counts, state


def check_windows(ts, counts, state, updates, start, end, offset, phases):
    """Count raw records in fixed 3s windows, retaining duplicates and missing windows."""
    start += offset
    n = (end - start) // STEP
    stop = start + n * STEP
    keep = (ts >= start) & (ts < stop)
    idx = (ts[keep] - start) // STEP
    snaps = np.bincount(idx, weights=counts[keep], minlength=n).astype(np.int64)
    stats = dict(occupied_windows=int((snaps > 0).sum()), multi_windows=int((snaps > 1).sum()))
    if len(idx):
        # Interior windows only, so first/last observations cannot inflate coverage.
        valid = np.arange(idx[0] + 1, idx[-1])
        phases[:, 0] += np.bincount(valid % 20, minlength=20)
        phases[:, 1] += np.bincount(valid[snaps[valid] > 0] % 20, minlength=20)
        unchanged = idx[(state[keep] == 2) & (snaps[idx] == 1) & (idx > idx[0]) & (idx < idx[-1])]
        phases[:, 2] += np.bincount(unchanged % 20, minlength=20)
    if updates is not None:
        events = updates[(updates >= start) & (updates < stop)]
        uidx = (events - start) // STEP
        active = np.unique(uidx)
        one = active[snaps[active] == 1]
        # A snapshot earlier than the last update in the same window cannot cover it.
        last_event = np.zeros(n, dtype=np.int64)
        last_snap = np.zeros(n, dtype=np.int64)
        np.maximum.at(last_event, uidx, events)
        np.maximum.at(last_snap, idx, ts[keep])
        stats.update(
            update_windows=len(active),
            update_missing=int((snaps[active] == 0).sum()),
            update_one=len(one),
            update_multi=int((snaps[active] > 1).sum()),
            one_before_last_update=int((last_snap[one] < last_event[one]).sum()),
        )
        # A separate, phase-independent latency check. Right-censor the session tail.
        eligible = updates[updates + STEP < end]
        next_i = np.searchsorted(ts, eligible)
        next_ts = np.append(ts, end + STEP)[next_i]
        stats.update(tested_updates=len(eligible),
                     no_snapshot_within_3s=int((next_ts - eligible > STEP).sum()))
    return stats


def summarize(rows, session):
    selected = [r for r in rows if session == "continuous" or r["session"] == session]
    totals = dict(session=session, stocks=len({r["stock_id"] for r in selected if r["rows"]}))
    for key in selected[0]:
        if key not in ("stock_id", "session", "max_gap_s"):
            totals[key] = sum(r[key] for r in selected)
    totals["max_gap_s"] = max((r["max_gap_s"] for r in selected if r["pairs"]), default=None)
    for sec in (30, 60):
        totals[f"stocks_over_{sec}s"] = len({
            r["stock_id"] for r in selected if r[f"over_{sec}s"]
        })
    return totals


def ratio(num, den):
    return f"{num}/{den} ({num / den:.2%})" if den else "n/a (0 tested)"


def plot_timing(hist, table, target):
    """Plot native gaps independently of the fixed 3s window diagnostics."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, (gaps, phase) = plt.subplots(2, 1, figsize=(11, 6.5), constrained_layout=True)
    bins = np.arange(-0.125, 66.2, 0.25)
    for label, color, dx in zip(LABELS, ("#7d8390", "#216c96", "#c56619"), (0, -0.08, 0.08)):
        if not hist[label]:
            continue
        x = np.array(list(hist[label])) / SECOND
        y, _ = np.histogram(x, bins, weights=list(hist[label].values()))
        used = y > 0
        if used.any():
            gaps.vlines(bins[:-1][used] + 0.125 + dx, 0.7, y[used], color=color, lw=1.6, label=label)
    for sec in (30, 60):
        gaps.axvline(sec, color="#323b4b", ls="--", lw=1, zorder=0)
    gaps.set(xticks=np.arange(0, 67, 3), xlim=(-1, 67), xlabel="Gap in seconds (0.25 s bins)",
             ylabel="Pairs", title="Consecutive snapshots of the same stock · first 66 seconds")
    if gaps.collections:
        gaps.set_yscale("log")
        gaps.legend(loc="upper right", ncol=3)
    x = table["start_second"]
    phase.bar(x - 0.55, table["coverage"], color="#216c96", width=1, label="Any snapshot")
    phase.bar(x + 0.55, table["unchanged_single"] / table["interior_windows"],
              color="#c56619", width=1, label="One unchanged snapshot")
    phase.set(xticks=x, ylim=(0, 1.05), xlabel="3 s window start within each minute (seconds)",
              ylabel="Share of windows", title="Snapshot coverage by time of minute")
    phase.yaxis.set_major_formatter(PercentFormatter(1))
    phase.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.23))
    for ax in (gaps, phase):
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(target, dpi=150)
    plt.close(fig)


def diagnose(s, fields, tolerance_ms, offset_ms, phases):
    known_three = s["changed_near_3s"] + s["unchanged_near_3s"]
    lines = [
        f"{s['session']} | stocks={s['stocks']} rows={s['rows']} pairs={s['pairs']} "
        f"duplicate_rows={s['duplicate_rows']} max_gap_s={s['max_gap_s']}",
        f"State fields: {', '.join(fields) or 'none'}",
        f"Visible changes={s['changed']} unchanged={s['unchanged']} unknown={s['unknown']}",
        f"Gap tolerance +/-{tolerance_ms:g}ms | near 3s={ratio(s['near_3s'], s['pairs'])} "
        f"positive multiples of 3s={ratio(s['multiple_3s'], s['pairs'])} "
        f"shorter than 3s minus tolerance={s['shorter_than_3s']}",
        f"Visible changes among comparable ~3s pairs={ratio(s['changed_near_3s'], known_three)}",
        f"3s windows (start offset {offset_ms}ms) | multiple snapshots / occupied="
        f"{ratio(s['multi_windows'], s['occupied_windows'])}",
    ]
    for sec in (30, 60):
        near = s[f"near_{sec}s"]
        over = s[f"over_{sec}s"]
        lines.append(
            f"{sec}s | exact={s[f'exact_{sec}s']} "
            f"near / (near + over)={ratio(near, near + over)} "
            f"over={over} ({s[f'stocks_over_{sec}s']} stocks) "
            f"unchanged near / all unchanged={ratio(s[f'unchanged_near_{sec}s'], s['unchanged'])} "
            f"unchanged over={s[f'unchanged_over_{sec}s']}"
        )
        if f"idle_near_{sec}s" in s:
            lines.append(f"  No recorded update since previous snapshot: "
                         f"near={s[f'idle_near_{sec}s']} over={s[f'idle_over_{sec}s']} "
                         f"out of {s['idle_pairs']} idle pairs")
    if phases[:, 2].sum():
        peak = int(phases[:, 2].argmax())
        lines.append("Most unchanged windows and the slot 30s away | " + "  ".join(
            f"+{3 * j + offset_ms / 1000:g}s: {phases[j, 2]} unchanged, "
            f"coverage={ratio(phases[j, 1], phases[j, 0])}" for j in (peak, (peak + 10) % 20)
        ))
    if "update_windows" in s:
        lines.extend([
            f"Windows with updates | one snapshot={ratio(s['update_one'], s['update_windows'])} "
            f"missing={s['update_missing']} multiple={s['update_multi']} "
            f"one before last update={s['one_before_last_update']}",
            f"Updates without a snapshot in [u,u+3s]={ratio(s['no_snapshot_within_3s'], s['tested_updates'])}",
            "Idle counts assume complete, synchronized update data for the same stocks and day.",
        ])
    else:
        lines.append("Snapshots only. Unchanged endpoints cannot rule out intervening updates.")
    return "\n".join(lines) + "\n"


def run(path, out, session="continuous", chunk_size=100_000, tolerance_ms=200,
        offset_ms=0, state_cols=None, updates=None):
    header = pd.read_csv(path, nrows=0).columns
    fields = state_cols if state_cols is not None else [c for c in STATE if c in header]
    if set(fields) & {"time", "stock_id", "clock"} or len(set(fields)) != len(fields):
        raise ValueError("Use distinct state fields, excluding stock_id, time and clock")
    out.mkdir(parents=True, exist_ok=True)
    hist = {name: Counter() for name in LABELS}
    phases = np.zeros((20, 3), dtype=np.int64)
    rows = []
    tol = int(round(tolerance_ms * 1_000_000))
    with tempfile.TemporaryFile() as file, (out / "exceptions.csv").open("w", newline="") as output:
        snaps = spool(file, path, fields, chunk_size)
        ticks = spool(file, updates, [], chunk_size) if updates else {}
        writer = csv.writer(output)
        writer.writerow(["stock_id", "session", "reason", "previous_time", "time", "gap_s",
                         "rows_at_time", "state"])
        for stock in sorted(snaps.keys() | ticks.keys()):
            quotes = load_stock(file, snaps.get(stock, []), 1 + len(fields))
            events = load_stock(file, ticks.get(stock, []), 1)[:, 0].astype(np.int64)
            for name, (start, end) in SESSIONS.items():
                if session not in ("continuous", name):
                    continue
                q = quotes[(quotes[:, 0] >= start) & (quotes[:, 0] < end)]
                u = events[(events >= start) & (events < end)]
                if not len(q) and not len(u):
                    continue
                stats, ts, counts, state = check_gaps(stock, name, q, tol, hist, writer)
                stats.update(check_windows(ts, counts, state, u if updates else None,
                                           start, end, offset_ms * 1_000_000, phases))
                if updates:
                    # An update exactly at a snapshot belongs to that snapshot.
                    idle = np.diff(np.searchsorted(u, ts, side="right")) == 0
                    idle_gaps = np.diff(ts)[idle]
                    stats["idle_pairs"] = len(idle_gaps)
                    for sec in (30, 60):
                        stats[f"idle_near_{sec}s"] = int((np.abs(idle_gaps - sec * SECOND) <= tol).sum())
                        stats[f"idle_over_{sec}s"] = int((idle_gaps > sec * SECOND + tol).sum())
                rows.append(dict(stock_id=stock, session=name, **stats))
    if not any(row["rows"] for row in rows):
        raise ValueError(f"No snapshots for {session} in {path}")
    summaries = [summarize(rows, session)]
    if session == "continuous":
        summaries.extend(summarize(rows, name) for name in SESSIONS
                         if any(r["session"] == name for r in rows))
    pd.DataFrame(rows).to_csv(out / "by_stock.csv", index=False)
    pd.DataFrame(summaries).assign(tolerance_ms=tolerance_ms, offset_ms=offset_ms).to_csv(
        out / "summary.csv", index=False)
    with (out / "gap_distribution.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["gap_s", "pairs", *LABELS])
        for gap in sorted(set().union(*hist.values())):
            counts = [hist[k][gap] for k in LABELS]
            writer.writerow([gap / SECOND, sum(counts), *counts])
    table = pd.DataFrame(phases, columns=["interior_windows", "occupied", "unchanged_single"])
    table.insert(0, "start_second", np.arange(0, 60, 3) + offset_ms / 1000)
    table["coverage"] = table.occupied / table.interior_windows
    table.to_csv(out / "phase_60s.csv", index=False)
    plot_timing(hist, table, out / "timing.png")
    report = diagnose(summaries[0], fields, tolerance_ms, offset_ms, phases)
    (out / "diagnosis.txt").write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"Saved to {out}")
    return summaries[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path("../data/3.csv"))
    parser.add_argument("--session", choices=["continuous", "am", "pm"], default="continuous")
    parser.add_argument("--tolerance-ms", type=float, default=200, help="Gap tolerance only")
    parser.add_argument("--offset-ms", type=int, default=0, help="Start of fixed windows after open")
    parser.add_argument("--chunk-size", type=int, default=100_000)
    parser.add_argument("--state-cols", nargs="+", help="Numeric state columns, separated by spaces")
    parser.add_argument("--updates", type=Path, help="Independent one-day stock_id,time update CSV")
    parser.add_argument("--out", type=Path, help="Override the result directory")
    args = parser.parse_args()
    if not (0 <= args.tolerance_ms < 1500 and 0 <= args.offset_ms < 3000 and args.chunk_size > 0):
        parser.error("Require 0 <= tolerance-ms < 1500, 0 <= offset-ms < 3000 and chunk-size > 0")
    out = args.out or Path("results/73_shanghai_snapshot_trigger") / args.csv.stem / args.session
    try:
        run(args.csv, out, args.session, args.chunk_size, args.tolerance_ms, args.offset_ms,
            args.state_cols, args.updates)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
