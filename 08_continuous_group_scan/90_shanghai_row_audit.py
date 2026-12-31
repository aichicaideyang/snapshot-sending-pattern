"""Audit Shanghai refresh evidence per original CSV record, before grouping stocks."""

import argparse
import csv
import gzip
import importlib
from collections import Counter
from pathlib import Path

import numpy as np


V = importlib.import_module("89_shanghai_stock_phases")
S = V.S
MS, PERIOD = S.MS, S.PERIOD
CLOSE = S.STEP // 2
BASE_FIELDS = ["stock_id", "session", "csv_record", "time", "label", "reason",
               "candidate_89", "hits_3s", "support_30s"]
DETAIL_FIELDS = ["reason_cn", "same_time_rows", "prev_time", "next_time", "gap_before_ms",
                 "gap_after_ms", "minus_30s_anchor", "plus_30s_anchor", "local_signal", "score_83"]
REASONS = {
    "duplicate_time": "同股同刻多条，无法区分具体记录",
    "close_tie": "相邻两条的常规节奏证据接近或都不足",
    "conflict": "同时符合常规节奏和可能的全量时刻",
    "weak_full": "全量候选缺少独立的本股异常节奏证据",
    "no_return": "全量候选缺少相邻约30秒的全量证据",
    "sparse_guess": "仅依靠稀疏剩余记录推测常规",
    "ambiguous_full": "靠近预计全量时刻，未选出唯一全量记录",
    "too_few_hits": "本股常规节奏命中不足，也缺少全量证据",
}
KINDS = ("regular", "full", "uncertain")


def stamp(ns):
    text = S.stamp(ns)
    return text[:12] + text[12:].rstrip("0")


def near(anchors, targets, tol):
    """Return actual anchor times. Zero is a safe sentinel during continuous trading."""
    if not len(anchors):
        return np.zeros_like(targets)
    nearest = anchors[S.nearest(anchors, targets)]
    return np.where(abs(nearest - targets) <= tol, nearest, 0)


def decide(feed, stock, rows):
    """One evidence decision per distinct time. Ambiguous ties stay unresolved."""
    t, first, n = np.unique(feed.time[rows], return_index=True, return_counts=True)
    idx = rows[first]
    signal, hits, chosen = feed.signal[idx], feed.hits[idx], feed.full[idx]
    profile = V.extract(feed, stock, rows)
    regular89 = np.isin(t, profile["regular"], assume_unique=True)
    base = np.select([chosen, regular89], ["full", "sparse_regular" if profile["weak"] else "regular"],
                     default="other")
    # Ordinary prints can also recur every 30 seconds. Only anomalous selected
    # times count as anchors. A duplicate can support a TIME but never a ROW.
    anchor = chosen & (signal >= S.EXTRA)
    before = near(t[anchor], t - PERIOD, feed.tol)
    after = near(t[anchor], t + PERIOD, feed.tol)
    returns = (before != 0) | (after != 0)
    full = anchor & returns & (n == 1)
    normal = (signal == S.NORMAL) & (hits >= 2)
    # If a different nearby print already accounts for the full round, a
    # clear 3s print can still be regular even when it falls in the 30s band.
    accounted = near(t[full], t, CLOSE) != 0
    conflict = normal & (chosen | (returns & ~accounted))
    regular = normal & ~conflict & (n == 1)
    close = np.diff(t) <= CLOSE
    tie = (signal == S.WEAK) & (np.r_[False, close] | np.r_[close, False])
    label = np.select([full, regular], ["full", "regular"], default="uncertain")
    reason = np.select(
        [n > 1, full, regular, tie, conflict, chosen & ~anchor, chosen, base == "sparse_regular", returns],
        ["duplicate_time", "recurring_full", "local_3s", "close_tie", "conflict", "weak_full",
         "no_return", "sparse_guess", "ambiguous_full"], default="too_few_hits")
    return t, first, n, base, label, reason, before, after


def audit_stock(feed, part, stock, rows, labels, review, reasons):
    t, first, n, base, label, reason, before, after = decide(feed, stock, rows)
    times = [stamp(x) for x in t]
    counts = Counter()
    for i, (start, copies) in enumerate(zip(first.tolist(), n.tolist())):
        j = rows[start]
        kind, why = str(label[i]), str(reason[i])
        counts[kind] += copies
        support = int(before[i] != 0) + int(after[i] != 0)
        if kind == "uncertain":
            reasons[why] += copies
            detail = [REASONS[why], copies, times[i-1] if i else "",
                      times[i+1] if i+1 < len(t) else "",
                      (t[i] - t[i-1]) / MS if i else "",
                      (t[i+1] - t[i]) / MS if i+1 < len(t) else "",
                      stamp(before[i]) if before[i] else "", stamp(after[i]) if after[i] else "",
                      S.SIGNAL[feed.signal[j]], int(feed.score[j])]
            if counts[kind] == copies:
                counts["first_record"] = int(feed.source[j])
        for pos in range(start, start + copies):
            line = [stock, part, int(feed.source[rows[pos]]), times[i], kind, why,
                    str(base[i]), int(feed.hits[j]), support]
            labels.writerow(line)
            if kind == "uncertain":
                review.writerow(line + detail)
    if sum(counts[k] for k in KINDS) != len(rows):
        raise AssertionError(f"Record count mismatch for {stock} in {part}")
    return counts


def session(frame, part, names, tol, labels, out):
    feed = S.Feed(frame, V.SESSIONS[part], tol)
    reasons, totals = Counter(), {}
    with (out / f"{part}_uncertain.csv").open("w", newline="", encoding="utf-8-sig") as f:
        review = csv.writer(f)
        review.writerow(BASE_FIELDS + DETAIL_FIELDS)
        if len(feed.stock):
            order = feed.by_time[np.argsort(feed.stock[feed.by_time], kind="stable")]
            stocks, starts = np.unique(feed.stock[order], return_index=True)
            for s, rows in zip(stocks, np.split(order, starts[1:])):
                if int(s) in names:
                    totals[int(s)] = audit_stock(feed, part, int(s), rows, labels, review, reasons)
    return totals, reasons


def summary(stock, parts, outside):
    row = {"stock_id": stock}
    for part, records in parts.items():
        c = records.get(stock, Counter())
        for k in KINDS:
            row[f"{part}_{k}"] = c[k]
        row[f"{part}_first_uncertain_record"] = c.get("first_record", "")
    for k in KINDS:
        row[k] = sum(row[f"{part}_{k}"] for part in parts)
    total = sum(row[k] for k in KINDS)
    row.update(continuous_rows=total, outside_rows=outside[stock],
               uncertain_share=round(row["uncertain"] / total, 8) if total else "",
               all_labeled=int(bool(total) and not row["uncertain"]),
               both_seen=int(bool(row["regular"] and row["full"])))
    return row


def write_summary(rows, reasons, out):
    fields = ["stock_id", "continuous_rows", *KINDS, "uncertain_share", "all_labeled", "both_seen"]
    fields += [k for k in rows[0] if k not in fields]
    pending = sorted((r for r in rows if r["uncertain"]), key=lambda r: (-r["uncertain"], r["stock_id"]))
    for filename, selected in (("by_stock.csv", rows), ("uncertain_stocks.csv", pending)):
        with (out / filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(selected)
    active = [r for r in rows if r["continuous_rows"]]
    complete = [r for r in active if r["all_labeled"]]
    lines = [f"连续竞价有记录={len(active)}/{len(rows)}股  逐条均可判={len(complete)}股  "
             f"其中两类都见到={sum(r['both_seen'] for r in complete)}股  有待判={len(pending)}股"]
    for prefix, title in (("", "全天"), ("am_", "上午"), ("pm_", "下午")):
        counts = [[r[prefix + k] for k in KINDS] for r in rows]
        regular, full, unknown = map(sum, zip(*counts))
        total = regular + full + unknown
        clear = sum(bool(a+b) and not u for a, b, u in counts)
        percentage = f"{unknown/total:.3%}" if total else "无记录"
        lines.append(f"{title}  常规={regular}  全量={full}  待判={unknown}/{total}（{percentage}）  "
                     f"逐条均可判={clear}/{sum(bool(sum(c)) for c in counts)}股")
    lines.append(f"连续竞价外单列={sum(r['outside_rows'] for r in rows)}条")
    for key, n in (reasons["am"] + reasons["pm"]).most_common():
        lines.append(f"{REASONS[key]}  {n}条（上午{reasons['am'][key]}，下午{reasons['pm'][key]}）")
    if pending:
        lines.append("待判条数最多的股票  " + "  ".join(
            f"{r['stock_id']}（{r['uncertain']}/{r['continuous_rows']}）" for r in pending[:5]))
    text = "\n".join(lines) + "\n"
    (out / "diagnosis.txt").write_text(text, encoding="utf-8")
    print(text, end="")


def run(path, out=None, stock=None, tol_ms=V.RETURN_MS, chunk_size=200000):
    if not 0 <= tol_ms < 3000 or chunk_size < 1:
        raise ValueError("Use tol-ms 0..2999 and a positive chunk-size")
    names, frame = V.read_times(path, chunk_size, include_outside=True)
    folder = "continuous"
    if stock is not None:
        if stock not in names:
            raise ValueError(f"Unknown stock_id {stock}")
        names = [stock]
        folder = f"stock_{stock}"
    out = out or Path("results/90_shanghai_row_audit") / path.stem / folder
    out.mkdir(parents=True, exist_ok=True)
    selected = set(names)
    parts, reasons, outside = {}, {}, Counter()
    with gzip.open(out / "labels.csv.gz", "wt", encoding="utf-8", newline="", compresslevel=1) as f:
        labels = csv.writer(f)
        labels.writerow(BASE_FIELDS)
        # Keep market-wide evidence intact even for a single-stock export.
        keep = np.ones(len(frame), dtype=bool)
        ns = frame.ns.to_numpy()
        for part, (start, end) in V.SESSIONS.items():
            keep &= (ns < start) | (ns >= end)
            parts[part], reasons[part] = session(frame, part, selected, tol_ms * MS, labels, out)
        for idx, s, t in frame.loc[keep, ["stock_id", "ns"]].itertuples(name=None):
            if s in selected:
                outside[s] += 1
                labels.writerow([s, "outside", idx + 2, stamp(t), "outside", "outside_session", "", "", ""])
    rows = [summary(s, parts, outside) for s in names]
    expected = len(frame) if stock is None else int((frame.stock_id == stock).sum())
    if sum(r["continuous_rows"] + r["outside_rows"] for r in rows) != expected:
        raise AssertionError("Not all input records were accounted for")
    write_summary(rows, reasons, out)
    print(f"Saved to {out}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=Path("../data/3.csv"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--stock", type=int, help="Export one stock_id after market-wide detection")
    parser.add_argument("--tol-ms", type=int, default=V.RETURN_MS, help="Tolerance for 30s returns")
    parser.add_argument("--chunk-size", type=int, default=200000)
    try:
        run(**vars(parser.parse_args()))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
