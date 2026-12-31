"""Inspect one Shanghai group's actual arrival sequences from 83 and 85, without rescanning quotes."""

import argparse
import csv
import json
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path("results")
ROSTER = ROOT / "83_shanghai_head_scan/3/continuous/20ms"
SOURCE = ROOT / "85_shanghai_group_sync/3/continuous/20ms/span_700ms"
OUT = ROOT / "87_shanghai_group_order"
PARTS = {"train": "建组段", "test": "验证段"}
STATUS = {"first_match": "首次同序", "later_match": "跳过早到后同序", "mismatch": "乱序",
          "missing": "缺员", "no_reference": "无参考"}
VIEW_STATUS = {"ordered": "同序", "mismatch": "乱序", "missing": "缺员",
               "ambiguous": "重复待判", "no_reference": "无参考"}


def read_csv(path, required):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} missing columns {sorted(missing)}. Use current 83 and 85 outputs.")
        yield from reader


def load_reference(folder):
    result = {}
    for r in read_csv(folder / "groups.csv", ("group_id", "size", "template", "template_hits")):
        g = int(r["group_id"])
        codes = r["template"].split("|")
        if (g in result or not all(s.isdigit() for s in codes) or len(set(codes)) != len(codes)
                or int(r["template_hits"]) < 0 or len(codes) != int(r["size"])):
            raise ValueError(f"Invalid 83 template for group {g}")
        result[g] = (codes, int(r["template_hits"]))
    return result


def load_rounds(folder):
    rows = defaultdict(list)
    required = ("group_id", "part", "time", "size", "raw_arrival_order", "arrival_order", "order_status")
    for r in read_csv(folder / "rounds.csv", required):
        if r["part"] not in PARTS or r["order_status"] not in STATUS:
            raise ValueError(f"Unknown 85 part or status at {r['time']}")
        rows[int(r["group_id"])].append(r)
    if not rows:
        raise ValueError("No observed rounds in the input")
    return rows


def add_legacy_times(folder, group, rows):
    """Old 85 only saved per-print times for later_match and mismatch rows."""
    path = folder / "order_issues.csv"
    if "raw_exchange_times" in rows[0] or not path.is_file():
        return
    lookup = {(r["part"], r["time"]): r for r in rows}
    fields = ("group_id", "part", "time", "raw_arrival_order", "exchange_times", "csv_records")
    for issue in read_csv(path, fields):
        if int(issue["group_id"]) != group:
            continue
        r = lookup.get((issue["part"], issue["time"]))
        if not r or issue["raw_arrival_order"] != r["raw_arrival_order"]:
            raise ValueError(f"{path} does not match rounds.csv at {issue['time']}")
        r["raw_exchange_times"] = issue["exchange_times"]
        r["raw_csv_records"] = issue["csv_records"]


def choose_group(groups, requested=None):
    if requested is not None:
        if requested not in groups:
            raise ValueError(f"Group {requested} has no observed rounds")
        return requested
    # A deliberately illustrative example, not a random estimate of overall performance.
    for g in sorted(groups):
        kinds = {r["order_status"] for r in groups[g] if r["part"] == "test"}
        if "mismatch" in kinds and kinds.intersection(("first_match", "later_match")):
            return g
    return min(groups)


def out_of_order(sequence):
    """Minimum number of distinct, present names to omit, allowing a choice of repeated prints."""
    ends = []
    for rank in sequence:
        j = bisect_left(ends, rank)
        if j == len(ends):
            ends.append(rank)
        else:
            ends[j] = rank
    return len(set(sequence)) - len(ends)


def compact_positions(raw, axis):
    """All row indices in ANY shortest interval covering the distinct stocks seen.

    The axis is either position in the arrival stream or exchange time. Include
    both ends and all prints at tied timestamps, irrespective of file order.
    """
    order = sorted(range(len(raw)), key=axis.__getitem__)
    count, needed, left = Counter(), len(set(raw)), 0
    best, intervals = float("inf"), []
    for i in order:
        count[raw[i]] += 1
        while len(count) == needed:
            j = order[left]
            width = axis[i] - axis[j]
            if width < best:
                best, intervals = width, []
            if width == best:
                intervals.append((axis[j], axis[i]))
            count[raw[j]] -= 1
            if not count[raw[j]]:
                del count[raw[j]]
            left += 1
    return {i for i, x in enumerate(axis) if any(lo <= x <= hi for lo, hi in intervals)}


def time_ns(value):
    h, m, sec = value.split(":")
    s, _, fraction = sec.partition(".")
    return ((int(h) * 60 + int(m)) * 60 + int(s)) * 10**9 + int(fraction.ljust(9, "0"))


def join(items):
    return "|".join(map(str, items))


def candidate_positions(raw, full, row):
    """Map legacy 85 candidates only when every subsequence match agrees on the position."""
    if row.get("candidate_positions"):
        positions = list(map(int, row["candidate_positions"].split("|")))
        if (positions != sorted(set(positions)) or not all(1 <= p <= len(raw) for p in positions)
                or [raw[p-1] for p in positions] != full):
            raise ValueError(f"Bad 85 candidate positions at {row['time']}")
        return dict(zip(full, positions))

    # decode() has already checked that full is a subsequence without repeats.
    forward = iter(enumerate(raw, 1))
    backward = reversed(list(enumerate(raw, 1)))
    first = {s: next(i for i, name in forward if name == s) for s in full}
    last = {s: next(i for i, name in backward if name == s) for s in reversed(full)}
    return {s: first[s] for s in full if first[s] == last[s]}


def phase_rows(raw, full, row):
    """Resolve occurrences, never remove a stock or use reference order to pick a print."""
    if len(set(raw)) == len(raw):
        return raw, [], []
    times = row["raw_exchange_times"].split("|") if row.get("raw_exchange_times") else []
    records = row["raw_csv_records"].split("|") if row.get("raw_csv_records") else []
    if any(items and len(items) != len(raw) for items in (times, records)):
        raise ValueError(f"Wrong number of raw print details at {row['time']}")
    votes = candidate_positions(raw, full, row)
    arrivals = compact_positions(raw, range(len(raw)))
    timed = compact_positions(raw, list(map(time_ns, times))) if times else None
    places = defaultdict(list)
    for i, stock in enumerate(raw):
        places[stock].append(i)
    removed, audit = set(), []
    for stock, indices in places.items():
        if len(indices) == 1:
            continue
        by_arrival = [i for i in indices if i in arrivals]
        by_time = [i for i in indices if timed is not None and i in timed]
        kept = by_arrival if timed is None else [i for i in by_arrival if i in timed]
        if not kept:
            # Contradictory evidence cannot resolve the occurrence.
            reason, kept = "conflict", indices
        elif len(kept) > 1:
            reason = "ambiguous"
        else:
            reason = "arrival" if not times else "arrival_and_time"
        removed.update(set(indices) - set(kept))
        audit.append(dict(rank=stock, raw_positions=[i+1 for i in indices],
                          exchange_times=[times[i] for i in indices] if times else [],
                          csv_records=[records[i] for i in indices] if records else [],
                          in_85=int(stock in full), position_85=votes.get(stock, ""),
                          by_arrival=[i+1 for i in by_arrival], by_time=[i+1 for i in by_time],
                          kept_positions=[i+1 for i in kept], reason=reason))
    return [s for i, s in enumerate(raw) if i not in removed], sorted(i+1 for i in removed), audit


def view_status(seq, size, known):
    if len(set(seq)) < size:
        return "missing"
    if len(seq) > size:
        return "ambiguous"
    if not known:
        return "no_reference"
    return "ordered" if seq == list(range(1, size + 1)) else "mismatch"


def decode(rows, codes, known):
    number = {s: i for i, s in enumerate(codes, 1)}
    seen, result = set(), []
    for r in sorted(rows, key=lambda x: x["time"]):
        t, part = r["time"], r["part"]
        if (part, t) in seen or len(codes) != int(r["size"]):
            raise ValueError(f"Duplicate round or incompatible group size at {t}")
        seen.add((part, t))
        try:
            raw, full = ([number[s] for s in r[k].split("|") if s]
                         for k in ("raw_arrival_order", "arrival_order"))
        except KeyError as exc:
            raise ValueError(f"Stock {exc} outside 83 roster at {t}. Check --roster and --source.") from exc
        remaining = iter(raw)
        if len(full) != len(set(full)) or not all(s in remaining for s in full):
            raise ValueError(f"Candidate sequence missing from raw arrivals at {t}")
        missing = sorted(set(number.values()) - set(raw))
        edits = out_of_order(raw) if known else None
        if missing:
            status = "missing"
        elif not known:
            status = "no_reference"
        elif edits:
            status = "mismatch"
        elif list(dict.fromkeys(raw)) == list(number.values()):
            status = "first_match"
        else:
            status = "later_match"
        if status != r["order_status"]:
            raise ValueError(f"Order status inconsistent with 85 at {t}. Check --roster and --source.")
        phase, skipped, audit = phase_rows(raw, full, r)
        result.append(dict(part=part, time=t, status=status, raw=raw, full=full, missing=missing,
                           phase=phase, skipped=skipped, audit=audit, raw_only=sorted(set(raw) - set(full)),
                           phase_status=view_status(phase, len(codes), known),
                           full_status=view_status(full, len(codes), known),
                           edits=edits, repeats=len(raw) - len(set(raw))))
    return result


def write_tables(folder, codes, events):
    with (folder / "reference.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "stock_id"])
        writer.writerows(enumerate(codes, 1))
    with (folder / "repeats.csv").open("w", newline="") as f:
        fields = ["part", "time", "stock_id", "rank", "raw_positions", "exchange_times", "csv_records",
                  "in_85", "position_85", "by_arrival", "by_time", "kept_positions", "reason"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for e in events:
            for item in e["audit"]:
                data = {k: join(v) if isinstance(v, list) else v for k, v in item.items()}
                writer.writerow(dict(part=e["part"], time=e["time"], stock_id=codes[item["rank"]-1], **data))
    with (folder / "orders.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        width = max(len(e["raw"]) for e in events)
        writer.writerow(["part", "time", "status", "missing_ranks", "repeats", "min_omit_present",
                         "raw_stock_ids", "candidate_ranks", "candidate_status", "phase_ranks",
                         "phase_status", "skipped_positions", "raw_only_ranks",
                         *[f"arrival_{j+1}" for j in range(width)]])
        for e in events:
            raw = e["raw"]
            writer.writerow([e["part"], e["time"], e["status"], join(e["missing"]),
                             e["repeats"], e["edits"], join(codes[n-1] for n in raw),
                             join(e["full"]), e["full_status"], join(e["phase"]), e["phase_status"],
                             join(e["skipped"]), join(e["raw_only"]), *raw, *([""] * (width - len(raw)))])


def describe(g, codes, hits, events):
    ref = f"83 建组段参考顺序出现 {hits} 次" if hits else "无完整参考顺序，按首次见到的顺序编号"
    lines = [f"第 {g} 组  {len(codes)} 只股票  {ref}"]
    for part, name in PARTS.items():
        counts = Counter(e["status"] for e in events if e["part"] == part)
        lines.append(f"{name}原始记录  {sum(counts.values())} 轮  " +
                     "  ".join(f"{label}={counts[key]}" for key, label in STATUS.items()))
    test = [e for e in events if e["part"] == "test"]
    audit = [item for e in test for item in e["audit"]]
    if audit:
        later = sum(item["kept_positions"][0] > item["raw_positions"][0]
                    for item in audit if len(item["kept_positions"]) == 1)
        pending = sum(len(item["kept_positions"]) > 1 for item in audit)
        lines.append(f"验证段重复 {len(audit)} 股次  选首次={len(audit)-later-pending}  "
                     f"选后续={later}  待判={pending}  有逐条行情时间={sum(bool(a['exchange_times']) for a in audit)}")
        resolved = [a for a in audit if len(a["kept_positions"]) == 1]
        pairs = [(a["position_85"], a["kept_positions"][0]) for a in resolved if a["position_85"]]
        absent = sum(not a["in_85"] for a in resolved)
        lines.append(f"其中唯一保留 {len(resolved)} 股次  85 未选该股={absent}  "
                     f"85 选了更早一条={sum(x < y for x, y in pairs)}  更晚={sum(x > y for x, y in pairs)}  "
                     f"同一条={sum(x == y for x, y in pairs)}  85 位置不确定={len(resolved)-absent-len(pairs)}")
    mismatches = [e["edits"] for e in test if e["status"] == "mismatch"]
    if mismatches:
        n1, n2 = mismatches.count(1), mismatches.count(2)
        lines.append(f"验证段乱序轮中，恢复同序最少略去 1只/2只/更多={n1}/{n2}/{len(mismatches)-n1-n2} 轮")
    lines.append("参考编号  " + " ".join(f"{i:02}" for i in range(1, len(codes) + 1)))
    text = lines + ["编号与股票  " + "  ".join(f"{i:02}={s}" for i, s in enumerate(codes, 1))]
    preview = test or events
    middle = next((i for i, e in enumerate(preview) if e["status"] == "mismatch"), 0)
    start = max(0, min(middle - 1, len(preview) - 3))

    def row(e):
        ranks = " ".join(f"{i:02}" for i in e["raw"])
        line = f"{e['time']}  {PARTS[e['part']]}  {ranks}  {STATUS[e['status']]}"
        if e["repeats"]:
            phase = " ".join(f"{i:02}" for i in e["phase"])
            line += f"\n{e['time']}  组内推断  {phase}  {VIEW_STATUS[e['phase_status']]}"
        return line

    text.extend(map(row, events))
    lines.extend(map(row, preview[start:start + 3]))
    return "\n".join(lines), "\n".join(text)


def run(source=SOURCE, roster=ROSTER, out=OUT, group=None):
    groups = load_rounds(source)
    g = choose_group(groups, group)
    ref = load_reference(roster)
    if g not in ref:
        raise ValueError(f"Group {g} missing from {roster}")
    codes, hits = ref[g]
    add_legacy_times(source, g, groups[g])
    events = decode(groups[g], codes, hits > 0)
    preview, text = describe(g, codes, hits, events)
    folder = out / source.parent.name / source.name / f"group_{g:02}"
    folder.mkdir(parents=True, exist_ok=True)
    write_tables(folder, codes, events)
    (folder / "orders.txt").write_text(text + "\n", encoding="utf-8")
    template = Path(__file__).with_name("87_shanghai_group_order.html").read_text(encoding="utf-8")
    display = [{k: v for k, v in e.items() if k != "audit"} for e in events]
    payload = json.dumps(dict(group=g, codes=codes, hits=hits, events=display, statuses=STATUS,
                              viewStatuses=VIEW_STATUS, source=source.name), ensure_ascii=False, separators=(",", ":"))
    page = template.replace("__DATA__", payload.replace("<", "\\u003c"))
    (folder / "orders.html").write_text(page, encoding="utf-8")
    print(preview)
    print(f"Saved to {folder}")
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", type=int, help="83 group ID, default first with both matches and mismatches")
    parser.add_argument("--source", type=Path, default=SOURCE, help="85 span directory, default span_700ms")
    parser.add_argument("--roster", type=Path, default=ROSTER, help="83 roster directory, default 20ms")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    try:
        run(args.source, args.roster, args.out, args.group)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
