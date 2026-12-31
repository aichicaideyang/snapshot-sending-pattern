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
        result.append(dict(part=part, time=t, status=status, raw=raw, full=full, missing=missing,
                           edits=edits, repeats=len(raw) - len(set(raw))))
    return result


def write_tables(folder, codes, events):
    with (folder / "reference.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "stock_id"])
        writer.writerows(enumerate(codes, 1))
    with (folder / "orders.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        width = max(len(e["raw"]) for e in events)
        writer.writerow(["part", "time", "status", "missing_ranks", "repeats", "min_omit_present",
                         "raw_stock_ids", "candidate_ranks", *[f"arrival_{j+1}" for j in range(width)]])
        for e in events:
            raw = e["raw"]
            writer.writerow([e["part"], e["time"], e["status"], "|".join(map(str, e["missing"])),
                             e["repeats"], e["edits"], "|".join(codes[n-1] for n in raw),
                             "|".join(map(str, e["full"])), *raw, *([""] * (width - len(raw)))])


def describe(g, codes, hits, events):
    ref = f"83 建组段参考顺序出现 {hits} 次" if hits else "无完整参考顺序，按首次见到的顺序编号"
    lines = [f"第 {g} 组  {len(codes)} 只股票  {ref}"]
    for part, name in PARTS.items():
        counts = Counter(e["status"] for e in events if e["part"] == part)
        lines.append(f"{name}  {sum(counts.values())} 轮  " +
                     "  ".join(f"{label}={counts[key]}" for key, label in STATUS.items()))
    test = [e for e in events if e["part"] == "test"]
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
        return f"{e['time']}  {PARTS[e['part']]}  {ranks}  {STATUS[e['status']]}"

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
    events = decode(groups[g], codes, hits > 0)
    preview, text = describe(g, codes, hits, events)
    folder = out / source.parent.name / source.name / f"group_{g:02}"
    folder.mkdir(parents=True, exist_ok=True)
    write_tables(folder, codes, events)
    (folder / "orders.txt").write_text(text + "\n", encoding="utf-8")
    template = Path(__file__).with_name("87_shanghai_group_order.html").read_text(encoding="utf-8")
    payload = json.dumps(dict(group=g, codes=codes, hits=hits, events=events, statuses=STATUS,
                              parts=PARTS, source=source.name), ensure_ascii=False, separators=(",", ":"))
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
