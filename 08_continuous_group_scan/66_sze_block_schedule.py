"""Audit existing group labels in the CSVs from script 64, without inferring group count."""

import argparse
import csv
from collections import Counter
from pathlib import Path


DEFAULT_INPUT = Path("results/64_sze_segment_group_alternation/2/id_only/by_time.csv")
COUNTS = (
    "times",
    "blocks",
    "length13",
    "nonfinal13",
    "nonfinal",
    "nonfinal_multiple12",
    "nonfinal12_or_13",
    "triples",
    "aba",
    "abc_next",
    "abcd",
    "abcd_next",
    "abcda",
)
RATES = {
    "nonfinal_share_of_13": ("nonfinal13", "length13"),
    "multiple12_rate": ("nonfinal_multiple12", "nonfinal"),
    "size12_or_13_rate": ("nonfinal12_or_13", "nonfinal"),
    "aba_rate": ("aba", "triples"),
    "abc_to_d": ("abcd", "abc_next"),
    "abcd_to_a": ("abcda", "abcd_next"),
}


def ratio(n, d):
    return n / d if d else ""


def fraction(n, d):
    return f"{n}/{d} ({n / d:.2%})" if d else "n/a"


def parse_blocks(text):
    """Read each contiguous group visit once, without merging across unknown labels."""
    ids, sizes = [], []
    for part in text.split("+"):
        label, size = part.split("x")
        group = None if label == "?" else int(label)
        n = int(size)
        if n <= 0 or (ids and group == ids[-1]):
            raise ValueError(f"Expected maximal group blocks, got {part!r}")
        ids.append(group)
        sizes.append(n)
    return ids, sizes


def measure(ids, sizes):
    # Only the last visit of each group can be a partial flush under fixed-size service.
    last = {g: i for i, g in enumerate(ids)}
    nonfinal = [n for i, (g, n) in enumerate(zip(ids, sizes)) if i < last[g]]
    counts = Counter(
        times=1,
        blocks=len(ids),
        length13=sizes.count(13),
        nonfinal13=nonfinal.count(13),
        nonfinal=len(nonfinal),
        nonfinal_multiple12=sum(n % 12 == 0 for n in nonfinal),
        nonfinal12_or_13=sum(n in (12, 13) for n in nonfinal),
    )
    # Only count a prefix in the denominator if its successor is observed in this time.
    for i in range(2, len(ids)):
        counts["triples"] += 1
        if ids[i - 2] == ids[i]:
            counts["aba"] += 1
            continue
        if i + 1 == len(ids):
            continue
        counts["abc_next"] += 1
        if ids[i + 1] in (ids[i - 2], ids[i - 1]):
            continue
        counts["abcd"] += 1
        if i + 2 < len(ids):
            counts["abcd_next"] += 1
            counts["abcda"] += ids[i + 2] == ids[i - 2]
    return counts


def report(counts):
    values = {key: counts[key] for key in COUNTS}
    for key, (n, d) in RATES.items():
        values[key] = ratio(counts[n], counts[d])
    return values


def scan(path, out):
    totals = {"file_order": Counter(), "no_ties": Counter()}
    skipped = 0
    labels = set()
    with (
        path.open(encoding="utf-8-sig", newline="") as src,
        (out / "checks_by_time.csv").open("w", encoding="utf-8", newline="") as dst,
    ):
        reader = csv.DictReader(src)
        if not {"time", "group_blocks"}.issubset(reader.fieldnames or ()):
            raise ValueError("Missing time or group_blocks in by_time.csv")
        writer = csv.DictWriter(dst, ["time", "status", *COUNTS, *RATES])
        writer.writeheader()
        for row in reader:
            try:
                ids, sizes = parse_blocks(row["group_blocks"] or "")
                if row.get("stock_count") and sum(sizes) != int(row["stock_count"]):
                    raise ValueError("Block lengths do not sum to stock_count")
                labels.update(g for g in ids if g is not None)
                ties = row.get("block_tied_boundaries")
                status = "ties_unknown" if not ties else ("tied" if int(ties) else "no_ties")
            except ValueError as exc:
                raise ValueError(f"{path}, line {reader.line_num}: {exc}") from exc
            if None in ids:
                skipped += 1
                writer.writerow(dict(time=row["time"], status="unmapped"))
                continue
            counts = measure(ids, sizes)
            totals["file_order"].update(counts)
            if status == "no_ties":
                totals[status].update(counts)
            writer.writerow(dict(time=row["time"], status=status, **report(counts)))
    if not totals["file_order"]["times"] and not skipped:
        raise ValueError(f"No data rows in {path}")
    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, ["scope", *COUNTS, *RATES])
        writer.writeheader()
        for scope, counts in totals.items():
            writer.writerow(dict(scope=scope, **report(counts)))

    lines = [f"Group IDs seen: {len(labels)}   Times skipped (unmapped): {skipped}"]
    for scope, counts in totals.items():
        lines.append(f"{scope}  times={counts['times']}")
        if counts["times"]:
            fields = [f"{k}={fraction(counts[n], counts[d])}" for k, (n, d) in RATES.items()]
            lines.extend(("  " + "  ".join(fields[:3]), "  " + "  ".join(fields[3:])))
    return lines


def members(path, min_joint):
    """Separate the distribution over member sets from the pooled success rate."""
    if not path.is_file():
        return ["members_12.csv absent, membership check skipped"]
    total = eligible = low = high = joint = exact = together = 0
    with path.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        keys = ("pm_joint", "pm_together", "pm_exact")
        if not set(keys).issubset(reader.fieldnames or ()):
            raise ValueError(f"Expected {keys} in {path}")
        for row in reader:
            total += 1
            j, t, e = (int(row[k]) for k in keys)
            if not 0 <= e <= t <= j:
                raise ValueError(f"{path}, line {reader.line_num}: inconsistent PM counts")
            if j < min_joint:
                continue
            eligible += 1
            low += 2 * e < j
            high += 10 * e >= 9 * j
            joint += j
            together += t
            exact += e
    return [
        f"members_12  pm_joint>={min_joint}: {eligible}/{total} sets  "
        f"exact<50%: {low}  exact>=90%: {high}",
        f"  pooled together={fraction(together, joint)}  pooled exact={fraction(exact, joint)}",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("by_time", type=Path, nargs="?", default=DEFAULT_INPUT)
    parser.add_argument("--out", type=Path, help="Default: block_schedule beside by_time.csv")
    parser.add_argument("--min-joint", type=int, default=20, help="Minimum PM joint observations")
    args = parser.parse_args()
    if args.min_joint < 1:
        parser.error("--min-joint must be positive")
    path = args.by_time / "by_time.csv" if args.by_time.is_dir() else args.by_time
    out = args.out or path.parent / "block_schedule"
    try:
        if not path.is_file():
            raise ValueError(f"Input file not found: {path}")
        out.mkdir(parents=True, exist_ok=True)
        lines = scan(path, out)
        lines.extend(members(path.with_name("members_12.csv"), args.min_joint))
        text = "\n".join(lines) + "\n"
        (out / "diagnosis.txt").write_text(text, encoding="utf-8")
        print(text, end="")
        print(f"Saved to {out}")
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
