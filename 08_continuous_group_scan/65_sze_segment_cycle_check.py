"""Check the displayed segment_sequence of each by_time.csv row against a circular order."""

import argparse
import csv
import re
from collections import Counter
from itertools import permutations
from pathlib import Path


DEFAULT_INPUT = Path("results/64_sze_segment_group_alternation/2/id_only/by_time.csv")
DEFAULT_CYCLE = (1, 4, 3, 2)
DEFAULT_OPTIONAL = frozenset((4, 3))


def display(values):
    return ">".join(map(str, values))


def parse_sequence(text):
    """Accept script 64 output, space-separated IDs and its older [1x6+2x6] notation."""
    if not text.strip():
        return ()
    result = []
    for token in re.split(r"\s*>\s*|\s+", text.strip()):
        if token.startswith("[") and token.endswith("]"):
            for block in token[1:-1].split("+"):
                match = re.fullmatch(r"(-?\d+|\?)x[1-9]\d*", block)
                if not match:
                    raise ValueError(f"Invalid group block {block!r}")
                result.append(match[1])
        else:
            result.append(token)
    return tuple(None if x == "?" else int(x) for x in result)


def make_rule(order, optional):
    """Each observed group fixes its position on the ring, so only adjacent edges matter."""
    rule = {}
    for i, left in enumerate(order):
        lap = order[i + 1 :] + order[: i + 1]
        for j, right in enumerate(lap):
            skipped = lap[:j]
            required = tuple(g for g in skipped if g not in optional)
            rule[left, right] = skipped, required
    return rule


def check_row(time, text, rules, violations):
    seq = parse_sequence(text)
    reference = next(iter(rules))
    row = dict(
        time=time,
        segment_sequence=text,
        status="",
        matches_any_cycle="",
        observed=len(seq),
        repeat_observed="",
        distinct_groups=len(set(seq) - {None}),
        cycle_from_start="",
        min_skipped="",
        missing_by_group="",
        conflict_count="",
        first_conflict_at="",
        first_conflict="",
        compatible_count="",
        compatible_cycles="",
    )
    if any(g not in reference for g in seq):
        row["status"] = "unresolved"
        return row, {}
    if len(seq) < 2:
        row["status"] = "too_short"
        return row, {}

    start = reference.index(seq[0])
    row["cycle_from_start"] = display(reference[start:] + reference[:start])
    row["repeat_observed"] = len(seq) > row["distinct_groups"]
    counts = Counter(zip(seq, seq[1:]))
    statuses = {}
    possible = []
    for order, rule in rules.items():
        if any(rule[edge][1] for edge in counts):
            statuses[order] = "conflict"
        else:
            possible.append(display(order))
            statuses[order] = "with_missing" if any(rule[edge][0] for edge in counts) else "exact"
    row.update(
        status=statuses[reference],
        matches_any_cycle=bool(possible),
        compatible_count=len(possible),
        compatible_cycles="|".join(possible),
        conflict_count=0,
    )

    rule = rules[reference]
    if row["status"] == "conflict":
        for index, edge in enumerate(zip(seq, seq[1:]), 2):
            skipped, required = rule[edge]
            if required:
                if not row["conflict_count"]:
                    row.update(first_conflict_at=index, first_conflict=display(edge))
                row["conflict_count"] += 1
                violations.writerow(
                    (time, index, edge[0], edge[1], display(skipped), display(required))
                )
    else:
        # Do not infer missing groups before the first or after the last observation.
        missing = Counter()
        for edge, n in counts.items():
            for group in rule[edge][0]:
                missing[group] += n
        row.update(
            min_skipped=sum(missing.values()),
            missing_by_group="|".join(f"{g}x{missing[g]}" for g in reference if missing[g]),
        )
    return row, statuses


def run(path, out, reference, optional):
    # For four distinct groups there are six orders up to rotation.
    orders = [(reference[0],) + tail for tail in permutations(reference[1:])]
    rules = {order: make_rule(order, optional) for order in orders}
    totals = {order: Counter() for order in orders}
    skipped = Counter()
    total = no_order = 0
    with path.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        if not {"time", "segment_sequence"}.issubset(reader.fieldnames or ()):
            raise ValueError("Expected by_time.csv with time and segment_sequence columns")
        out.mkdir(parents=True, exist_ok=True)
        with (
            (out / "cycle_by_time.csv").open("w", encoding="utf-8", newline="") as detail,
            (out / "violations.csv").open("w", encoding="utf-8", newline="") as errors,
        ):
            violations = csv.writer(errors)
            violations.writerow(
                [
                    "time",
                    "to_position",
                    "from_group",
                    "to_group",
                    "skipped_groups",
                    "required_but_missing",
                ]
            )
            for source in reader:
                try:
                    row, statuses = check_row(
                        source["time"], source["segment_sequence"] or "", rules, violations
                    )
                except ValueError as exc:
                    raise ValueError(f"{path}, line {reader.line_num}: {exc}") from exc
                # The label sequence is in file order where clock values tie.
                row["tied_boundaries"] = source.get("tied_boundaries", "")
                row["block_tied_boundaries"] = source.get("block_tied_boundaries", "")
                if not total:
                    writer = csv.DictWriter(detail, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                total += 1
                if not statuses:
                    skipped[row["status"]] += 1
                    continue
                no_order += row["compatible_count"] == 0
                for order, status in statuses.items():
                    totals[order][status] += 1
                    if row["repeat_observed"]:
                        totals[order]["repeated"] += 1
                        totals[order]["repeated_conflict"] += status == "conflict"
    if not total:
        raise ValueError(f"{path} contains no data rows")

    tested = total - sum(skipped.values())
    common = []
    with (out / "cycle_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "cycle",
                "is_reference",
                "allow_missing",
                "total_times",
                "tested",
                "exact",
                "with_missing",
                "conflict",
                "compatible_rate",
                "repeated",
                "repeated_conflict",
                "unresolved",
                "too_short",
            ]
        )
        for order, c in totals.items():
            if tested and not c["conflict"]:
                common.append(display(order))
            writer.writerow(
                [
                    display(order),
                    order == reference,
                    "|".join(map(str, sorted(optional))),
                    total,
                    tested,
                    c["exact"],
                    c["with_missing"],
                    c["conflict"],
                    (tested - c["conflict"]) / tested if tested else "",
                    c["repeated"],
                    c["repeated_conflict"],
                    skipped["unresolved"],
                    skipped["too_short"],
                ]
            )
    c = totals[reference]
    print(
        f"{display(reference)}  tested={tested}/{total}  exact={c['exact']}  "
        f"with_missing={c['with_missing']}  conflict={c['conflict']}  "
        f"unresolved={skipped['unresolved']}  too_short={skipped['too_short']}"
    )
    if tested:
        print(f"Orders compatible with all tested rows: {', '.join(common) or 'none'}")
        print(f"Rows conflicting with all six orders: {no_order}")
    print(f"Saved to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("by_time", type=Path, nargs="?", default=DEFAULT_INPUT)
    parser.add_argument(
        "--cycle",
        type=int,
        nargs=4,
        default=DEFAULT_CYCLE,
        help="Reference cycle, default 1 4 3 2. Any starting point is allowed.",
    )
    parser.add_argument(
        "--allow-missing",
        type=int,
        nargs="*",
        default=DEFAULT_OPTIONAL,
        help="Groups that may be skipped, default 4 3. Pass no IDs for strict order.",
    )
    parser.add_argument("--out", type=Path, help="Default: cycle_check beside the input CSV")
    args = parser.parse_args()
    order, optional = tuple(args.cycle), frozenset(args.allow_missing)
    if len(set(order)) != 4:
        parser.error("--cycle needs four distinct group IDs")
    if not optional < set(order):
        parser.error("--allow-missing must be a subset of --cycle with at least one required group")
    path = args.by_time / "by_time.csv" if args.by_time.is_dir() else args.by_time
    try:
        run(path, args.out or path.parent / "cycle_check", order, optional)
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
