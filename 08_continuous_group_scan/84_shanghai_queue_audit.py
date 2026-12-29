"""Audit raw and screened Shanghai queues against the frozen training lists from 83."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


DEFAULT = Path("results/83_shanghai_head_scan/3/continuous")
OUTPUT = Path("results/84_shanghai_queue_audit/3/continuous")


def split(value):
    return tuple(value.split("|")) if value else ()


def join(stocks):
    return "|".join(sorted(stocks))


def subsequence(pattern, sequence):
    remaining = iter(sequence)
    return all(stock in remaining for stock in pattern)


def inspect(template, sequence, known_order):
    """Evaluate the literal sequence BEFORE removing any nonmembers or duplicates."""
    expected, present = set(template), set(sequence)
    missing, extra = expected - present, present - expected
    block = ordered = False
    if known_order and not missing:
        block = any(sequence[i:i + len(template)] == template
                    for i, stock in enumerate(sequence) if stock == template[0])
        ordered = block or subsequence(template, sequence)
    stats = dict(
        equal=int(not missing and not extra), only_extra=int(not missing and bool(extra)),
        only_missing=int(bool(missing) and not extra), both=int(bool(missing) and bool(extra)),
        complete=int(not missing), missing=len(missing), extra=len(extra),
        duplicates=len(sequence) - len(present), order_tested=int(known_order),
        ordered=int(ordered), block=int(block), literal=int(known_order and sequence == template))
    return stats, missing, extra


def differences(left, right, members):
    diff = left ^ right
    inside, outside = diff & members, diff - members
    return dict(different=int(bool(diff)), only_out=int(bool(outside) and not inside),
                only_in=int(bool(inside) and not outside), mixed=int(bool(inside) and bool(outside)),
                in_changes=len(inside), out_changes=len(outside)), inside, outside


def load_groups(path):
    groups, roster, seen = {}, {}, set()
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key = row["group_id"]
            names = split(row["template"])
            if (key in groups or not names or len(names) != len(set(names))
                    or len(names) != int(row["size"]) or seen.intersection(names)):
                raise ValueError(f"Inconsistent training list for group {key} in {path}")
            groups[key], roster[key] = row, names
            seen.update(names)
    if not groups:
        raise ValueError(f"No groups found in {path}")
    return groups, roster


def audit(source, out):
    groups, roster = load_groups(source / "groups.csv")
    previous = {}
    stats = {key: Counter() for key in groups}
    out.mkdir(parents=True, exist_ok=True)
    with (source / "rounds.csv").open(newline="", encoding="utf-8-sig") as f, \
            (out / "events.csv").open("w", newline="") as events_file, \
            (out / "pairs.csv").open("w", newline="") as pairs_file:
        events, pairs = csv.writer(events_file), csv.writer(pairs_file)
        events.writerow(["group_id", "time", "order_tested", "removed_members", "removed_extra"]
                        + [v + "_" + flag for v in ("raw", "clean")
                           for flag in ("missing", "extra", "duplicates", "ordered", "block", "literal")])
        pairs.writerow(["group_id", "before", "after", "order_tested"]
                       + [v + "_" + flag for v in ("raw", "clean")
                          for flag in ("changed_in", "changed_out", "both_complete", "both_ordered", "both_blocks")])
        for row in csv.DictReader(f):
            if row["part"] != "test":
                continue
            g, time = row["group_id"], row["time"]
            ref = groups[g]
            known = int(ref["template_hits"]) > 0
            prev = previous.get(g)
            pair = row["near_30s"] == "1"
            if (row["seed"] != ref["seed"] or (pair and prev is None)
                    or (prev and time <= prev["time"])):
                raise ValueError(f"Inconsistent group, time or previous event at {g}, {time}")
            raw, clean = split(row["raw"]), split(row["clean"])
            if not subsequence(clean, raw) or not clean:
                raise ValueError(f"Invalid cleaned sequence at {g}, {time}")
            count = stats[g]
            count["events"] += 1
            count["pairs"] += int(pair)
            members = set(roster[g])
            removed = set(raw) - set(clean)
            count["lost_members"] += len(removed & members)
            count["lost_extras"] += len(removed - members)
            event_row = [g, time, int(known), join(removed & members), join(removed - members)]
            pair_row = [g, prev["time"] if prev else "", time, int(known)]
            current = {"time": time}
            for version, sequence in (("raw", raw), ("clean", clean)):
                prefix = version + "_"
                info, missing, extra = inspect(roster[g], sequence, known)
                count.update({prefix + k: v for k, v in info.items()})
                event_row.extend([join(missing), join(extra), info["duplicates"], info["ordered"],
                                  info["block"], info["literal"]])
                current[version] = (set(sequence), info)
                if pair:
                    left, old = prev[version]
                    delta, inside, outside = differences(left, current[version][0], members)
                    full = old["complete"] * info["complete"]
                    ordered = old["ordered"] * info["ordered"]
                    blocks = old["block"] * info["block"]
                    delta["diff_complete"] = full * delta["different"]
                    delta["diff_order_tested"] = int(known) * delta["different"]
                    delta["diff_ordered"] = ordered * delta["different"]
                    delta["diff_blocks"] = blocks * delta["different"]
                    count.update({prefix + k: v for k, v in delta.items()})
                    pair_row.extend([join(inside), join(outside), full, ordered, blocks])
                    current[prefix + "diff"] = delta["different"]
            events.writerow(event_row)
            if pair:
                pairs.writerow(pair_row)
                count["recovered"] += int(current["raw_diff"] and not current["clean_diff"])
                count["lost"] += int(current["clean_diff"] and not current["raw_diff"])
            previous[g] = current

    total = Counter()
    for g, count in stats.items():
        for prefix in ("raw_", "clean_"):
            count[prefix + "members"] = count["pairs"] - count[prefix + "different"]
        for field in ("events", "pairs", "recovered", "lost", "raw_members", "clean_members"):
            if count[field] != int(groups[g]["test_" + field]):
                raise ValueError(f"{source}: group {g} disagrees with script 83 on {field}")
        total.update(count)
    keys = list(total)
    with (out / "by_group.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group_id", *keys])
        for g, count in stats.items():
            writer.writerow([g, *(count[k] for k in keys)])
        writer.writerow(["ALL", *(total[k] for k in keys)])
    return total, {g: set(names) for g, names in roster.items()}


def read_am(mapping):
    """Use AM proposals only. No validation decisions enter the cross-check."""
    roster = defaultdict(set)
    seen = set()
    with mapping.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            stock = row["stock_id"]
            if stock in seen:
                raise ValueError(f"Duplicate stock in {mapping}: {stock}")
            seen.add(stock)
            if row["am_id"]:
                roster[row["am_id"]].add(stock)
    return roster


def crosscheck(left, right, path):
    """Group numbers are local to each scan. Only match mutual absolute majorities."""
    a, b = set().union(*left.values()), set().union(*right.values())
    matches, overlap, identical, used = 0, 0, 0, set()
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["left_id", "right_id", "overlap", "left_only", "right_only"])
        for key, names in left.items():
            other = next((k for k, s in right.items()
                          if 2 * len(names & s) > max(len(names), len(s))), None)
            peers = right.get(other, set())
            if other is not None:
                matches += 1
                used.add(other)
                overlap += len(names & peers)
                identical += int(names == peers)
            writer.writerow([key, other, len(names & peers), join(names - peers), join(peers - names)])
        for key in right.keys() - used:
            writer.writerow(["", key, 0, "", join(right[key])])
    return (f"配对={matches}组  名单全同={identical}组  共有股票中同组={overlap}/{len(a & b)}  "
            f"仅左/仅右归组={len(a - b)}/{len(b - a)}")


def report(label, c):
    return [
        f"{label}  原始成员不同={c['raw_different']}/{c['pairs']}对  "
        f"仅组外/仅组内/两者={c['raw_only_out']}/{c['raw_only_in']}/{c['raw_mixed']}  "
        f"两轮均到齐={c['raw_diff_complete']}  可验顺序={c['raw_diff_order_tested']}  "
        f"两轮均同序/均连续={c['raw_diff_ordered']}/{c['raw_diff_blocks']}",
        f"  全部相邻差异股次（原始→排查后）  组外={c['raw_out_changes']}→{c['clean_out_changes']}  "
        f"组内={c['raw_in_changes']}→{c['clean_in_changes']}  排查新增缺股={c['lost_members']}股次",
        f"  验证时点={c['events']}  可核对顺序={c['raw_order_tested']}  "
        f"到齐={c['raw_complete']}→{c['clean_complete']}  同序={c['raw_ordered']}→{c['clean_ordered']}  "
        f"连续={c['raw_block']}→{c['clean_block']}  原样整列={c['raw_literal']}→{c['clean_literal']}",
    ]


def run(source, out, mapping=None):
    variants = [source] if (source / "rounds.csv").is_file() else [
        p for p in (source / "0ms", source / "20ms") if (p / "rounds.csv").is_file()]
    if not variants:
        raise ValueError(f"Missing script 83 rounds.csv under {source}")
    lines, rosters = [], {}
    for folder in variants:
        target = out / folder.name
        if target.resolve() == folder.resolve():
            raise ValueError("Choose a separate output directory")
        count, rosters[folder.name] = audit(folder, target)
        lines.extend(report(folder.name, count))
    if len(variants) == 2:
        lines.append("0ms 对 20ms  " + crosscheck(rosters["0ms"], rosters["20ms"], out / "windows.csv"))
    if mapping is None and source == DEFAULT:
        files = list(Path("results/82_shanghai_group_members/3").glob("*/by_stock.csv"))
        if len(files) == 1:
            mapping = files[0]
    if mapping is not None:
        reference = read_am(mapping)
        for label, groups in rosters.items():
            lines.append(f"82({mapping.parent.name})上午 对 {label}  "
                         + crosscheck(reference, groups, out / label / "vs82.csv"))
    text = "\n".join(lines) + "\n"
    (out / "diagnosis.txt").write_text(text, encoding="utf-8")
    print(text, end="")
    print(f"Saved to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=DEFAULT, help="83 directory or a single window")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--mapping", type=Path, help="Optional script 82 by_stock.csv for AM comparison")
    args = parser.parse_args()
    try:
        run(args.source, args.out, args.mapping)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
