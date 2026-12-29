"""Map script 81 trial groups back to stocks, audit new pairs and test unassigned stocks."""

import argparse
import importlib
from pathlib import Path

import numpy as np
import pandas as pd


STABILITY = importlib.import_module("80_shanghai_group_stability")
CHECK = STABILITY.CHECK
N, M = CHECK.N, CHECK.M
ratio = CHECK.BASE.ratio


def pair_total(groups):
    counts = np.unique(groups[groups > 0], return_counts=True)[1]
    return int((counts * (counts - 1) // 2).sum())


def select(mapping, original, trial=None, match=None):
    """Choose by AM counts only. Collapse aliases only when the actual partitions agree."""
    labels = np.unique(original[original > 0])
    if not mapping.index.is_unique or set(mapping.index) != set(labels):
        raise ValueError("The script 81 group IDs do not match the script 78 results")
    if not len(labels) or mapping.isna().any().any() or (mapping <= 0).any().any():
        raise ValueError("Expected positive group IDs from script 81")
    if trial and trial not in mapping.columns:
        raise ValueError(f"Unknown trial {trial!r}. Available: {', '.join(mapping.columns)}")
    old_pairs = pair_total(original)
    alternatives = {}
    for name in mapping.columns:
        values = mapping.loc[labels, name].to_numpy()
        table = dict(zip(labels, values))
        assigned = np.array([table.get(g, 0) for g in original], dtype=np.int64)
        key = (len(np.unique(values)), pair_total(assigned) - old_pairs)
        if match is not None and key != tuple(match):
            continue
        # The same partition can have different numeric IDs in two trials.
        signature = tuple(pd.factorize(values)[0])
        alternatives.setdefault(signature, {})[name] = assigned
    if trial:
        alternatives = {k: x for k, x in alternatives.items() if trial in x}
    if not alternatives:
        raise ValueError("No trial has these morning group and new-pair counts")
    if len(alternatives) > 1:
        options = " | ".join(",".join(x) for x in alternatives.values())
        raise ValueError(f"Different partitions have the same counts. Choose --trial from {options}")
    same = next(iter(alternatives.values()))
    name = trial or ("common_0ms" if "common_0ms" in same else next(iter(same)))
    return name, list(same), same[name]


def audit_pairs(rows, original, morning, test):
    """Evaluate every AM proposal, including stocks which later fail the PM check."""
    stocks = np.array([r["stock_id"] for r in rows])
    tables = []
    for g in np.unique(morning[morning > 0]):
        idx = np.flatnonzero(morning == g)
        left_idx, right_idx = np.triu_indices(len(idx), 1)
        a, b = idx[left_idx], idx[right_idx]
        if not len(a):
            continue
        kind = np.select([(original[a] == 0) | (original[b] == 0), original[a] != original[b]],
                         ["extension", "merge"], default="original")
        common, hits = [], []
        for i in range(0, len(a), 2048):
            left, right = test[a[i:i+2048]], test[b[i:i+2048]]
            valid = (left >= 0) & (right >= 0)
            common.extend(valid.sum(axis=1))
            hits.extend(((left == right) & valid).sum(axis=1))
        tables.append(pd.DataFrame(dict(group_id=g, kind=kind, stock_a=stocks[a], stock_b=stocks[b],
                                        old_a=original[a], old_b=original[b], exact=hits, common=common)))
    keys = ["group_id", "kind", "stock_a", "stock_b", "old_a", "old_b", "exact", "common"]
    pairs = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=keys, dtype=int)
    pairs["passed"] = (pairs.common >= 20) & (pairs.exact >= .9 * pairs.common)
    return pairs


def evaluate(rows, original, grid, core):
    # Only the original, mapped stocks vote. Proposals never influence one another.
    ids, times = STABILITY.representatives(core, grid)
    rivals, _ = STABILITY.group_pairs(ids, times)
    members = STABILITY.proposals(rows, core, grid, ids, times, rivals)
    members.rename(columns={"original_id": "core_id"}, inplace=True)
    members.insert(1, "old_id", pd.array(np.where(original > 0, original, None), dtype="Int64"))
    members["am_id"] = members.core_id.fillna(members.proposal)
    morning = members.am_id.fillna(0).to_numpy(dtype=int)
    pairs = audit_pairs(rows, original, morning, grid[:, N:])
    weak = pairs.loc[(pairs.kind == "merge") & ~pairs.passed]
    groups = []
    for g, ref in zip(ids, times):
        mask = core == g
        selected = members.loc[members.checked_id.fillna(0) == g]
        groups.append(dict(group_id=g, old_ids="|".join(map(str, np.unique(original[mask]))),
                           core=int(mask.sum()), am_proposed=int(((morning == g) & ~mask).sum()),
                           supported=len(selected) - int(mask.sum()), size=len(selected),
                           pm_majority_cycles=int((ref[N:] >= 0).sum()),
                           weak_merge_pairs=int((weak.group_id == g).sum()),
                           members="|".join(selected.stock_id.astype(str))))
    return members, pd.DataFrame(groups), pairs, weak, times[:, N:]


def run(source, mapping_path, root, trial=None, match=None):
    rows, original, grid, _, _ = CHECK.read(source)
    mapping = pd.read_csv(mapping_path, index_col="group_id", dtype="int64")
    if trial is None and match is None:
        trial = "common_0ms"
    name, aliases, core = select(mapping, original, trial, match)
    if not name.replace("_", "").isalnum():
        raise ValueError("Invalid script 81 trial name")
    out = root / name
    if out.resolve() in (source.resolve(), mapping_path.parent.resolve()):
        raise ValueError("Choose a separate output directory")
    members, groups, pairs, weak, pm = evaluate(rows, original, grid, core)
    out.mkdir(parents=True, exist_ok=True)
    members.to_csv(out / "by_stock.csv", index=False)
    groups.to_csv(out / "groups.csv", index=False)
    weak.to_csv(out / "weak_merge_pairs.csv", index=False)
    pairs.to_csv(out / "pm_pairs.csv", index=False)
    statuses = members.status.value_counts().to_dict()
    involved = set(weak.stock_a) | set(weak.stock_b)
    complete = (pm >= 0).all(axis=0)
    distinct = sum(len(np.unique(t)) == len(groups) for t in pm[:, complete].T)

    def describe(label, table):
        return (f"{label}  下午精确同刻={ratio(table.exact.sum(), table.common.sum())}  "
                f"过线股票对={ratio(table.passed.sum(), len(table))}  "
                f"可比覆盖={ratio(table.common.sum(), M * len(table))}")

    lines = [
        f"方案={name}  成员划分相同的方案={','.join(aliases)}",
        f"合并前={len(mapping)}组  合并后={len(groups)}组  核心股票={int((core > 0).sum())}",
        describe("核心全部", pairs.loc[pairs.kind != "extension"]),
        describe("核心新增", pairs.loc[pairs.kind == "merge"]),
        f"新增未过线={len(weak)}对  涉及={len(involved)}股  分布在={weak.group_id.nunique()}组",
        f"下午各组均有过半成员同刻={ratio(complete.sum(), M)}  其中组间时刻互异={ratio(distinct, complete.sum())}",
        f"原未分={int((original == 0).sum())}  上午唯一建议={members.proposal.count()}  "
        f"下午支持={statuses.get('supported', 0)}  未确认={statuses.get('unconfirmed', 0)}  "
        f"上午歧义={statuses.get('ambiguous', 0)}  不足={statuses.get('insufficient', 0)}",
        describe("涉及上午建议的全部股票对", pairs.loc[pairs.kind == "extension"]),
        f"核心加已支持建议={members.checked_id.count()}/{len(members)}  "
        f"组大小最小/中位/最大={groups['size'].min()}/{groups['size'].median():g}/{groups['size'].max()}",
    ]
    report = "\n".join(lines) + "\n"
    (out / "diagnosis.txt").write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"Saved to {out}")
    return members, groups, weak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=CHECK.DEFAULT,
                        help="Full-day continuous script 78 directory")
    choose = parser.add_mutually_exclusive_group()
    choose.add_argument("--trial", help="Column in trial_groups.csv, default common_0ms")
    choose.add_argument("--match", type=int, nargs=2, metavar=("GROUPS", "NEW_PAIRS"),
                        help="Identify a unique AM partition by group count and new pair count")
    parser.add_argument("--mapping", type=Path, help="Script 81 trial_groups.csv")
    parser.add_argument("--out", type=Path, help="Results root, with one subdirectory per trial")
    args = parser.parse_args()
    stem = args.source.parent.name
    mapping = args.mapping or Path("results/81_shanghai_group_sensitivity") / stem / "trial_groups.csv"
    root = args.out or Path("results/82_shanghai_group_members") / stem
    try:
        run(args.source, mapping, root, args.trial, args.match)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
