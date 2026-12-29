"""Compare grouping restrictions using fixed script 78 cores and held-out stock pairs."""

import argparse
import csv
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage


CHECK = importlib.import_module("79_shanghai_refresh_check")
TOL_MS = (0, 1, 10, 50, 100, 200)


def original_scores(source, rows, a, b):
    """Reproduce script 78 including all AM timestamps, even in multi-candidate cycles."""
    index = {r["stock_id"]: i for i, r in enumerate(rows)}
    common = np.zeros((len(rows), len(rows)), dtype=np.int32)
    with (source / "by_time.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if r["part"] != "train":
                break
            members = [index[s] for s in r["candidate_members"].split("|") if s in index]
            if members:
                common[np.ix_(members, members)] += 1
    n = np.diag(common)
    if not np.array_equal(n, [int(r["train_events"]) for r in rows]):
        raise ValueError("AM counts disagree with the saved stock table")
    return rates(common[a, b], np.maximum(n[a], n[b]))


def cross_pairs(groups):
    """Return stock pairs contiguous by group pair in scipy condensed distance order."""
    ids, inverse = np.unique(groups, return_inverse=True)
    a, b = np.triu_indices(len(groups), 1)
    lo, hi = np.minimum(inverse[a], inverse[b]), np.maximum(inverse[a], inverse[b])
    chosen = np.flatnonzero(lo != hi)
    keys = lo[chosen] * len(ids) + hi[chosen]
    order = np.argsort(keys, kind="stable")
    start = np.r_[0, 1 + np.flatnonzero(np.diff(keys[order]))]
    return ids, a[chosen[order]], b[chosen[order]], start


def count_pairs(grid, a, b):
    """Both stocks need a unique timestamp in the same cycle. Never wrap within a cycle."""
    compared = np.zeros(len(a), dtype=np.int32)
    hits = {ms: np.zeros_like(compared) for ms in TOL_MS}
    for i in range(0, len(a), 2048):
        block = slice(i, i + 2048)
        x, y = grid[a[block]], grid[b[block]]
        valid = (x >= 0) & (y >= 0)
        compared[block] = np.count_nonzero(valid, axis=1)
        difference = np.abs(x - y)
        difference[~valid] = CHECK.P
        for ms in hits:
            hits[ms][block] = np.count_nonzero(difference <= ms * 1_000_000, axis=1)
    return compared, hits


def rates(hits, total):
    # Script 78 requires at least 20 matches even if the estimated share is high.
    return np.divide(hits, total, out=np.zeros(len(hits)), where=hits >= 20)


def combine(scores, cutoff):
    """Each new cluster must pass the threshold across every pair of original groups."""
    tree = linkage(1 - scores, method="complete")
    return fcluster(tree, t=1 - cutoff + 1e-12, criterion="distance")


def compare(ids, start, original, train, test):
    common, hits = train
    verified, future = test
    ga, gb = np.triu_indices(len(ids), 1)
    sizes = np.diff(np.r_[start, len(original)])
    def reduce_counts(x):
        return np.add.reduceat(x, start, dtype=np.int64)
    def worst(x):
        return np.minimum.reduceat(x, start)
    def ratio(num, den):
        return num / den if den else np.nan

    pairs = pd.DataFrame(dict(group_a=ids[ga], group_b=ids[gb], stock_pairs=sizes,
                              original_min=worst(original), pm_common=reduce_counts(verified)))
    assignments = pd.DataFrame(dict(group_id=ids))
    rows = []

    def trial(label, scores, cutoff, ms=0):
        # Only AM scores enter the clustering. PM metrics exclude all existing within-group pairs.
        labels = combine(scores, cutoff)
        assignments[label] = labels
        joined = labels[ga] == labels[gb]
        new = np.repeat(joined, sizes)
        n = int(new.sum())
        den = int(verified[new].sum())
        exact = int(future[0][new].sum())
        near = int(future[ms][new].sum())
        ok = (verified[new] >= 20) & (future[ms][new] >= .9 * verified[new])
        rows.append(dict(trial=label, groups=len(np.unique(labels)), joined_group_pairs=joined.sum(),
                         new_stock_pairs=n, pm_compared=den, pm_coverage=ratio(den, n * CHECK.M),
                         pm_exact=ratio(exact, den), pm_within=ratio(near, den),
                         pm_pairs_ge90=ratio(int(ok.sum()), n)))

    for cutoff in (.90, .85, .80):
        trial(f"original_{round(cutoff * 100)}", pairs.original_min.to_numpy(), cutoff)
    for ms in TOL_MS:
        score = rates(hits[ms], common)
        minimum = worst(score)
        pairs[f"am_min_{ms}ms"] = minimum
        pairs[f"pm_hits_{ms}ms"] = reduce_counts(future[ms])
        trial(f"common_{ms}ms", minimum, .9, ms)
        if ms == 0:
            fraction = reduce_counts(score >= .9) / sizes
            pairs["am_exact_pass_share"] = fraction
            trial("common_90pct_pairs", fraction, .9)
    return pd.DataFrame(rows), assignments, pairs


def report(summary, groups, stocks):
    def show(x):
        return f"{x:.2%}" if np.isfinite(x) else "—"
    lines = [f"固定原组={groups}  股票={stocks}  仅评估新增同组股票对",
             "方案  组数  新增股票对  下午精确同刻  下午容差内  下午过线股票对  可比覆盖"]
    for r in summary.itertuples():
        lines.append(f"{r.trial}  {r.groups}  {r.new_stock_pairs}  {show(r.pm_exact)}  "
                     f"{show(r.pm_within)}  {show(r.pm_pairs_ge90)}  {show(r.pm_coverage)}")
    if summary.groups.iloc[0] != groups:
        lines.append("原组仍有组对通过90%规则，请核对脚本78使用的参数。")
    return "\n".join(lines) + "\n"


def run(source, out):
    if source.resolve() == out.resolve():
        raise ValueError("Choose a separate output folder")
    rows, groups, grid, _, _ = CHECK.read(source)
    keep = groups > 0
    selected = [r for r, ok in zip(rows, keep) if ok]
    if len(np.unique(groups[keep])) < 2:
        raise ValueError("Need at least two original groups to compare")
    ids, a, b, start = cross_pairs(groups[keep])
    original = original_scores(source, selected, a, b)
    train = count_pairs(grid[keep, :CHECK.N], a, b)
    test = count_pairs(grid[keep, CHECK.N:], a, b)
    summary, assignments, pairs = compare(ids, start, original, train, test)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary.csv", index=False)
    assignments.to_csv(out / "trial_groups.csv", index=False)
    pairs.to_csv(out / "group_pairs.csv", index=False)
    text = report(summary, len(ids), len(selected))
    (out / "diagnosis.txt").write_text(text, encoding="utf-8")
    print(text, end="")
    print(f"Saved to {out}")
    return summary, assignments, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=CHECK.DEFAULT,
                        help="Script 78 full-day continuous results directory")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or Path("results/81_shanghai_group_sensitivity") / args.source.parent.name
    try:
        run(args.source, out)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
