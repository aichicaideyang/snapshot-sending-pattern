"""Find stock groups with consistently short arrival gaps across snapshots."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage


PAIR_BLOCK = 256
MISSING_GAP = np.iinfo(np.int64).max
PAIR_COLUMNS = [
    "window_us", "group_id", "stock_a", "stock_b", "train_common", "train_p95_us",
    "test_common", "test_p50_us", "test_p95_us", "test_close_rate",
    "test_rank_baseline", "test_excess", "enough_test_rounds", "test_passes_p95",
]
LAG_COLUMNS = [
    "group_a", "group_b", "anchor_a", "anchor_b", "train_common",
    "train_b_minus_a_us", "train_p95_error_us", "test_common", "test_p95_error_us",
    "test_repeats_lag",
]


def p95_rank(count):
    return (95 * count + 99) // 100


def arrival_matrix(rounds, stock_count):
    arrivals = np.full((len(rounds), stock_count), -1, dtype=np.int64)
    for row, (ids, clock) in enumerate(rounds):
        arrivals[row, ids] = clock
    return arrivals


def nearby_counts(clock, window):
    return np.searchsorted(clock, clock + window, side="right") - np.arange(len(clock)) - 1


def candidate_pairs(rounds, arrivals, window, min_common, left, right):
    close = np.zeros((arrivals.shape[1], arrivals.shape[1]), dtype=np.int32)
    for ids, clock in rounds:
        nearby = nearby_counts(clock, window)
        for lag in range(1, int(nearby.max()) + 1):
            fits = nearby[:-lag] >= lag
            a, b = ids[:-lag][fits], ids[lag:][fits]
            close[np.minimum(a, b), np.maximum(a, b)] += 1

    present = (arrivals >= 0).astype(np.float32)
    common = (present.T @ present)[left, right].astype(np.int32)
    return (common >= min_common) & (close[left, right] >= p95_rank(common))


def pair_delays(arrivals, left, right):
    a, b = arrivals[:, left].T, arrivals[:, right].T
    return b - a, (a >= 0) & (b >= 0)


def sorted_quantiles(values, present):
    count = present.sum(axis=1)
    ordered = np.where(present, values, MISSING_GAP)
    ordered.sort(axis=1)
    row = np.arange(len(count))
    middle = (count - 1).clip(min=0)
    low = ordered[row, middle // 2].astype(float)
    high = ordered[row, count // 2].astype(float)
    return (
        count,
        np.where(count > 0, (low + high) / 2, np.nan),
        np.where(count > 0, ordered[row, (p95_rank(count) - 1).clip(min=0)], np.nan),
    )


def gap_stats(arrivals, left, right):
    count = np.zeros(len(left), dtype=int)
    p50 = np.empty(len(left))
    p95 = np.empty(len(left))
    for start in range(0, len(left), PAIR_BLOCK):
        block = slice(start, start + PAIR_BLOCK)
        delay, present = pair_delays(arrivals, left[block], right[block])
        count[block], p50[block], p95[block] = sorted_quantiles(np.abs(delay), present)
    return count, p50, p95


def rank_window_scores(rounds, stock_count, left, right, windows, common):
    close = np.zeros((len(windows), len(left)), dtype=np.int32)
    expected = np.zeros(close.shape)
    if len(left):
        positions = np.empty(stock_count, dtype=int)
        for ids, clock in rounds:
            positions.fill(-1)
            positions[ids] = np.arange(len(ids))
            a, b = positions[left], positions[right]
            seen = (a >= 0) & (b >= 0)
            a, b = a[seen], b[seen]
            span = np.abs(a - b)
            gap = np.abs(clock[a] - clock[b])
            for row, window in enumerate(windows):
                close[row, seen] += gap <= window
                nearby = nearby_counts(clock, window)
                counts_by_span = np.bincount(nearby, minlength=len(ids))[::-1].cumsum()[::-1]
                expected[row, seen] += counts_by_span[span] / (len(ids) - span)
    denominator = np.where(common > 0, common, np.nan)
    return close / denominator, expected / denominator


def summarize_groups(window, pairs):
    grouping = pairs.groupby("group_id", sort=True)
    all_pairs = grouping.size().rename("train_pairs")
    tested = pairs[pairs["enough_test_rounds"]].groupby("group_id", sort=True)
    report = tested.agg(
        tested_pairs=("test_p95_us", "size"),
        passing_pairs=("test_passes_p95", "sum"),
        worst_test_p95_us=("test_p95_us", "max"),
        median_test_excess=("test_excess", "median"),
    ).join(all_pairs, how="right")
    for col in ("tested_pairs", "passing_pairs"):
        report[col] = report[col].fillna(0).astype(int)
    report["all_pairs_pass"] = report["passing_pairs"] == report["train_pairs"]
    return report.reset_index().assign(window_us=window)


def group_lags(labels, stock_ids, train, test, window, tolerance, min_common):
    # Pick one fixed anchor per group using training coverage.
    presence = (train >= 0).sum(axis=0)
    member_order = np.lexsort((np.arange(len(labels)), -presence, labels))
    ordered_groups = labels[member_order]
    starts = np.r_[True, ordered_groups[1:] != ordered_groups[:-1]]
    sizes = np.bincount(labels)
    anchors = member_order[starts & (sizes[ordered_groups] > 1)]
    first, second = np.triu_indices(len(anchors), k=1)
    left, right = anchors[first], anchors[second]

    reports = []
    for start in range(0, len(left), PAIR_BLOCK):
        block = slice(start, start + PAIR_BLOCK)
        a, b = left[block], right[block]
        lag, present = pair_delays(train, a, b)
        common, median, _ = sorted_quantiles(lag, present)
        _, _, train_error = sorted_quantiles(np.abs(lag - median[:, None]), present)
        keep = (
            (common >= min_common) & (np.abs(median) > max(window, tolerance))
            & (train_error <= tolerance)
        )
        a, b, median = a[keep], b[keep], median[keep]
        holdout_lag, present = pair_delays(test, a, b)
        test_common, _, test_error = sorted_quantiles(np.abs(holdout_lag - median[:, None]), present)
        reports.append(pd.DataFrame({
            "group_a": labels[a], "group_b": labels[b],
            "anchor_a": stock_ids.take(a), "anchor_b": stock_ids.take(b),
            "train_common": common[keep], "train_b_minus_a_us": median,
            "train_p95_error_us": train_error[keep], "test_common": test_common,
            "test_p95_error_us": test_error,
            "test_repeats_lag": (test_common >= min_common) & (test_error <= tolerance),
        }))
    return pd.concat(reports, ignore_index=True) if reports else pd.DataFrame(columns=LAG_COLUMNS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Raw CSV for one trading day")
    parser.add_argument("--session", choices=["continuous", "am", "pm"], default="continuous")
    parser.add_argument("--windows-us", nargs="+", type=int, default=[25, 50, 100],
                        help="Maximum within-group pair P95 in microseconds")
    parser.add_argument("--min-common", type=int, default=100,
                        help="Minimum jointly observed rounds per half")
    parser.add_argument("--lag-at-us", type=int, help="Screen fixed lags between groups at this grouping window")
    parser.add_argument("--lag-tolerance-us", type=int, default=100,
                        help="Maximum P95 error around the training median lag")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    windows = sorted(set(args.windows_us))
    if min(windows) < 0 or args.min_common < 1 or args.lag_tolerance_us < 0:
        parser.error("Windows and lag tolerance must be nonnegative and minimum common rounds must be positive")
    if args.lag_at_us is not None and args.lag_at_us not in windows:
        parser.error("--lag-at-us must be one of --windows-us")

    df = pd.read_csv(
        args.csv, usecols=["clock", "time", "stock_id"],
        dtype={"clock": "int64", "time": "category", "stock_id": "category"},
    )
    times = df["time"].cat.categories
    am = (times >= "09:30:00.000") & (times < "11:30:00.000")
    pm = (times >= "13:00:00.000") & (times < "14:57:00.000")
    data = df.loc[df["time"].isin(times[{"continuous": am | pm, "am": am, "pm": pm}[args.session]])]
    del df
    if not data["clock"].is_monotonic_increasing:
        data = data.sort_values("clock", kind="stable")
    data = data.drop_duplicates(["time", "stock_id"])
    symbols = data["stock_id"].cat.remove_unused_categories()
    stock_ids = symbols.cat.categories
    rounds = [
        (symbols.loc[frame.index].cat.codes.to_numpy(dtype=np.intp), frame["clock"].to_numpy())
        for _, frame in sorted(data.groupby("time", observed=True, sort=True), key=lambda pair: pair[0])
    ]
    del data, symbols
    midpoint = len(rounds) // 2
    if not midpoint:
        parser.error("At least two rounds are needed for training and holdout")
    train_rounds, test_rounds = rounds[:midpoint], rounds[midpoint:]
    train = arrival_matrix(train_rounds, len(stock_ids))
    test = arrival_matrix(test_rounds, len(stock_ids))
    print(f"Stocks: {len(stock_ids):,} | training rounds: {len(train):,} | holdout rounds: {len(test):,}", flush=True)

    left, right = np.triu_indices(len(stock_ids), k=1)
    eligible = candidate_pairs(train_rounds, train, windows[-1], args.min_common, left, right)
    train_common, _, train_p95 = gap_stats(train, left[eligible], right[eligible])
    distances = np.full(len(left), float(windows[-1] + 1))
    distances[eligible] = train_p95
    if eligible.any():
        # Pairs outside the largest cut cannot participate in any reported group.
        tree = linkage(distances, method="complete")
        labels = {w: fcluster(tree, w, criterion="distance") for w in windows}
    else:
        labels = {w: np.arange(1, len(stock_ids) + 1) for w in windows}

    largest_cut = labels[windows[-1]]
    in_group = largest_cut[left] == largest_cut[right]
    left, right = left[in_group], right[in_group]
    test_common, test_p50, test_p95 = gap_stats(test, left, right)
    close, baseline = rank_window_scores(test_rounds, len(stock_ids), left, right, windows, test_common)
    enough = test_common >= args.min_common
    train_common, train_p95 = train_common[in_group[eligible]], train_p95[in_group[eligible]]

    pair_reports = []
    group_reports = []
    membership_reports = []
    summary = []
    for row, window in enumerate(windows):
        assignment = labels[window]
        sizes = np.bincount(assignment)
        membership_reports.append(pd.DataFrame({
            "window_us": window, "stock_id": stock_ids,
            "group_id": assignment, "group_size": sizes[assignment],
        }))
        same = assignment[left] == assignment[right]
        excess = close[row] - baseline[row]
        pairs = pd.DataFrame({
            "window_us": window, "group_id": assignment[left[same]],
            "stock_a": stock_ids.take(left[same]), "stock_b": stock_ids.take(right[same]),
            "train_common": train_common[same], "train_p95_us": train_p95[same],
            "test_common": test_common[same], "test_p50_us": test_p50[same], "test_p95_us": test_p95[same],
            "test_close_rate": close[row, same], "test_rank_baseline": baseline[row, same],
            "test_excess": excess[same], "enough_test_rounds": enough[same],
            "test_passes_p95": (enough & (test_p95 <= window))[same],
        }, columns=PAIR_COLUMNS)
        tested = pairs[pairs["enough_test_rounds"]]
        pair_reports.append(pairs)
        groups = summarize_groups(window, pairs)
        group_reports.append(groups)
        summary.append({
            "window_us": window, "non_singleton_groups": int((sizes > 1).sum()),
            "assigned_stocks": int(sizes[sizes > 1].sum()), "largest_group_size": int(sizes.max()),
            "train_pairs": len(pairs), "tested_pairs": len(tested),
            "test_p95_pass_fraction": tested["test_passes_p95"].mean(),
            "groups_all_pairs_pass": int(groups["all_pairs_pass"].sum()),
            "median_test_close_rate": tested["test_close_rate"].median(),
            "median_test_rank_baseline": tested["test_rank_baseline"].median(),
            "median_test_excess": tested["test_excess"].median(),
        })

    out = args.out / args.csv.stem / "11_arrival_gap_groups" / args.session
    out.mkdir(parents=True, exist_ok=True)
    report = pd.DataFrame(summary)
    report.to_csv(out / "threshold_summary.csv", index=False)
    pd.concat(membership_reports, ignore_index=True).to_csv(out / "stock_groups.csv", index=False)
    pd.concat(pair_reports, ignore_index=True).to_csv(out / "pair_validation.csv", index=False)
    pd.concat(group_reports, ignore_index=True).to_csv(out / "group_validation.csv", index=False)
    if args.lag_at_us is not None:
        lags = group_lags(
            labels[args.lag_at_us], stock_ids, train, test, args.lag_at_us,
            args.lag_tolerance_us, args.min_common,
        )
        lags.insert(0, "window_us", args.lag_at_us)
        lags.insert(1, "lag_tolerance_us", args.lag_tolerance_us)
        lags.to_csv(out / f"group_lags_{args.lag_at_us}us.csv", index=False)
        print(f"Fixed-lag candidates: {len(lags):,} | reproduced in holdout: {lags['test_repeats_lag'].sum():,}")
    print(report.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
