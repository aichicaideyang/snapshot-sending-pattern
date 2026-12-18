"""Profile stock IDs and trading activity, and test experiment 09 groups."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


TRADE_COLUMNS = ["cum_volume", "cum_amount", "last_price"]
BOOK_COLUMNS = [
    f"{side}{level}{field}"
    for side in ("bid", "ask")
    for level in range(1, 6)
    for field in ("p", "q")
]


def turnover_buckets(amount, count):
    known = amount.dropna()
    labels = pd.Series("unknown", index=amount.index)
    if known.empty:
        return labels
    if known.nunique() == 1:
        labels.loc[known.index] = "Q1"
    else:
        codes = pd.qcut(known, count, labels=False, duplicates="drop")
        labels.loc[known.index] = "Q" + (codes + 1).astype(str)
    return labels


def activity_rates(data, rows):
    stock_ids = data["stock_id"].iloc[rows]
    has_previous = stock_ids.duplicated()
    updates = {}
    for signal, columns in (("trade", TRADE_COLUMNS), ("book", BOOK_COLUMNS)):
        changed = np.zeros(len(rows), dtype=bool)
        for column in columns:
            values = data[column].iloc[rows]
            previous = values.groupby(stock_ids, observed=True, sort=False).shift()
            changed |= values.ne(previous).to_numpy()
        updates[signal] = changed
    changes = pd.DataFrame({
        "trade_update_rate": updates["trade"],
        "book_update_rate": updates["book"],
        "active_rate": updates["trade"] | updates["book"],
    }, index=stock_ids)
    comparable = changes.loc[has_previous.to_numpy()].groupby(level=0, observed=True)
    return comparable.mean().assign(comparable_snapshots=comparable.size())


def stock_profiles(data, id_cuts, quantiles, activity_times, train_times):
    groups = data.groupby("stock_id", observed=True)
    profiles = groups.agg(
        snapshots=("time", "size"),
        first_time=("time", "first"),
        last_time=("time", "last"),
        first_cum_amount=("cum_amount", "first"),
        last_cum_amount=("cum_amount", "last"),
        first_cum_volume=("cum_volume", "first"),
        last_cum_volume=("cum_volume", "last"),
    )
    has_interval = profiles["snapshots"] >= 2
    profiles["daily_amount"] = (profiles["last_cum_amount"] - profiles["first_cum_amount"]).where(has_interval)
    profiles["daily_volume"] = (profiles["last_cum_volume"] - profiles["first_cum_volume"]).where(has_interval)
    labels = [f"<{id_cuts[0]}"]
    labels.extend(f"{low}-{high - 1}" for low, high in zip(id_cuts, id_cuts[1:]))
    labels.append(f">={id_cuts[-1]}")
    profiles["id_bucket"] = np.asarray(labels)[np.digitize(profiles.index.astype(int), id_cuts)]
    profiles["turnover_bucket"] = turnover_buckets(profiles["daily_amount"], quantiles)

    activity_rows = np.flatnonzero(data["time"].isin(activity_times))
    profiles = profiles.join(activity_rates(data, activity_rows))
    profiles["activity_snapshots"] = data["stock_id"].iloc[activity_rows].value_counts(sort=False)
    for column in ("activity_snapshots", "comparable_snapshots"):
        profiles[column] = profiles[column].fillna(0).astype(int)
    if train_times is not None:
        training = data.loc[data["time"].isin(train_times), ["stock_id", "cum_amount"]]
        amounts = training.groupby("stock_id", observed=True)["cum_amount"].agg(["first", "last", "size"])
        profiles["train_amount"] = (amounts["last"] - amounts["first"]).where(amounts["size"] >= 2)
        profiles["train_turnover_bucket"] = turnover_buckets(profiles["train_amount"], quantiles)
    return profiles


def bucket_summary(profiles, bucket):
    return profiles.groupby(bucket).agg(
        stocks=("snapshots", "size"),
        stocks_with_activity_rate=("active_rate", "count"),
        median_daily_amount=("daily_amount", "median"),
        median_daily_volume=("daily_volume", "median"),
        mean_active_rate=("active_rate", "mean"),
        mean_trade_update_rate=("trade_update_rate", "mean"),
        mean_book_update_rate=("book_update_rate", "mean"),
    )


def group_composition(assignments, profiles):
    assignments = assignments.join(profiles[["id_bucket", "turnover_bucket"]], on="stock_id")
    assigned = assignments.loc[assignments.groupby(["threshold", "group_id"])["stock_id"].transform("size") > 1]
    tables = []
    for feature in ("id_bucket", "turnover_bucket"):
        keys = ["threshold", "group_id"]
        table = assigned.groupby([*keys, feature]).size().rename("stocks").reset_index()
        table["group_size"] = table.groupby(keys)["stocks"].transform("sum")
        pool = assigned.groupby(["threshold", feature]).size()
        pool_share = (pool / pool.groupby(level="threshold").transform("sum")).rename("assigned_pool_share")
        table = table.join(pool_share, on=["threshold", feature])
        table["group_share"] = table["stocks"] / table["group_size"]
        table["expected_stocks_if_random"] = table["group_size"] * table["assigned_pool_share"]
        table["enrichment"] = table["group_share"] / table["assigned_pool_share"]
        tables.append(table.rename(columns={feature: "bucket"}).assign(feature=feature))
    return pd.concat(tables, ignore_index=True)


def holdout_scores(run_dir, stock_ids, min_common, min_union):
    with np.load(run_dir / "activity_matrices.npz") as matrices:
        present = matrices["test_present"].astype(np.float32)
        active = matrices["test_active"].astype(np.float32)
    if present.shape[1] != len(stock_ids):
        raise ValueError("Experiment 09 stock_summary.csv and activity matrices have different stock counts")

    left, right = np.triu_indices(len(stock_ids), k=1)
    common = (present.T @ present)[left, right]
    jointly_updated = (active.T @ active)[left, right]
    active_present = active.T @ present
    union = active_present[left, right] + active_present[right, left] - jointly_updated
    eligible = (common >= min_common) & (union >= min_union)
    return left[eligible], right[eligible], jointly_updated[eligible] / union[eligible]


def matched_validation(assignments, profiles, stock_ids, pairs):
    left, right, scores = pairs
    stocks = profiles.loc[stock_ids]
    strata = pd.MultiIndex.from_frame(stocks[["id_bucket", "train_turnover_bucket"]])
    strata_codes, unique_strata = pd.factorize(strata)
    known = stocks["train_turnover_bucket"].ne("unknown").to_numpy()
    comparable = known[left] & known[right]
    code_a, code_b = strata_codes[left], strata_codes[right]
    pair_stratum = np.minimum(code_a, code_b) * len(unique_strata) + np.maximum(code_a, code_b)
    cells = len(unique_strata) ** 2

    rows = []
    for threshold, assigned in assignments.groupby("threshold"):
        labels = assigned.set_index("stock_id")["group_id"].reindex(stock_ids).to_numpy()
        within = labels[left] == labels[right]
        between = ~within
        control = between & comparable
        control_counts = np.bincount(pair_stratum[control], minlength=cells)
        control_totals = np.bincount(pair_stratum[control], weights=scores[control], minlength=cells)
        matched = within & comparable & (control_counts[pair_stratum] > 0)
        matched_counts = np.bincount(pair_stratum[matched], minlength=cells)
        shared_strata = matched_counts > 0
        within_mean = scores[within].mean() if within.any() else np.nan
        between_mean = scores[between].mean() if between.any() else np.nan
        matched_within = scores[matched].mean() if matched.any() else np.nan
        matched_between = np.average(
            control_totals[shared_strata] / control_counts[shared_strata],
            weights=matched_counts[shared_strata],
        ) if matched.any() else np.nan
        rows.append({
            "threshold": threshold,
            "within_test_pairs": int(within.sum()),
            "between_test_pairs": int(between.sum()),
            "unadjusted_within_jaccard": within_mean,
            "unadjusted_between_jaccard": between_mean,
            "unadjusted_margin": within_mean - between_mean,
            "matched_within_pairs": int(matched.sum()),
            "matched_control_pairs": int(control_counts[shared_strata].sum()),
            "matched_strata": int(shared_strata.sum()),
            "matched_within_coverage": matched.sum() / within.sum() if within.any() else np.nan,
            "matched_within_jaccard": matched_within,
            "matched_between_jaccard": matched_between,
            "matched_margin": matched_within - matched_between,
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Raw CSV for one trading day")
    parser.add_argument("--groups", type=Path, help="Experiment 09 stock_groups.csv in its original result folder")
    parser.add_argument("--id-cuts", type=int, nargs="+", default=[10000, 20000, 30000],
                        help="Lower bounds of stock ID buckets after the first bucket")
    parser.add_argument("--turnover-quantiles", type=int, default=4, help="Number of turnover quantiles")
    parser.add_argument("--min-common", type=int, default=30, help="Minimum joint holdout snapshots per pair")
    parser.add_argument("--min-active-union", type=int, default=5,
                        help="Minimum joint holdout snapshots with at least one stock changing")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if min(args.turnover_quantiles, args.min_common, args.min_active_union) < 1:
        parser.error("Quantile count and minimum pair counts must be positive")

    # Stable sorting preserves the first input record when a stock repeats within a snapshot.
    columns = ["time", "stock_id", *TRADE_COLUMNS, *BOOK_COLUMNS]
    data = pd.read_csv(args.csv, usecols=columns, dtype={"time": "category", "stock_id": "category"})
    data = data.drop_duplicates(["time", "stock_id"]).sort_values("time", kind="stable")
    times = data["time"].cat.categories
    train_times = None
    if args.groups:
        run_dir = args.groups.parent
        activity = pd.read_csv(run_dir / "round_activity.csv", dtype={"time": str})
        activity_times = activity["time"]
        train_times = activity.loc[activity["split"].eq("train"), "time"]
        if not pd.Index(activity_times).isin(times).all():
            parser.error("Experiment 09 snapshot times do not match the raw day")
    else:
        am = (times >= "09:30:00.000") & (times < "11:30:00.000")
        pm = (times >= "13:00:00.000") & (times < "14:57:00.000")
        activity_times = times[am | pm]
    profiles = stock_profiles(data, sorted(set(args.id_cuts)), args.turnover_quantiles, activity_times, train_times)
    del data
    bucket_reports = {
        bucket: bucket_summary(profiles, bucket) for bucket in ("id_bucket", "turnover_bucket")
    }

    out = args.out / args.csv.stem / "10_stock_profile_analysis"
    if args.groups:
        # Standard experiment 09 runs end in session/signal/mode.
        if run_dir.parts[-4:-3] == ("09_update_pattern_group_scan",):
            out = out.joinpath(*run_dir.parts[-3:])
        else:
            out /= "groups"
        assignments = pd.read_csv(args.groups, usecols=["threshold", "group_id", "stock_id"], dtype={"stock_id": str})
        stock_ids = pd.read_csv(run_dir / "stock_summary.csv", usecols=["stock_id"], dtype={"stock_id": str})["stock_id"]
        expected = set(stock_ids)
        if assignments.empty or not expected.issubset(profiles.index) or any(
            len(group) != len(expected) or set(group["stock_id"]) != expected
            for _, group in assignments.groupby("threshold")
        ):
            parser.error("Stock IDs in the experiment 09 results do not match the profile inputs")
        pairs = holdout_scores(run_dir, stock_ids, args.min_common, args.min_active_union)
        validation = matched_validation(assignments, profiles, stock_ids, pairs)
        composition = group_composition(assignments, profiles)
        left, right, scores = pairs
        for bucket, report in bucket_reports.items():
            labels = profiles.loc[stock_ids, bucket].to_numpy()
            same_bucket = (labels[left] == labels[right]) & (labels[left] != "unknown")
            score_by_bucket = pd.Series(scores[same_bucket], index=labels[left[same_bucket]])
            bucket_reports[bucket] = report.join(score_by_bucket.groupby(level=0).agg(
                eligible_holdout_pairs="size", mean_holdout_activity_jaccard="mean",
            ))
            count = bucket_reports[bucket]["eligible_holdout_pairs"]
            bucket_reports[bucket]["eligible_holdout_pairs"] = count.fillna(0).astype(int)
        out.mkdir(parents=True, exist_ok=True)
        validation.to_csv(out / "matched_group_validation.csv", index=False)
        composition.to_csv(out / "group_composition.csv", index=False)
        print(validation[["threshold", "unadjusted_margin", "matched_margin", "matched_within_coverage"]]
              .to_string(index=False, float_format=lambda value: f"{value:.3f}"))

    out.mkdir(parents=True, exist_ok=True)
    profiles.to_csv(out / "stock_profile.csv")
    for bucket, report in bucket_reports.items():
        report.to_csv(out / f"{bucket}_summary.csv")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
