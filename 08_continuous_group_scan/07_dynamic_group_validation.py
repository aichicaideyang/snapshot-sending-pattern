"""Build stock groups across continuous-trading rounds and replay every round."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def count_training_pairs(rounds, stock_count):
    present = np.zeros((len(rounds), stock_count), dtype=np.float32)
    same_batch = np.zeros((stock_count, stock_count), dtype=np.int32)
    for row, (_, stocks, cuts) in enumerate(rounds):
        present[row, stocks] = 1
        for batch in np.split(stocks, cuts):
            if len(batch) > 1:
                same_batch[np.ix_(batch, batch)] += 1
    return present.T @ present, same_batch, present.sum(axis=0, dtype=np.int32)


def build_groups(coobserved, same_batch, min_common, min_same_rate):
    supported = (coobserved >= min_common) & (same_batch >= min_same_rate * coobserved)
    left, right = np.nonzero(np.triu(supported, k=1))
    common = coobserved[left, right]
    rate = same_batch[left, right] / common
    order = np.lexsort((-common, -rate))

    # Require evidence for every cross-group pair before merging two groups.
    members = [[stock] for stock in range(len(coobserved))]
    owner = np.arange(len(members))
    for a, b in zip(left[order], right[order]):
        first, second = owner[a], owner[b]
        if first == second or not supported[np.ix_(members[first], members[second])].all():
            continue
        if len(members[first]) < len(members[second]):
            first, second = second, first
        owner[members[second]] = first
        members[first].extend(members[second])
        members[second] = []

    groups = [group for group in members if len(group) >= 2]
    labels = np.zeros(len(members), dtype=np.intp)
    for group_id, group in enumerate(groups, start=1):
        labels[group] = group_id
    return labels, groups


def pair_counts(sizes):
    return sizes * (sizes - 1) // 2


def fraction(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def score_round(stocks, cuts, labels, group_count):
    batch_sizes = np.diff(np.r_[0, cuts, len(stocks)])
    batch_count = len(batch_sizes)
    local = np.repeat(np.arange(batch_count), batch_sizes)
    model = labels[stocks]
    assigned = model > 0
    model, local = model[assigned], local[assigned]

    model_sizes = np.bincount(model, minlength=group_count + 1)
    covered_sizes = np.bincount(local, minlength=batch_count)
    cells, cell_sizes = np.unique(model * batch_count + local, return_counts=True)
    cell_groups, cell_batches = np.divmod(cells, batch_count)
    pieces_per_group = np.bincount(cell_groups, minlength=group_count + 1)
    groups_per_batch = np.bincount(cell_batches, minlength=batch_count)

    tested = model_sizes >= 2
    intact = tested & (pieces_per_group == 1)
    model_pairs = int(pair_counts(model_sizes).sum())
    observed_pairs = int(pair_counts(batch_sizes).sum())
    covered_pairs = int(pair_counts(covered_sizes).sum())
    shared_pairs = int(pair_counts(cell_sizes).sum())
    pair_union = model_pairs + covered_pairs - shared_pairs
    row = {
        "stocks": len(stocks),
        "assigned_stocks": len(model),
        "stock_coverage": len(model) / len(stocks),
        "observed_batches": batch_count,
        "model_groups_present": int(np.count_nonzero(model_sizes)),
        "tested_groups": int(tested.sum()),
        "split_model_groups": int((pieces_per_group > 1).sum()),
        "mixed_observed_batches": int((groups_per_batch > 1).sum()),
        "model_same_pairs": model_pairs,
        "observed_same_pairs": observed_pairs,
        "covered_observed_same_pairs": covered_pairs,
        "shared_same_pairs": shared_pairs,
        "observed_pair_coverage": fraction(covered_pairs, observed_pairs),
        "model_pair_retention": fraction(shared_pairs, model_pairs),
        "observed_pair_explained": fraction(shared_pairs, covered_pairs),
        "membership_jaccard": fraction(shared_pairs, pair_union),
        "exact_match": shared_pairs == pair_union if pair_union else None,
    }
    return row, tested, intact


def summarize(replay, seen, labels, group_count):
    rows = []
    for split, frames in replay.groupby("split", sort=False):
        observed = seen[split] > 0
        scored = frames["membership_jaccard"].notna()
        rows.append({
            "split": split,
            "rounds": len(frames),
            "learned_groups": group_count,
            "distinct_stocks": int(observed.sum()),
            "distinct_assigned_stocks": int((observed & (labels > 0)).sum()),
            "mean_stock_coverage": frames["stock_coverage"].mean(),
            "median_observed_batches": frames["observed_batches"].median(),
            "rounds_with_tested_groups": int((frames["tested_groups"] > 0).sum()),
            "rounds_with_pair_evidence": int(scored.sum()),
            "mean_observed_pair_coverage": frames["observed_pair_coverage"].mean(),
            "mean_model_pair_retention": frames["model_pair_retention"].mean(),
            "mean_observed_pair_explained": frames["observed_pair_explained"].mean(),
            "mean_membership_jaccard": frames["membership_jaccard"].mean(),
            "exact_match_rate": fraction(frames["exact_match"].eq(True).sum(), scored.sum()),
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Raw CSV for one trading day, sorted by clock")
    parser.add_argument("--session", choices=["continuous", "am", "pm"], default="continuous")
    parser.add_argument("--gap-us", type=int, default=25, help="Cut a batch when the gap exceeds this many microseconds")
    parser.add_argument("--min-common", type=int, default=30, help="Minimum build rounds with both stocks present")
    parser.add_argument("--min-same-rate", type=float, default=0.90, help="Minimum same-batch rate for every pair in a group")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.gap_us < 0 or args.min_common < 1 or not 0 < args.min_same_rate <= 1:
        parser.error("Use a nonnegative gap, positive minimum count, and rate in (0, 1]")

    df = pd.read_csv(
        args.csv, usecols=["clock", "time", "stock_id"],
        dtype={"clock": "int64", "time": "category", "stock_id": "category"},
    )
    time_labels = df["time"].cat.categories
    am = (time_labels >= "09:30:00.000") & (time_labels < "11:30:00.000")
    pm = (time_labels >= "13:00:00.000") & (time_labels < "14:57:00.000")
    keep = time_labels[{"continuous": am | pm, "am": am, "pm": pm}[args.session]]
    data = df.loc[df["time"].isin(keep)].drop_duplicates(["time", "stock_id"])
    del df
    data["stock_id"] = data["stock_id"].cat.remove_unused_categories()
    stocks = data["stock_id"].cat.categories
    rounds = []
    for time, frame in data.groupby("time", observed=True, sort=False):
        ids = frame["stock_id"].cat.codes.to_numpy(dtype=np.intp)
        cuts = np.flatnonzero(np.diff(frame["clock"].to_numpy()) > args.gap_us) + 1
        rounds.append((time, ids, cuts))
    del data
    rounds.sort(key=lambda record: record[0])
    midpoint = len(rounds) // 2
    if not midpoint:
        parser.error("At least two rounds are needed to split build and holdout")
    build, holdout = rounds[:midpoint], rounds[midpoint:]

    coobserved, same_batch, build_seen = count_training_pairs(build, len(stocks))
    labels, groups = build_groups(coobserved, same_batch, args.min_common, args.min_same_rate)
    del coobserved, same_batch

    holdout_seen = np.zeros(len(stocks), dtype=np.int32)
    tested_rounds = np.zeros(len(groups) + 1, dtype=np.int32)
    intact_rounds = np.zeros_like(tested_rounds)
    rows = []
    for split, frames in (("build", build), ("holdout", holdout)):
        for time, ids, cuts in frames:
            metrics, tested, intact = score_round(ids, cuts, labels, len(groups))
            rows.append({"time": time, "split": split, **metrics})
            if split == "holdout":
                holdout_seen[ids] += 1
                tested_rounds += tested
                intact_rounds += intact

    membership = pd.DataFrame({
        "stock_id": stocks,
        "group_id": pd.array(labels, dtype="Int64"),
        "build_rounds_present": build_seen,
        "holdout_rounds_present": holdout_seen,
    })
    membership.loc[labels == 0, "group_id"] = pd.NA
    group_report = pd.DataFrame({
        "group_id": np.arange(1, len(groups) + 1),
        "stocks": [len(group) for group in groups],
        "holdout_tested_rounds": tested_rounds[1:],
        "holdout_intact_rounds": intact_rounds[1:],
        "holdout_intact_rate": intact_rounds[1:] / np.where(tested_rounds[1:], tested_rounds[1:], np.nan),
    })
    replay = pd.DataFrame(rows)
    summary = summarize(replay, {"build": build_seen, "holdout": holdout_seen}, labels, len(groups))
    out = (
        args.out / args.csv.stem / "07_dynamic_group_validation" / args.session
        / f"{args.gap_us}us_{args.min_common}rounds_{args.min_same_rate:g}rate"
    )
    out.mkdir(parents=True, exist_ok=True)
    membership.to_csv(out / "stock_groups.csv", index=False)
    group_report.to_csv(out / "group_validation.csv", index=False)
    replay.to_csv(out / "round_validation.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    print(summary[[
        "split", "rounds", "learned_groups", "mean_stock_coverage", "mean_observed_pair_coverage",
        "mean_membership_jaccard", "exact_match_rate",
    ]].to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
